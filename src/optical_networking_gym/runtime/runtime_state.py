from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import heapq
import math
from typing import Mapping

import numpy as np

from optical_networking_gym.contracts.modulation import Modulation
from optical_networking_gym.contracts.traffic import ServiceRequest
from optical_networking_gym.network.topology import PathRecord, TopologyModel
from optical_networking_gym.optical.kernels.allocation_kernel import block_is_free, fill_range
from optical_networking_gym.config.scenario import ScenarioConfig


@dataclass(slots=True)
class ActiveService:
    """An established lightpath.

    The slot fields are entries of the slot axis of a link, on which the grids of the
    cores follow each other (``ScenarioConfig.core_and_slot``), so they hold the core too.
    With core switching the core can change along the route: the slot fields are then
    slots of the grid that all cores share, and ``cores`` tells the core of each link.
    """

    request: ServiceRequest
    path: PathRecord
    service_slot_start: int
    service_slot_end_exclusive: int
    service_num_slots: int
    occupied_slot_start: int
    occupied_slot_end_exclusive: int
    modulation: Modulation | None = None
    center_frequency: float = 0.0
    bandwidth: float = 0.0
    launch_power: float = 0.0
    osnr: float = 0.0
    ase: float = 0.0
    nli: float = 0.0
    established_osnr: float = 0.0
    shared_link_service_count_at_establishment: int = 0
    is_disrupted: bool = False
    disruption_count: int = 0
    # Core used on each link of ``path.link_ids`` (all 0 with single-core fibres).
    cores: tuple[int, ...] = ()
    # Inter-core crosstalk over the signal power, in dB (margin included; -inf: none).
    xt_db: float = -math.inf

    @property
    def service_id(self) -> int:
        return self.request.service_id

    @property
    def link_ids(self) -> tuple[int, ...]:
        return self.path.link_ids

    @property
    def release_time(self) -> float:
        return self.request.release_time


class RuntimeState:
    _next_state_id = 0

    def __init__(self, config: ScenarioConfig, topology: TopologyModel) -> None:
        self.state_id = RuntimeState._next_state_id
        RuntimeState._next_state_id += 1
        self.config = config
        self.topology = topology
        self.current_time = 0.0
        self.current_request: ServiceRequest | None = None
        self.num_cores = config.num_cores
        # One row per link; with multi-core fibres it holds the grid of every core, one
        # after the other (``ScenarioConfig.slot_index``).
        self.slot_allocation = np.full(
            (topology.link_count, config.slots_per_link),
            fill_value=-1,
            dtype=np.int32,
        )
        self.active_services_by_id: dict[int, ActiveService] = {}
        self.disrupted_services_by_id: dict[int, ActiveService] = {}
        self.release_queue: list[tuple[float, int]] = []
        self.release_times_by_service_id: dict[int, float] = {}
        self.link_active_service_ids: tuple[set[int], ...] = tuple(
            set() for _ in range(topology.link_count)
        )
        self.service_link_indices: dict[int, tuple[int, ...]] = {}
        self.service_slot_ranges: dict[int, tuple[int, int]] = {}
        self.service_occupied_ranges: dict[int, tuple[int, int]] = {}
        self.service_qot_by_id: dict[int, tuple[float, float, float]] = {}
        self.global_state_version = 0
        self.allocation_state_version = 0
        self.link_versions = np.zeros(topology.link_count, dtype=np.int64)
        self._path_link_indices_cache: dict[tuple[int, ...], np.ndarray] = {}
        # Per-core view of the links, read by the QoT engine: the version and the
        # lightpaths of every core of every link. With single-core fibres they are the
        # arrays and sets above. ``slot_power`` holds the launch power (W) per slot, laid
        # out like ``slot_allocation``; guard slots carry no light and stay 0, so it tells
        # the lit slots from the reserved ones (``None`` with single-core fibres).
        self.link_core_versions: np.ndarray
        self.link_core_service_ids: tuple[tuple[set[int], ...], ...]
        self.slot_power: np.ndarray | None
        if self.num_cores == 1:
            self.link_core_versions = self.link_versions[:, None]
            self.link_core_service_ids = tuple((ids,) for ids in self.link_active_service_ids)
            self.slot_power = None
        else:
            # The versions of two states never coincide, so that what the QoT engine
            # caches about the cores of one state is not taken for another state's.
            self.link_core_versions = np.full(
                (topology.link_count, self.num_cores), self.state_id << 32, dtype=np.int64
            )
            self.link_core_service_ids = tuple(
                tuple(set() for _ in range(self.num_cores)) for _ in range(topology.link_count)
            )
            self.slot_power = np.zeros(self.slot_allocation.shape, dtype=np.float64)

    def _get_path_link_indices(self, path: PathRecord) -> np.ndarray:
        # Keyed by the link sequence: ``PathRecord.id`` is not unique for paths
        # built outside the topology (sub-paths, external planners).
        cached = self._path_link_indices_cache.get(path.link_ids)
        if cached is None:
            cached = np.asarray(path.link_ids, dtype=np.intp)
            self._path_link_indices_cache[path.link_ids] = cached
        return cached

    def _slot_columns(self, cores: Sequence[int], start: int, end: int) -> np.ndarray:
        """Columns of ``slot_allocation`` that hold slots ``[start, end)`` of the grid of
        a core, one row per core of ``cores``."""
        offsets = np.asarray(cores, dtype=np.intp) * self.config.num_spectrum_resources
        return offsets[:, None] + np.arange(start, end, dtype=np.intp)

    def _update_cores(
        self,
        service_id: int,
        path: PathRecord,
        cores: Sequence[int],
        slot_range: tuple[int, int],
        power_per_slot: float,
    ) -> None:
        """Multi-core fibres: set the power of the slots of a lightpath (0 to release
        it), and register or remove it in every core it uses. ``slot_range`` holds its
        own slots, without the guard slot, on the grid of a core."""
        assert self.slot_power is not None
        links = self._get_path_link_indices(path)
        self.slot_power[links[:, None], self._slot_columns(cores, *slot_range)] = power_per_slot
        for link_id, core in zip(path.link_ids, cores):
            self.link_core_versions[link_id, core] += 1
            if power_per_slot > 0.0:
                self.link_core_service_ids[link_id][core].add(service_id)
            else:
                self.link_core_service_ids[link_id][core].discard(service_id)

    def _slots_on_core(self, service_slot_start: int, service_num_slots: int) -> tuple[int, int]:
        """Slots of a lightpath, without its guard slot, on the grid of its core."""
        start = service_slot_start % self.config.num_spectrum_resources
        return start, start + service_num_slots

    def _resolve_cores(
        self, path: PathRecord, first_slot: int, cores: Sequence[int] | None
    ) -> tuple[int, ...]:
        """Core of a lightpath on every link of its route."""
        if self.config.core_switching is None:
            core, _ = self.config.core_and_slot(first_slot)
            if cores is not None and any(other != core for other in cores):
                raise ValueError(
                    f"cores {tuple(cores)} do not match the slots, which are in core {core}: "
                    "without core_switching a lightpath stays in the core given by its slots"
                )
            return (core,) * len(path.link_ids)
        if cores is None:
            raise ValueError("core switching needs the core of every link of the route")
        cores = tuple(int(core) for core in cores)
        if len(cores) != len(path.link_ids) or not all(
            0 <= core < self.num_cores for core in cores
        ):
            raise ValueError(
                f"cores must hold one core (0 to {self.num_cores - 1}) per link of the route"
            )
        return cores

    def set_current_request(self, request: ServiceRequest) -> None:
        self.current_request = request

    def apply_provision(
        self,
        *,
        request: ServiceRequest,
        path: PathRecord,
        service_slot_start: int,
        service_num_slots: int,
        occupied_slot_start: int | None = None,
        occupied_slot_end_exclusive: int | None = None,
        modulation: Modulation | None = None,
        center_frequency: float = 0.0,
        bandwidth: float = 0.0,
        launch_power: float = 0.0,
        cores: Sequence[int] | None = None,
    ) -> ActiveService:
        """Establish a lightpath. ``cores`` (one per link of ``path.link_ids``) is needed
        with core switching only; otherwise the slots tell the core."""
        service_id = request.service_id
        link_ids = path.link_ids
        link_indices = self._get_path_link_indices(path)

        if service_id in self.active_services_by_id:
            raise ValueError(f"service_id {service_id} is already active")
        if {path.node_indices[0], path.node_indices[-1]} != {request.source_id, request.destination_id}:
            raise ValueError("path endpoints must match the request endpoints as an undirected pair")
        if service_num_slots <= 0:
            raise ValueError("service_num_slots must be positive")
        logical_end = service_slot_start + service_num_slots
        occupied_start = service_slot_start if occupied_slot_start is None else occupied_slot_start
        occupied_end = logical_end if occupied_slot_end_exclusive is None else occupied_slot_end_exclusive
        if service_slot_start < 0 or occupied_start < 0:
            raise ValueError("slot indices must be non-negative")
        num_start_slots = self.config.num_start_slots
        if logical_end > num_start_slots:
            raise ValueError("service slot range exceeds spectrum capacity")
        if occupied_end > num_start_slots:
            raise ValueError("occupied slot range exceeds spectrum capacity")
        if occupied_end <= occupied_start:
            raise ValueError("occupied slot range must be non-empty")
        multicore = self.num_cores > 1
        if multicore:
            first_slot = min(occupied_start, service_slot_start)
            last_slot = max(occupied_end, logical_end) - 1
            if self.config.core_and_slot(first_slot)[0] != self.config.core_and_slot(last_slot)[0]:
                raise ValueError(
                    "a lightpath, with its guard slot, must lie inside the grid of one core"
                )
            cores = self._resolve_cores(path, first_slot, cores)
        else:
            cores = (0,) * len(link_ids)

        # With core switching the slots are in a different core, and so in other columns,
        # on every link.
        columns = (
            self._slot_columns(cores, occupied_start, occupied_end)
            if self.config.core_switching is not None
            else None
        )
        if link_ids and not (
            block_is_free(self.slot_allocation, link_indices, occupied_start, occupied_end)
            if columns is None
            else bool(np.all(self.slot_allocation[link_indices[:, None], columns] == -1))
        ):
            raise ValueError("occupied slot range overlaps an occupied allocation")

        active_service = ActiveService(
            request=request,
            path=path,
            service_slot_start=service_slot_start,
            service_slot_end_exclusive=logical_end,
            service_num_slots=service_num_slots,
            occupied_slot_start=occupied_start,
            occupied_slot_end_exclusive=occupied_end,
            modulation=modulation,
            center_frequency=center_frequency,
            bandwidth=bandwidth,
            launch_power=launch_power,
            cores=cores,
        )

        if link_ids:
            if columns is None:
                fill_range(
                    self.slot_allocation, link_indices, occupied_start, occupied_end, service_id
                )
            else:
                self.slot_allocation[link_indices[:, None], columns] = service_id
            self.link_versions[link_indices] += 1
            for link_id in link_ids:
                self.link_active_service_ids[link_id].add(service_id)
            if multicore:
                # As in the QoT engine, a lightpath without a power has the scenario's.
                power = launch_power
                if power <= 0.0:
                    power = 10.0 ** ((self.config.launch_power_dbm - 30.0) / 10.0)
                self._update_cores(
                    service_id,
                    path,
                    cores,
                    self._slots_on_core(service_slot_start, service_num_slots),
                    power / service_num_slots,
                )

        self.active_services_by_id[service_id] = active_service
        self.service_link_indices[service_id] = link_ids
        self.service_slot_ranges[service_id] = (service_slot_start, logical_end)
        self.service_occupied_ranges[service_id] = (occupied_start, occupied_end)
        self.service_qot_by_id[service_id] = (0.0, 0.0, 0.0)
        self.release_times_by_service_id[service_id] = request.release_time
        heapq.heappush(self.release_queue, (request.release_time, service_id))
        self.allocation_state_version += 1
        self.global_state_version += 1
        return active_service

    def apply_release(self, service_id: int) -> ActiveService:
        service = self.active_services_by_id.pop(service_id)
        occupied_start, occupied_end = self.service_occupied_ranges.pop(service_id)
        link_ids = self.service_link_indices.pop(service_id)
        link_indices = self._get_path_link_indices(service.path)
        self.service_slot_ranges.pop(service_id)
        self.service_qot_by_id.pop(service_id, None)
        self.release_times_by_service_id.pop(service_id, None)

        if link_ids:
            if self.config.core_switching is None:
                fill_range(self.slot_allocation, link_indices, occupied_start, occupied_end, -1)
            else:
                columns = self._slot_columns(service.cores, occupied_start, occupied_end)
                self.slot_allocation[link_indices[:, None], columns] = -1
            self.link_versions[link_indices] += 1
            for link_id in link_ids:
                self.link_active_service_ids[link_id].discard(service_id)
            if self.num_cores > 1:
                slots = self._slots_on_core(service.service_slot_start, service.service_num_slots)
                self._update_cores(service_id, service.path, service.cores, slots, 0.0)

        self.allocation_state_version += 1
        self.global_state_version += 1
        return service

    def apply_qot_updates(self, updates: Mapping[int, Mapping[str, float]]) -> None:
        for service_id, values in updates.items():
            if service_id not in self.active_services_by_id:
                raise KeyError(f"service_id {service_id} is not active")
            service = self.active_services_by_id[service_id]
            service.osnr = float(values.get("osnr", service.osnr))
            service.ase = float(values.get("ase", service.ase))
            service.nli = float(values.get("nli", service.nli))
            service.xt_db = float(values.get("xt_db", service.xt_db))
            self.service_qot_by_id[service_id] = (service.osnr, service.ase, service.nli)
        if updates:
            self.global_state_version += 1

    def apply_disruption(self, service_id: int, *, terminal: bool = False) -> ActiveService:
        if terminal:
            service = self.apply_release(service_id)
        else:
            service = self.active_services_by_id[service_id]
        service.is_disrupted = True
        service.disruption_count += 1
        if terminal:
            self.disrupted_services_by_id[service_id] = service
        self.global_state_version += 1
        return service

    def advance_time_and_release_due_services(self, until_time: float) -> tuple[ActiveService, ...]:
        if until_time < self.current_time:
            raise ValueError("until_time cannot move backwards")
        self.current_time = until_time
        released: list[ActiveService] = []
        while self.release_queue and self.release_queue[0][0] <= until_time:
            release_time, service_id = heapq.heappop(self.release_queue)
            scheduled_release_time = self.release_times_by_service_id.get(service_id)
            if scheduled_release_time is None:
                continue
            if scheduled_release_time != release_time:
                continue
            released.append(self.apply_release(service_id))
        return tuple(released)

    def release_queue_snapshot(self) -> tuple[tuple[float, int], ...]:
        return tuple(
            sorted(
                (release_time, service_id)
                for service_id, release_time in self.release_times_by_service_id.items()
            )
        )

    def validate_invariants(self) -> None:
        for service_id, service in self.active_services_by_id.items():
            if service_id not in self.service_link_indices:
                raise AssertionError(f"service {service_id} is missing link indices")
            if service_id not in self.service_slot_ranges:
                raise AssertionError(f"service {service_id} is missing logical slot range")
            if service_id not in self.service_occupied_ranges:
                raise AssertionError(f"service {service_id} is missing occupied slot range")
            if service_id not in self.service_qot_by_id:
                raise AssertionError(f"service {service_id} is missing qot snapshot")

            occupied_start, occupied_end = self.service_occupied_ranges[service_id]
            switching = self.config.core_switching is not None
            for link_id, core in zip(service.link_ids, service.cores, strict=True):
                if service_id not in self.link_active_service_ids[link_id]:
                    raise AssertionError(f"service {service_id} missing from link_active_service_ids")
                if service_id not in self.link_core_service_ids[link_id][core]:
                    raise AssertionError(f"service {service_id} missing from link_core_service_ids")
                offset = self.config.slot_index(core, 0) if switching else 0
                slots = self.slot_allocation[
                    link_id, offset + occupied_start : offset + occupied_end
                ]
                if not np.all(slots == service_id):
                    raise AssertionError(f"service {service_id} slot allocation is inconsistent")

        active_service_ids = set(self.active_services_by_id)
        disrupted_service_ids = set(self.disrupted_services_by_id)
        if active_service_ids & disrupted_service_ids:
            raise AssertionError("active and disrupted service registries must be disjoint")
        for link_id, service_ids in enumerate(self.link_active_service_ids):
            if service_ids != set().union(*self.link_core_service_ids[link_id]):
                raise AssertionError(
                    f"link_core_service_ids does not match the services of link {link_id}"
                )
            for service_id in service_ids:
                if service_id not in active_service_ids:
                    raise AssertionError(
                        f"link_active_service_ids contains inactive service {service_id} on link {link_id}"
                    )

        if set(self.release_times_by_service_id) != active_service_ids:
            raise AssertionError("release schedule does not match active services")

        for service_id, release_time in self.release_times_by_service_id.items():
            if release_time != self.active_services_by_id[service_id].release_time:
                raise AssertionError(
                    f"release schedule for service {service_id} is inconsistent with the request"
                )
        for service_id in disrupted_service_ids:
            if service_id in self.release_times_by_service_id:
                raise AssertionError("disrupted services cannot remain in the release schedule")
            if service_id in self.service_qot_by_id:
                raise AssertionError("disrupted services cannot remain in active qos snapshots")
