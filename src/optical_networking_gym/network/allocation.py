from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

from optical_networking_gym.config.multicore import SlotSegment
from optical_networking_gym.contracts import Allocation, Status
from optical_networking_gym.runtime.runtime_state import RuntimeState
from optical_networking_gym.optical.kernels.allocation_kernel import candidate_starts_array
from .topology import PathRecord


def compute_required_slots(*, bit_rate: float, spectral_efficiency: float, channel_width: float) -> int:
    if bit_rate <= 0:
        raise ValueError("bit_rate must be positive")
    if spectral_efficiency <= 0:
        raise ValueError("spectral_efficiency must be positive")
    if channel_width <= 0:
        raise ValueError("channel_width must be positive")
    return int(math.ceil(bit_rate / (spectral_efficiency * channel_width)))


def occupied_slot_range(
    *,
    service_slot_start: int,
    service_num_slots: int,
    total_slots: int,
    segments: Sequence[SlotSegment] | None = None,
) -> tuple[int, int]:
    """Slots reserved by a lightpath: its own slots and one guard slot after them, unless
    it ends at the last slot of the grid. With ``segments`` (the cores of a multi-core
    fibre) the lightpath must lie inside one of them, whose end counts as the end of a
    grid.
    """
    if service_slot_start < 0:
        raise ValueError("service_slot_start must be non-negative")
    if service_num_slots <= 0:
        raise ValueError("service_num_slots must be positive")
    if total_slots <= 0:
        raise ValueError("total_slots must be positive")

    occupied_start = service_slot_start
    occupied_end = service_slot_start + service_num_slots
    if occupied_end > total_slots:
        raise ValueError("service slot range exceeds total_slots")
    grid_end = total_slots
    if segments is not None:
        grid_end = next(
            (
                segment.slot_end
                for segment in segments
                if segment.slot_start <= occupied_start < segment.slot_end
            ),
            0,
        )
        if occupied_end > grid_end:
            raise ValueError("a lightpath must lie entirely inside the grid of one core")
    if occupied_end < grid_end:
        occupied_end += 1
    return occupied_start, occupied_end


def available_slots_for_path(state: RuntimeState, path: PathRecord) -> np.ndarray:
    """Slots that are free on every link of a path, over the start slots of the scenario
    (``ScenarioConfig.num_start_slots``): the slots of every core or, with core switching,
    those of the common grid that are free in some core of every link."""
    if not path.link_ids:
        return np.ones(state.config.num_start_slots, dtype=np.bool_)
    link_indices = np.asarray(path.link_ids, dtype=np.intp)
    free = state.slot_allocation[link_indices, :] == -1
    if state.config.core_switching is not None:
        free = free.reshape(len(path.link_ids), state.config.num_cores, -1).any(axis=1)
    return np.all(free, axis=0)


def candidate_start_indices(
    available_slots: np.ndarray, required_slots: int, segments: Sequence[SlotSegment] | None = None
) -> np.ndarray:
    """Start slots at which a lightpath of ``required_slots`` slots fits, with its
    trailing guard slot, in increasing order.

    With ``segments`` (consecutive parts of the slot axis, e.g. the cores of a multi-core
    fibre) every segment is searched as a grid of its own, so no lightpath straddles two
    of them and the last slot of each is usable.
    """
    if segments is None or len(segments) == 1:
        return candidate_starts_array(available_slots, required_slots)
    ends = np.array([segment.slot_end for segment in segments], dtype=np.int32)
    return candidate_starts_array(available_slots, required_slots, ends)


def candidate_starts(
    available_slots: np.ndarray,
    *,
    required_slots: int,
    total_slots: int,
    segments: Sequence[SlotSegment] | None = None,
) -> tuple[int, ...]:
    if required_slots <= 0:
        raise ValueError("required_slots must be positive")
    if total_slots <= 0:
        raise ValueError("total_slots must be positive")

    free = np.asarray(available_slots, dtype=np.bool_)
    if free.ndim != 1:
        raise ValueError("available_slots must be a 1D array")
    if free.size != total_slots:
        raise ValueError("available_slots length must match total_slots")

    return tuple(
        int(candidate) for candidate in candidate_start_indices(free, required_slots, segments)
    )


def path_is_free(
    state: RuntimeState,
    path: PathRecord,
    *,
    service_slot_start: int,
    service_num_slots: int,
) -> bool:
    """Whether a lightpath and its guard slot fit at a start slot of the scenario."""
    occupied_start, occupied_end = occupied_slot_range(
        service_slot_start=service_slot_start,
        service_num_slots=service_num_slots,
        total_slots=state.config.num_start_slots,
        segments=state.config.start_segments,
    )
    if not path.link_ids:
        return True
    if state.config.core_switching is not None:
        starts = core_switching_starts(state, path, service_num_slots)
        return bool(np.any(starts == service_slot_start))
    link_indices = np.asarray(path.link_ids, dtype=np.intp)
    return bool(np.all(state.slot_allocation[link_indices, occupied_start:occupied_end] == -1))


def build_first_fit_allocation(
    state: RuntimeState,
    *,
    path: PathRecord,
    path_index: int,
    modulation_index: int,
    service_num_slots: int,
) -> Allocation:
    if state.config.core_switching is None:
        candidates = candidate_starts(
            available_slots_for_path(state, path),
            required_slots=service_num_slots,
            total_slots=state.config.num_start_slots,
            segments=state.config.start_segments,
        )
    else:
        candidates = tuple(core_switching_starts(state, path, service_num_slots).tolist())
    if not candidates:
        return Allocation.reject(Status.BLOCKED_RESOURCES)

    service_slot_start = candidates[0]
    occupied_start, occupied_end = occupied_slot_range(
        service_slot_start=service_slot_start,
        service_num_slots=service_num_slots,
        total_slots=state.config.num_start_slots,
        segments=state.config.start_segments,
    )
    return Allocation.accept(
        path_index=path_index,
        modulation_index=modulation_index,
        service_slot_start=service_slot_start,
        service_num_slots=service_num_slots,
        occupied_slot_start=occupied_start,
        occupied_slot_end_exclusive=occupied_end,
        cores=(
            None
            if state.num_cores == 1
            else core_path_at(state, path, service_slot_start, service_num_slots)
        ),
    )


# -- cores of a lightpath --------------------------------------------------------


def _fitting_cores(state: RuntimeState, path: PathRecord, required_slots: int) -> np.ndarray:
    """Core switching: whether a lightpath of ``required_slots`` slots fits, with its
    guard slot, in each core of each link of the path from each start slot; shape
    ``(links, cores, slots per core)``."""
    slots = state.config.num_spectrum_resources
    link_indices = np.asarray(path.link_ids, dtype=np.intp)
    occupied = (
        state.slot_allocation[link_indices, :].reshape(len(path.link_ids), state.num_cores, slots)
        != -1
    )
    # Occupied slots before each slot; a guard slot past the end of the grid is not needed.
    before = np.zeros((*occupied.shape[:2], slots + 1), dtype=np.int32)
    np.cumsum(occupied, axis=2, out=before[:, :, 1:])
    starts = np.arange(slots)
    ends = np.minimum(starts + required_slots + 1, slots)
    fits = before[:, :, ends] == before[:, :, starts]
    fits[:, :, slots - required_slots + 1 :] = False
    return fits


def core_switching_starts(state: RuntimeState, path: PathRecord, required_slots: int) -> np.ndarray:
    """Start slots, on the grid that all cores share, at which a lightpath fits in some
    core of every link of the path."""
    slots = state.config.num_spectrum_resources
    if required_slots > slots:
        return np.empty(0, dtype=np.int32)
    if not path.link_ids:
        return np.arange(slots - required_slots + 1, dtype=np.int32)
    fits = _fitting_cores(state, path, required_slots)
    return np.flatnonzero(fits.any(axis=1).all(axis=0)).astype(np.int32)


def core_paths_at(
    state: RuntimeState,
    path: PathRecord,
    starts: np.ndarray | Sequence[int],
    service_num_slots: int,
) -> np.ndarray:
    """Core of each link of ``path.link_ids`` for a lightpath at each of ``starts``, one
    row per start slot.

    With core continuity it is the core that holds the start slot, for every link. With
    core switching the core of every link is chosen independently among those in which the
    lightpath fits, by the rule ``ScenarioConfig.core_switching``, so a start slot stands
    for one of the ``cores ** links`` core paths and they are never enumerated:

    * ``"first_fit"``: the lowest index;
    * ``"least_crosstalk"``: the fewest lit slots of adjacent cores next to the slots of
      the lightpath, then the lowest index. With ``xt_loading="full"`` every adjacent core
      counts as lit, so it is the core with the fewest neighbours: the core path of the
      KSP-LNCP-FF heuristic of [Teng_2024_DeepreinforcementlearningbasedRMSCASpace].
    """
    config = state.config
    start_slots = np.asarray(starts, dtype=np.intp)
    links = len(path.link_ids)
    if config.core_switching is None:
        return np.repeat((start_slots // config.num_spectrum_resources)[:, None], links, axis=1)
    if links == 0:
        return np.zeros((start_slots.shape[0], 0), dtype=np.intp)
    fits = _fitting_cores(state, path, service_num_slots)[:, :, start_slots]
    if not fits.any(axis=1).all():
        raise ValueError("no core of some link has room for the lightpath at the given start slot")
    if config.core_switching == "first_fit":
        return np.argmax(fits, axis=1).T
    exposure = _lit_neighbour_slots(state, path, start_slots, service_num_slots)
    return np.argmin(np.where(fits, exposure, np.inf), axis=1).T


def core_path_at(
    state: RuntimeState, path: PathRecord, service_slot_start: int, service_num_slots: int
) -> tuple[int, ...]:
    """:func:`core_paths_at` for one start slot."""
    return tuple(core_paths_at(state, path, [service_slot_start], service_num_slots)[0].tolist())


def _lit_neighbour_slots(
    state: RuntimeState, path: PathRecord, starts: np.ndarray, service_num_slots: int
) -> np.ndarray:
    """Lit slots of the adjacent cores (weighted by the adjacency) next to a lightpath in
    each core of each link, shape ``(links, cores, starts)``."""
    fibre = state.config.resolved_multicore_fibre
    assert fibre is not None and state.slot_power is not None
    adjacency = np.array(fibre.layout.adjacency)
    slots = state.config.num_spectrum_resources
    link_indices = np.asarray(path.link_ids, dtype=np.intp)
    if state.config.xt_loading == "full":
        lit = np.ones((len(path.link_ids), state.num_cores, slots), dtype=np.bool_)
    else:
        lit = (
            state.slot_power[link_indices, :].reshape(len(path.link_ids), state.num_cores, slots)
            > 0.0
        )
    before = np.zeros((*lit.shape[:2], slots + 1), dtype=np.int32)
    np.cumsum(lit, axis=2, out=before[:, :, 1:])
    return adjacency @ (before[:, :, starts + service_num_slots] - before[:, :, starts])


__all__ = [
    "available_slots_for_path",
    "build_first_fit_allocation",
    "candidate_start_indices",
    "candidate_starts",
    "compute_required_slots",
    "core_path_at",
    "core_paths_at",
    "core_switching_starts",
    "occupied_slot_range",
    "path_is_free",
]

# References
# [Teng_2024_DeepreinforcementlearningbasedRMSCASpace] see config/multicore.py.
