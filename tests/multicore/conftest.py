"""Shared helpers of the multi-core tests: a small network whose lightpaths are placed by
hand, core by core."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from optical_networking_gym import (
    ActiveService,
    Modulation,
    PathRecord,
    QoTEngine,
    QoTRequest,
    RuntimeState,
    ScenarioConfig,
    ServiceRequest,
    TopologyModel,
)

QPSK = Modulation("QPSK", 2_000.0, 2, minimum_osnr=6.72, inband_xt=-17.0)
QAM16 = Modulation("16QAM", 500.0, 4, minimum_osnr=13.24, inband_xt=-23.0)
QAM64 = Modulation("64QAM", 125.0, 6, minimum_osnr=19.01, inband_xt=-29.0)


class Network:
    """A line of nodes with the runtime state and the QoT engine of a scenario."""

    def __init__(self, topology: TopologyModel, config: ScenarioConfig) -> None:
        self.topology = topology
        self.config = config
        self.engine = QoTEngine(config, topology)
        self.state = RuntimeState(config, topology)

    def path(self, *links: int) -> PathRecord:
        """Route over consecutive links (all of them by default)."""
        return self.topology.path_from_link_ids(links or tuple(range(self.topology.link_count)))

    def candidate(
        self,
        core: int = 0,
        slot: int = 0,
        width: int = 4,
        *,
        path: PathRecord | None = None,
        modulation: Modulation = QPSK,
        service_id: int = 0,
        power_dbm: float | None = None,
        cores: Sequence[int] | None = None,
    ) -> QoTRequest:
        """A candidate in slot ``slot`` of core ``core``, or of core ``cores[k]`` of the
        ``k``-th link with core switching."""
        route = self.path() if path is None else path
        request = ServiceRequest(
            request_index=service_id,
            service_id=service_id,
            source_id=route.node_indices[0],
            destination_id=route.node_indices[-1],
            bit_rate=100,
            arrival_time=0.0,
            holding_time=1.0 + service_id,
            launch_power_dbm=power_dbm,
        )
        start = slot if self.config.core_switching else self.config.slot_index(core, slot)
        return self.engine.build_candidate(
            request, route, modulation, start, width, cores=None if cores is None else tuple(cores)
        )

    def add(
        self, core: int = 0, slot: int = 0, width: int = 4, *, service_id: int, **options
    ) -> ActiveService:
        """Establish a lightpath and store its QoT (see :meth:`candidate`)."""
        candidate = self.candidate(core, slot, width, service_id=service_id, **options)
        result = self.engine.evaluate_candidate(self.state, candidate)
        service = self.state.apply_provision(
            request=candidate.request,
            path=candidate.path,
            service_slot_start=candidate.service_slot_start,
            service_num_slots=width,
            occupied_slot_start=candidate.service_slot_start,
            occupied_slot_end_exclusive=self.config.occupied_slot_end(
                candidate.service_slot_start, width
            ),
            modulation=candidate.modulation,
            center_frequency=candidate.center_frequency,
            bandwidth=candidate.bandwidth,
            launch_power=candidate.launch_power,
            cores=candidate.cores,
        )
        self.state.apply_qot_updates(
            {
                service_id: {
                    "osnr": result.osnr,
                    "ase": result.ase,
                    "nli": result.nli,
                    "xt_db": result.xt_db,
                }
            }
        )
        return service

    def light(
        self, cores: Sequence[int], *, path: PathRecord | None = None, first_id: int = 1000
    ) -> None:
        """One lightpath over the whole band of each of ``cores``."""
        for index, core in enumerate(cores):
            self.add(
                core, 0, self.config.num_spectrum_resources, service_id=first_id + index, path=path
            )

    def xt(self, core: int = 0, slot: int = 0, width: int = 4, **options) -> float:
        """Crosstalk of a candidate over its power (linear)."""
        return 10.0 ** (
            self.engine.candidate_xt_db(self.state, self.candidate(core, slot, width, **options))
            / 10.0
        )

    def gsnr(self, core: int = 0, slot: int = 0, width: int = 4, **options) -> float:
        """GSNR of a candidate (dB)."""
        return self.engine.evaluate_candidate(
            self.state, self.candidate(core, slot, width, **options)
        ).osnr


@pytest.fixture
def make_network(tmp_path: Path) -> Callable[..., Network]:
    """Factory of :class:`Network`. ``links_km`` are the lengths of the consecutive links;
    the crosstalk does not depend on the wavelength unless the fibre says so."""

    def make(
        multicore_fibre: object = None,
        *,
        links_km: Sequence[float] = (100.0,),
        span_km: float = 100.0,
        slots: int = 40,
        **options: object,
    ) -> Network:
        file = tmp_path / "line.txt"
        lines = [f"{len(links_km) + 1}", f"{len(links_km)}"]
        lines += [f"{index} {index + 1} {length}" for index, length in enumerate(links_km, start=1)]
        file.write_text("\n".join(lines))
        fields: dict[str, object] = {
            "scenario_id": "line",
            "topology_id": "line",
            "k_paths": 1,
            "num_spectrum_resources": slots,
            "max_span_length_km": span_km,
            "modulations": (QPSK, QAM16, QAM64),
            "multicore_fibre": multicore_fibre,
        }
        fields.update(options)
        config = ScenarioConfig(**fields)  # type: ignore[arg-type]
        topology = TopologyModel.from_file(
            file, topology_id="line", k_paths=1, max_span_length_km=span_km
        )
        assert np.allclose(topology.link_lengths_km, links_km)
        return Network(topology, config)

    return make
