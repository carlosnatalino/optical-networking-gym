from __future__ import annotations

from dataclasses import dataclass
import math

from .modulation import Modulation
from .traffic import ServiceRequest
from optical_networking_gym.network.topology import PathRecord


@dataclass(frozen=True, slots=True)
class QoTRequest:
    """A candidate lightpath. ``cores`` is the core of each link of ``path.link_ids``
    with core switching; ``None`` otherwise, since the start slot then tells the core."""

    request: ServiceRequest
    path: PathRecord
    modulation: Modulation
    service_slot_start: int
    service_num_slots: int
    center_frequency: float
    bandwidth: float
    launch_power: float
    cores: tuple[int, ...] | None = None

    @property
    def service_id(self) -> int:
        return self.request.service_id


@dataclass(frozen=True, slots=True)
class QoTResult:
    osnr: float
    ase: float
    nli: float
    meets_threshold: bool
    # Inter-core crosstalk over the signal power (dB), -inf without crosstalk.
    xt_db: float = -math.inf


@dataclass(frozen=True, slots=True)
class ServiceQoTUpdate:
    service_id: int
    osnr: float
    ase: float
    nli: float
    # Inter-core crosstalk (dB), and how far it is below the threshold of the format if
    # the scenario has one (``ScenarioConfig.xt_constraint``; +inf otherwise).
    xt_db: float = -math.inf
    xt_margin_db: float = math.inf

    def to_mapping(self) -> dict[str, float]:
        return {"osnr": self.osnr, "ase": self.ase, "nli": self.nli, "xt_db": self.xt_db}
