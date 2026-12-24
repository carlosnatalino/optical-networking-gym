"""Band plans: the transmission bands of a multi-band system on one slot grid.

All bands share one uniform slot grid, so the frequency of a slot stays an affine
function of its index (``frequency_start + slot * slot_bandwidth``) whatever the
number of bands. The slots between two bands are *guard gaps*: they exist on the
grid, but no lightpath can use them. A lightpath, including its trailing guard
slot, lies entirely inside one band, and the end of a band behaves like the end
of a single-band grid: a lightpath that ends at the last slot of a band needs no
guard slot (see :meth:`BandPlan.occupied_slot_end`).

The constructors give the plans most used in the literature; each one documents
where its widths and guard bands come from. References are listed at the end of
the file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math

import numpy as np

# Amplifier noise figures (dB) used by the C+L+S network studies of
# [Arpanaei_2025_SynergizingHyperAccelerated], [Teng_2025_DRLAssistedQoTAware]
# and [Etezadi_2026_FragmentationQoTAware]. A more conservative set, 5.5/6/7 dB
# for C/L/S, is used by [Ferrari_2020_AssessmentAchievableThroughput]; set it
# with ``BandPlan.with_noise_figures``.
DEFAULT_NOISE_FIGURE_DB: dict[str, float] = {"L": 5.0, "C": 4.5, "S": 6.0}

# Average launch powers (dBm per 75 GHz channel, 80 km spans) of the optimised
# C+L and C+L+S line systems of [Correia_2023_CLSBandOpticalNetwork], usable as
# offsets from a 0 dBm launch power through ``BandPlan.with_launch_power``.
CORREIA_LAUNCH_POWER_DBM_C_L: dict[str, float] = {"L": 0.3, "C": 0.6}
CORREIA_LAUNCH_POWER_DBM_C_L_S: dict[str, float] = {"L": -0.7, "C": -0.6, "S": 3.0}

_THZ = 1e12
# Tolerance (in slots) for band edges to count as aligned with the slot grid.
_EDGE_TOLERANCE_SLOTS = 1e-6


@dataclass(frozen=True, slots=True)
class Band:
    """One transmission band: a contiguous block of slots with its amplifiers.

    Attributes:
        name: Unique label, e.g. ``"C"``.
        slot_start: First slot of the band on the plan's grid.
        num_slots: Number of slots.
        noise_figure_db: Noise figure of the band's amplifiers for a span at its
            nominal condition. A span whose own noise figure deviates from the
            scenario's ``default_noise_figure_db`` (inventory, aging) shifts the
            noise figure of every band by the same deviation. ``None`` uses the
            noise figure of the span itself.
        launch_power_offset_db: Offset from the launch power of the request at
            the centre of the band.
        launch_power_tilt_db_per_thz: Slope of the launch power over the band,
            ``P(f) = P + offset + tilt * (f - f_band_centre)``, the definition
            of [Correia_2021_PowerControlStrategies].
    """

    name: str
    slot_start: int
    num_slots: int
    noise_figure_db: float | None = None
    launch_power_offset_db: float = 0.0
    launch_power_tilt_db_per_thz: float = 0.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a band needs a non-empty name")
        if self.slot_start < 0:
            raise ValueError(f"band {self.name!r}: slot_start must be non-negative")
        if self.num_slots <= 0:
            raise ValueError(f"band {self.name!r}: num_slots must be positive")
        if self.noise_figure_db is not None and not (
            math.isfinite(self.noise_figure_db) and self.noise_figure_db > 0.0
        ):
            raise ValueError(f"band {self.name!r}: noise_figure_db must be finite and positive")
        if not math.isfinite(self.launch_power_offset_db):
            raise ValueError(f"band {self.name!r}: launch_power_offset_db must be finite")
        if not math.isfinite(self.launch_power_tilt_db_per_thz):
            raise ValueError(f"band {self.name!r}: launch_power_tilt_db_per_thz must be finite")

    @property
    def slot_end(self) -> int:
        """One past the last slot of the band."""
        return self.slot_start + self.num_slots

    @property
    def slots(self) -> slice:
        """The band as a slice of the slot axis."""
        return slice(self.slot_start, self.slot_end)


@dataclass(frozen=True, slots=True)
class BandPlan:
    """Bands of a system, in increasing frequency, on one uniform slot grid.

    The grid starts at the first slot of the lowest band and ends at the last
    slot of the highest one, so its two ends are band edges too.

    Attributes:
        name: Label, also used in scenario ids.
        bands: The bands, sorted by frequency and not overlapping.
        frequency_start: Lower edge of slot 0 (Hz).
        slot_bandwidth: Slot width (Hz).
    """

    name: str
    bands: tuple[Band, ...]
    frequency_start: float
    slot_bandwidth: float = 12.5e9

    def __post_init__(self) -> None:
        object.__setattr__(self, "bands", tuple(self.bands))
        if not self.name:
            raise ValueError("a band plan needs a non-empty name")
        if not self.bands:
            raise ValueError("a band plan needs at least one band")
        if self.slot_bandwidth <= 0.0:
            raise ValueError("slot_bandwidth must be positive")
        if self.frequency_start <= 0.0:
            raise ValueError("frequency_start must be positive")
        names = [band.name for band in self.bands]
        if len(set(names)) != len(names):
            raise ValueError(f"band names must be unique, got {names}")
        if self.bands[0].slot_start != 0:
            raise ValueError("the first band must start at slot 0")
        for lower, upper in zip(self.bands, self.bands[1:]):
            if upper.slot_start < lower.slot_end:
                raise ValueError(
                    f"bands {lower.name!r} and {upper.name!r} overlap or are not sorted by frequency"
                )

    def __str__(self) -> str:
        return self.name

    # -- construction -----------------------------------------------------

    @classmethod
    def from_frequencies(
        cls,
        name: str,
        edges_thz: Mapping[str, tuple[float, float]],
        *,
        slot_bandwidth: float = 12.5e9,
        noise_figure_db: Mapping[str, float] | None = None,
    ) -> BandPlan:
        """Plan from the ``(lower, upper)`` edges of each band in THz.

        Every edge must fall on the slot grid that starts at the lowest edge.
        """
        if not edges_thz:
            raise ValueError("a band plan needs at least one band")
        ordered = sorted(edges_thz.items(), key=lambda item: item[1][0])
        origin = ordered[0][1][0]
        figures = {} if noise_figure_db is None else dict(noise_figure_db)
        _reject_unknown_bands(figures, edges_thz)

        def slot_of(edge_thz: float) -> int:
            position = (edge_thz - origin) * _THZ / slot_bandwidth
            slot = round(position)
            if abs(position - slot) > _EDGE_TOLERANCE_SLOTS:
                raise ValueError(
                    f"band edge {edge_thz} THz is not on the {slot_bandwidth / 1e9:g} GHz grid "
                    f"that starts at {origin} THz"
                )
            return slot

        return cls(
            name=name,
            bands=tuple(
                Band(
                    name=band_name,
                    slot_start=slot_of(lower),
                    num_slots=slot_of(upper) - slot_of(lower),
                    noise_figure_db=figures.get(band_name),
                )
                for band_name, (lower, upper) in ordered
            ),
            frequency_start=origin * _THZ,
            slot_bandwidth=slot_bandwidth,
        )

    @classmethod
    def c(cls, *, slot_bandwidth: float = 12.5e9) -> BandPlan:
        """C band only: 4.8 THz, 191.3-196.1 THz (the C band of :meth:`c_l`)."""
        return cls._standard("C", _STANDARD_EDGES_THZ, ("C",), slot_bandwidth)

    @classmethod
    def c_l(cls, *, slot_bandwidth: float = 12.5e9) -> BandPlan:
        """C+L with 4.8 THz per band and a 500 GHz guard band.

        The widths and the guard band are those of
        [Correia_2023_CLSBandOpticalNetwork] (64 channels x 75 GHz per band).
        The paper does not give the absolute edges; the bands are placed so that
        the C band covers the usual 191.3-196.1 THz.
        """
        return cls._standard("C+L", _STANDARD_EDGES_THZ, ("L", "C"), slot_bandwidth)

    @classmethod
    def c_l_s(cls, *, slot_bandwidth: float = 12.5e9) -> BandPlan:
        """C+L+S with 4.8 THz per band and 500 GHz guard bands (15.4 THz in
        total), same source and placement as :meth:`c_l`."""
        return cls._standard("C+L+S", _STANDARD_EDGES_THZ, ("L", "C", "S"), slot_bandwidth)

    @classmethod
    def c_l_s_wide(cls, *, slot_bandwidth: float = 12.5e9) -> BandPlan:
        """C+L+S with 6 (L) + 6 (C) + 8 THz (S) and 400 GHz guard bands.

        Widths and guard bands of [Arpanaei_2025_SynergizingHyperAccelerated],
        [Teng_2025_DRLAssistedQoTAware] and
        [Etezadi_2026_FragmentationQoTAware] (268 channels x 75 GHz). The papers
        do not give the absolute edges; the plan starts at 184.5 THz, the lower
        edge of the L band in [Jiang_2024_OptimizationLongHaul], which keeps the
        S band below its ITU edge of 205.48 THz. The plan spans 20.8 THz, more
        than the peak shift of the Raman gain, so models based on a triangular
        Raman gain do not apply to it.
        """
        return cls._standard("C+L+S wide", _WIDE_EDGES_THZ, ("L", "C", "S"), slot_bandwidth)

    @classmethod
    def _standard(
        cls,
        name: str,
        edges_thz: Mapping[str, tuple[float, float]],
        bands: Sequence[str],
        slot_bandwidth: float,
    ) -> BandPlan:
        return cls.from_frequencies(
            name,
            {band: edges_thz[band] for band in bands},
            slot_bandwidth=slot_bandwidth,
            noise_figure_db={band: DEFAULT_NOISE_FIGURE_DB[band] for band in bands},
        )

    def with_noise_figures(self, noise_figure_db: Mapping[str, float | None]) -> BandPlan:
        """A copy with the noise figure (dB) of the given bands replaced."""
        _reject_unknown_bands(noise_figure_db, self.band_names)
        return replace(
            self,
            bands=tuple(
                replace(band, noise_figure_db=noise_figure_db.get(band.name, band.noise_figure_db))
                for band in self.bands
            ),
        )

    def with_launch_power(
        self,
        offsets_db: Mapping[str, float] | None = None,
        tilts_db_per_thz: Mapping[str, float] | None = None,
    ) -> BandPlan:
        """A copy with the launch-power offset and/or tilt of the given bands
        replaced (see :class:`Band`)."""
        offsets = {} if offsets_db is None else dict(offsets_db)
        tilts = {} if tilts_db_per_thz is None else dict(tilts_db_per_thz)
        _reject_unknown_bands(offsets, self.band_names)
        _reject_unknown_bands(tilts, self.band_names)
        return replace(
            self,
            bands=tuple(
                replace(
                    band,
                    launch_power_offset_db=offsets.get(band.name, band.launch_power_offset_db),
                    launch_power_tilt_db_per_thz=tilts.get(band.name, band.launch_power_tilt_db_per_thz),
                )
                for band in self.bands
            ),
        )

    # -- grid -------------------------------------------------------------

    @property
    def num_slots(self) -> int:
        """Slots of the whole grid, guard gaps included."""
        return self.bands[-1].slot_end

    @property
    def num_usable_slots(self) -> int:
        """Slots a lightpath can use, i.e. without the guard gaps."""
        return sum(band.num_slots for band in self.bands)

    @property
    def frequency_end(self) -> float:
        """Upper edge of the last slot (Hz)."""
        return self.frequency_start + self.num_slots * self.slot_bandwidth

    @property
    def band_names(self) -> tuple[str, ...]:
        """Band names in increasing frequency."""
        return tuple(band.name for band in self.bands)

    def band(self, name: str) -> Band:
        """The band called ``name``."""
        for band in self.bands:
            if band.name == name:
                return band
        raise ValueError(f"unknown band {name!r}; the plan has {', '.join(self.band_names)}")

    def band_edges(self, name: str) -> tuple[float, float]:
        """Lower and upper frequency (Hz) of a band."""
        band = self.band(name)
        return (
            self.frequency_start + band.slot_start * self.slot_bandwidth,
            self.frequency_start + band.slot_end * self.slot_bandwidth,
        )

    def band_centre(self, name: str) -> float:
        """Centre frequency (Hz) of a band."""
        lower, upper = self.band_edges(name)
        return 0.5 * (lower + upper)

    def band_index_at(self, slot: int) -> int | None:
        """Index in :attr:`bands` of the band that holds ``slot`` (``None`` for a
        guard gap or a slot outside the grid)."""
        for index, band in enumerate(self.bands):
            if band.slot_start <= slot < band.slot_end:
                return index
        return None

    def contains_block(self, slot_start: int, slot_end_exclusive: int) -> bool:
        """Whether a block of slots lies entirely inside one band."""
        index = self.band_index_at(slot_start)
        return index is not None and slot_start < slot_end_exclusive <= self.bands[index].slot_end

    def occupied_slot_end(self, service_slot_start: int, service_num_slots: int) -> int:
        """End (exclusive) of the slots reserved by a lightpath: one guard slot
        after it, unless the lightpath ends at the last slot of its band."""
        end = service_slot_start + service_num_slots
        index = self.band_index_at(service_slot_start)
        if index is not None and end < self.bands[index].slot_end:
            return end + 1
        return end

    def usable_mask(self) -> np.ndarray:
        """Boolean array over the grid, ``False`` in the guard gaps."""
        mask = np.zeros(self.num_slots, dtype=np.bool_)
        for band in self.bands:
            mask[band.slots] = True
        return mask


def _reject_unknown_bands(names: Mapping[str, object], known: Mapping[str, object] | Sequence[str]) -> None:
    unknown = [name for name in names if name not in known]
    if unknown:
        raise ValueError(f"unknown band(s) {', '.join(map(repr, unknown))}; the plan has {', '.join(known)}")


# Band edges in THz (see the docstrings of ``BandPlan.c_l`` and ``c_l_s_wide``).
_STANDARD_EDGES_THZ: dict[str, tuple[float, float]] = {
    "L": (186.0, 190.8),
    "C": (191.3, 196.1),
    "S": (196.6, 201.4),
}
_WIDE_EDGES_THZ: dict[str, tuple[float, float]] = {
    "L": (184.5, 190.5),
    "C": (190.9, 196.9),
    "S": (197.3, 205.3),
}


__all__ = [
    "Band",
    "BandPlan",
    "CORREIA_LAUNCH_POWER_DBM_C_L",
    "CORREIA_LAUNCH_POWER_DBM_C_L_S",
    "DEFAULT_NOISE_FIGURE_DB",
]

# References
# [Arpanaei_2025_SynergizingHyperAccelerated] F. Arpanaei, M. Ranjbar Zefreh, Y. Jiang,
#     P. Poggiolini, et al., "Synergizing Hyper-Accelerated Power Optimization and
#     Wavelength-Dependent QoT-Aware Cross-Layer Design in Next-Generation Multi-Band
#     EONs," IEEE J. Sel. Areas Commun., vol. 43, no. 5, pp. 1840-1855, 2025,
#     doi: 10.1109/JSAC.2025.3543528.
# [Correia_2021_PowerControlStrategies] B. Correia, R. Sadeghi, E. Virgillito, A. Napoli,
#     N. Costa, J. Pedro, and V. Curri, "Power control strategies and network performance
#     assessment for C+L+S multiband optical transport," J. Opt. Commun. Netw., vol. 13,
#     no. 7, pp. 147-157, 2021, doi: 10.1364/JOCN.419293.
# [Correia_2023_CLSBandOpticalNetwork] B. Correia, R. Sadeghi, A. Napoli, N. Costa,
#     J. Pedro, and V. Curri, "C+L+S-Band Optical Network Design Exploiting Amplifier Site
#     Upgrade Strategies," in Proc. Int. Conf. Optical Network Design and Modeling
#     (ONDM), 2023.
# [Etezadi_2026_FragmentationQoTAware] E. Etezadi, F. Arpanaei, C. Natalino, E. Agrell,
#     P. Monti, and M. Furdek, "Fragmentation- and QoT-Aware RBMSA With Spectrum
#     Defragmentation in Dynamic Multi-Band Elastic Optical Networks," IEEE Trans. Netw.
#     Serv. Manag., vol. 23, pp. 5425-5436, 2026, doi: 10.1109/TNSM.2026.3702377.
# [Ferrari_2020_AssessmentAchievableThroughput] A. Ferrari, A. Napoli, J. K. Fischer,
#     N. Costa, A. D'Amico, J. Pedro, et al., "Assessment on the Achievable Throughput of
#     Multi-band ITU-T G.652.D Fiber Transmission Systems," J. Lightw. Technol., 2020,
#     doi: 10.1109/JLT.2020.2989620.
# [Jiang_2024_OptimizationLongHaul] Y. Jiang, J. Sarkis, A. Nespola, F. Forghieri,
#     S. Piciaccia, A. Tanzi, et al., "Optimization of Long-Haul C+L+S Systems by Means of
#     a Closed Form EGN Model," IEEE Photon. Technol. Lett., vol. 36, no. 18,
#     pp. 1129-1132, 2024, doi: 10.1109/LPT.2024.3445727.
# [Teng_2025_DRLAssistedQoTAware] Y. Teng, C. Natalino, F. Arpanaei, H. Li,
#     A. Sanchez-Macian, P. Monti, et al., "DRL-Assisted QoT-Aware Service Provisioning in
#     Multi-Band Elastic Optical Networks," J. Lightw. Technol., vol. 43, no. 19,
#     pp. 9090-9101, 2025, doi: 10.1109/JLT.2025.3601402.
