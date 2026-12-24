"""Multi-core fibres: core layouts and the inter-core crosstalk of a fibre.

A weakly-coupled multi-core fibre (MCF) is described by its core layout, which says
which cores are adjacent, and by **one number**, the mean crosstalk between two
adjacent cores per kilometre at 1550 nm (``xt_db_per_km``). It is the number that data
sheets and measurements report, and coupled-power theory needs nothing else: the
coupling coefficient, bend radius, propagation constant and core pitch of the network
literature only serve to compute it (:func:`xt_db_per_km_from_geometry`).

Most of the disagreement between published values comes from the convention, not from
the physics. Here ``xt_db_per_km`` is always

* between **one pair of adjacent cores**, not the total over all the neighbours of a
  core (4.8 dB more with three neighbours, 7.8 dB with six);
* per **kilometre**, not per 100 km (20 dB more) or per span;
* the **mean** crosstalk, without an outage margin (``ScenarioConfig.xt_margin_db``).

:func:`xt_db_per_km_from_measurement` converts the other conventions. References are
listed at the end of the file; see ``docs/docs/multicore.md`` for the model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import numbers
from typing import NamedTuple

import numpy as np

# Wavelength (nm) at which ``xt_db_per_km`` is specified.
XT_REFERENCE_WAVELENGTH_NM = 1550.0

# Default crosstalk between adjacent cores. It is a mid-range value for allocation
# studies, not a claim about the best fibre: it is the value measured on the 4-core fibre
# of [Luis_2020_CrosstalkImpactPerformance] and close to that of the 7-core one of the same
# paper (-59.3 dB/km), and it lies in the range of network studies, -51 to -70 dB/km.
# At 1000 km a fully lit 7-core fibre then has -22.2 dB in the centre core and -25.2 dB
# in the outer ones, so the crosstalk matters without dominating the noise.
DEFAULT_XT_DB_PER_KM = -60.0

# Default wavelength slope of the crosstalk in dB/nm. Measured slopes range from 0.09 to
# 0.17: 0.117 and 0.129 [Hayashi_2013_MulticoreFiberHighcapacity], 0.107 and 0.17
# [Luis_2020_CrosstalkImpactPerformance], 0.113 [Yuan_2020_ExperimentalAnalysisVariations];
# 0.12 is in the middle of them. Over the C band the slope is worth about 4 dB, so it
# matters without other bands too.
DEFAULT_XT_SLOPE_DB_PER_NM = 0.12

# Two cores one pitch apart are adjacent; tolerance on that distance, in pitches.
_ADJACENCY_TOLERANCE = 1e-6


class SlotSegment(NamedTuple):
    """A contiguous part of a slot axis that a lightpath cannot leave, such as the grid
    of one core on the slot axis of a link."""

    slot_start: int
    num_slots: int

    @property
    def slot_end(self) -> int:
        """One past the last slot of the segment."""
        return self.slot_start + self.num_slots

    @property
    def slots(self) -> slice:
        """The segment as a slice of the slot axis."""
        return slice(self.slot_start, self.slot_end)


@dataclass(frozen=True, slots=True)
class CoreLayout:
    """Cores of a fibre and which of them are adjacent.

    Only adjacent cores exchange crosstalk, as in all the network studies this model
    follows (e.g. [Klinkowski_2020_MachineLearningAssisted]).

    **Index convention.** Cores are numbered from the outside of the fibre to its centre,
    counter-clockwise inside each ring, so the centre core is the *last* one, as in
    [Teng_2024_DeepreinforcementlearningbasedRMSCASpace]. In all the built-in layouts the
    number of neighbours then never decreases with the index, and a first fit in index
    order uses the most exposed core last. The opposite convention (centre core first,
    used by several simulators) makes a plain first fit start at the worst core.

    Attributes:
        name: Label, e.g. ``"hexagon7"``.
        adjacency: Symmetric matrix with a zero diagonal. ``adjacency[a][b]`` is the
            crosstalk between cores ``a`` and ``b`` relative to ``xt_db_per_km``: 1 for
            adjacent cores, 0 for the others. Other values describe a fibre with unequal
            pairs, e.g. with several core pitches.
        positions: Core centres in units of the core pitch, for figures (``None`` for a
            layout given by its matrix).
    """

    name: str
    adjacency: tuple[tuple[float, ...], ...]
    positions: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        try:
            matrix = np.array(self.adjacency, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("the core adjacency must be a square matrix of numbers") from error
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
            raise ValueError("the core adjacency must be a square matrix with at least one core")
        if not np.all(np.isfinite(matrix)) or np.any(matrix < 0.0):
            raise ValueError("the core adjacency must hold finite, non-negative weights")
        if not np.array_equal(matrix, matrix.T):
            raise ValueError("the core adjacency must be symmetric: crosstalk is reciprocal")
        if np.any(np.diagonal(matrix) != 0.0):
            raise ValueError("a core is not adjacent to itself: the diagonal must be zero")
        object.__setattr__(self, "adjacency", tuple(tuple(row) for row in matrix.tolist()))
        if self.positions is not None and len(self.positions) != matrix.shape[0]:
            raise ValueError("a core layout needs one position per core")

    def __str__(self) -> str:
        return self.name

    # -- construction -----------------------------------------------------

    @classmethod
    def from_positions(cls, name: str, positions: Sequence[tuple[float, float]]) -> CoreLayout:
        """Layout from the core centres, in units of the core pitch: two cores are
        adjacent when they are exactly one pitch apart."""
        points = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        distance = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        adjacency = (np.abs(distance - 1.0) < _ADJACENCY_TOLERANCE).astype(np.float64)
        return cls(
            name,
            tuple(map(tuple, adjacency.tolist())),
            tuple((float(x), float(y)) for x, y in points),
        )

    @classmethod
    def ring(cls, num_cores: int) -> CoreLayout:
        """``num_cores`` (at least 3) on a circle, each with two neighbours. It is the
        6-core fibre without a centre core and the one-ring 12-core fibre."""
        return cls.from_positions(f"ring{num_cores}", _ring_positions(num_cores))

    @classmethod
    def hexagonal(cls, num_cores: int) -> CoreLayout:
        """Cores on a hexagonal lattice: 7 (one ring), 12, 13 or 19 cores.

        The 13-core star adds the six cores at sqrt(3) pitches to the 7-core hexagon
        [Arpanaei_2024_UltrahighcapacityBandSpace], the 12-core one is the same without
        its centre, and the 19-core hexagon completes the second ring.
        """
        try:
            name, radius, has_centre = _HEXAGONAL_LAYOUTS[num_cores]
        except KeyError:
            available = ", ".join(map(str, sorted(_HEXAGONAL_LAYOUTS)))
            raise ValueError(
                f"no hexagonal layout with {num_cores} cores; available: {available}"
            ) from None
        lattice = [
            (column + 0.5 * row, 0.5 * math.sqrt(3.0) * row)
            for column in range(-2, 3)
            for row in range(-2, 3)
        ]
        cores = [
            point
            for point in lattice
            if math.hypot(*point) < radius + _ADJACENCY_TOLERANCE
            and (has_centre or math.hypot(*point) > 0.5)
        ]
        return cls.from_positions(name, sorted(cores, key=_outside_in))

    @classmethod
    def from_adjacency(
        cls, adjacency: Sequence[Sequence[float]] | np.ndarray, *, name: str = "custom"
    ) -> CoreLayout:
        """Layout from an explicit, optionally weighted, adjacency matrix."""
        return cls(name, adjacency)  # type: ignore[arg-type]  # normalised in __post_init__

    @classmethod
    def resolve(cls, layout: LayoutLike) -> CoreLayout:
        """A layout from a number of cores, a name of :data:`CORE_LAYOUTS` (or
        ``"ringN"``), an adjacency matrix, or a layout (returned as it is)."""
        if isinstance(layout, CoreLayout):
            return layout
        if isinstance(layout, numbers.Integral) and not isinstance(layout, bool):
            for candidate in CORE_LAYOUTS.values():
                if candidate.num_cores == layout:
                    return candidate
            available = ", ".join(str(candidate.num_cores) for candidate in CORE_LAYOUTS.values())
            raise ValueError(
                f"no built-in layout with {layout} cores (available: {available}); use CoreLayout.ring() "
                "or an adjacency matrix"
            )
        if isinstance(layout, str):
            if layout in CORE_LAYOUTS:
                return CORE_LAYOUTS[layout]
            if layout.startswith("ring") and layout[4:].isdecimal():
                return cls.ring(int(layout[4:]))
            raise ValueError(
                f"unknown core layout {layout!r}; available: {', '.join(CORE_LAYOUTS)}, ringN"
            )
        if isinstance(layout, (Sequence, np.ndarray)):
            return cls.from_adjacency(layout)  # type: ignore[arg-type]  # strings are handled above
        raise ValueError(f"cannot interpret {layout!r} as a core layout")

    # -- structure --------------------------------------------------------

    @property
    def num_cores(self) -> int:
        return len(self.adjacency)

    def neighbours(self, core: int) -> tuple[int, ...]:
        """Cores adjacent to ``core``, in increasing index."""
        return tuple(other for other, weight in enumerate(self.adjacency[core]) if weight > 0.0)

    @property
    def neighbour_counts(self) -> tuple[int, ...]:
        """Number of adjacent cores of every core."""
        return tuple(len(self.neighbours(core)) for core in range(self.num_cores))

    @property
    def neighbour_weights(self) -> tuple[float, ...]:
        """Sum of the weights of the adjacent cores of every core: its crosstalk with
        every neighbour lit, relative to that of one pair of cores."""
        return tuple(math.fsum(row) for row in self.adjacency)

    def groups(self) -> tuple[tuple[int, ...], ...]:
        """Cores in groups without adjacent cores, ordered by their lowest index.

        This is a colouring of the adjacency graph with the DSATUR algorithm, which finds
        the three groups of a hexagonal lattice: for the 7-core fibre, every second outer
        core, the other outer cores, and the centre. Filling one group before the next is
        the core prioritisation of [Klinkowski_2018_SurveyResourceAllocation], Sec. 6.7.
        """
        neighbours = [set(self.neighbours(core)) for core in range(self.num_cores)]
        colours: dict[int, int] = {}
        while len(colours) < self.num_cores:
            # The core with most colours among its neighbours, then with most neighbours.
            core = min(
                (core for core in range(self.num_cores) if core not in colours),
                key=lambda core: (
                    -len({colours[other] for other in neighbours[core] if other in colours}),
                    -len(neighbours[core]),
                    core,
                ),
            )
            used = {colours[other] for other in neighbours[core] if other in colours}
            colours[core] = next(colour for colour in range(self.num_cores) if colour not in used)
        groups: dict[int, list[int]] = {}
        for core in range(self.num_cores):
            groups.setdefault(colours[core], []).append(core)
        return tuple(sorted(map(tuple, groups.values())))


# A number of cores, a layout name, an adjacency matrix or a layout.
LayoutLike = int | str | CoreLayout | Sequence[Sequence[float]] | np.ndarray


def _ring_positions(num_cores: int) -> list[tuple[float, float]]:
    """Cores on a circle, one pitch (chord) apart, counter-clockwise."""
    if num_cores < 3:
        raise ValueError("a ring layout needs at least 3 cores")
    radius = 0.5 / math.sin(math.pi / num_cores)
    angles = [2.0 * math.pi * index / num_cores for index in range(num_cores)]
    return [(radius * math.cos(angle), radius * math.sin(angle)) for angle in angles]


def _outside_in(position: tuple[float, float]) -> tuple[float, float]:
    """Sorting key: from the outside of the fibre to its centre, then by angle."""
    x, y = position
    return -round(math.hypot(x, y), 6), round(math.atan2(y, x) % (2.0 * math.pi), 6)


# Name, radius in core pitches and presence of the centre core.
_HEXAGONAL_LAYOUTS = {
    7: ("hexagon7", 1.0, True),
    12: ("star12", math.sqrt(3.0), False),
    13: ("star13", math.sqrt(3.0), True),
    19: ("hexagon19", 2.0, True),
}

# Built-in layouts. The number of cores alone selects one, so there is one per number.
#
# The literature has two 12-core fibres: the 13-core star without its centre, drawn in
# Fig. 5(c) of [Teng_2024_DeepreinforcementlearningbasedRMSCASpace] (2 or 4 neighbours,
# read from the drawing, since the paper does not state them), and a single ring (2
# neighbours each), as in [Ravipudi_2023_ImpairmentFragmentationawareEnergyefficient].
# ``12`` is the first one; the second one is ``"ring12"``.
CORE_LAYOUTS: dict[str, CoreLayout] = {
    "single": CoreLayout.from_positions("single", [(0.0, 0.0)]),
    "triangle3": CoreLayout.from_positions("triangle3", _ring_positions(3)),
    "square4": CoreLayout.from_positions("square4", _ring_positions(4)),
    "hexagon7": CoreLayout.hexagonal(7),
    "star12": CoreLayout.hexagonal(12),
    "star13": CoreLayout.hexagonal(13),
    "hexagon19": CoreLayout.hexagonal(19),
}


@dataclass(frozen=True, slots=True)
class MultiCoreFibre:
    """A weakly-coupled multi-core fibre. Only the layout is required.

    All cores have the loss, dispersion and nonlinearity of the scenario's fibre and
    differ only in their neighbours. ``ScenarioConfig.multicore_fibre`` also accepts what
    ``layout`` accepts, or a name of :data:`MULTICORE_FIBRES`.

    Attributes:
        layout: Number of cores (1, 3, 4, 7, 12, 13, 19), name of a layout, adjacency
            matrix or :class:`CoreLayout`.
        xt_db_per_km: Mean crosstalk between **two adjacent cores** after one kilometre,
            in dB, at 1550 nm (see the module docstring for the conventions). ``None`` or
            ``-inf``: no crosstalk, i.e. a bundle of independent fibres.
        xt_slope_db_per_nm: Slope of the crosstalk in dB with the wavelength.
        fan_in_out_loss_db: Loss of one fan-in or fan-out device. Every span has one
            before and one after the fibre, since the cores are amplified separately.
        fan_in_out_xt_db: Mean crosstalk between two adjacent cores that the two devices
            of a span add together, in dB (``None``: none).
        name: Label (default: from the layout and the crosstalk).
    """

    layout: CoreLayout
    xt_db_per_km: float = DEFAULT_XT_DB_PER_KM
    xt_slope_db_per_nm: float = DEFAULT_XT_SLOPE_DB_PER_NM
    fan_in_out_loss_db: float = 0.0
    fan_in_out_xt_db: float | None = None
    name: str = ""

    def __init__(
        self,
        layout: LayoutLike,
        xt_db_per_km: float | None = DEFAULT_XT_DB_PER_KM,
        xt_slope_db_per_nm: float = DEFAULT_XT_SLOPE_DB_PER_NM,
        fan_in_out_loss_db: float = 0.0,
        fan_in_out_xt_db: float | None = None,
        name: str = "",
    ) -> None:
        # Written out because the parameters accept more types than the attributes hold.
        resolved = CoreLayout.resolve(layout)
        crosstalk = -math.inf if xt_db_per_km is None else float(xt_db_per_km)
        if math.isnan(crosstalk) or crosstalk >= 0.0:
            raise ValueError(
                "xt_db_per_km must be a negative number of dB per km (or None for no crosstalk)"
            )
        if not math.isfinite(xt_slope_db_per_nm):
            raise ValueError("xt_slope_db_per_nm must be finite")
        if not (math.isfinite(fan_in_out_loss_db) and fan_in_out_loss_db >= 0.0):
            raise ValueError("fan_in_out_loss_db must be finite and non-negative")
        if fan_in_out_xt_db is not None and not (
            math.isfinite(fan_in_out_xt_db) and fan_in_out_xt_db < 0.0
        ):
            raise ValueError("fan_in_out_xt_db must be finite and negative (or None)")
        if resolved.num_cores == 1 and (fan_in_out_loss_db > 0.0 or fan_in_out_xt_db is not None):
            raise ValueError("a single-core fibre needs no fan-in/fan-out devices")
        for attribute, value in (
            ("layout", resolved),
            ("xt_db_per_km", crosstalk),
            ("xt_slope_db_per_nm", float(xt_slope_db_per_nm)),
            ("fan_in_out_loss_db", float(fan_in_out_loss_db)),
            ("fan_in_out_xt_db", fan_in_out_xt_db),
            ("name", name),
        ):
            object.__setattr__(self, attribute, value)

    def __str__(self) -> str:
        if self.name:
            return self.name
        if not self.has_crosstalk:
            return f"{self.layout.name}_noxt"
        return f"{self.layout.name}_{self.xt_db_per_km:g}dB"

    @classmethod
    def resolve(cls, fibre: FibreLike) -> MultiCoreFibre:
        """A fibre from a name of :data:`MULTICORE_FIBRES`, a layout in any form that
        :meth:`CoreLayout.resolve` accepts, or a fibre (returned as it is)."""
        if isinstance(fibre, MultiCoreFibre):
            return fibre
        if isinstance(fibre, str) and fibre in MULTICORE_FIBRES:
            return MULTICORE_FIBRES[fibre]
        try:
            return cls(fibre)
        except ValueError as error:
            if isinstance(fibre, str):
                raise ValueError(f"{error}; or a fibre: {', '.join(MULTICORE_FIBRES)}") from None
            raise

    @property
    def num_cores(self) -> int:
        return self.layout.num_cores

    @property
    def has_crosstalk(self) -> bool:
        """Whether adjacent cores exchange any crosstalk."""
        return any(self.layout.neighbour_counts) and (
            self.xt_db_per_km > -math.inf or self.fan_in_out_xt_db is not None
        )

    def crosstalk_db(
        self,
        length_km: float,
        *,
        lit_neighbours: float = 1.0,
        wavelength_nm: float = XT_REFERENCE_WAVELENGTH_NM,
    ) -> float:
        """Mean crosstalk (dB) of the fibre after ``length_km`` with ``lit_neighbours``
        fully lit adjacent cores, without the fan-in/fan-out devices.

        It is ``10 log10(K h L)``, the linear form of the coupled-power theory. Use it to
        check a parameter against a data sheet: ``fibre.crosstalk_db(100, lit_neighbours=6)``
        is the total crosstalk of the centre core of a 7-core fibre after 100 km.
        """
        if length_km <= 0.0 or lit_neighbours <= 0.0:
            return -math.inf
        slope = self.xt_slope_db_per_nm * (wavelength_nm - XT_REFERENCE_WAVELENGTH_NM)
        return self.xt_db_per_km + slope + 10.0 * math.log10(length_km * lit_neighbours)


# Anything ``MultiCoreFibre.resolve`` accepts.
FibreLike = LayoutLike | MultiCoreFibre


# -- conversion of published numbers ------------------------------------------


def xt_db_per_km_from_measurement(
    xt_db: float, length_km: float, *, lit_neighbours: float = 1.0
) -> float:
    """``xt_db_per_km`` from a crosstalk measured or quoted for ``length_km``.

    ``lit_neighbours`` is the number of cores the value adds up: 1 for a value per pair of
    adjacent cores, 6 for the total crosstalk of the centre of a 7-core fibre. For example
    ``-48 dB/100 km`` per pair is ``xt_db_per_km_from_measurement(-48, 100)`` = -68 dB/km.
    """
    if length_km <= 0.0 or lit_neighbours <= 0.0:
        raise ValueError("length_km and lit_neighbours must be positive")
    return xt_db - 10.0 * math.log10(length_km * lit_neighbours)


def xt_db_per_km_from_geometry(
    *,
    coupling_coefficient: float,
    bend_radius_m: float,
    core_pitch_m: float,
    propagation_constant: float | None = None,
    refractive_index: float = 1.44,
    wavelength_nm: float = XT_REFERENCE_WAVELENGTH_NM,
) -> float:
    """``xt_db_per_km`` from the parameters most network papers list.

    The mean power coupling between two adjacent, identical cores is

        ``h = 2 kappa^2 R / (beta Lambda)``    [1/m]

    ([Koshiba_2012_AnalyticalExpression]; [Hayashi_2013_MulticoreFiberHighcapacity],
    Eq. (3.12); [Teng_2024_DeepreinforcementlearningbasedRMSCASpace], Eq. (3)), with the
    mode-coupling coefficient ``kappa`` (1/m), the bend radius ``R``, the propagation
    constant ``beta`` (1/m) and the core pitch ``Lambda``. The factor 2 is already in
    ``h``: several papers add a second one to the exponent of the saturating crosstalk
    formula, which doubles the crosstalk (3 dB). It holds for bend radii below about a
    metre, i.e. on a spool, and overestimates the crosstalk of a nearly straight fibre.

    ``propagation_constant`` defaults to ``2 pi n / lambda``. The refractive index is
    therefore in the *denominator* of ``h``; one paper prints it in the numerator, which
    adds 3.2 dB. Network papers often use ``beta`` = 4e6 1/m, 1.6 dB more crosstalk than
    silica gives (5.8e6 1/m); pass it to reproduce them.
    """
    for name, value in (
        ("coupling_coefficient", coupling_coefficient),
        ("bend_radius_m", bend_radius_m),
        ("core_pitch_m", core_pitch_m),
        ("refractive_index", refractive_index),
        ("wavelength_nm", wavelength_nm),
    ):
        if not value > 0.0:
            raise ValueError(f"{name} must be positive")
    beta = propagation_constant
    if beta is None:
        beta = 2.0 * math.pi * refractive_index / (wavelength_nm * 1e-9)
    elif not beta > 0.0:
        raise ValueError("propagation_constant must be positive")
    power_coupling = 2.0 * coupling_coefficient**2 * bend_radius_m / (beta * core_pitch_m)
    return 10.0 * math.log10(power_coupling * 1e3)


# -- fibre presets --------------------------------------------------------------


def _presets(*fibres: MultiCoreFibre) -> dict[str, MultiCoreFibre]:
    return {fibre.name: fibre for fibre in fibres}


# Named fibres. The first group holds measured fibres. The second one holds the parameter
# sets of network studies, to reproduce them: those studies ignore the wavelength, so
# their slope is 0. Every value is the mean per pair of adjacent cores and per km at
# 1550 nm; the comment says how it was obtained from the source. The loss of the measured
# fibres is not part of the preset (set ``default_attenuation_db_per_km``).
MULTICORE_FIBRES: dict[str, MultiCoreFibre] = _presets(
    # -- measured fibres --
    # -60 dB/km at 1550 nm and -52 dB/km at 1625 nm (published); 0.21 dB/km, 125 um
    # cladding [Luis_2020_CrosstalkImpactPerformance], Table I.
    MultiCoreFibre(4, -60.0, 8.0 / 75.0, name="luis_2020_4core"),
    # -42 dB per pair after a 53.7 km span and 0.17 dB/nm (published), same paper, Sec. III.
    MultiCoreFibre(7, xt_db_per_km_from_measurement(-42.0, 53.7), 0.17, name="luis_2020_7core"),
    # Mean over the pairs of cores after 6.99 km: -61.3 dB at 1550 nm, -52.5 dB at 1625 nm
    # (published); 0.168 dB/km [Hayashi_2013_MulticoreFiberHighcapacity], Table 5.2 (MCF-F).
    MultiCoreFibre(
        7, xt_db_per_km_from_measurement(-61.3, 6.99), 8.8 / 75.0, name="hayashi_2013_7core"
    ),
    # -48 dB/100 km (published; the paper does not say whether it is per pair or total, so
    # this may be 3 dB too much); 0.161 dB/km; generic slope [Wang_2026_FourCoreFiber].
    MultiCoreFibre(4, xt_db_per_km_from_measurement(-48.0, 100.0), name="wang_2026_4core"),
    # -- parameter sets of network studies --
    # Derived from kappa, R and the pitch of Table 3 of
    # [Teng_2024_DeepreinforcementlearningbasedRMSCASpace]. The paper does not state
    # beta; 4e6 1/m is the value of [Zhang_2025_DiscreteSoftActorCritic], which uses the
    # same environments (and misprints the sign of its exponent).
    *(
        MultiCoreFibre(
            cores,
            xt_db_per_km_from_geometry(
                coupling_coefficient=kappa,
                bend_radius_m=radius,
                core_pitch_m=pitch,
                propagation_constant=4e6,
            ),
            0.0,
            name=f"teng_2024_{cores}core",
        )
        for cores, kappa, radius, pitch in (
            (3, 6e-4, 50e-3, 45e-6),
            (7, 1e-3, 55e-3, 40e-6),
            (12, 1e-3, 65e-3, 35e-6),
        )
    ),
    # Three of the published reference levels of [Klinkowski_2020_MachineLearningAssisted],
    # Table II. The paper adds a margin of 8 dB: set ``xt_margin_db=8``.
    MultiCoreFibre(7, -61.0, 0.0, name="klinkowski_2020_7core_low"),
    MultiCoreFibre(7, -57.0, 0.0, name="klinkowski_2020_7core_medium"),
    MultiCoreFibre(7, -51.0, 0.0, name="klinkowski_2020_7core_high"),
    # Derived from kappa = 4e-4 1/m, R = 50 mm, beta = 4e6 1/m and a pitch of 40 um, the
    # set of [Brasileiro_2019_SurveyCrosstalkRouting] and
    # [Behera_2023_ImpairmentawareRoutingModulation], Table 4.
    MultiCoreFibre(
        7,
        xt_db_per_km_from_geometry(
            coupling_coefficient=4e-4,
            bend_radius_m=50e-3,
            core_pitch_m=40e-6,
            propagation_constant=4e6,
        ),
        0.0,
        name="brasileiro_2019_7core",
    ),
    # h = 6.4e-9 1/m (published) [LacerdaJr_2024_NewAlgorithmMitigate], Table 4.
    MultiCoreFibre(7, 10.0 * math.log10(6.4e-6), 0.0, name="lacerda_2024_7core"),
    # -25 dB (measured fibre) and -40 dB (future fibre) per pair and 50 km span
    # (published) [Rottondi_2019_CrosstalkAwareCore], Sec. III.
    MultiCoreFibre(
        19, xt_db_per_km_from_measurement(-25.0, 50.0), 0.0, name="rottondi_2019_19core"
    ),
    MultiCoreFibre(
        19, xt_db_per_km_from_measurement(-40.0, 50.0), 0.0, name="rottondi_2019_19core_future"
    ),
    # Read by eye from Fig. 4(a) of [Arpanaei_2024_UltrahighcapacityBandSpace] at 1550 nm
    # (trench-assisted fibres, trench width over core radius 1.5), good to about 1 dB. The
    # closed form of the paper cannot be evaluated: it does not give the index difference.
    MultiCoreFibre(4, -82.5, 0.0, name="arpanaei_2024_4core"),
    MultiCoreFibre(7, -115.5, 0.0, name="arpanaei_2024_7core"),
    MultiCoreFibre(13, -70.0, 0.0, name="arpanaei_2024_13core"),
    MultiCoreFibre(19, -49.0, 0.0, name="arpanaei_2024_19core"),
)


__all__ = [
    "CORE_LAYOUTS",
    "CoreLayout",
    "DEFAULT_XT_DB_PER_KM",
    "DEFAULT_XT_SLOPE_DB_PER_NM",
    "FibreLike",
    "LayoutLike",
    "MULTICORE_FIBRES",
    "MultiCoreFibre",
    "SlotSegment",
    "XT_REFERENCE_WAVELENGTH_NM",
    "xt_db_per_km_from_geometry",
    "xt_db_per_km_from_measurement",
]

# References
# [Arpanaei_2024_UltrahighcapacityBandSpace] F. Arpanaei, M. R. Zefreh, C. Natalino, et
#     al., "Ultra-High-Capacity Band and Space Division Multiplexing Backbone EONs:
#     Multi-Core versus Multi-Fiber," J. Opt. Commun. Netw., vol. 16, no. 12,
#     pp. H66-H78, 2024, doi: 10.1364/JOCN.533086.
# [Behera_2023_ImpairmentawareRoutingModulation] S. Behera, G. Savva, K. Manousakis, and
#     G. Ellinas, "Impairment-Aware Routing, Modulation, Spectrum, and Core Allocation
#     with Bit Loading in Spectrally-Spatially Flexible Optical Networks," J. Opt. Commun.
#     Netw., vol. 15, no. 6, pp. 318-332, 2023, doi: 10.1364/JOCN.482708.
# [Brasileiro_2019_SurveyCrosstalkRouting] I. Brasileiro, L. Costa, and A. Drummond, "A
#     survey on Crosstalk and Routing, Modulation Selection, Core and Spectrum Allocation
#     in Elastic Optical Networks," arXiv:1907.08538, 2019.
# [Hayashi_2013_MulticoreFiberHighcapacity] T. Hayashi, "Multi-Core Fiber for High-Capacity
#     Spatially-Multiplexed Transmission," doctoral thesis, Hokkaido University, 2013,
#     doi: 10.14943/doctoral.k11075.
# [Klinkowski_2018_SurveyResourceAllocation] M. Klinkowski, P. Lechowicz, and K. Walkowiak,
#     "Survey of Resource Allocation Schemes and Algorithms in Spectrally-Spatially Flexible
#     Optical Networking," Opt. Switch. Netw., vol. 27, pp. 58-78, 2018,
#     doi: 10.1016/j.osn.2017.08.003.
# [Klinkowski_2020_MachineLearningAssisted] M. Klinkowski, P. Ksieniewicz, M. Jaworski,
#     G. Zalewski, and K. Walkowiak, "Machine Learning Assisted Optimization of Dynamic
#     Crosstalk-Aware Spectrally-Spatially Flexible Optical Networks," J. Lightw. Technol.,
#     vol. 38, no. 7, pp. 1625-1635, 2020, doi: 10.1109/JLT.2020.2967087.
# [Koshiba_2012_AnalyticalExpression] M. Koshiba, K. Saitoh, K. Takenaga, and S. Matsuo,
#     "Analytical Expression of Average Power-Coupling Coefficients for Estimating
#     Intercore Crosstalk in Multicore Fibers," IEEE Photon. J., vol. 4, no. 5,
#     pp. 1987-1995, 2012, doi: 10.1109/JPHOT.2012.2221085.
# [LacerdaJr_2024_NewAlgorithmMitigate] J. C. Lacerda Jr., A. G. Morais, A. V. T. Cartaxo,
#     and A. C. B. Soares, "A New Algorithm to Mitigate Fragmentation and Crosstalk in
#     Multi-Core Elastic Optical Networks," Photonics, vol. 11, no. 6, p. 504, 2024,
#     doi: 10.3390/photonics11060504.
# [Luis_2020_CrosstalkImpactPerformance] R. S. Luis, G. Rademacher, B. J. Puttnam,
#     D. Semrau, R. I. Killey, P. Bayvel, Y. Awaji, and H. Furukawa, "Crosstalk Impact on the
#     Performance of Wideband Multicore-Fiber Transmission Systems," IEEE J. Sel. Topics
#     Quantum Electron., vol. 26, no. 4, art. 4400609, 2020, doi: 10.1109/JSTQE.2020.2975662.
# [Ravipudi_2023_ImpairmentFragmentationawareEnergyefficient] J. L. Ravipudi and
#     M. Brandt-Pearce, "Impairment- and Fragmentation-Aware, Energy-Efficient Dynamic
#     RMSCA for SDM-EONs," J. Opt. Commun. Netw., vol. 15, no. 9, p. D10, 2023,
#     doi: 10.1364/JOCN.486874.
# [Rottondi_2019_CrosstalkAwareCore] C. Rottondi, P. Martelli, P. Boffi, L. Barletta, and
#     M. Tornatore, "Crosstalk-Aware Core and Spectrum Assignment in a Multicore Optical
#     Link With Flexible Grid," IEEE Trans. Commun., vol. 67, no. 3, pp. 2144-2156, 2019,
#     doi: 10.1109/TCOMM.2018.2881697.
# [Teng_2024_DeepreinforcementlearningbasedRMSCASpace] Y. Teng, C. Natalino, H. Li, et al.,
#     "Deep-Reinforcement-Learning-Based RMSCA for Space Division Multiplexing Networks with
#     Multi-Core Fibers [Invited Tutorial]," J. Opt. Commun. Netw., vol. 16, no. 7,
#     pp. C76-C87, 2024, doi: 10.1364/JOCN.518685.
# [Wang_2026_FourCoreFiber] Yu Wang, Yanze Wang, S. Zhang, et al., "Record capacity-distance
#     product achieved in weakly coupled 4-core fiber transmission with integrated
#     amplification for next-generation submarine systems [Invited]," Chin. Opt. Lett.,
#     vol. 24, no. 7, art. 070006, 2026, doi: 10.3788/COL202624.070006.
# [Yuan_2020_ExperimentalAnalysisVariations] H. Yuan, A. Ottino, Y. Xu, et al.,
#     "Experimental Analysis on Variations and Accuracy of Crosstalk in Trench-Assisted
#     Multi-core Fibers," arXiv:2008.08034, 2020.
# [Zhang_2025_DiscreteSoftActorCritic] X. Zhang, Q. Tian, X. Xin, et al., "Discrete Soft
#     Actor-Critic Algorithm With Heuristic-Based Action Mapping for RMSCA in MCF-EONs,"
#     J. Lightw. Technol., vol. 43, no. 24, pp. 10849-10862, 2025,
#     doi: 10.1109/JLT.2025.3617511.
