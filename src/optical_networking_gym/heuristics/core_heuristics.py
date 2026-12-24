"""First-fit heuristics that choose the core of a multi-core fibre.

For every candidate path, and every modulation format from the most to the least
efficient, the heuristic goes through the free start slots of all the cores in an order of
preference and takes the first one that meets the QoT constraint, crosstalk included. The
order is given by ``search``:

``"core_first"``
    All the slots of the first core, then those of the next one. In index order, which
    goes from the outside of the fibre to its centre, it uses the cores with few neighbours
    first: with ``xt_loading="full"`` this is the KSP-LNCP-FF-CC heuristic of
    [Teng_2024_DeepreinforcementlearningbasedRMSCASpace]. With ``core_order="groups"`` it
    fills cores that are not adjacent before the others, the core prioritisation of
    [Klinkowski_2018_SurveyResourceAllocation], Sec. 6.7 (cores 1, 3, 5, then 2, 4, 6, then
    the centre).
``"spectrum_first"``
    The lowest slot in any core, then the next slot. It packs the spectrum, so lightpaths
    in adjacent cores overlap most.
``"least_crosstalk"``
    The slots with the least crosstalk from the lightpaths lit in the adjacent cores, i.e.
    with the fewest lit neighbours along the route, then the lowest slot: the best-effort
    crosstalk avoidance of the same survey.
``"opposite_ends"``
    Adjacent cores fill the band from opposite ends: the first group of non-adjacent cores
    from the lowest slot, the second one from the highest, and the third one from the
    middle, as the spectrum allocation of [LacerdaJr_2024_NewAlgorithmMitigate], Sec. 4.
    Neighbours only overlap when the band fills up, and no crosstalk has to be computed.

"Core first" and "spectrum first" are the two search orders that
[Klinkowski_2018_SurveyResourceAllocation], Sec. 6.6, distinguishes; studies often do not
say which one they use.

The QoT is evaluated lazily when the request analysis does not hold it
(``mask_mode=RESOURCE_ONLY``), which on a multi-core fibre is much faster than evaluating
every start slot of every core to build the action mask. Use it with
``enable_observation=False``, ``analysis_detail="resources"`` and
``modulations_to_consider`` equal to the number of formats; with fewer, only the most
efficient formats can be selected in that mask mode. With ``mask_mode=RESOURCE_AND_QOT``
the QoT of the analysis is reused; the decision is the same when all formats are
considered.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from optical_networking_gym.config.scenario import ScenarioConfig
from optical_networking_gym.contracts.enums import MaskMode
from optical_networking_gym.runtime.action_codec import encode_action

from .runtime_heuristics import (
    RuntimeHeuristicContext,
    build_runtime_heuristic_context,
    find_harmed_lightpaths,
)

if TYPE_CHECKING:
    from optical_networking_gym.envs.optical_env import OpticalEnv
    from optical_networking_gym.runtime.simulator import Simulator

# Values of ``search`` and named values of ``core_order`` (see the module docstring).
CORE_SEARCHES: tuple[str, ...] = (
    "core_first",
    "spectrum_first",
    "least_crosstalk",
    "opposite_ends",
)
CORE_ORDERS: tuple[str, ...] = ("index", "groups")
# Setup margin (dB) of the ``*_protected`` heuristics of dispatch.py.
PROTECTED_SETUP_MARGIN_DB = 1.0


def _core_groups(config: ScenarioConfig) -> tuple[tuple[int, ...], ...]:
    """Groups of cores that are not adjacent to each other (see ``CoreLayout.groups``)."""
    fibre = config.resolved_multicore_fibre
    return ((0,),) if fibre is None else fibre.layout.groups()


def _core_ranks(config: ScenarioConfig, core_order: str | Sequence[int]) -> np.ndarray:
    """Position of every core in the order of preference."""
    if isinstance(core_order, str):
        if core_order not in CORE_ORDERS:
            raise ValueError(
                f"core_order must be a permutation of the cores or one of: {', '.join(CORE_ORDERS)}"
            )
        groups = (
            _core_groups(config) if core_order == "groups" else (tuple(range(config.num_cores)),)
        )
        order = [core for group in groups for core in group]
    else:
        order = [int(core) for core in core_order]
        if sorted(order) != list(range(config.num_cores)):
            raise ValueError(
                f"core_order must hold every core from 0 to {config.num_cores - 1} once"
            )
    ranks = np.empty(config.num_cores, dtype=np.int64)
    ranks[order] = np.arange(config.num_cores)
    return ranks


def _ordered_starts(
    context: RuntimeHeuristicContext,
    path_index: int,
    modulation_offset: int,
    *,
    search: str,
    ranks: np.ndarray,
) -> np.ndarray:
    """Free start slots of a path and format, from the most to the least preferred."""
    config, analysis = context.config, context.analysis
    starts = np.flatnonzero(analysis.resource_valid_starts[path_index, modulation_offset]).astype(
        np.int32
    )
    if starts.size == 0:
        return starts
    cores, slots = np.divmod(starts, config.num_spectrum_resources)
    if search == "core_first":
        order = np.lexsort((slots, ranks[cores]))
    elif search == "spectrum_first":
        order = np.lexsort((ranks[cores], slots))
    elif search == "least_crosstalk":
        crosstalk = context.simulator.qot_engine.crosstalk_at_starts(
            context.state,
            path=analysis.paths[path_index],
            service_num_slots=int(
                analysis.required_slots_by_path_mod[path_index, modulation_offset]
            ),
            candidate_starts=starts,
            launch_power=context.simulator.qot_engine.launch_power_for(context.request),
        )
        order = np.lexsort((ranks[cores], slots, crosstalk))
    else:
        group_of_core = np.empty(config.num_cores, dtype=np.int64)
        for group, members in enumerate(_core_groups(config)):
            group_of_core[list(members)] = group
        required = int(analysis.required_slots_by_path_mod[path_index, modulation_offset])
        last_start = config.num_spectrum_resources - required
        # Slots away from the end of the band (or from its middle) the core fills first.
        distance = np.select(
            [group_of_core[cores] % 3 == 0, group_of_core[cores] % 3 == 1],
            [slots, last_start - slots],
            np.abs(2 * slots - last_start),
        )
        order = np.lexsort((slots, distance, ranks[cores]))
    return starts[order]


def _first_feasible_start(
    context: RuntimeHeuristicContext,
    path_index: int,
    modulation_offset: int,
    starts: np.ndarray,
    setup_margin_db: float,
) -> int | None:
    """First of ``starts`` that meets the QoT constraint with ``setup_margin_db`` to spare."""
    analysis = context.analysis
    if context.config.mask_mode is not MaskMode.RESOURCE_ONLY:
        feasible = analysis.qot_valid_starts[path_index, modulation_offset, starts]
        if setup_margin_db > 0.0 and context.config.qot_constraint != "DIST":
            feasible &= (
                analysis.osnr_margin_by_start[path_index, modulation_offset, starts]
                >= setup_margin_db
            )
        return int(starts[np.argmax(feasible)]) if feasible.any() else None
    engine = context.simulator.qot_engine
    return engine.first_feasible_start(
        state=context.state,
        service_id=context.request.service_id,
        path=analysis.paths[path_index],
        modulation=context.config.modulations[analysis.modulation_indices[modulation_offset]],
        service_num_slots=int(analysis.required_slots_by_path_mod[path_index, modulation_offset]),
        candidate_starts=starts,
        launch_power=engine.launch_power_for(context.request),
        extra_margin_db=setup_margin_db,
    )


def _without_harmful_starts(
    context: RuntimeHeuristicContext,
    path_index: int,
    modulation_offset: int,
    starts: np.ndarray,
    service_ids: Sequence[int],
) -> np.ndarray:
    """``starts`` without those at which the lightpath would push the GSNR of any of the
    established lightpaths ``service_ids`` below its limit."""
    analysis, engine = context.analysis, context.simulator.qot_engine
    for service_id in service_ids:
        if starts.size == 0:
            break
        harmful = engine.starts_harming(
            context.state,
            service_id,
            path=analysis.paths[path_index],
            modulation=context.config.modulations[analysis.modulation_indices[modulation_offset]],
            service_num_slots=int(
                analysis.required_slots_by_path_mod[path_index, modulation_offset]
            ),
            candidate_starts=starts,
            launch_power=engine.launch_power_for(context.request),
        )
        starts = starts[~harmful]
    return starts


def _lacks_resources(context: RuntimeHeuristicContext) -> bool:
    """Whether a request that cannot be served could be if its slots were free: some path
    can carry some format in an empty network, but none of them has free slots now."""
    analysis, engine = context.analysis, context.simulator.qot_engine
    carried = False
    for path_index, path in enumerate(analysis.paths):
        for modulation_offset, modulation_index in enumerate(analysis.modulation_indices):
            required = int(analysis.required_slots_by_path_mod[path_index, modulation_offset])
            if (
                required > context.config.num_spectrum_resources
                or not engine.feasible_in_empty_network(
                    path=path,
                    modulation=context.config.modulations[modulation_index],
                    service_num_slots=required,
                    launch_power=engine.launch_power_for(context.request),
                )
            ):
                continue
            if analysis.resource_valid_starts[path_index, modulation_offset].any():
                return False
            carried = True
    return carried


def select_core_first_fit_decision(
    source: OpticalEnv | Simulator | RuntimeHeuristicContext,
    *,
    search: str = "core_first",
    core_order: str | Sequence[int] = "index",
    setup_margin_db: float = 0.0,
    protect_established: bool = False,
    max_protection_checks: int = 50,
) -> tuple[int, bool, bool]:
    """Core-aware first fit (see the module docstring).

    Args:
        source: Environment, simulator or heuristic context.
        search: One of :data:`CORE_SEARCHES`.
        core_order: Order of preference of the cores: ``"index"`` (from the outside of the
            fibre to its centre), ``"groups"`` (cores without adjacent ones first), or a
            permutation of the core indices.
        setup_margin_db: GSNR margin a new lightpath must have on top of
            ``ScenarioConfig.margin``. The latter also applies to the established
            lightpaths; this one lets them lose some GSNR to later arrivals.
        protect_established: Skip the candidates that would push an established lightpath
            below its QoT limit, through crosstalk or NLI, as the studies with
            load-dependent crosstalk do (e.g. [Klinkowski_2020_MachineLearningAssisted]).
            By default they are allowed, and the simulator counts a disruption when
            ``measure_disruptions`` is set. Combine it with a ``setup_margin_db`` of 1 or
            2 dB: a first fit takes the most efficient format, often with hardly any
            margin, and such a lightpath then blocks most later arrivals around it.
        max_protection_checks: Candidates checked in full per request with
            ``protect_established``; the request is then rejected because of the QoT. It
            bounds the time of a request that finds fragile lightpaths everywhere (a check
            recomputes the QoT of all the lightpaths around the candidate, a few ms).

    Returns:
        ``(action, blocked_due_to_resources, blocked_due_to_qot)``. When no lightpath can be
        established the action is the rejection. The cause is the lack of resources if no
        path had free slots for the formats it could carry in an empty network, and the QoT
        otherwise, i.e. the interference and crosstalk of the established lightpaths (or a
        request that not even an empty network can carry).

    With core switching a start slot is a slot of the common grid and the core of every
    link follows from the scenario's rule, so ``core_order`` does not matter and
    ``"opposite_ends"`` is not available.
    """
    if search not in CORE_SEARCHES:
        raise ValueError(f"search must be one of: {', '.join(CORE_SEARCHES)}")
    context = build_runtime_heuristic_context(source)
    config, analysis = context.config, context.analysis
    if config.core_switching is not None and search == "opposite_ends":
        raise ValueError(
            'search="opposite_ends" needs core continuity: core switching chooses the core per link'
        )
    ranks = _core_ranks(config, core_order)
    checks = 0
    # Lightpaths that earlier candidates would have harmed. Most of the next candidates
    # would harm the same ones, so they are screened first, all start slots at once.
    fragile: list[int] = []

    for path_index in range(len(analysis.paths)):
        for modulation_offset in range(len(analysis.modulation_indices)):
            starts = _ordered_starts(
                context, path_index, modulation_offset, search=search, ranks=ranks
            )
            starts = _without_harmful_starts(
                context, path_index, modulation_offset, starts, fragile
            )
            while starts.size:
                start = _first_feasible_start(
                    context, path_index, modulation_offset, starts, setup_margin_db
                )
                if start is None:
                    break
                if protect_established:
                    if checks >= max_protection_checks:
                        return context.reject_action, False, True
                    checks += 1
                    harmed = find_harmed_lightpaths(
                        context,
                        path_index=path_index,
                        modulation_offset=modulation_offset,
                        initial_slot=start,
                    )
                    if harmed:
                        fragile.extend(harmed)
                        starts = starts[int(np.flatnonzero(starts == start)[0]) + 1 :]
                        starts = _without_harmful_starts(
                            context, path_index, modulation_offset, starts, harmed
                        )
                        continue
                action = encode_action(
                    config,
                    path_index=path_index,
                    modulation_offset=modulation_offset,
                    initial_slot=start,
                )
                return action, False, False
    lack_of_resources = _lacks_resources(context)
    return context.reject_action, lack_of_resources, not lack_of_resources


def select_core_first_fit_action(
    source: OpticalEnv | Simulator | RuntimeHeuristicContext,
    *,
    search: str = "core_first",
    core_order: str | Sequence[int] = "index",
    setup_margin_db: float = 0.0,
    protect_established: bool = False,
    max_protection_checks: int = 50,
) -> int:
    """Action of :func:`select_core_first_fit_decision`."""
    action, _, _ = select_core_first_fit_decision(
        source,
        search=search,
        core_order=core_order,
        setup_margin_db=setup_margin_db,
        protect_established=protect_established,
        max_protection_checks=max_protection_checks,
    )
    return action


__all__ = [
    "CORE_ORDERS",
    "CORE_SEARCHES",
    "PROTECTED_SETUP_MARGIN_DB",
    "select_core_first_fit_action",
    "select_core_first_fit_decision",
]

# The references are listed in config/multicore.py.
