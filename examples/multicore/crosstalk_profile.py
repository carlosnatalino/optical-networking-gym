"""Crosstalk and GSNR of a multi-core line versus its length.

For every fibre, every type of core (cores with the same number of neighbours, e.g. the
outer cores and the centre of a 7-core fibre) and every number of lit neighbours, the script
gives the inter-core crosstalk and the GSNR of a channel in the middle of the band. All the
channels of its own core are lit, and so are those of its lit neighbours::

    python examples/multicore/crosstalk_profile.py --fibres 4 7 hayashi_2013_7core 19 \\
        --max-spans 60

A fibre is a number of cores or a name of ``optical_networking_gym.MULTICORE_FIBRES``. A
figure is saved next to the CSV when matplotlib is installed.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
import math
from pathlib import Path

import numpy as np

from optical_networking_gym import (
    MultiCoreFibre,
    QoTEngine,
    RuntimeState,
    ScenarioConfig,
    ServiceRequest,
    TopologyModel,
    get_modulations,
)
from optical_networking_gym.network.topology import Link, PathRecord, Span

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SLOTS = 320
CHANNEL_SLOTS = 6  # 75 GHz, followed by a guard slot


def line_topology(spans: int, span_length_km: float, attenuation_db_per_km: float) -> TopologyModel:
    """Two nodes joined by one link of identical spans."""
    span = Span(
        length_km=span_length_km, attenuation_db_per_km=attenuation_db_per_km, noise_figure_db=4.5
    )
    length = spans * span_length_km
    path = PathRecord(0, 0, ("A", "B"), (0, 1), (0,), 1, length)
    return TopologyModel(
        topology_id="line",
        node_names=("A", "B"),
        links=(Link(0, "A", "B", 0, 1, length, (span,) * spans),),
        paths=(path,),
        path_index_by_endpoints={("A", "B"): (path,), ("B", "A"): (path,)},
        node_index_by_name={"A": 0, "B": 1},
        link_id_by_endpoints={("A", "B"): 0},
        link_lengths_km=np.array([length]),
    )


def core_types(fibre: MultiCoreFibre) -> dict[int, int]:
    """First core with each number of neighbours."""
    types: dict[int, int] = {}
    for core, count in enumerate(fibre.layout.neighbour_counts):
        types.setdefault(count, core)
    return types


def compute_profile(
    fibre: MultiCoreFibre,
    spans: int,
    *,
    span_length_km: float = 80.0,
    attenuation_db_per_km: float = 0.2,
    launch_power_dbm: float = 0.0,
    xt_margin_db: float = 0.0,
) -> list[dict[str, float | int | str]]:
    """One row per type of core and number of lit neighbours for a line of ``spans`` spans."""
    modulation = get_modulations("QPSK")[0]
    config = ScenarioConfig(
        scenario_id="crosstalk_profile",
        topology_id="line",
        k_paths=1,
        num_spectrum_resources=SLOTS,
        launch_power_dbm=launch_power_dbm,
        nli_include_interferers=True,
        nli_modulation_correction="gn",
        multicore_fibre=fibre,
        xt_margin_db=xt_margin_db,
        modulations=(modulation,),
    )
    topology = line_topology(spans, span_length_km, attenuation_db_per_km)
    engine = QoTEngine(config, topology)
    path = topology.paths[0]
    grid = range(0, SLOTS - CHANNEL_SLOTS + 1, CHANNEL_SLOTS + 1)
    probe_slot = grid[len(grid) // 2]

    def light(state: RuntimeState, core: int, skip: int | None = None) -> None:
        for slot in grid:
            if slot == skip:
                continue
            service_id = config.slot_index(core, slot)
            request = ServiceRequest(service_id, service_id, 0, 1, 100, 0.0, 1.0)
            candidate = engine.build_candidate(request, path, modulation, service_id, CHANNEL_SLOTS)
            state.apply_provision(
                request=request,
                path=path,
                service_slot_start=service_id,
                service_num_slots=CHANNEL_SLOTS,
                modulation=modulation,
                center_frequency=candidate.center_frequency,
                bandwidth=candidate.bandwidth,
                launch_power=candidate.launch_power,
            )

    rows: list[dict[str, float | int | str]] = []
    for neighbours, core in core_types(fibre).items():
        state = RuntimeState(config, topology)
        light(state, core, skip=probe_slot)
        gsnr_without = None
        for lit in range(neighbours + 1):
            if lit:
                light(state, fibre.layout.neighbours(core)[lit - 1])
            summary = engine.summarize_candidate_at(
                state=state,
                service_id=-1,
                path=path,
                modulation=modulation,
                service_slot_start=config.slot_index(core, probe_slot),
                service_num_slots=CHANNEL_SLOTS,
            )
            gsnr_without = summary.osnr if gsnr_without is None else gsnr_without
            rows.append(
                {
                    "fibre": str(fibre),
                    "cores": fibre.num_cores,
                    "xt_db_per_km": fibre.xt_db_per_km,
                    "core": core,
                    "neighbours": neighbours,
                    "lit_neighbours": lit,
                    "distance_km": spans * span_length_km,
                    "crosstalk_db": summary.xt_db,
                    "gsnr_db": summary.osnr,
                    "gsnr_without_crosstalk_db": gsnr_without,
                }
            )
    return rows


def write_csv(rows: list[dict[str, float | int | str]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


# Series colours of a palette that is safe for colour-blind readers.
_COLOURS = ("#257de0", "#f47230", "#00b894")
_INK, _MUTED, _GRID = "#191919", "#666666", "#e4e4e4"


def plot(rows: list[dict[str, float | int | str]], path: Path) -> Path | None:
    """Crosstalk (top) and GSNR (bottom) versus distance with every neighbour lit, one
    column per fibre and one line per type of core (``None`` without matplotlib)."""
    try:
        import matplotlib
    except ImportError:
        return None
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fibres = list(dict.fromkeys(str(row["fibre"]) for row in rows))
    figure, axes = plt.subplots(
        2,
        len(fibres),
        sharex=True,
        sharey="row",
        figsize=(3.4 * len(fibres), 5.6),
        squeeze=False,
        layout="constrained",
    )
    for column, fibre in enumerate(fibres):
        selected = [row for row in rows if row["fibre"] == fibre]
        kinds = sorted({int(row["neighbours"]) for row in selected})
        for index, neighbours in enumerate(kinds[:3]):
            points = [
                row for row in selected if row["neighbours"] == row["lit_neighbours"] == neighbours
            ]
            distance = [float(row["distance_km"]) for row in points]
            for axis, key in ((axes[0][column], "crosstalk_db"), (axes[1][column], "gsnr_db")):
                axis.plot(
                    distance,
                    [float(row[key]) for row in points],
                    color=_COLOURS[index],
                    linewidth=2,
                    solid_capstyle="round",
                    label=f"{neighbours} lit neighbours",
                )
        axes[1][column].plot(
            distance,
            [float(row["gsnr_without_crosstalk_db"]) for row in points],
            color=_MUTED,
            linewidth=1.5,
            dashes=(4, 2.7),
            label="no crosstalk",
        )
        axes[0][column].set_title(f"{fibre}\n{selected[0]['cores']} cores", fontsize=10, color=_INK)
        axes[1][column].set_xlabel("Distance [km]", color=_MUTED)
        axes[1][column].legend(frameon=False, fontsize=8, labelcolor=_INK)
    for axis in axes.flat:
        axis.grid(color=_GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=_MUTED)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color(_GRID)
    axes[0][0].set_ylabel("Crosstalk [dB]", color=_MUTED)
    axes[1][0].set_ylabel("GSNR [dB]", color=_MUTED)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--fibres", nargs="+", default=["4", "7", "hayashi_2013_7core", "19"])
    parser.add_argument("--max-spans", type=int, default=40)
    parser.add_argument("--span-length", type=float, default=80.0, help="km")
    parser.add_argument("--attenuation", type=float, default=0.2, help="dB/km")
    parser.add_argument("--launch-power", type=float, default=0.0, help="dBm per channel of 75 GHz")
    parser.add_argument(
        "--xt-margin", type=float, default=0.0, help="dB on top of the mean crosstalk"
    )
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "crosstalk_profile.csv")
    args = parser.parse_args(argv)

    fibres = [
        MultiCoreFibre.resolve(int(name) if name.isdecimal() else name) for name in args.fibres
    ]
    rows = [
        row
        for fibre in fibres
        for spans in range(1, args.max_spans + 1)
        for row in compute_profile(
            fibre,
            spans,
            span_length_km=args.span_length,
            attenuation_db_per_km=args.attenuation,
            launch_power_dbm=args.launch_power,
            xt_margin_db=args.xt_margin,
        )
    ]
    path = write_csv(rows, args.output)
    longest = args.max_spans * args.span_length
    print(f"Every neighbour lit, {longest:g} km")
    print(f"{'fibre':<30}{'neighbours':>11}{'crosstalk':>11}{'GSNR':>8}{'penalty':>9}  [dB]")
    for row in rows:
        if row["distance_km"] == longest and row["neighbours"] == row["lit_neighbours"]:
            penalty = float(row["gsnr_without_crosstalk_db"]) - float(row["gsnr_db"])
            crosstalk = float(row["crosstalk_db"])
            shown = "none" if math.isinf(crosstalk) else f"{crosstalk:.2f}"
            print(
                f"{row['fibre']:<30}{row['neighbours']:>11}{shown:>11}{row['gsnr_db']:>8.2f}{penalty:>9.2f}"
            )
    print(f"Profile saved to {path}")
    figure = plot(rows, path.with_suffix(".png"))
    if figure is not None:
        print(f"Figure saved to {figure}")
    return path


if __name__ == "__main__":
    main()
