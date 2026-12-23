"""GSNR versus frequency of a fully loaded multi-band line.

Evaluates every channel of a 75 GHz grid over ``N`` identical spans, for the C,
C+L and C+L+S band plans, with the multi-band QoT model and all bands lit
(``link_loading="full"``). Each row of the CSV holds the GSNR of one channel, its
ASE and NLI parts, and the ISRS gain of the span at its frequency::

    python examples/multiband/gsnr_profile.py --spans 10 --span-length 80

A figure is saved next to the CSV when matplotlib is installed.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from optical_networking_gym import BandPlan, RuntimeState, ScenarioConfig, TopologyModel, get_modulations
from optical_networking_gym.config.band_plan import (
    CORREIA_LAUNCH_POWER_DBM_C_L,
    CORREIA_LAUNCH_POWER_DBM_C_L_S,
)
from optical_networking_gym.network.topology import Link, PathRecord, Span
from optical_networking_gym.optical.multiband_engine import MultibandQoTEngine

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CHANNEL_SPACING = 75e9

PLANS = {
    "c": BandPlan.c,
    "c_l": BandPlan.c_l,
    "c_l_s": BandPlan.c_l_s,
    "c_l_s_wide": BandPlan.c_l_s_wide,
}
# Average launch power per band of an optimised line (dBm), used as offsets.
OPTIMISED_LAUNCH_POWER_DBM = {
    "c": {},
    "c_l": CORREIA_LAUNCH_POWER_DBM_C_L,
    "c_l_s": CORREIA_LAUNCH_POWER_DBM_C_L_S,
    "c_l_s_wide": CORREIA_LAUNCH_POWER_DBM_C_L_S,
}


def line_topology(spans: int, span_length_km: float, attenuation_db_per_km: float) -> TopologyModel:
    """Two nodes joined by one link of identical spans."""
    span = Span(
        length_km=span_length_km, attenuation_db_per_km=attenuation_db_per_km, noise_figure_db=4.5
    )
    length = spans * span_length_km
    link = Link(0, "A", "B", 0, 1, length, (span,) * spans)
    path = PathRecord(0, 0, ("A", "B"), (0, 1), (0,), 1, length)
    return TopologyModel(
        topology_id="line",
        node_names=("A", "B"),
        links=(link,),
        paths=(path,),
        path_index_by_endpoints={("A", "B"): (path,), ("B", "A"): (path,)},
        node_index_by_name={"A": 0, "B": 1},
        link_id_by_endpoints={("A", "B"): 0},
        link_lengths_km=np.array([length]),
    )


def compute_profile(
    plan_name: str,
    *,
    spans: int = 10,
    span_length_km: float = 80.0,
    attenuation_db_per_km: float = 0.2,
    launch_power_dbm: float = 0.0,
    optimised_power: bool = False,
    correction: str = "gn",
    modulation_name: str = "16QAM",
) -> list[dict[str, float | int | str]]:
    """One row per channel of the fully loaded line.

    ``launch_power_dbm`` is the power of a 75 GHz channel. ``optimised_power``
    adds the per-band launch powers of [Correia_2023_CLSBandOpticalNetwork] (see
    ``config/band_plan.py``) to it.
    """
    plan = PLANS[plan_name]()
    if optimised_power:
        plan = plan.with_launch_power(OPTIMISED_LAUNCH_POWER_DBM[plan_name])
    modulation = get_modulations(modulation_name)[0]
    config = ScenarioConfig(
        scenario_id=f"gsnr_profile_{plan_name}",
        topology_id="line",
        k_paths=1,
        num_spectrum_resources=plan.num_slots,
        band_plan=plan,
        link_loading="full",
        loading_channel_bandwidth=CHANNEL_SPACING,
        launch_power_dbm=launch_power_dbm,
        launch_power_reference_bandwidth=CHANNEL_SPACING,
        nli_interferer_psd="actual",
        nli_modulation_correction=correction,
        modulations=(modulation,),
    )
    topology = line_topology(spans, span_length_km, attenuation_db_per_km)
    engine = MultibandQoTEngine(config, topology)
    state = RuntimeState(config, topology)
    path = topology.paths[0]

    link = engine.link_state(state, 0)
    line = engine.line
    nodes = line.node_start + line.node_spacing * np.arange(line.n_nodes)
    isrs_gain_db = -10.0 * np.log10(link.profile[0, 0])  # gain of the span due to ISRS

    slots = round(CHANNEL_SPACING / plan.slot_bandwidth)
    rows: list[dict[str, float | int | str]] = []
    for band in plan.bands:
        for start in range(band.slot_start, band.slot_end - slots + 1, slots):
            frequency = plan.frequency_start + plan.slot_bandwidth * (start + slots / 2)
            power = engine.channel_launch_power(engine._launch_power, start, slots)
            noise = engine.noise_breakdown(
                state,
                path=path,
                service_id=0,
                center_frequency=frequency,
                bandwidth=CHANNEL_SPACING,
                launch_power=power,
                modulation=modulation,
            )
            rows.append(
                {
                    "plan": plan.name,
                    "band": band.name,
                    "frequency_thz": round(frequency / 1e12, 6),
                    "spans": spans,
                    "launch_power_dbm": 10.0 * math.log10(power * 1e3),
                    "isrs_gain_db": float(np.interp(frequency, nodes, isrs_gain_db)),
                    "gsnr_db": noise.gsnr_db,
                    "snr_ase_db": -10.0 * math.log10(float(np.sum(noise.link_ase_nsr))),
                    "snr_nli_db": -10.0 * math.log10(float(np.sum(noise.link_nli_nsr))),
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


def plot(rows: list[dict[str, float | int | str]], path: Path) -> Path | None:
    """GSNR, ASE and NLI versus frequency, one panel per plan (``None`` without
    matplotlib)."""
    try:
        import matplotlib
    except ImportError:
        return None
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plans = list(dict.fromkeys(str(row["plan"]) for row in rows))
    figure, axes = plt.subplots(
        1, len(plans), sharey=True, figsize=(4.2 * len(plans), 3.6), squeeze=False, layout="constrained"
    )
    series = (("gsnr_db", "GSNR", "#1b1b1b"), ("snr_ase_db", "ASE only", "#2a78d6"), ("snr_nli_db", "NLI only", "#eb6834"))
    for axis, plan in zip(axes[0], plans):
        selected = [row for row in rows if row["plan"] == plan]
        for key, label, colour in series:
            for index, band in enumerate(dict.fromkeys(str(row["band"]) for row in selected)):
                points = [row for row in selected if row["band"] == band]
                axis.plot(
                    [float(row["frequency_thz"]) for row in points],
                    [float(row[key]) for row in points],
                    color=colour,
                    linewidth=2,
                    label=label if index == 0 else None,
                )
        axis.set_title(plan)
        axis.set_xlabel("Frequency [THz]")
        axis.grid(color="#dddddd", linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("SNR [dB]")
    axes[0][-1].legend(frameon=False)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plans", nargs="+", choices=sorted(PLANS), default=["c", "c_l", "c_l_s"])
    parser.add_argument("--spans", type=int, default=10)
    parser.add_argument("--span-length", type=float, default=80.0, help="km")
    parser.add_argument("--attenuation", type=float, default=0.2, help="dB/km at 1550 nm")
    parser.add_argument("--launch-power", type=float, default=0.0, help="dBm per 75 GHz channel")
    parser.add_argument("--optimised-power", action="store_true", help="per-band powers of Correia et al. (2023)")
    parser.add_argument("--correction", choices=("gn", "cfm2"), default="gn")
    parser.add_argument("--modulation", default="16QAM", help="format of the channel under test (cfm2 only)")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "gsnr_profile.csv")
    args = parser.parse_args(argv)

    rows = [
        row
        for plan_name in args.plans
        for row in compute_profile(
            plan_name,
            spans=args.spans,
            span_length_km=args.span_length,
            attenuation_db_per_km=args.attenuation,
            launch_power_dbm=args.launch_power,
            optimised_power=args.optimised_power,
            correction=args.correction,
            modulation_name=args.modulation,
        )
    ]
    path = write_csv(rows, args.output)
    print(f"{'plan':<12}{'band':<6}{'min':>8}{'mean':>8}{'max':>8}  GSNR [dB]")
    for plan in dict.fromkeys(row["plan"] for row in rows):
        for band in dict.fromkeys(row["band"] for row in rows if row["plan"] == plan):
            values = [float(row["gsnr_db"]) for row in rows if row["plan"] == plan and row["band"] == band]
            print(f"{plan:<12}{band:<6}{min(values):8.2f}{np.mean(values):8.2f}{max(values):8.2f}")
    print(f"Profile saved to {path}")
    figure = plot(rows, path.with_suffix(".png"))
    if figure is not None:
        print(f"Figure saved to {figure}")
    return path


if __name__ == "__main__":
    main()
