from __future__ import annotations

import csv
from pathlib import Path
import runpy

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GSNR_PROFILE_PATH = PROJECT_ROOT / "examples" / "multiband" / "gsnr_profile.py"
LOAD_SWEEP_PATH = PROJECT_ROOT / "examples" / "multiband" / "load_sweep.py"
KERNEL_BENCHMARK_PATH = PROJECT_ROOT / "examples" / "multiband" / "kernel_benchmark.py"


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_gsnr_profile(tmp_path: Path) -> None:
    module = runpy.run_path(str(GSNR_PROFILE_PATH))
    output = tmp_path / "profile.csv"
    module["main"](["--spans", "2", "--output", str(output)])

    rows = _read(output)
    assert {row["plan"] for row in rows} == {"C", "C+L", "C+L+S"}
    assert len(rows) == 64 * 6
    by_band = {
        (plan, band): [float(row["gsnr_db"]) for row in rows if row["plan"] == plan and row["band"] == band]
        for plan, band in (("C", "C"), ("C+L", "C"), ("C+L+S", "L"), ("C+L+S", "C"), ("C+L+S", "S"))
    }
    mean = {key: sum(values) / len(values) for key, values in by_band.items()}
    # Adding bands lowers the GSNR of the C band, and the S band is the worst.
    assert mean["C", "C"] > mean["C+L", "C"]
    assert mean["C+L+S", "S"] < mean["C+L+S", "C"] - 2.0
    # ISRS moves power from high to low frequencies.
    isrs = [float(row["isrs_gain_db"]) for row in rows if row["plan"] == "C+L+S"]
    assert isrs[0] > 1.5
    assert isrs[-1] < -2.5
    for row in rows:
        total = 10 ** (-float(row["snr_ase_db"]) / 10) + 10 ** (-float(row["snr_nli_db"]) / 10)
        assert 10 ** (-float(row["gsnr_db"]) / 10) == pytest.approx(total, rel=1e-6)


def test_gsnr_profile_with_optimised_powers_helps_the_s_band() -> None:
    compute = runpy.run_path(str(GSNR_PROFILE_PATH))["compute_profile"]

    def s_band(**options: object) -> float:
        rows = compute("c_l_s", spans=1, correction="cfm2", **options)
        return min(row["gsnr_db"] for row in rows if row["band"] == "S")

    assert s_band(optimised_power=True) > s_band() + 1.0


def test_load_sweep(tmp_path: Path) -> None:
    module = runpy.run_path(str(LOAD_SWEEP_PATH))
    output = tmp_path / "sweep.csv"
    module["main"](
        [
            "--plans", "c", "c_l", "--policies", "cls", "best_gsnr", "--loads", "300", "--relative-loads",
            "--warmup", "40", "--requests", "60", "--output", str(output),
        ]
    )  # fmt: skip

    rows = _read(output)
    # The single-band plan runs with one policy only.
    assert [(row["plan"], row["policy"], float(row["load"])) for row in rows] == [
        ("c", "cls", 300.0),
        ("c_l", "cls", 600.0),
        ("c_l", "best_gsnr", 600.0),
    ]
    for row in rows:
        assert 0.0 <= float(row["request_blocking"]) <= 1.0
        assert 0.0 < float(row["utilisation_all"]) < 1.0
        assert float(row["mean_margin_db"]) >= float(row["min_margin_db"]) >= 0.0
        assert float(row["ms_per_request"]) > 0.0
        assert sum(float(row[f"format_share_{name}"]) for name in module["FORMATS"]) == pytest.approx(1.0)
        assert row["utilisation_S"] == ""
    assert rows[0]["utilisation_L"] == ""
    assert float(rows[1]["utilisation_L"]) >= 0.0


def test_load_sweep_counts_blocking_causes() -> None:
    module = runpy.run_path(str(LOAD_SWEEP_PATH))
    row = module["simulate"](module["Run"]("c", "cls", 5_000.0, seed=1, warmup=1_000, requests=200))
    blocked = round(float(row["request_blocking"]) * 200)
    assert blocked > 20
    assert row["blocked_resources"] + row["blocked_qot"] == blocked


def test_kernel_benchmark(tmp_path: Path) -> None:
    module = runpy.run_path(str(KERNEL_BENCHMARK_PATH))
    output = tmp_path / "benchmark.csv"
    module["main"](["--interferers", "20", "--spans", "4", "--repeats", "2", "--output", str(output)])
    rows = _read(output)
    assert {row["kernel"] for row in rows} == {"single-band", "multi-band", "link refresh"}
    assert all(float(row["time_us"]) > 0.0 for row in rows)
