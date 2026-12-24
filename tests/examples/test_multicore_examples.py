from __future__ import annotations

import csv
import math
from pathlib import Path
import runpy

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CROSSTALK_PROFILE_PATH = PROJECT_ROOT / "examples" / "multicore" / "crosstalk_profile.py"
LOAD_SWEEP_PATH = PROJECT_ROOT / "examples" / "multicore" / "load_sweep.py"
KERNEL_BENCHMARK_PATH = PROJECT_ROOT / "examples" / "multicore" / "kernel_benchmark.py"


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_crosstalk_profile(tmp_path: Path) -> None:
    module = runpy.run_path(str(CROSSTALK_PROFILE_PATH))
    output = tmp_path / "profile.csv"
    module["main"](
        ["--fibres", "7", "teng_2024_3core", "--max-spans", "2", "--output", str(output)]
    )

    rows = _read(output)
    # Outer cores with 0 to 3 lit neighbours, the centre with 0 to 6, and one type of core
    # with 0 to 2 in the 3-core fibre.
    assert len(rows) == 2 * (4 + 7 + 3)
    for row in rows:
        lit, distance = int(row["lit_neighbours"]), float(row["distance_km"])
        without, with_crosstalk = float(row["gsnr_without_crosstalk_db"]), float(row["gsnr_db"])
        if lit == 0:
            assert float(row["crosstalk_db"]) == -math.inf
            assert with_crosstalk == without
            continue
        # K h L, with a slope of 0.12 dB/nm for the default fibre (about 1548 nm here).
        expected = float(row["xt_db_per_km"]) + 10 * math.log10(lit * distance)
        assert float(row["crosstalk_db"]) == pytest.approx(expected, abs=0.4)
        crosstalk = 10 ** (float(row["crosstalk_db"]) / 10)
        assert 10 ** (-with_crosstalk / 10) == pytest.approx(
            10 ** (-without / 10) + crosstalk, rel=1e-9
        )


def test_load_sweep(tmp_path: Path) -> None:
    module = runpy.run_path(str(LOAD_SWEEP_PATH))
    output = tmp_path / "sweep.csv"
    module["main"](
        [
            "--fibres", "1", "3", "4", "--loads", "30", "--relative-loads", "--policies", "core_first", "opposite_ends",
            "--loadings", "actual", "off", "--warmup", "40", "--warmup-loads", "1", "--requests", "60",
            "--measure-disruptions", "--output", str(output),
        ]
    )  # fmt: skip

    rows = _read(output)
    # The options of the cores do not multiply the single-core runs.
    assert [(row["cores"], float(row["load"]), row["policy"], row["loading"]) for row in rows] == [
        ("1", 30.0, "core_first", "actual"),
        *(
            (str(cores), 30.0 * cores, policy, loading)
            for cores in (3, 4)
            for loading in ("actual", "off")
            for policy in ("core_first", "opposite_ends")
        ),
    ]
    for row in rows:
        cores = int(row["cores"])
        assert int(row["warmup"]) == max(40, 30 * cores)
        assert 0.0 <= float(row["request_blocking"]) <= 1.0
        assert 0.0 < float(row["utilisation"]) < 1.0
        assert float(row["mean_margin_db"]) >= float(row["min_margin_db"]) >= 0.0
        assert float(row["max_crosstalk_db"]) >= float(row["mean_crosstalk_db"])
        assert float(row["ms_per_request"]) > 0.0
        assert sum(
            float(row[f"format_share_{name}"]) for name in module["FORMATS"]
        ) == pytest.approx(1.0)
        shares = [row[f"lightpath_share_core_{core}"] for core in range(4)]
        assert sum(float(share) for share in shares[:cores]) == pytest.approx(1.0)
        assert shares[cores:] == [""] * (4 - cores)
        used = [float(row[f"utilisation_core_{core}"]) for core in range(cores)]
        assert sum(used) / cores == pytest.approx(float(row["utilisation"]), rel=1e-5)
        if row["loading"] == "off" or cores == 1:
            assert float(row["mean_crosstalk_db"]) == -math.inf


def test_load_sweep_options(tmp_path: Path) -> None:
    """Reach table and threshold, core switching, another crosstalk level and protection."""
    module = runpy.run_path(str(LOAD_SWEEP_PATH))
    output = tmp_path / "sweep.csv"
    common = ["--warmup", "60", "--warmup-loads", "0", "--requests", "40", "--output", str(output)]
    module["main"](
        [
            "--scenarios",
            "nsfnet_teng_2024_3core",
            "--loads",
            "425",
            "--core-switching",
            "none",
            "least_crosstalk",
            *common,
        ]
    )
    rows = _read(output)
    assert [row["core_switching"] for row in rows] == ["", "least_crosstalk"]
    assert all(row["loading"] == "full" and row["mean_margin_db"] == "" for row in rows)

    module["main"](
        [
            "--scenarios", "nobel_eu_multicore_4", "--loads", "100", "--crosstalk", "-55", "-45", "--xt-margin", "3",
            "--protect", "--setup-margin", "1", "--measure-disruptions", *common,
        ]
    )  # fmt: skip
    rows = _read(output)
    assert [float(row["xt_db_per_km"]) for row in rows] == [-55.0, -45.0]
    for row in rows:
        assert row["disrupted_services"] == "0"
        assert float(row["min_margin_db"]) >= 1.0


def test_load_sweep_counts_blocking_causes() -> None:
    module = runpy.run_path(str(LOAD_SWEEP_PATH))
    run = module["Run"](
        "nobel_eu_multicore_4", 6_000.0, seed=1, warmup=1_500, warmup_loads=0.0, requests=150
    )
    row = module["simulate"](run)
    blocked = round(float(row["request_blocking"]) * 150)
    assert blocked > 10
    assert row["blocked_resources"] + row["blocked_qot"] == blocked


def test_kernel_benchmark(tmp_path: Path) -> None:
    module = runpy.run_path(str(KERNEL_BENCHMARK_PATH))
    output = tmp_path / "benchmark.csv"
    module["main"](
        [
            "--interferers", "10", "--spans", "2", "--cores", "1", "4", "--load-per-core", "15", "--requests", "5",
            "--repeats", "2", "--output", str(output),
        ]
    )  # fmt: skip
    rows = _read(output)
    assert {row["quantity"] for row in rows if row["part"] == "kernel"} == {
        "ASE and NLI", "mean crosstalk", "peak crosstalk", "link refresh",
    }  # fmt: skip
    assert {row["cores"] for row in rows if row["part"] == "network"} == {"1", "4"}
    assert all(float(row["value"]) > 0.0 for row in rows)
