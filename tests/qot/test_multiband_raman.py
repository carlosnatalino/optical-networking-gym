"""Raman power profile: the solver of the kernel and the reference solver."""

from __future__ import annotations

import math

import numpy as np
import pytest

from optical_networking_gym import BandPlan, FibreModel, RamanGainSpectrum
from optical_networking_gym.optical.multiband_engine import build_line_model
from optical_networking_gym.optical.kernels import multiband_kernel
from optical_networking_gym.optical.reference_models import SpanLoad, raman_power_profile

DB_PER_NEPER = 10 / math.log(10)


def _load(
    plan: BandPlan, launch_power_dbm: float, share: float, fibre: FibreModel | None = None, spacing: float = 100e9
) -> SpanLoad:
    rng = np.random.default_rng(5)
    frequencies = np.concatenate(
        [np.arange(lower + spacing / 2, upper, spacing) for lower, upper in map(plan.band_edges, plan.band_names)]
    )
    frequencies = np.sort(rng.choice(frequencies, max(1, int(share * frequencies.shape[0])), replace=False))
    count = frequencies.shape[0]
    power = np.full(count, 1e-3 * 10 ** (launch_power_dbm / 10))
    return SpanLoad(fibre or FibreModel(), 80.0, 0.2, frequencies, np.full(count, spacing), power)


def _moments(load: SpanLoad, plan: BandPlan) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Span gain (dB), ``int p^2 dz`` and effective loss of every channel,
    according to the kernel."""
    count = load.frequencies.shape[0]
    line = build_line_model(
        load.fibre,
        load.frequencies,
        frequency_min=plan.frequency_start,
        frequency_max=plan.frequency_end,
        cfm2=False,
    )
    groups = multiband_kernel.SpanGroups(
        [0], [0.0], [load.attenuation_db_per_km / DB_PER_NEPER / 1e3], [load.length], [1.0], [1.0], [[1.0]]
    )
    link = multiband_kernel.LinkState(
        line, groups, np.arange(count), np.arange(count), load.bandwidths, load.powers, np.zeros(count), np.zeros(count)
    )
    nodes = line.node_start + line.node_spacing * np.arange(line.n_nodes)
    raman_gain = np.interp(load.frequencies, nodes, link.profile[0, multiband_kernel.PROFILE_GAIN])
    gain_db = DB_PER_NEPER * (load.loss * load.length + np.log(raman_gain))
    square = link.weight[:, 0] / (load.powers / load.bandwidths) ** 2
    return gain_db, square, link.effective_loss[:, 0]


@pytest.mark.parametrize(
    ("plan", "launch_power_dbm", "share", "tolerance_db"),
    [
        (BandPlan.c(), 0.0, 1.0, 0.005),
        (BandPlan.c_l(), 0.0, 1.0, 0.01),
        (BandPlan.c_l_s(), 0.0, 1.0, 0.02),
        (BandPlan.c_l_s(), 0.0, 0.3, 0.02),
        (BandPlan.c_l_s_wide(), 0.0, 1.0, 0.025),
        (BandPlan.c_l_s_wide(), 0.0, 0.3, 0.025),
        (BandPlan.c_l_s_wide(), 3.0, 1.0, 0.07),
    ],
    ids=str,
)
def test_node_solver_matches_the_channel_by_channel_solution(plan, launch_power_dbm, share, tolerance_db) -> None:
    # 100 GHz channels carry 1 dBm at 0 dBm per 75 GHz: 100 GHz x 144 = 21.6 dBm.
    load = _load(plan, launch_power_dbm, share)
    profile = raman_power_profile(load)
    gain_db, square, effective_loss = _moments(load, plan)
    assert float(np.max(np.abs(gain_db - profile.gain_db))) < tolerance_db

    reference_square = np.trapezoid(profile.p**2, profile.z, axis=1)
    reference_length = np.trapezoid(profile.p, profile.z, axis=1)
    assert np.all(np.abs(10 * np.log10(square / reference_square)) < 0.02)
    reference_loss = 2 * reference_square / reference_length**2
    assert np.all(np.abs(10 * np.log10(effective_loss / reference_loss)) < 0.025)


def test_step_count_does_not_limit_the_accuracy(python_multiband_kernel, monkeypatch) -> None:
    """Doubling the steps of the solver changes the gain by less than the error
    due to the frequency nodes."""
    fibre, plan = FibreModel(), BandPlan.c_l_s_wide()
    nodes = np.linspace(plan.frequency_start, plan.frequency_end, 43)
    line = build_line_model(
        fibre, nodes, frequency_min=nodes[0], frequency_max=nodes[-1], cfm2=False
    )
    power = np.full(43, 200e-3 / 43)
    loss = 0.2 / DB_PER_NEPER / 1e3
    profiles = []
    for steps in (python_multiband_kernel.RAMAN_STEPS, 2 * python_multiband_kernel.RAMAN_STEPS):
        monkeypatch.setattr(python_multiband_kernel, "RAMAN_STEPS", steps)
        profiles.append(python_multiband_kernel._raman_profile(line, loss, 80e3, power))
    assert np.all(np.abs(10 * np.log10(profiles[0] / profiles[1])) < 0.005)


def test_without_raman_gain_every_channel_decays_with_its_own_loss() -> None:
    plan = BandPlan.c_l_s()
    fibre = FibreModel(raman_gain=RamanGainSpectrum.none())
    load = _load(plan, 3.0, 1.0, fibre)
    profile = raman_power_profile(load)
    np.testing.assert_allclose(profile.p, np.exp(-load.loss[:, None] * profile.z), rtol=1e-9)

    gain_db, square, effective_loss = _moments(load, plan)
    transmission = np.exp(-load.loss * load.length)
    np.testing.assert_allclose(gain_db, DB_PER_NEPER * load.loss * load.length, rtol=1e-12)
    np.testing.assert_allclose(square, (1 - transmission**2) / (2 * load.loss), rtol=1e-12)
    np.testing.assert_allclose(
        effective_loss, load.loss * (1 + transmission) / (1 - transmission), rtol=1e-12
    )


def test_power_bookkeeping() -> None:
    """With a flat loss and without the photon-energy factor the Raman effect
    only moves power between channels; with it, some is lost to the fibre."""
    fibre = FibreModel(attenuation_profile="flat")
    load = _load(BandPlan.c_l_s(), 3.0, 1.0, fibre)
    decay = np.exp(-load.loss[0] * load.length)
    launched = float(np.sum(load.powers))
    conserved = raman_power_profile(load, photon_energy=False)
    assert float(load.powers @ conserved.p[:, -1]) == pytest.approx(launched * decay, rel=1e-8)
    lossy = raman_power_profile(load)
    received = float(load.powers @ lossy.p[:, -1]) / (launched * decay)
    assert 0.98 < received < 0.9999


def test_low_frequencies_gain_and_high_frequencies_lose_power() -> None:
    load = _load(BandPlan.c_l_s(), 0.0, 1.0)
    profile = raman_power_profile(load)
    raman_db = DB_PER_NEPER * (np.log(profile.p[:, -1]) + load.loss * load.length)
    assert raman_db[0] > 1.0
    assert raman_db[-1] < -1.5
    assert np.all(np.diff(raman_db)[5:] < 0.0)
