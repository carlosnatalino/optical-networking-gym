"""Shared helpers of the multi-band QoT tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from optical_networking_gym.optical import multiband_engine
from optical_networking_gym.optical.kernels import multiband_kernel as compiled_kernel
from optical_networking_gym.optical.reference_models import SpanLoad

_TWIN_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "optical_networking_gym"
    / "optical"
    / "kernels"
    / "multiband_kernel.py"
)


@pytest.fixture(scope="session")
def python_multiband_kernel() -> ModuleType:
    """The pure-Python twin, loaded next to the compiled kernel."""
    spec = importlib.util.spec_from_file_location("multiband_kernel_python_twin", _TWIN_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class KernelResult:
    """Kernel output for the selected channels of a line of identical spans."""

    ase: np.ndarray
    sci: np.ndarray
    xci: np.ndarray
    gain_db: np.ndarray

    @property
    def nli(self) -> np.ndarray:
        return self.sci + self.xci


@pytest.fixture
def evaluate_line(monkeypatch: pytest.MonkeyPatch) -> Callable[..., KernelResult]:
    """Evaluate the kernel on one link of ``spans`` identical spans carrying the
    channels of a ``SpanLoad`` (noise figure 0 dB, no lumped loss)."""

    def evaluate(
        load: SpanLoad,
        channels: Sequence[int],
        *,
        spans: int = 1,
        phi: float | None = None,
        kernel: ModuleType = compiled_kernel,
        margin_hz: float = 0.5e12,
    ) -> KernelResult:
        monkeypatch.setattr(multiband_engine, "kernel", kernel)
        count = load.frequencies.shape[0]
        line = multiband_engine.build_line_model(
            load.fibre,
            load.frequencies,
            frequency_min=float(load.frequencies.min()) - margin_hz,
            frequency_max=float(load.frequencies.max()) + margin_hz,
            cfm2=phi is not None,
        )
        groups = kernel.SpanGroups(
            np.zeros(spans, dtype=np.intp),
            load.length_km * np.arange(spans),
            [load.attenuation_db_per_km * math.log(10.0) / 10.0 / 1e3],
            [load.length],
            [1.0],
            [1.0],
            [[float(spans)]],
        )
        link = kernel.LinkState(
            line,
            groups,
            np.arange(count),
            np.arange(count),
            load.bandwidths,
            load.powers,
            np.full(count, 0.0 if phi is None else phi),
            np.zeros(count),
        )
        results = [
            kernel.path_noise(
                line,
                [link],
                np.zeros(1),
                line.channels[index],
                current_service_id=int(index),
                bandwidth=float(load.bandwidths[index]),
                launch_power=float(load.powers[index]),
                cut_phi=0.0 if phi is None else phi,
            )
            for index in channels
        ]
        ase = np.array([result[0][0] for result in results])
        selected = np.asarray(channels)
        # NSR_ASE = spans h f B (G - 1) / P with a noise figure of 0 dB.
        gain = 1.0 + ase * load.powers[selected] / (
            spans * 6.626e-34 * load.frequencies[selected] * load.bandwidths[selected]
        )
        return KernelResult(
            ase=ase,
            sci=np.array([result[1][0] for result in results]),
            xci=np.array([result[2][0] for result in results]),
            gain_db=10.0 * np.log10(gain),
        )

    return evaluate
