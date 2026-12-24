"""Inter-core crosstalk kernel: pure-Python twin of ``crosstalk_kernel.pyx`` with the same
API, used when the extension is not built.

The mean crosstalk of a channel ``i`` in core ``c``, over its power, is a sum over the links
``e`` of its route (see ``optical/crosstalk.py`` for the model and its references):

    mu_i = sum_e (a_e F(f_i) + b_e) sum_{c' adjacent to c} w_{c c'} (1 / P_i) sum_{s in S_i} p_{e c' s}

with ``a_e`` the crosstalk of the fibre of the link between two adjacent cores at the
reference wavelength, ``F`` its wavelength factor, ``b_e`` that of the fan-in/fan-out
devices, ``w`` the adjacency weights, ``S_i`` the slots of the channel and ``p_{e c' s}``
the power in slot ``s`` of core ``c'``.

The inner sum does not depend on the channel beyond its first and last slot, so the kernel
keeps, for every core of every link, the running sum of the power over the slots. A
candidate then costs two reads per link and adjacent core, whatever its width and the
number of lightpaths, and a link is refreshed in one pass over its slots. The price is that
the last bits of a result depend on the other lightpaths of the adjacent cores, except when
the slots are counted instead of their power. A dark neighbourhood still gives exactly 0.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# Inputs converted to int32 arrays.
_Integers = np.ndarray | Sequence[int]


class CrosstalkKernel:
    """Lit slots of a network and the crosstalk they cause.

    Args:
        link_fibre_xt: ``a_e`` of every link (linear).
        link_device_xt: ``b_e`` of every link (linear).
        neighbour_offsets, neighbour_cores, neighbour_weights: Adjacency of the cores in
            compressed rows: the neighbours of core ``c`` are the entries
            ``neighbour_offsets[c]`` to ``neighbour_offsets[c + 1]``.
        wavelength_factor: ``F`` at every channel centre: entry ``2 s + n`` is that of a
            channel of ``n`` slots that starts at slot ``s``. Its length is two times the
            slots per core, plus one.
    """

    def __init__(
        self,
        link_fibre_xt: np.ndarray,
        link_device_xt: np.ndarray,
        neighbour_offsets: np.ndarray,
        neighbour_cores: np.ndarray,
        neighbour_weights: np.ndarray,
        wavelength_factor: np.ndarray,
    ) -> None:
        self.link_fibre_xt = np.array(link_fibre_xt, dtype=np.float64)
        self.link_device_xt = np.array(link_device_xt, dtype=np.float64)
        self.neighbour_offsets = np.array(neighbour_offsets, dtype=np.int32)
        self.neighbour_cores = np.array(neighbour_cores, dtype=np.int32)
        self.neighbour_weights = np.array(neighbour_weights, dtype=np.float64)
        self.wavelength_factor = np.array(wavelength_factor, dtype=np.float64)
        self.num_links = self.link_fibre_xt.shape[0]
        self.num_cores = self.neighbour_offsets.shape[0] - 1
        self.num_slots = (self.wavelength_factor.shape[0] - 1) // 2
        if self.link_device_xt.shape[0] != self.num_links:
            raise ValueError("link_fibre_xt and link_device_xt must have one entry per link")
        if self.wavelength_factor.shape[0] != 2 * self.num_slots + 1 or self.num_slots < 1:
            raise ValueError("wavelength_factor must have two entries per slot, plus one")
        entries = int(self.neighbour_offsets[-1])
        if self.neighbour_cores.shape[0] != entries or self.neighbour_weights.shape[0] != entries:
            raise ValueError("neighbour_cores and neighbour_weights must match neighbour_offsets")
        # Running sum of the power over the slots of every core of every link.
        self.cumulative = np.zeros(
            (self.num_links, self.num_cores, self.num_slots + 1), dtype=np.float64
        )

    def refresh_link(self, link: int, slot_power: np.ndarray, count_slots: bool) -> None:
        """Read the power of every slot of a link (the cores one after the other).

        With ``count_slots`` every lit slot counts as 1, i.e. all the interferers have the
        same power density; the power of the channel under test is then its number of
        slots.
        """
        if not 0 <= link < self.num_links:
            raise IndexError(f"unknown link {link}")
        power = np.asarray(slot_power, dtype=np.float64)
        if power.shape != (self.num_cores * self.num_slots,):
            raise ValueError("slot_power must hold every slot of every core of the link")
        for core in range(self.num_cores):
            total = 0.0
            for slot in range(self.num_slots):
                value = float(power[core * self.num_slots + slot])
                if count_slots:
                    value = 1.0 if value > 0.0 else 0.0
                total += value
                self.cumulative[link, core, slot + 1] = total

    def light_all(self) -> None:
        """Light every slot of every core of every link with a density of 1 per slot."""
        self.cumulative[:] = np.arange(self.num_slots + 1, dtype=np.float64)

    def _check(
        self, links: np.ndarray, cores: np.ndarray, starts: np.ndarray, num_slots: int
    ) -> None:
        if links.shape != cores.shape or links.ndim != 1 or starts.ndim != 1:
            raise ValueError("a route needs one core per link")
        if np.any(links < 0) or np.any(links >= self.num_links):
            raise IndexError("unknown link")
        if np.any(cores < 0) or np.any(cores >= self.num_cores):
            raise IndexError("unknown core")
        if num_slots < 1 or np.any(starts < 0) or np.any(starts + num_slots > self.num_slots):
            raise ValueError("a channel must lie inside the grid of a core")

    def mean_crosstalk(
        self,
        links: _Integers,
        cores: _Integers,
        starts: _Integers,
        num_slots: int,
        channel_power: float,
    ) -> np.ndarray:
        """Mean crosstalk over the signal power of a channel at each start slot.

        ``links`` and ``cores`` describe the route; ``starts`` are slots on the grid of a
        core. ``channel_power`` is ``P_i``, in the unit of the slot powers.
        """
        links = np.asarray(links, dtype=np.int32)
        cores = np.asarray(cores, dtype=np.int32)
        starts = np.asarray(starts, dtype=np.int32)
        self._check(links, cores, starts, num_slots)
        result = np.zeros(starts.shape[0], dtype=np.float64)
        for position, start in enumerate(starts.tolist()):
            factor = self.wavelength_factor[2 * start + num_slots]
            total = 0.0
            for link, core in zip(links.tolist(), cores.tolist()):
                coupled = 0.0
                for entry in range(self.neighbour_offsets[core], self.neighbour_offsets[core + 1]):
                    row = self.cumulative[link, self.neighbour_cores[entry]]
                    coupled += self.neighbour_weights[entry] * (row[start + num_slots] - row[start])
                total += (self.link_fibre_xt[link] * factor + self.link_device_xt[link]) * coupled
            result[position] = total / channel_power
        return result

    def peak_crosstalk(
        self, links: _Integers, cores: _Integers, starts: _Integers, num_slots: int
    ) -> np.ndarray:
        """Crosstalk of the worst slot of every link, summed over the links.

        On each link it takes the largest number of lit adjacent cores over the slots of
        the channel (weighted by the adjacency), all with the power density of the channel.
        """
        links = np.asarray(links, dtype=np.int32)
        cores = np.asarray(cores, dtype=np.int32)
        starts = np.asarray(starts, dtype=np.int32)
        self._check(links, cores, starts, num_slots)
        result = np.zeros(starts.shape[0], dtype=np.float64)
        for position, start in enumerate(starts.tolist()):
            factor = self.wavelength_factor[2 * start + num_slots]
            total = 0.0
            for link, core in zip(links.tolist(), cores.tolist()):
                worst = 0.0
                for slot in range(start, start + num_slots):
                    lit = 0.0
                    for entry in range(
                        self.neighbour_offsets[core], self.neighbour_offsets[core + 1]
                    ):
                        row = self.cumulative[link, self.neighbour_cores[entry]]
                        if row[slot + 1] > row[slot]:
                            lit += self.neighbour_weights[entry]
                    worst = max(worst, lit)
                total += (self.link_fibre_xt[link] * factor + self.link_device_xt[link]) * worst
            result[position] = total
        return result


__all__ = ["CrosstalkKernel"]
