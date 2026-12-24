# cython: boundscheck=False
# cython: wraparound=False
# cython: initializedcheck=False
# cython: nonecheck=False
# cython: cdivision=True
"""Compiled inter-core crosstalk kernel. See ``crosstalk_kernel.py`` (the pure-Python twin
with the same API) for what it computes, and ``optical/crosstalk.py`` for the model."""

import numpy as np
cimport numpy as cnp

cnp.import_array()


cdef class CrosstalkKernel:
    """Lit slots of a network and the crosstalk they cause (see the twin)."""

    cdef readonly cnp.ndarray link_fibre_xt
    cdef readonly cnp.ndarray link_device_xt
    cdef readonly cnp.ndarray neighbour_offsets
    cdef readonly cnp.ndarray neighbour_cores
    cdef readonly cnp.ndarray neighbour_weights
    cdef readonly cnp.ndarray wavelength_factor
    # Running sum of the power over the slots of every core of every link.
    cdef readonly cnp.ndarray cumulative
    cdef readonly Py_ssize_t num_links
    cdef readonly Py_ssize_t num_cores
    cdef readonly Py_ssize_t num_slots
    # Data of the arrays above, which this object owns and never reallocates.
    cdef const double* _fibre_xt
    cdef const double* _device_xt
    cdef const cnp.int32_t* _offsets
    cdef const cnp.int32_t* _neighbours
    cdef const double* _weights
    cdef const double* _factor
    cdef double* _cumulative

    def __init__(
        self,
        link_fibre_xt,
        link_device_xt,
        neighbour_offsets,
        neighbour_cores,
        neighbour_weights,
        wavelength_factor,
    ):
        cdef Py_ssize_t entries
        # Private copies: the pointers must stay valid.
        self.link_fibre_xt = np.array(link_fibre_xt, dtype=np.float64, order="C")
        self.link_device_xt = np.array(link_device_xt, dtype=np.float64, order="C")
        self.neighbour_offsets = np.array(neighbour_offsets, dtype=np.int32, order="C")
        self.neighbour_cores = np.array(neighbour_cores, dtype=np.int32, order="C")
        self.neighbour_weights = np.array(neighbour_weights, dtype=np.float64, order="C")
        self.wavelength_factor = np.array(wavelength_factor, dtype=np.float64, order="C")
        self.num_links = self.link_fibre_xt.shape[0]
        self.num_cores = self.neighbour_offsets.shape[0] - 1
        self.num_slots = (self.wavelength_factor.shape[0] - 1) // 2
        if self.link_device_xt.shape[0] != self.num_links:
            raise ValueError("link_fibre_xt and link_device_xt must have one entry per link")
        if self.wavelength_factor.shape[0] != 2 * self.num_slots + 1 or self.num_slots < 1:
            raise ValueError("wavelength_factor must have two entries per slot, plus one")
        entries = int(self.neighbour_offsets[self.num_cores])
        if self.neighbour_cores.shape[0] != entries or self.neighbour_weights.shape[0] != entries:
            raise ValueError("neighbour_cores and neighbour_weights must match neighbour_offsets")
        self.cumulative = np.zeros((self.num_links, self.num_cores, self.num_slots + 1), dtype=np.float64)
        self._fibre_xt = <const double*> cnp.PyArray_DATA(self.link_fibre_xt)
        self._device_xt = <const double*> cnp.PyArray_DATA(self.link_device_xt)
        self._offsets = <const cnp.int32_t*> cnp.PyArray_DATA(self.neighbour_offsets)
        self._neighbours = <const cnp.int32_t*> cnp.PyArray_DATA(self.neighbour_cores)
        self._weights = <const double*> cnp.PyArray_DATA(self.neighbour_weights)
        self._factor = <const double*> cnp.PyArray_DATA(self.wavelength_factor)
        self._cumulative = <double*> cnp.PyArray_DATA(self.cumulative)

    cdef inline const double* _row(self, Py_ssize_t link, Py_ssize_t core) noexcept nogil:
        return self._cumulative + (link * self.num_cores + core) * (self.num_slots + 1)

    def refresh_link(self, Py_ssize_t link, slot_power, bint count_slots):
        """Read the power of every slot of a link (see the twin)."""
        cdef cnp.ndarray[cnp.float64_t, ndim=1] power
        cdef const double* values
        cdef double* row
        cdef double total
        cdef Py_ssize_t core
        cdef Py_ssize_t slot
        if not 0 <= link < self.num_links:
            raise IndexError(f"unknown link {link}")
        power = np.ascontiguousarray(slot_power, dtype=np.float64)
        if power.shape[0] != self.num_cores * self.num_slots:
            raise ValueError("slot_power must hold every slot of every core of the link")
        values = <const double*> cnp.PyArray_DATA(power)
        for core in range(self.num_cores):
            row = self._cumulative + (link * self.num_cores + core) * (self.num_slots + 1)
            total = 0.0
            if count_slots:
                for slot in range(self.num_slots):
                    if values[core * self.num_slots + slot] > 0.0:
                        total += 1.0
                    row[slot + 1] = total
            else:
                for slot in range(self.num_slots):
                    total += values[core * self.num_slots + slot]
                    row[slot + 1] = total

    def light_all(self):
        """Light every slot of every core of every link with a density of 1 per slot."""
        self.cumulative[:] = np.arange(self.num_slots + 1, dtype=np.float64)

    cdef int _check(
        self,
        const cnp.int32_t[:] links,
        const cnp.int32_t[:] cores,
        const cnp.int32_t[:] starts,
        Py_ssize_t num_slots,
    ) except -1:
        cdef Py_ssize_t index
        if links.shape[0] != cores.shape[0]:
            raise ValueError("a route needs one core per link")
        for index in range(links.shape[0]):
            if not 0 <= links[index] < self.num_links:
                raise IndexError("unknown link")
            if not 0 <= cores[index] < self.num_cores:
                raise IndexError("unknown core")
        if num_slots < 1:
            raise ValueError("a channel must lie inside the grid of a core")
        for index in range(starts.shape[0]):
            if starts[index] < 0 or starts[index] + num_slots > self.num_slots:
                raise ValueError("a channel must lie inside the grid of a core")
        return 0

    def mean_crosstalk(self, links, cores, starts, Py_ssize_t num_slots, double channel_power):
        """Mean crosstalk over the signal power of a channel at each start slot (see the twin)."""
        cdef const cnp.int32_t[:] link_view = np.asarray(links, dtype=np.int32)
        cdef const cnp.int32_t[:] core_view = np.asarray(cores, dtype=np.int32)
        cdef const cnp.int32_t[:] start_view = np.asarray(starts, dtype=np.int32)
        cdef cnp.ndarray[cnp.float64_t, ndim=1] result = np.empty(start_view.shape[0], dtype=np.float64)
        cdef Py_ssize_t position, hop, entry, start
        cdef Py_ssize_t link, core
        cdef const double* row
        cdef double factor, coupled, total
        self._check(link_view, core_view, start_view, num_slots)
        for position in range(start_view.shape[0]):
            start = start_view[position]
            factor = self._factor[2 * start + num_slots]
            total = 0.0
            for hop in range(link_view.shape[0]):
                link = link_view[hop]
                core = core_view[hop]
                coupled = 0.0
                for entry in range(self._offsets[core], self._offsets[core + 1]):
                    row = self._row(link, self._neighbours[entry])
                    coupled += self._weights[entry] * (row[start + num_slots] - row[start])
                total += (self._fibre_xt[link] * factor + self._device_xt[link]) * coupled
            result[position] = total / channel_power
        return result

    def peak_crosstalk(self, links, cores, starts, Py_ssize_t num_slots):
        """Crosstalk of the worst slot of every link, summed over the links (see the twin)."""
        cdef const cnp.int32_t[:] link_view = np.asarray(links, dtype=np.int32)
        cdef const cnp.int32_t[:] core_view = np.asarray(cores, dtype=np.int32)
        cdef const cnp.int32_t[:] start_view = np.asarray(starts, dtype=np.int32)
        cdef cnp.ndarray[cnp.float64_t, ndim=1] result = np.empty(start_view.shape[0], dtype=np.float64)
        cdef Py_ssize_t position, hop, entry, start, slot
        cdef Py_ssize_t link, core
        cdef const double* row
        cdef double factor, lit, worst, total
        self._check(link_view, core_view, start_view, num_slots)
        for position in range(start_view.shape[0]):
            start = start_view[position]
            factor = self._factor[2 * start + num_slots]
            total = 0.0
            for hop in range(link_view.shape[0]):
                link = link_view[hop]
                core = core_view[hop]
                worst = 0.0
                for slot in range(start, start + num_slots):
                    lit = 0.0
                    for entry in range(self._offsets[core], self._offsets[core + 1]):
                        row = self._row(link, self._neighbours[entry])
                        if row[slot + 1] > row[slot]:
                            lit += self._weights[entry]
                    if lit > worst:
                        worst = lit
                total += (self._fibre_xt[link] * factor + self._device_xt[link]) * worst
            result[position] = total
        return result


__all__ = ["CrosstalkKernel"]
