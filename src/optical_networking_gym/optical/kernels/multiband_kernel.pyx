# cython: boundscheck=False
# cython: wraparound=False
# cython: initializedcheck=False
# cython: nonecheck=False
# cython: cdivision=True
"""Compiled kernel of the multi-band QoT model. See ``multiband_kernel.py`` (the
pure-Python twin with the same API) for the model, its derivation, its status
and the references."""

from cpython.mem cimport PyMem_Free, PyMem_Malloc
from libc.math cimport HUGE_VAL, asinh, exp, fabs, floor, log, log10, pow, sqrt
import numpy as np
cimport numpy as cnp

from optical_networking_gym.optical.cfm2 import CFM2_COEFFICIENTS as _CFM2

cnp.import_array()


cdef double H_PLANCK = 6.626e-34
cdef double PI_VALUE = 3.14159265358979323846
cdef double PI_SQUARED = PI_VALUE * PI_VALUE

# CFM2 factors, Eq. (11) of [RanjbarZefreh_2020_AccurateClosedFormRealTime]:
# a1..a8 for the interferers, a9..a18 for the channel under test.
cdef double CFM2_A1 = _CFM2[0]
cdef double CFM2_A2 = _CFM2[1]
cdef double CFM2_A3 = _CFM2[2]
cdef double CFM2_A4 = _CFM2[3]
cdef double CFM2_A5 = _CFM2[4]
cdef double CFM2_A6 = _CFM2[5]
cdef double CFM2_A7 = _CFM2[6]
cdef double CFM2_A8 = _CFM2[7]
cdef double CFM2_A9 = _CFM2[8]
cdef double CFM2_A10 = _CFM2[9]
cdef double CFM2_A11 = _CFM2[10]
cdef double CFM2_A12 = _CFM2[11]
cdef double CFM2_A13 = _CFM2[12]
cdef double CFM2_A14 = _CFM2[13]
cdef double CFM2_A15 = _CFM2[14]
cdef double CFM2_A16 = _CFM2[15]
cdef double CFM2_A17 = _CFM2[16]
cdef double CFM2_A18 = _CFM2[17]

# Layout of the arrays (documented in the Python twin).
cdef enum:
    N_STEPS = 8
    COL_FREQUENCY = 0
    COL_ATTENUATION = 1
    COL_EFFECTIVE_AREA = 2
    COL_GAMMA = 3
    COL_POWER = 4
    COL_BAND = 5
    N_COLS = 6
    ROW_GAIN = 0
    ROW_SQUARE = 1
    ROW_LOSS = 2
    N_ROWS = 3
    # Interferer record used by the hot loop: three fields that depend on the
    # interferer only, then (weight, 1/a) for every span group.
    REC_DETUNING = 0
    REC_HALF_BANDWIDTH = 1
    REC_EFFECTIVE_AREA = 2
    REC_GROUPS = 3

RAMAN_STEPS = N_STEPS
CHANNEL_FREQUENCY = COL_FREQUENCY
CHANNEL_ATTENUATION = COL_ATTENUATION
CHANNEL_EFFECTIVE_AREA = COL_EFFECTIVE_AREA
CHANNEL_GAMMA = COL_GAMMA
CHANNEL_POWER = COL_POWER
CHANNEL_BAND = COL_BAND
N_CHANNEL_FIELDS = N_COLS
PROFILE_GAIN = ROW_GAIN
PROFILE_SQUARE = ROW_SQUARE
PROFILE_LOSS = ROW_LOSS
N_PROFILE_FIELDS = N_ROWS


cdef inline double* _f64(cnp.ndarray values) noexcept:
    return <double*> cnp.PyArray_DATA(values)


cdef inline cnp.ndarray _as_f64(object values):
    return np.ascontiguousarray(values, dtype=np.float64)


cdef class LineModel:
    """State-independent inputs shared by every link (see the Python twin)."""

    cdef readonly cnp.ndarray channels
    cdef readonly cnp.ndarray node_attenuation
    cdef readonly cnp.ndarray raman_coupling
    cdef readonly Py_ssize_t n_nodes
    cdef readonly double reference_frequency
    cdef readonly double beta2
    cdef readonly double beta3
    cdef readonly double beta4
    cdef readonly double gamma
    cdef readonly double node_start
    cdef readonly double node_spacing
    cdef readonly bint cfm2
    # ``raman_coupling`` by columns: row ``j`` holds the effect of node ``j`` on
    # all nodes, so the inner loop of the solver runs over contiguous memory.
    cdef cnp.ndarray _coupling_by_source
    cdef Py_ssize_t _n_positions

    def __init__(
        self,
        object channels,
        *,
        double reference_frequency,
        double beta2,
        double beta3,
        double beta4,
        double gamma,
        double node_start,
        double node_spacing,
        object node_attenuation,
        object raman_coupling,
        bint cfm2,
    ):
        self.channels = _as_f64(channels)
        self.node_attenuation = _as_f64(node_attenuation)
        self.raman_coupling = _as_f64(raman_coupling)
        self.n_nodes = self.node_attenuation.shape[0]
        if self.channels.ndim != 2 or self.channels.shape[1] != N_COLS:
            raise ValueError(f"channels must have {N_COLS} columns")
        if self.n_nodes < 2:
            raise ValueError("the Raman solver needs at least two frequency nodes")
        if (
            self.raman_coupling.ndim != 2
            or self.raman_coupling.shape[0] != self.n_nodes
            or self.raman_coupling.shape[1] != self.n_nodes
        ):
            raise ValueError("raman_coupling must be a square matrix over the nodes")
        self._coupling_by_source = np.ascontiguousarray(self.raman_coupling.T)
        self._n_positions = self.channels.shape[0]
        self.reference_frequency = reference_frequency
        self.beta2 = beta2
        self.beta3 = beta3
        self.beta4 = beta4
        self.gamma = gamma
        self.node_start = node_start
        self.node_spacing = node_spacing
        self.cfm2 = cfm2

    cdef inline double beta_at(self, double detuning) noexcept nogil:
        """``|beta2|`` at one frequency (Eq. (3) with equal frequencies)."""
        return fabs(
            self.beta2
            + 2.0 * PI_VALUE * self.beta3 * detuning
            + 2.0 * PI_SQUARED * self.beta4 * detuning * detuning
        )

    cdef inline Py_ssize_t node_of(self, double frequency, double* fraction) noexcept nogil:
        """Lower node index and fractional position of a frequency."""
        cdef double position = (frequency - self.node_start) / self.node_spacing
        cdef Py_ssize_t node = <Py_ssize_t> floor(position)
        if node < 0:
            node = 0
        elif node > self.n_nodes - 2:
            node = self.n_nodes - 2
        fraction[0] = position - node
        return node


cdef class SpanGroups:
    """Spans of one link, grouped by identical parameters (see the Python twin)."""

    cdef readonly cnp.ndarray span_group
    cdef readonly cnp.ndarray span_start_km
    cdef readonly cnp.ndarray attenuation
    cdef readonly cnp.ndarray length
    cdef readonly cnp.ndarray input_loss
    cdef readonly cnp.ndarray output_loss
    cdef readonly cnp.ndarray noise_figure
    cdef readonly Py_ssize_t n_spans
    cdef readonly Py_ssize_t n_groups
    cdef readonly Py_ssize_t n_bands

    def __init__(
        self,
        object span_group,
        object span_start_km,
        object attenuation,
        object length,
        object input_loss,
        object output_loss,
        object noise_figure,
    ):
        self.span_group = np.ascontiguousarray(span_group, dtype=np.intp)
        self.span_start_km = _as_f64(span_start_km)
        self.attenuation = _as_f64(attenuation)
        self.length = _as_f64(length)
        self.input_loss = _as_f64(input_loss)
        self.output_loss = _as_f64(output_loss)
        self.noise_figure = _as_f64(noise_figure)
        self.n_spans = self.span_group.shape[0]
        self.n_groups = self.attenuation.shape[0]
        self.n_bands = self.noise_figure.shape[1] if self.noise_figure.ndim == 2 else 0
        if self.span_start_km.shape[0] != self.n_spans:
            raise ValueError("span_start_km must have one entry per span")
        for values in (self.length, self.input_loss, self.output_loss, self.noise_figure):
            if values.shape[0] != self.n_groups:
                raise ValueError("every group parameter must have one entry per group")
        if self.n_spans and (self.span_group.min() < 0 or self.span_group.max() >= self.n_groups):
            raise ValueError("span_group refers to an unknown group")


cdef class LinkState:
    """Interferers of a link, its power profile and NLI weights (see the Python twin)."""

    cdef readonly SpanGroups spans
    cdef readonly cnp.ndarray service_ids
    cdef readonly cnp.ndarray profile
    cdef readonly cnp.ndarray weight
    cdef readonly cnp.ndarray effective_loss
    cdef readonly Py_ssize_t n_interferers
    cdef cnp.ndarray _records
    cdef Py_ssize_t _stride

    def __init__(
        self,
        LineModel line,
        SpanGroups spans,
        object service_ids,
        object positions,
        object bandwidths,
        object launch_powers,
        object phi,
        object start_km,
    ):
        cdef cnp.ndarray rows = np.ascontiguousarray(positions, dtype=np.intp)
        cdef cnp.ndarray bandwidth = _as_f64(bandwidths)
        cdef cnp.ndarray power = _as_f64(launch_powers)
        cdef cnp.ndarray phi_values = _as_f64(phi)
        cdef cnp.ndarray start = _as_f64(start_km)
        cdef Py_ssize_t n_nodes = line.n_nodes
        cdef Py_ssize_t n_groups = spans.n_groups
        cdef Py_ssize_t n_interferers
        cdef Py_ssize_t g
        cdef cnp.ndarray node_power
        cdef cnp.ndarray group_power
        cdef double* workspace

        self.spans = spans
        self.service_ids = np.ascontiguousarray(service_ids, dtype=np.int64)
        self.n_interferers = n_interferers = self.service_ids.shape[0]
        for values in (rows, bandwidth, power, phi_values, start):
            if values.ndim != 1 or values.shape[0] != n_interferers:
                raise ValueError("every interferer array must have one entry per service id")
        if n_interferers and (rows.min() < 0 or rows.max() >= line._n_positions):
            raise ValueError("an interferer position is outside the channel table")

        self.profile = np.ones((n_groups, N_ROWS, n_nodes), dtype=np.float64)
        self.weight = np.empty((n_interferers, n_groups), dtype=np.float64)
        self.effective_loss = np.empty((n_interferers, n_groups), dtype=np.float64)
        self._stride = REC_GROUPS + 2 * n_groups
        self._records = np.empty((n_interferers, self._stride), dtype=np.float64)
        if n_interferers == 0:
            return

        node_power = np.zeros(n_nodes, dtype=np.float64)
        group_power = np.empty(n_nodes, dtype=np.float64)
        _deposit_power(
            line, <const cnp.intp_t*> cnp.PyArray_DATA(rows), _f64(power), n_interferers, _f64(node_power)
        )
        workspace = <double*> PyMem_Malloc(N_WORK_ROWS * n_nodes * sizeof(double))
        if workspace == NULL:
            raise MemoryError()
        for g in range(n_groups):
            _scale(_f64(node_power), 1.0 / _f64(spans.input_loss)[g], n_nodes, _f64(group_power))
            _raman_profile(
                _f64(line._coupling_by_source),
                _f64(line.node_attenuation),
                _f64(group_power),
                n_nodes,
                _f64(spans.attenuation)[g],
                _f64(spans.length)[g],
                workspace,
                _f64(self.profile) + g * N_ROWS * n_nodes,
            )
        PyMem_Free(workspace)
        _fill_interferers(
            line,
            spans,
            self,
            <const cnp.intp_t*> cnp.PyArray_DATA(rows),
            _f64(bandwidth),
            _f64(power),
            _f64(phi_values),
            _f64(start),
        )


cdef inline void _scale(const double* values, double factor, Py_ssize_t count, double* out) noexcept nogil:
    cdef Py_ssize_t index
    for index in range(count):
        out[index] = values[index] * factor


cdef void _deposit_power(
    LineModel line,
    const cnp.intp_t* rows,
    const double* power,
    Py_ssize_t n_interferers,
    double* node_power,
) noexcept:
    """Split the power of every channel linearly between its two nodes."""
    cdef const double* channels = _f64(line.channels)
    cdef Py_ssize_t k
    cdef Py_ssize_t node
    cdef double fraction
    for k in range(n_interferers):
        node = line.node_of(channels[rows[k] * N_COLS + COL_FREQUENCY], &fraction)
        node_power[node] += power[k] * (1.0 - fraction)
        node_power[node + 1] += power[k] * fraction


cdef enum:  # rows of the workspace of the Raman solver
    WORK_EXCESS_LOSS = 0
    WORK_LOG_GAIN = 1
    WORK_K1 = 2
    WORK_K2 = 3
    WORK_K3 = 4
    WORK_K4 = 5
    WORK_LENGTH = 6
    WORK_SQUARE = 7
    WORK_PASSIVE_LENGTH = 8
    WORK_PASSIVE_SQUARE = 9
    N_WORK_ROWS = 10


cdef inline void _raman_slope(
    const double* coupling_by_source,
    const double* node_power,
    const double* excess_loss,
    double distance,
    const double* log_gain,
    const double* increment,
    double factor,
    Py_ssize_t n_nodes,
    double* slope,
) noexcept nogil:
    """``slope = C (P exp(-excess_loss z + log_gain + factor * increment))``."""
    cdef Py_ssize_t source
    cdef Py_ssize_t node
    cdef double strength
    cdef const double* row
    for node in range(n_nodes):
        slope[node] = 0.0
    for source in range(n_nodes):
        if node_power[source] == 0.0:  # guard gap or unlit part of the band
            continue
        strength = node_power[source] * exp(
            -excess_loss[source] * distance + log_gain[source] + factor * increment[source]
        )
        row = coupling_by_source + source * n_nodes
        for node in range(n_nodes):
            slope[node] += strength * row[node]


cdef void _raman_profile(
    const double* coupling_by_source,
    const double* node_attenuation,
    const double* node_power,
    Py_ssize_t n_nodes,
    double attenuation,
    double length,
    double* workspace,
    double* profile,
) noexcept nogil:
    """Raman equations of one span and moments of the profile (Python twin:
    ``_raman_profile``)."""
    cdef double* excess_loss = workspace + WORK_EXCESS_LOSS * n_nodes
    cdef double* log_gain = workspace + WORK_LOG_GAIN * n_nodes
    cdef double* k1 = workspace + WORK_K1 * n_nodes
    cdef double* k2 = workspace + WORK_K2 * n_nodes
    cdef double* k3 = workspace + WORK_K3 * n_nodes
    cdef double* k4 = workspace + WORK_K4 * n_nodes
    cdef double* moment_length = workspace + WORK_LENGTH * n_nodes
    cdef double* moment_square = workspace + WORK_SQUARE * n_nodes
    cdef double* passive_length = workspace + WORK_PASSIVE_LENGTH * n_nodes
    cdef double* passive_square = workspace + WORK_PASSIVE_SQUARE * n_nodes
    cdef double step = (1.0 - exp(-attenuation * length)) / attenuation / N_STEPS
    cdef double here
    cdef double middle
    cdef double ahead
    cdef double weight
    cdef double decay
    cdef double envelope
    cdef double passive
    cdef double ratio_length
    cdef double ratio_square
    cdef Py_ssize_t node
    cdef int index

    for node in range(n_nodes):
        excess_loss[node] = attenuation * (node_attenuation[node] - 1.0)
        log_gain[node] = 0.0
        moment_length[node] = 0.0
        moment_square[node] = 0.0
        passive_length[node] = 0.0
        passive_square[node] = 0.0

    here = 0.0
    for index in range(N_STEPS + 1):
        if index == 0 or index == N_STEPS:
            weight = 1.0
        elif index % 2 == 1:
            weight = 4.0
        else:
            weight = 2.0
        decay = 1.0 - attenuation * index * step
        for node in range(n_nodes):
            passive = exp(-excess_loss[node] * here)
            envelope = passive * exp(log_gain[node])
            moment_length[node] += weight * envelope
            moment_square[node] += weight * decay * envelope * envelope
            passive_length[node] += weight * passive
            passive_square[node] += weight * decay * passive * passive
        if index == N_STEPS:
            break
        middle = -log(1.0 - attenuation * ((index + 0.5) * step)) / attenuation
        ahead = -log(1.0 - attenuation * ((index + 1.0) * step)) / attenuation
        _raman_slope(
            coupling_by_source, node_power, excess_loss, here, log_gain, log_gain, 0.0, n_nodes, k1
        )
        _raman_slope(
            coupling_by_source, node_power, excess_loss, middle, log_gain, k1, 0.5 * step, n_nodes, k2
        )
        _raman_slope(
            coupling_by_source, node_power, excess_loss, middle, log_gain, k2, 0.5 * step, n_nodes, k3
        )
        _raman_slope(coupling_by_source, node_power, excess_loss, ahead, log_gain, k3, step, n_nodes, k4)
        for node in range(n_nodes):
            log_gain[node] += (step / 6.0) * (
                k1[node] + 2.0 * k2[node] + 2.0 * k3[node] + k4[node]
            )
        here = ahead

    for node in range(n_nodes):
        ratio_length = moment_length[node] / passive_length[node]
        ratio_square = moment_square[node] / passive_square[node]
        profile[ROW_GAIN * n_nodes + node] = exp(-log_gain[node])
        profile[ROW_SQUARE * n_nodes + node] = ratio_square
        profile[ROW_LOSS * n_nodes + node] = ratio_square / (ratio_length * ratio_length)


cdef inline double _interpolate(const double* values, Py_ssize_t node, double fraction) noexcept nogil:
    return (1.0 - fraction) * values[node] + fraction * values[node + 1]


cdef void _fill_interferers(
    LineModel line,
    SpanGroups spans,
    LinkState link,
    const cnp.intp_t* rows,
    const double* bandwidth,
    const double* power,
    const double* phi,
    const double* start_km,
) noexcept:
    """NLI weight and effective loss of every interferer in every span group."""
    cdef const double* channels = _f64(line.channels)
    cdef const double* group_attenuation = _f64(spans.attenuation)
    cdef const double* group_length = _f64(spans.length)
    cdef const double* input_loss = _f64(spans.input_loss)
    cdef const double* span_start_km = _f64(spans.span_start_km)
    cdef const cnp.intp_t* span_group = <const cnp.intp_t*> cnp.PyArray_DATA(spans.span_group)
    cdef const double* profile = _f64(link.profile)
    cdef double* weight = _f64(link.weight)
    cdef double* effective_loss = _f64(link.effective_loss)
    cdef double* records = _f64(link._records)
    cdef Py_ssize_t n_groups = spans.n_groups
    cdef Py_ssize_t n_nodes = line.n_nodes
    cdef Py_ssize_t stride = link._stride
    cdef Py_ssize_t k
    cdef Py_ssize_t g
    cdef Py_ssize_t s
    cdef Py_ssize_t node
    cdef const double* channel
    cdef const double* group_profile
    cdef double* record
    cdef double* rho = weight  # the weights of the interferer first hold sum(rho)
    cdef double fraction
    cdef double detuning
    cdef double dispersion_per_km
    cdef double constant
    cdef double scale
    cdef double attenuation
    cdef double transmission
    cdef double square
    cdef double loss
    cdef double density

    for k in range(link.n_interferers):
        channel = channels + rows[k] * N_COLS
        record = records + k * stride
        rho = weight + k * n_groups
        node = line.node_of(channel[COL_FREQUENCY], &fraction)
        detuning = channel[COL_FREQUENCY] - line.reference_frequency
        record[REC_DETUNING] = detuning
        record[REC_HALF_BANDWIDTH] = 0.5 * bandwidth[k]
        record[REC_EFFECTIVE_AREA] = channel[COL_EFFECTIVE_AREA]

        for g in range(n_groups):
            rho[g] = 0.0
        if line.cfm2:
            constant = CFM2_A1 + CFM2_A2 * pow(phi[k], CFM2_A3) + CFM2_A4 * pow(phi[k], CFM2_A5)
            scale = CFM2_A4 * pow(phi[k], CFM2_A5) * CFM2_A6
            dispersion_per_km = 1e27 * line.beta_at(detuning)  # ps^2/km
            for s in range(spans.n_spans):
                rho[span_group[s]] += constant + scale * pow(
                    dispersion_per_km * (span_start_km[s] + start_km[k]) + CFM2_A7, CFM2_A8
                )
        else:
            for s in range(spans.n_spans):
                rho[span_group[s]] += 1.0

        for g in range(n_groups):
            group_profile = profile + g * N_ROWS * n_nodes
            attenuation = channel[COL_ATTENUATION] * group_attenuation[g]
            transmission = exp(-attenuation * group_length[g])
            square = (1.0 - transmission * transmission) / (2.0 * attenuation)
            square *= _interpolate(group_profile + ROW_SQUARE * n_nodes, node, fraction)
            loss = attenuation * (1.0 + transmission) / (1.0 - transmission)
            loss *= _interpolate(group_profile + ROW_LOSS * n_nodes, node, fraction)
            density = power[k] / (input_loss[g] * bandwidth[k])
            weight[k * n_groups + g] = density * density * square * rho[g]
            effective_loss[k * n_groups + g] = loss
            record[REC_GROUPS + 2 * g] = weight[k * n_groups + g]
            record[REC_GROUPS + 2 * g + 1] = 1.0 / loss


# --- evaluation of a channel on a path ---------------------------------------

cdef struct Channel:
    # Channel under test: everything that does not depend on the link.
    double frequency
    double attenuation
    double effective_area
    double bandwidth
    double power
    double detuning
    double beta
    double beta_0  # beta_ik = beta_0 + x_k (beta_1 + beta_2 x_k)
    double beta_1
    double beta_2
    double prefactor
    double rho_constant
    double rho_scale
    double fraction
    Py_ssize_t node
    Py_ssize_t band


cdef struct Link:
    # Raw view of a LinkState and its SpanGroups.
    const double* attenuation
    const double* length
    const double* input_loss
    const double* output_loss
    const double* noise_figure
    const double* span_start_km
    const cnp.intp_t* span_group
    const double* profile
    const double* records
    const cnp.int64_t* service_ids
    Py_ssize_t n_groups
    Py_ssize_t n_spans
    Py_ssize_t n_bands
    Py_ssize_t n_interferers
    Py_ssize_t stride
    double start_km


cdef struct Path:
    Link* links
    double* own_noise  # (ASE, self-channel) NSR of every link
    double* scratch  # one double per span group of the link with most groups
    Py_ssize_t n_links


cdef int _open_path(Path* path, object links, object link_start_km) except -1:
    """Collect the raw views of the links; released by ``_close_path``. The
    caller keeps ``links`` alive."""
    cdef cnp.ndarray starts = _as_f64(link_start_km)
    cdef Py_ssize_t count = len(links)
    cdef Py_ssize_t index
    cdef Py_ssize_t largest = 1
    cdef LinkState state
    cdef SpanGroups spans
    cdef Link* link
    if starts.shape[0] != count:
        raise ValueError("link_start_km must have one entry per link")
    path.n_links = count
    path.links = <Link*> PyMem_Malloc(max(count, 1) * sizeof(Link))
    if path.links == NULL:
        raise MemoryError()
    for index in range(count):
        state = links[index]
        spans = state.spans
        link = path.links + index
        link.attenuation = _f64(spans.attenuation)
        link.length = _f64(spans.length)
        link.input_loss = _f64(spans.input_loss)
        link.output_loss = _f64(spans.output_loss)
        link.noise_figure = _f64(spans.noise_figure)
        link.span_start_km = _f64(spans.span_start_km)
        link.span_group = <const cnp.intp_t*> cnp.PyArray_DATA(spans.span_group)
        link.profile = _f64(state.profile)
        link.records = _f64(state._records)
        link.service_ids = <const cnp.int64_t*> cnp.PyArray_DATA(state.service_ids)
        link.n_groups = spans.n_groups
        link.n_spans = spans.n_spans
        link.n_bands = spans.n_bands
        link.n_interferers = state.n_interferers
        link.stride = state._stride
        link.start_km = _f64(starts)[index]
        if spans.n_groups > largest:
            largest = spans.n_groups
    path.own_noise = <double*> PyMem_Malloc((2 * count + largest) * sizeof(double))
    if path.own_noise == NULL:
        raise MemoryError()
    path.scratch = path.own_noise + 2 * count
    return 0


cdef inline void _close_path(Path* path) noexcept:
    PyMem_Free(path.links)
    PyMem_Free(path.own_noise)


cdef void _set_channel_format(
    LineModel line, double bandwidth, double phi, Channel* channel
) noexcept nogil:
    """Parts of the channel that depend on its width and format only."""
    cdef double scale
    channel.bandwidth = bandwidth
    channel.rho_constant = 1.0
    channel.rho_scale = 0.0
    if line.cfm2:
        scale = CFM2_A12 * pow(phi, CFM2_A13)
        channel.rho_constant = (
            CFM2_A9
            + CFM2_A10 * pow(phi, CFM2_A11)
            + scale * (1.0 + CFM2_A14 * pow(bandwidth * 1e-12, CFM2_A15))
        )
        channel.rho_scale = scale * CFM2_A16


cdef inline void _set_channel_position(
    LineModel line, const double* row, double launch_power, Channel* channel
) noexcept nogil:
    """Parts of the channel that depend on its centre frequency."""
    cdef double x = row[COL_FREQUENCY] - line.reference_frequency
    cdef double cubic = PI_VALUE * line.beta3
    cdef double quartic = (2.0 * PI_SQUARED / 3.0) * line.beta4
    cdef double gamma = 2.0 * line.gamma * row[COL_GAMMA]
    channel.frequency = row[COL_FREQUENCY]
    channel.attenuation = row[COL_ATTENUATION]
    channel.effective_area = row[COL_EFFECTIVE_AREA]
    channel.band = <Py_ssize_t> row[COL_BAND]
    channel.power = launch_power
    channel.detuning = x
    channel.beta_0 = line.beta2 + x * (cubic + quartic * x)
    channel.beta_1 = cubic + quartic * x
    channel.beta_2 = quartic
    channel.beta = line.beta_at(x)
    channel.prefactor = 16.0 / (27.0 * PI_VALUE) * gamma * gamma
    channel.node = line.node_of(channel.frequency, &channel.fraction)


cdef void _own_noise(
    const Link* link,
    const Channel* channel,
    Py_ssize_t n_nodes,
    double* scratch,
    double* out_ase,
    double* out_sci,
) noexcept nogil:
    """ASE and self-channel NSR of the channel on one link."""
    cdef Py_ssize_t g
    cdef Py_ssize_t s
    cdef const double* profile
    cdef double attenuation
    cdef double transmission
    cdef double gain
    cdef double square
    cdef double loss
    cdef double density
    cdef double dispersion_per_km
    cdef double noise = 0.0
    cdef double sci = 0.0
    for g in range(link.n_groups):
        profile = link.profile + g * N_ROWS * n_nodes
        attenuation = channel.attenuation * link.attenuation[g]
        transmission = exp(-attenuation * link.length[g])
        gain = (
            link.input_loss[g]
            * link.output_loss[g]
            * _interpolate(profile + ROW_GAIN * n_nodes, channel.node, channel.fraction)
            / transmission
        )
        noise += link.noise_figure[g * link.n_bands + channel.band] * (gain - 1.0)
        square = (1.0 - transmission * transmission) / (2.0 * attenuation)
        square *= _interpolate(profile + ROW_SQUARE * n_nodes, channel.node, channel.fraction)
        loss = attenuation * (1.0 + transmission) / (1.0 - transmission)
        loss *= _interpolate(profile + ROW_LOSS * n_nodes, channel.node, channel.fraction)
        density = channel.power / (link.input_loss[g] * channel.bandwidth)
        scratch[g] = density * density * square * asinh(
            PI_SQUARED * channel.beta * channel.bandwidth * channel.bandwidth / (2.0 * loss)
        )
    if channel.rho_scale != 0.0:
        dispersion_per_km = 1e27 * channel.beta  # ps^2/km
        for s in range(link.n_spans):
            sci += scratch[link.span_group[s]] * (
                channel.rho_constant
                + channel.rho_scale
                * pow(dispersion_per_km * (link.start_km + link.span_start_km[s]) + CFM2_A17, CFM2_A18)
            )
    else:
        for s in range(link.n_spans):
            sci += scratch[link.span_group[s]] * channel.rho_constant
    out_ase[0] = H_PLANCK * channel.frequency * channel.bandwidth * noise / channel.power
    out_sci[0] = (
        channel.prefactor
        * sci
        / (4.0 * channel.effective_area * channel.effective_area * channel.beta)
    )


cdef double _cross_noise(
    const Link* link, const Channel* channel, cnp.int64_t current_service_id
) noexcept nogil:
    """Cross-channel NSR of the channel on one link: the hot loop of the model."""
    cdef Py_ssize_t k
    cdef Py_ssize_t g
    cdef const double* record = link.records
    cdef double own = 0.5 * channel.bandwidth
    cdef double slope_scale = PI_SQUARED * channel.bandwidth
    cdef double offset
    cdef double half
    cdef double upper
    cdef double lower
    cdef double beta
    cdef double area
    cdef double slope
    cdef double u
    cdef double v
    cdef double ratio
    cdef double terms
    cdef double total = 0.0
    cdef bint covers
    for k in range(link.n_interferers):
        record = link.records + k * link.stride
        if link.service_ids[k] == current_service_id:
            continue
        offset = fabs(record[REC_DETUNING] - channel.detuning)
        half = record[REC_HALF_BANDWIDTH]
        upper = offset + half
        lower = offset - half
        covers = False
        if lower < own:
            # The interferer overlaps the channel under test: leave that part out.
            if upper <= own:
                continue
            lower = own
            covers = half - offset > own
        beta = fabs(
            channel.beta_0 + record[REC_DETUNING] * (channel.beta_1 + channel.beta_2 * record[REC_DETUNING])
        )
        area = channel.effective_area + record[REC_EFFECTIVE_AREA]
        terms = 0.0
        for g in range(link.n_groups):
            slope = slope_scale * beta * record[REC_GROUPS + 2 * g + 1]
            u = slope * upper
            v = slope * lower
            ratio = (u + sqrt(1.0 + u * u)) / (v + sqrt(1.0 + v * v))
            if covers:  # the part on the other side of the channel under test
                u = slope * (half - offset)
                ratio *= (u + sqrt(1.0 + u * u)) / (v + sqrt(1.0 + v * v))
            terms += record[REC_GROUPS + 2 * g] * log(ratio)
        total += terms / (area * area * beta)
    return channel.prefactor * total


cdef struct Totals:
    double total
    double ase
    double nli
    double worst_link_nli_share


cdef bint _evaluate_path(
    const Path* path,
    const Channel* channel,
    Py_ssize_t n_nodes,
    cnp.int64_t current_service_id,
    double nli_scale,
    double extra_nsr,
    double limit,
    Totals* totals,
) noexcept nogil:
    """Noise of the channel on a path. Returns ``False``, without the totals, as
    soon as the accumulated noise exceeds ``limit``: every term is non-negative,
    and those that need no loop over the interferers come first."""
    cdef Py_ssize_t index
    cdef double* own = path.own_noise
    cdef double ase
    cdef double nli
    cdef double noise = extra_nsr
    for index in range(path.n_links):
        _own_noise(path.links + index, channel, n_nodes, path.scratch, own + 2 * index, own + 2 * index + 1)
        noise += own[2 * index] + nli_scale * own[2 * index + 1]
        if noise > limit:
            return False
    totals.ase = 0.0
    totals.nli = 0.0
    totals.worst_link_nli_share = 0.0
    for index in range(path.n_links):
        nli = _cross_noise(path.links + index, channel, current_service_id)
        noise += nli_scale * nli
        if noise > limit:
            return False
        ase = own[2 * index]
        nli += own[2 * index + 1]
        totals.ase += ase
        totals.nli += nli
        if ase + nli > 0.0 and nli / (ase + nli) > totals.worst_link_nli_share:
            totals.worst_link_nli_share = nli / (ase + nli)
    totals.nli *= nli_scale
    totals.total = totals.ase + totals.nli + extra_nsr
    return True


cdef inline int _check_starts(LineModel line, cnp.ndarray starts, int service_num_slots) except -1:
    if starts.ndim != 1:
        raise ValueError("candidate_starts must be 1D")
    if starts.shape[0] and (
        2 * starts.min() + service_num_slots < 0
        or 2 * starts.max() + service_num_slots >= line._n_positions
    ):
        raise ValueError("a candidate lies outside the channel table")
    return 0


def path_noise(
    LineModel line,
    object links,
    object link_start_km,
    object channel_row,
    *,
    cnp.int64_t current_service_id,
    double bandwidth,
    double launch_power,
    double cut_phi=0.0,
    double nli_scale=1.0,
    double extra_nsr=0.0,
):
    """Noise of one channel on a path (see the Python twin)."""
    cdef cnp.ndarray row = _as_f64(channel_row)
    cdef Py_ssize_t count = len(links)
    cdef Py_ssize_t index
    cdef cnp.ndarray link_ase = np.zeros(count, dtype=np.float64)
    cdef cnp.ndarray link_sci = np.zeros(count, dtype=np.float64)
    cdef cnp.ndarray link_xci = np.zeros(count, dtype=np.float64)
    cdef double* ase = _f64(link_ase)
    cdef double* sci = _f64(link_sci)
    cdef double* xci = _f64(link_xci)
    cdef double total_ase = 0.0
    cdef double total_nli = 0.0
    cdef double worst = 0.0
    cdef double nli
    cdef Channel channel
    cdef Path path
    if row.ndim != 1 or row.shape[0] != N_COLS:
        raise ValueError(f"channel_row must have {N_COLS} entries")
    path.links = NULL
    path.own_noise = NULL
    try:
        _open_path(&path, links, link_start_km)
        _set_channel_format(line, bandwidth, cut_phi, &channel)
        _set_channel_position(line, _f64(row), launch_power, &channel)
        for index in range(count):
            _own_noise(path.links + index, &channel, line.n_nodes, path.scratch, ase + index, sci + index)
            xci[index] = _cross_noise(path.links + index, &channel, current_service_id)
            nli = sci[index] + xci[index]
            total_ase += ase[index]
            total_nli += nli
            if ase[index] + nli > 0.0 and nli / (ase[index] + nli) > worst:
                worst = nli / (ase[index] + nli)
    finally:
        _close_path(&path)
    total_nli *= nli_scale
    return (
        link_ase,
        link_sci,
        link_xci,
        total_ase + total_nli + extra_nsr,
        total_ase,
        total_nli,
        worst,
    )


def summarize_candidate_starts(
    LineModel line,
    object links,
    object link_start_km,
    object candidate_starts,
    *,
    cnp.int64_t current_service_id,
    int service_num_slots,
    double bandwidth,
    double launch_power,
    double threshold,
    double cut_phi=0.0,
    double nli_scale=1.0,
    double extra_nsr=0.0,
):
    """GSNR check of a lightpath at every candidate start (see the Python twin)."""
    cdef cnp.ndarray starts = np.ascontiguousarray(candidate_starts, dtype=np.int32)
    cdef const cnp.int32_t* starts_ptr = <const cnp.int32_t*> cnp.PyArray_DATA(starts)
    cdef Py_ssize_t count = starts.shape[0]
    cdef Py_ssize_t index
    cdef const double* row
    cdef double gsnr
    cdef cnp.ndarray[cnp.npy_bool, ndim=1] meets = np.zeros(count, dtype=np.bool_)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] margin = np.zeros(count, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] share = np.zeros(count, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] worst = np.zeros(count, dtype=np.float64)
    cdef Channel channel
    cdef Totals totals
    cdef Path path
    _check_starts(line, starts, service_num_slots)
    path.links = NULL
    path.own_noise = NULL
    try:
        _open_path(&path, links, link_start_km)
        _set_channel_format(line, bandwidth, cut_phi, &channel)
        for index in range(count):
            row = _f64(line.channels) + (2 * <Py_ssize_t> starts_ptr[index] + service_num_slots) * N_COLS
            _set_channel_position(line, row, launch_power * row[COL_POWER], &channel)
            _evaluate_path(
                &path, &channel, line.n_nodes, current_service_id, nli_scale, extra_nsr, HUGE_VAL, &totals
            )
            gsnr = 10.0 * log10(1.0 / totals.total)
            meets[index] = gsnr >= threshold
            margin[index] = gsnr - threshold
            if totals.ase + totals.nli > 0.0:
                share[index] = totals.nli / (totals.ase + totals.nli)
            worst[index] = totals.worst_link_nli_share
    finally:
        _close_path(&path)
    return meets, margin, share, worst


def first_feasible_start(
    LineModel line,
    object links,
    object link_start_km,
    object candidate_starts,
    *,
    cnp.int64_t current_service_id,
    int service_num_slots,
    double bandwidth,
    double launch_power,
    double threshold,
    double cut_phi=0.0,
    double nli_scale=1.0,
    double extra_nsr=0.0,
):
    """First candidate start that meets the threshold, or -1 (see the Python twin)."""
    cdef cnp.ndarray starts = np.ascontiguousarray(candidate_starts, dtype=np.int32)
    cdef const cnp.int32_t* starts_ptr = <const cnp.int32_t*> cnp.PyArray_DATA(starts)
    cdef Py_ssize_t count = starts.shape[0]
    cdef Py_ssize_t index
    cdef const double* row
    # The limit only discards candidates that are clearly infeasible; the decision
    # itself is taken in dB, as in ``summarize_candidate_starts``.
    cdef double limit = pow(10.0, -threshold / 10.0) * (1.0 + 1e-9)
    cdef Channel channel
    cdef Totals totals
    cdef Path path
    cdef int found = -1
    _check_starts(line, starts, service_num_slots)
    path.links = NULL
    path.own_noise = NULL
    try:
        _open_path(&path, links, link_start_km)
        _set_channel_format(line, bandwidth, cut_phi, &channel)
        for index in range(count):
            row = _f64(line.channels) + (2 * <Py_ssize_t> starts_ptr[index] + service_num_slots) * N_COLS
            _set_channel_position(line, row, launch_power * row[COL_POWER], &channel)
            if not _evaluate_path(
                &path, &channel, line.n_nodes, current_service_id, nli_scale, extra_nsr, limit, &totals
            ):
                continue
            if 10.0 * log10(1.0 / totals.total) >= threshold:
                found = starts_ptr[index]
                break
    finally:
        _close_path(&path)
    return found


__all__ = [
    "CHANNEL_ATTENUATION",
    "CHANNEL_BAND",
    "CHANNEL_EFFECTIVE_AREA",
    "CHANNEL_FREQUENCY",
    "CHANNEL_GAMMA",
    "CHANNEL_POWER",
    "LineModel",
    "LinkState",
    "N_CHANNEL_FIELDS",
    "N_PROFILE_FIELDS",
    "PROFILE_GAIN",
    "PROFILE_LOSS",
    "PROFILE_SQUARE",
    "RAMAN_STEPS",
    "SpanGroups",
    "first_feasible_start",
    "path_noise",
    "summarize_candidate_starts",
]
