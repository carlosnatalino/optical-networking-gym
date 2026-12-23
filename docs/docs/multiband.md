# Multi-band systems

A scenario with a **band plan** (`ScenarioConfig.band_plan`) simulates a C+L,
C+L+S or similar network. The band plan does two things:

- it splits the slot grid into bands separated by guard gaps, which no
  lightpath can use;
- it selects the multi-band QoT model, in which the lightpaths exchange power
  through inter-channel stimulated Raman scattering (ISRS), the fibre parameters
  depend on the frequency, and every band has its own noise figure and launch
  power.

Without a band plan nothing changes: the single-band model of
[physical_layer.md](physical_layer.md) runs, bit for bit as before.

```python
from optical_networking_gym import (
    BandPlan, MaskMode, build_scenario, make_env, select_band_first_fit_action, spectrum_metrics,
)

config = build_scenario(
    "nobel_eu_multiband_cls",               # C+L+S on nobel-eu
    load=900.0,
    mask_mode=MaskMode.RESOURCE_ONLY,       # the policy evaluates the GSNR itself ...
    analysis_detail="resources",            # ... only for the slots it considers
    enable_observation=False,
    enable_action_mask=False,
)
env = make_env(config=config)
env.reset(seed=1)
terminated = False
while not terminated:
    action = select_band_first_fit_action(env, band_order=("L", "C", "S"))
    _, _, terminated, _, info = env.step(action)
print(info["episode_service_blocking_rate"])
print(spectrum_metrics(env.simulator.state)["S"].utilisation)
```

## Band plans

All bands share one uniform slot grid, so the frequency of a slot remains
`frequency_start + slot × slot width`. The grid starts at the first slot of the
lowest band and ends at the last slot of the highest one.

| Constructor | L [THz] | C [THz] | S [THz] | Guard | Usable / total slots (12.5 GHz) |
|---|---|---|---|---|---|
| `BandPlan.c()` | | 191.3–196.1 | | | 384 / 384 |
| `BandPlan.c_l()` | 186.0–190.8 | 191.3–196.1 | | 500 GHz | 768 / 808 |
| `BandPlan.c_l_s()` | 186.0–190.8 | 191.3–196.1 | 196.6–201.4 | 500 GHz | 1152 / 1232 |
| `BandPlan.c_l_s_wide()` | 184.5–190.5 | 190.9–196.9 | 197.3–205.3 | 400 GHz | 1600 / 1664 |

The widths and guard bands of the first three come from Correia et al. [1], and
those of the wide plan from Arpanaei et al. [2], Teng et al. [3] and Etezadi et
al. [4]. The papers do not state the absolute edges; the placement is ours. The
default noise figures, 4.5 (C), 5 (L) and 6 dB (S), are those of [2]–[4].
`BandPlan.from_frequencies` builds other plans, and `with_noise_figures` and
`with_launch_power` change the amplifiers and the launch powers.

Rules for the spectrum:

- A lightpath and its trailing guard slot lie inside one band. The end of a band
  behaves like the end of a single-band grid: a lightpath that ends at the last
  slot of a band needs no guard slot.
- Guard-gap slots hold `-2` in `RuntimeState.slot_allocation` (`-1` is a free
  slot), so they are neither free nor occupied.
- Utilisation, fragmentation and the observation features leave the gaps out.
  The free blocks are analysed inside each band, and the network value is the
  mean over the bands weighted by their size, so an empty multi-band network is
  not fragmented. `spectrum_metrics(state)` returns the metrics of the network
  (`"all"`) and of each band.

## Configuration

`num_spectrum_resources` must equal `band_plan.num_slots`; `frequency_start` is
taken from the plan. `build_scenario(..., band_plan=...)` sets the grid.

| `ScenarioConfig` field | Default | Effect |
|---|---|---|
| `band_plan` | `None` | Bands, guard gaps, noise figure and launch power per band. |
| `fibre` | `None` | `FibreModel` with the frequency-dependent parameters; `None` uses the defaults below. |
| `link_loading` | `"actual"` | `"actual"`: ISRS and NLI come from the established lightpaths. `"full"`: every link is always fully lit. |
| `loading_channel_bandwidth` | `75e9` | Width of the loading channels of `"full"`. Each one carries the scenario's launch power. |
| `launch_power_reference_bandwidth` | `None` | `None`: the launch power is per lightpath, whatever its width. A bandwidth (Hz): the launch power is that of a channel of this width and scales with the width of the lightpath (constant power density). |

The multi-band model needs `nli_interferer_psd="actual"` and
`nli_modulation_correction="cfm2"` or `"gn"`. Options it does not support raise
`ValueError`:

- `nli_interferer_psd="cut"`: ISRS and the per-band launch powers give every
  interferer its own power density;
- `nli_modulation_correction="egn_xci"`: that correction was derived for constant
  fibre parameters without ISRS. It could be generalised, but no published
  multi-band form exists, and in the comparison made for this project it
  overestimated the NLI of split-step simulations by 0.6–0.8 dB, where the CFM2
  factors stayed within 0.2 dB;
- `nli_include_interferers=False`: use `link_loading="full"` for a GSNR that does
  not depend on the established lightpaths;
- amplifier gain ripple from an inventory (the model assumes that every channel
  is equalised in every span);
- frequencies outside 1450–1675 nm, or a dispersion below 3 ps/(nm km).

`nli_coherence_epsilon` and the ROADM and transceiver OSNR terms work as in the
single-band model. With `qot_constraint="DIST"` the reach decides the admission,
as usual, and the band plan only affects the spectrum.

**Launch power.** The power of a lightpath is
`P + offset + tilt × (f − f_band centre)`, with `P` the request's or scenario's
launch power and the band's `launch_power_offset_db` and
`launch_power_tilt_db_per_thz`. `CORREIA_LAUNCH_POWER_DBM_C_L` and
`..._C_L_S` in `config/band_plan.py` hold the average optimised powers of [1].

**Noise figure.** The noise figure of a band applies to a span in its nominal
state. A span whose own noise figure differs from `default_noise_figure_db`
(inventory, aging) shifts all bands by that difference. A band with
`noise_figure_db=None` uses the span's value.

**Presets.** `nobel_eu_multiband_c`, `nobel_eu_multiband_cl`,
`nobel_eu_multiband_cls` and `nobel_eu_multiband_cls_wide`: nobel-eu, 0 dBm per
75 GHz at constant power density, plus the offsets of [1] for the C+L and C+L+S
plans, CFM2 correction, 100/200/400 Gb/s, at loads that give about 1 % request
blocking with the `band_first_fit` heuristic.

**Heuristics.** `band_first_fit` (bands in the order C, L, S),
`band_first_fit_lcs`, `band_first_fit_slc` and `band_first_fit_best_gsnr` (bands
sorted by the GSNR of their first free slot). For each path, and each format from
the most efficient one, they take the first feasible start slot of the first band
that has one. With `mask_mode=RESOURCE_ONLY` they evaluate the GSNR lazily and
stop at the first feasible slot, which takes well under a millisecond per
request; building the full QoT mask of a C+L+S grid takes tens of milliseconds.

## Physical model

### Power profile

The normalised power profile of channel `k` in a span is
`p_k(z) = exp(−α_k z + y_k(z))`, with `α_k` the fibre loss at its own frequency
and `y_k` the Raman log gain, which follows from the coupled Raman equations

    dy_k/dz = Σ_{f_j > f_k} g(f_j − f_k) P_j p_j(z) − Σ_{f_j < f_k} (f_k/f_j) g(f_k − f_j) P_j p_j(z)

`g` is the Raman gain divided by the effective area. The factor `f_k/f_j > 1` is
the photon-energy ratio; the literature prints it inconsistently, and this is the
form that conserves the number of photons (see `FibreModel.raman_coupling`).

The equations are solved numerically once per state of a link. The solver uses
frequency nodes at most 0.5 THz apart, eight Runge–Kutta steps uniform in the
effective length, and the exact loss of each channel. Of the solution, the model
keeps for each channel

    G_k = 1/p_k(L)      I2_k = ∫ p_k² dz      Leff_k = ∫ p_k dz      a_k = 2 I2_k / Leff_k²

`a_k` is an effective loss: it equals `α_k` for a long span without ISRS.

### ASE

`NSR_ASE = F_band h f B (G L_in L_out − 1) / P` per span. The gain includes the
ISRS tilt: every amplifier is assumed to restore the launch power of every
channel. All the published multi-band studies used here make that assumption.

### NLI

With `g = P/(L_in B)` the power density in the fibre, `i` the channel under test
and `k` its interferers, one span adds

    P_NLI/P_i = (16/27) { γ_ii² g_i² ρ_i I2_i/(π β_ii) asinh(π² β_ii B_i² / (2 a_i))
        + Σ_{k≠i} 2 γ_ik² g_k² ρ_k I2_k/(2π β_ik)
          [ asinh(π² β_ik B_i (f_k − f_i + B_k/2)/a_k) − asinh(π² β_ik B_i (f_k − f_i − B_k/2)/a_k) ] }

    β_ik = |β2 + π β3 (x_i + x_k) + (2π²/3) β4 (x_i² + x_i x_k + x_k²)|,   x = f − f(1550 nm)
    γ_ik = (2π f_i/c) · 2 n2 / (Aeff(f_i) + Aeff(f_k))

`β_ik` and `γ_ik` are Eqs. (3) and (4) of CFM5 [5]. `ρ` are the CFM2 factors
[6] for the modulation format, with the accumulated dispersion of each channel
computed from `β2` at its own frequency, or 1 with `"gn"`. Contributions add up
incoherently over the spans.

### Status of the NLI formula

The structure of the formula is that of the published closed form CFM5 [5]: one
asinh term for the self-channel interference (SCI) and one asinh difference per
interferer (XCI). CFM5 fits the loss profile of every channel with three
parameters and expands the interference in a double series. Here the profile
enters through its two moments `I2_k` and `a_k` instead.

**This two-moment reduction was derived for this project. It is not a published
formula.** Its anchors are published:

- For an exponential profile and a long span it is CFM1/CFM2 [6], the model of
  the single-band kernel.
- For strong dispersion the asinh difference tends to
  `ln[(Δf + B_k/2)/(Δf − B_k/2)]`, and the XCI term becomes that of the polynomial
  closed-form model [7, Eq. (24)]. By Parseval's theorem the whole profile then
  enters only through `I2_k`.
- For zero dispersion the four-wave-mixing efficiency tends to `Leff_k²` for any
  profile, and `a_k = 2 I2_k/Leff_k²` gives the kernel the limit that CFM1 has
  there, `Leff_k²` times `π/4` of the area `B_i B_k`.

Between these limits the kernel interpolates with the CFM1 function. The
validation below is the evidence that this is accurate enough.

Why not the published forms: CFM5 and the UCL form of 2023 [8] need a nonlinear
fit per channel at every change of the load, and CFM5 then evaluates many asinh
pairs per interferer (about 20 on a full C+L+S link at 1 dBm per channel). The UCL form of 2019 [9] relies on a triangular Raman gain,
which holds up to about 15 THz.

## Parameters

| Parameter | Default | Source |
|---|---|---|
| Loss at 1550 nm | per span (`Span.attenuation_db_per_km`) | topology, inventory or `update_spans` |
| Loss profile | quadratic fit relative to 1550 nm: +6 % at 186 THz, +12 % at 201.4 THz | [10], Sec. II |
| Dispersion at 1550 nm | `D` = 16.7 ps/(nm km), i.e. `\|β2\|` = 21.3 ps²/km | value of the single-band kernel |
| Dispersion slope | `S` = 0.058 ps/(nm² km) (`β3` = 0.129 ps³/km) | [11] |
| `γ` at 1550 nm | 1.3 /W/km | value of the single-band kernel |
| Effective area profile | Gaussian mode of a step-index fibre, `γ` = 1.18 (186 THz) to 1.44 /W/km (201.4 THz) | [12], Eqs. (5)–(6) |
| Raman gain | ten-Lorentzian fit of silica, peak 0.40 /W/km at 13.7 THz | shape [13]; reported peaks are 0.385–0.42 /W/km |

`FibreModel(attenuation_profile=..., nonlinearity_profile=...)` and
`RamanGainSpectrum.from_table(...)` accept tables. `FibreModel.flat()` has
constant parameters and no Raman gain, and `RamanGainSpectrum.triangular()` is
the approximation of the UCL models; both are meant for comparisons.

The per-span loss, noise figure and lumped losses keep working in the multi-band
model, including `update_spans` during a simulation, with the same guarantee: the
result equals that of an engine built on the updated topology.

## Loading modes

`link_loading="actual"` follows the established lightpaths, like the single-band
model. ISRS couples all bands of a link, so an arrival *or a departure* can raise
or lower the GSNR of the lightpaths that remain. With `measure_disruptions=True`
the simulator refreshes the lightpaths that share a link with an arriving or
released one.

A candidate is evaluated against the power profile of the links before its
establishment. Its own effect on the profile is small: over 3,000 requests of
the presets, the GSNR recomputed right after the establishment differed by at
most 0.013 dB (0.001 dB on average).

`link_loading="full"` assumes noise-loaded lines, as most published multi-band
network studies do. Every band is filled with adjacent loading channels with
Gaussian statistics; the part under the channel under test is left out. The GSNR
then depends only on the route, the slots and the format, never on the traffic,
and no lightpath can be disrupted.

## Validation

The tests in `tests/qot/test_multiband_*.py` contain the comparisons below.
`optical/reference_models.py` holds the references: a numerical integration of
the GN model over the SCI and XCI islands with a finely resolved power profile,
CFM5 as published, and the UCL closed form.

**NLI of one 80 km span**, 64 GBd channels every 75 GHz, difference to the
numerical integration in dB (lowest and highest of 9 channels):

| Plan | Load | This model | CFM5 [5] | UCL 2019 [9] |
|---|---|---|---|---|
| C | full, 0 dBm/ch | +0.06 … +0.11 | +0.09 … +0.12 | +0.01 … +0.03 |
| C+L | full, 0 dBm/ch | +0.03 … +0.12 | +0.08 … +0.12 | −0.09 … +0.08 |
| C+L+S | full, 0 dBm/ch | −0.02 … +0.19 | +0.07 … +0.15 | −0.12 … +0.24 |
| C+L+S wide | full, 0 dBm/ch | −0.03 … +0.21 | +0.06 … +0.16 | −1.21 … +0.82 |
| C+L+S wide | full, 2 dBm/ch | −0.07 … +0.23 | +0.05 … +0.17 | −0.91 … +1.12 |
| C+L+S wide | 30 % random, 0 dBm/ch | +0.01 … +0.23 | +0.08 … +0.22 | −0.32 … +0.44 |

The bias is positive (conservative). It comes from the asinh form, which
overestimates the interference of adjacent channels, as CFM1 and CFM5 do.

With lightpaths of 25 to 200 GHz at constant power density the error stays below
0.3 dB. With a *fixed power per lightpath*, a narrow lightpath has a much higher
power density than a wide one, and the interference it causes on its neighbour is
overestimated by up to 0.9 dB (0.9 dB for CFM5 too).

**Independent results:**

| Reference | Conditions | Difference |
|---|---|---|
| Split-step simulations, digitised from [9] | 251 × 40 GBd, 1 × 100 km, Gaussian signals, without ISRS and at 0 and 2 dBm/ch | ≤ 0.17 dB |
| Same | 6 × 100 km, Gaussian signals, no ISRS, SCI accumulated with ε = 0.15 | ≤ 0.12 dB |
| Same | 6 × 100 km, 64QAM with the CFM2 factors, with and without ISRS | ≤ 0.17 dB |
| GNPy 3.0.1, numerical GGN integral | C, C+L and C+L+S, 1 × 75 km, −1 dBm/ch | NLI ≤ 0.13 dB, ISRS gain ≤ 0.10 dB |
| GNPy 3.0.1, not in the tests | 268 × 75 GHz over 20.4 THz, 1 × 80 km, GSNR at −2, 0 and 2 dBm/ch | ≤ 0.12, 0.10 and 0.31 dB |

The values of [9] were read from vector figures, with an accuracy of about
0.02 dB. The GNPy results were computed for this project.

**Raman solver:** on a fully lit link at 0 dBm per 75 GHz, the span gain differs
from a channel-by-channel solution by at most 0.003 dB (C+L), 0.015 dB (C+L+S)
and 0.02 dB (20.8 THz), and by 0.06 dB over 20.8 THz at 3 dBm.

**Reduction to the single-band kernel:** with ISRS off, constant fibre parameters
and equal bandwidths the two models differ by 0.08 dB at 80 km. The single-band
kernel weights the NLI with `l_eff = (1 − e^{−αL})/α` instead of
`2 I2 = (1 − e^{−2αL})/α`. The difference vanishes for long spans; at 40 km it is
0.45 dB, and there the numerical integral supports the multi-band kernel (0.1 dB
off, against 0.35 dB). A C-only scenario therefore gives slightly different
results with and without `BandPlan.c()`; the frequency-dependent parameters and
ISRS inside the C band add to that.

**GSNR after 10 × 80 km**, all bands lit, 0 dBm per 75 GHz, Gaussian signals
(`examples/multiband/gsnr_profile.py`), lowest / mean per band in dB:

| Plan | L | C | S |
|---|---|---|---|
| C | | 18.1 / 18.6 | |
| C+L | 18.4 / 18.7 | 17.2 / 17.9 | |
| C+L+S | 18.8 / 19.3 | 17.1 / 18.0 | 11.8 / 13.6 |
| C+L+S, powers of [1] | 18.9 / 19.6 | 16.6 / 17.9 | 13.7 / 14.9 |
| C+L+S wide | 19.0 / 19.5 | 15.9 / 17.7 | 9.8 / 11.4 |

![GSNR, ASE and NLI versus frequency after 10 spans of 80 km](img/multiband_gsnr_profile.png)

The NLI is almost flat over the bands. The ASE worsens towards high frequencies,
where ISRS removes power that the amplifiers have to restore, and steps at the
band edges with the noise figure. For one 80 km span the mean GSNR of C+L+S is
29.3 (L), 28.0 (C) and 23.6 dB (S); Correia et al. [1] report 29.2, 27.0 and
23.8 dB with GNPy, with their own noise figures, lumped losses and optimised
powers, so only the shape is comparable.

## Speed

Measured on an Apple M3 Max with `examples/multiband/kernel_benchmark.py`:

- **Candidate** (3 links, 60 interferers per link): 1.2 µs, against 2.6 µs for
  the single-band kernel with `nli_interferer_psd="actual"` and 1 span per link,
  and 1.2 against 19 µs with 8 spans per link. Spans with the same parameters are
  evaluated once, and one logarithm replaces the two asinh of each interferer.
- **Link refresh** (Raman equations and NLI weights): 53 µs in the kernel for 320
  lightpaths over 20.8 THz, and 0.11 ms with the engine's bookkeeping.
`tests/benchmarks/test_multiband_kernel_speed.py` guards both.

**Time per request** on the presets, in steady state at about 1 % blocking, one
process:

| Configuration | C | C+L | C+L+S | C+L+S wide |
|---|---|---|---|---|
| `band_first_fit`, lazy evaluation (`RESOURCE_ONLY`, lean analysis) | 0.30 ms | 0.43 ms | 0.58 ms | 0.67 ms |
| Same, `link_loading="full"` | | | 0.39 ms | 0.45 ms |
| Observation and QoT mask of every start slot | 1.9 ms | 3.5 ms | 7.2 ms | 12.1 ms |
| Same, `link_loading="full"` | | | 11.6 ms | |

For comparison, the single-band `jocn_benchmark` preset (320 slots) takes 2.9 ms
with the observation and the mask. The mask costs most while an empty network
fills up, because many more start slots are free then: over requests 600 to
1,200 from an empty network, 24 ms (C+L+S) and 54 ms (wide), and 72 ms for C+L+S
with `link_loading="full"`, whose comb is always full. The GSNR of `"full"` does
not depend on the state, so it could be cached per route, width and format; that
is not done yet.

## Network-level results

`examples/multiband/load_sweep.py` on nobel-eu with the settings of the presets:
requests of 100, 200 and 400 Gb/s, 0 dBm per 75 GHz at constant power density
(plus the band offsets of [1] for C+L and C+L+S), CFM2 factors, the GSNR
thresholds of `jocn_benchmark` without margin, 5 shortest paths, and
`band_first_fit`. Every point is the mean of 3 seeds of 30,000 requests after a
warm-up of 6,000.

![Request blocking versus load](img/multiband_blocking.png)

Offered load at 1 % request blocking, bands filled in the order C, L, S:

| Plan | Usable slots | `"actual"` [Erlang] | Relative to C | `"full"` [Erlang] | `"full"` against `"actual"` |
|---|---|---|---|---|---|
| C | 384 | 241 | 1.00 | 235 | −2 % |
| C+L | 768 | 534 | 2.22 | 518 | −3 % |
| C+L+S | 1,152 | 792 | 3.29 | 718 | −9 % |
| C+L+S wide | 1,600 | 1,030 | 4.28 | 920 | −11 % |

- **Capacity** grows slightly faster than the spectrum, as a larger pool of slots
  serves the same blocking at a higher occupation. Correia et al. [15] report 2.0
  to 2.1, 3.0 to 3.2 and 3.9 to 4.3 times the traffic of the C band for two,
  three and four times its channels.
- **Fully lit links** are the worst case for every lightpath, so `"full"` carries
  less traffic than `"actual"`, and the difference grows with the bandwidth, i.e.
  with the Raman power transfer of a full line.
- **Band order.** C-L-S, L-C-S, S-L-C and best-GSNR-first carry the same load at
  1 % blocking within 1.5 %. They differ in the GSNR margin at establishment
  (1.1 dB on average with S first and 1.8 dB with the best band first, in C+L+S)
  and in where the lightpaths are.
- **Use of the bands** in C+L+S at 820 Erlang with the C-L-S order: 46 % of the C
  band, 31 % of the L band and 25 % of the S band are occupied, and the S band
  carries 12 % of the lightpaths. About three quarters of the blocked requests
  had free slots on some path, but not with a sufficient GSNR.
- **Fragmentation** at that point, per band (C / L / S): entropy of the free
  blocks 0.86 / 0.83 / 0.75, and root of the sum of squares of the free blocks
  0.31 / 0.41 / 0.51 (higher is less fragmented). `spectrum_metrics` and the CSV
  of the sweep hold all metrics per band.
- **Disruptions.** With `"actual"`, without margin and with a policy that does
  not check the established lightpaths, 1.8 % (C) and 4.3 % (C+L+S) of the
  requests are lightpaths that later fall below their threshold, as arrivals and
  departures change the Raman power transfer and the interference on their
  links (`--measure-disruptions`, 2 seeds).

The commands are in the docstring of the script; the sweeps above took 18 minutes
on 12 cores.

## Limitations

- **No four-wave mixing** between three distinct channels. The O band is
  therefore excluded: at the zero-dispersion wavelength a closed form without it
  misses 1.8 dB of NLI on average, and up to 3.5 dB [14]. The E band is excluded
  because the dispersion expansion around 1550 nm is not accurate there.
- **Low dispersion.** The model was checked down to 13 ps²/km, at the top of the S
  band. At 5 ps²/km the asinh form overestimates the interference of adjacent
  narrow channels by up to 1 dB.
- **CFM2 factors** were fitted on the C band, for 32–128 GBd and 80–120 km spans.
  CFM5 [5] and the polynomial model [7] also use such factors unchanged in other
  bands. The only check here is a C+L system with 40 GBd 64QAM.
- **Ideal equalisation.** Every amplifier restores the launch power of every
  channel. The tilt that builds up between equalisers is not modelled, nor is the
  frequency dependence of the noise figure within a band.
- **One direction.** As in the single-band model, the GSNR of a route is computed
  once, in its canonical direction.
- **Lumped amplification only**, without Raman pumps.
- **Raman gain** does not scale with the pump frequency (a few percent over
  C+L+S), and its peak depends on the fibre.
- **Occupied bandwidth** stands in for the symbol rate, as in the single-band
  model.
- **Split-step data** cover C+L only. No published split-step results for C+L+S
  systems under dynamic, partial loads were found; there the evidence is the
  agreement with the integral models.

## References

1. B. Correia, R. Sadeghi, A. Napoli, N. Costa, J. Pedro, V. Curri, "C+L+S-Band
   Optical Network Design Exploiting Amplifier Site Upgrade Strategies," ONDM 2023.
2. F. Arpanaei et al., "Synergizing Hyper-Accelerated Power Optimization and
   Wavelength-Dependent QoT-Aware Cross-Layer Design in Next-Generation Multi-Band
   EONs," IEEE JSAC 43(5), 2025, doi:10.1109/JSAC.2025.3543528.
3. Y. Teng et al., "DRL-Assisted QoT-Aware Service Provisioning in Multi-Band
   Elastic Optical Networks," JLT 43(19), 2025, doi:10.1109/JLT.2025.3601402.
4. E. Etezadi et al., "Fragmentation- and QoT-Aware RBMSA With Spectrum
   Defragmentation in Dynamic Multi-Band Elastic Optical Networks," IEEE TNSM 23,
   2026, doi:10.1109/TNSM.2026.3702377.
5. P. Poggiolini, M. Ranjbar-Zefreh, "Closed Form Expressions of the Nonlinear
   Interference for UWB Systems," ECOC 2022, arXiv:2207.01001. The fit of the loss
   profile is from M. Ranjbar Zefreh, P. Poggiolini, arXiv:2006.03088.
6. M. Ranjbar Zefreh et al., "Accurate closed-form real-time EGN model formula
   leveraging machine-learning over 8500 thoroughly randomized full C-band
   systems," JLT 38(18), 2020, doi:10.1109/JLT.2020.2997395.
7. P. Poggiolini, Y. Jiang, Y. Gao, F. Forghieri, "Polynomial Closed Form Model
   for Ultra-Wideband Transmission Systems," JLT 44(16), 2026,
   doi:10.1109/JLT.2026.3678322.
8. H. Buglia et al., "A Closed-Form Expression for the Gaussian Noise Model in the
   Presence of Inter-Channel Stimulated Raman Scattering Extended for Arbitrary
   Loss and Fibre Length," JLT 41(11), 2023, doi:10.1109/JLT.2023.3256185.
9. D. Semrau, R. I. Killey, P. Bayvel, "A Closed-Form Approximation of the Gaussian
   Noise Model in the Presence of Inter-Channel Stimulated Raman Scattering," JLT
   37(9), 2019, doi:10.1109/JLT.2019.2895237, arXiv:1808.07940.
10. C. Lasagni, P. Serena, A. Bononi, J.-C. Antona, "A Generalized Raman Scattering
    Model for Real-Time SNR Estimation of Multi-Band Systems," JLT 41(11), 2023,
    doi:10.1109/JLT.2023.3250751.
11. Wideband Optical Networks (WON) project, "Deliverable D1.3: Techno-economic
    analysis of wideband optical transmission," 2023.
12. A. D'Amico et al., "Scalable and Disaggregated GGN Approximation Applied to a
    C+L+S Optical Network," JLT 40(11), 2022, doi:10.1109/JLT.2022.3162134.
13. F. Vanholsbeeck et al., "Raman-Induced Power Tilt in Arbitrarily Large
    Wavelength-Division-Multiplexed Systems," IEEE PTL 17(1), 2005,
    doi:10.1109/LPT.2004.837726.
14. M. Jarmolovičius et al., "Optimising O-to-U Band Transmission Using Fast ISRS
    Gaussian Noise Numerical Integral Model," JLT 42(20), 2024,
    doi:10.1109/JLT.2024.3417696.
15. B. Correia et al., "Power control strategies and network performance
    assessment for C+L+S multiband optical transport," JOCN 13(7), 2021,
    doi:10.1364/JOCN.419293.
