# Multi-core fibres

A scenario with `ScenarioConfig.multicore_fibre` simulates space-division multiplexing
over weakly-coupled multi-core fibres (MCF). Every core of a link has its own spectrum
grid, a lightpath uses one core of every link, and the light in the adjacent cores adds to
its noise as inter-core crosstalk.

The number of cores is enough; everything else has a default:

```python
from optical_networking_gym import (
    MaskMode, build_scenario, crosstalk_per_slot, make_env, select_core_first_fit_action, spectrum_metrics,
)

config = build_scenario(
    "jocn_benchmark",                       # any single-core preset ...
    multicore_fibre=7,                      # ... on a hexagonal 7-core fibre
    load=1_750.0,
    mask_mode=MaskMode.RESOURCE_ONLY,       # the policy evaluates the QoT itself ...
    analysis_detail="resources",            # ... only for the slots it considers
    enable_observation=False,
    enable_action_mask=False,
)
env = make_env(config=config)
env.reset(seed=1)
terminated = False
while not terminated:
    action = select_core_first_fit_action(env, search="least_crosstalk")
    _, _, terminated, _, info = env.step(action)
print(info["episode_service_blocking_rate"])
print(spectrum_metrics(env.simulator.state)["core_6"].utilisation)   # the centre core
print(crosstalk_per_slot(env.simulator.state))
```

Without a multi-core fibre nothing changes: the model of
[physical_layer.md](physical_layer.md) runs, bit for bit as before.

## One number per fibre

The crosstalk of a fibre is described by **one number**, `xt_db_per_km`: the mean crosstalk
between **two adjacent cores**, per **kilometre**, at 1550 nm. It is what data sheets and
measurements report, and the coupled-power theory needs nothing else.

Most network papers list four parameters instead: coupling coefficient, bend radius,
propagation constant and core pitch. They only serve to compute that number, and two of
them are hard to know. The coupling coefficient enters squared and cannot be measured
directly, and the propagation constant copied from paper to paper (4×10⁶ 1/m) is not that
of silica at 1550 nm (5.8×10⁶ 1/m). Asking for the result loses no accuracy and removes the
guesses. `xt_db_per_km_from_geometry` converts such parameter sets.

What does vary, by more than 60 dB between published fibres, is the number itself, so check
its convention:

| The source gives | Correction | Use |
|---|---|---|
| dB per 100 km, per pair of cores | −20 dB | `xt_db_per_km_from_measurement(-48, 100)` |
| dB after a span of $L$ km | $-10 \log_{10} L$ | `xt_db_per_km_from_measurement(-42, 53.7)` |
| total of a core with $K$ lit neighbours | $-10 \log_{10} K$, 7.8 dB for the centre of a 7-core fibre | `xt_db_per_km_from_measurement(-53.1, 6.99, lit_neighbours=6)` |
| level at an outage probability | see [`xt_margin_db`](#outage-margin) | |

`MultiCoreFibre(7).crosstalk_db(100, lit_neighbours=6)` returns the total crosstalk of the
centre core after 100 km, to compare with a data sheet.

The **default is −60 dB/km**. It is a mid-range value for allocation studies, not a claim
about the best fibre: it is the value measured on a 4-core fibre of standard cladding [1],
close to that of a 7-core fibre (−59.3 dB/km [1]), and it lies inside the range of the
network studies (−51 to −70 dB/km). At 1000 km a fully lit 7-core fibre then has −22.2 dB
of crosstalk in the centre core and −25.2 dB in the outer ones: it matters without
dominating the noise. Better fibres exist, down to −92 dB/km [2].

## Configuration

| `ScenarioConfig` field | Default | Effect |
|---|---|---|
| `multicore_fibre` | `None` | Number of cores, layout name, adjacency matrix, name of a [fibre preset](#fibre-presets), or a `MultiCoreFibre`. |
| `xt_loading` | `"actual"` | Lit slots of the adjacent cores: `"actual"`, those of the established lightpaths; `"full"`, all of them (worst case per core); `"off"`, none. |
| `xt_margin_db` | `0` | Margin on top of the mean crosstalk. |
| `xt_constraint` | `"noise"` | `"noise"`: the crosstalk is part of the GSNR. `"threshold"`: it is not, and is compared with `Modulation.inband_xt`. `"noise+threshold"`: both. |
| `core_switching` | `None` | `None`: the same core on every link. `"first_fit"` or `"least_crosstalk"`: the core can change at every node and follows from this rule. |

`num_spectrum_resources` and `bandwidth` are those **of one core**. The options below the
first one raise `ValueError` without a multi-core fibre. `make_env` accepts
`multicore_fibre` directly, and the others through the scenario.

| `MultiCoreFibre` field | Default | Meaning |
|---|---|---|
| `layout` | required | see [Core layouts](#core-layouts) |
| `xt_db_per_km` | `-60` | as above; `None` is a bundle of independent fibres |
| `xt_slope_db_per_nm` | `0.12` | slope of the crosstalk with the wavelength |
| `fan_in_out_loss_db` | `0` | loss of each fan-in or fan-out device; every span has one before and one after the fibre |
| `fan_in_out_xt_db` | `None` | crosstalk between two adjacent cores that the two devices of a span add |

The remaining options keep their meaning. `nli_include_interferers`, `None` by default,
includes the NLI between lightpaths only when disruptions are measured; the crosstalk does
not depend on it.

## Core layouts

| Name | Cores | Neighbours per core, in index order | Description |
|---|---|---|---|
| `triangle3` | 3 | 2 | triangle |
| `square4` | 4 | 2 | square; the diagonal is not adjacent |
| `hexagon7` | 7 | 3 (six cores), 6 (centre) | the layout of about 70 % of the network studies [3] |
| `star12` | 12 | 2 (six), 4 (six) | `star13` without its centre, as drawn in [4] |
| `star13` | 13 | 2 (six), 5 (six), 6 (centre) | `hexagon7` plus the six cores at √3 pitches |
| `hexagon19` | 19 | 3 (six), 4 (six), 6 (seven) | two rings around a centre |
| `ringN` | N | 2 | N cores on a circle, e.g. `"ring6"`, `"ring12"` |

A number selects the built-in layout of that size. Two different 12-core fibres appear in the
literature: `12` is the star of Teng et al. [4], and `"ring12"` the one-ring fibre. The
adjacency is generated from the core positions (two cores are adjacent when they are one
pitch apart), not copied from tables.

**Index convention.** Cores are numbered from the outside of the fibre to its centre and
counter-clockwise inside each ring, so the **centre core is the last one**, as in [4]. A
first fit in index order then uses the cores with few neighbours first. Several simulators
number the centre core 0, which makes a plain first fit start at the worst core.

Any other fibre is given by its adjacency matrix. The entries can be weights relative to
`xt_db_per_km`, e.g. for a fibre with two different core pitches:

```python
MultiCoreFibre([[0, 1, 0.1], [1, 0, 1], [0.1, 1, 0]], xt_db_per_km=-58)
```

## Fibre presets

`multicore_fibre="hayashi_2013_7core"` uses a named fibre of `MULTICORE_FIBRES`. Values are
per pair of adjacent cores at 1550 nm.

| Preset | dB/km | dB/nm | Provenance |
|---|---|---|---|
| `luis_2020_4core` | −60.0 | 0.107 | measured, 125 µm cladding [1] |
| `luis_2020_7core` | −59.3 | 0.17 | measured: −42 dB per pair after 53.7 km [1] |
| `hayashi_2013_7core` | −69.7 | 0.117 | measured: −61.3 dB per pair after 6.99 km [2] |
| `wang_2026_4core` | −68.0 | 0.12 | measured: −48 dB/100 km [5]; the paper does not say whether per pair or in total |
| `teng_2024_3core`, `_7core`, `_12core` | −67.0, −61.6, −60.3 | 0 | derived from the geometry in [4]; its propagation constant is not stated and was taken from [6] |
| `klinkowski_2020_7core_low`, `_medium`, `_high` | −61, −57, −51 | 0 | parameters of [7], used there with a margin of 8 dB |
| `brasileiro_2019_7core` | −70.0 | 0 | derived from the geometry in [8], also used in [9] |
| `lacerda_2024_7core` | −51.9 | 0 | parameter of [10] |
| `rottondi_2019_19core`, `_19core_future` | −42.0, −57.0 | 0 | parameters of [11]: −25 and −40 dB per 50 km |
| `arpanaei_2024_4core`, `_7core`, `_13core`, `_19core` | −82.5, −115.5, −70, −49 | 0 | read by eye from Fig. 4(a) of [12], ±1 dB |

The presets that reproduce a network study have no slope, as those studies ignore the
wavelength. A preset sets neither the loss nor the other fibre parameters: use
`default_attenuation_db_per_km` (0.21 dB/km for `luis_2020_4core`, 0.168 for
`hayashi_2013_7core`, 0.161 for `wang_2026_4core`).

## Physical model

### Notation

| Symbol | Meaning | Unit |
|---|---|---|
| $i$, $j$ | the lightpath under test and an interfering one | – |
| $e$ | link of the route of $i$ | – |
| $c$, $c'$ | core of $i$ on link $e$, and a core adjacent to it | – |
| $`w_{cc'}`$ | adjacency weight of two cores, 1 for a built-in layout | – |
| $`X_{\mathrm{dB}}`$ | `xt_db_per_km` | dB/km |
| $`X_{\mathrm{m}}`$ | `xt_margin_db` | dB |
| $S$ | `xt_slope_db_per_nm` | dB/nm |
| $\lambda_i$, $\lambda_0$ | wavelength at the centre of $i$; 1550 nm | nm |
| $h(\lambda)$ | crosstalk coefficient: crosstalk per kilometre between two adjacent cores | 1/km |
| $L_e$, $N_e$ | length and number of spans of link $e$ | km, – |
| $P_i$, $n_i$ | launch power and number of slots of $i$ | W, – |
| $`p_{ec's}`$ | power in slot $s$ of core $c'$ of link $e$ | W |
| $\mathcal{S}_i$ | slots of $i$, without its guard slot | – |
| $\mu_i$ | mean inter-core crosstalk of $i$ over its power | – |

### Crosstalk

Light couples between the cores all along the fibre. For identical, weakly-coupled cores the
coupled-power equations

```math
\frac{\mathrm{d} P_m}{\mathrm{d} z} = h \sum_{n \, \text{adjacent to} \, m} \left( P_n - P_m \right)
```

give a core with $K$ fully lit neighbours of the same power, after a length $L$, the
crosstalk

```math
\mu = \frac{K \left( 1 - e^{-(K+1) h L} \right)}{1 + K e^{-(K+1) h L}} \approx K h L .
```

The model uses the **linear form** $K h L$. It differs from the saturating one by less than
0.02 dB below −20 dB of crosstalk and by less than 0.2 dB at −10 dB, where hardly any
format works. It is also additive over links, cores and lightpaths, which a network needs:
the saturating form assumes the same power and full overlap in every neighbour.

In a network the neighbours are partly lit, so the general form adds the power of the
interferers that falls in the band of the lightpath. The coupling does not change the
frequency, and the receiver filter removes the rest [10, Eqs. (5)–(7)]:

```math
\mu_i = \sum_{e} h(\lambda_i) \, L_e \sum_{c'} w_{cc'} \,
  \frac{1}{P_i} \sum_{s \in \mathcal{S}_i} p_{ec's}
```

```math
h(\lambda) = 10^{\left( X_{\mathrm{dB}} + X_{\mathrm{m}} \right) / 10} \times
  10^{\, S \left( \lambda - \lambda_0 \right) / 10}
```

- A lightpath $j$ of $n_j$ slots contributes $`p_{ec's} = P_j / n_j`$ in each of its own slots.
  Its **guard slot carries no light**.
- `nli_interferer_psd` applies to the crosstalk as it does to the NLI. With `"actual"` every
  interferer has its own power density. With `"cut"`, the default, all have that of the
  lightpath under test, $`p_{ec's} = P_i / n_i`$ in a lit slot, and only the number of lit
  neighbours matters.
- The **wavelength dependence** is linear in dB [2, Eq. (3.18)]. Measured slopes range from
  0.09 to 0.17 dB/nm; the default, 0.12, is in the middle. Over the C band it is worth about
  4 dB. $h$ is taken at the centre of the lightpath.
- **Launch power.** With equal power densities the crosstalk does not depend on it, so it
  does not change the optimum launch power.
- **Direction.** A lightpath is bidirectional and uses the same core index both ways. That
  is one fibre per direction, in which all the cores propagate the same way, so the full
  co-propagating crosstalk applies.
- **Loss.** The fibre loss is the same for the signal and the crosstalk and cancels out.
  Aging (`update_spans`) therefore changes the ASE and the NLI but not the crosstalk.

**Which form, and why it matters.** The published formulas do not all agree, and the
differences are larger than the accuracy of the model:

- With $h = 2 \kappa^2 R / (\beta \Lambda)$ [13] (coupling coefficient $\kappa$, bend radius
  $R$, propagation constant $\beta$, core pitch $\Lambda$), the exponent is $(K+1) h L$. Some
  papers, [8] among them, print $`(K+1) \, 2 h L`$, which counts the factor 2 twice and gives
  3 dB more crosstalk. The two-core solution of the equations above, $\tanh(hL)$, settles it,
  and a test solves the equations for all the layouts.
- $\beta = 2 \pi n / \lambda$, so the refractive index $n$ belongs in the denominator of $h$.
  One paper prints it in the numerator, 3.2 dB more.
- The trench-assisted closed form of [12] cannot be evaluated from the paper, which does not
  give the index difference, so it is not implemented.

### Fan-in and fan-out

If given, the two devices of every span add their crosstalk $`X_{\mathrm{fan}}`$
(`fan_in_out_xt_db`), without a wavelength dependence, i.e. $h(\lambda_i) L_e$ becomes

```math
h(\lambda_i) \, L_e + N_e \, 10^{\left( X_{\mathrm{fan}} + X_{\mathrm{m}} \right) / 10} ,
```

and `fan_in_out_loss_db` adds to the lumped loss before and after the fibre of every span:
the amplifiers compensate it, and less power enters the fibre. No network study includes
these devices, so both are off by default. Abstracts and data sheets quote 0.6 to 1 dB of loss
and −45 to −55 dB of crosstalk; −50 dB per span equals 10 km of a −60 dB/km fibre.

### GSNR

The crosstalk of many independent symbols acts as Gaussian noise [2, Eq. (5.11)], so it adds
to the other noise-to-signal ratios:

```math
\frac{1}{\mathrm{GSNR}_i} =
  \frac{1}{\mathrm{SNR}_{\mathrm{ASE},i}} + \frac{1}{\mathrm{SNR}_{\mathrm{NLI},i}} + \mu_i
```

ASE and NLI are those of [physical_layer.md](physical_layer.md), computed per core: only
lightpaths **in the same core of a link** interfere nonlinearly. All the cores have the same
loss, dispersion, nonlinearity and amplifiers. The sum was verified experimentally with QPSK
over 3866 km [1]; for higher-order formats the evidence is analytical and, below, a published
reach table.

### Loading

`xt_loading="actual"` follows the established lightpaths. `"full"` lights every slot of every
adjacent core with the density of the lightpath itself, so its crosstalk no longer depends on
the traffic:

```math
\mu_i = h(\lambda_i) \sum_{e} L_e \sum_{c'} w_{cc'}
```

This is the "worst case per core" of the literature. It never gives less crosstalk than
`"actual"` at equal power densities, and the same when every neighbour is fully lit.

### Threshold

Most network papers do not use the GSNR. They combine a table of reaches with a crosstalk
threshold per format. `xt_constraint="threshold"` reproduces them, also with
`qot_constraint="DIST"`, the reach table of the simulator. A format is allowed if

```math
\sum_{e} h(\lambda_i) \, L_e \max_{s \in \mathcal{S}_i} K_{e,s} \leq 10^{\, T / 10} ,
```

with $`K_{e,s}`$ the number of lit adjacent cores in slot $s$ (weighted by the adjacency) and
$T$ the format's `Modulation.inband_xt` (dB). Those papers take the worst slot of the
lightpath instead of the average [7, Eq. (2)], and so does this mode.

**Do not combine it with the noise.** A threshold is the crosstalk that costs a given penalty
$\Gamma$, usually 1 dB, to a lightpath at its required SNR [2, Eq. (4.7)]:

```math
10^{\, T / 10} = \frac{1 - 10^{-\Gamma / 10}}{\mathrm{SNR}_{\mathrm{req}}}
```

The noise mode already contains that penalty, so `"noise+threshold"` counts the crosstalk
twice; it exists because some papers do so. Nor is the threshold a good substitute for the
noise: a lightpath with GSNR to spare can exceed it and still work, and one without can
respect it and fail. The thresholds of the default formats (−14 to −29 dB) are this 1 dB
penalty at a bit error rate of 10⁻³, in steps of 3 dB. The other common set, −14, −18.5,
−21, −25, −27 dB for BPSK to 32QAM, is that of the `nsfnet_teng_2024_*` presets.

### Outage margin

The crosstalk of a narrow-band signal fluctuates around its mean with a chi-squared law of
four degrees of freedom:

```math
\mathrm{Pr} \left( X \gt a \mu \right) = \left( 1 + 2 a \right) e^{-2 a}
```

It exceeds the mean by 7.7 dB with a probability of 10⁻⁴. Some studies add that margin (8 dB
in [7]). A coherent channel averages the fluctuation over its bandwidth, and its crosstalk is
nearly constant [14], so the default is the mean, `xt_margin_db=0`.

## Spectrum and cores

**Slot axis.** The grids of the cores of a link follow each other on one axis:

```math
\text{index} = c \, N_{\mathrm{s}} + s , \qquad 0 \leq s \lt N_{\mathrm{s}} ,
```

with $`N_{\mathrm{s}}`$ = `num_spectrum_resources`. `ScenarioConfig.slot_index(core, slot)` and
`core_and_slot(index)` convert. `RuntimeState.slot_allocation` has one row per link and
$`C N_{\mathrm{s}}`$ columns for $C$ cores, and the start slot of an action selects the core
too, so actions, masks and request analyses work as in a single-core network.

- A lightpath and its guard slot lie inside one core. The end of every core behaves like the
  end of a single-core grid: a lightpath that ends there needs no guard slot.
- All the cores have the same frequencies, those of the grid of the scenario.

**Core continuity** is the default: a lightpath uses the same core on every link, as most
studies assume. It needs no switching between cores in the nodes.

**Core switching** (`core_switching`) lets the core change at every node, while the slots stay
the same along the route. A route of $H$ links has $C^H$ core paths. They are not enumerated:
a start slot is a slot of the grid that the cores share, the action space is that of a
single-core network, and the core of every link is chosen independently among those with room
for the lightpath,

```math
c_e = \arg\min_{c \, \text{with room}} \;
  \sum_{c'} w_{cc'} \sum_{s \in \mathcal{S}_i} \left[ p_{ec's} \gt 0 \right]
```

with `"least_crosstalk"`, the fewest lit slots in the adjacent cores (the bracket is 1 for a
lit slot and 0 otherwise), or as the lowest index with `"first_fit"`, which also breaks ties.
With `xt_loading="full"` every adjacent core counts as lit, which gives the core path with the
fewest neighbours of the KSP-LNCP-FF heuristic [4]. `ActiveService.cores` and
`info["chosen_cores"]` hold the core of every link.

**Established lightpaths.** An arrival raises the crosstalk of the lightpaths that share slots
with it in the adjacent cores, and a departure lowers it. With `measure_disruptions=True` the
simulator refreshes them, together with those of the same core, and counts (or drops, with
`drop_on_disruption`) the ones that fall below their limit, like for any other change of the
QoT. In the literature a request that would harm an established lightpath is rejected
instead. Here that is the decision of the policy: see `protect_established` below.

**Statistics.** `spectrum_metrics(state)` returns the utilisation and fragmentation of the
network (`"all"`) and of every core (`"core_0"`, ...). The metrics are computed inside each
core and averaged, so the boundary between two cores never counts as fragmentation; the
request analysis and the observation do the same. `crosstalk_per_slot(state)` is the average
number of lit adjacent cores around a lit slot, the usual measure of how well a policy avoids
the overlap [15]:

```math
\mathrm{CpS} = \frac{1}{\lvert E \rvert} \sum_{e \in E}
  \frac{\sum_{(c,s) \, \text{lit on} \, e} K_{e,s}(c)}{\left\lvert \{ (c,s) \, \text{lit on} \, e \} \right\rvert}
```

with $E$ the links and $`K_{e,s}(c)`$ the number of lit cores adjacent to $c$ in slot $s$. A
dark link counts as 0.

`QoTEngine.noise_breakdown` and `service_noise_breakdown` return the crosstalk of every link
(`link_xt_nsr`), and `ActiveService.xt_db`, `QoTResult.xt_db` and `info["xt_db"]` that of a
lightpath.

## Heuristics

`select_core_first_fit_action(env, search=..., core_order=...)` takes, for every path and
every format from the most efficient one, the first start slot that meets the QoT:

| Name for `select_heuristic_action` | `search` | Order of the start slots |
|---|---|---|
| `core_first_fit` | `"core_first"` | all the slots of a core, then the next core |
| `core_first_fit_groups` | `"core_first"` | the same with `core_order="groups"`: cores that are not adjacent first (every second outer core, the other ones, the centre) |
| `core_first_fit_spectrum_first` | `"spectrum_first"` | the lowest slot in any core, then the next slot |
| `core_first_fit_least_crosstalk` | `"least_crosstalk"` | the least crosstalk from the lit neighbours, then the lowest slot |
| `core_first_fit_opposite_ends` | `"opposite_ends"` | adjacent cores fill the band from opposite ends, and the third group from its middle [10] |

`core_order` can also be a permutation of the cores. With `mask_mode=RESOURCE_ONLY` the QoT is
evaluated lazily, in batches of growing size, and a format that the route could not carry in
an empty network is discarded at once, so a decision takes a millisecond or two where a mask
of every start slot takes tens (see [Speed](#speed)).

**Protecting the established lightpaths.** `protect_established=True` skips the candidates
that would push an established lightpath below its limit. Use it with `setup_margin_db`, a
GSNR margin that only new lightpaths need. Without one a first fit takes the most efficient
format, often with hardly any margin, and that lightpath then blocks most later arrivals
around it; the effect is known from the literature [8]. With `nobel_eu_multicore_4` (950
Erlang, `core_first`, 3 seeds of 5,000 requests):

| `setup_margin_db` | `protect_established` | Request blocking | Disruptions per request |
|---|---|---|---|
| 0 | no | 1.2 % | 0.19 |
| 1 | no | 2.8 % | 0.02 |
| 0 | yes | 8.5 % | 0 |
| 1 | yes | 3.3 % | 0 |
| 2 | yes | 5.3 % | 0 |

Every name of the table of heuristics also exists with the suffix `_protected`, which sets
both options, with 1 dB.

The heuristics written for single-core networks work too; they treat the cores as one long
grid, in index order.

## Scenario presets

| Preset | Description |
|---|---|
| `nobel_eu_multicore_4`, `_7`, `_19` | `jocn_benchmark` with 4, 7 or 19 cores of 320 slots and the default fibre, at about 1 % request blocking with `core_first_fit` |
| `nsfnet_multicore_7` | the same on NSFNET (14 nodes, 22 links) with 0 dBm per lightpath |
| `nsfnet_teng_2024_3core`, `_7core`, `_12core` | the environments of [4]: reach table, crosstalk threshold in the worst case, 25 to 100 Gb/s. Set `core_switching="least_crosstalk"` for the variants with core switching |

## Validation

`tests/multicore/test_crosstalk_references.py` compares the QoT engine with the sources below.
"Derived" means computed by us from published parameters. The reach tables check the crosstalk
and its addition to 1/GSNR, not the ASE and the NLI: those come from the row without crosstalk
of the first table, and from two numbers fitted per format for the second one.

| Reference | Kind | Result |
|---|---|---|
| Coupled-power equations solved for the 3, 4, 7, 13 and 19-core layouts, all cores lit, up to −27 dB | theory | within 0.004 dB |
| Reach of four formats, three crosstalk levels, 3 and 6 neighbours [7, Table II] | published | 24 of 24 entries within 9 km (0.7 %) |
| Reach of five formats at 28 GBd for 1 to 6 lit neighbours and two crosstalk levels [11, Table I] | published | 60 of 60 entries |
| Crosstalk of a 7-core fibre from 250 to 10,000 km [8, Fig. 8] | published | within 0.012 dB once $h$ is doubled, as that paper does |
| Crosstalk-limited reach of four formats and three fibres [16, Table II] | published | 12 of 12 entries within 1 % (the crosstalk is printed with one decimal) |
| Total crosstalk of the centre core after 6.99 and 80 km at 1550, 1565 and 1625 nm [2, Table 5.2] | measured | 0.1 to 0.8 dB too low: the preset uses the mean over the pairs of cores and one slope |
| 4-core fibre, 1600 km, at 1550 and 1625 nm [1] | derived | exact (−24.95 and −16.95 dB) |
| Worst-case crosstalk of the 3, 7 and 12-core fibres of [4], 100 to 4,000 km | derived | 25 values within 0.05 dB |
| Crosstalk for a penalty of 0.1, 0.5 and 1 dB after one span [2, Sec. 5.4] | published | penalties within 0.03 dB, for the SNR of 30.4 dB that the three values imply |

**Invariants.** The tests also check that cores without crosstalk are independent fibres, bit
for bit; that one core is the single-core simulator; that the crosstalk adds up over links and
neighbours and is linear in the length; that the worst case bounds the load-dependent
crosstalk and equals it when the neighbours are fully lit; that a departure restores the
neighbours; and that renumbering the cores changes nothing.

**Blocking.** The heuristics KSP-LNCP-FF with core continuity (CC) and core switching (CS) of
[4] correspond to `core_first_fit` in the `nsfnet_teng_2024_*` presets, without and with
`core_switching="least_crosstalk"`:

| Cores, load | CC, published | CC, simulator | CS, published | CS, simulator |
|---|---|---|---|---|
| 3, 425 Erlang | 3.6 % | 3.1 ± 0.3 % | 2.7 % | 2.5 ± 0.2 % |
| 7, 4000 Erlang | 5.9 % | 4.8 ± 0.5 % | 3.4 % | 3.8 ± 0.5 % |
| 12, 7500 Erlang | 5.8 % | 5.4 ± 0.5 % | 4.8 % | 4.9 ± 0.4 % |

The published values are read from Figs. 7 to 9. The simulator values are the mean of 5 seeds
of 10,000 requests, plus or minus their standard deviation. The order and the size are
reproduced; an exact match is not expected, since the simulator falls back to a longer path
or a more robust format when the crosstalk or the spectrum rules a candidate out, where the
paper describes a block, and the propagation constant and the 12-core adjacency of the paper
are assumptions.

## Speed

Measured on an Apple M3 Max. The kernel times are the best of many repeats; the times per
request were taken one process at a time. `examples/multicore/kernel_benchmark.py` repeats the
kernel measurements.

**Kernels**, for a candidate on 3 links of 8 spans, with 60 interferers per link and core:

| | Time |
|---|---|
| ASE and NLI of a candidate | 3.6 µs |
| Mean crosstalk of a candidate, added to them | 0.01 to 0.02 µs (0.5 %) |
| Peak crosstalk of a candidate, for the threshold mode | 0.07 to 0.12 µs |
| Refresh of a link after a change, 4 / 7 / 19 cores | 1.0 / 1.6 / 4.0 µs |

The kernel keeps the running sum of the lit power over the slots of every core. A candidate
costs two reads per link and adjacent core, whatever its width and the number of lightpaths.
Single-core scenarios run at the speed of `main`: 0.57 ms for a batch of 158 candidates in the
kernel, and 3.2 ms per request of `jocn_benchmark` from an empty network, on both branches in
interleaved runs.

**Time per request** of the presets, in steady state at their load, one process:

| Preset | Observation and QoT mask of every start slot | `core_first_fit`, lazy evaluation |
|---|---|---|
| `jocn_benchmark` (one core) | 3.1 ms | 0.41 ms |
| `nobel_eu_multicore_4` | 8.4 ms | 0.88 ms |
| `nobel_eu_multicore_7` | 16.9 ms | 1.1 ms |
| `nobel_eu_multicore_19` | 42 ms | 1.9 ms |

The mask grows with the number of start slots, because the NLI of every slot of every core
is evaluated; the crosstalk adds 0.3 to 8 % to it. Core switching makes the lazy first fit
about five times slower (5.1 to 5.2 ms with 7 cores), since the core of every link is chosen
for every start slot. `measure_disruptions=True` recomputes the lightpaths around every
arrival and departure, which takes 6 to 9 ms per request with seven cores, and
`protect_established=True` adds to that. Those times and the 19-core mask time were measured
while other jobs ran on the machine, so they are upper bounds.

`tests/benchmarks/test_crosstalk_kernel_speed.py` guards the crosstalk against the NLI.

## Network-level results

`examples/multicore/load_sweep.py` on nobel-eu with the traffic and the QoT of `jocn_benchmark`
(requests of 10, 40, 100 and 400 Gb/s, −4 dBm per lightpath, NLI between the lightpaths of a
core, GSNR thresholds without margin, 5 shortest paths, 320 slots of 12.5 GHz per core) and
the default fibre. Every point is the mean of 3 seeds of 20,000 requests after a warm-up of
three times the load. Loads are per core.

![Request blocking versus load per core](img/multicore_blocking.png)

**Offered load at 1 % request blocking**, `core_first_fit`, core continuity:

| Cores | Per core [Erlang] | Total [Erlang] | Relative to one core |
|---|---|---|---|
| 1 | 173 | 173 | 1.0 |
| 4 | 226 | 904 | 5.2 |
| 7 | 245 | 1,715 | 9.9 |
| 19 | 265 | 5,028 | 29.1 |

The capacity grows faster than the number of cores, because a larger pool of spectrum serves
the same blocking at a higher occupation. At −60 dB/km the crosstalk takes nothing away from
that:

| Crosstalk between adjacent cores, 7 cores | Lit neighbours (`"actual"`) | Worst case (`"full"`) |
|---|---|---|
| none (`xt_db_per_km=None`, seven independent fibres) | 246 | |
| −70 dB/km | 248 | 248 |
| −60 dB/km (default) | 245 | 242 |
| −50 dB/km | 208 | below 150 (1.4 % blocking at 150) |

(Erlang per core at 1 % request blocking; differences of a few Erlang are within the spread of the seeds.) A fibre of −60 dB/km
or better behaves like a bundle of fibres in this network, as studies of fibres with up to
seven cores report [16]. At −50 dB/km the crosstalk costs 15 % of the load when it follows
the lit neighbours and more than 39 % in the worst case, in line with the gain of more than
40 % that Klinkowski et al. find for the load-dependent crosstalk at −51 dB/km [7].

**Core policies**, load per core at 1 % blocking and, for 7 cores at 240 Erlang per core, the
exposure to crosstalk and the fragmentation:

| Policy | 4 cores | 7 cores | Blocking | Crosstalk per slot | Mean crosstalk at establishment | Mean GSNR margin | External fragmentation |
|---|---|---|---|---|---|---|---|
| `core_first` | 226 | 245 | 0.9 % | 0.79 | −29.9 dB | 1.28 dB | 0.65 |
| `opposite_ends` | 225 | 246 | 0.9 % | 0.75 | −30.2 dB | 1.32 dB | 0.64 |
| `spectrum_first` | 215 | 227 | 1.2 % | 0.96 | −28.2 dB | 1.22 dB | 0.63 |
| `least_crosstalk` | 200 | 201 | 2.1 % | 0.55 | −34.6 dB | 1.95 dB | 0.70 |

Avoiding the crosstalk and keeping the spectrum compact conflict: `least_crosstalk` has the
least exposure and the largest margin, but it scatters the lightpaths over the cores and
carries the least traffic. With `core_first` the first core is 50 % occupied and holds 54 % of
the lightpaths, and the centre core, the last one, is 22 % occupied and holds 2.5 %.

**Core switching**, 7 cores: 251 Erlang per core at 1 % blocking with `"first_fit"` and 248
with `"least_crosstalk"`, against 245 with core continuity, and 1.9 % instead of 2.6 %
blocking at 300 Erlang per core. With these heuristics the gain is small, as the literature
finds for seven cores [16].

**Established lightpaths**, 7 cores, 180 and 240 Erlang per core, `measure_disruptions=True`
(2 seeds of 10,000 requests):

| `setup_margin_db` | `protect_established` | Request blocking | Disruptions per request |
|---|---|---|---|
| 0 | no | 0.4 % and 0.9 % | 0.22 and 0.21 |
| 1 | no | 1.8 % and 2.5 % | 0.024 and 0.022 |
| 1 | yes | 1.9 % and 2.7 % | 0 |

A first fit that takes the most efficient format without any margin leaves lightpaths that
later arrivals push below their limit, through the NLI in their own core and the crosstalk
from the adjacent ones. One decibel of margin for new lightpaths removes nine tenths of the
disruptions, and protecting the established lightpaths the rest, for 0.1 to 0.2 percentage
points of blocking.

![Crosstalk and GSNR versus distance](img/multicore_crosstalk_profile.png)

`examples/multicore/crosstalk_profile.py` draws the crosstalk and the GSNR of a lightpath whose
neighbours are all lit, for a fully loaded line of 80 km spans. After 3,200 km the six
neighbours of a centre core at −60 dB/km give −17.4 dB of crosstalk and 1.3 dB of GSNR penalty;
the measured 7-core fibre of [2], at −69.7 dB/km, gives −27.1 dB and 0.2 dB.

## Limitations

- **Mean crosstalk.** Its fluctuation in time and with the wavelength is not simulated;
  `xt_margin_db` shifts the level.
- **Adjacent cores only.** The crosstalk between cores that are not adjacent is neglected, as
  in all the studies followed here. A weighted adjacency can include it.
- **Identical cores.** They differ only in their neighbours. Heterogeneous cores and
  core-dependent loss or noise figures are not modelled.
- **No counter-propagation.** Alternating the direction of adjacent cores reduces the
  crosstalk by some 25 dB [17], but not every layout can be interleaved, and it needs another
  assignment of cores to directions than the bidirectional lightpaths used here.
- **No nonlinear interaction between cores**, which is negligible in weakly-coupled fibres at
  the usual powers.
- **Weak coupling.** Coupled-core fibres, in which the crosstalk is undone by signal
  processing, need another model.
- **One number is as good as its source.** Crosstalk measured on a spool need not hold for a
  cabled, straighter fibre, and values quoted without their convention can be wrong by 3 to
  20 dB. This, not the formula, is the main uncertainty.
- **Core switching** chooses the core of each link by a local rule. It does not search for the
  best core path, and the fragmentation damage of a candidate is computed on the slots that
  are free in some core of every link.
- **Nodes.** The loss, noise and crosstalk of the switches and the cost of core switching are
  not modelled, beyond the ROADM terms of [physical_layer.md](physical_layer.md).
- **One lightpath, one core.** Spatial super-channels and the joint switching of all the cores
  are not available.
- **C band.** The fibre parameters are constant and there is no Raman scattering between
  channels.

## References

1. R. S. Luis, G. Rademacher, B. J. Puttnam, D. Semrau, R. I. Killey, P. Bayvel, Y. Awaji, and
   H. Furukawa, "Crosstalk Impact on the Performance of Wideband Multicore-Fiber Transmission
   Systems," *IEEE J. Sel. Topics Quantum Electron.*, vol. 26, no. 4, art. 4400609, 2020,
   doi: 10.1109/JSTQE.2020.2975662.
2. T. Hayashi, "Multi-Core Fiber for High-Capacity Spatially-Multiplexed Transmission,"
   doctoral thesis, Hokkaido University, 2013, doi: 10.14943/doctoral.k11075.
3. J. Pinto-Rios, B. Dumas Feris, C. Vasquez, et al., "Benchmarking Framework for Resource
   Allocation Algorithms in Multicore Fiber Elastic Optical Networks," *J. Opt. Commun.
   Netw.*, vol. 16, no. 11, pp. G11–G27, 2024, doi: 10.1364/JOCN.534257.
4. Y. Teng, C. Natalino, H. Li, et al., "Deep-Reinforcement-Learning-Based RMSCA for Space
   Division Multiplexing Networks with Multi-Core Fibers [Invited Tutorial]," *J. Opt. Commun.
   Netw.*, vol. 16, no. 7, pp. C76–C87, 2024, doi: 10.1364/JOCN.518685.
5. Yu Wang, Yanze Wang, S. Zhang, et al., "Record capacity-distance product achieved in weakly
   coupled 4-core fiber transmission with integrated amplification for next-generation
   submarine systems [Invited]," *Chin. Opt. Lett.*, vol. 24, no. 7, art. 070006, 2026,
   doi: 10.3788/COL202624.070006.
6. X. Zhang, Q. Tian, X. Xin, et al., "Discrete Soft Actor-Critic Algorithm With
   Heuristic-Based Action Mapping for RMSCA in MCF-EONs," *J. Lightw. Technol.*, vol. 43,
   no. 24, pp. 10849–10862, 2025, doi: 10.1109/JLT.2025.3617511.
7. M. Klinkowski, P. Ksieniewicz, M. Jaworski, G. Zalewski, and K. Walkowiak, "Machine
   Learning Assisted Optimization of Dynamic Crosstalk-Aware Spectrally-Spatially Flexible
   Optical Networks," *J. Lightw. Technol.*, vol. 38, no. 7, pp. 1625–1635, 2020,
   doi: 10.1109/JLT.2020.2967087.
8. I. Brasileiro, L. Costa, and A. Drummond, "A survey on Crosstalk and Routing, Modulation
   Selection, Core and Spectrum Allocation in Elastic Optical Networks," arXiv:1907.08538,
   2019.
9. S. Behera, G. Savva, K. Manousakis, and G. Ellinas, "Impairment-Aware Routing, Modulation,
   Spectrum, and Core Allocation with Bit Loading in Spectrally–Spatially Flexible Optical
   Networks," *J. Opt. Commun. Netw.*, vol. 15, no. 6, pp. 318–332, 2023,
   doi: 10.1364/JOCN.482708.
10. J. C. Lacerda Jr., A. G. Morais, A. V. T. Cartaxo, and A. C. B. Soares, "A New Algorithm to
    Mitigate Fragmentation and Crosstalk in Multi-Core Elastic Optical Networks," *Photonics*,
    vol. 11, no. 6, p. 504, 2024, doi: 10.3390/photonics11060504.
11. C. Rottondi, P. Martelli, P. Boffi, L. Barletta, and M. Tornatore, "Crosstalk-Aware Core
    and Spectrum Assignment in a Multicore Optical Link With Flexible Grid," *IEEE Trans.
    Commun.*, vol. 67, no. 3, pp. 2144–2156, 2019, doi: 10.1109/TCOMM.2018.2881697.
12. F. Arpanaei, M. R. Zefreh, C. Natalino, et al., "Ultra-High-Capacity Band and Space
    Division Multiplexing Backbone EONs: Multi-Core versus Multi-Fiber," *J. Opt. Commun.
    Netw.*, vol. 16, no. 12, pp. H66–H78, 2024, doi: 10.1364/JOCN.533086.
13. M. Koshiba, K. Saitoh, K. Takenaga, and S. Matsuo, "Analytical Expression of Average
    Power-Coupling Coefficients for Estimating Intercore Crosstalk in Multicore Fibers," *IEEE
    Photon. J.*, vol. 4, no. 5, pp. 1987–1995, 2012, doi: 10.1109/JPHOT.2012.2221085.
14. G. Rademacher, R. S. Luís, B. J. Puttnam, Y. Awaji, and N. Wada, "Crosstalk dynamics in
    multi-core fibers," *Opt. Express*, vol. 25, no. 10, art. 12020, 2017,
    doi: 10.1364/OE.25.012020.
15. L. Alvarez de Lima and G. Sousa Pavani, "Crosstalk- and Fragmentation-Aware Survivable
    Routing, Modulation, Space, and Spectrum Assignment Using Ant Colony Optimization,"
    *Comput. Netw.*, vol. 249, art. 110513, 2024, doi: 10.1016/j.comnet.2024.110513.
16. R. Rumipamba-Zambrano, F.-J. Moreno-Muro, P. Pavón-Marino, J. Perelló, S. Spadaro, and
    J. Solé-Pareta, "Assessment of Flex-Grid/MCF Optical Networks with ROADM Limited Core
    Switching Capability," in *Proc. Int. Conf. Optical Network Design and Modeling (ONDM)*,
    2017, doi: 10.23919/ONDM.2017.7958556.
17. T. Matsui, Y. Sagae, Y. Yamada, K. Nakajima, Y. Matsuo, T. Inoue, K. Katayama, and
    Y. Inada, "High Figure-of-Merit Multi-Core Fiber with Standard Cladding Diameter for
    10,000 km-class Submarine Transmission," *IET Conf. Proc.*, vol. 2023, no. 34, pp. 52–55,
    2023, doi: 10.1049/icp.2023.1845.
