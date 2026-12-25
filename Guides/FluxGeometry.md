# Meteor flux, population index and ZHR with the per-block geometry

With the option `--block-geometry`, RMS computes the flux of a meteor shower in a new way:

- The sensitivity of the cameras to **meteors** is measured with meteors. The usual calculation takes it from stars,
  which makes the limiting magnitude about 2.5 mag too faint and the fluxes at a given magnitude about three times too
  low.
- Every part of the field of view gets its own distance, angular speed and sensitivity, without counting any of them
  twice.
- The population index is measured from the data, with an uncertainty, and can change along the activity.
- The main result is the flux at the limiting magnitude of the cameras, about +1.5. It hardly depends on the population
  index. The flux at +6.5 and the ZHR are derived from it, and their uncertainty due to the index is shown.

The fluxes aren't adjusted to visual, video or radar rates. Only the scale of the ZHR is, because the ZHR is defined by
what visual observers see: one number for all showers was [calibrated with published visual
ZHRs](#calibration-of-the-zhr).

The option is off by default. The usual calculation gives the same numbers as before, with two exceptions. A clear
period of 60 to 90 minutes at the end of the night is now used like every other one (issue #940). It was left out
before. And stored collecting areas which don't agree with the mask or the platepar of the night are computed again,
with a threshold in the middle for grey masks.

**Contents:** [Running it](#running-it) · [Exposure of a camera](#exposure-of-a-camera) · [Limiting magnitude for
meteors](#limiting-magnitude-for-meteors) · [Population index](#population-index) · [Magnitude
distribution](#magnitude-distribution) · [Fluxes and ZHR](#fluxes-and-zhr) · [Calibration of the
ZHR](#calibration-of-the-zhr) · [Overview graph and table](#overview-graph-and-table) · [Results](#results) ·
[Checks](#checks) · [What remains open](#what-remains-open) · [Changes to the earlier
formula](#changes-to-the-earlier-formula)

## Running it

Run it on copies of the station nights and with separate folders, because RMS can write files into the night folders.
For example, from the RMS directory with the environment active:

```bash
python -m Utils.FluxAuto /scratch/nights --time 20251214_000000.000000 --shower GEM \
    --block-geometry --metadir /scratch/geometry/meta --outdir /scratch/geometry/plots \
    --csvdir /scratch/geometry/csv --flux-cache /scratch/geometry/flux.sqlite --cpucores 2
```

`Utils.FluxBatch` has the same option. Points to note:

- The time is in UTC. Without `--shower` the active showers are chosen automatically. `--skipallyear` computes only the
  reference year.
- FluxAuto measures the population index with all years together and uses it for every single year. Together with
  `--shower`, the options `--popindex` or `--massindex` replace the measurement by a fixed value without an uncertainty.
  FluxBatch measures the index from the nights it's given, or uses the mass index if there's one in the batch file.
- The tables of the stations are kept separate from those of the usual calculation, in `<station>/<night>/block-v4_s=…`
  in the folder given with `--metadir`, or in the folder of the night without this option. The names contain the mass
  index and a code for the settings of the limiting magnitude, so tables computed with other settings aren't used.
  Delete these folders if masks, calibration or the selection change.
- FluxAuto uses the short bins of FluxBatch, 0.5 to 12 hours with at least 50 meteors, instead of the longer ones in the
  shower table. The smooth curve averages the noise, and long bins would only flatten narrow maxima. Bins given with
  `--binning` are used unchanged.
- The collecting areas stored with the nights are compared at one height with the present mask and platepar. If they
  don't agree within 2%, they are computed again, and the stored file stays as it is. Before June 2022 the stored areas
  covered only a part of the image if there was no mask. This check also works in the usual calculation, but that one
  first looks for tables from earlier runs (`flux_fixed_bins_*`), which can contain fluxes with the wrong areas. Delete
  them or use a new folder for `--metadir`.
- Pixels of the mask above 127 count as open sky. Some masks were painted with a dark grey instead of black, or with a
  light grey instead of white.
- Without explicit output folders the products of FluxAuto go to `block-v4` in the data directory. Explicit folders are
  used as given, so don't share them with the usual products.

## Exposure of a camera

The field of view is divided into blocks. A meteor of the shower which appears in a block at the distance $R$ is
recorded if its magnitude at 100 km is brighter than the limiting magnitude $m$ of the block, see the next section. The
exposure of the camera, expressed as the area in which all meteors brighter than +6.5 would be recorded, is

$$
E = t \, \sin^{\gamma} h \sum_i A_i \, w_i \, r^{\,m_i - 6.5} ,
$$

where $A_i$ is the area of block $i$ on a layer of the atmosphere, $w_i$ the share of the meteors at this height, $r$
the population index, $h$ the elevation of the radiant, $\gamma = 1.5$ the zenith exponent and $t$ the clear time.
Cameras with bright limits have a slightly smaller exposure, see [Magnitude distribution](#magnitude-distribution). The
flux of all meteors brighter than +6.5 is the number of recorded meteors divided by the sum of the exposures of all
cameras.

Blocks closer than 15° to the radiant, slower than 4° per second or lower than 20° above the horizon are left out, and
so are the meteors with their middle in them.

The mean of $m_i$ weighted by the exposure is the *mean LM of the field*, $\bar m$. Changing the index changes the
exposure by $r^{\,\bar m - 6.5}$, so the flux at $\bar m$ doesn't depend on the index in the first order.

## Limiting magnitude for meteors

### Why not from the stars

The limiting magnitude for stars is judged on averages of 256 frames. A meteor is seen on a few single frames, which
have much more noise. A limit for meteors has to be measured with meteors.

### Measurement

Meteors recorded from several sites have a known position and brightness. For each of them, and for each camera which
had it in its field of view, we asked whether this camera recorded it as well. The brightness comes from the cameras at
least at two other sites, so it's independent of the tested camera. There are 116,122 such views by 481 cameras from
eleven nights in five regions between 2021 and 2026, mostly of Geminids and Perseids.

The share of recorded meteors rises from 0 to 93% within about 1.5 mag. The magnitude at which half of them are recorded
is

$$
m = p_0 - 7.15 - 0.124\,k - 0.87 \log_{10}\frac{P}{15.6} - 5.65 \log_{10}\frac{R}{100\,\mathrm{km}}
- 0.5 \max\left(0,\; 2.5 \log_{10}\frac{T}{2.5}\right) - V - X ,
$$

| Symbol | Meaning |
|---|---|
| $p_0$ | photometric zero point |
| $k$ | `min_patch_intensity_multiplier`, which rejects faint meteors by their peak brightness (0 with the machine learning filter, 2.5 was the default between March 2020 and November 2022) |
| $P$ | plate scale in px/deg, at most 50 |
| $R$ | distance. 5 of the 5.65 is the inverse square law |
| $T$ | trail during one frame in units of the star width (FWHM) |
| $V, X$ | vignetting and extinction |

The settings are in `FluxConfig` in `Utils/Flux.py`. For population indices around 1.9 a sharp limit at $m$ gives the
same number of meteors as the measured, gradual one within 2%.

### What it means

- The limit follows the photometric zero point one to one. The detector needs a fixed brightness on the image, about 720
  levels in one frame under a dark sky.
- Only half of the drop in the surface brightness of a long trail is lost, because a longer trail is easier to find.
- Long lenses gain less than their zero point promises.
- Single cameras scatter by 0.37 mag around the formula. That averages out in the network.

### Brightness cut

The views of triangulated meteors gave a loss of 0.44 mag for cameras with a multiplier above 1.5. The numbers of
meteors of cameras which observed at the same time gave less, and so did two more checks (see [Checks](#checks)). The
formula uses the limit from the triangulated meteors for the cameras with a multiplier of 2.5, and the numbers of
simultaneous cameras for the difference between the settings. The cameras without the cut are thus 0.13 mag less
sensitive than the triangulated meteors say.

### Moonlight and twilight

A camera records fewer meteors under a bright sky than its limiting magnitude and its field of view promise. The
collecting area is therefore multiplied by the share of the meteors which is still recorded (`brightSkyEfficiency`),

$$
e^{-s}, \quad s = \sqrt{\left(0.40\,\frac{M}{M + 5}\right)^2 + \left(0.72\,\frac{T}{T + 8}\right)^2} .
$$

- $M$ is the brightness of the moonlight in the middle of the field of view, relative to the dark sky. It depends on the
  phase and the elevation of the Moon, on its distance from the field and on the elevation of the field (Krisciunas &
  Schaefer 1991, PASP 103, 1033). While the Moon rises from -2° to +6°, the light grows evenly.
- $T$ is the brightness of the twilight, $2^{h + 14}$ for a Sun at the elevation $h$ in degrees. The twilight is as
  bright as the dark sky when the Sun is 14° below the horizon, and it doubles with every degree.

The background level in the images of 2400 nights confirms the dependence on the phase and on the distance for the Moon.
The rule for the rising Moon and the one for the twilight were measured with these images.

| Sky | $M$ or $T$ | Meteors lost |
|---|---|---|
| half Moon at 40° elevation, field 90° away | 1.4 | 8% |
| full Moon at the same place | 15 | 26% |
| Sun at -16° | 0.25 | 2% |
| Sun at -14° | 1 | 8% |
| Sun at -12° | 4 | 21% |
| Sun at -10° | 16 | 38% |

The loss was measured with the numbers of shower meteors which cameras recorded in the same hour under different skies.
The activity is the same for all of them. 1.5 million meteors of nine showers between 2019 and 2026 were used, with a
free activity for every hour and a free sensitivity for every camera and season. Without any formula, $s$ is

| $M$ | 0.27 | 0.73 | 1.5 | 2.9 | 5.4 | 8.9 | 13 | 22 |
|---|---|---|---|---|---|---|---|---|
| $s$ | 0.03 | 0.07 | 0.09 | 0.13 | 0.18 | 0.20 | 0.22 | 0.26 |
| Uncertainty | 0.01 | 0.01 | 0.02 | 0.02 | 0.01 | 0.02 | 0.02 | 0.03 |

| $T$ | 0.21 | 0.50 | 1.0 | 2.0 | 4.0 | 7.6 | 15 |
|---|---|---|---|---|---|---|---|
| $s$ | 0.03 | 0.04 | 0.06 | 0.14 | 0.25 | 0.33 | 0.45 |
| Uncertainty | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.02 | 0.02 |

- After the correction the cameras under a bright and under a dark sky agree within 2 to 3%, at every brightness.
- The loss is the same for fast and slow showers, for showers with many and with few faint meteors, and in all years.
  That's why it is a share of all meteors and not a change of the limiting magnitude.
- Meteors close to the limit are lost more often, but brighter ones are missing as well. Short and long meteors are lost
  alike.
- The photometric zero point drops by up to 0.2 mag in strong moonlight. This is already contained in $p_0$.
- One test disagrees. The meteors which were recorded from several sites show only 10 to 30% of this loss. Such a meteor
  is only known when two other cameras recorded it under the same bright sky, so the test misses the meteors which all
  cameras lose. This may be the reason, but it isn't proven.
- The correction has to be measured again when the detection of meteors or the test for clouds changes.

## Population index

A more sensitive camera sees more meteors, and the population index says how many more. All cameras observing in the
same 5 minutes are under the same shower. The way they share the recorded meteors depends on their exposures and
limiting magnitudes and on the index, but not on the activity. `Utils/FluxIndex.py` finds the index which makes the
shares most likely. No magnitudes of single meteors are used. The index is defined for meteors of +1.5 and fainter. The
exposures already contain the smaller number of bright meteors, so the index doesn't depend on the limits of the
cameras.

Only cameras in the same part of the world are compared (Europe and Africa, the Americas, Asia and the Pacific). Each of
these parts has its own set of cameras and only sees some hours of the activity. If they are compared with each other,
their differences look like a change within a day. For example, the Quadrantids of 2025 seem to have a deep dip some
hours after the maximum, but it only comes from the cameras in Korea and Japan. They gave 1.20 ± 0.15 between 283.2° and
283.6°, while the European cameras gave 2.24 ± 0.23.

The measurements scatter, so they are not used directly:

- **Level.** The value of the shower table is taken as a first guess with an uncertainty of 30%. Its weight is 2 to 3%
  for the showers with at least three years, and 5 to 16% for those with one or two.
- **Dip.** The index is described by a constant and one dip, after which it returns to the same constant. This is what a
  dense core with larger particles in a wide background looks like. The dip is a Gaussian in $\ln r$, so there are four
  numbers per shower: the level and the depth, time and width of the dip. All years are fitted together. The curves for
  all times and widths are averaged, weighted by how probable each one makes the measurements. A clear dip is thus shown
  in full, an uncertain one in part, and noise gives a flat line. A rise is allowed as well and is as probable as a dip
  before the measurement. The dip can't be much narrower than the activity itself, because it would then follow the
  cameras which observe at different hours.
- **Cameras.** Every camera records about 27% more or fewer meteors than expected, always in the same direction. This is
  the largest error if there are only a few cameras.
- **Years and regions.** The level of a single year in one part of the world is off by about 11% because the set of
  cameras changes, so single years use the curve from all years. The points of every year and region are drawn scaled to
  this level.
- **Uncertainty.** It includes the statistical errors, the scatter of the cameras and of the years, and 7% for the
  limiting magnitudes and the number of bright meteors.

The showers with signs of a dip:

| Shower | Index outside the dip | Lowest index | Solar longitude | From the activity maximum | Odds for a dip | Odds without chance alignments |
|---|---|---|---|---|---|---|
| GEM | 2.27 | 1.70 ± 0.09 | 262.6° ± 0.1° | 0.5° after | more than 1000 to 1 | more than 1000 to 1 |
| PER | 1.68 | 1.48 ± 0.08 | 141.6° ± 0.5° | 1.5° after | 152 to 1 | 15 to 1 |
| LEO | 1.61 | 1.30 ± 0.13 | 236.8° ± 1.2° | 1.1° after | 8 to 1 | 6 to 1 |
| LYR | 2.24 | 1.85 ± 0.10 | 32.0° ± 0.4° | 0.3° before | 7 to 1 | 4 to 1 |
| QUA | 2.10 | 1.78 ± 0.10 | 282.9° ± 0.6° | 0.1° before | 4 to 1 | 1 to 1 |

The odds say how much more probable the measurements are with a dip than with a constant index. Odds of 3 to 1 are weak
evidence and those above 20 to 1 are strong. For the last column, the estimated share of meteors which are aligned with
the radiant by chance was taken out (see [Checks](#checks)).

- **Geminids.** The dip is certain. The cameras in Europe, the Americas and Asia show it at the same time (262.5° to
  262.6°) and with the same lowest index (1.7 to 1.8). It comes half a day after the maximum of the activity.
- **Perseids.** The dip is probable. Most of the evidence comes from 2021, though not from the outburst itself. Without
  2021 the odds are only 4 to 1.
- **Leonids, Lyrids and Quadrantids.** A dip is possible. More years will show if it's real. Most of the evidence for
  the Quadrantids comes from the sporadic meteors in the wings.
- **Ursids.** They were only observed for half a day. The index falls from 2.05 to 1.7 in this time, with odds of 3 to
  1.
- **Other showers.** The index of the eta Aquariids, Orionids, Southern delta Aquariids and the minor showers doesn't
  change significantly.

The index of all showers:

| Shower | Measured index (±1σ) | Shower table | From the brightness of the meteors at +1.5 |
|---|---|---|---|
| QUA | 1.86 (1.70–2.02) | 2.10 | 2.06 |
| LYR | 1.94 (1.78–2.12) | 2.10 | 2.23 |
| ETA | 1.98 (1.81–2.16) | 2.10 | 1.98 |
| SDA | 2.18 (2.00–2.37) | 2.30 | 2.24 |
| PER | 1.63 (1.50–1.77) | 2.00 | 1.83 |
| KCG | 2.31 (2.06–2.60) | 2.10 |  |
| ORI | 1.96 (1.80–2.13) | 2.20 | 1.94 |
| NTA | 2.54 (2.30–2.80) | 2.30 |  |
| LEO | 1.47 (1.33–1.63) | 2.90 | 1.40 |
| AND | 3.50 (3.11–3.94) | 2.50 |  |
| HYD | 2.05 (1.80–2.33) | 3.00 | 2.03 |
| GEM | 1.98 (1.82–2.15) | 1.90 | 1.99 |
| URS | 1.80 (1.60–2.02) | 1.70 | 2.25 |

The last column is an independent check. It comes from the measured magnitudes of 1.8 million meteors.

## Magnitude distribution

The index isn't the same for all magnitudes. For the Geminids it's about 1.9 at the limit of the cameras, 2.4 at
magnitude 0 and more than 3 at −2, so there are fewer bright meteors than a power law predicts. $\ln r$ grows by about
0.16 per magnitude toward bright meteors for nearly all showers. There are two independent measurements, and the first
one is much more precise:

- The magnitudes of the meteors, corrected for saturation. Different selections gave values between 0.12 and 0.18.
  Sporadic meteors don't show it (0.01 ± 0.02), so it isn't caused by the cameras.
- The numbers of meteors of cameras which observed at the same time, without any magnitudes. They give 0.15 ± 0.06 for
  limits brighter than +1.5 if the sensitivity of short and long lenses is left free. Otherwise they give 0.05 ± 0.07.

The number of meteors brighter than $M$ is thus

$$
F(M) = F(6.5) \, r^{\,M - 6.5} \exp\left(-0.08 \, \max(0,\; 1.5 - M)^2\right) ,
$$

which is `cumulativeFluxRatio` in the code. It's used in three places:

- In the exposures. Without it, the index and the flux at +6.5 of showers which were observed with bright limits come
  out too high, for example by 8% and by a factor of 1.5 for the Perseids. The flux at the limit of the cameras changes
  by a few percent only.
- In the flux at the limit of the cameras.
- In the ZHR, because visual observers mostly see meteors which are bright for the cameras. At the same flux at +6.5 the
  ZHR is 20 to 50% lower than with a power law.

For meteors fainter than +1.5 a power law is assumed. This can't be tested well with these cameras, see [What remains
open](#what-remains-open).

## Fluxes and ZHR

1. **Flux at the mean limiting magnitude of the cameras.** This is what the cameras measure.
2. **Flux at +6.5.** This is an extrapolation by 5 magnitudes with the measured index, so 9% in the index change the
   flux by a factor of 1.6.
3. **ZHR.** It's the number of meteors which a visual observer would see. The area in which an observer notices meteors
   is computed from the perception probabilities of Koschack & Rendtel (1990) for each magnitude, multiplied by the flux
   and added up (`calculateVisualZHR`). The usual conversion assumes a power law.

The ZHR needs one more number, which the cameras can't measure: how much fainter visual observers see the same meteors.
This number is

$$
m_{eye} - m_{camera} = 1.9 + 2.5 \log_{10} \frac{v}{50~\mathrm{km/s}} ,
$$

where $v$ is the apparent speed of the shower (`visualMagOffset`). It's 1.5 mag for the Geminids, 2.1 mag for the
Perseids and 2.2 mag for the Orionids. **0.3 mag more make the ZHR 20 to 25% lower.** The fluxes don't depend on it.
Every graph with a ZHR and the header of the table give the number which was used.

## Calibration of the ZHR

The difference between the eye and the cameras was adjusted so that the ZHRs agree with those of visual observers. It's
the only number of the calculation which comes from other observations, and it's the same formula for all showers and
years.

**Visual data.** 303 ZHRs in 23 published profiles and maxima of eight showers between 2020 and 2025. Most are from the
visual meteor database of the International Meteor Organization (source: IMO, www.imo.net), the others from the analyses
by K. Miskotte. They are listed below. Values given only as graphs were read from the graphs. Moonlight makes visual
ZHRs too low, so the six profiles which were observed while the Moon was more than two thirds illuminated were left out
of the fit. They are only a check.

**Fit.** The smooth ZHR curves of this calculation were computed for differences between 0 and 3.5 mag and compared with
the visual values at the same times. Values below 30% of the maximum were left out, because the backgrounds of other
meteors differ there. The errors are the statistics of the visual ZHRs, their scatter, the error of the curves, and 20%
for the choices made in a visual analysis.

![ZHR of twelve seasons and visual ZHRs](media/zhr_calibration.png)

*Smooth ZHR curves with the calibration for all showers (black, with their errors) and the visual ZHRs observed without
strong moonlight.*

| Shower | Speed (km/s) | Visual data | Difference which fits best (mag) | Formula | ZHR / visual ZHR |
|---|---|---|---|---|---|
| Ursids | 35 | 2025 (Miskotte) | 0.8 ± 0.4 | 1.5 | 0.62 ± 0.17 |
| Geminids | 36 | 2020, 2025 (IMO, Miskotte) | 1.5 ± 0.2 | 1.5 | 0.99 ± 0.14 |
| Southern delta Aquariids | 42 | 2025 (Miskotte) | 2.0 ± 0.3 | 1.7 | 1.25 ± 0.32 |
| Quadrantids | 42 | 2020, 2022, 2025 (IMO, Miskotte) | 1.7 ± 0.2 | 1.7 | 1.02 ± 0.14 |
| Lyrids | 48 | 2022, 2025 (IMO) | 1.8 ± 0.2 | 1.9 | 0.96 ± 0.19 |
| Perseids | 60 | 2020, 2021 (IMO, Miskotte) | 2.2 ± 0.2 | 2.1 | 1.06 ± 0.17 |
| Orionids | 67 | 2020 (IMO) | 2.2 ± 0.3 | 2.2 | 0.97 ± 0.23 |
| eta Aquariids | 67 | 2021, 2025 (IMO) | 2.2 ± 0.2 | 2.2 | 0.99 ± 0.21 |

- The constant is 1.89 ± 0.08 mag. It stays between 1.87 and 1.93 mag if any single shower is left out, and it's 1.87
  mag with the profiles observed in moonlight.
- **The difference grows with the speed.** If the factor in front of the logarithm is free, it's 2.8 ± 0.8. The value
  2.5 was chosen, because it means that the brightness for the eye relative to the camera is inversely proportional to
  the speed. A constant difference is clearly worse (the AICc is higher by 10.5): the Orionids, eta Aquariids and
  Perseids would be 25 to 40% too high and the Geminids 20% too low. If the speeds are exchanged at random between the
  showers, 0.2% of the permutations give such a strong trend.
- The ZHRs of the eight showers agree with the visual ones within 19% (RMS), and within 9% without the Ursids, which
  were compared during a short outburst only.
- Showers slower than 35 km/s weren't available, so the ZHRs of the Northern Taurids, kappa Cygnids and Andromedids are
  extrapolated.

![Difference between the eye and the cameras](media/zhr_offset.png)

*Difference between the eye and the cameras which every visual profile needs, against the speed of the shower. The grey
band is ±0.2 mag around the formula. The squares are single sessions in which the same meteors were seen by eye and
recorded with image intensifiers (Molau 1995, Shigeno & Toda 2008).*

**What the number contains.** It's an empirical calibration of the ZHR and not only a difference of colours. These
causes are known or possible, but only the first three have a known size:

- Meteors are red. The colour of the glowing gas (4000 to 5500 K, compared with stars) makes them 0.3 to 0.8 mag
  brighter for a camera without a filter than for the eye.
- The same meteors were 0.5 to 1.2 mag fainter for visual observers than for video cameras with image intensifiers
  (Molau 1995; Shigeno & Toda 2008).
- Visual ZHRs are computed with a zenith exponent of 1.0 and ours with 1.5. This is worth 0.17 mag.
- The perception probabilities of visual observers, and any error of the scale of our fluxes (15% correspond to 0.2
  mag), end up in the same number.
- The speed: the emission of the air grows with it. Part of this light is in the near infrared, which the cameras see
  and the eye doesn't, for example the oxygen line at 777 nm. In fireballs this line has only 0.4% of the light at 35
  km/s and 3% at 67 km/s (relation of Vojáček et al. 2022), so it makes them brighter by less than 0.03 mag. The formula
  needs 0.7 mag. For this the near infrared light of fast meteors would have to be about three times as strong as that
  of the glowing gas. The line alone isn't enough, but all lines and bands of oxygen and nitrogen in the red and near
  infrared together may be, because some small fast meteors show only lines of the air (Vojáček et al. 2015). This
  hasn't been measured for meteors of magnitude +1.5.
- The speed again: the eye may see fast meteors fainter, because it spreads their light over a longer trail. The few
  direct comparisons don't show this, with 0.5 and 0.7 mag for Perseids and 1.0 mag for Geminids.

**What it means.** The level of these ZHRs isn't independent of the visual observations any more, so it can't be used to
check them. The shape of the profiles, their times and the ratios between years are independent, and so are all fluxes.

**Sources of the visual ZHRs.** J. Rendtel in Meteoros 3/2020 and 3/2021 (Quadrantids), 10/2020 (Perseids), 2/2021
(Geminids), 6/2021 and 6/2022 (Lyrids), 11-12/2021 (Orionids), 3/2022 and 3/2025 (Quadrantids), 5/2025 (Lyrids), 7/2025
(eta Aquariids) and 10/2025 (Perseids); Rendtel 2022, WGN 50:26 (Orionids 2020); IMO Meteor Shower Calendar 2027 (eta
Aquariids 2020 and 2021); Vida et al. 2022, MNRAS 515:2322 (Perseids and Geminids 2021); Abe et al. 2026,
arXiv:2611.30331 (Geminids 2025); Miskotte in eMetN (Geminids 2020, Perseids 2021, Quadrantids, Southern delta Aquariids
and Ursids 2025). Comparisons and spectra: Molau 1995, WGN 23:225; Shigeno & Toda 2008, WGN 36:79; Vojáček et al. 2015,
A&A 580, A67; Vojáček et al. 2022, A&A 668, A102.

## Overview graph and table

![Overview of the Geminids in 2021](media/flux_overview.png)

From top to bottom:

1. Flux at the mean limiting magnitude of the cameras.
2. ZHR. The legend gives the difference between the eye and the cameras which was used.
3. Population index: the points measured in the plotted years, and the curve which is used, with its uncertainty. The
   maximum of the activity is marked, so that it can be compared with a dip of the index.
4. Flux extrapolated to +6.5.
5. Coverage: time-area product, numbers of meteors and of cameras.
6. Elevation and distance of the radiant, and the illuminated part of the Moon.
7. Angular speed and limiting magnitude.

- **Red curve.** Smooth activity (`smoothActivity`). At every position a straight line is fitted to the points around
  it. The whole season has one width of this smoothing, the one with the smallest expected error of the curve. This
  error follows from the differences between the points and the curve and from the known errors of the points (Mallows
  1973, Technometrics 15, 661). The penalty for narrow widths is 1.4 times larger than in this method, so that the curve
  doesn't follow the noise (Kim & Gu 2004, J. R. Stat. Soc. B 66, 337). Another width is only used where it's clearly
  better, for example during an outburst. The points within half a degree decide on this, but at least 15. An error
  which is the same for the whole season doesn't influence the width, because it only scales the curve. The width is 1.4
  hours in the Perseid outburst of 2021, 18 hours for the Geminids and 44 to 69 hours for the Orionids, eta Aquariids
  and Southern delta Aquariids if the whole season was observed. Short gaps are bridged by straight lines, and there's
  no curve in long ones. The peak is given in the legend and in the header of the table. Use this peak. The highest
  single point is nearly always too high. If the curve doesn't fall by more than its error on both sides, the legend and
  the table say that the maximum may be outside the data.
- **Mean instead of a curve.** One or two nights often can't tell if the activity has changed, because the cameras see
  the radiant at another elevation and through other clouds every hour. The curve is only drawn if it describes the
  points better than a constant rate by 2 ln(B) > 6. Otherwise the graph and the table give the mean of the points and
  its error.
- **Error bars.** They have three parts:
  - The same meteor is often recorded by several cameras, and each of them counts it. This doesn't bias the flux, but
    the numbers scatter more than independent counts. The variance is measured from the differences between successive
    intervals of 5 minutes (`measureCountScatter`) and is typically 2 to 4 times the Poisson value.
  - Every camera records too many or too few meteors by a factor which doesn't change. The scatter between cameras is
    27% (`CAMERA_SCATTER`, measured together with the population index; the scatter of the points around the smooth
    curves gives 25 to 30%). All cameras of a country share another 10% (`COUNTRY_ERROR`). So a point is uncertain if
    only a few cameras or one country observed, and points with the same cameras share this error (`combineCameras`).
  - Some errors last for hours and are the same for all cameras which observe at the time, for example due to thin
    clouds. They are 7% (`COMMON_ERROR`) and last for about 2 hours. When the radiant is low, the error of the zenith
    exponent is added (0.2, `ZENITH_EXPONENT_ERROR`). It's 14% at an elevation of 30° and 27% at 15°, and it doesn't
    average out during the season.

  The smooth curve takes all these errors into account. Otherwise it would follow them. They describe the scatter of the
  points around broad smooth curves best (maximum likelihood, 24 seasons of 11 showers).
- **Blue bars.** Uncertainty of the population index. It's common to all points and moves them together.

The CSV table has the usual columns, followed by the end of the bin, the number of cameras, the mean LM of the field,
the index with its limits, and the limits of the fluxes and the ZHR for this uncertainty.

## Website

`Utils.FluxAuto` writes the page with the current activity (`generateWebsite`). With the per-block geometry, there are
three graphs for every shower: the flux at the mean limiting magnitude, the ZHR and the population index. The points are
the measurements, and the black lines are the usual activity of the shower and the index which is used. Neighbouring
bins are averaged in these graphs until they cover 1/150 of the activity period and contain 50 meteors, because the
error bars of a whole season would cover everything else. The full graphs and the tables contain every bin. The page
states the equation for the magnitudes of the eye given above.

**Usual activity.** The file `share/flux_activity.csv` describes the annual showers without outbursts. The flux and the
ZHR are the sum of a constant background and of one or two components with the shape

$$
\frac{1}{F} = \frac{1}{F_{rise}} + \frac{1}{F_{fall}} , \quad
F_{rise} \propto 10^{B_p \lambda} , \quad F_{fall} \propto 10^{-B_m \lambda} ,
$$

where $\lambda$ is the solar longitude (`showerActivity`). Far from the maximum, this is the double exponential of
Jenniskens (1994, A&A 287, 990). The maximum is round, because the measured ones are: the pointed maximum of the double
exponential is excluded by the 30 seasons used here ($-2 \ln L$ is 190 higher). The components were fitted to the ZHRs
of all seasons of a shower together, and every season could be higher or lower as a whole. Most of the earlier curves
were too high, for example 55 instead of 12 for the Orionids and 132 instead of 63 for the Perseids. The dial shows the
highest sum of all showers in the next 24 hours.

**Sporadic meteors.** The yearly graph and the dial add a ZHR of 10 for them (`background_sporadic_zhr`), instead of 25
before. It was measured with the trajectories of 2025: the number of sporadic meteors relative to the number of members
of a shower with a known ZHR, for the same nights and cameras, corresponds to 7 to 14 meteors per hour averaged over the
night. It's 5 to 9 in the evening and up to 19 on autumn mornings.

## Results

The numbers in this section were computed before the [loss in moonlight and twilight](#moonlight-and-twilight) was
corrected. The correction raises the seasons with a bright Moon and the eta Aquariids, which are observed at dawn.

Highest values of the smooth curves for 30 seasons, from 660,000 meteors recorded in 45,800 clear station nights
(counted separately for every shower). For the seasons with an asterisk, the curve doesn't fall by more than its error
on both sides of this value. The maximum of the shower may then have been at another time and higher. Only one or two
nights were used for the sigma Hydrids, and nine or ten for the Northern Taurids, kappa Cygnids and Andromedids. The
other seasons of 2025 come from 523 cameras, which were chosen at random in every country.

Fluxes are in meteoroids per 1000 km² per hour. The errors are those of the smooth curves. The scale is uncertain by
about 15% for the flux at the limiting magnitude. The flux at +6.5 is uncertain by a factor of 1.6 to 1.9 for most
showers, about 2 for the Ursids, Andromedids and Leonids and 3 for the sigma Hydrids, because of the index. The scale of
the ZHRs is calibrated with visual ZHRs, which single showers meet within about 20%.

| Shower | Year | Solar longitude | Flux at the LM | LM | Flux at +1.5 | Flux at +6.5 | ZHR |
|---|---|---|---|---|---|---|---|
| QUA | 2020 | 282.86° | 1.81 ± 0.35 | +1.61 | 1.70 | 31 | 70 ± 14 |
| QUA | 2021 | 283.04° | 3.10 ± 0.49 | +1.31 | 3.46 | 63 | 143 ± 23 |
| QUA | 2022 | 283.27° | 0.84 ± 0.15 | +1.28 | 0.97 | 19 | 39 ± 7 |
| QUA | 2025 | 283.01° | 1.23 ± 0.17 | +1.30 | 1.38 | 24 | 57 ± 8 |
| LYR | 2021 | 32.26° | 0.26 ± 0.04 | +1.16 | 0.33 | 7.4 | 12 ± 2 |
| LYR | 2022 | 32.48° | 0.24 ± 0.03 | +1.05 | 0.33 | 7.6 | 12 ± 1 |
| LYR | 2025 | 32.14° | 0.26 ± 0.03 | +1.05 | 0.35 | 7.6 | 13 ± 2 |
| ETA | 2020 \* | 45.90° | 0.98 ± 0.24 | +1.03 | 1.36 | 36 | 35 ± 9 |
| ETA | 2021 | 46.45° | 1.09 ± 0.23 | +0.81 | 1.80 | 56 | 45 ± 9 |
| ETA | 2025 | 46.74° | 0.88 ± 0.13 | +0.76 | 1.54 | 48 | 39 ± 6 |
| SDA | 2020 | 126.27° | 0.48 ± 0.08 | +1.39 | 0.52 | 24 | 19 ± 3 |
| SDA | 2021 | 126.82° | 0.40 ± 0.05 | +1.26 | 0.48 | 22 | 18 ± 2 |
| SDA | 2025 | 125.95° | 0.43 ± 0.04 | +1.38 | 0.48 | 22 | 18 ± 2 |
| PER | 2019 | 140.16° | 1.39 ± 0.17 | +1.00 | 1.79 | 21 | 62 ± 8 |
| PER | 2020 | 140.47° | 1.30 ± 0.14 | +0.90 | 1.76 | 19 | 62 ± 7 |
| PER | 2021 | 141.47° | 2.85 ± 0.45 | +0.77 | 4.13 | 30 | 155 ± 24 |
| PER | 2025 | 140.10° | 1.22 ± 0.12 | +0.81 | 1.77 | 20 | 61 ± 6 |
| KCG | 2021 \* | 142.62° | 0.080 ± 0.006 | +1.57 | 0.076 | 5.5 | 4.5 ± 0.3 |
| ORI | 2020 | 209.21° | 0.49 ± 0.04 | +0.92 | 0.74 | 22 | 19 ± 2 |
| ORI | 2021 | 209.83° | 0.32 ± 0.02 | +0.72 | 0.57 | 17 | 14 ± 1 |
| ORI | 2025 | 208.69° | 0.26 ± 0.02 | +0.89 | 0.40 | 12 | 10 ± 1 |
| NTA | 2020 \* | 228.55° | 0.070 ± 0.006 | +1.75 | 0.056 | 5.2 | 2.7 ± 0.2 |
| NTA | 2021 \* | 229.63° | 0.067 ± 0.006 | +1.67 | 0.058 | 5.3 | 3.0 ± 0.3 |
| LEO | 2025 | 235.68° | 0.15 ± 0.02 | +0.81 | 0.21 | 1.8 | 7.9 ± 0.7 |
| AND | 2021 | 245.94° | 0.026 ± 0.004 | +1.87 | 0.016 | 7.9 | 2.0 ± 0.3 |
| HYD | 2025 | mean of 257.07–257.59° | 0.060 ± 0.007 | +1.04 | 0.085 | 3.2 | 2.3 ± 0.3 |
| GEM | 2020 | 262.04° | 2.46 ± 0.20 | +1.53 | 2.41 | 71 | 113 ± 9 |
| GEM | 2021 | 262.02° | 2.13 ± 0.16 | +1.44 | 2.21 | 65 | 103 ± 8 |
| GEM | 2025 | 261.85° | 2.30 ± 0.17 | +1.41 | 2.44 | 67 | 113 ± 9 |
| URS | 2025 | 270.39° | 0.46 ± 0.08 | +1.29 | 0.51 | 7.5 | 25 ± 5 |

- **Quadrantids.** They were really stronger in 2021. Fourteen cameras observed the same part of the maximum in 2021 and
  2025, and recorded 2.2 ± 0.2 times more meteors per exposure in 2021.
- **Perseids.** Without the outburst, the maxima of the four years agree within about 2%. The same cameras give ratios
  of 1.05 ± 0.05 for 2019 and 2020, 0.99 ± 0.03 for 2020 and 2021, and 1.05 ± 0.04 for 2021 and 2025. For these ratios
  the exposures were weighted with the activity, because other hours were observed in every year.
- **Perseids 2021.** The maximum in the table is the outburst one and a half days after the yearly maximum.
- **Orionids.** They became weaker from year to year. The same cameras give ratios of 1.23 ± 0.03 for 2020 and 2021, and
  1.22 ± 0.06 for 2021 and 2025.
- **Geminids.** The maxima of the three years agree within 10%. The same cameras give ratios of 1.10 ± 0.03 for 2020 and
  2021, 0.93 ± 0.04 for 2021 and 2025, and 0.88 ± 0.04 for 2020 and 2025.
- **Leonids 2025.** There was a second, short peak on 15 November between 6 and 11 UTC (232.76° to 232.99°). The same
  cameras recorded 3.4 ± 0.4 times more meteors per exposure than in the same hours of the night before, and 2.0 ± 0.3
  times more than in the night after. An encounter with dust ejected in 1633 was predicted for about 3 UTC of the same
  night (Rendtel et al. 2024, WGN 52:6).

## Checks

**Scale, by counting the meteors of whole regions.** The flux was determined a second time without the exposures of
single cameras. All detections at the same time and place were combined to single meteors, and corrected for the meteors
which no camera recorded. The fluxes from shallow and deep parts of the area have to agree, which gives the error of the
limiting magnitude for each night. For twelve region-nights in 2023, 2025 and 2026 it's −0.16 mag on average with a
scatter of 0.24 mag. Single cameras agree with this count within about 10% for the Geminids and are about 15% lower for
the Perseids.

**Settings of the detector.** Cameras with different brightness cuts which observe at the same time have to give the
same flux. The remaining differences for the Geminids, Perseids and Quadrantids are between −0.10 and +0.09 mag, with
errors of 0.04 to 0.08 mag.

**Regions.** The limiting magnitudes for the Geminids in North America, Britain, the Mediterranean and Asia agree with
those in central Europe within 0.1 mag. For the Perseids it's the same in Britain and Asia, but the cameras in the
Mediterranean and in North America recorded about 20% more than expected (0.35 ± 0.09 and 0.31 ± 0.14 mag). The
Quadrantids are too few to tell (errors of 0.12 to 0.20 mag).

**Change of the Geminid index.** If the index is higher before the maximum, faint Geminids must be active for longer
than bright ones. The measured index predicts a width at 61% of the maximum of 27 to 29 hours for meteors brighter than
−1.3 and of 42 to 48 hours for those brighter than +6, where the error is about 4 hours. Twenty years of radar
observations gave 31 and 62 hours (McIntosh & Simek 1980, BAC 31, 39). With a constant index the width would be 32 to 38
hours for all of them. The mean profile of the Canadian radar CMOR at +6.5 (Moorhead, Campbell-Brown & Brown 2024, NASA
MEO report 13) is wider than ours as well: where it has risen to half of its maximum, $\ln r$ has to be higher by 0.14
than at the maximum, and 0.15 to 0.20 was measured. The radar profiles of the Quadrantids, Perseids, eta Aquariids and
Lyrids aren't wider than ours at the limiting magnitude of the cameras, so they don't support a dip near the maximum.

**Zenith exponent.** The numbers of simultaneous cameras give 1.42 ± 0.04 (Geminids), 1.39 ± 0.09 (Quadrantids) and 1.27
± 0.08 (Perseids). The change of the flux during the nights of 23 seasons gives 1.21 ± 0.05 for the Perseids and 1.42 ±
0.04 for the other showers, with a scatter of 0.19 between seasons. The published value of 1.5 is kept. This changes the
peak fluxes by less than 10%, but the flux of the Perseids is up to 20% too high while the radiant is low.

**Smooth curve.** Showers with the sampling and the errors of the 30 seasons were simulated 30 times each. The curves
differ from the true ones by 6.6% on average, as expected from their errors (1.04 times). Their maxima come out 7% too
low on average because of the smoothing and scatter by 13%, so they differ from the true ones by 1.5 times the errors
given for them. The highest single point is 26% too high on average, and 55% for a weak and broad shower. The narrow
maxima come out too low by 8% for the Perseid outburst of 2021 and by 10 to 23% for the Quadrantids. An outburst narrows
the smoothing for about a day around it, so the curve follows some false variations there. With the long bins of the
shower table the outburst would be 34% too low, and the Quadrantids of 2020 even half. That's why FluxAuto doesn't use
these bins.

**Meteors of other sources.** Meteors are assigned to a shower by their direction and angular speed at a single site.
According to the GMN trajectories of 7,000 station nights, at least 96% of the members are recognized (89% for the
Northern Taurids and 95% for the kappa Cygnids). Around the maximum, 1 to 5% of the meteors assigned to a major shower
just happen to be aligned with its radiant. For the
Northern Taurids, kappa Cygnids and sigma Hydrids it's 11 to 20%. They aren't subtracted. They are equally frequent at
all elevations of the radiant. Their share is larger in the wings, up to a third for the Quadrantids. Sporadic meteors
have a higher index (2.6), so the measured index is somewhat too high there.

**Code.** The tables of 24 station nights with all settings agree with an independent calculation. Without the option
all numbers of the usual calculation are identical to those before (40 station nights), except for nights which end with
a clear period of 60 to 90 minutes and nights with wrong stored collecting areas.

**Stored collecting areas.** Of 22,331 archived nights with stored areas, 670 didn't agree with their mask and platepar.
For 473 of them, most from the Perseids of 2019 and the Quadrantids of 2022, the areas covered only about 60% of the
image, so the fluxes were 1.6 times too high. The other 197 nights come from a few cameras whose platepar or mask had
been changed after the areas were computed. Most of their fluxes were 0 to 10% too high, but those of one camera 2.4
times.

## What remains open

1. **Visual magnitudes.** The difference between the eye and the cameras is taken from visual ZHRs. It should be
   measured directly, above all its change with the speed: with cameras with and without a V filter side by side, with
   spectra of meteors around magnitude +1.5 which reach the near infrared, or with meteors estimated by visual observers
   in the field of a camera.
2. **Faint meteors.** The flux at +6.5 assumes that the index stays the same between +1.5 and +6.5. If it kept falling
   by 0.1 per magnitude in $\ln r$, the flux at +6.5 would be 3.5 times lower. The cameras with limits between +1.5 and
   +2.7 don't settle it: they give a change of +0.02 ± 0.03 per magnitude, but −0.10 ± 0.04 if the sensitivity of short
   and long lenses is left free. Radars found the same index for Geminids around +8 (mass indices between 1.65 and 1.75,
   for example Jones & Morton 1982 and Blaauw et al. 2011, against 1.67 to 1.72 here), so the assumption is good for
   them. For the other showers it needs more sensitive cameras.
3. **Perseids.** The 15% between the single cameras and the count of whole regions are not explained. Long-lasting
   Perseids are easier to record than the formula says, but this isn't seen for the Geminids, so it's not in the
   formula. The flux also falls during the night as if the zenith exponent were 1.2, in agreement with the 1.27 from
   simultaneous cameras. The other showers scatter around 1.4.
4. **Clouds.** Thin clouds in a part of the field reduce the number of meteors before the interval is rejected. On two
   nights in 2023 the cameras in Croatia recorded only 70% of the bright Perseids, most likely for this reason.
5. **Machine learning filter.** RMS sets `min_patch_intensity_multiplier` to 0 if the filter is on **and** its library
   is installed on the computer. Compute the fluxes on a computer with this library. Otherwise the limiting magnitudes
   of cameras with the filter are up to 0.3 mag too bright. Old station configs without this option are treated as
   cameras without the cut, although the software of that time used 1.0. This makes the exposure 8% too large for 4% of
   the nights, most of them in 2019.
6. **Very short and long lenses.** Nearly all of the meteors used for the limit were seen by cameras with 15 to 36
   px/deg at 25 frames per second. Cameras above 50 px/deg appear to be more sensitive than the formula says. They
   record about 3% of the meteors.
7. **Moonlight and twilight.** The loss under a bright sky is measured, but not explained. Bright meteors are missing as
   well, which a brighter background alone can't cause. Clouds in a part of the field may be the reason, or the filter
   for false detections.
8. **Published fluxes.** The published tables were made with the usual calculation. They have to be recomputed from the
   original nights before fluxes of different years are compared.

## Changes to the earlier formula

The first versions of the per-block geometry (`block-v1` and `block-v2`) and the usual calculation differ in these
points:

| Usual calculation | Per-block geometry |
|---|---|
| Limiting magnitude for meteors from the stars | Measured with meteors |
| The distance is counted twice: in the limiting magnitude of the field centre and in the blocks | Counted once |
| Faster parts of the field count as more sensitive | Faster meteors lose brightness |
| The full loss of the surface brightness of the trail | Half of it, as measured |
| The zenith exponent is raised to the power of $s - 1$ like the other factors, which leaves about 1.1 to 1.3 | It acts on the number of meteors, as it is defined |
| Meteors counted if their begin and end are inside the limits, about 4% of them outside the area | Counted if their middle is inside |
| Population index from the shower table | Measured |
| Same sensitivity under a dark and a bright sky | Meteors lost in moonlight and twilight are corrected |
| ZHR for a power law, and cameras which see meteors like the eye | Measured distribution and the published difference |
| Independent counts assumed for the error bars | Measured scatter |

The corrected geometry alone reduced the false daily variation of the flux from about 15% to 5%, and the fluxes of
cameras which observe at the same time agree better in all seven seasons in 2019–2021 and nine of ten showers in 2025.
