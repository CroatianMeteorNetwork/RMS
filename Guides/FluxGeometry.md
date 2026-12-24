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

Nothing in this calculation is adjusted to visual, video or radar rates.

The option is off by default. The usual calculation gives the same numbers as before, with one exception: a clear period
of 60 to 90 minutes at the end of the night is now used like every other one (issue #940). It was left out before.

**Contents:** [Running it](#running-it) · [Exposure of a camera](#exposure-of-a-camera) · [Limiting magnitude for
meteors](#limiting-magnitude-for-meteors) · [Population index](#population-index) · [Magnitude
distribution](#magnitude-distribution) · [Fluxes and ZHR](#fluxes-and-zhr) · [Overview graph and
table](#overview-graph-and-table) · [Results](#results) · [Checks](#checks) · [What remains open](#what-remains-open) ·
[Changes to the earlier formula](#changes-to-the-earlier-formula)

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
- FluxAuto measures the population index with all years together and uses it for every single year. FluxBatch measures
  it from the nights it's given. `--popindex` or `--massindex` replaces the measurement by a fixed value without an
  uncertainty.
- The tables of the stations are kept in a folder called `block-v3`, separate from those of the usual calculation. The
  names of its subfolders contain a code for the settings of the limiting magnitude, so tables computed with other
  settings aren't used. Delete the folder if masks, calibration or the selection change.
- The smallest exposures of the bins in the shower table are meant for the usual calculation. The exposures at +6.5 are
  about three times smaller here, so FluxAuto divides them by three. Bins given with `--binning` are used unchanged.
- Without explicit output folders the products of FluxAuto go to `block-v3` in the data directory. Explicit folders are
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
  levels in one frame, and not a fixed ratio to the noise of the sky. Moonlight thus makes no measurable difference as
  long as the zero point is right.
- Only half of the drop in the surface brightness of a long trail is lost, because a longer trail is easier to find.
- Long lenses gain less than their zero point promises.
- Single cameras scatter by 0.37 mag around the formula. That averages out in the network.

### Brightness cut

The views of triangulated meteors gave a loss of 0.44 mag for cameras with a multiplier above 1.5. The numbers of
meteors of cameras which observed at the same time gave less, and so did two more checks (see [Checks](#checks)). The
formula uses the limit from the triangulated meteors for the cameras with a multiplier of 2.5, and the numbers of
simultaneous cameras for the difference between the settings. The cameras without the cut are thus 0.13 mag less
sensitive than the triangulated meteors say.

## Population index

A more sensitive camera sees more meteors, and the population index says how many more. All cameras observing in the
same 5 minutes are under the same shower. The way they share the recorded meteors depends on their exposures and
limiting magnitudes and on the index, but not on the activity. `Utils/FluxIndex.py` finds the index which makes the
shares most likely. No magnitudes of single meteors are used. The index is defined for meteors of +1.5 and fainter. The
exposures already contain the smaller number of bright meteors, so the index doesn't depend on the limits of the
cameras.

The measurements scatter, so they are not used directly:

- **Level.** The value of the shower table is taken as a first guess with an uncertainty of 30%. It has a weight of
  about 10% if only one year was observed, and less with more years.
- **Change along the activity.** One smooth curve is fitted to all years together, with a length scale of 2.5° in solar
  longitude. This length predicts a year best from the other years. The change is only used if the data strongly support
  it (2 ln B > 6). Otherwise the index is constant.
- **Cameras.** Every camera records about 27% more or fewer meteors than expected, always in the same direction. This is
  the largest error if there are only a few cameras.
- **Years.** The level of a single year is off by about 10% because the set of cameras changes, so single years use the
  curve from all years. The points of a year are drawn scaled to this level.
- **Uncertainty.** It includes the statistical errors, the scatter of the cameras and of the years, and 7% for the
  limiting magnitudes and the number of bright meteors.

Out of 13 showers only the Geminids need a change: the index falls from 2.3 three days before the maximum to 1.9 at the
maximum and is higher again afterwards. This follows from 2020 and 2021 separately, except for the rise after the
maximum, which rests on 2021.

| Shower | Measured index | Shower table | From the brightness of the meteors at +1.5 |
|---|---|---|---|
| QUA | 1.93 (1.80–2.08) | 2.10 | 2.06 |
| LYR | 2.07 (1.92–2.23) | 2.10 | 2.23 |
| ETA | 2.03 (1.87–2.21) | 2.10 | 1.98 |
| SDA | 2.33 (2.15–2.51) | 2.30 | 2.24 |
| PER | 1.85 (1.73–1.98) | 2.00 | 1.83 |
| KCG | 2.46 (2.20–2.75) | 2.10 | |
| ORI | 2.09 (1.94–2.26) | 2.20 | 1.94 |
| NTA | 2.59 (2.37–2.83) | 2.30 | |
| LEO | 1.79 (1.60–1.99) | 2.90 | 1.40 |
| AND | 3.36 (2.89–3.89) | 2.50 | |
| HYD | 2.29 (2.02–2.61) | 3.00 | 2.03 |
| GEM | 1.98 (1.84–2.13), changes between 1.88 and 2.34 | 1.90 | 1.99 |
| URS | 1.93 (1.71–2.18) | 1.70 | 2.25 |

The last column is an independent check. It comes from the measured magnitudes of 1.8 million meteors.

## Magnitude distribution

The index isn't the same for all magnitudes. For the Geminids it's about 1.9 at the limit of the cameras, 2.3 at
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
  out too high, for example by 8% and by a factor of 1.7 for the Perseids. The flux at the limit of the cameras changes
  by less than 4%.
- In the flux at the limit of the cameras.
- In the ZHR, because visual observers mostly see meteors which are bright for the cameras. The ZHR is about 20% lower
  than with a power law.

For meteors fainter than +1.5 a power law is assumed. This can't be tested well with these cameras, see [What remains
open](#what-remains-open).

## Fluxes and ZHR

1. **Flux at the mean limiting magnitude of the cameras.** This is what the cameras measure.
2. **Flux at +6.5.** This is an extrapolation by 5 magnitudes with the measured index, so 8% in the index give 45% in
   the flux.
3. **ZHR.** It's the number of meteors which a visual observer would see. The area in which an observer notices meteors
   is computed from the perception probabilities of Koschack & Rendtel (1990) for each magnitude, multiplied by the flux
   and added up (`calculateVisualZHR`). The usual conversion assumes a power law.

The ZHR needs one more number, which the cameras can't give: how much fainter visual observers see the same meteors.
Published comparisons are 0.7 mag (Molau 1995, WGN 23, 225, Perseids) and 0.5 mag for Perseids, 1.0 mag for Geminids and
1.2 mag in an earlier session (Shigeno & Toda 2008, WGN 36, 79). They were made with image intensifiers. The red colour
of meteors alone makes them 0.3 to 0.8 mag brighter for a camera without a filter than for the eye (glowing gas of 4000
to 5500 K, compared with stars), and the oxygen lines in the near infrared add to it. `VISUAL_MAG_OFFSET` is 0.7 mag.
**0.3 mag more make the ZHR 20% lower.** The flux doesn't depend on it.

## Overview graph and table

![Overview of the Geminids in 2021](media/flux_overview.png)

From top to bottom:

1. Flux at the mean limiting magnitude of the cameras.
2. ZHR.
3. Population index: the points measured in the plotted years, and the curve which is used, with its uncertainty.
4. Flux extrapolated to +6.5.
5. Coverage: time-area product, numbers of meteors and of cameras.
6. Elevation and distance of the radiant, and the illuminated part of the Moon.
7. Angular speed and limiting magnitude.

- **Red curve.** Smooth activity (`smoothActivity`). At every position a straight line is fitted to the points around
  it. The width of this smoothing is found by predicting every point from the others, and it changes along the activity:
  1.5 hours in the Perseid outburst of 2021, 5 hours at the maximum of the Perseids, 10 to 14 hours for the Geminids and
  a day or more for the broad showers. Short gaps are bridged, and there's no curve in long ones. The peak is given in
  the legend and in the header of the table. Use this peak. The highest single point is always too high.
- **Error bars.** They have two parts:
  - The same meteor is often recorded by several cameras, and each of them counts it. This doesn't bias the flux, but
    the numbers scatter more than independent counts. The variance is measured from the differences between successive
    intervals of 5 minutes (`measureCountScatter`) and is typically 2 to 4 times the Poisson value.
  - Some errors last for hours and are the same for all cameras which observe at the time, for example due to thin
    clouds or the elevation of the radiant. They are 8% (`COMMON_ERROR`) and last for 2 to 3 hours. This was measured
    from the differences between years at the same solar longitude, when other parts of the world observe: 6% for the
    Geminids, 5% for the Lyrids, 9% for the Orionids, 10% for the Southern delta Aquariids and 12% for the Perseids. The
    smooth curve takes these errors into account. Otherwise it would follow them.
- **Blue bars.** Uncertainty of the population index. It's common to all points and moves them together.

The CSV table has the usual columns, followed by the end of the bin, the number of cameras, the mean LM of the field,
the index with its limits, and the limits of the fluxes and the ZHR for this uncertainty.

## Results

Peaks of the smooth curves for 30 seasons, from 429,000 meteors recorded in 20,600 clear station nights. Fluxes are in
meteoroids per 1000 km² per hour. The errors are those of the smooth curves. The uncertainty of the scale is about 15%
for the flux at the limiting magnitude and 35–40% at +6.5.

| Shower | Year | Solar longitude | Flux at the LM | LM | Flux at +1.5 | Flux at +6.5 | ZHR |
|---|---|---|---|---|---|---|---|
| QUA | 2020 | 282.88° | 2.12 ± 0.21 | +1.60 | 1.99 | 54 | 173 |
| QUA | 2021 | 282.97° | 3.77 ± 0.29 | +1.33 | 4.23 | 114 | 367 |
| QUA | 2022 | 282.91° | 1.15 ± 0.10 | +1.25 | 1.36 | 37 | 118 |
| QUA | 2025 | 282.93° | 1.21 ± 0.09 | +1.21 | 1.46 | 39 | 127 |
| LYR | 2021 | 32.27° | 0.28 ± 0.03 | +1.17 | 0.35 | 13 | 31 |
| LYR | 2022 | 32.37° | 0.29 ± 0.03 | +1.04 | 0.40 | 15 | 36 |
| LYR | 2025 | 32.07° | 0.26 ± 0.02 | +0.95 | 0.39 | 15 | 35 |
| ETA | 2020 | 45.49° | 1.11 ± 0.14 | +1.01 | 1.58 | 55 | 139 |
| ETA | 2021 | 46.80° | 1.26 ± 0.11 | +0.80 | 2.07 | 72 | 182 |
| ETA | 2025 | 46.39° | 0.99 ± 0.12 | +0.67 | 1.78 | 62 | 157 |
| SDA | 2020 | 126.44° | 0.54 ± 0.04 | +1.39 | 0.59 | 40 | 56 |
| SDA | 2021 | 126.46° | 0.40 ± 0.01 | +1.27 | 0.48 | 33 | 45 |
| SDA | 2025 | 125.39° | 0.58 ± 0.07 | +1.46 | 0.60 | 41 | 56 |
| PER | 2019 | 140.47° | 3.01 ± 0.40 | +1.07 | 3.94 | 85 | 341 |
| PER | 2020 | 140.22° | 1.56 ± 0.14 | +0.90 | 2.25 | 49 | 195 |
| PER | 2021 | 141.47° | 2.84 ± 0.35 | +0.78 | 4.42 | 96 | 383 |
| PER | 2025 | 139.94° | 1.33 ± 0.12 | +0.69 | 2.19 | 47 | 190 |
| KCG | 2021 | 143.95° | 0.10 ± 0.01 | +1.59 | 0.094 | 8.5 | 9 |
| ORI | 2020 | 208.85° | 0.54 ± 0.03 | +0.92 | 0.83 | 33 | 73 |
| ORI | 2021 | 209.66° | 0.32 ± 0.01 | +0.70 | 0.57 | 23 | 51 |
| ORI | 2025 | 207.17° | 0.31 ± 0.04 | +0.84 | 0.51 | 20 | 45 |
| NTA | 2020 | 226.98° | 0.072 ± 0.003 | +1.74 | 0.057 | 6.6 | 6 |
| NTA | 2021 | 229.63° | 0.072 ± 0.007 | +1.67 | 0.061 | 7.1 | 6 |
| LEO | 2025 | 235.85° | 0.19 ± 0.02 | +0.78 | 0.29 | 5.3 | 25 |
| AND | 2021 | 245.90° | 0.028 ± 0.004 | +1.86 | 0.018 | 7.6 | 3 |
| HYD | 2025 | 257.32° | 0.060 ± 0.005 | +0.99 | 0.092 | 5.9 | 9 |
| GEM | 2020 | 262.02° | 2.59 ± 0.15 | +1.54 | 2.53 | 64 | 220 |
| GEM | 2021 | 262.03° | 2.16 ± 0.12 | +1.44 | 2.24 | 55 | 194 |
| GEM | 2025 | 261.68° | 2.34 ± 0.17 | +1.39 | 2.51 | 68 | 218 |
| URS | 2025 | 270.39° | 0.47 ± 0.07 | +1.35 | 0.52 | 14 | 45 |

- **Quadrantids 2021.** They were really stronger. Ten cameras observed the same part of the maximum in 2021 and 2025,
  and recorded 2.6 times more meteors per exposure in 2021.
- **Perseids 2019.** Eleven cameras observed in 2019 and 2020, and recorded 1.8 times more in 2019. All cameras used an
  earlier version of the detector then, so we can't tell whether the shower was stronger or the software is the reason.
- **Perseids 2021.** This is the outburst one and a half days after the yearly maximum.
- **Geminids.** The mean flux within 261.5–262.2° is the same in 2020, 2021 and 2025 within 8%. The same cameras give
  the same flux in 2021 and 2025 (1.00 ± 0.06).

## Checks

**Scale, by counting the meteors of whole regions.** The flux was determined a second time without the exposures of
single cameras. All detections at the same time and place were combined to single meteors, and corrected for the meteors
which no camera recorded. The fluxes from shallow and deep parts of the area have to agree, which gives the error of the
limiting magnitude for each night. For twelve region-nights in 2023, 2025 and 2026 it's −0.16 mag on average with a
scatter of 0.24 mag. Single cameras agree with this count within about 10% for the Geminids and are about 15% lower for
the Perseids.

**Settings of the detector.** Cameras with different brightness cuts which observe at the same time have to give the
same flux. The remaining differences for the Geminids, Perseids and Quadrantids are between −0.24 and +0.08 mag, with
errors of 0.06 to 0.14 mag.

**Regions.** The Geminids in North America, Britain, the Mediterranean and Asia agree with those in central Europe
within 0.1 mag.

**Zenith exponent.** The numbers of simultaneous cameras give 1.42 ± 0.04 (Geminids), 1.27 ± 0.09 (Perseids) and 1.23 ±
0.12 (Quadrantids). 1.5 is kept, which changes the peak fluxes by less than 10%.

**Smooth curve.** In simulated showers with the sampling and the errors of real seasons, the maxima come out 2% too low
on average (at worst 7%) and scatter by 7 to 11%. The highest single point is 17% too high on average and up to 40%. The
peak of an outburst which lasts 2 to 5 hours, like the one of the Perseids in 2021, comes out about 9% too low. The real
errors of the curve are about 20% larger than the ones given.

**Code.** The tables of 24 station nights with all settings agree with an independent calculation. Without the option
all numbers of the usual calculation are identical to those before (40 station nights), except for nights which end with
a clear period of 60 to 90 minutes.

## What remains open

1. **Visual magnitudes.** The ZHR depends on the difference between the eye and today's cameras, which hasn't been
   measured directly. Cameras with a V filter or meteors estimated by visual observers would give it.
2. **Faint meteors.** The flux at +6.5 assumes that the index stays the same between +1.5 and +6.5. If it kept falling
   by 0.1 per magnitude in $\ln r$, the flux at +6.5 would be 3.5 times lower. The cameras with limits between +1.5 and
   +2.7 don't settle it: they give a change of +0.02 ± 0.03 per magnitude, but −0.10 ± 0.04 if the sensitivity of short
   and long lenses is left free. More sensitive cameras would decide it.
3. **Perseids.** The 15% between the single cameras and the count of whole regions are not explained. Long-lasting
   Perseids are easier to record than the formula says, but this isn't seen for the Geminids, so it's not in the
   formula. The flux also falls during the night as if the zenith exponent were 1.2, in agreement with the 1.27 from
   simultaneous cameras. The other showers scatter around 1.5.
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
7. **Published fluxes.** The published tables were made with the usual calculation. They have to be recomputed from the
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
| ZHR for a power law, and cameras which see meteors like the eye | Measured distribution and the published difference |
| Independent counts assumed for the error bars | Measured scatter |

The corrected geometry alone reduced the false daily variation of the flux from about 15% to 5%, and the fluxes of
cameras which observe at the same time agree better in all seven seasons in 2019–2021 and nine of ten showers in 2025.
