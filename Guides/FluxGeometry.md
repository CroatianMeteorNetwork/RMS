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
- FluxAuto measures the population index with all years together and uses it for every single year. Together with
  `--shower`, the options `--popindex` or `--massindex` replace the measurement by a fixed value without an uncertainty.
  FluxBatch measures the index from the nights it's given, or uses the mass index if there's one in the batch file.
- The tables of the stations are kept separate from those of the usual calculation, in `<station>/<night>/block-v3_s=…`
  in the folder given with `--metadir`, or in the folder of the night without this option. The names contain the mass
  index and a code for the settings of the limiting magnitude, so tables computed with other settings aren't used.
  Delete these folders if masks, calibration or the selection change.
- FluxAuto uses the short bins of FluxBatch, 0.5 to 12 hours with at least 50 meteors, instead of the longer ones in the
  shower table. The smooth curve averages the noise, and long bins would only flatten narrow maxima. Bins given with
  `--binning` are used unchanged.
- The collecting areas stored with the nights are compared at one height with the present mask and platepar. If they
  don't agree within 2%, they are computed again, and the stored file stays as it is. Before June 2022 the stored areas
  covered only a part of the image if there was no mask.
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

- **Level.** The value of the shower table is taken as a first guess with an uncertainty of 30%. Its weight is below 10%
  with several years. For showers observed in one year it's 12 to 22%, and 39% for the sigma Hydrids.
- **Change along the activity.** One smooth curve is fitted to all years together, with a length scale of 2.5° in solar
  longitude. This length predicts a year best from the other years. The change is only used if the data strongly support
  it (2 ln B > 6). Otherwise the index is constant.
- **Cameras.** Every camera records about 27% more or fewer meteors than expected, always in the same direction. This is
  the largest error if there are only a few cameras.
- **Years.** The level of a single year is off by about 10% because the set of cameras changes, so single years use the
  curve from all years. The points of a year are drawn scaled to this level.
- **Uncertainty.** It includes the statistical errors, the scatter of the cameras and of the years, and 7% for the
  limiting magnitudes and the number of bright meteors.

Out of 13 showers only the Geminids need a change: the index falls from 2.3 three days before the maximum to about 1.85
at the maximum and is higher again afterwards. This follows from 2020 and 2021 separately, except for the rise after the
maximum, which rests on 2021.

| Shower | Measured index (±1σ) | Shower table | From the brightness of the meteors at +1.5 |
|---|---|---|---|
| QUA | 1.83 (1.67–2.01) | 2.10 | 2.06 |
| LYR | 1.95 (1.77–2.14) | 2.10 | 2.23 |
| ETA | 1.87 (1.68–2.08) | 2.10 | 1.98 |
| SDA | 2.27 (2.06–2.50) | 2.30 | 2.24 |
| PER | 1.71 (1.56–1.87) | 2.00 | 1.83 |
| KCG | 2.43 (2.14–2.76) | 2.10 |  |
| ORI | 1.93 (1.75–2.12) | 2.20 | 1.94 |
| NTA | 2.55 (2.29–2.83) | 2.30 |  |
| LEO | 1.63 (1.43–1.86) | 2.90 | 1.40 |
| AND | 3.33 (2.85–3.91) | 2.50 |  |
| HYD | 2.35 (1.92–2.87) | 3.00 | 2.03 |
| GEM | 1.94 (1.77–2.13), changes between 1.83 and 2.30 | 1.90 | 1.99 |
| URS | 1.86 (1.62–2.13) | 1.70 | 2.25 |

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
- In the ZHR, because visual observers mostly see meteors which are bright for the cameras. The ZHR is about 20% lower
  than with a power law.

For meteors fainter than +1.5 a power law is assumed. This can't be tested well with these cameras, see [What remains
open](#what-remains-open).

## Fluxes and ZHR

1. **Flux at the mean limiting magnitude of the cameras.** This is what the cameras measure.
2. **Flux at +6.5.** This is an extrapolation by 5 magnitudes with the measured index, so 9% in the index change the
   flux by a factor of 1.6.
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
  it. The width of this smoothing changes along the activity. It's the one with the smallest expected error of the
  curve, which follows from the differences between the points and the curve and from the known errors of the points
  (Mallows 1973, Technometrics 15, 661). It's 1 hour in the Perseid outburst of 2021, 11 to 14 hours for the Geminids
  and about two days for the Orionids, eta Aquariids and Southern delta Aquariids if the whole season was observed.
  Short gaps are bridged by straight lines, and there's no curve in long ones. The peak is given in the legend and in the
  header of the table. Use this peak. The highest single point is nearly always too high. If the curve doesn't fall by
  more than its error on both sides, the legend and the table say that the maximum may be outside the data.
- **Error bars.** They have two parts:
  - The same meteor is often recorded by several cameras, and each of them counts it. This doesn't bias the flux, but
    the numbers scatter more than independent counts. The variance is measured from the differences between successive
    intervals of 5 minutes (`measureCountScatter`) and is typically 2 to 4 times the Poisson value.
  - Some errors last for hours and are the same for all cameras which observe at the time, for example due to thin
    clouds. They are 8% (`COMMON_ERROR`) and last for 2 to 3 hours. This was measured from the differences between years
    at the same solar longitude, when other parts of the world observe: 6% for the Geminids, 5% for the Lyrids and the
    Southern delta Aquariids, 9% for the Orionids and 11% for the Perseids. When the radiant is low, the error of the
    zenith exponent is added (0.2, `ZENITH_EXPONENT_ERROR`). It's 14% at an elevation of 30° and 27% at 15°, and it
    doesn't average out during the season. The smooth curve takes these errors into account. Otherwise it would follow
    them.
- **Blue bars.** Uncertainty of the population index. It's common to all points and moves them together.

The CSV table has the usual columns, followed by the end of the bin, the number of cameras, the mean LM of the field,
the index with its limits, and the limits of the fluxes and the ZHR for this uncertainty.

## Results

Highest values of the smooth curves for 30 seasons, from 429,000 meteors recorded in 20,600 clear station nights. For
the seasons with an asterisk, the curve doesn't fall by more than its error on both sides of this value. The maximum of
the shower may then have been at another time and higher. Only one or two nights were used for 2025, and nine or ten for
the Northern Taurids, kappa Cygnids and Andromedids.

Fluxes are in meteoroids per 1000 km² per hour. The errors are those of the smooth curves. The scale is uncertain by
about 15% for the flux at the limiting magnitude. The flux at +6.5 is uncertain by a factor of 1.6 to 1.9 for most
showers, about 2 for the Ursids, Andromedids and Leonids and 3 for the sigma Hydrids, because of the index.

| Shower | Year | Solar longitude | Flux at the LM | LM | Flux at +1.5 | Flux at +6.5 | ZHR |
|---|---|---|---|---|---|---|---|
| QUA | 2020 | 283.16° | 1.90 ± 0.49 | +1.59 | 1.80 | 37 | 156 |
| QUA | 2021 | 282.98° | 3.16 ± 0.40 | +1.31 | 3.56 | 73 | 308 |
| QUA | 2022 | 283.27° | 0.84 ± 0.14 | +1.26 | 0.97 | 20 | 84 |
| QUA | 2025 \* | 282.93° | 1.23 ± 0.16 | +1.21 | 1.47 | 30 | 128 |
| LYR | 2021 | 32.27° | 0.28 ± 0.03 | +1.16 | 0.35 | 9.9 | 30 |
| LYR | 2022 | 32.43° | 0.26 ± 0.03 | +1.04 | 0.35 | 10 | 31 |
| LYR | 2025 | 32.08° | 0.26 ± 0.03 | +0.95 | 0.39 | 11 | 34 |
| ETA | 2020 \* | 45.75° | 0.95 ± 0.21 | +1.01 | 1.31 | 30 | 114 |
| ETA | 2021 | 46.40° | 1.05 ± 0.20 | +0.80 | 1.69 | 39 | 146 |
| ETA | 2025 \* | 46.40° | 1.02 ± 0.21 | +0.69 | 1.80 | 41 | 156 |
| SDA | 2020 | 126.27° | 0.48 ± 0.07 | +1.39 | 0.52 | 31 | 48 |
| SDA | 2021 | 126.84° | 0.40 ± 0.05 | +1.27 | 0.48 | 29 | 44 |
| SDA | 2025 \* | 125.39° | 0.59 ± 0.08 | +1.46 | 0.61 | 37 | 56 |
| PER | 2019 | 140.20° | 1.47 ± 0.12 | +1.02 | 1.95 | 28 | 170 |
| PER | 2020 | 140.47° | 1.30 ± 0.12 | +0.90 | 1.84 | 27 | 161 |
| PER | 2021 | 141.47° | 3.03 ± 0.40 | +0.78 | 4.64 | 67 | 406 |
| PER | 2025 \* | 139.95° | 1.36 ± 0.29 | +0.70 | 2.20 | 32 | 193 |
| KCG | 2021 \* | 142.60° | 0.081 ± 0.005 | +1.59 | 0.075 | 6.4 | 7 |
| ORI | 2020 | 209.14° | 0.50 ± 0.03 | +0.92 | 0.75 | 20 | 65 |
| ORI | 2021 | 209.71° | 0.32 ± 0.02 | +0.71 | 0.57 | 15 | 49 |
| ORI | 2025 \* | 207.17° | 0.32 ± 0.05 | +0.84 | 0.51 | 13 | 44 |
| NTA | 2020 \* | 227.62° | 0.070 ± 0.004 | +1.74 | 0.056 | 6.0 | 6 |
| NTA | 2021 \* | 229.63° | 0.067 ± 0.005 | +1.67 | 0.057 | 6.2 | 6 |
| LEO | 2025 \* | 235.55° | 0.16 ± 0.03 | +0.79 | 0.24 | 2.7 | 21 |
| AND | 2021 \* | 245.93° | 0.028 ± 0.005 | +1.86 | 0.018 | 7.4 | 3 |
| HYD | 2025 \* | 257.33° | 0.063 ± 0.008 | +1.02 | 0.097 | 6.9 | 9 |
| GEM | 2020 | 262.02° | 2.58 ± 0.18 | +1.54 | 2.52 | 57 | 219 |
| GEM | 2021 | 262.02° | 2.18 ± 0.14 | +1.44 | 2.26 | 50 | 196 |
| GEM | 2025 \* | 261.61° | 2.38 ± 0.33 | +1.39 | 2.55 | 62 | 221 |
| URS | 2025 | 270.39° | 0.48 ± 0.08 | +1.35 | 0.52 | 12 | 45 |

- **Quadrantids 2021.** They were really stronger. Ten cameras observed the same part of the maximum in 2021 and 2025,
  and recorded 2.3 times more meteors per exposure in 2021.
- **Perseids.** The usual maximum was the same in 2019, 2020 and 2021. The same cameras give a ratio of 1.06 ± 0.07 for
  2019 and 2020, and of 1.03 ± 0.03 for 2020 and 2021 before the outburst.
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
same flux. The remaining differences for the Geminids, Perseids and Quadrantids are between −0.10 and +0.09 mag, with
errors of 0.04 to 0.08 mag.

**Regions.** The Geminids in North America, Britain, the Mediterranean and Asia agree with those in central Europe
within 0.1 mag.

**Change of the Geminid index.** If the index is higher before the maximum, faint Geminids must be active for longer
than bright ones. The measured index predicts a width at 61% of the maximum of 30 hours for meteors brighter than −1.3
and of 58 to 61 hours for those brighter than +6. Twenty years of radar observations gave 31 and 62 hours (McIntosh &
Simek 1980, BAC 31, 39). With a constant index the width would be 34 hours for all of them. The mean profile of the
Canadian radar CMOR at +6.5 (Moorhead, Campbell-Brown & Brown 2024, NASA MEO report 13) is wider as well: where it has
risen to half of its maximum, it needs an increase of $\ln r$ by 0.16, and 0.20 was measured. For the Quadrantids it's
0.88° wide, against 0.78° and 0.96° here in 2020 and 2022. For the Perseids, Orionids, eta Aquariids and Lyrids it isn't
wider than ours either, which agrees with a constant index.

**Zenith exponent.** The numbers of simultaneous cameras give 1.42 ± 0.04 (Geminids), 1.39 ± 0.09 (Quadrantids) and
1.27 ± 0.08 (Perseids). The change of the flux during the nights of 23 seasons gives 1.21 ± 0.05 for the Perseids and
1.42 ± 0.04 for the other showers, with a scatter of 0.19 between seasons. The published value of 1.5 is kept. This
changes the peak fluxes by less than 10%, but the flux of the Perseids is up to 20% too high while the radiant is low.

**Smooth curve.** Showers with the sampling and the errors of the 30 seasons were simulated 30 times each. The maxima of
the curves come out 2% too low on average and scatter by 13%, which is 1.2 times the errors given for them. The highest
single point is 23% too high on average, and 55% for a weak and broad shower. The narrow maxima come out too low, by 8%
for the Perseid outburst of 2021 and by 4 to 13% for the Quadrantids. An outburst narrows the smoothing for about a day
around it, so the curve follows some false variations there. With the long bins of the shower table the outburst would
be 34% too low, and the Quadrantids of 2020 even half. That's why FluxAuto doesn't use these bins.

**Meteors of other sources.** Meteors are assigned to a shower by their direction and angular speed at a single site.
According to the GMN trajectories of 7,000 station nights, at least 96% of the members are recognized (89% for the
Northern Taurids and 95% for the kappa Cygnids). Around the maximum, 1 to 5% of the meteors assigned to a major shower
just happen to be aligned with its radiant. For the Northern Taurids, kappa Cygnids and sigma Hydrids it's 11 to 20%.
They aren't subtracted. They are equally frequent at all elevations of the radiant.

**Code.** The tables of 24 station nights with all settings agree with an independent calculation. Without the option
all numbers of the usual calculation are identical to those before (40 station nights), except for nights which end with
a clear period of 60 to 90 minutes and nights with wrong stored collecting areas.

**Stored collecting areas.** Of 22,331 archived nights with stored areas, 831 didn't agree with their mask and platepar.
For 473 of them, most from the Perseids of 2019 and the Quadrantids of 2022, the areas covered only 58% of the image, so
the fluxes were 1.6 times too high. The others were mostly 2 to 12% off.

## What remains open

1. **Visual magnitudes.** The ZHR depends on the difference between the eye and today's cameras, which hasn't been
   measured directly. Cameras with a V filter or meteors estimated by visual observers would give it.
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
