# Meteor flux, population index and ZHR with the per-block geometry

With the option `--block-geometry`, RMS computes the flux of a meteor shower in a new way:

- The sensitivity of the cameras to **meteors** is measured with meteors. The usual calculation takes it from stars,
  which makes the limiting magnitude about 2.5 mag too faint and the fluxes at a given magnitude about three times too
  low.
- Every part of the field of view gets its own distance, angular speed and sensitivity, without counting any of them
  twice.
- The population index is measured from the data, with an uncertainty, and can change along the activity.
- The main result is the flux at the limiting magnitude of the cameras, about +1. It hardly depends on the population
  index. The flux at +6.5 and the ZHR are derived from it, and their uncertainty due to the index is shown.
- Meteors which are lost in moonlight and twilight are corrected, and so are cameras which always record fewer or more
  meteors than the others.
- Limiting masses and mass indices use a relation between the magnitude and the mass which was measured for every
  shower.

The fluxes aren't adjusted to visual, video or radar rates. Only the scale of the ZHR is, because the ZHR is defined by
what visual observers see: one number for all showers was [calibrated with published visual
ZHRs](#calibration-of-the-zhr).

The option is off by default. The usual calculation gives the same numbers as before, with three exceptions:

- A clear period of 60 to 90 minutes at the end of the night is now used like every other one (issue #940). It was left
  out before.
- Stored collecting areas which don't agree with the mask or the platepar of the night are computed again, with a
  threshold in the middle for grey masks.
- Combined bins can be exactly as long as the shortest duration. Rounding errors often made them one step longer.

**Contents:** [Running it](#running-it) · [Time-area product of a camera](#time-area-product-of-a-camera) · [Limiting
magnitude for meteors](#limiting-magnitude-for-meteors) · [Population index](#population-index) · [Magnitude
distribution](#magnitude-distribution) · [Fluxes and ZHR](#fluxes-and-zhr) · [Calibration of the
ZHR](#calibration-of-the-zhr) · [Masses](#masses) · [Overview graph and table](#overview-graph-and-table) ·
[Results](#results) · [Checks](#checks) · [What remains open](#what-remains-open) · [Changes to the earlier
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
- The tables of the stations are kept separate from those of the usual calculation, in `<station>/<night>/block-v6_s=…`
  in the folder given with `--metadir`, or in the folder of the night without this option. The names contain the mass
  index and a code for the settings of the limiting magnitude, so tables computed with other settings aren't used.
  Delete these folders if masks, calibration or the selection change.
- FluxAuto uses the short bins of FluxBatch, 0.5 to 12 hours with at least 50 meteors, instead of the longer ones in the
  shower table, which would flatten narrow maxima. Bins given with `--binning` are used unchanged. The maximum in the
  header of the table comes from bins of its own, which are even shorter (at least 15 minutes and 20 meteors,
  `CURVE_BINS`), so it doesn't depend on the bins in the graph.
- The collecting areas stored with the nights are compared at one height with the present mask and platepar. If they
  don't agree within 2%, they are computed again, and the stored file stays as it is. Before June 2022 the stored areas
  covered only a part of the image if there was no mask. This check also works in the usual calculation, but that one
  first looks for tables from earlier runs (`flux_fixed_bins_*`), which can contain fluxes with the wrong areas. Delete
  them or use a new folder for `--metadir`.
- Pixels of the mask above 127 count as open sky. Some masks were painted with a dark grey instead of black, or with a
  light grey instead of white.
- Without explicit output folders the products of FluxAuto go to `block-v6` in the data directory. Explicit folders are
  used as given, so don't share them with the usual products.

## Time-area product of a camera

The field of view is divided into blocks. A meteor of the shower which appears in a block at the distance $R$ is
recorded if its magnitude at 100 km is brighter than the limiting magnitude $m$ of the block, see the next section. The
time-area product of the camera, for all meteors brighter than +6.5, is

$$
E = t \, \sin h \sum_i A_i \, w_i \, r^{\,m_i - 6.5} ,
$$

where $A_i$ is the area of block $i$ on a layer of the atmosphere, $w_i$ the share of the meteors at this height, $r$
the population index, $h$ the elevation of the radiant and $t$ the clear time. All magnitudes are those which the
meteors would have with the radiant at the zenith. Otherwise they are fainter, see [Entry angle](#entry-angle).
Cameras with bright limits have a slightly smaller time-area product, see
[Magnitude distribution](#magnitude-distribution). The flux of all meteors brighter than +6.5 is the number of recorded
meteors divided by the sum of the time-area products of all cameras.

Blocks closer than 15° to the radiant, slower than 4° per second or lower than 20° above the horizon are left out, and
so are the meteors with their middle in them.

Meteors are only assigned to a shower inside its activity period in the shower table. The first and the last nights also
cover the time outside of it, so the time-area products before the beginning and after the end of the period don't count
either. Otherwise the flux at both ends of the activity would be too low.

The mean of $m_i$ weighted by the time-area product is the *mean LM of the field*, $\bar m$. Changing the index changes
the time-area product by $r^{\,\bar m - 6.5}$, so the flux at $\bar m$ doesn't depend on the index in the first order.

## Limiting magnitude for meteors

### Why not from the stars

The limiting magnitude for stars is judged on averages of 256 frames. A meteor is seen on a few single frames, which
have much more noise. A limit for meteors has to be measured with meteors.

### Measurement

Meteors recorded from several sites have a known position and brightness. For each of them, and for each camera which
had it in its field of view, we asked whether this camera recorded it as well. The brightness comes from the cameras at
least at two other sites, so it's independent of the tested camera. There are 483,006 such views of 68,794 meteors of
all speeds, from 1,061 cameras in 28 countries on 118 nights since November 2022, which were chosen at random. The
meteors were matched directly between the stations. The trajectories can't be used, because they leave out most meteors
with fewer than six points, and these are the ones close to the limit.

The share of recorded meteors rises from 0 to 95.6% within about 1.5 mag. The magnitude at which half of the detectable
meteors are recorded is

$$
m = p - 6.81 - 5 \log_{10}\frac{R}{100\,\mathrm{km}} - 1.52 \log_{10}\frac{T}{2}
- 1.62 \log_{10}\frac{w}{2.2\,\mathrm{px}} - 1.24 \log_{10}\frac{v \sin h}{25\,\mathrm{km/s}} - 0.86\,V - 0.41\,(\chi - 1) ,
$$

where the terms with $T$ and with $v \sin h$ are zero for values below 2 and 25 km/s.

| Symbol | Meaning |
|---|---|
| $p$ | $10.35 + 0.94\,(p_0 - 10.35)$, where $p_0$ is the photometric zero point |
| $R$ | distance of the meteor, with the inverse square law |
| $T$ | trail during one frame in units of the star width (FWHM) |
| $w$ | star width (FWHM) in pixels |
| $v \sin h$ | speed at which the meteor crosses the atmosphere, from the speed $v$ and the elevation $h$ of the radiant |
| $V$ | vignetting in the calibration of the camera (mag) |
| $\chi$ | air mass, 1 at the zenith and 2.9 at an elevation of 20° |

**Intensity filter.** Until November 2022, RMS rejected detections by their peak brightness
(`min_patch_intensity_multiplier` $k$). Many stations used this filter until December 2026. It needs a certain
brightness on the image, so it has a limit of its own: −6.81 is replaced by $-7.60 - 2.5 \log_{10}(k/2.5)$, the trail
only counts from 4 star widths, and the factor of the vertical speed is 0.48. Both have to keep a meteor, so the
brighter one of the two limits is used. With a multiplier of 1 or less the filter has no effect.

The settings are in `FluxConfig` in `Utils/Flux.py`. The recorded share at the magnitude $M$ is
$0.956/(1 + e^{4.71 (M + z - m)})$, where $z$ is a scatter of 0.26 mag between meteors of the same magnitude (the
steepness is 5.19 with the filter). For population indices around 2 a sharp limit at $m$ gives the same number of
meteors as this curve within 5%, and `detectionCurveFactor` corrects the rest.

### What it means

- The detector needs a fixed brightness on the image, so the limit follows the photometric zero point. The share of 0.94
  is slightly below one because the more sensitive cameras have a little more noise, and because the zero points of
  single nights have random errors. It matters for the population index, which comes from the comparison of cameras with
  different limits: with a share of one, $\ln r$ would be about 6% too low.
- About 60% of the drop in the surface brightness of a long trail is lost, because a longer trail is easier to find.
- A meteor which crosses the atmosphere quickly is visible on fewer frames. The factor of 1.24 is the one of a detector
  whose signal to noise ratio grows with the square root of the number of frames (1.25).
- The focal length of the lens makes no difference if the zero point is the same.
- **Vignetting.** Most calibrations contain a fixed coefficient which is too large. The same meteor recorded at
  different places in the images of several cameras shows that 74% of it is real for the magnitudes, and the brightness
  of 246,000 stars gives a similar number. For the detection it's 86%.
- **Horizon.** The loss of 0.41 mag per air mass is larger than the extinction alone (0.25 mag according to the
  stars), because the sky close to the horizon is also brighter.
- Single cameras scatter by about 0.2 mag around the formula. That averages out in the network.

The formula was tested with 272,995 views of 36,874 meteors from 34 other nights. The cameras recorded 68.8% of them,
and 68.1% were expected. This is a difference of 0.02 mag. It stays below 0.1 mag for all speeds, distances, elevations
and places in the image. The exceptions are trails longer than 9 star widths (0.2 mag) and stars narrower than 1.8 px
(0.3 to 0.6 mag), together 3% of the views.

### Entry angle

When the radiant is low, fewer meteoroids cross a horizontal area, by a factor of $\sin h$. In addition, a meteoroid
which enters at a low angle spreads its light over a longer path, so the same meteoroid produces a fainter meteor. The
limiting magnitude $m$ of every block is therefore lowered by

$$
2.0 \, \log_{10} \frac{1}{\sin h} ,
$$

which is 0.6 mag at an elevation of 30° (`entryAngleLoss`). A single body without fragmentation would have 2.5. Without
the effect of the duration (the term with $v \sin h$ above) the number of meteors falls as $\sin^{\gamma} h$ with the
zenith exponent

$$
\gamma = 1 + 2.0 \, \log_{10} r .
$$

Here $r$ is the index at the limiting magnitude of the camera. It's larger for cameras with a bright limit, see
[Magnitude distribution](#magnitude-distribution), and so is the exponent.

- **Measurement.** The rates of single cameras while the radiant rises and sets, compared with all others at the same
  time: 1.7 million meteors of nine showers in 36 seasons since November 2022. The fit gives 2.00 ± 0.04. With this
  value the cameras record as many meteors as expected within 1.5% for all elevations of the radiant from 15° to 90°.
- **Why the duration matters.** A meteor of a fast shower is visible on fewer frames when the radiant is high. That
  hides a part of the loss at low angles. If it's left out, the constant is only 1.4, and it falls with the speed, from
  1.7 for the slow showers to 0.95 for the Leonids (see the table). With the duration there is no trend with the speed.
- **Other measurements.** The light curves of more sensitive cameras give 2.1: meteors with the same energy last longer
  when they enter at a low angle, and their peak is fainter by the same factor. Visual meteors gave 1.08 (Jenniskens
  1994, A&A 287, 990) and photographic ones 1.53 (Bellot Rubio 1995, A&A 301, 602), both without the duration.

| Shower | Speed (km/s) | Constant | Without the duration |
|---|---|---|---|
| URS | 33 | 1.74 ± 0.08 | 1.62 ± 0.07 |
| GEM | 35 | 1.96 ± 0.01 | 1.69 ± 0.03 |
| SDA | 41 | 2.01 ± 0.02 | 1.65 ± 0.02 |
| QUA | 41 | 1.96 ± 0.08 | 1.73 ± 0.08 |
| LYR | 47 | 1.80 ± 0.08 | 1.24 ± 0.05 |
| PER | 59 | 2.21 ± 0.04 | 1.48 ± 0.01 |
| ETA | 65 | 2.03 ± 0.02 | 1.33 ± 0.06 |
| ORI | 66 | 1.98 ± 0.01 | 1.23 ± 0.07 |
| LEO | 70 | 1.62 ± 0.03 | 0.95 ± 0.04 |

For single showers the exponent differs from the law by 0.06 on average. Only the one of the Ursids is lower by more
than 0.1 (0.17 ± 0.05). An error of 0.1 is used.

Before, 1.5 was used for all showers (Molau & Barentsen 2013). This made the Perseids up to 20% too strong while the
radiant was low.

### Moonlight and twilight

A camera records fewer meteors under a bright sky than its limiting magnitude and its field of view promise. The
collecting area is therefore multiplied by the share of the meteors which is still recorded (`brightSkyEfficiency`),

$$
e^{-s}, \quad s = \sqrt{\left(0.35\,\frac{M}{M + 5}\right)^2 + \left(0.05\,T\right)^2} .
$$

- $M$ is the brightness of the moonlight in the middle of the field of view, relative to the dark sky. It depends on the
  phase and the elevation of the Moon, on its distance from the field and on the elevation of the field (Krisciunas &
  Schaefer 1991, PASP 103, 1033). While the Moon rises from -2° to +6°, the light grows evenly.
- $T$ is the brightness of the twilight, $2^{h + 14}$ for a Sun at the elevation $h$ in degrees. The twilight is as
  bright as the dark sky when the Sun is 14° below the horizon, and it doubles with every degree.
- Observations with the Sun higher than -12° ($T > 4$) aren't used, because the loss isn't known well there. This is 2%
  of the time-area product.

The background level in the images of 2400 nights confirms the dependence on the phase and on the distance for the Moon.
The rule for the rising Moon and the one for the twilight were measured with these images.

| Sky | $M$ or $T$ | Meteors lost |
|---|---|---|
| half Moon at 40° elevation, field 90° away | 1.4 | 7% |
| full Moon at the same place | 15 | 23% |
| Sun at -16° | 0.25 | 1% |
| Sun at -14° | 1 | 5% |
| Sun at -12° | 4 | 18% |

The loss was measured in three independent ways:

1. **Shower meteors.** Cameras which observed the same shower in the same hour under different skies have to measure the
   same activity. 3.4 million meteors of nine showers between 2020 and 2026 were used, with a free activity for every
   hour and a free sensitivity for every camera and season. The strengths are 0.345 ± 0.025 for the Moon and
   0.048 ± 0.003 for the twilight.
2. **Sporadic meteors.** A map of the sporadic flux predicts how the number of meteors changes during a night. The hours
   under a bright sky were compared with the dark hours of the same camera in the same night, for 0.9 million meteors of
   19,563 nights. The strengths are 0.50 ± 0.04 and 0.051 ± 0.004.
3. **Single meteors.** The brightness of a meteor is known if other sites recorded it. The chance that a camera records
   it as well was compared for 5.2 million pairs of meteors and cameras.

| Moonlight $M$ | Correction | Showers | Sporadic meteors | Single meteors |
|---|---|---|---|---|
| 1.5 | 8% | 7% | 11% | 7% |
| 5.4 | 17% | 16% | 21% | 13% |
| 13 | 22% | 22% | 25% | 17% |
| 22 | 25% | 27% | 26% | 19% |

| Twilight $T$ (Sun) | Correction | Showers | Sporadic meteors | Single meteors |
|---|---|---|---|---|
| 1 (-14°) | 5% | 4% | 4% | 7% |
| 2 (-13°) | 10% | 9% | 11% | 12% |
| 4 (-12°) | 18% | 19% | 17% | 18% |
| 7.7 (-11°) | not used | 29% | 20% | 25% |
| 15 (-10°) | not used | 44% | 21% | 31% |

- In the twilight all three agree within 3% while the Sun is below -12°. When the Sun is higher, they differ by up to a
  factor of two, and the reason isn't known.
- In moonlight the three results lie on both sides of the correction, by up to 5% above and 7% below it. This is the
  uncertainty of the number of meteors under a full Moon.
- The loss is the same for fast and slow showers, for showers with many and with few faint meteors, and in all years.
  A share of all meteors also describes the showers better than a change of the limiting magnitude. The larger loss of
  the sporadic meteors in moonlight would fit a change of the limiting magnitude, so this question isn't settled.
- The photometric zero point drops by up to 0.2 mag in strong moonlight. This is already contained in $p_0$.
- The correction has to be measured again when the detection of meteors or the test for clouds changes.

The loss follows the brightness of the image. A pixel is only taken as part of a meteor if it's brighter than the mean
image by 3.5 times the noise and 12 levels, and the noise grows with the brightness. At a background level of 72 instead
of 47 this threshold is 0.36 mag higher. The formula of the limiting magnitude doesn't contain the noise. Fewer pixels
above the threshold also make the magnitudes of all meteors too faint, so bright meteors seem to be missing as well.
Cameras under a bright city sky lose as many meteors as those which are equally bright because of the twilight. This is
contained in the next correction.

### Sensitivity of single cameras

Some cameras always record fewer meteors than the others do under the same conditions, and some record more. The
collecting area of every camera is therefore multiplied by a factor (`Utils/FluxCameras.py`),

$$
f = \frac{16 + \sum w\,n}{16 + \sum w\,x}, \quad w = e^{-|\Delta t|/1~\mathrm{yr}} .
$$

The sums go over the other seasons of the camera, where a season is one shower in one year. $n$ is the number of meteors
which the camera recorded. $x$ is the number expected from its time-area product and from the smooth activity curve of
all cameras. Seasons which are $\Delta t$ away in time count less, because a camera can change. Visual observers have a
perception coefficient for the same reason.

- **The season itself is never used for its own factor**, so a curve can't influence itself.
- With few meteors the factor stays close to 1. The factors scatter by 25% between the cameras, which has the same
  weight as 16 meteors.
- The factors are divided by their mean. They change how much each camera contributes, but not the mean flux.
- The population index is measured without the factors, because they depend on the indices of the other showers.

FluxAuto keeps the numbers in `flux_cameras.csv` in the folder given with `--metadir`, and adds those of the reference
year after every run. The factors are 1 as long as there is no such file. `Utils.FluxBatch` uses the file given with
`--camera-table`, and adds the numbers if the batch only contains one season. Runs with a given index don't change the
file, because a wrong index looks like a difference between the cameras.

The factors were tested with seasons which weren't used for them (8,719 seasons of 1,536 cameras, nine showers from 2020
to 2026):

| Scatter | Without factors | With factors |
|---|---|---|
| recorded relative to expected meteors of a camera in a season | 34% | 16% |
| the same for all cameras of a country | 16% | 6% |

The factors describe real differences. Cameras which record few meteors measure the same meteors fainter than the other
cameras do, relative to the stars. This was tested with 150,000 pairs of light curves at the same heights:

| Difference in magnitude to the other cameras | −0.5 | −0.3 | −0.1 | +0.1 | +0.3 | +0.5 | +0.75 | > +0.9 |
|---|---|---|---|---|---|---|---|---|
| Recorded relative to expected meteors | 1.20 | 1.10 | 1.07 | 0.97 | 0.83 | 0.59 | 0.54 | 0.48 |

The largest group are 39 cameras in one Korean city. They measure the same meteors 0.8 mag fainter than the other
cameras in the country and record half of the expected number, in all showers and years.

## Population index

A more sensitive camera sees more meteors, and the population index says how many more. All cameras observing in the
same 5 minutes are under the same shower. The way they share the recorded meteors depends on their time-area products
and limiting magnitudes and on the index, but not on the activity. `Utils/FluxIndex.py` finds the index which makes the
shares most likely. No magnitudes of single meteors are used. The index is defined for meteors of +1.5 and fainter. The
time-area products already contain the smaller number of bright meteors, so the index doesn't depend on the limits of
the cameras.

Only cameras in the same part of the world are compared (Europe and Africa, the Americas, Asia and the Pacific). Each of
these parts has its own set of cameras and only sees some hours of the activity. If they are compared with each other,
their differences look like a change within a day. For example, the Quadrantids of 2025 seem to have a deep dip some
hours after the maximum, but it only comes from the cameras in Korea and Japan. They gave 1.16 ± 0.06 between 283.3° and
283.4°, while the European cameras gave 1.99 ± 0.08 between 283.3° and 283.7°.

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
- **Cameras.** Every camera records about 27% more or fewer meteors than expected, always in the same direction
  (`CAMERA_SCATTER`). This is the largest error if there are only a few cameras.
- **Years and regions.** The level of a single year in one part of the world is off by about 11% because the set of
  cameras changes, so single years use the curve from all years. The points of every year and region are drawn scaled to
  this level.
- **Uncertainty.** It includes the statistical errors, the scatter of the cameras and of the years, and 7% for the
  limiting magnitudes and the number of bright meteors.

![Population index of nine showers](media/flux_index.png)

*Population index along the activity of nine showers from 2020 to 2026. Small symbols: single years, seen from one part
of the world. Black squares: their means. Line: the index which is used, with its uncertainty. The vertical line and the
shaded period are the maximum of the activity.*

The index changes in four of the nine showers:

| Shower | Index outside the dip | Lowest index | Solar longitude | Odds for a change |
|---|---|---|---|---|
| GEM | 2.16 | 1.62 ± 0.05 | 262.5° ± 0.1° | more than 1000 to 1 |
| LEO | 1.90 | 1.46 ± 0.05 | 236.9° ± 0.2° | more than 1000 to 1 |
| PER | 1.79 | 1.56 ± 0.04 | 139.1° ± 0.7° | more than 1000 to 1 |
| SDA | 2.22 | 2.01 ± 0.06 | 127.0° ± 0.7° | more than 1000 to 1 |

The odds say how much more probable the measurements are with a dip than with a constant index. Odds of 3 to 1 are weak
evidence and those above 20 to 1 are strong. The errors don't contain the 7% which are common to the whole shower.

- **Geminids.** The dip is certain. It comes half a day after the maximum of the activity.
- **Leonids.** The dip is certain as well. It follows the maximum by about one day.
- **Perseids and Southern delta Aquariids.** The index is lowest close to the maximum. The change is small and lasts for
  days, about as long as the activity itself. Other meteors which are aligned with the radiant by chance cause the same
  kind of change, because they have a higher index and their share is the lowest at the maximum. This share was
  determined with the trajectories of the same meteors. Without them the change of the Southern delta Aquariids
  disappears (odds of 2.5 to 1), and the one of the Perseids is only half as large (240 to 1). The changes of the
  Geminids and Leonids stay certain.
- **eta Aquariids.** The index rises from 1.98 to 2.20 ± 0.09 ten days after the maximum (730 to 1). Few cameras observe
  at that time.
- **Other showers.** The index of the Quadrantids and Lyrids is constant within the errors. The Ursids may have a higher
  index shortly before the maximum and the Orionids a lower one after it (60 and 30 to 1).

The index of the nine showers:

| Shower | Measured index (±1σ) | Shower table | From the brightness of the meteors at +1.5 |
|---|---|---|---|
| QUA | 1.83 (1.69–1.97) | 2.10 | 2.06 |
| LYR | 1.85 (1.72–2.00) | 2.10 | 2.23 |
| ETA | 2.05 (1.90–2.22) | 2.10 | 1.98 |
| SDA | 2.12 (1.96–2.28) | 2.30 | 2.24 |
| PER | 1.61 (1.49–1.74) | 2.00 | 1.83 |
| ORI | 2.03 (1.88–2.19) | 2.20 | 1.94 |
| LEO | 1.71 (1.59–1.85) | 2.90 | 1.40 |
| GEM | 1.91 (1.77–2.05) | 1.90 | 1.99 |
| URS | 2.09 (1.93–2.26) | 1.70 | 2.25 |

The last column is an independent check. It comes from the measured magnitudes of 1.8 million meteors. The indices of
the small showers are in the [table below](#small-showers) and in the shower list.

## Magnitude distribution

The index isn't the same for all magnitudes. For the Geminids it's about 1.9 at the limit of the cameras, 2.3 at
magnitude 0 and 2.9 at −2, so there are fewer bright meteors than a power law predicts. $\ln r$ grows by 0.12 ± 0.03 per
magnitude toward bright meteors. There are two independent measurements:

- **The numbers of meteors** of cameras which observed at the same time, without any magnitudes. 2.2 million meteors of
  nine showers give 0.08 ± 0.02. Cameras with a limit of −0.5 record 21 ± 3% fewer meteors than they would with a
  constant index, and cameras with a limit of −1.0 25 ± 5% fewer. The same cameras also see less of a shower with a low
  radiant, because the meteors are fainter there. This change of the zenith exponent with the limit of the camera gives
  0.15 ± 0.03. For limits between +1.5 and +2.7 the index still falls by 0.04 ± 0.02 per magnitude. More sensitive
  cameras don't find a lower index for meteors down to +5, so it's constant there.
- **The magnitudes** of 1.8 million meteors, corrected for saturation. They give 0.18 ± 0.01 for meteors which are 0.75
  to 1.5 mag brighter than the limit of the camera, and 0.10 ± 0.02 for meteors which are 2 to 3 mag brighter. A part of
  it isn't real, because sporadic meteors close to the limit show 0.09 ± 0.02 as well. They show nothing farther from
  the limit. The showers are about 0.1 above the sporadic meteors everywhere.

The slow showers don't fit into this picture completely. The numbers of meteors give 0.02 ± 0.02 for the Geminids,
Ursids, Quadrantids and Southern delta Aquariids together and 0.12 ± 0.02 for the fast showers, but the magnitudes of
the Geminids give 0.15. The reason isn't known. The adopted error of 0.03 covers the scatter between the showers.

The number of meteors brighter than $M$ is thus

$$
F(M) = F(6.5) \, r^{\,M - 6.5} \exp\left(-0.06 \, \max(0,\; 1.5 - M)^2\right) ,
$$

which is `cumulativeFluxRatio` in the code. It's used in three places:

- In the time-area products. Without it, the index and the flux at +6.5 of showers which were observed with bright
  limits come out too high, for example by 10% and by a factor of 1.6 for the Perseids. The flux at the limit of the
  cameras changes by a few percent only.
- In the flux at the limit of the cameras.
- In the ZHR, because visual observers mostly see meteors which are bright for the cameras. At the same flux at +6.5 the
  ZHR is 19 to 43% lower than with a power law.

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
m_{eye} - m_{camera} = 2.05 + 2.5 \log_{10} \frac{v}{50~\mathrm{km/s}} ,
$$

where $v$ is the apparent speed of the shower (`visualMagOffset`). It's 1.7 mag for the Geminids, 2.3 mag for the
Perseids and 2.4 mag for the Orionids. **0.3 mag more make the ZHR 18 to 24% lower.** The fluxes don't depend on it.
Every graph with a ZHR and the header of the table give the number which was used.

## Calibration of the ZHR

The difference between the eye and the cameras was adjusted so that the ZHRs agree with those of visual observers. It's
the only number of the calculation which comes from other observations, and it's the same formula for all showers and
years.

**Visual data.** 324 ZHRs in 25 published profiles and maxima of ten showers between 2020 and 2025. Most are from the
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
| tau Herculids | 16 | 2022 (IMO) | 1.3 ± 0.3 | 0.8 | 1.58 ± 0.41 |
| kappa Cygnids | 25 | 2021 (Miskotte) | 1.4 ± 0.2 | 1.3 | 1.06 ± 0.22 |
| Ursids | 35 | 2025 (Miskotte) | 0.8 ± 0.3 | 1.7 | 0.49 ± 0.12 |
| Geminids | 36 | 2020, 2025 (IMO, Miskotte) | 1.7 ± 0.2 | 1.7 | 0.98 ± 0.13 |
| Southern delta Aquariids | 41 | 2025 (Miskotte) | 2.0 ± 0.3 | 1.8 | 1.15 ± 0.28 |
| Quadrantids | 42 | 2020, 2022, 2025 (IMO, Miskotte) | 1.9 ± 0.2 | 1.9 | 1.04 ± 0.12 |
| Lyrids | 48 | 2022, 2025 (IMO) | 2.0 ± 0.3 | 2.0 | 0.97 ± 0.18 |
| Perseids | 60 | 2020, 2021 (IMO, Miskotte) | 2.4 ± 0.2 | 2.3 | 1.07 ± 0.15 |
| Orionids | 67 | 2020 (IMO) | 2.4 ± 0.3 | 2.4 | 1.03 ± 0.23 |
| eta Aquariids | 67 | 2021, 2025 (IMO) | 2.4 ± 0.2 | 2.4 | 1.01 ± 0.18 |

- The fit gives 2.07 ± 0.07 mag with all ten showers and 2.03 ± 0.08 mag without the two slowest ones, and 2.05 is used.
  The fit stays between 2.04 and 2.12 mag if any single shower is left out, and it gives 2.07 mag with the profiles
  observed in moonlight.
- **The difference grows with the speed.** If the factor in front of the logarithm is free, it's 2.2 ± 0.4. The value
  2.5 is used, because it means that the brightness for the eye relative to the camera is inversely proportional to the
  speed. A constant difference is clearly worse (the AICc is higher by 13): the Orionids, eta Aquariids and Perseids
  would be 40 to 60% too high, and the kappa Cygnids and tau Herculids about 35% too low. If the speeds are exchanged at
  random between the showers, 0.2% of the permutations give such a strong trend.
- The ZHRs of the ten showers agree with the visual ones within 27% (RMS), and within 16% without the Ursids, which were
  compared during a short outburst only.
- **Slow showers.** Only the kappa Cygnids and the tau Herculids are slower than 35 km/s. Their ZHRs agree with the
  visual ones within 1.5 standard deviations. With a factor of 2.0 instead of 2.5 the ZHR of the tau Herculids would be
  22% lower and that of the kappa Cygnids 10% lower, but those of the other showers would change by less than 8%. The
  ZHRs of slow showers are therefore less certain.

![Difference between the eye and the cameras](media/zhr_offset.png)

*Difference between the eye and the cameras which every visual profile needs, against the speed of the shower. The grey
band is ±0.2 mag around the formula. The squares are single sessions in which the same meteors were seen by eye and
recorded with image intensifiers (Molau 1995, Shigeno & Toda 2008).*

**What the number contains.** It's an empirical calibration of the ZHR and not only a difference of colours. These
causes are known or possible:

- Meteors are red. The colour of the glowing gas (4000 to 5500 K, compared with stars) makes them 0.3 to 0.8 mag
  brighter for a camera without a filter than for the eye.
- The same meteors were 0.5 to 1.2 mag fainter for visual observers than for video cameras with image intensifiers
  (Molau 1995; Shigeno & Toda 2008).
- Visual ZHRs are computed with a zenith exponent of 1.0 and ours with 1.5 to 1.7. This is worth 0.1 to 0.2 mag.
- The perception probabilities of visual observers, and any error of the scale of our fluxes (15% correspond to 0.2
  mag), end up in the same number.
- The speed: the emission of the air grows with it. Part of this light is in the near infrared, which the cameras see
  and the eye doesn't, for example the oxygen line at 777 nm. In fireballs this line has only 0.4% of the light at 35
  km/s and 3% at 67 km/s (relation of Vojáček et al. 2022), so it makes them brighter by less than 0.03 mag. The formula
  needs 0.7 mag. For this the near infrared light of fast meteors would have to be about three times as strong as that
  of the glowing gas. The line alone isn't enough, but all lines and bands of oxygen and nitrogen in the red and near
  infrared together may be, because some small fast meteors show only lines of the air (Vojáček et al. 2015). This
  hasn't been measured for meteors of magnitude +1.5.
- The speed again: observers estimate moving lights too faint. Davis (1963) compared the estimates of an observer with a
  photometer. Meteors were estimated 0.9 ± 0.1 mag too faint, 0.6 mag of it because of their motion and 0.3 mag because
  the observer averages over the light curve. This is the most likely reason for the change with the speed. The few
  direct comparisons of observers with cameras don't show it, with 0.5 and 0.7 mag for Perseids and 1.0 mag for
  Geminids.

**What it means.** The level of these ZHRs isn't independent of the visual observations any more, so it can't be used to
check them. The shape of the profiles, their times and the ratios between years are independent, and so are all fluxes.

**Sources of the visual ZHRs.** J. Rendtel in Meteoros 3/2020 and 3/2021 (Quadrantids), 10/2020 (Perseids), 2/2021
(Geminids), 6/2021 and 6/2022 (Lyrids), 11-12/2021 (Orionids), 3/2022 and 3/2025 (Quadrantids), 5/2025 (Lyrids), 7/2025
(eta Aquariids) and 10/2025 (Perseids); Rendtel 2022, WGN 50:26 (Orionids 2020); IMO Meteor Shower Calendar 2027 (eta
Aquariids 2020 and 2021); Vida et al. 2022, MNRAS 515:2322 (Perseids and Geminids 2021); Abe et al. 2026,
arXiv:2611.30331 (Geminids 2025); Miskotte in eMetN (Geminids 2020, Perseids and kappa Cygnids 2021, Quadrantids,
Southern delta Aquariids and Ursids 2025); Rendtel & Arlt 2022, arXiv:2209.12297 (tau Herculids 2022). Comparisons and
spectra: Davis 1963, MNRAS 126:445; Molau 1995, WGN 23:225; Shigeno & Toda 2008, WGN 36:79; Vojáček et al. 2015, A&A
580, A67; Vojáček et al. 2022, A&A 668, A102.

## Masses

The fluxes are given down to a magnitude. Masses are only needed to compare them with other instruments and with models.
Neither the fluxes nor the ZHR depend on them.

The mass of a meteoroid follows from the light which it radiates during its whole flight:

$$
m = \frac{2 P_0 T}{\tau v^2}~10^{-0.4 M} ,
$$

where $M$ is the peak magnitude, $v$ the speed, $P_0 = 945$ W the power radiated by a meteor of magnitude 0 (Brown et
al. 2017) and $\tau$ the luminous efficiency of the whole trail. $T$ is the duration of the light, which is the whole
radiated energy divided by the power at the peak. It depends on the structure of the meteoroids, so it was measured for
every shower. The GMN cameras measure the peaks 0.20 ± 0.02 mag brighter than the cameras which recorded the light
curves. 0.2 mag are therefore added to the GMN magnitudes in this formula. All other magnitudes in this section are
those of the GMN.

The luminous efficiency is the share of the kinetic energy which becomes light. For a single fragment it depends on the
speed and the mass (Vida et al. 2024, Icarus 408, 115842, Eq. 3). Meteoroids of this size break up into small grains,
which make most of the light and are more efficient than a body with the mass of the whole meteoroid. The equation for
fragments would therefore give masses which are three times too high. The efficiency of the whole trail comes from 196
meteors for which every fragment and every grain was modelled with that equation (Vida et al. 2024; Buccongello et al.
2024, Icarus 410, 115907; Vovk et al. 2026, Icarus 449, 116963; Vovk et al., submitted):

$$
\ln \tau = -13.38 + 6.00 \ln v - 0.17~(\ln v)^3 ,
$$

with $\tau$ in % and $v$ in km/s. It's 0.6% at 15 km/s, 1.4% at 31 km/s and 0.45% at 67 km/s. The models scatter by 28%
around it. At the same speed it doesn't depend on the brightness, so it doesn't change the slopes below.

The light curves of the GMN cameras can't be used for this. They only contain about half of the path, because the faint
beginning and end are missing, and bright meteors are saturated. The durations come from 2543 light curves of 29
showers, recorded with cameras which see meteors down to about +7. The duration also changes with the brightness, so
every shower has its own slope $c$ between the magnitude and the logarithm of the mass:

$$
\log_{10} m = \log_{10} m_0 - \frac{M - 1.5}{c} , \qquad s = 1 + c \log_{10} r .
$$

| Shower | Speed (km/s) | Light curves | $c$ | $T$ at +1.5 (s) | Mass at +1.5, $m_0$ (mg) | Mass at +6.5 (mg) |
|---|---|---|---|---|---|---|
| Quadrantids | 42 | 9 | 2.45 ± 0.15 | 0.18 | 3.3 ± 0.4 | 0.031 |
| Lyrids | 48 | 28 | 2.35 ± 0.12 | 0.17 | 3.0 ± 0.3 | 0.022 |
| eta Aquariids | 67 | 36 | 2.61 ± 0.19 | 0.11 | 2.1 ± 0.2 | 0.026 |
| Southern delta Aquariids | 42 | 206 | 2.87 ± 0.14 | 0.17 | 3.3 ± 0.2 | 0.059 |
| Perseids | 60 | 641 | 2.54 ± 0.04 | 0.12 | 2.1 ± 0.1 | 0.023 |
| Orionids | 66 | 316 | 2.61 ± 0.07 | 0.15 | 2.8 ± 0.1 | 0.034 |
| Leonids | 71 | 23 | 2.36 ± 0.13 | 0.15 | 3.2 ± 0.4 | 0.024 |
| Geminids | 36 | 325 | 2.73 ± 0.06 | 0.21 | 4.8 ± 0.2 | 0.071 |
| Ursids | 35 | 31 | 2.46 ± 0.11 | 0.20 | 4.8 ± 0.4 | 0.044 |
| Southern Taurids | 30 | 351 | 2.20 ± 0.04 | 0.37 | 11.9 ± 0.7 | 0.064 |

The values of all 29 showers are in `share/flux_masses.csv`. FluxBatch and FluxAuto use them for the limiting masses and
the mass indices on the graphs and in the tables (`Utils/FluxMass.py`). Showers without light curves get the mean
values, $c = 2.47 \pm 0.21$ and $T = 0.19$ s $(v / 40~\mathrm{km/s})^{-0.89}$ at +1.5, with an error of the mass of
18%.

- **Slope.** It would be 2.5 if all light curves of a shower had the same shape, and this is right on average. Bright
  Taurids shine for longer than faint ones, which makes their slope smaller. The Southern delta Aquariids and the
  Geminids are the opposite.
- **Why earlier slopes are smaller.** If the faint ends of the same light curves are cut off at +5, +4, +3 and +2, the
  slope falls from 2.6 to 2.5, 2.3, 2.2 and 2.1. The GMN light curves of 274 meteors give 2.15, and those of the more
  sensitive cameras 2.66 for the same meteors.
- **Range.** The slopes were measured for peaks between +1.5 and +5.5. They are an extrapolation for brighter meteors
  and shouldn't be used for fireballs.
- **Radiant.** Like the magnitudes of the fluxes, the masses are for a radiant at the zenith.
- **Check.** The masses of the modelled shower meteors were computed only from their peak magnitudes and speeds. They
  agree with the masses of the models to 8% on average, with a scatter of 28%.
- **Uncertainty.** The largest one is the luminous efficiency. The published values of single meteors differ by more
  than a factor of 10, and the masses are inversely proportional to it. It should be right within 30% for most showers,
  and within a factor of 2 below 20 km/s. The errors in the table don't include this.
- **Earlier masses.** The usual calculation uses the relation of bright photographic meteors for all showers (Jacchia et
  al. 1967). At +1.5, the new masses are 0.1 (kappa Cygnids) to 1.7 (Leonids) times those, and a third of them on
  average.
- **Mass index as an option.** `--massindex` and a mass index in a batch file refer to these masses, so the graph shows
  the index which was given. Inside the code and in the names of the folders with the station tables, the mass index is
  the one for $c = 2.5$. There it's only another way to write the population index.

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

- **Only measured points.** The graphs show the points with their error bars and no curve fitted to them, because a
  curve looks more certain than the data are, above all where there are few points.
- **Maximum.** The header of the table gives the maximum of a smooth curve through the points, and the graph of the
  index marks its time (`smoothActivity`). Use this maximum. The highest single point is nearly always too high. At
  every position a straight line is fitted to the points around it. The whole season has one width of this smoothing,
  the one with the smallest expected error of the curve. This error follows from the differences between the points and
  the curve and from the known errors of the points (Mallows 1973, Technometrics 15, 661). The penalty for narrow widths
  is 1.4 times larger than in this method, so that the curve doesn't follow the noise (Kim & Gu 2004, J. R. Stat. Soc. B
  66, 337).
  - A narrower width is only used where the improvement is larger than 3 standard deviations, after accounting for the
    search along the whole season, for example during an outburst. So a single high point doesn't become the maximum.
    The points within half a degree decide on this, but at least 15. An error which is the same for the whole season
    doesn't influence the width, because it only scales the curve.
  - The width is 1.8 hours in the Perseid outburst of 2021, 6 to 14 hours for the Geminids and 35 to 69 hours for the
    Orionids, eta Aquariids and Southern delta Aquariids.
  - If another part of the curve is higher but much more uncertain, because only a few cameras observed, it isn't taken
    as the maximum. If the curve doesn't fall by more than its error on both sides, the table says that the maximum may
    be outside the data.
- **Mean instead of a maximum.** One or two nights often can't tell if the activity has changed, because the cameras see
  the radiant at another elevation and through other clouds every hour. The curve is only used if it describes the
  points better than a constant rate by 2 ln(B) > 6. Otherwise the table gives the mean of the points and its error.
- **Error bars.** They have three parts:
  - The same meteor is often recorded by several cameras, and each of them counts it. This doesn't bias the flux, but
    the numbers scatter more than independent counts. The variance is measured from the differences between successive
    intervals of 5 minutes (`measureCountScatter`) and is typically 2 to 5 times the Poisson value.
  - The [factor of a camera](#sensitivity-of-single-cameras) is off by about 12% in every season (`CAMERA_ERROR`), and
    by 28% if the camera isn't known from other seasons. The cameras of a country share another 4% (`COUNTRY_ERROR`), or
    9% without factors. So a point is uncertain if only a few cameras or one country observed, and points with the same
    cameras share this error (`combineCameras`).
  - Some errors last for hours and are the same for all cameras which observe at the time, for example due to thin
    clouds. They are 5% (`COMMON_ERROR`) and last for about 1.4 hours. When the radiant is low, the error of the zenith
    exponent is added (0.1, `ZENITH_EXPONENT_ERROR`). It's 7% at an elevation of 30° and 14% at 15°, and it doesn't
    average out during the season.

  The smooth curve takes all these errors into account. Otherwise it would follow them. They were measured from the
  scatter of 19,794 points around broad smooth curves (59 seasons of nine showers). The final fluxes give 12.2 ± 2.6%
  for a camera, 4.7 ± 0.6% for a country, and 4.3 ± 0.2% for the error common to all cameras.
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
exponential is excluded by 70 seasons of the major showers ($-2 \ln L$ is 250 higher). The components were fitted to the
ZHRs of all seasons of a shower together, and every season could be higher or lower as a whole. Known short outbursts
were left out. Most of the earlier curves were too high, for example 55 instead of 16 for the Orionids and 134 instead
of 73 for the Perseids. The dial shows the highest sum of all showers in the next 24 hours.

**Sporadic meteors.** The yearly graph and the dial add a ZHR of 10 for them (`background_sporadic_zhr`), instead of 25
before. It was measured with the trajectories of 2025: the number of sporadic meteors relative to the number of members
of a shower with a known ZHR, for the same nights and cameras, corresponds to 7 to 14 meteors per hour averaged over the
night. It's 5 to 9 in the evening and up to 19 on autumn mornings.

## Results

![ZHR of nine showers from 2020 to 2026](media/flux_seasons.png)

*Measured ZHRs of nine showers in every year from 2020 to 2026, with standard errors. Below each shower: the ZHR at the
maximum of every year. For this, the mean activity profile of all years was scaled to all points of the year which are
above half of the maximum, without outbursts. The line is the mean. The ZHRs contain the calibration described above,
the fluxes don't.*

These seasons contain 3.4 million meteors, which were recorded in 315,000 clear station nights (counted separately for
every shower) by 1,901 cameras. The year 2019 isn't shown, because the network was too small. The scale is uncertain by
about 15% for the flux at the limiting magnitude of the cameras. The flux at +6.5 is uncertain by a factor of 1.7,
because of the index and its change with the magnitude.

- **Showers which are the same every year.** The maxima of the Geminids differ by only 4% between the years (standard
  deviation), those of the Perseids and Lyrids by 7%, and those of the Southern delta Aquariids and Leonids by 9 to 11%.
  The known errors alone make 3 to 5%.
- **Eta Aquariids.** Their ZHR was 45 to 46 from 2021 to 2024, 40 ± 3 in 2025 and 34 ± 3 in 2026.
- **Quadrantids.** Their maximum really changes from year to year, by up to a factor of four.
- **Orionids.** They became weaker in 2024 and 2025 and have now 63% of the earlier maxima.
- **2026.** The Lyrids, eta Aquariids, Southern delta Aquariids and Perseids were 8 to 23% weaker than in the other
  years. At least a part of this is caused by the cameras and isn't real, see [Changes from year to year](#checks).
- **Perseids 2021.** The highest and narrowest peak in the graph is the outburst one and a half days after the yearly
  maximum. The other years are alike, except for 2026 with a short peak about ten hours before the usual maximum.
- **Leonids 2025 and 2026.** In both years there was a short peak on 15 November (solar longitudes of 232.8° to 233.0°
  and 232.7° to 232.8°). In 2025 the meteor rate of the same cameras was 3.4 ± 0.4 times higher than in the same
  hours of the night before, and 2.0 ± 0.3 times more than in the night after. In 2026 the share of the Leonids among
  the meteors triangulated by the GMN rose from 7 to 36%.

### Small showers

The shower list contains 16 more annual showers and five more outbursts (chi Cygnids of 2020 and 2025, A-Carinids of
2025 and 2026, and Volantids of 2025). Their radiants, speeds and activity periods are from the GMN trajectories of 2018
to 2026, and the ZHRs and indices from the fluxes of 2020 to 2026:

| Shower | Maximum | ZHR | Index | Members | Maximum in the graphs (years) |
|---|---|---|---|---|---|
| e-Velids (EVE) | 254.7° | 3.0 | 2.0 | 71% | 4.2 (6) |
| phi-Piscids (PPS) | 93.2° | 1.6 | 1.9 | 68% | 2.4 (5) |
| Comae Berenicids (COM) | 268.1° | 1.4 | 1.7 | 76% | 1.9 (7) |
| December kappa-Draconids (DKD) | 250.9° | 1.4 | 2.0 | 80% | 1.7 (6) |
| delta-Piscids (DPI) | 91.2° | 1.3 | 1.6 | 58% | 2.2 (4) |
| October Ursae Majorids (OCU) | 202.2° | 1.3 | 1.6 | 75% | 1.7 (7) |
| November Orionids (NOO) | 247.7° | 1.2 | 2.2 | 80% | 1.5 (7) |
| eta-Lyrids (ELY) | 50.0° | 1.1 | 1.9 | 84% | 1.3 (6) |
| c-Andromedids (CAN) | 106.3° | 0.9 | 1.8 | 68% | 1.3 (4) |
| Northern June Aquilids (NZC) | 102.5° | 0.8 | 2.3 | 65% | 1.3 (5) |
| Southern June Aquilids (SZC) | 103.0° | 0.7 | 2.2 | 56% | 1.2 (4) |
| July Pegasids (JPE) | 109.0° | 0.7 | 1.8 | 64% | 1.1 (6) |
| December theta-Pyxidids (DTP) | 249.7° | 0.6 | 1.5 | 53% | 1.2 (6) |
| h-Virginids (HVI) | 39.1° | 0.5 | 2.2 | 58% | 0.9 (3) |
| January xi-Ursae Majorids (XUM) | 298.6° | 0.5 | 1.8 | 66% | 0.7 (4) |
| gamma-Ursae Minorids (GUM) | 299.6° | 0.4 | 2.0 | 67% | 0.6 (4) |

*Members: share of the meteors assigned to the shower at the maximum which belong to it according to their
trajectories. The ZHR is that of the members alone. The last column has the median of the maxima in the graphs, which
contain all assigned meteors, and the number of years in which observations covered the maximum. The errors are about
0.2 for the index and 30% for the ZHR. The h-Virginids and gamma-Ursae Minorids are slower than the showers used for
the calibration of the ZHR.*

Five more showers (AHY, AVB, JEO, JXA and XVI) are in the list as comments, because less than half of the meteors
assigned to them are members. The same is true for some showers which have been in the list before: the Piscis
Austrinids (PAU, 18%), the Andromedids (AND, 34%), the Southern mu Sagittariids (SSG, 39%), and the kappa Cygnids (KCG),
Draconids (DRA) and Aurigids (AUR) in years without an outburst.

Most small showers repeat well. For example, the maxima of the sigma Hydrids were between 2.9 and 3.2 in all seven
years. The rates of the smallest showers are somewhat too high until 2022, because RMS removed fewer false detections
then. These showers had an exceptional year:

- **Southern Taurids of 2022 and 2025.** They had a second maximum in the first week of November (solar longitudes of
  221.7° and 223.0°) with a ZHR of 5.4 ± 0.3 and 4.5 ± 0.2. In the five other years the ZHR was 1.6 to 1.9 at the
  same time. The usual activity in `share/flux_activity.csv` is without these two years.
- **kappa Cygnids of 2021.** The ZHR was 3.9 ± 0.1, compared to 0.8 to 2.0 in the other years. They were active from
  124° to 158°, so this is their activity period in the list now.
- **October Draconids of 2024.** A ZHR of 31 ± 4 at 195.11°.
- **h-Virginids of 2020.** A ZHR of 3.2 ± 0.4 at 39.84°, compared to at most 1.6 in the other years.
- **September epsilon Perseids of 2026.** A ZHR of 13 ± 3 at 167.21°, compared to 1.7 to 3.2 in the other years.
- **delta Normids of 2026.** A ZHR of 15 ± 4 at 334.70°, compared to 1.1 to 1.3 before.
- **October Camelopardalids of 2026.** A ZHR of 10.9 ± 2.0 at 192.61°, compared to 4.0 to 7.6 in the other years.

## Checks

**Number of different meteors.** Every camera counts for itself, so the number of cameras which record the same meteor
isn't used for the flux. It's a test of the whole calculation: the directions of the cameras, the clear periods and the
limiting magnitudes. The shower meteors of 36 hours around two maxima were simulated with the measured flux and with all
cameras which observed at the time:

| | Different meteors, expected | recorded | Cameras per meteor, expected | recorded |
|---|---|---|---|---|
| Geminids 2025 | 39,558 | 39,415 | 2.26 | 2.30 |
| Perseids 2024 | 28,588 | 27,930 | 2.77 | 2.85 |

**Positions of the meteors in the field.** If the limit was wrong for distant, low or fast meteors, their share would
differ from the expected one. For 338,174 meteors of nine showers, from every fifth clear night since November 2022, the
recorded and the expected numbers agree within 3% for all places in the image and all vertical speeds, within 4% for
elevations below 60°, and within 5% for distances of 110 to 300 km. Meteors closer than 110 km are 10 to 18% more
frequent than expected, but they are only 4.7% of all. With the vignetting and the extinction of the calibration files
the differences were up to 20%. This test uses no magnitudes. The limit changes by about 2 mag within the field of a
single camera, so the same numbers also give the population index: 1.80 on average, the same as the comparison of
different cameras.

**Two halves of the network.** The stations were divided into two groups at random, and all fluxes and indices were
computed separately for each of them. The maxima of 62 seasons differ by 0.5 ± 1.3% on average and scatter by 10%, less
than the 12% expected from their errors. The indices of seven showers differ by at most 0.08, and those of the short
Quadrantids and Ursids by 0.17 and 0.21.

**Regions.** The cameras of north-western Europe, central Europe, the Mediterranean, North America and the southern
hemisphere record the same number of Geminids, Perseids, Orionids and Southern delta Aquariids relative to the expected
one within 9%, except for the Geminids in the south (18% more). The cameras in Asia record 16 to 33% fewer in all
nine showers. Most of them are in South Korea, and the 39 cameras described [above](#sensitivity-of-single-cameras)
are a part of them. The factors correct this.

**Change of the Geminid index.** If the index is higher before the maximum, faint Geminids must be active for longer
than bright ones. The measured index predicts a width at 61% of the maximum of 23 to 30 hours for meteors brighter than
−1.3 and of 45 to 52 hours for those brighter than +6, where the error is about 3 hours. Twenty years of radar
observations gave 31 and 62 hours (McIntosh & Simek 1980, BAC 31, 39). With a constant index the width would be 31 to 37
hours for all of them. The mean profile of the Canadian radar CMOR at +6.5 (Moorhead, Campbell-Brown & Brown 2024, NASA
MEO report 13) is wider than ours as well: where it has risen to half of its maximum, $\ln r$ has to be higher by 0.16
to 0.21 than at the maximum, and 0.16 to 0.20 was measured. The radar profiles of the Quadrantids, Perseids, eta
Aquariids and Lyrids aren't wider than ours at the limiting magnitude of the cameras, so they don't support a dip near
the maximum.

**Zenith exponent.** Cameras which observed at the same time with different elevations of the radiant were compared, for
every shower and every limiting magnitude. A constant exponent describes the numbers best at 1.78 for the eta Aquariids,
1.72 for the Orionids, 1.66 for the Southern delta Aquariids, 1.61 for the Quadrantids, 1.58 for the Lyrids, 1.55 for
the Geminids, 1.54 for the Perseids, 1.51 for the Ursids and 1.46 for the Leonids. The formula differs from them by 0.06
on average, and by 0.17 for the Ursids.

**Smooth curve.** The seasons were simulated 20 times each, with their real observing times and errors and with the
usual activity as the true one. The curves differ from the true ones by 9% on average, as expected from their errors
(0.96 times). Their maxima come out 5% too low on average because of the smoothing, and scatter by 6%. The highest
point of the graph would be 22% too high, and 33 to 41% for the flat maximum of the Orionids. The narrow maxima come out
too low by 7 and 16% for the Perseid outbursts of 2021 and 2026 and by 2 to 10% for the Quadrantids. In seasons without
an outburst the curve has 1.2 maxima instead of one. With the long bins of the shower table the Quadrantids of 2020
would be too low by half. That's why FluxAuto doesn't use these bins.

The bins of the curve were tested in the same way. Compared to the bins of the graph, they change the maxima of the
major showers without an outburst by less than their errors. But during the Leonid outburst of 2026, which lasted for
two hours, the curve is off by 10% on average instead of 19%. An outburst like that of the September epsilon Perseids
of 2026, which was above half of its maximum for only an hour, is still flattened by about a third.

If the activity changes faster than the curve can follow, a point can be far from the curve although its value is well
known. The error of the curve follows from these differences, but they count only up to three times the known error of
the point.

**Changes from year to year.** Three tests show how far the maxima of different years can be compared:

- **Moon.** In 46 seasons without outbursts, the logarithm of the maximum changes by −1.11 ± 0.18 times the loss which
  the Moon should cause if this isn't corrected, and by −0.10 ± 0.18 times this loss after the correction. So the
  correction removes the whole effect. The scatter between the years falls from 14 to 7% for the Perseids and from 15 to
  10% for the Southern delta Aquariids.
- **Cameras.** An error in the sensitivity would also change the flux of the sporadic meteors, which should be the same
  every year. It was computed from November 2022 to October 2026 with the same detection law, from 3.2 million meteors
  which two or more stations recorded. It's the same within 4% in the first three years, but 15% lower in the last one
  (from November 2025). The meteoroids can't be the reason, because the decrease is 6% for the cameras in the United
  Kingdom and 30% for those in the United States and Canada. In this year the same cameras also recorded 6 ± 1% fewer
  meteors per clear hour than in the same seasons before, although 2 ± 1% more were expected. So the sensitivity of some
  cameras was overestimated, and the showers of 2026 can be too weak by about 10%. The reason isn't known yet.
- **Time of the day.** The points of all years were compared with the mean profile in blocks of three hours of universal
  time. Only 0 to 3% of a daily variation is left for the Geminids, Lyrids, Southern delta Aquariids, Perseids, Leonids
  and eta Aquariids, and 4 ± 1% for the Orionids. The Ursids (13 ± 5%) and Quadrantids (11 ± 5%) are too short for this
  test. So the graphs don't need a filter which removes daily variations.

**Meteors of other sources.** Meteors are assigned to a shower by their direction and angular speed at a single site.
According to the GMN trajectories of 7,000 station nights, at least 96% of the members are recognized (89% for the
Northern Taurids and 95% for the kappa Cygnids). Some other meteors just happen to be aligned with the radiant. They
aren't subtracted. Around the maximum they are 2 to 6% of the meteors assigned to a major shower, and 18% for the
Leonids.

There are about equally many of them for every shower. In 30 small showers, the assigned meteors which weren't members
according to the trajectories correspond to a ZHR of 0.5 (0.3 to 0.9 for two thirds of the showers). The fits of the
usual activity contain a constant background, which gives nearly the same on average without any trajectories: 0.4 (0.2
to 0.6). This has three consequences:

- The flux of a shower with a ZHR of 2 is about 25% too high, and that of a shower with a ZHR of 20 only 3%.
- The activity curves don't fall to zero before and after a shower, but to a ZHR of 0.5.
- Showers with a ZHR well below 1 can't be measured with single cameras.

These meteors are equally frequent at all elevations of the radiant. Their share is larger in the wings, up to a third
for the Quadrantids. Sporadic meteors have a higher index (2.6), so the measured index is somewhat too high there.

**Code.** A second program, which was written from the equations above and only shares the astrometry with RMS, computed
the time-area products of 224 random station nights of the nine showers again. It uses cells of 10 x 10 pixels instead
of 20 blocks. The ratio of the results is 1.000 ± 0.001 on average, and single nights differ by 1.3%.

Without the option, the usual calculation gave the same areas and numbers of meteors as before for 410 of 446 clear
periods (350 station nights). The others had wrong stored collecting areas, or some of their meteors belong to one of
the new showers. Meteors which were detected in two parts are now counted once, which removes 1.7% of them.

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
2. **Faint meteors.** The flux at +6.5 assumes that the index stays the same between +1.5 and +6.5. The cameras with
   limits between +1.5 and +2.7 don't settle it: they give a fall of 0.05 ± 0.02 per magnitude in $\ln r$. Radar
   measurements around +7 which exclude sporadic meteors (Kipreos et al. 2025) give mass indices for five showers which
   are lower than those here by 0.20 on average (0.10 to 0.36). If the index falls evenly between the two, the flux at
   +6.5 is too high by 23% for the Geminids and by up to 96% for the Southern delta Aquariids. The flux at the limit of
   the cameras isn't affected.
3. **Clouds.** Thin clouds in a part of the field reduce the number of meteors before the interval is rejected. On two
   nights in 2023 the cameras in Croatia recorded only 70% of the bright Perseids, most likely for this reason.
4. **Machine learning filter.** For nights processed with RMS versions since December 2026, RMS sets
   `min_patch_intensity_multiplier` to 0 if the neural network is on **and** its library is installed on the computer.
   Compute the fluxes on a computer with this library. Otherwise the limiting magnitudes of stations with an old
   configuration file are too bright. For older nights the setting follows from the version of RMS in the FTPdetectinfo
   file and from the configuration file of the night.
5. **Unusual cameras.** The formula makes cameras too sensitive if their stars are narrower than 1.8 px (by 0.3 to
   0.6 mag). Their factors correct this, but a new camera of this kind has no factor yet.
6. **Magnitudes of single cameras.** Some cameras measure the same meteors up to 1 mag fainter than others, relative to
   the stars. The factors correct the numbers of meteors, but not these magnitudes. Bright images explain a part of it.
   Settings of the cameras like the noise reduction may be another reason, because they treat a moving meteor
   differently from a star.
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
| The full loss of the surface brightness of the trail | 60% of it, and a loss for meteors which last for a few frames, as measured |
| Vignetting and extinction of the calibration | 86% of the vignetting and a larger loss near the horizon, as measured |
| The zenith exponent of 1.5 is raised to the power of $s - 1$ like the other factors, which leaves about 1.1 to 1.3 | 1.5 to 1.7, depending on the population index |
| Meteors counted if their begin and end are inside the limits, about 4% of them outside the area | Counted if their middle is inside |
| Population index from the shower table | Measured |
| Same sensitivity under a dark and a bright sky | Meteors lost in moonlight and twilight are corrected, and the Sun has to be 12° below the horizon |
| All cameras count alike | Factors for cameras which always record fewer or more meteors |
| ZHR for a power law, and cameras which see meteors like the eye | Measured distribution, and the difference calibrated with visual ZHRs |
| Independent counts assumed for the error bars | Measured scatter |
| Masses and mass indices from one relation for all showers | Measured for every shower |

The corrected geometry alone reduced the false daily variation of the flux from about 15% to 5%, and the fluxes of
cameras which observe at the same time agree better in all seven seasons in 2019–2021 and nine of ten showers in 2025.
