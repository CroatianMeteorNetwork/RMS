# Meteor flux, peak ZHR and the daily cycle

The per-block geometry changes how RMS estimates a camera's effective collecting area. It lowers the peak
zenithal hourly rate (ZHR) in all seven seasons studied here, makes simultaneous cameras agree better and
reduces the false daily cycle of the rates.

There are two versions. The first one (`block-v1`) corrected the range and the angular speed. The current one
(`block-v2`) also corrects the strength of the trailing loss, the zenith exponent and the selection of the
meteors, see [What the geometry computes](#what-the-geometry-computes). The tables below say which version
they belong to. The absolute scale is still open, see [The absolute scale](#the-absolute-scale).

## Running a comparison

Run the same FluxBatch input twice with separate output names and fresh metadata directories. Supply the
same height, mass index and interval selection to both runs. Add `--block-geometry` to the second command.
The default uses the earlier geometry. Keep original nights in a separate archive because RMS can create
auxiliary files in a station directory. Use scratch copies for reprocessing.

- The fixed-bin ECSV files for the new model live in a separate `block-v2` directory. The directory name
  distinguishes the index, height, height dispersion, fallback star width and grid. Use fresh inputs when
  calibration, masks, selection or software change.
- The optional `--flux-cache PATH` stores decoded ECSV columns in SQLite. A changed file is read again.
  Clearing the database leaves the source ECSV and the underlying measurements unchanged.
- The batch CSV contains the unfiltered rates and their count intervals. Frequency filtering affects only
  the plotted overlay. The companion `_reference.csv` gives a reference magnitude and corresponding flux
  for each combined bin. The field-centre meteor limit is retained separately.

### Automatic reprocessing

Use separate output and metadata directories when running the trial alongside the usual calculation.
For example, from the RMS directory with the environment active and a writable scratch directory,
run the following command on copies of the station nights.

```bash
python -m Utils.FluxAuto /scratch/nights --time 20251214_000000.000000 --shower GEM \
    --block-geometry --metadir /scratch/geometry/meta --outdir /scratch/geometry/plots \
    --csvdir /scratch/geometry/csv --flux-cache /scratch/geometry/flux.sqlite --cpucores 2
```

The time is UTC. Omit `--shower GEM` for automatic shower selection. Both the reference year and
all-year results use the chosen geometry. Add `--skipallyear` to compute only the reference year.
Keep the same station exclusions in both metadata directories. Use a separate index directory and
plot URL if generating a trial website. The annual activity model and its dial are loaded separately.

With no explicit output path, per-block FluxAuto products go under `block-v2` in the data directory.
Explicit output, CSV and index paths are used as given. Sharing them can overwrite earlier products.
Check for `# Geometry = block-v2` in each main CSV. The activity fitter ignores `_reference.csv` files.
If there is no eligible combined bin, FluxAuto leaves existing shower tables and plots untouched.
Check product timestamps before treating an earlier file as a new measurement.

## What the geometry computes

The field of view is divided into blocks. For a block with the area $A$ at the range $R$, where the meteors
have the angular speed $\omega$, the contribution to the effective area is

$$
A \, w \, \sin^{\gamma}\varepsilon
\left[S \left(\frac{R_c}{R}\right)^2 \left(\frac{D(\omega)}{D(\omega_c)}\right)^{\tau}\right]^{s-1},
\qquad D(\omega) = \min\left(1,\frac{fB}{P\omega}\right),
$$

where $w$ is the weight of the height layer, $\varepsilon$ the elevation of the radiant, $S$ the sensitivity
relative to the field centre, $P$ the plate scale in pixels per degree, $f$ the frame rate, $B$ the stellar
FWHM in pixels and $s$ the mass index. The index $c$ marks the field centre, whose limiting magnitude
includes the same range and trailing losses. Three parts differ from `block-v1`:

- **Trailing loss.** $D$ is the drop of the surface brightness when the image of the meteor is spread along
  its trail. The detector loses less than that, because it looks for lines and a longer trail is easier to
  find. The share $\tau = 0.4$ is `trail_loss_share` in `FluxConfig`. In `block-v1` it was 1.
- **Zenith exponent.** $\gamma = 1.5$ now acts on the number of meteors, as the exponent is defined. It used to
  be raised to the power of $s-1$ together with the other factors, so an exponent of only 1.05 to 1.36 was
  applied.
- **Counted meteors.** A meteor is counted if its middle is inside the limits of the area: at least 20° above
  the horizon, at least 15° from the radiant and faster than 4° per second. The earlier selection used the
  begin and the end point, and counted about 4% of the meteors outside of the area.

### How the values were measured

The share of the trailing loss was measured in three independent ways:

| Measurement | Share of the trailing loss |
|---|---:|
| Counts of simultaneous cameras, 6 showers in 2019–2022 | 0.25 ± 0.04 |
| Positions of the meteors in the field of view, 3 showers in 2019–2021 | 0.40 ± 0.02 |
| Meteors triangulated by other cameras, 3 showers in 2025, trails longer than 1 mag | 0.25–0.52 |

The uncertainties are statistical, and the differences between the seasons are larger. All three exclude the
full loss. Very short trails are a special case: they are harder to find than somewhat longer ones.

The zenith exponent on the rate follows from the counts of simultaneous cameras with different radiant
elevations: 1.45 ± 0.05 for the Geminids, 1.81 ± 0.14 for the Quadrantids, 1.72 ± 0.09 for the Southern delta
Aquariids, 1.82 ± 0.12 for the Orionids, 1.85 ± 0.14 for the April Lyrids and 1.98 ± 0.09 for the Perseids. On
average they are 0.15 ± 0.03 above 1.5 and 0.50 ± 0.03 above the exponent which was applied before.

The counts of cameras which observe at the same time don't depend on the activity of the shower, so they test
the geometry alone. The table gives the change of the Poisson deviance against `block-v1` on the same
detections (negative is better), and the mean amplitude of the 24-hour wave fitted to the rates.

| Geometry | 7 seasons in 2019–2021 | 10 showers in 2025 | 24-hour wave |
|---|---:|---:|---:|
| Revised default | +26,662 | +2,050 | 15.6% |
| `block-v1` | 0 | 0 | 10.2% |
| `block-v2` | −5,876 | −306 | 5.9% |

The counts of 2025 were not used to choose the parameters. There `block-v2` is better for nine of the ten
showers, and about the same for the Perseids (+7).

### The absolute scale

The new exposure is larger, so the rates with `block-v2` are lower than the visual ones, by a factor of
2.2 ± 0.7 in the six windows in which visual observers were watching at the same time. A shift of the limiting
magnitude by 0.93 ± 0.33 mag would bring them into agreement (the uncertainty is the scatter between the
windows). **No shift is applied yet**, so the rates of `block-v2` shouldn't be published as they are.

The detection limit can also be measured directly, with meteors whose brightness is known from other cameras.
It is 2.5 mag brighter than the one computed here, and 2.95 mag for the detector with the cut on the brightness
(`min_patch_intensity_multiplier`), which all cameras used until November 2022 and some still do. Rates
computed with these limits are 3 to 6 times the visual ones. The reason for this difference isn't known.
Cameras without the cut recorded about 20% more meteors than the others at the same time in 2025
(0.26 ± 0.03 mag), which matters when years are compared.

## Archived GMN peak windows

The archive column below comes directly from the annual GMN flux CSV files. We selected the maximum
reported ZHR and kept its solar longitude boundaries for the revised calculations. For the 2021
Perseids we also selected a separate annual maximum within 0.60° of 140.05°. No annual 2019 Perseid
CSV was available for this comparison.

| Shower | Solar longitude (°) | Archived ZHR | Revised default | `block-v1` | `block-v2` | Archived / revised / `block-v2` counts |
|---|---:|---:|---:|---:|---:|---:|
| Perseids 2020 | 140.530–140.670 | 131.9 | 171.1 | 82.9 | 48.9 | 1,330 / 1,330 / 1,305 |
| Perseids 2021, annual | 140.328–140.448 | 123.8 | 160.6 | 80.0 | 46.6 | 1,259 / 1,258 / 1,234 |
| Perseids 2021, outburst | 141.451–141.533 | 221.6 | 287.9 | 165.8 | 88.9 | 2,849 / 2,850 / 2,768 |
| Geminids 2020 | 261.772–262.066 | 146.9 | 185.5 | 103.3 | 73.6 | 2,333 / 2,333 / 2,200 |
| Geminids 2021 | 261.789–262.035 | 106.1 | 133.2 | 86.1 | 55.7 | 6,551 / 6,552 / 6,307 |
| Orionids 2020 | 208.598–209.094 | 58.0 | 79.3 | 33.2 | 15.3 | 2,078 / 2,079 / 2,015 |
| Orionids 2021 | 210.388–210.881 | 45.4 | 61.4 | 21.8 | 9.4 | 1,734 / 1,776 / 1,730 |

The revised calculations include all recovered observations. Only the differences between the revised
columns isolate the changes of the geometry. Restricting the 2021 Perseid outburst to camera intervals
shared with the legacy replay gives 209.4 for the legacy code and 163.5 for `block-v1`
(2,077 and 2,078 detections). Including recovered observations gives 165.8 for `block-v1`.

## Ten largest 2025 peaks in the GMN archive

We ranked 27 annual shower files by maximum reported ZHR. Each row holds the archived solar longitude
boundaries and catalogue $r$ fixed. The revised values measure activity in that window. A full season
could peak elsewhere. The raw archive column converts the unfiltered +6.5 flux to ZHR. Eight archive
curves included a diurnal filter. Rounding the stored flux can affect the last decimal.

| Shower | Archive | Raw archive | Revised default | `block-v1` | `block-v2` | Detections, archive / revised | Catalogue r | Fitted r (95% range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Geminids | 149.30 | 155.91 | 197.73 | 110.23 | 70.3 | 6290 / 6316 | 1.90 | 1.75 (1.58–1.90) |
| Perseids | 118.14 | 128.22 | 166.54 | 79.69 | 50.8 | 4087 / 4087 | 2.00 | 2.01 (1.85–2.19) |
| eta Aquariids | 109.33 | 118.39 | 157.66 | 59.95 | 34.8 | 447 / 447 | 2.10 | 2.59 (1.96–3.07) |
| Quadrantids | 70.78 | 70.78 | 92.05 | 50.47 | 31.2 | 550 / 550 | 2.10 | 1.72 (1.22–2.02) |
| Ursids | 33.72 | 33.73 | 40.41 | 25.44 | 23.3 | 863 / 867 | 1.70 | 2.12 (1.87–2.46) |
| Orionids | 31.54 | 30.68 | 41.32 | 16.91 | 8.0 | 479 / 479 | 2.20 | 2.42 (2.04–2.74) |
| Leonids | 29.58 | 34.57 | 51.74 | 14.81 | 4.2 | 1427 / 1427 | 2.90 | 1.58 (1.41–1.74) |
| Southern delta Aquariids | 26.96 | 28.25 | 37.87 | 18.12 | 9.1 | 779 / 788 | 2.30 | 2.73 (2.45–2.98) |
| April Lyrids | 12.47 | 19.01 | 25.38 | 12.41 | 6.7 | 966 / 977 | 2.10 | 1.76 (1.48–2.07) |
| sigma Hydrids | 12.07 | 11.63 | 17.22 | 5.11 | 1.4 | 354 / 357 | 3.00 | 1.88 (1.57–2.41) |

![GMN peak ZHR and exploratory population indices](media/flux_2025.png)

On Leonid 2 we found time-interval records for 13,435 of 13,469 candidate nights. Of 2,453 with clear
time overlapping the windows, one Lyrid night lacked a configuration file. The remaining 2,452 yielded
21,273 contributing camera intervals and 16,295 detections. We recomputed both exposures for the same
accepted intervals, using the catalogue height and the archived grid phase. For each bin we divided
total detections by total exposure before converting to ZHR. `block-v1` reduced rates by
37–71% relative to the revised default. This difference concerns the exposure model alone. `block-v2` counts
2–6% fewer detections, as it leaves out the ones outside of the area.

### Estimating the population index

Following Molau, Barentsen and Crivello (2014), we used the relative numbers of detections from
cameras with different sensitivity. We recomputed exposure for each trial $r$ from 1.05 to 4.50
in steps of 0.05 and interpolated around the likelihood maximum. For each camera $i$ and simultaneous
five-minute cell $t$, the conditional probability and log likelihood are

$$
p_{it}(r) = \frac{E_{it}(r)}{\sum_j E_{jt}(r)}, \qquad
\ell(r) = \sum_{it} n_{it} \log p_{it}(r).
$$

Conditioning on the total count in each cell lets the incident flux change freely with time.
Cameras with exposure and zero detections contribute to the denominator. The ranges are the
2.5th and 97.5th percentiles of 300 resamples of 1° geographic groups. They exclude systematic
errors in the response model, shower membership and peak selection. A meteor can reach several
cameras, including cameras in neighbouring groups.

For the Leonids, the fitted $r$ was 1.58 against a catalogue value of 2.90. Requiring radiant elevation
above 30° gave 1.56. In five folds split by geographic group, the fitted model gained 55.9 log likelihood
units over the catalogue for held-out Leonid counts. The Perseid fit lost 6.2 units. The Orionid estimate
changed from 2.42 to 2.04 when the elevation exponent was held independent of $r$. These estimates can
absorb camera response errors. We kept them out of the ZHR calculations.

An independent check would fit the distribution of instrumental magnitudes within camera response
groups using [Moorhead et al. (2026)](https://arxiv.org/abs/2602.16614). Comparing flux at the
[reference magnitude](https://arxiv.org/abs/2405.07874) reduces sensitivity to the assumed index.
The optical relation $s=1+2.5\log_{10}r$ gives a model-dependent mass index. Absolute masses still
require a luminosity calibration.

### Population index over the activity period

![Population index estimates in ten showers](media/flux_population_profiles.png)

These profiles use the available 2019–22 observations for seven showers and a separate 2025 sample
for the Leonids, Ursids and sigma Hydrids. We drew 245 station codes at random from the archive.
Of these, 175 had nights in the three search windows. Coverage varies with solar longitude.
The earlier peak table used a larger 2025 network and different time windows.

The fit pools years within each plotted bin and conditions on simultaneous counts separately by year
and time. We retained cells with at least three 1° geographic groups. Each plotted point requires
100 detections, eight groups and a 95% resampling interval inside the search limits. These cuts leave
294,101 camera detections in 171 bins. The dotted lines mark the catalogue peaks. The fitted indices
are diagnostics only. FluxAuto continues to use the catalogue index unless explicitly overridden.

For the Geminids, a 0.75° window centred on 262° gave $r=2.07$ (1.90–2.29). Equal windows centred
on 261° and 263° each gave 2.33. The late minus central difference was +0.26 (+0.02 to +0.48).
Restricting both windows to common locations gave +0.25 (−0.02 to +0.47). This is suggestive
evidence for a dip. Shorter fluctuations may reflect changes in the mix of cameras.

For the 2021 Perseids, the two archived maximum windows gave 2.06 at the annual peak and 1.57 in the
outburst. The difference was −0.49 (−0.87 to −0.19) using all locations and −0.39 (−1.44 to +0.13)
at common locations. These paired ranges use 500 geographic resamples and exclude selection effects.

The 2025 Leonid sample gave 1.45 (1.15–1.88) within 1.5° of 235.27°. The estimate fell to 1.27
with a fixed elevation exponent. The visual ZHR conversion is undefined for $r \leq 1.3$.
Independent magnitude fits did not reproduce the camera-count estimates. Camera completeness,
saturation and calibration still need validation before using these indices for absolute rates.

## Hourly peaks from reprocessing

![Three unfiltered hourly activity profiles](media/flux_peaks.png)

This section was computed with `block-v1`.
“Original” in the figure and table means a replay of `841f6fad` in one-hour bins. The revised default
includes the prerelease merge, star-width normalization, height and bin fixes. Per-block geometry
changes only the exposure calculation relative to
that default. The two revised models use identical counts. We intersected the original and revised data
by station night and solar longitude. A few associations differ between versions.

For each UTC hour we divided the sum of detections by the sum of exposures. We used the midpoints of
the approximately five-minute solar longitude cells and required at least 11 cells, with at least five
cameras in each included cell. There is no count threshold or frequency filter. Each row gives the hour
of the largest **per-block** ZHR and compares every calculation during that hour. The Perseid annual
peak in 2021 is also shown separately within 0.60° of 140.05°.

| Shower | UTC hour starting | Camera detections | Original ZHR | Revised default | Range only¹ | `block-v1` ZHR (95% interval) | Flux at +6.5² |
|---|---|---:|---:|---:|---:|---:|---:|
| Perseids | 2019 Aug 13 00 | 259 | 293.4 | 382.2 | 156.6 | 145.8 (128.6–164.7) | 28.79 |
| Perseids | 2020 Aug 13 04 | 388 | 142.0 | 184.3 | 115.8 | 88.6 (80.0–97.9) | 17.50 |
| Perseids, annual | 2021 Aug 12 19 | 166 | 161.8 | 210.0 | 97.9 | 94.1 (80.4–109.6) | 18.59 |
| Perseids, outburst | 2021 Aug 14 08 | 1,145 | 225.4 | 292.5 | 180.6 | 177.1 (167.0–187.7) | 34.97 |
| Geminids | 2020 Dec 14 00 | 1,518 | 152.2 | 193.4 | 121.2 | 110.1 (104.6–115.7) | 17.20 |
| Geminids | 2021 Dec 14 02 | 2,341 | 123.6 | 156.5 | 105.5 | 98.7 (94.8–102.8) | 15.43 |
| Orionids | 2020 Oct 22 01 | 299 | 76.9 | 104.8 | 47.1 | 40.3 (35.9–45.2) | 12.53 |
| Orionids | 2021 Oct 23 19 | 49 | 57.3 | 77.5 | 43.3 | 32.8 (24.2–43.3) | 10.18 |

¹ Diagnostic calculation with range normalization changed and the previous angular-speed factor retained.
² Detections per 1,000 km² h. Counts are revised camera detections. One meteor can trigger several cameras.

The highest original and revised-default hours differed from the per-block hour in three seasons.
For the 2020 Perseids they peaked on Aug 12 at 20 UTC (142.7 and 185.2). For the 2020 Geminids they
peaked on Dec 13 at 18 UTC (159.6 and 202.7). For the 2021 Orionids they peaked on Oct 22 at 20 UTC
(63.0 and 85.3). A shift of the largest sampled bin does not establish a physical change in peak time.

The intervals invert the two Poisson tails conditional on the measured exposure and selected hour.
They omit peak selection, correlated detections, calibration, population index and coverage uncertainty.
The 2019 Perseid maximum has only 5.53 camera hours of coverage. The 2021 Orionid maximum has 49
detections. Both are especially sensitive to the sampling rule.

## What produces the daily variation?

For fixed population index $r$, flux is $N/E$, where $N$ is the detection count and $E$ is the
time-area product referenced to magnitude +6.5. RMS multiplies that flux by a constant for a given $r$.

$$
s = 1 + 2.5\log_{10} r, \qquad
\mathrm{ZHR} = \frac{37.2 F_{+6.5}}{(13.1r-16.5)(r-1.3)^{0.748}}.
$$

Thus changing the ZHR conversion by a fixed factor cannot remove a periodic feature at constant $r$.
The optical flux remains available if $r \leq 1.3$, where this ZHR expression is undefined.

### Range and angular speed

This section describes the first version. The current one is in
[What the geometry computes](#what-the-geometry-computes).

The field-centre meteor limiting magnitude already includes inverse-square dimming at range $R_c$ and
loss of peak signal from trailing. Previously RMS applied another absolute range factor
$(100\,\mathrm{km}/R)^2$ and a speed multiplier $\omega/\omega_c$ to the area of a field block.
This gave too little exposure to cameras looking far downrange and favoured faster trails within the field.

Let $P$ be the plate scale in pixels per degree, $f$ the frame rate, $B$ the stellar FWHM in pixels
and $\omega$ the apparent angular speed in degrees per second. The transmission from trailing in `block-v1` is

$$
D(\omega) = \min\left(1,\frac{fB}{P\omega}\right).
$$

With the centre magnitude retained, the new **relative** exposure multiplier for these two effects is

$$
\left[\left(\frac{R_c}{R}\right)^2 \frac{D(\omega)}{D(\omega_c)}\right]^{s-1}.
$$

Combining this with the centre magnitude leaves one inverse-square loss at the block range and one
local trailing loss. A trail shorter than the image width cannot improve sensitivity above that of a
stationary star. Height weights, field sensitivity and the existing radiant elevation term are applied
separately. The model still assumes a simple relation between trail length and detectability.

For example, at $s=1.75$ and $R_c=150$ km, correcting the range alone multiplies the previous exposure
by $1.5^{1.5}=1.84$. At fixed count the inferred flux falls by 45.6%. This ratio depends primarily on
where a camera points. Different camera longitudes and pointing directions contribute at different UTC
hours. An error that is nearly constant for a single camera can therefore produce a daily network signal.

### Separating the two effects

![Daily amplitude and paired uncertainty intervals for seven seasons](media/flux_diurnal.png)

We recomputed the exposure with one change at a time on identical revised detections. For a second
control we replaced each camera's time-dependent ratio of corrected to default exposure with its
own ratio of summed exposures over the fitted intervals. We retained that camera's observed time
coverage and default exposure in each cell. The table gives fitted 24-hour amplitudes in percent.

| Shower | Revised default | Range only | Range with constant ratio per camera | Trailing only | Both |
|---|---:|---:|---:|---:|---:|
| Perseids 2019 | 22.14 | 12.29 | 12.29 | 22.92 | 1.94 |
| Perseids 2020 | 8.30 | 16.50 | 16.49 | 6.29 | 8.69 |
| Perseids 2021 | 10.71 | 7.13 | 7.14 | 12.68 | 2.30 |
| Geminids 2020 | 13.14 | 15.18 | 15.19 | 8.53 | 12.91 |
| Geminids 2021 | 10.77 | 14.64 | 14.63 | 6.35 | 12.33 |
| Orionids 2020 | 19.84 | 10.68 | 10.73 | 18.06 | 2.69 |
| Orionids 2021 | 23.85 | 13.31 | 13.30 | 21.04 | 10.33 |

The constant-ratio control reproduces the range-only amplitude to within 0.05 percentage points at
the displayed precision. This isolates the changing exposure shares of cameras as the mechanism by
which the range error entered the daily cycle. The trailing correction also changes as the radiant
moves through a camera's field. In the 2020 Orionids, holding the **combined** ratio constant per
camera gives 9.16%, compared with 2.69% when both terms vary locally. The phases move as well, so
the effects on amplitude cannot be added.

The Geminid result limits the interpretation. In both seasons range normalization increases the fitted
amplitude and local trailing partially offsets that increase. The origin of the remaining modulation
is unresolved. In particular, adjusting a common zero point would rescale both maxima and minima.

### How large is each correction?

In the 2021 Perseid outburst hour, the revised default would give ZHR 225.6 if the old broad stellar
widths were restored. Correcting those widths gives 292.5 (+29.7%). Correcting range then gives
180.6 (−38.3%) and local trailing gives 177.1 (−1.9%). The original replay gave 225.4.
These successive percentages apply equally to flux at fixed $r$. For the 2020 Orionid peak, local
trailing alone in the last step changes 47.1 to 40.3 (−14.3%). There is no single network scale factor.

A separate check on 17 oBla2026 intervals illustrates the height and coverage terms. Normalizing
legacy widths increased pooled flux by 39.0%. Using the adopted 80.7 km height consistently increased
it a further 4.1%, and restoring the stations with tagged widths increased it another 5.3%. Coverage
changes affect both detections and exposure. The highest archived bin had flux 0.120 with ten
detections. The revised default gave 0.160 with eleven. The 95% intervals overlapped substantially.

## Measurement and uncertainty

We selected August 5–19, October 18–24 and December 11–16 station nights, including the following
morning. We used $s=1.75$ and 102.4 km for Perseids, $s=1.70$ and 90.3 km for Geminids, and $s=1.86$
and 105.1 km for Orionids. We fixed these choices across seasons. There were 5,538 contributing station
nights, 308,494 camera intervals and 239,623 detections before restricting the comparison to common coverage.

- For the daily cycle we fitted Poisson counts with log exposure as an offset, a cubic spline with
  48-hour knots and a sine and cosine at 24 UTC hours. The reported amplitude is the fitted daily
  multiplier's maximum minus minimum divided by their sum. We retained measured zeros and required
  three cameras per cell. We excluded ±0.60° about 140.05° for the Perseids, ±0.27° about 141.49°
  for the 2021 outburst, and ±0.65° about 262.15° for the Geminids.
- We sampled geographic groups with replacement 500 times, rounding latitude and longitude to 0.1°
  and retaining all nights of each group. The same draws were used for both models. Only the 2021
  Orionids had a 95% interval for the change relative to the original excluding zero (−21.3 to −3.7
  percentage points). These are exploratory intervals without a multiple-comparison adjustment.
- Within simultaneous observations, the expected count for each camera is the total count times
  that camera's fraction of total exposure. The conditional deviance decreased in all seven seasons.
  This comparison is insensitive to a common multiplicative calibration. A better allocation of
  counts among cameras does not establish the absolute flux scale.

## Independent visual observations

For each point we adopted the nearest published visual population index, recomputed the exposure
at that index, and then applied the ZHR conversion. The first three RMS columns use only camera
intervals available to both versions. The last two include recovered nights. The visual and camera
windows have similar centres but different selection, zenith corrections and integration times.

| Shower and solar longitude | Adopted r | Original | Revised default | `block-v1` | `block-v1`, all cameras | `block-v2`, all cameras | Visual ZHR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Perseids 2021, 141.489° | 2.62 | 219.0 | 315.5 | 180.4 | 185.9 | 67.5 | 194.8 ± 15.5 |
| Geminids 2020, 262.140° | 2.07 | 122.0 | 159.0 | 93.6 | 93.6 | 52.4 | 89.6 ± 3.9 |
| Geminids 2020, 262.177° | 2.25 | 123.8 | 165.4 | 86.1 | 86.1 | 44.3 | 75.7 ± 3.4 |
| Geminids 2020, 262.222° | 2.01 | 140.9 | 182.1 | 97.5 | 97.5 | 55.7 | 80.3 ± 3.8 |
| Geminids 2020, 262.410° | 1.96 | 88.5 | 113.0 | 72.8 | 72.8 | 48.0 | 118.9 ± 15.2 |

The [Perseid visual outburst study, Tables 2 and 3](https://www.emeteornews.net/2021/09/12/the-big-surprise-a-late-perseid-outburst/)
used 15–20 minute counts. The corresponding RMS comparison spans three cells around 08:33 UTC
(301 matched camera detections, 426 with recovered cameras). The larger hourly sample in the first
table uses the study index of approximately 2.00 instead of 2.62.

The [Geminid visual analysis, Tables 2 and 4](https://www.emeteornews.net/2021/05/17/the-geminids-in-2020/)
identifies a local maximum over Europe near 262.14°. The ratio of the `block-v1` to the visual rate isn't
constant throughout the night: the next two RMS values exceed the visual estimates by 14% and 21%. At 262.410°
the RMS value is 39% lower. That later visual estimate rests on 61 Geminids in two observing periods.
The camera windows span approximately an hour each and the first two overlap slightly.
The [2021 Orionid visual series, Fig. 1](https://www.meteoros.de/fileadmin/user_upload/mitteilungsblatt/meteoros_public/Meteoros_2021_1112.pdf#page=8)
has a gap during the expected maximum, precluding a direct visual peak comparison there.

## What remains open

1. Repeat the camera composition test on an independent Geminid season. Stratify by longitude, camera
   family, field-centre distance from the radiant and radiant elevation. Compare simultaneous cameras
   before changing either the elevation law or the centre-of-field veto.
2. Measure the population index near maximum and on the wings independently. In a ±0.20° window
   around 262.15° for the 2021 Geminids, varying $s$ from 1.6 to 2.0 with fixed detections moved flux
   at +6.5 from 9.79 to 31.39 and ZHR from 107.9 to 61.6. Report the reference magnitude alongside
   these extrapolations. Its local definition is $6.5 + d\ln E/d\ln r$ with the cuts held fixed,
   following the [reference-magnitude approach](https://arxiv.org/abs/2405.07874).
3. Decide on the absolute scale and apply it, see [The absolute scale](#the-absolute-scale). The change of the
   detector in November 2022 has to be part of it. No new mass calibration has been fitted here.
4. Check the effects of long gaps in fallback photometry and repeat the automatic seasonal reduction
   with fresh metadata before changing the default or replacing any published products.
