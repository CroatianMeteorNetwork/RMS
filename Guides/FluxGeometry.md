# Meteor flux, peak ZHR and the daily cycle

The per-block model changes how RMS estimates a camera's effective collecting area. It lowers the hourly
peak zenithal hourly rate (ZHR) in all seven seasons studied here. The largest repeatable reduction in
the fitted daily cycle occurs in the Orionids. The Geminids retain a substantial daily component.

## Running a comparison

Run the same FluxBatch input twice with separate output names and fresh metadata directories. Supply the
same height, mass index and interval selection to both runs. Add `--block-geometry` to the second command.
The default uses the earlier geometry. Keep original nights in a separate archive because RMS can create
auxiliary files in a station directory. Use scratch copies for reprocessing.

- The fixed-bin ECSV files for the new model live in a separate `block-v1` directory. The directory name
  distinguishes the index, height, height dispersion, fallback star width and grid. Use fresh inputs when
  calibration, masks, selection or software change.
- The optional `--flux-cache PATH` stores decoded ECSV columns in SQLite. A changed file is read again.
  Clearing the database leaves the source ECSV and the underlying measurements unchanged.
- The batch CSV contains the unfiltered rates and their count intervals. Frequency filtering affects only
  the plotted overlay. The companion `_reference.csv` gives a reference magnitude and corresponding flux
  for each combined bin. The field-centre meteor limit is retained separately.

## Hourly peaks

![Three unfiltered hourly activity profiles](media/flux_peaks.png)

The original calculation uses `841f6fad`. The revised default includes the prerelease merge, star-width
normalization, height and bin fixes. Per-block geometry changes only the exposure calculation relative to
that default. The two revised models use identical counts. We intersected the original and revised data
by station night and solar longitude. A few associations differ between versions.

For each UTC hour we divided the sum of detections by the sum of exposures. We used the midpoints of
the approximately five-minute solar longitude cells and required at least 11 cells, with at least five
cameras in each included cell. There is no count threshold or frequency filter. Each row gives the hour
of the largest **per-block** ZHR and compares every calculation during that hour. The Perseid annual
peak in 2021 is also shown separately within 0.60° of 140.05°.

| Shower | UTC hour starting | Camera detections | Original ZHR | Revised default | Range only¹ | Per-block ZHR (95% interval) | Flux at +6.5² |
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

### Previously reported GMN peaks

We also used the highest archived GMN ZHR bin within each analysis window, retaining its original solar
longitude boundaries. The archived bins differ in duration from the hourly bins above. Reprocessing uses
all currently available observations in each window, so station coverage and counts can change.

| Shower | Solar longitude (°) | Archived ZHR | Revised default | Per-block ZHR | Archived / revised counts |
|---|---:|---:|---:|---:|---:|
| Perseids 2020 | 140.530–140.670 | 131.9 | 171.1 | 82.9 | 1,330 / 1,330 |
| Perseids 2021 | 141.451–141.533 | 221.6 | 287.9 | 165.8 | 2,849 / 2,850 |
| Geminids 2020 | 261.772–262.066 | 146.9 | 185.5 | 103.3 | 2,333 / 2,333 |
| Geminids 2021 | 261.789–262.035 | 106.1 | 133.2 | 86.1 | 6,551 / 6,552 |
| Orionids 2020 | 208.598–209.094 | 58.0 | 79.3 | 33.2 | 2,078 / 2,079 |
| Orionids 2021 | 209.399–209.892 | 41.8 | 56.9 | 22.0 | 1,371 / 1,417 |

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

The field-centre meteor limiting magnitude already includes inverse-square dimming at range $R_c$ and
loss of peak signal from trailing. Previously RMS applied another absolute range factor
$(100\,\mathrm{km}/R)^2$ and a speed multiplier $\omega/\omega_c$ to the area of a field block.
This gave too little exposure to cameras looking far downrange and favoured faster trails within the field.

Let $P$ be the plate scale in pixels per degree, $f$ the frame rate, $B$ the stellar FWHM in pixels
and $\omega$ the apparent angular speed in degrees per second. The adopted transmission from trailing is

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
intervals available to both versions. The fourth includes recovered nights. The visual and camera
windows have similar centres but different selection, zenith corrections and integration times.

| Shower and solar longitude | Adopted r | Original | Revised default | Per-block | Per-block, all cameras | Visual ZHR |
|---|---:|---:|---:|---:|---:|---:|
| Perseids 2021, 141.489° | 2.62 | 219.0 | 315.5 | 180.4 | 185.9 | 194.8 ± 15.5 |
| Geminids 2020, 262.140° | 2.07 | 122.0 | 159.0 | 93.6 | 93.6 | 89.6 ± 3.9 |
| Geminids 2020, 262.177° | 2.25 | 123.8 | 165.4 | 86.1 | 86.1 | 75.7 ± 3.4 |
| Geminids 2020, 262.222° | 2.01 | 140.9 | 182.1 | 97.5 | 97.5 | 80.3 ± 3.8 |
| Geminids 2020, 262.410° | 1.96 | 88.5 | 113.0 | 72.8 | 72.8 | 118.9 ± 15.2 |

The [Perseid visual outburst study, Tables 2 and 3](https://www.emeteornews.net/2021/09/12/the-big-surprise-a-late-perseid-outburst/)
used 15–20 minute counts. The corresponding RMS comparison spans three cells around 08:33 UTC
(301 matched camera detections, 426 with recovered cameras). The larger hourly sample in the first
table uses the study index of approximately 2.00 instead of 2.62.

The [Geminid visual analysis, Tables 2 and 4](https://www.emeteornews.net/2021/05/17/the-geminids-in-2020/)
identifies a local maximum over Europe near 262.14°. Agreement there does not persist throughout
the night. The next two RMS values exceed the visual estimates by 14% and 21%. At 262.410° the RMS
value is 39% lower. That later visual estimate rests on 61 Geminids in two observing periods.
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
3. Validate the trailing response with measured detection efficiency as a function of angular speed
   and brightness. The experimental recovery integral requires an external calibration. No SNR threshold,
   peak-to-faintest-frame offset or new mass calibration has been fitted here.
4. Check the effects of long gaps in fallback photometry and repeat the automatic seasonal reduction
   with fresh metadata before changing the default or replacing any published products.
