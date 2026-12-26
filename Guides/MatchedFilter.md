# Matched-filter detection of faint moving objects

`RMS.MatchedFilterDetection` finds moving objects which are too faint to be seen in single frames of
frame-based video (e.g. UWO `.vid` files, other video files, directories of FITS frames). The normal detection
needs an object to stand out in a single frame, at least about 5 times the noise. The matched filter instead adds
the frames along every possible motion of an object, so a faint object adds up while the noise averages out, and
finds objects down to about 1.5 times the noise per frame (about 2 magnitudes fainter). It runs as a separate pass
after the normal detection, as a replacement of it, or on its own from the command line.

Only the measurements made on clear sky are kept: the stars of every chunk of frames are compared with their
clear-sky brightness, and the regions and times where clouds dim or hide them are left out, as the positions and
magnitudes measured there can't be trusted.

This guide assumes you know the monitor (see [MonitorProcessing.md](MonitorProcessing.md)).

- [Overview](#overview)
- [The idea: adding the frames along a motion](#the-idea-adding-the-frames-along-a-motion)
- [The steps in detail](#the-steps-in-detail)
- [Clear sky](#clear-sky)
- [What is processed](#what-is-processed)
- [Output](#output)
- [Running it](#running-it)
- [Tests](#tests)
- [Settings](#settings)
- [Limits](#limits)


## Overview

![Flowchart of the matched-filter detection](media/mf_flowchart.png)

An input (a video file or a directory of FITS frames) is processed in two passes over its frames:

1. **Search.** The frames are normalized to unit noise, the static sources (stars) and the clouded regions are
   masked, and short runs of frames are added along a grid of motions. Every pixel keeps its largest sum over the
   motions; the peaks above the threshold are the *hits*.
2. **Linking.** The hits of consecutive runs are linked into candidate tracks.
3. **Measurement.** Every candidate track is measured on the full-resolution frames: a moving PSF is fitted to as
   few frames as needed for a position error of about 0.5 px. The track is then verified (its signal must belong to a
   moving point source), the measurements on clouded sky are removed, and the photometry of every frame is
   measured.

In parallel, the stars are extracted from chunks of 128 frames (as for the normal detection) and matched to the
star catalog; they give the sky quality of every chunk and region (see [Clear sky](#clear-sky)) and the
recalibration of the detections.


## The idea: adding the frames along a motion

### Normalized frames

Every frame is turned into a frame of unit noise:

$$z_k(x, y) = \frac{f_k(x, y) - b(x, y)}{\sigma(x, y)}$$

where $f_k$ is the frame $k$, $b$ the background (the median of the frames around it) and $\sigma$ the noise of
every pixel (from the median absolute deviation). A pixel of pure noise is then a draw from a distribution of zero
mean and unit spread, in every part of the image, whatever its brightness. An object whose PSF peaks at $A$ times
the noise is a bump of height $A$.

### Adding the frames along a motion

An object moving with the motion $\mathbf{v} = (v_x, v_y)$ px per frame, which is at the position $\mathbf{p}$ at the
middle time of a run of $N$ frames, is at $\mathbf{p} + \mathbf{v}\,\Delta t_k$ in the frame $k$, with
$\Delta t_k = k - (N - 1)/2$ the time of the frame relative to the middle of the run. Shifting every frame back by
$\mathbf{v}\,\Delta t_k$ (rounded to whole pixels) and averaging:

$$S_\mathbf{v}(\mathbf{p}) = \frac{1}{N} \sum_{k=0}^{N-1} z_k(\mathbf{p} + \mathbf{v}\,\Delta t_k)$$

The object adds up at $\mathbf{p}$ ($S = A$), while the noise of the $N$ frames is independent and averages out
(its spread is $1/\sqrt{N}$), so the signal-to-noise ratio of the stack is

$$\mathrm{SNR} = A \sqrt{N}$$

An object at 1.5 sigma per frame is at 6 sigma in a run of 16 frames. Along any other motion, the object is smeared
over the run and doesn't add up:

![Shift-and-add in space-time](media/mf_space_time.png)

The left panel is one row of the image in 16 frames (time upwards): the object at 1.5 sigma per frame can't be seen.
The middle panel shows trial motions through one point; along the motion of the object (red) its pixels add up.
The right panel is the sum along every trial motion: it peaks at the motion of the object.

The same in two dimensions, with 16 frames of an object at 1.5 sigma per frame:

![Stacks of frames](media/mf_stacks.png)

### Smoothing with the PSF: a matched filter

Before adding, every frame is smoothed with the PSF (a Gaussian of the PSF sigma, at least 1 px). For frames of unit
noise, the optimal (matched-filter) estimate of the amplitude of a point source of PSF $g$ at a known position is

$$\hat{A} = \frac{\sum g\,z}{\sum g^2}, \qquad \mathrm{SNR} = \frac{\sum g\,z}{\sqrt{\sum g^2}}$$

so smoothing with the PSF already gives a point source of a Gaussian PSF of sigma $\sigma_\mathrm{PSF}$ the
signal-to-noise ratio $A \sqrt{\pi}\,\sigma_\mathrm{PSF}$ in one frame (3.2 sigma above), and the stack along the
right motion multiplies it by up to $\sqrt{N}$. The frames are also binned 2x2 (the sum of the 4 pixels divided by
2, which keeps the noise of a binned pixel 1 and all the signal of a point source): this is most of the smoothing
for the small PSFs of these cameras, and it makes the search 4 times faster.

### The grid of motions

The motion of a faint object is not known, so the stack is computed for a grid of motions, and every pixel keeps
the largest stack over the motions and the motion which gave it. An object whose motion differs by $dv$ from the
nearest motion of the grid drifts by $dv\,(N - 1)/2$ at the first and the last frame of the run. The grid step is
$1/(N - 1)$ binned px per frame, so the nearest motion is at most half a step away in each axis and the drift is at
most 1/4 px: the object stays within the PSF in the whole stack.

![The mathematics of the search](media/mf_search_math.png)

(a) The signal-to-noise ratio of the stack grows with the square root of the number of frames. (b) The drift of an
object between the grid points: the grid step makes it at most 1/4 px for every run length. (c) The largest of many
stacks of pure noise is not distributed like one stack: it is shifted up and narrower. The threshold is therefore
set on the distribution of the maximum itself, over the whole image: the maximum is normalized by its median and
its robust spread (1.4826 times the median absolute deviation), so `mf_threshold` (5) is in units of the actual
noise of the maximum, for any number of motions.

### Runs of frames and tiers of motions

- Runs of 8 and 16 frames (`mf_run_frames`) are searched for all motions up to the largest one (`mf_ang_vel_max`,
  converted to px per frame with the plate scale and the frame rate). Runs of 32 frames (`mf_slow_run_frames`) are
  searched for the motions of up to 4 binned px over the run (0.25 px per frame on 2x2 bins), where the longer
  run reaches deepest.
- The number of motions grows with the square of the largest motion in binned px per frame. Objects moving several
  pixels per frame are long in every frame anyway, so the larger motions are searched on coarser bins (*tiers*):
  the motions up to `mf_tier_speed` (2) binned px per frame on 2x2 bins, the next ones on 4x4 bins, and so on up to
  `mf_max_bin` (8). A coarser bin adds the noise of more pixels to a point source (about 0.4 mag less deep for 4x4
  instead of 2x2 bins with a PSF sigma of 0.75 px), so only the motions which need it are searched there.

![The grid of motions and its tiers](media/mf_motion_grid.png)


## The steps in detail

### 1. Frames

The frames are read with the dark and the flat applied and the mask, in blocks of `mf_block_frames` (256)
frames. The background of a block is a median in time, so the blocks should be short enough that the stars of a fixed
camera move by less than about 2 px in them, and long enough that the slowest objects move by more than their own
image. The frame times and the frame rate come from the data: UWO `.vid` files have a timestamp in every frame,
and directories of FITS frames the time of every frame in `DATE-OBS`; the frame rate is measured from them (the
config `fps` is used only for inputs without frame times). It converts the range of motions (`mf_ang_vel_max`) to
px per frame.
The saturated pixels of the raw frames (above `mf_saturation_level`, or 98% of the bit range) are kept as a mask.

### 2. Background and normalization

- **Background.** For every block, the per-pixel median and noise (1.4826 times the median absolute deviation) of
  every 4th frame. The median of one block has a noise of about 0.15 of the noise of a frame, which would make faint
  static patterns when summed over many frames, so it is averaged over the neighbouring blocks (three blocks), and
  the background of every frame is interpolated linearly in time between the middles of the blocks.
- **Noise floor.** With 64 samples the noise of a pixel has an error of about 15%, different in every pixel.
  Dividing the frames by it multiplies the image of an object by a fixed pixel pattern, so its measured position
  moves by about 0.06 px in every frame, the same way, and slow objects do not average it out. With
  `mf_noise_sky_floor` (on) the noise of a pixel is never taken below the local noise of the sky, which removes the
  part of the pattern below it. Pixels noisier than the sky keep their own noise (stars, hot pixels, the rows and
  columns of a bright moving object), so no pixel becomes more significant than it measured.
- **Transparency.** The brightness of the stars changes with the transparency of the sky (by several times within
  a minute in thin clouds). The stars of the median above the local sky are a *star template*; in every frame, the
  change of the template which fits the frame best is subtracted, so the stars don't leave residuals when the sky
  changes.
- **PSF.** The PSF sigma is measured on bright isolated stars of the first block in which enough of them are seen
  (or set with `mf_psf_sigma`). The stars of a fixed camera move across the field, up to several px in a block, and
  their trails would look like a wider PSF. So they are measured on means of fewer frames, in which they move by at
  most half a pixel.

### 3. Masks

The pixels which are left out of the search. In the measurement, a position which falls on a masked pixel is not
accepted (the fit itself uses all pixels of its patch except the saturated ones), and the trails are only removed
in the search:

- **Stars.** The sources of the median brighter than `mf_star_threshold` (3) times the noise of the sky in one
  frame, grown by a pixel. Fainter stars are taken out by the star template.
- **Bright rows and columns.** Rows and columns of the median brighter than their neighbours (the trails of very
  bright stars along their row and column, bad columns): they flicker as a whole, which the stacks along them would
  add up.
- **Trails of bright moving sources.** On some sensors a very bright source leaves a faint trail along its whole
  row and column. The trails move with the source and would be found as objects, so in every frame the rows and
  columns of the sources brighter than `mf_trail_level` (25 times the noise) are left out, except at the source.
- **The image border** (`mf_edge_margin`, 8 px) and the user mask.
- **Clouded regions** of the chunks of frames overlapping the block (see [Clear sky](#clear-sky)).

### 4. Search

Every frame is clipped to +-`mf_clip` (10) (single-pixel outliers: cosmic rays, scintillating stars; a faint object
is never that bright in one frame), binned and smoothed with the PSF, and the runs of frames are stacked along the
grid of motions (on the GPU if available). The maximum over the motions is normalized as described above, and its
local maxima above `mf_threshold` within +-4 unbinned px are the hits: a position at the middle time of the run and
the motion of the best stack.

- **Persistent pixels.** Pixels above the threshold in more than `mf_persistence` (20%) of all runs of the input
  are flickering or variable sources, and their hits are removed.
- **Objects which move very little.** An object which stays on the same pixels for more than half a block is part
  of the median of the block (the background) and masked as a star. For these, the median of every block is compared
  with the medians of blocks a few blocks before and after it, shifted by the motion of the stars (e.g. the diurnal
  motion of a fixed camera): the stars cancel, and an object which moves relative to them is found and linked from
  block to block. Its background is estimated again without it before it is measured. The motion of the stars is
  measured by phase correlation of the medians, from which everything wider than a star is filtered out, so clouds
  brighter than the stars (e.g. in the moonlight) don't take part. Neither do hot pixels, nor what the mask covers.

### 5. Linking, merging and shadows

![Linking, merging and shadows](media/mf_linking.png)

- **Linking.** Chains start from the strongest hits and grow forward and backward in time. The next hit is
  predicted from the motion of the chain (a line fitted to its hits, or the motion of the hit for a single hit); it
  has to be within the uncertainty of the prediction (1.5 binned px, plus 1.5 grid steps times the time) and have a
  similar motion. A chain can skip up to 3 runs in which the object is below the threshold.
- **Strong hits.** A hit stronger than 3 times the threshold can come from a single bright frame of its run (an
  object whose brightness changes quickly), whose motion is then not known: strong hits are linked by their
  positions, also across gaps of up to `mf_link_max_gap` (96) frames.
- **Merging.** The tracks of runs of 8, 16 and 32 frames, and pieces of one track, are merged: two tracks are the
  same object if they overlap in time and their interpolated positions are within 2 binned pixels (median), or if
  one begins where the other one, extrapolated over the gap, ends (gaps of up to 4 runs of 32 frames).
- **Shadows.** The hits around a very bright object (its wings, its trails, the noise it adds) link into tracks of
  their own. A track is dropped if a track at least 3 times stronger covers at least 80% of its hits in time, the
  median distance of these hits from the stronger track is at most 20 px, and it moves the same way (within 20% of
  the motion of the stronger track, plus twice the smallest motion of the search).
- **Acceptance.** A track needs `mf_min_hits` (3) hits, a motion within the range, and a displacement of at least
  `mf_min_displacement` (3) FWHMs (the residuals of variable stars don't move). At most `mf_max_tracks` (1000) tracks
  are measured (per segment of a file read in segments), the strongest ones, so an input in bad conditions can't take
  much longer than usual.

### 6. Measurement

![Joint fit of a moving PSF](media/mf_measurement.png)

Every track is followed through the full-resolution frames with a local motion model (positions and motion from the
hits nearby, extrapolated from the accepted measurements beyond them), so curved tracks (lens distortion) are
measured too. At every position, a moving PSF is fitted jointly to $n$ frames: in frame $k$ the model is

$$m_k(i, j) = b + A \, G_k(i, j)$$

where $G_k$ is the PSF (peak 1) at $(x_\mathrm{mid}, y_\mathrm{mid}) + \mathbf{v}\,\Delta t_k$, smeared along the
segment the object moves along during the frame. The motion $\mathbf{v}$ is fixed from the track and the PSF width
is fixed; the free parameters are the position at the middle time $(x_\mathrm{mid}, y_\mathrm{mid})$, the amplitude
$A$ and the background $b$ (Levenberg-Marquardt). Fitting all frames jointly uses all the light of the object, like
the stack, but at the full resolution and without rounding the shifts. The position error of an object of amplitude
$A$ over $n$ frames is about $\sigma_\mathrm{PSF}/(A\sqrt{n})$.

- **Frames per position.** The track is first fitted with 8 frames; from its error, $n$ is doubled from 1 until the
  expected error is below `mf_max_pos_error` (0.5 px), up to `mf_max_measure_frames` (8). Bright objects get a
  position in every frame, faint ones one per 8 frames.
- **Acceptance of a measurement.** The amplitude has to be at least `mf_min_sample_snr` (3) times its error, and the
  position error (scaled by `mf_sigma_scale`, 1.3, to the errors measured on objects added to recorded frames) within
  twice the limit. Measurements whose position falls on a masked pixel (e.g. a star) are not used, and outliers from
  the motion model are removed. A track needs `mf_min_centroids` (6) measurements.
- **Combined positions.** The positions are combined over +-`mf_smooth_frames` (64) frames with a weighted local
  quadratic fit of the track, which reduces their errors 2 to 5 times (the positions of nearby measurements are then
  correlated; 0 disables it).

### 7. Verification

![Verification of a track](media/mf_verification.png)

The candidate tracks include tracks made of noise peaks and tracks along the residuals of static sources. For every
track, the PSF-weighted sums $\sum g z$ and $\sum g^2$ are taken along a smooth track through its measurements in
every frame (*on time*), and at the same positions at times when the object is elsewhere: the same positions earlier
and later by the time in which the object moves 3 PSF widths, at least 16 frames (*off time*), and the positions in
4 other orders (*reordered*). The amplitude on time $A_\mathrm{on}$ and in the test $A_\mathrm{test}$ give the
significance

$$s = \frac{A_\mathrm{on} - A_\mathrm{test}}{\sqrt{\mathrm{var}_\mathrm{on} + \mathrm{var}_\mathrm{test}}}$$

the signal-to-noise ratio of the track with the signal of static sources at its positions subtracted. A detection
needs $s \geq$ `mf_track_significance` (12) in both tests (the smaller of the two is its significance). A moving
object has signal only on time; a residual of a star has the same signal at all times; noise peaks don't stay on a
smooth track. The pixels on stars are left out of the sums.

**Shape.** The frames are also stacked along the track. The light of a point source is concentrated at the centre;
the structures of thin clouds lit from below, drifting across the field, are extended:

$$c = \frac{\text{mean in the core (1.5 PSF sigmas)} - \text{mean in a ring (4–7 px)}}{\text{mean in the core}}$$

Objects are at 0.87–1, cloud structures at 0.2–0.7. A detection below 0.6 is rejected, and one below 0.8 if other
candidate tracks move with it (cloud structures move together). The frames on clouded sky are left out of the stack.
Very significant detections (above 200) are not tested: a very bright object is spread by its own trails.

**Width.** The light of the smallest cloud structures, 2–4 px wide, doesn't reach the ring, so they are as
concentrated as a point source. Their width shows what they are: Gaussians of 1 to 10 PSF sigmas are fitted to the
frames stacked along the track, and the one which fits best gives the width of the light. Objects are at 1–1.5 (a few
bright ones at up to 2), cloud structures at 2.3–10. A detection of at least `mf_max_width` (2.5) PSF sigmas is
rejected, and one below 200 sigma already at 0.7 times that if such a wide structure moves with it. The width is also
measured in 5 equal parts of the track, and a detection which is that wide in more than half of them is rejected too.
The parts in which it is so bright that its charge can spill (above 100 times the noise in a frame) are not tested, so
a bright object is kept, but a condensation trail is recognized even if the aircraft is in a few of the frames. 0
turns the test off, and without a measured PSF (see step 2) nothing is rejected by its width.

**Linear structures.** A track along a thin line (a trail, or light left along the path of a bright source which
crossed the field) is concentrated at the centre of the ring as a whole, as the line lights only a small part of it.
The ring is therefore also taken along axes through the centre in 16 directions (its pixels within 1.5 px of each
axis), and $c$ computed with the brightest axis in place of the whole ring. A detection below
`mf_line_concentration` (0.5) is rejected if that axis is at least 5 sigma above the background. Tracks on such
light are at 0.08–0.38, objects at 0.5–1 (lower only for tracks which run beside a bright object or pick up its
trails). The number of rejected detections is in the done file (`linear_structure_rejected`); 0 turns the test off.

**Smooth path.** A whole detection (after the pieces of a track are joined) must follow one smooth path: x and y
are fitted with a quadratic in time over the whole track, and the RMS distance of its rows across the direction of
motion must be at most `mf_track_deviation_fwhm` (0.6) PSF FWHMs plus `mf_track_deviation_length` (0.005) times the
length of the track. The first part allows for the scatter of the measurements, which scales with the size of the
PSF; the second for the bending of a long track beyond the smooth path (e.g. by the distortion of a wide-field
lens), which is the same fraction of the length in pixels as in degrees. Both are dimensionless, so the same values
hold for cameras of other fields of view. On recorded data, real objects are below 0.75 FWHM across the motion
(long passes below 0.6 FWHM), while tracks along diffuse light wander sideways by up to several px. The distance
along the motion is not used: the angular speed of a real object changes over a long pass more than the quadratic
follows. The number of rejected detections is in the done file (`deviation_rejected`); `mf_track_deviation_fwhm` 0
turns the test off.

### 8. Clear sky

The measurements on clouded sky are removed: first the fitted positions (and the track if fewer than
`mf_min_centroids` are left), then the frames of the light curve. See [Clear sky](#clear-sky).

### 9. Photometry

![Photometry aperture](media/mf_photometry.png)

The intensity of every frame along the track is measured, also of the frames whose position was not measured on its
own (e.g. between short brightenings), so the light curve has the full time resolution. It is the sum of the
background-subtracted pixels within 3 PSF sigmas of the segment the object moved along during the frame (a
"stadium"; a circle would cut off the ends of a streak).

- **On the scale of the stars.** The stars are measured with the same aperture on means of so few frames that they
  hardly move in them (see PSF in step 2), and the median ratio of their CALSTARS intensities to these sums puts the
  intensities on the scale of the photometric calibration (the factor is in the done file).
- **Saturation.** Saturated pixels are left out of the position fits and counted. A very bright object spills its
  charge along its row and column before its pixels saturate: where the sum within 12 px is more than 1.3 times the
  sum within 3 px (for sums above 100 times their noise), the light between 3 and 12 px is added to the intensity and
  the frame counts as saturated.


### 10. Motion of the camera

A camera whose mount sways in the wind moves by up to a pixel or more from one frame to the next. The platepar is
recalibrated on the mean of a chunk of frames, in which this motion averages out, but an object is measured in single
frames (or in the mean of a few), so its positions follow the motion. With `mf_camera_motion` (on) it is measured on the
stars and subtracted ([`RMS/Routines/CameraMotion.py`](../RMS/Routines/CameraMotion.py)):

- **Offsets.** Up to 40 bright stars of every chunk are followed through its frames, with a fit of the PSF in every frame.
  The motion of the sky (from the platepar) is taken off, and the weighted mean offset of the stars in a frame is the
  offset of the camera from its mean pointing during the chunk. At least 8 stars are needed.
- **From chunk to chunk.** All positions of a detection are relative to the pointing during one chunk: the one whose
  platepar the detection gets in the recalibration (the chunk nearest to its first row). The shift of the pointing
  between it and another chunk is the mean shift of the stars which both have in common, compared directly and not from
  chunk to chunk, so that the errors don't add up along a long detection.
- **A steady camera.** The motion along an axis is only subtracted if it is at least twice as large as its error (RMS over
  the detection), so the positions of a camera which stands still are left as they were measured.

On 148 recordings of four cameras whose mount swayed in a wind of 25 km/h with gusts of 40 km/h (0.2 px RMS, peaks of
1.3 px), the scatter of positions averaged over 1 s decreased from 0.057–0.083 to 0.026–0.040 px. Only the frames of the
chunks with detections are read again (0.7 s for a recording of 30 s).

The columns and rows in the FTPdetectinfo are then the positions in the mean pointing of the chunk: in a single raw frame
the object is up to the motion of the camera away from them. The motion is in the done file (`camera_motion`).


## Clear sky

The positions and magnitudes of the measurements made through clouds can't be trusted, so the matched filter
leaves out the clouded sky, region by region and chunk by chunk. Thin clouds are found from the photometry of the
stars: under a cloud lit from below the stars are about 1 mag fainter, but still extracted in nearly the same
numbers, so their number alone doesn't show it. Opaque clouds are found from the stars which should be seen and are
missing (see Clouded regions).

![Sky quality](media/mf_sky_quality.png)

### Stars matched to the catalog

- The stars of every chunk of 128 frames (the star extraction of the normal processing) are matched to the star
  catalog. The platepar is fitted once per input, on the chunk with the most stars (or the next two, if the fit
  fails), and the catalog is projected into every chunk at its time.
- The camera can move a little within a file, e.g. in the wind: if more stars match with it, the catalog is shifted
  by the median offset of the stars of the chunk from the catalog stars within 3 px.
- A star is matched if exactly one catalog star is within 1 px (and no other within 3 px: blends have wrong
  intensities), and if it has no saturated pixels. Its *residual* is its instrumental magnitude minus the catalog
  magnitude, corrected for the vignetting and the extinction.
- The catalog stars are selected by their angular distance from the centre of the field at times spread over the
  input (also the stars which enter the image during a long input), which also leaves out the stars far outside the
  field which the distortion of the platepar folds back into the image.
- A calibration which matches fewer than `mf_cloud_min_matched` (30) stars, or 15% of the stars, of the chunk it was
  fitted on is not trusted.

### The clear-sky reference of every star

On clear sky the residual of a star changes by 0.04–0.05 mag from chunk to chunk, but it differs from star to star by
0.10–0.12 mag (the errors of the catalog magnitudes, and the colours of the stars). Every star is therefore compared
with its own reference:

- The residual of a star in an input is the 25th percentile of its residuals there (at least 5 of them), relative to
  the *zero point* of the input (the median of these over its stars), so the transparency of the input doesn't
  enter it.
- The reference of a star is the median of its residuals in the other inputs of the camera; the input itself is used
  only for the stars without other inputs, so a cloud during a whole input doesn't enter the references of the stars
  behind it.
- A star is *reliable* if it is seen (an extracted star within 1 px, also if it is not matched, e.g. a bright star
  with saturated pixels) in at least 90% of the chunks in which it is in the image on clear sky.

The reference is kept in the output directory of the camera, `sky_reference_<station>.npz`: the latest 10 inputs
(*visits*) of every star, with their seen fractions, and the zero points of the inputs, all with the time of the
observation (the beginning of the input). An input processed again replaces its earlier visits, so the inputs can be
processed in any order and again; parallel workers update it under a file lock, and it is replaced atomically.

### Clouded regions

On a grid of 32 cells along the longer image side, for every chunk:

- **Dimmed stars.** The local offset is the median excess of the residuals of the 10 nearest matched stars over their
  references. A region is clouded where it is more than `mf_cloud_max_offset` (0.15 mag) above the clear part of the
  chunk (the 20th percentile of the grid). A uniform haze changes the zero point of the whole chunk, which the
  photometric calibration of the chunk takes care of, so it is not flagged.
- **Missing stars.** An opaque cloud hides the stars. Around every grid point, the reliable stars which should be in
  the image (also those of the reference which this input never saw, behind a cloud during the whole input) are
  counted: a region is clouded where fewer than half of the number expected from their seen fractions are seen.
  Without enough reliable stars (the first inputs of a camera), a region is clouded where the matched stars are much
  sparser than in the densest chunks of the input.
- **Chunks without stars.** A chunk with fewer than `ff_min_stars` stars, and a chunk missing from the star
  extraction (skipped as too bright, failed, or the frames at the end of the input, shorter than a chunk) is clouded
  everywhere. The chunks are placed at their frames by the frame times, so gaps in the recording don't shift them.
- A single flagged grid cell is noise (e.g. at the image edge, with fewer stars) and is not flagged. A grid cell is
  clear in a chunk only if it is clear in the chunk and in the chunks before and after it (clouds move).

### What is left out

- The clouded regions of every block are masked in the search, in the measurement and in the shape test.
- The fitted measurements on clouded sky are removed, and a track left with fewer than `mf_min_centroids` of them is
  removed; then the frames of the light curve on clouded sky.
- The done file has the clear fraction of the input, and the numbers of the removed rows of detections (one per
  frame of a detection) and of the removed detections.

The sky quality is not known, and the input is processed without it (with a warning in the log), if there is no
platepar, no star catalog, the platepar can't be fitted to the stars or matches too few of them, or no star has a
reference (a very short input as the first input of a camera).

### The log of the conditions

Every input appends the conditions of its chunks to `sky_conditions_<station>_<YYYYMMDD>.csv` (one file per UTC
date of the observation) in the output directory of the camera: the time of the beginning of the chunk (UTC), the
input, the extracted and matched stars, the clear fraction of the image, the transparency (the zero point of the
chunk relative to clear sky, mag; positive is less transparent), and the fraction of the reliable stars which are
seen, with the time of the processing. A chunk processed again has a newer row, which is the valid one.

![The log of the conditions over a night](media/mf_conditions.png)

On a night with patchy clouds (above), the clouds are flagged where the matched filter had the most candidates
(until 02:20 UTC and around 09:00 UTC), and 0.7–0.8% of the sky is flagged on clear sky.


## What is processed

**Inputs.**

- Video files (`.vid`, `.mkv`, `.mp4`, `.avi`, `.mov`) and directories of FITS frames (one frame per file, with the
  time of the frame in `DATE-OBS`; each directory is one input). FF files are skipped: the frames themselves are
  needed.
- On the command line, an input with a `matched_filter_done.json` in its output directory is skipped (`--force`
  processes it again).
- In the monitor, an input is processed by the matched filter only if a chunk of it has at least `ff_min_stars`
  stars (as for the normal detection).

**Within an input.**

| What | Selected by |
|---|---|
| Frames | All frames, in blocks of 256; the frames of the chunks on clouded sky are masked region by region |
| Pixels | Not on bright stars, bright rows and columns, trails, the border, the user mask or clouded regions |
| Motions | Up to `mf_ang_vel_max` (in degrees per second, converted to px per frame); larger motions on coarser bins |
| Candidate tracks | At most the 1000 strongest (`mf_max_tracks`), with at least 3 hits and a displacement of 3 FWHMs |
| Detections | Significance of at least 12 in both tests, a point source, at least 20 frames, at least 6 measurements on clear sky |
| Measurements | On clear sky, with an amplitude of at least 3 times its error and a position error within the limit |

**Outputs.** An FTPdetectinfo with a row per frame of every detection, recalibrated with the platepar, the CALSTARS,
the done file; the clear-sky reference and the log of the conditions of the camera (see [Output](#output)).


## Output

The detections are written as an FTPdetectinfo (the suffix `mf`) with a row for every frame of a detection:

| Column | Meaning |
|---|---|
| Frame | Frame number. The positions of faint objects are measured on several frames together and interpolated |
| Col, Row | Position (px), combined along the track (see Measurement) |
| RA, Dec, Azim, Elev, Mag | From the recalibrated platepar, as for the normal detection |
| Inten | Background-subtracted sum of the pixels of the object in this frame, on the scale of the CALSTARS intensities |
| Bcknd | Background level at the object |
| SNR | Intensity over its noise in this frame |
| NSatPx | Number of saturated pixels in the frame; at least 1 for spilled charge (the magnitude is then a lower limit of the brightness) |

`matched_filter_done.json` next to it lists every candidate track with its significance and width, the PSF sigma, the
aperture correction of the intensities, the number of candidate tracks which were not measured
(`tracks_dropped`, see `mf_max_tracks`), the clear fraction of the sky (`clear_sky_fraction`), the rows of the
detections (one per frame of a detection) and the detections removed on clouded sky (`cloud_frames_removed`,
`cloud_detections_removed`), the motion of the camera (`camera_motion`: its RMS along x and y in px and the number of
corrected detections, null if it was not measured), the processing time of every step, and how the rows of the detections
were made
(`row_model`: the values of `mf_smooth_frames`, `mf_per_frame_rows` and `mf_max_measure_frames`, e.g. raw rows of
every measurement with the defaults, or smoothed rows of every frame).

In the output directory of the camera (the monitor) or of the run (the command line):

- `sky_reference_<station>.npz`: the clear-sky reference of the stars (see [Clear sky](#clear-sky)),
- `sky_conditions_<station>_<YYYYMMDD>.csv`: the log of the conditions of every chunk.


## Running it

### In the monitor, after the normal detection

Add to the config:

```
[MatchedFilter]
mf_enable: true
```

After the normal detection of a file, the worker runs the matched filter on the same frames and writes its
results to a `matched_filter` directory in the results directory of the file (like the normal detection, it
is skipped when the file has fewer than `ff_min_stars` stars):

- `FTPdetectinfo_<...>_mf.txt`, recalibrated with the platepar (RA/Dec and magnitudes),
- `CALSTARS_<...>_mf.txt`, the platepar and the recalibrated platepars,
- `matched_filter_done.json`.

The night report merges the detections of all files into
`<night directory>/matched_filter/FTPdetectinfo_<night>_mf.txt`. The rest of the report (stacks, archive,
upload) only uses the normal detections. A failure of the matched filter is logged and doesn't fail the
file.

### In the monitor, instead of the normal detection

With `mf_replace_detection: true` (and `mf_enable: true`), the normal detection is not run: the stars are
extracted, and the detections of the matched filter are the results of the file (its FTPdetectinfo, CALSTARS,
recalibration, night report, archive and upload), with the done file `matched_filter_done.json` in the results
directory and no `matched_filter` directory. Objects moving more than `mf_ang_vel_max` are then not detected.

### On files or directories, e.g. during the day

```
python -m RMS.MatchedFilterDetection /path/to/night/ -c .config -p platepar_cmn2010.cal \
    --dark bias.png --flat flat.png -o /path/to/output
```

The inputs are video files (e.g. `.vid`, `.mkv`) and directories of FITS frames (one frame per file, with the
time of the frame in `DATE-OBS`, from which the frame rate is measured), each directory being one input.
Every input file gets a directory in the output directory with the same files as above. Files which already
have a `matched_filter_done.json` are skipped, so an interrupted run can simply be started again (`--force`
processes them again). A file which fails is logged and the others are processed; the exit code is 1 if any
file failed. At the end, the detections of all files are merged into
`FTPdetectinfo_<output directory name>_mf.txt` in the output directory, which also holds the clear-sky reference
and the log of the conditions. Without `-p` (or with `--no-stars`) there is no recalibration and no sky quality.

Options: `--gpu auto|on|off`, `--threads N`, `--no-velocity-search` (the runs of 8 and 16 frames search only the
motions within one grid step of zero, the runs of 32 frames as usual: small motions only), `--no-stars` (no star
extraction, no recalibration and no sky quality, faster).

### Processing time and the GPU

The search runs on an NVIDIA GPU when numba can use CUDA (`mf_gpu: auto`, the default). This needs the
`numba-cuda` package for the installed CUDA version, e.g. `pip install "numba-cuda[cu12]"`; the log says
`(GPU)` next to the number of motions when it is used. The results are the same on the CPU and the GPU.

Measured on 10-minute 512x512 `.vid` files (32 FPS, 19,280 frames):

| | Matched filter per file |
|---|---|
| GPU (RTX 6000 Ada), one file at a time, without star extraction | 2.1 min |
| CPU only, 8 threads (`mf_threads: 8`), one file at a time | 3.9 min |
| GPU, three files at a time (6 threads each), with star extraction and recalibration | 3-4.5 min |

The CPU search is limited by memory access, so more than about 8 threads per worker doesn't help. With several
workers, set `mf_threads` to the number of CPU cores divided by the number of workers. Memory: about 2 GB per
worker in addition to the normal processing. The sky quality takes about 1 s per minute of frames; on clouded
sky it makes the matched filter faster, as the clouded regions are not searched.

Large frames, measured on 30 s frame blocks of 1920x1080 frames at 15 FPS (449 frames, `.fblk`, 24-core
workstation, one GPU), with the star extraction and the recalibration:

| | One block alone | Blocks of 5 cameras, sustained |
|---|---|---|
| Before (one launch and copy per run, float64 sums on the GPU) | 38 s | 67 s per 5 blocks (5 workers) |
| Now, 5 workers | 17 s | 35 s per 5 blocks |
| Now, 9 workers | | 30 s per 5 blocks |

The detections are the same. For such inputs, keep the normalized frames for the measurement
(`mf_cache_memory: 6`, about 4.7 GB per 30 s block) and run more workers than cameras (`nproc` about twice the
number of cameras, `mf_threads: 4`): the steps of the workers then overlap and the CPU cores and the GPU are used
together. A worker needs about 8.5 GB of memory and up to 1.7 GB of GPU memory.


## Tests

On recorded 512x512 frames (9° field of view, 32 FPS) with objects added to them, with the PSF of the camera:

- Found from about 1.5 times the noise per frame in the brightest pixel; about 2 magnitudes fainter than the
  normal detection over the whole range of motions of the search.
- Position errors: 0.03-0.1 px for bright objects, 0.1-0.25 px at the faint limit (larger for faint objects
  which move very little).
- Photometry: within a few percent of the flux, also in the frames of short brightenings and between them.
- Objects whose brightness changes (smoothly, in short brightenings, or only brightenings with nothing between
  them): found down to brightenings every 0.5 s.
- Crossing objects, crowded fields, objects passing bright stars, saturated objects: found and measured.
  Parallel objects closer than about 6 px are confused.
- No false detections in these tests; on recorded data the thresholds keep noise and star residuals below the
  significance limit, and the structures of thin drifting clouds are rejected by their shape.

On recorded data the matched filter finds nearly all the detections of the normal detection within its range of
motions (except very short ones and ones at the image border), and a comparable number of fainter objects.

Clear sky, on recorded one-minute samples and a night of two cameras:

- Clear sky: the same detections with and without the sky quality.
- An arriving cloud: the candidate tracks drop from 300 to 64 and the processing from 21 to 12 s, with the same
  detections; a detection crossing a patch of lit haze, and the whole field under thick clouds, are left out.
- A cloud of 0.3 mag fixed over a region during a whole 10-minute input: flagged in all of its area with the
  clear-sky reference (1-15% without it).
- On clear sky, 0.7-0.8% of the grid cells are flagged (mostly at the image edges), and 1.2-2.4% of the measurements
  of the normal detections and none of the matched filter.
- Processing the inputs of a night in time order or shuffled gives the same result.


## Settings

All settings are in the `[MatchedFilter]` section, see the comments in `.config`. The ones to know:

| Setting | Default | Meaning |
|---|---|---|
| `mf_enable` | false | Run in the monitor after the normal detection |
| `mf_replace_detection` | false | With mf_enable, the matched filter replaces the normal detection in the monitor |
| `mf_ang_vel_min`, `mf_ang_vel_max` | 0.01, 2.0 | Range of the motion of the objects (degrees per second). The search cost grows with the square of the largest |
| `mf_block_frames` | 256 | Frames processed together (background, masks and search), see step 1 |
| `mf_run_frames`, `mf_slow_run_frames` | 8, 16; 32 | Frames of the runs searched for all motions, and of the runs for small motions |
| `mf_threshold` | 5.0 | Threshold of the search (sigma of the maximum over the motions) |
| `mf_track_significance` | 12.0 | Minimum significance of a detection |
| `mf_line_concentration` | 0.5 | Minimum concentration against the brightest axis (linear structures), 0 off |
| `mf_max_width` | 2.5 | Width of the light (PSF sigmas) from which a detection is an extended structure (small clouds), 0 off |
| `mf_track_deviation_fwhm` | 0.6 | Sideways deviation from one smooth path allowed for the measurements (PSF FWHMs), 0 off |
| `mf_track_deviation_length` | 0.005 | Sideways deviation allowed per pixel of track length (bending of long tracks) |
| `mf_min_frames` | 20 | Minimum duration of a detection (frames) |
| `mf_min_centroids` | 6 | Minimum number of measurements of a detection (on clear sky) |
| `mf_max_pos_error` | 0.5 | Target position error of a measurement (px): sets the frames per position; measurements up to twice this are accepted |
| `mf_max_measure_frames` | 8 | Most frames combined into one position |
| `mf_smooth_frames` | 64 | Positions combined along the track over +- this many frames, 0 disables it |
| `mf_clip` | 10 | The normalized frames are clipped to +- this before the search |
| `mf_link_max_gap` | 96 | Largest gap (frames) between strong hits of a track |
| `mf_tier_speed`, `mf_max_bin` | 2.0, 8 | Tiers of the search: larger motions on coarser bins (the motions per tier in binned px per frame), 0 disables them |
| `mf_noise_sky_floor` | true | The noise of a pixel is never taken below the local noise of the sky (removes most of the fixed pattern of the noise estimate) |
| `mf_trail_level` | 25 | Rows and columns of sources brighter than this in a frame (in the noise of a pixel) are left out of the search, 0 disables it |
| `mf_max_tracks` | 1000 | Most candidate tracks measured per file or segment (the strongest), bounds the time in bad conditions |
| `mf_cloud_filter` | true | Leave out the clouded sky (needs the stars and the platepar) |
| `mf_cloud_max_offset` | 0.15 | Largest local dimming of the stars on clear sky (mag) |
| `mf_cloud_min_matched` | 30 | Smallest number of matched stars of the chunk the platepar is fitted on, for the sky quality |
| `mf_camera_motion` | true | Correct the positions for the motion of the camera from frame to frame, measured on the stars (needs the platepar) |
| `mf_psf_sigma` | 0 | PSF sigma (px), 0 measures it on the stars |
| `mf_saturation_level` | 0 | Saturation level of the raw frames (ADU), 0 = 98% of the bit range |
| `mf_gpu` | auto | Use the GPU: auto, on, off |
| `mf_threads` | 0 | CPU threads, 0 = all cores |
| `mf_cache_memory` | 0 | GB per file of normalized frames kept for the measurement, 0 = read them again |


## Limits

- Objects moving more than `mf_ang_vel_max` or shorter than `mf_min_frames` are not detected; the normal
  detection finds the bright ones.
- Objects within `mf_edge_margin` (8 px) of the image border are not measured.
- Objects closer than about 6 px moving in parallel are confused, and a faint object moving with a much brighter one
  within about 20 px is dropped as its shadow.
- Single-frame brightenings more than about 2 s apart, with nothing visible between them, are not linked.
- On clouded sky nothing is measured. The sky quality needs a platepar which fits the stars; with the first inputs
  of a camera (no clear-sky reference yet), a cloud which stays over the same region during a whole input is only
  found where it hides the stars.
- FF files are skipped: the frames themselves are needed.
