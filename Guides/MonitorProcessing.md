# Continuous processing with the monitor

`RMS.MonitorProcessFrameInterface` watches a directory for recordings made by some other program, processes
every new file as it appears, and at the end of each night produces the same products as a normal RMS
station: calibration report, stacks, thumbnails, timelapse, archive and, optionally, an upload. It is meant
for cameras that are not run by RMS capture, e.g. high frame rate or scientific cameras with their own
recording software.

This guide assumes you know how a normal RMS station works (config file, platepar, mask, FF files,
CALSTARS/FTPdetectinfo, night directories) and are comfortable on the Linux command line.


## What the monitor does

For every new input file, a worker process:

1. Waits until the file has stopped growing (it is still being recorded otherwise).
2. Opens the file and reads the time of its first frame.
3. Applies the dark and the flat, if they were given.
4. Extracts the stars in chunks of frames (128 by default), and saves the max pixel and average pixel image of
   every chunk as an FF-equivalent image pair into the night directory.
5. Detects meteors.
6. Recalibrates the astrometry and photometry of every chunk on the detected stars, starting from the
   platepar.
7. Writes CALSTARS, FTPdetectinfo, the recalibrated platepars and, optionally, ECSV files into a results
   directory for the file, plus a `done.flag` which marks the file as processed.

When a night is over (by default after sunrise), the monitor merges the results of all files of the night and
generates the night report in a separate process, while it keeps processing new files.


## Supported input

| `file_type` | Input | Time of the first frame |
|---|---|---|
| `vid` | UWO `.vid` files, 8 or 16 bit | from the file |
| `mkv`, `mp4`, `avi`, `mov`, `wmv` | video files, decoded with GStreamer (or OpenCV as a fallback) | from the file name |
| `ff` | RMS FF files (`.fits`, `.bin`), see the note below | from the file name |
| `fitsdirs` | directories of FITS frames, one directory per recording | from the FITS headers |
| `pngdirs` | directories of PNG frames, one directory per recording (e.g. UWO frame dumps `dump_NNNNN.png`) | from the frames (UWO PNG) |
| any other value | treated as a file extension, opened as a video file | from the file name |

Video file names have to contain the time of the first frame, in UTC, either as the whole name
(`20261007_031500.mkv`, `20261007_031500.123456.mkv`, `20261007-031500.mkv`) or in the RMS style
(`CAWE01_20261007_031500_123456_video.mkv`). A video whose time can't be read fails and is given up (see
[Failed files](#failed-files)).

Things to know about the input:

- **One recording per file, written once.** The monitor processes each file once. A file is considered
  complete when its size and time didn't change for 5 s, or right away if it was last modified more than
  30 s ago (so the clocks of the recording and the processing machine should agree, e.g. on a network
  share). If the recording pauses longer in the middle of a file, the worker notices that the file changed
  and the file is processed again in full, also if the incomplete file couldn't be read. A recording program
  which appends to an old file later (e.g. hours later) is not supported. Renaming a file after it was
  processed makes it a new file, which is processed again.
- **File names must be unique.** A file is identified by its name without the extension, which also names
  its results directory. Files in subdirectories (`--recursive`) also get a short hash of the subdirectory
  (e.g. `2026-10-07/22-00-00.mkv` becomes `22-00-00_<hash>`), so the same name in different subdirectories
  is fine. Don't reuse a name for a new recording in the same directory.
- **Workers need a lot of memory.** MKV/MP4/AVI files are read completely into memory, and the meteor
  detection works on all frames of the file at once: a worker processing a 30 s 1080p MKV peaks at about
  7 GB. `.vid` files and FITS directories are read as needed; a 10-minute 512x512 16-bit `.vid` file needs
  about 2 GB. Keep video files short (a few minutes at most) and set `--nproc` to the free RAM divided by
  the peak of one worker. A worker killed by the system for lack of memory counts as a failure of the file.
  With `monitor_live`, the files being recorded get their live workers on top of `--nproc` (up to 2 per camera,
  see [Live processing of growing files](#live-processing-of-growing-files)), so `--nproc` mainly limits the
  files processed whole (the backlog). In the worst case (a backlog on all `--nproc` workers while every camera
  rolls over to a new file) the free RAM has to be at least (`--nproc` + 2 x cameras) x the peak of one worker.
  Measured in a replay on 9 Dec 2026, a live worker of a 512x512 `.vid` camera peaked at 4.4-5.7 GB RSS
  (overcounted: the pages shared with the monitor after the fork are counted in every worker).
- **Video decoding.** For video files the decoder is set by `media_backend` and `gst_decoder` in the config.
  `nvh264dec` uses the GPU; if it can't be used, the monitor falls back to the software decoder
  automatically.
- **FF input** is processed (stars, detections, recalibration), but the FF files stay in the input
  directory and no image pairs are made from them, so the night report only has the merged results, the
  calibration variation plots and the archive, without images (stacks, thumbnails, calibration report image,
  timelapse). For FF files of a normal RMS camera, the normal RMS night processing is the better tool.


## Setting up

### Files

You need:

- **A config file** of the camera (`.config`), with the correct station ID, coordinates, elevation, image
  size and frame rate. The detection and star extraction settings are taken from it. If the monitor is
  started without `--config`, it looks for exactly one `.config` file in the input directory.
- **A platepar** fitted on data of this camera (e.g. with SkyFit2 on a few image pairs or FF files). It only
  needs to be roughly right, as every chunk is recalibrated. Without `--platepar`, the monitor looks for
  the file named by `platepar_name` in the config (`platepar_cmn2010.cal` by default) in the input
  directory.
- **A mask** (optional), given with `--mask` (or `mask` in the multicam file). If it's not given, the file
  named by `mask` in the config (`mask.bmp` by default) is used from the input directory; if it's not there,
  each file uses the mask next to it or next to the config file, if there is one.
- **A dark (bias) and a flat** (optional). They are applied only if given with `--dark`/`--flat` (or `dark`
  and `flat` in the multicam file); `use_dark`/`use_flat` in the config are ignored. With detection binning
  the dark, flat and mask are binned automatically. The dark and flat are applied once, to the frames, and
  the saved image pairs are already corrected.

All given files are checked when the monitor starts, and it refuses to start if one is missing.

### Directories

- **Input directory**: where the recording program writes the files. The monitor never modifies or deletes
  input files.
- **Output directory** (`-o`): where the results go. It defaults to the input directory, but use a separate
  directory, ideally on its own disk or partition, so the cleanup of the monitor's data (see
  [Disk space](#disk-space-and-cleanup)) can't be confused by the recordings. Output directories can't be
  nested: the monitor refuses to start in a directory inside the output directory of another monitor (one
  with a `.monitor.lock` file), and the cameras of a multicam file need separate, non-nested directories.

### Starting the monitor

```
python -m RMS.MonitorProcessFrameInterface vid /data/recordings -o /data/monitor \
    -c /data/cal/camera.config -p /data/cal/platepar_cmn2010.cal \
    --dark /data/cal/bias.png --flat /data/cal/flat.png --nproc 4
```

Command line options:

| Option | Default | |
|---|---|---|
| `file_type`, `input_dir` | | what to watch and where (see above) |
| `-o`, `--output` | input dir | output directory |
| `-c`, `--config` | `.config` in the input dir | camera config |
| `-p`, `--platepar` | `platepar_name` in the input dir | platepar |
| `--dark`, `--flat` | none | dark (bias) and flat, applied only if given |
| `--mask` | `mask` in the input dir | mask |
| `-n`, `--nproc` | 2 | parallel worker processes |
| `--chunk_frames` | 128 | frames per star extraction chunk (and per saved image pair) |
| `-r`, `--recursive` | off | also watch subdirectories |
| `-s`, `--start_time` | none | only process files which begin at or after this UTC time, e.g. `20261007_000000` |
| `--report_mode` | from the config | when to make the night reports (see [Night reports](#night-reports)) |
| `--worker_timeout` | 3600 | seconds after which a worker which is still processing a file is stopped |
| `--retry_failed` | off | process the files again which failed twice in previous runs |
| `-f`, `--force` | off | process all files again, also the ones which are done |
| `-m`, `--multicam` | none | run several cameras from an INI file (see below) |

Only one monitor can work on an output directory: a second one (e.g. started twice by mistake) exits with an
error naming the PID of the running one.

### Several cameras

One monitor process can serve several cameras which record the same file type, with a shared pool of
workers:

```
python -m RMS.MonitorProcessFrameInterface --multicam /data/cameras.ini
```

```ini
[Global]
# Parallel workers for all cameras together
nproc = 8
# File type of all cameras
file_type = mkv
recursive = False
chunk_frames = 128
poll_interval = 2
# Seconds before a failed file is tried again
fail_wait_time = 300
# Seconds after which a worker which is still processing a file is stopped
worker_timeout = 3600
# Process the files again which failed twice in previous runs
retry_failed = False
force = False
# start_time = 20261007_000000

[CAM1]
input_dir = /data/cam1/recordings
output_dir = /data/cam1/monitor
config = /data/cam1/cam1.config
platepar = /data/cam1/platepar_cmn2010.cal
dark = /data/cam1/bias.png
flat = /data/cam1/flat.png
mask = /data/cam1/mask.bmp

[CAM2]
input_dir = /data/cam2/recordings
output_dir = /data/cam2/monitor
config = /data/cam2/cam2.config
platepar = /data/cam2/platepar_cmn2010.cal
```

Every camera needs its own output directory. The night reports of the cameras are made one at a time.
Cameras with different file types need separate monitor processes. With `--multicam`, the other command line
options except `--start_time`, `--report_mode` and `--retry_failed` are ignored; they are set in the
`[Global]` section.

### Running as a service

Run the monitor as a systemd service, so it starts with the machine and is restarted if it fails:

```ini
# /etc/systemd/system/rms-monitor.service
[Unit]
Description=RMS monitor processing
Wants=network-online.target
After=network-online.target local-fs.target

[Service]
User=rms
WorkingDirectory=/home/rms/source/RMS
ExecStart=/home/rms/vRMS/bin/python -m RMS.MonitorProcessFrameInterface vid /data/recordings -o /data/monitor -c /data/cal/camera.config -p /data/cal/platepar_cmn2010.cal --nproc 4 --dark /data/cal/bias.png --flat /data/cal/flat.png
Restart=on-failure
RestartSec=30
# Stop only the main process, which stops its workers and gives a running report time to finish
KillMode=mixed
TimeoutStopSec=120

[Install]
WantedBy=multi-user.target
```

```
sudo systemctl daemon-reload
sudo systemctl enable --now rms-monitor
journalctl -u rms-monitor -f
```

Stopping the monitor (`systemctl stop`, `kill`, Ctrl+C) is safe at any time:

- The workers are stopped at once. A file which was being processed has no `done.flag` and is processed again
  after the restart.
- A running night report gets 30 s to finish, otherwise it is stopped and made again after the restart.
- The upload queue is kept on disk, an interrupted upload continues after the restart.
- If the monitor itself is killed (`kill -9`, out of memory), its workers, the report, the cleanup and the
  upload process notice it within 2 s and end too (the upload process after the upload in progress).


## Settings

The monitor uses the `[MonitorProcessing]` section of the camera config. All options are optional, the
defaults are shown.

```ini
[MonitorProcessing]
monitor_save_images: true
monitor_report_mode: sunrise
monitor_report_quiet_min: 15
monitor_partial_report_time:
monitor_night_cutoff_hours: 0
monitor_upload: false
monitor_delete_images_days: 0
monitor_delete_old_data: true
monitor_update_platepar: true
monitor_save_ecsv: false
monitor_shower_association: false
monitor_fov_kml: false
monitor_flux: false
monitor_observation_summary: false
monitor_staging_dir:
monitor_live: false
monitor_live_piece_frames: 1024
monitor_live_end_wait: 30
monitor_status: true
monitor_status_interval: 60
```

| Option | What it does |
|---|---|
| `monitor_save_images` | Save the max pixel and average pixel image of every chunk as an image pair. The night reports need them (stacks, thumbnails, timelapse, calibration report), so keep it on unless you only want the detections. |
| `monitor_report_mode` | When the night reports are made: `sunrise`, `idle`, `external` or `none`, see [Night reports](#night-reports). `--report_mode` overrides it. |
| `monitor_report_quiet_min` | Minutes without new results of the night before its report is made, so a night isn't reported while its files are still coming in. |
| `monitor_partial_report_time` | Time of day in UTC (`HH:MM`) for a partial report of the night with what was processed until then, e.g. to have the products in the morning while the processing is still catching up. Not made for a night processed as a backlog (whose processing started after the night or after this time). Empty: no partial report. |
| `monitor_night_cutoff_hours` | Hours after the end of the night (sunrise) after which the files of the night which were not processed yet are skipped. 0: never skip. |
| `monitor_upload` | Upload the night archive after the report. It also needs `upload_enabled` and the usual RMS upload settings (`hostname`, `host_port`, `remote_dir`, `rsa_private_key`, `upload_mode`). |
| `monitor_delete_images_days` | Delete the image pairs of reported nights after this many days, keeping the reports and products. 0: keep them until the night directory is deleted. |
| `monitor_delete_old_data` | Delete old data from the output directory the way RMS manages its data directory, see [Disk space](#disk-space-and-cleanup). |
| `monitor_update_platepar` | Carry the best platepar of each night forward to the following data, see [Platepar](#platepar). |
| `monitor_save_ecsv` | Save every calibrated detection as an ECSV file; the night report collects them into the `ECSV` directory of the night. |
| `monitor_shower_association`, `monitor_fov_kml`, `monitor_flux`, `monitor_observation_summary` | Additional night products: single station shower association, FOV KML files (25, 70 and 100 km), flux, and the observation summary. |
| `monitor_staging_dir` | Local directory to which every input file is copied before it is processed. Only for input files on a relatively slow network share, see [Input files on a slow network](#input-files-on-a-slow-network). Empty (the default): the files are processed where they are. |
| `monitor_live` | Process the `.vid` files which are still being recorded live, in pieces, see [Live processing of growing files](#live-processing-of-growing-files). Only with the matched filter replacing the normal detection. |
| `monitor_live_piece_frames` | Frames of a piece of a file processed live (whole blocks of the matched filter; 1024 frames are 32 s at 32 fps). |
| `monitor_live_end_wait` | Seconds without growth after which a file processed live has ended (also the last file of the night, without a newer file). A file which grows again later is continued with new pieces. |
| `monitor_status` | Keep the live status of the monitor in `monitor_status.json` in the output directory, for external monitoring, see [Live status](#live-status-for-external-monitoring). |
| `monitor_status_interval` | Seconds between the writes of the status (it is also written right after every processed file). |

The usual RMS options for the night products also apply, e.g. `timelapse_generate_captured`, `thumb_stack`,
`upload_mode`, `capt_dirs_to_keep`, `arch_dirs_to_keep`, `bz2_files_to_keep`, `logdays_to_keep` and
`extra_space_gb`.


## Nights

A night runs from one local solar noon to the next, and is named after the station and the time of the sunset
(at the capture horizon of -5.43°), e.g. `CAWE01_20261006_213008_000000`, like a normal RMS night directory.
Every file belongs to the night which contains the time of its first frame. In polar day or night (no sunset
or sunrise), the night starts at noon and lasts 24 hours.

Files recorded during the day (between sunrise and noon) belong to the night that just ended, files from
the afternoon to the coming night.


## Night reports

### When a night is reported

| `monitor_report_mode` | The night is reported when |
|---|---|
| `sunrise` (default) | the night is over (sunrise) and no new results of the night came in for `monitor_report_quiet_min`. The monitor doesn't have to be idle, so the reports run while the next night is already being processed. |
| `idle` | nothing is being processed or waiting, and no new results came in for `monitor_report_quiet_min`, also during the night. Useful for processing archived data. |
| `external` | only on request, with the trigger file (below). |
| `none` | never automatically; use the command line report. |

On top of that:

- **Partial report**: with `monitor_partial_report_time`, the night is reported at that time with the data
  processed until then, once per night, unless it was already reported after that time. It is not made for
  nights older than a day (e.g. a backlog after a downtime). The final report follows as usual and replaces the
  partial products.
- **Trigger file**: creating the file `.report_now` in the output directory reports all nights with new data
  at once (in `sunrise`, `idle` and `external` mode). It is deleted when picked up.
  ```
  touch /data/monitor/.report_now
  ```
- **Late files**: a file which arrives after its night was reported, or a file processed again (e.g. with
  `--force`), makes the night be reported again.
- **Retries**: a failed report is tried once more after 5 minutes (`fail_wait_time`). A report which takes
  longer than 4 hours is stopped and counts as failed.

### What a report produces

In the night directory `OUTPUT/CapturedFiles/<night>/`, next to the image pairs:

- the merged `CALSTARS_<night>.txt` and `FTPdetectinfo_<night>.txt` (with the per-meteor frame rate and
  RA/Dec), and `platepars_all_recalibrated.json`
- the calibration report (`<night>_calib_report_astrometry.jpg`) and the calibration and photometry variation
  plots of the night
- with the matched filter, the sky conditions of the night (`<night>_sky_conditions.png`): how much the stars
  were dimmed vs clear sky, the clear part of the image, the stars and the detections through the night, with
  the time on partly clouded, clouded sky (where the detections were removed), with too few stars (not searched)
  and without data shaded; and the conditions of every chunk in `<night>_sky_conditions.csv`
- the captured stack, the detected stack (all images covering detected meteors), and the CAPTURED and
  DETECTED thumbnails
- the timelapse, if `timelapse_generate_captured` is set
- the optional products (shower association, KML, flux, observation summary) and the `ECSV` directory
- the platepar, config and mask that were used

The archive goes into `OUTPUT/ArchivedFiles/<night>/` and the `_metadata`/`_imgdata` `.tar.bz2` files, as
on a normal station (`upload_mode` decides which images are archived), and is uploaded if
`monitor_upload` is on.

A report counts as done when the merge and the archive (or the stacks and thumbnails) succeed; the optional
products are only logged if they fail, like in a normal RMS night.

As a rough guide: a 5-hour night of 1080p video (590 files, 3500 image pairs) takes about 7 minutes to
report and up to about 1 GB of RAM.

### Reporting from the command line

```
python -m RMS.MonitorNightReport /data/monitor                 # all nights with new data
python -m RMS.MonitorNightReport /data/monitor --night CAWE01_20261006_213008_000000
python -m RMS.MonitorNightReport /data/monitor --all --no_archive
```

The command line report never uploads. It refuses to run while a monitor is using the output directory;
use the trigger file then.


## Platepar

Every chunk is recalibrated on its stars, starting from the platepar. With `monitor_update_platepar`, the
best recalibrated platepar of each reported night (the most matched stars, then the lowest residual) is saved
as `OUTPUT/latest_<platepar name>` and used for the following files, so slow drifts of the pointing are
followed. The platepar you gave is never overwritten, and if it is newer than the latest one (e.g. you fitted
it again in SkyFit2), it is used instead. "Newer" is the modification time of the file, so `touch` a platepar
copied with `cp -p`, `rsync` or `scp`, which keep the old time. While the automatic calibration has a newly
installed platepar on trial, the report doesn't carry its platepar forward, so the platepar on trial stays in use
until its test on the following data decides whether it is kept.

The automatic calibration judges the platepar in use on the clear chunks of the last half an hour. While its
astrometry is good, this is done every 5 minutes of data and not after every file, as it can take longer than the
detection of a short file; the files in between have the last verdict. A platepar which fails is judged after every file.

With the automatic calibration (`monitor_auto_calibration`), and unless it is turned off with
`monitor_auto_calibration_periodic_refit: false`, the night report also refits the lens distortion of the platepar in use on the recent nights,
as a classic station does: every `auto_calibration_refit_days` days (7 by default) on the newest
`auto_calibration_refit_nights` nights (14 by default) with at least 1 h of clear sky, at least 4 of them. Every
few nights are held out of the fit, and the refit is used only if it meets the quality control of the fit and is
clearly better than the platepar in use on the held-out nights; the files of the night and of the nights not
reported yet then get it. In a dry run (`monitor_auto_calibration_dry_run`) it is only saved as a candidate. It
waits while a platepar is on trial. The report of the fit is saved in the night directory
(`auto_calibration_refit_report.txt`), and the time and the verdict of the last refit are in
`OUTPUT/auto_calibration_state.json` (`periodic_refit`).

A dry run of the automatic calibration (`monitor_auto_calibration_dry_run: true`) never installs a platepar: the
platepars it fits are saved as `OUTPUT/auto_candidate_<platepar name>` and judged as if they were installed, so
its decisions are the ones it would make. The platepar which the files are really processed with is judged on
the same chunks, and the log says which one is which ("the platepar in use ..." or "the saved candidate ..., which
is not used, ..."). While the astrometry of the platepar in use fails (e.g. the camera was moved), the dry run logs
an error ("the dry run is on (monitor_auto_calibration_dry_run: true) and the platepar in use ... FAILS ...; a
candidate platepar which is good was saved to ..., set monitor_auto_calibration_dry_run: false to install it")
when this starts or changes and every 30 minutes while it lasts, and the [status](#live-status-for-external-monitoring)
has the warning `CALIBRATION_DRY_RUN_PLATEPAR_FAILING`. It ends when the platepar in use is good again, when another
platepar is used, or when the dry run is turned off (the automatic calibration then replaces the failing
platepar).

If fewer than half of the chunks of a night could be recalibrated, the report logs a warning ("Only N of M
chunks ... could be recalibrated"): the platepar doesn't fit the data, e.g. the platepar of another camera or
a camera which moved. `.night_reports.json` records the numbers for every night (`recalibration`).


## Failed files

- A file which fails is tried once more after `fail_wait_time` (5 minutes). After the second failure it is
  given up, and stays given up after restarts. The failures are recorded in `OUTPUT/.failed_files.json`.
- The [live status](#live-status-for-external-monitoring) reports the failed and given up files as faults
  for 24 hours after their last failure. After that they are only listed (`failed_files`, `given_up`), so an
  old failure doesn't keep the status at an error.
- Typical causes: a corrupt or truncated file, a video whose name has no time, a file that can't be decoded.
- To process the given up files again (e.g. after fixing a problem), start the monitor once with
  `--retry_failed`.
- A worker which takes longer than `--worker_timeout` (1 hour) is stopped, and the file counts as failed. If
  your files take longer than that (very long recordings, slow machine), raise it.
- A worker killed from outside the monitor, usually by the system when the memory runs out, doesn't count as a
  failure: the file is retried, and given up only after it was killed 5 times. Repeated "was killed" warnings
  mean that `--nproc` is too high for the RAM (with `monitor_live`, plus up to 2 live workers per camera).
- A dark or flat whose size doesn't match the frames fails the file ("The dark is ... px, but the frames are
  ... px"), as it would otherwise silently not be applied.
- `--force` also forgets the failed files.
- If the free space on the output disk falls below `extra_space_gb`, the monitor pauses the processing (it
  doesn't start new files) and runs the cleanup, instead of letting every file fail. It continues when there
  is space again.


## Overflow: when processing can't keep up

The processing should be faster than real time on average; check the logs for how long the files take
(about 40 to 60 s per worker for 30 s of 1080p video, 3.5 to 4 minutes for 10 minutes of 16-bit 512x512
`.vid` data on a modern machine). If it falls behind, the backlog is processed in the order of the files, also
after sunrise, and the night is reported when it's done. Two settings help when that takes too long:

- `monitor_partial_report_time` gives you the products of the night at a fixed time anyway.
- `monitor_night_cutoff_hours` skips the files of a night which were not processed within that many hours
  after sunrise, so a slow night never delays the next one. The files which are being processed at the cutoff
  are finished, and the night is reported with what was processed. Skipped files get a `done.flag` with
  `"skipped": true` in their results directory; delete that directory to process the file later. Note that
  a downtime longer than the cutoff skips the whole backlog of the nights before it.

### Input files on a slow network

The processing reads every input file twice, once for the star extraction and once for the meteor detection.
If the files are on a network share, the network can become the limit instead of the CPU: a 10-minute 512x512
16-bit `.vid` file is about 10 GB, so on a 1 Gb Ethernet link (about 90 MB/s) reading it twice takes almost
4 minutes, and more workers don't make the processing faster. Signs of this are a network link near its
maximum while the CPU is mostly idle, and workers which take much longer each when more of them run.

In that case, set `monitor_staging_dir` to a directory on a local disk. Every worker then copies its file
there, processes the local copy and deletes it, so each file is read over the network only once. Keep in mind:

- Only turn it on when the input files are on a relatively slow network. For files on a local disk it only
  adds a copy of every file.
- The directory needs free space for one input file per worker (`--nproc`) plus 1 GB; if there isn't enough,
  the file is processed where it is and a warning is logged. Use a disk other than the output disk if possible.
- Results, file names and `done.flag` are the same as without it; the copy is only read. The check whether a
  file is still being written and the mask lookup use the original file.
- FF files and FITS directories are always processed where they are.
- The copies of workers which are stopped or killed are deleted when the monitor notices that the worker ended,
  and at the next start of the monitor.

### Reading each file once (matched filter)

When the matched filter replaces the normal detection, every step of it (the background, the search, the
measurement and the verification of the objects) reads the frames again, so a `.vid` file is read about four to
five times. With `mf_buffer_memory` in the `[MatchedFilter]` section (GB per worker), a `.vid` file is instead
read **once**, in segments of as many frames as fit in that memory, and the star extraction, the image pairs and
all steps of the matched filter take the frames from memory:

- A segment is searched as a file of its own. Neighbouring segments share `mf_segment_overlap` frames (512 by
  default, about 16 s at 32 fps, at most half a segment), and an object which crosses from one to the next is found in both and joined.
- The stars of every chunk are extracted once. The sky reference and the log of the sky conditions are updated
  once for the whole file, as without segments.
- The memory is that of the frames as they are read (512x512 16-bit frames are 0.5 MB each, so 4 GB is about
  8000 frames, 4 minutes at 32 fps); a worker needs about that much more memory. Size it for `--nproc` workers.
- A segment without enough stars (`ff_min_stars`) is not searched, as a whole file without them isn't.
- The decisions which depend on the whole file are taken at its end: the pixels which are persistent over the whole
  file, and the clouded sky of the whole file, remove the detections and measurements on them as without segments.
  A segment only knows the file so far, so it may take sky as clouded which the whole file shows as clear; its
  measurements there are then not kept, unlike without segments.
- Every segment measures at most `mf_max_tracks` candidate tracks of its own, so a busy part of a file doesn't take
  the measurements of the rest.
- The search of very slow objects compares every block of frames with blocks a few blocks before and after it,
  so a segment holds at least 7 blocks: a memory too small for 14 (1.75 GB for 512x512 frames) is not used,
  and a short last segment begins earlier.
- 0 (the default) reads the file for every step. Only `.vid` files are read in segments.

### Live processing of growing files

A recorder writes a 10-minute `.vid` file for 10 minutes, and the monitor normally processes it only once it is
complete, so its detections come 10 minutes after the light plus the processing. With `monitor_live` (and
`mf_enable`, `mf_replace_detection`), a `.vid` file which is growing gets a worker right away, which follows the
file as it is written (every frame is read once, from the recorder's file, without a local copy) and publishes the
detections in pieces of `monitor_live_piece_frames` frames, each about a minute after the light of its last frame:

- Every piece has its own results directory next to the one of the file,
  `YYYY/YYYYMM/YYYYMMDD/<file>_f<first frame>`, with the results of a whole file: the CALSTARS and the
  FTPdetectinfo named by the time of the beginning of the piece, `matched_filter_done.json`, the platepar, the
  ECSV files and `platepars_all_recalibrated.json`, which is written last (renamed from a temporary file), then
  `piece_done.json` (the times of the piece and its delay) and `done.flag`.
- An object which crosses the end of a piece is published by the pieces in turn, with one track identity: the
  `links` in `matched_filter_done.json` give the track of every detection (`<file>:<piece>:<n>`), whether it
  continues from the previous piece and whether it continues in the next one. The night report joins the
  pieces of a track into one detection (the night FTPdetectinfo and ECSV count objects, not pieces).
- The results directory of the file has the state of the processing (`live_state.json`); at the end of the file
  its `done.flag` and `live_summary.json`, but no CALSTARS or FTPdetectinfo (those are in the pieces), and with
  the automatic calibration the calibration judged on the stars of the whole file (`calibration/`).
- A file has ended when it hasn't grown for `monitor_live_end_wait` seconds, whether or not a newer file is next to
  it. If it grows again later (e.g. the recording paused for longer), it is continued with new pieces.
- A file being recorded gets its live worker right away, also when all `--nproc` workers are busy, so its first
  pieces don't wait for other files (e.g. for the worker of the previous file, which publishes its last pieces and
  runs the calibration of the file at its end, minutes when the automatic calibration refits). This holds for up
  to 2 live workers of a camera (the file being recorded and the one which ends before it); beyond them, and for a
  file continued live which isn't growing (e.g. one whose recording ended before a restart), a worker has to be
  free as for the other files. A continued file which grows (e.g. the file being recorded when the monitor was
  restarted) counts as a file being recorded. The live workers count as busy workers for the files processed
  whole, which start only while fewer than `--nproc` workers run, after the live workers. Only the newest file of
  a camera has a live worker following the recording (a new file gets one while the previous one ends). The worker
  is stopped if no piece was published in `worker_timeout` seconds.
- After a restart of the monitor (or a failure of the worker), the file is continued after its last published
  piece: no piece is published twice. Files which are complete when they are found are processed whole, as
  without `monitor_live`.
- With `--force`, a file processed live is processed whole again like any other file, into its results directory.
  Its piece directories, `live_state.json`, `live_summary.json` and `calibration/` are **removed** once the whole
  results are complete (its `done.flag` is removed when it starts, so until then the pieces are its results), so
  the night report never sees its detections twice.
- The status (`monitor_status.json`, `processing.live`) has the delay from the light of the last frame of the
  recent pieces to their publication and the processing time per time of the data.


With `monitor_delete_old_data` (on by default), the monitor manages its output directory like RMS manages
its data directory, at startup, after every report, every 12 hours, and when the disk is full. The cleanup
runs independently of the reports, also while a report runs (the night being reported is kept), so the free
space is kept up during long reports:

- Old night directories and archives are deleted by `capt_dirs_to_keep`, `arch_dirs_to_keep`,
  `bz2_files_to_keep` and the quotas, and old logs by `logdays_to_keep`. Nights which were not reported yet
  are kept, unless the quotas need the space.
- If the free space is less than the size of the largest of the last three nights plus `extra_space_gb`,
  whole old nights are deleted, oldest first, but never the latest night. If deleting the old nights couldn't
  free enough space because other data fills the disk, nothing is deleted and a warning is logged.
- The results of the files of deleted nights are reduced to their `done.flag`, which keeps marking the files
  as processed, and the nights are not reported again (also not if a late file of the night arrives). Once
  the recording itself was deleted (by the recording software), its results directory with the `done.flag`
  is deleted too, also for files skipped by the cutoff, so the output directory doesn't keep growing. The
  results of older monitor versions (empty `done.flag`) are deleted the same way once their recording is
  gone. If the input directory can't be found (e.g. an unmounted disk), nothing is deleted.
- `monitor_delete_images_days` deletes the image pairs of reported nights earlier, keeping the products.
  These nights are not reported again either, as a report without the images would replace the products.
- The cleanup uses the RMS data management, which also deletes old `VideoFiles`, `FramesFiles` and
  `TimeFiles` directories in the output directory, so don't put the recordings there.

As a rough guide for the space: image pairs of 1080p 8-bit video take about 1 GB per hour of recording,
512x512 16-bit `.vid` data about 0.6 GB per hour.


## The output directory

```
OUTPUT/
    CapturedFiles/<night>/          image pairs, merged results and products of each night
    ArchivedFiles/<night>/          archive of each night, plus the .tar.bz2 files
    YYYY/YYYYMM/YYYYMMDD/<file>/    results of every input file, with its done.flag
    logs/                           monitor_log_* (main process), monitor_multicam_log_* (multicam),
                                    monitor_<file>_log_* (one per file), report_<night>_log_*, cleanup_log_*
    latest_<platepar name>          best platepar of the latest reported night
    observation.db                  observation summary database (monitor_observation_summary)
    FILES_TO_UPLOAD.inf             upload queue (monitor_upload)
    .night_reports.json             which files of every night were reported, and how
    monitor_status.json             live status of the monitor, see [Live status](#live-status-for-external-monitoring)
    .monitor_status_files.jsonl     processed files of the last day, for the statistics of the status
    sky_conditions_<station>_<date>.csv   sky conditions of every chunk (matched filter, one file per UTC date)
    sky_reference_<station>.npz     clear-sky brightness of the stars (matched filter)
    .failed_files.json              failed and given up files
    .monitor.lock                   lock of the running monitor
    .report_now                     create it to request the reports
```

The night directory also gets `<night>_logs.tar.bz2` with the logs of the night, and a results directory
keeps a backup of an FTPdetectinfo file which is written again (when a file is processed again).

A damaged state file (e.g. after a disk error) is moved aside to `<name>.corrupt`, and the monitor starts
over: the nights are reported again and the failed files are retried.

### Checking on the monitor

- `journalctl -u rms-monitor -f` or the latest `logs/monitor_log_*` shows the files being queued, processed,
  failed and the reports. The log of a single file is in `logs/monitor_<file>_log_*`; errors before the file
  could be opened (e.g. an empty file) are only in the main log.
- After the first nights, check that `latest_<platepar name>` exists and that the reports don't warn about
  the recalibration.
- The monitor reads its config at the start; restart it after changing the config.
- "Processing failed ... giving up" means a file was given up, see [Failed files](#failed-files).
- "pausing the processing until there is space" means the output disk is full.
- "was still being written while it was processed" means the recording paused in the middle of a file, and the
  file is processed again; harmless if rare.
- `.night_reports.json` shows when each night was reported, why (`partial`, `sunrise`, `idle`, `trigger`), and
  which steps failed. The trigger file also retries nights whose report failed.
- `monitor_status.json` sums all of this up in one file, see below.


## Live status for external monitoring

The monitor keeps the live status of every camera in `monitor_status.json` in its output directory, so another
program (e.g. the online monitor of the station) can show what is going on without reading the logs: whether
the input is being recorded, whether the processing keeps up, how the sky is, how the night is going, how
healthy the calibration is, and any faults. In multi-camera mode every camera has its own file.

- It is rewritten every `monitor_status_interval` seconds (60), right after every processed file, and once
  more when the monitor stops (`monitor.state` is then `stopped`).
- It is written to a temporary file which then replaces the old one, so a reader never sees a partly written
  file.
- **If `written_utc` is older than three intervals, the monitor is not running** (it was killed, or hangs). A
  monitor which stops normally says so itself.
- The sky and the night come from the processed data, so they are as old as the processing: about one input
  file length plus the processing time behind the sky (`sky.age_min` says how old they are).
- All times are UTC. Fields which are not known are `null`.
- `schema_version` is increased when fields are changed or removed, not when new ones are added, so a reader
  should ignore the fields it doesn't know.

An example (shortened; the processing statistics and the calibration of the night have more fields):

```json
{
 "schema_version": 1, "camera": "CAWEE1", "station": "CAWEE1",
 "written_utc": "2026-10-11T01:46:00.000000", "interval_s": 60.0, "overall": "ok",
 "monitor": {"state": "running", "nproc": 3, "workers_busy": 2, "workers_this_camera": 1,
             "started_utc": "2026-10-10T23:57:51.000000", "code_version": "18205a99..."},
 "recording": {"state": "not_recording", "newest_file": "dump_6ACAE5CA_02F.vid",
               "minutes_since_last_write": 18.0, "files_tonight": 4},
 "processing": {"progress": {"done_tonight": 4, "in_progress": 1, "queued": 1, "being_written": 1,
                             "percent_done": 66.7},
                "in_progress": [{"file": "dump_6ACAE372_02F", "input": "dump_6ACAE372_02F.vid",
                                 "running_min": 4.2, "expected_min": 11.3, "remaining_min": 7.1,
                                 "expected_done_utc": "2026-10-11T01:43:30.000000"}],
                "queued": 1, "queued_inputs": ["dump_6ACAE5CA_02F.vid"],
                "queue_empty_utc": "2026-10-11T01:45:30.000000", "queue_empty_in_min": 9.1,
                "prediction_basis": "size", "delay_min": 14.5, "file_length_min": 9.96, "not_keeping_up": false,
                "processing_time_min_last_hour": {"n": 4, "min": 2.0, "median": 12.4, "max": 15.2}},
 "sky": {"state": "clouded", "observed_utc": "2026-10-11T01:28:21.556237", "age_min": 17.6,
         "observable": false, "clear_percent": 0.0, "stars": 0,
         "last_hour": {"clear_percent": 0.0, "partly_clouded_percent": 94.8, "clouded_percent": 5.2,
                       "median_dimming_mag": 0.31}},
 "night": {"name": "CAWEE1_20261010_231829_000000", "observed_h": 0.53, "clear_percent": 0.0,
           "partly_clouded_percent": 94.8, "clouded_percent": 5.2, "detections": 9, "removed_by_clouds": 0},
 "calibration": {"status": "unknown", "reason": "Too few chunks on clear sky to judge the calibration",
                 "tonight": {"chunks": 27, "recalibrated": 27, "median_residual_px": 0.058,
                             "median_pointing_shift_px": 0.27}},
 "detector": {"name": "matched_filter", "gpu_configured": "auto", "gpu_used_last_file": true},
 "reports": {"last_night": "CAWEE1_20261009_232009_000000", "last_report_ok": true},
 "disk": {"output_free_gb": 1039.8, "paused_for_space": false},
 "faults": []
}
```

### Fields

| Section | Field | Meaning |
|---|---|---|
| | `overall` | `ok`, `warning` or `error`: the most severe fault (faults of severity `info` don't count). |
| | `written_utc`, `interval_s` | When it was written, and the interval of the writes. |
| `monitor` | `state` | `running`, `paused_disk_full` or `stopped`. |
| | `pid`, `host`, `started_utc`, `code_version` | The monitor process, its start and the git commit of the code. |
| | `nproc`, `workers_busy`, `workers_this_camera` | Worker processes: all, busy, and busy with this camera. With `monitor_live`, `workers_busy` can exceed `nproc`, as the files being recorded get their live workers on top of it (up to 2 per camera). |
| `recording` | `state` | `recording` (the newest input was written in the last 5 minutes), `not_recording` (at night, nothing written for 5 minutes), `daytime`, or `unknown` (the input can't be read). |
| | `newest_file`, `newest_file_written_utc`, `newest_file_size_gb`, `minutes_since_last_write`, `files_tonight` | The newest input and the inputs written tonight, found as the monitor finds them for every input type (a FITS directory counts as one input, written when frames are added; its size is not given). |
| `processing` | `progress` | The files of the night: `done_tonight`, `in_progress`, `queued`, `being_written`, and `percent_done` (done of done, in progress and queued), and `other_nights_open`, the files of other nights which are waiting, running or being written (e.g. a backlog). The files which are not processed yet are put in a night by the time they were last written, which is the end of their recording when they are written live. |
| | `in_progress` | The files being processed: the ID (`file`), the input (`input`, the file name or the name of the FITS directory), `started_utc`, `running_min`, and the prediction `expected_min`, `remaining_min` and `expected_done_utc`. |
| | `queued`, `queued_inputs`, `settling` | Files waiting to be processed (with their inputs, in the order they will be processed) and still being written. |
| | `queue_empty_utc`, `queue_empty_in_min`, `prediction_basis` | When the waiting and running files (of all nights) are predicted to be done (UTC, and in minutes from `written_utc`), see below. `0` when no file is open. `null` when files are open but no file was processed yet, while files wait but the camera is paused for disk space, and after the monitor stopped. |
| | `delay_min` | How long ago the oldest waiting or processed file was recorded; 0 when nothing waits. |
| | `file_length_min`, `waiting_recording_min` | Length of the input files (from the processed ones), and the recording time which waits. |
| | `not_keeping_up` | The delay is more than three file lengths. |
| | `last_done`, `recent_files` | The last processed file, and the latest ones with their outcome, input, size, processing time and length. |
| | `processing_time_min_last_24h`, `processing_time_min_last_hour` | Processing time per file: number, minimum, 10th, 25th, 50th (median), 75th and 90th percentile, maximum, of all files of the last day and hour. |
| | `processing_to_file_length_ratio` | Processing time over the length of the file, the same statistics. Above 1 per worker the processing falls behind. |
| | `files_done_last_24h`, `files_failed_last_24h`, `failed_files`, `given_up` | Processed and failed files of the last day, every file in the record of the failed files (also the given up ones), and the given up ones. The record is kept, so the lists also hold old failures. |
| | `failed_files_recent`, `given_up_recent`, `failed_files_recent_hours` | The failed and the given up files whose last failure was in the last 24 hours (`failed_files_recent_hours`). Only these are faults (`FILE_FAILED`, `FILE_GIVEN_UP`). |
| `sky` | `state` | The sky at the end of the latest processed data: `clear`, `partly_clouded`, `clouded`, `too_few_stars` (not searched), or `no_data` (nothing measured yet, or the latest files were not measured, e.g. with the normal detection). |
| | `observed_utc`, `age_min` | When the sky was observed, and how long ago. |
| | `observable` | At least 80% of the observed time in the last 10 minutes of the data had at least 80% of the image clear. `null` with less than about 3 minutes of data. |
| | `clear_percent`, `dimming_mag`, `stars`, `matched_stars`, `reliable_seen_percent` | The latest chunk: the clear part of the image, how much the stars are dimmed vs clear sky, the stars, and the share of the stars which are reliably seen on clear sky that are seen. Only given when the latest data was searched (otherwise only its stars are known). |
| | `stars`, `stars_utc` | Without the cloud filter of the matched filter (e.g. with the normal detection or FF input) the state of the sky is not measured, but the stars of the latest chunk are given. With the measured sky, they are the stars of the chunk which gave the latest state, at its time. |
| | `last_hour` | The shares of the states and the median dimming in the last hour of the data. |
| `night` | `name`, `start_utc`, `end_utc` | The night (sunset to sunrise). |
| | `observed_h`, `clear_percent`, `partly_clouded_percent`, `clouded_percent`, `too_few_stars_percent` | The night so far, the same numbers as the [sky conditions plot](#what-a-report-produces) of the night report. |
| | `files_processed`, `files_not_searched`, `files_unreadable`, `detections`, `removed_by_clouds` | Files and detections of the night so far (`files_unreadable`: processed files whose results could not be read, they are read again at the next status). The detections are counted in the FTPdetectinfo of every file (the normal detection, or the matched filter when it replaces it). |
| | `matched_filter_detections` | The detections of the matched filter when it runs as a separate pass next to the normal detection. |
| `calibration` | `status`, `reason` | `ok`, `failing`, `degraded` (the camera may have moved) or `unknown` (too few chunks on clear sky to judge), with the reason. |
| | `last_file`, `recent`, `tonight` | For the last file, the latest files with at least 10 chunks on clear sky, and the night: the chunks, how many were recalibrated, the share of the chunks on clear sky which were recalibrated, the median residual of the fit (px), the median number of matched stars, the photometric zero point (mag) and the median difference of the pointing from the reference platepar (px). |
| | `dist_check_threshold_px`, `camera_moved_threshold_px` | The limits of the judgement. |
| | `platepar`, `platepar_utc`, `platepar_from_previous_night` | The platepar which the following files are processed with, selected as by the workers (see [Platepar](#platepar)), and whether it is the best platepar of a previous night. |
| `detector` | `name` | `matched_filter`, `normal_and_matched_filter` or `normal`. |
| | `gpu_configured`, `gpu_used_last_file`, `cloud_filter`, `candidates_dropped_last_file` | The matched filter: GPU setting and use, the cloud filter, and the candidates which were not measured. |
| `reports` | `mode`, `report_running`, `last_night`, `last_report_utc`, `last_report_ok`, `failed_steps`, `recalibration` | The night reports: the latest one which finished, and whether one is running. |
| `disk` | `output_free_gb`, `staging_free_gb`, `paused_for_space`, `last_cleanup_utc` | Free space, and the cleanup. |
| `faults` | `code`, `severity`, `since_utc`, `message` | The faults, the most severe first, see below. |

### Faults

| Code | Severity | When |
|---|---|---|
| `MONITOR_STOPPED` | error | The monitor has stopped. |
| `INPUT_UNREADABLE` | error | The input directory can't be read (e.g. the network share is down). |
| `DISK_LOW` | error | The processing is paused as the output disk is full. |
| `FILE_GIVEN_UP` | error | Files failed too often and are not processed, see [Failed files](#failed-files). Only files whose last failure was in the last 24 hours. |
| `FILE_FAILED` | warning | Files failed in the last 24 hours and will be processed again. |
| `NOT_KEEPING_UP` | warning | The oldest waiting file was recorded more than three file lengths ago. |
| `CALIBRATION_FAILING` | error | Fewer than half of the latest chunks on clear sky could be recalibrated (which requires the stars to match within `dist_check_threshold`, 0.33 px, with at least `min_matched_stars` stars): the platepar doesn't fit. |
| `CAMERA_MOVED` | warning | The pointing differs from the reference platepar by more than 2 px (it normally changes by a fraction of a pixel through the night). |
| `CALIBRATION_DRY_RUN_PLATEPAR_FAILING` | warning | The automatic calibration runs as a dry run (`monitor_auto_calibration_dry_run: true`), which installs nothing, while the platepar in use fails on the latest clear sky (or there is none); the message says whether a candidate which is good was saved and where, see [Platepar](#platepar). |
| `REPORT_FAILED` | error or warning | The latest night report failed, an error if an essential step failed (`merge`, `thumbnails_and_stacks`, `archive`). |
| `GPU_NOT_USED` | warning (info with `mf_gpu: auto`) | The matched filter ran on the CPU. |
| `CANDIDATES_DROPPED` | info | The last file had more candidates than `mf_max_tracks`, the weakest ones were not measured. |
| `STATUS_INCOMPLETE` | warning | Parts of the status could not be made (they are in the log); the rest of the status is still written. |

**Predicting the processing.** The processing time of a file is predicted from the processing time per GB of
the input of the recent files (the last hour if it had at least 3 files, otherwise the last day), so short and
long inputs are both predicted (`prediction_basis: size`; `file` uses the median time per file when the sizes
are not known). A file being processed has its predicted time minus the time it has run left. The scheduling of
the monitor is then run forward: a free worker takes the next waiting file of the camera with the fewest running
files (the next camera in turn when they have as many), so in multi-camera mode the prediction of every camera
accounts for the workers busy with the other cameras. The waiting files of a camera which is paused for disk
space can't get a worker and are left out; a camera without processed files yet is not predicted, its files are
given the median time for the other cameras. Cameras with `monitor_status: false` write no status, but their files
are part of the prediction of the other cameras. The prediction is for
the files known now: while the input is being recorded, new files keep coming. The start of a file comes from
the monotonic clock of the monitor, so the times don't jump when the clock of the system is set.

The processed files of the last day are also kept in `.monitor_status_files.jsonl` in the output directory (one
line per file, with the length of the file once it is known), so the statistics cover the whole last day, also
after a restart. Files being processed when the monitor stops are not processing in its final status; they are
processed again after a restart.

The recording is only reported, never as a fault: it is done by other software, which the monitor doesn't
communicate with, and which may not record on purpose (e.g. on cloudy nights). The calibration is only judged
on the chunks on clear sky (at least 80% of the image clear: the fit uses the stars of the whole image, so a little
cloud doesn't spoil it), as under clouds there are too few stars for any calibration.


## Faint objects: the matched filter

With `mf_enable: true` in the `[MatchedFilter]` section, every file also goes through the matched-filter
detection after the normal detection, which finds moving objects too faint to be seen in single frames. Its
results are kept in a `matched_filter` directory next to the normal results and in the night directory. See
[MatchedFilter.md](MatchedFilter.md).


## Upgrading from the old monitor

Results of the old monitor have an empty `done.flag`. They count as processed, so their files are not
processed again, but they don't belong to a night and get no night reports. Start the new monitor with a new
output directory; to get reports for old data, process it with `--force` into a new output directory.


## What the monitor does not do

These are up to you or other software:

- **Recording**, and **deleting the input files**. The monitor never deletes recordings, so the recording
  software has to remove old files, after they were processed (look for the results directory with a
  `done.flag`, or keep the files longer than the processing can lag behind).
- **Disk space of the input**. The monitor only manages its output directory.
- **Time synchronization**. The night assignment, the cutoff and the reports use the file times and the
  system clock, so keep both the recording and the processing machine on NTP.
- **Calibration files**: making the platepar, mask, dark and flat. Make the first platepar with SkyFit2;
  after that the monitor keeps it up to date.
- **Starting on boot and restarting**: use systemd (see above).
- **Monitoring and alerts**: nothing notifies you if a camera stops recording or files keep failing; watch the
  logs or the reports.
- **The upload server**: the monitor only uploads with the usual RMS upload settings.
- **Multi-station work**: trajectories and coincidences are done by the usual GMN/WMPL tools on the uploaded
  data.
- **Files recorded in daylight** are processed like any other file. Have the recording software stop during the
  day, or use `--start_time`/`monitor_night_cutoff_hours`, if you don't want them.
