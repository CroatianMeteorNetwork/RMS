""" Writing meteor point observations in the GDEF ECSV standard.

This produces the same point-observation ECSV format that SkyFit2 and ASTRA read/write
(see Utils/SkyFit2.py saveECSV and Utils/Astra.py loadECSV), so RMS output can be consumed
directly by the ASTRA refinement pipeline.
"""

from __future__ import print_function, division, absolute_import

import math
import os

import numpy as np

try:
    from RMS.Routines.SkyNoise import snrMagnitudeError, FLUX_FLOOR_FRAME
except ImportError:
    FLUX_FLOOR_FRAME = 0.11
    _MAG_PER_RELATIVE_FLUX = 2.5/math.log(10)

    def snrMagnitudeError(snr_bg, flux_floor=FLUX_FLOOR_FRAME, systematic=0.0, shot_gain=0.0, intens=None):
        """ 1 sigma magnitude error from background-limited S/N, flux floor, optional shot noise, and
            systematic zero-point scatter in quadrature (fallback matching RMS.Routines.SkyNoise). """

        if (snr_bg is None) or (not np.isfinite(snr_bg)) or (float(snr_bg) <= 0):
            return float('nan')

        snr_val = float(snr_bg)
        if (intens is not None) and (shot_gain > 0) and np.isfinite(intens) and (float(intens) > 0):
            intens_val = float(intens)
            noise_bg = intens_val/snr_val
            snr_tot = intens_val/math.sqrt(noise_bg**2 + float(shot_gain)*intens_val + (float(flux_floor)*intens_val)**2)
        else:
            snr_tot = 1.0/math.sqrt((1.0/snr_val)**2 + float(flux_floor)**2)

        mag_err_random = _MAG_PER_RELATIVE_FLUX/snr_tot
        return math.sqrt(mag_err_random**2 + float(systematic)**2)


# Datetime format used in the data rows (microsecond precision). ASTRA's reader parses this exact format.
ECSV_DATETIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%f"


def writeECSV(dir_path, file_name, station_id, platepar, picks, mag_band_string='V', n_stars=0,
    image_file='', isodate_start_obs='', flux_floor=FLUX_FLOOR_FRAME, shot_gain=0.0,
    snr_definition=None):
    """ Write a list of calibrated meteor picks into a GDEF ECSV file.

    Arguments:
        dir_path: [str] Directory where the file will be written.
        file_name: [str] Name of the ECSV file.
        station_id: [str] Station/camera code.
        platepar: [Platepar instance] Used for the meta header (station location, FOV pointing/size,
            resolution) and the photometric magnitude uncertainty (mag_lev_stddev).
        picks: [list] A list of per-pick dicts with the keys:
            datetime [datetime] - UTC time of the pick (full microsecond precision),
            ra, dec, azim, alt [float] - calibrated celestial/horizontal coordinates (deg),
            x, y [float] - image coordinates (pix),
            intensity [float] - integrated (background-subtracted) pixel value,
            background [float] - background pixel value,
            saturated [bool] - whether the centroid contains saturated pixels,
            mag [float] - apparent magnitude,
            snr [float] - signal-to-noise ratio.
            Picks with NaN x/y coordinates are skipped.

    Keyword arguments:
        mag_band_string: [str] Photometric band of the star catalogue. 'V' by default.
        n_stars: [int] Number of stars used in the astrometric calibration. 0 by default.
        image_file: [str] Name of the original image/video (e.g. the FF file name). Empty by default.
        isodate_start_obs: [str] ISO date/time of the start of the observation. Empty by default.
        flux_floor: [float] Per-frame relative flux scatter floor that does not average down with sky noise
            (scintillation). FLUX_FLOOR_FRAME (0.11) by default.
        shot_gain: [float] Optional source photon-noise variance per unit of intensity (ADU^2/ADU). 0.0 by
            default.
        snr_definition: [str or None] Optional metadata tag describing the SNR column (e.g.
            'background_limited' or 'ccd_equation'). Omitted from metadata when None (default).

    Return:
        [str] Full path to the written ECSV file.
    """

    # Reuse the existing astrometry helpers for the FOV pointing and size meta fields
    from RMS.Astrometry.ApplyAstrometry import computeFOVSize, rotationWrtHorizon
    from RMS.Astrometry.Conversions import trueRaDec2ApparentAltAz

    # Compute the alt/az pointing of the FOV centre (topocentric, i.e. without refraction)
    azim_centre, elev_centre = trueRaDec2ApparentAltAz(platepar.RA_d, platepar.dec_d, platepar.JD,
        platepar.lat, platepar.lon, refraction=False)

    # Compute the FOV size
    fov_horiz, fov_vert = computeFOVSize(platepar)

    # Assemble the meta header (order preserved, written as an ordered map)
    meta_dict = {
        'obs_latitude': platepar.lat,                  # Decimal signed latitude (-90 S to +90 N)
        'obs_longitude': platepar.lon,                 # Decimal signed longitude (-180 W to +180 E)
        'obs_elevation': platepar.elev,                # Altitude in metres above MSL. Note not WGS84
        'origin': 'RMS',                               # The software which produced the data file
        'camera_id': station_id,                       # The code name of the camera
        'cx': platepar.X_res,                          # Horizontal camera resolution in pixels
        'cy': platepar.Y_res,                          # Vertical camera resolution in pixels
        'photometric_band': mag_band_string,           # The photometric band of the star catalogue
        'image_file': image_file,                      # The name of the original image or video
        'isodate_start_obs': isodate_start_obs,        # The date and time of the start of the observation
        'astrometry_number_stars': n_stars,            # Number of stars used in the astrometric calibration
        'astrometry_aberration': bool(getattr(platepar, 'aberration', False)),  # Whether annual aberration was modelled in the astrometric calibration
        'mag_label': 'mag_data',                       # The label of the Magnitude column
        'no_frags': 1,                                 # The number of meteoroid fragments
        'obs_az': azim_centre,                         # Azimuth of the FOV centre (deg, North=0, E positive)
        'obs_ev': elev_centre,                         # Elevation of the FOV centre (deg, Horizon=0, Zenith=90)
        'obs_rot': rotationWrtHorizon(platepar),       # Rotation of the FOV from horizontal (deg, CW positive)
        'fov_horiz': fov_horiz,                        # Horizontal extent of the FOV (deg)
        'fov_vert': fov_vert,                          # Vertical extent of the FOV (deg)
    }
    if snr_definition is not None:
        meta_dict['snr_definition'] = snr_definition   # Definition of the reported SNR column

    # Write the fixed ECSV header
    out_str = """# %ECSV 0.9
# ---
# datatype:
# - {name: datetime, datatype: string}
# - {name: ra, unit: deg, datatype: float64}
# - {name: dec, unit: deg, datatype: float64}
# - {name: azimuth, datatype: float64}
# - {name: altitude, datatype: float64}
# - {name: x_image, unit: pix, datatype: float64}
# - {name: y_image, unit: pix, datatype: float64}
# - {name: integrated_pixel_value, datatype: int64}
# - {name: background_pixel_value, datatype: int64}
# - {name: saturated_pixels, datatype: bool}
# - {name: mag_data, datatype: float64}
# - {name: err_minus_mag, datatype: float64}
# - {name: err_plus_mag, datatype: float64}
# - {name: snr, datatype: float64}
# delimiter: ','
# meta: !!omap
"""

    # Add the meta information
    for key in meta_dict:

        value = meta_dict[key]

        if isinstance(value, str):
            value_str = "'{:s}'".format(value)
        else:
            value_str = str(value)

        out_str += "# - {" + "{:s}: {:s}".format(key, value_str) + "}\n"

    out_str += "# schema: astropy-2.0\n"
    out_str += "datetime,ra,dec,azimuth,altitude,x_image,y_image,integrated_pixel_value," \
        "background_pixel_value,saturated_pixels,mag_data,err_minus_mag,err_plus_mag,snr\n"

    # Add the data rows
    for pick in picks:

        # Skip picks without a valid centroid
        if np.isnan(pick['x']) or np.isnan(pick['y']):
            continue

        # Read the SNR and compute the magnitude uncertainty from S/N_tot (sky noise, relative flux floor,
        #   optional source shot noise, and photometric zero-point scatter in quadrature)
        sys_err = float(platepar.mag_lev_stddev) if (platepar.mag_lev_stddev is not None) \
            and np.isfinite(platepar.mag_lev_stddev) else 0.0
        snr = pick['snr']
        if (snr is None) or (not np.isfinite(snr)) or (snr <= 0):

            # If the SNR is unusable, report 0 and only the systematic magnitude error
            snr = 0.0
            mag_err_total = sys_err

        else:

            # Multi-frame picks average down per-frame scintillation and shot noise
            n_frames_raw = pick.get('n_frames', 1.0)
            if (n_frames_raw is None) or (not np.isfinite(n_frames_raw)) or (float(n_frames_raw) < 1.0):
                n_frames = 1.0
            else:
                n_frames = float(n_frames_raw)
            pick_floor = max(float(flux_floor), 0.0)/math.sqrt(n_frames)
            pick_shot = max(float(shot_gain), 0.0)/n_frames
            mag_err_total = snrMagnitudeError(snr, flux_floor=pick_floor,
                systematic=sys_err, shot_gain=pick_shot, intens=pick.get('intensity'))

        entry = [
            pick['datetime'].strftime(ECSV_DATETIME_FORMAT),
            "{:10.6f}".format(pick['ra']), "{:+10.6f}".format(pick['dec']),
            "{:10.6f}".format(pick['azim']), "{:+10.6f}".format(pick['alt']),
            "{:9.3f}".format(pick['x']), "{:9.3f}".format(pick['y']),
            "{:10d}".format(int(pick['intensity'])),
            "{:10d}".format(int(pick['background'])),
            "{:5s}".format(str(bool(pick['saturated']))),
            "{:+7.2f}".format(pick['mag']), "{:+6.2f}".format(-mag_err_total), "{:+6.2f}".format(mag_err_total),
            "{:10.2f}".format(snr),
        ]

        out_str += ",".join(entry) + "\n"

    # Write the file to disk
    ecsv_file_path = os.path.join(dir_path, file_name)
    with open(ecsv_file_path, 'w') as f:
        f.write(out_str)

    return ecsv_file_path
