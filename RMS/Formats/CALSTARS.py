# RPi Meteor Station
# Copyright (C) 2016  Denis Vida
# 
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# 
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
# 
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.


import os
import math

from RMS.Formats.FFfile import validFFName


# The version of the S/N of the stars written by writeCALSTARS when the noise of the night is given: the S/N against
#   the sky (the intensity over the noise the star extractor's intensity has on empty sky). Files without the SNR
#   header line have the S/N of the CCD equation (Image.signalToNoise) on the counts of the average image, which
#   is several times lower and capped at SNR_CAP_V1
SNR_VERSION = 2

# The caps of the written S/N: 99.99 for the S/N of the CCD equation, 999.9 for the S/N against the sky
SNR_CAP_V1 = 99.99
SNR_CAP_V2 = 999.9


def writeCALSTARS(star_list, ff_directory, file_name, cam_code, nrows, ncols, chunk_frames=256, fps=None,
        snr_noise=None):
    """ Writes the star list into the CAMS CALSTARS format.

    Arguments:
        star_list: [list] a list of star data, entries:
            ff_name, star_data
            star_data entries:
                x, y, bg_level, level
        ff_directory: [str] path to the directory in which the file will be written
        file_name: [str] file name in which the data will be written
        cam_code: [str] camera code
        nrows: [int] number of rows in the image
        ncols: [int] number of columns in the image

    Keyword arguments:
        chunk_frames: [int] Number of frames in the FF file or frame chunk. Default is 256.
        fps: [float] Frames per second used to time the frame chunk. When given, it is written to the
            header (FPS field) so the time can be reconstructed without relying on a possibly-wrong config
            fps. For inputs with real per-frame timestamps (e.g. .vid) give the measured fps from the image
            handle, not the nominal config value. None by default (not written).
        snr_noise: [dict] If given, the S/N of the stars is the S/N against the sky (version SNR_VERSION):
            'noise_factor' (the noise factor of the star extractor of the night) and 'flux_floor' (the relative
            flux scatter of the extractor and the flat of the night, for the magnitude errors; both from
            ExtractStars.measureNightSkyNoise), written
            in the SNR and Floor header lines, and the S/N with one decimal (capped at SNR_CAP_V2). None by
            default: the S/N of the CCD equation (capped at SNR_CAP_V1), no header lines.

    Return:
        None
    """

    with open(os.path.join(ff_directory, file_name), 'w') as star_file:

        # Write the header. The middle (calibration) time of a chunk is reconstructed by the reader as
        #   "FF header time + Nframes/(2*FPS)" seconds, so Nframes and FPS below must describe the chunk.
        star_file.write("==========================================================================\n")
        star_file.write("RMS star extractor" + "\n")
        star_file.write("Cal time = FF header time plus Nframes/(2*FPS) seconds" + "\n")
        star_file.write("      Y       X IntensSum Ampltd  FWHM  BgLvl   SNR NSatPx" + "\n")
        star_file.write("==========================================================================\n")
        star_file.write("FF folder = " + ff_directory + "\n")
        star_file.write("Cam #   = " + str(cam_code) + "\n")
        star_file.write("Nrows   = " + str(nrows) + "\n")
        star_file.write("Ncols   = " + str(ncols) + "\n")
        star_file.write("Nframes = " + str(chunk_frames) + "\n")
        # The definition of the FWHM column: 2.355 times the mean (quadratic) sigma of the two axes of the
        #   fitted Gaussian. Older files, without this line, have 2.355*sqrt(sigma_x^2 + sigma_y^2), larger by
        #   sqrt(2) for a round star
        star_file.write("FWHM    = 2.355*sqrt((sigma_x^2 + sigma_y^2)/2)\n")
        if fps is not None:
            star_file.write("FPS     = {:.6f}\n".format(fps))

        # The definition of the S/N column: against the sky, with the noise factor of the night, and the flux
        #   floor for the magnitude errors. Older files, without these lines, have the S/N of the CCD equation
        if snr_noise is not None:
            star_file.write("SNR     = I/(c*sig_sky*sqrt(pi*(3*sigma)^2)), c = {:.3f}, version {:d}\n".format(
                snr_noise['noise_factor'], SNR_VERSION))
            star_file.write("Floor   = {:.4f}\n".format(snr_noise['flux_floor']))
        star_file.write("Nstars  = -1" + "\n")

        # Write all stars in the CALSTARS file
        for star in star_list:

            # Skip empty star lists
            if len(star) < 2:
                continue

            # Unpack star data
            ff_name, star_data = star

            # Write star header per image
            star_file.write("==========================================================================\n")
            star_file.write(ff_name + "\n")
            star_file.write("Star area dim = -1" + "\n")
            star_file.write("Integ pixels  = -1" + "\n")

            # Write every star to file
            # CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
            # Input star_data: (y, x, intensity, amplitude, fwhm, background, snr, saturated_count)
            # where intensity=IntensSum (integrated), amplitude=Ampltd (peak)
            for y, x, intensity, amplitude, fwhm, background, snr, saturated_count in list(star_data):

                # Limit the saturation count to 999999
                if saturated_count > 999999:
                    saturated_count = 999999

                # Limit the SNR to its cap, written with one decimal against the sky and two otherwise (the same
                #   column width)
                if snr_noise is not None:
                    snr_str = "{:5.1f}".format(min(snr, SNR_CAP_V2))
                else:
                    snr_str = "{:5.2f}".format(min(snr, SNR_CAP_V1))

                star_file.write("{:7.2f} {:7.2f} {:9d} {:6d} {:5.2f} {:6d} {:s} {:6d}".format(
                    round(y, 2), round(x, 2),
                    int(intensity), int(amplitude), fwhm, int(background), snr_str, int(saturated_count)) + "\n")

        # Write the end separator
        star_file.write("##########################################################################\n")



def readCALSTARSSNRInfo(file_path, file_name):
    """ Read which S/N a CALSTARS file has, from its header.

    Arguments:
        file_path: [str] Path to the directory where the CALSTARS file is located.
        file_name: [str] Name of the CALSTARS file.

    Return:
        [dict] 'version' (1: the S/N of the CCD equation of older files, capped at SNR_CAP_V1; 2: the S/N against
            the sky, capped at SNR_CAP_V2), 'noise_factor' and 'flux_floor' (None for version 1), 'snr_cap'.
            None if the file can't be read.
    """

    # No file, no information
    calstars_path = os.path.join(file_path, file_name)
    if not os.path.isfile(calstars_path):
        return None

    # The older version unless the header says otherwise
    info = {'version': 1, 'noise_factor': None, 'flux_floor': None, 'snr_cap': SNR_CAP_V1}

    with open(calstars_path) as star_file:
        for line in star_file:

            # The header ends at the first FF block
            if validFFName(line.strip()):
                break

            # The definition of the S/N against the sky, with its noise factor and version
            if line.startswith("SNR"):
                try:
                    fields = line.split('=', 1)[1].split(',')
                    info['noise_factor'] = float(fields[1].split('=')[1])
                    info['version'] = int(fields[2].split()[-1])
                except (ValueError, IndexError):
                    info['version'] = SNR_VERSION
                info['snr_cap'] = SNR_CAP_V2

            # The flux floor of the night
            elif line.startswith("Floor"):
                try:
                    info['flux_floor'] = float(line.split('=')[1])
                except (ValueError, IndexError):
                    info['flux_floor'] = None

    return info



def readCALSTARS(file_path, file_name, chunk_frames=256, return_fps=False):
    """ Reads a list of detected stars from a CAMS CALSTARS format.

    Arguments:
        file_path: [str] Path to the directory where the CALSTARS file is located.
        file_name: [str] Name of the CALSTARS file.

    Keyword arguments:
        chunk_frames: [int] Number of frames in the FF file or frame chunk. Default is 256.
            Will be overwritten by a number in the CALSTARS file if present.
        return_fps: [bool] If True, also return the FPS read from the header (None if absent). The return
            becomes a 3-tuple (star_list, chunk_frames, fps). False by default for backward compatibility.

    Return:
        star_list, chunk_frames(, fps):
            - star_list [list] a list of star data, entries:
                ff_name, star_data
                star_data entries:
                    x, y, bg_level, level, fwhm
            - chunk_frames [int] Number of frames in the FF file or frame chunk.
            - fps [float or None] Frames per second from the header, or None if not present. Only returned
                when return_fps is True.
    """

    calstars_path = os.path.join(file_path, file_name)

    # Check if the CALSTARS file exits
    if not os.path.isfile(calstars_path):
        print('The CALSTARS file: {:s} does not exist!'.format(calstars_path))
        return False

    # Open the CALSTARS file for reading
    with open(calstars_path) as star_file:

        calibrationstars_list = []

        ff_name = ''
        star_data = []
        skip_lines = 0
        fps = None

        all_lines = star_file.readlines()

        # Find the first FF-block line; everything before it is the header. Detecting the body this way
        #   (instead of skipping a fixed number of lines) is robust to optional header fields like FPS, and
        #   does not mistake header text (e.g. "FF folder = ...") for an FF file name (validFFName rejects it).
        body_start = len(all_lines)
        for i, line in enumerate(all_lines):
            if validFFName(line.strip()):
                body_start = i
                break

        # Read Nframes and FPS from the header. These set the chunk timing, reconstructed downstream as
        #   "FF header time + Nframes/(2*FPS)", so a wrong frame count or fps shifts the assigned star time.
        #   The FWHM of older files, without the line of its definition (see writeCALSTARS), is larger by
        #   sqrt(2), and it is divided by sqrt(2) so all files give the same quantity. Files with a
        #   "Version = N" header line, N of 2 or more, have the FWHM of a round star as well
        fwhm_factor = 1.0/math.sqrt(2)
        for line in all_lines[:body_start]:
            if line.startswith("FWHM"):
                fwhm_factor = 1.0
            if line.startswith("Version"):
                try:
                    if int(line.split('=')[-1]) >= 2:
                        fwhm_factor = 1.0
                except (ValueError, IndexError):
                    pass
            if "Nframes" in line:
                try:
                    chunk_frames = int(line.split('=')[-1])
                except (ValueError, IndexError):
                    pass
            elif line.lstrip().upper().startswith("FPS"):
                try:
                    fps = float(line.split('=')[-1])
                except (ValueError, IndexError):
                    fps = None

        for line in all_lines[body_start:]:

            # Skip lines if necessary
            if skip_lines > 0:
                skip_lines -= 1
                continue

            # Check for end of star entry
            if (("===" in line) or ("###" in line)) and len(ff_name):

                # Add the star list to the main list
                calibrationstars_list.append([ff_name, star_data])

                # Reset the star list
                star_data = []
                
                continue

            # Remove newline
            line = line.replace('\n', '').replace('\r', '')

            if 'FF' in line:
                ff_name = line
                skip_lines = 2
                continue

            # Split the line
            line = line.split()

            if len(line) < 4:
                continue

            try:
                float(line[0])
                float(line[1])
                int(line[2])
                int(line[3])

            except:
                continue

            # Read the star data
            y, x, level, amplitude = float(line[0]), float(line[1]), int(line[2]), int(line[3])

            # Read FWHM if given (-1 if it was not measured)
            if len(line) >= 5:
                fwhm = float(line[4])
                if fwhm > 0:
                    fwhm *= fwhm_factor
            else:
                fwhm = -1.0

            # Read the background level
            if len(line) >= 6:
                background = int(line[5])
            else:
                background = -1

            # Read the SNR
            if len(line) >= 7:
                snr = float(line[6])
            else:
                snr = -1.0

            # Read the number of saturated pixels
            if len(line) >= 8:
                saturated_count = int(line[7])
            else:
                saturated_count = -1

            # Save star data
            star_data.append([y, x, level, amplitude, fwhm, background, snr, saturated_count])


    if return_fps:
        return calibrationstars_list, chunk_frames, fps

    return calibrationstars_list, chunk_frames
