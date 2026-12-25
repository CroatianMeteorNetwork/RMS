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


import math
import os


# CALSTARS format version, written into the file header as "Version = N".
# - Files without a Version line (implicit version 1) carry FWHM values inflated by sqrt(2):
#   they were computed as 2.355*sqrt(sigma_x^2 + sigma_y^2), the quadrature sum of the two
#   axis sigmas instead of their RMS mean. Their SNR is the one of the CCD equation, and
#   IntensSum, Ampltd and BgLvl are truncated to integers.
# - Version 2:
#   - FWHM is the standard Gaussian FWHM (2.355*sigma for a circular star). readCALSTARS()
#     normalizes version 1 files to this convention on read.
#   - SNR is the intensity over the noise measured on the background around the star.
#   - IntensSum, Ampltd and BgLvl are rounded to the nearest integer.
#   - IResid, after NSatPx, is the part of the intensity IntensSum leaves out, in 1/256
#     (the first version 2 files do not have the column).
# - Files without a Version line but with a "FWHM = ..." header line, which gives the
#   definition of the column, have the standard FWHM too; the rest is as in version 1.
CALSTARS_VERSION = 2


def writeCALSTARS(star_list, ff_directory, file_name, cam_code, nrows, ncols, chunk_frames=256,
        examined=None):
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
        examined: [int] Number of FF files on which the star extraction finished, with or without stars.
            None by default (not written).

    Return:
        None
    """

    with open(os.path.join(ff_directory, file_name), 'w') as star_file:

        # Write the header
        star_file.write("==========================================================================\n")
        star_file.write("RMS star extractor" + "\n")
        star_file.write("Cal time = FF header time plus 255/(2*framerate_Hz) seconds" + "\n")
        star_file.write("      Y       X IntensSum Ampltd  FWHM  BgLvl   SNR NSatPx IResid" + "\n")
        star_file.write("==========================================================================\n")
        star_file.write("FF folder = " + ff_directory + "\n")
        star_file.write("Cam #   = " + str(cam_code) + "\n")
        star_file.write("Nrows   = " + str(nrows) + "\n")
        star_file.write("Ncols   = " + str(ncols) + "\n")
        star_file.write("Nframes = " + str(chunk_frames) + "\n")
        star_file.write("Nstars  = -1" + "\n")
        star_file.write("Version = {:d}".format(CALSTARS_VERSION) + "\n")

        # Older readers skip a fixed 11 lines and parse the rest of the header as data, so the lines after
        #   Nstars must have fewer than 4 fields and must not contain "FF"
        if examined is not None:
            star_file.write("Nexamined = {:d}".format(examined) + "\n")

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
            #   IResid(8)
            # IntensSum stays the intensity rounded to an integer so older readers still parse the
            #   file, and IResid carries the signed residual in 1/256 units (like the AVERESID plane of
            #   the FF files), so the 8.8 fixed-point intensity is 256*IntensSum + IResid. Rounding to an
            #   integer alone quantizes faint stars, whose sums are only ~10-30, into 0.05-0.1 mag steps
            # Input star_data: (y, x, intensity, amplitude, fwhm, background, snr, saturated_count)
            # where intensity=IntensSum (integrated), amplitude=Ampltd (peak)
            for y, x, intensity, amplitude, fwhm, background, snr, saturated_count in list(star_data):

                # Split the 8.8 fixed-point intensity into the legacy integer and the sub-unit
                #   residual the same way as the FF avepixel planes, so the residual stays in
                #   [-128, 127] and a read-write round trip reproduces both columns exactly
                intens_q = int(round(256*intensity))
                intens_sum = (intens_q + 128) >> 8
                intens_resid = intens_q - 256*intens_sum

                # Limit the saturation count to 999999
                if saturated_count > 999999:
                    saturated_count = 999999

                # Limit the SNR to 99.99
                if snr > 99.99:
                    snr = 99.99

                star_file.write("{:7.2f} {:7.2f} {:9d} {:6d} {:5.2f} {:6d} {:5.2f} {:6d} {:6d}".format(
                    round(y, 2), round(x, 2),
                    intens_sum, int(round(amplitude)), fwhm, int(round(background)),
                    snr, int(saturated_count), intens_resid) + "\n")

        # Write the end separator
        star_file.write("##########################################################################\n")



def isStarlessCALSTARS(file_path, file_name, ff_count):
    """ Check if a CALSTARS file shows that all FF files of the night were examined and have no stars.

    Extracting the stars again would give the same result. An empty file alone does not show this, as
    the FF files on which the extraction failed, or whose worker was killed, are not in it either. False is
    returned for files without the number of examined FF files and for files cut short.

    Arguments:
        file_path: [str] Path to the directory where the CALSTARS file is located.
        file_name: [str] Name of the CALSTARS file.
        ff_count: [int] Number of FF files of the night.

    Return:
        [bool] True if the file is complete, has no stars, and at least ff_count FF files were examined.
    """

    calstars_path = os.path.join(file_path, file_name)

    if not os.path.isfile(calstars_path):
        return False

    with open(calstars_path) as star_file:
        lines = [line.strip() for line in star_file if line.strip()]

    # The end separator is written last
    if (not lines) or (not lines[-1].startswith("###")):
        return False

    examined = None
    for line in lines:
        if line.startswith("Nexamined"):
            try:
                examined = int(line.split('=')[-1])
            except ValueError:
                pass
            break

    if (examined is None) or (examined < ff_count):
        return False

    star_list, _ = readCALSTARS(file_path, file_name)

    return not any(len(star_data) for _, star_data in star_list)



def readCALSTARS(file_path, file_name, chunk_frames=256):
    """ Reads a list of detected stars from a CAMS CALSTARS format. 

    Arguments:
        file_path: [str] Path to the directory where the CALSTARS file is located.
        file_name: [str] Name of the CALSTARS file.

    Keyword arguments:
        chunk_frames: [int] Number of frames in the FF file or frame chunk. Default is 256.
            Will be overwritten by a number in the CALSTARS file if present.

    Return:
        star_list, chunk_frames:
            - star_list [list] a list of star data, entries:
                ff_name, star_data
                star_data entries:
                    x, y, bg_level, level, fwhm
            - chunk_frames [int] Number of frames in the FF file or frame chunk.

    Note:
        The FWHM values are always returned in the standard convention (2.355*sigma for a
        circular star), regardless of the file version. Version 1 files (no "Version" header
        line) store FWHM inflated by sqrt(2) and are normalized on read; the -1.0 sentinel
        (no FWHM available) is left untouched.
    """

    
    calstars_path = os.path.join(file_path, file_name)

    # Check if the CALSTARS file exits
    if not os.path.isfile(calstars_path):
        print('The CALSTARS file: {:s} does not exist!'.format(calstars_path))
        return False

    # Open the CALSTARS file for reading
    with open(calstars_path) as star_file:

        calibrationstars_list = []

        # Files without a Version header line are implicitly version 1 (FWHM inflated by
        # sqrt(2), normalized below)
        version = 1

        # The header fields follow the title, which is between the first two separator lines, and
        # end at the next separator. Their number depends on the optional lines, so the end is
        # found by that separator instead of by a fixed number of lines
        all_lines = star_file.readlines()
        separators = [i for i, line in enumerate(all_lines) if ("===" in line) or ("###" in line)]
        body_start = separators[2] if len(separators) > 2 else len(all_lines)

        # A header line with the definition of the FWHM column marks the standard FWHM in files
        # without a Version line
        fwhm_standard = False
        for line in all_lines[:body_start]:

            # Read the number of frames if given (Nframes = ...)
            if line.startswith("Nframes"):
                try:
                    chunk_frames = int(line.split('=')[-1])
                except ValueError:
                    pass

            # Read the format version if given (Version = ...)
            elif line.startswith("Version"):
                try:
                    version = int(line.split('=')[-1])
                except ValueError:
                    pass

            elif line.startswith("FWHM"):
                fwhm_standard = True

        if version >= 2:
            fwhm_standard = True

        ff_name = ''
        star_data = []
        skip_lines = 0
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

            # Read FWHM if given
            if len(line) >= 5:
                fwhm = float(line[4])

                # Normalize version 1 FWHM values (quadrature sum of axis sigmas) to the
                # standard convention, leaving the -1.0 "not available" sentinel untouched
                if (not fwhm_standard) and (fwhm > 0):
                    fwhm = fwhm/math.sqrt(2)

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

            # Add the sub-unit intensity residual if given (newer files append it after NSatPx, in
            #   1/256 units)
            if len(line) >= 9:
                try:
                    level = level + int(line[8])/256.0
                except ValueError:
                    pass

            # Save star data
            star_data.append([y, x, level, amplitude, fwhm, background, snr, saturated_count])

    
    return calibrationstars_list, chunk_frames