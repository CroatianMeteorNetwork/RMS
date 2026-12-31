""" Perform star extraction and meteor detection on a given folder, archive detections, upload to server. """


from __future__ import print_function, division, absolute_import


import os
import errno
import glob
import json
import collections
import argparse
import random
import shutil
from datetime import timedelta

from RMS.ArchiveDetections import archiveDetections, archiveFieldsums, archiveFrameTimelapse
# from RMS.Astrometry.ApplyAstrometry import applyAstrometryFTPdetectinfo
from RMS.Astrometry.ApplyRecalibrate import recalibrateIndividualFFsAndApplyAstrometry
from RMS.Astrometry.CheckFit import autoCheckFit
import RMS.ConfigReader as cr
from RMS.DownloadPlatepar import downloadNewPlatepar
from RMS.DetectStarsAndMeteors import completeDetections, detectStarsAndMeteorsDirectory, saveDetections
from RMS.Formats.CAL import writeCAL
from RMS.Formats.FFfile import validFFName
from RMS.Formats.FTPdetectinfo import readFTPdetectinfo, writeFTPdetectinfo
from RMS.Formats.Platepar import Platepar
from RMS.Formats import CALSTARS
from RMS.Logger import LoggingManager, getLogger
from RMS.MLFilter import filterFTPdetectinfoML
from RMS.UploadManager import UploadManager
from RMS.Routines.Image import saveImage
from RMS.Routines.MaskImage import loadMask
from Utils.CalibrationReport import generateCalibrationReport
from Utils.Flux import prepareFluxFiles
from Utils.FOVKML import fovKML
from Utils.GenerateTimelapse import generateTimelapse, generateTimelapseFromFrameBlocks, listImageBlocksBefore, findLastNightFrameInWindow
from RMS.CaptureModeSwitcher import lastNightToDaySwitch
from Utils.MakeFlat import makeFlat
from Utils.PlotFieldsums import plotFieldsums
from Utils.RMS2UFO import FTPdetectinfo2UFOOrbitInput
from Utils.ShowerAssociation import showerAssociation
from Utils.PlotTimeIntervals import plotFFTimeIntervals
from RMS.Formats.ObservationSummary import addObsParam, getObservationSummaryDict, saveObservationSummaryDict, \
    startObservationSummaryReport
from RMS.Formats.ObservationSummary import serialize, finalizeObservationSummary
from RMS.Formats.ObservationSummary import OBSERVATION_SUMMARY_NAME_JSON, \
    OBSERVATION_SUMMARY_WORKING_NAME_JSON
from Utils.AuditConfig import compareConfigs
from RMS.Misc import RmsDateTime, tarWithProgress, getRMSStyleFileName, setMultiprocessingStartMethod, \
    disableGitPrompts
from RMS.RunExternalScript import runExternalScript

# Get the logger from the main module
log = getLogger("rmslogger")



def getPlatepar(config, night_data_dir):
    """ Downloads a new platepar from the server or uses an existing one.
    
    Arguments:  
        Config: [Config instance]  
        night_data_dir: [str] Full path to the data directory.  

    Return:  
        platepar, platepar_path, platepar_fmt  
    """


    # Download a new platepar from the server, if present  
    downloadNewPlatepar(config)


    # Construct path to the platepar in the night directory
    platepar_night_dir_path = os.path.join(night_data_dir, config.platepar_name)

    # Load the default platepar from the RMS if it is available
    platepar = None
    platepar_fmt = None
    platepar_path = os.path.join(config.config_file_path, config.platepar_name)
    if os.path.exists(platepar_path):
        platepar = Platepar()
        platepar_fmt = platepar.read(platepar_path, use_flat=config.use_flat)

        log.info('Loaded platepar from RMS directory: ' + platepar_path)


    # Otherwise, try to find the platepar in the data directory
    elif os.path.exists(platepar_night_dir_path):

        platepar_path = platepar_night_dir_path

        platepar = Platepar()
        platepar_fmt = platepar.read(platepar_path, use_flat=config.use_flat)

        log.info('Loaded platepar from night directory: ' + platepar_path)

    else:

        log.info('No platepar file found!')


    # Make sure that the station code from the config and the platepar match
    if platepar is not None:
        if platepar.station_code is not None:
            if config.stationID != platepar.station_code:

                # If they don't match, don't use this platepar
                log.warning("The station code in the platepar ({:s}) doesn't match the station code in the config "
                    "file ({:s})! Not using the platepar...".format(str(platepar.station_code),
                    str(config.stationID)))

                platepar = None
                platepar_fmt = None

            else:

                # Update the geo location in the platepar using values in the config file
                platepar.lat = config.latitude
                platepar.lon = config.longitude
                platepar.elev = config.elevation

        
    # Make sure the config and the platepar FOV are within a factor of two
    if platepar is not None:
        if (platepar.fov_h is not None) and (platepar.fov_v is not None):
            
            # Calculate the diagonal FOV for both the platepar and the config
            pp_fov_diag = (platepar.fov_h**2 + platepar.fov_v**2)**0.5
            config_fov_diag = (config.fov_w**2 + config.fov_h**2)**0.5

            # Compute the ratio of the FOVs
            fov_ratio = pp_fov_diag/config_fov_diag

            # If the ratio is smaller than 0.5 or greater than 2, don't use this platepar
            if (fov_ratio < 0.5) or (fov_ratio > 2):
                    
                # If they don't match, don't use this platepar
                log.warning("The FOV in the platepar ({:.1f} x {:.1f} deg) is not within a factor of 2 of the FOV in "
                    "the config file ({:.1f} x {:.1f} deg)! Not using the platepar...".format(platepar.fov_h,
                    platepar.fov_v, config.fov_w, config.fov_h))

                platepar = None
                platepar_fmt = None


    # Make sure the image resolution matches
    if platepar is not None:
        if (int(config.width) != int(platepar.X_res)) or (int(config.height) != int(platepar.Y_res)):

            # If they don't match, don't use this platepar
            log.warning("The image resolution in the config file ({:d}x{:d}) and the platepar ({:d}x{:d}) don't "
                "match! Not using the platepar...".format(int(config.width), int(config.height),
                int(platepar.X_res), int(platepar.Y_res)))

            platepar = None
            platepar_fmt = None

        

    return platepar, platepar_path, platepar_fmt




def processNight(night_data_dir, config, detection_results=None, nodetect=False, recording_follows=False,
        stopped=None, keep_station_platepar=False):
    """ Given the directory with FF files, run detection and archiving.  
    
    Arguments:  
        night_data_dir: [str] Path to the directory with FF files.  
        config: [Config obj]  

    Keyword arguments:  
        detection_results: [list] An optional list of detection. If None (default), detection will be done
            on the the files in the folder. Files without a result are detected in any case.  
        nodetect: [bool] True if detection should be skipped. False by default.  
        recording_follows: [bool] True if this computer records the next night after the processing, so the automatic
            calibration makes no long fit if that starts soon. False by default.  
        stopped: [function] Tells whether the program is asked to stop, then a long fit of the automatic calibration
            is given up. None by default.  
        keep_station_platepar: [bool] A newer night was processed already, so the calibration of this one is only saved
            in the night directory, and the platepar of the station doesn't change. False by default.  

    Return:  
        night_archive_dir: [str] Path to the night directory in ArchivedFiles.  
        archive_name: [str] Path to the archive.  
        detector: [QueuedPool instance] Handle to the detector.  
    """

    # Remove final slash in the night dir
    if night_data_dir.endswith(os.sep):
        night_data_dir = night_data_dir[:-1]

    # Extract the name of the night
    night_data_dir_name = os.path.basename(os.path.abspath(night_data_dir))

    # Mark the night as being processed before any real work starts. The record has to exist on disk
    #   before the observation summary is finalized: if the 'started' write were left until just
    #   before archiving (a full disk being the obvious cause of it failing) and archiving then also
    #   failed, the night would be left with a final summary and no record, and a later start would
    #   mistake that for a pre-record legacy night and never retry it. Writing it here means the
    #   absence of a record reliably means "legacy". Only 'completed' (set once archiveDetections
    #   returns) counts as processed - archiveDetections creates its destination directory before it
    #   finishes copying, so that directory existing is not proof the night was archived either.
    updateProcessingStatus(config, night_data_dir, archiving='started')

    platepar = None
    kml_files = []
    recalibrated_platepars = None
    
    # If the detection should be run
    if (not nodetect):

        # If no detection was performed, run it
        if detection_results is None:

            # Run detection on the given directory
            calstars_name, ftpdetectinfo_name, ff_detected, \
                detector = detectStarsAndMeteorsDirectory(night_data_dir, config)

        # Otherwise, save detection results
        else:

            # Run the detection on the files which have no result, e.g. because the detector of the capture ran out of
            #   memory. If all files were previously detected, there is no detector
            detection_results, detector = completeDetections(night_data_dir, config,
                detection_results=detection_results)

            # Save CALSTARS and FTPdetectinfo to disk
            calstars_name, ftpdetectinfo_name, ff_detected = saveDetections(detection_results, 
                night_data_dir, config)




        obs_dict = getObservationSummaryDict(night_data_dir)
        # Filter out detections using machine learning
        if config.ml_filter > 0:

            log.info("Filtering out detections using machine learning...")

            ff_detected = filterFTPdetectinfoML(config, os.path.join(night_data_dir, ftpdetectinfo_name), 
                threshold=config.ml_filter, keep_pngs=False, clear_prev_run=True)
            addObsParam(obs_dict, "detections_after_ml", len(ff_detected))

        addObsParam(obs_dict,"detections_after_ml", len(readFTPdetectinfo(night_data_dir,ftpdetectinfo_name)))
        saveObservationSummaryDict(obs_dict, night_data_dir)

        # Get the platepar file
        platepar, platepar_path, platepar_fmt = getPlatepar(config, night_data_dir)

        # The camera may have moved since an older night, so its pointing is only used for the night itself. It also gets
        #   no joint fit, as that would count as the weekly one of the station
        if keep_station_platepar and (platepar is not None):
            log.info("A newer night was processed already, the platepar of the station is kept")
            platepar_path = os.path.join(night_data_dir, config.platepar_name)
            platepar.write(platepar_path, fmt=platepar_fmt)

        # Automatic calibration: the joint fit of the lens distortion on the whole night (see
        #   RMS.Astrometry.NightCalibration), so the night is reduced with the best platepar. It never stops the
        #   processing of the night
        elif config.auto_calibration and (calstars_name is not None):
            try:
                from RMS.Astrometry.NightCalibration import endOfNightCalibration
                platepar, platepar_path, platepar_fmt = endOfNightCalibration(config, night_data_dir, calstars_name,
                    platepar, platepar_path, platepar_fmt, recording_follows=recording_follows, stopped=stopped)
            except Exception:
                log.warning("The automatic calibration at the end of the night failed", exc_info=True)


        # Run calibration check and auto astrometry refinement
        if (platepar is not None) and (calstars_name is not None):

            # Read in the CALSTARS file
            calstars_data = CALSTARS.readCALSTARS(night_data_dir, calstars_name)


            # Run astrometry check and refinement
            platepar, fit_status = autoCheckFit(config, platepar, calstars_data)

            obs_dict = getObservationSummaryDict(night_data_dir)
            # If the fit was successful, apply the astrometry to detected meteors
            if fit_status:

                log.info('Astrometric calibration SUCCESSFUL!')
                addObsParam(obs_dict, "photometry_good", "True")
                # Save the refined platepar to the night directory and as default
                platepar.write(os.path.join(night_data_dir, config.platepar_name), fmt=platepar_fmt)
                platepar.write(platepar_path, fmt=platepar_fmt)

            else:
                log.info('Astrometric calibration FAILED! The platepar is not saved, the recalibration starts from '
                         'the last successful step of the check (the NN alignment or a fit of the pointing), or '
                         'from the old platepar if no step succeeded...')
                addObsParam(obs_dict, "photometry_good", "False")

            saveObservationSummaryDict(obs_dict)
            # If a flat is used, disable vignetting correction
            if config.use_flat:
                platepar.vignetting_coeff = 0.0



            log.info("Recalibrating astrometry on FF files with detections...")

            # Recalibrate astrometry on every FF file and apply the calibration to detections
            (
                recalibrated_platepars, _
            ) = recalibrateIndividualFFsAndApplyAstrometry(night_data_dir,
                os.path.join(night_data_dir, ftpdetectinfo_name), calstars_data, config, platepar)




            log.info("Converting RMS format to UFOOrbit format...")

            # Convert the FTPdetectinfo into UFOOrbit input file
            FTPdetectinfo2UFOOrbitInput(night_data_dir, ftpdetectinfo_name, platepar_path)



            # Generate a calibration report
            log.info("Generating a calibration report...")
            try:
                generateCalibrationReport(config, night_data_dir, platepar=platepar)

            except Exception:
                log.warning('Generating calibration report failed', exc_info=True)



            # Perform single station shower association
            log.info("Performing single station shower association...")
            try:
                showerAssociation(config, [os.path.join(night_data_dir, ftpdetectinfo_name)], 
                    save_plot=True, plot_activity=True, color_map=config.shower_color_map, 
                    sporadic_color=config.sporadic_color)

            except Exception:
                log.warning('Shower association failed', exc_info=True)



            # Generate the FOV KML file
            log.info("Generating a FOV KML file...")
            try:

                mask_path = None
                mask = None

                # Get the path to the default mask
                mask_path_default = os.path.join(config.config_file_path, config.mask_file)

                # Try loading the mask from the night directory
                if os.path.exists(os.path.join(night_data_dir, config.mask_file)):
                    mask_path = os.path.join(night_data_dir, config.mask_file)

                # Try loading the default mask if the mask is not in the night directory
                elif os.path.exists(mask_path_default):
                    mask_path = os.path.abspath(mask_path_default)

                # Load the mask if given
                if mask_path:
                    mask = loadMask(mask_path)

                if mask is not None:
                    log.info("Loaded mask: {:s}".format(mask_path))

                # Generate the KML (only the FOV is shown, without the station) - 100 km
                kml_file100 = fovKML(night_data_dir, platepar, mask=mask, plot_station=False, 
                    area_ht=100000)
                kml_files.append(kml_file100)


                # Generate the KML (only the FOV is shown, without the station) - 70 km
                kml_file70 = fovKML(night_data_dir, platepar, mask=mask, plot_station=False, 
                    area_ht=70000)
                kml_files.append(kml_file70)

                # Generate the KML (only the FOV is shown, without the station) - 25 km
                kml_file25 = fovKML(night_data_dir, platepar, mask=mask, plot_station=False, 
                    area_ht=25000)
                kml_files.append(kml_file25)



            except Exception:
                log.warning("Generating a FOV KML file failed", exc_info=True)



            # Prepare the flux files
            log.info("Preparing flux files...")
            try:
                prepareFluxFiles(config, night_data_dir, os.path.join(night_data_dir, ftpdetectinfo_name),
                                 mask=mask, platepar=platepar)

            except Exception:
                log.warning("Preparing flux files failed", exc_info=True)


    else:
        ff_detected = []
        detector = None




    log.info('Plotting field sums...')

    # Plot field sums
    try:
        plotFieldsums(night_data_dir, config)

    except Exception:
        log.warning('Plotting field sums failed', exc_info=True)



    # Archive all fieldsums to one archive
    archiveFieldsums(night_data_dir)

    # Extra files which will be copied to the archive directories, full paths have to be given. With the
    #   split upload the calibration files (config, platepar, mask, flat, recalibrated platepars, sample FF
    #   files) and the FT archive (the measured frame times of the images, found next to them by SkyFit2) go
    #   into both archives, so the images can be calibrated and timed on their own; the products derived from
    #   the night (timelapse, flux, KML, summaries, plots, reports) only into the _metadata archive, as they
    #   are not needed with the images and would be uploaded twice
    extra_files = []
    metadata_files = []


    # Add relevant FT files the upload archive.
    if config.save_frame_times:

        log.info('Archiving new frame time (FT) files...')

        # Archive unprocessed FT files, one day at a time 
        try:
            ft_file_dir = os.path.join(config.data_dir, config.times_dir)

            for year in os.listdir(ft_file_dir):
                # Each 'year' is 2024, 2025, ...
                year_dir = os.path.join(ft_file_dir, year)

                # FT file directory at this level will only consist of unprocessed days (directories) or
                # processed days (bz2 archives)

                for day in os.listdir(year_dir):
                    # Each 'day' is 20240923-267, 20240924-268, ...
                    day_dir = os.path.join(year_dir, day)
                    
                    # Skip if not directory (eg. bz2 archive) or if inside today's directory
                    if (not os.path.isdir(day_dir)) or (day == RmsDateTime.utcnow().strftime("%Y%m%d-%j")):
                        continue

                    try:
                        # Archive directory for this day of ft files
                        tar_path = os.path.join(year_dir, '{}_{}_FT.tar.bz2'.format(config.stationID, day))
                        
                        # Use the tarWithProgress function with removal of source
                        log.info("Creating archive for {} FT files...".format(day))
                        archive_success = tarWithProgress(
                            source_dir=day_dir,
                            tar_path=tar_path,
                            compression='bz2',
                            remove_source=True
                        )
                        
                        if archive_success:
                            log.info("Successfully created tar archive at: {}".format(tar_path))
                            # Add to the extra files for upload, the frame times go with the images
                            extra_files.append(tar_path)
                        else:
                            log.warning("Archive creation failed, keeping original directory: {}".format(
                                day_dir))

                    except Exception:
                        log.warning("Error in archiving process for {}".format(day), exc_info=True)
        except Exception:
            log.warning('Archiving FT files failed', exc_info=True)


    log.info('Making a flat...')

    # Make a new flat field image
    try:
        flat_img = makeFlat(night_data_dir, config)

    except Exception:
        log.warning('Making a flat failed', exc_info=True)
        flat_img = None
        

    # If making flat was successful, save it
    if flat_img is not None:

        # Save the flat in the night directory, to keep the operational flat updated
        flat_path = os.path.join(night_data_dir, os.path.basename(config.flat_file))
        saveImage(flat_path, flat_img)
        log.info('Flat saved to: ' + flat_path)

        # Copy the flat to the night's directory as well
        extra_files.append(flat_path)

    else:
        log.info('Making flat image FAILED!')



    # Generate a timelapse
    if config.timelapse_generate_captured:
        
        log.info('Generating a timelapse...')
        try:

            # Make the name of the timelapse file
            timelapse_file_name = night_data_dir_name.replace("_detected", "") + "_timelapse.mp4"

            # Generate the timelapse
            generateTimelapse(night_data_dir, output_file=timelapse_file_name, gamma=config.timelapse_gamma)

            timelapse_path = os.path.join(night_data_dir, timelapse_file_name)

            # Add the timelapse to the derived files
            metadata_files.append(timelapse_path)

        except Exception:
            log.warning('Generating a timelapse failed', exc_info=True)

    log.info('Plotting timestamp intervals...')

    # Plot timestamp intervals
    try:
        jitter_quality, dropped_frame_rate, intervals_path = plotFFTimeIntervals(night_data_dir, fps=config.fps)

        if jitter_quality is not None and dropped_frame_rate is not None:
            log.info('Timestamp Intervals Analysis: Jitter Quality: {:.1f}%, Dropped Frame Rate: {:.1f}%'
                     .format(jitter_quality, dropped_frame_rate))
            
        else:
            log.info('Timestamp Intervals Analysis: Failed')

        # Add the plot of the intervals to the derived files
        if intervals_path is not None:
            metadata_files.append(intervals_path)
        obs_dict = getObservationSummaryDict(night_data_dir)
        addObsParam(obs_dict,"jitter_quality",jitter_quality)
        addObsParam(obs_dict,"dropped_frame_rate",dropped_frame_rate)


    except Exception:
        log.warning('Plotting timestamp interval failed', exc_info=True)

    # Generate a config audit report
    log.info('Generate config audit report')
    try:
        # Make the name of the audit file
        audit_file_name = night_data_dir_name.replace("_detected", "") + "_config_audit_report.txt"

        # Get the name of the config file
        config_file_name = os.path.basename(config.config_file_name)

        # Construct the full path for files
        audit_file_path = os.path.join(night_data_dir, audit_file_name)
        config_file_path = os.path.join(night_data_dir, config_file_name)

        with open(audit_file_path, 'w') as f:
            f.write(compareConfigs(config_file_path,
                                   os.path.join(config.rms_root_dir, ".configTemplate"),
                                   os.path.join(config.rms_root_dir, "RMS/ConfigReader.py")))

        metadata_files.append(audit_file_path)

    except Exception:
        log.warning('Generating config audit failed', exc_info=True)


    ### Add extra files to archive

    # Add the config file to the archive too
    extra_files.append(config.config_file_name)

    # Add the mask
    if (not nodetect):
        mask_path_default = os.path.join(config.config_file_path, config.mask_file)
        if os.path.exists(mask_path_default):
            mask_path = os.path.abspath(mask_path_default)
            extra_files.append(mask_path)


    # Add the platepar to the archive if it exists
    if (not nodetect):
        if os.path.exists(platepar_path):
            extra_files.append(platepar_path)


    # Add the json file with recalibrated platepars to the archive
    if (not nodetect):
        recalibrated_platepars_path = os.path.join(night_data_dir, config.platepars_recalibrated_name)
        if os.path.exists(recalibrated_platepars_path):
            extra_files.append(recalibrated_platepars_path)

    # Add the FOV KML files
    if len(kml_files):
        metadata_files += kml_files


    # Add all flux related files. The platepars recalibrated for the flux are calibration files (under their
    #   configured name, which may not contain "flux"), the rest are derived
    if (not nodetect):
        for file_name in sorted(os.listdir(night_data_dir)):
            if file_name == config.platepars_flux_recalibrated_name:
                extra_files.append(os.path.join(night_data_dir, file_name))
            elif ("flux" in file_name) and (file_name.endswith(".json") or file_name.endswith(".ecsv")):
                metadata_files.append(os.path.join(night_data_dir, file_name))


    # If FFs are not uploaded, choose two to upload
    if config.upload_mode > 1:
    
        # If all FF files are not uploaded, add two FF files which were successfully recalibrated
        recalibrated_ffs = []
        if recalibrated_platepars is not None:
            for ff_name in recalibrated_platepars:

                pp = recalibrated_platepars[ff_name]

                # Check if the FF was recalibrated
                if pp.auto_recalibrated:
                    recalibrated_ffs.append(os.path.join(night_data_dir, ff_name))

        # Choose two files randomly
        if len(recalibrated_ffs) > 2:
            extra_files += random.sample(recalibrated_ffs, 2)

        elif len(recalibrated_ffs) > 0:
            extra_files += recalibrated_ffs


        # If no were recalibrated
        else:

            # Create a list of all FF files
            ff_list = [os.path.join(night_data_dir, ff_name) for ff_name in os.listdir(night_data_dir) 
                if validFFName(ff_name)]

            # Add any two FF files
            if len(ff_list) > 2:
                extra_files += random.sample(ff_list, 2)
            else:
                extra_files += ff_list
        

    ### ###



    # If the detection should be run
    if (not nodetect):

        # Make a CAL file and a special CAMS FTPdetectinfo if full CAMS compatibility is desired
        if (config.cams_code > 0) and (platepar is not None):

            log.info('Generating a CAMS FTPdetectinfo file...')

            # Write the CAL file to disk
            cal_file_name = writeCAL(night_data_dir, config, platepar)

            # Check if the CAL file was successfully generated
            if cal_file_name is not None:

                cams_code_formatted = "{:06d}".format(int(config.cams_code))

                # Load the FTPdetectinfo
                _, fps, meteor_list = readFTPdetectinfo(night_data_dir, ftpdetectinfo_name, 
                    ret_input_format=True)

                # Replace the camera code with the CAMS code
                for met in meteor_list:

                    # Replace the station name and the FF file format
                    ff_name = met[0]
                    ff_name = ff_name.replace('.fits', '.bin')
                    ff_name = ff_name.replace(config.stationID, cams_code_formatted)
                    met[0] = ff_name


                # Write the CAMS compatible FTPdetectinfo file
                writeFTPdetectinfo(meteor_list, night_data_dir, 
                    ftpdetectinfo_name.replace(config.stationID, cams_code_formatted),
                    night_data_dir, cams_code_formatted, fps, calibration=cal_file_name, 
                    celestial_coords_given=(platepar is not None))

    try:
        log.info("Calling finalize observation summary")
        observation_summary_path_file_name, observation_summary_json_path_file_name = (
            finalizeObservationSummary(config, night_data_dir))
        log.info("Returned from finalize observation summary")
        metadata_files.append(observation_summary_path_file_name)
        metadata_files.append(observation_summary_json_path_file_name)


    except Exception:
        log.warning('Finalizing Observation Summary failed', exc_info=True)

    obs_summary_to_log = serialize(config, night_directory=night_data_dir, final=True)
    log.info("\n\nObservation Summary\n===================\n\n" + obs_summary_to_log + "\n\n")

    night_archive_dir = os.path.join(os.path.abspath(config.data_dir), config.archived_dir,
        night_data_dir_name)



    log.info('Archiving detections to ' + night_archive_dir)

    # Archive the detections
    archive_name, imgdata_archive_name, metadata_archive_name = archiveDetections(night_data_dir,
                                            night_archive_dir, ff_detected, config, extra_files=extra_files,
                                            metadata_extra_files=metadata_files)

    # Processing is complete. Nothing after this point can leave the night needing a reprocess
    updateProcessingStatus(config, night_data_dir, archiving='completed',
        completed_utc=RmsDateTime.utcnow().strftime("%Y-%m-%d %H:%M:%S"))


    return night_archive_dir, archive_name, imgdata_archive_name, metadata_archive_name, detector



# Processing states reported by nightProcessingState()
NIGHT_PROCESSED = 'processed'
NIGHT_LEGACY_PROCESSED = 'legacy_processed'
NIGHT_INCOMPLETE = 'incomplete'


NightProcessingState = collections.namedtuple('NightProcessingState',
    ['state', 'archiving', 'has_final_summary', 'has_working_summary', 'has_ftpdetectinfo',
     'pickle_files', 'has_archive_dir'])



def readProcessingStatus(config, captured_dir_path):
    """ Read the processing status record from a captured night directory.

    Arguments:
        config: [Config obj]
        captured_dir_path: [str] Full path to the directory in CapturedFiles.

    Return:
        [dict] The record, or an empty dict if it is missing or unreadable.
    """

    status_path = os.path.join(captured_dir_path, config.processing_status_file)

    try:
        with open(status_path) as f:
            status = json.load(f)

        if isinstance(status, dict):
            return status

    # A missing, truncated or corrupt record simply means nothing is known about this night
    except Exception:
        pass

    return {}



def updateProcessingStatus(config, captured_dir_path, **entries):
    """ Merge entries into the processing status record of a captured night directory.

    The record is written to a temporary file and moved into place, so a crash midway cannot leave
    a half-written record behind.

    Arguments:
        config: [Config obj]
        captured_dir_path: [str] Full path to the directory in CapturedFiles.
        entries: Key/value pairs to merge into the record.

    Return:
        [dict] The record as written, or the unmodified record if writing failed.
    """

    status_path = os.path.join(captured_dir_path, config.processing_status_file)

    status = readProcessingStatus(config, captured_dir_path)
    status.update(entries)

    try:
        tmp_path = status_path + '.tmp'
        with open(tmp_path, 'w') as f:
            json.dump(status, f, indent=4, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())

        os.replace(tmp_path, status_path)

    # Never let the bookkeeping break the processing it is tracking. A night whose status cannot be
    #   written looks unprocessed, which is the safe direction
    except Exception as e:
        log.error('Writing the processing status to {:s} failed with message:\n{:s}'\
            .format(status_path, repr(e)))

    return status



def nightProcessingState(config, captured_dir_path):
    """ Determine how far processing got on a captured night directory.

    The authoritative marker is the processing status record that processNight() writes into the
    captured directory: 'started' before archiveDetections() and 'completed' once it returns.
    Archiving is the last step which can leave a night needing another run, and archiveDetections()
    creates its destination directory before it finishes writing into it, so neither the observation
    summary nor the presence of an ArchivedFiles directory is sufficient on its own. The record
    lives with the captured data, so unlike ArchivedFiles it is not removed by retention or quota
    management.

    Nights processed before this record existed are recognised from the observation summary, or
    failing that an FTPdetectinfo, so that upgrading does not reprocess every captured directory
    already on disk. For those the archive cannot be told apart from one deleted by retention,
    which is why acting on a missing archive is left to reprocess_if_archive_missing.

    For a legacy night with leftover detection backups, detections alone are not enough: without the
    final summary it also needs its archive, as it may have crashed after the detection and before
    archiving. Otherwise detection backups (rms_queue_bkup_*.pickle) are deliberately NOT treated as
    evidence of incomplete processing. They are a resume aid for detection, and a caller which finishes the
    night but fails to delete them would otherwise make a complete night look partial - this was
    the cause of issue #418.

    Arguments:
        config: [Config obj]
        captured_dir_path: [str] Full path to the directory in CapturedFiles.

    Return:
        [NightProcessingState] Named tuple with the individual observations and a derived state of
            'processed', 'legacy_processed' (finished before the record existed) or 'incomplete'.
    """

    night_dir_name = os.path.basename(os.path.abspath(captured_dir_path))

    # Read how far processNight got, if it left a record
    archiving = readProcessingStatus(config, captured_dir_path).get('archiving')

    # Check for the observation summary written near the end of processNight
    has_final_summary = os.path.isfile(
        getRMSStyleFileName(captured_dir_path, OBSERVATION_SUMMARY_NAME_JSON))

    # Check for the working summary written when processing starts
    has_working_summary = os.path.isfile(
        getRMSStyleFileName(captured_dir_path, OBSERVATION_SUMMARY_WORKING_NAME_JSON))

    # Check for detection outputs
    has_ftpdetectinfo = len(glob.glob(os.path.join(captured_dir_path, 'FTPdetectinfo_*.txt'))) > 0

    # Collect any leftover detection backups
    pickle_files = sorted(glob.glob(os.path.join(captured_dir_path, 'rms_queue_bkup_*.pickle')))

    # Check whether the night was archived. Retention and quota management delete ArchivedFiles
    #   independently of CapturedFiles, so a missing archive does not on its own mean the night was
    #   never processed - and a present one does not mean archiving finished
    has_archive_dir = os.path.isdir(
        os.path.join(config.data_dir, config.archived_dir, night_dir_name))


    # processNight ran to the end
    if archiving == 'completed':
        state = NIGHT_PROCESSED

    # processNight started archiving and did not come back, so the archive is incomplete no matter
    #   what the summary says or whether the destination directory exists
    elif archiving is not None:
        state = NIGHT_INCOMPLETE

    # No record: a night from before this was written. Fall back to the outputs it does have, so
    #   upgrading does not reprocess every captured directory on the first start. Detections alone
    #   don't show that a night with leftover backups was finished (it may have crashed before
    #   archiving), so such a night also needs its archive; otherwise it stays incomplete and is
    #   resumed from the backups
    elif has_final_summary or ((not has_working_summary) and has_ftpdetectinfo
                               and ((not pickle_files) or has_archive_dir)):
        state = NIGHT_LEGACY_PROCESSED

    else:
        state = NIGHT_INCOMPLETE


    return NightProcessingState(state=state, archiving=archiving,
        has_final_summary=has_final_summary, has_working_summary=has_working_summary,
        has_ftpdetectinfo=has_ftpdetectinfo, pickle_files=pickle_files,
        has_archive_dir=has_archive_dir)



def cleanupTempArtifacts(config):
    """Remove transient artefacts left by interrupted timelapse builds.

    The routine walks the entire *frame_dir* tree and removes:
        - any directory named ``temp_raw_img_dir``
        - any ``filelist.txt`` file
        - any file whose name contains the substring ``_temp``

    Arguments:
        config: [Config] Loaded configuration object.

    Return:
        None
    """
    # Get the path to the frame directory
    frameDir = os.path.join(config.data_dir, config.frame_dir)

    # Walk the whole directory tree once.
    for root, dirs, files in os.walk(frameDir):

        # --- Remove temp_raw_img_dir directories ---------------------------
        if "temp_raw_img_dir" in dirs:
            tmpPath = os.path.join(root, "temp_raw_img_dir")
            try:
                shutil.rmtree(tmpPath)
                log.info("Removed temporary directory: %s", tmpPath)
            except Exception as exc:
                log.warning("Failed to remove %s: %s", tmpPath, exc)

        # --- Remove filelist.txt files ------------------------------------
        if "filelist.txt" in files:
            listPath = os.path.join(root, "filelist.txt")
            try:
                os.remove(listPath)
                log.info("Removed temporary file list: %s", listPath)
            except Exception as exc:
                log.warning("Failed to remove %s: %s", listPath, exc)

        # --- Remove *_temp artifacts --------------------------------------
        for fname in files:
            if "_temp" in fname:
                tmpFile = os.path.join(root, fname)
                try:
                    os.remove(tmpFile)
                    log.info("Removed temporary file: %s", tmpFile)
                except Exception as exc:
                    log.warning("Failed to remove %s: %s", tmpFile, exc)


def processFramesFiles(config, cutoff_utc=None, keep_from_utc=None):
    """Convert saved frame files into timelapse videos and archive them.

    Arguments:
        config: [Config] Loaded configuration object.

    Keyword arguments:
        cutoff_utc: [datetime] Naive UTC time, only frames before it are used. None by default, in which
            case the cutoff is the last night-to-day switch (end of the night just captured). Given when
            the capture session is split during polar day or night.
        keep_from_utc: [datetime] Naive UTC time, the frames from it on are kept for the next run (frames of
            requested windows which are not packed yet, see RMS.FrameRequests). None by default.

    Return:
        archive_paths: [list[str] | None] Paths to the .tar archives produced,
            or None if timelapse generation failed.
    """

    # -- 1. house-keeping ----------------------------------------------------
    cleanupTempArtifacts(config)

    frame_dir = os.path.join(config.data_dir, config.frame_dir)

    # -- 2. build timelapses -------------------------------------------------
    log.info("Generating timelapse(s) from saved frames...")

    try:

        if cutoff_utc is None:

            # Get sunrise time and maximum possible cutoff (sunrise + inertia)
            sunrise_utc, max_cutoff_utc = lastNightToDaySwitch(config)

            # Find the actual last night frame in the inertia window
            # This prevents day frames captured during inertia from being included
            last_night_frame_ts = findLastNightFrameInWindow(frame_dir, sunrise_utc, max_cutoff_utc)

            # Use the last night frame timestamp (+ 1 second to include it) as cutoff,
            # or fall back to sunrise if no night frames were found in the window
            if last_night_frame_ts is not None:
                cutoff_utc = last_night_frame_ts + timedelta(seconds=1)
            else:
                cutoff_utc = sunrise_utc

        # Keep the frames which are still needed, they are used the next time
        if (keep_from_utc is not None) and (keep_from_utc < cutoff_utc):
            log.info("Keeping the frames from %s for the frame requests", keep_from_utc)
            cutoff_utc = keep_from_utc

        log.info("Using frames captured before %s", cutoff_utc)

        image_blocks = listImageBlocksBefore(cutoff_utc, frame_dir)

        timelapse_results = generateTimelapseFromFrameBlocks(
            image_blocks,
            frame_dir,
            cleanup_mode=config.frame_cleanup
        )

    except Exception as exc:
        log.error("Timelapse generation failed: %s", exc, exc_info=True)
        return None

    # -- 3. archive ----------------------------------------------------------
    log.info("Archiving frame timelapses in %s", frame_dir)

    archive_paths = archiveFrameTimelapse(
        frame_dir,
        timelapse_results,
        remove_source=(config.frame_cleanup == "delete")
    )

    # -- 4. prune empty directories left behind by per-block cleanup --------
    # Per-block cleanup may fail to rmdir shared parent directories (e.g. year
    # or day dirs) when sibling blocks still have files at the time of pruning.
    # Walk bottom-up and remove any empty subdirectories under frame_dir.
    if config.frame_cleanup in ('delete', 'tar'):
        for root, dirs, files in os.walk(frame_dir, topdown=False):
            if root == frame_dir:
                continue
            try:
                os.rmdir(root)  # succeeds only if empty
            except OSError as e:

                # A directory that still has files is expected and kept; any other failure (e.g. no
                #   permission) leaves frame directories behind for good, so it is logged as a warning
                if e.errno in (errno.ENOTEMPTY, errno.EEXIST):
                    log.debug("Frame directory not empty, kept: %s", root)
                else:
                    log.warning("Could not remove the frame directory %s: %s", root, e)

    return archive_paths


if __name__ == "__main__":

    # Pin the multiprocessing start method for consistent behavior across Python versions
    # (3.6-3.14). Must be done before any Process/Pool is created. Keeps the platform
    # default where it is safe: fork on Linux through 3.13.
    setMultiprocessingStartMethod()

    # Make sure that no git invocation from this process, or from any of its children, can ever
    # stop and ask for credentials on the terminal and block the whole processing chain
    disableGitPrompts()

    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Reprocess the given folder, perform detection, archiving and server upload.")

    arg_parser.add_argument('dir_path', nargs=1, metavar='DIR_PATH', type=str, 
        help='Path to the folder with FF files.')

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str, 
        help="Path to a config file which will be used instead of the default one. To load the .config file in the given data directory, write '.' (dot).")
    
    arg_parser.add_argument('--num_cores', metavar='NUM_CORES', type=int, default=None, 
        help="Number of cores to use for detection. Default is what is specific in the config file. " 
        "If not given in the config file, all available cores will be used.")
    arg_parser.add_argument('-e', '--run_extl_script', action="store_true", help="""Run external scripts after reprocessing""")


    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################

    # Load the config file
    config = cr.loadConfigFromDirectory(cml_args.config, cml_args.dir_path)

    
    ### Init the logger
    log_manager = LoggingManager()
    log_manager.initLogging(config, 'reprocess_')

    log = getLogger("rmslogger")

    ######

    
    # Set the number of cores to use if given
    if cml_args.num_cores is not None:
        config.num_cores = cml_args.num_cores

        if config.num_cores <= 0:
            config.num_cores = -1

            log.info("Using all available cores for detection.")

    log.info(f"Starting Observation summary report for {cml_args.dir_path[0]}")
    startObservationSummaryReport(config, cml_args.dir_path[0], None)

    # Process the night
    night_archive_dir, archive_name, imgdata_archive_name, metadata_archive_name, detector =  \
                                                    processNight(cml_args.dir_path[0], config)

    upload_manager = None

    # The night is fully processed by this point, so the steps below all have to be followed by the
    #   backup cleanup in the finally block, whether they succeed or not
    try:

        if cml_args.run_extl_script:
            # Run the external script
            runExternalScript(cml_args.dir_path[0], night_archive_dir, config)

        # Upload the archive, if upload is enabled
        if config.upload_enabled:

            # Add metadata archive first, so it might get uploaded first
            files_to_add_list_unfiltered = [metadata_archive_name, imgdata_archive_name, archive_name]
            files_to_add_list = [f for f in files_to_add_list_unfiltered if f is not None]

            # Init the upload manager
            log.info('Starting the upload manager...')

            upload_manager = UploadManager(config)
            upload_manager.start()

            # Add file for upload
            log.info(f'Adding files to upload list: {files_to_add_list}')
            upload_manager.addFiles(files_to_add_list)

    finally:

        # Stop the upload manager. It is a non-daemon process which loops until told to exit, so
        #   leaving it running on an error path would hang the script at interpreter shutdown
        if (upload_manager is not None) and upload_manager.is_alive():
            log.info('Closing upload manager...')
            upload_manager.stop()


        # Delete detection backup files. This has to happen whether or not uploading is enabled and
        #   whether or not it succeeded: any rms_queue_bkup_*.pickle left in the captured directory is
        #   dead weight once the night is archived, so tidy it up defensively. The auto-reprocess
        #   decision no longer keys off these backups (it uses the processing status record), but
        #   leaving them behind still wastes space and was the original cause of issue #418.
        if detector is not None:

            # Never let a cleanup failure mask an exception which is already propagating
            try:
                detector.deleteBackupFiles()

            except Exception as e:
                log.error('Deleting the detection backup files failed with message:\n' + repr(e))
