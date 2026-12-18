from __future__ import print_function, division, absolute_import, unicode_literals

import os
import math
import argparse
import traceback
import copy
import cProfile
import json
import datetime
import collections
import glob
import inspect
import sys
import time
import threading
import random
import html
import re
from concurrent.futures import ThreadPoolExecutor
import copy
import shutil
import configparser

import cv2
import numpy as np
import zlib
from PIL import Image

import matplotlib
import matplotlib.pyplot as plt

# Astropy imports for solar system body ephemeris
try:
    from astropy.coordinates import get_body, get_sun, EarthLocation
    from astropy.time import Time
    import astropy.units as u
    ASTROPY_AVAILABLE = True

    # Suppress warning when computing angular separation between different GCRS frames
    # (topocentric body vs geocentric sun for magnitude calculations)
    import warnings
    from astropy.coordinates import NonRotationTransformationWarning
    warnings.filterwarnings('ignore', category=NonRotationTransformationWarning)
except ImportError:
    ASTROPY_AVAILABLE = False


def computeSolarSystemMagnitude(body_name, body, sun, time):
    """Compute apparent magnitude of a solar system body.

    Arguments:
        body_name: [str] Name of the body ('sun', 'moon', 'jupiter', etc.)
        body: [SkyCoord] Body position from get_body()
        sun: [SkyCoord] Sun position from get_sun()
        time: [Time] Observation time

    Return:
        [float] Apparent visual magnitude
    """

    # Sun - essentially constant
    if body_name == 'sun':
        return -26.74

    # Distance from Earth in AU
    delta = body.distance.to(u.AU).value

    # Moon - varies with phase
    if body_name == 'moon':
        # Compute phase angle (Sun-Moon-Earth angle)
        # Elongation is the angle between Moon and Sun as seen from Earth
        elongation = body.separation(sun).deg
        # Phase angle is approximately 180 - elongation for the Moon
        phase_angle = 180 - elongation
        # Moon's magnitude formula (simplified)
        # Full moon is about -12.7, varies with phase
        phase_fraction = (1 + np.cos(np.radians(phase_angle))) / 2
        if phase_fraction > 0.001:
            mag = -12.7 + 2.5 * np.log10(1.0 / phase_fraction)
        else:
            mag = 0  # New moon, essentially not visible
        return mag

    # Planets - use standard formula: V = V(1,0) + 5*log10(r*delta) + phase_correction
    # V(1,0) values and phase coefficients from Astronomical Almanac

    # Planet parameters: (V(1,0), phase_coeff1, phase_coeff2)
    # V(1,0) is absolute magnitude at 1 AU from Sun and Earth at 0 phase
    planet_params = {
        'mercury': (-0.60, 0.0380, 0.000273),
        'venus':   (-4.47, 0.0103, 0.000057),
        'mars':    (-1.52, 0.0160, 0.0),
        'jupiter': (-9.40, 0.0050, 0.0),
        'saturn':  (-8.88, 0.0440, 0.0),
        'uranus':  (-7.19, 0.0028, 0.0),
        'neptune': (-6.87, 0.0, 0.0),
    }

    if body_name not in planet_params:
        return 0.0

    v_1_0, c1, c2 = planet_params[body_name]

    # Average heliocentric distances in AU
    avg_helio_dist = {
        'mercury': 0.387,
        'venus':   0.723,
        'mars':    1.524,
        'jupiter': 5.203,
        'saturn':  9.537,
        'uranus':  19.19,
        'neptune': 30.07,
    }

    r = avg_helio_dist.get(body_name, 1.0)  # Heliocentric distance in AU

    # Compute phase angle (Sun-Body-Earth angle)
    elongation = body.separation(sun).deg
    # Use law of cosines: cos(phase) = (r^2 + delta^2 - 1) / (2*r*delta)
    cos_phase = (r**2 + delta**2 - 1) / (2 * r * delta)
    cos_phase = np.clip(cos_phase, -1, 1)
    phase_angle = np.degrees(np.arccos(cos_phase))

    # Compute magnitude: V = V(1,0) + 5*log10(r*delta) + c1*phase + c2*phase^2
    mag = v_1_0 + 5 * np.log10(r * delta) + c1 * phase_angle + c2 * phase_angle**2

    return mag
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import scipy.optimize
from scipy.spatial import cKDTree
try:
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
except Exception as exc:
    message = [
        "SkyFit requires PyQtGraph/Qt for its GUI components, but the import failed.",
        "The most common causes are missing GUI dependencies or Windows being unable to allocate enough",
        "virtual memory (e.g. the paging file is too small).",
        f"Original import error: {exc}",
        "Fix the underlying issue and re-run SkyFit."
    ]

    # Provide an actionable tip if Windows reports an undersized paging file.
    if isinstance(exc, ImportError) and "paging file" in str(exc).lower():
        message.append(
            "Windows reported that the paging file is too small. Increase the paging file size or free RAM and try again."
        )

    print("\n".join(message))
    sys.exit(1)


from RMS.Astrometry.ValidateFit import (selectValidationFrames, validateFit,
    summarizeValidation, buildRefitGroups)
# Names used unqualified further down. They are taken from the binding that pyqtgraph already
# selected, so this process never ends up with two Qt bindings loaded at once.
Qt = QtCore.Qt
QObject = QtCore.QObject
QThread = QtCore.QThread
pyqtSignal = QtCore.Signal
QFont = QtGui.QFont
QComboBox = QtWidgets.QComboBox
QDialog = QtWidgets.QDialog
QFileDialog = QtWidgets.QFileDialog
QGridLayout = QtWidgets.QGridLayout
QGroupBox = QtWidgets.QGroupBox
QHBoxLayout = QtWidgets.QHBoxLayout
QLabel = QtWidgets.QLabel
QLineEdit = QtWidgets.QLineEdit
QProgressBar = QtWidgets.QProgressBar
QPushButton = QtWidgets.QPushButton
QVBoxLayout = QtWidgets.QVBoxLayout

# Qt6 moved QAction from QtWidgets to QtGui, and PyQt5 only has it in QtWidgets.
QAction = getattr(QtGui, 'QAction', None) or QtWidgets.QAction


from RMS.Astrometry.ApplyAstrometry import xyToRaDecPP, raDecToXYPP, \
    rotationWrtHorizon, rotationWrtHorizonToPosAngle, computeFOVSize, photomLine, photometryFit, \
    rotationWrtStandard, rotationWrtStandardToPosAngle, correctVignetting, \
    extinctionCorrectionTrueToApparent, applyAstrometryFTPdetectinfo, getFOVSelectionRadius, \
    limitingMagnitude, screenNudgeToAzAltDelta, fovCentreZenithDirection, targetRaDecToPlateRaDec
from RMS.Astrometry.AtmosphericExtinction import atmosphericExtinctionCorrection
from RMS.Astrometry.StarClasses import CatalogStar, GeoPoint, PlanetPoint, PairedStars
from RMS.Astrometry.StarFilters import filterPhotometricOutliers, filterBlendedStars, \
    DEFAULT_BLEND_FWHM_MULT
from RMS.Astrometry.Conversions import date2JD, JD2HourAngle, trueRaDec2ApparentAltAz, \
    trueOfDateRaDec2ApparentAltAz, apparentAltAz2TrueOfDateRaDec, \
    apparentAltAz2TrueRADec, J2000_JD, jd2Date, datetime2JD, JD2LST, geo2Cartesian, vector2RaDec, raDec2Vector
from RMS.Astrometry.AstrometryNet import astrometryNetSolve
from RMS.Astrometry.ApplyRecalibrate import recalibrateFF
from RMS.Astrometry.AutoPlatepar import selectBestFrame, autoFitPlatepar
from RMS.Astrometry.NNalign import alignPlatepar
import RMS.ConfigReader as cr
from RMS.ExtractStars import extractStarsAndSave, extractStarsFF
from RMS import HotPixels
import RMS.Formats.CALSTARS as CALSTARS
from RMS.Formats.Platepar import Platepar, getCatalogStarsImagePositions
from RMS.Formats.FFfile import convertFRNameToFF, constructFFName, validFFName
from RMS.Formats.FFfile import read as readFF
from RMS.Formats.FrameInterface import detectInputTypeFolder, detectInputTypeFile, rmsFramesStation
from RMS.Formats.FTPdetectinfo import writeFTPdetectinfo
from RMS.Formats import StarCatalog
from RMS.Pickling import loadPickle, savePickle
from RMS.Math import angularSeparation, RMSD, vectNorm
from RMS.Misc import decimalDegreesToSexHours
from RMS.Routines.AddCelestialGrid import updateRaDecGrid, updateAzAltGrid
from RMS.Routines.SkyFitHelp import shortcutsTopicId
from RMS.Routines.CustomPyqtgraphClasses import ViewBox, TextItem, TextItemList, Crosshair, Plus, Cross, CursorItem, BrushCursorItem, ImageItem, RightOptionsTab, qmessagebox, PointingIndicator, MarkedSlider
from RMS.Routines.GreatCircle import fitGreatCircle, greatCircle
from RMS.Routines.SphericalPolygonCheck import sphericalPolygonCheck
from RMS.Routines.Image import loadFlat, loadDark, applyFlat, applyDark, signalToNoise, gammaCorrectionImage, adjustLevels, saveImage, loadImage
from RMS.Routines.Response import responseOf
from RMS.Routines.MaskImage import getMaskFile, MaskStructure
from RMS.Routines import RollingShutterCorrection
from RMS.Misc import maxDistBetweenPoints, getRmsRootDir
from Utils.KalmanFilter import KalmanFilter

import pyximport
pyximport.install(setup_args={'include_dirs': [np.get_include()]})
from RMS.Astrometry.CyFunctions import subsetCatalog, j2000FromTrueOfDate, refractionScale
from RMS.Astrometry.MatchStars import matchStars
from RMS.Routines.SatellitePositions import SatellitePredictor, loadTLEs, loadRobustTLEs, findClosestTLEFile, SKYFIELD_AVAILABLE
from RMS.Astrometry.ApplyAstrometry import xyToRaDecPP
from RMS.Astrometry.Conversions import datetime2JD

# Load the ASTRA module
try:
    from Utils.Astra import ASTRA, PYSWARMS_AVAILABLE

    if not PYSWARMS_AVAILABLE:
        raise ImportError("pyswarms not installed in Utils.Astra")

    ASTRA_IMPORTED = True

except Exception as e:
    ASTRA_IMPORTED = False
    print("ASTRA is an automated tool for picking positions of meteors.")
    print("If you don't plan to use it, you can ignore this error message.")
    print(f'ASTRA import error: {e}')


##############################################################################################################
# ASTRA GUI Code

# Only initialize if ASTRA has been loaded
if ASTRA_IMPORTED:
    class AstraConfigDialog(QDialog):
        """
        A dialog window for configuring and running ASTRA (Astrometric Streak Tracking and Refinement Algorithm).
        
        This dialog provides a GUI for:
        - Loading pick data from ECSV/TXT files
        - Configuring PSO (Particle Swarm Optimization) parameters
        - Setting ASTRA algorithm parameters
        - Configuring Kalman filter settings
        - Running ASTRA and Kalman filter processing
        - Monitoring progress and status
        
        Args:
            run_load_callback: Callback function for loading pick data
            run_astra_callback: Callback function for running ASTRA
            run_kalman_callback: Callback function for running Kalman filter
            skyfit_instance: Instance of the main SkyFit application
            parent: Parent widget
        """

        def __init__(self, run_load_callback=None, run_astra_callback=None, run_kalman_callback=None, 
                    skyfit_instance=None, parent=None, on_close_callback=None):

            super().__init__(parent)

            # Allow ASTRA to be minimized
            self.setWindowFlag(QtCore.Qt.WindowType.Window, True)
            self.setWindowFlag(QtCore.Qt.WindowType.WindowSystemMenuHint, True)
            self.setWindowFlag(QtCore.Qt.WindowType.WindowMinimizeButtonHint, True)
            self.setWindowFlag(QtCore.Qt.WindowType.WindowMaximizeButtonHint, True)
            self.setWindowFlag(QtCore.Qt.WindowType.WindowCloseButtonHint, True)
            self.setWindowFlags(
                QtCore.Qt.WindowType.Window
                | QtCore.Qt.WindowType.WindowSystemMenuHint
                | QtCore.Qt.WindowType.WindowMinimizeButtonHint
                | QtCore.Qt.WindowType.WindowMaximizeButtonHint
                | QtCore.Qt.WindowType.WindowCloseButtonHint
            )
            self.setWindowModality(QtCore.Qt.WindowModality.NonModal)

            # Make ASTRAGUI close gracefully
            self.on_close_callback = on_close_callback
            self.thread = None
            self.worker = None
            self.kalman_worker = None

            self.setWindowTitle("ASTRA Configuration")
            self.setMinimumWidth(900)
            self.config = {}
            self.run_astra_callback = run_astra_callback
            self.run_kalman_callback = run_kalman_callback
            self.load_picks_callback = run_load_callback
            self.skyfit_instance = skyfit_instance

            main_layout = QVBoxLayout()

            # === Kick-start method selection ===
            pick_method_group = QGroupBox("INFO AND PICK LOADING")
            pick_layout = QVBoxLayout()

            intro_label = QLabel(
                "<b>ASTRA: Astrometric Streak Tracking and Refinement Algorithm</b> <br> ASTRA is an algoritm for automating manual EMCCD picking/photometry, and can also be used to refine manual picks/photometry."
            )
            intro_label.setWordWrap(True)
            intro_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pick_layout.addWidget(intro_label)

            info_label = QLabel(
                "<b>ASTRA requires (at least) 3 frame-adjacent leading-edge picks at a good-SNR section AND 2 leading edge picks at the frames marking the start/end of the event. These can be loaded through ECSV/txt files, or done manually.</b> <br> Hover over parameters and READY/NOT READY icons for info."
            )
            info_label.setWordWrap(True)
            info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pick_layout.addWidget(info_label)

            # Create two rows: first for file picker, second for revert button
            file_picker_layout = QHBoxLayout()
            self.file_picker_button = QPushButton("SELECT ECSV/TXT FILE")
            self.file_picker_button.clicked.connect(self.selectFile)
            file_picker_layout.addWidget(self.file_picker_button)
            pick_layout.addLayout(file_picker_layout)

            self.selected_file_label = QLabel("No file selected")
            # Wrap instead of clipping - full file paths easily outgrow the dialog
            self.selected_file_label.setWordWrap(True)
            pick_layout.addWidget(self.selected_file_label)

            pick_method_group.setLayout(pick_layout)
            main_layout.addWidget(pick_method_group)

            # === LATEX CONVERSIONS ===
            _GREEK = {
            "alpha":"α","beta":"β","gamma":"γ","delta":"δ","epsilon":"ε","zeta":"ζ","eta":"η",
            "theta":"θ","iota":"ι","kappa":"κ","lambda":"λ","mu":"μ","nu":"ν","xi":"ξ",
            "pi":"π","rho":"ρ","sigma":"σ","tau":"τ","upsilon":"υ","phi":"φ","chi":"χ",
            "psi":"ψ","omega":"ω",
            }
            
            def toHTMLMath(s: str) -> str:
                t = html.escape(s)

                # 1) underscores → HTML subscript tags
                def _subber(m):
                    base = m.group(1)
                    subs = m.group(2)
                    for part in subs.split('_'):
                        base += f'<sub>{part}</sub>'
                    return base
                t = re.sub(r'([A-Za-zΑ-Ωα-ω]+)_([A-Za-z0-9_]+)', _subber, t)

                # 2) greek conversion inside and outside subscripts
                for name, sym in _GREEK.items():
                    # Replace in normal text
                    t = re.sub(rf'\b{re.escape(name)}\b', sym, t)
                    # Replace inside <sub>...</sub>
                    t = re.sub(rf'(<sub>){re.escape(name)}(</sub>)', rf'\1{sym}\2', t)

                # 3) superscripts
                t = re.sub(r'\^([0-9]+)', r'<sup>\1</sup>', t)

                # 4) cosmetic replace for (0-1)
                t = t.replace('(0-1)', '[0, 1]')

                return t

            def addGridFields(field_dict, defaults, title, tooltips=None, on_change=False):
                group = QGroupBox(title)
                layout = QGridLayout()
                tts = tooltips or {}

                def _is_bool_like(val: str) -> bool:
                    return isinstance(val, str) and val.strip().lower() in ("true", "false")

                # helper to connect widget change -> on_change() if provided
                def _wire_change(widget, kind="auto"):
                    if not callable(on_change):
                        return
                    try:
                        if isinstance(widget, QLineEdit):
                            widget.textChanged.connect(lambda *_: on_change())
                        elif isinstance(widget, QComboBox):
                            # use currentTextChanged so we react to programmatic + user changes
                            widget.currentTextChanged.connect(lambda *_: on_change())
                        else:
                            # fallback: try generic signals if needed
                            if hasattr(widget, "editingFinished"):
                                widget.editingFinished.connect(lambda *_: on_change())
                    except Exception:
                        pass

                row = 0
                col = 0

                for key, default in defaults.items():
                    key_html = toHTMLMath(key)
                    label = QLabel(key_html.replace('</span></body></html>', ':</span></body></html>'))

                    # tooltip
                    tt_raw = tts.get(key, "")
                    tt_html = toHTMLMath(tt_raw) if tt_raw else ""
                    if tt_html:
                        label.setToolTip(tt_html)

                    # --- Special handling for pick_offset ---
                    if key == "pick_offset":
                        # Dropdown: center, leading-edge, custom
                        combo = QComboBox()
                        combo.addItems(["center", "leading-edge", "custom"])

                        def _is_floatlike(s):
                            try:
                                float(str(s))
                                return True
                            except Exception:
                                return False

                        custom_edit = QLineEdit()
                        custom_edit.setPlaceholderText("e.g. 0.25")

                        if str(default) in ("center", "leading-edge"):
                            combo.setCurrentText(str(default))
                            custom_edit.setEnabled(False)
                            custom_edit.setText("")
                        elif _is_floatlike(default):
                            combo.setCurrentText("custom")
                            custom_edit.setEnabled(True)
                            custom_edit.setText(str(default))
                        else:
                            combo.setCurrentText("leading-edge")
                            custom_edit.setEnabled(False)
                            custom_edit.setText("")

                        if tt_html:
                            combo.setToolTip(tt_html)
                            custom_edit.setToolTip(tt_html)

                        # Toggle custom field
                        def _on_pick_offset_changed(text):
                            custom_edit.setEnabled(text == "custom")
                            # also notify about change
                            if callable(on_change):
                                on_change()

                        combo.currentTextChanged.connect(_on_pick_offset_changed)

                        # Place widgets
                        layout.addWidget(label, row, col)
                        h = QHBoxLayout()
                        h.addWidget(combo, 1)
                        h.addWidget(custom_edit, 1)
                        container = QtWidgets.QWidget()
                        container.setLayout(h)      
                        layout.addWidget(container, row, col + 1)

                        # Store references (two entries for later resolution)
                        field_dict["pick_offset_mode"] = combo
                        field_dict["pick_offset_custom"] = custom_edit

                        # Wire change notifications
                        _wire_change(combo)
                        _wire_change(custom_edit)

                    else:
                        # --- default behavior for everything else ---
                        if _is_bool_like(default):
                            field = QComboBox()
                            field.addItems(["True", "False"])
                            field.setCurrentText("True" if str(default).strip().lower() == "true" else "False")
                        else:
                            field = QLineEdit(default)

                        if tt_html:
                            field.setToolTip(tt_html)

                        layout.addWidget(label, row, col)
                        layout.addWidget(field, row, col + 1)
                        field_dict[key] = field

                        # Wire change notifications
                        _wire_change(field)

                    # advance grid position (2 columns per row)
                    if col == 0:
                        col = 2
                    else:
                        col = 0
                        row += 1

                group.setLayout(layout)
                return group  # Return the group widget directly

            # === PSO Settings ===
            self.pso_fields = {}
            pso_defaults = {
                "w (0-1)": "0.9", "c_1 (0-1)": "0.4", "c_2 (0-1)": "0.3",
                "max itter": "100", "n_particles": "100", "V_c (0-1)": "0.3",
                "ftol": "1e-4", "ftol_itter": "25", "expl_c": "3", "P_sigma": "3"
            }

            # === ASTRA General Settings ===
            self.astra_fields = {}
            astra_defaults = {
                "star_thresh": "3", "min SNR": "5",
                "P_crop": "1.5", "sigma_init (px)": "2", "sigma_max": "1.2",
                "L_max": "1.5", "Verbose": "False", "photom_thresh" : "0.01", 
                "Save Animation": "False", "pick_offset" : "leading-edge"
            }

            # === Kalman Filter Settings ===
            self.kalman_fields = {}
            kalman_defaults = {
                "Monotonicity": "True", "sigma_xy (px)": "0.5", "sigma_vxy (%)": "100", "save results" : "False"
            }

            # === PARAMETER GUIDE ===
            PSO_TT = {
                "w (0-1)": "PSO particle inertia. Higher = more exploration.",
                "c_1 (0-1)": "Cognitive weight (pull to particle's best).",
                "c_2 (0-1)": "Social weight (pull to global best).",
                "max itter": "Maximum PSO iterations.",
                "n_particles": "Number of PSO particles.",
                "V_c (0-1)": "Max velocity as fraction of parameter range.",
                "ftol": "Stop when objective change % < ftol.",
                "ftol_itter": "Minimum consecutive iters below ftol to stop.",
                "expl_c": "Initial seeding spread coefficient. Higher = more exploration.",
                "P_sigma": "Second-pass bound looseness for local fitting. Higher = looser bounds"
            }

            ASTRA_TT = {
                "star_thresh": "Background mask threshold (σ above mean).",
                "min SNR": "Minimum SNR to keep a pick.",
                "P_crop": "Crop padding coefficient.",
                "sigma_init (px)": "Initial Gaussian σ guess (px).",
                "sigma_max": "Max σ multiplier (upper bound).",
                "L_max": "Max length multiplier (upper bound).",
                "photom_thresh": "Luminosity threshold for photometry pixels (fraction of peak).",
                "Verbose": "Verbose console logging (True/False).",
                "Save Animation" : "Save animation showing fit, crop, and residuals for each frame.",
                "pick_offset" : "Pick position relative to the Gaussian center along the streak axis. Options: 'center', 'leading-edge', or a custom float (multiples of length STD)."
            }   

            KALMAN_TT = {
                "Monotonicity": "Enforce monotonic motion along dominant axis (True/False).",
                "sigma_xy (px)": "STD of position estimate errors (px).",
                "sigma_vxy (%)": "STD of velocity estimate errors (in percent).",
                "save results" : "Save the uncertainties from the kalman filter into a .csv file"
            }

            main_layout.addWidget(
                addGridFields(self.pso_fields, pso_defaults, "PSO PARAMETER SETTINGS", PSO_TT, on_change=self.storeConfig)
            )
            main_layout.addWidget(
                addGridFields(self.astra_fields, astra_defaults, "ASTRA PARAMETER SETTINGS", ASTRA_TT, on_change=self.storeConfig)
            )
            main_layout.addWidget(
                addGridFields(self.kalman_fields, kalman_defaults, "KALMAN FILTER SETTINGS", KALMAN_TT, on_change=self.storeConfig)
            )

            # === Progress Bar ===
            self.progress_bar = QProgressBar()
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            # Progress label and ASTRA status indicator
            progress_status_layout = QHBoxLayout()
            progress_label = QLabel("Progress:")
            progress_status_layout.addWidget(progress_label)

            # ASTRA status label and dot
            self.astra_status_label = QLabel("ASTRA:")
            self.astra_status_dot = QLabel()

            # Kalman status label and dot
            self.kalman_status_label = QLabel("KALMAN:")
            self.kalman_status_dot = QLabel()

            # Place ASTRA and KALMAN status beside each other, right-aligned
            progress_status_layout.addStretch()
            progress_status_layout.addWidget(self.astra_status_label)
            progress_status_layout.addWidget(self.astra_status_dot)
            progress_status_layout.addSpacing(16)  # Optional: add space between ASTRA and KALMAN
            progress_status_layout.addWidget(self.kalman_status_label)
            progress_status_layout.addWidget(self.kalman_status_dot)

            main_layout.addLayout(progress_status_layout)
            main_layout.addWidget(self.progress_bar)

            # === Control Buttons ===
            btn_layout = QHBoxLayout()
            self.run_astra_btn = QPushButton("RUN ASTRA")
            self.run_kalman_btn = QPushButton("RUN KALMAN")
            self.run_astra_btn.clicked.connect(self.startASTRAThread)
            self.run_kalman_btn.clicked.connect(self.startKalmanThread)
            btn_layout.addWidget(self.run_astra_btn)
            btn_layout.addWidget(self.run_kalman_btn)
            main_layout.addLayout(btn_layout)

            # Move REVERT button below RUN ASTRA/KALMAN buttons as one row
            revert_layout = QHBoxLayout()
            self.set_prev_picks_button = QPushButton("REVERT ASTRA/KALMAN PICKS")
            self.set_prev_picks_button.clicked.connect(self.setPreviousPicks)
            revert_layout.addWidget(self.set_prev_picks_button)
            main_layout.addLayout(revert_layout)

            # Now that buttons exist, set initial status
            self.setASTRAStatus(False)  # Default to not ready (red)
            self.setKalmanStatus(False)  # Default to not ready (red)
            self.setRevertStatus(False)  # Default to not ready (disabled)

            self.setLayout(main_layout)

        def setConfig(self, config):
            """
            Updates the configuration and sets all UI elements to match the new config values.
            
            Args:
                config (dict): Configuration dictionary with pso, astra, and kalman settings
            """
            self.config = config
            
            # Update file path if provided
            if "file_path" in config and config["file_path"]:
                self.selected_file_label.setText(config["file_path"])
            
            # Update PSO fields
            if "pso" in config:
                for key, value in config["pso"].items():
                    if key in self.pso_fields:
                        if hasattr(self.pso_fields[key], "setCurrentText"):
                            self.pso_fields[key].setCurrentText(str(value))
                        else:
                            self.pso_fields[key].setText(str(value))
            
            # Update ASTRA fields, handling pick_offset specially
            if "astra" in config:
                for key, value in config["astra"].items():
                    # Skip special pick_offset handling for now
                    if key == "pick_offset":
                        continue
                    
                    if key in self.astra_fields:
                        if hasattr(self.astra_fields[key], "setCurrentText"):
                            self.astra_fields[key].setCurrentText(str(value))
                        else:
                            self.astra_fields[key].setText(str(value))
                
                # Special handling for pick_offset
                if "pick_offset" in config["astra"]:
                    pick_offset = config["astra"]["pick_offset"]
                    
                    # Check if we have the mode + custom fields
                    if "pick_offset_mode" in self.astra_fields and "pick_offset_custom" in self.astra_fields:
                        # If pick_offset is "center" or "leading-edge", set mode and clear custom
                        if pick_offset in ["center", "leading-edge"]:
                            self.astra_fields["pick_offset_mode"].setCurrentText(pick_offset)
                            self.astra_fields["pick_offset_custom"].setText("")
                            self.astra_fields["pick_offset_custom"].setEnabled(False)
                        # Otherwise it's a custom value
                        else:
                            self.astra_fields["pick_offset_mode"].setCurrentText("custom")
                            self.astra_fields["pick_offset_custom"].setText(str(pick_offset))
                            self.astra_fields["pick_offset_custom"].setEnabled(True)
                    # Fallback for backward compatibility
                    elif "pick_offset" in self.astra_fields:
                        if hasattr(self.astra_fields["pick_offset"], "setCurrentText"):
                            self.astra_fields["pick_offset"].setCurrentText(str(pick_offset))
                        else:
                            self.astra_fields["pick_offset"].setText(str(pick_offset))
            
            # Update Kalman fields
            if "kalman" in config:
                for key, value in config["kalman"].items():
                    if key in self.kalman_fields:
                        if hasattr(self.kalman_fields[key], "setCurrentText"):
                            self.kalman_fields[key].setCurrentText(str(value))
                        else:
                            self.kalman_fields[key].setText(str(value))
            
            # Refresh readiness indicators
            if hasattr(self.skyfit_instance, "checkASTRACanRun"):
                self.skyfit_instance.checkASTRACanRun()
            if hasattr(self.skyfit_instance, "checkKalmanCanRun"):
                self.skyfit_instance.checkKalmanCanRun()

        def selectFile(self):
            """Opens dialog to select ECSV/txt file"""
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "Select the ECSV or TXT file",
                "",
                "ECSV or TXT files (*.ecsv *.txt);;All files (*)"
            )
            if file_path:
                self.selected_file_label.setText(file_path)
                self.storeConfig()
                if self.load_picks_callback:
                    self.load_picks_callback(self.config)

        def _stopAstraWorker(self, hard_kill_timeout_ms=3000):
            """Try to stop Astra worker gracefully; escalate if needed."""
            if hasattr(self, "thread") and self.thread and self.thread.isRunning():
                try:
                    if hasattr(self, "worker") and self.worker:
                        # cooperative stop request
                        if hasattr(self.worker, "stop"):
                            self.worker.stop()
                    # ask the thread to finish its event loop
                    self.thread.requestInterruption()
                    self.thread.quit()
                    if not self.thread.wait(hard_kill_timeout_ms):
                        # last resort (unsafe): terminate
                        self.thread.terminate()
                        self.thread.wait(1000)
                except Exception:
                    pass  # don't block close on errors

        def _stopKalmanWorker(self, hard_kill_timeout_ms=3000):
            if hasattr(self, "kalman_worker") and self.kalman_worker and self.kalman_worker.isRunning():
                try:
                    # cooperative stop
                    if hasattr(self.kalman_worker, "stop"):
                        self.kalman_worker.stop()
                    self.kalman_worker.requestInterruption()
                    self.kalman_worker.quit()
                    self.kalman_worker.wait(hard_kill_timeout_ms)
                except Exception:
                    pass

        def _handleClose(self):
            # Stop background work
            self._stopKalmanWorker()
            self._stopAstraWorker()

            # Fire optional close callback
            if callable(self.on_close_callback):
                try:
                    self.on_close_callback()
                except Exception:
                    pass

        def closeEvent(self, event):
            self._is_closing = True
            # if you clear the handle on the parent, do it before finished signals run:
            if self.skyfit_instance is not None and getattr(self.skyfit_instance, "astra_dialog", None) is self:
                self.skyfit_instance.astra_dialog = None

            print("Closed ASTRA GUI - Aborting all threaded processes")
            # stop workers (your existing stop logic here)
            self._stopKalmanWorker()
            self._stopAstraWorker()
            super().closeEvent(event)

        def reject(self):
            # Triggered by ESC/window manager close as well
            self._handleClose()
            super().reject()

        def setRevertStatus(self, ready):
            """
            Sets the revert status button state.
            """
            self.set_prev_picks_button.setEnabled(ready)

        def setASTRAStatus(self, ready, hover_text=""):
            """
            Sets the ASTRA status dot color: green if ready, red if not.
            If ready == "WARN", sets color to yellow and text to READY.
            Optionally sets a tooltip (hover text) to inform the user.
            Disables the ASTRA button if not ready.
            """
            if ready == "WARN":
                status_text = "READY"
                color = "#FFC107"  # Yellow
                enable_btn = True
            elif ready == "PROCESSING":
                status_text = "RUNNING"
                color = "#2196F3"  # Blue
                enable_btn = False
            else:
                status_text = "READY" if ready else "NOT READY"
                color = "#4CAF50" if ready else "#F44336"  # Green or Red
                enable_btn = bool(ready)
            self.astra_status_dot.setText(status_text)
            self.astra_status_dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.astra_status_dot.setStyleSheet(
                f"background-color: {color}; color: white; border-radius: 6px; min-width: 80px; min-height: 20px;"
                "max-height: 40px; font-weight: bold;"
            )
            self.astra_status_dot.setToolTip(hover_text or "")
            self.run_astra_btn.setEnabled(enable_btn)

        def setKalmanStatus(self, ready, hover_text=""):
            """
            Sets the Kalman status dot color: green if ready, red if not.
            Optionally sets a tooltip (hover text) to inform the user.
            Disables the KALMAN button if not ready.
            """

            if ready == "WARN":
                status_text = "READY"
                color = "#FFC107"  # Yellow
                enable_btn = True
            elif ready == "PROCESSING":
                status_text = "RUNNING"
                color = "#2196F3"  # Blue
                enable_btn = False
            else:
                status_text = "READY" if ready else "NOT READY"
                color = "#4CAF50" if ready else "#F44336"  # Green or Red
                enable_btn = bool(ready)
            self.kalman_status_dot.setText(status_text)
            self.kalman_status_dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.kalman_status_dot.setStyleSheet(
                f"background-color: {color}; color: white; border-radius: 6px; min-width: 80px; min-height: 20px;" 
                "max-height: 40px; font-weight: bold;"
            )
            self.kalman_status_dot.setToolTip(hover_text or "")
            self.run_kalman_btn.setEnabled(enable_btn)

        def updateProgress(self, value):
            """Sets the progress bar to a given value
            args:
                - value (int): The value to set the progress bar to (0-100).
            """
            self.progress_bar.setValue(value)
        
        def storeConfig(self):
            """
            Stores the current configuration from the UI elements.
            """
            def _value_of(w):
                # QComboBox has currentText(); QLineEdit has text()
                return w.currentText() if hasattr(w, "currentText") else w.text()

            # PSO and Kalman straight-through
            pso = {k: _value_of(v) for k, v in self.pso_fields.items()}
            kalman = {k: _value_of(v) for k, v in self.kalman_fields.items()}

            # ASTRA: handle pick_offset specially
            astra = {}
            for k, v in self.astra_fields.items():
                if k not in ("pick_offset_mode", "pick_offset_custom"):
                    astra[k] = _value_of(v)

            # Resolve pick_offset final value
            if "pick_offset_mode" in self.astra_fields and "pick_offset_custom" in self.astra_fields:
                mode = self.astra_fields["pick_offset_mode"].currentText()
                if mode == "custom":
                    custom_val = self.astra_fields["pick_offset_custom"].text().strip()
                    # Store the FLOAT STRING itself, NOT the word 'custom'
                    astra["pick_offset"] = custom_val
                else:
                    astra["pick_offset"] = mode
            else:
                # Backward-compat fallback
                astra["pick_offset"] = _value_of(self.astra_fields.get("pick_offset", QLineEdit("leading-edge")))

            self.config = {
                "file_path": self.selected_file_label.text(),
                "pso":   pso,
                "astra": astra,
                "kalman": kalman,
            }

            # Store config in parent in case of close
            self.skyfit_instance.astra_config_params = self.config


        def getConfig(self):
            """Returns the ASTRA config object."""
            self.storeConfig()
            return self.config
        
        def startASTRAThread(self):
            """Creates and runs an ASTRA process on a seperate worker thread"""

            self.storeConfig()
            errors = self.checkConfig()
            if errors != {}:
                self.skyfit_instance.setMessageBox(title="ASTRA Configuration Error",
                                                message="\n".join(errors.values()),
                                                type='error')
                return

            config = self.getConfig()

            self.thread = QThread()
            self.worker = AstraWorker(config, self.skyfit_instance)
            print('ASTRA Object Created! Processing beginning (30-80 seconds)...')
            self.worker.moveToThread(self.thread)

            self.run_astra_btn.setEnabled(False)
            self.run_kalman_btn.setEnabled(False)
            self.file_picker_button.setEnabled(False)
            self.set_prev_picks_button.setEnabled(False)
            self.setASTRAStatus("PROCESSING", "ASTRA is running...")

            self.worker.progress.connect(self.updateProgress)

            self.thread.started.connect(self.worker.run)

            self.worker.results_ready.connect(
                self.skyfit_instance.integrateASTRAResults, 
                QtCore.Qt.ConnectionType.QueuedConnection
            )

            # Clean up and re-enable UI
            self.worker.finished.connect(self.thread.quit)
            self.worker.finished.connect(self.worker.deleteLater)
            self.thread.finished.connect(self.thread.deleteLater)
            

            # Restore interactivity
            self.worker.finished.connect(lambda: (not getattr(self, "_is_closing", False)) and self.file_picker_button.setEnabled(True))

            # Only call parent checks if THIS dialog is still the active one
            self.worker.finished.connect(lambda:
                (self.skyfit_instance is not None)
                and (getattr(self.skyfit_instance, "astra_dialog", None) is self)
                and self.skyfit_instance.checkASTRACanRun()
            )
            self.worker.finished.connect(lambda:
                (self.skyfit_instance is not None)
                and (getattr(self.skyfit_instance, "astra_dialog", None) is self)
                and self.skyfit_instance.checkKalmanCanRun()
            )
            self.worker.finished.connect(lambda:
                (self.skyfit_instance is not None)
                and (getattr(self.skyfit_instance, "astra_dialog", None) is self)
                and self.skyfit_instance.checkPickRevertCanRun()
            )

            self.thread.start()

        def setPreviousPicks(self):
            """Hits parent instance to revert picks to previous state"""
            self.skyfit_instance.reverseASTRAPicks()
        
        def checkFloat(self, value):
            """Checks if a value is castable to float"""
            try:
                float(value)
                return True
            except (ValueError, TypeError):
                return False

        def checkConfig(self):
            """Checks the config only has valid values"""
            config = self.getConfig()

            pso_ranges_and_types = {
                "w (0-1)": (0.0, 1.0, float),
                "c_1 (0-1)": (0.0, 1.0, float),
                "c_2 (0-1)": (0.0, 1.0, float),
                "max itter": (1, None, int),
                "n_particles": (1, None, int),
                "V_c (0-1)": (0.0, 1.0, float),
                "ftol": (0.0, 100.0, float),
                "ftol_itter": (1, None, int),
                "expl_c": (1.0, None, float),
                "P_sigma": (0.0, None, float)
            }

            astra_ranges_and_types = {
                "star_thresh": (0, None, float), "min SNR": (0, None, float),
                "P_crop": (0, None, float), "sigma_init (px)": (0.1, None, float), "sigma_max": (1, None, float),
                "L_max": (1, None, float), "Verbose": (True, False, bool), "photom_thresh": (0, 1, float),
                "Save Animation": (True, False, bool),
                # NOTE: only 'center' and 'leading-edge' are valid literals; 'custom' is resolved to a float string at store time
                "pick_offset": (["center", "leading-edge"], None, str)
            }
            kalman_ranges_and_types = {
                "Monotonicity": (True, False, bool), "sigma_xy (px)": (0, None, float), 
                "sigma_vxy (%)": (0, None, float), "save results": (True, False, bool)
            }

            errors = {}

            # Check PSO parameters
            for param, (min_val, max_val, param_type) in pso_ranges_and_types.items():
                value_str = config["pso"].get(param, "")
                try:
                    if param_type == bool:
                        value = value_str.strip().lower() == "true"
                        if value not in [True, False]:
                            errors[f"pso.{param}"] = f"{param} must be True or False, got {value_str}"
                    else:
                        value = param_type(value_str)
                        if min_val is not None and value < min_val:
                            errors[f"pso.{param}"] = f"{param} must be >= {min_val}, got {value}"
                        elif max_val is not None and value > max_val:
                            errors[f"pso.{param}"] = f"{param} must be <= {max_val}, got {value}"
                except (ValueError, TypeError):
                    errors[f"pso.{param}"] = f"{param} must be {param_type.__name__}, got {value_str}"

            # Check ASTRA parameters
            for param, (min_val, max_val, param_type) in astra_ranges_and_types.items():
                value_str = config["astra"].get(param, "")
                try:
                    if param == "pick_offset":
                        value = value_str.strip()
                        # Allow literals or a float
                        if value not in ["center", "leading-edge"] and self.checkFloat(value) is False:
                            errors[f"astra.{param}"] = (
                                f"{param} must be 'center', 'leading-edge', or a float; got {value_str}"
                            )
                    elif param_type == bool:
                        value = value_str.strip().lower() == "true"
                        if value not in [True, False]:
                            errors[f"astra.{param}"] = f"{param} must be True or False, got {value_str}"
                    else:
                        value = param_type(value_str)
                        if min_val is not None and value < min_val:
                            errors[f"astra.{param}"] = f"{param} must be >= {min_val}, got {value}"
                        elif max_val is not None and value > max_val:
                            errors[f"astra.{param}"] = f"{param} must be <= {max_val}, got {value}"
                except (ValueError, TypeError):
                    errors[f"astra.{param}"] = f"{param} must be {param_type.__name__}, got {value_str}"

            # Check Kalman parameters
            for param, (min_val, max_val, param_type) in kalman_ranges_and_types.items():
                value_str = config["kalman"].get(param, "")
                try:
                    if param_type == bool:
                        value = value_str.strip().lower() == "true"
                        if value not in [True, False]:
                            errors[f"kalman.{param}"] = f"{param} must be True or False, got {value_str}"
                    else:
                        value = param_type(value_str)
                        if min_val is not None and value < min_val:
                            errors[f"kalman.{param}"] = f"{param} must be >= {min_val}, got {value}"
                        elif max_val is not None and value > max_val:
                            errors[f"kalman.{param}"] = f"{param} must be <= {max_val}, got {value}"
                except (ValueError, TypeError):
                    errors[f"kalman.{param}"] = f"{param} must be {param_type.__name__}, got {value_str}"

            return errors


        def startKalmanThread(self):
            """Creates and runs a Kalman process on a separate worker thread"""

            self.storeConfig()
            errors = self.checkConfig()
            if errors != {}:
                self.skyfit_instance.setMessageBox(title="ASTRA Configuration Error",
                                                message="\n".join(errors.values()),
                                                type='error')
                return
            self.config = self.getConfig()

            self.run_kalman_btn.setEnabled(False)
            self.run_astra_btn.setEnabled(False)
            self.file_picker_button.setEnabled(False)
            self.set_prev_picks_button.setEnabled(False)
            self.setASTRAStatus("PROCESSING", "ASTRA is running...")

            self.kalman_worker = KalmanWorker(self.skyfit_instance, self.config)
            self.kalman_worker.progress.connect(self.updateProgress)
            self.kalman_worker.results_ready.connect(
                self.skyfit_instance.applyKalmanResults,
                QtCore.Qt.ConnectionType.QueuedConnection
            )

            # Restore interactivity
            self.kalman_worker.finished.connect(lambda: (not getattr(self, "_is_closing", False)) and self.file_picker_button.setEnabled(True))

            self.kalman_worker.finished.connect(lambda:
                (self.skyfit_instance is not None)
                and (getattr(self.skyfit_instance, "astra_dialog", None) is self)
                and self.skyfit_instance.checkASTRACanRun()
            )
            self.kalman_worker.finished.connect(lambda:
                (self.skyfit_instance is not None)
                and (getattr(self.skyfit_instance, "astra_dialog", None) is self)
                and self.skyfit_instance.checkKalmanCanRun()
            )
            self.kalman_worker.finished.connect(lambda:
                (self.skyfit_instance is not None)
                and (getattr(self.skyfit_instance, "astra_dialog", None) is self)
                and self.skyfit_instance.checkPickRevertCanRun()
            )

            self.kalman_worker.finished.connect(lambda: (not getattr(self, "_is_closing", False)) and self.updateProgress(100))

            self.kalman_worker.start()  

    class KalmanWorker(QThread):
        progress = pyqtSignal(int)
        finished = pyqtSignal()
        results_ready = pyqtSignal(object)

        def __init__(self, skyfit_instance, config):
            super().__init__()
            self.skyfit_instance = skyfit_instance
            self.config = config
            self._stop = False

        def stop(self):
            self._stop = True

        def _progress_guard(self, value):
            if self._stop or self.isInterruptionRequested():
                raise RuntimeError("Kalman aborted by user")
            self.progress.emit(value)

        def run(self):
            try:

                if self._stop or self.isInterruptionRequested():
                    self.finished.emit()
                    return
                
                result = self.skyfit_instance.runKalmanFromConfig(
                    self.config, progress_callback=self._progress_guard
                )

                if result is not None:
                    self.results_ready.emit(result)

            except Exception as e:
                print(f'Error running Kalman: {e}')

            finally:
                self.finished.emit()

    class AstraWorker(QObject):
        finished = pyqtSignal()
        progress = pyqtSignal(int)
        results_ready = pyqtSignal(object)

        def __init__(self, config, skyfit_instance):
            super().__init__()
            self.config = config
            self.skyfit_instance = skyfit_instance
            self._stop = False

        def stop(self):
            self._stop = True

        def _progress_guard(self, value):
            # Called by ASTRA during processing
            if self._stop:
                raise RuntimeError("ASTRA aborted by user")
            self.progress.emit(value)

        def run(self):
            # try:
            # Optional early exit
            if self._stop:
                print('early exit')
                self.finished.emit()
                return

            # Prepare data
            data_dict = self.skyfit_instance.prepareASTRAData(self.config)
            if data_dict is False or self._stop:
                print('no data dict')
                self.finished.emit()
                return

            # Run ASTRA; pass our guard so we can interrupt mid-flight
            astra = ASTRA(**data_dict, progress_callback=self._progress_guard)
            if self._stop:
                print('interupted')
                self.finished.emit()
                return

            astra.process()

            if not self._stop:
                self.results_ready.emit(astra)

    def launchASTRAGUI(run_astra_callback=None,
                        run_kalman_callback=None,
                        run_load_callback=None,
                        parent=None,
                        skyfit_instance=None,
                        on_close_callback=None):
        dialog = AstraConfigDialog(
            run_astra_callback=run_astra_callback,
            run_kalman_callback=run_kalman_callback,
            run_load_callback=run_load_callback,
            parent=parent,
            skyfit_instance=skyfit_instance,
            on_close_callback=on_close_callback
        )
        dialog.show()
        return dialog



class CalibrationFilesDialog(QtWidgets.QDialog):
    """Dialog showing calibration file state with per-file independent load/save controls.

    Each file type (Platepar, Config, Mask, Flat, Dark) has its own Load and Save buttons.
    Load picks a single source location. Save supports writing to multiple locations at once.
    """

    FILE_TYPES = ["Platepar", "Config", "Mask", "Flat", "Dark"]

    def __init__(self, plate_tool, parent=None):
        super().__init__(parent)
        self.plate_tool = plate_tool
        self.setWindowTitle("SkyFit2 - File Manager")
        self.setMinimumWidth(580)

        self._locations = []  # list of (label, resolved_path)
        self._buildLocationList()
        self._buildUI()

    # --- UI builder ---

    def _buildUI(self):
        """Build the dialog UI."""
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(4)
        layout.setContentsMargins(8, 8, 8, 8)

        # --- Station section with Open Folder / Open File buttons ---
        station_group = QtWidgets.QGroupBox("Station")
        station_vlayout = QtWidgets.QVBoxLayout(station_group)
        station_vlayout.setContentsMargins(8, 4, 8, 4)
        station_vlayout.setSpacing(2)

        folder_label = QtWidgets.QLabel("Data folder")
        folder_label.setStyleSheet("font-weight: bold;")
        station_vlayout.addWidget(folder_label)

        if self.plate_tool.hasData():
            path_text = self._shortenPath(self.plate_tool.dir_path)
        else:
            path_text = "(no data loaded)"
        self._station_path_label = QtWidgets.QLabel(path_text)
        self._station_path_label.setStyleSheet("color: gray; font-size: 11px;")
        self._station_path_label.setWordWrap(True)
        station_vlayout.addWidget(self._station_path_label)

        self._station_warning_label = QtWidgets.QLabel("")
        self._station_warning_label.setStyleSheet("color: #e65100; font-size: 11px;")
        self._station_warning_label.setWordWrap(True)
        self._station_warning_label.hide()
        station_vlayout.addWidget(self._station_warning_label)

        btn_row = QtWidgets.QHBoxLayout()
        folder_btn = QtWidgets.QPushButton("Open Folder...")
        file_btn = QtWidgets.QPushButton("Open File...")
        folder_btn.setFixedWidth(120)
        file_btn.setFixedWidth(120)
        folder_btn.clicked.connect(self._onOpenFolder)
        file_btn.clicked.connect(self._onOpenFile)
        btn_row.addWidget(folder_btn)
        btn_row.addWidget(file_btn)
        btn_row.addStretch()
        station_vlayout.addLayout(btn_row)

        self.extract_stars_checkbox = QtWidgets.QCheckBox("Extract stars if CALSTARS is missing")
        self.extract_stars_checkbox.setToolTip(
            "When a loaded folder has no CALSTARS file, automatically detect stars on all\n"
            "frames and write one. Uncheck to load the folder without star data instead\n"
            "(stars can still be detected later from the Star Detection tab).")
        self.extract_stars_checkbox.setChecked(getattr(self.plate_tool, 'auto_extract_calstars', False))
        self.extract_stars_checkbox.toggled.connect(self._onExtractStarsToggled)
        station_vlayout.addWidget(self.extract_stars_checkbox)

        layout.addWidget(station_group)

        # --- File sections ---
        self.sections = {}
        for ftype in self.FILE_TYPES:
            group = self._createFileSection(ftype)
            layout.addWidget(group)

        # --- Bottom buttons ---
        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.addStretch()
        close_btn = QtWidgets.QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)
        layout.addLayout(btn_layout)

        # Refresh initial state
        self._refreshAll()

    # --- Open folder / file methods ---

    def _onExtractStarsToggled(self, checked):
        """Remember whether to auto-extract stars when a folder has no CALSTARS file."""
        self.plate_tool.auto_extract_calstars = checked

    def _onOpenFolder(self):
        """Prompt to select a folder, warn about unsaved changes, and reload."""
        pt = self.plate_tool

        # Pick folder
        dir_path = str(QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select folder with FF/image files",
            pt.dir_path, QtWidgets.QFileDialog.Option.ShowDirsOnly))
        if not dir_path:
            return

        self._openPath(dir_path)

    def _onOpenFile(self):
        """Prompt to select a video file, warn about unsaved changes, and reload."""
        pt = self.plate_tool

        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select video file",
            pt.dir_path,
            "Video files (*.mp4 *.avi *.mkv *.mov);;"
            "All files (*)")
        if not path:
            return

        self._openPath(path)

    def _openPath(self, path):
        """Warn about unsaved changes and load the given path via changeStation."""
        pt = self.plate_tool

        # Warn about unsaved platepar (only if data is currently loaded)
        if pt.hasData() and pt.platepar_modified:
            reply = QtWidgets.QMessageBox.question(
                self, "Unsaved Changes",
                "The current platepar has unsaved changes.\nSave before changing station?",
                QtWidgets.QMessageBox.StandardButton.Save
                | QtWidgets.QMessageBox.StandardButton.Discard
                | QtWidgets.QMessageBox.StandardButton.Cancel,
                QtWidgets.QMessageBox.StandardButton.Save)
            if reply == QtWidgets.QMessageBox.StandardButton.Cancel:
                return
            if reply == QtWidgets.QMessageBox.StandardButton.Save:
                pt.savePlatepar()

        # Reload via changeStation
        success = pt.changeStation(path)

        if success:
            self._buildLocationList()
            self._station_path_label.setText(self._shortenPath(pt.dir_path))
            self._refreshAll()

    # --- Location helpers ---

    @staticmethod
    def _readStationId(directory):
        """Read stationID from .config in directory, or None on failure."""
        config_path = os.path.join(directory, ".config")
        if not os.path.isfile(config_path):
            return None
        try:
            cp = configparser.ConfigParser()
            cp.read(config_path)
            return cp.get("System", "stationID").strip()
        except Exception:
            return None

    def _detectStationFolder(self):
        """Detect the station folder by probing known paths for a .config with matching stationID.

        Probes in order:
            1. ~/source/Stations/<stationID>/
            2. ~/source/RMS/

        Returns:
            (label, path) tuple if a .config is found, or None.
            Label is "Station" if IDs match, or "Station (ID: <actual_id>)" if mismatched
            (only for ~/source/Stations/ — ~/source/RMS/ is silently skipped on mismatch).
        """
        pt = self.plate_tool
        if not pt.hasData():
            return None

        current_id = getattr(pt.config, 'stationID', None)
        if not current_id:
            return None

        home = os.path.expanduser("~")

        # 1. ~/source/Stations/<stationID>/ — show even on mismatch (directory name
        #    implies intent, warn user if .config inside disagrees)
        stations_dir = os.path.join(home, "source", "Stations", current_id)
        candidate_id = self._readStationId(stations_dir)
        if candidate_id is not None:
            if candidate_id == current_id:
                return ("Station", stations_dir)
            else:
                return ("Station (ID: {})".format(candidate_id), stations_dir)

        # 2. ~/source/RMS/ — only offer if the ID actually matches
        rms_dir = os.path.join(home, "source", "RMS")
        candidate_id = self._readStationId(rms_dir)
        if candidate_id == current_id:
            return ("Station", rms_dir)

        return None

    def _buildLocationList(self):
        """Build deduplicated list of known locations."""
        seen = set()
        entries = []

        def _add(label, path):
            if path is None:
                return
            resolved = os.path.realpath(path)
            if resolved not in seen:
                seen.add(resolved)
                entries.append((label, resolved))

        pt = self.plate_tool
        if pt.hasData():
            # 1. Data Folder (always first)
            _add("Data Folder", pt.dir_path)

            # 2. Station folder (detected from ~/source/Stations/<id>/ or ~/source/RMS/)
            station = self._detectStationFolder()
            if station is not None:
                _add(station[0], station[1])

            # 3. Config Source (if different from above)
            _add("Config Source", pt.config.config_file_path)

            # 4. RMS Root (if different from above, and not a foreign station)
            rms_root = pt.config.rms_root_dir
            rms_root_id = self._readStationId(rms_root) if rms_root else None
            if rms_root_id is None or rms_root_id == getattr(pt.config, 'stationID', None):
                _add("RMS Root", rms_root)

            # 5. Sticky custom locations from this session
            for custom_path in pt._file_manager_custom_locations:
                _add("Custom", custom_path)
        else:
            _add("RMS Root", getRmsRootDir())

        self._locations = entries

    @staticmethod
    def _shortenPath(path):
        """Shorten a path for display by replacing the home directory with ~."""
        home = os.path.expanduser("~")
        if path.startswith(home):
            return "~" + path[len(home):]
        return path

    def _locationMenuLabel(self, label, path):
        return "{} - {}".format(label, self._shortenPath(path))

    # --- Section UI builder ---

    def _createFileSection(self, ftype):
        """Create a group box for a single file type with independent Load/Save controls."""
        group = QtWidgets.QGroupBox()
        vlayout = QtWidgets.QVBoxLayout(group)
        vlayout.setContentsMargins(8, 4, 8, 4)
        vlayout.setSpacing(2)

        # Row 1: type name + status
        top = QtWidgets.QHBoxLayout()
        name_label = QtWidgets.QLabel(ftype)
        name_label.setStyleSheet("font-weight: bold;")
        status_label = QtWidgets.QLabel("")
        status_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        top.addWidget(name_label)
        top.addStretch()
        top.addWidget(status_label)
        vlayout.addLayout(top)

        # Row 2: source path
        source_label = QtWidgets.QLabel("")
        source_label.setStyleSheet("color: gray; font-size: 11px;")
        source_label.setWordWrap(True)
        vlayout.addWidget(source_label)

        # Row 3: Load / Save buttons
        btn_row = QtWidgets.QHBoxLayout()
        load_btn = QtWidgets.QPushButton("Load \u25BE")
        save_btn = QtWidgets.QPushButton("Save \u25BE")
        load_btn.setFixedWidth(100)
        save_btn.setFixedWidth(100)

        load_btn.clicked.connect(lambda checked, ft=ftype: self._showLoadMenu(ft, load_btn))
        save_btn.clicked.connect(lambda checked, ft=ftype: self._showSaveDialog(ft))

        btn_row.addWidget(load_btn)
        btn_row.addWidget(save_btn)
        btn_row.addStretch()
        vlayout.addLayout(btn_row)

        self.sections[ftype] = {
            'group': group,
            'status_label': status_label,
            'source_label': source_label,
            'load_btn': load_btn,
            'save_btn': save_btn,
        }

        return group

    # --- Refresh state display ---

    def _setStatus(self, ftype, status):
        """Set the status label for a file type with color coding.

        Status values:
            'Loaded'     - green, file is loaded and in sync with disk
            'Unsaved'    - amber, in-memory changes need saving
            'Not loaded' - gray, nothing present
        """
        label = self.sections[ftype]['status_label']
        label.setText(status)
        if status == "Loaded":
            label.setStyleSheet("color: #2e7d32; font-weight: bold;")  # green
        elif status == "Unsaved":
            label.setStyleSheet("color: #e65100; font-weight: bold;")  # amber
        else:
            label.setStyleSheet("color: gray;")

    def _refreshAll(self):
        """Refresh all sections from the current state."""
        pt = self.plate_tool

        if hasattr(self, '_station_path_label'):
            if pt.hasData():
                self._station_path_label.setText(self._shortenPath(pt.dir_path))
            else:
                self._station_path_label.setText("(no data loaded)")

        # Check for station ID mismatches (platepar vs config, and station folder)
        warnings = []
        if pt.hasData() and hasattr(pt, 'platepar') and pt.platepar is not None:
            pp_id = getattr(pt.platepar, 'station_code', None)
            cfg_id = getattr(pt.config, 'stationID', None)
            if pp_id and cfg_id and pp_id != cfg_id:
                warnings.append(
                    "Platepar station '{}' does not match config '{}'".format(pp_id, cfg_id))

        # Check if the detected station folder has a different stationID
        station = self._detectStationFolder()
        if station is not None:
            station_label = station[0]
            if station_label.startswith("Station (ID:"):
                warnings.append(
                    "Station folder has different ID: {}".format(station_label))

        if warnings:
            self._station_warning_label.setText("Warning: " + "; ".join(warnings))
            self._station_warning_label.show()
        else:
            self._station_warning_label.hide()

        # When no data is loaded, show empty state for all sections
        if not pt.hasData():
            for ftype in self.FILE_TYPES:
                self._setStatus(ftype, "Not loaded")
                self.sections[ftype]['source_label'].setText("(no data loaded)")
                self.sections[ftype]['load_btn'].setEnabled(False)
                self.sections[ftype]['save_btn'].setEnabled(False)
            return

        # Enable load/save buttons
        for ftype in self.FILE_TYPES:
            self.sections[ftype]['load_btn'].setEnabled(True)
            self.sections[ftype]['save_btn'].setEnabled(True)

        # Platepar
        pp_source = pt.platepar_file if pt.platepar_file else "(unsaved)"
        if pt.platepar_file and os.path.isfile(pt.platepar_file):
            pp_status = "Unsaved" if pt.platepar_modified else "Loaded"
        else:
            pp_status = "Unsaved"
        self.sections["Platepar"]["source_label"].setText(pp_source)
        self._setStatus("Platepar", pp_status)

        # Config
        cfg_source = pt.config.config_file_name if pt.config.config_file_name else "(unknown)"
        self.sections["Config"]["source_label"].setText(cfg_source)
        self._setStatus("Config", "Unsaved" if pt.isConfigModified() else "Loaded")

        # Mask
        if pt.mask_source_path:
            mask_unsaved = hasattr(pt, 'tab') and hasattr(pt.tab, 'mask') and pt.tab.mask.unsaved
            self.sections["Mask"]["source_label"].setText(pt.mask_source_path)
            self._setStatus("Mask", "Unsaved" if mask_unsaved else "Loaded")
        elif hasattr(pt, 'mask_polygons') and pt.mask_polygons:
            self.sections["Mask"]["source_label"].setText("(drawn, not saved)")
            self._setStatus("Mask", "Unsaved")
        else:
            self.sections["Mask"]["source_label"].setText("(not loaded)")
            self._setStatus("Mask", "Not loaded")

        # Flat
        if pt.flat_source_path and pt.flat_struct is not None:
            self.sections["Flat"]["source_label"].setText(pt.flat_source_path)
            self._setStatus("Flat", "Loaded")
        elif pt.flat_struct is not None:
            self.sections["Flat"]["source_label"].setText("(loaded)")
            self._setStatus("Flat", "Loaded")
        else:
            self.sections["Flat"]["source_label"].setText("(not loaded)")
            self._setStatus("Flat", "Not loaded")

        # Disable flat save if no source file to copy
        flat_can_save = (pt.flat_struct is not None and pt.flat_source_path
                         and os.path.isfile(pt.flat_source_path))
        self.sections["Flat"]["save_btn"].setEnabled(flat_can_save)
        if not flat_can_save:
            self.sections["Flat"]["save_btn"].setToolTip("No flat source file to copy")
        else:
            self.sections["Flat"]["save_btn"].setToolTip("")

        # Dark
        if pt.dark_source_path and pt.dark is not None:
            self.sections["Dark"]["source_label"].setText(pt.dark_source_path)
            self._setStatus("Dark", "Loaded")
        elif pt.dark is not None:
            self.sections["Dark"]["source_label"].setText("(loaded)")
            self._setStatus("Dark", "Loaded")
        else:
            self.sections["Dark"]["source_label"].setText("(not loaded)")
            self._setStatus("Dark", "Not loaded")

        # Disable dark save if no source file to copy
        dark_can_save = (pt.dark is not None and pt.dark_source_path
                         and os.path.isfile(pt.dark_source_path))
        self.sections["Dark"]["save_btn"].setEnabled(dark_can_save)
        if not dark_can_save:
            self.sections["Dark"]["save_btn"].setToolTip("No dark source file to copy")
        else:
            self.sections["Dark"]["save_btn"].setToolTip("")

    # --- Load: pick one location ---

    def _showLoadMenu(self, ftype, button):
        """Show a popup menu with known locations + Browse for loading a single file."""

        if not self.plate_tool.hasData():
            return

        menu = QtWidgets.QMenu(self)

        for label, path in self._locations:
            action = menu.addAction(self._locationMenuLabel(label, path))
            action.setData(path)

        menu.addSeparator()
        browse_action = menu.addAction("Browse...")
        browse_action.setData("__browse__")

        chosen = menu.exec_(button.mapToGlobal(button.rect().bottomLeft()))
        if chosen is None:
            return
        path = chosen.data()
        if path == "__browse__":
            path = self._browseForLoad(ftype)
            if not path:
                return
        self._loadFile(ftype, path)

    def _browseForLoad(self, ftype):
        """Open a file browser appropriate for the given file type."""
        start_dir = self.plate_tool.dir_path
        if ftype == "Platepar":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load Platepar", start_dir,
                "Platepar files (*.cal);;All files (*)")
            return path
        elif ftype == "Config":
            # Use folder picker — _loadFile will find .config in the selected directory
            path = str(QtWidgets.QFileDialog.getExistingDirectory(
                self, "Select folder containing config", start_dir,
                QtWidgets.QFileDialog.Option.ShowDirsOnly))
            return path
        elif ftype == "Mask":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load Mask", start_dir,
                "BMP files (*.bmp);;All files (*)")
            return path
        elif ftype == "Flat":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load Flat", start_dir,
                "Image files (*.png *.jpg *.bmp);;All files (*)")
            return path
        elif ftype == "Dark":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load Dark", start_dir,
                "Image files (*.png *.jpg *.bmp *.nef *.cr2);;All files (*)")
            return path
        return None

    def _loadFile(self, ftype, path):
        """Load a single file type from the given path (file or directory)."""
        pt = self.plate_tool
        result = None

        if ftype == "Platepar":
            if os.path.isdir(path):
                path = os.path.join(path, pt.config.platepar_name)
            if os.path.isfile(path):
                try:
                    # update=True only if UI is set up
                    update = hasattr(pt, 'tab')
                    pt.loadPlatepar(update=update, platepar_file=path)
                    pt.platepar_modified = False
                    result = "Platepar loaded from: " + path
                except Exception as e:
                    result = "Platepar load failed: " + repr(e)
            else:
                result = "Platepar not found: " + path

        elif ftype == "Config":
            if os.path.isdir(path):
                # Search for config files in the directory
                config_files = [f for f in os.listdir(path)
                    if f.endswith('.config') or f.endswith('.cfg')]
                if len(config_files) == 1:
                    path = os.path.join(path, config_files[0])
                elif len(config_files) > 1:
                    result = "Multiple config files found in: " + path
                else:
                    result = "No config file found in: " + path
            if result is None and os.path.isfile(path):
                try:
                    pt.config = cr.parse(path)
                    pt.initStarDetectionOverrides()

                    # The platepar in memory carries the location, resolution, gamma and station
                    # ID of the config that was active when it was loaded. Re-sync it so a fit
                    # and save after a config switch use the new config's values.
                    if pt.platepar is not None:
                        if pt.syncPlateparFromConfig(pt.platepar):
                            pt.platepar_modified = True
                        if hasattr(pt, 'tab'):
                            pt.updateStars()
                            pt.tab.param_manager.updatePlatepar()
                            pt.updateLeftLabels()

                    result = "Config loaded from: " + path
                except Exception as e:
                    result = "Config load failed: " + repr(e)
            elif result is None:
                result = "Config not found: " + path

        elif ftype == "Mask":
            if os.path.isdir(path):
                path = os.path.join(path, "mask.bmp")
            if os.path.isfile(path):
                try:
                    pt.loadMaskFromFile(path)
                    result = "Mask loaded from: " + path
                except Exception as e:
                    result = "Mask load failed: " + repr(e)
            else:
                result = "Mask not found: " + path

        elif ftype == "Flat":
            if os.path.isdir(path):
                # Search for known flat file names in the directory
                for fname in [pt.config.flat_file, "flat.png"]:
                    fpath = os.path.join(path, fname)
                    if os.path.isfile(fpath):
                        path = fpath
                        break
                else:
                    result = "Flat not found in: " + path

            if result is None:  # found a file
                try:
                    flat = loadFlat(*os.path.split(path), dtype=pt.img.data.dtype,
                                    byteswap=pt.img_handle.byteswap)
                    flat.flat_img = np.swapaxes(flat.flat_img, 0, 1)
                    if pt.img.data.shape != flat.flat_img.shape:
                        result = "Flat size mismatch: " + path
                    else:
                        pt.flat_struct = flat
                        pt.flat_source_path = path
                        pt.img.flat_struct = flat
                        pt.img_zoom.flat_struct = flat
                        pt.img.reloadImage()
                        pt.img_zoom.reloadImage()
                        result = "Flat loaded from: " + path
                except Exception as e:
                    result = "Flat load failed: " + repr(e)

        elif ftype == "Dark":
            if os.path.isdir(path):
                # Search for known dark file names in the directory
                for fname in [pt.config.dark_file, "dark.bmp", "dark.png"]:
                    fpath = os.path.join(path, fname)
                    if os.path.isfile(fpath):
                        path = fpath
                        break
                else:
                    result = "Dark not found in: " + path

            if result is None:  # found a file
                try:
                    dark = loadDark(*os.path.split(path), dtype=pt.img.data.dtype,
                                    byteswap=pt.img_handle.byteswap)
                    dark = dark.astype(pt.img.data.dtype).T
                    if pt.img.data.shape != dark.shape:
                        result = "Dark size mismatch: " + path
                    else:
                        pt.dark = dark
                        pt.dark_source_path = path
                        pt.img.dark = dark
                        pt.img_zoom.dark = dark
                        # Apply the dark to the flat if flatbiassub is set
                        if pt.flatbiassub and pt.flat_struct is not None:
                            pt.flat_struct.applyDark(dark)
                            pt.img.flat_struct = pt.flat_struct
                            pt.img_zoom.flat_struct = pt.flat_struct
                        pt.img.reloadImage()
                        pt.img_zoom.reloadImage()
                        result = "Dark loaded from: " + path
                except Exception as e:
                    result = "Dark load failed: " + repr(e)

        if result:
            print(result)
            is_error = "failed" in result.lower() or "not found" in result.lower()
            qmessagebox(title="Load " + ftype, message=result,
                         message_type="error" if is_error else "info")
            self._refreshAll()

    # --- Save: pick multiple locations ---

    def _showSaveDialog(self, ftype):
        """Show a small dialog with checkboxes for multi-location save."""
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Save {} to...".format(ftype))
        dlg.setMinimumWidth(400)
        layout = QtWidgets.QVBoxLayout(dlg)

        # Show what the save will write into the config, so nothing changes behind the user's back
        lm_checkbox = self._addConfigPreview(layout) if ftype == "Config" else None

        checkboxes = []
        for i, (label, path) in enumerate(self._locations):
            cb = QtWidgets.QCheckBox(self._locationMenuLabel(label, path))
            cb.setProperty("path", path)
            # Default targets: the Data Folder (keeps the calibration with the night) AND
            # the matching Station folder (deploys it to the live pipeline) - saving to
            # only one of them is the common mistake. A mismatched-ID station entry
            # ("Station (ID: ...)") stays unchecked; that one is a deliberate choice.
            if (i == 0) or (label == "Station"):
                cb.setChecked(True)
            layout.addWidget(cb)
            checkboxes.append(cb)

        # OK / Cancel
        btn_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        btn_box.accepted.connect(dlg.accept)
        btn_box.rejected.connect(dlg.reject)
        ok_btn = btn_box.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)

        def updateOkButton():
            ok_btn.setEnabled(any(cb.isChecked() for cb in checkboxes))

        for cb in checkboxes:
            cb.stateChanged.connect(updateOkButton)

        updateOkButton()

        # Browse button to add a custom location
        browse_btn = QtWidgets.QPushButton("Add location...")
        def on_browse():
            path = QtWidgets.QFileDialog.getExistingDirectory(
                dlg, "Select Directory", self.plate_tool.dir_path)
            if not path:
                return
            resolved = os.path.realpath(path)
            # If already in the list, just check it
            for cb in checkboxes:
                if cb.property("path") == resolved:
                    cb.setChecked(True)
                    return
            # Add new checkbox
            cb = QtWidgets.QCheckBox("Custom - {}".format(self._shortenPath(resolved)))
            cb.setProperty("path", resolved)
            cb.setChecked(True)
            cb.stateChanged.connect(updateOkButton)
            layout.insertWidget(len(checkboxes), cb)
            checkboxes.append(cb)
            # Persist for future use across dialog open/close within this session
            if resolved not in self.plate_tool._file_manager_custom_locations:
                self.plate_tool._file_manager_custom_locations.append(resolved)
            self._locations.append(("Custom", resolved))
            updateOkButton()

        browse_btn.clicked.connect(on_browse)
        layout.addWidget(browse_btn)

        layout.addWidget(btn_box)

        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            paths = [cb.property("path") for cb in checkboxes if cb.isChecked()]
            if paths:
                save_lm = (lm_checkbox is not None) and lm_checkbox.isChecked()
                self._saveFile(ftype, paths, save_lm=save_lm)


    def _addConfigPreview(self, layout):
        """ Tabulate the values a config save will write, as current -> new.

        The tuned catalog limiting magnitude gets a checkbox of its own, as it is only written on
        request. Returns that checkbox, or None if the LM was not tuned in this session.
        """
        pt = self.plate_tool

        group = QtWidgets.QGroupBox("Values written to the config")
        grid = QtWidgets.QGridLayout(group)
        grid.setHorizontalSpacing(10)
        grid.setColumnStretch(4, 1)

        for col, title in [(0, "Parameter"), (1, "Current"), (3, "New")]:
            header = QtWidgets.QLabel(title)
            header.setFont(self._boldFont(header))
            if col == 1:
                header.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                                    | QtCore.Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(header, 0, col)

        def addRow(row, name_widget, old_str, new_str, note=""):
            """ Fill one table row, bolding the new value when it differs from the current one. """

            grid.addWidget(name_widget, row, 0)

            old_label = QtWidgets.QLabel(old_str)
            old_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                                   | QtCore.Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(old_label, row, 1)

            # Unchanged values are written too, but showing "400 -> 400" is only noise
            if old_str != new_str:
                grid.addWidget(QtWidgets.QLabel("->"), row, 2)

                new_label = QtWidgets.QLabel(new_str)
                new_label.setFont(self._boldFont(new_label))
                grid.addWidget(new_label, row, 3)

            if note:
                note_label = QtWidgets.QLabel(note)
                note_label.setFont(self._italicFont(note_label))
                grid.addWidget(note_label, row, 4)

        # Star extraction parameters (and the camera gamma), always written. The format of
        #   each entry matches what _writeStarDetectionConfig puts in the file.
        row = 1
        for key, fmt, new_value in [
                ("star_gate_factor", "{:.1f}", pt.override_star_gate_factor),
                ("segment_radius", "{}", pt.override_segment_radius),
                ("max_stars", "{}", pt.configMaxStars()),
                ("max_global_intensity", "{}", pt.override_max_global_intensity),
                ("neighborhood_size", "{}", pt.override_neighborhood_size),
                ("max_feature_ratio", "{}", pt.override_max_feature_ratio),
                ("roundness_threshold", "{}", pt.override_roundness_threshold),
                ("gamma", "{:.4f}", pt.override_gamma)]:

            note = ""

            # Compare the strings that end up in the file, not the numbers
            old_value = getattr(pt.config, key, None)
            if key == "gamma" and pt._original_config_gamma is not None:
                # With the override on, config.gamma follows the slider - show the file's value
                old_value = pt._original_config_gamma
            try:
                old_str = fmt.format(old_value) if old_value is not None else "?"
            except (ValueError, TypeError):
                old_str = str(old_value)

            addRow(row, QtWidgets.QLabel(key), old_str, fmt.format(new_value), note=note)
            row += 1

        # The catalog LM is only offered when the tuner found one. Everything else that moves the LM
        #   (the spinboxes, the R/F keys, plate fitting) is a working value that must not be saved,
        #   or the LM that recalibration uses would drift with every save.
        lm_checkbox = None
        if getattr(pt, 'catalog_lm_tuned', False) and hasattr(pt, 'tuned_cat_lim_mag'):

            lm_checkbox = QtWidgets.QCheckBox("catalog_mag_limit")
            lm_checkbox.setChecked(True)
            lm_checkbox.setToolTip("Recalibration matches stars down to this magnitude. "
                                   "Uncheck to keep the value already in the config.")

            addRow(row, lm_checkbox, str(getattr(pt.config, 'catalog_mag_limit', "?")),
                   "{:.1f}".format(pt.tuned_cat_lim_mag), note="tuned")

        layout.addWidget(group)

        return lm_checkbox


    @staticmethod
    def _boldFont(widget):
        """ Return the widget's font, in bold. """
        font = widget.font()
        font.setBold(True)
        return font


    @staticmethod
    def _italicFont(widget):
        """ Return the widget's font, in italics. """
        font = widget.font()
        font.setItalic(True)
        return font


    def _saveFile(self, ftype, target_dirs, save_lm=False):
        """Save a single file type to one or more target directories."""
        pt = self.plate_tool
        results = []

        for target_dir in target_dirs:
            if ftype == "Platepar":
                try:
                    dest = os.path.join(target_dir, pt.config.platepar_name)
                    pt.platepar.write(dest, fmt=pt.platepar_fmt, fov=computeFOVSize(pt.platepar))
                    pt.platepar_modified = False
                    results.append("Platepar saved to: " + dest)
                except Exception as e:
                    results.append("Platepar save to {} failed: {}".format(target_dir, repr(e)))

            elif ftype == "Config":
                try:
                    src = pt.config.config_file_name
                    dest = os.path.join(target_dir, os.path.basename(src))

                    # Only write the catalog LM if it was tuned and the user kept it checked
                    catalog_lm = pt.tuned_cat_lim_mag if save_lm else None

                    if os.path.realpath(src) != os.path.realpath(dest):
                        # Copy the config to the target, then write overrides into the copy
                        shutil.copy2(src, dest)
                        pt._writeStarDetectionConfig(dest, catalog_mag_limit=catalog_lm)
                    else:
                        # Same file — write overrides in-place (backup handled by _writeStarDetectionConfig)
                        pt._writeStarDetectionConfig(dest, catalog_mag_limit=catalog_lm)
                    # Sync in-memory config attrs so modified state is cleared
                    pt.config.star_gate_factor = pt.override_star_gate_factor
                    pt.config.neighborhood_size = pt.override_neighborhood_size
                    pt.config.max_stars = pt.configMaxStars()
                    pt.config.max_global_intensity = pt.override_max_global_intensity
                    pt.config.gamma = pt.override_gamma
                    pt._original_config_gamma = pt.override_gamma
                    pt.config.segment_radius = pt.override_segment_radius
                    pt.config.max_feature_ratio = pt.override_max_feature_ratio
                    pt.config.roundness_threshold = pt.override_roundness_threshold
                    if catalog_lm is not None:
                        # Match the one decimal the file holds
                        pt.config.catalog_mag_limit = round(catalog_lm, 1)
                    pt._updateConfigSaveButtonState()
                    results.append("Config saved to: " + dest)
                except Exception as e:
                    results.append("Config save to {} failed: {}".format(target_dir, repr(e)))

            elif ftype == "Mask":
                try:
                    dest = os.path.join(target_dir, "mask.bmp")
                    mask_img = pt.generateMaskImage(mode='detection')
                    cv2.imwrite(dest, mask_img)
                    pt.mask_source_path = dest
                    if hasattr(pt, 'tab') and hasattr(pt.tab, 'mask'):
                        pt.tab.mask.setUnsaved(False)
                    results.append("Mask saved to: " + dest)
                except Exception as e:
                    results.append("Mask save to {} failed: {}".format(target_dir, repr(e)))

            elif ftype == "Flat":
                if pt.flat_source_path and os.path.isfile(pt.flat_source_path):
                    try:
                        dest = os.path.join(target_dir, os.path.basename(pt.flat_source_path))
                        if os.path.realpath(pt.flat_source_path) != os.path.realpath(dest):
                            shutil.copy2(pt.flat_source_path, dest)
                            results.append("Flat copied to: " + dest)
                        else:
                            results.append("Flat: source and destination are the same, skipped.")
                    except Exception as e:
                        results.append("Flat save to {} failed: {}".format(target_dir, repr(e)))
                else:
                    results.append("Flat: no source file to copy.")

            elif ftype == "Dark":
                if pt.dark_source_path and os.path.isfile(pt.dark_source_path):
                    try:
                        dest = os.path.join(target_dir, os.path.basename(pt.dark_source_path))
                        if os.path.realpath(pt.dark_source_path) != os.path.realpath(dest):
                            shutil.copy2(pt.dark_source_path, dest)
                            results.append("Dark copied to: " + dest)
                        else:
                            results.append("Dark: source and destination are the same, skipped.")
                    except Exception as e:
                        results.append("Dark save to {} failed: {}".format(target_dir, repr(e)))
                else:
                    results.append("Dark: no source file to copy.")

        if results:
            msg = "\n".join(results)
            print(msg)
            has_error = any("failed" in r.lower() for r in results)
            if has_error:
                qmessagebox(title="Save " + ftype, message=msg, message_type="error")
            self._refreshAll()
            pt.updateFileManagerButton()


class QFOVinputDialog(QtWidgets.QDialog):

    lenses = "none"
    lenses_vbox = None

    def __init__(self, *args, **kwargs):
        super(QFOVinputDialog, self).__init__(*args, **kwargs)

        self.setWindowTitle("Pointing information")

        btn = QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel

        buttonBox = QtWidgets.QDialogButtonBox(btn)
        buttonBox.accepted.connect(self.accept)
        buttonBox.rejected.connect(self.reject)

        self.azim_edit = QtWidgets.QLineEdit(self)
        self.alt_edit = QtWidgets.QLineEdit(self)
        self.rot_edit = QtWidgets.QLineEdit(self)


        azim_validator = QtGui.QDoubleValidator(-180, 360, 9)
        azim_validator.setNotation(QtGui.QDoubleValidator.Notation.StandardNotation)
        self.azim_edit.setValidator(azim_validator)

        alt_validator = QtGui.QDoubleValidator(0, 90, 9)
        alt_validator.setNotation(QtGui.QDoubleValidator.Notation.StandardNotation)
        self.alt_edit.setValidator(alt_validator)

        rot_validator = QtGui.QDoubleValidator(-180, 360, 9)
        rot_validator.setNotation(QtGui.QDoubleValidator.Notation.StandardNotation)
        self.rot_edit.setValidator(rot_validator)

        layout = QtWidgets.QVBoxLayout(self)

        layout.addWidget(QtWidgets.QLabel("Please enter FOV centre (degrees),\nAzimuth +E of due N\nRotation from vertical"))

        formlayout = QtWidgets.QFormLayout()
        formlayout.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)

        formlayout.addRow("Azimuth", self.azim_edit)
        formlayout.addRow("Altitude", self.alt_edit)
        formlayout.addRow("Rotation", self.rot_edit)
        layout.addLayout(formlayout)

        # Reference lenses options
        groupbox = QtWidgets.QGroupBox("Template lenses:")
        groupbox.setCheckable(False)
        layout.addWidget(groupbox)

        self.lenses_vbox = QtWidgets.QVBoxLayout()
        groupbox.setLayout(self.lenses_vbox)

        fov = QtWidgets.QRadioButton("No distortion (default)")
        fov.lenses = "none"
        fov.setChecked(True)
        fov.toggled.connect(self.lensesSelected)
        self.lenses_vbox.addWidget(fov)

        layout.addWidget(buttonBox)
        self.setLayout(layout)

    def loadLensTemplates(self, config, data_dir, width, height):
        """ Load the lens templates and add them to the dialog box. The provided resolution will be used to
            enable only the templates with the same resolution.

        Arguments:
            width: [int] Image width.
            height: [int] Image height.
        """

        print()
        print('Loading platepar templates from:')
        print(" ", config.platepar_template_dir)
        print(" ", data_dir)

        # Find all template_*.cal files in both the data and config directories
        platepar_template_files = []
        for root_dir in [config.platepar_template_dir, data_dir]:
            for template_file in glob.glob(os.path.join(root_dir, 'template_*.cal')):
                platepar_template_files.append(template_file)


        # Load the lens templates
        templates = []
        for template_path in platepar_template_files:

            with open(template_path) as f:
                data = json.load(f)

            if ('template_metadata' not in data) or \
                     ('description' not in data['template_metadata']):
                
                print('WARNING: Missing or invalid "template_metadata" section in file ' + template_file)

                continue

            templates.append({
                       'description' : data['template_metadata']['description'],
                       'X_res' : data['X_res'],
                       'Y_res' : data['Y_res'],
                       'file_name' : template_path
                      })
        templates.sort(key=lambda x: x['description'])

        # add lenses options to the dialog box
        for template in templates:
            fov = self.createTemplateLensOption(template['file_name'], template['description'])

            # enable option if resolution is compatible
            if template['X_res'] == width and template['Y_res'] == height:
                fov.setEnabled(True)

    def createTemplateLensOption(self, lenses_id, lenses_description):

        fov = QtWidgets.QRadioButton(lenses_description)
        fov.lenses = lenses_id
        fov.setEnabled(False)
        fov.toggled.connect(self.lensesSelected)
        self.lenses_vbox.addWidget(fov)
        return fov

    def lensesSelected(self):
        radioButton = self.sender()
        if radioButton.isChecked():
            self.lenses = radioButton.lenses


    def getInputs(self):

        try:
            azim = float(self.azim_edit.text())%360

        except ValueError:
            print("Azimuth could not be read as a number! Assuming 90 deg.")
            azim = 90


        try:
            alt = float(self.alt_edit.text())
        
        except ValueError:
            print("Altitude could not be read as a number! Assuming 45 deg.")
            alt = 45

        # Read the rotation
        rot_text = self.rot_edit.text()
        if rot_text:
            rot = float(rot_text)%360
        else:
            # If the rotation is not given, set it to 0
            rot = 0

        lenses = self.lenses

        return azim, alt, rot, lenses


class GeoPoints(object):
    def __init__(self, geo_points_input):

        self.geo_points_input = geo_points_input

        # Geo coordinates (degrees, meters)
        self.names = []
        self.lat_data = []
        self.lon_data = []
        self.ele_data = []

        # True equatorial coordinates of the points as seen from the station (degrees, J2000)
        self.ra_data = []
        self.dec_data = []

        # The same points expressed as plate fit references. A ground point is close enough that its light
        #   is not measurably refracted, so the refraction that the plate applies has to be taken out of
        #   its coordinates first (see targetRaDecToPlateRaDec). Without this the fit would place the
        #   points where a star in the same direction would be seen, which is up to a full refraction away.
        self.ra_plate_data = []
        self.dec_plate_data = []

        # Load the points from a file
        self.load()


    def load(self):
        """ Load the geo catalog file. """
        
        if os.path.isfile(self.geo_points_input):
            with open(self.geo_points_input) as f:
                for line in f:

                    # Skip comments
                    if line.startswith("#"):
                        continue

                    line = line.replace('\n', '').replace('\r', '')
                    line = line.split(',')

                    name, lat, lon, ele = line

                    self.names.append(name)
                    self.lat_data.append(float(lat))
                    self.lon_data.append(float(lon))
                    self.ele_data.append(float(ele))




    def update(self, platepar, jd):
        """ Project points to the observer's point of view.

        Arguments:
            platepar: [Platepar object] Astrometry parameters. Only the station location and the refraction
                settings are used.
            jd: [float] Julian date.
        """

        # Reset RA/Dec array
        self.ra_data = []
        self.dec_data = []

        # Compute ECI coordinates of the observer's location
        ref_eci = geo2Cartesian(platepar.lat, platepar.lon, platepar.elev, jd)

        for name, lat, lon, elev in zip(self.names, self.lat_data, self.lon_data, self.ele_data):

            # Compute ECI coordinates of the current point
            eci = geo2Cartesian(lat, lon, elev, jd)

            # Compute the vector pointing from the reference position to the current position
            eci_point = np.array(eci) - np.array(ref_eci)

            # Compute ra/dec in radians
            ra, dec = vector2RaDec(eci_point)

            # # Compute alt/az
            # azim, alt = raDec2AltAz(np.radians(ra), np.radians(dec), jd, np.radians(platepar.lat), \
            #     np.radians(platepar.lon))

            # print("{:>25s}, {:8.3f}, {:7.3f}".format(name, np.degrees(azim), np.degrees(alt)))


            # Precess RA/Dec to J2000
            # The vector was built with the apparent sidereal time, so it is true of date; nutation and
            #   precession both have to come out on the way to J2000
            ra, dec = j2000FromTrueOfDate(jd, np.radians(ra), np.radians(dec))

            self.ra_data.append(np.degrees(ra))
            self.dec_data.append(np.degrees(dec))


        self.ra_data = np.array(self.ra_data)
        self.dec_data = np.array(self.dec_data)

        # Take out the refraction that the plate applies, as the light of a ground point is not refracted
        self.ra_plate_data, self.dec_plate_data = targetRaDecToPlateRaDec(self.ra_data, self.dec_data, jd, \
            platepar, refraction_fraction=0.0)


# CatalogStar, GeoPoint, and PairedStars are now imported from RMS.Astrometry.StarClasses


def savedFramesStationConfig(dir_path):
    """ Config file of the station which saved the frames in the given folder (e.g. FramesFiles/<year>).
        Such folders hold no config file, but the frames carry the station code in their names.

    Arguments:
        dir_path: [str] Path to the folder or to a file in it.

    Return:
        [str] Path to the .config in the station folder (~/source/Stations/<station code>), None if the
            folder has a config file of its own, holds no saved frames, or the station folder is not
            there.
    """

    if os.path.isfile(dir_path):
        dir_path = os.path.dirname(dir_path)

    if not os.path.isdir(dir_path):
        return None

    try:
        if any(file_name.endswith('.config') or file_name.endswith('dfnstation.cfg')
            for file_name in os.listdir(dir_path)):
            return None

        station_id = rmsFramesStation(dir_path)

    except OSError:
        return None

    if station_id is None:
        return None

    config_path = os.path.join(os.path.expanduser("~"), "source", "Stations", station_id, ".config")

    if CalibrationFilesDialog._readStationId(os.path.dirname(config_path)) != station_id:
        return None

    return config_path


class ImageReadSignal(QtCore.QObject):
    """ Carries an FF file read on a background thread back to the GUI thread. """

    # img_handle the file belongs to, file name, loaded FF struct (None if the read failed)
    loaded = QtCore.Signal(object, object, object)


class OperationCancelled(Exception):
    """ Raised inside a cancellable long-running operation when the user presses Stop. """
    pass


class PlateTool(QtWidgets.QMainWindow):
    def __init__(self, input_path=None, config=None, beginning_time=None, fps=None, gamma=None,
        use_fr_files=False, geo_points_input=None, startUI=True, mask=None, nobg=False, peribg=False,
        flipud=False, flatbiassub=False, exposure_ratio=1.0, show_sattracks=False, tle_file=None):
        """ SkyFit interactive window.

        Arguments:
            input_path: [str] Absolute path to the directory containing FF or image files, or a path to a
                video file. None to start empty.
            config: [Config struct] None to use default config.

        Keyword arguments:
            beginning_time: [datetime] Datetime of the video beginning. Optional, only can be given for
                video input formats.
            fps: [float] Frames per second, used only when images in a folder are used.
            gamma: [float] Camera gamma. None by default, then it will be used from the platepar file or
                config.
            use_fr_files: [bool] Include FR files together with FF files. False by default.
            geo_points_input: [str] Path to a file with a list of geo coordinates which will be projected on
                the image as seen from the perspective of the observer.
            startUI: [bool] Start the GUI. True by default.
            mask: [str] Path to a mask file.
            nobg: [bool] Do not subtract the background for photometry. False by default.
            peribg: [bool] Perform background subtraction using the average of the pixels adjacent to the
                coloured mask instead of the avepixel. False by default.
            flipud: [bool] Flip the image upside down. False by default.
            flatbiassub: [bool] Subtract flat and bias frames. False by default.
            exposure_ratio: [float] Exposure ratio between stars and meteors. Used for magnitude scaling of
                meteors observed on long exposure images with shutters. The correct exp. ratio is already
                automatically applied for DFN images. 1.0 by default.
            show_sattracks: [bool] Show satellite tracks. False by default.
            tle_file: [str] Path to a TLE file for satellite tracks.
        """

        super(PlateTool, self).__init__()

        # Mode of operation - skyfit for fitting astrometric plates, manualreduction for manual picking
        #   of position on frames and photometry
        self.mode = 'skyfit'
        self.mode_list = ['skyfit', 'manualreduction']

        # Round-trip error overlay (heatmap of fwd/rev transform disagreement across the image)
        self.error_overlay_enabled = True  # Default: ON
        self.error_overlay_item = None  # Store QGraphicsPixmapItem for error overlay
        self.error_overlay_grid = None  # Cached error grid (recomputed when the platepar changes)
        self.error_overlay_pixmap = None  # Cached pixmap for error overlay
        self.error_overlay_pixmap_threshold = None  # Threshold the cached pixmap was built with
        self.error_overlay_stride = 20  # Compute error every N pixels for performance
        self.error_overlay_threshold = 0.5  # Errors below this (px) are fully transparent
        self.error_overlay_needs_update = True  # Flag to track if overlay needs recomputation

        # Handle empty construction (no input path or config)
        if config is None:
            config = cr.Config()

        self.input_path = input_path
        if input_path is not None:
            if os.path.isfile(self.input_path):
                self.dir_path = os.path.dirname(self.input_path)
            else:
                self.dir_path = self.input_path
        else:
            # Default directory for empty start
            rms_data_dir = os.path.expanduser("~/RMS_data")
            self.dir_path = rms_data_dir if os.path.isdir(rms_data_dir) else os.path.expanduser("~")

        self.config = config

        # Store original catalog file and band ratios for "Config Default" option.
        # When the user switches catalogs via the dropdown, onCatalogChanged()
        # restores these so the magnitude filter uses the same bands as on startup
        # (rather than falling back to V-band only).
        self._original_catalog_file = self.config.star_catalog_file
        self._original_band_ratios = self.config.star_catalog_band_ratios

        # Force the CV2 backend when SkyFit is being used
        self.config.media_backend = 'cv2'

        # Store forced time of first frame
        self.beginning_time = beginning_time

        # Store the background subtraction flag
        self.no_background_subtraction = nobg

        # Store the peripheric background subtraction flag
        self.peripheral_background_subtraction = peribg

        # Store the flip upside down flag
        self.flipud = flipud

        # Store the flat and bias subtraction flag
        self.flatbiassub = flatbiassub

        # Store the exposure ratio
        self.exposure_ratio = exposure_ratio

        # Extract the directory path if a file was given
        if os.path.isfile(self.dir_path):
            self.dir_path, _ = os.path.split(self.dir_path)

        # If camera gamma was given, change the value in config
        if gamma is not None:
            config.gamma = gamma

        # If the FPS was given, change the FPS in the config file
        self.fps = fps
        if self.fps is not None:
            config.fps = fps

        self.use_fr_files = use_fr_files

        
        # Load the file with geo points, if given
        self.geo_points_input = geo_points_input
        
        self.geo_points_obj = None

        if self.geo_points_input is not None:
            
            if os.path.isfile(self.geo_points_input):
                self.geo_points_obj = GeoPoints(self.geo_points_input)
                print("Geo points loaded from:", self.geo_points_input)

            else:
                print("The file with geo points does not exist:", self.geo_points_input)


        # Measure points on the ground, not on the sky
        self.meas_ground_points = False

        # Do the astrometric pick and the photometry in a single click
        self.single_click_photometry = False

        # Star picking mode variables
        self.star_aperture_radius = 5
        self.x_centroid = self.y_centroid = self.star_fwhm = self.snr_centroid = None
        self.saturated_centroid = False
        self.closest_type = None
        self.closest_cat_star_indx = None
        self.closest_planet_indx = None

        # List of paired image and catalog stars
        self.pick_list = {}
        self.paired_stars = PairedStars()
        self.residuals = None

        # Positions of the mouse cursor
        self.mouse_x = 0
        self.mouse_y = 0

        # Key increment
        self.key_increment = 1.0
        
        # Init a blank platepar
        self.platepar = Platepar()

        # Platepar format (json or txt)
        self.platepar_fmt = None

        # Store the mask
        self.mask = mask

        # Last directory used for loading masks (for file dialog)
        self.last_mask_dir = None

        # Flat field
        self.flat_struct = None

        # Source path tracking for calibration files dialog
        self.platepar_modified = False
        self.mask_source_path = None
        self.flat_source_path = None
        self.dark_source_path = None

        # Sticky custom locations for the File Manager save dialog (survives dialog close/reopen)
        self._file_manager_custom_locations = []

        # Dark frame
        self.dark = None

        # Image coordinates of catalog stars
        self.catalog_x = self.catalog_y = None
        self.catalog_x_filtered = self.catalog_y_filtered = None
        self.mag_band_string = ''

        # Flag indicating that the first platepar fit has to be done
        self.first_platepar_fit = True

        # Flag indicating that only the pointing will be fit, not the distortion
        self.fit_only_pointing = False

        # Flag indicating that the scale will not be fit
        self.fixed_scale = False

        # Flag indicating that the astrometry will be automatically re-fit when the station is moved (only 
        #   when geopoints are available)
        self.station_moved_auto_refit = False

        # Photometry parameters
        self.photom_fit_stddev = None
        self.photom_fit_resids = None

        # Figure references for toggling Astrometry/Photometry windows
        self.fig_astrometry = None
        self.fig_photometry = None

        # Compute the saturation threshold
        self.saturation_threshold = int(round(0.98*(2**self.config.bit_depth - 1)))

        # ASTRA class variables
        if ASTRA_IMPORTED:

            # List of large pick changes (import, ASTRA, kalman) to support reversion
            self.previous_picks = []

            # Initialize the ASTRA dialog reference
            self.astra_dialog = None
            self.astra_config_params = None

        # Satellite tracks config
        self.show_sattracks = show_sattracks
        self.auto_compute_sattracks = show_sattracks  # Enable auto-compute if satellite tracks requested
        self.tle_file = tle_file
        self.satellite_tracks = []
        
        # Cache for FOV polygon to avoid recomputation
        self.fov_poly_cache = None
        self.fov_poly_jd = None

        self.sat_track_curves = []
        self.sat_track_labels = []
        self.sat_track_arrows = []
        self.sat_markers = []

        if self.show_sattracks:
             if SKYFIELD_AVAILABLE:
                print("Satellite tracks enabled.")
             else:
                print("WARNING: --sattracks requested but skyfield not installed.")
                self.show_sattracks = False


    
        ###################################################################################################

        # Display options
        self.show_spectral_type = False
        self.show_star_names = False
        self.apparent_mag_corr_enabled = False
        self.label_mag_limit = 5.0
        self.show_constellations = False
        self.selected_stars_visible = True

        # Whether to extract stars automatically when a loaded folder has no CALSTARS file. Off unless asked
        # (toggled from the File Manager)
        self.auto_extract_calstars = False

        # Last runInBackground worker thread - checked on window close so an abandoned
        # operation doesn't keep the process alive
        self._background_thread = None
        # User multiplier for the automatically computed geo point marker size
        self.geo_marker_scale = 1.0

        # Star detection override parameters
        self.star_detection_override_enabled = False  # Use override parameters instead of CALSTARS
        self.star_detection_override_data = {}  # Store re-detected stars per FF file
        self.ignore_calstars = False  # Night-wide steps use only the re-detected frames
        self.override_star_gate_factor = 3.0
        self.override_neighborhood_size = 10
        self.override_max_stars = 800
        self.override_config_max_stars = 400
        self.override_max_global_intensity = 230
        self.override_gamma = 1.0
        self.override_segment_radius = 4
        self.override_max_feature_ratio = 0.8
        self.override_roundness_threshold = 0.5
        self._original_config_gamma = None  # Store original config gamma for restoration

        # Mask drawing state
        self.mask_draw_mode = False
        self.mask_current_polygon = []  # Points being drawn
        self.mask_polygons = []  # List of completed polygons
        self.mask_dragging_vertex = None  # (polygon_idx, vertex_idx) or ('current', vertex_idx)

        # The mask tab edits two independent masks: 'detection' (mask.bmp) and 'occluder' (directions
        #   a physical plate in front of the lens should block). The mask_* attributes always hold the
        #   one being edited, the other one is kept in mask_stashed.
        self.mask_edit_mode = 'detection'
        self.mask_stashed = {}

        # Brush mask state
        self.mask_brush_mode = False
        self.mask_brush_radius = 20
        self.mask_brush_painting = False
        self.mask_brush_erasing = False
        self.mask_brush_last_pos = None
        self.mask_paint_layer = None
        self.mask_brush_stroke_history = []
        self.mask_brush_max_undo = 50

        # Flat image for mask editing background
        self.flat_image_data = None  # Loaded flat.bmp data
        self.mask_use_flat_background = False  # Whether to show flat as background

        # Flag for auto-opening the calibration dialog
        self._show_calibration_dialog_on_start = False

        if input_path is not None:
            # --- Data-loading path (input provided) ---

            # Detect data input type and init the image handle
            self.detectInputType(load=True, beginning_time=beginning_time,
                                 use_fr_files=self.use_fr_files)

            # Update the FPS if it's forced
            self.setFPS()

            # LOADING STARS

            # Load catalog stars
            self.catalog_stars = self.loadCatalogStars(self.config.catalog_mag_limit)
            self.cat_lim_mag = self.config.catalog_mag_limit

            # Check if the catalog exists
            if not self.catalog_stars.any():

                qmessagebox(title='Star catalog error', \
                    message='Star catalog from path ' \
                        + os.path.join(self.config.star_catalog_path, self.config.star_catalog_file) \
                        + 'could not be loaded!',
                    message_type="error")

                sys.exit()

            else:
                print('Star catalog loaded: ', self.config.star_catalog_file)


            self.calstars = {}
            self.loadCalstars()

            ###################################################################
            # PLATEPAR

            # Search for platepar files and prompt user if needed
            pp_path = self._findPlatepar()

            if pp_path is None:
                # User cancelled — abort loading
                sys.exit()

            if pp_path:
                self.loadPlatepar(platepar_file=pp_path)
            else:
                # User chose to create a blank platepar
                self.platepar = Platepar()
                self.makeNewPlatepar()
                self.platepar_file = os.path.join(self.dir_path, self.config.platepar_name)
                self.first_platepar_fit = True
                # Don't auto-open File Manager — user explicitly chose to create a blank platepar

            # Set the given gamma value to platepar
            if gamma is not None:
                self.platepar.gamma = gamma

            # Load distortion type index
            self.dist_type_index = self.platepar.distortion_type_list.index(self.platepar.distortion_type)

            ###################################################################

            print()

        else:
            # --- Empty construction (no input path) ---
            self.img_handle = None
            self.catalog_stars = np.empty((0, 4))
            self.cat_lim_mag = self.config.catalog_mag_limit
            self.calstars = {}

            # Create a blank platepar with proper defaults from config
            self.platepar = Platepar()
            self.makeNewPlatepar()
            self.platepar_file = os.path.join(self.dir_path, self.config.platepar_name)
            self.first_platepar_fit = True

            self.dist_type_index = self.platepar.distortion_type_list.index(
                self.platepar.distortion_type)
            self._show_file_manager_on_start = True

        ###################################################################################################

        # INIT WINDOW
        if startUI:
            self.setupUI()


        ###################################################################################################

        # Automatically load the flat and bias in UWO data mode
        if self.usingUWOData():
            flat_file, self.flat_struct = self.loadFlat()
            if flat_file:
                self.flat_source_path = flat_file
            dark_file, self.dark = self.loadDark()
            if dark_file:
                self.dark_source_path = dark_file


            # Set focus back on the SkyFit window
            self.activateWindow()

            # Apply the dark to the flat if the flatbiassub flag is set
            if self.flatbiassub and (self.flat_struct is not None):

                self.flat_struct.applyDark(self.dark)

                self.img.flat_struct = self.flat_struct
                self.img_zoom.flat_struct = self.flat_struct


            self.img.dark = self.dark
            self.img_zoom.dark = self.dark

            self.img_zoom.flat_struct = self.flat_struct
            self.img.flat_struct = self.flat_struct
            self.img_zoom.reloadImage()
            self.img.reloadImage()

        # If the satellite tracks should be shown, load the TLE data and show the tracks
        if show_sattracks:
            self.loadSatelliteTracks()
            # Update the checkbox to reflect auto-compute state
            self.tab.settings.updateAutoComputeSatTracks()


    def hasData(self):
        """ Return True if image data is loaded. """
        return self.img_handle is not None

    def closeEvent(self, event):
        """ Handle window close event to properly exit application. """
        event.accept()
        QtWidgets.QApplication.quit()

        # A still-running background operation (e.g. an abandoned astrometry solve or star
        # extraction) would keep the process alive in the terminal after the window closes -
        # hard-exit instead. Orphaned extraction child processes die with the Manager
        # process that feeds them their job queue.
        thread = getattr(self, '_background_thread', None)
        if (thread is not None) and thread.is_alive():
            print("A background operation is still running - forcing exit.")
            os._exit(0)


    def setFPS(self):
        """ Update the FPS if it's forced. """

        # Force FPS for videos if needed
        if (self.fps is not None) and (self.img_handle is not None):
            if self.img_handle.input_type == "video":
                self.img_handle.fps = self.fps
                print("Forcing video FPS to:", self.fps)


    def setupUI(self, loaded_file=False):
        """ Setup pyqt UI with widgets. No variables worth saving should be defined here.

        Keyword arguments:
            loaded_file: [bool] Loaded a state from a file. False by default.
        """

        self.central = QtWidgets.QWidget()
        self.setCentralWidget(self.central)

        layout = QtWidgets.QGridLayout()
        self.central.setLayout(layout)

        ###################################################################################################
        # TOP MENU

        menu = self.menuBar()

        self.new_platepar_action = QAction("New platepar")
        self.new_platepar_action.setShortcut("Ctrl+N")  # key bindings here do not get passed to keypress
        self.new_platepar_action.triggered.connect(self.makeNewPlatepar)

        self.save_reduction_action = QAction('Save state and reduction')
        self.save_reduction_action.setShortcut('Ctrl+S')
        self.save_reduction_action.triggered.connect(lambda: [self.saveState(),
                                                              self.saveFTPdetectinfo(ECSV_saved=self.saveECSV())])

        self.save_current_frame_action = QAction('Save current frame')
        self.save_current_frame_action.setShortcut('Ctrl+W')
        self.save_current_frame_action.triggered.connect(self.saveCurrentFrame)

        self.calibration_files_action = QAction("File Manager...")
        self.calibration_files_action.triggered.connect(self.showCalibrationFilesDialog)

        self.quick_save_platepar_action = QAction("Save platepar to data folder")
        self.quick_save_platepar_action.setShortcut('Ctrl+Shift+S')
        self.quick_save_platepar_action.triggered.connect(self.savePlatepar)

        self.save_state_platepar_action = QAction("Save state and platepar")
        self.save_state_platepar_action.triggered.connect(lambda: [self.saveState(), self.savePlatepar()])
        self.save_state_platepar_action.setShortcut('Ctrl+S')

        self.load_state_action = QAction("Load state")
        self.load_state_action.triggered.connect(self.findLoadState)

        self.save_pairs_action = QAction("Save matched pairs")
        self.save_pairs_action.triggered.connect(self.savePairs)

        self.load_pairs_action = QAction("Load matched pairs")
        self.load_pairs_action.triggered.connect(self.loadPairs)

        self.toggle_info_action = QAction("Toggle Info")
        self.toggle_info_action.triggered.connect(self.toggleInfo)
        self.toggle_info_action.setShortcut('F1')

        self.toggle_zoom_window = QAction("Toggle zoom window")
        self.toggle_zoom_window.triggered.connect(self.toggleZoomWindow)
        self.toggle_zoom_window.setShortcut('shift+Z')

        # Open the in-app Help tab
        self.open_help_action = QAction("SkyFit2 Guide")
        self.open_help_action.triggered.connect(self.openHelp)
        self.open_help_action.setShortcut('Shift+F1')

        # Jump straight to the keyboard reference. F1 is where users look for the shortcut list,
        # but it toggles the info panel, so give the cheat sheet its own key and menu entry.
        self.keyboard_shortcuts_action = QAction("Keyboard Shortcuts")
        self.keyboard_shortcuts_action.triggered.connect(self.openKeyboardReference)

        # CTRL + ? as an alias: on layouts where / is a shifted key (German, French, ...) the
        # CTRL + / sequence can never be produced. The first sequence is the one Qt shows in the
        # menu, so the advertised shortcut stays CTRL + /.
        self.keyboard_shortcuts_action.setShortcuts([QtGui.QKeySequence('Ctrl+/'),
                                                     QtGui.QKeySequence('Ctrl+?')])

        self.file_menu = menu.addMenu('File')
        self.view_menu = menu.addMenu('View')

        # Persistent Help menu (not rebuilt on mode change)
        self.help_menu = menu.addMenu('Help')
        self.help_menu.addAction(self.open_help_action)
        self.help_menu.addAction(self.keyboard_shortcuts_action)

        # TESTING
        self.i = 0
        self.n = 100
        self.frames = np.zeros(self.n)
        self.profile = cProfile.Profile()
        self.keys_pressed = []  # keeps track of all the keys pressed

        ###################################################################################################
        # STATUS BAR ON BOTTOM

        # bottom information
        self.status_bar = QtWidgets.QStatusBar()
        status_font = QtGui.QFont('monospace')
        status_font.setPointSizeF(status_font.pointSizeF() - 0.5)
        self.status_bar.setFont(status_font)
        self.setStatusBar(self.status_bar)

        # Image navigation slider (like a video timeline). Added before the buttons so they stay anchored
        #   to the right edge and don't shift when the slider/label show, hide or resize. The label comes
        #   after the slider so it's not next to the mouse-over coordinates text.
        self.image_navigation_slider = MarkedSlider(QtCore.Qt.Orientation.Horizontal)
        self.image_navigation_slider.setMinimum(1)
        self.image_navigation_slider.setMaximum(1)
        self.image_navigation_slider.setValue(1)
        self.image_navigation_slider.setMinimumWidth(220)
        self.image_navigation_slider.setMaximumWidth(330)
        self.image_navigation_slider.setToolTip("Drag or click to navigate through images (frames in manual "
                                                "reduction)")
        # Shrink the handle so it fits within the status bar height without being clipped. A background is
        #   needed or the handle renders invisible once a stylesheet is set.
        self.image_navigation_slider.setStyleSheet(
            "QSlider::handle:horizontal { width: 10px; height: 10px; margin: -3px 0; border-radius: 5px; "
            "background: palette(button); border: 1px solid palette(dark); }")
        self.image_navigation_slider.valueChanged.connect(self.onNavigationSliderChanged)

        # Dragging the slider emits a value for every position the handle passes, and showing an image
        #   takes a good fraction of a second. Showing each one in turn freezes the window for the length
        #   of the backlog, so only the latest position is shown (see onNavigationSliderChanged).
        self._nav_target = None  # Slider value waiting to be shown
        self._nav_loading = None  # Name of the FF file being read in the background
        self._nav_busy = False  # An image change started from the slider is in progress
        self._nav_interactive = False  # The image is being changed from the slider
        self._nav_settle_pending = False  # Overlays skipped while sliding still have to be computed

        # Runs after the events already waiting were handled, so a burst of slider values is shown once
        self._nav_timer = QtCore.QTimer(self)
        self._nav_timer.setSingleShot(True)
        self._nav_timer.setInterval(0)
        self._nav_timer.timeout.connect(self.navigateToSliderTarget)

        # Computes the slow overlays once the slider stops moving
        self._nav_settle_timer = QtCore.QTimer(self)
        self._nav_settle_timer.setSingleShot(True)
        self._nav_settle_timer.setInterval(250)
        self._nav_settle_timer.timeout.connect(self.finishSliderNavigation)

        self._nav_read_signal = ImageReadSignal(self)
        self._nav_read_signal.loaded.connect(self.onNavigationImageRead)
        self.status_bar.addPermanentWidget(self.image_navigation_slider)

        self.image_navigation_label = QtWidgets.QLabel('Image: 1 / 1')
        self.image_navigation_label.setMinimumWidth(80)
        self.status_bar.addPermanentWidget(self.image_navigation_label)

        # Stop button for long-running operations (validation, night refit, redetect-all,
        # astrometry.net solving, NN fits).
        # Hidden unless a cancellable operation is running; the operations pump the Qt event
        # loop, so a click lands mid-operation and sets the cancel flag they check.
        self._cancel_requested = False
        self.stop_button = QtWidgets.QPushButton('Stop')
        self.stop_button.setStyleSheet("color: #c62828; font-weight: bold;")
        self.stop_button.setToolTip("Abort the running operation")
        self.stop_button.pressed.connect(self._requestCancel)
        self.stop_button.setVisible(False)
        self.status_bar.addPermanentWidget(self.stop_button)

        self.file_manager_button = QtWidgets.QPushButton('File Manager')
        self.file_manager_button.pressed.connect(self.showCalibrationFilesDialog)
        self.file_manager_button.setToolTip("Open File Manager")
        self.status_bar.addPermanentWidget(self.file_manager_button)

        self.skyfit_button = QtWidgets.QPushButton('SkyFit')
        self.skyfit_button.pressed.connect(lambda: self.changeMode('skyfit'))
        self.manualreduction_button = QtWidgets.QPushButton('ManualReduction')
        self.manualreduction_button.pressed.connect(lambda: self.changeMode('manualreduction'))
        self.status_bar.addPermanentWidget(self.skyfit_button)
        self.status_bar.addPermanentWidget(self.manualreduction_button)

        ###################################################################################################
        # CENTRAL WIDGET (DISPLAY)

        # Main Image
        self.scrolls_back = 0
        self.clicked = 0
        # Track press position for click vs drag detection (scene coords for panning compatibility)
        self.press_scene_x = None
        self.press_scene_y = None
        self.press_button = None
        self.press_modifiers = None

        # Init the central image window
        self.view_widget = pg.GraphicsView()
        self.img_frame = ViewBox()
        self.img_frame.setAspectLocked()
        self.img_frame.setMenuEnabled(False)

        # Override the scroll function
        self.img_frame.wheelEvent = self.wheelEvent

        # Install event filter to catch mouse release (ViewBox doesn't receive it during panning)
        self.view_widget.viewport().installEventFilter(self)

        # Install event filter on application to catch global keyboard shortcuts
        QtWidgets.QApplication.instance().installEventFilter(self)

        self.view_widget.setCentralWidget(self.img_frame)
        self.img_frame.invertY()
        layout.addWidget(self.view_widget, 0, 1)

        # zoom window
        self.show_zoom_window = False
        self.show_zoom_window_size = 200
        self.v_zoom = pg.GraphicsView(self.view_widget)
        self.zoom_window = ViewBox()
        self.zoom_window.setAspectLocked()
        self.zoom_window.setMouseEnabled(False, False)
        self.zoom_window.setMenuEnabled(False)
        self.v_zoom.setFixedWidth(self.show_zoom_window_size)
        self.v_zoom.setFixedHeight(self.show_zoom_window_size)
        self.zoom()
        self.v_zoom.hide()
        self.v_zoom.setCentralItem(self.zoom_window)
        self.v_zoom.move(QtCore.QPoint(0, 0))
        self.v_zoom_left = True  # whether to draw zoom window on left or right
        self.zoom_window.invertY()

        # Create font and metrics for overlay labels
        label_font = QtGui.QFont('monospace', 8)
        label_fm = QtGui.QFontMetrics(label_font)

        # top left info panel (shown by default, toggled with F1)
        self.label1 = TextItem(color=(0, 0, 0), fill=(255, 255, 255, 100))
        self.label1.setFont(label_font)
        self.label1.setTextWidth(label_fm.averageCharWidth() * 35)  # ~35 chars wide
        self.label1.setZValue(1000)
        self.label1.setParentItem(self.img_frame)

        # Hidden by default, toggled with F1. It is force-shown as the empty-state hint when no
        # data is loaded, and hidden again once data arrives.
        self.label1.hide()

        self.catalog_stars_visible = True

        # catalog star markers (main window)
        self.cat_star_markers = pg.ScatterPlotItem()
        self.cat_star_markers.setPen('r')
        self.cat_star_markers.setBrush((0, 0, 0, 0))
        self.cat_star_markers.setSymbol(Crosshair())
        self.cat_star_markers.setZValue(4)
        self.img_frame.addItem(self.cat_star_markers)

        # catalog star markers (zoom window)
        self.cat_star_markers2 = pg.ScatterPlotItem()
        self.cat_star_markers2.setPen('r')
        self.cat_star_markers2.setBrush((0, 0, 0, 0))
        self.cat_star_markers2.setSize(20)
        self.cat_star_markers2.setSymbol(Crosshair())
        self.cat_star_markers2.setZValue(4)
        self.zoom_window.addItem(self.cat_star_markers2)

        # geo points markers (main window)
        self.geo_markers = pg.ScatterPlotItem()
        self.geo_markers.setPen('g')
        self.geo_markers.setBrush((0, 0, 0, 0))
        self.geo_markers.setSymbol(Plus())
        self.geo_markers.setZValue(4)
        self.img_frame.addItem(self.geo_markers)

        # geo points markers (zoom window)
        self.geo_markers2 = pg.ScatterPlotItem()
        self.geo_markers2.setPen('g')
        self.geo_markers2.setBrush((0, 0, 0, 0))
        self.geo_markers2.setSize(20)
        self.geo_markers2.setSymbol(Plus())
        self.geo_markers2.setZValue(4)
        self.zoom_window.addItem(self.geo_markers2)

        # Solar system body markers (main window) - yellow/orange color
        self.planet_markers = pg.ScatterPlotItem()
        self.planet_markers.setPen(pg.mkPen(color=(255, 200, 0), width=2))  # yellow-orange
        self.planet_markers.setBrush((0, 0, 0, 0))
        self.planet_markers.setSize(25)
        self.planet_markers.setSymbol('o')  # circle
        self.planet_markers.setZValue(6)
        self.img_frame.addItem(self.planet_markers)

        # Solar system body markers (zoom window)
        self.planet_markers2 = pg.ScatterPlotItem()
        self.planet_markers2.setPen(pg.mkPen(color=(255, 200, 0), width=2))
        self.planet_markers2.setBrush((0, 0, 0, 0))
        self.planet_markers2.setSize(35)
        self.planet_markers2.setSymbol('o')
        self.planet_markers2.setZValue(6)
        self.zoom_window.addItem(self.planet_markers2)

        # Solar system body labels
        self.planet_labels = TextItemList()
        self.img_frame.addItem(self.planet_labels)

        # Solar system body data for calibration: [(name, x, y, ra, dec, mag), ...]
        self.planet_data = []

        # Cache for planet ephemerides (expensive astropy calls)
        self._planet_cache_time = None  # Observation time when ephemerides were computed
        self._planet_cache_radec = []   # List of (name, ra, dec, mag) from astropy

        # astrometry.net matched star markers (main window) - cyan color
        # These show catalog star positions that matched to input stars
        self.astrometry_matched_markers = pg.ScatterPlotItem()
        self.astrometry_matched_markers.setPen('c', width=2)  # cyan
        self.astrometry_matched_markers.setBrush((0, 0, 0, 0))
        self.astrometry_matched_markers.setSize(15)
        self.astrometry_matched_markers.setSymbol('o')  # circle
        self.astrometry_matched_markers.setZValue(5)
        self.img_frame.addItem(self.astrometry_matched_markers)

        # astrometry.net matched star markers (zoom window)
        self.astrometry_matched_markers2 = pg.ScatterPlotItem()
        self.astrometry_matched_markers2.setPen('c', width=2)
        self.astrometry_matched_markers2.setBrush((0, 0, 0, 0))
        self.astrometry_matched_markers2.setSize(25)
        self.astrometry_matched_markers2.setSymbol('o')
        self.astrometry_matched_markers2.setZValue(5)
        self.zoom_window.addItem(self.astrometry_matched_markers2)

        # astrometry.net quad star markers (main window) - magenta color
        # These are the specific catalog stars used for the initial quad pattern matching
        self.astrometry_quad_markers = pg.ScatterPlotItem()
        self.astrometry_quad_markers.setPen('m', width=2)  # magenta
        self.astrometry_quad_markers.setBrush((0, 0, 0, 0))
        self.astrometry_quad_markers.setSize(20)
        self.astrometry_quad_markers.setSymbol('s')  # square
        self.astrometry_quad_markers.setZValue(5)
        self.img_frame.addItem(self.astrometry_quad_markers)

        # astrometry.net quad star markers (zoom window)
        self.astrometry_quad_markers2 = pg.ScatterPlotItem()
        self.astrometry_quad_markers2.setPen('m', width=2)
        self.astrometry_quad_markers2.setBrush((0, 0, 0, 0))
        self.astrometry_quad_markers2.setSize(30)
        self.astrometry_quad_markers2.setSymbol('s')
        self.astrometry_quad_markers2.setZValue(5)
        self.zoom_window.addItem(self.astrometry_quad_markers2)

        # Astrometry fit plot pick highlight marker (main window)
        self.astrometry_plot_highlight_marker = pg.ScatterPlotItem()
        self.astrometry_plot_highlight_marker.setPen('r', width=3)  # red
        self.astrometry_plot_highlight_marker.setBrush((0, 0, 0, 0))
        self.astrometry_plot_highlight_marker.setSize(25)
        self.astrometry_plot_highlight_marker.setSymbol('o')  # circle
        self.astrometry_plot_highlight_marker.setZValue(6)
        self.img_frame.addItem(self.astrometry_plot_highlight_marker)

        # Outer highlight marker for better visibility
        self.astrometry_plot_highlight_marker_outer = pg.ScatterPlotItem()
        self.astrometry_plot_highlight_marker_outer.setPen('y', width=2)  # yellow
        self.astrometry_plot_highlight_marker_outer.setBrush((0, 0, 0, 0))
        self.astrometry_plot_highlight_marker_outer.setSize(45)
        self.astrometry_plot_highlight_marker_outer.setSymbol('o')
        self.astrometry_plot_highlight_marker_outer.setZValue(5.9)
        self.img_frame.addItem(self.astrometry_plot_highlight_marker_outer)

        # Astrometry fit plot pick highlight marker (zoom window)
        self.astrometry_plot_highlight_marker2 = pg.ScatterPlotItem()
        self.astrometry_plot_highlight_marker2.setPen('r', width=4)
        self.astrometry_plot_highlight_marker2.setBrush((0, 0, 0, 0))
        self.astrometry_plot_highlight_marker2.setSize(40)
        self.astrometry_plot_highlight_marker2.setSymbol('o')
        self.astrometry_plot_highlight_marker2.setZValue(6)
        self.zoom_window.addItem(self.astrometry_plot_highlight_marker2)
        
        self.astrometry_plot_highlight_marker2_outer = pg.ScatterPlotItem()
        self.astrometry_plot_highlight_marker2_outer.setPen('y', width=3)
        self.astrometry_plot_highlight_marker2_outer.setBrush((0, 0, 0, 0))
        self.astrometry_plot_highlight_marker2_outer.setSize(65)
        self.astrometry_plot_highlight_marker2_outer.setSymbol('o')
        self.astrometry_plot_highlight_marker2_outer.setZValue(5.9)
        self.zoom_window.addItem(self.astrometry_plot_highlight_marker2_outer)

        # Store astrometry.net solution info (populated when astrometry.net is run)
        self.astrometry_solution_info = None
        self.astrometry_stars_visible = False

        # Initially hide astrometry.net markers
        self.astrometry_matched_markers.hide()
        self.astrometry_matched_markers2.hide()
        self.astrometry_quad_markers.hide()
        self.astrometry_quad_markers2.hide()

        self.catalog_stars_visible = True
        self.show_spectral_type = False
        self.show_star_names = False
        self.apparent_mag_corr_enabled = False
        self.label_mag_limit = 5.0
        self.show_constellations = False
        self.selected_stars_visible = True

        # selected catalog star markers (main window)
        self.sel_cat_star_markers = pg.ScatterPlotItem()
        self.sel_cat_star_markers.setPen('b', width=3)
        self.sel_cat_star_markers.setSize(10)
        self.sel_cat_star_markers.setSymbol(Cross())
        self.sel_cat_star_markers.setZValue(4)
        self.img_frame.addItem(self.sel_cat_star_markers)

        # selected catalog star markers (zoom window)
        self.sel_cat_star_markers2 = pg.ScatterPlotItem()
        self.sel_cat_star_markers2.setPen('b', width=3)
        self.sel_cat_star_markers2.setSize(10)
        self.sel_cat_star_markers2.setSymbol(Cross())
        self.sel_cat_star_markers2.setZValue(4)
        self.zoom_window.addItem(self.sel_cat_star_markers2)

        # centroid star markers (main window)
        self.centroid_star_markers = pg.ScatterPlotItem()
        self.centroid_star_markers.setPen((255, 165, 0), width=2)
        self.centroid_star_markers.setSize(20)
        self.centroid_star_markers.setSymbol(Plus())
        self.centroid_star_markers.setZValue(4)
        self.img_frame.addItem(self.centroid_star_markers)

        # centroid star markers (zoom window)
        self.centroid_star_markers2 = pg.ScatterPlotItem()
        self.centroid_star_markers2.setPen((255, 165, 0), width=2)
        self.centroid_star_markers2.setSize(20)
        self.centroid_star_markers2.setSymbol(Plus())
        self.centroid_star_markers2.setZValue(4)
        self.zoom_window.addItem(self.centroid_star_markers2)

        self.draw_calstars = True
        self.draw_hotpixels = True


        # Distortion center marker (red cross) - main window
        self.distortion_center_marker = pg.ScatterPlotItem()
        self.distortion_center_marker.setPen((255, 0, 0), width=2)
        self.distortion_center_marker.setSize(30)
        self.distortion_center_marker.setSymbol(Plus())
        self.distortion_center_marker.setZValue(5)
        self.img_frame.addItem(self.distortion_center_marker)

        # Pointing indicator (zenith arrow + elevation notch + WASD step-size bar) at the optical axis
        self.pointing_indicator = PointingIndicator()
        self.pointing_indicator.setZValue(6)
        self.img_frame.addItem(self.pointing_indicator, ignoreBounds=True)
        self.pointing_indicator.hide()

        # Refresh the indicator on zoom/pan so the step-size bar (drawn in screen pixels but representing
        # a real image distance) rescales with the view
        self.img_frame.sigRangeChanged.connect(lambda *args: self.pointing_indicator.refresh())

        # Distortion center marker (red cross) - zoom window
        self.distortion_center_marker2 = pg.ScatterPlotItem()
        self.distortion_center_marker2.setPen((255, 0, 0), width=2)
        self.distortion_center_marker2.setSize(30)
        self.distortion_center_marker2.setSymbol(Plus())
        self.distortion_center_marker2.setZValue(5)
        self.zoom_window.addItem(self.distortion_center_marker2)

        # calstar markers outer rings (dark green) - main window
        self.calstar_markers_outer = pg.ScatterPlotItem()
        self.calstar_markers_outer.setPen(pg.mkPen((0, 100, 0, 255), width=1.5))
        self.calstar_markers_outer.setBrush((0, 0, 0, 0))
        self.calstar_markers_outer.setSize(14)
        self.calstar_markers_outer.setSymbol('o')
        self.calstar_markers_outer.setZValue(2)
        self.img_frame.addItem(self.calstar_markers_outer)

        # calstar markers inner rings (bright green) - main window
        self.calstar_markers = pg.ScatterPlotItem() 
        self.calstar_markers.setPen(pg.mkPen((50, 255, 50, 255), width=1.1))
        self.calstar_markers.setBrush((0, 0, 0, 0))
        self.calstar_markers.setSize(10)
        self.calstar_markers.setSymbol('o')
        self.calstar_markers.setZValue(2)
        self.img_frame.addItem(self.calstar_markers)

        # calstar markers outer rings (dark green) - zoom window
        self.calstar_markers_outer2 = pg.ScatterPlotItem()
        self.calstar_markers_outer2.setPen(pg.mkPen((0, 100, 0, 255), width=1.5))
        self.calstar_markers_outer2.setBrush((0, 0, 0, 0))
        self.calstar_markers_outer2.setSize(28)
        self.calstar_markers_outer2.setSymbol('o')
        self.calstar_markers_outer2.setZValue(5)
        self.zoom_window.addItem(self.calstar_markers_outer2)

        # calstar markers inner rings (bright green) - zoom window
        self.calstar_markers2 = pg.ScatterPlotItem()
        self.calstar_markers2.setPen(pg.mkPen((50, 255, 50, 255), width=1.1))

        # Satellite tracks items
        self.sat_track_curves = []
        self.sat_track_labels = []

        self.calstar_markers2.setBrush((0, 0, 0, 0))
        self.calstar_markers2.setSize(20)
        self.calstar_markers2.setSymbol('o')
        self.calstar_markers2.setZValue(5)
        self.zoom_window.addItem(self.calstar_markers2)

        # Hot pixel markers - same double-ring design as the calstar markers, but amber.
        # Detections at blacklisted positions (hotpixels.json) are drawn with these instead of
        # the green rings

        # hot pixel markers outer rings (dark amber) - main window
        self.hotpixel_markers_outer = pg.ScatterPlotItem()
        self.hotpixel_markers_outer.setPen(pg.mkPen((150, 90, 0, 255), width=1.5))
        self.hotpixel_markers_outer.setBrush((0, 0, 0, 0))
        self.hotpixel_markers_outer.setSize(14)
        self.hotpixel_markers_outer.setSymbol('o')
        self.hotpixel_markers_outer.setZValue(2)
        self.img_frame.addItem(self.hotpixel_markers_outer)

        # hot pixel markers inner rings (bright amber) - main window
        self.hotpixel_markers = pg.ScatterPlotItem()
        self.hotpixel_markers.setPen(pg.mkPen((255, 180, 0, 255), width=1.1))
        self.hotpixel_markers.setBrush((0, 0, 0, 0))
        self.hotpixel_markers.setSize(10)
        self.hotpixel_markers.setSymbol('o')
        self.hotpixel_markers.setZValue(2)
        self.img_frame.addItem(self.hotpixel_markers)

        # hot pixel markers outer rings (dark amber) - zoom window
        self.hotpixel_markers_outer2 = pg.ScatterPlotItem()
        self.hotpixel_markers_outer2.setPen(pg.mkPen((150, 90, 0, 255), width=1.5))
        self.hotpixel_markers_outer2.setBrush((0, 0, 0, 0))
        self.hotpixel_markers_outer2.setSize(28)
        self.hotpixel_markers_outer2.setSymbol('o')
        self.hotpixel_markers_outer2.setZValue(5)
        self.zoom_window.addItem(self.hotpixel_markers_outer2)

        # hot pixel markers inner rings (bright amber) - zoom window
        self.hotpixel_markers2 = pg.ScatterPlotItem()
        self.hotpixel_markers2.setPen(pg.mkPen((255, 180, 0, 255), width=1.1))
        self.hotpixel_markers2.setBrush((0, 0, 0, 0))
        self.hotpixel_markers2.setSize(20)
        self.hotpixel_markers2.setSymbol('o')
        self.hotpixel_markers2.setZValue(5)
        self.zoom_window.addItem(self.hotpixel_markers2)

        # Grouped so the show/hide/clear sites can treat the four rings as one unit, in step
        # with the calstar markers
        self.hotpixel_marker_items = [self.hotpixel_markers, self.hotpixel_markers2,
            self.hotpixel_markers_outer, self.hotpixel_markers_outer2]

        # pick markers (manual reduction)
        self.pick_marker = pg.ScatterPlotItem()
        self.pick_marker.setSymbol(Plus())
        self.pick_marker.setZValue(5)
        self.img_frame.addItem(self.pick_marker)

        # pick marker (manual reduction - zoom window)
        self.pick_marker2 = pg.ScatterPlotItem()
        self.pick_marker2.setSymbol(Plus())
        self.pick_marker2.setZValue(5)
        self.zoom_window.addItem(self.pick_marker2)

        # Platform-aware modifier label (Qt ControlModifier = Cmd on macOS)
        self.ctrl_label = "CMD" if sys.platform == "darwin" else "CTRL"
        ctrl = self.ctrl_label

        # Star pick info
        self.star_pick_info_text_str = "STAR PICKING MODE keys:\n"
        self.star_pick_info_text_str += "LEFT CLICK - Centroid star\n"
        self.star_pick_info_text_str += f"{ctrl} + LEFT CLICK - Manual star position\n"
        self.star_pick_info_text_str += "ENTER or SPACE - Accept pair\n"
        self.star_pick_info_text_str += "RIGHT CLICK - Remove pair\n"
        self.star_pick_info_text_str += f"{ctrl} + SCROLL - Aperture radius adjust\n"
        self.star_pick_info_text_str += f"{ctrl} + Z - Fit stars\n"
        self.star_pick_info_text_str += f"{ctrl} + SHIFT + Z - Fit with initial distortion params set to 0\n"
        self.star_pick_info_text_str += "L - Astrometry fit plot\n"
        self.star_pick_info_text_str += "P - Photometry fit plot"
        self.star_pick_info = TextItem(self.star_pick_info_text_str, anchor=(0.0, 0.75), color=(0, 0, 0), fill=(255, 255, 255, 100))
        self.star_pick_info.setFont(QtGui.QFont('monospace', 8))
        self.star_pick_info.setAlign(QtCore.Qt.AlignmentFlag.AlignLeft)
        self.star_pick_info.hide()
        self.star_pick_info.setZValue(10)
        self.star_pick_info.setParentItem(self.img_frame)
        self.star_pick_info.setPos(0, self.platepar.Y_res)

        # Default variables even when constructor isn't called
        self.star_pick_mode = False

        # Cursor
        self.cursor = CursorItem(self.star_aperture_radius, pxmode=True)
        self.img_frame.addItem(self.cursor, ignoreBounds=True)
        self.cursor.hide()
        self.cursor.setZValue(20)

        # Cursor (window)
        self.cursor2 = CursorItem(self.star_aperture_radius, pxmode=True, thickness=2)
        self.zoom_window.addItem(self.cursor2, ignoreBounds=True)
        self.cursor2.hide()
        self.cursor2.setZValue(20)

        # Distortion lines (window)
        self.draw_distortion = False
        self.distortion_lines = pg.PlotCurveItem(connect='pairs', pen=(255, 255, 0, 200))
        self.distortion_lines.hide()
        self.img_frame.addItem(self.distortion_lines)
        self.distortion_lines.setZValue(2)

        # Celestial grid
        self.grid_visible = 1
        self.celestial_grid = pg.PlotCurveItem(pen=pg.mkPen((255, 255, 255, 150), style=QtCore.Qt.PenStyle.DotLine))
        self.celestial_grid.setZValue(1)
        self.img_frame.addItem(self.celestial_grid)


        # Great circle fit
        self.great_circle_line = pg.PlotCurveItem(pen=pg.mkPen((138, 43, 226, 255), style=QtCore.Qt.PenStyle.DotLine))
        self.great_circle_line.setZValue(1)
        self.img_frame.addItem(self.great_circle_line)


        # Fit residuals (image, orange)
        self.residual_lines_img = pg.PlotCurveItem(connect='pairs', pen=pg.mkPen((255, 128, 0),
                                                                             style=QtCore.Qt.PenStyle.DashLine))
        self.img_frame.addItem(self.residual_lines_img)
        self.residual_lines_img.setZValue(2)

        # Night-pairs overlay: the validated cross-frame star pairs drawn on the current
        # frame. The camera is fixed, so detections from other frames of the night apply
        # directly in pixel coordinates; needles point to the catalog position projected at
        # each pair's own frame time (exaggerated like the residual lines)
        self.night_pairs_markers = pg.ScatterPlotItem()
        self.night_pairs_markers.setPen(pg.mkPen((255, 0, 255, 190)))
        self.night_pairs_markers.setBrush((0, 0, 0, 0))
        self.night_pairs_markers.setSize(8)
        self.night_pairs_markers.setSymbol('o')
        self.night_pairs_markers.setZValue(3)
        self.img_frame.addItem(self.night_pairs_markers)

        self.night_pairs_needles = pg.PlotCurveItem(connect='pairs',
                                                    pen=pg.mkPen((255, 0, 255, 160)))
        self.night_pairs_needles.setZValue(3)
        self.img_frame.addItem(self.night_pairs_needles)
        self._night_pairs_key = None
        
        # Fit residuals (astrometric, yellow)
        self.residual_lines_astro = pg.PlotCurveItem(connect='pairs', pen=pg.mkPen((255, 255, 0),
                                                                             style=QtCore.Qt.PenStyle.DashLine))
        self.img_frame.addItem(self.residual_lines_astro)
        self.residual_lines_astro.setZValue(2)


        # Text
        self.stdev_text_filter = 0
        self.residual_text = TextItemList()
        self.img_frame.addItem(self.residual_text)

        # Satellite track computing status text (large, centered overlay)
        self.sat_computing_text = TextItem('Computing satellite tracks...', 
                                           anchor=(0.5, 0.5), 
                                           color=(0, 0, 0), 
                                           fill=(255, 255, 255, 200))
        self.sat_computing_text.setFont(QtGui.QFont('Arial', 24, QtGui.QFont.Weight.Bold))
        self.sat_computing_text.hide()
        self.sat_computing_text.setZValue(100)  # Very high z-value to be on top
        self.img_frame.addItem(self.sat_computing_text)

        # Add spectral types text items
        self.spectral_type_text_list = TextItemList()
        self.img_frame.addItem(self.spectral_type_text_list)

        # Plotting item for constellation lines
        # Background (black border)
        self.constellation_lines_bg = pg.PlotCurveItem(
            pen=pg.mkPen((0, 0, 0, 128), width=5), connect='pairs')
        self.constellation_lines_bg.setZValue(4)
        self.constellation_lines_bg.hide()
        self.img_frame.addItem(self.constellation_lines_bg)

        # Foreground (white line)
        self.constellation_lines_fg = pg.PlotCurveItem(
            pen=pg.mkPen((255, 255, 255, 128), width=2), connect='pairs')
        self.constellation_lines_fg.setZValue(5)
        self.constellation_lines_fg.hide()
        self.img_frame.addItem(self.constellation_lines_fg)

        # Load constellation lines
        constellations_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), 
            "../share/constellation_lines.csv")
        try:
            self.constellation_data = np.loadtxt(constellations_path, delimiter=",")
        except Exception as e:
            print("Could not load constellation lines from:", constellations_path)
            self.constellation_data = None

        ###################################################################################################
        # RIGHT WIDGET

        # If the file is being loaded, detect the input type
        if loaded_file:

            if not hasattr(self, "img_handle"):
                detect_input_type = True

            else:
                if self.img_handle is None:
                    detect_input_type = True


            if detect_input_type:

                if hasattr(self, "beginning_time"):
                    beginning_time = self.beginning_time
                else:
                    beginning_time = None

                # Detect data input type and init the image handle
                self.detectInputType(load=True, beginning_time=beginning_time)

                # If picks were made, change the frame to the first pick
                if len(self.pick_list):
                    self.img_handle.setFrame(min(self.pick_list.keys()))


        # adding img
        gamma = 1
        invert = False

        # Add saturation mask (R, G, B, alpha) - alpha can only be 0 or 1
        if self.img_handle is not None:
            saturation_mask_img = np.zeros_like(self.img_handle.loadChunk().maxpixel).T
        else:
            saturation_mask_img = np.zeros((self.config.width, self.config.height), dtype='uint8')
        self.saturation_mask_img = np.zeros(saturation_mask_img.shape + (4, ), dtype='uint8')
        self.saturation_mask = pg.ImageItem()
        self.saturation_mask.setImage(self.saturation_mask_img)
        self.saturation_mask.setZValue(1)
        self.img_frame.addItem(self.saturation_mask)

        # Add main image
        self.img_type_flag = 'avepixel'
        self.img = ImageItem(img_handle=self.img_handle, gamma=gamma, invert=invert,
                             saturation_mask=self.saturation_mask,
                             saturation_threshold=getattr(self, 'saturation_threshold', None))
        self.img_frame.addItem(self.img)
        self.img_frame.autoRange(padding=0)

        self.fr_box = QtWidgets.QGraphicsRectItem()
        self.fr_box.setPen(QtGui.QColor(255, 0, 0, 255))
        self.fr_box.setBrush(QtGui.QColor(0, 0, 0, 0))
        self.fr_box.hide()
        self.img_frame.addItem(self.fr_box)

        self.img_zoom = ImageItem(img_handle=self.img_handle, gamma=gamma, invert=invert)
        self.zoom_window.addItem(self.img_zoom)

        lut = np.array([[0, 0, 0, 0], [0, 255, 0, 76]], dtype=np.ubyte)
        self.region = pg.ImageItem(lut=lut)
        self.region.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceOver)
        self.region.setZValue(10)
        self.img_frame.addItem(self.region)

        self.region_zoom = pg.ImageItem(lut=lut)
        self.region_zoom.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceOver)
        self.region_zoom.setZValue(10)
        self.zoom_window.addItem(self.region_zoom)

        # Mask overlay (red tint over masked areas)
        mask_lut = np.array([[0, 0, 0, 0], [255, 0, 0, 80]], dtype=np.ubyte)
        self.mask_overlay = pg.ImageItem(lut=mask_lut)
        self.mask_overlay.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceOver)
        self.mask_overlay.setZValue(8)
        self.img_frame.addItem(self.mask_overlay)
        self.mask_overlay.hide()

        # Faint overlay of the mask that is not being edited (detection mask vs. light occluder mask)
        self.mask_overlay_other = pg.ImageItem(lut=self._maskOverlayLUT('occluder', alpha=45))
        self.mask_overlay_other.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceOver)
        self.mask_overlay_other.setZValue(7)
        self.img_frame.addItem(self.mask_overlay_other)
        self.mask_overlay_other.hide()

        # Light occluder plate with its registration tolerance (see showOccluderBuffer)
        self.occluder_buffer_overlay = pg.ImageItem()
        self.occluder_buffer_overlay.setCompositionMode(
            QtGui.QPainter.CompositionMode.CompositionMode_SourceOver)
        self.occluder_buffer_overlay.setZValue(6)
        self.img_frame.addItem(self.occluder_buffer_overlay)

        # Outline of the occluder plate to cut, with the registration tolerance
        self.occluder_buffer_outline = pg.PlotCurveItem(pen=pg.mkPen(color=(255, 230, 0), width=2),
            connect='finite')
        self.occluder_buffer_outline.setZValue(7)
        self.img_frame.addItem(self.occluder_buffer_outline)
        self.occluder_buffer_overlay.hide()
        self.occluder_buffer_outline.hide()

        # Current polygon being drawn (yellow dashed line)
        self.mask_current_line = pg.PlotCurveItem(
            pen=pg.mkPen((255, 255, 0), width=2, style=QtCore.Qt.PenStyle.DashLine))
        self.mask_current_line.setZValue(15)
        self.img_frame.addItem(self.mask_current_line)

        # Vertex markers for current polygon (yellow)
        self.mask_vertex_markers = pg.ScatterPlotItem(
            pen=pg.mkPen((255, 255, 255), width=1),
            brush=pg.mkBrush(255, 255, 0, 200), size=10)
        self.mask_vertex_markers.setZValue(16)
        self.img_frame.addItem(self.mask_vertex_markers)

        # Vertex markers for completed polygons (red/white)
        self.mask_completed_vertex_markers = pg.ScatterPlotItem(
            pen=pg.mkPen((255, 255, 255), width=1),
            brush=pg.mkBrush(255, 100, 100, 200), size=8)
        self.mask_completed_vertex_markers.setZValue(14)
        self.img_frame.addItem(self.mask_completed_vertex_markers)

        # Storage for completed polygon graphics
        self.mask_polygon_items = []

        # Brush cursor (cyan circle showing brush size)
        self.brush_cursor = BrushCursorItem()
        self.brush_cursor.setZValue(20)
        self.img_frame.addItem(self.brush_cursor)
        self.brush_cursor.hide()

        self.tab = RightOptionsTab(self)
        self.tab.hist.setImageItem(self.img)
        self.tab.hist.setImages(self.img_zoom)
        if self.img.data is not None:
            self.tab.hist.setLevels(0, self.img.fullScaleValue())
        else:
            self.tab.hist.setLevels(0, 255)

        # Turn on auto levels by default (Ctrl + A toggles back to manual)
        if not self.tab.hist.auto_levels:
            self.tab.hist.toggleAutoLevels()

        self.tab.settings.updateInvertColours()
        self.tab.settings.updateImageGamma()
        self.tab.star_detection.setCatalogLM(self.cat_lim_mag)
        if loaded_file:
            self.updatePairedStars()

        # Make connections to sidebar gui
        #self.tab.param_manager.sigElevChanged.connect(self.onExtinctionChanged)
        self.tab.param_manager.sigLocationChanged.connect(self.onAzAltChanged)
        self.tab.param_manager.sigAzAltChanged.connect(self.onAzAltChanged)
        self.tab.param_manager.sigRotChanged.connect(self.onRotChanged)
        self.tab.param_manager.sigScaleChanged.connect(self.onScaleChanged)
        self.tab.param_manager.sigFitParametersChanged.connect(self.onFitParametersChanged)
        self.tab.param_manager.sigExtinctionChanged.connect(self.onExtinctionChanged)
        self.tab.param_manager.sigVignettingChanged.connect(self.onVignettingChanged)

        self.tab.param_manager.sigRefractionToggled.connect(self.onRefractionChanged)
        self.tab.param_manager.sigEqAspectToggled.connect(self.onFitParametersChanged)
        self.tab.param_manager.sigForceDistortionToggled.connect(self.onFitParametersChanged)
        self.tab.param_manager.sigOnVignettingFixedToggled.connect(self.onVignettingChanged)

        # Connect astrometry & photometry buttons to functions
        self.tab.param_manager.sigFitPressed.connect(self.fitPickedStars)
        self.tab.param_manager.sigAutoFitPressed.connect(self.autoFitAstrometryNet)
        self.tab.param_manager.sigFindPairsPressed.connect(self.findMatchingPairs)
        self.tab.param_manager.sigComputeResidualsPressed.connect(self.computeResiduals)
        self.tab.param_manager.sigValidateFitPressed.connect(self.validateFitAcrossFrames)
        self.tab.param_manager.sigRefitNightPressed.connect(self.refitWithNightStars)
        self.tab.param_manager.sigShowNightPairsToggled.connect(
            lambda checked: self.updateNightPairsOverlay())
        self.tab.param_manager.sigQuickAlignPressed.connect(self.quickAlign)
        self.tab.param_manager.sigFindBestFramePressed.connect(self.findBestFrame)
        self.tab.param_manager.sigPhotometryPressed.connect(lambda: self.photometry(show_plot=True))
        self.tab.param_manager.sigAstrometryPressed.connect(self.showAstrometryFitPlots)
        self.tab.param_manager.sigResetDistortionPressed.connect(self.resetDistortion)

        self.tab.geolocation.sigLocationChanged.connect(self.onAzAltChanged)
        self.tab.geolocation.sigReloadGeoPoints.connect(self.reloadGeoPoints)
        self.tab.geolocation.sigFitPressed.connect(self.fitPickedStars)

        # Star detection override signals
        self.tab.star_detection.sigRedetectStars.connect(self.redetectStars)
        self.tab.star_detection.sigRedetectAllImages.connect(self.redetectAllImages)
        self.tab.star_detection.sigUseOverrideToggled.connect(self.toggleStarDetectionOverride)
        self.tab.star_detection.sigIgnoreCalstarsToggled.connect(self.toggleIgnoreCalstars)
        self.tab.star_detection.sigStarGateFactorChanged.connect(self.updateStarGateFactor)
        self.tab.star_detection.sigNeighborhoodSizeChanged.connect(self.updateNeighborhoodSize)
        self.tab.star_detection.sigMaxStarsChanged.connect(self.updateMaxStars)
        self.tab.star_detection.sigConfigMaxStarsChanged.connect(self.updateConfigMaxStars)
        self.tab.star_detection.sigMaxGlobalIntensityChanged.connect(self.updateMaxGlobalIntensity)
        self.tab.star_detection.sigGammaChanged.connect(self.updateGamma)
        self.tab.star_detection.sigSegmentRadiusChanged.connect(self.updateSegmentRadius)
        self.tab.star_detection.sigMaxFeatureRatioChanged.connect(self.updateMaxFeatureRatio)
        self.tab.star_detection.sigRoundnessThresholdChanged.connect(self.updateRoundnessThreshold)
        self.tab.star_detection.sigTuneParameters.connect(self.tuneStarDetection)
        self.tab.star_detection.sigPhotonTransferPressed.connect(self.photonTransferCheck)
        self.tab.star_detection.sigSaveCalstarsPressed.connect(self.saveOverrideCalstars)
        self.tab.star_detection.sigSaveToConfig.connect(lambda: self.showCalibrationFilesDialog(save_ftype="Config"))
        self.tab.star_detection.sigCatalogLMChanged.connect(self.updateCatalogLMFromStarDetection)

        # Mask widget signals
        self.tab.mask.sigDrawModeToggled.connect(self.toggleMaskDrawMode)
        self.tab.mask.sigClearPolygons.connect(self.clearMaskPolygons)
        self.tab.mask.sigSaveMask.connect(self.saveActiveMask)
        self.tab.mask.sigLoadMask.connect(self.loadMaskDialog)
        self.tab.mask.sigShowOverlayToggled.connect(self.toggleMaskOverlay)
        self.tab.mask.sigUseFlatToggled.connect(self.toggleMaskFlatBackground)
        self.tab.mask.sigUnsavedChanged.connect(self.updateFileManagerButton)
        self.tab.mask.sigInvertMask.connect(self.invertMaskPolygons)
        self.tab.mask.sigExportOccluderDXF.connect(self.exportOccluderDXF)
        self.tab.mask.sigMaskModeChanged.connect(self.setMaskEditMode)
        self.tab.mask.sigCopyDetectionMask.connect(self.copyDetectionMaskToOccluder)
        self.tab.mask.sigOccluderBufferToggled.connect(self.showOccluderBuffer)
        self.tab.mask.sigBrushModeToggled.connect(self.toggleMaskBrushMode)
        self.tab.mask.sigClearBrushStrokes.connect(self.clearBrushStrokes)
        self.tab.mask.sigBrushSizeChanged.connect(self.setBrushSize)
        self.tab.mask.sigUndoBrushStroke.connect(self.undoBrushStroke)

        # Check for flat.bmp and setup mask tab
        self.checkAndSetupFlatForMask()

        # Handle tab changes (for restoring image when leaving mask tab)
        self.tab.sigTabChanged.connect(self.onTabChanged)

        self.tab.settings.sigMaxAveToggled.connect(self.toggleImageType)
        self.tab.settings.sigCatStarsToggled.connect(self.toggleShowCatStars)
        self.tab.settings.sigSpectralTypeToggled.connect(self.toggleShowSpectralType)
        self.tab.settings.sigStarNamesToggled.connect(self.toggleShowStarNames)
        self.tab.settings.sigApparentMagCorrToggled.connect(self.toggleApparentMagCorr)
        self.tab.settings.sigLabelMagLimitChanged.connect(self.onLabelMagLimitChanged)
        self.tab.settings.sigGeoMarkerScaleChanged.connect(self.onGeoMarkerScaleChanged)
        self.tab.settings.sigConstellationToggled.connect(self.toggleShowConstellations)
        self.tab.settings.sigCalStarsToggled.connect(self.toggleShowCalStars)
        self.tab.settings.sigHotPixelsToggled.connect(self.toggleShowHotPixels)
        self.tab.settings.sigSelStarsToggled.connect(self.toggleShowSelectedStars)
        self.tab.settings.sigPicksToggled.connect(self.toggleShowPicks)
        self.tab.settings.sigGreatCircleToggled.connect(self.toggleShowGreatCircle)
        self.tab.settings.sigRegionToggled.connect(self.toggleShowRegion)
        self.tab.settings.sigDistortionToggled.connect(self.toggleDistortion)
        self.tab.settings.sigMeasGroundPointsToggled.connect(self.toggleMeasGroundPoints)
        self.tab.settings.sigGridToggled.connect(self.onGridChanged)
        self.tab.settings.sigInvertToggled.connect(self.toggleInvertColours)
        self.tab.settings.sigErrorOverlayToggled.connect(self.toggleErrorOverlay)
        self.tab.settings.sigErrorOverlayThresholdChanged.connect(self.updateErrorOverlayThreshold)
        self.tab.settings.sigSingleClickPhotometryToggled.connect(self.toggleSingleClickPhotometry)
        self.tab.settings.sigSatTracksToggled.connect(self.toggleShowSatTracks)
        self.tab.settings.sigAutoComputeSatTracksToggled.connect(self.toggleAutoComputeSatTracks)
        self.tab.settings.sigLoadTLEPressed.connect(self.loadTLEFileDialog)
        self.tab.settings.sigClearTLEPressed.connect(self.clearTLESelection)
        self.tab.settings.sigRedrawSatTracksPressed.connect(self.redrawSatelliteTracks)

        layout.addWidget(self.tab, 0, 2)

        ###################################################################################################
        # SETUP

        # mouse binding
        self.img_frame.scene().sigMouseMoved.connect(self.onMouseMoved)
        self.img_frame.sigMouseReleased.connect(self.onMouseReleased)
        self.img_frame.sigMousePressed.connect(self.onMousePressed)
        self.img_frame.sigResized.connect(self.onFrameResize)

        self.setMinimumSize(1200, 800)

        # Size window to 80% of screen dimensions to avoid resize-to-fullscreen issue
        # while still working on any screen size
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        self.resize(int(screen.width() * 0.8), int(screen.height() * 0.8))

        self.show()

        if self.hasData():
            self.updateLeftLabels()
            self.updateImageNavigationDisplay()
            self.updateStars()
            self.updateDistortion()
            self.tab.param_manager.updatePlatepar()
            self.initStarDetectionOverrides()
            self.initMaskFromFile()
            self.updateFindBestFrameButton()
            self.changeMode(self.mode)

            # Show calibration files dialog on start if platepar was not auto-loaded
            if self._show_calibration_dialog_on_start:
                self._show_calibration_dialog_on_start = False
                self.showCalibrationFilesDialog()
        else:
            # Show empty-state message (the panel is otherwise hidden by default)
            self.label1.setText("No data loaded.\nUse File > File Manager to open a folder."
                                "\n\nSHIFT+F1 Help   {:s}+/ Shortcuts".format(self.ctrl_label))
            self.label1.show()
            self._label1_empty_hint = True
            self.image_navigation_slider.hide()
            self.image_navigation_label.hide()

        self.updateFileManagerButton()

        # Auto-open File Manager when starting empty
        if getattr(self, '_show_file_manager_on_start', False):
            self._show_file_manager_on_start = False
            QtCore.QTimer.singleShot(0, self.showCalibrationFilesDialog)




    def changeMode(self, new_mode):
        """
        Changes the mode to either 'skyfit' or 'manualreduction', updating the gui accordingly. Will not 
        update image if the mode stays the same.

        Arguments:
            new_mode [str]: either 'skyfit' or 'manualreduction'

        """
        # Won't update image if not necessary
        if self.mode == new_mode:
            first_time = True
        else:
            first_time = False


        if new_mode == 'skyfit':

            self.mode = 'skyfit'
            self.skyfit_button.setDisabled(True)
            self.manualreduction_button.setDisabled(False)

            self.updateLeftLabels()
            self.tab.onSkyFit()
            self.pick_marker.hide()
            self.pick_marker2.hide()
            self.great_circle_line.hide()
            self.region.hide()
            if hasattr(self, "region_zoom"):
                self.region_zoom.hide()
            self.img_frame.setMouseEnabled(True, True)
            self.star_pick_mode = False
            self.cursor.hide()
            self.cursor2.hide()
            self.fr_box.hide()

            if not first_time and self.img.img_handle.input_type != 'dfn':
                self.img_zoom.loadImage(self.mode, self.img_type_flag)
                self.img.loadImage(self.mode, self.img_type_flag)

            for action in self.file_menu.actions():
                self.file_menu.removeAction(action)

            for action in self.view_menu.actions():
                self.view_menu.removeAction(action)

            self.file_menu.addActions([self.new_platepar_action,
                                       self.save_state_platepar_action,
                                       self.quick_save_platepar_action,
                                       self.load_state_action])
            self.file_menu.addSeparator()
            self.file_menu.addActions([self.save_pairs_action, self.load_pairs_action])
            self.file_menu.addSeparator()
            self.file_menu.addAction(self.calibration_files_action)

            self.view_menu.addActions([self.toggle_info_action,
                                       self.toggle_zoom_window])

            # Update TLE label
            tle_text = "latest downloaded"
            if self.tle_file:
                tle_text = os.path.basename(self.tle_file)
            self.tab.settings.updateTLELabel(tle_text)

            self.star_pick_info.setText(self.star_pick_info_text_str)

            # Refresh mode-aware Help content
            self.tab.help.updateHelp()

        else:
            self.mode = 'manualreduction'
            self.skyfit_button.setDisabled(False)
            self.manualreduction_button.setDisabled(True)

            # The pointing indicator is only relevant in skyfit mode
            if hasattr(self, 'pointing_indicator'):
                self.pointing_indicator.hide()

            self.img_type_flag = 'avepixel'
            self.tab.settings.updateMaxAvePixel()
            self.img_zoom.loadImage(self.mode, self.img_type_flag)
            self.img.loadImage(self.mode, self.img_type_flag)
            self.showFRBox()

            for action in self.file_menu.actions():
                self.file_menu.removeAction(action)

            for action in self.view_menu.actions():
                self.view_menu.removeAction(action)

            self.file_menu.addActions([self.save_reduction_action,
                                       self.save_current_frame_action,
                                       self.load_state_action])
            self.file_menu.addSeparator()
            self.file_menu.addAction(self.calibration_files_action)

            self.view_menu.addActions([self.toggle_info_action,
                                       self.toggle_zoom_window])
            #self.star_pick_info.setText(self.star_pick_info_text_str)

            self.updateLeftLabels()
            # self.show_zoom_window = False
            # self.zoom_window.hide()

            self.resetStarPick()
            self.img_frame.setMouseEnabled(True, True)
            self.star_pick_info.hide()
            self.star_pick_mode = False
            self.cursor.hide()
            self.cursor2.hide()
            self.tab.onManualReduction()

            # Refresh mode-aware Help content
            self.tab.help.updateHelp()

            self.pick_marker.show()
            self.pick_marker2.show()
            self.great_circle_line.show()
            self.region.show()
            if hasattr(self, "region_zoom"):
                self.region_zoom.show()

            # Update the great circle
            self.updateGreatCircle()

        # Switch the navigation slider between images and frames
        self.updateImageNavigationDisplay()


    def changeStation(self, dir_path=None, config_override=None):
        """
        Load a new station folder and reload everything. If dir_path is None, a folder picker is shown.
        Returns True on success, False on cancellation or failure.

        Arguments:
            dir_path: [str] Path to data folder or file. If a file, uses its parent directory.
            config_override: [str or list] Config path override, passed to loadConfigFromDirectory.
        """
        if dir_path is None:
            dir_path = str(QtWidgets.QFileDialog.getExistingDirectory(self, "Select new station folder",
                                                                      self.dir_path,
                                                                      QtWidgets.QFileDialog.Option.ShowDirsOnly))

        if not dir_path:
            return False

        # If a file path was given, use the parent directory
        if os.path.isfile(dir_path):
            dir_path = os.path.dirname(dir_path)

        prev_input_path = self.input_path
        prev_dir_path = self.dir_path
        prev_config = self.config
        prev_img_handle = self.img_handle if self.hasData() else None

        try:
            self.input_path = dir_path
            self.dir_path = dir_path

            # Load config - use override if provided, otherwise auto-detect from dir
            if config_override is None:

                # Frames saved by RMS come without a config file: take that of their station
                frames_config = savedFramesStationConfig(self.dir_path)
                if frames_config is not None:
                    config_override = [frames_config]

            if config_override is not None:
                self.config = cr.loadConfigFromDirectory(config_override, self.dir_path)
            else:
                self.config = cr.loadConfigFromDirectory('.', self.dir_path)

            # Force the CV2 backend
            self.config.media_backend = 'cv2'

            # Update original catalog file and band ratios for the new station
            self._original_catalog_file = self.config.star_catalog_file
            self._original_band_ratios = self.config.star_catalog_band_ratios

            self.detectInputType(use_fr_files=self.use_fr_files)

            if self.img_handle is None:
                raise RuntimeError("No loadable image data found in the selected folder.")

            # Recreate saturation mask with new image dimensions
            saturation_mask_img = np.zeros_like(self.img_handle.loadChunk().maxpixel).T
            self.saturation_mask_img = np.zeros(saturation_mask_img.shape + (4,), dtype='uint8')
            self.saturation_mask.setImage(self.saturation_mask_img)

            # Update ImageItems with new handle before loading platepar (which triggers drawing)
            self.img.changeHandle(self.img_handle)
            self.img_zoom.changeHandle(self.img_handle)
            if not self.tab.hist.auto_levels:
                self.tab.hist.setLevels(0, self.img.fullScaleValue())

            # Sync both image items to the histogram levels (setImage assigns each item independent
            #   min/max levels, and an unchanged histogram won't re-emit them)
            self.img.setLevels(self.tab.hist.getLevels())
            self.img_zoom.setLevels(self.tab.hist.getLevels())

            # Now that the new image dimensions are available, load this station's mask (or clear a
            #   previous station's mask if this one has none), then render the overlay
            self.initMaskFromFile()
            self.updateMaskOverlayImage()

            self.catalog_stars = self.loadCatalogStars(self.config.catalog_mag_limit)
            self.cat_lim_mag = self.config.catalog_mag_limit
            self.loadCalstars()

            # Search for platepar files in the new directory, prompt if ambiguous
            platepar_path = self._findPlatepar()
            if platepar_path is None:
                # User cancelled — abort folder change
                return False
            if platepar_path:
                self.loadPlatepar(update=True, platepar_file=platepar_path)
            else:
                self.loadPlatepar(update=True, platepar_file='')
            self.platepar_modified = False

            # Update catalog combo box selection
            self.tab.settings.populateCatalogList()

            # Update view limits based on actual image dimensions
            img_width = self.img.data.shape[0]
            img_height = self.img.data.shape[1]
            if img_height/img_width < self.img_frame.height()/self.img_frame.width():
                self.img_frame.setLimits(xMin=0, xMax=img_width, yMin=None, yMax=None)
            else:
                self.img_frame.setLimits(xMin=None, xMax=None, yMin=0, yMax=img_height)

            self.img_frame.autoRange(padding=0)

            self.paired_stars = PairedStars()
            self.updatePairedStars()
            self.pick_list = {}
            self.residuals = None
            self.updateFitResiduals()
            self.updatePicks()
            self.drawPhotometryColoring()
            self.photometry()

            self.updateStars()
            self.updateDistortion()
            self.updateLeftLabels()
            self.updateImageNavigationDisplay()
            self.tab.debruijn.updateTable()

            # Session state from the previous folder must not leak into this one: the
            # re-detected star sets belong to the old station's frames and would otherwise
            # be merged into this station's star data (validation, Find Best Frame)
            self.star_detection_override_data = {}
            self.star_detection_override_enabled = False
            self.tab.star_detection.use_override_checkbox.setChecked(False)
            self.ignore_calstars = False
            self.tab.star_detection.ignore_calstars_checkbox.setChecked(False)
            self.tab.star_detection.ignore_calstars_checkbox.setEnabled(False)

            self.initStarDetectionOverrides()
            self.updateFindBestFrameButton()

            # The stored cross-frame validation belongs to the previous folder's night
            self.night_validation = None
            self.updateValidationStatus()
            self.updateNightPairsOverlay()

            # Clear the fit residual overlay (lines and the residual/mag/SNR labels) - it
            # belongs to the previous folder's fit
            if hasattr(self, 'residual_lines_img'):
                self.residual_lines_img.clear()
                self.residual_lines_astro.clear()
            if hasattr(self, 'residual_text'):
                self.residual_text.clear()

            # The tuned catalog limiting magnitude belongs to the previous station's camera -
            # left set, it silently feeds the new station's auto-fit final stages
            self.catalog_lm_tuned = False

            # Satellite tracks were projected with the previous folder's platepar and times
            self.clearSatelliteTrackItems()

            # Populate menus with mode-specific actions (including F1 shortcut)
            self.changeMode(self.mode)

            # Load UWO flat/dark if applicable
            if self.usingUWOData():
                flat_file, self.flat_struct = self.loadFlat()
                if flat_file:
                    self.flat_source_path = flat_file
                dark_file, self.dark = self.loadDark()
                if dark_file:
                    self.dark_source_path = dark_file

                self.activateWindow()

                if self.flatbiassub and (self.flat_struct is not None):
                    self.flat_struct.applyDark(self.dark)
                    self.img.flat_struct = self.flat_struct
                    self.img_zoom.flat_struct = self.flat_struct

                self.img.dark = self.dark
                self.img_zoom.dark = self.dark
                self.img_zoom.flat_struct = self.flat_struct
                self.img.flat_struct = self.flat_struct
                self.img_zoom.reloadImage()
                self.img.reloadImage()

            return True

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.input_path = prev_input_path
            self.dir_path = prev_dir_path
            self.config = prev_config
            if prev_img_handle is not None:
                self.img_handle = prev_img_handle
            qmessagebox(title="Change Station Failed",
                         message="Could not load station from:\n{}\n\nError: {}".format(dir_path, repr(e)),
                         message_type="error")
            return False

    def onRefractionChanged(self):

        # Update the reference apparent alt/az, as the refraction influences the pointing
        self.platepar.updateRefAltAz()

        self.updateMeasurementRefractionCorrection()

        self.platepar_modified = True
        self.updateStars()
        self.updateLeftLabels()
        self.tab.param_manager.updatePlatepar()


    def onGridChanged(self):

        if self.platepar is None:
            self.celestial_grid.hide()
            return

        # Hide the grid if the FOV is smaller than 5 degrees
        fov_w, fov_h = computeFOVSize(self.platepar)
        if (fov_w < 5) or (fov_h < 5):
            self.celestial_grid.hide()
            return

        if self.grid_visible == 0:
            self.celestial_grid.hide()
        elif self.grid_visible == 1:
            self.celestial_grid.show()
            updateRaDecGrid(self.celestial_grid, self.platepar)
        else:
            self.celestial_grid.show()
            updateAzAltGrid(self.celestial_grid, self.platepar)

    def onScaleChanged(self):
        self.platepar_modified = True
        self.updateFitResiduals()
        self.updateStars()
        self.updateLeftLabels()

    def onFitParametersChanged(self):
        self.platepar_modified = True
        self.updateDistortion()
        self.updateStars()
        self.updateLeftLabels()

    def onExtinctionChanged(self):
        self.platepar_modified = True
        self.photometry()
        self.updateLeftLabels()
        if self.apparent_mag_corr_enabled:
            self.updateStars()

    def onVignettingChanged(self):
        self.platepar_modified = True
        self.photometry()
        self.updateLeftLabels()
        if self.apparent_mag_corr_enabled:
            self.updateStars()

    def onAzAltChanged(self):
        self.platepar_modified = True
        self.platepar.updateRefRADec(preserve_rotation=True)
        self.updateStars()
        self.updateLeftLabels()

    def onRotChanged(self):
        self.platepar_modified = True
        self.platepar.pos_angle_ref = rotationWrtHorizonToPosAngle(self.platepar,
                                                                   self.platepar.rotation_from_horiz)
        self.updateStars()
        self.updateLeftLabels()

    def onFrameResize(self):
        """ What happens when the window is resized. """

        self.star_pick_info.setPos(0, self.img_frame.height() - 50)

        if self.config.height/self.config.width < self.img_frame.height()/self.img_frame.width():
            self.img_frame.setLimits(xMin=0,
                                     xMax=self.config.width,
                                     yMin=None,
                                     yMax=None)
        else:
            self.img_frame.setLimits(xMin=None,
                                     xMax=None,
                                     yMin=0,
                                     yMax=self.config.height)

        # The geo point markers are sized relative to the displayed image, so they have to be rescaled
        self.updateGeoMarkerSize()

    def mouseOverStatus(self, x, y):
        """ Format the status message which will be printed in the status bar below the plot.

        Arguments:
            x: [float] Plot X coordinate.
            y: [float] Plot Y coordinate.

        Return:
            [str]: formatted output string to be written in the status bar
        """

        # Early return with just coordinates if no data loaded
        if not self.hasData():
            return "x={:7.2f}  y={:7.2f}".format(x, y)

        # Write image X, Y coordinates and image intensity
        if 0 <= x <= self.img.data.shape[0] - 1 and 0 <= y <= self.img.data.shape[1] - 1:

            intens = self.img.data[int(x), int(y)]

            # The full-precision average is a float in ADU, the other views are integers
            if np.issubdtype(self.img.data.dtype, np.floating):
                intens_str = "{:7.2f}".format(intens)
            else:
                intens_str = "{:5d}".format(intens)

            status_str = "x={:7.2f}  y={:7.2f}  Intens={:s}".format(x, y, intens_str)
        else:
            status_str = "x={:7.2f}  y={:7.2f}  Intens=--".format(x, y)

        # Add coordinate info if platepar is present
        if self.platepar is not None:

            # Get the current frame time
            time_data = [self.img.img_handle.currentTime()]

            # Use a modified platepar if ground points are being picked
            pp_tmp = copy.deepcopy(self.platepar)
            if self.meas_ground_points:
                pp_tmp.switchToGroundPicks()

            # Compute RA, dec
            jd, ra, dec, _ = xyToRaDecPP(time_data, [x], [y], [1], pp_tmp, extinction_correction=False)

            # Compute alt, az
            azim, alt = trueRaDec2ApparentAltAz(ra[0], dec[0], jd[0], pp_tmp.lat, pp_tmp.lon, \
                                                pp_tmp.refraction, \
                                                refraction_scale=refractionScale(pp_tmp.elev))


            # If ground points are measured, change the text for alt/az
            if self.meas_ground_points:
                status_str += ",  Azim={:6.2f} Alt={:6.2f} (GROUND)".format(azim, alt)
            else:
                status_str += ",  Azim={:6.2f} Alt={:6.2f} (date)".format(azim, alt)


            # Add RA/Dec info
            status_str += ", RA={:6.2f} Dec={:+6.2f} (J2000)".format(ra[0], dec[0])

        return status_str


    def zoom(self):
        """ Update the zoom window to zoom on the correct position """
        self.zoom_window.autoRange()
        # zoom_scale = 0.1
        # self.zoom_window.scaleBy(zoom_scale, QPoint(*self.mouse))
        self.zoom_window.setXRange(self.mouse_x - 20, self.mouse_x + 20)
        self.zoom_window.setYRange(self.mouse_y - 20, self.mouse_y + 20)

    def updateBottomLabel(self):
        """ Update bottom label with current mouse position """
        self.status_bar.showMessage(self.mouseOverStatus(self.mouse_x, self.mouse_y))

    def updateFileManagerButton(self):
        """Update the File Manager button style — amber when anything is unsaved."""
        unsaved = False
        if self.hasData():
            if self.platepar_modified:
                unsaved = True
            elif self.isConfigModified():
                unsaved = True
            elif hasattr(self, 'tab') and hasattr(self.tab, 'mask') and self._maskUnsaved('detection'):
                unsaved = True

        if unsaved:
            self.file_manager_button.setStyleSheet(
                "QPushButton { background-color: #e65100; color: white; font-weight: bold;"
                " border: 1px solid #bf360c; padding: 3px 8px; border-radius: 3px; }"
            )
        else:
            self.file_manager_button.setStyleSheet("")

    def updateLeftLabels(self):
        """ Update the two labels on the left with their information """

        if not self.hasData():
            return

        # The empty-state hint force-shows the info panel; restore the hidden-by-default state
        # once data is loaded (F1 toggles it from then on)
        if getattr(self, '_label1_empty_hint', False):
            self._label1_empty_hint = False
            self.label1.hide()

        # Refresh the optical-axis pointing indicator (zenith arrow, elevation, WASD step size). This
        # is the common path for the pan (WASD), rotation (Q/E), scale and step-size (+/-) keys.
        self.updatePointingIndicator()

        # Sky fit
        if self.mode == 'skyfit':
            ra_centre, dec_centre = self.computeCentreRADec()

            # Show text on image with platepar parameters
            text_str = "Station: {:s} \n".format(self.platepar.station_code)
            text_str += self.img_handle.name() + '\n\n'
            text_str += self.img_type_flag + '\n'
            text_str += u'Ref Az   = {:.3f}\N{DEGREE SIGN}\n'.format(self.platepar.az_centre)
            text_str += u'Ref Alt  = {:.3f}\N{DEGREE SIGN}\n'.format(self.platepar.alt_centre)
            text_str += u'Rot horiz = {:.3f}\N{DEGREE SIGN}\n'.format(rotationWrtHorizon(self.platepar))
            text_str += u'Rot eq    = {:.3f}\N{DEGREE SIGN}\n'.format(rotationWrtStandard(self.platepar))
            # text_str += 'Ref RA  = {:.3f}\n'.format(self.platepar.RA_d)
            # text_str += 'Ref Dec = {:.3f}\n'.format(self.platepar.dec_d)
            text_str += "Pix scale = {:.3f}'/px\n".format(60/self.platepar.F_scale)
            text_str += 'Lim mag   = {:.1f}\n'.format(self.cat_lim_mag)
            text_str += 'Increment = {:.2f}\n'.format(self.key_increment)
            text_str += 'Img Gamma = {:.2f}\n'.format(self.img.gamma)
            text_str += 'Camera Gamma = {:.2f}\n'.format(self.config.gamma)
            text_str += "Refraction corr = {:s}\n".format(str(self.platepar.refraction))
            text_str += "Distortion type = {:s}\n".format(
                self.platepar.distortion_type)

            # Add aspect info if the radial distortion is used
            if not self.platepar.distortion_type.startswith("poly"):
                text_str += "Equal aspect    = {:s}\n".format(str(self.platepar.equal_aspect))

            text_str += "Extinction Scale = {:.2f}\n".format(self.platepar.extinction_scale)
            text_str += '\n'
            sign, hh, mm, ss = decimalDegreesToSexHours(ra_centre)
            if sign < 0:
                sign_str = '-'
            else:
                sign_str = ' '
            text_str += 'RA centre  = {:s}{:02d}h {:02d}m {:05.2f}s\n'.format(sign_str, hh, mm, ss)
            text_str += u'Dec centre = {:.3f}\N{DEGREE SIGN}\n'.format(dec_centre)
            text_str += 'FOV = {:.2f}x{:.2f}\N{DEGREE SIGN}'.format(*computeFOVSize(self.platepar))

        # Manual reduction
        else:
            text_str = "Station: {:s} \n".format(self.platepar.station_code)
            text_str += self.img_handle.name() + '\n\n'
            text_str += self.img_type_flag + '\n'
            # Tag a time that comes from the camera's per-frame SEI record rather than start + frame/fps
            sei_time = getattr(self.img_handle, 'frame_times_rel', None) is not None
            text_str += "Time  = {:s}{:s}\n".format(
                self.img_handle.currentFrameTime(dt_obj=True).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3],
                " (SEI)" if sei_time else "")
            text_str += 'Frame = {:d} / {:d}\n'.format(self.img.getFrame(), self.img_handle.total_frames - 1)
            if self.img_handle.input_type == "ff":
                if self.use_fr_files:
                    text_str += 'Line = {:d}\n'.format(self.img_handle.current_line)
            text_str += 'Image gamma = {:.2f}\n'.format(self.img.gamma)
            text_str += 'Camera gamma = {:.2f}\n'.format(self.config.gamma)
            text_str += 'Refraction = {:s}'.format(str(self.platepar.refraction))

        # F1 is the key people press when they want the shortcut list, but it only toggles this
        # panel - the list itself lives in the Help tab, so say where it is
        text_str += "\n\nSHIFT+F1 Help   {:s}+/ Shortcuts".format(self.ctrl_label)

        # Only update the text; visibility of the top-left panel is controlled by F1 (toggleInfo)
        self.label1.setText(text_str)

        # Update window title with current image name
        mode_label = "SkyFit" if self.mode == 'skyfit' else "ManualReduction"
        self.setWindowTitle("{} - {}".format(mode_label, self.img_handle.name()))

        # Update satellite marker position
        self.updateSatelliteMarker()

        # Refresh File Manager button glow
        self.updateFileManagerButton()


    def updateStars(self, only_update_catalog=False):
        """ Updates only the stars, including catalog stars, calstars and paired stars.

        Keyword arguments:
            only_update_catalog: [bool] If True, only the catalog stars will be updated. (default: False)

        """

        # Keep the night-pairs overlay consistent with the platepar (cheap no-op when
        # nothing changed; clears the overlay when a manual fit invalidates the validation)
        self.updateNightPairsOverlay()

        if not self.hasData():
            return

        if not only_update_catalog:

            # Draw stars that were paired in picking mode
            self.updatePairedStars()
            self.onGridChanged()  # for ease of use

            # Draw stars detected on this image
            if self.draw_calstars:
                self.updateCalstars()

            # Update constellation lines
            if self.show_constellations:
                self.updateConstellations()
            elif self.constellation_lines_bg.isVisible():
                self.constellation_lines_bg.hide()
                self.constellation_lines_fg.hide()

            # Update solar system bodies (planets, Moon, Sun)
            self.updatePlanets()


        # If in skyfit mode, take the time of the chunk
        # If in manual reduction mode, take the time of the current frame
        if self.mode == 'skyfit':
            ff_jd = date2JD(*self.img_handle.currentTime())
        else:
            ff_jd = date2JD(*self.img_handle.currentFrameTime())

        # Update the geo points
        if self.geo_points_obj is not None:

            # Compute RA/Dec of geo points
            self.geo_points_obj.update(self.platepar, ff_jd)

            # RA, dec, and fake magnitude of geo points. The plate coordinates are used because every
            #   consumer below compares them through the plate's own projection, which must not refract
            #   the ground points.
            self.geo_points = np.c_[self.geo_points_obj.ra_plate_data, \
                self.geo_points_obj.dec_plate_data, np.ones_like(self.geo_points_obj.ra_plate_data)]

            # Compute image coordinates of geo points (the refraction the plate applies was already taken
            #   out of the plate coordinates, so the points land where the camera sees them)
            self.geo_x, self.geo_y, _ = getCatalogStarsImagePositions(self.geo_points, ff_jd, self.platepar,
                                                                      use_iterative=True)

            geo_xy = np.c_[self.geo_x, self.geo_y]

            # Get indices of points inside the fov
            filtered_indices, _ = self.filterCatalogStarsInsideFOV(self.geo_points, \
                remove_under_horizon=False, sort_declination=True)

            # Create a mask to filter out all points outside the image and the FOV
            filter_indices_mask = np.zeros(len(geo_xy), dtype=bool)
            filter_indices_mask[filtered_indices] = True
            filtered_indices_all = filter_indices_mask & (geo_xy[:, 0] > 0) \
                                                    & (geo_xy[:, 0] < self.platepar.X_res) \
                                                    & (geo_xy[:, 1] > 0) \
                                                    & (geo_xy[:, 1] < self.platepar.Y_res)

            self.geo_filtered_indices = filtered_indices_all


            # Hold a list of geo points (equatorial coordinates) which are visible inside the FOV (with a
            #   fake magnitude)
            geo_xy = geo_xy[self.geo_filtered_indices]
            self.geo_x_filtered, self.geo_y_filtered = geo_xy.T

            # Plot geo points
            if self.catalog_stars_visible:

                # The marker size is scaled with the frame size so that the markers look the same
                #   regardless of the screen resolution and the display scaling
                self.geo_markers.setData(x=self.geo_x_filtered + 0.5, y=self.geo_y_filtered + 0.5, \
                    size=self.geoMarkerSize())
                self.geo_markers2.setData(x=self.geo_x_filtered + 0.5, y=self.geo_y_filtered + 0.5, \
                    size=self.geoMarkerSizeZoom())


        ### Draw catalog stars on the image using the current platepar ###
        ######################################################################################################

        # Get positions of catalog stars on the image. The iterative inversion of the forward mapping
        # keeps the displayed positions exact even mid auto-fit, when only the forward polynomial has
        # been fitted so far
        self.catalog_x, self.catalog_y, catalog_mag = getCatalogStarsImagePositions(self.catalog_stars, \
                                                                                    ff_jd, self.platepar, \
                                                                                    use_iterative=True)

        # Apply apparent magnitude correction if enabled
        if self.apparent_mag_corr_enabled:
            # Extinction: makes stars near horizon dimmer
            ra_catalog = self.catalog_stars[:, 0]
            dec_catalog = self.catalog_stars[:, 1]
            catalog_mag = extinctionCorrectionTrueToApparent(
                catalog_mag, ra_catalog, dec_catalog, ff_jd, self.platepar
            )

            # Vignetting: makes stars near image edges dimmer
            vignetting_coeff = self.platepar.vignetting_coeff
            if vignetting_coeff is not None and vignetting_coeff != 0.0:
                radius = np.hypot(
                    self.catalog_x - self.platepar.X_res / 2.0,
                    self.catalog_y - self.platepar.Y_res / 2.0
                )
                cos_vr = np.clip(np.cos(vignetting_coeff * radius), 1e-6, 1.0)
                catalog_mag = catalog_mag - 10.0 * np.log10(cos_vr)

        cat_stars_xy = np.c_[self.catalog_x, self.catalog_y, catalog_mag]

        ### Take only those stars inside the FOV  and image ###

        # Get indices of stars inside the fov
        filtered_indices, _ = self.filterCatalogStarsInsideFOV(self.catalog_stars)

        # Create a mask to filter out all stars outside the image and the FOV
        filter_indices_mask = np.zeros(len(cat_stars_xy), dtype=bool)
        filter_indices_mask[filtered_indices] = True
        filtered_indices_all = filter_indices_mask & (cat_stars_xy[:, 0] > 0) \
                                                & (cat_stars_xy[:, 0] < self.platepar.X_res) \
                                                & (cat_stars_xy[:, 1] > 0) \
                                                & (cat_stars_xy[:, 1] < self.platepar.Y_res)

        # Filter by corrected apparent magnitude if correction is enabled
        if self.apparent_mag_corr_enabled:
            filtered_indices_all = filtered_indices_all & (cat_stars_xy[:, 2] <= self.cat_lim_mag)

        # Filter out catalog image stars
        cat_stars_xy_unmasked = cat_stars_xy[filtered_indices_all]

        # Track original catalog indices for precomputed HTML lookup
        original_indices_unmasked = np.where(filtered_indices_all)[0]

        # Create a filtered catalog
        self.catalog_stars_filtered_unmasked = self.catalog_stars[filtered_indices_all]

        # Filter spectral type
        if hasattr(self, 'catalog_stars_spectral_type') and (self.catalog_stars_spectral_type is not None):
            spectral_type_unmasked = self.catalog_stars_spectral_type[filtered_indices_all]
        else:
            spectral_type_unmasked = None

        # Filter star names
        if hasattr(self, 'catalog_stars_preferred_names') and (self.catalog_stars_preferred_names is not None):
            star_names_unmasked = self.catalog_stars_preferred_names[filtered_indices_all]
        else:
            star_names_unmasked = None

        # Filter common names
        if hasattr(self, 'catalog_stars_common_names') and (self.catalog_stars_common_names is not None):
            common_names_unmasked = self.catalog_stars_common_names[filtered_indices_all]
        else:
            common_names_unmasked = None


        if (self.mask is None) or (not hasattr(self.mask, 'img')):
            cat_stars_xy, self.catalog_stars_filtered = [], []
            self.catalog_stars_spectral_type_filtered = []
            self.catalog_stars_preferred_names_filtered = []
            self.catalog_stars_common_names_filtered = []
            self._filtered_original_indices = []

            # Prepare iterators
            if spectral_type_unmasked is None:
                spectral_type_unmasked = [None]*len(cat_stars_xy_unmasked)

            if star_names_unmasked is None:
                star_names_unmasked = [None]*len(cat_stars_xy_unmasked)

            if common_names_unmasked is None:
                common_names_unmasked = [None]*len(cat_stars_xy_unmasked)

            iterator = zip(original_indices_unmasked, cat_stars_xy_unmasked, self.catalog_stars_filtered_unmasked, spectral_type_unmasked, star_names_unmasked, common_names_unmasked)

            for orig_idx, star_xy, star_radec, star_spec, star_name, common_name in iterator:
                cat_stars_xy.append(star_xy)
                self.catalog_stars_filtered.append(star_radec)
                self.catalog_stars_spectral_type_filtered.append(star_spec)
                self.catalog_stars_preferred_names_filtered.append(star_name)
                self.catalog_stars_common_names_filtered.append(common_name)
                self._filtered_original_indices.append(orig_idx)

        else:

            cat_stars_xy, self.catalog_stars_filtered = [], []
            self.catalog_stars_spectral_type_filtered = []
            self.catalog_stars_preferred_names_filtered = []
            self.catalog_stars_common_names_filtered = []
            self._filtered_original_indices = []

            # Prepare iterators
            if spectral_type_unmasked is None:
                spectral_type_unmasked = [None]*len(cat_stars_xy_unmasked)

            if star_names_unmasked is None:
                star_names_unmasked = [None]*len(cat_stars_xy_unmasked)

            if common_names_unmasked is None:
                common_names_unmasked = [None]*len(cat_stars_xy_unmasked)

            iterator = zip(original_indices_unmasked, cat_stars_xy_unmasked, self.catalog_stars_filtered_unmasked, spectral_type_unmasked, star_names_unmasked, common_names_unmasked)


            for orig_idx, star_xy, star_radec, star_spec, star_name, common_name in iterator:

                # Make sure that the dimensions of the mask match the image dimensions
                if (self.mask.img.shape[0] == self.img.data.shape[0]) or \
                   (self.mask.img.shape[1] == self.img.data.shape[1]):

                    # Check if the star is inside the mask
                    if self.mask.img[int(star_xy[1]), int(star_xy[0])] != 0:
                        cat_stars_xy.append(star_xy)
                        self.catalog_stars_filtered.append(star_radec)
                        self.catalog_stars_spectral_type_filtered.append(star_spec)
                        self.catalog_stars_preferred_names_filtered.append(star_name)
                        self.catalog_stars_common_names_filtered.append(common_name)
                        self._filtered_original_indices.append(orig_idx)

                # If the mask dimensions don't match the image dimensions, ignore the mask
                else:
                    cat_stars_xy.append(star_xy)
                    self.catalog_stars_filtered.append(star_radec)
                    self.catalog_stars_spectral_type_filtered.append(star_spec)
                    self.catalog_stars_preferred_names_filtered.append(star_name)
                    self.catalog_stars_common_names_filtered.append(common_name)
                    self._filtered_original_indices.append(orig_idx)

        # Convert to an array in any case
        cat_stars_xy = np.array(cat_stars_xy)

        # Create a list of filtered catalog image coordinates
        if len(cat_stars_xy):
            self.catalog_x_filtered, self.catalog_y_filtered, catalog_mag_filtered = cat_stars_xy.T
        else:
            self.catalog_x_filtered, self.catalog_y_filtered, catalog_mag_filtered = [], [], []

        # Show stars on the image
        if self.catalog_stars_visible:

            # Only show if there are any stars to show
            if len(catalog_mag_filtered):

                cat_mag_faintest = np.max(catalog_mag_filtered)

                # Plot catalog stars
                self.catalog_marker_size = ((4.0 + (cat_mag_faintest - catalog_mag_filtered))/2.0)**(2*2.512*0.5)

                self.cat_star_markers.setData(x=self.catalog_x_filtered + 0.5, \
                    y=self.catalog_y_filtered + 0.5, size=self.catalog_marker_size)
                self.cat_star_markers2.setData(x=self.catalog_x_filtered + 0.5, \
                    y=self.catalog_y_filtered + 0.5, size=self.catalog_marker_size)
                
                # Plot spectral type text and/or star names
                self.spectral_type_text_list.clear()

                # Pre-set visibility so items added will inherit correct state
                should_show = self.catalog_stars_visible and (self.show_spectral_type or self.show_star_names)
                self.spectral_type_text_list.setVisible(should_show)

                # Check if we have any data to render
                has_spectral_data = hasattr(self, 'catalog_stars_spectral_type_filtered') and \
                                    (self.catalog_stars_spectral_type_filtered is not None) and \
                                    len(self.catalog_stars_spectral_type_filtered) > 0
                has_name_data = hasattr(self, 'catalog_stars_preferred_names_filtered') and \
                                (self.catalog_stars_preferred_names_filtered is not None) and \
                                len(self.catalog_stars_preferred_names_filtered) > 0

                # Check if we should render anything
                if (self.show_spectral_type or self.show_star_names) and \
                   (has_spectral_data or has_name_data):

                    # Determine the number of stars to iterate over
                    n_stars = len(self.catalog_x_filtered)

                    # Prepare iterators - use data if available, otherwise None placeholders
                    if has_spectral_data:
                        iter_spectral = self.catalog_stars_spectral_type_filtered
                    else:
                        iter_spectral = [None] * n_stars

                    if has_name_data:
                        iter_names = self.catalog_stars_preferred_names_filtered
                    else:
                        iter_names = [None] * n_stars

                    if hasattr(self, 'catalog_stars_common_names_filtered') and \
                       (self.catalog_stars_common_names_filtered is not None):
                        iter_common_names = self.catalog_stars_common_names_filtered
                    else:
                        iter_common_names = [None] * n_stars


                    # Sort by brightness (magnitude) so brightest stars get labels first
                    # catalog_stars_filtered has (ra, dec, mag) - lower mag = brighter
                    if len(self.catalog_stars_filtered) > 0:
                        mags = np.array([s[2] for s in self.catalog_stars_filtered])
                        brightness_order = np.argsort(mags)  # Brightest first
                    else:
                        brightness_order = np.arange(n_stars)

                    # Keep track of placed labels using spatial grid for O(1) overlap checking
                    # Grid cell size matches exclusion zone
                    grid_cell_x = 50
                    grid_cell_y = 15
                    placed_labels_grid = {}  # Dict: (grid_x, grid_y) -> list of (x, y)

                    def checkOverlap(x, y):
                        """Check if position overlaps with any placed label. O(1) average."""
                        gx = int(x // grid_cell_x)
                        gy = int(y // grid_cell_y)
                        # Check current cell and adjacent cells
                        for dx in (-1, 0, 1):
                            for dy in (-1, 0, 1):
                                cell = (gx + dx, gy + dy)
                                if cell in placed_labels_grid:
                                    for (px, py) in placed_labels_grid[cell]:
                                        if abs(y - py) < 15 and abs(x - px) < 50:
                                            return True
                        return False

                    def addToGrid(x, y):
                        """Add position to spatial grid."""
                        cell = (int(x // grid_cell_x), int(y // grid_cell_y))
                        if cell not in placed_labels_grid:
                            placed_labels_grid[cell] = []
                        placed_labels_grid[cell].append((x, y))

                    # Check if we have precomputed HTML available
                    has_precomputed_spectral = hasattr(self, '_star_label_html_spectral') and self._star_label_html_spectral
                    has_precomputed_name = hasattr(self, '_star_label_html_name') and self._star_label_html_name
                    has_original_indices = hasattr(self, '_filtered_original_indices') and self._filtered_original_indices

                    # Initialize TextItem cache if not present
                    if not hasattr(self, '_star_label_cache'):
                        self._star_label_cache = {}

                    # Cache key suffix: different display options produce different HTML
                    _cache_key_suffix = (self.show_spectral_type, self.show_star_names)

                    # Iterate in brightness order (brightest first), limited by magnitude
                    for sort_idx in brightness_order:
                        i = sort_idx

                        # Skip stars fainter than the magnitude limit
                        star_mag = mags[i] if i < len(mags) else 99.0
                        if star_mag > self.label_mag_limit:
                            continue
                        spec_type = iter_spectral[i] if iter_spectral else None
                        star_name = iter_names[i] if iter_names else None
                        common_name = iter_common_names[i] if iter_common_names else None

                        html_text = ""
                        has_text = False

                        # Get original catalog index for precomputed HTML lookup
                        orig_idx = self._filtered_original_indices[i] if has_original_indices and i < len(self._filtered_original_indices) else None

                        # Add spectral type - use precomputed HTML if available
                        if self.show_spectral_type:
                            if has_precomputed_spectral and orig_idx is not None and self._star_label_html_spectral[orig_idx]:
                                html_text += self._star_label_html_spectral[orig_idx]
                                has_text = True
                            elif (spec_type is not None) and (len(spec_type) > 0):
                                # Fallback to computing HTML (for catalogs loaded before this change)
                                hex_color = "#90ee90"  # Default light green
                                first_char = spec_type[0].upper()
                                if 'infrared' in spec_type.lower():
                                    hex_color = "#990000"
                                elif first_char == 'O':
                                    hex_color = "#9bb0ff"
                                elif first_char == 'B':
                                    hex_color = "#aabfff"
                                elif first_char == 'A':
                                    hex_color = "#cad7ff"
                                elif first_char == 'F':
                                    hex_color = "#f8f7ff"
                                elif first_char == 'G':
                                    hex_color = "#fff4ea"
                                elif first_char == 'K':
                                    hex_color = "#ffd2a1"
                                elif first_char == 'M':
                                    hex_color = "#ffcc6f"
                                display_type = "IR" if 'infrared' in spec_type.lower() else spec_type
                                html_text += f'<span style="color: {hex_color};">{display_type}</span>'
                                has_text = True

                        # Add star name - use precomputed HTML if available
                        if self.show_star_names:
                            if has_precomputed_name and orig_idx is not None and self._star_label_html_name[orig_idx]:
                                if has_text:
                                    html_text += "<br>"
                                html_text += self._star_label_html_name[orig_idx]
                                has_text = True
                            elif (star_name is not None) and (len(star_name) > 0):
                                if has_text:
                                    html_text += "<br>"
                                url_name = star_name.replace(' ', '+')
                                display_name = common_name if common_name else star_name
                                html_text += f'<a href="https://simbad.cds.unistra.fr/simbad/sim-id?Ident={url_name}" style="color: #dddddd; text-decoration: none;">{display_name}</a>'
                                has_text = True

                        if not has_text:
                            continue

                        # Check for overlap with existing labels using spatial grid
                        curr_x = self.catalog_x_filtered[i]
                        curr_y = self.catalog_y_filtered[i]

                        if checkOverlap(curr_x, curr_y):
                            continue

                        addToGrid(curr_x, curr_y)

                        # Check cache for existing TextItem (keyed by original index + display options)
                        _cache_key = (orig_idx, _cache_key_suffix) if orig_idx is not None else None
                        if _cache_key is not None and _cache_key in self._star_label_cache:
                            # Reuse cached TextItem - just update position
                            text_item = self._star_label_cache[_cache_key]
                            text_item.setPos(self.catalog_x_filtered[i] - 3,
                                             self.catalog_y_filtered[i] + 0.5)
                        else:
                            # Create new TextItem with HTML
                            # Anchor (1.0, 0.5) places text right edge at anchor point
                            # Small offset clears the marker without drifting too much on zoom
                            text_item = TextItem(html=html_text, anchor=(1.0, 0.5))
                            text_item.setAlign(QtCore.Qt.AlignmentFlag.AlignRight)
                            text_item.setPos(self.catalog_x_filtered[i] - 3,
                                             self.catalog_y_filtered[i] + 0.5)
                            # Cache for reuse
                            if _cache_key is not None:
                                self._star_label_cache[_cache_key] = text_item

                        self.spectral_type_text_list.addTextItem(text_item)

            else:
                print('No catalog stars visible!')

        else:
            # Catalog stars not visible - hide the text list
            self.spectral_type_text_list.setVisible(False)


    def updatePlanets(self):
        """ Update the display of solar system bodies (planets, Moon, Sun). """

        if not ASTROPY_AVAILABLE:
            return

        if not self.catalog_stars_visible:
            self.planet_markers.setData(pos=[])
            self.planet_markers2.setData(pos=[])
            self.planet_labels.clear()
            return

        if self.platepar is None:
            return

        # Get observation time
        if self.mode == 'skyfit':
            obs_time = self.img_handle.currentTime()
        else:
            obs_time = self.img_handle.currentFrameTime()

        ff_jd = date2JD(*obs_time)

        # Check if we need to recompute ephemerides (expensive astropy calls)
        # Only recompute when the observation time changes
        #   While the navigation slider is moving, the ephemerides at hand are kept: the bodies hardly
        #   move among the stars from one image to the next, and they are computed for the image the
        #   slider settles on (finishSliderNavigation).
        keep_ephemerides = self._nav_interactive and (self._planet_cache_time is not None)

        if (self._planet_cache_time != obs_time[:6]) and (not keep_ephemerides):
            # Convert to astropy Time
            dt = datetime.datetime(*obs_time[:6])
            t = Time(dt)

            # Observer location
            loc = EarthLocation(lat=self.platepar.lat, lon=self.platepar.lon,
                               height=self.platepar.elev)

            # Bodies to display (name, display_name)
            bodies = [
                ('sun', 'Sun'),
                ('moon', 'Moon'),
                ('mercury', 'Mercury'),
                ('venus', 'Venus'),
                ('mars', 'Mars'),
                ('jupiter', 'Jupiter'),
                ('saturn', 'Saturn'),
                ('uranus', 'Uranus'),
                ('neptune', 'Neptune'),
            ]

            # Get sun position for magnitude calculations
            sun = get_sun(t)

            # Compute and cache ephemerides
            self._planet_cache_radec = []
            for body_name, display_name in bodies:
                try:
                    # Get body position (GCRS apparent coordinates)
                    body = get_body(body_name, t, loc)
                    ra_deg = body.ra.deg
                    dec_deg = body.dec.deg

                    # Compute apparent magnitude
                    mag = computeSolarSystemMagnitude(body_name, body, sun, t)

                    self._planet_cache_radec.append((display_name, ra_deg, dec_deg, mag))

                except Exception as e:
                    # Skip bodies that fail (e.g., if ephemeris data is missing)
                    pass

            self._planet_cache_time = obs_time[:6]

        # Now compute x/y positions from cached RA/Dec (this is fast and depends on platepar)
        planet_x = []
        planet_y = []
        planet_names = []
        planet_mags = []
        planet_ra = []
        planet_dec = []

        # Get current FOV center coordinates for filtering (apparent coordinates)
        fov_ra, fov_dec = self.computeCentreRADec()

        # Gate bodies on angular distance from the FOV centre, using the same selection radius as the
        # catalog star filtering (subsetCatalog). The projected-bounds check below is NOT a sufficient
        # FOV test on its own: a radial distortion polynomial extrapolated beyond its fit range can fold
        # far-off-sky points back into the image, so a body well outside the FOV would otherwise project
        # in-bounds and pop in and out as the pointing changes.
        fov_radius = getFOVSelectionRadius(self.platepar)

        for display_name, ra_deg, dec_deg, mag in self._planet_cache_radec:
            # Skip bodies outside the FOV selection radius
            ang_sep = np.degrees(angularSeparation(
                np.radians(ra_deg), np.radians(dec_deg),
                np.radians(fov_ra), np.radians(fov_dec)
            ))
            if ang_sep > fov_radius:
                continue

            # Convert RA/Dec to image coordinates
            body_radec = np.array([[ra_deg, dec_deg, mag]])
            x_arr, y_arr, _ = getCatalogStarsImagePositions(body_radec, ff_jd, self.platepar,
                                                            use_iterative=True)

            if len(x_arr) > 0:
                x, y = x_arr[0], y_arr[0]

                # Check if within image bounds
                if 0 <= x < self.platepar.X_res and 0 <= y < self.platepar.Y_res:
                    planet_x.append(x)
                    planet_y.append(y)
                    planet_names.append(display_name)
                    planet_mags.append(mag)
                    planet_ra.append(ra_deg)
                    planet_dec.append(dec_deg)

        # Store planet data for potential calibration use
        self.planet_data = list(zip(planet_names, planet_x, planet_y, planet_ra, planet_dec, planet_mags))

        # Update markers
        if planet_x:
            self.planet_markers.setData(x=np.array(planet_x) + 0.5,
                                        y=np.array(planet_y) + 0.5)
            self.planet_markers2.setData(x=np.array(planet_x) + 0.5,
                                         y=np.array(planet_y) + 0.5)

            # Update labels with name and magnitude
            self.planet_labels.clear()
            for i, name in enumerate(planet_names):
                mag_str = "{:+.1f}".format(planet_mags[i])
                label = TextItem("{} ({})".format(name, mag_str), color=(255, 200, 0), anchor=(1.0, 0.5))
                label.setPos(planet_x[i] - 15, planet_y[i] + 0.5)
                self.planet_labels.addTextItem(label)
        else:
            self.planet_markers.setData(pos=[])
            self.planet_markers2.setData(pos=[])
            self.planet_labels.clear()


    def updatePairedStars(self):
        """ Draws the stars that were picked for calibration as well as draw the residuals and star magnitude.
        """
        if len(self.paired_stars) > 0:
            self.sel_cat_star_markers.setData(pos=self.paired_stars.imageCoords(draw=True))
            self.sel_cat_star_markers2.setData(pos=self.paired_stars.imageCoords(draw=True))

        else:
            self.sel_cat_star_markers.setData(pos=[])
            self.sel_cat_star_markers2.setData(pos=[])

        self.centroid_star_markers.setData(pos=[])
        self.centroid_star_markers2.setData(pos=[])

        # Draw photometry
        if len(self.paired_stars) >= 2:
            self.photometry()

        # Update the round-trip error overlay
        self.updateErrorOverlay()

        self.tab.param_manager.updatePairedStars(min_fit_stars=self.getMinFitStars())


    def toggleErrorOverlay(self):
        """ Toggle the round-trip error overlay display. """
        self.error_overlay_enabled = not self.error_overlay_enabled
        self.updateErrorOverlay()


    def updateErrorOverlayThreshold(self, threshold):
        """ Update error overlay threshold and refresh display.

        Arguments:
            threshold: [float] Errors below this value (pixels) will be fully transparent.
        """
        self.error_overlay_threshold = threshold

        # Update the label in the settings panel
        self.tab.settings.error_overlay_value_label.setText('{:.2f} px'.format(threshold))

        # Refresh the overlay if it's enabled (the pixmap is rebuilt from the cached error grid)
        if self.error_overlay_enabled:
            self.updateErrorOverlay()


    def updateErrorOverlay(self):
        """ Update the round-trip error overlay showing the disagreement between the forward and
            reverse astrometric mappings across the image. The error grid is recomputed whenever
            the platepar changes (also feeding the round-trip max readout in the Fit Parameters
            tab); the overlay pixmap itself is only rebuilt when the grid or the transparency
            threshold changes.
        """

        # Remove existing overlay
        if self.error_overlay_item is not None:
            self.img_frame.removeItem(self.error_overlay_item)
            self.error_overlay_item = None

        # Only compute in skyfit mode
        if self.mode != 'skyfit':
            return

        # Check if image is loaded
        if not hasattr(self, 'img') or self.img is None or self.img.data is None:
            return

        # Check if platepar has required data
        if (self.platepar is None) or (getattr(self.platepar, 'JD', None) is None):
            return

        # Get image dimensions
        img_x_max, img_y_max = self.img.data.shape[:2]

        # Recompute whenever any platepar parameter that affects the mapping has changed, so manual
        # adjustments (pointing nudges, distortion edits, refraction toggles, platepar loads) are
        # picked up without having to instrument every mutation site
        pp = self.platepar
        pp_key = (
            pp.RA_d, pp.dec_d, pp.pos_angle_ref, pp.F_scale, pp.Ho, pp.JD, pp.lat, pp.lon,
            pp.refraction, pp.equal_aspect, pp.force_distortion_centre, pp.asymmetry_corr,
            str(pp.distortion_type),
            tuple(pp.x_poly_fwd), tuple(pp.y_poly_fwd), tuple(pp.x_poly_rev), tuple(pp.y_poly_rev),
        )
        if getattr(self, 'error_overlay_pp_key', None) != pp_key:
            self.error_overlay_pp_key = pp_key
            self.error_overlay_needs_update = True

        # Recompute the error grid if needed. This runs even when the overlay display is disabled,
        # so the round-trip max readout in the Fit Parameters tab stays current (the vectorized
        # computation is cheap).
        if self.error_overlay_needs_update or (self.error_overlay_grid is None):

            # Use platepar reference time for both directions to measure pure geometric accuracy
            jd = self.platepar.JD
            time_data = jd2Date(jd)

            stride = self.error_overlay_stride
            x_grid = np.arange(0, img_x_max, stride)
            y_grid = np.arange(0, img_y_max, stride)
            xx, yy = np.meshgrid(x_grid.astype(np.float64), y_grid.astype(np.float64))
            xs, ys = xx.ravel(), yy.ravel()

            try:
                # Round trip: xy -> RA/Dec -> xy, vectorized over the whole grid
                _, ra_arr, dec_arr, _ = xyToRaDecPP([time_data]*len(xs), xs, ys, [1]*len(xs),
                    self.platepar, extinction_correction=False)
                x_rec, y_rec = raDecToXYPP(np.array(ra_arr), np.array(dec_arr), jd, self.platepar)
                err = np.hypot(np.array(x_rec) - xs, np.array(y_rec) - ys)
                self.error_overlay_grid = err.reshape(len(y_grid), len(x_grid))

            except Exception:
                self.error_overlay_grid = np.zeros((len(y_grid), len(x_grid)))

            self.error_overlay_pixmap = None  # Grid changed, cached pixmap is stale
            self.error_overlay_needs_update = False

            # Show the maximum round-trip error under the residuals in the Fit Parameters tab
            if hasattr(self, 'tab') and hasattr(self.tab, 'param_manager'):
                self.tab.param_manager.updateRoundtripError(float(np.max(self.error_overlay_grid)))

        # Only draw the overlay if enabled
        if not self.error_overlay_enabled:
            return

        # Rebuild the pixmap if the grid or the threshold changed
        if (self.error_overlay_pixmap is None) \
                or (self.error_overlay_pixmap_threshold != self.error_overlay_threshold):

            error_grid = self.error_overlay_grid

            # Normalize errors for colormap: below threshold is 0, above scales to [0, 1]
            error_normalized = np.copy(error_grid)
            error_normalized[error_normalized < self.error_overlay_threshold] = 0

            max_error = np.max(error_normalized)
            if max_error > self.error_overlay_threshold:
                # Map [threshold, max_error] to [0, 1]
                above = error_normalized >= self.error_overlay_threshold
                error_normalized[above] = (error_normalized[above] - self.error_overlay_threshold) \
                    /(max_error - self.error_overlay_threshold)

            # Create RGBA image using the hot colormap (registry API on modern matplotlib)
            if hasattr(matplotlib, 'colormaps'):
                cmap = matplotlib.colormaps.get_cmap('hot')
            else:
                cmap = plt.get_cmap('hot')
            rgba_grid = cmap(error_normalized)  # Shape: (h, w, 4)

            # Alpha channel: 0 below threshold, otherwise scale with error (max 60% opacity)
            alpha = np.where(error_grid < self.error_overlay_threshold, 0,
                            np.clip(error_normalized*0.6, 0, 0.6))
            rgba_grid[:, :, 3] = alpha

            rgba_uint8 = (rgba_grid*255).astype(np.uint8)

            # Resize to match image dimensions - cv2.resize expects (width, height)
            rgba_resized = cv2.resize(rgba_uint8, (img_x_max, img_y_max),
                                     interpolation=cv2.INTER_LINEAR)

            # Convert to QPixmap and cache for reuse
            height, width, channel = rgba_resized.shape
            q_img = QtGui.QImage(rgba_resized.data, width, height, 4*width,
                                QtGui.QImage.Format_RGBA8888)
            self.error_overlay_pixmap = QtGui.QPixmap.fromImage(q_img)
            self.error_overlay_pixmap_threshold = self.error_overlay_threshold

        self.error_overlay_item = QtWidgets.QGraphicsPixmapItem(self.error_overlay_pixmap)
        self.error_overlay_item.setZValue(0.5)  # Between image (0) and overlays (1)
        self.img_frame.addItem(self.error_overlay_item)


    def updateCalstars(self):
        """ Draw extracted stars on the current image. """

        # Handle using FR files
        ff_name_c = convertFRNameToFF(self.img_handle.name())

        # Choose data source: override detections or original CALSTARS
        star_data = None
        if self.star_detection_override_enabled and ff_name_c in self.star_detection_override_data:
            star_data = np.array(self.star_detection_override_data[ff_name_c])
        elif ff_name_c in self.calstars:
            star_data = np.array(self.calstars[ff_name_c])

        if star_data is not None and len(star_data) > 0:
            # Get star coordinates
            y = star_data[:, 0]
            x = star_data[:, 1]

            # Split off detections at blacklisted hot pixel positions - they get amber rings
            # instead of green. The blacklist file is re-read here so external updates (the
            # nightly pipeline, python -m RMS.HotPixels) show up on the next image change
            hot = self._hotPixelMask(x, y)

            # Set both the inner and outer rings
            self.calstar_markers.setData(x=x[~hot] + 0.5, y=y[~hot] + 0.5)
            self.calstar_markers2.setData(x=x[~hot] + 0.5, y=y[~hot] + 0.5)
            self.calstar_markers_outer.setData(x=x[~hot] + 0.5, y=y[~hot] + 0.5)
            self.calstar_markers_outer2.setData(x=x[~hot] + 0.5, y=y[~hot] + 0.5)

            for markers in self.hotpixel_marker_items:
                markers.setData(x=x[hot] + 0.5, y=y[hot] + 0.5)

        else:
            # Clear all markers if no stars
            self.calstar_markers.setData(pos=[])
            self.calstar_markers2.setData(pos=[])
            self.calstar_markers_outer.setData(pos=[])
            self.calstar_markers_outer2.setData(pos=[])

            for markers in self.hotpixel_marker_items:
                markers.setData(pos=[])


    def initStarDetectionOverrides(self):
        """ Initialize star detection override parameters from config. """
        if hasattr(self.config, 'intensity_threshold'):
            self.override_star_gate_factor = getattr(self.config, 'star_gate_factor', 3.0)
        if hasattr(self.config, 'neighborhood_size'):
            self.override_neighborhood_size = self.config.neighborhood_size
        if hasattr(self.config, 'max_stars'):
            # The session budget is a desktop compute limit - deep by default for
            # calibration work; only the config budget tracks the station config
            self.override_max_stars = 2000
            self.override_config_max_stars = self.config.max_stars
        if hasattr(self.config, 'max_global_intensity'):
            self.override_max_global_intensity = self.config.max_global_intensity
        if hasattr(self.config, 'gamma'):
            self.override_gamma = self.config.gamma
        if hasattr(self.config, 'segment_radius'):
            self.override_segment_radius = self.config.segment_radius
        if hasattr(self.config, 'max_feature_ratio'):
            self.override_max_feature_ratio = self.config.max_feature_ratio
        if hasattr(self.config, 'roundness_threshold'):
            self.override_roundness_threshold = self.config.roundness_threshold

        # Update UI sliders
        self.tab.star_detection.loadFromConfig(self.config)


    def updateStarGateFactor(self, value):
        """ Update the adaptive gate factor override parameter. """
        self.override_star_gate_factor = value
        self._updateConfigSaveButtonState()

    def updateNeighborhoodSize(self, value):
        """ Update neighborhood size override parameter. """
        self.override_neighborhood_size = value
        self._updateConfigSaveButtonState()

    def updateMaxStars(self, value):
        """ Update the SkyFit session max stars parameter (used for re-detection, never saved). """
        self.override_max_stars = value

    def updateConfigMaxStars(self, value):
        """ Update the max_stars value that Save Config writes to the station config. """
        self.override_config_max_stars = value
        self._updateConfigSaveButtonState()

    def updateMaxGlobalIntensity(self, value):
        """ Update max global intensity (too-bright image cutoff) override parameter. """
        self.override_max_global_intensity = value
        self._updateConfigSaveButtonState()

    def updateGamma(self, value):
        """ Update gamma override parameter. """
        self.override_gamma = value

        # If override is enabled, also sync config.gamma and platepar.gamma
        if self.star_detection_override_enabled:
            self.config.gamma = value
            if self.platepar is not None:
                self.platepar.gamma = value

        self._updateConfigSaveButtonState()
        self.updateLeftLabels()

    def updateSegmentRadius(self, value):
        """ Update segment radius override parameter. """
        self.override_segment_radius = value
        self._updateConfigSaveButtonState()

    def updateMaxFeatureRatio(self, value):
        """ Update max feature ratio override parameter. """
        self.override_max_feature_ratio = value
        self._updateConfigSaveButtonState()

    def updateRoundnessThreshold(self, value):
        """ Update roundness threshold override parameter. """
        self.override_roundness_threshold = value
        self._updateConfigSaveButtonState()

    def isConfigModified(self):
        """Check if Star Detection overrides differ from the loaded config."""
        cfg = self.config
        # bool() guards against numpy scalars leaking through the or-chain (e.g. a tuned
        # cat_lim_mag is a numpy float, and PyQt's setEnabled rejects numpy.bool)
        return bool(
            abs(self.override_star_gate_factor - getattr(cfg, 'star_gate_factor', self.override_star_gate_factor)) > 1e-6
            or self.override_neighborhood_size != getattr(cfg, 'neighborhood_size', self.override_neighborhood_size)
            or self.configMaxStars() != getattr(cfg, 'max_stars', self.configMaxStars())
            or self.override_max_global_intensity != getattr(cfg, 'max_global_intensity', self.override_max_global_intensity)
            or self.override_segment_radius != getattr(cfg, 'segment_radius', self.override_segment_radius)
            or abs(self.override_max_feature_ratio - getattr(cfg, 'max_feature_ratio', self.override_max_feature_ratio)) > 1e-6
            or abs(self.override_roundness_threshold - getattr(cfg, 'roundness_threshold', self.override_roundness_threshold)) > 1e-6
            # Compare gamma against the original config value: with override enabled,
            # the in-memory config.gamma is synced to the slider and would mask the change
            or abs(self.override_gamma - (self._original_config_gamma
                if self._original_config_gamma is not None
                else getattr(cfg, 'gamma', self.override_gamma))) > 0.00005
            or self.isTunedCatalogLMUnsaved()
        )

    def configMaxStars(self):
        """Return the max_stars value that a config save writes.

        The session budget (override_max_stars) is a desktop compute limit and is never saved;
        only the config budget tracks the station config.
        """
        return self.override_config_max_stars

    def isTunedCatalogLMUnsaved(self):
        """Check if the tuner found a catalog LM that is not the one in the config.

        Only the tuned LM counts. The working LM (the spinboxes, the R/F keys, plate fitting) is
        never saved, so it must not mark the config as modified either.
        """
        if not getattr(self, 'catalog_lm_tuned', False) or not hasattr(self, 'tuned_cat_lim_mag'):
            return False

        # Compare at the one decimal the config is written with
        cfg_lm = getattr(self.config, 'catalog_mag_limit', self.tuned_cat_lim_mag)

        return abs(round(self.tuned_cat_lim_mag, 1) - cfg_lm) > 0.05

    def _updateConfigSaveButtonState(self):
        """Enable/disable the Save Config button based on whether overrides differ from config."""
        if hasattr(self, 'tab') and hasattr(self.tab, 'star_detection'):
            self.tab.star_detection.save_config_button.setEnabled(self.isConfigModified())
        self.updateFileManagerButton()

    def updateCatalogLMFromStarDetection(self, value):
        """ Update catalog limiting magnitude from Star Detection panel spinbox. """
        self.cat_lim_mag = value
        self.catalog_stars = self.loadCatalogStars(self.cat_lim_mag)

        # Sync the Settings panel spinbox
        self.tab.settings.lim_mag.blockSignals(True)
        self.tab.settings.lim_mag.setValue(value)
        self.tab.settings.lim_mag.blockSignals(False)

        self.updateLeftLabels()
        self.updateStars()

        # The LM is part of what Save Config writes, so refresh the save button and the
        #   File Manager's unsaved indicator
        self._updateConfigSaveButtonState()


    def toggleStarDetectionOverride(self):
        """ Toggle between using override detections and original CALSTARS. """
        self.star_detection_override_enabled = not self.star_detection_override_enabled

        # Update both platepar.gamma and config.gamma to match the detection source
        if self.star_detection_override_enabled:
            # Store original config gamma before overriding
            if self._original_config_gamma is None:
                self._original_config_gamma = getattr(self.config, 'gamma', 1.0)

            # Using override detections - use override gamma everywhere
            if self.platepar is not None:
                self.platepar.gamma = self.override_gamma
            self.config.gamma = self.override_gamma
            print(f"Switched to override detections (gamma={self.override_gamma:.3f})")
        else:
            # Using original CALSTARS - restore original gamma
            if self._original_config_gamma is not None:
                if self.platepar is not None:
                    self.platepar.gamma = self._original_config_gamma
                self.config.gamma = self._original_config_gamma
                print(f"Switched to original CALSTARS (gamma={self._original_config_gamma:.3f})")

        # Update the display
        self.updateCalstars()

        # "Ignore CALSTARS" only means anything while the override detections are in use
        self.tab.star_detection.ignore_calstars_checkbox.setEnabled(
            self.star_detection_override_enabled)

        self.updateDetectionSourceStatus()


    def toggleIgnoreCalstars(self):
        """ Toggle whether the night-wide steps fall back to CALSTARS on frames that were not
            re-detected (see nightStarData). """

        self.ignore_calstars = self.tab.star_detection.ignore_calstars_checkbox.isChecked()

        n_frames = len(getattr(self, 'star_detection_override_data', None) or {})
        if self.ignore_calstars:
            print("Ignoring CALSTARS: night-wide steps will use the {:d} re-detected frame(s) "
                  "only".format(n_frames))
        else:
            print("Using CALSTARS for frames that were not re-detected")

        self.updateDetectionSourceStatus()


    def updateDetectionSourceStatus(self):
        """ Refresh the star detection panel's status line for the current frame. """

        override_data = getattr(self, 'star_detection_override_data', None) or {}
        ff_name = self.img_handle.name()

        if self.star_detection_override_enabled and ff_name in override_data:
            self.tab.star_detection.updateStatus(True, len(override_data[ff_name]),
                                                 override_frames=len(override_data))
        elif self.star_detection_override_enabled:
            self.tab.star_detection.updateStatus(True, override_frames=len(override_data))
        else:
            self.tab.star_detection.updateStatus(False)


    def redetectStars(self):
        """ Re-detect stars on current image using override parameters. """

        # Skip placeholder images
        ff_name = self.img_handle.name()
        if ff_name is not None and "_placeholder" in ff_name:
            print("  Skipping placeholder image")
            return

        print(f"Re-detecting stars with: gate_factor={self.override_star_gate_factor:.1f}, "
              f"neighborhood={self.override_neighborhood_size}, segment_radius={self.override_segment_radius}, "
              f"max_stars={self.override_max_stars}, gamma={self.override_gamma:.3f}")

        # Ensure unsaved mask polygons are applied to the detection
        self.mask = MaskStructure(self.generateMaskImage())

        # Call extractStarsFF with override parameters
        try:
            # Temporarily modify config to use override parameters
            original_star_gate_factor = getattr(self.config, 'star_gate_factor', 3.0)
            original_neighborhood_size = getattr(self.config, 'neighborhood_size', 10)
            original_max_stars = getattr(self.config, 'max_stars', 200)
            original_max_global_intensity = getattr(self.config, 'max_global_intensity', 230)
            original_gamma = getattr(self.config, 'gamma', 1.0)
            original_segment_radius = getattr(self.config, 'segment_radius', 4)
            original_max_feature_ratio = getattr(self.config, 'max_feature_ratio', 0.8)
            original_roundness_threshold = getattr(self.config, 'roundness_threshold', 0.5)

            # Set override values
            self.config.star_gate_factor = self.override_star_gate_factor
            self.config.neighborhood_size = self.override_neighborhood_size
            self.config.max_stars = self.override_max_stars
            self.config.max_global_intensity = self.override_max_global_intensity
            self.config.gamma = self.override_gamma
            self.config.segment_radius = self.override_segment_radius
            self.config.max_feature_ratio = self.override_max_feature_ratio
            self.config.roundness_threshold = self.override_roundness_threshold

            hp_xy = self._hotPixelsForExtraction()

            extra_info = {}
            try:
                star_list = extractStarsFF(
                    self.dir_path,
                    ff_name,
                    config=self.config,
                    flat_struct=self.flat_struct if hasattr(self, 'flat_struct') else None,
                    dark=self.dark if hasattr(self, 'dark') else None,
                    mask=self.mask if hasattr(self, 'mask') else None,
                    extra_info=extra_info,
                    hot_pixels=hp_xy
                )
            finally:
                # Restore original config values
                self.config.star_gate_factor = original_star_gate_factor
                self.config.neighborhood_size = original_neighborhood_size
                self.config.max_stars = original_max_stars
                self.config.max_global_intensity = original_max_global_intensity
                self.config.gamma = original_gamma
                self.config.segment_radius = original_segment_radius
                self.config.max_feature_ratio = original_max_feature_ratio
                self.config.roundness_threshold = original_roundness_threshold

            if star_list:
                # extractStarsFF returns: ff_name, x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count
                ff_name_ret, x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count = star_list

                # Construct star data in CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
                # Note: intensity=IntensSum (integrated), amplitude=Ampltd (peak)
                star_data = list(zip(y_arr, x_arr, intensity, amplitude, fwhm, background, snr, saturated_count))

                # Store the override detected stars
                self.star_detection_override_data[ff_name] = star_data
                self.updateFindBestFrameButton()
                original_count = len(self.calstars.get(ff_name, []))
                print(f"  Detected {len(star_data)} stars (original: {original_count})")

                # Enable override mode and update display. A single-frame re-detect does not
                # touch "Ignore CALSTARS" - one frame is no reason to drop the night - but the
                # checkbox becomes usable now that overrides are in play.
                self.star_detection_override_enabled = True
                self.tab.star_detection.use_override_checkbox.setChecked(True)
                self.tab.star_detection.ignore_calstars_checkbox.setEnabled(True)

                # Sync gamma: keep override gamma in config and platepar
                if self._original_config_gamma is None:
                    self._original_config_gamma = original_gamma
                self.config.gamma = self.override_gamma
                if self.platepar is not None:
                    self.platepar.gamma = self.override_gamma
                print(f"  Using override gamma={self.override_gamma:.3f} for photometry")

                self.updateCalstars()
                num_candidates = extra_info.get('num_candidates')
                self.tab.star_detection.updateStatus(True, len(star_data), candidate_count=num_candidates)

            else:
                print("  No stars detected")
                self.tab.star_detection.updateStatus(False)

        except Exception as e:
            print(f"  Error during star detection: {e}")
            traceback.print_exc()


    def nightStarData(self):
        """ The star data the night-wide steps work from: CALSTARS with the re-detected
            (override) frames laid on top.

        The substitution is per frame, so frames that were never re-detected keep their
        CALSTARS entry. That is usually what you want, but not when the CALSTARS detections
        are themselves the problem: Re-Detect All only reaches the FF files present on disk,
        while CALSTARS routinely covers the whole night, so most of the pool would stay as it
        was. "Ignore CALSTARS" drops those frames instead of filling them in.

        Frames with no stars are left out either way - a frame that re-detected to zero stars
        must not fall back to its CALSTARS entry.

        Return:
            [dict] {ff_name: star_data}
        """

        override_enabled = getattr(self, 'star_detection_override_enabled', False)
        override_data = getattr(self, 'star_detection_override_data', None) or {}

        if override_enabled and getattr(self, 'ignore_calstars', False):
            merged = dict(override_data)

        else:
            merged = dict(self.calstars) if (hasattr(self, 'calstars') and self.calstars) else {}
            if override_enabled:
                merged.update(override_data)

            # Nothing loaded but re-detected frames in hand: they are all there is
            elif override_data and not merged:
                merged = dict(override_data)

        # Curate: drop detections at blacklisted hot pixel positions. Legacy CALSTARS files and
        # re-detected frames still contain them (the display marks them amber), but the
        # night-wide fitting steps must never treat them as stars. The blacklist is loaded once
        # here, not per frame
        if getattr(self.config, 'hot_pixels_filter', True):

            hp_xy = self._loadHotPixelCoords()

            if len(hp_xy):
                curated, _ = HotPixels.filterStarList(list(merged.items()), hp_xy,
                    getattr(self.config, 'hot_pixels_radius', 2.0))
                merged = dict(curated)

        return {ff: stars for ff, stars in merged.items() if len(stars) > 0}


    def saveOverrideCalstars(self):
        """ Write the current star data - CALSTARS merged with any re-detected (override)
            frames, or the re-detected frames alone when CALSTARS is being ignored - to a
            CALSTARS file for sharing or offline analysis. """

        merged = self.nightStarData()

        if not merged:
            qmessagebox(title='Save CALSTARS', message="No star data to save!",
                        message_type="warning")
            return

        default_name = "CALSTARS_{:s}_override.txt".format(self.config.stationID)
        file_path, _ = QFileDialog.getSaveFileName(self, "Save CALSTARS",
            os.path.join(self.dir_path, default_name), "CALSTARS files (*.txt)")
        if not file_path:
            return

        star_list = [[ff, [list(row) for row in merged[ff]]] for ff in sorted(merged)]
        CALSTARS.writeCALSTARS(star_list, os.path.dirname(file_path),
                               os.path.basename(file_path), self.config.stationID,
                               self.platepar.Y_res if self.platepar else self.config.height,
                               self.platepar.X_res if self.platepar else self.config.width)
        print("Saved {:d} frames of star data to {:s}".format(len(star_list), file_path))
        self.status_bar.showMessage("CALSTARS saved: {:s}".format(os.path.basename(file_path)))


    def redetectAllImages(self):
        """ Re-detect stars on all images using override parameters. """
        print("Re-detecting stars on all images...")

        # Ensure unsaved mask polygons are applied to the detection
        self.mask = MaskStructure(self.generateMaskImage())

        # Get the list of all FF files on disk, excluding placeholders. Enumerate the disk
        # (not the CALSTARS keys) so stations without a CALSTARS file still get all frames
        ff_files = [f for f in sorted(os.listdir(self.dir_path))
                    if validFFName(f) and "_placeholder" not in f
                    and os.path.isfile(os.path.join(self.dir_path, f))]
        if not ff_files:
            print("  No FF files found on disk")
            return

        total = len(ff_files)
        success_count = 0

        # Disable buttons during processing
        self.tab.star_detection.redetect_all_button.setText("Re-Detecting...")
        self.tab.star_detection.redetect_all_button.setEnabled(False)
        self.tab.star_detection.redetect_button.setEnabled(False)
        self.tab.star_detection.tune_button.setEnabled(False)
        self._beginCancellableOperation()
        self.status_bar.showMessage(f"Re-detecting stars on {total} images...")
        QtWidgets.QApplication.processEvents()

        # Save original config values
        original_star_gate_factor = getattr(self.config, 'star_gate_factor', 3.0)
        original_neighborhood_size = getattr(self.config, 'neighborhood_size', 10)
        original_max_stars = getattr(self.config, 'max_stars', 200)
        original_max_global_intensity = getattr(self.config, 'max_global_intensity', 230)
        original_gamma = getattr(self.config, 'gamma', 1.0)
        original_segment_radius = getattr(self.config, 'segment_radius', 4)
        original_max_feature_ratio = getattr(self.config, 'max_feature_ratio', 0.8)
        original_roundness_threshold = getattr(self.config, 'roundness_threshold', 0.5)

        # Set override values
        self.config.star_gate_factor = self.override_star_gate_factor
        self.config.neighborhood_size = self.override_neighborhood_size
        self.config.max_stars = self.override_max_stars
        self.config.max_global_intensity = self.override_max_global_intensity
        self.config.gamma = self.override_gamma
        self.config.segment_radius = self.override_segment_radius
        self.config.max_feature_ratio = self.override_max_feature_ratio
        self.config.roundness_threshold = self.override_roundness_threshold

        # Loaded once for the whole run
        hp_xy = self._hotPixelsForExtraction()

        try:
            for i, ff_name in enumerate(ff_files):
                print(f"  Processing {i+1}/{total}: {ff_name}")

                # Update status bar and keep UI responsive; the Stop button aborts here,
                # keeping the frames re-detected so far
                self.status_bar.showMessage(
                    f"Re-detecting stars... {i+1}/{total} ({success_count} successful)")
                try:
                    self._checkCancelled()
                except OperationCancelled:
                    print("Re-detection stopped by the user after "
                          f"{success_count}/{total} frames.")
                    self.status_bar.showMessage(
                        f"Re-detection stopped ({success_count}/{total} frames done)")
                    break

                try:
                    extra_info = {}
                    star_list = extractStarsFF(
                        self.dir_path,
                        ff_name,
                        config=self.config,
                        flat_struct=self.flat_struct if hasattr(self, 'flat_struct') else None,
                        dark=self.dark if hasattr(self, 'dark') else None,
                        mask=self.mask if hasattr(self, 'mask') else None,
                        extra_info=extra_info,
                        hot_pixels=hp_xy
                    )

                    if star_list:
                        ff_name_ret, x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count = star_list
                        # CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
                        star_data = list(zip(y_arr, x_arr, intensity, amplitude, fwhm, background, snr, saturated_count))
                        self.star_detection_override_data[ff_name] = star_data
                        self.updateFindBestFrameButton()
                        
                        # Store candidate count in star data if needed, or handle separately. 
                        # For redetectAllImages, we usually just update the main status for the last one
                        num_candidates = extra_info.get('num_candidates')
                        self.tab.star_detection.updateStatus(True, len(star_data), candidate_count=num_candidates)
                        
                        success_count += 1

                except Exception as e:
                    print(f"    Error: {e}")

        finally:
            # Restore original config values
            self.config.star_gate_factor = original_star_gate_factor
            self.config.neighborhood_size = original_neighborhood_size
            self.config.max_stars = original_max_stars
            self.config.max_global_intensity = original_max_global_intensity
            self.config.gamma = original_gamma
            self.config.segment_radius = original_segment_radius
            self.config.max_feature_ratio = original_max_feature_ratio
            self.config.roundness_threshold = original_roundness_threshold

            # Re-enable buttons
            self._endCancellableOperation()
            self.tab.star_detection.redetect_all_button.setText("Re-Detect All")
            self.tab.star_detection.redetect_all_button.setEnabled(True)
            self.tab.star_detection.redetect_button.setEnabled(True)
            self.tab.star_detection.tune_button.setEnabled(True)

        print(f"  Completed: {success_count}/{total} images processed")
        self.status_bar.showMessage(
            f"Re-detection complete: {success_count}/{total} images processed")

        # Enable override mode and update display
        self.star_detection_override_enabled = True
        self.tab.star_detection.use_override_checkbox.setChecked(True)

        # A full re-detect is the case where falling back to CALSTARS is least likely to be
        # wanted: the whole point was to replace those detections. Tick "Ignore CALSTARS" so
        # the night-wide steps use these frames only - it stays visible and can be unticked.
        self.ignore_calstars = True
        self.tab.star_detection.ignore_calstars_checkbox.setEnabled(True)
        self.tab.star_detection.ignore_calstars_checkbox.setChecked(True)
        n_calstars = len(getattr(self, 'calstars', None) or {})
        print("  Ignoring CALSTARS: night-wide steps will use the {:d} re-detected frame(s) "
              "instead of {:d} CALSTARS frame(s)".format(
                  len(self.star_detection_override_data), n_calstars))

        # Sync gamma: keep override gamma in config and platepar
        if self._original_config_gamma is None:
            self._original_config_gamma = original_gamma
        self.config.gamma = self.override_gamma
        if self.platepar is not None:
            self.platepar.gamma = self.override_gamma
        print(f"  Using override gamma={self.override_gamma:.3f} for photometry")

        self.updateCalstars()
        self.updateDetectionSourceStatus()


    # Gate factor sweep, high (bright stars only) down to deep. The candidate gate is
    # noise-adaptive (RMS.ExtractStars.adaptiveContrastThreshold), so this factor - not the
    # legacy intensity threshold - is what extraction reads, and it is per-camera.
    GATE_SWEEP_FACTORS = (20.0, 15.0, 12.0, 10.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.5, 3.0, 2.5, 2.0)

    # A detection counts as real only within this radius of a catalog star. Deliberately
    # tighter than the FWHM-scaled radius used elsewhere: real centroids sit well under a
    # pixel from their catalog position, and a wider window mostly buys chance matches.
    GATE_SWEEP_MATCH_RADIUS = 2.0

    # How far below the best measured precision the sweep will still go in exchange for
    # depth. A camera whose precision curve is flat is not gate-limited at all, so the
    # deepest gate wins; one that degrades as the gate opens is held near its own best.
    # Deliberately tight: on a well-behaved camera the curve stays flat well past the 3.0
    # network default, and a loose slack would walk the whole fleet deeper than the value
    # the depth-dependent flux correction was calibrated against.
    GATE_SWEEP_PRECISION_SLACK = 0.02

    # Below this precision even the best gate is noise- or calibration-dominated, and no
    # factor is worth recommending.
    GATE_SWEEP_MIN_PRECISION = 0.50

    # Precision drop (from the best factor seen) at which the sweep gives up on the
    # remaining, deeper factors. Kept well clear of the selection slack: those steps are the
    # slow ones (every admitted candidate gets a PSF fit) and nothing past a collapse of this
    # size can win.
    GATE_SWEEP_ABANDON_DROP = 0.15

    def _ptcComputeFF(self, ff, dir_path):
        """ Compute photon transfer statistics for one FF file.

        Per-pixel temporal variance (stdpixel^2, dequantization-dithered) against the temporal
        mean (avepixel16 when available), gamma-linearized when the FF records a camera gamma.
        Masked pixels and blacklisted hot pixels (blacklist resolved for the FF's own
        directory) are excluded. Shot-noise-limited data gives var = mean/g + read_noise^2.

        The stdpixel trim (top/bottom 4 frames removed) retains ~82% of Gaussian variance;
        the reported corrected slope divides by that factor.

        Return:
            [dict] Curve and fit statistics, or None if the FF has no usable planes.
        """

        if ff is None or ff.stdpixel is None or ff.avepixel is None:
            return None

        # Use the full-precision average if the FF carries one (1/256 ADU units)
        if getattr(ff, 'avepixel16', None) is not None:
            mean_img = ff.avepixel16.astype(np.float64)/256.0
        else:
            mean_img = ff.avepixel.astype(np.float64)

        # Dequantization dither: stdpixel is stored as a rounded integer, so raw variance
        # only takes the values 1, 4, 9, ... Reconstructing the rounding error with +-0.5 ADU
        # uniform dither restores a continuous distribution; the 1/12 ADU^2 the dither itself
        # adds is subtracted
        rng = np.random.RandomState(0)
        std_img = ff.stdpixel.astype(np.float64) + rng.uniform(-0.5, 0.5, size=ff.stdpixel.shape)

        h, w = mean_img.shape

        # Exclude masked pixels (static structures have real but non-photon statistics),
        # reusing the session mask when it matches this FF's geometry
        valid = np.ones((h, w), dtype=bool)
        if self.mask is not None and getattr(self.mask, 'img', None) is not None \
                and self.mask.img.shape == (h, w):
            valid &= self.mask.img != 0

        # Exclude blacklisted hot pixels - defective pixels measure defect statistics, not
        # photon noise
        n_hot_excluded = 0
        if getattr(self.config, 'hot_pixels_filter', True):

            hp_xy = self._loadHotPixelCoords(dir_path)

            if len(hp_xy):
                radius = int(np.ceil(getattr(self.config, 'hot_pixels_radius', 2.0)))
                for hx, hy in hp_xy:
                    xi, yi = int(round(hx)), int(round(hy))
                    y0, y1 = max(0, yi - radius), yi + radius + 1
                    x0, x1 = max(0, xi - radius), xi + radius + 1
                    n_hot_excluded += int(np.count_nonzero(valid[y0:y1, x0:x1]))
                    valid[y0:y1, x0:x1] = False

        vflat = valid.ravel()
        mean_flat = mean_img.ravel()[vflat]
        var_flat = np.maximum((std_img**2).ravel()[vflat] - 1.0/12, 0)
        std_int_flat = ff.stdpixel.ravel()[vflat]

        if len(mean_flat) == 0:
            return None

        bit_depth = ff.nbits if getattr(ff, 'nbits', 0) > 0 else 8*ff.avepixel.dtype.itemsize
        max_level = 2**bit_depth - 1

        # Fraction of pixels at or below the stdpixel storage floor of 1 ADU
        frac_floor = np.mean(std_int_flat <= 1)

        # The FF planes are gamma-encoded; in the encoded domain shot noise is not linear in
        # the mean, so when the camera gamma is known, decode to the linear domain and scale
        # the variance by the local slope (dL/dE)^2
        gamma = getattr(ff, 'avegamma', 1.0)
        linearized = False

        if gamma != 1.0 and gamma > 0:
            enc = np.clip(mean_flat, 1e-3, max_level)
            mean_flat = max_level*(enc/max_level)**(1.0/gamma)
            dl_de = (1.0/gamma)*(enc/max_level)**((1.0 - gamma)/gamma)
            var_flat = var_flat*dl_de**2
            linearized = True

        # Cap the fit below the container ceiling, set in the ENCODED domain: above ~80% of
        # full scale, clipping of the temporal max and the camera's tone-curve knee suppress
        # the recorded noise regardless of the sensor
        if linearized:
            fit_max = max_level*0.8**(1.0/gamma)
        else:
            fit_max = 0.8*max_level

        # Weighted linear fit through binned median variances - the median is robust against
        # star-crossed and residual defective pixels
        bins = np.linspace(np.floor(mean_flat.min()), fit_max, 120)
        bin_idx = np.digitize(mean_flat, bins) - 1

        bin_centers, bin_medians, bin_counts = [], [], []
        for b in range(len(bins) - 1):
            sel = bin_idx == b
            count = int(np.count_nonzero(sel))
            if count < 500:
                continue
            bin_centers.append(0.5*(bins[b] + bins[b + 1]))
            bin_medians.append(np.median(var_flat[sel]))
            bin_counts.append(count)

        slope, intercept = None, None
        if len(bin_centers) >= 3:
            slope, intercept = np.polyfit(bin_centers, bin_medians, 1, w=np.sqrt(bin_counts))

        # Log-binned noise-vs-signal curve, normalized to full scale = 1 so captures of any
        # bit depth land in the same static window. The low count threshold lets the sparse
        # bright region show the rollover and the clipping cliff
        log_bins = np.geomspace(max(np.min(mean_flat), 0.0) + 2.0, max_level, 70)
        lb_idx = np.digitize(mean_flat, log_bins) - 1

        lb_c, lb_sig = [], []
        for b in range(len(log_bins) - 1):
            sel = lb_idx == b
            if np.count_nonzero(sel) < 100:
                continue
            lb_c.append(np.sqrt(log_bins[b]*log_bins[b + 1]))
            lb_sig.append(np.sqrt(np.median(var_flat[sel])))

        return {
            'curve_x': np.array(lb_c)/max_level,
            'curve_y': np.array(lb_sig)/max_level,
            'slope': slope, 'intercept': intercept,
            'gamma': gamma, 'linearized': linearized,
            'bit_depth': bit_depth, 'max_level': max_level, 'fit_max': fit_max,
            'frac_floor': frac_floor, 'std_int': std_int_flat,
            'n_px': len(mean_flat), 'n_hot_excluded': n_hot_excluded,
        }


    def photonTransferCheck(self):
        """ Photon transfer check on the current FF file: median temporal noise against signal
            level (both as fractions of full scale, log-log, static window), plus the raw
            noise histogram.

        Shot-noise-limited data follows a slope-1/2 line; a compressing codec or in-camera
        noise filtering shows as a flattened curve, a dark-end dip below the shot-noise line,
        and mass piled at the 1-ADU storage floor in the histogram. The static normalized
        window makes captures directly comparable - the Compare FF... button overlays any
        other FF file picked from disk (any night, any station).
        """

        # For Gaussian noise, the symmetric 4+4 trim in the FF compressor retains ~82.4% of
        # the sample variance
        TRIM_VAR_CORRECTION = 1/0.824

        ff = getattr(self.img_handle, 'ff', None)
        res = self._ptcComputeFF(ff, self.dir_path)

        if res is None:
            qmessagebox(message="The current image has no avepixel/stdpixel planes.\n"
                "The photon transfer check needs an FF file.",
                title="Photon Transfer", message_type="warning")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 6),
            gridspec_kw={'width_ratios': [1.6, 1]})
        fig.canvas.manager.set_window_title("Photon transfer - " + str(self.img_handle.name()))

        plotted_names = []

        def describeCurve(name, r):
            label = "{:s}  (gamma {:.2f})".format(name, r['gamma'])
            if r['slope'] is not None and r['slope'] > 0:
                label += "\ngain slope {:.2f}, floor {:.1f}%".format(
                    r['slope']*TRIM_VAR_CORRECTION, 100*r['frac_floor'])
            return label

        def plotCurve(r, name, color):
            ax1.loglog(r['curve_x'], r['curve_y'], 'o-', ms=3, lw=1.1, color=color,
                label=describeCurve(name, r))

            if r['slope'] is not None and r['slope'] > 0:
                xf = np.geomspace(1.0, r['fit_max'], 20)
                ax1.loglog(xf/r['max_level'],
                    np.sqrt(r['slope']*xf + max(r['intercept'], 0))/r['max_level'],
                    ls='--', lw=1.0, color=color, alpha=0.6)

            std_max_show = int(min(np.percentile(r['std_int'], 99.9)*2 + 2, r['max_level']))
            ax2.hist(r['std_int'], bins=np.arange(0, std_max_show + 2) - 0.5, log=True,
                histtype='step', lw=1.4, color=color)

            ax1.legend(fontsize=7, loc='lower right')
            plotted_names.append(name)

            # Console summary for logs
            print("\n=== Photon transfer: {} ===".format(name))
            if r['slope'] is not None:
                print("  gain slope={:.4f} (trim-corrected {:.4f}), intercept={:.2f}, "
                      "floor fraction={:.1f}%, {:d} hot px excluded".format(
                          r['slope'], r['slope']*TRIM_VAR_CORRECTION, r['intercept'],
                          100*r['frac_floor'], r['n_hot_excluded']))
            else:
                print("  Not enough populated bins for a fit.")

        # Solid: measured curve. Dashed: its shot-noise fit. Static normalized window - the
        # same for every capture and bit depth, so curves are directly comparable
        plotCurve(res, str(self.img_handle.name()), 'k')

        ax1.set_xlim(1e-3, 1)
        ax1.set_ylim(1e-4, 0.3)
        ax1.grid(True, which='both', alpha=0.3)
        ax1.set_xlabel('signal (fraction of full scale)')
        ax1.set_ylabel('temporal noise $\\sigma$ (fraction of full scale)')
        ax1.set_title('Noise vs signal (log-log, {:s} domain)'.format(
            'linear' if res['linearized'] else 'encoded'))

        ax2.set_xlabel('stdpixel (ADU, integer-stored)')
        ax2.set_ylabel('Pixels (log)')
        ax2.set_title('Temporal noise histogram')

        fig.tight_layout(rect=[0, 0, 1, 0.94])

        # Compare button: overlay the same curve for any FF file picked from disk
        from matplotlib.widgets import Button
        from RMS.Formats import FFfile as FFfileFormat

        btn_ax = fig.add_axes([0.01, 0.945, 0.12, 0.05])
        compare_btn = Button(btn_ax, 'Compare FF...')
        state = {'count': 0}

        def onCompare(event):

            # Parent the dialogs to the plot window itself, so closing them returns focus to
            # the plot instead of the main SkyFit2 window
            plot_win = getattr(fig.canvas.manager, 'window', None)
            dialog_parent = plot_win if isinstance(plot_win, QtWidgets.QWidget) else self

            path, _ = QtWidgets.QFileDialog.getOpenFileName(dialog_parent,
                "Select FF file to compare",
                self.dir_path, "FF files (FF*.fits FF*.bin);;All files (*)")

            if not path:
                return

            cmp_dir, cmp_name = os.path.split(path)

            try:
                cmp_ff = FFfileFormat.read(cmp_dir, cmp_name)
            except Exception as e:
                print("Could not read {:s}: {:s}".format(path, repr(e)))
                return

            if cmp_ff is None:
                print("Could not read {:s}".format(path))
                return

            # The encoding gamma of the selected file may differ from the current one, and
            # older FF files don't record it at all (they read back as 1.0 even when the
            # camera encoded with e.g. 0.45) - let the user confirm or override it
            gamma_rec = getattr(cmp_ff, 'avegamma', 1.0)
            gamma_val, ok = QtWidgets.QInputDialog.getDouble(dialog_parent,
                "Encoding gamma", "Encoding gamma of {:s}\n\n"
                "Recorded in the file: {:.2f}. Older FF files do not record the in-camera\n"
                "gamma and read back as 1.0 - override here if this file was encoded\n"
                "differently.".format(cmp_name, gamma_rec),
                gamma_rec, 0.1, 2.0, 2)

            if not ok:
                return

            cmp_ff.avegamma = gamma_val

            cmp_res = self._ptcComputeFF(cmp_ff, cmp_dir)

            if cmp_res is None:
                print("No usable avepixel/stdpixel planes in {:s}".format(cmp_name))
                return

            state['count'] += 1
            plotCurve(cmp_res, cmp_name, 'C{:d}'.format((state['count'] - 1) % 10))
            fig.canvas.draw_idle()

            # Bring the plot window back to front - some window managers leave focus with the
            # dialog's parent even when the dialog was parented to the plot
            if plot_win is not None:
                try:
                    plot_win.raise_()
                    plot_win.activateWindow()
                except AttributeError:
                    pass

        compare_btn.on_clicked(onCompare)

        # Keep the widget referenced for the figure's lifetime, else the button goes dead
        fig._ptc_compare_btn = compare_btn

        fig.show()

    def tuneStarDetection(self):
        """
        Auto-tune star detection parameters: segment_radius from measured bright-star
        FWHMs, the adaptive gate factor from a precision sweep, and the catalog limiting
        magnitude from matched detections.

        Algorithm:
        1. Use current catalog stars projected to image
        2. Determine segment_radius from bright-star FWHMs
        3. Sweep the adaptive gate factor, counting true positives (within
           GATE_SWEEP_MATCH_RADIUS of a catalog star) against chance-corrected false ones
        4. Find the catalog LM that accounts for the detected true positives
        """
        # Validate platepar exists
        if self.platepar is None:
            qmessagebox(message="A valid platepar is required for tuning.",
                title="Tuning Error", message_type="warning")
            return

        # Get current FF file name
        ff_name = self.img_handle.name()
        if ff_name is None:
            qmessagebox(message="No image loaded.",
                title="Tuning Error", message_type="warning")
            return

        # Skip placeholder images
        if "_placeholder" in ff_name:
            qmessagebox(message="Cannot tune on a placeholder image.\n"
                "Navigate to a real image first.",
                title="Tuning Error", message_type="warning")
            return

        print("NOTE: the star candidacy gate is noise-adaptive; intensity_threshold is not "
              "tuned (extraction ignores it). Tuning covers segment_radius, the adaptive "
              "gate factor and the catalog limiting magnitude.")

        # Update button text and disable during tuning
        self.tab.star_detection.tune_button.setText("Tuning...")
        self.tab.star_detection.tune_button.setEnabled(False)
        QtWidgets.QApplication.processEvents()

        # Store original config values before try block for finally
        original_max_stars = self.config.max_stars

        try:
            # Compute JD for the current image
            jd = date2JD(*self.img_handle.currentTime())

            # Store original config values
            original_star_gate_factor = getattr(self.config, 'star_gate_factor', 3.0)
            original_segment_radius = self.config.segment_radius

            # Temporarily increase max_stars limit during tuning
            self.config.max_stars = max(2000, original_max_stars)

            # Load a DEEP catalog (LM 8.0) for true/false positive matching
            # This ensures we don't miscount faint real stars as false positives
            deep_catalog_lm = 8.0
            deep_catalog = self.loadCatalogStars(deep_catalog_lm)

            if deep_catalog is None or len(deep_catalog) == 0:
                qmessagebox(message="No catalog stars available.",
                    title="Tuning Error", message_type="warning")
                return

            # Filter catalog to stars actually in FOV (prevents back-projection issues)
            # Pass lim_mag explicitly to avoid using self.cat_lim_mag which may differ
            _, deep_catalog_fov = self.filterCatalogStarsInsideFOV(deep_catalog, lim_mag=deep_catalog_lm)
            if len(deep_catalog_fov) == 0:
                qmessagebox(message="No catalog stars visible in FOV.",
                    title="Tuning Error", message_type="warning")
                return

            # Project FOV-filtered catalog to image coordinates
            catalog_x, catalog_y, _ = getCatalogStarsImagePositions(
                deep_catalog_fov, jd, self.platepar)

            # Filter to stars within image bounds
            in_image = ((catalog_x >= 0) & (catalog_x < self.platepar.X_res) &
                       (catalog_y >= 0) & (catalog_y < self.platepar.Y_res))

            # Apply mask filtering if mask exists
            if self.mask is not None and self.mask.img is not None:
                if (self.mask.img.shape[0] == self.platepar.Y_res and
                    self.mask.img.shape[1] == self.platepar.X_res):
                    x_int = np.clip(catalog_x.astype(int), 0, self.mask.img.shape[1] - 1)
                    y_int = np.clip(catalog_y.astype(int), 0, self.mask.img.shape[0] - 1)
                    not_masked = self.mask.img[y_int, x_int] != 0
                    in_image = in_image & not_masked

            # Get visible catalog star positions
            visible_cat_x = catalog_x[in_image]
            visible_cat_y = catalog_y[in_image]
            n_catalog_visible = len(visible_cat_x)

            print(f"\n=== Star Detection Tuning ===")
            print(f"  Using deep catalog (LM={deep_catalog_lm}) for matching: {n_catalog_visible} stars in FOV")

            # Report the hot pixel blacklist - blacklisted detections are excluded from every
            # phase, otherwise they poison the precision estimates
            n_hp = len(self._loadHotPixelCoords()) \
                if getattr(self.config, 'hot_pixels_filter', True) else 0
            if n_hp:
                print(f"  Hot pixel blacklist: {n_hp} pixels (excluded from all tuning phases)")

            if n_catalog_visible < 5:
                qmessagebox(message=f"Only {n_catalog_visible} catalog stars visible in FOV.\n"
                            "Need at least 5 for tuning. Try increasing catalog magnitude limit.",
                    title="Tuning Error", message_type="warning")
                return

            # Phase 1: Determine segment_radius from FWHM of bright stars
            #
            # The segment_radius must be large enough to contain the stellar PSF for
            # the Gaussian fit. The critical filter in fitPSF is:
            #   4 * sigma_x * sigma_y / segment_radius^2 < max_feature_ratio
            # For a round star (sigma_x ≈ sigma_y):
            #   segment_radius > 2 * sigma / sqrt(max_feature_ratio)
            # Since FWHM = 2.355 * sigma:
            #   segment_radius > 0.95 * FWHM  (for max_feature_ratio = 0.8)
            #
            # We detect bright stars with a generous segment_radius, measure their
            # FWHMs, then set segment_radius to accommodate the widest stars.
            print(f"\n  Phase 1: Determining segment_radius from bright star FWHMs")
            self.status_bar.showMessage("Tuning... measuring star FWHMs")
            QtWidgets.QApplication.processEvents()

            best_segment, best_true_pos_seg, best_fp_ratio_seg = self._findSegmentRadiusFromFWHM(
                ff_name, visible_cat_x, visible_cat_y)

            # Early bail-out check after Phase 1
            # With high intensity threshold (bright stars only), we expect good precision.
            # If false positive ratio > 80%, the calibration is likely wrong.
            if best_fp_ratio_seg > 0.50:
                precision_seg = (1.0 - best_fp_ratio_seg) * 100

                print(f"\n  *** TUNING ABORTED ***")
                print(f"  Only {best_true_pos_seg} true positive(s) with "
                      f"{best_fp_ratio_seg:.0%} false positive ratio.")
                print(f"  Precision: {precision_seg:.1f}% (expected >50% with bright stars)")
                print(f"  This suggests the platepar calibration is incorrect or the image has issues.")
                self.status_bar.showMessage("Tuning aborted: calibration appears invalid")
                qmessagebox(
                    message="Tuning aborted: could not find enough matching stars.\n\n"
                            f"Only {best_true_pos_seg} star(s) matched catalog positions "
                            f"({precision_seg:.1f}% precision).\n\n"
                            "With bright stars only (high threshold), precision should be >50%.\n\n"
                            "This usually means:\n"
                            "• The platepar calibration is incorrect\n"
                            "• The image pointing doesn't match the platepar\n"
                            "• The image has severe issues (clouds, daylight, etc.)\n\n"
                            "Please verify your calibration before trying again.",
                    title="Tuning Aborted", message_type="warning")
                return

            # Phase 2: sweep the adaptive gate factor - the knob extraction actually reads.
            # The old intensity sweep was retired because extraction ignores the configured
            # threshold; the gate factor is its live equivalent, and it is genuinely
            # per-camera. The 3.0 default assumes the contrast-field median tracks the noise
            # tail, which holds while the averaged frame is temporal-noise dominated. On a
            # dark, low-gain sensor the average is fixed-pattern dominated instead: the
            # median collapses toward the quantization step while hot pixels keep a broad
            # tail, so 3.0 gates deep inside that tail and the frame floods with static
            # false positives. Such cameras need 10-15.
            print(f"\n  Phase 2: Adaptive gate factor sweep (segment_radius={best_segment})")
            self.status_bar.showMessage("Tuning... gate factor sweep")
            QtWidgets.QApplication.processEvents()

            sweep_results = self._sweepGateFactor(
                ff_name, best_segment, visible_cat_x, visible_cat_y)
            best_factor = self._selectGateFactor(sweep_results)

            if best_factor is None:
                best_sweep_precision = max([p for _, n, p in sweep_results if n > 0], default=0.0)
                print(f"\n  *** TUNING ABORTED ***")
                print(f"  No gate factor reached {self.GATE_SWEEP_MIN_PRECISION:.0%} precision "
                      f"(best: {best_sweep_precision:.0%}).")
                self.status_bar.showMessage("Tuning aborted: no usable gate factor")
                qmessagebox(
                    message="Tuning aborted: no gate factor produced clean detections.\n\n"
                            f"The best precision over the whole sweep was "
                            f"{best_sweep_precision:.0%}.\n\n"
                            "This usually means:\n"
                            "\u2022 The platepar calibration is incorrect\n"
                            "\u2022 The image has severe issues (clouds, daylight, etc.)\n\n"
                            "Please verify your calibration before trying again.",
                    title="Tuning Aborted", message_type="warning")
                return

            print(f"\n  Selected star_gate_factor: {best_factor:.1f}")

            # Get final stats at the selected gate factor, including true positive positions
            detection_info = {}
            n_true_pos, n_false_pos, n_detected, tp_x, tp_y = self._countTrueFalsePositives(
                ff_name, best_factor, best_segment, visible_cat_x, visible_cat_y,
                return_positions=True, extra_info=detection_info)

            if 'gate_adu' in detection_info:
                print(f"    measured gate on this frame: {detection_info['gate_adu']:.1f} ADU "
                      f"at factor {best_factor:.1f}")

            # Early bail-out check after Phase 2
            # If precision is very low, the calibration is likely wrong
            if n_detected > 0:
                precision = n_true_pos / n_detected
                # Bail out if precision < 50% or fewer than 8 true positives. Either means the
                # detections are noise-dominated / too sparse to fit reliably - which on a bad or
                # uncalibrated platepar otherwise drives Phase 3 to chase coincidental matches.
                if (precision < 0.50) or (n_true_pos < 8):
                    print(f"\n  *** TUNING ABORTED ***")
                    print(f"  Only {n_true_pos} true positive(s) out of {n_detected} detections ({precision:.1%} precision).")
                    print(f"  Need >=8 true positives at >=50% precision for a reliable tune.")
                    print(f"  This suggests the platepar calibration is incorrect or the image has issues.")
                    self.status_bar.showMessage("Tuning aborted: calibration appears invalid")
                    qmessagebox(
                        message="Tuning aborted: detection quality too low.\n\n"
                                f"Only {n_true_pos} star(s) out of {n_detected} detections "
                                f"matched catalog positions ({precision:.1%} precision).\n\n"
                                "A reliable tune needs at least 8 matched stars at >=50% precision.\n\n"
                                "This usually means:\n"
                                "• The platepar calibration is incorrect\n"
                                "• The image pointing doesn't match the platepar\n"
                                "• The image has severe issues (clouds, daylight, etc.)\n\n"
                                "Please verify your calibration before trying again.",
                        title="Tuning Aborted", message_type="warning")
                    return
            elif n_detected == 0:
                print(f"\n  *** TUNING ABORTED ***")
                print(f"  No stars detected with any threshold.")
                self.status_bar.showMessage("Tuning aborted: no stars detected")
                qmessagebox(
                    message="Tuning aborted: no stars could be detected.\n\n"
                            "This may indicate:\n"
                            "• Image is too noisy or has severe artifacts\n"
                            "• Detection parameters are incompatible with this image\n"
                            "• Image has no visible stars (clouds, daylight, etc.)",
                    title="Tuning Aborted", message_type="warning")
                return

            # Phase 3: Find catalog LM that matches the detected true positives
            print(f"\n  Phase 3: Finding catalog LM to match {n_true_pos} true positives")
            self.status_bar.showMessage(f"Tuning... finding optimal catalog LM")
            QtWidgets.QApplication.processEvents()

            best_lm = self._findOptimalCatalogLM(jd, tp_x, tp_y, n_true_pos)

            # Success gate: _findOptimalCatalogLM returns None when no reliable LM was found (the
            #   detections could only be matched via a spurious, over-deep catalog). Abort rather
            #   than apply a junk LM that explodes the catalog and masquerades as a good optimum.
            if best_lm is None:
                print(f"\n  *** TUNING ABORTED ***")
                print(f"  Could not find a reliable catalog LM - detections only matched via an "
                      f"over-deep (coincidental) catalog.")
                self.status_bar.showMessage("Tuning aborted: no reliable catalog LM")
                qmessagebox(
                    message="Tuning aborted: could not find a reliable catalog limiting magnitude.\n\n"
                            "The detected stars could only be matched by resorting to an over-deep\n"
                            "catalog (coincidental matches). This usually means the platepar pointing\n"
                            "is off.\n\n"
                            "Please verify your calibration before trying again.",
                    title="Tuning Aborted", message_type="warning")
                return

            print(f"\n  Selected catalog LM: {best_lm:.1f}")

            # Restore original config
            self.config.star_gate_factor = original_star_gate_factor
            self.config.segment_radius = original_segment_radius
            self.config.max_stars = original_max_stars

            # Update sliders to the optimal values. setValue drives each slider's normal
            # signal path, so the override values and labels follow. Never let the tuned gate
            # factor be silently clamped by the slider ceiling: raise the maximum first (and
            # never lower it), so a camera that genuinely needs a deep gate keeps the value the
            # sweep measured instead of quietly re-detecting at the ceiling.
            gate_slider = self.tab.star_detection.star_gate_factor_slider
            gate_value = int(round(best_factor*10))
            gate_slider.setMaximum(max(gate_slider.maximum(), gate_value))
            gate_slider.setValue(gate_value)

            self.tab.star_detection.segment_radius_slider.setValue(best_segment)

            # Update catalog LM and reload catalog
            self.cat_lim_mag = best_lm
            self.catalog_stars = self.loadCatalogStars(self.cat_lim_mag)

            # Update both LM spinboxes (Settings and Star Detection panels)
            self.tab.settings.updateLimMag()

            # Store tuned LM for restoration after fitting (balancing may change it)
            self.tuned_cat_lim_mag = best_lm
            self.catalog_lm_tuned = True

            # The tuned LM can now be saved, so offer it even if nothing else was tuned
            self._updateConfigSaveButtonState()

            # Count visible catalog stars at new LM (filter to FOV first to prevent back-projection)
            _, catalog_in_fov = self.filterCatalogStarsInsideFOV(self.catalog_stars)
            if catalog_in_fov is not None and len(catalog_in_fov) > 0:
                new_cat_x, new_cat_y, _ = getCatalogStarsImagePositions(
                    catalog_in_fov, jd, self.platepar)
                in_image = ((new_cat_x >= 0) & (new_cat_x < self.platepar.X_res) &
                           (new_cat_y >= 0) & (new_cat_y < self.platepar.Y_res))
                if self.mask is not None and self.mask.img is not None:
                    if (self.mask.img.shape[0] == self.platepar.Y_res and
                        self.mask.img.shape[1] == self.platepar.X_res):
                        x_int = np.clip(new_cat_x.astype(int), 0, self.mask.img.shape[1] - 1)
                        y_int = np.clip(new_cat_y.astype(int), 0, self.mask.img.shape[0] - 1)
                        not_masked = self.mask.img[y_int, x_int] != 0
                        in_image = in_image & not_masked
                n_catalog_final = np.sum(in_image)
            else:
                n_catalog_final = 0

            # Enable override mode
            self.tab.star_detection.use_override_checkbox.setChecked(True)

            # max_stars is deliberately NOT tuned: since the subsampler, exceeding the
            # cap keeps the best-distributed most prominent subset instead of dropping the
            # frame, so both max-stars values are pure compute budgets - there is no
            # detection-quality reason to adjust them from candidate counts. (The historical
            # tuning of max_stars from candidate counts and seasonal star variation dates
            # from when overflowing it lost the frame.)
            num_candidates = detection_info.get('num_candidates', n_detected*3)
            print("  Raw candidates: {} (max_stars untouched - compute budget, not a "
                  "tuning target)".format(num_candidates))

            # Trigger re-detection with the new parameters
            self.redetectStars()

            # Update catalog star display (includes catalog stars and paired stars)
            self.updateStars()

            # Show result summary
            precision = n_true_pos / n_detected if n_detected > 0 else 0
            result_msg = (
                f"Optimal parameters found:\n\n"
                f"  Adaptive Gate Factor: {best_factor:.1f}\n"
                f"  Segment Radius: {best_segment}\n"
                f"  Catalog LM: {best_lm:.1f}\n\n"
                f"Results:\n"
                f"  Detected stars: {n_detected}\n"
                f"  True positives (within 2px of catalog): {n_true_pos}\n"
                f"  False positives: {n_false_pos}\n"
                f"  Precision: {precision:.1%}\n"
                f"  Catalog stars in FOV: {n_catalog_final}"
            )

            self.status_bar.showMessage(
                f"Tuning complete: {n_true_pos} matched, gate={best_factor:.1f}, "
                f"radius={best_segment}, LM={best_lm:.1f}")

            print(f"\n  Final: {n_true_pos} true positives, {n_false_pos} false positives, "
                  f"precision={precision:.1%}, catalog LM={best_lm:.1f} ({n_catalog_final} stars)")

            qmessagebox(message=result_msg, title="Tuning Complete", message_type="info")

        finally:
            # Restore button state and config
            self.tab.star_detection.tune_button.setText("Tune")
            self.tab.star_detection.tune_button.setEnabled(True)
            self.config.max_stars = original_max_stars


    def _loadHotPixelCoords(self, dir_path=None):
        """ Load the hot pixel blacklist (x, y) coordinates for dir_path (the session dir by default).

        The usual resolution is night dir first, config dir second. A CapturedFiles night has no
        night copy until CALSTARS is written, and SkyFit loads the night's own .config copy, so
        the config dir is the night dir again and the station master is never reached. Fall back
        to ~/source/Stations/<stationID>/ then.
        """

        if dir_path is None:
            dir_path = self.dir_path

        if HotPixels.hotPixelFilePath(dir_path, self.config) is not None:
            return HotPixels.loadHotPixelCoords(dir_path, self.config)

        station_id = getattr(self.config, 'stationID', None)
        if station_id:
            station_dir = os.path.join(os.path.expanduser("~"), "source", "Stations", station_id)
            station_path = os.path.join(station_dir,
                getattr(self.config, 'hot_pixels_file', 'hotpixels.json'))

            if os.path.isfile(station_path):

                # Report the fallback once per session, not on every image change
                if getattr(self, '_hot_pixels_fallback_reported', None) != station_path:
                    print("Hot pixel blacklist: no copy in the data directory, using the station "
                          "master {:s}".format(station_path))
                    self._hot_pixels_fallback_reported = station_path

                return HotPixels.loadHotPixelCoords(station_dir, self.config)

        return HotPixels.loadHotPixelCoords(dir_path, self.config)

    def _hotPixelsForExtraction(self):
        """ Blacklist coordinates to hand the star extractor (None when hot_pixels_filter is off).

        Passing them to the extractor drops hot pixels before the candidate cap, as the capture
        pipeline does, so they cannot crowd real stars out of the max_stars budget.
        """

        if not getattr(self.config, 'hot_pixels_filter', True):
            return None

        return self._loadHotPixelCoords()

    def _hotPixelMask(self, x_arr, y_arr):
        """ Boolean mask flagging detections at blacklisted hot pixel positions (True = hot).

        On cameras with in-camera hot pixel filtering disabled, hot pixels can outnumber real
        stars; anything judging detections against the catalog must exclude them first.
        """

        x_arr = np.asarray(x_arr, dtype=float)

        if not getattr(self.config, 'hot_pixels_filter', True) or len(x_arr) == 0:
            return np.zeros(len(x_arr), dtype=bool)

        hp_xy = self._loadHotPixelCoords()

        if not len(hp_xy):
            return np.zeros(len(x_arr), dtype=bool)

        return HotPixels.matchHotPixels(x_arr, y_arr, hp_xy,
            getattr(self.config, 'hot_pixels_radius', 2.0))


    def _countTrueFalsePositives(self, ff_name, gate_factor, segment_radius,
                                  catalog_x, catalog_y, match_radius=3.0, return_positions=False,
                                  extra_info=None, scale_radius_with_fwhm=True):
        """
        Count true and false positive detections.

        Arguments:
            ff_name: [str] Name of the FF file.
            gate_factor: [float] Adaptive gate factor (config star_gate_factor) to detect with.
            segment_radius: [int] Segment radius for detection.
            catalog_x: [ndarray] X coordinates of visible catalog stars.
            catalog_y: [ndarray] Y coordinates of visible catalog stars.
            match_radius: [float] Maximum distance in pixels for a match.
            return_positions: [bool] If True, also return true positive coordinates.
            scale_radius_with_fwhm: [bool] Widen the match radius to 2.1x the fitted FWHM
                (forgiving, for wide-PSF cameras). The gate sweep turns this off: a radius
                that grows with the PSF also collects chance matches in a dense field, which
                is exactly the signal the sweep is trying to measure.

        Returns:
            (n_true_pos, n_false_pos, n_detected): Tuple of counts.
            If return_positions=True: (n_true_pos, n_false_pos, n_detected, tp_x, tp_y)
        """
        try:
            # Set detection parameters - must match what redetectStars uses
            self.config.star_gate_factor = gate_factor
            self.config.segment_radius = segment_radius
            self.config.max_feature_ratio = self.override_max_feature_ratio
            self.config.roundness_threshold = self.override_roundness_threshold

            # Run star detection at the requested gate factor, blacklisted hot pixels dropped
            # before the candidate cap like the capture pipeline
            star_list = extractStarsFF(
                self.dir_path, ff_name, config=self.config,
                flat_struct=self.flat_struct, dark=self.dark, mask=self.mask,
                extra_info=extra_info, hot_pixels=self._hotPixelsForExtraction()
            )

            if not star_list or len(star_list[1]) == 0:
                if return_positions:
                    return 0, 0, 0, np.array([]), np.array([])
                return 0, 0, 0

            ff_name_ret, x_arr, y_arr, amplitude, intensity, fwhm_arr, background, snr, saturated = star_list
            x_arr = np.asarray(x_arr, dtype=float)
            y_arr = np.asarray(y_arr, dtype=float)
            fwhm_arr = np.asarray(fwhm_arr, dtype=float)

            # Exclude blacklisted hot pixels - they are detections but not stars, and would
            # poison the precision estimate the sweep is built on. The extractor already dropped
            # the candidates; this catches fitted centroids that landed within the radius
            hot = self._hotPixelMask(x_arr, y_arr)
            x_arr, y_arr, fwhm_arr = x_arr[~hot], y_arr[~hot], fwhm_arr[~hot]

            n_detected = len(x_arr)

            if n_detected == 0 or len(catalog_x) == 0:
                if return_positions:
                    return 0, 0, 0, np.array([]), np.array([])
                return 0, 0, 0

            # Count matches using KD-tree for fast nearest-neighbor lookup
            # Dynamic match radius based on FWHM - wide stars have less precise centroids
            # (multiplier rescaled 1.5 -> 2.1 to preserve the effective radius after the
            # sqrt(2) FWHM convention fix in ExtractStars)
            cat_tree = cKDTree(np.column_stack([catalog_x, catalog_y]))
            det_coords = np.column_stack([x_arr, y_arr])
            nn_dist, _ = cat_tree.query(det_coords, k=1)

            if scale_radius_with_fwhm:
                # Multiplier rescaled 1.5 -> 2.1 to preserve the effective radius after the
                # sqrt(2) FWHM convention fix in ExtractStars
                effective_radii = np.maximum(match_radius, 2.1*fwhm_arr)
            else:
                effective_radii = match_radius
            matched = nn_dist <= effective_radii

            n_true_pos = int(np.sum(matched))
            n_false_pos = n_detected - n_true_pos

            if return_positions:
                return n_true_pos, n_false_pos, n_detected, x_arr[matched], y_arr[matched]
            return n_true_pos, n_false_pos, n_detected

        except Exception as e:
            print(f"    Detection error: {e}")
            if return_positions:
                return 0, 0, 0, np.array([]), np.array([])
            return 0, 0, 0


    def _extractStarsCurrentImage(self, ff_name, extra_info=None):
        """ Extract stars from the currently displayed image. Uses extractStarsFF for FF files,
            and extractStars (raw image) for everything else (video, images, etc.).

        Arguments:
            ff_name: [str] Name of the current file.

        Keyword arguments:
            extra_info: [dict] Optional dict to receive extra extraction info.

        Return:
            star_data: [list] List of star tuples in CALSTARS format:
                [(y, x, intensity, amplitude, fwhm, background, snr, saturated_count), ...]
                Empty list if no stars detected.
        """

        from RMS.ExtractStars import extractStars

        if self.img_handle.input_type == 'ff':
            # For FF files, use the dedicated FF extraction (reads from disk)
            star_list = extractStarsFF(
                self.dir_path,
                ff_name,
                config=self.config,
                flat_struct=self.flat_struct if hasattr(self, 'flat_struct') else None,
                dark=self.dark if hasattr(self, 'dark') else None,
                mask=self.mask if hasattr(self, 'mask') else None,
                extra_info=extra_info,
                hot_pixels=self._hotPixelsForExtraction()
            )

            if not star_list or len(star_list) < 2:
                return []

            # extractStarsFF returns: (ff_name, x_arr, y_arr, amplitude, intensity, fwhm, bg, snr, sat)
            ff_name_ret, x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count = star_list

            # Construct CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
            star_data = list(zip(y_arr, x_arr, intensity, amplitude, fwhm, background, snr, saturated_count))

            # Drop blacklisted hot pixels - the FWHM probe must not measure them as stars
            hot = self._hotPixelMask([r[1] for r in star_data], [r[0] for r in star_data])
            star_data = [row for row, h in zip(star_data, hot) if not h]

            return star_data

        else:
            # For video/images/etc., extract stars directly from the currently displayed avepixel
            ff = self.img_handle.ff
            if ff is None:
                print("  No image data loaded")
                return []

            # Get the average pixel image (this is the currently displayed stack), preferring the
            # full-precision average if the FF file carries one
            quant_step = 2.0**(getattr(self.config, 'bit_depth', 8) - 8)
            if getattr(ff, 'avepixel16', None) is not None:
                img = ff.avepixel16.astype(np.float32)/256.0
                quant_step /= 256.0
            else:
                img = ff.avepixel.copy().astype(np.float32)

            # Apply dark frame
            if hasattr(self, 'dark') and self.dark is not None:
                from RMS.Routines.Image import applyDark
                img = applyDark(img, self.dark)

            # Apply flat field
            if hasattr(self, 'flat_struct') and self.flat_struct is not None:
                from RMS.Routines.Image import applyFlat
                img = applyFlat(img, self.flat_struct)

            # Get the median
            img_median = np.median(img)

            # Check if image is too bright (scale the cutoff to the image bit depth, matching
            # extractStarsFF/extractStarsImgHandle so high-bit-depth data is not wrongly skipped)
            bit_depth = getattr(self.config, 'bit_depth', 8)
            max_global_intensity = getattr(self.config, 'max_global_intensity', 230)*(2**(bit_depth - 8))
            if img_median > max_global_intensity:
                print(f"  Image too bright (median={img_median:.1f} > {max_global_intensity})")
                return []

            # Get mask
            mask = self.mask if hasattr(self, 'mask') else None

            # Run star extraction directly on the image
            status = extractStars(
                img, img_median=img_median,
                mask=mask, gamma=self.config.gamma,
                max_star_candidates=self.config.max_stars,
                border=getattr(self.config, 'border', 10),
                neighborhood_size=self.config.neighborhood_size,
                intensity_threshold=self.config.intensity_threshold,
                segment_radius=self.config.segment_radius,
                roundness_threshold=self.config.roundness_threshold,
                max_feature_ratio=self.config.max_feature_ratio,
                bit_depth=getattr(self.config, 'bit_depth', 8),
                extra_info=extra_info,
                gate_factor=getattr(self.config, 'star_gate_factor', None),
                quant_step=quant_step,
                hot_pixels=self._hotPixelsForExtraction(),
                hot_pixels_radius=getattr(self.config, 'hot_pixels_radius', 2.0)
            )

            if status is False:
                return []

            x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count = status

            # Construct CALSTARS format
            star_data = list(zip(y_arr, x_arr, intensity, amplitude, fwhm, background, snr, saturated_count))

            # Drop blacklisted hot pixels - the FWHM probe must not measure them as stars
            hot = self._hotPixelMask([r[1] for r in star_data], [r[0] for r in star_data])
            star_data = [row for row, h in zip(star_data, hot) if not h]

            return star_data


    def _findSegmentRadiusFromFWHM(self, ff_name, visible_cat_x, visible_cat_y):
        """
        Determine the optimal segment_radius by measuring the FWHM of bright stars.

        Detects bright stars with a generous segment_radius, measures their FWHMs,
        then sets segment_radius to accommodate the widest PSFs. The relationship is:
            segment_radius > 2 * sigma / sqrt(max_feature_ratio)
        where sigma = FWHM / 2.355.

        Uses a 2.1x margin on the minimum segment derived from the 90th percentile FWHM to
        provide room for the Gaussian fit while keeping the segment compact (rescaled from
        1.5x to preserve the selected segment_radius after the sqrt(2) FWHM convention fix
        in ExtractStars).

        Arguments:
            ff_name: [str] Name of the FF file.
            visible_cat_x: [ndarray] X coordinates of visible catalog stars.
            visible_cat_y: [ndarray] Y coordinates of visible catalog stars.

        Returns:
            (best_segment, n_true_pos, fp_ratio): Tuple of optimal segment radius,
                true positive count and false positive ratio from validation.
        """
        # Use a generous segment_radius (12) to detect bright stars; segment=12 is large
        # enough for almost any stellar PSF.
        probe_segment = 12

        # Probe for BRIGHT stars by raising the adaptive gate factor, not the intensity
        # threshold - extraction derives its candidate gate from the measured noise and
        # ignores the configured threshold entirely, so an escalating threshold probe
        # detects the same flooded candidate list every time. On a camera whose gate is
        # mistuned (fixed-pattern-dominated frames flood at the 3.0 default) that flood is
        # what drove the caller's false-positive abort before tuning could correct it.
        # Start high (bright stars only) and come down until enough stars come back.
        base_factor = float(getattr(self.config, 'star_gate_factor', 3.0))
        probe_factors = [f for f in (16.0, 12.0, 8.0, 6.0, 4.0, 3.0) if f >= base_factor]
        if not probe_factors:
            probe_factors = [base_factor]

        # Enough matched stars for a stable 90th-percentile FWHM
        min_probe_stars = 15

        try:
            # Save and set config
            orig_gate_factor = base_factor
            orig_segment = self.config.segment_radius
            self.config.segment_radius = probe_segment
            self.config.max_feature_ratio = self.override_max_feature_ratio
            self.config.roundness_threshold = self.override_roundness_threshold

            # Walk the gate down until the probe returns a workable sample. Keep the last
            # non-empty result so a camera that never reaches min_probe_stars still gets
            # FWHM statistics from whatever it did detect.
            star_data = []
            probe_factor = probe_factors[0]
            for factor in probe_factors:
                self.config.star_gate_factor = factor
                probe_data = self._extractStarsCurrentImage(ff_name)
                if probe_data:
                    star_data = probe_data
                    probe_factor = factor
                    if len(probe_data) >= min_probe_stars:
                        break

            self.config.star_gate_factor = orig_gate_factor
            self.config.segment_radius = orig_segment

            if not star_data or len(star_data) == 0:
                print(f"    No bright stars detected (probed gate factors "
                      f"{probe_factors[0]:.0f}..{probe_factors[-1]:.0f}, segment={probe_segment})")
                print(f"    Using default segment_radius=4")
                return 4, 0, 1.0

            # CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
            star_data_arr = np.array(star_data)
            x_arr = star_data_arr[:, 1].astype(float)
            y_arr = star_data_arr[:, 0].astype(float)
            fwhm_arr = star_data_arr[:, 4].astype(float)
            n_detected = len(x_arr)

            # Identify true positives (match to catalog)
            match_radius = 3.0
            matched_fwhms = []
            n_true_pos = 0
            for det_x, det_y, det_fwhm in zip(x_arr, y_arr, fwhm_arr):
                # Multiplier rescaled 1.5 -> 2.1 to preserve the effective radius after the
                # sqrt(2) FWHM convention fix in ExtractStars
                effective_radius = max(match_radius, 2.1 * det_fwhm)
                distances = np.sqrt((visible_cat_x - det_x)**2 + (visible_cat_y - det_y)**2)
                if np.min(distances) <= effective_radius:
                    n_true_pos += 1
                    matched_fwhms.append(det_fwhm)

            n_false_pos = n_detected - n_true_pos
            fp_ratio = n_false_pos / n_detected if n_detected > 0 else 1.0

            print(f"    Probe detection (gate factor={probe_factor:.1f}, segment={probe_segment}): "
                  f"{n_detected} detected, {n_true_pos} matched catalog")

            if len(matched_fwhms) < 3:
                # Too few matched stars for reliable FWHM statistics
                # Use all detected stars' FWHMs as fallback
                all_fwhms = np.array(fwhm_arr)
                if len(all_fwhms) > 0:
                    fwhm_90 = np.percentile(all_fwhms, 90)
                    print(f"    Few catalog matches ({len(matched_fwhms)}), "
                          f"using all {len(all_fwhms)} detections for FWHM")
                else:
                    print(f"    No FWHM data available, using default segment_radius=4")
                    return 4, n_true_pos, fp_ratio
            else:
                all_fwhms = np.array(matched_fwhms)
                fwhm_90 = np.percentile(all_fwhms, 90)

            fwhm_median = np.median(all_fwhms)
            fwhm_max = np.max(all_fwhms)

            # Compute segment_radius from FWHM
            # Need: segment_radius > 2 * sigma / sqrt(max_feature_ratio)
            # sigma = FWHM / 2.355
            # With 2.1x margin for robust fitting (rescaled from 1.5x to preserve the selected
            # segment_radius after the sqrt(2) FWHM convention fix in ExtractStars):
            max_feature_ratio = getattr(self.config, 'max_feature_ratio', 0.8)
            sigma_90 = fwhm_90 / 2.355
            min_segment = 2 * sigma_90 / np.sqrt(max_feature_ratio)
            best_segment = int(np.ceil(min_segment * 2.1))

            # Clamp to valid range [4, 20]
            best_segment = max(4, min(20, best_segment))

            print(f"    FWHM stats ({len(all_fwhms)} stars): "
                  f"median={fwhm_median:.1f}, 90th={fwhm_90:.1f}, max={fwhm_max:.1f} px")
            print(f"    min segment for 90th FWHM: {min_segment:.1f} px "
                  f"(with 2.1x margin: {min_segment * 2.1:.1f})")
            print(f"\n  Selected segment_radius: {best_segment} "
                  f"(from 2.1x FWHM-derived minimum)")

            return best_segment, n_true_pos, fp_ratio

        except Exception as e:
            print(f"    FWHM measurement error: {type(e).__name__}: {e}")
            traceback.print_exc()
            return 4, 0, 1.0


    def _sweepGateFactor(self, ff_name, segment_radius, catalog_x, catalog_y):
        """
        Detect stars at each gate factor in GATE_SWEEP_FACTORS and score the result against
        the catalog.

        Precision is chance-corrected: in a dense field a fraction of the junk lands within
        the match radius of a catalog star by luck, and that fraction grows with the junk
        count - uncorrected, a flooded frame scores better than it deserves.

        Arguments:
            ff_name: [str] Name of the FF file.
            segment_radius: [int] Segment radius to detect with.
            catalog_x: [ndarray] X coordinates of visible catalog stars.
            catalog_y: [ndarray] Y coordinates of visible catalog stars.

        Returns:
            results: [list] (gate_factor, n_detected, precision) per swept factor, in sweep
                order (high factor first).
        """

        match_radius = self.GATE_SWEEP_MATCH_RADIUS
        image_area = float(self.platepar.X_res*self.platepar.Y_res)
        chance_per_detection = (len(catalog_x)*np.pi*match_radius**2/image_area
                                if image_area > 0 else 0.0)

        results = []
        best_precision = 0.0

        for factor in self.GATE_SWEEP_FACTORS:

            self.status_bar.showMessage("Tuning... gate factor {:.1f}".format(factor))
            QtWidgets.QApplication.processEvents()

            n_true_pos, n_false_pos, n_detected = self._countTrueFalsePositives(
                ff_name, factor, segment_radius, catalog_x, catalog_y,
                match_radius=match_radius, scale_radius_with_fwhm=False)

            if n_detected == 0:
                print(f"    gate factor={factor:4.1f}: no detections")
                results.append((factor, 0, 0.0))
                continue

            precision = max(0.0, n_true_pos - chance_per_detection*n_detected)/n_detected
            results.append((factor, n_detected, precision))

            print(f"    gate factor={factor:4.1f}: detected={n_detected:4d}, "
                  f"matched={n_true_pos:4d}, precision={precision:.0%}")

            # The curve falls monotonically once the gate opens into the noise, and the low
            # end of the sweep is the slowest part (every candidate gets a PSF fit). Once
            # precision has collapsed well past the best factor, nothing below it can win.
            if precision > best_precision:
                best_precision = precision

            elif precision < best_precision - self.GATE_SWEEP_ABANDON_DROP:
                print("    -> Stopping: precision has fallen well below the best gate factor")
                break

        return results


    @classmethod
    def _selectGateFactor(cls, results):
        """
        Pick the deepest gate factor that stays within GATE_SWEEP_PRECISION_SLACK of the best
        precision the sweep measured.

        Deepest-within-slack rather than best-precision outright: precision always improves as
        the gate closes (eventually only the brightest stars survive), so maximizing it alone
        would recommend the highest swept factor on every camera and throw away most of the
        usable stars. The slack keeps a camera whose curve is flat - not gate-limited at all -
        at its deepest setting, while a camera that floods is pulled back to its own knee.

        Arguments:
            results: [list] (gate_factor, n_detected, precision) tuples from _sweepGateFactor.

        Returns:
            gate_factor: [float] The selected factor, or None if no factor is usable.
        """

        valid = [(factor, n_det, prec) for factor, n_det, prec in results if n_det > 0]

        if not valid:
            return None

        best_precision = max(prec for _, _, prec in valid)

        if best_precision < cls.GATE_SWEEP_MIN_PRECISION:
            return None

        target = best_precision - cls.GATE_SWEEP_PRECISION_SLACK

        return min(factor for factor, _, prec in valid if prec >= target)


    def _findOptimalCatalogLM(self, jd, detected_x, detected_y, target_matches, match_radius=2.0):
        """
        Find the catalog limiting magnitude where catalog stars match the detected
        true positive positions. Uses coarse then fine search to find peak matches.

        Arguments:
            jd: [float] Julian date for the current image.
            detected_x: [ndarray] X coordinates of detected true positive stars.
            detected_y: [ndarray] Y coordinates of detected true positive stars.
            target_matches: [int] Target number of matches (true positives found).
            match_radius: [float] Match radius in pixels.

        Returns:
            optimal_lm: [float] The catalog limiting magnitude.
        """
        def count_matches_at_lm(test_lm):
            """Count how many detected stars match catalog at given LM."""
            test_catalog = self.loadCatalogStars(test_lm)
            if test_catalog is None or len(test_catalog) == 0:
                return 0, 0

            # Filter the catalog to stars actually in front of the camera, which prevents the
            #   back-projection fold. filterCatalogStarsInsideFOV takes an explicit lim_mag, so
            #   the test catalog's own LM is applied rather than self.cat_lim_mag, and it centres
            #   the cone via computeCentreRADec() at the CURRENT image time. Centring on
            #   platepar.RA_d/dec_d instead is only valid at platepar.JD: after a whole-night
            #   refit that epoch can sit hours away from the displayed frame, and the cone then
            #   points at the wrong sky, so the true FOV stars are excluded and only
            #   back-projection folds survive.
            _, test_catalog = self.filterCatalogStarsInsideFOV(test_catalog, lim_mag=test_lm)

            if (test_catalog is None) or (len(test_catalog) == 0):
                return 0, 0

            cat_x, cat_y, _ = getCatalogStarsImagePositions(test_catalog, jd, self.platepar)

            in_image = ((cat_x >= 0) & (cat_x < self.platepar.X_res) &
                       (cat_y >= 0) & (cat_y < self.platepar.Y_res))

            if self.mask is not None and self.mask.img is not None:
                if (self.mask.img.shape[0] == self.platepar.Y_res and
                    self.mask.img.shape[1] == self.platepar.X_res):
                    x_int = np.clip(cat_x.astype(int), 0, self.mask.img.shape[1] - 1)
                    y_int = np.clip(cat_y.astype(int), 0, self.mask.img.shape[0] - 1)
                    not_masked = self.mask.img[y_int, x_int] != 0
                    in_image = in_image & not_masked

            visible_cat_x = cat_x[in_image]
            visible_cat_y = cat_y[in_image]

            # Use KD-tree for fast nearest-neighbor matching
            if len(visible_cat_x) == 0:
                return 0, 0

            cat_tree = cKDTree(np.column_stack([visible_cat_x, visible_cat_y]))
            det_coords = np.column_stack([detected_x, detected_y])
            nn_dist, _ = cat_tree.query(det_coords, k=1)
            n_matched = int(np.sum(nn_dist <= match_radius))

            return n_matched, len(visible_cat_x)

        # Coarse pass: 0.5 mag steps with early exit on diminishing returns
        print("    Coarse pass (0.5 mag steps):")
        coarse_lm_values = np.arange(3.0, 10.1, 0.5)

        # The search alone never pulls in the full GMN catalog, unless the detected stars show a deep
        #   station. Checked before loading, as the guards below run after.
        max_auto_lm = StarCatalog.automaticCatalogLimMag(self.config, 10.0,
                                                         detected_lim_mag=self.detectedStarsLimMag())
        coarse_lm_values = coarse_lm_values[coarse_lm_values <= max_auto_lm + 1e-6]

        # Guardrails so a bad/uncalibrated platepar can't drive the LM to the max chasing
        #   coincidental matches: never explore a catalog deeper than COST_CEILING cat/match per
        #   added match (spurious), nor larger than CATALOG_CAP stars (cause-agnostic bound).
        COST_CEILING = 100      # catalog stars per added match above which a match is coincidental
        CATALOG_CAP = 8000      # max catalog stars to consider during the LM search

        prev_matched, prev_catalog = 0, 0
        best_lm = coarse_lm_values[0]
        best_matches = 0
        prev_costs = []  # track costs for knee detection

        for i, test_lm in enumerate(coarse_lm_values):
            n_matched, n_catalog = count_matches_at_lm(test_lm)

            # Hard catalog-count cap: stop before pulling in an absurd catalog
            if n_catalog > CATALOG_CAP:
                print(f"    -> Catalog cap reached at LM={test_lm:.1f} "
                      f"({n_catalog} > {CATALOG_CAP} stars); stopping")
                break

            # Calculate diminishing returns metrics
            match_gain = n_matched - prev_matched
            catalog_gain = n_catalog - prev_catalog
            coverage = n_matched / target_matches if target_matches > 0 else 0

            if i == 0:
                print(f"      LM={test_lm:.1f}: {n_matched}/{target_matches} matched ({n_catalog} cat stars)")
            elif match_gain > 0:
                cost = catalog_gain / match_gain
                print(f"      LM={test_lm:.1f}: {n_matched}/{target_matches} ({coverage:.0%}), "
                      f"+{match_gain} matches, cost={cost:.0f} cat/match")

                # Absolute cost ceiling: a match that costs this many catalog stars is coincidental,
                #   not real. Applied even with <2 prior costs, which is exactly the sparse-match
                #   case (bad platepar) that the relative knee below cannot catch.
                if cost > COST_CEILING:
                    print(f"    -> Spurious match at LM={test_lm:.1f} "
                          f"(cost={cost:.0f} > {COST_CEILING} cat/match); stopping")
                    break

                # Detect cost knee: cost jumps dramatically relative to prior steps
                if len(prev_costs) >= 2:
                    median_cost = np.median(prev_costs)
                    if cost > max(50, 10 * median_cost):
                        print(f"    -> Cost knee at LM={test_lm:.1f} "
                              f"(cost={cost:.0f} vs prior median={median_cost:.0f})")
                        break

                prev_costs.append(cost)

                # Early exit if coverage is very high (>98%)
                if coverage >= 0.98:
                    print(f"    -> {coverage:.0%} coverage at LM={test_lm:.1f}, stopping")
                    best_lm = test_lm
                    best_matches = n_matched
                    break

                # Only update best when there's actual gain
                best_lm = test_lm
                best_matches = n_matched
            else:
                print(f"      LM={test_lm:.1f}: {n_matched}/{target_matches} ({coverage:.0%}), no gain")
                if coverage >= 0.98:
                    print(f"    -> {coverage:.0%} coverage with no gain, stopping at LM={best_lm:.1f}")
                    break

            prev_matched, prev_catalog = n_matched, n_catalog

        # Fine pass: 0.1 mag steps around the found LM
        print(f"    Fine pass (0.1 mag steps around {best_lm:.1f}):")
        fine_lm_values = np.arange(best_lm - 0.3, best_lm + 0.4, 0.1)
        fine_lm_values = fine_lm_values[(fine_lm_values >= 3.0) & (fine_lm_values <= max_auto_lm + 1e-6)]

        fine_results = []
        for test_lm in fine_lm_values:
            n_matched, n_catalog = count_matches_at_lm(test_lm)
            fine_results.append((test_lm, n_matched, n_catalog))
            print(f"      LM={test_lm:.1f}: {n_matched}/{target_matches} matched ({n_catalog} cat stars)")

        # Pick the LM with best matches in the fine range
        final_lm = best_lm
        final_matches = best_matches
        for test_lm, n_matched, n_catalog in fine_results:
            if n_matched > final_matches:
                final_lm = test_lm
                final_matches = n_matched

        # Success gate: a good calibration often detects many stars fainter than the cost-effective
        #   catalog LM, so a low coverage *fraction* is normal (the faint detections legitimately
        #   have no bright catalog counterpart). Only fail if too few real (low-cost) matches were
        #   found in absolute terms to align on. The spurious / bad-platepar cases are already
        #   stopped by the cost ceiling and the Phase 1/2 precision gates upstream.
        min_matches = 5
        if final_matches < min_matches:
            print(f"    -> Only {final_matches} reliable matches found (< {min_matches}); "
                  f"no reliable catalog LM")
            return None

        print(f"    -> Selected LM={final_lm:.1f} with {final_matches} matches")
        # Plain float: the LM candidates come from np.arange, and a leaked np.float64 here
        # propagates into cat_lim_mag, the config, and Qt calls that reject numpy scalars
        return float(final_lm)


    def _writeStarDetectionConfig(self, config_path, catalog_mag_limit=None):
        """Write star detection parameters to the specified config file.

        Preserves comments and formatting by doing surgical line updates.
        Uses ': ' separator like the RMS config format.

        Arguments:
            config_path: [str] Path to the config file to update.

        Keyword arguments:
            catalog_mag_limit: [float] Catalog limiting magnitude to write. None (default) leaves
                the one in the config alone.
        """
        import re
        from datetime import datetime

        # Backup existing config before overwriting
        if os.path.exists(config_path):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base, ext = os.path.splitext(config_path)
            backup_path = "{}.bak.{}{}".format(base, timestamp, ext)
            shutil.copy2(config_path, backup_path)
            print("Config backed up to:", backup_path)

        # Values to update: (section, key, value)
        updates = {
            "StarExtraction": {
                "star_gate_factor": f"{self.override_star_gate_factor:.1f}",
                "segment_radius": str(self.override_segment_radius),
                "max_stars": str(self.configMaxStars()),
                "max_global_intensity": str(self.override_max_global_intensity),
                "neighborhood_size": str(self.override_neighborhood_size),
                "max_feature_ratio": str(self.override_max_feature_ratio),
                "roundness_threshold": str(self.override_roundness_threshold),
            },
            "Capture": {
                # Four decimals: gamma comes from the camera, and the useful presets
                # (1/2.2 = 0.4545) are not representable at two
                "gamma": f"{self.override_gamma:.4f}",
            },
        }

        # The LM is only written when the tuner found one and the user asked to keep it. Writing it
        #   on every save would shift the LM that recalibration matches stars at, save after save.
        if catalog_mag_limit is not None:
            updates["Calibration"] = {"catalog_mag_limit": "{:.1f}".format(catalog_mag_limit)}

        # Any failure propagates to the File Manager's save path, which reports it (its
        # status refresh and error dialog) - swallowing it here would falsely report a
        # successful save

        # Read existing file
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                lines = f.readlines()
        else:
            lines = []

        # Track which updates were applied
        applied = {section: {k: False for k in keys} for section, keys in updates.items()}
        current_section = None

        # Update existing lines
        new_lines = []
        for line in lines:
            stripped = line.strip()

            # Track current section
            section_match = re.match(r'\s*\[([^\]]+)\]', stripped)
            if section_match:
                current_section = section_match.group(1)
                new_lines.append(line)
                continue

            # Check if this line is a key we want to update
            updated = False
            if current_section and ': ' in stripped and not stripped.startswith((';', '#')):
                key = stripped.split(': ')[0].strip()
                if current_section in updates and key in updates[current_section]:
                    value = updates[current_section][key]
                    new_lines.append(f"{key}: {value}\n")
                    applied[current_section][key] = True
                    updated = True

            if not updated:
                new_lines.append(line)

        # Add any missing sections/keys at the end
        for section, keys in updates.items():
            missing_keys = [k for k, was_applied in applied[section].items() if not was_applied]
            if not missing_keys:
                continue

            # Check if section exists
            section_exists = any(f'[{section}]' in line for line in new_lines)
            if not section_exists:
                new_lines.append(f"\n[{section}]\n")
                for key in missing_keys:
                    new_lines.append(f"{key}: {updates[section][key]}\n")
            else:
                # Find section end and insert keys
                insert_idx = None
                in_section = False
                for i, line in enumerate(new_lines):
                    if f'[{section}]' in line:
                        in_section = True
                        insert_idx = i + 1
                    elif in_section:
                        if line.strip().startswith('['):
                            break
                        if line.strip() and not line.strip().startswith(';'):
                            insert_idx = i + 1

                if insert_idx is not None:
                    for key in reversed(missing_keys):
                        new_lines.insert(insert_idx, f"{key}: {updates[section][key]}\n")

        # Write back
        with open(config_path, 'w') as f:
            f.writelines(new_lines)

        print(f"Saved star detection settings to: {config_path}")
        print(f"  star_gate_factor: {self.override_star_gate_factor:.1f}")
        print(f"  segment_radius: {self.override_segment_radius}")
        print(f"  max_stars: {self.configMaxStars()}")
        if catalog_mag_limit is not None:
            print(f"  catalog_mag_limit: {catalog_mag_limit:.1f}")


    ###################################################################################################
    # MASK DRAWING METHODS
    ###################################################################################################

    def initMaskFromFile(self):
        """Auto-load mask.bmp if present, else clear any mask carried over from a previous station.

        Must be called after the new station's image handle is in place, since the mask is rendered
        against the current image dimensions.
        """

        # Reset ALL mask state - critical when switching stations/directories. Clearing only the
        #   paint layer (not the polygons or the rendered overlay) left the previous station's mask
        #   visible whenever the new station had no mask file.
        if self.mask_brush_mode:
            self._exitBrushMode()
        self.occluder_buffer_overlay.hide()
        self.occluder_buffer_outline.hide()
        self.tab.mask.setOccluderBufferShown(False)
        self.mask_polygons = []
        self.mask_current_polygon = []
        self.mask_paint_layer = None
        self.mask_brush_stroke_history = []
        self.tab.mask.setUndoEnabled(False)

        # Both masks are reset, the detection mask is the one edited by default
        self.mask_stashed = {}
        self.mask_edit_mode = 'detection'
        self.mask_source_path = None
        self.tab.mask.setMaskMode('detection')
        self.mask_overlay.setLookupTable(self._maskOverlayLUT('detection'))

        # The mask is taken from the data folder. Only archived nights carry a copy of it, so for a
        #   CapturedFiles folder (or any other without one) it is taken from the station folder.
        mask_path = os.path.join(self.dir_path, "mask.bmp")
        if not os.path.exists(mask_path):
            station_dir = self.findStationFolder()
            if station_dir is not None:
                station_mask_path = os.path.join(station_dir, self.config.mask_file)
                if os.path.isfile(station_mask_path):
                    print("No mask in the data folder, using the station mask:", station_mask_path)
                    mask_path = station_mask_path

        if os.path.exists(mask_path):
            self.loadMaskFromFile(mask_path)
        else:
            # No mask for this station - clear any leftover overlay/outlines from the previous one
            self.tab.mask.setUnsaved(False)
            self.updateMaskDisplay()

        # Load the light occluder mask of this station, if there is one. It belongs to the camera and
        #   is saved to the station folder (saveOccluderMask), so that is where it is looked for first.
        for occluder_dir in (self.findStationFolder(), self.dir_path, self.config.config_file_path):
            if not occluder_dir:
                continue
            occluder_path = os.path.join(occluder_dir, "occluder_mask.bmp")
            if os.path.isfile(occluder_path):
                self.setMaskEditMode('occluder')
                self.loadMaskFromFile(occluder_path)
                self.setMaskEditMode('detection')
                break

        self._updateOtherMaskOverlay()
        self._updateMaskStatus()

        # Sync the detection mask to the loaded-or-cleared state so it doesn't leak across stations
        if self.img.data is not None:
            self.mask = MaskStructure(self.generateMaskImage(mode='detection'))

    def _maskOverlayLUT(self, mode, alpha=80):
        """Lookup table (clear, masked) for a mask overlay in the colour of the given mask mode."""
        color = (255, 0, 0) if mode == 'detection' else (0, 150, 255)
        return np.array([[0, 0, 0, 0], list(color) + [alpha]], dtype=np.ubyte)

    def _otherMaskMode(self):
        return 'occluder' if self.mask_edit_mode == 'detection' else 'detection'

    def _maskUnsaved(self, mode):
        """True if the mask of the given mode has unsaved changes."""
        if mode == self.mask_edit_mode:
            return self.tab.mask.unsaved
        return self.mask_stashed.get(mode, {}).get('unsaved', False)

    def _maskState(self, mode):
        """Polygons and brush paint layer of the mask of the given mode."""
        if mode == self.mask_edit_mode:
            return self.mask_polygons, self.mask_paint_layer
        state = self.mask_stashed.get(mode, {})
        return state.get('polygons', []), state.get('paint_layer', None)

    def setMaskEditMode(self, mode):
        """Switch the mask tab between editing the detection mask and the light occluder mask.

        Each mask has its own polygons, brush strokes, source file and unsaved flag. The state of
        the mask that is not being edited is stashed and shown as a faint overlay.

        Arguments:
            mode: [str] 'detection' or 'occluder'.
        """

        if mode == self.mask_edit_mode:
            self.tab.mask.setMaskMode(mode)
            return

        # The tolerance buffer belongs to the occluder mask
        self.occluder_buffer_overlay.hide()
        self.occluder_buffer_outline.hide()
        self.tab.mask.setOccluderBufferShown(False)

        # Finish any drawing in progress
        if self.mask_draw_mode:
            self.tab.mask.setDrawMode(False)
            self.toggleMaskDrawMode()
        if self.mask_brush_mode:
            self._exitBrushMode()

        self.mask_stashed[self.mask_edit_mode] = {
            'polygons': self.mask_polygons,
            'paint_layer': self.mask_paint_layer,
            'source_path': self.mask_source_path,
            'unsaved': self.tab.mask.unsaved}

        state = self.mask_stashed.pop(mode, {})
        self.mask_polygons = state.get('polygons', [])
        self.mask_paint_layer = state.get('paint_layer', None)
        self.mask_source_path = state.get('source_path', None)
        self.mask_current_polygon = []
        self.mask_brush_stroke_history = []
        self.mask_edit_mode = mode

        self.tab.mask.setMaskMode(mode)
        self.tab.mask.setUndoEnabled(False)
        self.tab.mask.setUnsaved(state.get('unsaved', False))

        self.mask_overlay.setLookupTable(self._maskOverlayLUT(mode))
        self.updateMaskDisplay()
        self._updateOtherMaskOverlay()
        self._updateMaskStatus()
        self.updateFileManagerButton()

    def _updateOtherMaskOverlay(self):
        """Draw the mask that is not being edited as a faint overlay in its own colour."""

        other = self._otherMaskMode()
        polygons, paint_layer = self._maskState(other)
        has_data = (len(polygons) > 0) or ((paint_layer is not None) and np.any(paint_layer != 0))

        if (not has_data) or (self.img.data is None) or (not self.tab.mask.show_overlay.isChecked()):
            self.mask_overlay_other.hide()
            return

        masked = (self._renderMask(polygons, paint_layer) == 0).astype(np.uint8)
        self.mask_overlay_other.setLookupTable(self._maskOverlayLUT(other, alpha=45))
        self.mask_overlay_other.setImage(masked.T)
        self.mask_overlay_other.show()

    def copyDetectionMaskToOccluder(self):
        """Replace the occluder mask with a copy of the detection mask."""

        if self.mask_edit_mode != 'occluder':
            return

        polygons, paint_layer = self._maskState('detection')
        self.mask_polygons = copy.deepcopy(polygons)
        self.mask_paint_layer = None if paint_layer is None else paint_layer.copy()
        self.mask_current_polygon = []
        self.mask_brush_stroke_history = []
        self.tab.mask.setUndoEnabled(False)
        self.tab.mask.setUnsaved(True)
        self.updateMaskDisplay()
        self._updateMaskStatus()

    def saveActiveMask(self):
        """Save the mask that is being edited: mask.bmp through the File Manager, the occluder mask
        through its own file dialog."""

        if self.mask_edit_mode == 'occluder':
            self.saveOccluderMask()
        else:
            self.showCalibrationFilesDialog(save_ftype="Mask")

    def saveOccluderMask(self):
        """Save the light occluder mask as a BMP file (0 = direction to block)."""

        if self.mask_edit_mode != 'occluder':
            return

        # Save to the station folder, under the name the mask is loaded back by when a night of this
        #   station is opened (initMaskFromFile). Without a station folder, save over the file the mask
        #   was loaded from, or next to the config. A detection mask that was loaded as a starting point
        #   is never offered: accepting the default would replace the mask the station runs with.
        station_dir = self.findStationFolder()
        default_path = self.mask_source_path

        if station_dir is not None:
            default_path = os.path.join(station_dir, "occluder_mask.bmp")

        elif (not default_path) \
            or (os.path.basename(default_path).lower() in ("mask.bmp", self.config.mask_file.lower())):

            default_path = os.path.join(self.config.config_file_path, "occluder_mask.bmp")

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Occluder Mask", default_path, "BMP Files (*.bmp);;All Files (*)")

        if not file_path:
            return

        if not os.path.splitext(file_path)[1]:
            file_path += ".bmp"

        cv2.imwrite(file_path, self.generateMaskImage())
        print("Occluder mask saved to: {:s}".format(file_path))

        self.mask_source_path = file_path
        self.tab.mask.setUnsaved(False)
        self._updateMaskStatus()

    def toggleMaskDrawMode(self):
        """Toggle mask polygon drawing mode."""
        self.mask_draw_mode = self.tab.mask.draw_button.isChecked()
        if self.mask_draw_mode:
            self.mask_current_polygon = []
            if self.mask_brush_mode:
                self._exitBrushMode()
            self.spectral_type_text_list.setInteractionEnabled(False)
        else:
            if len(self.mask_current_polygon) >= 3:
                self.mask_polygons.append(self.mask_current_polygon.copy())
                self.tab.mask.setUnsaved(True)
            self.mask_current_polygon = []
            self.tab.mask.setDrawMode(False)
            self.spectral_type_text_list.setInteractionEnabled(True)
        self.updateMaskDisplay()
        self._updateMaskStatus()

    def toggleMaskBrushMode(self):
        """Toggle mask brush painting mode."""
        self.mask_brush_mode = self.tab.mask.brush_button.isChecked()

        if self.mask_brush_mode:

            # Close any polygon currently being drawn before entering brush mode
            if self.mask_draw_mode:
                if len(self.mask_current_polygon) >= 3:
                    self.mask_polygons.append(self.mask_current_polygon.copy())
                    self.tab.mask.setUnsaved(True)
                self.mask_current_polygon = []
                self.mask_draw_mode = False
                self.tab.mask.setDrawMode(False)

            self.brush_cursor.setRadius(self.mask_brush_radius)
            self.brush_cursor.show()

            # Disable star-label hyperlinks so clicks go to brush painting
            self.spectral_type_text_list.setInteractionEnabled(False)

        else:
            self._exitBrushMode()
            self.spectral_type_text_list.setInteractionEnabled(True)

        self.updateMaskDisplay()
        self._updateMaskStatus()

    def _exitBrushMode(self):
        """Deactivate brush painting and reset all brush interaction state."""
        self.mask_brush_mode = False
        self.mask_brush_painting = False
        self.mask_brush_erasing = False
        self.mask_brush_last_pos = None
        self.brush_cursor.hide()
        self.tab.mask.setBrushMode(False)
        self.updatePanningEnabled()

    def updatePanningEnabled(self):
        """ Enable or disable panning the image frame with a mouse drag.

        Panning has to be disabled whenever a mouse drag is used for painting instead of navigating,
        i.e. when editing the mask or when coloring photometry pixels in the manual reduction mode.

        Disabling panning is done by setting the panning_enabled flag on the custom ViewBox, which
        makes it accept the mouse press itself. The press is then never handed to pyqtgraph's drag
        machinery, so neither the left-drag pan nor the right-drag zoom is generated.
        """

        block_panning = False

        # Block panning while the mask tab is open, as drags are used for polygon and brush editing
        if hasattr(self, 'tab') and hasattr(self.tab, 'mask'):
            if self.tab.currentIndex() == self.tab.tabIndexOf(self.tab.mask):
                block_panning = True

        # Block panning while the mask brush is active
        if getattr(self, 'mask_brush_mode', False):
            block_panning = True

        # Block panning while coloring photometry pixels in the manual reduction mode (SHIFT held
        #   down puts the cursor into mode 2)
        cursor = getattr(self, 'cursor', None)
        if (self.mode == 'manualreduction') and (cursor is not None) and (cursor.mode == 2):
            block_panning = True

        self.img_frame.panning_enabled = not block_panning

    def addMaskPoint(self, x, y):
        """Add a point to the current polygon being drawn."""
        # Get image dimensions - shape[0] is X, shape[1] is Y in this codebase
        max_x = self.img.data.shape[0] - 1
        max_y = self.img.data.shape[1] - 1

        # Snap to edges if within threshold or outside bounds
        snap_threshold = 15
        if x < snap_threshold:
            x = 0
        elif x > max_x - snap_threshold:
            x = max_x
        if y < snap_threshold:
            y = 0
        elif y > max_y - snap_threshold:
            y = max_y

        # Clamp to valid bounds
        x = np.clip(x, 0, max_x)
        y = np.clip(y, 0, max_y)

        self.mask_current_polygon.append((x, y))
        self.updateMaskDisplay()
        self.tab.mask.updateStatus(len(self.mask_polygons), len(self.mask_current_polygon),
                                           has_brush_strokes=self._hasBrushStrokes())

    def closeMaskPolygon(self):
        """Close the current polygon and add it to the list."""
        if len(self.mask_current_polygon) >= 3:
            self.mask_polygons.append(self.mask_current_polygon.copy())
            self.tab.mask.setUnsaved(True)
        self.mask_current_polygon = []
        self.mask_draw_mode = False
        self.tab.mask.setDrawMode(False)
        self.updateMaskDisplay()
        self._updateMaskStatus()

    def clearMaskPolygons(self):
        """Clear all mask polygons and the paint layer (full visual reset)."""
        self.mask_polygons = []
        self.mask_current_polygon = []
        self.mask_draw_mode = False
        self.mask_dragging_vertex = None
        self.mask_paint_layer = None
        self.mask_brush_stroke_history = []
        self.tab.mask.setDrawMode(False)
        self.tab.mask.setUndoEnabled(False)
        self.tab.mask.setUnsaved(True)
        self.updateMaskDisplay()
        self._updateMaskStatus()

    def setBrushSize(self, size):
        """Set brush radius from slider."""
        self.mask_brush_radius = size
        self.brush_cursor.setRadius(size)

    def brushStrokeBegin(self):
        """Save a compressed undo snapshot before a new brush stroke begins.

        Snapshots are stored as (shape, zlib-compressed bytes) tuples.
        None is stored when the paint layer doesn't exist yet, so undoing
        the very first stroke restores a clean slate.
        """
        if self.mask_paint_layer is not None:
            snapshot = (self.mask_paint_layer.shape,
                        zlib.compress(self.mask_paint_layer.tobytes()))
        else:
            snapshot = None

        self.mask_brush_stroke_history.append(snapshot)

        # Drop oldest entry when the history depth limit is reached
        if len(self.mask_brush_stroke_history) > self.mask_brush_max_undo:
            self.mask_brush_stroke_history.pop(0)

        self.tab.mask.setUndoEnabled(True)

    def brushPaintAt(self, x, y):
        """Paint or erase a circle at (x, y), interpolating from the last position.

        Paint layer pixel encoding:
            0 = untouched (transparent to the polygon layer)
            1 = painted (masked, shown red in overlay)
            2 = erased  (unmasked, overrides any polygon beneath)

        Note: img.data is stored (width, height) in this codebase (shape[0]=X, shape[1]=Y),
        so the paint layer is allocated as (height, width) to match OpenCV convention.
        """
        if self.img.data is None:
            return

        # shape[0] is X (width), shape[1] is Y (height) — see codebase convention
        img_width = self.img.data.shape[0]
        img_height = self.img.data.shape[1]

        if self.mask_paint_layer is None:
            self.mask_paint_layer = np.zeros((img_height, img_width), dtype=np.uint8)

        value = 2 if self.mask_brush_erasing else 1
        radius = int(self.mask_brush_radius)
        center = (int(round(x)), int(round(y)))

        if self.mask_brush_last_pos is not None:
            # Draw a thick line from the previous position to fill gaps between mouse events
            cv2.line(self.mask_paint_layer, self.mask_brush_last_pos, center,
                     value, thickness=radius * 2)
        else:
            # First point of a new stroke: draw a single filled circle
            cv2.circle(self.mask_paint_layer, center, radius, value, -1)

        self.mask_brush_last_pos = center
        self.updateMaskOverlayImage()

    def undoBrushStroke(self):
        """Undo the last brush stroke by restoring the previous snapshot."""
        if not self.mask_brush_stroke_history:
            return

        snapshot = self.mask_brush_stroke_history.pop()

        if snapshot is None:
            # The snapshot before the very first stroke: paint layer was empty
            self.mask_paint_layer = None
        else:
            shape, data = snapshot
            # frombuffer returns a read-only view, so .copy() is required
            self.mask_paint_layer = np.frombuffer(
                zlib.decompress(data), dtype=np.uint8).reshape(shape).copy()

        self.tab.mask.setUnsaved(True)
        self.tab.mask.setUndoEnabled(len(self.mask_brush_stroke_history) > 0)
        self.updateMaskOverlayImage()

    def clearBrushStrokes(self):
        """Clear all brush paint strokes."""
        self.mask_paint_layer = None
        self.mask_brush_stroke_history = []
        self.tab.mask.setUndoEnabled(False)
        self.tab.mask.setUnsaved(True)
        self.updateMaskDisplay()
        self._updateMaskStatus()

    def _hasBrushStrokes(self):
        """Check if there are any brush strokes on the paint layer."""
        return self.mask_paint_layer is not None and np.any(self.mask_paint_layer != 0)

    def _updateMaskStatus(self):
        """Update mask tab status label with polygon + brush info."""
        self.tab.mask.updateStatus(len(self.mask_polygons),
                                    has_brush_strokes=self._hasBrushStrokes())

    def invertMaskPolygons(self):
        """ Invert the current mask polygons using the mask image. """

        if self.img.data is None:
            return

        # Generate current binary mask
        current_mask_img = self.generateMaskImage()

        # Find contours of the currently unmasked regions
        # current_mask_img has 0 for masked, 255 for unmasked. 
        # findContours finds the contours of regions with value 255.
        contours, _ = cv2.findContours(current_mask_img, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        self.mask_polygons = []
        self.mask_current_polygon = []

        for contour in contours:
            
            # Approximate the contour to a polygon to reduce the number of vertices.
            # epsilon is the maximum distance from contour to approximated contour.
            epsilon = 0.002*cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Extract the points into a flat list of (x, y) coordinate tuples
            points = [(float(pt[0][0]), float(pt[0][1])) for pt in approx]
            
            # Only add to mask polygons if it has at least 3 points (a valid polygon)
            if len(points) >= 3:
                self.mask_polygons.append(points)

        print(f"Mask inverted: {len(self.mask_polygons)} new polygon(s) created.")

        self.mask_paint_layer = None
        self.mask_brush_stroke_history = []
        self.tab.mask.setUndoEnabled(False)
        self.tab.mask.setUnsaved(True)
        self.updateMaskDisplay()
        self._updateMaskStatus()

    def findNearestMaskVertex(self, x, y, threshold=15):
        """Find the nearest vertex to (x, y) within threshold.
        Returns ('current', idx) for current polygon or (poly_idx, vert_idx) for completed polygons.
        """
        min_dist = threshold
        result = None

        # Check current polygon vertices
        for i, (vx, vy) in enumerate(self.mask_current_polygon):
            dist = np.hypot(x - vx, y - vy)
            if dist < min_dist:
                min_dist = dist
                result = ('current', i)

        # Check completed polygon vertices
        for poly_idx, polygon in enumerate(self.mask_polygons):
            for vert_idx, (vx, vy) in enumerate(polygon):
                dist = np.hypot(x - vx, y - vy)
                if dist < min_dist:
                    min_dist = dist
                    result = (poly_idx, vert_idx)

        return result

    def findNearestMaskEdge(self, x, y, threshold=15):
        """Find the nearest edge to (x, y) within threshold.
        Returns (poly_idx, insert_idx) where insert_idx is the index to insert a new vertex,
        or ('current', insert_idx) for the current polygon being drawn.
        """
        min_dist = threshold
        result = None

        def pointToSegmentDist(px, py, x1, y1, x2, y2):
            """Calculate distance from point (px, py) to line segment (x1,y1)-(x2,y2)."""
            # Vector from segment start to point
            dx, dy = px - x1, py - y1
            # Segment vector
            sx, sy = x2 - x1, y2 - y1
            # Segment length squared
            seg_len_sq = sx*sx + sy*sy
            if seg_len_sq == 0:
                return np.hypot(dx, dy)  # Degenerate segment
            # Parameter t for projection onto segment (clamped to [0,1])
            t = max(0, min(1, (dx*sx + dy*sy) / seg_len_sq))
            # Closest point on segment
            closest_x = x1 + t * sx
            closest_y = y1 + t * sy
            return np.hypot(px - closest_x, py - closest_y)

        # Check current polygon edges (if has at least 2 points)
        if len(self.mask_current_polygon) >= 2:
            for i in range(len(self.mask_current_polygon) - 1):
                x1, y1 = self.mask_current_polygon[i]
                x2, y2 = self.mask_current_polygon[i + 1]
                dist = pointToSegmentDist(x, y, x1, y1, x2, y2)
                if dist < min_dist:
                    min_dist = dist
                    result = ('current', i + 1)  # Insert after vertex i

        # Check completed polygon edges
        for poly_idx, polygon in enumerate(self.mask_polygons):
            if len(polygon) >= 2:
                for i in range(len(polygon)):
                    x1, y1 = polygon[i]
                    x2, y2 = polygon[(i + 1) % len(polygon)]  # Wrap around for closed polygon
                    dist = pointToSegmentDist(x, y, x1, y1, x2, y2)
                    if dist < min_dist:
                        min_dist = dist
                        result = (poly_idx, i + 1)  # Insert after vertex i

        return result

    def insertMaskVertex(self, edge_ref, x, y):
        """Insert a new vertex at position (x, y) at the specified edge location."""
        if edge_ref[0] == 'current':
            insert_idx = edge_ref[1]
            self.mask_current_polygon.insert(insert_idx, (x, y))
            self.updateMaskDisplay()
            self.tab.mask.updateStatus(len(self.mask_polygons), len(self.mask_current_polygon),
                                           has_brush_strokes=self._hasBrushStrokes())
        else:
            poly_idx, insert_idx = edge_ref
            if poly_idx < len(self.mask_polygons):
                self.mask_polygons[poly_idx].insert(insert_idx, (x, y))
                self.tab.mask.setUnsaved(True)
                self.updateMaskDisplay()
                self._updateMaskStatus()

    def deleteMaskVertex(self, vertex_ref):
        """Delete a vertex from a polygon."""
        if vertex_ref[0] == 'current':
            idx = vertex_ref[1]
            if len(self.mask_current_polygon) > 0:
                del self.mask_current_polygon[idx]
                self.updateMaskDisplay()
                self.tab.mask.updateStatus(len(self.mask_polygons), len(self.mask_current_polygon),
                                           has_brush_strokes=self._hasBrushStrokes())
        else:
            poly_idx, vert_idx = vertex_ref
            if poly_idx < len(self.mask_polygons):
                polygon = self.mask_polygons[poly_idx]
                if len(polygon) > 3:
                    # Keep polygon if it still has at least 3 vertices
                    del polygon[vert_idx]
                    self.tab.mask.setUnsaved(True)
                    self.updateMaskDisplay()
                    self._updateMaskStatus()
                else:
                    # Delete entire polygon if less than 3 vertices would remain
                    del self.mask_polygons[poly_idx]
                    self.tab.mask.setUnsaved(True)
                    self.updateMaskDisplay()
                    self._updateMaskStatus()

    def findMaskPolygonAt(self, x, y):
        """Index of the completed polygon that contains the given point (the smallest one if they
        overlap), None if there is none."""

        best_idx, best_area = None, None
        for i, polygon in enumerate(self.mask_polygons):
            pts = np.array(polygon, dtype=np.float32)
            if cv2.pointPolygonTest(pts, (float(x), float(y)), False) >= 0:
                area = cv2.contourArea(pts)
                if (best_area is None) or (area < best_area):
                    best_idx, best_area = i, area

        return best_idx

    def deleteMaskPolygon(self, poly_idx):
        """Delete one completed polygon.

        A mask loaded from a file keeps the pixels its simplified polygons do not reproduce in the
        brush paint layer. Those belonging to the deleted polygon are removed with it, otherwise a thin
        speckled outline of the polygon would stay masked.
        """

        if (poly_idx is None) or (poly_idx >= len(self.mask_polygons)):
            return

        polygon = self.mask_polygons.pop(poly_idx)

        if self.mask_paint_layer is not None:
            pts = np.array(polygon, dtype=np.int32)

            # The polygons are simplified to within 0.2% of their perimeter when a mask is loaded
            margin = int(np.ceil(0.002*cv2.arcLength(pts, True))) + 2

            footprint = np.zeros(self.mask_paint_layer.shape, dtype=np.uint8)
            cv2.fillPoly(footprint, [pts], 1)
            footprint = cv2.dilate(footprint, np.ones((2*margin + 1, 2*margin + 1), dtype=np.uint8))

            # Keep the footprints of the remaining polygons untouched
            others = np.zeros_like(footprint)
            for other in self.mask_polygons:
                cv2.fillPoly(others, [np.array(other, dtype=np.int32)], 1)
            footprint[others == 1] = 0

            self.mask_paint_layer[footprint == 1] = 0
            self.mask_brush_stroke_history = []
            self.tab.mask.setUndoEnabled(False)

        self.tab.mask.setUnsaved(True)
        self.updateMaskDisplay()
        self._updateMaskStatus()

    def moveMaskVertex(self, vertex_ref, new_x, new_y):
        """Move a vertex to new position with edge snapping."""
        # Apply edge snapping
        max_x = self.img.data.shape[0] - 1
        max_y = self.img.data.shape[1] - 1
        snap_threshold = 15

        if new_x < snap_threshold:
            new_x = 0
        elif new_x > max_x - snap_threshold:
            new_x = max_x
        if new_y < snap_threshold:
            new_y = 0
        elif new_y > max_y - snap_threshold:
            new_y = max_y

        new_x = np.clip(new_x, 0, max_x)
        new_y = np.clip(new_y, 0, max_y)

        if vertex_ref[0] == 'current':
            idx = vertex_ref[1]
            if idx < len(self.mask_current_polygon):
                self.mask_current_polygon[idx] = (new_x, new_y)
        else:
            poly_idx, vert_idx = vertex_ref
            if poly_idx < len(self.mask_polygons) and vert_idx < len(self.mask_polygons[poly_idx]):
                self.mask_polygons[poly_idx][vert_idx] = (new_x, new_y)
                self.tab.mask.setUnsaved(True)

        self.updateMaskDisplay()
        self._updateMaskStatus()

    def updateMaskDisplay(self):
        """Update all mask graphics items."""

        # The tolerance buffer was computed for the mask as it was, it does not follow the edits
        if self.occluder_buffer_overlay.isVisible():
            self.occluder_buffer_overlay.hide()
            self.occluder_buffer_outline.hide()
            self.tab.mask.setOccluderBufferShown(False, "The mask changed - show the buffer again.")

        # Update current polygon line
        if len(self.mask_current_polygon) > 0:
            pts = np.array(self.mask_current_polygon)
            # Close the polygon visually
            if len(pts) >= 3:
                pts_closed = np.vstack([pts, pts[0]])
                self.mask_current_line.setData(x=pts_closed[:, 0] + 0.5, y=pts_closed[:, 1] + 0.5)
            else:
                self.mask_current_line.setData(x=pts[:, 0] + 0.5, y=pts[:, 1] + 0.5)
            self.mask_vertex_markers.setData(pos=pts + 0.5)
        else:
            self.mask_current_line.setData(x=[], y=[])
            self.mask_vertex_markers.setData(pos=[])

        # Remove old polygon items
        for item in self.mask_polygon_items:
            self.img_frame.removeItem(item)
        self.mask_polygon_items = []

        # Draw completed polygons and collect vertices (outlines only, overlay handles fill)
        all_completed_vertices = []
        for polygon in self.mask_polygons:
            pts = np.array(polygon)
            pts_closed = np.vstack([pts, pts[0]])
            line = pg.PlotCurveItem(
                x=pts_closed[:, 0] + 0.5,
                y=pts_closed[:, 1] + 0.5,
                pen=pg.mkPen(tuple(self._maskOverlayLUT(self.mask_edit_mode, alpha=200)[1]), width=2))
            line.setZValue(12)
            self.img_frame.addItem(line)
            self.mask_polygon_items.append(line)
            # Collect vertices for markers
            all_completed_vertices.extend(polygon)

        # Update completed polygon vertex markers
        if len(all_completed_vertices) > 0:
            verts = np.array(all_completed_vertices)
            self.mask_completed_vertex_markers.setData(pos=verts + 0.5)
        else:
            self.mask_completed_vertex_markers.setData(pos=[])

        # Update mask overlay
        self.updateMaskOverlayImage()

    def updateMaskOverlayImage(self):
        """Rebuild the semi-transparent red overlay that shows the current mask.

        The overlay array uses 1=masked (shown red) / 0=clear.
        The paint layer is composited on top of the polygon fill, so
        brush-erased holes (value=2) punch through solid polygon regions.
        The array is transposed before passing to pyqtgraph because
        img.data is stored (width, height) while numpy/OpenCV use (height, width).
        """
        if not self.tab.mask.show_overlay.isChecked():
            self.mask_overlay.hide()
            return

        has_polygons = len(self.mask_polygons) > 0
        has_paint = self._hasBrushStrokes()

        if not has_polygons and not has_paint:
            self.mask_overlay.hide()
            return

        if self.img.data is None:
            return

        # shape[0]=X (width), shape[1]=Y (height) — codebase convention
        img_width = self.img.data.shape[0]
        img_height = self.img.data.shape[1]

        mask_img = np.zeros((img_height, img_width), dtype=np.uint8)

        # Fill polygon interiors
        for polygon in self.mask_polygons:
            pts = np.array(polygon, dtype=np.int32)
            cv2.fillPoly(mask_img, [pts], 1)

        # Composite brush paint layer on top
        if self.mask_paint_layer is not None:
            paint_layer = self.mask_paint_layer

            # The paint layer may have been saved at a different resolution than the current image
            #   (e.g. a mask carried over from a sensor with a different frame height). Resample it
            #   (nearest-neighbour, to preserve the 0/1/2 labels) so loading doesn't crash.
            if paint_layer.shape != mask_img.shape:
                print("Mask paint layer {} != image {}; resampling to fit".format(
                    paint_layer.shape, mask_img.shape))
                paint_layer = cv2.resize(paint_layer, (img_width, img_height),
                                         interpolation=cv2.INTER_NEAREST)

            mask_img[paint_layer == 1] = 1   # painted → masked
            mask_img[paint_layer == 2] = 0   # erased  → clear

        # Transpose to (width, height) for pyqtgraph ImageItem
        self.mask_overlay.setImage(mask_img.T)
        self.mask_overlay.show()

    def toggleMaskOverlay(self, visible):
        """Toggle mask overlay visibility (includes outlines and vertices)."""
        self._updateOtherMaskOverlay()
        if visible:
            self.updateMaskOverlayImage()
            # Show polygon outlines
            for item in self.mask_polygon_items:
                item.show()
            # Show completed vertex markers
            self.mask_completed_vertex_markers.show()
        else:
            self.mask_overlay.hide()
            # Hide polygon outlines
            for item in self.mask_polygon_items:
                item.hide()
            # Hide completed vertex markers
            self.mask_completed_vertex_markers.hide()

    def loadFlatImage(self):
        """Load flat.bmp from data directory if it exists."""
        flat_path = os.path.join(self.dir_path, "flat.bmp")

        if os.path.isfile(flat_path):
            try:
                flat_img = loadImage(flat_path, flatten=0)

                # Convert to single channel if needed
                if len(flat_img.shape) > 2:
                    flat_img = flat_img[:, :, 0]

                self.flat_image_data = flat_img
                print(f"Loaded flat image: {flat_path}")
                return True
            except Exception as e:
                print(f"Failed to load flat image: {e}")
                self.flat_image_data = None
                return False
        else:
            self.flat_image_data = None
            return False

    def checkAndSetupFlatForMask(self):
        """Check for flat.bmp and setup mask tab accordingly."""
        flat_exists = self.loadFlatImage()

        # Block signal to prevent showing flat during initialization
        self.tab.mask.use_flat.blockSignals(True)
        self.tab.mask.setFlatAvailable(flat_exists, use_by_default=flat_exists)
        self.tab.mask.use_flat.blockSignals(False)

        if flat_exists:
            self.mask_use_flat_background = True

    def toggleMaskFlatBackground(self, use_flat):
        """Toggle between flat.bmp and current image as mask editing background."""
        self.mask_use_flat_background = use_flat

        # Only change the image if we're currently on the mask tab
        mask_tab_index = self.tab.tabIndexOf(self.tab.mask)
        if self.tab.currentIndex() != mask_tab_index:
            return

        if use_flat and self.flat_image_data is not None:
            # Switch to flat image
            self.img.setImage(self.flat_image_data.T)
            print("Mask background: using flat.bmp")
            # Hide all stars when showing flat
            self.cat_star_markers.hide()
            self.cat_star_markers2.hide()
            self.geo_markers.hide()
            self.calstar_markers.hide()
            self.calstar_markers2.hide()
            self.calstar_markers_outer.hide()
            self.calstar_markers_outer2.hide()
            for markers in self.hotpixel_marker_items:
                markers.hide()
        else:
            # Switch back to current image
            self.img.loadImage(self.mode, self.img_type_flag)
            print("Mask background: using current image")
            # Show stars when showing current image (if enabled)
            if self.catalog_stars_visible:
                self.cat_star_markers.show()
                self.cat_star_markers2.show()
                self.geo_markers.show()
            if self.draw_calstars:
                self.calstar_markers.show()
                self.calstar_markers2.show()
                self.calstar_markers_outer.show()
                self.calstar_markers_outer2.show()
                self.syncHotPixelMarkerVisibility()

    def onTabChanged(self, old_index, new_index):
        """Handle tab changes - restore image when leaving mask tab."""

        # Refresh the Help tab content when it is opened, so it reflects the current mode and any
        # features that were toggled since it was last shown.
        if new_index == self.tab.tabIndexOf(self.tab.help):
            self.tab.help.updateHelp()

        # Mask tab is at index 4 (Levels=0, Fit Parameters=1, Station=2, Star Detection=3, Mask=4)
        mask_tab_index = self.tab.tabIndexOf(self.tab.mask)

        if old_index == mask_tab_index and self.mask_use_flat_background:
            # Leaving mask tab while flat was shown - restore current image
            self.img.loadImage(self.mode, self.img_type_flag)
            print("Restored current image (left mask tab)")

        elif new_index == mask_tab_index and self.mask_use_flat_background and self.flat_image_data is not None:
            # Entering mask tab with flat enabled - show flat
            self.img.setImage(self.flat_image_data.T)
            print("Showing flat.bmp for mask editing")

        # Handle mask tab visibility
        if new_index == mask_tab_index:
            self.img_frame.panning_enabled = False

            # Always hide picks, selected stars, residual lines, and astrometry.net markers on mask tab
            self.pick_marker.hide()
            self.pick_marker2.hide()
            self.sel_cat_star_markers.hide()
            self.sel_cat_star_markers2.hide()
            self.residual_lines_img.hide()
            self.residual_lines_astro.hide()
            self.astrometry_quad_markers.hide()
            self.astrometry_quad_markers2.hide()
            self.astrometry_matched_markers.hide()
            self.astrometry_matched_markers2.hide()
            # Clear error text (TextItemList children are parented to frame, not list)
            self.residual_text.clear()

            # Hide all stars when flat is displayed
            if self.mask_use_flat_background and self.flat_image_data is not None:
                self.cat_star_markers.hide()
                self.cat_star_markers2.hide()
                self.geo_markers.hide()
                self.calstar_markers.hide()
                self.calstar_markers2.hide()
                self.calstar_markers_outer.hide()
                self.calstar_markers_outer2.hide()
                for markers in self.hotpixel_marker_items:
                    markers.hide()

        elif old_index == mask_tab_index:
            # Leaving mask tab - disable brush/draw modes and restore settings
            if self.mask_brush_mode:
                self._exitBrushMode()
            if self.mask_draw_mode:
                if len(self.mask_current_polygon) >= 3:
                    self.mask_polygons.append(self.mask_current_polygon.copy())
                    self.tab.mask.setUnsaved(True)
                self.mask_current_polygon = []
                self.mask_draw_mode = False
                self.tab.mask.setDrawMode(False)
            self.spectral_type_text_list.setInteractionEnabled(True)
            self.img_frame.panning_enabled = True

            if self.catalog_stars_visible:
                self.cat_star_markers.show()
                self.cat_star_markers2.show()
                self.geo_markers.show()
            if self.selected_stars_visible:
                self.sel_cat_star_markers.show()
                self.sel_cat_star_markers2.show()
                self.residual_lines_img.show()
                self.residual_lines_astro.show()
            if self.draw_calstars:
                self.calstar_markers.show()
                self.calstar_markers2.show()
                self.calstar_markers_outer.show()
                self.calstar_markers_outer2.show()
                self.syncHotPixelMarkerVisibility()
            if self.astrometry_stars_visible:
                self.astrometry_quad_markers.show()
                self.astrometry_quad_markers2.show()
                self.astrometry_matched_markers.show()
                self.astrometry_matched_markers2.show()
            # Restore error text by re-running photometry
            self.photometry()
            # Picks only visible in manual reduction mode
            if self.mode == 'manualreduction':
                self.pick_marker.show()
                self.pick_marker2.show()
        else:
            self.img_frame.panning_enabled = True

    def generateMaskImage(self, mode=None):
        """Generate the mask.bmp array from polygons and the brush paint layer.

        Output convention (matches RMS mask format):
            255 = unmasked (pixel is used)
              0 = masked   (pixel is ignored)

        The paint layer is composited on top of the polygon fill so that
        brush-erased pixels (value=2) can punch holes through solid polygons.

        Keyword arguments:
            mode: [str] 'detection' or 'occluder'. None (default) for the mask that is being edited.
        """

        if mode is None:
            mode = self.mask_edit_mode

        polygons, paint_layer = self._maskState(mode)

        return self._renderMask(polygons, paint_layer)

    def _renderMask(self, polygons, paint_layer):
        """Render polygons and a brush paint layer into a mask image (255 = unmasked, 0 = masked)."""

        # shape[0]=X (width), shape[1]=Y (height) — codebase convention
        img_width = self.img.data.shape[0]
        img_height = self.img.data.shape[1]

        # Start fully unmasked
        mask = np.full((img_height, img_width), 255, dtype=np.uint8)

        # Burn in polygons (masked regions = 0)
        for polygon in polygons:
            pts = np.array(polygon, dtype=np.int32)
            cv2.fillPoly(mask, [pts], 0)

        # Composite brush paint layer on top:
        #   paint pixels (1) → masked (0)
        #   erase pixels  (2) → unmasked (255), overrides polygon fill
        if paint_layer is not None:

            # Resample if the paint layer was saved at a different resolution than the current image
            #   (nearest-neighbour preserves the 0/1/2 labels), so a stale mask doesn't crash here.
            if paint_layer.shape != mask.shape:
                paint_layer = cv2.resize(paint_layer, (img_width, img_height),
                                         interpolation=cv2.INTER_NEAREST)

            mask[paint_layer == 1] = 0
            mask[paint_layer == 2] = 255

        return mask

    def saveMask(self):
        """Save mask to file and update self.mask for star detection."""

        # The occluder mask is not the detection mask and has its own save
        if self.mask_edit_mode == 'occluder':
            self.saveOccluderMask()
            return

        default_path = os.path.join(self.config.config_file_path, "mask.bmp")
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Mask", default_path, "BMP Files (*.bmp);;All Files (*)")

        if file_path:
            mask_img = self.generateMaskImage()
            cv2.imwrite(file_path, mask_img)
            print(f"Mask saved to: {file_path}")

            # Update self.mask so star detection uses the new mask
            self.mask = MaskStructure(mask_img)
            print("Mask updated for star detection")

            # Mark as saved
            self.tab.mask.setUnsaved(False)
            self._updateMaskStatus()
            self.updateFileManagerButton()

    def showOccluderBuffer(self, show):
        """Show on the image what the registration tolerance of the occluder plate does to it.

        The occluder mask is drawn as if the plate were placed perfectly. The plate is cut larger, so
        that it blocks the masked directions wherever it sits within the tolerance: the yellow outline
        is that plate, as it looks from the camera when it sits in place. Inside the outline, the sky is
        blocked (orange) up to a band along the edge where the plate covers only a part of the lens
        aperture. That band and the sky the plate can reach when it sits off its place are dimmed, or
        may be (purple).

        Arguments:
            show: [bool] Compute and show the buffer, or hide it.
        """

        self.occluder_buffer_overlay.hide()
        self.occluder_buffer_outline.hide()
        self.tab.mask.setOccluderBufferShown(False)

        if not show:
            return

        if (self.platepar is None) or (self.img.data is None):
            qmessagebox(title="Tolerance Buffer", message="A platepar is required to show the tolerance "
                "buffer.", message_type="warning")
            return

        mask_img = self.generateMaskImage(mode='occluder')

        if np.all(mask_img != 0):
            qmessagebox(title="Tolerance Buffer", message="The occluder mask is empty. Draw the regions "
                "to block first.", message_type="warning")
            return

        distance = self.tab.mask.occluder_distance.value()

        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)

        try:
            from Utils.OccluderDXF import occluderFromMask, planeToImage

            # The plate is larger than the mask all round by the radius of the lens aperture and this
            #   margin, whatever the tolerance: only then does it cover the whole aperture
            margin = 0.5
            aperture_mm = self.tab.mask.pupilDiameter()/2.0 + margin
            aperture_deg = np.degrees(np.arctan(aperture_mm/distance))

            layers = occluderFromMask(mask_img, self.platepar, distance=distance,
                pupil=self.tab.mask.pupilDiameter(), margin=margin, **self.tab.mask.occluderTolerances())

            # The plate to cut: without a tolerance, the one that blocks the mask where it is
            plate_geom = layers.get("OCCLUDER_TOL", layers["OCCLUDER_FULL"])
            shadow_geom = layers.get("SHADOW_TOL", layers["SHADOW_FULL"])

            # The plate blocks a direction when it covers the whole lens aperture seen from there. The
            #   margin is taken off as well: it is kept as a reserve, as it is when the plate is made
            #   larger than the mask, so that with no tolerance what is blocked is the mask.
            blocked_geom = plate_geom.buffer(-aperture_mm)

            plate, blocked, shadow = planeToImage([plate_geom, blocked_geom, shadow_geom], self.platepar,
                distance)

        except Exception as e:
            qmessagebox(title="Tolerance Buffer", message="The tolerance buffer could not be computed:"
                "\n{:s}".format(str(e)), message_type="error")
            return

        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

        # Everything is shown relative to the plate to cut: its outline, what it blocks when it sits in
        #   place (orange), and what it dims or may dim (purple) - the edge band and the sky it can
        #   reach when it sits off its place
        blocked = blocked & plate
        dimmed = (shadow | plate) & ~blocked

        overlay = np.zeros(mask_img.shape + (4,), dtype=np.uint8)
        overlay[dimmed] = (190, 90, 255, 70)
        overlay[blocked] = (255, 140, 0, 110)

        self.occluder_buffer_overlay.setImage(np.swapaxes(overlay, 0, 1), levels=(0, 255))
        self.occluder_buffer_overlay.show()

        def outlineOf(region):
            """ Outline of a region of the image, the rings one after the other with a gap between. """

            contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_CCOMP,
                cv2.CHAIN_APPROX_SIMPLE)

            outline = []
            for contour in contours:
                ring = contour[:, 0, :].astype(np.float64) + 0.5
                outline += [ring, ring[:1], np.full((1, 2), np.nan)]

            return np.vstack(outline) if outline else np.zeros((0, 2))

        outline = outlineOf(plate)
        self.occluder_buffer_outline.setData(x=outline[:, 0], y=outline[:, 1], connect='finite')
        self.occluder_buffer_outline.show()

        info = "Solid yellow outline: the plate to cut, {:.1f}% of the image (mask {:.1f}%). ".format(
            100.0*np.mean(plate), 100.0*np.mean(mask_img == 0))

        info += ("The plate is {:.1f} mm ({:.1f} deg) larger than the mask all round, to cover the whole "
            "lens aperture. With the plate to cut in place {:.1f}% is blocked (orange). Up to {:.1f}% more "
            "is dimmed or may be, at the plate edge and where the plate can reach within the tolerance "
            "(purple).").format(aperture_mm, aperture_deg, 100.0*np.mean(blocked), 100.0*np.mean(dimmed))

        self.tab.mask.setOccluderBufferShown(True, info)


    def exportOccluderDXF(self, distance, pupil):
        """Export the outline of a physical light occluder for the occluder mask as a DXF file.

        The masked directions are mapped through the platepar to a plane at the given distance in
        front of the lens. The station code, the pointing azimuth and altitude of the platepar and the
        distance go in the file name, as the plate is only valid for one pointing of the camera.

        Arguments:
            distance: [float] Distance of the occluder plane from the lens (mm).
            pupil: [float] Entrance pupil diameter of the lens (mm).
        """

        if self.platepar is None:
            qmessagebox(title="Export Occluder DXF", message="A platepar is required to export the "
                "occluder outline.", message_type="warning")
            return

        mask_img = self.generateMaskImage(mode='occluder')

        if not np.any(mask_img == 0):
            qmessagebox(title="Export Occluder DXF", message="The occluder mask is empty. Draw the "
                "regions to block first.", message_type="warning")
            return

        file_name = "occluder_{:s}_az{:03d}_alt{:02d}_{:.0f}mm.dxf".format(
            str(self.platepar.station_code), int(round(self.platepar.az_centre))%360,
            int(round(self.platepar.alt_centre)), distance)

        # Save to the station folder: the plate belongs to the camera, not to the night that was open
        #   when it was drawn. Without a station folder, save next to the occluder mask file if there is
        #   one, next to the config otherwise.
        if self.mask_edit_mode == 'occluder':
            occluder_mask_path = self.mask_source_path
        else:
            occluder_mask_path = self.mask_stashed.get('occluder', {}).get('source_path')

        default_dir = self.findStationFolder()

        if default_dir is None:
            if occluder_mask_path:
                default_dir = os.path.dirname(occluder_mask_path)
            else:
                default_dir = self.config.config_file_path

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Occluder DXF", os.path.join(default_dir, file_name),
            "DXF Files (*.dxf);;All Files (*)")

        if not file_path:
            return

        if not file_path.lower().endswith(".dxf"):
            file_path += ".dxf"

        try:
            from Utils.OccluderDXF import exportOccluderDXF
            summary = exportOccluderDXF(file_path, mask_img, self.platepar, distance=distance, pupil=pupil,
                **self.tab.mask.occluderTolerances())

        except Exception as e:
            qmessagebox(title="Export Occluder DXF", message="The occluder export failed:\n{:s}".format(
                str(e)), message_type="error")
            return

        print("Occluder DXF saved to: {:s}".format(file_path))
        qmessagebox(title="Export Occluder DXF", message="Saved: {:s}\n\nPointing: azimuth {:.1f} deg, "
            "altitude {:.1f} deg\nEntrance pupil: {:.2f} mm\n{:s}".format(file_path,
            self.platepar.az_centre%360, self.platepar.alt_centre, pupil, summary), message_type="info")

    def loadMaskDialog(self):
        """Open dialog to load a mask file."""
        # Use last mask directory if set, otherwise fall back to image directory
        default_path = self.last_mask_dir if self.last_mask_dir else self.dir_path
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Mask", default_path, "BMP Files (*.bmp);;All Files (*)")

        if file_path:
            # Remember the directory for next time
            self.last_mask_dir = os.path.dirname(file_path)
            self.loadMaskFromFile(file_path)

    def loadMaskFromFile(self, mask_path):
        """Load mask.bmp and convert masked regions to editable polygons.

        Pixels that cannot be represented as clean polygon contours (e.g. prior
        brush strokes, or boundary pixels lost to approxPolyDP simplification)
        are captured in the paint layer so the full mask survives a round-trip
        through save → load without any pixel loss.
        """
        if not os.path.exists(mask_path):
            print(f"Mask file not found: {mask_path}")
            return

        self.mask_source_path = mask_path

        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            print(f"Failed to load mask: {mask_path}")
            return

        self.mask_polygons = []
        self.mask_current_polygon = []

        # Find contours of masked (black, value=0) regions and convert to polygons.
        # approxPolyDP reduces vertex count while keeping contour fidelity within epsilon.
        inverted = cv2.bitwise_not(mask_img)
        contours, _ = cv2.findContours(inverted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            epsilon = 0.002 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            points = [(float(pt[0][0]), float(pt[0][1])) for pt in approx]
            if len(points) >= 3:
                self.mask_polygons.append(points)

        # Detect raster residuals: pixels that differ between the original mask
        # and what the simplified polygons would reproduce.  These arise from
        # prior brush strokes or from boundary pixels rounded away by approxPolyDP.
        # They are stored in the paint layer so they are preserved on next save.
        polygon_mask = np.full_like(mask_img, 255)
        for polygon in self.mask_polygons:
            pts = np.array(polygon, dtype=np.int32)
            cv2.fillPoly(polygon_mask, [pts], 0)

        img_height, img_width = mask_img.shape[:2]
        paint_layer = np.zeros((img_height, img_width), dtype=np.uint8)

        # Pixels masked in file but not covered by any polygon → paint (value=1)
        paint_layer[(mask_img == 0) & (polygon_mask == 255)] = 1

        # Pixels unmasked in file but inside a polygon → erase (value=2)
        paint_layer[(mask_img == 255) & (polygon_mask == 0)] = 2

        if np.any(paint_layer != 0):
            self.mask_paint_layer = paint_layer
            self.mask_brush_stroke_history = []
            print(f"Loaded {len(self.mask_polygons)} polygon(s) + raster residuals from mask")
        else:
            self.mask_paint_layer = None
            print(f"Loaded {len(self.mask_polygons)} polygon(s) from mask")

        self.tab.mask.setUndoEnabled(False)
        self.updateMaskDisplay()

        # Rebuild the MaskStructure used by star detection from the raw pixel data (the light occluder
        #   mask is not used for detection)
        if self.mask_edit_mode == 'detection':
            self.mask = MaskStructure(mask_img)
            print("Mask updated for star detection")

        self.tab.mask.setUnsaved(False)
        self._updateMaskStatus()

    ###################################################################################################


    def updatePicks(self):
        """ Draw pick markers for manualreduction """

        if not self.hasData():
            return

        pick_color = pg.mkPen((255, 0, 0)) # red
        gap_color = pg.mkPen((255, 215, 0)) # gold

        current = []
        current_pen = pick_color

        data1 = []
        data2 = []

        # Sort picks by frame
        sorted_picks = collections.OrderedDict(sorted(self.pick_list.items(), key=lambda t: t[0]))

        # Get the color for every picks to draw
        for frame, pick in sorted_picks.items():
            if pick['x_centroid'] is not None:

                # Get the color of the current pick
                if self.img.getFrame() == frame:
                    current = [(pick['x_centroid'] + 0.5, pick['y_centroid'] + 0.5)]

                    # Position picks
                    if pick['mode'] == 1:
                        current_pen = pick_color

                    # Gap picks
                    else:
                        current_pen = gap_color

                # Get colors for other picks
                elif pick['mode'] == 1:
                    data1.append([pick['x_centroid'] + 0.5, pick['y_centroid'] + 0.5])

                elif pick['mode'] == 0:
                    data2.append([pick['x_centroid'] + 0.5, pick['y_centroid'] + 0.5])


        ### Add markers to the screen ###
        self.pick_marker.clear()

        # Add the current frame pick
        self.pick_marker.addPoints(pos=current, size=30, pen=current_pen)

        # Plot pick colors
        self.pick_marker.addPoints(pos=data1, size=10, pen=pick_color)

        # Plot gap colors
        self.pick_marker.addPoints(pos=data2, size=10, pen=gap_color)

        # Mark the picked frames on the navigation slider
        self.image_navigation_slider.setMarks(frame for frame, pick in sorted_picks.items()
            if pick['x_centroid'] is not None)


        # Draw zoom window picks
        self.pick_marker2.clear()
        self.pick_marker2.addPoints(pos=current, size=30, pen=current_pen)
        self.pick_marker2.addPoints(pos=data1, size=10, pen=pick_color)
        self.pick_marker2.addPoints(pos=data2, size=10, pen=gap_color)

    def updateFitResiduals(self):
        """ Draw fit residual lines. """

        if self.residuals is not None:

            x1 = []
            y1 = []

            x2 = []
            y2 = []

            # Plot the residuals (enlarge 100x)
            res_scale = 100
            for entry in self.residuals:
                img_x, img_y, angle, distance, angular_distance = entry[:5]


                ### Limit the distance to the edge of the image ###
                # All angles are reference to a line pointing right, angles increase clockwise

                # Residual angle
                ang_test = angle%(2*np.pi)

                # Compute the angles of every corner relative to the point
                ul_ang = np.arctan2(                  0 - img_y,                   0 - img_x)%(2*np.pi)
                ur_ang = np.arctan2(                  0 - img_y, self.platepar.X_res - img_x)%(2*np.pi)
                ll_ang = np.arctan2(self.platepar.Y_res - img_y,                   0 - img_x)%(2*np.pi)
                lr_ang = np.arctan2(self.platepar.Y_res - img_y, self.platepar.X_res - img_x)%(2*np.pi)


                # Locate the point in the correct quadrant and compute the distance to the edge of the image
                dist_side = distance
                if   (ang_test > ul_ang) and (ang_test < ur_ang):
                    # Upper side
                    # Compute the distance to the side of the image
                    dist_side = abs(img_y/np.cos(ang_test - 3/2*np.pi))

                elif (ang_test > ur_ang) or (ang_test < lr_ang):
                    # Right side
                    dist_side = abs((self.platepar.X_res - img_x)/np.cos(ang_test))

                elif (ang_test > lr_ang) and (ang_test < ll_ang):
                    # Bottom side
                    dist_side = abs((self.platepar.Y_res - img_y)/np.cos(ang_test - np.pi/2))

                else:
                    # Left side
                    dist_side = abs(img_x/np.cos(ang_test - np.pi))


                # Limit the distance for plotting to the side of the image
                distance_plot = min([res_scale*distance, dist_side])

                ### ###

                # Calculate coordinates of the end of the residual line
                res_x = img_x + np.cos(angle)*distance_plot
                res_y = img_y + np.sin(angle)*distance_plot

                # Save image residuals
                x1.extend([img_x, res_x])
                y1.extend([img_y, res_y])

                # Convert the angular distance from degrees to equivalent image pixels
                ang_dist_img = angular_distance*self.platepar.F_scale
                ang_dist_img_plot = min([res_scale*ang_dist_img, dist_side])
                res_x = img_x + np.cos(angle)*ang_dist_img_plot
                res_y = img_y + np.sin(angle)*ang_dist_img_plot

                # Save sky residuals
                x2.extend([img_x, res_x])
                y2.extend([img_y, res_y])

            self.residual_lines_img.setData(x=np.array(x1) + 0.5, y=np.array(y1) + 0.5)
            self.residual_lines_astro.setData(x=np.array(x2) + 0.5, y=np.array(y2) + 0.5)
        else:
            self.residual_lines_img.clear()
            self.residual_lines_astro.clear()


    def updateDistortion(self):
        """ Draw distortion guides. """

        if not self.hasData():
            return

        # Only draw the distortion if we have a platepar
        if self.platepar:

            # Sample points on every image axis (start/end 5% from image corners)
            x_samples = 30
            y_samples = int(x_samples*(self.platepar.Y_res/self.platepar.X_res))
            corner_frac = 0.05
            x_samples = np.linspace(corner_frac*self.platepar.X_res, (1 - corner_frac)*self.platepar.X_res,
                                    x_samples)
            y_samples = np.linspace(corner_frac*self.platepar.Y_res, (1 - corner_frac)*self.platepar.Y_res,
                                    y_samples)

            # Create a platepar with no distortion
            platepar_nodist = copy.deepcopy(self.platepar)
            platepar_nodist.resetDistortionParameters(preserve_centre=True)

            # Make X, Y pairs
            xx, yy = np.meshgrid(x_samples, y_samples)
            x_arr, y_arr = np.stack([np.ravel(xx), np.ravel(yy)], axis=-1).T

            # Compute RA/Dec using the normal platepar for all pairs
            level_data = np.ones_like(x_arr)
            time_data = [self.img_handle.currentTime()]*len(x_arr)
            _, ra_data, dec_data, _ = xyToRaDecPP(time_data, x_arr, y_arr, level_data, self.platepar, 
                                                  precompute_pointing_corr=True)

            # Compute X, Y back without the distortion
            jd = date2JD(*self.img_handle.currentTime())
            x_nodist, y_nodist = raDecToXYPP(ra_data, dec_data, jd, platepar_nodist)

            x = [None]*2*len(x_arr)
            x[::2] = x_arr
            x[1::2] = x_nodist

            y = [None]*2*len(y_arr)
            y[::2] = y_arr
            y[1::2] = y_nodist

            self.distortion_lines.setData(x=np.array(x) + 0.5, y=np.array(y) + 0.5)

            # Update distortion center marker
            self.updateDistortionCenterMarker()


    def updateDistortionCenterMarker(self):
        """Update the distortion center (optical axis) marker position."""
        if self.platepar:
            # Get the distortion center from the platepar
            # getDistortionCentre returns the actual center position (includes 0.5 offset from CyFunctions)
            x_centre, y_centre = self.platepar.getDistortionCentre()

            self.distortion_center_marker.setData(x=[x_centre], y=[y_centre])
            self.distortion_center_marker2.setData(x=[x_centre], y=[y_centre])

            self.updatePointingIndicator()


    def updatePointingIndicator(self):
        """ Update the zenith arrow / elevation notch / WASD step-size indicator at the optical axis. """

        # Only relevant when fitting a plate (skyfit mode) with a valid platepar
        if (self.platepar is None) or (self.mode != 'skyfit'):
            if hasattr(self, 'pointing_indicator'):
                self.pointing_indicator.hide()
            return

        try:
            # Anchor the glyph at the optical axis (same point as the red plus)
            x_centre, y_centre = self.platepar.getDistortionCentre()

            # Screen direction toward the zenith + East along the horizon + apparent az/elev, evaluated at
            # the optical axis so the readout matches where the glyph is pinned
            angle_screen, east_screen, azimuth, elevation, valid = fovCentreZenithDirection(self.platepar, \
                centre=(x_centre, y_centre))

            # On-screen size of one WASD step: panStepDeg is the FOV-relative angular step (deg) and
            # F_scale is the reference plate scale (px/deg) at the centre
            step_px = abs(self.panStepDeg()*self.platepar.F_scale)

            # Az/Alt readout precision scales with the FOV: integer degrees for wide/all-sky fields, more
            # decimals for narrow fields where finer pointing matters
            fov_h, fov_v = computeFOVSize(self.platepar)
            fov_diag = np.hypot(fov_h, fov_v)
            if fov_diag >= 60:
                precision = 0
            elif fov_diag >= 20:
                precision = 1
            elif fov_diag >= 5:
                precision = 2
            else:
                precision = 3

            self.pointing_indicator.setPos(x_centre, y_centre)
            self.pointing_indicator.setData(angle_screen, east_screen, azimuth, elevation, step_px, \
                precision, valid)
            self.pointing_indicator.show()

        except Exception:
            self.pointing_indicator.hide()


    def screenPlotDPI(self):
        """ Compute a matplotlib figure DPI scaled to the screen resolution so that the
            astrometry and photometry plot windows (and their fonts, markers and lines) stay
            legible on high-resolution displays. Scaling the DPI grows the whole figure
            uniformly, leaving the layout unchanged. The 1080p screen height is the baseline
            (scale = 1), and the scale is clamped so plots never shrink below the baseline nor
            become unwieldy on very large screens.

        Return:
            [float] Figure DPI to use when creating the plot.
        """

        base_dpi = plt.rcParams['figure.dpi']

        try:
            screen_height = QtWidgets.QApplication.primaryScreen().geometry().height()
            scale = screen_height/1080.0
        except Exception:
            scale = 1.0

        # Keep the plots at least baseline size and cap the growth on very large screens
        scale = max(1.0, min(scale, 2.5))

        return base_dpi*scale


    def geoMarkerSize(self):
        """ Compute the size of the geo point markers in the main window in screen pixels.

            The markers are drawn in screen pixels (pyqtgraph's pxMode is on by default), while the
            image is fit into the image frame. The number of screen pixels per image pixel thus
            depends on the screen resolution, the display scale factor and the window size, which
            made a fixed marker size look right on some machines and far too large on others.
            Scaling the size with the size of the displayed image keeps the markers at the same
            visual fraction of the image everywhere. The size can be additionally scaled by the user
            in the Settings tab.

        Return:
            [float] Marker size in screen pixels.
        """

        # Frame size in screen pixels (0 before the window is shown for the first time)
        frame_width = self.img_frame.width()
        frame_height = self.img_frame.height()

        if (frame_width <= 0) or (frame_height <= 0):
            base_size = 10.0

        else:
            # Height of the displayed image in screen pixels. The view is aspect locked, so the image
            #   is constrained by whichever frame dimension runs out first - only using the frame
            #   height would rescale the markers when the window is resized in the other direction.
            image_height = min(frame_height, frame_width*self.config.height/self.config.width)

            # The reference look is 10 px on a 650 px tall image, clamped so the markers stay visible
            #   on tiny windows and don't become unwieldy on very large ones
            base_size = min(max(image_height/65.0, 5.0), 30.0)

        # Keep the markers visible even at the smallest user scale
        return max(base_size*self.geo_marker_scale, 3.0)


    def geoMarkerSizeZoom(self):
        """ Compute the size of the geo point markers in the zoom window in screen pixels.

            The zoom window has a fixed size and a fixed view range, so its scale in screen pixels
            per image pixel is always the same and needs no automatic scaling. Only the user
            multiplier from the Settings tab is applied.

        Return:
            [float] Marker size in screen pixels.
        """

        # Keep the markers visible even at the smallest user scale
        return max(20.0*self.geo_marker_scale, 3.0)


    def updateGeoMarkerSize(self):
        """ Apply the current geo point marker size without redrawing all the overlays. """

        self.geo_markers.setSize(self.geoMarkerSize())
        self.geo_markers2.setSize(self.geoMarkerSizeZoom())


    def photometry(self, show_plot=False, force_update=False):
        """
        Perform the photometry on selected stars. Updates residual text above and below picked stars

        Arguments:
            show_plot: if true, will show a plot of the photometry

        """

        if not self.hasData():
            return

        ### Make a photometry plot

        # Highly variable star types to exclude from photometric calibration
        # These can vary by many magnitudes, making them unreliable for photometry
        EXCLUDE_FROM_PHOTOMETRY = {
            'Mira', 'Mira_Candidate',  # Can vary by 6-8 magnitudes
            'RCrBV*', 'RCrBV*_Candidate',  # R CrB stars can fade by 8+ magnitudes
            'CataclyV*', 'CataclyV*_Candidate',  # Cataclysmic variables with outbursts
            'Nova', 'Nova_Candidate',  # Novae
            'IrregularV*',  # Irregular variables
        }

        # Extract star intensities and star magnitudes
        star_coords = []
        radius_list = []
        px_intens_list = []
        catalog_ra = []
        catalog_dec = []
        catalog_mags = []
        elevation_list = []
        snr_list = []
        saturation_list = []
        variable_star_list = []  # Track highly variable stars to exclude from photometry

        for paired_star in self.paired_stars.allCoords():

            img_star, catalog_star = paired_star

            star_x, star_y, fwhm, px_intens, snr, saturated = img_star
            star_ra, star_dec, star_mag = catalog_star

            # Skip intensities which were not properly calculated
            lsp = np.log10(px_intens)
            if np.isnan(lsp) or np.isinf(lsp):
                continue

            star_coords.append([star_x, star_y])
            radius_list.append(np.hypot(star_x - self.platepar.X_res/2, star_y - self.platepar.Y_res/2))
            px_intens_list.append(px_intens)
            catalog_ra.append(star_ra)
            catalog_dec.append(star_dec)
            catalog_mags.append(star_mag)
            snr_list.append(snr)
            saturation_list.append(saturated)

            # Check if this is a highly variable star that should be excluded from photometry
            is_variable = False
            if hasattr(self, 'catalog_stars_simbad_otypes') and self.catalog_stars_simbad_otypes is not None:
                # Find the closest catalog star by RA/Dec to get its object type
                ra_diff = np.abs(self.catalog_stars[:, 0] - star_ra)
                dec_diff = np.abs(self.catalog_stars[:, 1] - star_dec)
                dist = np.sqrt(ra_diff**2 + dec_diff**2)
                closest_idx = np.argmin(dist)
                if dist[closest_idx] < 0.01:  # Within ~36 arcsec
                    otype = self.catalog_stars_simbad_otypes[closest_idx].strip()
                    if otype in EXCLUDE_FROM_PHOTOMETRY:
                        is_variable = True
            variable_star_list.append(is_variable)

            # Compute the azimuth and elevation of the star
            _, alt = trueRaDec2ApparentAltAz(star_ra, star_dec, date2JD(*self.img_handle.currentTime()),
                                                self.platepar.lat, self.platepar.lon, 
                                                self.platepar.refraction,
                                                refraction_scale=refractionScale(self.platepar.elev))
            
            elevation_list.append(alt)


        # Skip the photometry if there are no stars
        if len(star_coords) == 0:
            
            self.photom_fit_stddev = None
            self.photom_fit_resids = []

            return


        self.residual_text.clear()

        # Compute apparent magnitude corrected for extinction
        catalog_mags = extinctionCorrectionTrueToApparent(catalog_mags, catalog_ra, catalog_dec,
                                                            date2JD(*self.img_handle.currentTime()),
                                                            self.platepar)


        # Determine if the vignetting should be kept fixed. Only if:
        # a) Explicitly kept fixed
        # b) The flat is used, then the vignetting coeff is zero
        fixed_vignetting = None
        if self.flat_struct is not None:
            fixed_vignetting = 0.0

        elif self.platepar.vignetting_fixed:
            fixed_vignetting = self.platepar.vignetting_coeff

        
        # Set the fit weights so that everyting with SNR > 10 is weighted the maximum value
        weights = np.clip(snr_list, 0, 10)/10.0

        # We need at least 3 stars for a robust photometry fit.
        # Preferably, saturated and highly variable stars are excluded from the fit.
        # First, let's compute the total number of stars and how many remain if we exclude both.
        total_stars = len(saturation_list)
        exclude_both = [sat or var for sat, var in zip(saturation_list, variable_star_list)]
        good_stars_count = total_stars - sum(exclude_both)
        
        if good_stars_count >= 3:
            # We have enough stars, exclude both saturated and variable stars
            exclude_list = exclude_both
        else:
            # Not enough stars. Check if we have enough by only excluding saturated stars
            non_saturated_count = total_stars - sum(saturation_list)
            if non_saturated_count >= 3:
                # Include variable stars in the fit, but still exclude saturated stars
                exclude_list = saturation_list
            else:
                # Still not enough. We have to include all stars to ensure the fit works
                exclude_list = [False] * total_stars

        # Fit the photometric offset (disable vignetting fit if a flat is used)
        # The fit is going to be weighted by the signal to noise ratio to reduce the influence of
        #  faint stars with large errors
        photom_params, self.photom_fit_stddev, self.photom_fit_resids = photometryFit(
            px_intens_list, radius_list, catalog_mags, fixed_vignetting=fixed_vignetting,
            weights=weights, exclude_list=exclude_list)

        photom_offset, vignetting_coeff = photom_params

        # Set photometry parameters
        self.platepar.mag_0 = -2.5
        self.platepar.mag_lev = photom_offset
        # Guard against a degenerate photometric fit (too few stars) poisoning the platepar
        # with NaN - it leaks into every later magnitude error as "+nan"
        if (self.photom_fit_stddev is not None) and np.isfinite(self.photom_fit_stddev):
            self.platepar.mag_lev_stddev = self.photom_fit_stddev
        else:
            self.platepar.mag_lev_stddev = 0.0
        self.platepar.vignetting_coeff = vignetting_coeff

        # Fit the limiting magnitude model: log10(S/N) vs the calibrated (vignetting + extinction
        # corrected) apparent magnitude. The predicted magnitude per star equals the catalog
        # magnitude minus the fit residual. Saturated stars are excluded (their flux is capped).
        predicted_mags = np.array(catalog_mags) - np.array(self.photom_fit_resids)
        self.limiting_mag_info = limitingMagnitude(
            predicted_mags, np.array(snr_list), snr_targets=(5, 10),
            exclude_mask=np.array(saturation_list))

        # Update the values in the platepar tab in the GUI
        self.tab.param_manager.updatePlatepar()

        if self.selected_stars_visible and (len(star_coords) > 0):

            # Plot photometry deviations on the main plot as colour coded rings
            star_coords = np.array(star_coords)
            star_coords_x, star_coords_y = star_coords.T

            std = np.std(self.photom_fit_resids)
            for star_x, star_y, fit_diff, star_mag, snr in zip(star_coords_x, star_coords_y,
                                                            self.photom_fit_resids, catalog_mags,
                                                            self.paired_stars.snr()
                                                            ):

                photom_resid_txt = "{:.2f}".format(fit_diff)

                snr_txt = "S/N\n{:.1f}".format(snr)

                # Determine the size of the residual text, larger the residual, larger the text
                photom_resid_size = int(8 + np.abs(fit_diff)/(np.max(np.abs(self.photom_fit_resids))/5.0))

                # Determine the RGB color of the SNR text.
                # SNR > 10 is green, SNR < 10 is yellow, SNR < 5 is orange, SNR < 3 is red
                if snr > 10:
                    # Green
                    snr_color = QtGui.QColor(0, 255, 0)
                elif (snr < 10) and (snr >= 5):
                    # Yellow
                    snr_color = QtGui.QColor(255, 255, 0)
                elif (snr < 5) and (snr >= 3):
                    # Orange
                    snr_color = QtGui.QColor(255, 165, 0)
                else:
                    # Red
                    snr_color = QtGui.QColor(255, 0, 0)

                if self.stdev_text_filter*std <= abs(fit_diff):

                    # Add the photometric residual text below the star
                    text_resid = TextItem(photom_resid_txt, anchor=(0.5, -0.5), interaction=False)
                    text_resid.setPos(star_x, star_y)
                    text_resid.setFont(QtGui.QFont('Arial', photom_resid_size))
                    text_resid.setColor(QtGui.QColor(255, 255, 255))
                    text_resid.setAlign(QtCore.Qt.AlignmentFlag.AlignCenter)
                    self.residual_text.addTextItem(text_resid)

                    # Add the star magnitude above the star
                    text_mag = TextItem("{:+6.2f}".format(star_mag), anchor=(0.5, 1.5), interaction=False)
                    text_mag.setPos(star_x, star_y)
                    text_mag.setFont(QtGui.QFont('Arial', 10))
                    text_mag.setColor(QtGui.QColor(0, 255, 0))
                    text_mag.setAlign(QtCore.Qt.AlignmentFlag.AlignCenter)
                    self.residual_text.addTextItem(text_mag)

                    # Add SNR to the right of the star
                    text_snr = TextItem(snr_txt, anchor=(-0.25, 0.5), interaction=False)
                    text_snr.setPos(star_x, star_y)
                    text_snr.setFont(QtGui.QFont('Arial', 8))
                    text_snr.setColor(snr_color)
                    text_snr.setAlign(QtCore.Qt.AlignmentFlag.AlignCenter)
                    self.residual_text.addTextItem(text_snr)



            self.residual_text.update()

        # Check if the photometry plot should be auto-updated
        if (not show_plot) and (not force_update) and (self.fig_photometry is not None):
            if plt.fignum_exists(self.fig_photometry.number):
                force_update = True

        # Show the photometry fit plot
        if show_plot or force_update:

            # Check if figure already exists and is open - if so, close it (toggle off)
            if self.fig_photometry is not None:
                try:
                    if plt.fignum_exists(self.fig_photometry.number):
                        plt.close(self.fig_photometry)
                        self.fig_photometry = None
                        self.astrometry_plot_highlight_marker.hide()
                        self.astrometry_plot_highlight_marker2.hide()
                        self.astrometry_plot_highlight_marker_outer.hide()
                        self.astrometry_plot_highlight_marker2_outer.hide()
                        if not force_update:
                            return
                except:
                    pass
                self.fig_photometry = None
                self.astrometry_plot_highlight_marker.hide()
                self.astrometry_plot_highlight_marker2.hide()
                self.astrometry_plot_highlight_marker_outer.hide()
                self.astrometry_plot_highlight_marker2_outer.hide()

            ### PLOT PHOTOMETRY FIT ###
            # Note: An almost identical code exists in Utils.CalibrationReport

            # # Init plot for photometry
            # fig_p, (ax_p, ax_r, ax_e) = plt.subplots(nrows=3, facecolor=None, figsize=(6.4, 8),
            #                                    gridspec_kw={'height_ratios': [3, 1, 1]})

            # Init plot for photometry
            self.fig_photometry = plt.figure(figsize=(10, 5), dpi=self.screenPlotDPI())
            fig_p = self.fig_photometry

            # Create a grid with 2 columns and 3 rows
            gs = gridspec.GridSpec(3, 2, width_ratios=[1, 1], height_ratios=[1, 1, 1])

            # Large plot on the left, spans all 3 rows
            ax_p = fig_p.add_subplot(gs[:, 0])

            # Three smaller plots on the right, stacked vertically
            ax_r = fig_p.add_subplot(gs[0, 1])
            ax_e = fig_p.add_subplot(gs[1, 1])
            ax_m = fig_p.add_subplot(gs[2, 1])

            # Set photometry window title
            try:
                fig_p.canvas.set_window_title('Photometry')

            except AttributeError:
                fig_p.canvas.manager.window.setWindowTitle('Photometry')
            
            except:
                print("Warning: Could not set window title for photometry plot.")

            # Plot catalog magnitude vs. raw logsum of pixel intensities
            lsp_arr = np.log10(np.array(px_intens_list))
            ax_p.scatter(-2.5*lsp_arr, catalog_mags, s=5, c='r', zorder=3, alpha=0.5,
                            label="Raw (extinction corrected)", picker=5)

            # Circle saturated stars in red empty circles
            saturation_label_set = False
            for lsp, cat_mag, sat in zip(lsp_arr, catalog_mags, saturation_list):

                if sat:

                    # Set the label only once
                    if not saturation_label_set:
                        saturation_label = "Saturated"
                        saturation_label_set = True
                    else:
                        saturation_label = None

                    ax_p.scatter(-2.5*lsp, cat_mag, s=30, zorder=3, edgecolor='r',
                                    facecolor='none', label=saturation_label)

            # Plot catalog magnitude vs. raw logsum of pixel intensities (only when no flat is used)
            if self.flat_struct is None:
                lsp_corr_arr = np.log10(correctVignetting(np.array(px_intens_list),
                                                            np.array(radius_list),
                                                            self.platepar.vignetting_coeff))

                ax_p.scatter(-2.5*lsp_corr_arr, catalog_mags, s=5, c='b', zorder=3, alpha=0.5,
                                label="Corrected for vignetting")

            x_min, x_max = ax_p.get_xlim()
            y_min, y_max = ax_p.get_ylim()

            x_min_w = x_min - 3
            x_max_w = x_max + 3
            y_min_w = y_min - 3
            y_max_w = y_max + 3

            # Plot fit info
            fit_info = "{:+.1f}*LSP + {:.2f} $\\pm$ {:.2f} mag".format(self.platepar.mag_0,
                                                                        self.platepar.mag_lev,
                                                                        self.photom_fit_stddev) \
                        + "\nVignetting coeff = {:.5f} rad/px".format(self.platepar.vignetting_coeff) \
                        + "\nGamma = {:.2f}".format(self.platepar.gamma)

            print()
            print('Photometric fit:')
            print(fit_info)
            if self.limiting_mag_info is not None:
                print('Limiting magnitude fit:')
                print(self.limiting_mag_info['eqn_str'])
            print()

            # Plot the line fit
            logsum_arr = np.linspace(x_min_w, x_max_w, 10)
            ax_p.plot(
                logsum_arr,
                photomLine((10**(logsum_arr/(-2.5)), np.zeros_like(logsum_arr)), photom_offset,
                            self.platepar.vignetting_coeff),
                label=fit_info, linestyle='--', color='k', alpha=0.5, zorder=3)

            ax_p.legend()

            ax_p.set_ylabel("Catalog magnitude ({:s})".format(self.mag_band_string))
            ax_p.set_xlabel("Uncalibrated magnitude")

            # Set wider axis limits
            ax_p.set_xlim(x_min_w, x_max_w)
            ax_p.set_ylim(y_min_w, y_max_w)

            ax_p.invert_yaxis()
            ax_p.invert_xaxis()

            # Force equal aspect ratio
            ax_p.set_aspect('equal', adjustable='box')

            ax_p.grid()

            ###

            ### PLOT MAG DIFFERENCE BY RADIUS

            img_diagonal = np.hypot(self.platepar.X_res/2, self.platepar.Y_res/2)

            # Plot radius from centre vs. fit residual (including vignetting)
            ax_r.scatter(radius_list, self.photom_fit_resids, s=10, c='b', alpha=0.5, zorder=3, picker=5)

            # Plot a zero line
            ax_r.plot(np.linspace(0, img_diagonal, 10), np.zeros(10), linestyle='dashed', alpha=0.5,
                        color='k')

            # Plot the vignetting curve (only when no flat is used)
            if self.flat_struct is None:

                # Plot radius from centre vs. fit residual (excluding vignetting
                fit_resids_novignetting = catalog_mags - photomLine((np.array(px_intens_list), \
                                                                        np.array(radius_list)), \
                                                                        photom_offset, 0.0)
                ax_r.scatter(radius_list, fit_resids_novignetting, s=5, c='r', alpha=0.5, zorder=3)

                px_sum_tmp = 1000
                radius_arr_tmp = np.linspace(0, img_diagonal, 50)

                # Plot the vignetting curve
                vignetting_loss = 2.5*np.log10(px_sum_tmp) \
                                    - 2.5*np.log10(correctVignetting(px_sum_tmp, radius_arr_tmp,
                                                                    self.platepar.vignetting_coeff))

                ax_r.plot(radius_arr_tmp, vignetting_loss, linestyle='dotted', alpha=0.5, color='k',
                            label='Vignetting model')
                
                ax_r.legend()

            ax_r.grid()

            ax_r.set_ylabel("Fit res. (mag)")
            ax_r.set_xlabel("Radius from centre (px)")

            ax_r.set_xlim(0, img_diagonal)

            ### PLOT MAG DIFFERENCE BY ELEVATION

            # Plot elevation vs. fit residual
            ax_e.scatter(elevation_list, self.photom_fit_resids, s=10, c='b', alpha=0.5, zorder=3, picker=5)

            # Compute the fit residuals without extinction
            fit_resids_noext = \
                self.photom_fit_resids + self.platepar.extinction_scale*atmosphericExtinctionCorrection(
                    np.array(elevation_list), self.platepar.elev)
            
            # Plot elevation vs. fit residual (excluding extinction)
            ax_e.scatter(elevation_list, fit_resids_noext, s=5, c='k', alpha=0.5, zorder=3,
                            label="No extinction, vig. included")


            # Compute the extinction model
            elev_arr = np.linspace(np.min(elevation_list), np.max(elevation_list), 100)
            extinction_model = self.platepar.extinction_scale*atmosphericExtinctionCorrection(
                elev_arr, self.platepar.elev)
            
            # Plot the extinction model
            ax_e.plot(elev_arr, extinction_model, linestyle='dotted', alpha=0.5, color='k', 
                        label='Extinction model')
            

            # Plot a zero line
            ax_e.plot(elev_arr, np.zeros_like(elev_arr), linestyle='dashed', alpha=0.5, color='k')
            
            
            ax_e.grid()
            ax_e.legend()

            ax_e.set_ylabel("Fit res. (mag)")
            ax_e.set_xlabel("Elevation (deg)")

            ### PLOT MAG DIFFERENCE BY CATALOG MAGNITUDE (gamma diagnostic)

            catalog_mags_arr = np.array(catalog_mags)

            # Plot catalog magnitude vs. fit residual, colored by SNR
            snr_color = np.clip(snr_list, 0, 15)
            sc_m = ax_m.scatter(catalog_mags_arr, self.photom_fit_resids, s=10, c=snr_color,
                            cmap='viridis', vmin=0, vmax=15, alpha=0.7, zorder=3, picker=5)

            # Add a colorbar for the SNR, with notches at the limiting-magnitude S/N targets
            cbar_m = fig_p.colorbar(sc_m, ax=ax_m, ticks=[0, 5, 10, 15])
            cbar_m.set_label("S/N")
            for snr_notch in (5, 10):
                cbar_m.ax.axhline(snr_notch, color='r', linewidth=1.2)

            # Zero line
            mag_min, mag_max = np.min(catalog_mags_arr), np.max(catalog_mags_arr)
            ax_m.plot([mag_min, mag_max], [0, 0], linestyle='dashed', alpha=0.5, color='k')

            # Draw the limiting magnitude at the target S/N values
            if self.limiting_mag_info is not None:

                # Colors set so the yellower line (higher S/N, brighter LM) is on the left and the
                # greener line (lower S/N, fainter LM) is on the right
                lm_colors = {5: 'green', 10: 'darkorange'}
                for snr_target, lm_mag in self.limiting_mag_info['lm'].items():
                    ax_m.axvline(lm_mag, linestyle='dashed', alpha=0.8,
                                    color=lm_colors.get(snr_target, 'm'),
                                    label="LM = {:.2f} mag @ S/N = {:g}".format(lm_mag, snr_target))

                # Show the model equation so users can compute the LM for any S/N
                ax_m.text(0.02, 0.03, self.limiting_mag_info['eqn_str'].split('\n')[0],
                            transform=ax_m.transAxes, fontsize=7, va='bottom', ha='left',
                            bbox=dict(boxstyle='round', fc='white', alpha=0.6, ec='none'))

                ax_m.legend(fontsize=7, loc='upper right')

            ax_m.grid()
            ax_m.set_ylabel("Fit res. (mag)")
            ax_m.set_xlabel("Catalog mag")

            ###

            self.photometry_fit_x_list = [sc[0] for sc in star_coords]
            self.photometry_fit_y_list = [sc[1] for sc in star_coords]

            self.photometry_plot_highlight_artists = {
                'ax_p': ax_p.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
                'ax_r': ax_r.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
                'ax_e': ax_e.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
                'ax_m': ax_m.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0]
            }

            self.photometry_fit_data = {
                'ax_p': (-2.5*lsp_arr, catalog_mags),
                'ax_r': (radius_list, self.photom_fit_resids),
                'ax_e': (elevation_list, self.photom_fit_resids),
                'ax_m': (catalog_mags_arr.tolist(), self.photom_fit_resids),
            }

            fig_p.canvas.mpl_connect('pick_event', self.onPhotometryPlotPick)

            fig_p.tight_layout()
            fig_p.show()

    def onPhotometryPlotPick(self, event):
        """ Highlight a star in the main window when clicked in the photometry residuals plot. """
        if event.mouseevent.button != 1:  # Left click only
            return
            
        ind = event.ind
        if len(ind) == 0:
            return
            
        # Get the first picked index
        star_idx = ind[0]
        
        if not hasattr(self, 'photometry_fit_x_list') or star_idx >= len(self.photometry_fit_x_list):
            return
            
        img_x = self.photometry_fit_x_list[star_idx]
        img_y = self.photometry_fit_y_list[star_idx]
        
        # Update the highlight markers (coordinates in pyqtgraph are x + 0.5, y + 0.5)
        self.astrometry_plot_highlight_marker.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        self.astrometry_plot_highlight_marker2.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        self.astrometry_plot_highlight_marker_outer.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        self.astrometry_plot_highlight_marker2_outer.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        
        # Ensure the markers are visible
        self.astrometry_plot_highlight_marker.show()
        self.astrometry_plot_highlight_marker2.show()
        self.astrometry_plot_highlight_marker_outer.show()
        self.astrometry_plot_highlight_marker2_outer.show()

        # Update all matplotlib subplots to circle the star
        if hasattr(self, 'photometry_fit_data') and hasattr(self, 'photometry_plot_highlight_artists'):
            for key, (x_arr, y_arr) in self.photometry_fit_data.items():
                if star_idx < len(x_arr) and star_idx < len(y_arr):
                    self.photometry_plot_highlight_artists[key].set_data([x_arr[star_idx]], [y_arr[star_idx]])
            if self.fig_photometry is not None:
                self.fig_photometry.canvas.draw_idle()


    def fitBandRatio(self):
        """Fit the optimal G:BP:RP band ratio that minimizes photometric residuals.

        Performs a 2D grid search over G, BP, RP flux fractions (rG + rBP + rRP = 1),
        runs photometryFit for each combination, and reports the ratio with the
        lowest stddev. The result is printed as a config-ready string.
        """

        # Check that we have individual G/BP/RP magnitudes
        if self.catalog_stars_bp is None or self.catalog_stars_rp is None:
            print("Band ratio fitting requires the GMN Star Catalog with BP/RP columns.")
            return
        if self.catalog_stars_g is None:
            print("Band ratio fitting requires the GMN Star Catalog with G column.")
            return

        # Check that we have enough paired stars
        if len(self.paired_stars) < 3:
            print("Need at least 3 paired stars for band ratio fitting.")
            return

        # Highly variable star types to exclude (same as photometry())
        EXCLUDE_FROM_PHOTOMETRY = {
            'Mira', 'Mira_Candidate', 'RCrBV*', 'RCrBV*_Candidate',
            'CataclyV*', 'CataclyV*_Candidate', 'Nova', 'Nova_Candidate',
            'IrregularV*',
        }

        # Check if BVRI magnitudes are available in the catalog
        has_bvri_catalog = all(
            getattr(self, 'catalog_stars_' + b, None) is not None
            for b in ['B', 'V', 'R', 'Ic']
        )

        # Collect paired star data with individual G/BP/RP magnitudes
        radius_list = []
        px_intens_list = []
        catalog_ra = []
        catalog_dec = []
        g_mags = []
        bp_mags = []
        rp_mags = []
        snr_list = []
        saturation_list = []
        variable_star_list = []

        # BVRI parallel lists (only for stars that also have valid BVRI)
        b_mags = []
        v_mags = []
        r_mags = []
        i_mags = []
        bvri_indices = []  # indices into the main lists for stars with valid BVRI

        for paired_star in self.paired_stars.allCoords():

            img_star, catalog_star = paired_star
            star_x, star_y, fwhm, px_intens, snr, saturated = img_star
            star_ra, star_dec, star_mag = catalog_star

            # Skip invalid intensities
            lsp = np.log10(px_intens)
            if np.isnan(lsp) or np.isinf(lsp):
                continue

            # Look up the closest catalog star to get individual G/BP/RP
            ra_diff = np.abs(self.catalog_stars[:, 0] - star_ra)
            dec_diff = np.abs(self.catalog_stars[:, 1] - star_dec)
            dist = np.sqrt(ra_diff**2 + dec_diff**2)
            closest_idx = np.argmin(dist)

            if dist[closest_idx] > 0.01:  # Within ~36 arcsec
                continue

            g_val = self.catalog_stars_g[closest_idx]
            bp_val = self.catalog_stars_bp[closest_idx]
            rp_val = self.catalog_stars_rp[closest_idx]

            # Skip stars with missing G, BP or RP (NaN or zero sentinel)
            if any(np.isnan(v) or v == 0 for v in [g_val, bp_val, rp_val]):
                continue

            # Skip stars with unreliable Gaia BP/RP photometry.
            # For very bright stars (G < ~3), Gaia detectors saturate and BP/RP
            # values can be wildly wrong (e.g. BP = -2.87 for a G = 0.57 star).
            # Filter on BP-RP color: physical range is about [-0.5, 5.0].
            bp_rp = bp_val - rp_val
            if bp_rp < -0.5 or bp_rp > 5.0:
                continue

            # Check variable star exclusion
            is_variable = False
            if hasattr(self, 'catalog_stars_simbad_otypes') and self.catalog_stars_simbad_otypes is not None:
                otype = self.catalog_stars_simbad_otypes[closest_idx].strip()
                if otype in EXCLUDE_FROM_PHOTOMETRY:
                    is_variable = True

            cur_idx = len(radius_list)

            radius_list.append(np.hypot(star_x - self.platepar.X_res/2,
                                        star_y - self.platepar.Y_res/2))
            px_intens_list.append(px_intens)
            catalog_ra.append(star_ra)
            catalog_dec.append(star_dec)
            g_mags.append(g_val)
            bp_mags.append(bp_val)
            rp_mags.append(rp_val)
            snr_list.append(snr)
            saturation_list.append(saturated)
            variable_star_list.append(is_variable)

            # Collect BVRI if available
            if has_bvri_catalog:
                b_val = self.catalog_stars_B[closest_idx]
                v_val = self.catalog_stars_V[closest_idx]
                r_val = self.catalog_stars_R[closest_idx]
                i_val = self.catalog_stars_Ic[closest_idx]

                # Only include if all four bands are valid (not NaN or zero)
                if not any(np.isnan(v) or v == 0 for v in [b_val, v_val, r_val, i_val]):
                    b_mags.append(b_val)
                    v_mags.append(v_val)
                    r_mags.append(r_val)
                    i_mags.append(i_val)
                    bvri_indices.append(cur_idx)

        if len(px_intens_list) < 3:
            print("Not enough paired stars with valid G/BP/RP for fitting ({:d} found).".format(
                len(px_intens_list)))
            return

        g_mags = np.array(g_mags)
        bp_mags = np.array(bp_mags)
        rp_mags = np.array(rp_mags)

        # Precompute fluxes
        g_flux = np.power(10, -0.4 * g_mags)
        bp_flux = np.power(10, -0.4 * bp_mags)
        rp_flux = np.power(10, -0.4 * rp_mags)

        # Determine fixed vignetting (same logic as photometry())
        fixed_vignetting = None
        if self.flat_struct is not None:
            fixed_vignetting = 0.0
        elif self.platepar.vignetting_fixed:
            fixed_vignetting = self.platepar.vignetting_coeff

        weights = np.clip(snr_list, 0, 10) / 10.0
        exclude_list = [sat or var for sat, var in zip(saturation_list, variable_star_list)]

        jd = date2JD(*self.img_handle.currentTime())

        # 2D grid search over (rG, rBP) with rRP = 1 - rG - rBP
        # Step size of 0.05 gives ~210 valid grid points
        step = 0.05
        grid_vals = np.arange(0, 1 + step/2, step)
        best_stddev = np.inf
        best_rg, best_rbp, best_rrp = 0, 0, 1

        # Store results for heatmap
        grid_results = {}

        for rg in grid_vals:
            for rbp in grid_vals:
                rrp = 1.0 - rg - rbp
                if rrp < -0.001:  # Allow tiny float error
                    continue
                rrp = max(rrp, 0.0)

                # Compute synthetic magnitude by combining fluxes
                total_flux = rg * g_flux + rbp * bp_flux + rrp * rp_flux
                total_flux = np.maximum(total_flux, 1e-30)
                test_mags = -2.5 * np.log10(total_flux)

                # Apply extinction correction
                test_mags_ext = extinctionCorrectionTrueToApparent(
                    test_mags.tolist(), list(catalog_ra), list(catalog_dec),
                    jd, self.platepar)

                try:
                    _, stddev, _ = photometryFit(
                        px_intens_list, radius_list, test_mags_ext,
                        fixed_vignetting=fixed_vignetting,
                        weights=weights, exclude_list=exclude_list)

                    grid_results[(rg, rbp)] = stddev

                    if stddev < best_stddev:
                        best_stddev = stddev
                        best_rg, best_rbp, best_rrp = rg, rbp, rrp
                except Exception:
                    pass

        # Compute the full photometry fit with the best ratio
        best_total_flux = best_rg * g_flux + best_rbp * bp_flux + best_rrp * rp_flux
        best_mags = -2.5 * np.log10(np.maximum(best_total_flux, 1e-30))
        best_mags_ext = extinctionCorrectionTrueToApparent(
            best_mags.tolist(), list(catalog_ra), list(catalog_dec), jd, self.platepar)
        best_params, _, best_resids = photometryFit(
            px_intens_list, radius_list, best_mags_ext,
            fixed_vignetting=fixed_vignetting,
            weights=weights, exclude_list=exclude_list)

        # Also compute the full photometry fit with current band ratios for comparison
        current_mags = np.array([self.catalog_stars[
            np.argmin(np.sqrt((self.catalog_stars[:, 0] - ra)**2 +
                              (self.catalog_stars[:, 1] - dec)**2)), 2]
            for ra, dec in zip(catalog_ra, catalog_dec)])
        current_mags_ext = extinctionCorrectionTrueToApparent(
            current_mags.tolist(), list(catalog_ra), list(catalog_dec), jd, self.platepar)
        try:
            current_params, current_stddev, current_resids = photometryFit(
                px_intens_list, radius_list, current_mags_ext,
                fixed_vignetting=fixed_vignetting,
                weights=weights, exclude_list=exclude_list)
        except Exception:
            current_stddev = np.inf
            current_resids = np.zeros(len(px_intens_list))
            current_params = (0, 0)

        # Format the config string
        config_str = "0.00,0.00,0.00,0.00,{:.2f},{:.2f},{:.2f}".format(
            best_rg, best_rbp, best_rrp)

        # Print results
        print()
        print("=" * 60)
        print("G:BP:RP BAND RATIO FIT")
        print("=" * 60)
        print("  Stars used: {:d}".format(
            sum(1 for e in exclude_list if not e)))
        print("  Best ratio: {:.2f} G + {:.2f} BP + {:.2f} RP".format(
            best_rg, best_rbp, best_rrp))
        print("  Fit stddev: {:.3f} mag".format(best_stddev))
        print("  Current:    {:.3f} mag ({:s})".format(
            current_stddev, self.mag_band_string))
        print()
        print("  Config line:")
        print("  star_catalog_band_ratios: {:s}".format(config_str))
        print()

        # Diagnostic: show stars with largest magnitude difference
        mag_diff = np.abs(best_mags - current_mags)
        sort_idx = np.argsort(mag_diff)[::-1]
        n_excluded = sum(exclude_list)
        print("  Excluded: {:d} (saturated/variable)".format(n_excluded))
        print()
        print("  Top 10 stars by |current - best| magnitude difference:")
        print("  {:>6s}  {:>6s}  {:>6s}  {:>6s}  {:>6s}  {:>7s}  {:>5s}".format(
            "curr", "G", "BP", "RP", "best", "diff", "excl"))
        for i in sort_idx[:10]:
            excl_str = "  *" if exclude_list[i] else ""
            print("  {:6.2f}  {:6.2f}  {:6.2f}  {:6.2f}  {:6.2f}  {:+7.3f}{:s}".format(
                current_mags[i], g_mags[i], bp_mags[i], rp_mags[i], best_mags[i],
                best_mags[i] - current_mags[i], excl_str))

        print("=" * 60)
        print()

        # Vignetting vs extinction interaction: 2D sweep to show how the optimal
        # extinction scale changes as a function of fixed vignetting coefficient.
        # This reveals the degeneracy between the two corrections.
        current_ext_scale = self.platepar.extinction_scale
        if abs(current_ext_scale) > 0.001:
            # Extract scale-independent per-star extinction delta
            ext_delta_arr = np.array(best_mags_ext) - best_mags
            raw_ext_delta = ext_delta_arr / current_ext_scale

            # Determine vignetting range: 0 to the free-fit value
            vig_max = best_params[1]  # vignetting from the free fit
            if vig_max < 0.0001:
                vig_max = 0.001  # minimum range if free fit gives ~0
            vig_steps = np.linspace(0, vig_max * 1.2, 15)
            ext_scales = np.arange(0, 2.05, 0.05)

            print("VIGNETTING vs EXTINCTION INTERACTION")
            print("=" * 60)
            print("  Extinction range: {:.2f} - {:.2f} mag".format(
                np.min(raw_ext_delta), np.max(raw_ext_delta)))
            print()
            print("  {:>10s}  {:>10s}  {:>10s}".format(
                "vig", "best_ext", "stddev"))
            print("  " + "-" * 34)

            best_overall_stddev = np.inf
            best_overall_vig = 0
            best_overall_ext = 0

            for vig_val in vig_steps:
                best_ext_stddev = np.inf
                best_ext_scale = 0

                for test_scale in ext_scales:
                    test_mags_local = (best_mags + test_scale * raw_ext_delta).tolist()
                    try:
                        _, stddev, _ = photometryFit(
                            px_intens_list, radius_list, test_mags_local,
                            fixed_vignetting=vig_val,
                            weights=weights, exclude_list=exclude_list)
                        if stddev < best_ext_stddev:
                            best_ext_stddev = stddev
                            best_ext_scale = test_scale
                    except Exception:
                        pass

                marker = ""
                if best_ext_stddev < best_overall_stddev:
                    best_overall_stddev = best_ext_stddev
                    best_overall_vig = vig_val
                    best_overall_ext = best_ext_scale

                print("  {:10.6f}  {:10.2f}  {:10.4f}".format(
                    vig_val, best_ext_scale, best_ext_stddev))

            print("  " + "-" * 34)
            print("  Best: vig={:.6f}, ext={:.2f}, stddev={:.4f}".format(
                best_overall_vig, best_overall_ext, best_overall_stddev))
            print("  Free fit:  vig={:.6f}, ext={:.2f}, stddev={:.4f}".format(
                best_params[1], current_ext_scale, best_stddev))
            print("=" * 60)
            print()

        # --- BVRI band ratio fit (optimizer) ---
        has_bvri_data = len(b_mags) >= 3
        bvri_fit_result = None  # Will hold (params, stddev, mags_ext, fit_params) if successful

        if not has_bvri_catalog:
            print("BVRI data not available in this catalog.")
            print()
        elif not has_bvri_data:
            print("BVRI: fewer than 3 stars with valid B/V/R/Ic ({:d} found), skipping.".format(
                len(b_mags)))
            print()
        else:
            b_mags_arr = np.array(b_mags)
            v_mags_arr = np.array(v_mags)
            r_mags_arr = np.array(r_mags)
            i_mags_arr = np.array(i_mags)
            bvri_idx = np.array(bvri_indices)

            b_flux = np.power(10, -0.4 * b_mags_arr)
            v_flux = np.power(10, -0.4 * v_mags_arr)
            r_flux = np.power(10, -0.4 * r_mags_arr)
            i_flux = np.power(10, -0.4 * i_mags_arr)

            # Build BVRI-specific parallel arrays (subset of the main lists)
            px_intens_list_bvri = [px_intens_list[j] for j in bvri_idx]
            radius_list_bvri = [radius_list[j] for j in bvri_idx]
            catalog_ra_bvri = [catalog_ra[j] for j in bvri_idx]
            catalog_dec_bvri = [catalog_dec[j] for j in bvri_idx]
            weights_bvri = np.array([weights[j] for j in bvri_idx])
            exclude_list_bvri = [exclude_list[j] for j in bvri_idx]

            def bvri_objective(params):
                rB, rV, rR = params
                rI = 1.0 - rB - rV - rR
                if rB < 0 or rV < 0 or rR < 0 or rI < 0:
                    return 1e6
                total_flux = rB*b_flux + rV*v_flux + rR*r_flux + rI*i_flux
                total_flux = np.maximum(total_flux, 1e-30)
                test_mags = -2.5 * np.log10(total_flux)
                test_mags_ext = extinctionCorrectionTrueToApparent(
                    test_mags.tolist(), list(catalog_ra_bvri), list(catalog_dec_bvri),
                    jd, self.platepar)
                try:
                    _, stddev, _ = photometryFit(
                        px_intens_list_bvri, radius_list_bvri, test_mags_ext,
                        fixed_vignetting=fixed_vignetting,
                        weights=weights_bvri, exclude_list=exclude_list_bvri)
                    return stddev
                except Exception:
                    return 1e6

            # Multiple starting points to avoid local minima
            starts = [
                (0.00, 1.00, 0.00),  # pure V
                (0.25, 0.25, 0.25),  # equal BVR (I=0.25)
                (0.00, 0.00, 1.00),  # pure R
                (0.15, 0.30, 0.25),  # default Sony BVRI
            ]
            best_bvri_result = None
            for x0 in starts:
                res = scipy.optimize.minimize(bvri_objective, x0, method='Nelder-Mead',
                                              options={'xatol': 0.01, 'fatol': 0.001})
                if best_bvri_result is None or res.fun < best_bvri_result.fun:
                    best_bvri_result = res

            best_rb, best_rv, best_rr = best_bvri_result.x
            best_ri = 1.0 - best_rb - best_rv - best_rr
            # Clamp negatives from float noise
            best_rb, best_rv, best_rr, best_ri = [max(0, x) for x in [best_rb, best_rv, best_rr, best_ri]]

            # Compute the full photometry fit with the best BVRI ratio
            bvri_total_flux = best_rb*b_flux + best_rv*v_flux + best_rr*r_flux + best_ri*i_flux
            bvri_best_mags = -2.5 * np.log10(np.maximum(bvri_total_flux, 1e-30))
            bvri_best_mags_ext = extinctionCorrectionTrueToApparent(
                bvri_best_mags.tolist(), list(catalog_ra_bvri), list(catalog_dec_bvri),
                jd, self.platepar)
            try:
                bvri_fit_params, _, bvri_resids = photometryFit(
                    px_intens_list_bvri, radius_list_bvri, bvri_best_mags_ext,
                    fixed_vignetting=fixed_vignetting,
                    weights=weights_bvri, exclude_list=exclude_list_bvri)
                bvri_fit_result = (best_bvri_result.x, best_bvri_result.fun,
                                   bvri_best_mags_ext, bvri_fit_params)
            except Exception:
                bvri_fit_result = None

            # Compute stddev for the current/default BVRI ratios for comparison
            # Use config BVRI ratios if set, otherwise fall back to Sony CMOS default
            cur_bvri = self.config.star_catalog_band_ratios  # [B, V, R, Ic, G, BP, RP]
            cur_rb, cur_rv, cur_rr, cur_ri = cur_bvri[0], cur_bvri[1], cur_bvri[2], cur_bvri[3]
            cur_bvri_sum = cur_rb + cur_rv + cur_rr + cur_ri
            if cur_bvri_sum == 0:
                # Fall back to Sony CMOS default
                cur_rb, cur_rv, cur_rr, cur_ri = 0.15, 0.30, 0.25, 0.30
                cur_bvri_sum = 1.0
                cur_bvri_label = "Sony default"
            else:
                cur_bvri_label = "config"
            # Normalize to sum=1 for fair comparison
            cur_rb_n = cur_rb/cur_bvri_sum
            cur_rv_n = cur_rv/cur_bvri_sum
            cur_rr_n = cur_rr/cur_bvri_sum
            cur_ri_n = cur_ri/cur_bvri_sum
            cur_bvri_flux = cur_rb_n*b_flux + cur_rv_n*v_flux + cur_rr_n*r_flux + cur_ri_n*i_flux
            cur_bvri_mags = -2.5 * np.log10(np.maximum(cur_bvri_flux, 1e-30))
            cur_bvri_mags_ext = extinctionCorrectionTrueToApparent(
                cur_bvri_mags.tolist(), list(catalog_ra_bvri), list(catalog_dec_bvri),
                jd, self.platepar)
            try:
                _, cur_bvri_stddev, _ = photometryFit(
                    px_intens_list_bvri, radius_list_bvri, cur_bvri_mags_ext,
                    fixed_vignetting=fixed_vignetting,
                    weights=weights_bvri, exclude_list=exclude_list_bvri)
            except Exception:
                cur_bvri_stddev = np.inf
            cur_bvri_str = "{:.2f}B+{:.2f}V+{:.2f}R+{:.2f}Ic ({:s})".format(
                cur_rb_n, cur_rv_n, cur_rr_n, cur_ri_n, cur_bvri_label)

            # Print BVRI results
            bvri_config_str = "{:.2f},{:.2f},{:.2f},{:.2f},0.00,0.00,0.00".format(
                best_rb, best_rv, best_rr, best_ri)
            print()
            print("=" * 60)
            print("B:V:R:I BAND RATIO FIT")
            print("=" * 60)
            print("  Stars used: {:d}".format(
                sum(1 for e in exclude_list_bvri if not e)))
            print("  Best ratio: {:.2f} B + {:.2f} V + {:.2f} R + {:.2f} Ic".format(
                best_rb, best_rv, best_rr, best_ri))
            print("  Fit stddev: {:.3f} mag".format(best_bvri_result.fun))
            print("  Current:    {:.3f} mag ({:s})".format(
                cur_bvri_stddev, cur_bvri_str))
            print()
            print("  Config line:")
            print("  star_catalog_band_ratios: {:s}".format(bvri_config_str))
            print("=" * 60)
            print()

        ### Comparison plot ###
        exclude_arr = np.array(exclude_list, dtype=bool)
        px_arr = np.array(px_intens_list)
        radius_arr = np.array(radius_list)
        lsp_raw = np.log10(px_arr)

        # Compute vignetting-corrected LSP using the best-fit vignetting from each fit
        current_vig = current_params[1]
        best_vig = best_params[1]
        lsp_corr_current = np.log10(correctVignetting(px_arr, radius_arr, current_vig))
        lsp_corr_best = np.log10(correctVignetting(px_arr, radius_arr, best_vig))

        current_mags_ext_arr = np.array(current_mags_ext)
        best_mags_ext_arr = np.array(best_mags_ext)

        n_cols = 4 if bvri_fit_result is not None else 3
        fig = plt.figure(figsize=(4.5*n_cols, 5))
        gs_plot = gridspec.GridSpec(1, n_cols, width_ratios=[1]*n_cols)

        # --- Left panel: ternary heatmap as 2D G vs BP (RP = 1-G-BP) ---
        ax_heat = fig.add_subplot(gs_plot[0])
        n_grid = len(grid_vals)
        heatmap = np.full((n_grid, n_grid), np.nan)
        for (rg, rbp), stddev in grid_results.items():
            ig = int(round(rg / step))
            ibp = int(round(rbp / step))
            if 0 <= ig < n_grid and 0 <= ibp < n_grid:
                heatmap[ibp, ig] = stddev

        im = ax_heat.imshow(heatmap, origin='lower', aspect='auto',
                            extent=[0, 1, 0, 1], cmap='viridis_r')
        ax_heat.plot(best_rg, best_rbp, 'r*', markersize=15, zorder=5,
                     label="Best: {:.2f}G+{:.2f}BP+{:.2f}RP\n$\\sigma$={:.3f}".format(
                         best_rg, best_rbp, best_rrp, best_stddev))
        ax_heat.set_xlabel("G fraction")
        ax_heat.set_ylabel("BP fraction")
        ax_heat.set_title("G:BP:RP Stddev Map (RP = 1-G-BP)")
        ax_heat.legend(fontsize=7, loc='upper right')
        fig.colorbar(im, ax=ax_heat, label='stddev (mag)', shrink=0.8)

        # Compute shared axis limits for both photometry panels
        x_cur = -2.5 * lsp_corr_current
        x_best = -2.5 * lsp_corr_best
        x_min = min(np.min(x_cur), np.min(x_best)) - 1
        x_max = max(np.max(x_cur), np.max(x_best)) + 1
        y_min = min(np.min(current_mags_ext_arr), np.min(best_mags_ext_arr)) - 1
        y_max = max(np.max(current_mags_ext_arr), np.max(best_mags_ext_arr)) + 1

        # Fit line x range
        x_line = np.linspace(x_min, x_max, 10)

        # Helper to plot a photometry panel (matching the style of the main photometry plot)
        def plot_photom_panel(ax, cat_mags, lsp_raw, lsp_corr, fit_params, title, ylabel):
            incl = ~exclude_arr

            # Raw points (red)
            ax.scatter(-2.5*lsp_raw[incl], cat_mags[incl],
                       s=5, c='r', alpha=0.5, zorder=3, label="Raw")

            # Vignetting-corrected points (blue)
            ax.scatter(-2.5*lsp_corr[incl], cat_mags[incl],
                       s=5, c='b', alpha=0.5, zorder=3, label="Vig. corrected")

            # Excluded stars
            if np.any(exclude_arr):
                ax.scatter(-2.5*lsp_corr[exclude_arr], cat_mags[exclude_arr],
                           s=20, zorder=2, edgecolor='r', facecolor='none')

            # Fit line (at radius=0, i.e. no vignetting)
            photom_offset, vig_coeff = fit_params
            fit_info = "{:+.1f}*LSP + {:.2f}".format(-2.5, photom_offset) \
                     + "\nVig = {:.5f} rad/px".format(vig_coeff)
            ax.plot(x_line,
                    photomLine((10**(x_line/(-2.5)), np.zeros_like(x_line)), *fit_params),
                    'k--', alpha=0.5, label=fit_info)

            ax.legend(fontsize=7, loc='upper left')
            ax.set_xlabel("Uncalibrated magnitude")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.invert_xaxis()
            ax.invert_yaxis()
            ax.grid(True, alpha=0.3)

        # --- Center panel: current band ratios ---
        ax_cur = fig.add_subplot(gs_plot[1])
        plot_photom_panel(ax_cur, current_mags_ext_arr, lsp_raw, lsp_corr_current,
                          current_params,
                          "Current: $\\sigma$ = {:.3f} mag".format(current_stddev),
                          "Catalog mag ({:s})".format(self.mag_band_string))

        # --- Right panel: best G:BP:RP ---
        ax_best = fig.add_subplot(gs_plot[2])
        plot_photom_panel(ax_best, best_mags_ext_arr, lsp_raw, lsp_corr_best,
                          best_params,
                          "Best: $\\sigma$ = {:.3f} mag".format(best_stddev),
                          "Catalog mag ({:.0f}G+{:.0f}BP+{:.0f}RP)".format(
                              best_rg*100, best_rbp*100, best_rrp*100))

        # --- BVRI panel (if available) ---
        if bvri_fit_result is not None:
            bvri_params_opt, bvri_stddev_opt, bvri_mags_ext, bvri_fit_params_phot = bvri_fit_result
            bvri_rb, bvri_rv, bvri_rr = bvri_params_opt
            bvri_ri = max(0, 1.0 - bvri_rb - bvri_rv - bvri_rr)

            # Build BVRI-subset arrays for plotting
            bvri_idx = np.array(bvri_indices)
            bvri_px_arr = np.array([px_intens_list[j] for j in bvri_idx])
            bvri_radius_arr = np.array([radius_list[j] for j in bvri_idx])
            bvri_exclude_arr = np.array([exclude_list[j] for j in bvri_idx], dtype=bool)
            bvri_mags_ext_arr = np.array(bvri_mags_ext)

            bvri_lsp_raw = np.log10(bvri_px_arr)
            bvri_vig = bvri_fit_params_phot[1]
            bvri_lsp_corr = np.log10(correctVignetting(bvri_px_arr, bvri_radius_arr, bvri_vig))

            ax_bvri = fig.add_subplot(gs_plot[3])
            incl_bvri = ~bvri_exclude_arr

            ax_bvri.scatter(-2.5*bvri_lsp_raw[incl_bvri], bvri_mags_ext_arr[incl_bvri],
                            s=5, c='r', alpha=0.5, zorder=3, label="Raw")
            ax_bvri.scatter(-2.5*bvri_lsp_corr[incl_bvri], bvri_mags_ext_arr[incl_bvri],
                            s=5, c='b', alpha=0.5, zorder=3, label="Vig. corrected")
            if np.any(bvri_exclude_arr):
                ax_bvri.scatter(-2.5*bvri_lsp_corr[bvri_exclude_arr], bvri_mags_ext_arr[bvri_exclude_arr],
                                s=20, zorder=2, edgecolor='r', facecolor='none')

            photom_offset_bvri, vig_coeff_bvri = bvri_fit_params_phot
            fit_info_bvri = "{:+.1f}*LSP + {:.2f}".format(-2.5, photom_offset_bvri) \
                          + "\nVig = {:.5f} rad/px".format(vig_coeff_bvri)
            ax_bvri.plot(x_line,
                         photomLine((10**(x_line/(-2.5)), np.zeros_like(x_line)), *bvri_fit_params_phot),
                         'k--', alpha=0.5, label=fit_info_bvri)

            ax_bvri.legend(fontsize=7, loc='upper left')
            ax_bvri.set_xlabel("Uncalibrated magnitude")
            ax_bvri.set_ylabel("Catalog mag ({:.0f}B+{:.0f}V+{:.0f}R+{:.0f}Ic)".format(
                bvri_rb*100, bvri_rv*100, bvri_rr*100, bvri_ri*100))
            ax_bvri.set_title("BVRI: $\\sigma$ = {:.3f} mag".format(bvri_stddev_opt))
            ax_bvri.set_xlim(x_min, x_max)
            ax_bvri.set_ylim(y_min, y_max)
            ax_bvri.invert_xaxis()
            ax_bvri.invert_yaxis()
            ax_bvri.grid(True, alpha=0.3)

            suptitle_str = "G/BP/RP: {:s}  |  BVRI: {:s}".format(config_str, bvri_config_str)
        else:
            suptitle_str = "star_catalog_band_ratios: {:s}".format(config_str)

        fig.suptitle(suptitle_str, fontsize=10, fontweight='bold')
        fig.tight_layout()
        fig.show()


    def filterPhotometricOutliers(self, sigma_threshold=2.5):
        """
        Filter paired_stars by removing photometric outliers.

        Performs preliminary photometry and removes stars whose magnitude
        residuals exceed sigma_threshold standard deviations.

        Arguments:
            sigma_threshold: [float] Number of standard deviations for outlier detection.

        Returns:
            int: Number of stars removed.
        """
        if len(self.paired_stars) < 10:
            return 0

        # Collect magnitude residuals for non-saturated stars
        residuals = []
        valid_indices = []
        ra_list = []
        dec_list = []

        for i, (x, y, fwhm, intens_acc, obj, snr, saturated, auto) in enumerate(
                self.paired_stars.paired_stars):

            # Skip saturated stars
            if saturated:
                continue

            # Skip geo points (only process catalog stars)
            if hasattr(obj, 'pick_type') and obj.pick_type == "geopoint":
                continue

            ra, dec, cat_mag = obj.coords()

            # Skip invalid intensities
            if intens_acc <= 0 or np.isnan(intens_acc) or np.isinf(intens_acc):
                continue

            # Compute instrumental magnitude
            inst_mag = -2.5 * np.log10(intens_acc)

            # Store for extinction correction
            residuals.append((cat_mag, inst_mag))
            valid_indices.append(i)
            ra_list.append(ra)
            dec_list.append(dec)

        if len(residuals) < 5:
            return 0

        # Apply extinction correction to catalog magnitudes
        cat_mags = np.array([r[0] for r in residuals])
        inst_mags = np.array([r[1] for r in residuals])

        cat_mags_corrected = extinctionCorrectionTrueToApparent(
            cat_mags, ra_list, dec_list,
            date2JD(*self.img_handle.currentTime()),
            self.platepar)

        # Compute residuals (relative - offset cancels in sigma calc)
        mag_residuals = cat_mags_corrected - inst_mags

        # Sigma clipping
        median = np.median(mag_residuals)
        std = np.std(mag_residuals)

        if std < 0.01:  # Avoid division issues
            return 0

        # Find outliers
        outlier_mask = np.abs(mag_residuals - median) > sigma_threshold * std
        outlier_indices = set(valid_indices[i] for i, is_outlier
                              in enumerate(outlier_mask) if is_outlier)

        # Remove outliers from paired_stars
        if len(outlier_indices) > 0:
            new_paired_stars = PairedStars()
            for i, (x, y, fwhm, intens_acc, obj, snr, saturated, auto) in enumerate(
                    self.paired_stars.paired_stars):
                if i not in outlier_indices:
                    new_paired_stars.addPair(x, y, fwhm, intens_acc, obj, snr, saturated, auto)
            self.paired_stars = new_paired_stars

        removed_count = len(outlier_indices)
        if removed_count > 0:
            print(f"Removed {removed_count} photometric outliers (>{sigma_threshold} sigma)")

        return removed_count


    def filterPositionalOutliers(self, sigma_threshold=3.0, abs_floor_px=3.0):
        """
        Remove automatically matched pairs whose image position is far from the catalog
        projection.

        Run *after* a fit: re-projects each paired catalog star with the current platepar and drops
        pairs whose positional residual is a gross outlier - typically a wrong or duplicate match
        that survived NN/RANSAC and otherwise inflates the final RMSD. The threshold is robust
        (median + sigma*MAD) and floored at abs_floor_px so a tight fit is never over-clipped.

        Only automatically matched pairs are candidates. A hand-picked pair is a deliberate
        statement about where a star is, so removing it silently would be a worse failure than
        the RMSD it costs - the user gets no signal that their pick was discarded. Hand-picked
        pairs still count toward the robust threshold, so they inform the clip without being
        subject to it.

        Arguments:
            sigma_threshold: [float] Robust-sigma multiplier for outlier detection.
            abs_floor_px: [float] Minimum residual (px) to consider an outlier, protecting tight fits.

        Returns:
            int: Number of stars removed.
        """
        if len(self.paired_stars) < 15:
            return 0

        img_coords = np.array(self.paired_stars.imageCoords())
        catalog_stars = np.array(self.paired_stars.skyCoords())
        if len(catalog_stars) == 0:
            return 0

        jd = date2JD(*self.img_handle.currentTime())
        cat_x, cat_y, _ = getCatalogStarsImagePositions(catalog_stars, jd, self.platepar)

        errs = np.hypot(img_coords[:, 0] - cat_x, img_coords[:, 1] - cat_y)

        # Robust threshold (MAD-based), floored so a clean fit isn't trimmed
        med = np.median(errs)
        mad = np.median(np.abs(errs - med))
        robust_std = 1.4826*mad
        thresh = max(abs_floor_px, med + sigma_threshold*robust_std)

        auto_flags = np.array(self.paired_stars.autoFlags(), dtype=bool)
        outlier_indices = set(np.where((errs > thresh) & auto_flags)[0].tolist())

        if len(outlier_indices) > 0:
            new_paired_stars = PairedStars()
            for i, (x, y, fwhm, intens_acc, obj, snr, saturated, auto) in enumerate(
                    self.paired_stars.paired_stars):
                if i not in outlier_indices:
                    new_paired_stars.addPair(x, y, fwhm, intens_acc, obj, snr, saturated, auto)
            self.paired_stars = new_paired_stars

        removed_count = len(outlier_indices)
        if removed_count > 0:
            print("Removed {} positional outliers (>{:.1f} px)".format(removed_count, thresh))

        # A hand-picked pair beyond the threshold is kept, but say so - a large residual on a
        # pick is usually a mis-click, and it is the user's call whether to redo it
        n_kept_manual = int(np.sum((errs > thresh) & ~auto_flags))
        if n_kept_manual > 0:
            print("Kept {} hand-picked pair(s) beyond {:.1f} px - check them if the RMSD "
                  "looks high".format(n_kept_manual, thresh))

        return removed_count


    def filterBlendedStars(self, fwhm_mult=DEFAULT_BLEND_FWHM_MULT, mag_margin=0.3, pull_px=None):
        """
        Filter paired_stars by removing likely blended stars.

        A star is considered blended if there are other catalog stars (brighter
        than lim_mag + mag_margin) within fwhm_mult * FWHM pixels of the star.

        Arguments:
            fwhm_mult: [float] Multiplier of the star's FWHM for blend detection radius.
            mag_margin: [float] Margin above limiting magnitude for catalog stars to consider.

        Returns:
            int: Number of stars removed.
        """

        # Check the neighbourhood against a catalog DEEPER than the display: the detector's
        # centroids are pulled by neighbours the display catalog cannot even see (the
        # cross-frame validation uses the same +1.5 mag convention). Cached per LM.
        # The margin alone never pulls in the full GMN catalog; it does when the night's detections show a
        #   deep station
        deep_lm = StarCatalog.automaticCatalogLimMag(self.config, self.cat_lim_mag + 1.5,
                                                     detected_lim_mag=self.detectedStarsLimMag())
        cached = getattr(self, '_blend_catalog_cache', None)
        if (cached is not None) and abs(cached[0] - deep_lm) < 0.01:
            catalog_for_blend = cached[1]
        else:
            try:
                years_from_J2000 = (self.img_handle.beginning_datetime
                    - datetime.datetime(2000, 1, 1, 12, 0, 0)).days/365.25
                catalog_for_blend = StarCatalog.readStarCatalog(
                    self.config.star_catalog_path, self.config.star_catalog_file,
                    years_from_J2000=years_from_J2000, lim_mag=deep_lm,
                    mag_band_ratios=self.config.star_catalog_band_ratios)[0]
                self._blend_catalog_cache = (deep_lm, catalog_for_blend)
            except Exception:
                # Fall back to the display catalog if the deep load fails
                catalog_for_blend = getattr(self, 'catalog_stars', None)
                if catalog_for_blend is None:
                    return 0

        jd = date2JD(*self.img_handle.currentFrameTime())

        self.paired_stars, removed_count = filterBlendedStars(
            self.paired_stars,
            catalog_for_blend,
            self.platepar,
            jd,
            deep_lm,
            fwhm_mult=fwhm_mult,
            mag_margin=mag_margin,
            pull_px=pull_px,
            verbose=True
        )

        return removed_count

    def balanceCatalogMagnitude(self):
        """
        Balance catalog magnitude limit to have ~2x more catalog stars than detected stars.

        This improves NN matching by ensuring a good ratio between detected and catalog stars.
        Updates self.cat_lim_mag and reloads catalog_stars if needed.

        Returns:
            bool: True if balancing was performed, False otherwise.
        """
        # Get current FF file name
        ff_name_c = convertFRNameToFF(self.img_handle.name())

        # Get detected stars count
        n_detected = 0
        if self.star_detection_override_enabled and ff_name_c in self.star_detection_override_data:
            n_detected = len(self.star_detection_override_data[ff_name_c])
        elif ff_name_c in self.calstars:
            n_detected = len(self.calstars[ff_name_c])

        if n_detected < 10:
            return False

        # Compute JD for projection
        jd = date2JD(*self.img_handle.currentTime())

        # Get current catalog stars in FOV
        _, catalog_stars_extended = self.filterCatalogStarsInsideFOV(self.catalog_stars)

        # Project to image and count stars strictly inside FOV
        catalog_x, catalog_y, _ = getCatalogStarsImagePositions(
            catalog_stars_extended, jd, self.platepar)
        in_fov = (catalog_x >= 0) & (catalog_x < self.platepar.X_res) & \
                 (catalog_y >= 0) & (catalog_y < self.platepar.Y_res)
        n_catalog = np.sum(in_fov)

        # Target: 1.5x to 2.5x detected stars
        target_min = int(n_detected * 1.5)
        target_max = int(n_detected * 2.5)

        if target_min <= n_catalog <= target_max:
            # Already in range
            print("Catalog balance OK: {} catalog stars for {} detected (target {}-{})".format(
                n_catalog, n_detected, target_min, target_max))
            return False

        print()
        print("Balancing catalog stars ({:d}) to match detected stars ({:d})...".format(
            n_catalog, n_detected))
        print("  Target range: {:d} - {:d} catalog stars".format(target_min, target_max))

        # Binary search for optimal magnitude limit
        # Use actual current limit, not config default (user may have adjusted with +/-)
        original_mag_limit = self.cat_lim_mag
        current_mag_limit = original_mag_limit
        mag_low = 3.0

        # Don't search into the full GMN catalog unless the detected stars show a deep station, or the
        #   user already went there by hand
        mag_high = max(StarCatalog.automaticCatalogLimMag(self.config, 12.0,
                                                          detected_lim_mag=self.detectedStarsLimMag()),
                       original_mag_limit)
        best_mag_limit = current_mag_limit
        best_n_catalog = n_catalog

        for iteration in range(10):  # Max 10 iterations
            if n_catalog < target_min:
                # Need more catalog stars - increase mag limit
                mag_low = current_mag_limit
                current_mag_limit = (current_mag_limit + mag_high) / 2.0
            elif n_catalog > target_max:
                # Too many catalog stars - decrease mag limit
                mag_high = current_mag_limit
                current_mag_limit = (mag_low + current_mag_limit) / 2.0
            else:
                # In range, done
                break

            # Reload catalog with new limit
            old_cat_lim_mag = self.cat_lim_mag
            self.cat_lim_mag = current_mag_limit
            temp_catalog = self.loadCatalogStars(current_mag_limit)
            _, temp_catalog_fov = self.filterCatalogStarsInsideFOV(temp_catalog)
            self.cat_lim_mag = old_cat_lim_mag  # Restore temporarily

            # Project and filter to strict FOV
            temp_x, temp_y, _ = getCatalogStarsImagePositions(temp_catalog_fov, jd, self.platepar)
            in_fov = (temp_x >= 0) & (temp_x < self.platepar.X_res) & \
                     (temp_y >= 0) & (temp_y < self.platepar.Y_res)
            n_catalog = np.sum(in_fov)

            print("    Iter {:d}: mag_limit={:.2f}, catalog_in_fov={:d}".format(
                iteration + 1, current_mag_limit, n_catalog))

            if target_min <= n_catalog <= target_max:
                best_mag_limit = current_mag_limit
                best_n_catalog = n_catalog
                print("    -> In target range, done")
                break

            # Track best result so far
            if abs(n_catalog - (target_min + target_max)/2) < abs(best_n_catalog - (target_min + target_max)/2):
                best_mag_limit = current_mag_limit
                best_n_catalog = n_catalog

        # Apply best magnitude limit found
        if best_mag_limit != original_mag_limit:
            print("  Adjusted catalog mag limit: {:.1f} -> {:.1f}".format(
                original_mag_limit, best_mag_limit))

            # Permanently update cat_lim_mag and reload catalog
            self.cat_lim_mag = best_mag_limit
            self.config.catalog_mag_limit = best_mag_limit  # Update config so alignPlatepar sees it
            self.catalog_stars = self.loadCatalogStars(best_mag_limit)

            # Update GUI to show the balanced magnitude limit
            self.updateLeftLabels()
            self.tab.settings.updateLimMag()

            return True
        else:
            print("  Could not reach target range (best: {:d} stars at mag_limit={:.1f})".format(
                best_n_catalog, best_mag_limit))
            return False


    def changeDistortionType(self):
        """ Change the distortion type. """

        dist_type = self.platepar.distortion_type_list[self.dist_type_index]
        self.platepar.setDistortionType(dist_type)
        self.updateDistortion()

        # Indicate that the platepar has been reset
        self.first_platepar_fit = True

        print("Distortion model changed to: {:s}".format(dist_type))


    def resetDistortion(self):
        """ Reset distortion parameters to default values. """

        self.platepar.resetDistortionParameters()
        self.onFitParametersChanged()
        self.updateFitResiduals()
        self.tab.param_manager.updatePlatepar()

        self.first_platepar_fit = True



    def nextImg(self, n=1, interactive=False):
        """
        Increments the image index by value n. n=1 will go to next image and n=-1
        will go to the previous. In manualreduction, nextImg will not change chunks
        but will change frames, and n can be any integer and the frame will increment
        by that much.

        Arguments:
            n [int]: The number of images to go forward or backward

        Keyword arguments:
            interactive [bool]: The image is being changed from the navigation slider, and more changes
                are likely to follow right away. The slow overlays (solar system ephemerides, satellite
                tracks) are left for finishSliderNavigation, which runs when the slider settles.

        """

        self._nav_interactive = interactive

        try:
            self._nextImg(n)

        finally:
            self._nav_interactive = False

        # Compute what was skipped once the slider stops moving
        if interactive and (self.mode == 'skyfit'):
            self._nav_settle_pending = True
            self._nav_settle_timer.start()


    def _nextImg(self, n):
        """ Does the work of nextImg. """

        if self.mode == 'skyfit':

            # Don't allow image change while in star picking mode
            if self.star_pick_mode:
                qmessagebox(title='Star picking mode', \
                            message='You cannot cycle through images while in star picking mode!',
                            message_type="warning")

                return None

            # don't change images if there's no image to change to
            if (self.img.img_handle.input_type == 'dfn') and (self.img.img_handle.total_images == 1):
                return None

            if n > 0:
                for _ in range(n):
                    self.img.nextChunk()

            elif n < 0:
                for _ in range(abs(n)):
                    self.img.prevChunk()

            self.img_zoom.loadImage(self.mode, self.img_type_flag)
            self.img.loadImage(self.mode, self.img_type_flag)

            # remove markers
            self.calstar_markers.setData(pos=[])
            self.calstar_markers2.setData(pos=[])
            for markers in self.hotpixel_marker_items:
                markers.setData(pos=[])
            self.cat_star_markers.setData(pos=[])
            self.cat_star_markers2.setData(pos=[])
            self.pick_marker.setData(pos=[])

            # Reset paired stars
            self.pick_list = {}
            self.paired_stars = PairedStars()
            self.residuals = None

            # Clear residual overlay from previous image
            self.updateFitResiduals()
            self.residual_text.clear()

            # Hint if this image has saved matched pairs available to load
            self.pairsHint()

            # Clear satellite tracks when image changes (they're time-specific)
            self.clearSatelliteTracks()

            # Automatically recompute if both auto-compute and satellite display are enabled. Left for
            #   when the slider settles while it is being dragged.
            if not self._nav_interactive:
                self.autoComputeSatelliteTracks()

            self.drawPhotometryColoring()

            self.updateStars()

        # Manual reduction mode
        else:


            # For DFN or single images, only allow changing frames to +1 from the highest, and -1 from the 
            #   lowest frame number
            if (self.img.img_handle.input_type == 'dfn') or \
                ((self.img.img_handle.input_type == 'images') and self.img.img_handle.single_image_mode):

                change_allowed = True

                # If the pick list is empty, don't allow changing the frame
                if not len(self.pick_list):
                    change_allowed = False

                else:

                    # Get a range of frames
                    max_frame = max(self.pick_list.keys())
                    min_frame = min(self.pick_list.keys())
                    next_frame = self.img.getFrame() + n

                    # Only allow changing frames to adjacent ones to the max/min
                    if (next_frame < (min_frame - 1)) or (next_frame > (max_frame + 1)):
                        change_allowed = False


                if not change_allowed:

                    qmessagebox(title='Frame counter error',
                                message="The frame number on DFN images cannot be advanced if a pick was not made!",
                                message_type="info")

                    return None


            self.computeIntensitySum()

                
            # Change shown frame either by one or more
            if n == 1:
                self.img.nextFrame()
            else:
                self.img.setFrame(self.img.getFrame() + n)

            self.img_zoom.loadImage(self.mode, self.img_type_flag)
            self.img.loadImage(self.mode, self.img_type_flag)

            self.updatePicks()
            self.updateStars(only_update_catalog=True)
            self.drawPhotometryColoring()
            self.showFRBox()



        self.updateLeftLabels()
        self.updateImageNavigationDisplay()


    def showFRBox(self):
        """ On manual reduction, call this and a red rectangle will be drawn around the FR cutout """

        if self.img.img_handle.name().startswith('FR'):

            fr = self.img_handle.loadChunk()

            # Show the red box around the FR cutout if the current frame is within the frame range of the
            #   current line in the FR file
            if fr.t[self.img_handle.current_line][0] <= self.img.getFrame() \
                <= fr.t[self.img_handle.current_line][-1]:

                fr_no = self.img.getFrame() - fr.t[self.img_handle.current_line][0]
                
                x = int(fr.xc[self.img_handle.current_line][fr_no] - \
                        fr.size[self.img_handle.current_line][fr_no]/2)

                y = int(fr.yc[self.img_handle.current_line][fr_no] - \
                        fr.size[self.img_handle.current_line][fr_no]/2)

                h = fr.size[self.img_handle.current_line][fr_no]

                self.fr_box.setRect(x, y, h, h)
                self.fr_box.show()

            else:
                self.fr_box.hide()


    def autoComputeSatelliteTracks(self):
        """ Recompute the satellite tracks for the shown image, if they are shown and set to follow it. """

        if self.show_sattracks and self.auto_compute_sattracks and SKYFIELD_AVAILABLE:

            # Show computing status text (centered on image)
            self.sat_computing_text.setPos(self.platepar.X_res/2, self.platepar.Y_res/2)
            self.sat_computing_text.show()

            # Force GUI update to show the text before blocking computation
            QtWidgets.QApplication.processEvents()

            # Load satellite tracks (this takes time)
            self.loadSatelliteTracks()

            # Hide computing status text
            self.sat_computing_text.hide()


    def onNavigationSliderChanged(self, value):
        """ Take note of the position the navigation slider was moved to, and show it once the events
            already waiting were handled.

        A drag emits a value for every position the handle passes. Showing an image takes much longer
        than the mouse takes to move on, so showing every value would leave the window frozen until the
        whole backlog was worked through. Only the latest value is kept instead: the positions that
        were passed in the meantime are skipped.

        Arguments:
            value: [int] Slider value: image number (1-indexed), or the frame number in manual reduction.
        """

        self._nav_target = value

        if not self._nav_timer.isActive():
            self._nav_timer.start()


    def navigateToSliderTarget(self):
        """ Show the image the navigation slider was last moved to. """

        # An image change is already under way: it comes back here when it is done
        if self._nav_busy or (self._nav_loading is not None) or (self._nav_target is None):
            return

        if not self.hasData():
            self._nav_target = None
            return

        target = self._nav_target
        img_handle = self.img_handle

        # Read FF files that are not in the cache on a background thread, so the window keeps responding
        #   (and the slider keeps following the mouse) while the disk is being read. The image cannot be
        #   changed while picking stars, so there is nothing to read then: nextImg says so instead.
        if (self.mode == 'skyfit') and (not self.star_pick_mode) and hasattr(img_handle, 'ff_list') \
            and hasattr(img_handle, '_cacheStore') and (1 <= target <= len(img_handle.ff_list)):

            file_name = img_handle.ff_list[target - 1]

            if validFFName(file_name) and (img_handle.cache.get(file_name) is None):

                self._nav_loading = file_name
                dir_path = img_handle.dir_path
                read_signal = self._nav_read_signal

                def readImage():

                    try:
                        ff = readFF(dir_path, file_name)

                    except Exception:
                        ff = None

                    read_signal.loaded.emit(img_handle, file_name, ff)

                threading.Thread(target=readImage, daemon=True).start()

                return

        self.showSliderTarget(target)


    def onNavigationImageRead(self, img_handle, file_name, ff):
        """ Show an FF file that was read in the background for the navigation slider.

        Arguments:
            img_handle: [InputType] Image handle the file was read for.
            file_name: [str] Name of the FF file.
            ff: [FFStruct] The loaded file, None if it could not be read.
        """

        if file_name != self._nav_loading:
            return

        self._nav_loading = None

        # Another data set was opened in the meantime
        if (img_handle is not self.img_handle) or (file_name not in img_handle.ff_list):
            self._nav_target = None
            return

        if ff is not None:
            img_handle._cacheStore(file_name, ff)

        # The file is shown even if the slider has moved on since the read began, or nothing would be
        #   shown for as long as the slider keeps moving. showSliderTarget then goes on to the position
        #   the slider is at by now.
        self.showSliderTarget(img_handle.ff_list.index(file_name) + 1)


    def showSliderTarget(self, target):
        """ Show the image at the given navigation slider value, then go on to the value the slider was
            moved to in the meantime, if any.

        Arguments:
            target: [int] Slider value: image number (1-indexed), or the frame number in manual reduction.
        """

        self._nav_busy = True

        try:
            self.jumpToImage(target, interactive=True)

        finally:
            self._nav_busy = False

            # The slider moved on while the image was being shown
            if (self._nav_target is not None) and (self._nav_target != target):
                self._nav_timer.start()

            # The slider is where the image is, or the image could not be changed: put the handle on
            #   the image that is shown
            else:
                self._nav_target = None
                self.updateImageNavigationDisplay()


    def stepImage(self, n, auto_repeat=False):
        """ Step n images forward or back from the keyboard. FF files are changed the way the navigation
            slider changes them: read in the background, with the slow overlays computed once the
            stepping stops. Everything else goes straight to nextImg.

        Arguments:
            n: [int] Number of images (frames in manual reduction) to step by, negative to step back.

        Keyword arguments:
            auto_repeat: [bool] The step comes from a key that is being held down. Such a step is dropped
                while the previous one is still being shown, so that holding the key goes through the
                images as fast as they can be shown, shows each of them, and stops where the key is
                released. Separate key presses are never dropped: they add up.
        """

        img_handle = self.img_handle

        if (self.mode != 'skyfit') or self.star_pick_mode or (not hasattr(img_handle, 'ff_list')) \
            or (not hasattr(img_handle, '_cacheStore')):

            self.nextImg(n=n)
            return

        pending = self._nav_busy or (self._nav_loading is not None) or (self._nav_target is not None)

        if auto_repeat and pending:
            return

        # Step from where the previous steps are headed, if they were not shown yet
        if self._nav_target is not None:
            position = self._nav_target
        else:
            position = img_handle.current_ff_index + 1

        # Wrap around the ends, as nextImg does
        target = (position - 1 + n)%len(img_handle.ff_list) + 1

        self.image_navigation_slider.blockSignals(True)
        self.image_navigation_slider.setValue(target)
        self.image_navigation_slider.blockSignals(False)

        self.onNavigationSliderChanged(target)


    def finishSliderNavigation(self):
        """ Compute the overlays which were skipped while the navigation slider was moving. """

        if not self._nav_settle_pending:
            return

        # Still moving
        if self._nav_busy or (self._nav_loading is not None) or (self._nav_target is not None):
            self._nav_settle_timer.start()
            return

        self._nav_settle_pending = False

        if (not self.hasData()) or (self.mode != 'skyfit'):
            return

        self.updatePlanets()
        self.autoComputeSatelliteTracks()


    def navigationImages(self):
        """ The images which the navigation slider goes through in SkyFit.

        Return:
            (total, index): [tuple of ints] Number of images and index of the current one (from 0). None
                if the input is not a series of separate images.
        """

        img_handle = self.img_handle

        # FF files in a folder
        if hasattr(img_handle, 'ff_list'):
            return len(img_handle.ff_list), img_handle.current_ff_index

        # Frames saved by RMS, one image per file
        if getattr(img_handle, 'rms_frames_mode', False):
            return img_handle.total_fr_chunks, img_handle.current_frame_chunk

        return None


    def jumpToImage(self, image_num, interactive=False):
        """ Jump directly to a specific image number (1-indexed), or to a frame in manual reduction.

        Arguments:
            image_num: [int] Target image number (1-indexed, 1 to total_images), or the frame number in
                manual reduction.

        Keyword arguments:
            interactive: [bool] The jump comes from the navigation slider (see nextImg).
        """
        # In manual reduction the slider moves through the frames
        if self.mode == 'manualreduction':
            delta = image_num - self.img.getFrame()
            if delta != 0:
                self.nextImg(n=delta, interactive=interactive)
            return

        # Only works in skyfit mode with multiple images
        if self.mode != 'skyfit':
            return

        # Check if the input is a series of images
        images = self.navigationImages()
        if images is None:
            return

        # Convert 1-indexed UI to 0-indexed internal
        target_index = image_num - 1
        current_index = images[1]

        # Calculate delta and navigate
        delta = target_index - current_index
        if delta != 0:
            self.nextImg(n=delta, interactive=interactive)


    def updateImageNavigationDisplay(self):
        """ Update the image navigation slider and label to show current position. """

        if not self.hasData():
            return

        # In manual reduction the slider moves through the frames. DFN and single images only allow moving
        #   next to the picks, so they get no slider. The frame number is already on the floating info
        #   panel (updateLeftLabels), so the label next to the slider is not needed here.
        if self.mode == 'manualreduction':

            show = not ((self.img_handle.input_type == 'dfn')
                or ((self.img_handle.input_type == 'images') and self.img_handle.single_image_mode))

            self.image_navigation_slider.setVisible(show)
            self.image_navigation_label.hide()

            if show:
                last_frame = self.img_handle.total_frames - 1

                self.image_navigation_slider.blockSignals(True)
                self.image_navigation_slider.setRange(0, last_frame)
                if self._nav_target is None:
                    self.image_navigation_slider.setValue(self.img.getFrame())
                self.image_navigation_slider.blockSignals(False)

            return

        # Only update if the input is a series of images
        images = self.navigationImages()
        if images is None:
            self.image_navigation_slider.hide()
            self.image_navigation_label.hide()
            return

        # Show slider for multi-image inputs
        self.image_navigation_slider.show()
        self.image_navigation_label.show()

        # Update bounds and current value
        total_images, current_index = images

        # The handle is left alone while the slider is ahead of the image that is shown, or it would be
        #   pulled back from under the mouse
        self.image_navigation_slider.blockSignals(True)
        self.image_navigation_slider.setRange(1, total_images)
        if self._nav_target is None:
            self.image_navigation_slider.setValue(current_index + 1)  # 1-indexed display
        self.image_navigation_slider.blockSignals(False)

        # Update label text
        self.setNavigationLabel('Image', current_index + 1, total_images)


    def setNavigationLabel(self, name, current, last):
        """ Set the navigation label, keeping the width of its longest text so the slider does not move. """

        label = self.image_navigation_label

        label.setText(f'{name}: {last} / {last}')
        label.setMinimumWidth(label.sizeHint().width())

        label.setText(f'{name}: {current} / {last}')


    def saveState(self):
        """
        Saves the state of the object to a file so that when loading, it will appear the same as before.

        Can be loaded by calling:
        python -m RMS.Astrometry.SkyFit2 PATH/skyFit2_latest.state --config .
        """

        # This is pretty thrown together. It's to get around an error where pyqt widgets can't be saved to a
        # pickle. If there's a better way to do this, go ahead.

        # Currently, any important variables should be initialized in the constructor (and cannot be classes
        # that inherit). Anything that can be generated for that information should be done in setupUI.

        to_remove = []

        dic = copy.copy(self.__dict__)
        # print('input path', dic['input_path'])
        for k, v in dic.items():

            if (v.__class__.__bases__[0] is not object) and (not isinstance(v, bool)) and \
                (not isinstance(v, float)):

                # Remove class that inherits from something
                to_remove.append(k)
                # print(k,v)

        for remove in to_remove:
            del dic[remove]

        # Explicitly remove pyqtgraph items that might not have been caught
        pyqtgraph_keys = [
            'sat_track_curves', 'sat_track_labels', 'sat_track_arrows', 'sat_markers',
            # TextItem objects
            'label1', 'star_pick_info',
            # TextItemList objects
            'planet_labels', 'residual_text', 'spectral_type_text_list',
            # Matplotlib objects
            'fig_astrometry', 'plot_highlight_artists'
        ]
        for key in pyqtgraph_keys:
            if key in dic:
                del dic[key]

        # Remove other PlotCurveItem objects which cannot be pickled
        # Generic scrubber for pyqtgraph/qt items
        # Cover every Qt binding pyqtgraph might have selected, not just PyQt5
        # threading covers the runInBackground worker handle kept for the window-close check
        unpicklable_modules = ('pyqtgraph', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6',
                               'RMS.Routines.CustomPyqtgraphClasses', 'matplotlib', 'threading')
        keys_to_remove = []
        for k, v in dic.items():

            # Check for direct objects
            if hasattr(v, '__class__') and hasattr(v.__class__, '__module__'):
                 if v.__class__.__module__.startswith(unpicklable_modules):
                      keys_to_remove.append(k)
                      continue

            # Check for lists of objects
            if isinstance(v, list) and v:
                 # Check first item in list (heuristic)
                 first = v[0]
                 if hasattr(first, '__class__') and hasattr(first.__class__, '__module__'):
                      if first.__class__.__module__.startswith(unpicklable_modules):
                          keys_to_remove.append(k)
                          continue
                          
            # Check for dicts of objects
            if isinstance(v, dict) and v:
                 # Check first value in dict (heuristic)
                 first = next(iter(v.values()))
                 if hasattr(first, '__class__') and hasattr(first.__class__, '__module__'):
                      if first.__class__.__module__.startswith(unpicklable_modules):
                          keys_to_remove.append(k)
                          continue

        for k in keys_to_remove:
            if k in dic:
                del dic[k]


        # Save the FF file name if the input type is FF
        if self.img_handle.input_type == 'ff':
            dic['ff_file'] = self.img_handle.name()
            
        savePickle(dic, self.dir_path, 'skyFitMR_latest.state')
        print("Saved state to file")


    def _pairsFilePath(self):
        """ Path to the folder-level matched-pairs file (one file per data folder). """
        return os.path.join(self.dir_path, 'skyfit_matched_pairs.json')


    def _currentImageKey(self):
        """ Stable identifier for the current image/chunk. Matched pairs are per-image (the
            detected x,y belong to the displayed image), so saved pairs are keyed by this. """
        try:
            return str(self.img_handle.name())
        except Exception:
            return "unknown"


    def savePairs(self):
        """ Save the current image's matched star pairs into the folder-level pairs file,
            keyed by image. Pairs saved for other images in the folder are preserved. """

        if len(self.paired_stars) == 0:
            qmessagebox(message="No matched pairs on the current image to save.",
                        title="Save pairs", message_type="warning")
            return

        # Serialize current pairs (skip geo points - they reference external arrays and
        # cannot be reconstructed standalone)
        pairs = []
        n_skipped = 0
        for x, y, fwhm, intens_acc, obj, snr, saturated, auto in self.paired_stars.paired_stars:
            if getattr(obj, 'pick_type', 'star') == 'geopoint':
                n_skipped += 1
                continue
            ra, dec, mag = obj.coords()
            pairs.append({'x': float(x), 'y': float(y), 'fwhm': float(fwhm),
                          'intens_acc': float(intens_acc), 'snr': float(snr),
                          'saturated': bool(saturated), 'auto': bool(auto),
                          'ra': float(ra), 'dec': float(dec), 'mag': float(mag),
                          'type': getattr(obj, 'pick_type', 'star')})

        path = self._pairsFilePath()

        # Merge into the existing folder-level file so other images' pairs are kept
        data = {'format': 'skyfit_matched_pairs', 'version': 1, 'images': {}}
        if os.path.isfile(path):
            try:
                with open(path) as f:
                    existing = json.load(f)
                if isinstance(existing, dict) and existing.get('format') == 'skyfit_matched_pairs':
                    data = existing
                    data.setdefault('images', {})
            except Exception:
                pass  # corrupt/unreadable - start fresh

        key = self._currentImageKey()
        try:
            jd = date2JD(*self.img_handle.currentTime())
        except Exception:
            jd = None
        data['images'][key] = {'jd': jd, 'pairs': pairs}

        with open(path, 'w') as f:
            json.dump(data, f, indent=1)

        msg = "Saved {} matched pairs for '{}'".format(len(pairs), key)
        if n_skipped:
            msg += " ({} geo points skipped)".format(n_skipped)
        print(msg)
        self.status_bar.showMessage(msg)


    def loadPairs(self):
        """ Load matched pairs for the CURRENT image from the folder-level pairs file.
            Pairs are per-image, so only the current image's saved entry is restored. """

        path = self._pairsFilePath()
        if not os.path.isfile(path):
            qmessagebox(message="No saved pairs file in this folder.",
                        title="Load pairs", message_type="warning")
            return

        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as e:
            qmessagebox(message="Could not read pairs file:\n{}".format(e),
                        title="Load pairs", message_type="warning")
            return

        images = data.get('images', {}) if isinstance(data, dict) else {}
        key = self._currentImageKey()
        if key not in images:
            avail = ", ".join(sorted(images.keys())[:8])
            qmessagebox(message="No saved pairs for the current image ('{}').\n\n"
                                "Images with saved pairs: {}".format(key, avail or "none"),
                        title="Load pairs", message_type="warning")
            return

        new_pairs = PairedStars()
        for p in images[key].get('pairs', []):
            star = CatalogStar(p['ra'], p['dec'], p['mag'])
            # Pairs written before provenance was recorded load as hand-picked, so the
            # automatic filters leave them alone rather than quietly dropping a pair the user
            # may well have placed themselves
            new_pairs.addPair(p['x'], p['y'], p['fwhm'], p['intens_acc'], star,
                              snr=p.get('snr', 0), saturated=p.get('saturated', False),
                              auto=p.get('auto', False))

        self.paired_stars = new_pairs
        self.updatePairedStars()

        msg = "Loaded {} matched pairs for '{}'".format(len(new_pairs), key)
        print(msg)
        self.status_bar.showMessage(msg)


    def pairsHint(self):
        """ If the folder pairs file has saved pairs for the current image, show a status-bar
            hint. Called on image navigation; silent if there is nothing saved. """
        try:
            path = self._pairsFilePath()
            if not os.path.isfile(path):
                return
            with open(path) as f:
                data = json.load(f)
            images = data.get('images', {}) if isinstance(data, dict) else {}
            entry = images.get(self._currentImageKey())
            if entry and len(entry.get('pairs', [])) > 0:
                self.status_bar.showMessage(
                    "{} saved matched pairs available for this image "
                    "(File → Load matched pairs)".format(len(entry['pairs'])))
        except Exception:
            pass


    def findLoadState(self):
        """ Opens file dialog to find .state file to load then calls loadState """

        file_ = QtWidgets.QFileDialog.getOpenFileName(self, "Load .state file", self.dir_path,
                                                      "State file (*.state);;All files (*)")[0]

        if file_:
            self.loadState(os.path.dirname(file_), os.path.basename(file_))


    def loadState(self, dir_path, state_name, beginning_time=None, mask=None):
        """ Loads state with path to file dir_path and file name state_name. Works mid-program and at the start of
        the program (if done properly).

        Loaded state will not be identical to the previous, since saveState doesn't save all information.
        Variables initialized the constructor will be loaded (including self.platepar, self.pick_list and 
        others).

        Arguments:
            dir_path: [str] Path to directory (ex. C:/path).
            state_name: [str] File name (ex. file.state).

        Keyword arguments:
            beginning_time: [datetime] Datetime of the video beginning. Optional, only can be given for
                video input formats.

        """

        variables = loadPickle(dir_path, state_name)
        for k, v in variables.items():
            setattr(self, k, v)
        
        # Init matplotlib figure references (stripped from saved state, not picklable)
        if not hasattr(self, 'fig_astrometry'):
            self.fig_astrometry = None
        if not hasattr(self, 'fig_photometry'):
            self.fig_photometry = None

        # Init catalog_stars_spectral_type if it doesn't exist (loading old state files)
        if not hasattr(self, 'catalog_stars_spectral_type'):
            self.catalog_stars_spectral_type = None
        
        # Init catalog_stars_preferred_names if it doesn't exist
        if not hasattr(self, 'catalog_stars_preferred_names'):
            self.catalog_stars_preferred_names = None

        # Init show_constellations if it doesn't exist
        if not hasattr(self, 'show_constellations'):
            self.show_constellations = False

        # Init catalog_stars_common_names if it doesn't exist
        if not hasattr(self, 'catalog_stars_common_names'):
            self.catalog_stars_common_names = None

        # Init star label cache and precomputed HTML arrays if they don't exist
        if not hasattr(self, '_star_label_cache'):
            self._star_label_cache = {}
        if not hasattr(self, '_star_label_html_spectral'):
            self._star_label_html_spectral = []
        if not hasattr(self, '_star_label_html_name'):
            self._star_label_html_name = []
        if not hasattr(self, '_filtered_original_indices'):
            self._filtered_original_indices = []

        # Updating old state files with new platepar variables
        if self.platepar is not None:
            if not hasattr(self.platepar, "equal_aspect"):
                self.platepar.equal_aspect = True

            if not hasattr(self.platepar, "force_distortion_centre"):
                self.platepar.force_distortion_centre = False

            if not hasattr(self.platepar, "asymmetry_corr"):
                self.platepar.asymmetry_corr = False

            if not hasattr(self.platepar, "extinction_scale"):
                self.platepar.extinction_scale = 1.0

            if not hasattr(self.platepar, "vignetting_fixed"):
                self.platepar.vignetting_fixed = False

            if not hasattr(self.platepar, "measurement_apparent_to_true_refraction"):
                self.platepar.measurement_apparent_to_true_refraction = False

            if not hasattr(self.platepar, "aberration"):
                self.platepar.aberration = False


            # Update platepar distortion indices
            self.platepar.setDistortionType(self.platepar.distortion_type, reset_params=False)
            self.dist_type_index = self.platepar.distortion_type_list.index(self.platepar.distortion_type)

            # Update the array length if an old platepar version was loaded which was shorter
            self.platepar.padDictParams()



        # Update the platepar path
        if hasattr(self, "platepar_file"):
            if self.platepar_file is not None:

                # Extract the platepar name
                platepar_dir, platepar_name = os.path.split(self.platepar_file)

                # If the platepar dir is the same as the old dir path, replace it with the new dir path
                if os.path.realpath(self.dir_path) == os.path.realpath(platepar_dir):

                    # Update the path to the platepar
                    self.platepar_file = os.path.join(dir_path, platepar_name)


        # Set the dir path in case it changed
        self.dir_path = dir_path

        # Update the path to the RMS root directory
        self.config.rms_root_dir = getRmsRootDir()
        
        # Swap the fixed variable name
        if hasattr(self, "star_aperature_radius"):
            self.star_aperture_radius = self.star_aperature_radius


        # Update img_handle parameters
        if hasattr(self, "img_handle"):

            # Update the dir path
            self.img_handle.dir_path = dir_path

            # Add the missing flipud parameter
            if not hasattr(self.img_handle, "flipud"):
                self.img_handle.flipud = False

            # If the input type is FF and the path to the actual FF file got saved, update it
            if self.img_handle.input_type == 'ff':
                if "ff_file" in variables:
                    
                    # If the file is available in the input path, update the FF file path
                    ff_file = variables["ff_file"]

                    if os.path.isfile(os.path.join(dir_path, ff_file)):
                        self.img_handle.setCurrentFF(ff_file)

            # Make sure an option is not missing
            if self.img_handle.input_type == 'images':

                # Add the fripon mode flag if it's missing
                if not hasattr(self.img_handle, "fripon_mode"):
                    self.img_handle.fripon_mode = False
                    self.img_handle.fripon_header = None

            # Make sure an option is not missing
            if self.img_handle.input_type == 'images':
                if not hasattr(self.img_handle, "cabernet_status"):
                    self.img_handle.cabernet_status = False

            # Make sure an option is not missing from the UWO png mode
            if self.img_handle.input_type == 'images':
                if self.img_handle.uwo_png_mode:

                    if not hasattr(self.img_handle, "uwo_magick_type"):

                        # Disable uwo mode just to read the first frame without issues
                        self.img_handle.uwo_png_mode = False
                        
                        # Load the first image
                        img = self.img_handle.loadFrame(fr_no=0)

                        # Re-enable uwo mode
                        self.img_handle.uwo_png_mode = True

                        # Get the magick type
                        self.img_handle.uwo_magick_type = self.img_handle.getUWOMagickType(img)


        # Update possibly missing input_path variable
        if not hasattr(self, "input_path"):
            self.input_path = dir_path

        # Update the input path if it exists
        else:
            if self.input_path:

                # Normalize separator so it's system independent
                self.input_path = self.input_path.replace('\\', os.sep).replace('/', os.sep)

                # Check if the last part of the input path is a file or a directory (check for the dot)
                tmp_name = os.path.basename(self.input_path)
                if "." in tmp_name:
                    self.input_path = os.path.join(dir_path, tmp_name)
                else:
                    self.input_path = dir_path

                print(self.input_path)

        # Update the possibly missing params
        if not hasattr(self, "dark"):
            self.dark = None

        # Update the possibly missing params
        if not hasattr(self, "fit_only_pointing"):
            self.fit_only_pointing = False

        # Update the possibly missing params
        if not hasattr(self, "fixed_scale"):
            self.fixed_scale = False

        # Update the possibly missing params
        if not hasattr(self, "station_moved_auto_refit"):
            self.station_moved_auto_refit = False

        # Update the possibly missing params
        if not hasattr(self, "geo_points_obj"):
            self.geo_points_obj = None

        # Geo points saved before the plate coordinates were introduced only carry the true direction. Seed
        #   the plate coordinates with it; the next update() recomputes them properly.
        if self.geo_points_obj is not None:
            if not hasattr(self.geo_points_obj, "ra_plate_data"):
                self.geo_points_obj.ra_plate_data = self.geo_points_obj.ra_data
                self.geo_points_obj.dec_plate_data = self.geo_points_obj.dec_data

        # Update the possibly missing params
        if not hasattr(self, "geo_marker_scale"):
            self.geo_marker_scale = 1.0


        # Update the possibly missing begin time
        if not hasattr(self, "beginning_time"):
            self.beginning_time = beginning_time


        # Add the mask
        if not hasattr(self, "mask"):
            self.mask = mask


        # If the previous beginning time is None and the new one is not, update the beginning time
        if (self.beginning_time is None) and (beginning_time is not None):
            self.beginning_time = beginning_time


        if not hasattr(self, "pick_list"):
            self.pick_list = {}

        # If SNR and saturation flags are missing in the pick list, add them
        for _, pick in self.pick_list.items():
            if 'background_intensity' not in pick:
                pick['background_intensity'] = 0.0
            if 'snr' not in pick:
                pick['snr'] = 1.0
            if 'saturated' not in pick:
                pick['saturated'] = False

        # Update possibly missing flag for measuring ground points
        if not hasattr(self, "meas_ground_points"):
            self.meas_ground_points = False

        # Update possibly missing flag for measuring ground points
        if not hasattr(self, "single_click_photometry"):
            self.single_click_photometry = False

        # Update possibly missing flag for not subtracting the background
        if not hasattr(self, "no_background_subtraction"):
            self.no_background_subtraction = False

        # Update possibly missing flag for peripheral background estiamtion
        if not hasattr(self, "peripheral_background_subtraction"):
            self.peripheral_background_subtraction = False

        # Update the possibly missing flag for flipping the image upside down
        if not hasattr(self, "flipud"):
            self.flipud = False

        # Update the possibly missing flag for subtracting the bias from the flat
        if not hasattr(self, "flatbiassub"):
            self.flatbiassub = False

        # Update the possibly missing exposure ratio variable
        if not hasattr(self, "exposure_ratio"):
            self.exposure_ratio = 1.0


        # Add the possibily missing variables for ASTRA
        if not hasattr(self, "astra_dialog"):
            self.astra_dialog = None

        if not hasattr(self, "astra_config_params"):
            self.astra_config_params = None

        if not hasattr(self, "saturation_threshold"):
            self.saturation_threshold = int(round(0.98*(2**self.config.bit_depth - 1)))

        if not hasattr(self, "snr_centroid"):
            self.snr_centroid = 1.0

        if not hasattr(self, "saturated_centroid"):
            self.saturated_centroid = False

        # Add the missing satellite overlay variables
        if not hasattr(self, "show_sattracks"):
            self.show_sattracks = False
        
        if not hasattr(self, "auto_compute_sattracks"):
            self.auto_compute_sattracks = False
        if not hasattr(self, "tle_file"):
            self.tle_file = None
        if not hasattr(self, "satellite_tracks"):
            self.satellite_tracks = []
        if not hasattr(self, "fov_poly_cache"):
            self.fov_poly_cache = None
        if not hasattr(self, "fov_poly_jd"):
            self.fov_poly_jd = None
        if not hasattr(self, "sat_track_curves"):
            self.sat_track_curves = []
        if not hasattr(self, "sat_track_labels"):
            self.sat_track_labels = []
        if not hasattr(self, "sat_track_arrows"):
            self.sat_track_arrows = []
        if not hasattr(self, "sat_markers"):
            self.sat_markers = []

        # If the paired stars are a list (old version), reset it to a new version where it's an object
        if isinstance(self.paired_stars, list):

            paired_stars_new = PairedStars()

            for entry in self.paired_stars:
                
                img_coords, sky_coords = entry
                x, y, fwhm, intens_acc, snr = img_coords
                sky_obj = CatalogStar(*sky_coords)

                paired_stars_new.addPair(x, y, fwhm, intens_acc, sky_obj, snr=snr)

            self.paired_stars = paired_stars_new

        # Add missing paired_stars parameters
        else:
            for paired_star in self.paired_stars.paired_stars:

                # Add SNR if it's missing
                if len(paired_star) == 4:
                    paired_star.append(1.0)

                # Add the saturation flag is it's missing
                if len(paired_star) == 5:
                    paired_star.append(False)

                # If the FWHM is missing, add it to the 3rd index
                if len(paired_star) == 6:
                    paired_star.insert(2, 0.0)

                # Add the automatic-match flag if it's missing. Old states predate it and
                # cannot say where their pairs came from, so treat them as hand-picked - the
                # filters then leave them alone.
                if len(paired_star) == 7:
                    paired_star.append(False)


        if self.platepar is not None:

            # Compute if the measurement should be post-corrected for refraction, because it was not
            #   taken into account during the astrometry calibration procedure
            self.updateMeasurementRefractionCorrection()


        # Old states predate the CALSTARS bypass - they were saved when the night-wide steps
        # always merged, so keep that behaviour on load
        if not hasattr(self, "ignore_calstars"):
            self.ignore_calstars = False

        # Add the missing mask drawing/brush state variables (old states predate them)
        if not hasattr(self, "mask_draw_mode"):
            self.mask_draw_mode = False
        if not hasattr(self, "mask_current_polygon"):
            self.mask_current_polygon = []
        if not hasattr(self, "mask_polygons"):
            self.mask_polygons = []
        if not hasattr(self, "mask_dragging_vertex"):
            self.mask_dragging_vertex = None
        if not hasattr(self, "mask_brush_mode"):
            self.mask_brush_mode = False
        if not hasattr(self, "mask_brush_radius"):
            self.mask_brush_radius = 20
        if not hasattr(self, "mask_brush_painting"):
            self.mask_brush_painting = False
        if not hasattr(self, "mask_brush_erasing"):
            self.mask_brush_erasing = False
        if not hasattr(self, "mask_brush_last_pos"):
            self.mask_brush_last_pos = None
        if not hasattr(self, "mask_paint_layer"):
            self.mask_paint_layer = None
        if not hasattr(self, "mask_brush_stroke_history"):
            self.mask_brush_stroke_history = []
        if not hasattr(self, "mask_brush_max_undo"):
            self.mask_brush_max_undo = 50

        # saveState drops the error overlay's Qt pixmap and item; rebuild them on the next draw
        if not hasattr(self, "error_overlay_item"):
            self.error_overlay_item = None
        if not hasattr(self, "error_overlay_pixmap"):
            self.error_overlay_pixmap = None
            self.error_overlay_pixmap_threshold = None

        # If setupUI hasn't already been called, call it
        if not hasattr(self, 'central'):

            self.setupUI(loaded_file=True)

        else:
            
            # Get and set the new img_handle
            self.detectInputType(load=True)  
            self.img.changeHandle(self.img_handle)
            self.img_zoom.changeHandle(self.img_handle)

            if not self.tab.hist.auto_levels:
                self.tab.hist.setLevels(0, self.img.fullScaleValue())

            # Sync both image items to the histogram levels (setImage assigns each item independent
            #   min/max levels, and an unchanged histogram won't re-emit them)
            self.img.setLevels(self.tab.hist.getLevels())
            self.img_zoom.setLevels(self.tab.hist.getLevels())

            self.img_frame.autoRange(padding=0)

            self.updateCalstars()
            self.updateStars()
            self.updateDistortion()
            self.updateFitResiduals()

            self.tab.param_manager.updatePlatepar()
            self.tab.debruijn.updateTable()
            self.tab.settings.updateGeoMarkerScale()
            self.changeMode(self.mode)

            self.updateLeftLabels()


        # Update the FPS if forced
        if hasattr(self, 'fps'):
            self.setFPS()


    def _isTextInputFocused(self):
        """ True if an editable text input (e.g. the Help search box, a coordinate field) currently
            has keyboard focus, so global shortcuts should not steal the keystrokes. Read-only views
            such as the Help browser are not treated as text inputs. """

        w = QtWidgets.QApplication.focusWidget()

        if isinstance(w, QtWidgets.QAbstractSpinBox):
            return True

        if isinstance(w, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)):
            try:
                return not w.isReadOnly()
            except Exception:
                return True

        return False


    def eventFilter(self, obj, event):
        """Event filter to catch mouse release and global keyboard shortcuts."""

        # Handle mouse release on view_widget viewport (ViewBox doesn't receive it during panning)
        if event.type() == QtCore.QEvent.Type.MouseButtonRelease:
            # Only handle if obj is the view_widget viewport
            if obj == self.view_widget.viewport():
                # Convert widget coords to scene coords
                scene_pos = self.view_widget.mapToScene(event.pos())
                self.handleMouseRelease(event.button(), scene_pos.x(), scene_pos.y())
            return False  # Don't consume the event

        # Handle global keyboard shortcuts
        if event.type() == QtCore.QEvent.Type.KeyPress:
            modifiers = event.modifiers()
            key = event.key()

            # While typing in a text input (e.g. the Help search box), let the widget keep the
            # keystrokes. Escape still falls through so it can return focus to the image.
            if key != QtCore.Qt.Key.Key_Escape and self._isTextInputFocused():
                return False

            # Check if this is a shortcut we want to handle globally
            should_intercept = False

            # Intercept Ctrl+key combinations (but not when in a text input that needs Ctrl+C/V/X/A)
            if modifiers & QtCore.Qt.KeyboardModifier.ControlModifier:
                # Don't intercept standard text editing shortcuts in text widgets
                if isinstance(obj, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)):
                    if key in (QtCore.Qt.Key.Key_C, QtCore.Qt.Key.Key_V, QtCore.Qt.Key.Key_X, QtCore.Qt.Key.Key_A):
                        return False  # Let text widget handle copy/paste/cut/select-all
                should_intercept = True

            # Intercept arrow keys (for image navigation and scale adjustment)
            elif key in (QtCore.Qt.Key.Key_Left, QtCore.Qt.Key.Key_Right, QtCore.Qt.Key.Key_Up, QtCore.Qt.Key.Key_Down):
                # Don't intercept if focus is on a spinbox (arrows change values)
                if not isinstance(obj, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox,
                                       QtWidgets.QAbstractSpinBox)):
                    should_intercept = True

            # Intercept Escape key to return focus to image
            elif key == QtCore.Qt.Key.Key_Escape:
                self.img_frame.setFocus()
                if self.star_pick_mode:
                    # Let the event propagate to keyPressEvent for star pick handling
                    return False
                return True  # Consume the event

            # Intercept single-letter shortcuts that should work globally
            # (but not when typing in text inputs or spinboxes)
            elif key in (QtCore.Qt.Key.Key_M, QtCore.Qt.Key.Key_R, QtCore.Qt.Key.Key_F, QtCore.Qt.Key.Key_H,
                         QtCore.Qt.Key.Key_I, QtCore.Qt.Key.Key_P, QtCore.Qt.Key.Key_C, QtCore.Qt.Key.Key_D,
                         QtCore.Qt.Key.Key_B, QtCore.Qt.Key.Key_V):
                # Don't intercept if focus is on a text/spin widget
                # Check the widget and its parent (spinbox line edits have spinbox as parent)
                widget = obj
                parent = obj.parent() if obj else None
                is_input = isinstance(widget, (QtWidgets.QLineEdit, QtWidgets.QTextEdit,
                                              QtWidgets.QPlainTextEdit, QtWidgets.QSpinBox,
                                              QtWidgets.QDoubleSpinBox, QtWidgets.QAbstractSpinBox))
                is_input = is_input or isinstance(parent, (QtWidgets.QSpinBox,
                                                           QtWidgets.QDoubleSpinBox,
                                                           QtWidgets.QAbstractSpinBox))
                if not is_input:
                    should_intercept = True

            if should_intercept:
                # Forward to keyPressEvent
                self.keyPressEvent(event)
                return True  # Consume the event

        return False  # Don't consume other events

    def handleMouseRelease(self, button, scene_x, scene_y):
        """Handle mouse release for star picking (called from eventFilter)."""
        self.mask_dragging_vertex = None

        if self.mask_brush_painting:
            self.mask_brush_painting = False
            self.mask_brush_erasing = False
            self.mask_brush_last_pos = None
            self._updateMaskStatus()
            self.press_scene_x = None
            self.press_scene_y = None
            self.press_button = None
            self.press_modifiers = None
            self.clicked = 0
            return

        # Check if this was a click (not a drag) for star picking
        if self.press_scene_x is not None and self.star_pick_mode:
            # Check if mouse moved more than threshold in screen pixels
            drag_distance = np.hypot(scene_x - self.press_scene_x, scene_y - self.press_scene_y)
            click_threshold = 5.0  # screen pixels

            if drag_distance < click_threshold:
                # Update mouse_x/y to the actual click position before picking
                # (press_scene_x/y come from pyqtgraph's scenePos which is reliable)
                scene_pos = QtCore.QPointF(self.press_scene_x, self.press_scene_y)
                view_pos = self.img_frame.mapSceneToView(scene_pos)
                self.mouse_x = view_pos.x()
                self.mouse_y = view_pos.y()
                self.handleStarPick(self.press_button, self.press_modifiers)

        # Clear press tracking and clicked state
        self.press_scene_x = None
        self.press_scene_y = None
        self.press_button = None
        self.press_modifiers = None
        self.clicked = 0

    def onMouseReleased(self, event):
        self.mask_dragging_vertex = None

        if self.mask_brush_painting:
            self.mask_brush_painting = False
            self.mask_brush_erasing = False
            self.mask_brush_last_pos = None
            self.press_scene_x = None
            self.press_scene_y = None
            self.press_button = None
            self.press_modifiers = None
            self.clicked = 0
            self._updateMaskStatus()
            return

    def handleStarPick(self, button, modifiers):
        """Handle star picking on click (not drag). Called from onMouseReleased."""

        # Add star pair in SkyFit
        if self.mode == 'skyfit':

            # Add star
            if button == QtCore.Qt.MouseButton.LeftButton:

                if self.cursor.mode == 0:

                    # If CTRL is pressed, place the pick manually - NOTE: the intensity might be off then!!!
                    if modifiers & QtCore.Qt.KeyboardModifier.ControlModifier:
                        self.x_centroid = self.mouse_x - 0.5
                        self.y_centroid = self.mouse_y - 0.5

                        # Compute the star intensity
                        (
                            _, _, self.star_fwhm, self.star_intensity, self.star_snr, self.star_saturated
                        ) = self.centroid(
                            prev_x_cent=self.x_centroid, prev_y_cent=self.y_centroid
                            )
                    else:

                        # Check if a star centroid is available from CALSTARS, and use it first because
                        #   the PSF fit should result in a better centroid estimate

                        # Check if the closest CALSTARS star is within the radius

                        calstars_centroid = False
                        if self.img_handle is not None:

                            # Handle using FR files too
                            ff_name_c = convertFRNameToFF(self.img_handle.name())

                            # Use override data if enabled, otherwise CALSTARS
                            star_data = None
                            if self.star_detection_override_enabled and ff_name_c in self.star_detection_override_data:
                                star_data = np.array(self.star_detection_override_data[ff_name_c])
                            elif ff_name_c in self.calstars:
                                star_data = np.array(self.calstars[ff_name_c])

                            if star_data is not None:

                                if len(star_data):

                                    # Get star coordinates
                                    stars_x = star_data[:, 1]
                                    stars_y = star_data[:, 0]

                                    # Compute the distance from the mouse press
                                    mouse_x = self.mouse_x - 0.5
                                    mouse_y = self.mouse_y - 0.5
                                    dist_arr = np.hypot(stars_x - mouse_x, stars_y - mouse_y)

                                    # Find the closest distance
                                    closest_dist_indx = np.argmin(dist_arr)

                                    # If the CALSTARS entry is within the aperture radius, take that star
                                    if dist_arr[closest_dist_indx] <= self.star_aperture_radius:

                                        self.x_centroid = stars_x[closest_dist_indx]
                                        self.y_centroid = stars_y[closest_dist_indx]

                                        # Compute the star intensity
                                        _, _, self.star_fwhm, \
                                            self.star_intensity, self.star_snr, self.star_saturated = \
                                            self.centroid( \
                                            prev_x_cent=self.x_centroid, prev_y_cent=self.y_centroid)

                                        calstars_centroid = True


                        # If a CALSTARS star was not found, run a normal centroid
                        if not calstars_centroid:

                            # Perform centroiding with 2 iterations
                            x_cent_tmp, y_cent_tmp, _, _, _, _ = self.centroid()

                            # Check that the centroiding was successful
                            if x_cent_tmp is not None:

                                # Centroid the star around the pressed coordinates
                                (
                                    self.x_centroid, self.y_centroid, self.star_fwhm,
                                    self.star_intensity, self.star_snr, self.star_saturated
                                ) = self.centroid(prev_x_cent=x_cent_tmp, prev_y_cent=y_cent_tmp)

                            else:
                                return None

                    # Add the centroid to the plot
                    self.centroid_star_markers.addPoints(x=[self.x_centroid + 0.5], \
                        y=[self.y_centroid + 0.5])
                    self.centroid_star_markers2.addPoints(x=[self.x_centroid + 0.5], \
                        y=[self.y_centroid + 0.5])


                    # Find coordinates of the star or geo points closest to the clicked point
                    x_data, y_data = self.findClickedStarOrGeoPoint(self.x_centroid, self.y_centroid)


                    # Add a star marker to the main and zoom windows
                    self.sel_cat_star_markers.addPoints(x=np.array(x_data) + 0.5, \
                        y=np.array(y_data) + 0.5)
                    self.sel_cat_star_markers2.addPoints(x=np.array(x_data) + 0.5, \
                        y=np.array(y_data) + 0.5)

                    # Switch to the mode where the catalog star is selected
                    self.cursor.setMode(1)


                elif self.cursor.mode == 1:

                    # REMOVE marker for previously selected
                    self.sel_cat_star_markers.setData(pos=self.paired_stars.imageCoords(draw=True))
                    self.sel_cat_star_markers2.setData(pos=self.paired_stars.imageCoords(draw=True))


                    # Find coordinates of the star or geo points closest to the clicked point
                    x_data, y_data = self.findClickedStarOrGeoPoint(self.mouse_x, self.mouse_y)

                    # Add the new point
                    self.sel_cat_star_markers.addPoints(x=np.array(x_data) + 0.5, \
                        y=np.array(y_data) + 0.5)
                    self.sel_cat_star_markers2.addPoints(x=np.array(x_data) + 0.5, \
                        y=np.array(y_data) + 0.5)


            # Remove star pair on right click
            elif button == QtCore.Qt.MouseButton.RightButton:
                if self.cursor.mode == 0:

                    # Remove the closest picked star from the list
                    self.paired_stars.removeClosestPair(self.mouse_x, self.mouse_y)

                    self.astrometry_plot_highlight_marker.hide()
                    self.astrometry_plot_highlight_marker2.hide()
                    self.astrometry_plot_highlight_marker_outer.hide()
                    self.astrometry_plot_highlight_marker2_outer.hide()

                    self.updatePairedStars()
                    self.updateFitResiduals()
                    self.photometry()

        # Add centroid in manual reduction
        else:
            if button == QtCore.Qt.MouseButton.LeftButton:

                if self.cursor.mode == 0:
                    mode = 1

                    if modifiers & QtCore.Qt.KeyboardModifier.ControlModifier or \
                            ((modifiers & QtCore.Qt.KeyboardModifier.AltModifier
                              or QtCore.Qt.Key.Key_0 in self.keys_pressed) and
                             self.img.img_handle.input_type == 'dfn'):

                        self.x_centroid, self.y_centroid = self.mouse_x - 0.5, self.mouse_y - 0.5

                    else:
                        (
                            self.x_centroid, self.y_centroid, self.star_fwhm,
                            source_intens, self.snr_centroid, self.saturated_centroid
                        ) = self.centroid()

                        # Skip detections with non-positive intensity (matches ExtractStars behavior)
                        if source_intens <= 0:
                            print("Skipping detection: non-positive intensity ({:.1f})".format(source_intens))
                            return

                    if (modifiers & QtCore.Qt.KeyboardModifier.AltModifier
                            or QtCore.Qt.Key.Key_0 in self.keys_pressed) and \
                            self.img.img_handle.input_type == 'dfn':
                        mode = 0

                    self.addCentroid(self.img.getFrame(), self.x_centroid, self.y_centroid, mode=mode,
                                     snr=self.snr_centroid, saturated=self.saturated_centroid)

                    self.updatePicks()

                    # Add photometry coloring if single-click photometry is turned on
                    if self.single_click_photometry:

                        self.changePhotometry(self.img.getFrame(), self.photometryColoring(),
                                          add_photometry=True)
                        self.drawPhotometryColoring()


                elif self.cursor.mode == 2:
                    self.changePhotometry(self.img.getFrame(), self.photometryColoring(),
                                          add_photometry=True)
                    self.drawPhotometryColoring()

            elif button == QtCore.Qt.MouseButton.RightButton:
                if self.cursor.mode == 0:
                    self.removeCentroid(self.img.getFrame())
                    self.updatePicks()
                elif self.cursor.mode == 2:
                    self.changePhotometry(self.img.getFrame(), self.photometryColoring(),
                                          add_photometry=False)
                    self.drawPhotometryColoring()


    def onMouseMoved(self, event):

        pos = event

        if self.img_frame.sceneBoundingRect().contains(pos):

            self.img_frame.setFocus()
            mp = self.img_frame.mapSceneToView(pos)

            self.cursor.setCenter(mp)
            self.cursor2.setCenter(mp)
            self.mouse_x, self.mouse_y = mp.x(), mp.y()

            # Handle mask vertex dragging
            if self.mask_dragging_vertex is not None:
                self.moveMaskVertex(self.mask_dragging_vertex, mp.x() - 0.5, mp.y() - 0.5)

            if self.mask_brush_mode:
                self.brush_cursor.setCenter(mp)

            if self.mask_brush_painting:
                self.brushPaintAt(mp.x() - 0.5, mp.y() - 0.5)

            self.zoom()

            # Move zoom window to correct location
            range_ = self.img_frame.getState()['viewRange'][0]
            if mp.x() > (range_[1] - range_[0])/2 + range_[0]:
                self.v_zoom_left = True
                if self.label1.isVisible():
                    self.v_zoom.move(QtCore.QPoint(int(self.label1.boundingRect().width()), 0))
                else:
                    self.v_zoom.move(QtCore.QPoint(0, 0))
            else:
                self.v_zoom_left = False
                self.v_zoom.move(QtCore.QPoint(int(self.img_frame.size().width() - self.show_zoom_window_size), 0))

            self.updateBottomLabel()

            if self.clicked and self.cursor.mode == 2:
                self.changePhotometry(self.img.getFrame(), self.photometryColoring(),
                                      add_photometry=self.clicked == 1)
                self.drawPhotometryColoring()

        # self.printFrameRate()


    def findClickedStarOrGeoPoint(self, x, y):
        """ Find the coordinate of the star, geo point, or planet closest to the clicked point.  """

        # Select the closest catalog star to the centroid as the first guess
        self.closest_type, closest_indx = self.findClosestCatalogStarIndex(x, y)

        if self.closest_type == 'catalog':

            # Fetch the coordinates of the catalog star
            self.closest_cat_star_indx = closest_indx
            x_data = [self.catalog_x_filtered[self.closest_cat_star_indx]]
            y_data = [self.catalog_y_filtered[self.closest_cat_star_indx]]

        elif self.closest_type == 'planet':

            # Fetch the coordinates of the planet
            self.closest_planet_indx = closest_indx
            name, px, py, ra, dec, mag = self.planet_data[self.closest_planet_indx]
            x_data = [px]
            y_data = [py]

        else:

            # Find the index among all geo points visible in the FOV of the one closest to the clicked
            #   position
            self.closest_geo_point_indx = closest_indx

            # Fetch the coordinates of the geo point
            x_data = [self.geo_x[self.closest_geo_point_indx]]
            y_data = [self.geo_y[self.closest_geo_point_indx]]

        return x_data, y_data


    def onMousePressed(self, event):

        # Decide whether this drag should pan the view or paint. This is called from
        #   ViewBox.mousePressEvent before it checks the flag, so it applies to this press already.
        self.updatePanningEnabled()

        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.clicked = 1
        elif event.button() == QtCore.Qt.MouseButton.MiddleButton:
            self.clicked = 2
        elif event.button() == QtCore.Qt.MouseButton.RightButton:
            self.clicked = 3

        modifiers = QtWidgets.QApplication.keyboardModifiers()

        # Store press position for click vs drag detection (used for star picking)
        # Use scene coordinates (screen position) not view coordinates, because panning changes view coords
        pos = event.scenePos()
        self.press_scene_x = pos.x()
        self.press_scene_y = pos.y()
        self.press_button = event.button()
        self.press_modifiers = modifiers

        # Handle brush painting
        if self.mask_brush_mode:
            pos = event.scenePos()
            mp = self.img_frame.mapSceneToView(pos)
            click_x, click_y = mp.x() - 0.5, mp.y() - 0.5

            if event.button() in (QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.RightButton):
                self.mask_brush_erasing = (event.button() == QtCore.Qt.MouseButton.RightButton)
                self.mask_brush_painting = True
                self.mask_brush_last_pos = None
                self.brushStrokeBegin()
                self.brushPaintAt(click_x, click_y)
                self.tab.mask.setUnsaved(True)
                return

        # Handle mask polygon drawing/editing
        if self.mask_draw_mode or len(self.mask_polygons) > 0 or len(self.mask_current_polygon) > 0:
            pos = event.scenePos()
            mp = self.img_frame.mapSceneToView(pos)
            click_x, click_y = mp.x() - 0.5, mp.y() - 0.5

            vertex_hit = self.findNearestMaskVertex(click_x, click_y, threshold=15)

            if event.button() == QtCore.Qt.MouseButton.LeftButton:
                if vertex_hit is not None:
                    self.mask_dragging_vertex = vertex_hit
                    return
                elif modifiers & QtCore.Qt.KeyboardModifier.ControlModifier:
                    edge_hit = self.findNearestMaskEdge(click_x, click_y, threshold=15)
                    if edge_hit is not None:
                        self.insertMaskVertex(edge_hit, click_x, click_y)
                        return
                elif self.mask_draw_mode:
                    self.addMaskPoint(click_x, click_y)
                    return
            elif event.button() == QtCore.Qt.MouseButton.RightButton:

                # SHIFT + right click on a vertex or inside a polygon deletes the whole polygon
                if (modifiers & QtCore.Qt.KeyboardModifier.ShiftModifier) \
                    and (self.tab.currentIndex() == self.tab.tabIndexOf(self.tab.mask)):

                    if (vertex_hit is not None) and (vertex_hit[0] != 'current'):
                        poly_idx = vertex_hit[0]
                    else:
                        poly_idx = self.findMaskPolygonAt(click_x, click_y)

                    if poly_idx is not None:
                        self.deleteMaskPolygon(poly_idx)
                        return

                if vertex_hit is not None:
                    self.deleteMaskVertex(vertex_hit)
                    return

        # Star picking is handled in onMouseReleased to distinguish clicks from drags (panning)

    def keyPressEvent(self, event):

        # Don't run shortcuts while typing in a text input (e.g. the Help search box). Escape is
        # still allowed through (it returns focus to the image).
        if event.key() != QtCore.Qt.Key.Key_Escape and self._isTextInputFocused():
            return

        # Read modifiers (e.g. CTRL, SHIFT)
        modifiers = QtWidgets.QApplication.keyboardModifiers()
        qmodifiers = QtWidgets.QApplication.queryKeyboardModifiers()

        # Strip the GroupSwitchModifier (constantly pressed on some systems for some reason, not used in SkyFit).
        # Invert the enum member itself instead of an int() of it - on Qt6 bindings the modifier flags are
        # enum.Flag members, which do not convert to int.
        group_switch = QtCore.Qt.KeyboardModifier.GroupSwitchModifier
        modifiers &= ~group_switch
        qmodifiers &= ~group_switch

        self.keys_pressed.append(event.key())

        # Handle mask drawing - Space or Enter to close polygon
        if self.mask_draw_mode and len(self.mask_current_polygon) >= 3:
            if event.key() in (QtCore.Qt.Key.Key_Space, QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
                if modifiers == QtCore.Qt.KeyboardModifier.NoModifier:
                    self.closeMaskPolygon()
                    return

        # Handle brush undo - Ctrl+Z when on mask tab
        if event.key() == QtCore.Qt.Key.Key_Z and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
            mask_tab_index = self.tab.tabIndexOf(self.tab.mask)
            if self.tab.currentIndex() == mask_tab_index and self.mask_brush_stroke_history:
                self.undoBrushStroke()
                return

        # When no data is loaded, block all key actions
        if not self.hasData():
            return

        # Toggle auto levels
        if event.key() == QtCore.Qt.Key.Key_A and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):

            self.tab.hist.toggleAutoLevels()
            # This updates image automatically

        # Load the dark
        elif event.key() == QtCore.Qt.Key.Key_D and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
            
            dark_file, self.dark = self.loadDark(force_dialog=True)
            if dark_file:
                self.dark_source_path = dark_file

            # Set focus back on the SkyFit window
            self.activateWindow()

            # Apply the dark to the flat if the flatbiassub flag is set
            if self.flatbiassub and (self.flat_struct is not None):

                self.flat_struct.applyDark(self.dark)

                self.img.flat_struct = self.flat_struct
                self.img_zoom.flat_struct = self.flat_struct

            self.img.dark = self.dark
            self.img_zoom.dark = self.dark

            self.img_zoom.reloadImage()
            self.img.reloadImage()

        # Fit spectral band ratios (hidden feature)
        elif event.key() == QtCore.Qt.Key.Key_B \
                and modifiers == (QtCore.Qt.KeyboardModifier.ControlModifier
                                  | QtCore.Qt.KeyboardModifier.ShiftModifier):
            self.fitBandRatio()

        # Toggle satellite tracks
        elif event.key() == QtCore.Qt.Key.Key_T and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
             self.toggleSatelliteTracks()



        # Load the flat
        elif event.key() == QtCore.Qt.Key.Key_F and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):

            flat_file, self.flat_struct = self.loadFlat(force_dialog=True)
            if flat_file:
                self.flat_source_path = flat_file

            # Set focus back on the SkyFit window
            self.activateWindow()

            # self.img.dark = self.dark
            self.img_zoom.flat_struct = self.flat_struct
            self.img.flat_struct = self.flat_struct
            self.img_zoom.reloadImage()
            self.img.reloadImage()

        # Toggle the star picking mode
        elif event.key() == QtCore.Qt.Key.Key_R and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):

            self.star_pick_mode = not self.star_pick_mode
            self.updateBottomLabel()

            if self.star_pick_mode:
                #self.img_frame.setMouseEnabled(False, False)
                self.cursor.show()
                self.cursor2.show()

                # Respect the F1 overlay toggle: only show the picking hints if overlays are on
                if self.label1.isVisible():
                    self.star_pick_info.show()

            else:
                self.img_frame.setMouseEnabled(True, True)
                self.cursor2.hide()
                self.cursor.hide()

                self.star_pick_info.hide()


        # Toggle grid
        elif (event.key() == QtCore.Qt.Key.Key_G) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
            self.grid_visible = (self.grid_visible + 1)%3
            self.onGridChanged()
            self.tab.settings.updateShowGrid()


        # Previous image/frame
        elif event.key() == QtCore.Qt.Key.Key_Left:

            n = -1

            # Skip 10 images back if CTRL is pressed
            if modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:
                n = -10

            self.stepImage(n, auto_repeat=event.isAutoRepeat())


        # Next image/frame
        elif event.key() == QtCore.Qt.Key.Key_Right:

            n = 1

            # Skip 10 images forward if CTRL is pressed
            if modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:
                n = 10

            self.stepImage(n, auto_repeat=event.isAutoRepeat())


        # Switch between maxpixel and avepixel
        elif event.key() == QtCore.Qt.Key.Key_M:
            self.toggleImageType()
            self.tab.settings.updateMaxAvePixel()


        # Change catalog limiting magnitude
        elif event.key() == QtCore.Qt.Key.Key_R:
            self.cat_lim_mag += 0.1
            self.catalog_stars = self.loadCatalogStars(self.cat_lim_mag)

            self.updateLeftLabels()
            self.updateStars()
            self.tab.settings.updateLimMag()

        elif event.key() == QtCore.Qt.Key.Key_F:
            self.cat_lim_mag -= 0.1
            self.catalog_stars = self.loadCatalogStars(self.cat_lim_mag)

            self.updateLeftLabels()
            self.updateStars()
            self.tab.settings.updateLimMag()


        # Increase image gamma
        elif event.key() == QtCore.Qt.Key.Key_U and not modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:

            # Increase image gamma by a factor of 1.1x
            self.img.updateGamma(1/0.9)
            if self.img_zoom:
                self.img_zoom.updateGamma(1/0.9)
            self.updateLeftLabels()
            self.tab.settings.updateImageGamma()

        elif event.key() == QtCore.Qt.Key.Key_J and not modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:

            # Decrease image gamma by a factor of 0.9x
            self.img.updateGamma(0.9)
            if self.img_zoom:
                self.img_zoom.updateGamma(0.9)

            self.updateLeftLabels()
            self.tab.settings.updateImageGamma()

        # Toggle refraction
        elif event.key() == QtCore.Qt.Key.Key_T:
            if self.platepar is not None:
                self.platepar.refraction = not self.platepar.refraction

                self.onRefractionChanged()
                self.tab.param_manager.updatePlatepar()

        # Toggle showing the catalog stars
        elif event.key() == QtCore.Qt.Key.Key_H and not (modifiers == QtCore.Qt.KeyboardModifier.ShiftModifier):
            self.toggleShowCatStars()
            self.tab.settings.updateShowCatStars()

        # Toggle showing astrometry.net matched stars (Shift+H)
        elif event.key() == QtCore.Qt.Key.Key_H and (modifiers == QtCore.Qt.KeyboardModifier.ShiftModifier):
            self.toggleShowAstrometryNetStars()
            if self.astrometry_solution_info is not None:
                matched_count = len(self.astrometry_solution_info.get('matched_pairs', []))
                quad_count = len(self.astrometry_solution_info.get('quad_stars', []))
                status = "shown" if self.astrometry_stars_visible else "hidden"
                print("Astrometry.net stars {:s}: {:d} matched (cyan), {:d} quad (magenta)".format(
                    status, matched_count, quad_count))
            else:
                print("No astrometry.net solution available. Run 'CTRL+X' or 'CTRL+SHIFT+X' first.")

        # Toggle inverting colors
        elif (event.key() == QtCore.Qt.Key.Key_I) and not (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
            self.toggleInvertColours()
            self.tab.settings.updateInvertColours()


        # Handle keys in the SkyFit mode
        elif self.mode == 'skyfit':

            # Change distortion type to poly3+radial
            if (event.key() == QtCore.Qt.Key.Key_1) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):

                self.dist_type_index = 0
                self.changeDistortionType()
                self.tab.param_manager.updatePlatepar()
                self.updateLeftLabels()
                self.updateDistortion()
                self.updateStars()

            # Change distortion type to poly3+radial3
            if (event.key() == QtCore.Qt.Key.Key_2) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):

                self.dist_type_index = 1
                self.changeDistortionType()
                self.tab.param_manager.updatePlatepar()
                self.updateLeftLabels()
                self.updateDistortion()
                self.updateStars()

            # Change distortion type to poly3+radial5
            if (event.key() == QtCore.Qt.Key.Key_3) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):

                self.dist_type_index = 6
                self.changeDistortionType()
                self.tab.param_manager.updatePlatepar()
                self.updateLeftLabels()
                self.updateDistortion()
                self.updateStars()

            # Change distortion type to radial3
            elif (event.key() == QtCore.Qt.Key.Key_4) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):

                self.dist_type_index = 7
                self.changeDistortionType()
                self.tab.param_manager.updatePlatepar()
                self.updateLeftLabels()
                self.updateDistortion()
                self.updateStars()

            # Change distortion type to radial5
            elif (event.key() == QtCore.Qt.Key.Key_5) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):

                self.dist_type_index = 8
                self.changeDistortionType()
                self.tab.param_manager.updatePlatepar()
                self.updateLeftLabels()
                self.updateDistortion()
                self.updateStars()

            # Change distortion type to radial7
            elif (event.key() == QtCore.Qt.Key.Key_6) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):

                self.dist_type_index = 9
                self.changeDistortionType()
                self.tab.param_manager.updatePlatepar()
                self.updateLeftLabels()
                self.updateDistortion()
                self.updateStars()

            # Change distortion type to radial9
            elif (event.key() == QtCore.Qt.Key.Key_7) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):

                self.dist_type_index = 10
                self.changeDistortionType()
                self.tab.param_manager.updatePlatepar()
                self.updateLeftLabels()
                self.updateDistortion()
                self.updateStars()

            # Make new platepar
            elif (event.key() == QtCore.Qt.Key.Key_N) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
                self.makeNewPlatepar()

            # Show distortion
            elif (event.key() == QtCore.Qt.Key.Key_I) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
                self.toggleDistortion()
                self.tab.settings.updateShowDistortion()


            # Do a fit on the selected stars while in the star picking mode
            elif (event.key() == QtCore.Qt.Key.Key_Z) and ((modifiers == QtCore.Qt.KeyboardModifier.ControlModifier) \
                or (modifiers == (QtCore.Qt.KeyboardModifier.ControlModifier
                                  | QtCore.Qt.KeyboardModifier.ShiftModifier))):

                # If shift was pressed, reset distortion parameters to zero
                if modifiers == (QtCore.Qt.KeyboardModifier.ControlModifier | QtCore.Qt.KeyboardModifier.ShiftModifier):
                    print("Resetting the distortion coeffs and refitting...")
                    self.platepar.resetDistortionParameters()
                    self.first_platepar_fit = True

                self.fitPickedStars()

                print('Plate fitted!')

            # Pan the view left on screen (roll-aware)
            elif event.key() == QtCore.Qt.Key.Key_A:
                self.nudgeReferenceScreen(-1, 0)

            # Pan the view right on screen (roll-aware)
            elif event.key() == QtCore.Qt.Key.Key_D:
                self.nudgeReferenceScreen(+1, 0)

            # Pan the view up on screen (roll-aware)
            elif event.key() == QtCore.Qt.Key.Key_W:
                self.nudgeReferenceScreen(0, +1)

            # Pan the view down on screen (roll-aware)
            elif event.key() == QtCore.Qt.Key.Key_S:
                self.nudgeReferenceScreen(0, -1)



            # Move rotation parameter (plain Q only, not Shift+Q)
            elif event.key() == QtCore.Qt.Key.Key_Q and not (modifiers == QtCore.Qt.KeyboardModifier.ShiftModifier):
                self.platepar.pos_angle_ref -= self.key_increment
                self.platepar.rotation_from_horiz = rotationWrtHorizon(self.platepar)

                self.updateLeftLabels()
                self.updateStars()
                self.tab.param_manager.updatePlatepar()

            elif event.key() == QtCore.Qt.Key.Key_E:
                self.platepar.pos_angle_ref += self.key_increment
                self.platepar.rotation_from_horiz = rotationWrtHorizon(self.platepar)

                self.updateLeftLabels()
                self.updateStars()
                self.tab.param_manager.updatePlatepar()


            # Change image scale
            elif event.key() == QtCore.Qt.Key.Key_Up:
                self.platepar.F_scale *= 1.0 + self.key_increment/100.0

                self.updateLeftLabels()
                self.updateStars()
                self.tab.param_manager.updatePlatepar()

            elif event.key() == QtCore.Qt.Key.Key_Down:
                self.platepar.F_scale *= 1.0 - self.key_increment/100.0

                self.updateLeftLabels()
                self.updateStars()
                self.tab.param_manager.updatePlatepar()


            elif event.key() == QtCore.Qt.Key.Key_1:

                # Increment X offset
                self.platepar.x_poly_rev[0] += 0.5
                self.platepar.x_poly_fwd[0] += 0.5

                self.tab.param_manager.updatePlatepar()
                if self.tab.param_manager.fit_parameters.currentIndex() != 2:
                    self.tab.param_manager.fit_parameters.setCurrentIndex(0)
                self.updateStars()
                self.updateDistortion()

            elif event.key() == QtCore.Qt.Key.Key_2:

                # Decrement X offset
                self.platepar.x_poly_rev[0] -= 0.5
                self.platepar.x_poly_fwd[0] -= 0.5

                self.tab.param_manager.updatePlatepar()
                if self.tab.param_manager.fit_parameters.currentIndex() != 2:
                    self.tab.param_manager.fit_parameters.setCurrentIndex(0)
                self.updateStars()
                self.updateDistortion()

            elif event.key() == QtCore.Qt.Key.Key_3:

                # Increment Y offset
                self.platepar.y_poly_rev[0] += 0.5
                self.platepar.y_poly_fwd[0] += 0.5

                self.tab.param_manager.updatePlatepar()
                if self.tab.param_manager.fit_parameters.currentIndex() != 3:
                    self.tab.param_manager.fit_parameters.setCurrentIndex(1)
                self.updateStars()
                self.updateDistortion()

            elif event.key() == QtCore.Qt.Key.Key_4:

                # Decrement Y offset
                self.platepar.y_poly_rev[0] -= 0.5
                self.platepar.y_poly_fwd[0] -= 0.5

                self.tab.param_manager.updatePlatepar()
                if self.tab.param_manager.fit_parameters.currentIndex() != 3:
                    self.tab.param_manager.fit_parameters.setCurrentIndex(1)
                self.updateStars()
                self.updateDistortion()

            elif event.key() == QtCore.Qt.Key.Key_5:

                # Decrement X 1st order distortion
                self.platepar.x_poly_rev[1] -= 0.01
                self.platepar.x_poly_fwd[1] -= 0.01

                self.tab.param_manager.updatePlatepar()
                if self.tab.param_manager.fit_parameters.currentIndex() != 2:
                    self.tab.param_manager.fit_parameters.setCurrentIndex(0)
                self.updateStars()
                self.updateDistortion()

            elif event.key() == QtCore.Qt.Key.Key_6:

                # Increment X 1st order distortion
                self.platepar.x_poly_rev[1] += 0.01
                self.platepar.x_poly_fwd[1] += 0.01

                self.tab.param_manager.updatePlatepar()
                if self.tab.param_manager.fit_parameters.currentIndex() != 2:
                    self.tab.param_manager.fit_parameters.setCurrentIndex(0)
                self.updateStars()
                self.updateDistortion()

            elif event.key() == QtCore.Qt.Key.Key_7:

                # Decrement Y 1st order distortion
                self.platepar.y_poly_rev[2] -= 0.01
                self.platepar.y_poly_fwd[2] -= 0.01

                self.tab.param_manager.updatePlatepar()
                if self.tab.param_manager.fit_parameters.currentIndex() != 3:
                    self.tab.param_manager.fit_parameters.setCurrentIndex(1)
                self.updateStars()
                self.updateDistortion()

            elif event.key() == QtCore.Qt.Key.Key_8:

                # Increment Y 1st order distortion
                self.platepar.y_poly_rev[2] += 0.01
                self.platepar.y_poly_fwd[2] += 0.01

                self.tab.param_manager.updatePlatepar()
                if self.tab.param_manager.fit_parameters.currentIndex() != 3:
                    self.tab.param_manager.fit_parameters.setCurrentIndex(1)
                self.updateStars()
                self.updateDistortion()


            # Change extinction scale
            elif event.key() == QtCore.Qt.Key.Key_9:
                
                self.platepar.extinction_scale += 0.1

                self.tab.param_manager.updatePlatepar()
                self.onExtinctionChanged()

            elif event.key() == QtCore.Qt.Key.Key_0:

                self.platepar.extinction_scale -= 0.1

                if self.platepar.extinction_scale < 0:
                    self.platepar.extinction_scale = 0.0

                self.tab.param_manager.updatePlatepar()
                self.onExtinctionChanged()


            # Key increment
            elif event.key() == QtCore.Qt.Key.Key_Plus:

                if self.key_increment <= 0.091:
                    self.key_increment += 0.01
                elif self.key_increment <= 0.91:
                    self.key_increment += 0.1
                else:
                    self.key_increment += 1.0

                # Don't allow the increment to be larger than 20
                if self.key_increment > 20:
                    self.key_increment = 20

                self.updateLeftLabels()

            elif event.key() == QtCore.Qt.Key.Key_Minus:

                if self.key_increment <= 0.11:
                    self.key_increment -= 0.01
                elif self.key_increment <= 1.11:
                    self.key_increment -= 0.1
                else:
                    self.key_increment -= 1.0

                # Don't allow the increment to be smaller than 0
                if self.key_increment <= 0:
                    self.key_increment = 0.01

                self.updateLeftLabels()


            # Enter FOV centre
            elif event.key() == QtCore.Qt.Key.Key_V:

                # Load the new FOV centre
                data = self.getFOVcentre()

                if data is not None:

                    (
                        self.platepar.RA_d, 
                        self.platepar.dec_d, 
                        self.platepar.rotation_from_horiz, 
                        self.lenses
                    ) = data

                    # Compute the reference apparent Alt/Az (RA_d/dec_d are epoch of date, see
                    #   Platepar.computeRefAltAz). Not updateRefAltAz(): the loaded rotation wrt horizon
                    #   must survive until the position angle is derived from it below.
                    self.platepar.az_centre, self.platepar.alt_centre = self.platepar.computeRefAltAz()

                    # Compute the position angle
                    self.platepar.pos_angle_ref = rotationWrtHorizonToPosAngle(self.platepar, \
                        self.platepar.rotation_from_horiz)

                    # Check that the calibration parameters are within the nominal range
                    self.checkParamRange()

                    self.tab.param_manager.updatePlatepar()
                    self.updateLeftLabels()
                    self.updateStars()

            

            # Force distortion centre to image centre
            elif event.key() == QtCore.Qt.Key.Key_B:
                if self.platepar is not None:
                    # Use remapCoeffsForFlagChange to preserve distortion coefficients
                    new_value = not self.platepar.force_distortion_centre
                    self.platepar.remapCoeffsForFlagChange('force_distortion_centre', new_value)

                    self.tab.param_manager.updatePlatepar()
                    self.updateLeftLabels()
                    self.updateStars()
                    self.updateDistortion()
                    self.tab.param_manager.onIndexChanged()


            # Toggle equal aspect ratio for radial distortions
            elif event.key() == QtCore.Qt.Key.Key_G:

                if self.platepar is not None:
                    # Use remapCoeffsForFlagChange to preserve distortion coefficients
                    new_value = not self.platepar.equal_aspect
                    self.platepar.remapCoeffsForFlagChange('equal_aspect', new_value)

                    self.tab.param_manager.updatePlatepar()
                    self.updateLeftLabels()
                    self.updateStars()
                    self.updateDistortion()
                    self.tab.param_manager.onIndexChanged()


            # Toggle asymmetry correction for radial distortions
            elif event.key() == QtCore.Qt.Key.Key_Y:

                if self.platepar is not None:
                    # Use remapCoeffsForFlagChange to preserve distortion coefficients
                    new_value = not self.platepar.asymmetry_corr
                    self.platepar.remapCoeffsForFlagChange('asymmetry_corr', new_value)

                    self.tab.param_manager.updatePlatepar()
                    self.updateLeftLabels()
                    self.updateStars()
                    self.updateDistortion()
                    self.tab.param_manager.onIndexChanged()


            # Get initial parameters from astrometry.net (same as Auto Fit button)
            elif (event.key() == QtCore.Qt.Key.Key_X) and ((modifiers == QtCore.Qt.KeyboardModifier.ControlModifier) \
                or (modifiers == (QtCore.Qt.KeyboardModifier.ControlModifier
                                  | QtCore.Qt.KeyboardModifier.ShiftModifier))):

                # Use the same auto-fit path as the button (includes catalog balancing, quick alignment)
                self.autoFitAstrometryNet()

            # Test quick align with config mag limit (Shift+Q) - simulates CheckFit/ApplyRecalibrate
            elif (event.key() == QtCore.Qt.Key.Key_Q) and (modifiers == QtCore.Qt.KeyboardModifier.ShiftModifier):
                self.testQuickAlignWithConfigMagLimit()


            # Toggle showing detected stars
            elif event.key() == QtCore.Qt.Key.Key_C:
                self.toggleShowCalStars()
                self.tab.settings.updateShowCalStars()
                # updates image automatically


            # Save the point to the matched stars list by pressing Enter or Space

            elif (event.key() == QtCore.Qt.Key.Key_Return) or (event.key() == QtCore.Qt.Key.Key_Enter) \
                or (event.key() == QtCore.Qt.Key.Key_Space):

                if self.star_pick_mode:
                    # If the catalog star, planet, or geo point has been selected, save the pair to the list
                    if self.cursor.mode == 1:

                        # Star catalog points
                        if self.closest_type == 'catalog':
                            selected_coords = self.catalog_stars_filtered[self.closest_cat_star_indx]
                            self.closest_cat_star_indx = None

                            # Init a catalog star pair object
                            pair_obj = CatalogStar(*selected_coords)

                        # Planet points
                        elif self.closest_type == 'planet':
                            name, px, py, ra, dec, mag = self.planet_data[self.closest_planet_indx]
                            self.closest_planet_indx = None

                            # Init a planet point pair object
                            pair_obj = PlanetPoint(name, ra, dec, mag)

                        # Geo coordinates of the selected points
                        else:
                            selected_coords = self.geo_points[self.closest_geo_point_indx]

                            # Set a fixed value for star intensity and SNR
                            self.star_fwhm = 1.0
                            self.star_intensity = 10.0
                            self.star_snr = 1.0
                            self.star_saturated = False

                            # Init a geo point pair object
                            pair_obj = GeoPoint(self.geo_points_obj, self.closest_geo_point_indx)

                            self.closest_geo_point_indx = None


                        # Add the image/catalog pair to the list
                        self.paired_stars.addPair(self.x_centroid, self.y_centroid, self.star_fwhm,
                                self.star_intensity, pair_obj,
                                snr=self.star_snr, saturated=self.star_saturated)

                        # Switch back to centroiding mode
                        self.cursor.setMode(0)
                        self.updatePairedStars()

            elif event.key() == QtCore.Qt.Key_Escape:
                if self.star_pick_mode:
                    
                    # If the ESC is pressed when the star has been centroided, reset the centroid
                    self.resetStarPick()
                    self.updatePairedStars()

            # Show the photometry plot
            elif event.key() == QtCore.Qt.Key.Key_P and not modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:
                self.photometry(show_plot=True)

            # Show astrometry residuals plot
            elif event.key() == QtCore.Qt.Key.Key_L:
                if self.star_pick_mode:
                    self.showAstrometryFitPlots()


        # Handle key presses in the manual reduction mode
        elif self.mode == 'manualreduction':

            # Set photometry mode
            if (qmodifiers & QtCore.Qt.KeyboardModifier.ShiftModifier):
                self.cursor.setMode(2)

                # Don't pan the image while the photometry is being colored
                self.updatePanningEnabled()

            if event.key() == QtCore.Qt.Key.Key_P:
                self.showLightcurve()

            elif event.key() == QtCore.Qt.Key.Key_D or event.key() == QtCore.Qt.Key.Key_Space:
                self.nextImg(n=1)

            elif event.key() == QtCore.Qt.Key.Key_A:
                self.nextImg(n=-1)

            elif event.key() == QtCore.Qt.Key.Key_Up:
                self.nextImg(n=25)

            elif event.key() == QtCore.Qt.Key.Key_Down:
                self.nextImg(n=-25)

            elif event.key() == QtCore.Qt.Key.Key_Comma:
                if hasattr(self.img.img_handle, 'current_line'):
                    print('Current line: {}'.format(self.img.img_handle.current_line))
                    self.img.prevLine()

            elif event.key() == QtCore.Qt.Key.Key_Period:
                if hasattr(self.img.img_handle, 'current_line'):
                    print('Current line: {}'.format(self.img.img_handle.current_line))
                    self.img.nextLine()

            # Launch ASTRA GUI
            elif (event.key() == QtCore.Qt.Key.Key_K) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
                
                if ASTRA_IMPORTED:
                    
                    # If the ASTRA dialog does not exist, create it
                    if not hasattr(self, "astra_dialog") or self.astra_dialog is None:
                        
                        self.openAstraGUI()
                        self.astra_dialog.finished.connect(self.clearAstraDialogReference)
                        
                        if self.astra_config_params is not None:
                            self.astra_dialog.setConfig(self.astra_config_params)
                    
                    # If the dialog already exists, close it
                    else:
                        self.astra_config_params = self.astra_dialog.getConfig()
                        self.astra_dialog.close()
                        self.clearAstraDialogReference()

                else:
                    qmessagebox(title="ASTRA is not available",
                    message='ASTRA was not correctly imported, check pyswarms is installed.' '' \
                    'Aborted open ASTRA GUI process.',
                    message_type='error')

    def clearAstraDialogReference(self):
        """Clears the reference to the ASTRA GUI"""

        self.astra_dialog = None

    def clearAllPicks(self):
        """Clears the pick_list, and updates the GUI."""

        # Clear all picks
        self.pick_list = {}

        # Update GUI to remove drawn picks
        self.updatePicks()

    def openAstraGUI(self):
        """Opens the ASTRA dialog box on another thread to ensure SkyFit2 responsiveness."""

        # Launch the ASTRA Dialog on a seperate thread, with callbacks for buttons
        self.astra_dialog = launchASTRAGUI(
            run_astra_callback=None,
            run_kalman_callback=self.runKalmanFromConfig,
            run_load_callback=self.loadPicksFromFile,
            skyfit_instance=self
        )

        if self.astra_config_params is not None:
            self.astra_dialog.setConfig(self.astra_config_params)

        self.checkASTRACanRun()
        self.checkPickRevertCanRun()
        self.checkKalmanCanRun()
    
    def loadPicksFromFile(self, config):
        """Loads picks and associated values from either ECSV or DetApp txt file.
        args: 
            config (dict) : Config returned from the ASTRA GUI
        """

        # Unpack file path
        file_path = config["file_path"]

        # Check if the file path exists
        if not os.path.exists(file_path):
            print(f'ERROR: No Valid ECSV or .txt file selected')
            return
        
        # DetApp picks in a ev*.txt files
        if os.path.basename(file_path).startswith('ev') and os.path.basename(file_path).endswith('.txt'):
            
            # Create a temp pick_list
            pick_list = {}

            # Load all picks and indices from loadEvTxt
            pick_list = self.loadEvTxt(file_path)

        # Open ECSV file (even if it doesn't have an .ecsv extension)
        else:

            # Create a temp pick_list
            pick_list = {}

            # Load the picks and indices from loadECSV
            try:
                pick_list = self.loadECSV(file_path)

            except Exception as e:
                
                print(f'ERROR: Failed to load ECSV file {file_path}: {e}')
                qmessagebox(
                    title='ECSV Load Error',
                    message=f'Failed to load ECSV file {file_path}: {e}',
                    message_type="error"
                )
                return


        # Check if the returned values from load are None
        if pick_list is None:
            return # Warning was raised in loadEvTxt/loadECSV

        # Check if the pick list is empty
        if pick_list == {}:
            qmessagebox(
                title='Pick Load Error',
                message=f'No picks loaded from {file_path}',
                message_type="error"
            )
            return

        # Add previous picks to list, if the pick is non-empty
        if np.array(
            sorted(
            k for k in self.pick_list.keys()
            if (
                self.pick_list[k].get('x_centroid') is not None
                or self.pick_list[k].get('y_centroid') is not None
            )
            ),
            dtype=int
        ).size > 0:
            # Deep copy to avoid storing references to mutable objects
            self.previous_picks.append(copy.deepcopy(self.pick_list))

        # Update the main pick list & GUI
        self.clearAllPicks()
        self.pick_list = pick_list
        self.updateGreatCircle()

        # Print out added centroids
        for k in pick_list.keys():
            print(f'Added centroid at ({pick_list[k]["x_centroid"]},'
                  f' {pick_list[k]["y_centroid"]}) on frame {k}')

        # Finally update the GUI picks
        self.updatePicks()

        # Update Kalman/ASTRA Ready status if instance exists
        if hasattr(self, 'astra_dialog') and self.astra_dialog is not None:
            self.checkASTRACanRun()
            self.checkKalmanCanRun()
            self.checkPickRevertCanRun()

        # Send console and GUI updates
        print(f'Loaded {len(pick_list.keys())} picks from {file_path}!')

    def checkKalmanCanRun(self):
        """Checks if kalman filter can be run, updates astra GUI"""
        
        # Unpack picks with non-None values
        keys = np.array(
            sorted(
            k for k in self.pick_list.keys()
            if (
                self.pick_list[k].get('x_centroid') is not None
                or self.pick_list[k].get('y_centroid') is not None
            )
            ),
            dtype=int
        )

        # Enough points for a good run
        if keys.size >= 5:  
            tt = 'Ready to run.'
            self.astra_dialog.setKalmanStatus(True, tt)

        # Minimum amount of points to run
        elif keys.size >= 3:
            tt = 'Ready to run. WARNING: Kalman should be generally run with at least 5 points.'
            self.astra_dialog.setKalmanStatus("WARN", tt)

        # Not enough points to run
        else:
            tt = 'Not ready. Kalman requires at least 3 points (generally >= 5 points).'
            self.astra_dialog.setKalmanStatus(False, tt)

    def reverseASTRAPicks(self):
        """Reverts the ASTRA picks to the previous state of picks."""
        
        # Only revert if picks are non-empty
        if not self.previous_picks == []:

            # Pop newest pick off stack
            old_picks = self.previous_picks.pop()

            # Clear old picks
            self.clearAllPicks()

            # Restore old picks
            for frame_num in old_picks.keys():
                self.pick_list[frame_num] = old_picks[frame_num]

            # Update picks in GUI
            self.updateGreatCircle()
            self.updatePicks()

            # Print out reverted picks confirmation
            print(f'Reverted picks to previous state with {len(old_picks.keys())} picks.')
        
        # Update if picks can be reverted again
        self.checkASTRACanRun()
        self.checkKalmanCanRun()
        self.checkPickRevertCanRun()
            
    def checkPickRevertCanRun(self):
        """Checks if reverseASTRAPicks() can be run, connected to ASTRA GUI"""

        if self.previous_picks == []:
            # If previous picks are empty, set revert status to False
            self.astra_dialog.setRevertStatus(False)
        else:
            # If previous picks are not empty, set revert status to True
            self.astra_dialog.setRevertStatus(True)

    def checkASTRACanRun(self):
        """Checks if ASTRA can be run, updates astra GUI"""

        # Instantiate boolean vars
        middle_points_bool = False
        ending_points_bool = False
        middle_includes_ends_bool = False
        middle_includes_both_ends_bool = False

        # Only include keys where x_centroid or y_centroid is not None
        keys = np.array(
            sorted(
            k for k in self.pick_list.keys()
            if (
                self.pick_list[k].get('x_centroid') is not None
                or self.pick_list[k].get('y_centroid') is not None
            )
            ),
            dtype=int
        )

        if keys.size >= 3:

            # True where [k[i], k[i+1], k[i+2]] are consecutive integers
            triples = (keys[:-2] + 1 == keys[1:-1]) & (keys[:-2] + 2 == keys[2:])

            # indices i that start a consecutive triple
            i_triples = np.where(triples)[0]

            # exclude triples that touch the first or last key in the whole list
            # i == 0 uses the very first key; i+2 == len(keys)-1 uses the very last
            inner = i_triples[(i_triples > 0) & (i_triples + 2 < len(keys) - 1)]

            middle_points_bool = inner.size > 0

            middle_includes_ends_bool = i_triples.size > 0

            if keys.size == 3 and middle_includes_ends_bool:
                middle_includes_both_ends_bool = True

        else:
            middle_points_bool = False
            middle_includes_ends_bool = False

        # True if there are ending points which are not part of any sequence of picks (distinct)
        ending_points_bool = True if (len(keys) >= 2 and keys[0] + 1 != keys[-1]) else False

        # If there are only three points
        if middle_includes_both_ends_bool:
            tt = "Ready to run. WARNING: Three middle picks includes both endpoints, " \
            "ASTRA will only process the three points"
            self.astra_dialog.setASTRAStatus('WARN', tt)

        # If there are not enough consecutive points
        elif middle_points_bool:
            # Picks include three in middle, and two endpoints
            tt = "Ready to run, there are at least three consecutive points and two endpoints"
            self.astra_dialog.setASTRAStatus(True, tt)
        
        # If the three middle points includes one, but not both endpoints
        elif middle_includes_ends_bool:
            # Picks include three in the middle, which are part of the endpoints
            tt = "Ready to run. WARNING: Three consecutive middle points includes end-points - " \
            "ASTRA will stop at either beginning/end of middle points."
            self.astra_dialog.setASTRAStatus('WARN', tt)
        
        else:
            # If there are only distinct ending points selected, and no consequitive middle points
            if ending_points_bool:
                tt = "Not ready. End points selected, please pick three consecutive frames at high-SNR."
                self.astra_dialog.setASTRAStatus(False, tt)
            # If there are no picks, or no messages triggered (not ready)
            else:
                tt = "Not ready. Select three consecutive frames at high SNR, " \
                "and the start/end frames of the streak"
                self.astra_dialog.setASTRAStatus(False, tt)

    def prepareASTRAData(self, astra_config):
        """Prepares data from SkyFit2 class vars for ASTRA"""

        print("Running ASTRA with:", astra_config)

        # Sort pick list according to keys
        self.pick_list = dict(sorted(self.pick_list.items()))

        # Load the keys for picks which are not empty (not just photometry picks)
        pick_frame_indices = np.array(
            [key for key in self.pick_list.keys()
             if self.pick_list[key]['x_centroid'] is not None 
             and self.pick_list[key]['y_centroid'] is not None],
            dtype=int
        )

        # Prepare pick_dict (keys -> frame indexes, values include x,y centroid)

        pick_dict = {i : {
            "x_centroid" : self.pick_list[i]['x_centroid'],
            "y_centroid" : self.pick_list[i]['y_centroid']
                } for i in pick_frame_indices}


        # Prepare the flat to be passed to ASTRA
        flat = None
        if self.flat_struct is not None:
            flat = copy.deepcopy(self.flat_struct)
            flat.flat_img = flat.flat_img.T

        # Prepare the dark to be passed to ASTRA
        dark = None
        if self.dark is not None:
            dark = copy.deepcopy(self.dark)
            dark = dark.T

        # Package data for ASTRA - import later using dict comprehension
        data_dict = {
            "img_obj" : self.img_handle,
            "pick_dict" : pick_dict,
            "astra_config" : astra_config,
            "data_path" : self.dir_path,
            "config" : self.config,
            "dark" : dark,
            "flat" : flat
        }

        return data_dict


    def integrateASTRAResults(self, astra):
        """Integrates ASTRA results into the SkyFit2 instance."""

        # Add previous picks to list
        if np.array(
            sorted(
            k for k in self.pick_list.keys()
            if (
                self.pick_list[k].get('x_centroid') is not None
                or self.pick_list[k].get('y_centroid') is not None
            )
            ),
            dtype=int
        ).size > 0:
            # Deep copy to avoid storing references to mutable objects
            self.previous_picks.append(copy.deepcopy(self.pick_list))

        # Add ASTRA picks to the pick list
        self.clearAllPicks()  # Clear previous picks

        # Get and set pick_list from ASTRA
        self.pick_list = astra.getResults(skyfit_format=True)

        # Print added message
        for pick_frame, pick in self.pick_list.items():
            print(f'Added centroid at ({pick["x_centroid"]}, {pick["y_centroid"]}) '
                  f'on frame {pick_frame}')

        # Update picks on GUI and update greatCircle
        self.updateGreatCircle()
        self.updatePicks()

        # Update Kalman/ASTRA Ready status if instance exists
        if hasattr(self, 'astra_dialog') and self.astra_dialog is not None:
            self.checkASTRACanRun()
            self.checkKalmanCanRun()
            self.checkPickRevertCanRun()

        # Print message telling ASTRA has been run
        print(f'Loaded {astra.getTotalPicks()} Picks from ASTRA! '
              f'Minimum SNR of {astra.getMinSnr()}')

    def setMessageBox(self, title, message, type):
        """Target function for ASTRA_GUI to set message boxes."""
        qmessagebox(title=title, message=message, message_type=type)

    def runKalmanFromConfig(self, astra_config, progress_callback=None):
        """Runs the Kalman filter with the given ASTRA configuration."""

        print("Running Kalman with:", astra_config)

        if progress_callback is not None:
            progress_callback(0)

        # Take only keys of non-empty picks (not just photometry), maintaining order
        ordered_keys = [key for key, _ in sorted(self.pick_list.items())]
        pick_frame_indices = [
            key for key in ordered_keys
            if self.pick_list[key]['x_centroid'] is not None
            and self.pick_list[key]['y_centroid'] is not None
        ]

        # Prepare measurements and times for Kalman filter
        measurements = [
            (self.pick_list[key]['x_centroid'], self.pick_list[key]['y_centroid'])
            for key in pick_frame_indices
        ]
        times = [self.img_handle.currentFrameTime(key, dt_obj=True) for key in pick_frame_indices]

        # Extract kalman settings from astra_config
        sigma_xy = astra_config['kalman']['sigma_xy (px)']
        perc_sigma_vxy = astra_config['kalman']['sigma_vxy (%)']
        monotonicity = astra_config['kalman']['Monotonicity']
        save_stats_results = astra_config['kalman']['save results']

        # Run Kalman on the ASTRA instance, extract new picks
        kalman = KalmanFilter(
            sigma_xy=sigma_xy,
            perc_sigma_vxy=perc_sigma_vxy,
            measurements=measurements,
            times=times,
            monotonicity=monotonicity,
            save_stats_results=save_stats_results,
            save_path=self.dir_path
        )

        xypicks = kalman.getPicks()

        if progress_callback is not None:
            progress_callback(100)

        return {
            'frame_indices': pick_frame_indices,
            'xypicks': xypicks.tolist(),
            'save_results': save_stats_results,
        }

    def applyKalmanResults(self, kalman_result):
        """Integrates Kalman smoothing results into the SkyFit2 instance."""

        if not kalman_result:
            return

        frame_indices = kalman_result.get('frame_indices', [])
        xypicks = kalman_result.get('xypicks', [])
        save_results = kalman_result.get('save_results', 'false')

        # Add previous picks to list
        if np.array(
            sorted(
                k for k in self.pick_list.keys()
                if (
                    self.pick_list[k].get('x_centroid') is not None
                    or self.pick_list[k].get('y_centroid') is not None
                )
            ),
            dtype=int
        ).size > 0:
            # Deep copy to avoid storing references to mutable objects
            self.previous_picks.append(copy.deepcopy(self.pick_list))

        # Print message to show Kalman has been applied
        print(f'Kalman filter applied to {len(xypicks)} picks!')

        # Adjust all picks positions
        for frame_number, pick in zip(frame_indices, xypicks):
            frame_number = int(frame_number)
            if frame_number in self.pick_list:
                self.pick_list[frame_number]["x_centroid"] = pick[0]
                self.pick_list[frame_number]["y_centroid"] = pick[1]

                # Print adjustment message
                print(f'Adjusted centroid at ({pick[0]}, {pick[1]}) on frame {frame_number}')

        # Update picks on GUI and greatCircle
        self.updateGreatCircle()
        self.updatePicks()

        # Update kalman/astra readiness if instance exists
        if hasattr(self, 'astra_dialog') and self.astra_dialog is not None:
            self.checkASTRACanRun()
            self.checkKalmanCanRun()
            self.checkPickRevertCanRun()

        # Print message showing kalman finished
        if str(save_results).lower() == 'true':
            print(f'Saved to CSV & Loaded {len(frame_indices)} Picks from Kalman Smoothing.')
        else:
            print(f'Loaded {len(frame_indices)} Picks from Kalman Smoothing!')

    def loadEvTxt(self, txt_file_path):
        """
        Loads the Ev*.txt file and adds the relevant info to pick_list
        Args:
            txt_file_path (str): Path to the Ev*.txt file to load
        Returns:
            picks (dict): (N : [8]) dict following same format as self.pick_list 
        """

        picks = [] # (N, x, y) array of picks
        pick_frame_indices = [] # (N,) array of frame indices

        # Temp bool to extract header line
        first_bool = False

        # Wrap in try except for uncaught errors
        try:
            # Opens and parses pick file
            with open(txt_file_path, 'r') as file:
                for i, line in enumerate(file):
                    if line.strip() and not line.startswith('#'):

                        # Clean the line
                        line = [part.strip() for part in line.split() if part]

                        # Unpack the header
                        if first_bool == False:
                            first_bool = True

                            # Unpack header info
                            column_names = [part.strip() for part in temp_line.split()[1:] if part]

                            # Extract indices
                            frame_number_idx = column_names.index('fr') if 'fr' in column_names else None
                            x_centroid_idx = column_names.index('cx') if 'cx' in column_names else None
                            y_centroid_idx = column_names.index('cy') if 'cy' in column_names else None

                            # Raise error if not found in txt file
                            if frame_number_idx is None or x_centroid_idx is None or y_centroid_idx is None:
                                qmessagebox(title="TXT File Format Error", 
                                            message="TXT file must contain 'fr', 'cx', and 'cy' columns.",
                                            message_type="error")
                                return None
                        
                        else:
                            # Unpack the pick
                            frame_number = int(line[frame_number_idx])
                            cx, cy = float(line[x_centroid_idx]), float(line[y_centroid_idx])

                            picks.append({
                                'x_centroid': cx,
                                'y_centroid': cy,
                                'mode' : 1,
                                'intensity_sum' : 1,
                                'photometry_pixels' : None,
                                'background_intensity' : 0,
                                'snr' : 1,
                                'saturated' : False,
                            })
                            pick_frame_indices.append(frame_number)

                    # Store a temp line to hit previous for col names
                    temp_line = line

            # Pack picks in self.pick_list format
            pick_list = {frame: pick for frame, pick in zip(pick_frame_indices, picks)}

            return pick_list

        # Raise error message
        except Exception as e:
            qmessagebox(title="File Read Error", 
                        message=f"Unknown Error reading TXT file, check correct file loaded.: {str(e)}",
                        message_type="error")
            return None

    def loadECSV(self, ECSV_file_path):
        """
        Loads the ECSV file and adds the relevant info to pick_list
        Args:
            ECSV_file_path (str): Path to the ECSV file to load
        Returns:
            picks (dict): (N : [8]) dict following same format as self.pick_list 
        """

        # Instantiate arrays to be populated
        picks = []  # N x args_dict array for addCentroid
        pick_frame_indices = []  # (N,) array of frame indices
        pick_frame_times = []  # (N,) array of frame times

        # wrap in try except to catch unknown errors
        try:
            # Opens and parses the ECSV file
            with open(ECSV_file_path, 'r') as file:

                # Read the file contents
                contents = file.readlines()
        
                # Temp bool to get the column names
                first_bool = False

                # Process the contents
                for line in contents:

                    # Clean the line
                    line = [part.strip() for part in line.split(',') if part]

                    # Skip header lines
                    if line[0].startswith('#'):
                        continue

                    if first_bool == False:
                        # Set first bool to True so header is not unpacked twice
                        first_bool = True

                        # Unpack column names
                        column_names = line

                        # Map column names to their indices
                        pick_frame_times_idx = column_names.index('datetime') if 'datetime' in column_names \
                                                                                        else None
                        x_ind = column_names.index('x_image') if 'x_image' in column_names \
                                                                                        else None
                        y_ind = column_names.index('y_image') if 'y_image' in column_names \
                                                                                        else None
                        background_ind = column_names.index('background_pixel_value') \
                                                        if 'background_pixel_value' in column_names else None
                        sat_ind = column_names.index('saturated_pixels') if 'saturated_pixels' in column_names \
                                                                                        else None
                        snr_ind = column_names.index('snr') if 'snr' in column_names else None

                        # Ensure essential values are in the ECSV
                        if x_ind is None or y_ind is None or pick_frame_times_idx is None:
                            qmessagebox(title="ECSV File Format Error", 
                                        message="ECSV file must contain 'x_image', 'y_image', "
                                        "and 'datetime' columns.",
                                        message_type="error")
                            return None

                        continue

                    else:
                        # Unpack line

                        # Populate arrays
                        cx, cy = float(line[x_ind]), float(line[y_ind])
                        background = float(line[background_ind]) if background_ind is not None else 0
                        saturated = bool(line[sat_ind]) if sat_ind is not None else False
                        snr = float(line[snr_ind]) if snr_ind is not None else 1
                        pick_frame_times.append(datetime.datetime.strptime(line[pick_frame_times_idx], 
                                                                           '%Y-%m-%dT%H:%M:%S.%f'))

                        # Load in pick parameters, use default for other values 
                        picks.append({
                            'x_centroid': cx,
                            'y_centroid': cy,
                            'mode': 1,
                            'intensity_sum': 1,
                            'photometry_pixels': None,
                            'background_intensity': background,
                            'snr': snr,
                            'saturated': saturated,
                        })

            # Converts times into frame indices, accounting for floating-point errors
            pick_frame_indices = []
            frame_count = self.img_handle.total_frames
            time_idx = 0
            for i in range(frame_count):
                frame_time = self.img_handle.currentFrameTime(frame_no=i, dt_obj=True)
                time = pick_frame_times[time_idx]
                if frame_time == time or \
                    frame_time == time + datetime.timedelta(microseconds=1) or \
                    frame_time == time - datetime.timedelta(microseconds=1):
                    pick_frame_indices.append(i)
                    time_idx += 1
                if time_idx >= len(pick_frame_times):
                    break

            # if arrays are different dimensions raise error
            if len(picks) != len(pick_frame_indices):
                qmessagebox(title="Pick/Frame Index Mismatch",
                            message="Mismatch between number of picks and frame indices. " \
                            "Please check the ECSV file for frame-time mismatch errors.",
                            message_type="error")
                return None
            pick_list = {frame: pick for frame, pick in zip(pick_frame_indices, picks)}

            return pick_list
        
        # Raise error box
        except Exception as e:
            qmessagebox(title='File Read Error',
                        message=f"Unknown Error reading ECSV file, check correct file loaded.: {str(e)}",
                        message_type="error")
            return None


    def keyReleaseEvent(self, event):
        
        try:
            self.keys_pressed.remove(event.key())
        except ValueError:
            pass  # this will happen for key presses that are not passed to keypressevent (taken by menu hotkey)
        
        modifiers = QtWidgets.QApplication.keyboardModifiers()
        qmodifiers = QtWidgets.QApplication.queryKeyboardModifiers()

        if self.mode == 'skyfit':
            pass
        else:
            if qmodifiers != QtCore.Qt.KeyboardModifier.ShiftModifier:
                self.cursor.setMode(0)

                # Re-enable panning after the photometry coloring is done
                self.updatePanningEnabled()


    def wheelEvent(self, event, axis=None):
        """ Change star selector aperture on scroll. """
        
        # Read the wheel direction
        try:
            delta = event.delta()
        except AttributeError:
            delta = event.angleDelta().y()   

        modifier = QtWidgets.QApplication.keyboardModifiers()

        # Handle scroll events
        if self.img_frame.sceneBoundingRect().contains(event.pos()):

            # Brush mode + Shift: scroll changes brush size; bare scroll falls through to zoom
            if self.mask_brush_mode and (modifier & QtCore.Qt.KeyboardModifier.ShiftModifier):
                step = max(1, self.mask_brush_radius // 10)
                if delta > 0:
                    self.mask_brush_radius = min(200, self.mask_brush_radius + step)
                elif delta < 0:
                    self.mask_brush_radius = max(1, self.mask_brush_radius - step)
                self.brush_cursor.setRadius(self.mask_brush_radius)
                self.tab.mask.brush_size_slider.blockSignals(True)
                self.tab.mask.brush_size_slider.setValue(self.mask_brush_radius)
                self.tab.mask.brush_size_value.setText(str(self.mask_brush_radius))
                self.tab.mask.brush_size_slider.blockSignals(False)
                return

            # If control is pressed in star picking mode, change the size of the aperture
            elif (modifier & QtCore.Qt.KeyboardModifier.ControlModifier) and self.star_pick_mode:

                # Increase aperture size
                if delta < 0:
                    self.scrolls_back = 0
                    self.star_aperture_radius += 0.5
                    self.cursor.setRadius(self.star_aperture_radius)
                    self.cursor2.setRadius(self.star_aperture_radius)

                # Decrease aperture size
                elif delta > 0 and self.star_aperture_radius > 1:
                    self.scrolls_back = 0
                    self.star_aperture_radius -= 0.5
                    self.cursor.setRadius(self.star_aperture_radius)
                    self.cursor2.setRadius(self.star_aperture_radius)

            else:

                # Unzoom the image
                if delta < 0:

                    # Check if already at full zoom-out (at limits)
                    x_range, y_range = self.img_frame.viewRange()
                    x_limits = self.img_frame.state['limits']['xLimits']
                    y_limits = self.img_frame.state['limits']['yLimits']
                    at_limits = (x_limits == [round(x, 8) for x in x_range] or
                                 y_limits == [round(y, 8) for y in y_range])

                    if at_limits:
                        # Already at full zoom - recenter the image
                        self.img_frame.autoRange(padding=0)
                    else:
                        # Normal zoom out
                        self.img_frame.wheelEventModified(event, axis)

                # Zoom in the image
                elif delta > 0:
                    self.scrolls_back = 0
                    self.img_frame.wheelEventModified(event, axis)



    def panStepDeg(self):
        """ FOV-relative WASD pan step in angular degrees.

            The pan step is decoupled from the absolute-degree meaning of key_increment (which is shared
            with the rotation/scale/distortion keys) and is instead a fraction of the FOV diagonal, so a
            press feels equally responsive on a narrow lens and on an all-sky camera. key_increment still
            acts as a relative sensitivity knob via the +/- keys.
        """

        REF_INCREMENT = 1.0     # key_increment value at which the pan step equals BASE_FRACTION of the FOV
        BASE_FRACTION = 0.04    # fraction of the FOV diagonal moved per press at the default increment
        MIN_STEP = 0.002        # deg, lower clamp so the step never collapses to zero
        MAX_STEP = 60.0         # deg, upper clamp so a single press can't fling the pointing across the sky

        fov_h, fov_v = computeFOVSize(self.platepar)
        fov_diag = np.hypot(fov_h, fov_v)

        step = (self.key_increment/REF_INCREMENT)*BASE_FRACTION*fov_diag

        return float(min(max(step, MIN_STEP), MAX_STEP))


    def nudgeReferenceScreen(self, screen_dx, screen_dy):
        """ Pan the FOV reference pointing in an on-screen direction (roll-aware).

        Arguments:
            screen_dx: [float] Screen direction X (+1 = right, -1 = left, 0 = none).
            screen_dy: [float] Screen direction Y (+1 = up, -1 = down, 0 = none).
        """

        # Convert the requested screen direction into a change of the apparent reference az/alt. The step
        # magnitude is FOV-relative (panStepDeg) and the direction is roll-independent. The image view is
        # Y-inverted for display (img_frame.invertY()), so image +Y is screen down.
        step = self.panStepDeg()
        d_az, d_alt = screenNudgeToAzAltDelta(self.platepar, screen_dx, screen_dy, step, screen_y_sign=-1)

        # Skip degenerate / no-op nudges so the UI isn't churned
        if (d_az == 0.0) and (d_alt == 0.0):
            return

        # Decide how the camera roll is carried. Away from the zenith/nadir we keep the rotation w.r.t.
        # horizon fixed (preserve_rotation) so the horizon stays level while panning azimuth. Close to a
        # pole that solver is degenerate and traps the pointing, so there we hold the celestial roll
        # (skip_rot_update) instead, which lets the pointing cross the pole cleanly with the horizon
        # rotation flipping by ~180 deg. The threshold is at least 5 deg from the pole, and at least one
        # step (so the crossing press itself is handled in the pole regime).
        near_pole = (90.0 - abs(self.platepar.alt_centre)) < max(step, 5.0)

        self.platepar.az_centre += d_az
        self.platepar.alt_centre += d_alt

        self.checkParamRange()

        if near_pole:
            self.platepar.updateRefRADec(skip_rot_update=True)
        else:
            self.platepar.updateRefRADec(preserve_rotation=True)
        self.checkParamRange()

        # Keep the stored rotation-w.r.t.-horizon in sync with the new pointing for the labels/indicator
        self.platepar.rotation_from_horiz = rotationWrtHorizon(self.platepar)

        self.tab.param_manager.updatePlatepar()
        self.updateLeftLabels()
        self.updateStars()


    def checkParamRange(self):
        """ Checks that the astrometry parameters are within the allowed range. """

        # Right ascension should be within 0-360
        self.platepar.RA_d = (self.platepar.RA_d + 360)%360

        # Keep the declination in the allowed range
        if self.platepar.dec_d >= 90:
            self.platepar.dec_d = 89.999

        if self.platepar.dec_d <= -90:
            self.platepar.dec_d = -89.999


        # Right ascension should be within 0-360
        self.platepar.az_centre = (self.platepar.az_centre + 360)%360

        # Keep the declination in the allowed range
        if self.platepar.alt_centre >= 90:
            self.platepar.alt_centre = 89.999

        if self.platepar.alt_centre <= -90:
            self.platepar.alt_centre = -89.999


    def resetStarPick(self):
        """ Call when finished starpicking """
        if self.cursor.mode:
            self.x_centroid = None
            self.y_centroid = None
            self.star_fwhm = None
            self.snr_centroid = None
            self.saturated_centroid = False
            self.star_intensity = None
            self.star_snr = None
            self.star_saturated = False
            self.cursor.setMode(0)
            self.updatePairedStars()

    def toggleZoomWindow(self):
        """ Toggle whether to show the zoom window """
        self.show_zoom_window = not self.show_zoom_window
        if self.show_zoom_window:
            self.v_zoom.show()
        else:
            self.v_zoom.hide()

    def toggleInfo(self):
        """ Show/hide the on-image overlays: the top-left info panel and, while picking, the
        star-picking key hints.

        (The full keyboard reference and workflow guide live in the right-hand "Help" tab.)
        """

        show = not self.label1.isVisible()

        if show:
            self.label1.show()
            # Only show the picking hints when actually in star-pick mode
            if self.star_pick_mode:
                self.star_pick_info.show()
        else:
            self.label1.hide()
            self.star_pick_info.hide()

        # Shift the zoom window so it doesn't overlap the info panel
        if self.v_zoom_left:
            if self.label1.isVisible():
                self.v_zoom.move(QtCore.QPoint(int(self.label1.boundingRect().width()), 0))
            else:
                self.v_zoom.move(QtCore.QPoint(0, 0))


    def _raiseHelpTab(self):
        """ Select and maximise the Help tab. Returns True if the tab exists. """

        help_index = self.tab.tabIndexOf(self.tab.help)
        if help_index == -1:
            return False
        self.tab.setCurrentIndex(help_index)
        self.tab.index = help_index
        self.tab.maximized = True
        self.tab.applyTabWidth()
        return True


    def openHelp(self):
        """ Open the Help tab at its home page (menu / Shift+F1). """

        if self._raiseHelpTab():
            self.tab.help.showHome()


    def openHelpTopic(self, topic_id):
        """ Select and maximise the Help tab, then open a specific help topic page. """

        if self._raiseHelpTab():
            self.tab.help.showTopic(topic_id)


    def openKeyboardReference(self):
        """ Open the keyboard reference for the current mode (Help menu / Ctrl+/). """

        self.openHelpTopic(shortcutsTopicId(self))


    def toggleImageType(self):
        """ Toggle between the maxpixel and avepixel. """
        if self.img.img_handle.input_type == 'dfn':
            return

        if self.img_type_flag == 'maxpixel':
            self.img_type_flag = 'avepixel'
        else:
            self.img_type_flag = 'maxpixel'

        self.img_zoom.loadImage(self.mode, self.img_type_flag)
        self.img.loadImage(self.mode, self.img_type_flag)

        self.img.setLevels(self.tab.hist.getLevels())
        self.img_zoom.setLevels(self.tab.hist.getLevels())
        self.updateLeftLabels()

    def updateConstellations(self):
        """ Projects and draws constellation lines. """

        if self.constellation_data is None:
            return

        # Get current JD time
        jd = date2JD(*self.img_handle.currentTime())

        # Unpack constellation data
        from_ra, from_dec = self.constellation_data[:, 0], self.constellation_data[:, 1]
        to_ra, to_dec = self.constellation_data[:, 2], self.constellation_data[:, 3]
        
        # 0. Generate FOV polygon
        w = self.platepar.X_res
        h = self.platepar.Y_res
        fov_poly = []

        if self.fov_poly_cache is not None and self.fov_poly_jd == jd:
            fov_poly = self.fov_poly_cache
        else:
            # Define edges: (x1, y1) -> (x2, y2)
            edges = [
                ((0, 0), (w, 0)),   # Top
                ((w, 0), (w, h)),   # Right
                ((w, h), (0, h)),   # Bottom
                ((0, h), (0, 0))    # Left
            ]
            
            samples_per_side = 10
            
            try:
                for (x_start, y_start), (x_end, y_end) in edges:
                    xs = np.linspace(x_start, x_end, samples_per_side, endpoint=False)
                    ys = np.linspace(y_start, y_end, samples_per_side, endpoint=False)
                    
                    # Prepare inputs
                    n = len(xs)
                    jd_arr = [jd]*n
                    level_arr = [1]*n
                    
                    _, r_arr, d_arr, _ = xyToRaDecPP(jd_arr, xs, ys, level_arr, self.platepar, jd_time=True, extinction_correction=False)
                    
                    for r, d in zip(r_arr, d_arr):
                        fov_poly.append((r, d))
                        
                # Update cache
                self.fov_poly_cache = fov_poly
                self.fov_poly_jd = jd
                
            except Exception as e:
                print(f"Error computing FOV polygon for constellations: {e}")
                return

        # 1. Filter using sphericalPolygonCheck
        # Check start and end points
        # If either is inside, keep the line
        test_points_from = np.c_[from_ra, from_dec]
        test_points_to = np.c_[to_ra, to_dec]
        
        mask_from = np.array(sphericalPolygonCheck(fov_poly, test_points_from))
        mask_to = np.array(sphericalPolygonCheck(fov_poly, test_points_to))
        
        # Keep line if EITHER endpoint is inside
        mask = mask_from | mask_to

        if np.any(mask):
            from_x, from_y = raDecToXYPP(from_ra[mask], from_dec[mask], jd, self.platepar)
            to_x, to_y = raDecToXYPP(to_ra[mask], to_dec[mask], jd, self.platepar)

            # 2. Filter based on image bounds (keep as redundant safety or remove?)
            # Spherical check is accurate, but projection might still yield points slightly outside
            # which is fine. The previous bounds check was mostly for the angular filter artifacts.
            # We can relax it or remove it, but let's keep a loose one just in case.
            
            margin = 200 # Larger margin to allow lines entering from outside
            in_bounds_from = (from_x > -margin) & (from_x < w + margin) & (from_y > -margin) & (from_y < h + margin)
            in_bounds_to = (to_x > -margin) & (to_x < w + margin) & (to_y > -margin) & (to_y < h + margin)
            mask_bounds = in_bounds_from | in_bounds_to
            
            from_x = from_x[mask_bounds]
            from_y = from_y[mask_bounds]
            to_x = to_x[mask_bounds]
            to_y = to_y[mask_bounds]

            if len(from_x) > 0:
                # Interleave start and end points
                pts_x = np.empty((from_x.size + to_x.size,), dtype=from_x.dtype)
                pts_x[0::2] = from_x
                pts_x[1::2] = to_x

                pts_y = np.empty((from_y.size + to_y.size,), dtype=from_y.dtype)
                pts_y[0::2] = from_y
                pts_y[1::2] = to_y
                
                self.constellation_lines_bg.setData(pts_x, pts_y)
                self.constellation_lines_bg.show()

                self.constellation_lines_fg.setData(pts_x, pts_y)
                self.constellation_lines_fg.show()
            else:
                self.constellation_lines_bg.hide()
                self.constellation_lines_fg.hide()
            
        else:
            self.constellation_lines_bg.hide()
            self.constellation_lines_fg.hide()


    def toggleShowCatStars(self):
        """ Toggle showing/hiding catalog stars, planets, and related overlays. """
        self.catalog_stars_visible = not self.catalog_stars_visible

        # Hide markers if disabling
        if not self.catalog_stars_visible:
            self.cat_star_markers.hide()
            self.cat_star_markers2.hide()
            self.geo_markers.hide()
            self.geo_markers2.hide()
            # Hide planets
            self.planet_markers.hide()
            self.planet_markers2.hide()
            self.planet_labels.hide()

        else:
            self.cat_star_markers.show()
            self.cat_star_markers2.show()
            self.geo_markers.show()
            self.geo_markers2.show()
            # Show planets
            self.planet_markers.show()
            self.planet_markers2.show()
            self.planet_labels.show()

        # Note: spectral_type_text_list visibility is handled in updateStars()

        # Redraw
        self.updateStars()

        # Update the checkbox
        self.tab.settings.updateShowCatStars()

    def toggleShowSpectralType(self):
        """ Toggle showing/hiding spectral types. """
        self.show_spectral_type = not self.show_spectral_type

        # Redraw (handles visibility)
        self.updateStars()

        # Update the checkbox
        self.tab.settings.updateShowSpectralType()

    def toggleShowStarNames(self):
        """ Toggle showing/hiding star names. """
        self.show_star_names = not self.show_star_names

        # Redraw (handles visibility)
        self.updateStars()

        # Update the checkbox
        self.tab.settings.updateShowStarNames()

    def toggleApparentMagCorr(self):
        """ Toggle apparent magnitude correction for catalog star display. """
        self.apparent_mag_corr_enabled = not self.apparent_mag_corr_enabled
        self.updateStars()
        self.tab.settings.updateApparentMagCorr()

    def onLabelMagLimitChanged(self, value):
        """ Handle change in label magnitude limit setting. """
        self.label_mag_limit = value
        # Clear cache since we might show different stars now
        self._star_label_cache = {}
        # Redraw if labels are visible
        if self.show_star_names or self.show_spectral_type:
            self.updateStars()

    def onGeoMarkerScaleChanged(self, value):
        """ Handle change in the geo point marker size multiplier. """

        self.geo_marker_scale = value

        # Only the marker size changes, so there is no need for a full redraw
        self.updateGeoMarkerSize()

    def toggleShowConstellations(self):
        """ Toggle showing/hiding constellation lines. """
        self.show_constellations = not self.show_constellations

        # Force update
        if self.show_constellations:
            self.updateConstellations()
        else:
            self.constellation_lines_bg.hide()
            self.constellation_lines_fg.hide()

        # Update the checkbox
        self.tab.settings.updateShowConstellations()

    def toggleShowSelectedStars(self):
        """ Toggle whether to show the selected stars """
        self.selected_stars_visible = not self.selected_stars_visible
        if self.selected_stars_visible:
            self.sel_cat_star_markers.show()
            self.sel_cat_star_markers2.show()
            self.residual_lines_astro.show()
            self.residual_lines_img.show()
        else:
            self.sel_cat_star_markers.hide()
            self.sel_cat_star_markers2.hide()
            self.residual_lines_astro.hide()
            self.residual_lines_img.hide()

        self.photometry()

    def syncHotPixelMarkerVisibility(self):
        """ Show the amber hot pixel rings only while both the detected stars and the hot pixel
            toggles are on. """

        visible = self.draw_calstars and getattr(self, 'draw_hotpixels', True)

        for markers in self.hotpixel_marker_items:
            if visible:
                markers.show()
            else:
                markers.hide()


    def toggleShowHotPixels(self):
        """ Toggle the amber hot pixel rings independently of the detected stars. """
        self.draw_hotpixels = not getattr(self, 'draw_hotpixels', True)
        self.syncHotPixelMarkerVisibility()


    def toggleShowCalStars(self):
        """ Toggle whether to show the calstars (green circles; blacklisted hot pixels amber) """
        self.draw_calstars = not self.draw_calstars
        if self.draw_calstars:
            self.calstar_markers.show()
            self.calstar_markers2.show()
            self.calstar_markers_outer.show()
            self.calstar_markers_outer2.show()
        else:
            self.calstar_markers.hide()
            self.calstar_markers2.hide()
            self.calstar_markers_outer.hide()
            self.calstar_markers_outer2.hide()
        self.syncHotPixelMarkerVisibility()

    def toggleShowAstrometryNetStars(self):
        """ Toggle whether to show astrometry.net matched stars """
        self.astrometry_stars_visible = not self.astrometry_stars_visible
        if self.astrometry_stars_visible:
            self.astrometry_matched_markers.show()
            self.astrometry_matched_markers2.show()
            self.astrometry_quad_markers.show()
            self.astrometry_quad_markers2.show()
            # Update the markers with current solution info
            self.updateAstrometryNetStarMarkers()
        else:
            self.astrometry_matched_markers.hide()
            self.astrometry_matched_markers2.hide()
            self.astrometry_quad_markers.hide()
            self.astrometry_quad_markers2.hide()

    def updateAstrometryNetStarMarkers(self):
        """ Update the astrometry.net star markers from stored solution info """
        if self.astrometry_solution_info is None:
            self.astrometry_matched_markers.setData(pos=[])
            self.astrometry_matched_markers2.setData(pos=[])
            self.astrometry_quad_markers.setData(pos=[])
            self.astrometry_quad_markers2.setData(pos=[])
            return

        matched_pairs = self.astrometry_solution_info.get('matched_pairs', [])
        quad_stars = self.astrometry_solution_info.get('quad_stars', [])

        # Update matched star markers (catalog positions of matched stars)
        if matched_pairs:
            x_matched = [p['catalog_x'] for p in matched_pairs]
            y_matched = [p['catalog_y'] for p in matched_pairs]
            self.astrometry_matched_markers.setData(x=x_matched, y=y_matched)
            self.astrometry_matched_markers2.setData(x=x_matched, y=y_matched)
        else:
            self.astrometry_matched_markers.setData(pos=[])
            self.astrometry_matched_markers2.setData(pos=[])

        # Update quad star markers
        if quad_stars:
            x_quad = [s['x_pix'] for s in quad_stars]
            y_quad = [s['y_pix'] for s in quad_stars]
            self.astrometry_quad_markers.setData(x=x_quad, y=y_quad)
            self.astrometry_quad_markers2.setData(x=x_quad, y=y_quad)
        else:
            self.astrometry_quad_markers.setData(pos=[])
            self.astrometry_quad_markers2.setData(pos=[])

    def toggleSatelliteTracks(self):
        """ Toggle whether to show satellite tracks """

        if not SKYFIELD_AVAILABLE:
            print("Skyfield not available - cannot show satellite tracks.")
            return

        self.show_sattracks = not self.show_sattracks
        print(f"Satellite tracks: {self.show_sattracks}")

        if self.show_sattracks:
            self.loadSatelliteTracks()
        else:
            # Will clear if self.show_sattracks is False
            self.drawSatelliteTracks()

    def toggleShowPicks(self):
        """ Toggle whether to show the picks for manualreduction """

        if self.pick_marker.isVisible():
            self.pick_marker.hide()
            self.pick_marker2.hide()
        else:
            self.pick_marker.show()
            self.pick_marker2.show()

    def toggleShowGreatCircle(self):
        """ Toggle the visibility of the great circle line. """
        
        if self.great_circle_line.isVisible():
            self.great_circle_line.hide()
        else:
            self.great_circle_line.show()


    def toggleShowRegion(self):
        """ Toggle whether to show the photometry region for manualreduction """
        if self.region.isVisible():
            self.region.hide()
            if hasattr(self, "region_zoom"):
                self.region_zoom.hide()
        else:
            self.region.show()
            if hasattr(self, "region_zoom"):
                self.region_zoom.show()

    def toggleDistortion(self):
        """ Toggle whether to show the distortion lines"""
        self.draw_distortion = not self.draw_distortion

        if self.draw_distortion:
            self.distortion_lines.show()
            self.updateDistortion()
        else:
            self.distortion_lines.hide()


    def toggleMeasGroundPoints(self):
        """ Toggle measuring points on the ground, vs on the sky. """
        self.meas_ground_points = not self.meas_ground_points

        self.updateMeasurementRefractionCorrection()


    def toggleInvertColours(self):
        self.img.invert()
        self.img_zoom.invert()

    def toggleSingleClickPhotometry(self):
        self.single_click_photometry = not self.single_click_photometry


    def updateMeasurementRefractionCorrection(self):

        # If the refraction is disabled and the group points are not measured, then correct the measured
        #   points on the sky for refraction (as it is not taken into account)
        # WARNING: This should not be used if the distortion model itself compensates for the refraction 
        #   (e.g. the polynomial model)
        self.platepar.measurement_apparent_to_true_refraction = (not self.platepar.refraction) \
            and (not self.meas_ground_points)


    def computeCentreRADec(self):
        """ Compute RA and Dec of the FOV centre in degrees. """

        # The the time of the image
        img_time = self.img_handle.currentTime()

        # Convert the FOV centre to RA/Dec
        _, ra_centre, dec_centre, _ = xyToRaDecPP([img_time], [self.platepar.X_res/2],
                                                  [self.platepar.Y_res/2], [1], self.platepar,
                                                  extinction_correction=False)

        ra_centre = ra_centre[0]
        dec_centre = dec_centre[0]

        return ra_centre, dec_centre


    def filterCatalogStarsByMask(self, catalog_x, catalog_y, catalog_stars=None):
        """Filter out catalog stars that fall behind the mask.

        Arguments:
            catalog_x: [ndarray] X coordinates of catalog stars on the image.
            catalog_y: [ndarray] Y coordinates of catalog stars on the image.
            catalog_stars: [ndarray] Optional catalog star data (ra, dec, mag) to filter.
                If None, only returns the mask.

        Returns:
            If catalog_stars is provided:
                filtered_catalog_stars: [ndarray] Catalog stars not behind the mask.
                not_masked: [ndarray] Boolean mask of stars not behind the mask.
            If catalog_stars is None:
                not_masked: [ndarray] Boolean mask of stars not behind the mask.
        """
        # If no mask, return all stars
        if self.mask is None or not hasattr(self.mask, 'img'):
            not_masked = np.ones(len(catalog_x), dtype=bool)
            if catalog_stars is not None:
                return catalog_stars, not_masked
            return not_masked

        # Check mask dimensions match image dimensions
        if self.mask.img.shape[0] != self.platepar.Y_res or \
           self.mask.img.shape[1] != self.platepar.X_res:
            not_masked = np.ones(len(catalog_x), dtype=bool)
            if catalog_stars is not None:
                return catalog_stars, not_masked
            return not_masked

        # Vectorized mask check - clip coordinates to valid range
        x_int = np.clip(catalog_x.astype(int), 0, self.mask.img.shape[1] - 1)
        y_int = np.clip(catalog_y.astype(int), 0, self.mask.img.shape[0] - 1)
        not_masked = self.mask.img[y_int, x_int] != 0

        if catalog_stars is not None:
            return catalog_stars[not_masked], not_masked
        return not_masked


    def filterCatalogStarsInsideFOV(self, catalog_stars, remove_under_horizon=True, sort_declination=False,
                                      lim_mag=None):
        """ Take only catalogs stars which are inside the FOV.

        Arguments:
            catalog_stars: [ndarray] 2D array where entries are (ra, dec, mag). Note that the array needs
            to be sorted by descending declination!

        Keyword arguments:
            remove_under_horizon: [bool] Remove stars below the horizon (-5 deg below).
            sort_declination: [bool] Sort the stars by descending declination. Only needs to be done for geo
                points.
            lim_mag: [float] Limiting magnitude for filtering. If None, uses self.cat_lim_mag.
        """

        if sort_declination:
            
            # Sort by descending declination (needed for fast filtering)
            dec_sorted_ind = np.argsort(catalog_stars[:, 1])[::-1]
            catalog_stars = catalog_stars[dec_sorted_ind]


        # Get RA/Dec of the FOV centre
        ra_centre, dec_centre = self.computeCentreRADec()

        # Calculate the FOV radius in degrees
        fov_radius = getFOVSelectionRadius(self.platepar)

        # Compute the current Julian date
        jd = date2JD(*self.img_handle.currentTime())

        # Take only those stars which are inside the FOV
        # Use passed lim_mag if provided, otherwise fall back to self.cat_lim_mag
        effective_lim_mag = lim_mag if lim_mag is not None else self.cat_lim_mag
        filtered_indices, filtered_catalog_stars = subsetCatalog(catalog_stars, ra_centre, dec_centre, \
            jd, self.platepar.lat, self.platepar.lon, fov_radius, effective_lim_mag, \
            remove_under_horizon=remove_under_horizon)

        filtered_catalog_stars = np.array(filtered_catalog_stars)


        # Return original indexing if it was sorted by declination
        if sort_declination and len(filtered_indices):

            # Restore original indexing
            filtered_indices = dec_sorted_ind[filtered_indices]


        return filtered_indices, filtered_catalog_stars


    def tryQuickAlignment(self, pointing_only=False):
        """ Try to align platepar using existing pointing as starting point.

        Uses alignPlatepar() to refine pointing, then checks if the fit is good enough
        by counting matched stars. If successful, performs NN-based astrometry fit.

        Arguments:
            pointing_only: [bool] If True, skip NN RANSAC distortion fitting and only refine
                pointing. Uses simple proximity matching instead. Preserves existing distortion.

        Returns:
            success: [bool] True if quick alignment succeeded and we can skip astrometry.net
        """
        print()
        print("Trying quick alignment with existing platepar...")
        self.status_bar.showMessage("Trying quick alignment...")
        QtWidgets.QApplication.processEvents()

        # Get current FF file name
        ff_name_c = convertFRNameToFF(self.img_handle.name())

        # Use override data if enabled and available, otherwise use original CALSTARS
        if self.star_detection_override_enabled and ff_name_c in self.star_detection_override_data:
            detected_stars = np.array(self.star_detection_override_data[ff_name_c])
        elif ff_name_c in self.calstars:
            detected_stars = np.array(self.calstars[ff_name_c])
        else:
            print("  No detected stars available - falling back to astrometry.net")
            return False

        detected_stars = np.array(detected_stars)
        if len(detected_stars) < 10:
            print("  Less than 10 detected stars - falling back to astrometry.net")
            return False

        # Get detected star coordinates (note: calstars format is [y, x, ...])
        # CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
        det_y = detected_stars[:, 0]
        det_x = detected_stars[:, 1]
        # Use index 2 (IntensSum/integrated intensity) not index 3 (Ampltd/peak amplitude)
        det_intens = detected_stars[:, 2] if detected_stars.shape[1] > 2 else np.ones(len(det_x))
        det_fwhm = detected_stars[:, 4] if detected_stars.shape[1] > 4 else np.zeros(len(det_x))
        det_snr = detected_stars[:, 6] if detected_stars.shape[1] > 6 else np.ones(len(det_x))
        det_saturated = detected_stars[:, 7] if detected_stars.shape[1] > 7 else np.zeros(len(det_x))

        # Get time for the current frame
        calstars_time = list(self.img_handle.currentTime())

        # Compute JD
        jd = date2JD(*calstars_time)

        # Try alignPlatepar to refine pointing
        # Pass full CALSTARS data so alignPlatepar can infer catalog LM from intensities

        # Callback to update display when catalog LM changes during balancing
        def lm_callback(lim_mag, n_catalog, n_detected, ratio):
            # Update catalog LM and reload catalog
            self.cat_lim_mag = lim_mag
            self.catalog_stars = self.loadCatalogStars(lim_mag)

            # Update status bar
            self.status_bar.showMessage("Balancing LM={:.1f}: {} catalog, {} detected, ratio={:.2f}".format(
                lim_mag, n_catalog, n_detected, ratio))

            # Redraw catalog stars
            self.updateStars(only_update_catalog=True)
            QtWidgets.QApplication.processEvents()

        try:
            pp_aligned, inferred_lm = alignPlatepar(self.config, self.platepar, calstars_time,
                                                     detected_stars, lm_callback=lm_callback)
        except Exception as e:
            print("  alignPlatepar failed: {} - falling back to astrometry.net".format(str(e)))
            return False

        # Check if alignPlatepar returned the original platepar (same object = fit failed)
        if pp_aligned is self.platepar:
            print("  alignPlatepar did not converge - falling back to astrometry.net")
            return False

        # alignPlatepar succeeded - proceed to full NN fit
        print("  alignPlatepar succeeded: RA={:.2f} Dec={:.2f}".format(
            pp_aligned.RA_d, pp_aligned.dec_d))
        self.platepar = pp_aligned

        # Use the inferred LM from calibrated photometry for subsequent fitting
        if inferred_lm != self.cat_lim_mag:
            print("  Using inferred catalog LM={:.1f} (was {:.1f})".format(inferred_lm, self.cat_lim_mag))
            self.cat_lim_mag = inferred_lm
            self.catalog_stars = self.loadCatalogStars(inferred_lm)

        # Update JD and hour angle
        self.platepar.JD = jd
        self.platepar.Ho = JD2HourAngle(jd)

        # Save user's settings for final fit
        user_distortion_type = self.platepar.distortion_type
        user_equal_aspect = self.platepar.equal_aspect
        user_asymmetry_corr = self.platepar.asymmetry_corr
        user_force_distortion_centre = self.platepar.force_distortion_centre
        user_refraction = self.platepar.refraction
        user_fit_only_pointing = self.fit_only_pointing

        # Filter catalog stars to those in FOV (prevents back-projection issues)
        _, catalog_stars_fov = self.filterCatalogStarsInsideFOV(self.catalog_stars)

        # Project FOV-filtered catalog to image coordinates
        catalog_x, catalog_y, _ = getCatalogStarsImagePositions(
            catalog_stars_fov, jd, self.platepar)

        # Filter by image bounds
        in_image = (catalog_x >= 0) & (catalog_x < self.platepar.X_res) & \
                   (catalog_y >= 0) & (catalog_y < self.platepar.Y_res)
        catalog_stars_filtered = catalog_stars_fov[in_image]
        catalog_x_filtered = catalog_x[in_image]
        catalog_y_filtered = catalog_y[in_image]

        # Then filter by mask
        catalog_stars_filtered, _ = self.filterCatalogStarsByMask(
            catalog_x_filtered, catalog_y_filtered, catalog_stars_filtered)

        # Cap the catalog fed to NN matching to the brightest stars. Guards against a mis-inferred
        #   over-deep catalog LM (e.g. a wide FOV at LM 10 -> 100k+ stars) bogging down the fit. The
        #   detected stars are the brightest in the image, so the brightest catalog stars are the
        #   matchable ones; cause-agnostic (works regardless of why the LM came out deep).
        nn_catalog_cap = 8000
        if len(catalog_stars_filtered) > nn_catalog_cap:
            print("  Capping catalog from {:d} to brightest {:d} stars for NN fit".format(
                len(catalog_stars_filtered), nn_catalog_cap))
            brightest_idx = np.argsort(catalog_stars_filtered[:, 2])[:nn_catalog_cap]
            catalog_stars_filtered = catalog_stars_filtered[brightest_idx]

        if pointing_only:
            # --- Pointing-only mode: use recalibrateFF (same as night processing) ---
            print()
            print("Recalibrating pointing (same path as night processing)...")
            self.status_bar.showMessage("Recalibrating pointing...")
            QtWidgets.QApplication.processEvents()

            # Build star_dict_ff in the format recalibrateFF expects: {jd: calstars_array}
            star_dict_ff = {jd: detected_stars}

            # Run recalibrateFF — fits pointing + scale via Nelder-Mead, preserves distortion.
            # Disable the star coverage gate - it guards the unattended nightly pipeline against
            # chaining bad fits forward, but here the fit is user-triggered and visually inspected
            result, min_match_radius = recalibrateFF(
                self.config, self.platepar, jd, star_dict_ff, self.catalog_stars,
                ignore_distance_threshold=True, min_match_fraction=0.0
            )

            if result is None:
                print("  recalibrateFF failed")
                return False

            self.platepar = result
            print("  recalibrateFF succeeded (min match radius: {:.1f} px)".format(
                min_match_radius))

            # Populate paired_stars for GUI display by projecting catalog and matching
            cat_x_proj, cat_y_proj, _ = getCatalogStarsImagePositions(
                catalog_stars_filtered, jd, self.platepar)

            self.paired_stars = PairedStars()
            matched_cat = set()
            for i in range(len(det_x)):
                distances = np.sqrt((cat_x_proj - det_x[i])**2 + (cat_y_proj - det_y[i])**2)
                closest_idx = np.argmin(distances)
                if distances[closest_idx] < min_match_radius and closest_idx not in matched_cat:
                    matched_cat.add(closest_idx)
                    cat_star = catalog_stars_filtered[closest_idx]
                    sky_obj = CatalogStar(cat_star[0], cat_star[1], cat_star[2])
                    self.paired_stars.addPair(
                        det_x[i], det_y[i], det_fwhm[i], det_intens[i], sky_obj,
                        snr=det_snr[i], saturated=det_saturated[i] > 0, auto=True
                    )

            print("  Matched {} star pairs for display".format(len(self.paired_stars)))

            # Reset photometry fit residuals
            self.photom_fit_resids = None

            self.status_bar.showMessage(
                "Auto pointing complete: {} stars".format(len(self.paired_stars)))

            return True

        else:
            # --- Full mode: NN RANSAC fit with distortion ---

            # Use standard fitting settings for NN fit, but KEEP existing distortion params
            # The aligned platepar from alignPlatepar() has good pointing AND distortion coefficients
            # Setting reset_params=True would zero out distortion and cause RANSAC to diverge
            # IMPORTANT: Use remapCoeffsForFlagChange() when changing flags that affect coefficient structure
            self.platepar.refraction = True
            self.platepar.remapCoeffsForFlagChange('equal_aspect', True)
            self.platepar.remapCoeffsForFlagChange('asymmetry_corr', False)
            self.platepar.remapCoeffsForFlagChange('force_distortion_centre', False)
            self.platepar.setDistortionType("radial5-odd", reset_params=False)

            # Prepare detected stars array for NN fit
            img_stars_arr = np.column_stack([det_x, det_y, det_intens])

            # Perform full NN-based fit
            print()
            print("NN-based fitting...")
            print("  Starting from: RA={:.2f} Dec={:.2f} Scale={:.3f} arcmin/px".format(
                self.platepar.RA_d, self.platepar.dec_d, 60/self.platepar.F_scale))
            print("  Catalog stars (mask filtered): {:d}".format(len(catalog_stars_filtered)))
            self.status_bar.showMessage("Fitting astrometry...")
            QtWidgets.QApplication.processEvents()

            try:
                # Load tuned catalog if available for final fitting stages
                tuned_catalog = None
                if getattr(self, 'catalog_lm_tuned', False) and hasattr(self, 'tuned_cat_lim_mag'):
                    tuned_catalog = self.loadCatalogStars(self.tuned_cat_lim_mag)

                # Callback to update display at each RANSAC iteration (visual debugging)
                def iteration_callback(iteration, pp_iter, outlier_mask, rmsd_arcmin):
                    # pp_iter is a complete deepcopy with correct distortion_type, poly coeffs,
                    # and pointing. Swap the entire platepar pointer instead of copying attributes
                    # piecemeal (which missed distortion_type, y_poly, poly_length — causing the
                    # display to use wrong-length coefficients with the wrong distortion model).
                    saved_pp = self.platepar
                    self.platepar = pp_iter

                    # Update status bar with LM and iteration info
                    n_outliers = np.sum(outlier_mask) if outlier_mask is not None else 0
                    self.status_bar.showMessage("LM={:.1f} | RANSAC iter {}: RMSD={:.1f}', {} outliers".format(
                        self.cat_lim_mag, iteration, rmsd_arcmin, n_outliers))

                    # Redraw catalog stars and distortion center with updated platepar
                    self.updateStars(only_update_catalog=True)
                    self.updateDistortionCenterMarker()

                    # Restore original platepar so optimizer isn't corrupted
                    self.platepar = saved_pp

                    # Abort point: raises OperationCancelled if Stop was pressed (also pumps
                    # the event loop so the click can land)
                    self._checkCancelled()

                # The fit mutates the platepar in place - keep a copy to restore on cancel
                platepar_backup = copy.deepcopy(self.platepar)
                self._beginCancellableOperation()
                try:
                    ransac_result = self.platepar.fitAstrometry(
                        jd, img_stars_arr, catalog_stars_filtered,
                        first_platepar_fit=True,
                        use_nn_cost=True,
                        final_catalog_stars=tuned_catalog,
                        iteration_callback=iteration_callback,
                        progress_callback=self._checkCancelled
                    )

                    # Mark error overlay for recomputation after the platepar changed
                    self.error_overlay_needs_update = True
                finally:
                    self._endCancellableOperation()
                print("  NN fit complete: RA={:.2f} Dec={:.2f} Scale={:.3f} arcmin/px".format(
                    self.platepar.RA_d, self.platepar.dec_d, 60/self.platepar.F_scale))
            except OperationCancelled:
                # Restore the platepar and re-raise: returning a falsy value here would
                # send the caller into the astrometry.net fallback - the opposite of Stop
                self.platepar = platepar_backup
                self.updateStars(only_update_catalog=True)
                self.updateDistortionCenterMarker()
                print("  NN fit cancelled - platepar restored.")
                raise
            except Exception as e:
                print("  NN fit failed: {} - falling back to astrometry.net".format(str(e)))
                return False

            # Populate paired_stars directly from RANSAC matched pairs
            self.paired_stars = PairedStars()

            if ransac_result is not None:
                img_stars_matched, catalog_matched = ransac_result
                for i in range(len(img_stars_matched)):
                    img_x, img_y, img_intens = img_stars_matched[i]
                    cat_star = catalog_matched[i]
                    sky_obj = CatalogStar(cat_star[0], cat_star[1], cat_star[2])

                    # Look up FWHM, SNR, and saturation from detected stars
                    fwhm, snr, saturated = 1.8, 1.0, False
                    if len(det_x) > 0:
                        distances = np.sqrt((det_x - img_x)**2 + (det_y - img_y)**2)
                        closest_idx = np.argmin(distances)
                        if distances[closest_idx] < 3.0:  # Within 3 pixels
                            fwhm = det_fwhm[closest_idx]
                            snr = det_snr[closest_idx]
                            saturated = det_saturated[closest_idx] > 0

                    self.paired_stars.addPair(
                        img_x, img_y,
                        fwhm,
                        img_intens,
                        sky_obj,
                        snr=snr,
                        saturated=saturated,
                        auto=True
                    )

            print("  Matched {} star pairs".format(len(self.paired_stars)))

        # Restore user's distortion settings for final refinement fit
        # Use remapCoeffsForFlagChange to properly handle coefficient structure changes
        self.platepar.remapCoeffsForFlagChange('equal_aspect', user_equal_aspect)
        self.platepar.remapCoeffsForFlagChange('asymmetry_corr', user_asymmetry_corr)
        self.platepar.remapCoeffsForFlagChange('force_distortion_centre', user_force_distortion_centre)
        self.platepar.refraction = user_refraction
        self.fit_only_pointing = user_fit_only_pointing
        # Now set distortion type which will adjust poly_length and pad coefficients
        # Use reset_params=False to preserve the fitted coefficients, just add zeros for new terms
        self.platepar.setDistortionType(user_distortion_type, reset_params=False)

        # Filter photometric outliers before final fit
        if len(self.paired_stars) >= 15:
            removed = self.filterPhotometricOutliers(sigma_threshold=2.5)
            if removed > 0:
                print("Pairs after photometric filtering: {}".format(len(self.paired_stars)))

        # Filter gross blends before the final fit (pull > 2 px only - the empirical
        # threshold sweep showed the fit is best with maximum coverage; see findMatchingPairs)
        if len(self.paired_stars) >= 15:
            removed = self.filterBlendedStars(fwhm_mult=DEFAULT_BLEND_FWHM_MULT, mag_margin=0.3, pull_px=2.0)
            if removed > 0:
                print("Pairs after gross-blend filtering: {}".format(len(self.paired_stars)))

        # Do a final fit with user's distortion settings
        if len(self.paired_stars) >= 10:
            if pointing_only:
                print("Final pointing-only fit...")
                self.fit_only_pointing = True
            else:
                print("Final refinement with user settings (distortion={})...".format(user_distortion_type))
            # The fit sigma-clips gross positional mispairs and refits on the clean set
            self._fitPickedStarsImpl()

        # Restore fit_only_pointing after pointing-only fit
        self.fit_only_pointing = user_fit_only_pointing

        # Reset photometry fit residuals
        self.photom_fit_resids = None

        self.status_bar.showMessage("Quick alignment complete: {} stars".format(len(self.paired_stars)))

        return True


    def testQuickAlignWithConfigMagLimit(self):
        """ Test quick align using config.catalog_mag_limit (simulates CheckFit/ApplyRecalibrate).

        This is a diagnostic tool to test how NNalign performs with the same catalog
        that CheckFit and ApplyRecalibrate would use.
        """

        print(flush=True)
        print("=" * 70, flush=True)
        print("TEST: Quick align with config.catalog_mag_limit = {:.1f}".format(
            self.config.catalog_mag_limit), flush=True)
        print("      (Current SkyFit2 cat_lim_mag = {:.1f})".format(self.cat_lim_mag), flush=True)
        print("=" * 70, flush=True)

        # Store original platepar values to verify it's not modified
        orig_ra = self.platepar.RA_d
        orig_dec = self.platepar.dec_d
        orig_rot = self.platepar.pos_angle_ref
        print("  BEFORE: RA={:.4f} Dec={:.4f} Rot={:.4f}".format(orig_ra, orig_dec, orig_rot), flush=True)

        # Get detected stars from current image (same as tryQuickAlignment)
        ff_name_c = self.img_handle.current_ff_file if hasattr(self.img_handle, 'current_ff_file') else None

        # Use override data if enabled and available, otherwise use original CALSTARS
        detected_stars = None
        if self.star_detection_override_enabled and ff_name_c in self.star_detection_override_data:
            detected_stars = np.array(self.star_detection_override_data[ff_name_c])
        elif ff_name_c is not None and ff_name_c in self.calstars:
            detected_stars = np.array(self.calstars[ff_name_c])

        if detected_stars is None or len(detected_stars) < 5:
            print("  Not enough detected stars ({})".format(
                0 if detected_stars is None else len(detected_stars)), flush=True)
            return

        # Get time for current image
        if hasattr(self.img_handle, 'currentFrameTime'):
            calstars_time = list(self.img_handle.currentFrameTime(dt_obj=False))
            if len(calstars_time) == 6:
                calstars_time.append(0)
        else:
            calstars_time = list(jd2Date(self.img_handle.currentTime(), dt_obj=False))
            if len(calstars_time) == 6:
                calstars_time.append(0)

        print("  Detected stars: {}".format(len(detected_stars)), flush=True)
        print("  Image time: {}-{:02d}-{:02d} {:02d}:{:02d}:{:02d}".format(*calstars_time[:6]), flush=True)
        sys.stdout.flush()

        # Call alignPlatepar (same as CheckFit/ApplyRecalibrate would)
        # Pass full CALSTARS data so alignPlatepar can infer catalog LM from intensities
        print("  Calling alignPlatepar()...", flush=True)
        sys.stdout.flush()

        # Callback to update display when catalog LM changes during balancing
        def lm_callback(lim_mag, n_catalog, n_detected, ratio):
            # Update catalog LM and reload catalog
            self.cat_lim_mag = lim_mag
            self.catalog_stars = self.loadCatalogStars(lim_mag)

            # Update status bar
            self.status_bar.showMessage("Balancing LM={:.1f}: {} catalog, {} detected, ratio={:.2f}".format(
                lim_mag, n_catalog, n_detected, ratio))

            # Redraw catalog stars
            self.updateStars(only_update_catalog=True)
            QtWidgets.QApplication.processEvents()

        try:
            pp_aligned, inferred_lm = alignPlatepar(self.config, self.platepar, calstars_time,
                                                     detected_stars, lm_callback=lm_callback)
        except Exception as e:
            print("  alignPlatepar FAILED: {}".format(str(e)), flush=True)
            traceback.print_exc()
            return

        # Check if original platepar was modified (it shouldn't be!)
        if self.platepar.RA_d != orig_ra or self.platepar.dec_d != orig_dec:
            print("  WARNING: Original platepar was MODIFIED! This is a bug!", flush=True)
            print("    RA: {:.4f} -> {:.4f}".format(orig_ra, self.platepar.RA_d), flush=True)
            print("    Dec: {:.4f} -> {:.4f}".format(orig_dec, self.platepar.dec_d), flush=True)

        # Check if platepar changed
        if pp_aligned is self.platepar:
            print("  alignPlatepar returned ORIGINAL platepar (fit failed or drift exceeded)", flush=True)
            return

        # Report results
        print("  alignPlatepar result:", flush=True)
        print("    RA:  {:.4f} -> {:.4f} deg (delta: {:.4f})".format(
            orig_ra, pp_aligned.RA_d, pp_aligned.RA_d - orig_ra), flush=True)
        print("    Dec: {:.4f} -> {:.4f} deg (delta: {:.4f})".format(
            orig_dec, pp_aligned.dec_d, pp_aligned.dec_d - orig_dec), flush=True)
        print("    Rot: {:.4f} -> {:.4f} deg (delta: {:.4f})".format(
            orig_rot, pp_aligned.pos_angle_ref,
            pp_aligned.pos_angle_ref - orig_rot), flush=True)

        # Apply the aligned platepar to see the result visually
        self.platepar.RA_d = pp_aligned.RA_d
        self.platepar.dec_d = pp_aligned.dec_d
        self.platepar.pos_angle_ref = pp_aligned.pos_angle_ref
        self.platepar.F_scale = pp_aligned.F_scale
        self.platepar.JD = pp_aligned.JD
        self.platepar.Ho = pp_aligned.Ho
        self.platepar.rotation_from_horiz = rotationWrtHorizon(self.platepar)
        self.platepar.updateRefAltAz()

        # Update display
        self.updateStars()
        self.updateLeftLabels()
        self.updateDistortion()
        self.tab.param_manager.updatePlatepar()

        print("  APPLIED aligned platepar to display", flush=True)
        print("=" * 70, flush=True)
        print(flush=True)
        sys.stdout.flush()



    def updateValidationStatus(self):
        """ Say on the panel what state the multi-frame validation is in, and keep the
            controls that depend on it in step.

        The pair overlay is only meaningful against the platepar the validation was measured
        with, so it is disabled otherwise - previously with no explanation on screen, which is
        the thing users could not work out. Refit Multi-Frame is not gated: it measures the
        night itself when there is nothing current to use.
        """

        # Reachable from the panel's own refresh, which runs while the window is still being
        # built
        if not hasattr(self, 'tab'):
            return

        panel = self.tab.param_manager
        results = getattr(self, 'night_validation', None)

        if results is None:
            panel.setValidationStatus("no multi-frame validation yet")
            usable = False

        elif self._nightValidationKey() != self.night_validation_pp_key:
            panel.setValidationStatus("validation is stale - the platepar changed since it "
                                      "was measured", stale=True)
            usable = False

        else:
            panel.setValidationStatus("validated on {:d} frames, {:d} star pairs".format(
                len(results["frames"]), len(results["star_res"])))
            usable = True

        # Only the overlay depends on a current validation - Refit Multi-Frame runs one
        # itself when it needs one, so it stays available
        panel.show_night_pairs_checkbox.setEnabled(usable)


    def _nightValidationKey(self):
        """ Fingerprint of the platepar parameters the night validation was computed with. """
        pp = self.platepar
        return (pp.RA_d, pp.dec_d, pp.pos_angle_ref, pp.F_scale, str(pp.distortion_type),
                tuple(pp.x_poly_fwd), tuple(pp.y_poly_fwd),
                tuple(pp.x_poly_rev), tuple(pp.y_poly_rev))


    def _requestCancel(self):
        self._cancel_requested = True
        self.status_bar.showMessage("Stopping...")

    def _beginCancellableOperation(self):
        """ Show the Stop button and open a cancellable scope. Pair with
            _endCancellableOperation in a finally block.

            A cancel request that is already pending is deliberately NOT cleared here. A
            multi-stage operation (solve, then NN fit, then the final fit) opens one scope per
            stage, and a click landing in the gap between two stages would otherwise be
            swallowed - the user presses Stop, nothing happens, and the next stage runs to
            completion. Every scope closes by clearing the flag, so nothing stale survives an
            operation that ran to the end.
        """
        self.stop_button.setVisible(True)

    def _checkCancelled(self):
        """ Pump the event loop (so the Stop button can be clicked and the UI stays alive)
            and raise OperationCancelled if a stop was requested. """
        QtWidgets.QApplication.processEvents()
        if self._cancel_requested:
            raise OperationCancelled()

    def _endCancellableOperation(self):
        self._cancel_requested = False
        self.stop_button.setVisible(False)


    def updateNightPairsOverlay(self):
        """ Draw or clear the validated cross-frame pair overlay on the current frame.

        Shows the spatially balanced, drift-compensated pair set that Refit Multi-Frame would
        fit: circles at the detected positions (from all over the night - valid on any frame
        because the camera is fixed), needles toward the catalog position projected at each
        pair's own frame time, exaggerated by the same factor as the residual lines.
        """

        if not hasattr(self, 'night_pairs_markers'):
            return

        checked = self.tab.param_manager.show_night_pairs_checkbox.isChecked()
        valid = (self.platepar is not None
                 and getattr(self, 'night_validation', None) is not None
                 and self._nightValidationKey() == self.night_validation_pp_key)

        # Skip the rebuild when nothing changed (this is called from hot paths)
        key = (checked, id(self.night_validation) if valid else None,
               self._nightValidationKey() if valid else None)
        if key == self._night_pairs_key:
            return
        self._night_pairs_key = key

        if not (checked and valid):
            self.night_pairs_markers.setData(pos=[])
            self.night_pairs_needles.clear()
            return

        image_groups = buildRefitGroups(self.night_validation, self.platepar,
                                        drift_correction=True)

        res_scale = 100
        det_x, det_y, seg_x, seg_y = [], [], [], []
        for _, jd, img_stars, cat_arr in image_groups:
            cat_x, cat_y = raDecToXYPP(cat_arr[:, 0], cat_arr[:, 1], jd, self.platepar)
            for (dx, dy, _), px, py in zip(img_stars, cat_x, cat_y):
                det_x.append(dx)
                det_y.append(dy)
                seg_x.extend([dx, dx + res_scale*(px - dx)])
                seg_y.extend([dy, dy + res_scale*(py - dy)])

        self.night_pairs_markers.setData(x=np.array(det_x) + 0.5, y=np.array(det_y) + 0.5)
        self.night_pairs_needles.setData(x=np.array(seg_x) + 0.5, y=np.array(seg_y) + 0.5)
        print("Night pairs overlay: {:d} pairs from {:d} frames".format(
            len(det_x), len(image_groups)))


    def refitWithNightStars(self):
        """ Complement the astrometric fit with the validated cross-frame star pairs.

        The pairs come from the last Validate Multi-Frame run: catalog-matched, blend- and
        photometry-filtered detections from the whole night, spatially balanced so the image
        centre does not dominate (corner pairs are kept in full). The multi-image fit projects
        each frame's catalog stars at that frame's own time, so picks from different times
        combine exactly - no epoch transfer. Photometry is not touched - it must come from a
        single frame.
        """

        if self.platepar is None:
            qmessagebox(title='Refit multi-frame',
                        message="A platepar is needed to refit!",
                        message_type="warning")
            return

        # The validation is an input to the refit, not a chore to hand to the user: measure
        # the night now if that has not been done, or if the platepar has moved since it was.
        # (Validation is what produces the pair set, so it has to be current, not merely
        # present - a stale one describes a platepar that no longer exists.)
        if (getattr(self, 'night_validation', None) is None
                or self._nightValidationKey() != self.night_validation_pp_key):

            print()
            print("No current multi-frame validation - measuring the night first...")
            self.validateFitAcrossFrames()

            # Cancelled with Stop, or the night has no usable star data
            if (getattr(self, 'night_validation', None) is None
                    or self._nightValidationKey() != self.night_validation_pp_key):
                print("Refit cancelled - no usable multi-frame validation.")
                return

        inputs = self._nightValidationInputs()
        if inputs is None:
            qmessagebox(title='Refit with night stars',
                        message="Cross-frame validation needs CALSTARS data from the night!",
                        message_type="warning")
            return
        merged, frames, catalog_val = inputs

        def _score(s):
            score = s["median_global"] + 0.25*s["rmsd_global"]
            if s["median_corner"] is not None:
                score += s["median_corner"] + 0.25*s["rmsd_corner"]
            return score

        def _fmt(s):
            txt = "global median {:.2f} px, RMSD {:.2f} px".format(
                s["median_global"], s["rmsd_global"])
            if s["median_corner"] is not None:
                txt += "; corner median {:.2f} px, RMSD {:.2f} px".format(
                    s["median_corner"], s["rmsd_corner"])
            return txt

        summary_before = summarizeValidation(self.night_validation,
                                             self.platepar.X_res, self.platepar.Y_res)

        # The pair set is drift-compensated: the multi-image fit uses a single pointing for
        # all frames, so each frame's measured pointing delta - centre shift and roll - is
        # removed from its pairs first (refraction-free rigid rotation - see buildRefitGroups)
        refit_info = {}
        image_groups = buildRefitGroups(self.night_validation, self.platepar,
                                        drift_correction=True, info=refit_info)
        n_pairs = sum(len(img_stars) for _, _, img_stars, _ in image_groups)

        if refit_info.get("n_residual_outliers"):
            print()
            print("Dropped {:d} positional outlier(s) from the refit set (> {:.1f} px) - the "
                  "validation match radius is wide enough to catch the odd wrong catalog "
                  "star".format(refit_info["n_residual_outliers"],
                                refit_info["residual_threshold_px"]))

        if n_pairs < 20:
            qmessagebox(title='Refit with night stars',
                        message="Not enough validated pairs for a refit!",
                        message_type="warning")
            return

        print()
        print("Refitting astrometry with {:d} night star pairs from {:d} frames "
              "(photometry untouched)...".format(n_pairs, len(image_groups)))
        self.tab.param_manager.setFitButtonBusy(True)
        self._beginCancellableOperation()
        QtWidgets.QApplication.processEvents()
        try:
            pp_cand = copy.deepcopy(self.platepar)
            pp_cand.fitAstrometryMultiImage(image_groups,
                first_platepar_fit=False, fit_only_pointing=self.fit_only_pointing,
                fixed_scale=self.fixed_scale)

            self.status_bar.showMessage("Validating the refit...")

            def refit_progress(i, n, ff_name):
                self.status_bar.showMessage(
                    "Validating the refit: frame {:d}/{:d}".format(i + 1, n))
                self._checkCancelled()

            res_cand = validateFit(pp_cand, merged, catalog_val, frames=frames,
                progress_callback=refit_progress,
                fps=self.config.fps, chunk_frames=getattr(self, 'calstars_chunk_frames', 256))

        except OperationCancelled:
            self.status_bar.showMessage("Refit cancelled - the current platepar was kept")
            print("Refit cancelled - the current platepar was kept.")
            return

        finally:
            self._endCancellableOperation()
            self.tab.param_manager.setFitButtonBusy(False)

        if not len(res_cand["star_res"]):
            qmessagebox(title='Refit with night stars',
                        message="The refit produced no catalog matches - kept the current "
                                "platepar.",
                        message_type="warning")
            return

        summary_after = summarizeValidation(res_cand, pp_cand.X_res, pp_cand.Y_res)

        # A broken forward mapping does not show up in the validation numbers (they only
        # exercise the reverse, catalog -> image mapping) but it wrecks the catalog overlay
        # and the round-trip heatmap - so guard the forward/reverse round trip separately
        def _roundtripMax(pp_x):
            gx, gy = np.meshgrid(np.linspace(20, pp_x.X_res - 20, 12),
                                 np.linspace(20, pp_x.Y_res - 20, 8))
            gx, gy = gx.ravel(), gy.ravel()
            _, rt_ra, rt_dec, _ = xyToRaDecPP(np.full(len(gx), pp_x.JD), gx, gy,
                np.ones(len(gx)), pp_x, extinction_correction=False, jd_time=True,
                precompute_pointing_corr=True)
            rt_x, rt_y = raDecToXYPP(np.array(rt_ra), np.array(rt_dec), pp_x.JD, pp_x)
            return float(np.max(np.hypot(rt_x - gx, rt_y - gy)))

        rt_before = _roundtripMax(self.platepar)
        rt_after = _roundtripMax(pp_cand)
        rt_broken = rt_after > max(2.0*rt_before, rt_before + 1.0)

        # Keep the better of the two platepars - a refit never makes the calibration worse
        print()
        print("Refit validation comparison:")
        print("  current platepar: " + _fmt(summary_before)
              + "; round-trip max {:.2f} px".format(rt_before))
        print("  refit           : " + _fmt(summary_after)
              + "; round-trip max {:.2f} px".format(rt_after))

        if rt_broken:
            print("The refit broke the forward/reverse consistency - keeping the current platepar.")
            self.status_bar.showMessage("Refit rejected (forward mapping inconsistent) - kept the "
                                        "current platepar.")
            qmessagebox(title='Refit with night stars',
                        message="The refit produced an inconsistent forward/reverse mapping "
                                "(round-trip error {:.1f} px vs {:.1f} px before) and was "
                                "rejected - the current platepar was kept.".format(
                                    rt_after, rt_before),
                        message_type="warning")
            return

        if _score(summary_after) >= _score(summary_before) - 1e-3:
            print("The refit did not improve the validation - keeping the current platepar.")
            self.status_bar.showMessage("Refit did not improve on the current platepar - kept it.")
            qmessagebox(title='Refit with night stars',
                        message="The refit did not improve the cross-frame validation - "
                                "the current platepar was kept.\n\n"
                                "Current: {:s}\nRefit:     {:s}".format(
                                    _fmt(summary_before), _fmt(summary_after)),
                        message_type="info")
            return

        print("Applying the refit.")
        self.platepar = pp_cand

        self.first_platepar_fit = False
        self.platepar_modified = True
        self.error_overlay_needs_update = True

        # Keep the pre-refit validation for the Before/After toggle on the result figure
        validation_before = (self.night_validation, summary_before)

        # The stored validation no longer matches the new platepar
        self.night_validation = None
        # This function re-validates a few lines down, so say that rather than telling the
        # user to run something that is already running
        self.tab.param_manager.setValidationStatus("re-validating the refit...")
        self.tab.param_manager.show_night_pairs_checkbox.setEnabled(False)
        self.updateNightPairsOverlay()

        self.updateDistortion()
        self.updateLeftLabels()
        self.updateStars()
        self.tab.param_manager.updatePlatepar()

        # Recompute the picked-star residuals (and the RMSD display) against the refit
        # platepar, if the session has pairs and the split-step workflow is available
        if len(self.paired_stars) > 0 and hasattr(self, 'computeResiduals'):
            self.computeResiduals()

        # Re-validate so the before/after comparison is immediately visible - one figure
        # with a toggle, not a second window
        self.validateFitAcrossFrames(compare_before=validation_before)


    def _nightValidationInputs(self):
        """ Assemble the inputs for a cross-frame validation run: merged CALSTARS data, the
            coverage-selected frame subset and the deep validation catalog.

        Return:
            (merged, frames, catalog_val) or None if there is no usable CALSTARS data.
        """

        # CALSTARS with any re-detected override data on top (or the re-detected frames
        # alone, if CALSTARS is being ignored)
        merged = self.nightStarData()

        if len(merged) < 2:
            return None

        # Select frames for spatial coverage under the user's frame budget - corners are
        # topped up to dataset exhaustion regardless of the budget
        max_frames = 100
        if hasattr(self, 'tab') and hasattr(self.tab, 'param_manager') \
                and hasattr(self.tab.param_manager, 'validate_max_frames_spin'):
            max_frames = self.tab.param_manager.validate_max_frames_spin.value()

        frames, _ = selectValidationFrames(merged, self.platepar.X_res, self.platepar.Y_res,
            max_frames=max_frames)
        print("Validation frames: {:d} selected from {:d} usable (budget {:d})".format(
            len(frames), len(merged), max_frames))

        # Match against a catalog deeper than the display LM: the star detector reaches
        # fainter than the displayed catalog, and real stars just past the LM cutoff
        # would otherwise recur as match failures on every frame. The margin alone never pulls in the full
        #   GMN catalog; it does when the night's detections show a deep station.
        lim_mag_val = StarCatalog.automaticCatalogLimMag(self.config, self.cat_lim_mag + 1.5,
                                                         detected_lim_mag=self.detectedStarsLimMag())
        years_from_J2000 = (self.img_handle.beginning_datetime
            - datetime.datetime(2000, 1, 1, 12, 0, 0)).days/365.25
        deep_results = StarCatalog.readStarCatalog(
            self.config.star_catalog_path, self.config.star_catalog_file,
            years_from_J2000=years_from_J2000, lim_mag=lim_mag_val,
            mag_band_ratios=self.config.star_catalog_band_ratios)
        catalog_val = deep_results[0]
        print("Validation catalog: LM {:.1f} (display {:.1f}), {:d} stars".format(
            lim_mag_val, self.cat_lim_mag, len(catalog_val)))

        return merged, frames, catalog_val


    def validateFitAcrossFrames(self, compare_before=None):
        """ Validate the current platepar against the detected stars of the whole night.

        Uses CALSTARS detections on a coverage-selected frame subset (corner cells are filled
        whenever the dataset has stars there), refits only the pointing per frame so mount
        drift is separated from distortion error, and shows spatially binned residuals.

        Keyword arguments:
            compare_before: [tuple] (results, summary) of a pre-refit validation. When given
                (the night refit passes it), the result figure gets a Before/After toggle.
        """

        if self.platepar is None:
            qmessagebox(title='Validate fit',
                        message="A fitted platepar is needed for validation!",
                        message_type="warning")
            return

        inputs = self._nightValidationInputs()
        if inputs is None:
            qmessagebox(title='Validate fit',
                        message="Cross-frame validation needs CALSTARS data from the night!",
                        message_type="warning")
            return
        merged, frames, catalog_val = inputs

        self.tab.param_manager.validate_fit_button.setText("Validating...")
        self.tab.param_manager.validate_fit_button.setEnabled(False)
        self._beginCancellableOperation()
        QtWidgets.QApplication.processEvents()

        try:
            def progress(i, n, ff_name):
                self.status_bar.showMessage("Validating fit: frame {:d}/{:d}".format(i + 1, n))
                self._checkCancelled()

            results = validateFit(self.platepar, merged, catalog_val, frames=frames,
                                  progress_callback=progress, fps=self.config.fps,
                                  chunk_frames=getattr(self, 'calstars_chunk_frames', 256))
            summary = summarizeValidation(results, self.platepar.X_res, self.platepar.Y_res)

        except OperationCancelled:
            self.status_bar.showMessage("Validation cancelled")
            print("Validation cancelled.")
            return

        finally:
            self._endCancellableOperation()
            self.tab.param_manager.validate_fit_button.setText("Validate Multi-Frame")
            self.tab.param_manager.validate_fit_button.setEnabled(True)

        if not len(results["star_res"]):
            self.status_bar.showMessage("Validation failed: no catalog matches on the night")
            qmessagebox(title='Validate fit',
                        message="No detected stars could be matched to the catalog - check the "
                                "platepar pointing and the catalog limiting magnitude.",
                        message_type="warning")
            return

        # Console report
        print()
        n_blend = sum(f.get("n_blend_rejected", 0) for f in results["frames"])
        n_phot = sum(f.get("n_photometric_rejected", 0) for f in results["frames"])
        n_cont = sum(f.get("n_contention", 0) for f in results["frames"])
        print("Cross-frame validation: {:d} frames, {:d} matched stars, {:d} match failures".format(
            len(results["frames"]), len(results["star_res"]), len(results["unmatched_x"])))
        print("  Filtered out: {:d} blended, {:d} photometric outliers, "
              "{:d} double-star contention".format(n_blend, n_phot, n_cont))
        if results.get("n_recurring_detections"):
            print("  Recurring unmatched sky stars (likely catalog gaps/doubles): "
                  "{:d} detections".format(results["n_recurring_detections"]))
        if results.get("n_frames_excluded"):
            print("  Excluded {:d} frame(s) with a whole-frame offset (clouds or a failed "
                  "per-frame pointing refit)".format(results["n_frames_excluded"]))
        print("  Global: median {:.2f} px, RMSD {:.2f} px".format(
            summary["median_global"], summary["rmsd_global"]))
        if summary["rmsd_corner"] is not None:
            print("  Corners (r>{:.2f}): median {:.2f} px, RMSD {:.2f} px "
                  "(n={:d}, match fraction {:.2f})".format(
                summary["corner_radius_frac"], summary["median_corner"],
                summary["rmsd_corner"], summary["n_corner"],
                summary["corner_match_fraction"]))
        else:
            print("  Corners: no corner stars available in the dataset")
        if summary["max_drift_arcmin"] is not None:
            print("  Max pointing drift over the night: {:.1f} arcmin".format(
                summary["max_drift_arcmin"]))
        print("  Radius bins (fraction of half-diagonal):")
        for lo, hi, n, med, rmsd, frac in summary["annuli"]:
            print("    {:.2f}-{:.2f}: n={:5d}  median={}  rmsd={}  match={}".format(
                lo, hi, n,
                "{:5.2f} px".format(med) if med is not None else "    -   ",
                "{:5.2f} px".format(rmsd) if rmsd is not None else "    -   ",
                "{:.2f}".format(frac) if frac is not None else "  - "))

        # Keep the results for the cross-frame refit, keyed to this exact platepar
        self.night_validation = results
        self.night_validation_pp_key = self._nightValidationKey()
        self.updateValidationStatus()
        self.updateNightPairsOverlay()

        headline = "Validation: global median {:.2f} px, corner median {} (n={})".format(
            summary["median_global"],
            "{:.2f} px".format(summary["median_corner"]) if summary["median_corner"] is not None
            else "no data", summary["n_corner"])
        self.status_bar.showMessage(headline)

        # Result figure - after a refit, one window with a Before/After toggle instead of
        # a second window next to the pre-refit one
        self._showValidationFigure(results, summary, before=compare_before)


    def _showValidationFigure(self, results, summary, before=None):
        """ Show the cross-frame validation figure.

        Arguments:
            results, summary: [dict] validateFit results and their summarizeValidation.

        Keyword arguments:
            before: [tuple] (results, summary) of the pre-refit validation. When given, the
                figure gets a Before/After toggle button that redraws in place instead of
                opening a separate window per run.
        """

        from matplotlib.widgets import Button

        fig = plt.figure(figsize=(16, 5.6))

        state = {"after": True}

        def render():
            fig.clf()

            if state["after"] or (before is None):
                tag = "AFTER refit" if before is not None else None
                self._renderValidationPanels(fig, results, summary, tag=tag)
            else:
                self._renderValidationPanels(fig, before[0], before[1], tag="BEFORE refit")

            if before is not None:
                ax_btn = fig.add_axes([0.005, 0.925, 0.085, 0.06])
                btn = Button(ax_btn, "Show before" if state["after"] else "Show after")

                def flip(event):
                    state["after"] = not state["after"]
                    render()

                btn.on_clicked(flip)
                # Keep references alive - matplotlib widgets die with garbage collection
                fig._toggle_btn = btn
                fig._toggle_flip = flip

            fig.canvas.draw_idle()

        render()
        fig.show()


    def _renderValidationPanels(self, fig, results, summary, tag=None):
        """ Draw the two validation panels (residual vs radius, spatial residual map) onto
            the given (cleared) figure.

        Keyword arguments:
            tag: [str] Optional label ("BEFORE refit"/"AFTER refit") prefixed to the title.
        """

        cx, cy = self.platepar.X_res/2.0, self.platepar.Y_res/2.0
        r_max = np.hypot(cx, cy)
        r_frac = np.hypot(results["star_x"] - cx, results["star_y"] - cy)/r_max

        # Two panels: the spatial map is the star of the show, give it the room
        ax_r, ax_map = fig.subplots(1, 2, gridspec_kw={'width_ratios': [1, 2.2]})

        # Fixed residual scale so runs are directly comparable side by side
        res_scale_px = 2.0

        # Residual vs radius, with annulus medians
        ax_r.scatter(r_frac, results["star_res"], s=4, alpha=0.25, color='k', label='matched stars')
        ann = summary["annuli"]
        ax_r.step([a[0] for a in ann] + [1.0], [a[3] for a in ann] + [ann[-1][3]],
                  where='post', color='r', lw=2, label='annulus median')
        ax_r.set_xlabel('Radius (fraction of half-diagonal)')
        ax_r.set_ylabel('Residual (px)')
        ax_r.set_xlim(0, 1)
        ax_r.set_ylim(0, res_scale_px)
        n_offscale = int(np.sum(results["star_res"] > res_scale_px))
        title = 'Residual vs radius'
        if n_offscale:
            title += ' ({:d} stars above {:.0f} px)'.format(n_offscale, res_scale_px)
        ax_r.set_title(title)
        ax_r.legend(fontsize=8)
        ax_r.grid(alpha=0.3)

        # Spatial map of median residual, colour scale pegged to the same fixed range
        # mincnt keeps single-star hexes from masquerading as bad (or good) regions - a hex
        # needs a few stars before its median means anything; below that it stays no-data grey
        hb = ax_map.hexbin(results["star_x"], results["star_y"], C=results["star_res"],
                           reduce_C_function=np.median, gridsize=16, mincnt=4, cmap='hot',
                           vmin=0, vmax=res_scale_px,
                           extent=(0, self.platepar.X_res, 0, self.platepar.Y_res))
        if len(results.get("recurring_x", [])):

            # The same sky star failing on many frames traces its diurnal arc across the
            # image - a catalog gap or tight double, not a calibration problem
            ax_map.scatter(results["recurring_x"], results["recurring_y"], s=8, marker='.',
                           color='dodgerblue', label='recurring star (catalog gap?)')

        if len(results["unmatched_x"]):

            # Split the remaining match failures into transient (frame-local: satellites,
            # planes passing through) and persistent (same place failing on multiple frames:
            # real misfit beyond the match radius, i.e. censored large residuals)
            ux, uy = results["unmatched_x"], results["unmatched_y"]
            uframe = results["unmatched_frame"]
            persistent = np.zeros(len(ux), dtype=bool)
            if len(ux) > 1:
                tree_u = cKDTree(np.column_stack([ux, uy]))
                for k, neighbours in enumerate(tree_u.query_ball_point(
                        np.column_stack([ux, uy]), r=40.0)):
                    if len(set(uframe[j] for j in neighbours)) >= 3:
                        persistent[k] = True

            if (~persistent).any():
                ax_map.scatter(ux[~persistent], uy[~persistent], s=14, marker='x',
                               color='cyan', label='match failures (transient)')
            if persistent.any():
                ax_map.scatter(ux[persistent], uy[persistent], s=20, marker='x',
                               color='lime', label='match failures (persistent)')

            # Legend below the map, outside the image area
        if len(results["unmatched_x"]) or len(results.get("recurring_x", [])):
            ax_map.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.06),
                          ncol=3, frameon=False)
        # Pin the axes exactly to the image bounds (no margins) so the plot corners ARE the
        # image corners
        ax_map.set_xlim(0, self.platepar.X_res)
        ax_map.set_ylim(self.platepar.Y_res, 0)
        ax_map.set_aspect('equal')

        # The hot colormap tops out at white - give no-data regions a distinct neutral
        # background so an unvalidated corner cannot be mistaken for a terrible one (or
        # vice versa)
        ax_map.set_facecolor('0.45')
        ax_map.set_title('Median residual across the image (grey = no data)')
        fig.colorbar(hb, ax=ax_map, label='px (capped at {:.0f})'.format(res_scale_px))

        # Mount drift is reported in the title (per-frame values are in the console report)
        fig_title = "Validation: global median {:.2f} px, corner median {} (n={})".format(
            summary["median_global"],
            "{:.2f} px".format(summary["median_corner"]) if summary["median_corner"] is not None
            else "no data", summary["n_corner"])
        if summary["max_drift_arcmin"] is not None:
            fig_title += "  |  mount drift up to {:.1f} arcmin, compensated per frame".format(
                summary["max_drift_arcmin"])
        if tag is not None:
            fig_title = "[{:s}]  ".format(tag) + fig_title

        fig.suptitle(fig_title, fontweight='bold')
        fig.tight_layout()
        # Leave room for the legend below the map
        fig.subplots_adjust(bottom=0.14)


    def findBestFrame(self):
        """ Find the frame with the best star distribution for calibration.

        Uses the CALSTARS data to score each frame based on spatial distribution
        of detected stars. Navigates to the best frame.
        """
        # Check if we have CALSTARS data
        has_calstars = hasattr(self, 'calstars') and self.calstars and len(self.calstars) > 0
        has_overrides = (hasattr(self, 'star_detection_override_data')
                         and self.star_detection_override_data)

        if not has_calstars and not has_overrides:
            QtWidgets.QMessageBox.warning(
                self, "No CALSTARS Data",
                "No CALSTARS data available. Run star detection first."
            )
            return

        # Check if we have a multi-image handle with ff_list
        if not hasattr(self.img_handle, 'ff_list'):
            QtWidgets.QMessageBox.warning(
                self, "Single Image",
                "This feature requires multiple images (FF files)."
            )
            return

        self.status_bar.showMessage("Finding best frame...")
        QtWidgets.QApplication.processEvents()

        # Get image dimensions from config
        img_width = self.config.width
        img_height = self.config.height

        # CALSTARS with the re-detected frames on top (or the re-detected frames alone, if
        # CALSTARS is being ignored)
        merged_calstars = self.nightStarData()

        # Build set of available image filenames (basenames only), excluding placeholders
        available_images = set()
        for ff_path in self.img_handle.ff_list:
            basename = os.path.basename(ff_path)
            # Skip placeholder images
            if "_placeholder" not in basename:
                available_images.add(basename)

        # Find the best frame from all merged data
        best_ff, best_score, all_scores = selectBestFrame(
            merged_calstars, img_width, img_height, verbose=False
        )

        if best_ff is None:
            QtWidgets.QMessageBox.warning(
                self, "No Best Frame Found",
                "Could not determine the best frame from CALSTARS data."
            )
            self.status_bar.showMessage("Best frame search failed")
            return

        # Check if best frame is available in the image list
        best_ff_available = best_ff in available_images

        # Find best frame among only available images
        calstars_available = {k: v for k, v in merged_calstars.items() if k in available_images}

        if len(calstars_available) == 0:
            QtWidgets.QMessageBox.warning(
                self, "No Matching Frames",
                "None of the CALSTARS frames match the available images."
            )
            self.status_bar.showMessage("No matching frames")
            return

        best_available_ff, best_available_score, _ = selectBestFrame(
            calstars_available, img_width, img_height, verbose=False
        )

        # Determine which frame to use
        selected_ff = None
        selected_score = None

        if best_available_ff is not None:
            msg_box = QtWidgets.QMessageBox(self)
            msg_box.setWindowTitle("Best Frame for Calibration")

            # Get star counts for display
            n_stars_best = len(merged_calstars.get(best_ff, []))
            n_stars_available = len(merged_calstars.get(best_available_ff, []))

            msg_box.setText(
                "Select how to use the best frame for calibration:\n\n"
                "  \u2022 Auto Fit: calibrate using the star data\n"
                "    (a placeholder will be shown if no image is available)\n"
                "  \u2022 Go to Best Image: navigate to the best available image"
            )
            msg_box.setInformativeText(
                f"Best frame:       {best_ff}  ({n_stars_best} stars)\n"
                f"Best with image:  {best_available_ff}  ({n_stars_available} stars)"
            )

            auto_fit_label = "Auto Fit (placeholder)" if not best_ff_available else "Auto Fit"
            auto_fit_btn = msg_box.addButton(auto_fit_label, QtWidgets.QMessageBox.ButtonRole.ActionRole)
            navigate_btn = msg_box.addButton("Go to Best Image", QtWidgets.QMessageBox.ButtonRole.ActionRole)
            msg_box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)

            msg_box.setDefaultButton(auto_fit_btn)
            msg_box.exec()

            clicked = msg_box.clickedButton()

            if clicked == auto_fit_btn:
                if best_ff in available_images:
                    # Image on disk - navigate to it and use the standard auto-fit
                    # (which tries quick alignment with the existing platepar first)
                    target_index = None
                    for i, ff_path in enumerate(self.img_handle.ff_list):
                        if os.path.basename(ff_path) == best_ff:
                            target_index = i
                            break

                    if target_index is not None:
                        current_index = self.img_handle.current_ff_index
                        delta = target_index - current_index
                        if delta != 0:
                            self.nextImg(n=delta)

                    self.autoFitAstrometryNet()

                else:
                    # Image not on disk - create placeholder, navigate to it, then fit
                    height, width = self.config.height, self.config.width
                    placeholder = np.full((height, width), 24, dtype=np.uint8)

                    stripe_width = 40
                    stripe_spacing = 80
                    for i in range(-(height + width), height + width, stripe_spacing):
                        for offset in range(stripe_width):
                            y_coords = np.arange(height)
                            x_coords = i + y_coords + offset
                            valid = (x_coords >= 0) & (x_coords < width)
                            placeholder[y_coords[valid], x_coords[valid]] = 40

                    base_name = os.path.splitext(best_ff)[0]
                    placeholder_name = f"{base_name}_placeholder.png"
                    placeholder_path = os.path.join(self.dir_path, placeholder_name)

                    img_pil = Image.fromarray(placeholder)
                    img_pil.save(placeholder_path)
                    print(f"Created placeholder image: {placeholder_path}")

                    if best_ff in self.calstars:
                        self.calstars[placeholder_name] = self.calstars[best_ff]

                    # Refresh file list and navigate to placeholder
                    self.img_handle = detectInputTypeFolder(
                        self.dir_path, self.config,
                        beginning_time=None, fps=self.fps
                    )
                    self.img.changeHandle(self.img_handle)

                    target_index = None
                    for i, ff_path in enumerate(self.img_handle.ff_list):
                        if os.path.basename(ff_path) == placeholder_name:
                            target_index = i
                            break

                    if target_index is not None:
                        current_index = self.img_handle.current_ff_index
                        delta = target_index - current_index
                        if delta != 0:
                            self.nextImg(n=delta)

                    # Use the same auto-fit path as the fit parameters panel
                    self.autoFitAstrometryNet()

                return

            elif clicked == navigate_btn:
                if best_ff_available:
                    selected_ff = best_ff
                    selected_score = best_score
                else:
                    selected_ff = best_available_ff
                    selected_score = best_available_score
            else:
                self.status_bar.showMessage("Best frame search cancelled")
                return
        else:
            QtWidgets.QMessageBox.warning(
                self, "No Valid Frame",
                "Could not find a valid frame to navigate to."
            )
            self.status_bar.showMessage("No valid frame found")
            return

        # Find the index of selected frame in ff_list
        target_index = None
        for i, ff_name in enumerate(self.img_handle.ff_list):
            if os.path.basename(ff_name) == selected_ff or ff_name == selected_ff:
                target_index = i
                break

        if target_index is None:
            # Should not happen at this point, but handle gracefully
            self.status_bar.showMessage("Error finding frame index")
            return

        # Navigate to the selected frame
        current_index = self.img_handle.current_ff_index
        delta = target_index - current_index

        if delta != 0:
            self.nextImg(n=delta)

        # Get score details for status message
        score_info = all_scores.get(selected_ff, {})
        n_stars = score_info.get('quality_details', {}).get('n_stars', 0)

        self.status_bar.showMessage(
            f"Best frame: {selected_ff} (score={selected_score:.3f}, {n_stars} stars)"
        )

        print(f"\nBest frame: {selected_ff}")
        print(f"  Score: {selected_score:.3f}")
        print(f"  Stars: {n_stars}")


    def _solveAstrometryNet(self, upload_image=False, wide_fov_search=False):
        """ Solve astrometry.net to get pointing at image center.

        Extracted from getInitialParamsAstrometryNet so it can be called independently.

        Arguments:
            upload_image: [bool] If True, upload the whole image to astrometry.net.
            wide_fov_search: [bool] If True, use a wide FOV search range (2 deg to 200 deg)
                instead of the config-based range. Used as fallback when tight search fails.

        Returns:
            solution: [tuple] (ra, dec, rot_standard, scale, fov_w, fov_h, star_data, solution_info)
                or None if solving failed.
        """

        # Show status and process events so GUI updates
        if wide_fov_search:
            self.status_bar.showMessage("Solving with astrometry.net (wide FOV search)...")
        else:
            self.status_bar.showMessage("Solving with astrometry.net...")
        QtWidgets.QApplication.processEvents()

        fail = False
        solution = None

        # Construct FOV width estimate
        if wide_fov_search:
            # Wide search range covers all common lens types (2 deg telephoto to 200 deg fisheye)
            fov_w_range = [2, max(200, 1.5*self.config.fov_w)]
        else:
            # Tight search range based on config (0.75x to 1.5x)
            fov_w_range = [0.75*self.config.fov_w, 1.5*self.config.fov_w]

        # Handle using FR files too
        ff_name_c = convertFRNameToFF(self.img_handle.name())

        # Find and load a mask file if there is one
        mask = getMaskFile(self.dir_path, self.config)

        # Compute JD for astrometry.net matching
        jd = date2JD(*self.img_handle.currentTime())

        # Use override data if enabled and available, otherwise use original CALSTARS
        has_star_data = False
        star_data = None
        if self.star_detection_override_enabled and ff_name_c in self.star_detection_override_data:
            star_data = np.array(self.star_detection_override_data[ff_name_c])
            has_star_data = True
        elif ff_name_c in self.calstars:
            star_data = np.array(self.calstars[ff_name_c])
            has_star_data = True

        # Exclude blacklisted hot pixels - the plate solver must only be fed real stars
        if star_data is not None and len(star_data):
            hot = self._hotPixelMask(star_data[:, 1], star_data[:, 0])
            star_data = star_data[~hot]

        if has_star_data and (not upload_image):

            # Make sure that there are at least 10 stars
            if len(star_data) < 10:
                print('Less than 10 stars on the image!')
                fail = True

            else:

                # Get star coordinates
                y_data = star_data[:, 0]
                x_data = star_data[:, 1]

                # Get star intensities for brightness-based matching (column 2 is IntensSum)
                input_intensities = None
                if star_data.shape[1] > 2:
                    input_intensities = star_data[:, 2]

                # Get astrometry.net solution, pass the FOV width estimate
                solution = self.runInBackground(astrometryNetSolve,
                                              x_data=x_data, y_data=y_data, fov_w_range=fov_w_range,
                                              fov_w_hint=self.config.fov_w, mask=mask,
                                              x_center=self.platepar.X_res/2, y_center=self.platepar.Y_res/2,
                                              lat=self.platepar.lat, lon=self.platepar.lon, jd=jd,
                                              input_intensities=input_intensities,
                                              verbose=True)

        else:
            fail = True

        # Try finding the solution by uploading the whole image
        if fail or upload_image:

            print("Using the whole image in astrometry.net...")
            self.status_bar.showMessage("Uploading image to astrometry.net...")
            QtWidgets.QApplication.processEvents()

            # If the image is not plain 8 bit (16 bit cameras, or the full-precision average, which
            #   is displayed as a float in ADU), rescale and convert it to 8 bit
            if self.img.data.dtype != np.uint8:

                # Rescale the image to 8bit. The bit depth follows the underlying integer image, as
                #   a float display buffer has no meaningful itemsize
                minv, maxv = self.tab.hist.getLevels()
                img_data = adjustLevels(self.img.data, minv, self.img.gamma, maxv,
                                        nbits=8*self.img.native_dtype.itemsize)
                img_data -= np.min(img_data)
                img_data = 255*(img_data/np.max(img_data))
                img_data = img_data.astype(np.uint8)

            else:
                img_data = self.img.data

            solution = self.runInBackground(astrometryNetSolve,
                                          img=img_data.T, fov_w_range=fov_w_range,
                                          fov_w_hint=self.config.fov_w, mask=mask,
                                          lat=self.platepar.lat, lon=self.platepar.lon, jd=jd)

        if solution is None:
            # If tight FOV search failed, try wide search as fallback
            if not wide_fov_search:
                print("Tight FOV search failed, trying wide FOV search...")
                return self._solveAstrometryNet(upload_image=upload_image, wide_fov_search=True)

            print("Astrometry.net failed to find a solution")
            return None

        return solution


    def _applyAstrometryNetPointing(self, solution):
        """ Apply astrometry.net pointing to existing platepar, preserving distortion.

        Astrometry.net returns RA/Dec/rotation at the image center, but the platepar's
        RA_d/dec_d is the tangent point at the distortion center. When the distortion center
        is offset from image center, a Newton iteration corrects for the difference.

        Arguments:
            solution: [tuple] (ra, dec, rot_standard, scale, fov_w, fov_h, star_data,
                solution_info) from _solveAstrometryNet.
        """

        ra_astnet, dec_astnet, rot_standard, scale, fov_w, fov_h, star_data, solution_info = solution

        jd = date2JD(*self.img_handle.currentTime())
        calstars_time = list(self.img_handle.currentTime())

        # Set time reference and initial pointing (as if distortion center = image center)
        # Keep existing F_scale — it's calibrated with the distortion model
        self.platepar.JD = jd
        self.platepar.Ho = JD2HourAngle(jd)

        azim, alt = trueRaDec2ApparentAltAz(ra_astnet, dec_astnet, jd,
                                            self.platepar.lat, self.platepar.lon,
                                            refraction=self.platepar.refraction,
                                            refraction_scale=refractionScale(self.platepar.elev))
        self.platepar.az_centre = azim
        self.platepar.alt_centre = alt
        self.platepar.updateRefRADec(skip_rot_update=True)
        self.platepar.pos_angle_ref = rotationWrtStandardToPosAngle(self.platepar, rot_standard)

        # Newton iteration: correct for distortion center offset
        # The gnomonic projection tangent point (RA_d/dec_d) should be at the distortion center,
        # not the image center. Each iteration measures where the image center actually maps to
        # and corrects the tangent point. Converges to <2 arcsec in 3 iterations.
        for i in range(3):
            _, ra_actual, dec_actual, _ = xyToRaDecPP(
                [calstars_time], [self.platepar.X_res/2.0], [self.platepar.Y_res/2.0], [1],
                self.platepar, extinction_correction=False
            )

            ra_err = ra_actual[0] - ra_astnet
            dec_err = dec_actual[0] - dec_astnet
            self.platepar.RA_d -= ra_err
            self.platepar.dec_d -= dec_err

            # RA_d/dec_d are epoch of date (platepar.JD == jd here), see Platepar.computeRefAltAz
            azim_corr, alt_corr = self.platepar.computeRefAltAz()
            self.platepar.az_centre = azim_corr
            self.platepar.alt_centre = alt_corr

        # Log the result
        dist_cx, dist_cy = self.platepar.getDistortionCentre()
        dx = dist_cx - self.platepar.X_res/2.0
        dy = dist_cy - self.platepar.Y_res/2.0
        print()
        print("Astrometry.net pointing applied (distortion preserved):")
        print("  RA    = {:.2f} deg, Dec   = {:.2f} deg".format(
            self.platepar.RA_d, self.platepar.dec_d))
        print("  Azim  = {:.2f} deg, Alt   = {:.2f} deg".format(
            self.platepar.az_centre, self.platepar.alt_centre))
        print("  Scale = {:.3f} arcmin/px".format(60/self.platepar.F_scale))
        print("  Distortion center offset: ({:.1f}, {:.1f}) px from image center".format(dx, dy))


    def quickAlign(self):
        try:
            return self._quickAlignImpl()
        except OperationCancelled:
            self.status_bar.showMessage("Quick align cancelled - platepar restored")
            return
        finally:
            # Re-enable the buttons - a cancellation mid-operation skips the impl's own restore
            self.tab.param_manager.setQuickAlignButtonBusy(False)

    def _quickAlignImpl(self):
        """ Re-fit pointing using existing distortion. Uses astrometry.net if NNalign fails.

        Flow: tryQuickAlignment -> if fails, astrometry.net solve -> apply pointing
        (preserving distortion) -> tryQuickAlignment again. Does NOT fall back to full
        recalibration — distortion is always preserved.
        """

        # Show busy state
        self.tab.param_manager.setQuickAlignButtonBusy(True)
        QtWidgets.QApplication.processEvents()

        # Capture current catalog LM before fitting
        user_cat_lim_mag = self.cat_lim_mag

        # Balance catalog magnitude before fitting
        self.balanceCatalogMagnitude()

        # Try quick alignment with existing platepar (pointing only, no distortion fitting)
        success = self.tryQuickAlignment(pointing_only=True)

        if not success:
            # NNalign failed — use astrometry.net to get correct pointing
            solution = self._solveAstrometryNet(upload_image=False)

            if solution is not None:
                # Apply pointing to existing platepar (preserve distortion)
                self._applyAstrometryNetPointing(solution)

                # Try quick alignment again with corrected pointing
                success = self.tryQuickAlignment(pointing_only=True)

        # Report result
        if success:
            self.status_bar.showMessage("Auto pointing succeeded")
        else:
            self.status_bar.showMessage("Auto pointing failed — try Auto Fit for full recalibration")

        # Restore the user's catalog LM
        if self.cat_lim_mag != user_cat_lim_mag:
            print(f"  Restoring user catalog LM: {user_cat_lim_mag:.1f}")
            self.cat_lim_mag = user_cat_lim_mag
            self.catalog_stars = self.loadCatalogStars(self.cat_lim_mag)

        # Update the GUI
        self.updateDistortion()
        self.updateLeftLabels()
        self.updateStars()
        self.tab.param_manager.updatePlatepar()

        # Restore button state
        self.tab.param_manager.setQuickAlignButtonBusy(False)


    def autoFitAstrometryNet(self):
        try:
            return self._autoFitAstrometryNetImpl()
        except OperationCancelled:
            self.status_bar.showMessage("Auto-fit cancelled - platepar restored")
            return
        finally:
            # Re-enable the buttons - a cancellation mid-operation skips the impl's own restore
            self.tab.param_manager.setAutoFitButtonBusy(False)

    def _autoFitAstrometryNetImpl(self):
        """ Auto fit using astrometry.net. Called from Auto Fit button. """

        # If there are existing matched star pairs, warn the user they will be replaced
        if len(self.paired_stars) > 0:
            reply = QtWidgets.QMessageBox.question(
                self,
                "Replace Matched Stars?",
                "You have {} matched star pair(s) that will be replaced by auto-fit.\n\n"
                "Do you want to continue?".format(len(self.paired_stars)),
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No
            )
            if reply != QtWidgets.QMessageBox.StandardButton.Yes:
                return

        # Show busy state on button
        self.tab.param_manager.setAutoFitButtonBusy(True)
        QtWidgets.QApplication.processEvents()

        # Capture current catalog LM before fitting (user may have set this via tune or manually)
        user_cat_lim_mag = self.cat_lim_mag

        # Balance catalog magnitude before any fitting (affects both quick and full paths)
        self.balanceCatalogMagnitude()

        # First, try quick alignment with existing platepar (much faster than astrometry.net)
        quick_fit_success = self.tryQuickAlignment()

        if not quick_fit_success:
            # Quick alignment failed — try astrometry.net to get correct pointing
            solution = self._solveAstrometryNet(upload_image=False)

            if solution is not None:
                # Apply pointing to existing platepar (preserve distortion)
                self._applyAstrometryNetPointing(solution)

                # Try quick alignment again with corrected pointing
                quick_fit_success = self.tryQuickAlignment()

            if not quick_fit_success:
                # Last resort: full recalibration with distortion reset
                self.getInitialParamsAstrometryNet(upload_image=False)

        # Restore the user's catalog LM (balancing may have changed it)
        if self.cat_lim_mag != user_cat_lim_mag:
            print(f"  Restoring user catalog LM: {user_cat_lim_mag:.1f}")
            self.cat_lim_mag = user_cat_lim_mag
            self.catalog_stars = self.loadCatalogStars(self.cat_lim_mag)

        # Update the GUI
        self.updateDistortion()
        self.updateLeftLabels()
        self.updateStars()
        self.tab.param_manager.updatePlatepar()

        # Restore button state
        self.tab.param_manager.setAutoFitButtonBusy(False)


    def getInitialParamsAstrometryNet(self, upload_image=True, wide_fov_search=False):
        """ Get the estimate of the initial astrometric parameters using astrometry.net.

        Arguments:
            upload_image: [bool] If True, upload the whole image to astrometry.net.
            wide_fov_search: [bool] If True, use a wide FOV search range (2° to 200°) instead of
                the config-based range. Used as fallback when the tight search fails.
        """

        # Solve with astrometry.net
        solution = self._solveAstrometryNet(upload_image=upload_image, wide_fov_search=wide_fov_search)

        if solution is None:
            self.status_bar.showMessage("Astrometry.net failed to find a solution")
            qmessagebox(title='Astrometry.net error',
                        message='Astrometry.net failed to find a solution!',
                        message_type="error")
            return None

        # Update status: solution found
        self.status_bar.showMessage("Astrometry.net solution found, processing...")
        QtWidgets.QApplication.processEvents()

        # Compute JD and FF name (needed for post-solve steps)
        jd = date2JD(*self.img_handle.currentTime())
        ff_name_c = convertFRNameToFF(self.img_handle.name())

        # Save user's settings for the final fit
        user_distortion_type = self.platepar.distortion_type
        user_equal_aspect = self.platepar.equal_aspect
        user_asymmetry_corr = self.platepar.asymmetry_corr
        user_force_distortion_centre = self.platepar.force_distortion_centre
        user_refraction = self.platepar.refraction
        user_fit_only_pointing = self.fit_only_pointing

        # Set intermediate fitting parameters (simple, robust settings)
        # Use simple settings for stability with few stars during initial passes
        self.platepar.refraction = True
        self.platepar.equal_aspect = True
        self.platepar.asymmetry_corr = False
        self.platepar.force_distortion_centre = False

        # Start with radial5-odd for initial fitting, reset distortion params
        self.platepar.setDistortionType("radial5-odd", reset_params=True)


        # Extract the parameters
        ra, dec, rot_standard, scale, fov_w, fov_h, star_data, solution_info = solution

        # Store solution info for potential visualization
        self.astrometry_solution_info = solution_info

        # Set the platepar reference JD and compute the reference hour angle
        # (jd was computed earlier for the astrometry.net call)
        self.platepar.JD = jd
        self.platepar.Ho = JD2HourAngle(jd)

        # Compute reference azimuth and altitude
        azim, alt = trueRaDec2ApparentAltAz(ra, dec, jd, self.platepar.lat, self.platepar.lon, \
            refraction=self.platepar.refraction, refraction_scale=refractionScale(self.platepar.elev))

        # Set parameters to platepar
        self.platepar.F_scale = scale
        self.platepar.az_centre = azim
        self.platepar.alt_centre = alt

        self.platepar.updateRefRADec(skip_rot_update=True)

        self.platepar.pos_angle_ref = rotationWrtStandardToPosAngle(self.platepar, rot_standard)

        # Rebalance catalog magnitude now that we have the correct FOV
        # (initial balancing may have been wrong if config FOV was off)
        self.balanceCatalogMagnitude()

        # Print estimated parameters
        print()
        print('Astrometry.net solution:')
        print('------------------------')
        print(' RA    = {:.2f} deg'.format(self.platepar.RA_d))
        print(' Dec   = {:.2f} deg'.format(self.platepar.dec_d))
        print(' Azim  = {:.2f} deg'.format(self.platepar.az_centre))
        print(' Alt   = {:.2f} deg'.format(self.platepar.alt_centre))
        print(' Rot horiz   = {:.2f} deg'.format(self.platepar.rotation_from_horiz))
        print(' Rot eq      = {:.2f} deg'.format(rot_standard))
        print(' Pos angle   = {:.2f} deg'.format(self.platepar.pos_angle_ref))
        print(' Scale = {:.3f} arcmin/px'.format(60/self.platepar.F_scale))
        print(' FOV = {:.2f} x {:.2f} deg'.format(fov_w, fov_h))

        # Print solution info if available
        if solution_info is not None:
            quad_stars = solution_info.get('quad_stars', [])
            logodds = solution_info.get('logodds')
            input_count = solution_info.get('input_star_count', 0)

            if logodds is not None:
                print(' Log odds = {:.2f}'.format(logodds))
            print(' Input stars = {:d}'.format(input_count))
            print(' Quad stars = {:d}'.format(len(quad_stars)))

        # Update the GUI to show the astrometry.net solution before NN refinement
        self.updateLeftLabels()
        self.updateStars()
        self.drawPhotometryColoring()
        QtWidgets.QApplication.processEvents()

        # Ask user if they want to continue with NN refinement
        # Build message with optional FOV mismatch warning
        msg = 'Astrometry.net found a solution.\n\n'
        msg += 'RA = {:.2f} deg, Dec = {:.2f} deg\n'.format(self.platepar.RA_d, self.platepar.dec_d)
        msg += 'Scale = {:.3f} arcmin/px\n'.format(60/self.platepar.F_scale)
        msg += 'FOV = {:.1f} x {:.1f} deg\n'.format(fov_w, fov_h)

        # Check if solved FOV differs significantly from config FOV (>50% difference)
        fov_ratio = fov_w / self.config.fov_w if self.config.fov_w > 0 else 1.0
        fov_mismatch = fov_ratio < 0.5 or fov_ratio > 2.0

        if fov_mismatch:
            msg += '\nWARNING: Solved FOV ({:.1f} deg) differs significantly from config FOV ({:.1f} deg). '.format(
                fov_w, self.config.fov_w)
            msg += 'Consider updating fov_w and fov_h in your .config file.\n'

        msg += '\nContinue with NN-based refinement?'

        # Use warning icon if FOV mismatch, otherwise question icon
        if fov_mismatch:
            msgbox = QtWidgets.QMessageBox(self)
            msgbox.setWindowTitle('Astrometry.net Solution - FOV Mismatch')
            msgbox.setText(msg)
            msgbox.setIcon(QtWidgets.QMessageBox.Icon.Warning)
            msgbox.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Yes
                                      | QtWidgets.QMessageBox.StandardButton.No)
            msgbox.setDefaultButton(QtWidgets.QMessageBox.StandardButton.Yes)
            reply = msgbox.exec()
        else:
            reply = QtWidgets.QMessageBox.question(self, 'Astrometry.net Solution', msg,
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.Yes)

        if reply == QtWidgets.QMessageBox.StandardButton.No:
            self.status_bar.showMessage("Astrometry.net solution applied (no refinement)")
            return self.platepar

        # Match detected stars to RMS catalog and fit distortion iteratively
        # Use RMS's own catalog (better than astrometry.net's index stars)
        # Iterative approach: start with bright stars + wide radius, fit, then tighten
        print()
        print("Iterative star matching with RMS catalog...")
        self.status_bar.showMessage("Matching stars with catalog...")
        QtWidgets.QApplication.processEvents()

        # Use the same catalog filtering as the GUI display (proven to work correctly)
        # self.catalog_stars is the full catalog, filterCatalogStarsInsideFOV does RA/Dec filtering
        _, catalog_stars_extended = self.filterCatalogStarsInsideFOV(self.catalog_stars)
        print("  Catalog stars within FOV (filterCatalogStarsInsideFOV): {:d}".format(len(catalog_stars_extended)))

        # Strict XY filter: project to image and keep only those inside image bounds
        catalog_x_ext, catalog_y_ext, catalog_mag_ext = getCatalogStarsImagePositions(
            catalog_stars_extended, jd, self.platepar)
        in_fov_xy = (catalog_x_ext >= 0) & (catalog_x_ext < self.platepar.X_res) & \
                    (catalog_y_ext >= 0) & (catalog_y_ext < self.platepar.Y_res)

        catalog_stars = catalog_stars_extended[in_fov_xy]
        catalog_x_fov = catalog_x_ext[in_fov_xy]
        catalog_y_fov = catalog_y_ext[in_fov_xy]

        print("  Catalog stars in strict FOV: {:d}".format(len(catalog_stars)))

        # Filter out catalog stars behind the mask
        catalog_stars, not_masked = self.filterCatalogStarsByMask(
            catalog_x_fov, catalog_y_fov, catalog_stars)
        print("  Catalog stars after mask filter: {:d}".format(len(catalog_stars)))

        # Get detected stars - use override data if enabled, otherwise CALSTARS
        # CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
        detected_stars = None
        if self.star_detection_override_enabled and ff_name_c in self.star_detection_override_data:
            detected_stars = np.array(self.star_detection_override_data[ff_name_c])
        elif ff_name_c in self.calstars:
            detected_stars = np.array(self.calstars[ff_name_c])

        if detected_stars is not None and len(detected_stars) > 0:
            det_y = detected_stars[:, 0]
            det_x = detected_stars[:, 1]
            # Use index 2 (IntensSum/integrated intensity) not index 3 (Ampltd/peak amplitude)
            det_intens = detected_stars[:, 2] if detected_stars.shape[1] > 2 else np.ones(len(det_x))
            det_fwhm = detected_stars[:, 4] if detected_stars.shape[1] > 4 else np.zeros(len(det_x))
            det_snr = detected_stars[:, 6] if detected_stars.shape[1] > 6 else np.ones(len(det_x))
            det_saturated = detected_stars[:, 7] if detected_stars.shape[1] > 7 else np.zeros(len(det_x))
        else:
            print("No detected stars available for matching")
            det_x, det_y, det_intens = np.array([]), np.array([]), np.array([])
            det_fwhm, det_snr, det_saturated = np.array([]), np.array([]), np.array([])

        print("  Detected stars: {:d}".format(len(det_x)))

        # First pass: Use NN cost function to refine pointing + distortion
        # This doesn't require explicit star matching - more robust for initial fit
        if len(det_x) >= 10 and len(catalog_stars) >= 10:
            print()
            print("NN-based fitting (no explicit matching)...")

            # Prepare detected stars array [x, y, intensity]
            img_stars_arr = np.column_stack([det_x, det_y, det_intens])

            # Use NN cost function to fit pointing + distortion
            # Pass extended catalog (before strict XY filter) - NN iterations re-filter
            # dynamically as distortion improves, allowing edge stars to "appear"
            self.platepar.setDistortionType("radial5-odd", reset_params=True)

            # Load tuned catalog if available for final fitting stages
            tuned_catalog = None
            if getattr(self, 'catalog_lm_tuned', False) and hasattr(self, 'tuned_cat_lim_mag'):
                tuned_catalog = self.loadCatalogStars(self.tuned_cat_lim_mag)

            # Callback to update display at each RANSAC iteration (visual debugging)
            def iteration_callback(iteration, pp_iter, outlier_mask, rmsd_arcmin):
                # pp_iter is a complete deepcopy with correct distortion_type, poly coeffs,
                # and pointing. Swap the entire platepar pointer instead of copying attributes
                # piecemeal (which missed distortion_type, y_poly, poly_length).
                saved_pp = self.platepar
                self.platepar = pp_iter

                # Update status bar with LM and iteration info
                n_outliers = np.sum(outlier_mask) if outlier_mask is not None else 0
                self.status_bar.showMessage("LM={:.1f} | RANSAC iter {}: RMSD={:.1f}', {} outliers".format(
                    self.cat_lim_mag, iteration, rmsd_arcmin, n_outliers))

                # Redraw catalog stars and distortion center with updated platepar
                self.updateStars(only_update_catalog=True)
                self.updateDistortionCenterMarker()

                # Restore original platepar so optimizer isn't corrupted
                self.platepar = saved_pp

                # Abort point: raises OperationCancelled if Stop was pressed (also pumps
                # the event loop so the click can land)
                self._checkCancelled()

            # The fit mutates the platepar in place - keep a copy to restore on cancel
            platepar_backup = copy.deepcopy(self.platepar)
            self._beginCancellableOperation()
            try:
                self.platepar.fitAstrometry(
                    jd, img_stars_arr, catalog_stars_extended,  # Extended catalog for edge stars
                    first_platepar_fit=True,
                    use_nn_cost=True,
                    final_catalog_stars=tuned_catalog,
                    iteration_callback=iteration_callback,
                    progress_callback=self._checkCancelled
                )

                # Mark error overlay for recomputation after the platepar changed
                self.error_overlay_needs_update = True

                print("  NN fit complete: RA={:.2f} Dec={:.2f} Scale={:.3f} arcmin/px".format(
                    self.platepar.RA_d, self.platepar.dec_d, 60/self.platepar.F_scale))
            except OperationCancelled:
                # Restore and re-raise - the entry-point guard reports the cancellation
                self.platepar = platepar_backup
                self.updateStars(only_update_catalog=True)
                self.updateDistortionCenterMarker()
                print("  NN fit cancelled - platepar restored.")
                raise
            except Exception as e:
                print("  NN fit failed: {}".format(str(e)))
            finally:
                self._endCancellableOperation()

            # Populate paired_stars from NN matches for visualization
            self.paired_stars = PairedStars()
            if self.platepar.star_list:
                for entry in self.platepar.star_list:
                    # star_list format: [jd, x, y, intensity, ra, dec, mag]
                    _, x, y, intensity, ra, dec, mag = entry
                    sky_obj = CatalogStar(ra, dec, mag)

                    # Look up SNR, FWHM, and saturation from calstars by finding nearest detected star
                    fwhm, snr, saturated = 0.0, 1.0, False
                    if len(det_x) > 0:
                        # Find the closest detected star to this matched star
                        distances = np.sqrt((det_x - x)**2 + (det_y - y)**2)
                        closest_idx = np.argmin(distances)
                        if distances[closest_idx] < 3.0:  # Within 3 pixels
                            fwhm = det_fwhm[closest_idx]
                            snr = det_snr[closest_idx]
                            saturated = det_saturated[closest_idx] > 0

                    self.paired_stars.addPair(x, y, fwhm, intensity, sky_obj, snr=snr,
                                              saturated=saturated, auto=True)
                print("  Loaded {} matched pairs".format(len(self.platepar.star_list)))

        # Finalize the fit with user's settings
        if len(self.paired_stars) >= 10:
            # Restore user's settings for the final fit
            # Use remapCoeffsForFlagChange to properly handle coefficient structure changes
            print()
            print("Restoring user settings: {:s}".format(user_distortion_type))
            self.platepar.remapCoeffsForFlagChange('equal_aspect', user_equal_aspect)
            self.platepar.remapCoeffsForFlagChange('asymmetry_corr', user_asymmetry_corr)
            self.platepar.remapCoeffsForFlagChange('force_distortion_centre', user_force_distortion_centre)
            self.platepar.setDistortionType(user_distortion_type, reset_params=False)
            self.platepar.refraction = user_refraction
            self.fit_only_pointing = user_fit_only_pointing

            # Filter photometric outliers before final fit
            if len(self.paired_stars) >= 15:
                removed = self.filterPhotometricOutliers(sigma_threshold=2.5)
                if removed > 0:
                    print("Pairs after photometric filtering: {}".format(len(self.paired_stars)))

            # Filter gross blends before the final fit (pull > 2 px only - the empirical
            # threshold sweep showed the fit is best with maximum coverage)
            if len(self.paired_stars) >= 15:
                removed = self.filterBlendedStars(fwhm_mult=DEFAULT_BLEND_FWHM_MULT, mag_margin=0.3, pull_px=2.0)
                if removed > 0:
                    print("Pairs after gross-blend filtering: {}".format(len(self.paired_stars)))

            # Do the final fit with user's settings
            print()
            print("Final fit with user settings...")
            self.status_bar.showMessage("Fitting astrometry with {:d} stars...".format(len(self.paired_stars)))
            QtWidgets.QApplication.processEvents()
            self.first_platepar_fit = True
            # The fit sigma-clips gross positional mispairs and refits on the clean set
            self._fitPickedStarsImpl()

            # Note: catalog LM restoration is handled by the caller (autoFitAstrometryNet)

            # Update the display
            self.updateStars()
            self.status_bar.showMessage("Auto-fit complete: {:d} stars matched".format(len(self.paired_stars)))
        else:
            # Restore user's settings even if fit failed
            self.platepar.equal_aspect = user_equal_aspect
            self.platepar.asymmetry_corr = user_asymmetry_corr
            self.platepar.force_distortion_centre = user_force_distortion_centre
            self.platepar.setDistortionType(user_distortion_type, reset_params=True)
            self.platepar.refraction = user_refraction
            self.fit_only_pointing = user_fit_only_pointing

            print("  Not enough matched stars for fitting (need >= 10)")
            self.updateStars()
            self.status_bar.showMessage("Auto-fit: not enough star matches")

        # Show astrometry.net quad stars if available
        if self.astrometry_solution_info is not None:
            quad_count = len(self.astrometry_solution_info.get('quad_stars', []))
            if quad_count > 0:
                self.astrometry_stars_visible = True
                self.astrometry_quad_markers.show()
                self.astrometry_quad_markers2.show()
                self.updateAstrometryNetStarMarkers()
                print()
                print("Showing astrometry.net quad stars: {:d} (magenta)".format(quad_count))
                print("  Magenta = catalog stars used for initial geometric match")
                print("Press Shift+H to toggle visibility")


    def getFOVcentre(self):
        """ Asks the user to input the centre of the FOV in altitude and azimuth. """

        # Get FOV centre
        d = QFOVinputDialog(self)
        d.loadLensTemplates(self.config, self.dir_path, self.config.width, self.config.height)

        # Get inputs regardless of OK or Cancel - both use same defaults if empty
        d.exec()
        data = d.getInputs()

        self.azim_centre, self.alt_centre, rot_horizontal, lenses_template_file = data

        # read platepar data from a reference file
        if lenses_template_file != "none":
            self.loadPlatepar(update=False, platepar_file=lenses_template_file)

        # Wrap azimuth to 0-360 range
        self.azim_centre %= 360

        # Limit the altitude to 89 deg
        if self.alt_centre >= 90:
            self.alt_centre = 89.0

        # Wrap the rotation in the 0-360 range
        rot_horizontal %= 360

        # Get the middle time of the first FF
        img_time = self.img_handle.currentTime()

        # Set the reference platepar time to the time of the FF
        self.platepar.JD = date2JD(*img_time)

        # Set the reference hour angle
        self.platepar.Ho = JD2HourAngle(self.platepar.JD)

        # Convert the FOV centre (apparent alt/az) to true RA/Dec in the epoch of date, which is the frame of
        #   the platepar reference pointing (see Platepar.computeRefAltAz)
        ra, dec = apparentAltAz2TrueOfDateRaDec(self.azim_centre, self.alt_centre, date2JD(*img_time),
            self.platepar.lat, self.platepar.lon, refraction=self.platepar.refraction,
            refraction_scale=refractionScale(self.platepar.elev))

        return ra, dec, rot_horizontal, lenses_template_file


    def detectInputType(self,  beginning_time=None, use_fr_files=False, load=False):
        """
        Tries to find image files to load by looking at the self.dir_path folder. If the files
        in the folder must be loaded individually rather than a group, opens a file explorer
        for you to select one to load.

        Keyword arguments:
            beginning_time: [datetime] Datetime of the video beginning. Optional, only can be given for
                video input formats.
            use_fr_files: [bool] Include FR files together with FF files. False by default.
            load: [bool] If state was most recently loaded. Allows you to skip the file dialog if
                        you know which file is to opened.


        """

        img_handle = None

        # Load a state file
        if os.path.isfile(self.input_path):
            img_handle = detectInputTypeFile(self.input_path, self.config, beginning_time=beginning_time, 
                                             flipud=self.flipud)
        
        # Load given data from a folder
        elif os.path.isdir(self.input_path):

            # Detect input file type and load appropriate input plugin
            img_handle = detectInputTypeFolder(self.dir_path, self.config, beginning_time=beginning_time, \
                use_fr_files=self.use_fr_files, flipud=self.flipud)

            # If the data was not being able to load from the folder, choose a file to load
            if img_handle is None:
                self.input_path = QtWidgets.QFileDialog.getOpenFileName(self, "Select image/video file to open",
                    self.dir_path, "All readable files (*.fits *.bin *.mp4 *.avi *.mkv *.vid *.png *.jpg *.bmp *.nef *.tif);;" + \
                                   "All files (*);;" + \
                                   "FF and FR Files (*.fits;*.bin);;" + \
                                   "Video Files (*.mp4 *.avi *.mkv);;" + \
                                   "VID Files (*.vid);;" + \
                                   "FITS Files (*.fits);;" + \
                                   "BIN Files (*.bin);;" + \
                                   "Image Files (*.png *.jpg *.bmp *.nef *.tif)")[0]


        # If no previous ways of opening data was successful, open a file
        if img_handle is None:
            img_handle = detectInputTypeFile(self.input_path, self.config, beginning_time=beginning_time, 
                                             flipud=self.flipud)

        self.img_handle = img_handle


    def loadCalstars(self):
        """ Loads data from calstars file and updates self.calstars """

        # Find the CALSTARS file in the given folder
        calstars_file = None
        for cal_file in os.listdir(self.dir_path):
            if ('CALSTARS' in cal_file) and ('.txt' in cal_file):
                calstars_file = cal_file
                break

        if calstars_file is None:

            # Check if the calstars file is required
            if hasattr(self, 'img_handle') and self.img_handle.require_calstars:
                qmessagebox(title='CALSTARS error',
                            message='CALSTARS file could not be found in the given directory!',
                            message_type="info")

                self.calstars = {}

                return None


            # Skip the automatic extraction if disabled in the File Manager
            elif not getattr(self, 'auto_extract_calstars', False):

                print("The CALSTARS file is missing - automatic star extraction is disabled "
                      "in the File Manager, loading without star data.")
                self.calstars_chunk_frames = 256
                calstars_list = []


            # Try generating CALSTARS automatically
            else:

                print("The CALSTARS file is missing, trying to generate it automatically...")

                # No CALSTARS file to read the chunk size from - don't inherit a previous
                # folder's value
                self.calstars_chunk_frames = 256
                try:
                    # Run in the background so the Stop button can skip the extraction. On the
                    # initial load the status bar/Stop button don't exist yet - run directly
                    if hasattr(self, 'stop_button'):
                        self.status_bar.showMessage(
                            "No CALSTARS file found - extracting stars (Stop loads without star data)...")
                        calstars_list = self.runInBackground(
                            extractStarsAndSave, self.config, self.dir_path)
                    else:
                        calstars_list = extractStarsAndSave(self.config, self.dir_path)

                except OperationCancelled:
                    # The abandoned extraction keeps running and will still write the CALSTARS
                    # file to disk when it finishes - only this session ignores it
                    print("Star extraction stopped - loading without star data. The extraction "
                          "continues in the background and will still write a CALSTARS file.")
                    self.status_bar.showMessage("Star extraction stopped - loaded without star data")
                    calstars_list = []

                except Exception as e:
                    print("ERROR: Star extraction failed: {:s}".format(str(e)))
                    calstars_list = []


        else:

            # Load the calstars file
            calstars_list, self.calstars_chunk_frames = CALSTARS.readCALSTARS(
                self.dir_path, calstars_file)

            print('CALSTARS file: ' + calstars_file + ' loaded!')


        # Convert the list to a dictionary
        self.calstars = {ff_file: star_data for ff_file, star_data in calstars_list}

        # Update Find Best Frame button state (disable if only one frame)
        self.updateFindBestFrameButton()


    def updateFindBestFrameButton(self):
        """ Enable/disable the Find Best Frame button based on the number of frames with star
            data - from CALSTARS and/or from re-detected (override) frames. """
        if hasattr(self, 'tab') and hasattr(self.tab, 'param_manager'):

            # Count frames with stars from both sources - a station without a CALSTARS file
            # still gets frames to rank once stars are re-detected in the session
            frames = set()
            if hasattr(self, 'calstars') and self.calstars:
                frames.update(ff for ff, stars in self.calstars.items() if len(stars) > 0)
            if getattr(self, 'star_detection_override_data', None):
                frames.update(ff for ff, stars in self.star_detection_override_data.items()
                              if len(stars) > 0)

            # Disable the button if there's only one frame or no frames
            enable = len(frames) > 1
            self.tab.param_manager.find_best_frame_button.setEnabled(enable)
            if not enable:
                self.tab.param_manager.find_best_frame_button.setToolTip(
                    "Only one frame available - no need to find best frame")
            else:
                self.tab.param_manager.find_best_frame_button.setToolTip(
                    "Find the frame with best star distribution for calibration")


    def reloadGeoPoints(self):
        """ Reload the file with geo points. """

        if self.geo_points_obj is not None:
            if os.path.isfile(self.geo_points_input):
                self.geo_points_obj = GeoPoints(self.geo_points_input)

                # Remove all geo points from the picked list
                self.paired_stars.removeGeoPoints()

                self.updateStars()


    def runInBackground(self, func, *args, **kwargs):
        """ Run a blocking function in a background thread while keeping the UI responsive.

        Use this for CPU-bound operations (astrometry solving, catalog loading, etc.)
        that would otherwise trigger the OS 'application not responding' warning.

        Note: The function must NOT access Qt widgets or shared mutable state.

        Arguments:
            func: [callable] Function to run. If it takes a `stop_event` keyword, it is handed
                one: Stop then sets the event and the worker can wind itself up instead of
                being merely abandoned. A worker without that keyword is still abandoned, so it
                runs to completion in the background with its result discarded.
            *args, **kwargs: Arguments passed to the function.

        Returns:
            The return value of func(*args, **kwargs).

        Raises:
            OperationCancelled if the user presses Stop while waiting.
            Any exception raised by func.
        """
        result = {}

        # Hand the worker a stop event if it knows what to do with one. Abandoning the thread
        # is not enough on its own: the astrometry.net solve is a five-second polling loop, so
        # an abandoned worker keeps polling the server (and printing to the console) for
        # another minute, which reads as "Stop did nothing".
        stop_event = threading.Event()
        cooperative = 'stop_event' in kwargs
        if not cooperative:
            try:
                cooperative = 'stop_event' in inspect.signature(func).parameters
            except (TypeError, ValueError):
                cooperative = False

        if cooperative:
            kwargs['stop_event'] = stop_event

        def worker():
            try:
                result['value'] = func(*args, **kwargs)
            except BaseException as e:
                result['error'] = e

        # A daemon thread, unlike a ThreadPoolExecutor worker, does not block interpreter
        # exit - concurrent.futures registers an atexit hook that joins its threads, so an
        # operation abandoned by Stop (or still running when the window is closed) would
        # keep the process alive in the terminal until it finishes
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        self._background_thread = thread

        # Show the Stop button while waiting. The worker thread cannot be interrupted
        # (the solver is blocking C code), so Stop abandons it: the thread keeps running
        # to completion in the background but its result is discarded.
        self._beginCancellableOperation()
        try:
            while thread.is_alive():
                self._checkCancelled()
                time.sleep(0.05)
        except OperationCancelled:
            stop_event.set()
            if cooperative:
                print("Background operation cancelled - asking the worker to stop.")
            else:
                print("Background operation cancelled - abandoning the worker thread.")
            raise
        finally:
            self._endCancellableOperation()

        if 'error' in result:
            raise result['error']

        return result.get('value')


    def detectedStarsLimMag(self):
        """ Catalog limiting magnitude that the night's detected stars call for, or None if it cannot
        be told (no detections or uncalibrated photometry). See StarCatalog.detectedStarsLimMag.
        """

        intensities = [np.array(star_data)[:, 2] for star_data in getattr(self, 'calstars', {}).values()
                       if len(star_data)]
        if not intensities:
            return None

        return StarCatalog.detectedStarsLimMag(np.concatenate(intensities), self.platepar.mag_lev,
                                               self.platepar.mag_lev_stddev)

    def loadCatalogStars(self, lim_mag):
        """ Loads stars from the BSC star catalog.

        Arguments:
            lim_mag: [float] Limiting magnitude of catalog stars.

        """

        # If the star catalog path doesn't exist, use the catalog available in the repository
        if not os.path.isdir(self.config.star_catalog_path):
            self.config.star_catalog_path = os.path.join(self.config.rms_root_dir, 'Catalogs')
            print("Updated catalog path to: ", self.config.star_catalog_path)

        # Compute the number of years from J2000
        years_from_J2000 = (
            self.img_handle.beginning_datetime - datetime.datetime(2000, 1, 1, 12, 0, 0)
                ).days/365.25
    
        # Load catalog stars
        catalog_results = StarCatalog.readStarCatalog(
            self.config.star_catalog_path, self.config.star_catalog_file,
            years_from_J2000=years_from_J2000,
            lim_mag=lim_mag,
            mag_band_ratios=self.config.star_catalog_band_ratios,
            additional_fields=['spectraltype_esphs', 'preferred_name', 'common_name', 'bayer_name', 'Simbad_OType',
                              'phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag',
                              'B', 'V', 'R', 'Ic'])

        if len(catalog_results) == 4:
            self.catalog_stars, self.mag_band_string, self.config.star_catalog_band_ratios, extras = catalog_results
        else:
            self.catalog_stars, self.mag_band_string, self.config.star_catalog_band_ratios = catalog_results
            extras = {}

        # Extract spectral type
        if 'spectraltype_esphs' in extras:
            # Decode bytes to strings if necessary
            self.catalog_stars_spectral_type = np.array([x.decode('utf-8') for x in extras['spectraltype_esphs']])
        else:
            self.catalog_stars_spectral_type = None

        # Extract preferred name
        if 'preferred_name' in extras:
            # Decode bytes to strings if necessary
            self.catalog_stars_preferred_names = np.array([x.decode('utf-8') for x in extras['preferred_name']])

            # Extract bayer_name if available
            if 'bayer_name' in extras:
                self.catalog_stars_bayer_names = np.array([x.decode('utf-8') for x in extras['bayer_name']])
            else:
                self.catalog_stars_bayer_names = None

            # Extract common_name if available
            if 'common_name' in extras:
                raw_common_names = np.array([x.decode('utf-8') for x in extras['common_name']])
            else:
                raw_common_names = None

            # Build display names with priority: common_name > bayer_name > preferred_name
            display_names = []
            for i in range(len(self.catalog_stars_preferred_names)):
                pref = self.catalog_stars_preferred_names[i].strip()
                common = raw_common_names[i].strip() if raw_common_names is not None else ''
                bayer = self.catalog_stars_bayer_names[i].strip() if self.catalog_stars_bayer_names is not None else ''

                if common:
                    display_names.append(common)
                elif bayer:
                    display_names.append(bayer)
                else:
                    display_names.append(pref)
            self.catalog_stars_common_names = np.array(display_names)
        else:
            self.catalog_stars_preferred_names = None
            self.catalog_stars_common_names = None
            self.catalog_stars_bayer_names = None

        # Extract Simbad object type (for photometry filtering)
        if 'Simbad_OType' in extras:
            self.catalog_stars_simbad_otypes = np.array([x.decode('utf-8') for x in extras['Simbad_OType']])
        else:
            self.catalog_stars_simbad_otypes = None

        # Extract individual G/BP/RP magnitudes (for band ratio fitting)
        if 'phot_g_mean_mag' in extras:
            self.catalog_stars_g = extras['phot_g_mean_mag'].astype(np.float64)
        else:
            self.catalog_stars_g = None
        if 'phot_bp_mean_mag' in extras:
            self.catalog_stars_bp = extras['phot_bp_mean_mag'].astype(np.float64)
        else:
            self.catalog_stars_bp = None
        if 'phot_rp_mean_mag' in extras:
            self.catalog_stars_rp = extras['phot_rp_mean_mag'].astype(np.float64)
        else:
            self.catalog_stars_rp = None

        # Extract individual BVRI magnitudes (for band ratio fitting)
        for band_name in ['B', 'V', 'R', 'Ic']:
            attr = 'catalog_stars_' + band_name
            if band_name in extras:
                setattr(self, attr, extras[band_name].astype(np.float64))
            else:
                setattr(self, attr, None)

        # Precompute HTML strings for star labels (spectral type + name)
        # This avoids building HTML strings on every updateStars() call
        self._precomputeStarLabelHTML()

        # Clear any cached TextItem objects when catalog changes
        self._star_label_cache = {}

        return self.catalog_stars


    def _precomputeStarLabelHTML(self):
        """Precompute HTML strings for star labels.

        This precomputes:
        - self._star_label_html_spectral: HTML for spectral type (with color)
        - self._star_label_html_name: HTML for star name (with SIMBAD link)

        These arrays are indexed by the catalog star index.
        """
        n_stars = len(self.catalog_stars) if self.catalog_stars is not None else 0

        # Initialize arrays
        self._star_label_html_spectral = [None] * n_stars
        self._star_label_html_name = [None] * n_stars

        if n_stars == 0:
            return

        # Precompute spectral type HTML
        if hasattr(self, 'catalog_stars_spectral_type') and self.catalog_stars_spectral_type is not None:
            for i, spec_type in enumerate(self.catalog_stars_spectral_type):
                if spec_type is None or len(spec_type) == 0:
                    continue

                # Determine color based on spectral type
                hex_color = "#90ee90"  # Default light green

                first_char = spec_type[0].upper()
                if 'infrared' in spec_type.lower():
                    hex_color = "#990000"  # Red
                elif first_char == 'O':
                    hex_color = "#9bb0ff"  # Blue
                elif first_char == 'B':
                    hex_color = "#aabfff"  # Blue-white
                elif first_char == 'A':
                    hex_color = "#cad7ff"  # White-Blue
                elif first_char == 'F':
                    hex_color = "#f8f7ff"  # White
                elif first_char == 'G':
                    hex_color = "#fff4ea"  # Yellow-white
                elif first_char == 'K':
                    hex_color = "#ffd2a1"  # Orange
                elif first_char == 'M':
                    hex_color = "#ffcc6f"  # Red-orange

                # Replace "infrared" with "IR"
                display_type = "IR" if 'infrared' in spec_type.lower() else spec_type

                self._star_label_html_spectral[i] = f'<span style="color: {hex_color};">{display_type}</span>'

        # Precompute star name HTML
        if hasattr(self, 'catalog_stars_preferred_names') and self.catalog_stars_preferred_names is not None:
            common_names = getattr(self, 'catalog_stars_common_names', None)

            for i, star_name in enumerate(self.catalog_stars_preferred_names):
                if star_name is None or len(star_name.strip()) == 0:
                    continue

                # Use HD/catalog name for SIMBAD URL
                url_name = star_name.replace(' ', '+')
                # Use common name for display (e.g., "Sirius" instead of "HD 48915")
                display_name = common_names[i] if common_names is not None and common_names[i] else star_name
                # Greyish color for name, formatted as link
                self._star_label_html_name[i] = f'<a href="https://simbad.cds.unistra.fr/simbad/sim-id?Ident={url_name}" style="color: #dddddd; text-decoration: none;">{display_name}</a>'


    def findStationFolder(self):
        """ Find the folder holding the config, mask and platepar the station of the loaded data runs
            with: ~/source/Stations/<stationID>, or the RMS root directory on a single-station install.
            A folder only counts if the .config in it is of the same station.

        Return:
            [str or None] Path to the station folder, None if there is none (or it is the data folder).
        """

        station_id = getattr(self.config, 'stationID', None)
        if not station_id:
            return None

        candidates = [os.path.join(os.path.expanduser("~"), "source", "Stations", station_id),
                      self.config.rms_root_dir]

        for candidate in candidates:

            if (not candidate) or (not os.path.isdir(candidate)):
                continue

            if os.path.realpath(candidate) == os.path.realpath(self.dir_path):
                continue

            if CalibrationFilesDialog._readStationId(candidate) == station_id:
                return candidate

        return None


    def _findPlatepar(self, dir_path=None):
        """Search for a platepar file in the given directory.

        If the default platepar name exists and is the only .cal file, return its path directly.
        If the default name is missing or multiple .cal files exist, prompt the user to pick one
        or create a new blank platepar.

        Arguments:
            dir_path: [str] Directory to search. Defaults to self.dir_path.

        Return:
            [str or None] Path to the selected platepar file, empty string if the user chose to
                          create a new blank platepar, or None if no UI is available yet
                          (pre-startup fallback).
        """

        if dir_path is None:
            dir_path = self.dir_path

        default_path = os.path.join(dir_path, self.config.platepar_name)
        cal_files = sorted(glob.glob(os.path.join(dir_path, '*.cal')))

        # Default name exists and is the only .cal file — use it directly
        if os.path.isfile(default_path) and len(cal_files) == 1:
            return default_path

        # No unique default platepar — let the user pick one or create blank
        if cal_files:
            items = [os.path.basename(f) for f in cal_files] \
                    + ["Browse for another platepar...", "Create new blank platepar"]

            item, ok = QtWidgets.QInputDialog.getItem(
                self, "Select platepar",
                "Found {:d} platepar file(s) in the folder.\n"
                "Select which one to load:".format(len(cal_files)),
                items, 0, False)

            if not ok:
                return None

            if item == "Create new blank platepar":
                return ''

            if item == "Browse for another platepar...":
                platepar_file = QtWidgets.QFileDialog.getOpenFileName(
                    self, "Select a platepar file",
                    dir_path, "Platepar files (*.cal);;All files (*)")[0]
                return platepar_file if platepar_file else None

            return os.path.join(dir_path, item)

        # No .cal files at all - use the platepar of the station, if this is the data folder (a night
        #   that is still being captured has none yet). It is loaded as the starting point for this
        #   folder: loadPlatepar points saving to the data folder, so the station's file is not overwritten.
        self._station_platepar_path = None
        if os.path.realpath(dir_path) == os.path.realpath(self.dir_path):
            station_dir = self.findStationFolder()
            if station_dir is not None:
                station_platepar_path = os.path.join(station_dir, self.config.platepar_name)
                if os.path.isfile(station_platepar_path):
                    print("No platepar in the data folder, using the station platepar:",
                          station_platepar_path)
                    self._station_platepar_path = station_platepar_path
                    return station_platepar_path

        # Offer to browse or create blank
        msg = QtWidgets.QMessageBox(self)
        msg.setWindowTitle("No platepar found")
        msg.setText("No platepar files were found in the folder.")
        browse_btn = msg.addButton("Browse...", QtWidgets.QMessageBox.ButtonRole.ActionRole)
        create_btn = msg.addButton("Create new", QtWidgets.QMessageBox.ButtonRole.ActionRole)
        msg.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        msg.exec()

        if msg.clickedButton() == browse_btn:
            platepar_file = QtWidgets.QFileDialog.getOpenFileName(
                self, "Select a platepar file",
                dir_path, "Platepar files (*.cal);;All files (*)")[0]
            return platepar_file if platepar_file else None

        if msg.clickedButton() == create_btn:
            return ''

        return None


    def syncPlateparFromConfig(self, platepar):
        """ Copy the station-specific values (location, resolution, gamma, station ID) from the
            current config into the given platepar and recompute the derived reference values.

        Arguments:
            platepar: [Platepar] Platepar to update in place.

        Return:
            [bool] True if the location (lat, lon, elev) changed.
        """

        location_changed = (platepar.lat != self.config.latitude) \
            or (platepar.lon != self.config.longitude) \
            or (platepar.elev != self.config.elevation)

        # Update the location from the config file
        platepar.lat = self.config.latitude
        platepar.lon = self.config.longitude
        platepar.elev = self.config.elevation

        platepar.X_res = self.config.width
        platepar.Y_res = self.config.height

        # Set the camera gamma from the config file
        platepar.gamma = self.config.gamma

        # Set station ID
        platepar.station_code = self.config.stationID

        # Compute the rotation w.r.t. horizon
        platepar.rotation_from_horiz = rotationWrtHorizon(platepar)

        # Update reference alt/az
        platepar.updateRefAltAz()

        return location_changed

    def loadPlatepar(self, update=False, platepar_file=None):
        """
        Open a file dialog and ask user to open the platepar file, changing self.platepar and self.platepar_file

        Arguments:
            update: [bool] Whether to update the gui after loading new platepar (leave as False if gui objects
                            may not exist)
            platepar_file: [string] path to a platepar file to be loaded. If not specified a dialog box in GUI
                            will be opened so user can specify one

        """

        platepar = Platepar()

        if self.config.platepar_name in os.listdir(self.dir_path):
            initial_file = os.path.join(self.dir_path, self.config.platepar_name)
        else:
            initial_file = self.dir_path

        # Open the file dialog no 'platepar_file' parameter was specified
        if platepar_file is None:
            platepar_file = QtWidgets.QFileDialog.getOpenFileName(self, "Select the platepar file",
                                                                  initial_file,
                                                                  "Platepar files (*.cal);;All files (*)")[0]

        if platepar_file == '':
            self.platepar = platepar
            self.makeNewPlatepar()
            self.platepar_file = os.path.join(self.dir_path, self.config.platepar_name)
            self.first_platepar_fit = True

        else:
            # Parse the platepar file
            try:
                self.platepar_fmt = platepar.read(platepar_file, use_flat=self.config.use_flat)

            except Exception as e:
                print('Loading platepar failed with error:' + repr(e))
                print(*traceback.format_exception(*sys.exc_info()))

                qmessagebox(title='Platepar file error',
                            message='The file you selected could not be loaded as a platepar file!',
                            message_type="error")

                self.loadPlatepar(update)
                return

            print('Platepar loaded:', platepar_file)
            print("FOV: {:.2f} x {:.2f} deg".format(*computeFOVSize(platepar)))

            # Set geo location and gamma from config, if they were updated
            self.syncPlateparFromConfig(platepar)

            self.first_platepar_fit = False

            self.platepar_file, self.platepar = platepar_file, platepar

            # The station platepar stood in for a data folder that has none: save to the data folder
            if platepar_file == getattr(self, '_station_platepar_path', None):
                self.platepar_file = os.path.join(self.dir_path, self.config.platepar_name)
                self._station_platepar_path = None


        if update:
            self.updateStars()
            self.drawPhotometryColoring()

            self.tab.param_manager.updatePlatepar()
            self.updateLeftLabels()

    def savePlatepar(self):
        """  Save platepar to a file """

        # If the platepar is new, save it to the working directory
        if (not self.platepar_file) or (not os.path.isfile(self.platepar_file)):
            self.platepar_file = os.path.join(self.dir_path, self.config.platepar_name)

        # Save the platepar file
        self.platepar.write(self.platepar_file, fmt=self.platepar_fmt, fov=computeFOVSize(self.platepar))
        self.platepar_modified = False
        self.updateFileManagerButton()
        print('Platepar written to:', self.platepar_file)

    def saveDefaultPlatepar(self):
        default_path = os.path.join(self.config.config_file_path, self.config.platepar_name)

        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Default Platepar", default_path,
            "Platepar files (*.cal);;All Files (*)")

        if file_path:
            self.platepar.write(file_path, fmt=self.platepar_fmt)
            print('Default platepar written to:', file_path)

    def showCalibrationFilesDialog(self, save_ftype=None):
        """Open the File Manager dialog, optionally auto-triggering Save for a file type."""

        # The File Manager handles mask.bmp, make sure the detection mask is the one being edited
        if self.mask_edit_mode != 'detection':
            self.setMaskEditMode('detection')

        dlg = CalibrationFilesDialog(self, parent=self)
        if save_ftype and isinstance(save_ftype, str):
            # Show the dialog and immediately trigger the save flow for the given type
            dlg.show()
            dlg._showSaveDialog(save_ftype)
            dlg.close()
        else:
            dlg.exec()

        # The dialog is parented to the main window, so Qt would keep it alive indefinitely -
        # delete it explicitly, otherwise every File Manager open leaks a full dialog widget tree
        dlg.deleteLater()

    def saveCurrentFrame(self):
        """ Saves the current frame to disk. """

        # Generate a name for the FF file which will be written to FTPdetectinfo
        dir_path = self.img_handle.dir_path

        # If the FF file is loaded, just copy its name
        if self.img_handle.input_type == 'ff':
            ff_name_ftp = self.img_handle.current_ff_file

        else:

            # Construct a fake FF file name
            ff_name_ftp = "FF_{:s}_".format(self.station_name) \
                          + self.img_handle.beginning_datetime.strftime("%Y%m%d_%H%M%S_") \
                          + "{:03d}".format(int(round(self.img_handle.beginning_datetime.microsecond/1000))) \
                          + "_0000000.fits"

        # Remove the file extension of the image file
        ff_name_ftp = ff_name_ftp.replace('.bin', '').replace('.fits', '')

        # Construct the file name
        frame_file_name = ff_name_ftp + "_frame_{:03d}".format(self.img.getFrame()) + '.png'
        frame_file_path = os.path.join(dir_path, frame_file_name)

        # Save the frame to disk
        saveImage(frame_file_path, self.img.getFrame())

        print('Frame {:.1f} saved to: {:s}'.format(self.img.getFrame(), frame_file_path))

    def makeNewPlatepar(self):
        """ Make a new platepar from the loaded one, but set the parameters from the config file. """

        # Update the location from the config file
        self.platepar.lat = self.config.latitude
        self.platepar.lon = self.config.longitude
        self.platepar.elev = self.config.elevation

        # Update image resolution from config
        self.platepar.X_res = self.config.width
        self.platepar.Y_res = self.config.height

        # Set the default vignetting coefficient scaled for this resolution
        self.platepar.addVignettingCoeff(use_flat=self.config.use_flat)

        # Set the camera gamma from the config file
        self.platepar.gamma = self.config.gamma

        # Estimate the scale
        scale_x = self.config.fov_w/self.config.width
        scale_y = self.config.fov_h/self.config.height
        self.platepar.F_scale = 1.0/((scale_x + scale_y)/2)

        # Reset the distortion coeffs
        self.platepar.resetDistortionParameters()


        # Set station ID
        self.platepar.station_code = self.config.stationID

        # Get the FOV centre if the image handle is available so the time can be extracted
        if hasattr(self, 'img_handle') and self.img_handle is not None:

            # Get reference RA, Dec of the image centre
            (
                self.platepar.RA_d, 
                self.platepar.dec_d, 
                self.platepar.rotation_from_horiz, 
                self.lenses
            ) = self.getFOVcentre()

            # Recalculate reference alt/az
            self.platepar.az_centre, self.platepar.alt_centre = trueOfDateRaDec2ApparentAltAz(self.platepar.RA_d, \
                self.platepar.dec_d, self.platepar.JD, self.platepar.lat, self.platepar.lon, \
                refraction=self.platepar.refraction, refraction_scale=refractionScale(self.platepar.elev))


        # Check that the calibration parameters are within the nominal range
        self.checkParamRange()

        # Compute the position angle
        self.platepar.pos_angle_ref = rotationWrtHorizonToPosAngle(self.platepar,
                                                                   self.platepar.rotation_from_horiz)

        self.platepar.auto_check_fit_refined = False
        self.platepar.auto_recalibrated = False

        # Indicate that this is the first fit of the platepar
        self.first_platepar_fit = True

        # Reset paired stars
        self.paired_stars = PairedStars()
        self.residuals = None

        # Indicate that a new platepar is being made
        self.new_platepar = True
        self.platepar_modified = True

        if hasattr(self, 'tab'):
            self.tab.param_manager.updatePlatepar()
            self.updateLeftLabels()
            self.updateStars()
            self.updateDistortion()


    def usingUWOData(self):
        """ Return True if using any UWO instrument data. """

        if self.img_handle is None:
            return False

        if self.img_handle.input_type == 'images':
            if self.img_handle.uwo_png_mode:
                return True

        elif self.img_handle.input_type == 'vid':
                return True

        return False


    def loadFlat(self, force_dialog=False):
        """ Open a file dialog and ask user to load a flat field. """

        file_names_to_check = [
            self.config.flat_file
            ]
        
        # If we're running in the UWO mode or using a .vid file, add the UWO flat file name
        if self.usingUWOData():
            file_names_to_check.append('flat.png')

        # Check if any of the flat files exist in the folder
        initial_file = None
        for file_name in file_names_to_check:
            if file_name in os.listdir(self.dir_path):
                initial_file = os.path.join(self.dir_path, file_name)
                break


        # If using UWO files, automatically load the flat file and skip the dialog
        if not force_dialog and self.usingUWOData() and initial_file is not None:
            flat_file = initial_file

        else:

            if initial_file is None:
                initial_file = self.dir_path

            # Open the file dialog to select the flat field file
            flat_file = QtWidgets.QFileDialog.getOpenFileName(self, "Select the flat field file", initial_file,
                                                    "Image files (*.png *.jpg *.bmp);;All files (*)")[0]

        if not flat_file:
            return False, None

        print("Loading the flat file:", flat_file)

        try:
            # Load the flat, byteswap the flat if vid file is used or UWO png
            # The calibration frames follow the camera's integer type, not the display buffer (the
            #   full-precision average is displayed as a float)
            flat = loadFlat(*os.path.split(flat_file), dtype=self.img.native_dtype,
                      byteswap=self.img_handle.byteswap)
            flat.flat_img = np.swapaxes(flat.flat_img, 0, 1)

            print("Flat loaded successfully!")
            
        except Exception as e:
            
            print("Loading the flat failed with error: " + repr(e))
            print()
            print(*traceback.format_exception(*sys.exc_info()))

            qmessagebox(title='Flat field file error',
                message='Flat could not be loaded!',
                message_type="error")

            return False, None

        # Check if the size of the file matches
        if self.img.data.shape != flat.flat_img.shape:
            qmessagebox(title='Flat field file error',
                        message='The size of the flat field does not match the size of the image!',
                        message_type="error")

            flat = None

        # Check if the flat field was successfully loaded
        if flat is None:
            qmessagebox(title='Flat field file error',
                        message='The file you selected could not be loaded as a flat field!',
                        message_type="error")

        return flat_file, flat


    def loadDark(self, force_dialog=False):
        """ Open a file dialog and ask user to load a dark frame. """

        file_names_to_check = [
            self.config.dark_file
            ]

        # If we're running in the UWO mode or using a .vid file, add the UWO dark file name
        if self.usingUWOData():
            file_names_to_check.append('bias.png')
            file_names_to_check.append('dark.png')

        # Locate the dark frame file in the folder
        initial_file = None
        for file_name in file_names_to_check:
            if file_name in os.listdir(self.dir_path):
                initial_file = os.path.join(self.dir_path, file_name)
                break

        # If using UWO files, automatically load the dark file and skip the dialog
        if not force_dialog and self.usingUWOData() and (initial_file is not None):
            dark_file = initial_file

        else:

            if initial_file is None:
                initial_file = self.dir_path

            # Open the file dialog to select the dark frame file
            dark_file = QtWidgets.QFileDialog.getOpenFileName(self, "Select the dark frame file",
                initial_file, "Image files (*.png *.jpg *.bmp *.nef *.cr2);;All files (*)")[0]

        if not dark_file:
            return False, None

        print("Loading the dark frame file:", dark_file)

        try:

            # Load the dark
            dark = loadDark(*os.path.split(dark_file), dtype=self.img.native_dtype, \
                                  byteswap=self.img_handle.byteswap)
            
            print("Dark loaded successfully!")

        except Exception as e:

            print("Loading the dark failed with error: " + repr(e))
            print()
            print(*traceback.format_exception(*sys.exc_info()))

            qmessagebox(title='Dark frame error',
                        message='Dark frame could not be loaded!',
                        message_type="error")

            return False, None

        dark = dark.astype(self.img.native_dtype).T

        # Check if the size of the file matches
        if self.img.data.shape != dark.shape:
            print()
            print('Size of the dark frame:', dark.shape)
            print('Size of the image:', self.img.data.shape)
            qmessagebox(title='Dark field file error',
                        message='The size of the dark frame does not match the size of the image!',
                        message_type="error")

            dark = None

        # Check if the dark frame was successfully loaded
        if dark is None:
            qmessagebox(title='Dark field file error',
                        message='The file you selected could not be loaded as a dark field!',
                        message_type="error")

        return dark_file, dark


    def addCentroid(self, frame, x_centroid, y_centroid, mode=1, 
                    background_intensity=0, snr=1, saturated=False):
        """
        Adds or modifies a pick marker at given frame to self.pick_list with given information

        Arguments:
            frame: [int] Frame to add/modify pick to.
            x_centroid: [float] x coordinate of pick.
            y_centroid: [float] y coordinate of pick.

        Keyword arguments:
            mode: [0 or 1] The mode of the pick, 0 is yellow, 1 is red.
            background_intensity: [float] Background intensity of the pick.
            snr: [float] Signal to noise ratio of the pick.
            saturated: [bool] Whether the pick is saturated.

        """
        print('Added centroid at ({:.2f}, {:.2f}) on frame {:d}'.format(x_centroid, y_centroid, frame))

        pick = self.getCurrentPick()
        if pick:
            pick['x_centroid'] = x_centroid
            pick['y_centroid'] = y_centroid
            pick['mode'] = mode

        else:
            pick = {'x_centroid': x_centroid,
                    'y_centroid': y_centroid,
                    'mode': mode,
                    'intensity_sum': 1,
                    'photometry_pixels': None,
                    'background_intensity': background_intensity,
                    'snr': snr,
                    'saturated': saturated}
            self.pick_list[frame] = pick

        self.tab.debruijn.modifyRow(frame, mode)

        self.updateGreatCircle()

        # Update Kalman/ASTRA Ready status if instance exists
        if hasattr(self, 'astra_dialog') and self.astra_dialog is not None:
            self.checkASTRACanRun()
            self.checkKalmanCanRun()

    def removeCentroid(self, frame):
        """
        Removes the pick from given frame if it is there

        Arguments:
            frame: [int] frame to remove pick from

        """
        pick = self.getCurrentPick()
        if pick and pick['x_centroid']:
            print('Removed centroid at ({:.2f}, {:.2f}) on frame {:d}'.format(pick['x_centroid'],
                                                                              pick['y_centroid'],
                                                                              self.img.getFrame()))

            self.pick_list[self.img.getFrame()]['x_centroid'] = None
            self.pick_list[self.img.getFrame()]['y_centroid'] = None
            self.pick_list[self.img.getFrame()]['mode'] = None
            self.tab.debruijn.removeRow(frame)

        # Update Kalman/ASTRA Ready status if instance exists
        if hasattr(self, 'astra_dialog') and self.astra_dialog is not None:
            self.checkASTRACanRun()
            self.checkKalmanCanRun()


    def centroid(self, prev_x_cent=None, prev_y_cent=None):
        """ Find the centroid of the star clicked on the image. """

        self.updateBottomLabel()
        # If the centroid from the previous iteration is given, use that as the centre
        if (prev_x_cent is not None) and (prev_y_cent is not None):
            mouse_x = prev_x_cent
            mouse_y = prev_y_cent

        else:
            mouse_x = self.mouse_x - 0.5
            mouse_y = self.mouse_y - 0.5

        # Check if the mouse was pressed outside the FOV
        if mouse_x is None:
            return None, None, None, None, None, None

        ### Extract part of image around the mouse cursor ###
        ######################################################################################################

        # Outer circle radius
        outer_radius = self.star_aperture_radius*2

        x_min = int(round(mouse_x - outer_radius))
        if x_min < 0: x_min = 0

        x_max = int(round(mouse_x + outer_radius))
        if x_max > self.platepar.X_res - 1:
            x_max = self.platepar.X_res - 1

        y_min = int(round(mouse_y - outer_radius))
        if y_min < 0: y_min = 0

        y_max = int(round(mouse_y + outer_radius))
        if y_max > self.platepar.Y_res - 1:
            y_max = self.platepar.Y_res - 1

        # Crop the image for centroiding
        # In SkyFit mode: use avepixel for FF files to match calstars extraction
        # In ManualReduction mode: use current displayed frame (individual frame data)
        if self.mode == 'skyfit' and hasattr(self.img_handle, 'ff') and self.img_handle.ff is not None:
            # For FF files in SkyFit mode, use avepixel (same as calstars extraction), preferring
            # the full-precision average if the FF file carries one
            if getattr(self.img_handle.ff, 'avepixel16', None) is not None:
                avepixel_data = self.img_handle.ff.avepixel16.T.astype(np.float32)/256.0
            else:
                avepixel_data = self.img_handle.ff.avepixel.T
            # Apply dark and flat if available (same processing as displayed image)
            if self.dark is not None:
                avepixel_data = applyDark(avepixel_data, self.dark)
            if self.flat_struct is not None:
                avepixel_data = applyFlat(avepixel_data, self.flat_struct)
            img_crop_orig = avepixel_data[x_min:x_max, y_min:y_max]
        else:
            # For ManualReduction mode or non-FF inputs, use the current displayed image
            img_crop_orig = self.img.data[x_min:x_max, y_min:y_max]

        # Perform gamma correction
        img_crop = gammaCorrectionImage(img_crop_orig, responseOf(self.config),
                                        bp=0, wp=(2**self.config.bit_depth - 1), out_type=np.float32)


        ######################################################################################################

        ### Estimate the background ###
        ######################################################################################################

        # Create an image mask with the same size as the cropped image
        annulus_mask = np.zeros_like(img_crop)
        aperture_mask = np.zeros_like(img_crop)

        # Create a circular mask
        for i in range(img_crop.shape[0]):
            for j in range(img_crop.shape[1]):

                # Calculate distance of pixel from centre of the cropped image
                i_rel = i - img_crop.shape[0]/2
                j_rel = j - img_crop.shape[1]/2
                pix_dist = math.sqrt(i_rel**2 + j_rel**2)

                # Take only those pixels between the inner and the outer circle
                if (pix_dist <= outer_radius) and (pix_dist > self.star_aperture_radius):
                    annulus_mask[i, j] = 1

                # Take only those pixels within the star aperture radius
                if pix_dist <= self.star_aperture_radius:
                    aperture_mask[i, j] = 1


        # Compute the median of the pixels in the aperture mask as the background
        bg_median = np.median(img_crop[annulus_mask == 1])

        # Compute the standard deviation of the pixels in the aperture mask
        bg_std = np.std(img_crop[annulus_mask == 1])


        ######################################################################################################


        ### Check for saturation ###
        ######################################################################################################
        # If 10 or more pixels are saturated (within 2% of the maximum value), mark the pick as saturated

        # Count the number of pixels above the saturation threshold (original non-gramma corrected image)
        # Apply the mask to only include the pixels within the star aperture radius
        saturated_count = np.sum(img_crop_orig[aperture_mask == 1] > self.saturation_threshold)

        # print("Saturation threshold: {:.2f}, count: {:d}".format(self.saturation_threshold, saturated_count))

        # If 2 or more pixels are saturated, mark the pick as saturated
        min_saturated_px_count = 2
        if saturated_count >= min_saturated_px_count:
            saturated = True
        else:
            saturated = False

        ######################################################################################################


        ### Calculate the centroid using a center of mass method ###
        ######################################################################################################
        x_acc = 0
        y_acc = 0
        source_intens = 0
        source_px_count = 0

        for i in range(img_crop.shape[0]):
            for j in range(img_crop.shape[1]):

                # Calculate distance of pixel from centre of the cropped image
                i_rel = i - img_crop.shape[0]/2
                j_rel = j - img_crop.shape[1]/2
                pix_dist = math.sqrt(i_rel**2 + j_rel**2)

                # Take only those pixels between the inner and the outer circle
                if pix_dist <= self.star_aperture_radius:
                    x_acc += i*(img_crop[i, j] - bg_median)
                    y_acc += j*(img_crop[i, j] - bg_median)
                    source_intens += img_crop[i, j] - bg_median
                    source_px_count += 1

        if source_intens > 0:
            x_centroid = x_acc/source_intens + x_min
            y_centroid = y_acc/source_intens + y_min
        else:
            x_centroid = mouse_x
            y_centroid = mouse_y

        ######################################################################################################

        ### Calculate the FWHM ###

        # Convert centroid to cropped image coordinates
        x_centroid_crop = x_centroid - x_min
        y_centroid_crop = y_centroid - y_min

        # Initialize moment accumulators
        moment_x = 0.0
        moment_y = 0.0
        total_flux = 0.0

        for i in range(img_crop.shape[0]):
            for j in range(img_crop.shape[1]):
                i_rel = i - img_crop.shape[0]/2
                j_rel = j - img_crop.shape[1]/2
                pix_dist = math.sqrt(i_rel**2 + j_rel**2)

                if pix_dist <= self.star_aperture_radius:
                    net_flux = img_crop[i, j] - bg_median
                    if net_flux > 0:
                        dx = i - x_centroid_crop
                        dy = j - y_centroid_crop
                        moment_x += net_flux*dx**2
                        moment_y += net_flux*dy**2
                        total_flux += net_flux

        # Compute sigma and FWHM
        fwhm_x = fwhm_y = fwhm = 0
        if total_flux > 0:

            # Compute the standard deviations in x and y directions
            sigma_x = math.sqrt(moment_x/total_flux)
            sigma_y = math.sqrt(moment_y/total_flux)

            # Compute the circular sigma
            sigma = math.sqrt((moment_x + moment_y)/(2*total_flux))

            # Compute a circular FWHM
            fwhm = 2.355*sigma

        ######################################################################################################


        # ######################################################################################################

        # # Left - image, right - horizontal profile of the star
        # plt.figure(figsize=(12, 6))

        # # Plot the image
        # plt.subplot(1, 2, 1)

        # # Plot a background-subtracted cropped image (colormap red for above zero and blue for below zero)
        # img_ax = plt.imshow(img_crop - bg_median, cmap='bwr')

        # # Plot a circle with the radius of the star aperture
        # circle = plt.Circle((img_crop.shape[1]/2, img_crop.shape[0]/2), self.star_aperture_radius, color='black', fill=False, label='Aperture')
        # plt.gca().add_artist(circle)

        # # Plot the centroid location
        # plt.scatter(y_centroid - y_min, x_centroid - x_min, color='black', s=100, marker='x', label='Centroid')

        # # Plot the sigma as the radius around the centroid
        # circle = plt.Circle((y_centroid - y_min, x_centroid - x_min), sigma, color='orange', fill=False, label='1 Sigma')
        # plt.gca().add_artist(circle)

        # # Plot the FWHM as the radius around the centroid
        # circle = plt.Circle((y_centroid - y_min, x_centroid - x_min), fwhm/2, color='green', fill=False, label='FWHM')
        # plt.gca().add_artist(circle)

        # plt.legend()

        # # Add a colorbar on the brightness of the image
        # plt.colorbar(img_ax, label='Brightness')

        # plt.gca().invert_yaxis()
        # plt.gca().invert_xaxis()


        # # Plot the horizontal profile of the star
        # plt.subplot(1, 2, 2)

        # # Compute the horizontal profile of the star
        # # Cut the image horizontally at the centroid (y_centroid)
        # horizontal_profile = img_crop[int(round(x_centroid - x_min)), :]
        # plt.plot(horizontal_profile - bg_median, label='Horizontal profile')

        # # Plot the background level
        # plt.axhline(y=0, color='black', linestyle='--', label='Background level')

        # # Plot the centroid location
        # plt.axvline(x=y_centroid - y_min, color='black', linestyle=':', label='Centroid')

        # # Plot the FWHM as the radius around the centroid
        # plt.axvline(x=y_centroid - y_min - fwhm/2, color='green', linestyle=':', label='FWHM')
        # plt.axvline(x=y_centroid - y_min + fwhm/2, color='green', linestyle=':')

        # # Plot the sigma as the radius around the centroid
        # plt.axvline(x=y_centroid - y_min - sigma, color='orange', linestyle=':', label='1 Sigma')
        # plt.axvline(x=y_centroid - y_min + sigma, color='orange', linestyle=':')

        # plt.legend()


        # plt.show()

        # ######################################################################################################


        # Compute the SNR using the "CCD equation" (Howell et al., 1989)
        snr = signalToNoise(source_intens, source_px_count, bg_median, bg_std)

        # Debug print
        if prev_x_cent is not None:
            print('Centroid at ({:7.2f}, {:7.2f}), FWHM {:5.2f}, intensity {:9d}, SNR {:6.2f}, saturated: {}'.format(
                x_centroid, y_centroid, fwhm, int(source_intens), snr, saturated))

        return x_centroid, y_centroid, fwhm, source_intens, snr, saturated


    def updateGreatCircle(self):
        """ Fits great circle to observations. """

        # Extract picked points
        good_picks = collections.OrderedDict((frame, pick) for frame, pick in self.pick_list.items() 
                                             if (pick['mode'] == 1) and (pick['x_centroid'] is not None))

        # Remove the old great circle
        self.great_circle_line.clear()

        # If there are more than 2 picks, fit a great circle to the picks
        # If ground points are measured, don't fit the great circle
        if (len(good_picks) > 1) and (not self.meas_ground_points):

            # Sort picks by frame
            good_picks = collections.OrderedDict(sorted(good_picks.items(), key=lambda t: t[0]))

            # Extract X, Y data
            frames = np.array(list(good_picks.keys()))
            x_data = [pick['x_centroid'] for frame, pick in good_picks.items()]
            y_data = [pick['y_centroid'] for frame, pick in good_picks.items()]


            # Compute RA/Dec of the pick if the platepar is available
            if self.platepar is not None:

                # Compute time data
                time_data = [jd2Date(datetime2JD(self.img_handle.currentFrameTime(frame_no=frame, dt_obj=True)))
                    for frame in frames]

                # Compute measured RA/Dec from image coordinates
                _, ra_data, dec_data, _ = xyToRaDecPP(time_data, x_data, \
                    y_data, np.ones_like(x_data), self.platepar, measurement=True, \
                    extinction_correction=False, precompute_pointing_corr=True)

                cartesian_points = []

                # Convert equatorial coordinates to a unit direction vector in the ECI frame
                for ra, dec in zip(ra_data, dec_data):

                    vect = vectNorm(raDec2Vector(ra, dec))

                    if np.any(np.isnan(vect)):
                        continue

                    cartesian_points.append(vect)

                cartesian_points = np.array(cartesian_points)

                # Fit a great circle through observations
                x_arr, y_arr, z_arr = cartesian_points.T
                coeffs, theta0, phi0 = fitGreatCircle(x_arr, y_arr, z_arr)

                # # Find the great circle phase angle at the middle of the observation
                # ra_mid = np.mean(ra_data)
                # dec_mid = np.mean(dec_data)
                # ra_list_temp = [ra_data[0], ra_mid, ra_data[-1]]
                # dec_list_temp = [dec_data[0], dec_mid, dec_data[-1]]
                # gc_phases = []

                # for ra, dec in zip(ra_list_temp, dec_list_temp):
                #     x, y, z = raDec2Vector(ra, dec)
                #     theta, phi = cartesianToPolar(x, y, z)
                #     gc_phase = (greatCirclePhase(theta, phi, theta0, phi0)[0])%(2*np.pi)

                #     gc_phases.append(gc_phase)

                # gc_phase_first, gc_phase_mid, gc_phase_last = gc_phases

                # # Get the correct angle order (in the clockwise order: first, mid, last)
                # if isAngleBetween(gc_phase_first, gc_phase_last, gc_phase_mid):
                #     gc_phase_first, gc_phase_last = gc_phase_last, gc_phase_first

                # # Generate a list of phase angles which are +/- 45 degrees from the middle phase and at least
                # # 15 deg from the start and end phases
                # gc_phase_min = gc_phase_mid - np.radians(45)
                # gc_phase_max = gc_phase_mid + np.radians(45)
                # if isAngleBetween(gc_phase_first, gc_phase_min, gc_phase_mid):
                #     gc_phase_min = gc_phase_first - np.radians(15)
                # if isAngleBetween(gc_phase_mid, gc_phase_max, gc_phase_last):
                #     gc_phase_max = gc_phase_last + np.radians(15)

                # # Generate a list of phase angles
                # phase_angles = np.linspace(gc_phase_min, gc_phase_max, 1000)

                # Generate a list of phase angles (full circle)
                phase_angles = np.linspace(0, 2*np.pi, 1000)

                
                # Sample the great circle
                x_array, y_array, z_array = greatCircle(phase_angles, theta0, phi0)

                if isinstance(x_array, float):
                    x_array = [x_array]
                    y_array = [y_array]
                    z_array = [z_array]

                # Compute RA/Dec of every points
                ra_array = []
                dec_array = []
                for x, y, z in zip(x_array, y_array, z_array):
                    ra, dec = vector2RaDec(np.array([x, y, z]))

                    ra_array.append(ra)
                    dec_array.append(dec)


                ra_array, dec_array = np.array(ra_array), np.array(dec_array)

                # Compute image coordinates
                x_array, y_array = raDecToXYPP(ra_array, dec_array, \
                    datetime2JD(self.img_handle.currentFrameTime(dt_obj=True)), self.platepar)

                # Remove points outside the image
                filter_arr = (x_array >= 0) & (x_array <= self.platepar.X_res) & (y_array >= 0) \
                    & (y_array <= self.platepar.Y_res)
                x_array = x_array[filter_arr]
                y_array = y_array[filter_arr]

                connect = np.ones_like(x_array)
                if np.any(~filter_arr):

                    # Find the break in pixel coordinates and create breaks there
                    x_diff = np.abs(np.diff(x_array))
                    y_diff = np.abs(np.diff(y_array))
                    if np.max(x_diff) > np.max(y_diff):
                        break_indx = np.argmax(x_diff)
                    else:
                        break_indx = np.argmax(y_diff)

                    # Find the index where the array breaks
                    connect[break_indx] = 0
                    connect[break_indx-1] = 0

                
                self.great_circle_line.setData(x=x_array + 0.5, y=y_array + 0.5, connect=connect)


                ### ###



        return None



    def findClosestCatalogStarIndex(self, pos_x, pos_y):
        """ Finds the index of the closest catalog star, geo point, or planet on the image. """

        min_index = 0
        min_dist = np.inf
        min_type = 'catalog'

        # Find the index of the closest catalog star to the given image coordinates
        for i, (x, y) in enumerate(zip(self.catalog_x_filtered, self.catalog_y_filtered)):

            dist = (pos_x - x)**2 + (pos_y - y)**2

            if dist < min_dist:
                min_dist = dist
                min_index = i


        # If geo points are given, choose from them
        if self.geo_points_obj is not None:
            for i, (x, y) in enumerate(zip(self.geo_x, self.geo_y)):

                # Only take the star if it's visible in the FOV
                if not self.geo_filtered_indices[i]:
                    continue

                dist = (pos_x - x)**2 + (pos_y - y)**2

                if dist < min_dist:
                    min_dist = dist
                    min_index = i
                    min_type = 'geo'


        # If planets are visible, check them too
        if hasattr(self, 'planet_data') and self.planet_data:
            for i, (name, x, y, ra, dec, mag) in enumerate(self.planet_data):

                dist = (pos_x - x)**2 + (pos_y - y)**2

                if dist < min_dist:
                    min_dist = dist
                    min_index = i
                    min_type = 'planet'


        return min_type, min_index

    def getMinFitStars(self):
        """ Returns the minimum number of stars needed for the fit. """

        #   - if fitting only the pointing and no scale and no distortion, then require 2 stars
        #   - if the scale is also to be fitted but no distortion, then require 3 stars
        #   - if the distortion is also to be fitted, then require 5 stars
        if self.fit_only_pointing and self.fixed_scale:
            min_stars = 2
        elif self.fit_only_pointing and not self.fixed_scale:
            min_stars = 3
        else:
            min_stars = 5

        return min_stars


    def crossValidatedRMSD(self, n_folds=5, min_stars=50):
        """ K-fold cross-validated, per-star image RMSD (px).

        Splits the matched pairs into n_folds groups; for each group, fits the platepar on the
        other folds and measures the per-star RMSD on the held-out group, then averages. This
        is an honest "how well does the fit generalise to stars it was not fit on" number -- the
        gap between it and the in-sample RMSD is a direct overfitting check (a flexible model
        that fits centroid noise will show a large gap).

        The live platepar is NOT modified. Interactive-tool feature only; the batch RMS pipeline
        does not pay this cost. Returns (held_out_rmsd_px, n_folds_used) or None if there are too
        few stars to split meaningfully.
        """

        import io as _io
        import contextlib as _ctx

        img_stars = np.array(self.paired_stars.imageCoords())
        catalog_stars = np.array(self.paired_stars.skyCoords())
        n = len(img_stars)

        # Need enough stars that a fold still has plenty to fit and the held-out RMSD is stable
        min_fit = self.getMinFitStars()
        if (n < min_stars) or (n < (min_fit + 1)*2):
            return None

        n_folds = int(min(n_folds, n // max(min_fit + 1, 1)))
        if n_folds < 2:
            return None

        jd = date2JD(*self.img_handle.currentTime())

        rng = np.random.RandomState(0)  # deterministic across calls
        folds = np.array_split(rng.permutation(n), n_folds)

        held_sq = []
        for k in range(n_folds):
            test = folds[k]
            train = np.concatenate([folds[j] for j in range(n_folds) if j != k])
            if len(train) < min_fit:
                return None

            pp = copy.deepcopy(self.platepar)
            try:
                # Suppress the per-fit console spam from the fold fits
                with _ctx.redirect_stdout(_io.StringIO()):
                    pp.fitAstrometry(jd, img_stars[train], catalog_stars[train],
                                     first_platepar_fit=False,
                                     fit_only_pointing=self.fit_only_pointing,
                                     fixed_scale=self.fixed_scale)
            except Exception:
                return None

            cat_x, cat_y, _ = getCatalogStarsImagePositions(catalog_stars[test], jd, pp)
            dx = cat_x - img_stars[test][:, 0]
            dy = cat_y - img_stars[test][:, 1]
            held_sq.extend((dx**2 + dy**2).tolist())

        if not held_sq:
            return None

        return float(np.sqrt(np.mean(held_sq))), n_folds


    def reportOverfit(self, in_sample_rmsd):
        """ Run the held-out (cross-validated) RMSD overfitting check and print the breakdown to
            the console. Runs automatically as part of every fit (see fitPickedStars).

        Arguments:
            in_sample_rmsd: [float] The in-sample reverse-mapping RMSD (px) of the current fit, used
                as the reference the held-out RMSD is compared against.

        Returns:
            bool: True if the fit looks like it is overfitting (held-out RMSD much worse than
                in-sample), False otherwise -- including when there are too few stars to evaluate,
                in which case nothing is flagged.
        """

        result = self.crossValidatedRMSD()
        if result is None:
            print("  Overfitting check: not enough matched pairs for a stable held-out RMSD "
                  "(have {}).".format(len(self.paired_stars)))
            return False

        cv_rmsd, n_folds = result
        gap = cv_rmsd - in_sample_rmsd
        overfit = gap > 0.5*in_sample_rmsd + 0.05

        print("  Held-out RMSD ({:d}-fold CV): {:.3f} px   in-sample: {:.3f} px   gap: {:+.3f} px"
              .format(n_folds, cv_rmsd, in_sample_rmsd, gap))
        if overfit:
            print("  -> large gap: the fit may be OVERFITTING (model too flexible for this many stars).")
        else:
            print("  -> gap is small: the fit generalises well (not overfitting).")

        return overfit


    def findMatchingPairs(self):
        """ Match detected stars to catalog stars using the current platepar and replace the
            current paired stars with the matches. Does not fit or modify the platepar - run the
            fit as a separate step.
        """

        # Pair finding requires a usable platepar to project the catalog
        if (self.platepar is None) or (getattr(self.platepar, 'JD', None) is None):
            qmessagebox(title='Find pairs',
                        message="A platepar is needed to project catalog stars for matching!",
                        message_type="warning")
            return

        # If there are existing matched star pairs, warn the user they will be replaced
        if len(self.paired_stars) > 0:
            reply = QtWidgets.QMessageBox.question(
                self,
                "Replace Matched Stars?",
                "You have {} matched star pair(s) that will be replaced.\n\n"
                "Do you want to continue?".format(len(self.paired_stars)),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No
            )
            if reply != QtWidgets.QMessageBox.Yes:
                return

        # Get the detected stars on the current image (override detections take precedence)
        ff_name_c = convertFRNameToFF(self.img_handle.name())
        if self.star_detection_override_enabled and ff_name_c in self.star_detection_override_data:
            detected_stars = np.array(self.star_detection_override_data[ff_name_c])
        elif ff_name_c in self.calstars:
            detected_stars = np.array(self.calstars[ff_name_c])
        else:
            qmessagebox(title='Find pairs',
                        message="No detected stars are available on this image!",
                        message_type="warning")
            return

        if len(detected_stars) < 1:
            qmessagebox(title='Find pairs',
                        message="No detected stars are available on this image!",
                        message_type="warning")
            return

        # CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
        det_y = detected_stars[:, 0]
        det_x = detected_stars[:, 1]
        det_intens = detected_stars[:, 2] if detected_stars.shape[1] > 2 else np.ones(len(det_x))
        det_fwhm = detected_stars[:, 4] if detected_stars.shape[1] > 4 else np.zeros(len(det_x))
        det_snr = detected_stars[:, 6] if detected_stars.shape[1] > 6 else np.ones(len(det_x))
        det_saturated = detected_stars[:, 7] if detected_stars.shape[1] > 7 else np.zeros(len(det_x))

        jd = date2JD(*self.img_handle.currentTime())

        # Project the loaded catalog to image coordinates (iterative inversion of the forward
        # mapping, exact regardless of the reverse polynomial state)
        cat_x, cat_y, _ = getCatalogStarsImagePositions(self.catalog_stars, jd, self.platepar,
                                                        use_iterative=True)

        # Keep only catalog stars inside the image and outside the mask
        in_image = (cat_x >= 0) & (cat_x < self.platepar.X_res) \
            & (cat_y >= 0) & (cat_y < self.platepar.Y_res)
        catalog_stars_fov = self.catalog_stars[in_image]
        cat_x, cat_y = cat_x[in_image], cat_y[in_image]

        catalog_stars_fov, not_masked = self.filterCatalogStarsByMask(cat_x, cat_y,
                                                                      catalog_stars_fov)
        cat_x, cat_y = cat_x[not_masked], cat_y[not_masked]

        if len(cat_x) == 0:
            qmessagebox(title='Find pairs',
                        message="No catalog stars project inside the image - check the platepar "
                                "pointing and the catalog limiting magnitude!",
                        message_type="warning")
            return

        # Match radius scaled to the star size on this image (multiplier rescaled 2.0 -> 2.8
        # to preserve the pixel radius after the sqrt(2) FWHM convention fix in ExtractStars;
        # the fallback and the clamp below are absolute pixels)
        good_fwhm = det_fwhm[det_fwhm > 0]
        match_radius = 2.8*float(np.median(good_fwhm)) if len(good_fwhm) else 6.0
        match_radius = min(15.0, max(4.0, match_radius))

        print()
        print("Finding matching pairs (match radius: {:.1f} px)...".format(match_radius))

        # One-to-one nearest-neighbour matching within the radius
        self.paired_stars = PairedStars()
        matched_cat = set()
        for i in range(len(det_x)):
            distances = np.sqrt((cat_x - det_x[i])**2 + (cat_y - det_y[i])**2)
            closest_idx = int(np.argmin(distances))
            if (distances[closest_idx] < match_radius) and (closest_idx not in matched_cat):
                matched_cat.add(closest_idx)
                cat_star = catalog_stars_fov[closest_idx]
                sky_obj = CatalogStar(cat_star[0], cat_star[1], cat_star[2])
                self.paired_stars.addPair(
                    det_x[i], det_y[i], det_fwhm[i], det_intens[i], sky_obj,
                    snr=det_snr[i], saturated=det_saturated[i] > 0, auto=True
                )

        print("  Matched {} of {} detected stars to {} catalog stars in FOV".format(
            len(self.paired_stars), len(det_x), len(cat_x)))

        # Pair hygiene for the FIT, calibrated empirically (threshold sweep scored by
        # whole-night validation): the fit is best with maximum coverage - zero-mean
        # centroid noise averages out, and corner pairs matter more than per-pair purity -
        # so only genuinely biasing pairs are removed. Wrong pairings (photometric clip)
        # and gross photocentre corruption (pull > 2 px) hurt; everything else stays.
        # The reported RMSD is computed over the astrometry-grade subset separately.
        if len(self.paired_stars) >= 15:
            removed = self.filterPhotometricOutliers(sigma_threshold=2.5)
            if removed > 0:
                print("  Pairs after photometric filtering: {}".format(len(self.paired_stars)))

        if len(self.paired_stars) >= 15:
            removed = self.filterBlendedStars(fwhm_mult=2.0, mag_margin=0.3, pull_px=2.0)
            if removed > 0:
                print("  Pairs after gross-blend filtering: {}".format(len(self.paired_stars)))

        # Old residuals and photometry no longer correspond to the new pairs
        self.residuals = None
        self.photom_fit_resids = None

        # Refresh the display and button gating
        self.updateStars()
        self.updatePairedStars()
        self.updateFitResiduals()
        self.tab.param_manager.updatePairedStars(min_fit_stars=self.getMinFitStars())

        self.status_bar.showMessage("Matched {} star pairs".format(len(self.paired_stars)))


    def computeResiduals(self):
        """ Compute and display the astrometric residuals of the current paired stars against the
            current platepar. Does not fit or modify anything - can be run standalone after manual
            platepar changes or after finding pairs.
        """

        # Residuals require a platepar and at least one paired star
        if (self.platepar is None) or (len(self.paired_stars) == 0):
            qmessagebox(title='Compute residuals',
                        message="A platepar and at least one paired star are needed to compute residuals!",
                        message_type="warning")
            return

        # Extract paired catalog stars and image coordinates separately
        img_stars = np.array(self.paired_stars.imageCoords())
        catalog_stars = np.array(self.paired_stars.skyCoords())

        # Get the Julian date of the image that's being fit
        jd = date2JD(*self.img_handle.currentTime())

        ### Calculate the fit residuals for every fitted star ###

        # Get image coordinates of catalog stars. Use the same projection as Find Pairs and
        # the on-screen catalog overlay (iterative inversion of the forward mapping): with a
        # platepar whose forward and reverse mappings disagree (large round-trip error, e.g.
        # a freshly loaded platepar fitted elsewhere), projecting here through the reverse
        # polynomial instead would offset every residual by the round-trip error - pairs
        # matched at forward positions, residuals measured at reverse positions
        catalog_x, catalog_y, catalog_mag = getCatalogStarsImagePositions(catalog_stars, jd,
                                                                          self.platepar,
                                                                          use_iterative=True)

        # ## Compute standard coordinates ##

        # # Platepar with no distortion
        # pp_nodist = copy.deepcopy(self.platepar)
        # pp_nodist.x_poly_rev *= 0
        # pp_nodist.y_poly_rev *= 0

        # standard_x, standard_y, _ = getCatalogStarsImagePositions(catalog_stars, jd, pp_nodist)

        # ## ##



        # ### TEST ###

        # print("time:", self.img_handle.currentTime())
        # print("jd:", jd)
        # print("LST:", JD2LST(jd, self.platepar.lon)[0])
        # print()

        # print("RA_J2000, Dec_J2000, RA_date, Dec_date, RA_ref, Dec_ref, Azim_ref, Elev_ref")
        # for cat_coords in catalog_stars:
        #     ra, dec, _ = cat_coords

        #     # Precess to epoch of date
        #     ra_date, dec_date = equatorialCoordPrecession(2451545.0, jd, np.radians(ra), np.radians(dec))
        #     ra_date, dec_date = np.degrees(ra_date), np.degrees(dec_date)

        #     # Compute apparent RA/Dec with the applied refraction
        #     azim, elev = cyTrueRaDec2ApparentAltAz(np.radians(ra), np.radians(dec), jd, np.radians(self.platepar.lat), np.radians(self.platepar.lon), refraction=True)
        #     ra_ref, dec_ref = cyaltAz2RADec(azim, elev, jd, np.radians(self.platepar.lat), np.radians(self.platepar.lon))
        #     azim, elev = np.degrees(azim), np.degrees(elev)
        #     ra_ref, dec_ref = np.degrees(ra_ref), np.degrees(dec_ref)


        #     print("{:>12.6f}, {:>+13.6f}, {:>12.6f}, {:>+13.6f}, {:>12.6f}, {:>+13.6f}, {:>12.6f}, {:>+13.6f}".format(ra, dec, ra_date, dec_date, ra_ref, dec_ref, azim, elev))

        # ### ###



        print()
        print("Image time =", self.img_handle.currentTime(dt_obj=True), "UTC")
        print("Image JD = {:.8f}".format(jd))
        print("Image LST = {:.8f}".format(JD2LST(jd, self.platepar.lon)[0]))

        residuals = []

        print()
        print('Residuals')
        print('----------')
        print(
            ' No,       Img X,       Img Y, RA cat (deg), Dec cat (deg),    Cat X,   Cat Y, RA img (deg), Dec img (deg), Err amin,  Err px, Direction,  FWHM,    Mag, -2.5*LSP, Mag err,    SNR, Saturated')

        # Use zeros for photometry residuals if not available or has wrong length
        # (e.g., after auto-fit before photometry fit, or after RANSAC removed stars)
        if self.photom_fit_resids is not None and len(self.photom_fit_resids) == len(catalog_x):
            photom_resids = self.photom_fit_resids
        else:
            photom_resids = [0.0]*len(catalog_x)

        # Get all coordinates from paired stars
        all_coords = self.paired_stars.allCoords()

        # Calculate the distance and the angle between each pair of image positions and catalog predictions
        for star_no, (cat_x, cat_y, cat_coords, paired_stars, mag_err) in enumerate(
            zip(catalog_x, catalog_y, catalog_stars, all_coords, photom_resids)):

            img_x, img_y, fwhm, sum_intens, snr, saturated = paired_stars[0]
            ra, dec, mag = cat_coords

            # Compute magnitude error from SNR (same formula as used in lightcurve plots and FTPdetectinfo)
            if snr > 0:
                mag_err_random = 2.5*np.log10(1 + 1/snr)
                mag_lev_std = self.platepar.mag_lev_stddev
                if (mag_lev_std is None) or (not np.isfinite(mag_lev_std)):
                    mag_lev_std = 0.0
                mag_err = np.sqrt(mag_err_random**2 + mag_lev_std**2)
            else:
                mag_err = 0.0

            delta_x = cat_x - img_x
            delta_y = cat_y - img_y

            # Compute image residual and angle of the error
            angle = np.arctan2(delta_y, delta_x)
            distance = np.sqrt(delta_x**2 + delta_y**2)

            # Compute the residuals in ra/dec in angular coordinates
            img_time = self.img_handle.currentTime()
            _, ra_img, dec_img, _ = xyToRaDecPP([img_time], [img_x], [img_y], [1], self.platepar, \
                                                extinction_correction=False)

            ra_img = ra_img[0]
            dec_img = dec_img[0]

            # Compute the angular distance in degrees
            angular_distance = np.degrees(angularSeparation(np.radians(ra), np.radians(dec), \
                np.radians(ra_img), np.radians(dec_img)))

            residuals.append([img_x, img_y, angle, distance, angular_distance, fwhm, snr, sum_intens])

            lsp = -2.5*np.log10(sum_intens)

            # Print out the residuals
            print(
                '{:3d}, {:11.6f}, {:11.6f}, {:>12.6f}, {:>+13.6f}, {:8.2f}, {:7.2f}, {:>12.6f}, {:>+13.6f}, {:8.2f}, {:7.2f}, {:+9.1f}, {:5.2f}, {:+6.2f}, {:8.2f}, {:+7.2f}, {:6.1f}, {:9s}'.format(
                    star_no + 1, img_x, img_y, ra, dec, cat_x, cat_y, \
                    ra_img, dec_img, 60*angular_distance, distance, np.degrees(angle),
                    fwhm, mag, lsp, mag_err, snr, str(saturated)
                    )
                )


        # Compute RMSD errors.
        #   rmsd_img    = reverse residual (catalog sky -> image, via x_poly_rev), in px
        #   rmsd_angular= forward residual (image -> sky, via x_poly_fwd), in arcmin
        rmsd_angular = 60*RMSD([entry[4] for entry in residuals])
        rmsd_img = RMSD([entry[3] for entry in residuals])

        # Forward/reverse consistency check. The two residuals live in different spaces (reverse
        # is px, forward is angular), so to compare them we convert the forward to a px-equivalent
        # with the reference plate scale (F_scale). That conversion is approximate -- the true
        # scale varies across the FOV by the distortion amount -- but it is plenty for detecting a
        # gross mismatch (a diverged forward mapping is off by huge factors). Used only for the
        # flag below; the reported numbers stay in their natural units.
        rmsd_fwd_px_approx = RMSD([entry[4] for entry in residuals])*self.platepar.F_scale
        fwdrev_mismatch = rmsd_fwd_px_approx > 2.0*rmsd_img + 0.3

        # If the average angular error is larger than 60 arc minutes, report it in degrees
        if rmsd_angular > 60:
            rmsd_angular /= 60
            angular_error_label = 'deg'

        elif rmsd_angular > 0.5:
            angular_error_label = 'arcmin'

        else:
            rmsd_angular *= 60
            angular_error_label = 'arcsec'

        # Headline RMSD over the astrometry-grade subset (SNR >= 5; unknown SNR kept): the
        # fit deliberately uses ALL pairs - the empirical threshold sweep showed maximum
        # coverage fits best - but low-SNR pairs carry centroid noise (sigma ~
        # FWHM/(2.355*SNR)) that says nothing about the calibration, so the reported number
        # is computed on clean stars, comparable with the cross-frame validation.
        snr_arr = np.array([entry[6] for entry in residuals])
        clean = (snr_arr <= 0) | (snr_arr >= 5.0)
        clean_info = None
        rmsd_img_all = rmsd_img
        if (clean.sum() >= 10) and (clean.sum() < len(residuals)):
            res_clean = [residuals[k] for k in np.where(clean)[0]]
            rmsd_img = RMSD([entry[3] for entry in res_clean])
            rmsd_angular = 60*RMSD([entry[4] for entry in res_clean])
            if rmsd_angular > 60:
                rmsd_angular /= 60
                angular_error_label = 'deg'
            elif rmsd_angular > 0.5:
                angular_error_label = 'arcmin'
            else:
                rmsd_angular *= 60
                angular_error_label = 'arcsec'
            clean_info = "on {:d} of {:d}".format(int(clean.sum()), len(residuals))

        # The GUI shows the plain RMSD; the console carries the full breakdown and the two health
        # checks (forward/reverse consistency and held-out overfitting) that, if tripped, turn the
        # GUI label red.
        if clean_info:
            print('RMSD: {:.2f} px, {:.2f} {:s} (astrometry-grade pairs, {:s}; all-pair fit)'.format(
                rmsd_img, rmsd_angular, angular_error_label, clean_info))
        else:
            print('RMSD: {:.2f} px, {:.2f} {:s}'.format(rmsd_img, rmsd_angular, angular_error_label))

        # Forward/reverse mapping consistency (console detail)
        if fwdrev_mismatch:
            print('  WARNING: forward/reverse mapping mismatch (forward ~{:.2f} px-equivalent vs reverse '
                  '{:.2f} px) -- the distortion mapping is inconsistent; the catalog overlay will be off.'.format(
                      rmsd_fwd_px_approx, rmsd_img))
        else:
            print('  forward/reverse mapping consistent (forward ~{:.2f} px-equivalent vs reverse '
                  '{:.2f} px).'.format(rmsd_fwd_px_approx, rmsd_img))

        # Overfitting check via held-out cross-validation (console detail). Runs on every fit.
        overfit = self.reportOverfit(rmsd_img_all)

        # Update RMSD display in the Fit Parameters tab (red on either health-check failure)
        self.tab.param_manager.updateRMSD(rmsd_img, rmsd_angular, angular_error_label,
                                          fwdrev_mismatch=fwdrev_mismatch, overfit=overfit,
                                          clean_info=clean_info)

        # Update fit residuals in the station tab when geopoints are used
        if self.geo_points_obj is not None:
            self.tab.geolocation.residuals_label.setText("Residuals:\n{:.2f} px, {:.2f} {:s}".format(rmsd_img,\
                rmsd_angular, angular_error_label))

        # Print the field of view size
        #print("FOV: {:.2f} x {:.2f} deg".format(*computeFOVSize(self.platepar))) 

        ####################

        # Save the residuals
        self.residuals = residuals


        # Draw the updated residual lines
        self.updateFitResiduals()

        # Refresh the RMSD display so it reflects the current platepar - it otherwise only
        # updates on a fit and silently goes stale after e.g. a night refit or a manual
        # platepar change. The fit-specific health checks (forward/reverse mismatch,
        # held-out overfitting) only run on an actual fit, so no flags here. Like the fit,
        # the headline is computed over the astrometry-grade subset (SNR >= 5, unknown kept).
        if len(residuals):
            snr_arr = np.array([entry[6] for entry in residuals])
            clean = (snr_arr <= 0) | (snr_arr >= 5.0)
            clean_info = None
            use = residuals
            if (clean.sum() >= 10) and (clean.sum() < len(residuals)):
                use = [residuals[k] for k in np.where(clean)[0]]
                clean_info = "on {:d} of {:d}".format(int(clean.sum()), len(residuals))

            rmsd_img = RMSD([entry[3] for entry in use])
            rmsd_angular = RMSD([entry[4] for entry in use])*60

            if rmsd_angular > 60:
                rmsd_angular /= 60
                angular_error_label = 'deg'
            elif rmsd_angular > 0.5:
                angular_error_label = 'arcmin'
            else:
                rmsd_angular *= 60
                angular_error_label = 'arcsec'

            self.tab.param_manager.updateRMSD(rmsd_img, rmsd_angular, angular_error_label,
                                              clean_info=clean_info)


    def fitPickedStars(self):
        """ Slot-safe entry point for the picked-star fit: pressing Stop must not throw into
            Qt's slot machinery (PyQt aborts the process on an exception raised in a slot
            invoked from C++), so the cancellation is absorbed here. Pipeline code that has to
            abort a whole multi-stage operation calls _fitPickedStarsImpl directly and lets
            OperationCancelled propagate to its own entry-point guard.
        """

        try:
            return self._fitPickedStarsImpl()

        except OperationCancelled:
            self.status_bar.showMessage("Fit cancelled - platepar restored")
            return self.platepar


    def _fitAstrometryToPairs(self, jd):
        """ Run the astrometric fit on the current paired stars.

        Arguments:
            jd: [float] Julian date of the image being fit.

        Raises:
            OperationCancelled if the user presses Stop while the fit is running.
        """

        img_stars = np.array(self.paired_stars.imageCoords())
        catalog_stars = np.array(self.paired_stars.skyCoords())

        self.platepar.fitAstrometry(jd, img_stars, catalog_stars,
            first_platepar_fit=self.first_platepar_fit,
            fit_only_pointing=self.fit_only_pointing, fixed_scale=self.fixed_scale,
            progress_callback=self._checkCancelled)


    def _fitPickedStarsImpl(self):
        """ Fit stars that are manually picked. The function first only estimates the astrometry parameters
            without the distortion, then just the distortion parameters, then all together.

        Raises:
            OperationCancelled if the user presses Stop while the fit is running.
        """

        # Check if there are enough stars for the fit
        min_stars = self.getMinFitStars()
        if len(self.paired_stars) < min_stars:

            qmessagebox(title='Number of stars',
                        message="At least {:d} paired stars are needed to do the fit!".format(min_stars),
                        message_type="warning")

            return self.platepar

        # Show busy state on button
        self.tab.param_manager.setFitButtonBusy(True)
        QtWidgets.QApplication.processEvents()

        print()
        print("----------------------------------------")
        print("Fitting platepar...")

        # Get the Julian date of the image that's being fit
        jd = date2JD(*self.img_handle.currentTime())

        # Fit the platepar to paired stars. This is the longest single-threaded stage of a
        # calibration run (minutes on a wide field with hundreds of pairs), so it carries the
        # cancel hook: without it the window is frozen and the Stop button is not even shown.
        # The fit mutates the platepar in place - keep a copy to restore on cancel.
        platepar_backup = copy.deepcopy(self.platepar)
        self._beginCancellableOperation()

        try:
            self._fitAstrometryToPairs(jd)
            self.first_platepar_fit = False

            # Drop pairs whose position is a gross outlier against the freshly fitted platepar
            # - a wrong or duplicate match that the matcher could not tell apart - and fit once
            # more on the clean set. Auto Fit and Quick Align each used to do this themselves
            # around their call to this method, which left every other route to a fit (the Fit
            # button, Ctrl+Z, and Find Pairs followed by Fit) without it. The clip is floored
            # at 3 px and needs at least 15 pairs, so a tight fit or a small hand-picked set is
            # left alone.
            if self.filterPositionalOutliers(sigma_threshold=3.0, abs_floor_px=3.0) > 0:
                print("Pairs after positional filtering: {}".format(len(self.paired_stars)))
                self._fitAstrometryToPairs(jd)

        except OperationCancelled:
            self.platepar = platepar_backup
            self.tab.param_manager.setFitButtonBusy(False)
            self.updateStars()
            print("  Fit cancelled - platepar restored.")
            raise

        finally:
            self._endCancellableOperation()

        self.platepar_modified = True

        # Mark error overlay for recomputation after the platepar changed
        self.error_overlay_needs_update = True

        # Show platepar parameters
        print()
        print(self.platepar)

        # Compute and display the fit residuals
        self.computeResiduals()

        self.updateDistortion()
        self.updateLeftLabels()
        self.updateStars()
        self.updateFitResiduals()
        self.tab.param_manager.updatePlatepar()

        # Restore button state
        self.tab.param_manager.setFitButtonBusy(False)

        self.astrometry_plot_highlight_marker.hide()
        self.astrometry_plot_highlight_marker2.hide()
        self.astrometry_plot_highlight_marker_outer.hide()
        self.astrometry_plot_highlight_marker2_outer.hide()

        # Auto-update astrometry fit plots if already open
        if self.fig_astrometry is not None and plt.fignum_exists(self.fig_astrometry.number):
            self.showAstrometryFitPlots(force_update=True)


    def showAstrometryFitPlots(self, force_update=False):
        """ Show window with astrometry fit details. Toggle on/off if already open. """

        # Check if figure already exists and is open - if so, close it (toggle off)
        if self.fig_astrometry is not None:
            try:
                if plt.fignum_exists(self.fig_astrometry.number):
                    plt.close(self.fig_astrometry)
                    self.fig_astrometry = None
                    self.astrometry_plot_highlight_marker.hide()
                    self.astrometry_plot_highlight_marker2.hide()
                    self.astrometry_plot_highlight_marker_outer.hide()
                    self.astrometry_plot_highlight_marker2_outer.hide()
                    if not force_update:
                        return
            except:
                pass
            self.fig_astrometry = None
            self.astrometry_plot_highlight_marker.hide()
            self.astrometry_plot_highlight_marker2.hide()
            self.astrometry_plot_highlight_marker_outer.hide()
            self.astrometry_plot_highlight_marker2_outer.hide()

        # Extract paired catalog stars and image coordinates separately (with SNR and saturation)
        all_coords = list(self.paired_stars.allCoords())
        img_stars = np.array([img_c[:3] for img_c, _ in all_coords])  # x, y, fwhm
        catalog_stars = np.array([sky_c for _, sky_c in all_coords])
        snr_data = [img_c[4] for img_c, _ in all_coords]  # SNR is index 4
        saturated_data = [img_c[5] for img_c, _ in all_coords]  # Saturated is index 5

        # Get the Julian date of the image that's being fit
        jd = date2JD(*self.img_handle.currentTime())

        ### Calculate the fit residuals for every fitted star ###

        # Get image coordinates of catalog stars
        catalog_x, catalog_y, catalog_mag = getCatalogStarsImagePositions(catalog_stars, jd, self.platepar)

        # Azimuth and elevation residuals
        x_list = []
        y_list = []
        radius_list = []
        skyradius_list = []
        azim_list = []
        elev_list = []
        azim_residuals = []
        elev_residuals = []
        x_residuals = []
        y_residuals = []
        radius_residuals = []
        skyradius_residuals = []
        snr_list = []
        mag_list = []
        saturated_list = []
        fwhm_list = []
        total_error_px = []  # Total error in pixels for SNR/mag/FWHM plots

        # Get image time and Julian date
        img_time = self.img_handle.currentTime()
        jd = date2JD(*img_time)

        # Get RA/Dec of the FOV centre
        ra_centre, dec_centre = self.computeCentreRADec()

        # Scale of the refraction at the station height
        refr_scale = refractionScale(self.platepar.elev)

        # Calculate the distance and the angle between each pair of image positions and catalog predictions
        for star_no, (cat_x, cat_y, cat_coords, img_c, snr, saturated) in enumerate(zip(
                catalog_x, catalog_y, catalog_stars, img_stars, snr_data, saturated_data)):
            # Compute image coordinates
            img_x, img_y, img_fwhm = img_c
            img_radius = np.hypot(img_x - self.platepar.X_res/2, img_y - self.platepar.Y_res/2)

            # Compute sky coordinates
            cat_ra, cat_dec, _ = cat_coords
            cat_ang_separation = np.degrees(angularSeparation(np.radians(cat_ra), np.radians(cat_dec), \
                np.radians(ra_centre), np.radians(dec_centre)))

            # Compute RA/Dec from image
            _, img_ra, img_dec, _ = xyToRaDecPP([img_time], [img_x], [img_y], [1], self.platepar,
                                                extinction_correction=False)
            img_ra = img_ra[0]
            img_dec = img_dec[0]

            x_list.append(img_x)
            y_list.append(img_y)
            radius_list.append(img_radius)
            skyradius_list.append(cat_ang_separation)

            # Compute image residuals
            x_residuals.append(cat_x - img_x)
            y_residuals.append(cat_y - img_y)
            radius_residuals.append(np.hypot(cat_x - self.platepar.X_res/2, cat_y - self.platepar.Y_res/2) \
                                    - img_radius)

            # Compute sky residuals
            img_ang_separation = np.degrees(angularSeparation(np.radians(img_ra), np.radians(img_dec), \
                np.radians(ra_centre), np.radians(dec_centre)))
            skyradius_residuals.append(cat_ang_separation - img_ang_separation)

            # Compute azim/elev from the catalog
            azim_cat, elev_cat = trueRaDec2ApparentAltAz(cat_ra, cat_dec, jd, self.platepar.lat, \
                self.platepar.lon, refraction=self.platepar.refraction, refraction_scale=refr_scale)

            azim_list.append(azim_cat)
            elev_list.append(elev_cat)

            # Compute azim/elev from image coordinates
            azim_img, elev_img = trueRaDec2ApparentAltAz(img_ra, img_dec, jd, self.platepar.lat, \
                self.platepar.lon, refraction=self.platepar.refraction, refraction_scale=refr_scale)

            # Compute azim/elev residuals
            azim_residuals.append(((azim_cat - azim_img + 180)%360 - 180)*np.cos(np.radians(elev_cat)))
            elev_residuals.append(elev_cat - elev_img)

            # Collect SNR, magnitude, saturation, FWHM data
            snr_list.append(snr)
            mag_list.append(cat_coords[2])  # Catalog magnitude
            saturated_list.append(saturated)
            fwhm_list.append(img_fwhm)

            # Compute total error in pixels (distance between catalog and image positions)
            total_error_px.append(np.hypot(cat_x - img_x, cat_y - img_y))

        # Init astrometry fit window (3 rows: angular, pixel, SNR/mag/FWHM)
        self.fig_astrometry, (
            (ax_azim, ax_elev, ax_skyradius),
            (ax_x, ax_y, ax_radius),
            (ax_snr, ax_mag, ax_fwhm)
        ) = plt.subplots(ncols=3, nrows=3, facecolor=None, figsize=(12, 9), dpi=self.screenPlotDPI())
        fig_a = self.fig_astrometry

        # Set figure title
        try:
            fig_a.canvas.set_window_title("Astrometry fit")

        except AttributeError:

            fig_a.canvas.manager.window.setWindowTitle("Astrometry fit")

        except:

            # Handle FigureCanvasQTAgg error on some versions of Qt
            print("Failed to set the window title!")

        # Plot azimuth vs azimuth error
        ax_azim.scatter(azim_list, 60*np.array(azim_residuals), s=2, c='k', zorder=3, picker=5)

        ax_azim.grid()
        ax_azim.set_xlabel("Azimuth (deg, +E of due N)")
        ax_azim.set_ylabel("Azimuth error (arcmin)")

        # Plot elevation vs elevation error
        ax_elev.scatter(elev_list, 60*np.array(elev_residuals), s=2, c='k', zorder=3, picker=5)

        ax_elev.grid()
        ax_elev.set_xlabel("Elevation (deg)")
        ax_elev.set_ylabel("Elevation error (arcmin)")

        # If the FOV is larger than 45 deg, set maximum limits on azimuth and elevation
        if np.hypot(*computeFOVSize(self.platepar)) > 45:
            ax_azim.set_xlim([0, 360])
            ax_elev.set_xlim([0, 90])

        # Plot sky radius vs radius error
        ax_skyradius.scatter(skyradius_list, 60*np.array(skyradius_residuals), s=2, c='k', zorder=3, picker=5)

        ax_skyradius.grid()
        ax_skyradius.set_xlabel("Radius from centre (deg)")
        ax_skyradius.set_ylabel("Radius error (arcmin)")
        ax_skyradius.set_xlim([0, np.hypot(*computeFOVSize(self.platepar))/2])

        # Equalize Y limits, make them multiples of 5 arcmin, and set a minimum range of 5, 2, or 1 arcmin
        azim_max_ylim = np.max(np.abs(ax_azim.get_ylim()))
        elev_max_ylim = np.max(np.abs(ax_elev.get_ylim()))
        skyradius_max_ylim = np.max(np.abs(ax_skyradius.get_ylim()))
        max_ylim = np.max([azim_max_ylim, elev_max_ylim, skyradius_max_ylim])

        if max_ylim < 0.5:
            max_ylim = 0.5

        elif max_ylim < 2.0:
            max_ylim = 2.0

        elif max_ylim < 5.0:
            max_ylim = 5.0

        else:

            # Make it a multiple of 5 arcmin if errors are large
            max_ylim = np.ceil(max_ylim/5)*5

        
        ax_azim.set_ylim([-max_ylim, max_ylim])
        ax_elev.set_ylim([-max_ylim, max_ylim])
        ax_skyradius.set_ylim([-max_ylim, max_ylim])

        # Plot X vs X error
        ax_x.scatter(x_list, x_residuals, s=2, c='k', zorder=3, picker=5)

        ax_x.grid()
        ax_x.set_xlabel("X (px)")
        ax_x.set_ylabel("X error (px)")
        ax_x.set_xlim([0, self.platepar.X_res])

        # Plot Y vs Y error
        ax_y.scatter(y_list, y_residuals, s=2, c='k', zorder=3, picker=5)

        ax_y.grid()
        ax_y.set_xlabel("Y (px)")
        ax_y.set_ylabel("Y error (px)")
        ax_y.set_xlim([0, self.platepar.Y_res])

        # Plot radius vs radius error
        ax_radius.scatter(radius_list, radius_residuals, s=2, c='k', zorder=3, picker=5)

        ax_radius.grid()
        ax_radius.set_xlabel("Radius (px)")
        ax_radius.set_ylabel("Radius error (px)")
        ax_radius.set_xlim([0, np.hypot(self.platepar.X_res/2, self.platepar.Y_res/2)])

        # Plot error vs SNR
        ax_snr.scatter(snr_list, total_error_px, s=2, c='k', zorder=3, picker=5)

        ax_snr.grid(alpha=0.3)
        ax_snr.set_xlabel("S/N")
        ax_snr.set_ylabel("Error (px)")
        ax_snr.set_xscale('log')
        if len(snr_list) > 0 and min(snr_list) > 0:
            snr_min, snr_max = min(snr_list), max(snr_list)
            snr_range = snr_max - snr_min
            # Find nice tick spacing closest to 6 ticks using 1-2-5 sequence
            nice_spacings = [0.1 * (10 ** p) * m for p in range(-1, 5) for m in [1, 2, 5]]
            target_ticks = 6
            best_spacing = nice_spacings[0]
            best_diff = float('inf')
            for spacing in nice_spacings:
                num_ticks = snr_range / spacing
                if abs(num_ticks - target_ticks) < best_diff:
                    best_diff = abs(num_ticks - target_ticks)
                    best_spacing = spacing
            # Generate tick positions
            tick_start = np.floor(snr_min / best_spacing) * best_spacing
            tick_end = np.ceil(snr_max / best_spacing) * best_spacing
            ticks = np.arange(tick_start, tick_end + best_spacing/2, best_spacing)
            # Filter out zero/negative ticks for log scale
            ticks = ticks[ticks > 0]
            ax_snr.set_xticks(ticks)
            ax_snr.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:g}'))
            ax_snr.xaxis.set_minor_locator(ticker.NullLocator())
            ax_snr.set_xlim([snr_min * 0.8, snr_max * 1.2])

        # Plot error vs magnitude (saturated stars in red)
        mag_arr = np.array(mag_list)
        sat_arr = np.array(saturated_list)
        err_arr = np.array(total_error_px)

        # Plot all stars for picking, using colors based on saturation
        color_arr = np.where(sat_arr, 'r', 'k')
        ax_mag.scatter(mag_arr, err_arr, s=2, c=color_arr, zorder=3, picker=5)

        # Plot proxy artists for legend
        if np.sum(~sat_arr) > 0:
            ax_mag.scatter([], [], s=2, c='k', label='Normal')
        if np.sum(sat_arr) > 0:
            ax_mag.scatter([], [], s=2, c='r', label='Saturated')
            ax_mag.legend(loc='upper right', fontsize=8, markerscale=3)

        ax_mag.grid()
        ax_mag.set_xlabel("Magnitude")
        ax_mag.set_ylabel("Error (px)")
        ax_mag.invert_xaxis()  # Bright stars (low mag) on right, faint (high mag) on left

        # Plot error vs FWHM
        fwhm_arr = np.array(fwhm_list)
        valid_fwhm = fwhm_arr > 0  # Filter out invalid FWHM values
        fwhm_arr[~valid_fwhm] = np.nan
        
        ax_fwhm.scatter(fwhm_arr, err_arr, s=2, c='k', zorder=3, picker=5)

        ax_fwhm.grid()
        ax_fwhm.set_xlabel("FWHM (px)")
        ax_fwhm.set_ylabel("Error (px)")
        if np.sum(valid_fwhm) > 0:
            ax_fwhm.set_xlim([0, np.nanmax(fwhm_arr) * 1.1])

        # Equalize Y limits, make them integers, and set a minimum range of 1 px
        x_max_ylim = np.max(np.abs(ax_x.get_ylim()))
        y_max_ylim = np.max(np.abs(ax_y.get_ylim()))
        radius_max_ylim = np.max(np.abs(ax_radius.get_ylim()))
        snr_max_ylim = np.max(total_error_px) if len(total_error_px) > 0 else 1.0
        max_ylim_px = np.ceil(np.max([x_max_ylim, y_max_ylim, radius_max_ylim, snr_max_ylim]))
        if max_ylim_px < 1:
            max_ylim_px = 1.0
        ax_x.set_ylim([-max_ylim_px, max_ylim_px])
        ax_y.set_ylim([-max_ylim_px, max_ylim_px])
        ax_radius.set_ylim([-max_ylim_px, max_ylim_px])
        ax_snr.set_ylim([0, max_ylim_px])
        ax_mag.set_ylim([0, max_ylim_px])
        ax_fwhm.set_ylim([0, max_ylim_px])

        self.astrometry_fit_x_list = x_list
        self.astrometry_fit_y_list = y_list
        
        self.plot_highlight_artists = {
            'azim': ax_azim.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'elev': ax_elev.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'skyradius': ax_skyradius.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'x': ax_x.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'y': ax_y.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'radius': ax_radius.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'snr': ax_snr.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'mag': ax_mag.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'fwhm': ax_fwhm.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0]
        }
        
        self.astrometry_fit_data = {
            'azim': (azim_list, 60*np.array(azim_residuals)),
            'elev': (elev_list, 60*np.array(elev_residuals)),
            'skyradius': (skyradius_list, 60*np.array(skyradius_residuals)),
            'x': (x_list, x_residuals),
            'y': (y_list, y_residuals),
            'radius': (radius_list, radius_residuals),
            'snr': (snr_list, total_error_px),
            'mag': (mag_arr, err_arr),
            'fwhm': (fwhm_arr, err_arr)
        }

        fig_a.canvas.mpl_connect('pick_event', self.onAstrometryPlotPick)

        fig_a.tight_layout()
        fig_a.show()

    def onAstrometryPlotPick(self, event):
        """ Highlight a star in the main window when clicked in the astrometry residuals plot. """
        if event.mouseevent.button != 1:  # Left click only
            return
            
        ind = event.ind
        if len(ind) == 0:
            return
            
        # Get the first picked index
        star_idx = ind[0]
        
        if not hasattr(self, 'astrometry_fit_x_list') or star_idx >= len(self.astrometry_fit_x_list):
            return
            
        img_x = self.astrometry_fit_x_list[star_idx]
        img_y = self.astrometry_fit_y_list[star_idx]
        
        # Update the highlight markers (coordinates in pyqtgraph are x + 0.5, y + 0.5)
        self.astrometry_plot_highlight_marker.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        self.astrometry_plot_highlight_marker2.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        self.astrometry_plot_highlight_marker_outer.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        self.astrometry_plot_highlight_marker2_outer.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        
        # Ensure the markers are visible
        self.astrometry_plot_highlight_marker.show()
        self.astrometry_plot_highlight_marker2.show()
        self.astrometry_plot_highlight_marker_outer.show()
        self.astrometry_plot_highlight_marker2_outer.show()

        # Update all matplotlib subplots to circle the star
        if hasattr(self, 'astrometry_fit_data') and hasattr(self, 'plot_highlight_artists'):
            for key, (x_arr, y_arr) in self.astrometry_fit_data.items():
                if star_idx < len(x_arr) and star_idx < len(y_arr):
                    self.plot_highlight_artists[key].set_data([x_arr[star_idx]], [y_arr[star_idx]])
            if self.fig_astrometry is not None:
                self.fig_astrometry.canvas.draw_idle()


    def computeIntensitySum(self, star_mask_coeff=3):
        """ Compute the background subtracted sum of intensity of colored pixels. The background is estimated
            as the median of near pixels that are not colored.
            args:
                star_mask_coeff (float): Mask out parts of the image with stars by masking out a region 
                    where star_mask_coeff x stddev > average.
        """

        # Find the pick done on the current frame
        pick = self.getCurrentPick()

        if pick:
            photom_pixels_raw = pick.get('photometry_pixels')

            # If there are no photometry pixels, set the intensity to 0
            if photom_pixels_raw is None:
                pick['intensity_sum'] = 1
                return None

            if isinstance(photom_pixels_raw, np.ndarray):
                has_pixels = photom_pixels_raw.size > 0
            else:
                try:
                    has_pixels = len(photom_pixels_raw) > 0
                except TypeError:
                    has_pixels = bool(photom_pixels_raw)

            if not has_pixels:
                pick['intensity_sum'] = 1
                return None

            photom_pixels = np.asarray(photom_pixels_raw, dtype=np.int64)
            if photom_pixels.size == 0:
                pick['intensity_sum'] = 1
                return None

            if photom_pixels.ndim != 2 or photom_pixels.shape[1] != 2:
                try:
                    photom_pixels = np.reshape(photom_pixels, (-1, 2))
                except ValueError:
                    pick['intensity_sum'] = 1
                    return None

            if photom_pixels.shape[0] == 0:
                pick['intensity_sum'] = 1
                return None

            x_arr_global, y_arr_global = photom_pixels.T

            # Compute the centre of the colored pixels
            x_centre = np.mean(x_arr_global)
            y_centre = np.mean(y_arr_global)

            # Take a window twice the size of the colored pixels
            x_color_size = np.max(x_arr_global) - np.min(x_arr_global)
            y_color_size = np.max(y_arr_global) - np.min(y_arr_global)

            x_min = int(np.floor(x_centre - x_color_size))
            x_max = int(np.ceil(x_centre + x_color_size)) + 1
            y_min = int(np.floor(y_centre - y_color_size))
            y_max = int(np.ceil(y_centre + y_color_size)) + 1

            # Limit the size to be within the bounds
            if x_min < 0: x_min = 0
            if x_max > self.img.data.shape[0]: x_max = self.img.data.shape[0]
            if y_min < 0: y_min = 0
            if y_max > self.img.data.shape[1]: y_max = self.img.data.shape[1]

            if x_max <= x_min:
                x_max = min(self.img.data.shape[0], x_min + 1)
            if y_max <= y_min:
                y_max = min(self.img.data.shape[1], y_min + 1)

            x_arr = (x_arr_global - x_min).astype(np.int64, copy=False)
            y_arr = (y_arr_global - y_min).astype(np.int64, copy=False)

            valid_mask = (
                (x_arr >= 0) & (x_arr < (x_max - x_min)) &
                (y_arr >= 0) & (y_arr < (y_max - y_min))
            )

            if not np.all(valid_mask):
                x_arr = x_arr[valid_mask]
                y_arr = y_arr[valid_mask]
                x_arr_global = x_arr_global[valid_mask]
                y_arr_global = y_arr_global[valid_mask]
                if x_arr.size == 0:
                    pick['intensity_sum'] = 1
                    return None

            pick['photometry_pixels'] = list(map(tuple, np.stack([x_arr_global, y_arr_global], axis=-1)))

            # Take only the colored part
            mask_img = np.ones(self.img.data.shape, dtype=bool)
            mask_img[x_arr_global, y_arr_global] = False
            masked_img = np.ma.masked_array(self.img.data, mask_img)
            crop_img = masked_img[x_min:x_max, y_min:y_max]

            # Perform gamma correction on the colored part
            crop_img = gammaCorrectionImage(
                crop_img, responseOf(self.config), 
                bp=0, wp=(2**self.config.bit_depth - 1), 
                out_type=np.float32
                )

            # Mask out the colored in pixels
            mask_img_bg = np.zeros(self.img.data.shape, dtype=bool)
            mask_img_bg[x_arr_global, y_arr_global] = True

            # Take the image where the colored part is masked out and crop the surroundings
            masked_img_bg = np.ma.masked_array(self.img.data, mask_img_bg)
            crop_bg = masked_img_bg[x_min:x_max, y_min:y_max]

            # Perform gamma correction on the background
            crop_bg = gammaCorrectionImage(
                crop_bg, responseOf(self.config), 
                bp=0, wp=(2**self.config.bit_depth - 1),
                out_type=np.float32
                )

            # Compute the median background
            background_lvl = np.ma.median(crop_bg)

            # Store the background intensity in the pick
            pick['background_intensity'] = background_lvl


            # If the DFN image is used and a dark has been applied (i.e. the previous image is subtracted),
            #   assume that the background is zero
            if (self.img_handle.input_type == "dfn") and (self.dark is not None):
                background_lvl = 0

            # If the nobg flag is set, assume that the background is zero.
            # This is useful when the background is already subtracted or saturated objects are being
            #  measured
            if self.no_background_subtraction:
                background_lvl = 0


            # If the background level is set to zero, simply sum up the intensity of the colored pixels
            if background_lvl == 0:
                intensity_sum = np.ma.sum(crop_img)

            # Use the peripheral background subtraction method if forced or on static images
            elif self.peripheral_background_subtraction \
                or (self.img_handle.input_type == "dfn") \
                or (hasattr(self.img_handle, "single_image_mode") and  self.img_handle.single_image_mode):

                # Compute the background subtracted intensity sum by using pixels peripheral to the colored 
                # pixels
                # (do as a float to avoid artificially pumping up the magnitude)
                crop_img_nobg = crop_img.astype(float) - background_lvl
                intensity_sum = np.ma.sum(crop_img_nobg)
                intensity_sum = np.abs(intensity_sum)

            # Subtract the background using the avepixel
            else:

                # Get the avepixel image and apply a dark and flat to it if needed, preferring the
                # full-precision average if the FF file carries one. The background median then
                # resolves sub-ADU levels, which the quantized 8-bit average cannot
                if getattr(self.img_handle.ff, 'avepixel16', None) is not None:
                    avepixel = self.img_handle.ff.avepixel16.T.astype(np.float32)/256.0
                else:
                    avepixel = self.img_handle.ff.avepixel.T

                if self.dark is not None:
                    avepixel = applyDark(avepixel, self.dark)
                if self.flat_struct is not None:
                    avepixel = applyFlat(avepixel, self.flat_struct)

                
                ### Create star mask to remove bright stars from affecting the centroid and photometry ###
                
                # Don't allow the star mask if the FR file is being used as the bright fireball track can
                # affect the avepixel significantly
                # Also don't allow on static images and they have the bright fireball track
                if ((self.img_handle.input_type == "ff") and self.img_handle.use_fr_files) \
                    or (self.img_handle.input_type == "dfn") or (self.img_handle.input_type == "images"):

                    star_mask = np.zeros_like(avepixel.copy(), dtype=bool)
                    crop_star_mask = np.zeros((x_max - x_min, y_max - y_min), dtype=bool)
                
                else:

                    # Create the star mask and mask out bright stars from the avepixel
                    star_mask = np.zeros_like(avepixel.copy(), dtype=int)
                    star_mask[avepixel > (np.median(avepixel) + star_mask_coeff*np.std(avepixel))] = 1
                    crop_star_mask = star_mask[x_min:x_max, y_min:y_max]

                ### ###
                
                # Add the star mask & mask_img to the avepixel mask
                avepixel_masked = np.ma.masked_array(avepixel, mask_img | star_mask)
                avepixel_crop = avepixel_masked[x_min:x_max, y_min:y_max]

                # Perform gamma correction on the avepixel crop
                avepixel_crop = gammaCorrectionImage(
                    avepixel_crop, responseOf(self.config), 
                    bp=0, wp=(2**self.config.bit_depth - 1),
                    out_type=np.float32
                    )

                background_lvl = np.ma.median(avepixel_crop)

                # Correct the crop_img with star_mask
                crop_mask_img = mask_img[x_min:x_max, y_min:y_max]
                crop_img = np.ma.masked_array(crop_img, crop_mask_img | crop_star_mask)

                # Replace photometry pixels that are masked by a star with the median value of the photom. area
                photom_star_masked_indices = np.where((crop_mask_img == 0) & (crop_star_mask == 1))

                # Apply correction only if the streak intersects a star
                if len(photom_star_masked_indices[0]) > 0:

                    # Calulate masked median
                    masked_stars_streak_median = np.ma.median(crop_img)

                    # Unmask those areas
                    crop_img.mask[photom_star_masked_indices] = False

                    # Replace with median
                    crop_img[photom_star_masked_indices] = masked_stars_streak_median

                # Correct the crop_bg with star_mask
                crop_mask_img_bg = mask_img_bg[x_min:x_max, y_min:y_max]
                crop_bg = np.ma.masked_array(crop_bg, crop_mask_img_bg | crop_star_mask)

                # Subtract the avepixel crop from the data crop
                crop_img_nobg = crop_img.astype(float) - avepixel_crop
                intensity_sum = np.ma.sum(crop_img_nobg)
                intensity_sum = np.abs(intensity_sum)

            # Check if the result is masked
            if np.ma.is_masked(intensity_sum):

                # If the result is masked (i.e. error reading pixels), set the intensity sum to 1
                intensity_sum = 1

            # If the intensity sum is a numpy object, set it to int (rounded, not truncated)
            elif isinstance(intensity_sum, np.ndarray):
                intensity_sum = np.rint(intensity_sum).astype(int)

            else:
                intensity_sum = int(round(intensity_sum))

            # Set the intensity sum to the pick
            pick['intensity_sum'] = intensity_sum

            ### Measure the SNR of the pick ###

            # Compute the standard deviation of the background
            background_stddev = np.ma.std(crop_bg)

            # Count the number of pixels in the photometric area
            source_px_count = np.ma.sum(~crop_img.mask)

            # Compute the signal to noise ratio using the CCD equation
            snr = signalToNoise(intensity_sum, source_px_count, background_lvl, background_stddev)

            # Set the SNR to the pick
            pick['snr'] = snr

            # Debug print
            print("SNR update: intensity sum = {:8d}, source px count = {:5d}, background lvl = {:8.2f}, background stddev = {:6.2f}, SNR = {:.2f}".format(
                intensity_sum, source_px_count, background_lvl, background_stddev, snr))


            # # Plot the image on which the intensity sum was computed: crop_img, avepixel_crop, and crop_img_nobg
            # plt.figure("Intensity sum computation")
            # plt.clf()
            # plt.subplot(1, 3, 1)
            # plt.imshow(crop_img, cmap='gray', origin='lower')
            # plt.colorbar()
            # plt.title("Crop used for intensity sum computation\nIntensity sum = {:d}, Background = {:.2f}, SNR = {:.2f}".format(
            #     intensity_sum, background_lvl, snr))
            # plt.subplot(1, 3, 2)
            # plt.imshow(avepixel_crop, cmap='gray', origin='lower')
            # plt.colorbar()
            # plt.title("Average pixel crop")
            # plt.subplot(1, 3, 3)
            # plt.imshow(crop_img_nobg, cmap='gray', origin='lower')
            # plt.colorbar()
            # plt.title("Background subtracted crop")
            # plt.show()

            ### Determine if there is any saturation in the measured photometric area

            # If at least 2 pixels are saturated in the photometric area, mark the pick as saturated
            if np.sum(crop_img > self.saturation_threshold) >= 2:
                pick['saturated'] = True
            else:
                pick['saturated'] = False

            ###


            # If the DFN image is used, correct intensity sum for exposure difference
            # Of the total 27 second, the stars are exposed 4.31 seconds, and every fireball dot is exposed
            #    a total of 0.01 seconds. Thus the correction factor is 431
            if (self.img_handle.input_type == "dfn"):
                pick['intensity_sum'] *= 431


            # Make sure the intensity sum is never 0
            if pick['intensity_sum'] <= 0:
                pick['intensity_sum'] = 1


    def computeExposureRatioCorrection(self):
        """ Compute the exposure ratio magnitude correction. """

        if self.exposure_ratio <= 0:
            return 0.0

        return -2.5*np.log10(self.exposure_ratio)


    def showLightcurve(self):
        """ Show the meteor lightcurve. """

        # The DFN light curve can only be computed if the background image is subtracted
        if (self.img_handle.input_type == "dfn") and (self.dark is None):
            
            qmessagebox(title='DFN light curve',
                        message='The DFN light curve can only be computed if the background is subtracted! Load the previous or next image as a dark.',
                        message_type="info")

            return None

        # Compute the intensity sum done on the previous frame
        self.computeIntensitySum()

        # Create the list of picks for saving
        centroids = []
        for frame, pick in self.pick_list.items():

            # Skip None entries
            if (pick['x_centroid'] is None) or (pick['y_centroid'] is None):
                continue

            # Only show real picks, and not gaps
            if pick['mode'] == 0:
                continue

            centroids.append([frame, pick['x_centroid'], pick['y_centroid'],
                              pick['intensity_sum'], pick['snr'], pick['saturated']])

        # If there are less than 3 points, don't show the lightcurve
        if len(centroids) < 3:
            
            qmessagebox(title='Lightcurve info',
                        message='Less than 3 centroids!',
                        message_type="info")

            return 1

        # Sort by frame number
        centroids = sorted(centroids, key=lambda x: x[0])

        # Extract frames and intensities
        fr_intens = [line for line in centroids if line[3] > 0]

        # If there are less than 3 points, don't show the lightcurve
        if len(fr_intens) < 3:

            qmessagebox(title='Lightcurve info',
                        message='Less than 3 points have intensities!',
                        message_type="info")

            return 1

        # Extract frames and intensities
        frames, x_centroids, y_centroids, intensities, snr, saturated = np.array(fr_intens).T

        # Convert the saturated array to bool where >0.5 is saturated
        saturated = saturated > 0.5

        # Init plot
        fig_p = plt.figure(facecolor=None)
        ax_p = fig_p.add_subplot(1, 1, 1)

        # If the platepar is available, compute the magnitudes, otherwise show the instrumental magnitude
        if self.platepar is not None:

            time_data = [self.img.img_handle.currentFrameTime(fr) for fr in frames]

            # Compute the magnitudes
            _, _, _, mag_data = xyToRaDecPP(time_data, x_centroids, y_centroids, intensities, self.platepar)

            # Compute the total magnitude error as the combination of the photometric fit errors and SNR
            mag_err_random = 2.5*np.log10(1 + 1/snr)
            mag_err_total = np.sqrt(mag_err_random**2 + self.platepar.mag_lev_stddev**2)

            # Apply exposure ratio correction
            mag_data += self.computeExposureRatioCorrection()

            # Plot the magnitudes
            ax_p.errorbar(frames, mag_data, yerr=mag_err_total, capsize=5, color='k')

            # Mark saturated points in red
            if np.any(saturated):
                ax_p.scatter(frames[saturated], mag_data[saturated], color='r', zorder=3, alpha=0.5)

            if 'BSC' in self.config.star_catalog_file:
                mag_str = "V"

            elif 'gaia' in self.config.star_catalog_file.lower():
                mag_str = 'GAIA G band'

            else:

                # If there are only 4 band ratios, assume BVRI
                if len(self.config.star_catalog_band_ratios) == 4:
                    mag_str = "{:.2f}B + {:.2f}V + {:.2f}R + {:.2f}I".format(*self.config.star_catalog_band_ratios)

                # If there are 7, assume BVRI + G + Bp + Rp. Only take non-zero coefficients
                elif len(self.config.star_catalog_band_ratios) == 7:
                    band_names = ['B', 'V', 'R', 'I', 'G', 'Bp', 'Rp']
                    mag_str = " + ".join(["{:.2f}{}".format(ratio, band) for ratio, band in 
                                          zip(self.config.star_catalog_band_ratios, band_names) if ratio > 0])

            ax_p.set_ylabel("Apparent magnitude ({:s})".format(mag_str))

        else:

            # Compute the instrumental magnitude
            inst_mag = -2.5*np.log10(intensities)

            # Apply exposure ratio correction
            inst_mag += self.computeExposureRatioCorrection()

            # Compute the SNR error
            mag_err_random = 2.5*np.log10(1 + 1/snr)

            # Plot the magnitudes
            ax_p.errorbar(frames, inst_mag, yerr=mag_err_random, capsize=5, color='k')

            # Mark saturated points in red
            ax_p.scatter(frames[saturated], inst_mag[saturated], color='r', zorder=3, alpha=0.5)

            ax_p.set_ylabel("Instrumental magnitude")

        ax_p.set_xlabel("Frame")

        ax_p.invert_yaxis()
        # ax_p.invert_xaxis()

        ax_p.grid()

        fig_p.show()


    def changePhotometry(self, frame, photometry_pixels, add_photometry):
        """ Add/remove photometry pixels of the pick. """
        pick = self.getCurrentPick()

        if pick:
            if pick['photometry_pixels'] is None:
                pick['photometry_pixels'] = []

            if add_photometry:
                # Add the photometry pixels to the pick
                pick['photometry_pixels'] = list(set(pick['photometry_pixels'] + photometry_pixels))

            else:
                # Remove the photometry pixels to the pick
                pick['photometry_pixels'] = [px for px in pick['photometry_pixels'] if px not in photometry_pixels]

        # Add a new pick
        elif add_photometry:
            pick = {'x_centroid': None,
                    'y_centroid': None,
                    'mode': None,
                    'intensity_sum': None,
                    'background_intensity': None,
                    'snr': 1.0,
                    'saturated': False,
                    'photometry_pixels': photometry_pixels}

            self.pick_list[frame] = pick


    def getCurrentPick(self):
        try:
            return self.pick_list[self.img.getFrame()]
        except KeyError:
            return None


    def resetPickFrames(self, new_initial_frame, reverse=False):
        """
        Updates self.pick_list so that the frames so that the first frame is new_initial_frame
        and all other frames are mapped accordingly.

        Used to map all guessed frame values to where they should be on the de bruijn sequence.
        The order may need to be reversed if the pattern was found on the reversed sequence.

        Arguments:
            new_initial_frame: [int] New frame to map the frame to
            reverse: [bool] Whether the order of the frames needs to be reversed

        Returns:
            The function used to map the frames to the current

        """
        first_frame = 1024
        for frame, pick in self.pick_list.items():
            if frame < first_frame and pick['x_centroid'] is not None:
                first_frame = frame
        temp = {}

        if reverse is False:
            f = lambda frame: frame - first_frame + new_initial_frame
        else:
            f = lambda frame: 2**(9 + 1) - (frame - first_frame + new_initial_frame)

        for frame, pick in self.pick_list.items():
            temp[f(frame)] = self.pick_list[frame]

        self.pick_list = temp
        self.updatePicks()

        return f

    def photometryColoring(self):
        """
        Color pixels for photometry.

        Returns: [list of tuples with 2 elements] List of the x and y coordinates of all
                    pixels to be coloured
        """

        pixel_list = []

        mouse_x = int(self.mouse_x)
        mouse_y = int(self.mouse_y)

        ### Add all pixels within the aperture to the list for photometry ###

        x_list = range(mouse_x - int(self.star_aperture_radius), mouse_x \
                       + int(self.star_aperture_radius) + 1)
        y_list = range(mouse_y - int(self.star_aperture_radius), mouse_y \
                       + int(self.star_aperture_radius) + 1)

        for x in x_list:
            for y in y_list:

                # Skip pixels outside the image
                if (x < 0) or (x >= self.img.data.shape[0]) or (y < 0) or (y >= self.img.data.shape[1]):
                    continue

                # Check if the given pixels are within the aperture radius
                if ((x - mouse_x)**2 + (y - mouse_y)**2) <= self.star_aperture_radius**2:
                    pixel_list.append((x, y))

        ##########
        return pixel_list

    def drawPhotometryColoring(self):
        """ Updates image to have the colouring in the current frame """

        if not self.hasData():
            return

        def set_region_image(image):
            self.region.setImage(image)
            if hasattr(self, "region_zoom"):
                self.region_zoom.setImage(image)

        blank_mask = np.array([[0]], dtype=np.uint8)
        pick = self.getCurrentPick()

        if not pick:
            set_region_image(blank_mask)
            return

        photom_pixels = pick.get('photometry_pixels')
        if photom_pixels is None:
            set_region_image(blank_mask)
            return

        photom_pixels = np.asarray(photom_pixels)
        if photom_pixels.size == 0:
            set_region_image(blank_mask)
            return

        if photom_pixels.ndim != 2 or photom_pixels.shape[1] != 2:
            try:
                photom_pixels = np.reshape(photom_pixels, (-1, 2))
            except ValueError:
                set_region_image(blank_mask)
                return

        if photom_pixels.shape[0] == 0:
            set_region_image(blank_mask)
            return

        photom_pixels = photom_pixels.astype(int, copy=False)

        # Clip any out-of-bounds pixels to the image extent to avoid indexing errors when drawing
        height, width = self.img.data.shape[:2]
        valid_mask = (
            (photom_pixels[:, 0] >= 0) & (photom_pixels[:, 0] < height) &
            (photom_pixels[:, 1] >= 0) & (photom_pixels[:, 1] < width)
        )

        if not np.any(valid_mask):
            set_region_image(blank_mask)
            return

        photom_pixels = photom_pixels[valid_mask]

        # Create a coloring mask
        mask_img = np.zeros(self.img.data.shape, dtype=np.uint8)
        x_mask, y_mask = photom_pixels.T
        mask_img[x_mask, y_mask] = 255

        set_region_image(mask_img)


    def saveFTPdetectinfo(self, ECSV_saved=True):
        """ Saves the picks to a FTPdetectinfo file in the same folder where the first given file is. """

        # Compute the intensity sum done on the previous frame
        self.computeIntensitySum()

        # Generate a name for the FF file which will be written to FTPdetectinfo
        dir_path = self.img_handle.dir_path

        # If the FF file is loaded, just copy its name
        if self.img_handle.input_type == 'ff':
            ff_name_ftp = self.img_handle.current_ff_file

        else:
            # Construct a fake FF file name
            ff_name_ftp = constructFFName(self.platepar.station_code, 
                                          self.img_handle.beginning_datetime)

        print(self.img_handle.beginning_datetime.strftime("%Y%m%d_%H%M%S_"))

        # Create the list of picks for saving
        centroids = []
        for frame, pick in sorted(self.pick_list.items(), key=lambda x: x[0]):

            # Make sure to centroid is picked and is not just the photometry
            if pick['x_centroid'] is None:
                continue

            # Only store real picks, and not gaps
            if pick['mode'] == 0:
                continue

            # Normalize the frame number to the actual time
            frame_dt = self.img_handle.currentFrameTime(frame_no=frame, dt_obj=True)
            frame_no = (frame_dt - self.img_handle.beginning_datetime).total_seconds()*self.img_handle.fps


            # Get the rolling shutter corrected frame number (an integer one for a global shutter), in
            #   the same frame rate it is converted to time with, so a row offset stays exact
            frame_no = self.getRollingShutterCorrectedFrameNo(frame_no, pick, fps=self.img_handle.fps)

            # If the intensity sum is masked, assume it's 1
            if np.ma.is_masked(pick['intensity_sum']):
                pick['intensity_sum'] = 1

            centroids.append([
                frame_no, 
                pick['x_centroid'], pick['y_centroid'], 
                pick['intensity_sum'], pick['background_intensity'], pick['snr'], pick['saturated']
                ])

        # If there are no centroids, don't save anything
        if len(centroids) == 0:
            
            # If FTP not saved, ECSV was saved
            if ECSV_saved:
                qmessagebox(title='FTPdetectinfo saving error',
                            message='No centroids to save! FTPdetectinfo saving aborted',
                            message_type="info")
                
            # Neither saved
            if not ECSV_saved:
                qmessagebox(title='FTPdetectinfo/ECSV saving error',
                            message='No centroids to save! ECSV & FTPdetectinfo saving aborted',
                            message_type="info")

            return 1
        
        # FTP saved but ECSV not saved
        elif not ECSV_saved:
            qmessagebox(title='ECSV saving error',
                        message='No centroids to save! ECSV saving aborted.',
                        message_type="info")

        # Sort by frame number
        centroids = sorted(centroids, key=lambda x: x[0])

        # Construct the meteor
        meteor_list = [[ff_name_ftp, 1, 0, 0, centroids]]

        # Remove the file extension of the image file
        ff_name_ftp = ff_name_ftp.replace('.bin', '').replace('.fits', '')

        # Create a name for the FTPdetectinfo
        ftpdetectinfo_name = "FTPdetectinfo_" + "_".join(ff_name_ftp.split('_')[1:]) + '_manual.txt'

        # Read the station code for the file name
        station_id = ff_name_ftp.split('_')[1]

        # Write the FTPdetect info
        writeFTPdetectinfo(meteor_list, dir_path, ftpdetectinfo_name, '', station_id, self.img_handle.fps)

        print('FTPdetecinfo written to:', os.path.join(dir_path, ftpdetectinfo_name))

        # If the platepar is given, apply it to the reductions
        if self.platepar is not None:

            # Use a modified platepar if ground points are being picked
            pp_tmp = copy.deepcopy(self.platepar)
            if self.meas_ground_points:
                pp_tmp.switchToGroundPicks()

            applyAstrometryFTPdetectinfo(self.dir_path, ftpdetectinfo_name, '', \
                                         UT_corr=pp_tmp.UT_corr, platepar=pp_tmp, 
                                         exp_mag_corr=self.computeExposureRatioCorrection())

            print('Platepar applied to manual picks!')


    def loadSatelliteTracks(self):
        """ Calculates satellite tracks for the current time and location. """
        
        if not self.show_sattracks or not SKYFIELD_AVAILABLE:
            return

        if self.platepar is None:
            return

        print("Loading satellite tracks...")
        
        # Get location from Platepar
        lat = self.platepar.lat
        lon = self.platepar.lon
        elev = self.platepar.elev
        
        # Determine time range
        t_start = None
        t_end = None
        
        try:
            # Use manually provided start time if available
            if hasattr(self, 'beginning_time') and self.beginning_time is not None:
                t_start = self.beginning_time
                if t_start.tzinfo is None:
                    t_start = t_start.replace(tzinfo=datetime.timezone.utc)
                  
                # Determine end time from total frames and FPS, or fallback
                if hasattr(self, 'img_handle') and hasattr(self.img_handle, 'total_frames') and hasattr(self.img_handle, 'fps') and self.img_handle.fps > 0:
                    duration = self.img_handle.total_frames/self.img_handle.fps
                    t_end = t_start + datetime.timedelta(seconds=duration)
                else:
                    t_end = t_start + datetime.timedelta(seconds=60)

            # Use current frame time as start
            elif hasattr(self, 'img_handle'):
                  
                # Get the time of the first frame
                t_start = self.img_handle.currentFrameTime(frame_no=0, dt_obj=True)
                  
                # Ensure timezone is UTC
                if t_start.tzinfo is None:
                    t_start = t_start.replace(tzinfo=datetime.timezone.utc)

                # Determine end time from total frames and FPS
                if hasattr(self.img_handle, 'total_frames') and hasattr(self.img_handle, 'fps') and self.img_handle.fps > 0:
                    duration = self.img_handle.total_frames/self.img_handle.fps
                    t_end = t_start + datetime.timedelta(seconds=duration)
                else:
                    # Fallback
                    t_end = t_start + datetime.timedelta(seconds=60)

            elif hasattr(self, 'current_time'):
                t_start = self.current_time
                if t_start.tzinfo is None:
                    t_start = t_start.replace(tzinfo=datetime.timezone.utc)
                t_end = t_start + datetime.timedelta(seconds=60)

        except Exception as e:
            print(f"Error determining time for satellites: {e}")

        if t_start is None:
            print("Could not determine start time for satellite tracks.")
            return

        if self.tle_file and os.path.exists(self.tle_file):
             
            tle_path_to_load = self.tle_file
             
            # If directory, find the best file
            if os.path.isdir(self.tle_file):
                tle_path_to_load = findClosestTLEFile(self.tle_file, t_start)
             
            if tle_path_to_load:
                print(f"Loading TLEs from file: {tle_path_to_load}")
                try:
                    sats = loadRobustTLEs(tle_path_to_load)
                except Exception as e:
                    print(f"Error loading TLE file: {e}")
                    return
            else:
                # If None returned or path was bad, fallback to standard download/cache
                cache_dir = os.path.join(getRmsRootDir(), ".skyfield_cache")
                sats = loadTLEs(cache_dir, max_age_hours=24, time_of_interest=t_start)
        else:
            cache_dir = os.path.join(getRmsRootDir(), ".skyfield_cache")
            sats = loadTLEs(cache_dir, max_age_hours=24, time_of_interest=t_start)
        
        if not sats:
            return
             
        predictor = SatellitePredictor(lat, lon, elev, t_start, t_end)
        
        jd = datetime2JD(t_start)
        
        # Generate FOV polygon by sampling edges
        w = self.platepar.X_res
        h = self.platepar.Y_res
        
        # Check if we can use cached FOV polygon
        fov_poly = []
        if self.fov_poly_cache is not None and self.fov_poly_jd == jd:
            fov_poly = self.fov_poly_cache
            # print("Using cached FOV polygon.")
        else:
            # print("Computing FOV polygon...")
            # Define edges: (x1, y1) -> (x2, y2)
            edges = [
                ((0, 0), (w, 0)),   # Top
                ((w, 0), (w, h)),   # Right
                ((w, h), (0, h)),   # Bottom
                ((0, h), (0, 0))    # Left
            ]
            
            samples_per_side = 10
            
            try:
                for (x_start, y_start), (x_end, y_end) in edges:
                    xs = np.linspace(x_start, x_end, samples_per_side, endpoint=False)
                    ys = np.linspace(y_start, y_end, samples_per_side, endpoint=False)
                    
                    # Prepare inputs
                    n = len(xs)
                    jd_arr = [jd]*n
                    level_arr = [1]*n
                    
                    _, r_arr, d_arr, _ = xyToRaDecPP(jd_arr, xs, ys, level_arr, self.platepar, jd_time=True, extinction_correction=False)
                    
                    for r, d in zip(r_arr, d_arr):
                        fov_poly.append((r, d))
                        
                # Update cache
                self.fov_poly_cache = fov_poly
                self.fov_poly_jd = jd
                
            except Exception as e:
                print(f"Error computing FOV polygon: {e}")
                return

        try:
            self.satellite_tracks = predictor.getSatelliteTracks(self.platepar, fov_poly, sats)
            print(f"Computed {len(self.satellite_tracks)} satellite tracks.")
            
            # Print details to console (matching CLI output)
            print("-"*60)
            print(f"Time Start (SkyFit2): {t_start}")
            print(f"Location: Lat={self.platepar.lat:.4f}, Lon={self.platepar.lon:.4f}, Elev={self.platepar.elev:.1f}m")
            print("-"*60)
            
            for track in self.satellite_tracks:
                name = track['name']
                x = track['x']
                y = track['y']
                ra = track['ra']
                dec = track['dec']
                
                if len(x) > 0:
                    x1, x2 = x[0], x[-1]
                    y1, y2 = y[0], y[-1]
                    r1, r2 = ra[0], ra[-1]
                    d1, d2 = dec[0], dec[-1]
                    
                    print(f"{name}")
                    print(f"      {'begin':>10}, {'end':>10}")
                    print(f"ra    = {r1:10.4f}, {r2:10.4f}")
                    print(f"dec   = {d1:10.4f}, {d2:10.4f}")
                    print(f"x     = {x1:10.2f}, {x2:10.2f}")
                    print(f"y     = {y1:10.2f}, {y2:10.2f}")
                    print("-"*60)

            self.drawSatelliteTracks()
            
        except Exception as e:
            print(f"Error computing satellite tracks: {e}")
            traceback.print_exc()

    def toggleShowSatTracks(self):
        """ Toggle whether to show satellite tracks. """

        self.show_sattracks = not self.show_sattracks
        self.tab.settings.updateShowSatTracks()
        
        if self.show_sattracks and not self.satellite_tracks:
            if SKYFIELD_AVAILABLE:
                self.loadSatelliteTracks()
            else:
                print("Cannot load satellite tracks: Skyfield not available.")
                self.show_sattracks = False
                self.tab.settings.updateShowSatTracks()
                return

        self.drawSatelliteTracks()


    def toggleAutoComputeSatTracks(self):
        """ Toggle whether to automatically recompute satellite tracks when image changes. """
        
        # Do not allow toggling if satellite tracks are not shown
        if not self.show_sattracks:
            return

        self.auto_compute_sattracks = not self.auto_compute_sattracks
        self.tab.settings.updateAutoComputeSatTracks()
        print(f"Automatically compute satellite tracks: {self.auto_compute_sattracks}")
        
        # If enabling auto-compute and tracks aren't already loaded, load them now for current frame
        if self.auto_compute_sattracks and not self.satellite_tracks and SKYFIELD_AVAILABLE:
            if self.show_sattracks:  # Only load if satellite display is enabled
                # Show computing status text (centered on image)
                self.sat_computing_text.setPos(self.platepar.X_res / 2, self.platepar.Y_res / 2)
                self.sat_computing_text.show()
                
                # Force GUI update to show the text before blocking computation
                QtWidgets.QApplication.processEvents()
                
                # Load satellite tracks (this takes time)
                self.loadSatelliteTracks()
                
                # Hide computing status text
                self.sat_computing_text.hide()


    def clearSatelliteTracks(self):
        """ Clear satellite tracks from display and memory. """
        
        self.satellite_tracks = []
        self.drawSatelliteTracks()  # Redraw (will clear since list is empty)

    def loadTLEFileDialog(self):
        """ Opens a file dialog to choose a TLE file and loads it. """
        
        # Use directory of current TLE file if available, else CWD
        init_dir = os.getcwd()
        if self.tle_file:
            init_dir = os.path.dirname(self.tle_file)

        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select TLE File",
            init_dir,
            "Text Files (*.txt);;TLE Files (*.tle);;All Files (*)"
        )

        if file_path:
            self.tle_file = file_path
            
            # Update label
            self.tab.settings.updateTLELabel(os.path.basename(self.tle_file))
            
            # Force enable tracks if they were off
            if not self.show_sattracks:
                self.show_sattracks = True
                self.tab.settings.updateShowSatTracks()
            
            # Reload tracks
            if SKYFIELD_AVAILABLE:
                self.loadSatelliteTracks()
                self.drawSatelliteTracks()
            else:
                print("Cannot load satellite tracks: Skyfield not available.")


    def clearTLESelection(self):
        """ Clears the custom TLE file and reloads from default/downloaded. """
        self.tle_file = None
        self.tab.settings.updateTLELabel("latest downloaded")
        
        # Ensure tracks are enabled
        if not self.show_sattracks:
            self.show_sattracks = True
            self.tab.settings.updateShowSatTracks()
             
        if SKYFIELD_AVAILABLE:
            self.loadSatelliteTracks()
            self.drawSatelliteTracks()
        else:
            print("Cannot load satellite tracks: Skyfield not available.")

    def redrawSatelliteTracks(self):
        """ Manually re-computes satellite tracks (prediction + projection). """
        if SKYFIELD_AVAILABLE:
            print("Redrawing satellite tracks...")
            self.loadSatelliteTracks()
            self.drawSatelliteTracks()
        else:
            print("Cannot load satellite tracks: Skyfield not available.")

    def clearSatelliteTrackItems(self):
        """ Remove all drawn satellite track items from the image. """
        for curve in getattr(self, 'sat_track_curves', []):
            self.img_frame.removeItem(curve)
        for label in getattr(self, 'sat_track_labels', []):
            self.img_frame.removeItem(label)
        for arrow in getattr(self, 'sat_track_arrows', []):
            self.img_frame.removeItem(arrow)
        for marker in getattr(self, 'sat_markers', []):
            self.img_frame.removeItem(marker)
        self.sat_track_curves = []
        self.sat_track_labels = []
        self.sat_track_arrows = []
        self.sat_markers = []

    def drawSatelliteTracks(self):
        """ Draws satellite tracks on the image. """

        # Clear existing
        self.clearSatelliteTrackItems()

        if not self.show_sattracks:
            return

        w = self.platepar.X_res
        h = self.platepar.Y_res

        # Margin to prevent label placement too close to edge
        margin = 100 # pixels

        # Define a list of high-contrast colors suitable for both dark and light backgrounds
        # (R, G, B)
        colors = [
            (255, 0, 0),      # Red
            (0, 255, 0),      # Green
            (60, 100, 255),   # Lighter Blue
            (255, 255, 0),    # Yellow
            (255, 0, 255),    # Magenta
            (0, 255, 255),    # Cyan
            (255, 128, 0),    # Orange
            (128, 0, 255),    # Purple
        ]

        for i, track in enumerate(self.satellite_tracks):
            # Cycle through colors
            color = colors[i % len(colors)]
            
            # Draw curve
            # Thicker line (width=8), alpha=0.125 (32)
            # Use color with alpha
            pen_color = color + (32,)
            pen = pg.mkPen(pen_color, width=8)
            
            curve = pg.PlotCurveItem(track['x'], track['y'], pen=pen, clickable=False)
            self.img_frame.addItem(curve)
            self.sat_track_curves.append(curve)

            # Create marker for real-time satellite position
            marker_pen = pg.mkPen(color + (90,), width=5)
            marker = pg.ScatterPlotItem(size=30, pen=marker_pen, brush=None, symbol='o')

            # Initialize with empty points to hide it
            marker.setData([], [])
            self.img_frame.addItem(marker)
            self.sat_markers.append(marker)
            
            # Draw arrows at the beginning, middle, and end
            if len(track['x']) >= 2:
                
                # Indices for arrows
                arrow_indices = [0, len(track['x'])//2, -1]
                
                # Filter indices to ensure they are distinct?
                # For very short tracks start/mid/end might overlap, but that's okay.
                for idx in arrow_indices:
                    
                    # Normalize index
                    if idx < 0:
                        idx = len(track['x']) + idx

                    # Calculate position
                    x_pos = track['x'][idx]
                    y_pos = track['y'][idx]
                    
                    # Calculate direction
                    # If at end, look back to previous point
                    if idx == len(track['x']) - 1:
                        dx = track['x'][idx] - track['x'][idx-1]
                        dy = track['y'][idx] - track['y'][idx-1]
                    else:
                        dx = track['x'][idx+1] - track['x'][idx]
                        dy = track['y'][idx+1] - track['y'][idx]
                        
                    # Calculate angle
                    angle_deg = np.degrees(np.arctan2(dy, dx)) + 180
                    
                    arrow = pg.ArrowItem(pos=(x_pos, y_pos), angle=angle_deg, headLen=40, tipAngle=40, tailLen=0, 
                                         brush=pg.mkBrush(pen_color), pen=pg.mkPen(pen_color))
                    
                    self.img_frame.addItem(arrow)
                    self.sat_track_arrows.append(arrow)

            
            # Smart label placement
            if len(track['x']) > 0:
                x = track['x']
                y = track['y']
                
                # Default to middle point if no better point found
                best_idx = len(x)//2
                
                # Try to find a point well inside the image 
                # (margin from edges)
                for test_pt in range(len(x)):
                    xi, yi = x[test_pt], y[test_pt]
                    if margin < xi < (w - margin) and margin < yi < (h - margin):
                        best_idx = test_pt
                        break
                
                label_x = x[best_idx]
                label_y = y[best_idx]
                
                # Build clickable HTML label linking to n2yo.com (same pattern as star name hyperlinks)
                norad_id = track.get('norad_id', None)
                r, g, b = color
                hex_color = f"#{r:02x}{g:02x}{b:02x}"
                if norad_id:
                    html_text = (
                        f'<a href="https://www.n2yo.com/satellite/?s={norad_id}" '
                        f'style="color: {hex_color}; text-decoration: none;">'
                        f'{track["name"]}</a>'
                    )
                else:
                    html_text = f'<span style="color: {hex_color};">{track["name"]}</span>'
                text = TextItem(html=html_text, anchor=(0, 1))
                
                # Increase text size by 50% and make it bold
                font = QFont()
                font.setBold(True)
                
                # Set the font size
                base_size = 8
                font.setPointSizeF(base_size)
                
                text.setFont(font)
                
                text.setPos(label_x, label_y)
                # Store original position for restoring later
                text.orig_pos = (label_x, label_y)
                
                self.img_frame.addItem(text)
                self.sat_track_labels.append(text)
                
        # Update marker positions if in manual reduction mode
        self.updateSatelliteMarker()


    def updateSatelliteMarker(self):
        """ Updates the satellite marker position based on the current frame time. """
        
        # Only show markers in manual reduction mode
        if self.mode != 'manualreduction':
            for marker in self.sat_markers:
                marker.setData([], [])
            return

        # Get current frame JD
        current_jd = date2JD(*self.img_handle.currentFrameTime())
        
        print("-" * 30)
        print(f"Frame = {self.img.img_handle.current_frame}")

        for i, track in enumerate(self.satellite_tracks):
            if i >= len(self.sat_markers):
                break
                
            marker = self.sat_markers[i]
            
            # Interpolate position
            
            # Try to read the time from the track
            times = track.get('time')
            if times is None or len(times) < 2:
                marker.setData([], [])
                continue
                
            # Interpolate the position of the satellite based on the time and position
            # Make sure that the satellite is visible on the track segment we calculated
            t_min = np.min(times)
            t_max = np.max(times)
            if t_min <= current_jd <= t_max:
                
                x = np.interp(current_jd, times, track['x'])
                y = np.interp(current_jd, times, track['y'])
                
                marker.setData([x], [y])
                print(f"{track['name']:<25}: X = {x:8.2f}, Y = {y:8.2f}")
            else:
                marker.setData([], [])

            # Update label position so it follows the marker
            if i < len(self.sat_track_labels):
                label = self.sat_track_labels[i]
                
                # Check if marker is visible and inside the image
                marker_visible = False
                if t_min <= current_jd <= t_max:
                    
                    # Check if inside the image (with some margin?)
                    # x, y are already computed above
                    w = self.platepar.X_res
                    h = self.platepar.Y_res
                    
                    if 0 <= x <= w and 0 <= y <= h:
                        marker_visible = True
                        
                if marker_visible:
                    # Move label to marker
                    label.setPos(x, y)
                else:
                    # Restore original position
                    if hasattr(label, 'orig_pos'):
                        label.setPos(*label.orig_pos)



    def saveECSV(self):
        """ Save the picks into the GDEF ECSV standard. """

        # If no picks, save nothing and send no-picks to FTPDetectionInfo save
        if [key for key, val in self.pick_list.items() if (val['x_centroid'] is not None)] == []:
            return False

        # Compute the intensity sum done on the current frame (it is otherwise only computed when leaving
        #   the frame, and the ECSV is saved before the FTPdetectinfo)
        self.computeIntensitySum()

        isodate_format_file = "%Y-%m-%dT%H_%M_%S"
        isodate_format_entry = "%Y-%m-%dT%H:%M:%S.%f"

        # Reference time
        dt_ref = self.img_handle.beginning_datetime

        # ESCV files name
        ecsv_file_name = dt_ref.strftime(isodate_format_file) + '_RMS_' + self.config.stationID + ".ecsv"


        # Compute alt/az pointing
        azim, elev = trueOfDateRaDec2ApparentAltAz(self.platepar.RA_d, self.platepar.dec_d, self.platepar.JD, \
            self.platepar.lat, self.platepar.lon, refraction=False)

        # Compute FOV size
        fov_horiz, fov_vert = computeFOVSize(self.platepar)

        if self.img_handle.input_type == 'ff':
            ff_name = self.img_handle.current_ff_file
        else:
            ff_name = "FF_{:s}_".format(self.platepar.station_code) \
                          + self.img_handle.beginning_datetime.strftime("%Y%m%d_%H%M%S_") \
                          + "{:03d}".format(int(self.img_handle.beginning_datetime.microsecond//1000)) \
                          + "_0000000.fits"

        # Get the number of stars in the list
        if self.platepar.star_list is not None:
            n_stars = len(self.platepar.star_list)
        else:
            n_stars = 0

        # Write the meta header
        meta_dict = {
            'obs_latitude': self.platepar.lat,                        # Decimal signed latitude (-90 S to +90 N)
            'obs_longitude': self.platepar.lon,                       # Decimal signed longitude (-180 W to +180 E)
            'obs_elevation': self.platepar.elev,                      # Altitude in metres above MSL. Note not WGS84
            'origin': 'SkyFit2',                                      # The software which produced the data file
            'camera_id': self.config.stationID,                       # The code name of the camera, likely to be network-specific
            'cx' : self.platepar.X_res,                               # Horizontal camera resolution in pixels
            'cy' : self.platepar.Y_res,                               # Vertical camera resolution in pixels
            'photometric_band' : self.mag_band_string,                # The photometric band of the star catalogue
            'image_file' : ff_name,                                   # The name of the original image or video
            'isodate_start_obs': str(dt_ref.strftime(isodate_format_entry)), # The date and time of the start of the video or exposure
            'astrometry_number_stars' : n_stars,                      # The number of stars identified and used in the astrometric calibration
            'mag_label': 'mag_data',                                  # The label of the Magnitude column in the Point Observation data
            'no_frags': 1,                                            # The number of meteoroid fragments described in this data
            'obs_az': azim,                                           # The azimuth of the centre of the field of view in decimal degrees. North = 0, increasing to the East
            'obs_ev': elev,                                           # The elevation of the centre of the field of view in decimal degrees. Horizon =0, Zenith = 90
            'obs_rot': rotationWrtHorizon(self.platepar),             # Rotation of the field of view from horizontal, decimal degrees. Clockwise is positive
            'fov_horiz': fov_horiz,                                   # Horizontal extent of the field of view, decimal degrees
            'fov_vert': fov_vert,                                     # Vertical extent of the field of view, decimal degrees
           }


        # Write the header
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
        out_str += "datetime,ra,dec,azimuth,altitude,x_image,y_image,integrated_pixel_value,background_pixel_value,saturated_pixels,mag_data,err_minus_mag,err_plus_mag,snr\n"

        # Add the data (sort by frame)
        for frame, pick in sorted(self.pick_list.items(), key=lambda x: x[0]):

            # Make sure to centroid is picked and is not just the photometry
            if pick['x_centroid'] is None:
                continue

            # Only store real picks, and not gaps
            if pick['mode'] == 0:
                continue
            
            # Read the SNR and make sure it is not None
            snr = pick['snr']
            if snr is None:

                # If SNR is None, then set it to 0
                snr = 0.0

                # If SNR is None, then set the random error to 0
                mag_err_random = 0

            else:

                # Compute the random error based on the SNR
                mag_err_random = 2.5*np.log10(1 + 1/pick['snr'])

            # Compute the magnitude errors
            mag_err_total = np.sqrt(mag_err_random**2 + self.platepar.mag_lev_stddev**2)

            # Use a modified platepar if ground points are being picked
            pp_tmp = copy.deepcopy(self.platepar)
            if self.meas_ground_points:
                pp_tmp.switchToGroundPicks()

            time_data = [self.img_handle.currentFrameTime(frame_no=frame)]

            # Compute measured RA/Dec from image coordinates
            jd_data, ra_data, dec_data, mag_data = xyToRaDecPP(time_data, [pick['x_centroid']],
                [pick['y_centroid']], [pick['intensity_sum']], pp_tmp, measurement=True)

            jd = jd_data[0]
            ra = ra_data[0]
            dec = dec_data[0]
            mag = mag_data[0]

            # Apply exposure ratio correction
            mag += self.computeExposureRatioCorrection()

            # Compute alt/az (topocentric, i.e. without refraction)
            azim, alt = trueRaDec2ApparentAltAz(ra, dec, jd, pp_tmp.lat, pp_tmp.lon, refraction=False)

            # Normalize the frame number to the actual time
            frame_dt = self.img_handle.currentFrameTime(frame_no=frame, dt_obj=True)
            frame_no = (frame_dt - dt_ref).total_seconds()*self.img_handle.fps

            # Get the rolling shutter corrected frame number (an integer one for a global shutter), in
            #   the same frame rate it is converted to time with, so a row offset stays exact
            frame_no = self.getRollingShutterCorrectedFrameNo(frame_no, pick, fps=self.img_handle.fps)

            # Compute the time relative to the reference JD
            t_rel = frame_no/self.img_handle.fps

            # Determine whether to save the raw times that came with in the data
            save_raw_times = False
            if (self.img_handle.input_type == "vid") or (self.img_handle.input_type == "dfn"):
                save_raw_times = True

            if self.img_handle.input_type == "images":
                if self.img_handle.fripon_mode or self.img_handle.uwo_png_mode:
                    save_raw_times = True

            # For UWO .vid files DFN data, don't normalize the time to the FPS, as the time is GPS-synced
            if save_raw_times:
                frame_time = frame_dt
            
            else:
                
                # Compute the datetime of the point
                frame_time = dt_ref + datetime.timedelta(seconds=t_rel)

            # Add an entry to the ECSV file
            entry = [
                frame_time.strftime(isodate_format_entry),
                "{:10.6f}".format(ra), "{:+10.6f}".format(dec),
                "{:10.6f}".format(azim), "{:+10.6f}".format(alt),
                "{:9.3f}".format(pick['x_centroid']), "{:9.3f}".format(pick['y_centroid']), 
                "{:10d}".format(int(pick['intensity_sum'])),
                "{:10d}".format(int(pick['background_intensity'])),
                "{:5s}".format(str(pick['saturated'])),
                "{:+7.2f}".format(mag), "{:+6.2f}".format(-mag_err_total), "{:+6.2f}".format(mag_err_total),
                "{:10.2f}".format(snr)
                ]

            out_str += ",".join(entry) + "\n"



        ecsv_file_path = os.path.join(self.dir_path, ecsv_file_name)

        # Write file to disk
        with open(ecsv_file_path, 'w') as f:
            f.write(out_str)


        print("ESCV file saved to:", ecsv_file_path)

        return True




    def getRollingShutterCorrectedFrameNo(self, frame, pick, fps=25.0):
        """ Given a pick object, return the rolling shutter corrected frame number: exactly row x line
            period on cameras that report their line period (FF TROWNS card or video SEI), otherwise as
            the config says (deinterlace_order -1: scan_rate; -2: global shutter, integer frame number).
        """

        # Get image height
        if self.img_handle is None:
            img_h = self.config.height

        else:
            img_h = self.img.data.shape[1]

        scan_time = RollingShutterCorrection.scanTime(self.config, img_h,
            RollingShutterCorrection.lineTime(self.img_handle))

        # Correct the rolling shutter effect
        if scan_time is not None:

            # Compute the corrected frame time. The centroid is float32, which NumPy 2 keeps through the
            #   sum: cast it so the frame time stays a float64 that timedelta accepts
            frame_no = RollingShutterCorrection.correctRollingShutterTemporal(frame, float(pick['y_centroid']), img_h, fps=fps, scan_rate=scan_time)

        # If the global shutter is used, the frame number can only be an integer
        elif self.config.deinterlace_order == -2:
            frame_no = round(frame, 0)

        # Interlaced: no correction
        else:
            frame_no = frame

        return frame_no

    def printFrameRate(self):
        try:
            print('FPS: {}'.format(np.average(self.frames)))
            self.frames[self.i] = 1/(time.time() - self.time)
            self.i = (self.i + 1)%self.n
        except ZeroDivisionError:
            pass
        self.time = time.time()

if __name__ == '__main__':
    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Tool for fitting astrometry plates and photometric calibration.")

    arg_parser.add_argument('input_path', metavar='INPUT_PATH', type=str, nargs='?', default=None,
                            help='Path to the folder with FF or image files, path to a video file, or to a state file.'
                                 ' If images or videos are given, their names must be in the format: YYYYMMDD_hhmmss.uuuuuu'
                                 ' If not provided, a dialog will prompt for selection.')

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str,
                            help="Path to a config file which will be used instead of the default one."
                                 " To load the .config file in the given data directory, write '.' (dot).")

    arg_parser.add_argument('-r', '--fr', action="store_true", \
        help="""Use FR files. """)

    arg_parser.add_argument('-t', '--timebeg', nargs=1, metavar='TIME', type=str,
                            help="The beginning time of the video file in the YYYYMMDD_hhmmss.uuuuuu format.")

    arg_parser.add_argument('-f', '--fps', metavar='FPS', type=float,
                            help="Frames per second when images are used. If not given, it will be read from the config file.")

    arg_parser.add_argument('-g', '--gamma', metavar='CAMERA_GAMMA', type=float,
                            help="Camera gamma value. Science grade cameras have 1.0, consumer grade cameras have 0.45. "
                                 "Adjusting this is essential for good photometry, and doing star photometry through SkyFit"
                                 " can reveal the real camera gamma.")

    arg_parser.add_argument('-p', '--geopoints', metavar='GEO_POINTS_PATH', type=str,
                            help="Path to a file with a list of geo coordinates which will be projected on "
                                 "the image as seen from the perspective of the observer.")
    
    arg_parser.add_argument('-n', '--nobg', action="store_true", \
                            help="Do not subtract the background when doing photometry. This is useful when "
                            "calibrating saturated objects, as the background can vary between images and the " 
                            "idea is that the intensity is used as a measure of the radius of the saturated "
                            "object.")
    
    arg_parser.add_argument('--peribg', action="store_true", \
                            help="Compute the background using the periphery around coloured pixels instead "
                            "of the avepixel image. This is useful when the avepixel is contaminated by the "
                            "measured object.")
    
    arg_parser.add_argument('--flipud', action="store_true", \
                            help="Flip the image upside down. Only applied to images and videos.")

    arg_parser.add_argument('--sattracks', action="store_true", \
                            help="Show satellite tracks overlaid on the image and automatically compute tracks when advancing frames (requires internet to download TLEs).")

    arg_parser.add_argument('--tle_file', type=str, default=None,
                            help="Path to a specific TLE file to use for satellite tracks (skips download). "
                            "Alternatively, a directory containing TLE files can be specified. The code will"
                            " automatically select the TLE file closest to the beginning time of the video.")




    arg_parser.add_argument('-m', '--mask', metavar='MASK_PATH', type=str,
                            help="Path to a mask file which will be applied to the star catalog")
    
    arg_parser.add_argument('--flatbiassub', action="store_true", \
        help="Subtract the bias from the flat. False by default.")

    arg_parser.add_argument('--expratio', metavar='EXPOSURE_RATIO', type=float, default=1.0,
                            help="Exposure ratio between stars and meteor segments. Used for static images " 
                            "where the stars are continuously exposed but the meteors/fireballs are chopped "
                            "up by a shutter. For example, a 30 s exposure with meteor segments at 20 FPS "
                            "results in a exposure ratio of 600.")



    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################


    # Parse the beginning time into a datetime object
    if cml_args.timebeg is not None:

        time_formats_to_try = ["%Y%m%d_%H%M%S.%f", "%Y%m%d_%H%M%S", "%Y%m%d-%H%M%S.%f", "%Y%m%d-%H%M%S"]

        beginning_time = None
        for time_format in time_formats_to_try:
            try:
                beginning_time = datetime.datetime.strptime(cml_args.timebeg[0], time_format)
                break
            except ValueError:
                pass

        if beginning_time is None:
            raise ValueError("The beginning time format is not recognized! Please use one of the following formats: "
                                + ", ".join(time_formats_to_try))

    else:
        beginning_time = None

    app = QtWidgets.QApplication(sys.argv)

    # If the state file was given, load the state
    if cml_args.input_path is not None and cml_args.input_path.endswith('.state'):

        dir_path, state_name = os.path.split(cml_args.input_path)
        config = cr.loadConfigFromDirectory(cml_args.config if cml_args.config is not None else '.', cml_args.input_path)

        # Create plate_tool without calling its constructor then calling loadstate
        plate_tool = PlateTool.__new__(PlateTool)
        super(PlateTool, plate_tool).__init__()

        if cml_args.mask is not None:
            print("Given a path to a mask at {}".format(cml_args.mask))
            mask = getMaskFile(os.path.expanduser(cml_args.mask), config)

        elif os.path.exists(os.path.join(config.rms_root_dir, config.mask_file)):
            print("No mask specified loading mask from {}".format(os.path.join(config.rms_root_dir, config.mask_file)))
            mask = getMaskFile(config.rms_root_dir, config)

        elif os.path.exists("mask.bmp"):
            mask = getMaskFile(".", config)

        elif True:
            mask = None

        # If the dimensions of the mask do not match the config file, ignore the mask
        if (mask is not None) and (not mask.checkResolution(config.width, config.height)):
            print("Mask resolution ({:d}, {:d}) does not match the image resolution ({:d}, {:d}). Ignoring the mask.".format(
                mask.width, mask.height, config.width, config.height))
            mask = None

        plate_tool.loadState(dir_path, state_name, beginning_time=beginning_time, mask=mask)

        # Initialize satellite track related attributes for loaded state
        plate_tool.show_sattracks = cml_args.sattracks
        plate_tool.auto_compute_sattracks = cml_args.sattracks  # Auto-compute if --sattracks flag used
        plate_tool.tle_file = cml_args.tle_file
        plate_tool.satellite_tracks = []
        plate_tool.sat_track_curves = []
        plate_tool.sat_track_labels = []
        if plate_tool.show_sattracks:
            plate_tool.loadSatelliteTracks()

    elif cml_args.input_path is not None:

        # CLI provided an input path — load directly
        input_path = cml_args.input_path.replace('"', '')
        if os.path.isfile(input_path):
            dir_path = os.path.dirname(input_path)
        else:
            dir_path = input_path

        # Load the config file
        # If no -c flag given, use '.' to auto-detect the .config in the data directory
        # (same as changeStation does via the File Manager)
        # Frames saved by RMS come without a config file: that of their station is used
        config_arg = cml_args.config
        if config_arg is None:
            frames_config = savedFramesStationConfig(dir_path)
            config_arg = [frames_config] if frames_config is not None else '.'

        config = cr.loadConfigFromDirectory(config_arg, dir_path)

        if cml_args.mask is not None:
            print("Given a path to a mask at {}".format(cml_args.mask))
            mask = getMaskFile(os.path.expanduser(cml_args.mask), config)

        elif os.path.exists(os.path.join(config.rms_root_dir, config.mask_file)):

            print("No mask specified loading mask from {}".format(os.path.join(config.rms_root_dir, config.mask_file)))
            mask = getMaskFile(config.rms_root_dir, config)

        elif os.path.exists("mask.bmp"):
            mask = getMaskFile(".", config)

        else:
            mask = None

        # If the dimensions of the mask do not match the config file, ignore the mask
        if (mask is not None) and (not mask.checkResolution(config.width, config.height)):
            print("Mask resolution ({:d}, {:d}) does not match the image resolution ({:d}, {:d}). Ignoring the mask.".format(
                mask.width, mask.height, config.width, config.height))
            mask = None

        # Init SkyFit with data
        plate_tool = PlateTool(input_path, config, beginning_time=beginning_time, fps=cml_args.fps, \
            gamma=cml_args.gamma, use_fr_files=cml_args.fr, geo_points_input=cml_args.geopoints, \
            mask=mask, nobg=cml_args.nobg, peribg=cml_args.peribg, flipud=cml_args.flipud, \
            flatbiassub=cml_args.flatbiassub, exposure_ratio=cml_args.expratio, show_sattracks=cml_args.sattracks, \
            tle_file=cml_args.tle_file)

    else:

        # No input path — launch empty PlateTool, File Manager opens automatically
        plate_tool = PlateTool(beginning_time=beginning_time, fps=cml_args.fps,
            gamma=cml_args.gamma, use_fr_files=cml_args.fr, geo_points_input=cml_args.geopoints,
            nobg=cml_args.nobg, peribg=cml_args.peribg, flipud=cml_args.flipud,
            flatbiassub=cml_args.flatbiassub, exposure_ratio=cml_args.expratio,
            show_sattracks=cml_args.sattracks, tle_file=cml_args.tle_file)



    # Run the GUI app
    sys.exit(app.exec())
