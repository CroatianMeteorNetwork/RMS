""" Tests of the catalog FOV preselection in SkyFit2: the catalog LM tuning keeps only the catalog stars within
    the FOV radius (in degrees) around the image centre, and the blend filter works at the time of the chunk, as
    the other fit filters do.
"""

from __future__ import print_function, division, absolute_import

from types import SimpleNamespace

import numpy as np
import pytest

from RMS.Astrometry.ApplyAstrometry import xyToRaDecPP
from RMS.Astrometry.Conversions import JD2HourAngle, date2JD
from RMS.Formats.Platepar import Platepar


@pytest.fixture(scope="module")
def skyfit2():
    return pytest.importorskip("Utils.SkyFit2")


def _platepar(f_scale):
    """ A consistent platepar of a 1920x1080 camera: the reference pointing belongs to its own JD.

    Arguments:
        f_scale: [float] Plate scale (px/deg).

    Return:
        pp: [Platepar]
    """

    # Image size and plate scale, a reference pointing and the hour angle at its JD, at a mid-latitude site
    pp = Platepar()
    pp.X_res, pp.Y_res = 1920, 1080
    pp.F_scale = f_scale
    pp.JD = 2460000.5
    pp.RA_d, pp.dec_d = 100.0, 30.0
    pp.lat, pp.lon = 45.0, 15.0
    pp.Ho = JD2HourAngle(pp.JD)%360

    return pp


def testCatalogLMTuningIgnoresStarsBeyondTheField(skyfit2, monkeypatch):
    """ Catalog stars far outside the field which the projection folds onto the detections (as a fitted
        distortion can do for directions far from the field) must not count as matches in the catalog LM
        tuning. They were counted while the FOV radius was always 90 deg.
    """

    # A narrow lens: the FOV radius with the margin is about 21 deg
    pp = _platepar(80.0)
    jd = pp.JD

    # Ten detections spread over the image
    det_x = np.linspace(200.0, 1700.0, 10)
    det_y = np.linspace(150.0, 900.0, 10)

    # Ten catalog stars 50-59 deg south of the image centre, far outside the field but in front of the camera
    _, ra_c, dec_c, _ = xyToRaDecPP([jd], [pp.X_res/2.0], [pp.Y_res/2.0], None, pp,
        extinction_correction=False, jd_time=True)
    far_catalog = np.column_stack([np.full(10, ra_c[0]), dec_c[0] - 50.0 - np.arange(10), np.full(10, 3.0)])

    # Projection which folds every catalog star onto a detection
    def foldingProjection(catalog_stars, jd_proj, platepar):

        # The n-th catalog star lands on the n-th detection
        n = len(catalog_stars)
        return det_x[:n].copy(), det_y[:n].copy(), catalog_stars[:, 2]

    monkeypatch.setattr(skyfit2, 'getCatalogStarsImagePositions', foldingProjection)

    # The plate tool reads only the platepar, the mask and the catalog of the probed LM
    # The tuning reads its probe catalogs with readCatalogStars (it leaves the loaded catalog as it is); the
    #   stand-in gives the same catalog through both methods. The config and the depth of the detections
    #   decide whether the tuning may go into the full GMN catalog
    config = SimpleNamespace(star_catalog_file='GMN_StarCatalog', catalog_mag_limit_configured=5.2)
    plate_tool = SimpleNamespace(platepar=pp, mask=None, config=config, detectedStarsLimMag=lambda: None,
                                 loadCatalogStars=lambda lim_mag: far_catalog.copy(),
                                 readCatalogStars=lambda lim_mag: far_catalog.copy())

    # Tune the catalog LM for the ten detections
    optimal_lm = skyfit2.PlateTool._findOptimalCatalogLM(plate_tool, jd, det_x, det_y, 10)

    # Without matches there is no reliable catalog LM
    assert optimal_lm is None


def testBlendFilterUsesTheChunkTime(skyfit2, monkeypatch):
    """ The blend filter of SkyFit2 projects the catalog at the time of the chunk (currentTime), as the other
        fit filters and the catalog projection of the fit do, not at the time of the first frame.
    """

    # The time of the chunk (the middle of the file) is 5.12 s after the time of its first frame
    chunk_time = (2026, 11, 30, 3, 0, 5.12)
    frame_time = (2026, 11, 30, 3, 0, 0.0)

    # Record the time the filter is called with
    calls = {}

    def recordingFilter(paired_stars, catalog_stars, platepar, jd, lim_mag, **kwargs):

        # Keep the time and remove nothing
        calls['jd'] = jd
        return paired_stars, 0

    monkeypatch.setattr(skyfit2, 'filterBlendedStars', recordingFilter)

    # The plate tool reads the FOV-filtered catalog, the image times, the pairs, the platepar and the LM
    plate_tool = SimpleNamespace(
        catalog_stars_filtered_unmasked=np.zeros((1, 3)),
        img_handle=SimpleNamespace(currentTime=lambda: chunk_time, currentFrameTime=lambda: frame_time),
        paired_stars=[],
        platepar=_platepar(27.0),
        cat_lim_mag=6.0
    )

    skyfit2.PlateTool.filterBlendedStars(plate_tool)

    # The filter got the time of the chunk
    assert calls['jd'] == pytest.approx(date2JD(*chunk_time), abs=1e-9)
