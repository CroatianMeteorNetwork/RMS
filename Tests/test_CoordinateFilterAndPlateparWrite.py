""" Tests for CoordinateFilter list input and Platepar.write FOV exception narrowing. """

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

from RMS.Formats.Platepar import Platepar
from RMS.Routines.Image import CoordinateFilter


def testCoordinateFilterAcceptsListAndArrayInput():
    """ CoordinateFilter.filterCoordinates must accept plain Python lists as well as ndarrays. """

    mask = np.full((100, 100), 255, dtype=np.uint8)
    mask[40:60, 40:60] = 0
    cf = CoordinateFilter(image_shape=(100, 100), mask=mask, border=5)

    coords_list = [
        [2.0, 50.0],    # outside border
        [50.0, 50.0],   # inside masked region
        [20.0, 20.0],   # valid
        [80.0, 80.0],   # valid
    ]

    filtered_list, flags_list = cf.filterCoordinates(coords_list)
    filtered_arr, flags_arr = cf.filterCoordinates(np.array(coords_list))

    assert np.array_equal(flags_list, [False, False, True, True])
    assert np.array_equal(flags_list, flags_arr)
    assert np.allclose(filtered_list, [[20.0, 20.0], [80.0, 80.0]])
    assert np.allclose(filtered_list, filtered_arr)


def testPlateparWriteKeepsFOVAndLogsWhenComputeFOVFails(tmp_path, monkeypatch):
    """ Platepar.write keeps the old FOV and still writes the file when the FOV size can't be computed, whatever
        the error, and logs a warning. """

    import logging
    import RMS.Astrometry.ApplyAstrometry as aa

    def _raise(exc):
        def _fn(p):
            raise exc
        return _fn

    # Collect the log records on the RMS logger itself (it may not propagate to the root logger once the RMS
    #   logging has been initialized by another test)
    class _ListHandler(logging.Handler):
        def __init__(self):
            logging.Handler.__init__(self, level=logging.WARNING)
            self.messages = []

        def emit(self, record):
            self.messages.append(record.getMessage())

    rms_logger = logging.getLogger('rmslogger')
    handler = _ListHandler()
    rms_logger.addHandler(handler)
    old_level = rms_logger.level
    rms_logger.setLevel(logging.DEBUG)

    try:
        _checkWriteWithFailingFOV(tmp_path, monkeypatch, aa, _raise, handler)
    finally:
        rms_logger.removeHandler(handler)
        rms_logger.setLevel(old_level)


def _checkWriteWithFailingFOV(tmp_path, monkeypatch, aa, _raise, handler):
    """ Write a platepar with computeFOVSize raising each kind of error, check the file, FOV and log. """

    for exc in (ValueError("uncalibrated"), IndexError("index"), RuntimeError("boom")):

        pp = Platepar()
        pp.fov_h, pp.fov_v = 55.0, 31.0
        monkeypatch.setattr(aa, "computeFOVSize", _raise(exc))

        out_path = tmp_path/"pp_{:s}.cal".format(type(exc).__name__)
        handler.messages = []
        pp.write(str(out_path))

        # The file is written, the FOV kept, and the failure logged
        assert out_path.exists()
        assert pp.fov_h == pytest.approx(55.0)
        assert pp.fov_v == pytest.approx(31.0)
        assert any("FOV size could not be computed" in msg for msg in handler.messages)
