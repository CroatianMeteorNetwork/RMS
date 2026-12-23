""" Tests of setting the window titles of the SkyFit2 fit plots. On matplotlib without the old
    canvas.set_window_title and with a non-interactive backend, setting the title crashed the fit. """

from __future__ import print_function, division, absolute_import

import os
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def skyfit2():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("pyqtgraph")
    return pytest.importorskip("Utils.SkyFit2")


def testWindowTitleNewMatplotlib(skyfit2):
    """ The title is set through the figure manager if it can do it. """

    titles = []
    canvas = SimpleNamespace(manager=SimpleNamespace(set_window_title=titles.append))

    skyfit2.setFigureWindowTitle(SimpleNamespace(canvas=canvas), "Astrometry fit")
    assert titles == ["Astrometry fit"]


def testWindowTitleOldMatplotlib(skyfit2):
    """ Before matplotlib 3.4 the title is set through the canvas. """

    titles = []
    canvas = SimpleNamespace(manager=SimpleNamespace(), set_window_title=titles.append)

    skyfit2.setFigureWindowTitle(SimpleNamespace(canvas=canvas), "Photometry")
    assert titles == ["Photometry"]


@pytest.mark.parametrize("manager", [None, SimpleNamespace()])
def testWindowTitleNotSupported(skyfit2, manager, capsys):
    """ A figure whose title cannot be set only gives a warning. """

    skyfit2.setFigureWindowTitle(SimpleNamespace(canvas=SimpleNamespace(manager=manager)), "Photometry")
    assert "Could not set the window title of the Photometry plot" in capsys.readouterr().out


def testWindowTitleNonInteractiveBackend(skyfit2):
    """ A real figure on the non-interactive Agg backend, which has no window, does not raise an error. """

    from matplotlib.backends.backend_agg import FigureCanvasAgg, new_figure_manager_given_figure
    from matplotlib.figure import Figure

    fig = Figure()
    new_figure_manager_given_figure(1, fig)
    assert isinstance(fig.canvas, FigureCanvasAgg)

    skyfit2.setFigureWindowTitle(fig, "Astrometry fit")
