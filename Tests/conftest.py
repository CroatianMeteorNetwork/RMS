""" Fixtures which are used by all tests (pytest reads this file by itself). """

import sys

import pytest


# The Qt application of the tests, kept until the end of the run
_qt_application = []


@pytest.fixture(autouse=True)
def keepQtApplication():
    """ Keep the Qt application which a test has made until the end of the run.

    If the test holds the only reference to the application, the application is destroyed at the end of the test,
    while parts of the windows still exist. This can crash the whole run, depending on the order in which Python
    frees the objects.
    """

    yield

    # The tests which do not use Qt have not imported it, and nothing is imported here
    qt = sys.modules.get('pyqtgraph.Qt')

    if (qt is not None) and not _qt_application:

        application = qt.QtWidgets.QApplication.instance()

        if application is not None:
            _qt_application.append(application)
