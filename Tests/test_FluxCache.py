""" Checks for optional local storage of decoded fixed-bin measurements. """

import datetime
import sqlite3

import numpy as np
import pytest

from Utils.FluxCache import loadCachedBins


def test_fixed_cache(tmp_path):
    """ Round-trip a gap and timestamps, then replace and remove the source. """

    path = tmp_path/"data.ecsv"
    path.write_text("1")
    db = str(tmp_path/"test.sqlite")
    calls = []
    times = np.array([datetime.datetime(2024, 1, 1, 0, m) for m in [0, 5, 10]])

    def reader(folder, name):
        """ Count reads of a two-bin fixture.

        Arguments:
            folder: [str] Fixture directory.
            name: [str] Fixture filename.

        Return:
            [tuple] Fixed-bin columns in reader order.
        """

        calls.append(name)
        vals = [2., np.nan]
        return (np.arange(3.), times, [int(path.read_text()), 0], vals, np.zeros(2), vals,
            vals, vals, vals, vals)

    # Only the first lookup should need the source reader.
    for i in range(2):
        result = loadCachedBins(db, str(tmp_path), path.name, reader)
        np.testing.assert_array_equal(result[1], times)
        np.testing.assert_array_equal(result[3], [2., np.nan])
        assert result[2][0] == 1
    assert len(calls) == 1

    # A source change or unreadable payload invalidates the cached entry.
    path.write_text("23")
    assert loadCachedBins(db, str(tmp_path), path.name, reader)[2][0] == 23
    assert len(calls) == 2
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE flux_fixed_v1 SET data='bad'")
    conn.close()
    assert loadCachedBins(db, str(tmp_path), path.name, reader)[2][0] == 23
    assert len(calls) == 3
    # A removed source must never be served from the database.
    path.unlink()
    with pytest.raises(FileNotFoundError):
        loadCachedBins(db, str(tmp_path), path.name, reader)


def test_empty_and_unavailable(tmp_path):
    """ An unavailable database must not prevent reading even an empty table. """

    source = tmp_path/"empty.ecsv"
    source.touch()
    calls = []

    def reader(folder, name):
        """ Return an empty fixed-bin table.

        Arguments:
            folder: [str] Fixture directory.
            name: [str] Fixture filename.

        Return:
            [tuple] Fixed-bin columns in reader order.
        """

        calls.append(name)
        return (np.array([]), np.array([]), [], [], np.array([]), [], [], [], [], [])

    # The directory itself cannot be opened as a SQLite file.
    for db in [tmp_path/"empty.db", tmp_path/"empty.db", tmp_path]:
        result = loadCachedBins(str(db), str(tmp_path), source.name, reader)
        assert all(len(col) == 0 for col in result)
    assert len(calls) == 2
