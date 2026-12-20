""" Optional local SQLite cache for decoded flux tables. ECSV remains the source of record. """

from contextlib import closing
import datetime
import json
import os
import sqlite3

import numpy as np

from RMS.Logger import getLogger


log = getLogger("rmslogger")

# Change the table version whenever the decoding or the meaning of a stored field changes.
_TABLE = """CREATE TABLE IF NOT EXISTS flux_fixed_v1 (
    path TEXT PRIMARY KEY, stamp TEXT NOT NULL, data TEXT NOT NULL)"""


def _stamp(path):
    """ Identify the file revision, including replacements with preserved modification times.

    Arguments:
        path: [str] Source ECSV path.

    Return:
        [str] File identity, size and timestamps encoded as JSON.
    """

    # File identity catches replacements that preserve size and modification time.
    st = os.stat(path)
    return json.dumps([st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns])


def _encode(data):
    """ Store numeric vectors and UTC datetimes without pickling Python objects.

    Arguments:
        data: [tuple] Fixed-bin columns from the ECSV reader.

    Return:
        [str] JSON record with ISO timestamps.
    """

    # Keep the UTC edges independent of the local time zone.
    rows = [np.asarray(values).tolist() for values in data]
    rows[1] = [t.isoformat() for t in data[1]]
    return json.dumps(rows, separators=(',', ':'))


def _decode(text):
    """ Restore the public reader's tuple, including the solar, UTC and duration arrays.

    Arguments:
        text: [str] Cached JSON record.

    Return:
        [tuple] Fixed-bin columns with UTC edges restored as datetime objects.
    """

    # Both edge arrays have one more entry than the data columns for a nonempty table.
    rows = json.loads(text)
    if len(rows) not in (10, 11) or not all(isinstance(r, list) for r in rows):
        raise ValueError("Invalid fixed-bin columns")
    size = len(rows[2])
    if len(rows[0]) != (size + 1 if size else 0) or len(rows[1]) != len(rows[0]) \
            or any(len(r) != size for r in rows[2:]):
        raise ValueError("Invalid fixed-bin lengths")

    # Restore the column types exposed by the direct reader.
    rows[0] = np.asarray(rows[0], dtype=float)
    rows[1] = np.array([datetime.datetime.fromisoformat(t) for t in rows[1]], dtype=object)
    rows[4] = np.asarray(rows[4], dtype=float)
    return tuple(rows)


def loadCachedBins(cache_path, dir_path, file_name, reader):
    """ Reuse a decoded table only while its source is unchanged.

    Arguments:
        cache_path: [str] Local SQLite filename shared by batch jobs.
        dir_path: [str] Directory containing the source ECSV.
        file_name: [str] Source filename.
        reader: [callable] Normal ECSV reader.

    Return:
        [tuple] The same columns returned by the normal reader.
    """

    path = os.path.abspath(os.path.join(dir_path, file_name))
    stamp = _stamp(path)

    # Use short connections so workers never inherit SQLite state. Keep expensive ECSV parsing
    #   outside transactions and fall back to the source if another job holds a write lock.
    try:
        with closing(sqlite3.connect(cache_path, timeout=0.2)) as db:
            db.execute(_TABLE)
            row = db.execute("SELECT data FROM flux_fixed_v1 WHERE path=? AND stamp=?",
                (path, stamp)).fetchone()
            if row is not None:
                try:
                    return _decode(row[0])
                except (TypeError, ValueError, OverflowError):
                    log.warning("Rebuilding unreadable flux cache entry for {}".format(path))
    except sqlite3.Error as exc:
        log.warning("Cannot read flux cache {} ({}), using ECSV".format(cache_path, exc))
        return reader(dir_path, file_name)

    # Never cache a partial read from a changing file. Source errors must reach the caller.
    data = reader(dir_path, file_name)
    try:
        if _stamp(path) == stamp:
            payload = _encode(data)
            with closing(sqlite3.connect(cache_path, timeout=0.2)) as db:
                with db:
                    db.execute("INSERT OR REPLACE INTO flux_fixed_v1 VALUES (?,?,?)", (path, stamp, payload))
    except (sqlite3.Error, OSError, TypeError, ValueError, AttributeError) as exc:
        log.warning("Cannot cache flux table {} ({})".format(path, exc))

    return data
