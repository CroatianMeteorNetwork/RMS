""" The archive pass over the captured FF files runs under a machine-wide slot of its own. """

from __future__ import absolute_import, division, print_function

import os
import sys

import pytest

from RMS import ArchiveDetections, SlotGate
from RMS.ConfigReader import Config


pytestmark = pytest.mark.skipif(sys.platform.startswith("win"),
    reason="the gate degrades to ungated where fcntl is unavailable")


class PassReached(Exception):
    pass


def slotHeld(slot_dir):
    import fcntl

    path = os.path.join(slot_dir, "archive.0.lock")
    if not os.path.exists(path):
        return False

    with open(path, "a+") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (IOError, OSError):
            return True

    return False


@pytest.mark.parametrize("slots, held", [(None, True), (1, True), (0, False)])
def test_archivePassHoldsTheSlot(tmp_path, monkeypatch, slots, held):

    slot_dir = str(tmp_path/"slots")
    captured = tmp_path/"night"
    captured.mkdir()
    monkeypatch.setattr(SlotGate, "DEFAULT_SLOT_DIR", slot_dir)

    seen = []

    def fakePass(*args, **kwargs):
        seen.append(slotHeld(slot_dir))
        raise PassReached()

    monkeypatch.setattr(ArchiveDetections, "generateCapturedProducts", fakePass)

    config = Config()
    if slots is not None:
        config.archive_pass_slots = slots

    with pytest.raises(PassReached):
        ArchiveDetections.archiveDetections(str(captured), str(tmp_path/"archived"), [], config)

    assert seen == [held]

    # The slot is free again even though the pass failed
    assert not slotHeld(slot_dir)
