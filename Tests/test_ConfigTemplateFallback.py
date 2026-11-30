""" Tests of the fallback of AuditConfig and MigrateConfig to the default .config in git when .configTemplate is
    missing (a fresh clone, or a station which never ran RMS_Update.sh). """

from __future__ import print_function, division, absolute_import

import os
import subprocess
import sys
import tempfile

import pytest

from Utils import AuditConfig


RMS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _gitAvailable():
    """ Whether the RMS directory is a git repository with a committed .config. """

    try:
        subprocess.check_output(['git', 'show', 'HEAD:.config'], cwd=RMS_ROOT, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _gitAvailable(), reason="needs the RMS git repository")


def test_template_read_from_git():
    """ The default .config committed in the repository is read as the template. """

    content = AuditConfig.readTemplateFromGit()
    assert content is not None
    assert "[System]" in content


def test_audit_without_template_uses_git_and_cleans_up(tmp_path, monkeypatch, capsys):
    """ Without a .configTemplate the audit compares against the default .config from git, says so, and removes
        the temporary template it wrote. """

    # Keep the temporary files of the audit in the test directory, to check they are removed
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))

    config_path = os.path.join(RMS_ROOT, ".config")
    missing_template = str(tmp_path/"missing"/".configTemplate")
    configreader_path = os.path.join(RMS_ROOT, "RMS", "ConfigReader.py")

    AuditConfig.compareConfigs(config_path, missing_template, configreader_path)

    out = capsys.readouterr().out
    assert ".configTemplate not found, using the repository default .config" in out
    assert "Error loading .configTemplate" not in out
    assert not [f for f in os.listdir(str(tmp_path)) if f.endswith(".configTemplate")]


def test_migrate_with_wrong_explicit_template_fails(tmp_path):
    """ A template given explicitly with -t is never replaced by the one from git: a wrong path is an error. """

    config_copy = tmp_path/".config"
    with open(os.path.join(RMS_ROOT, ".config")) as f:
        config_copy.write_text(f.read())

    result = subprocess.run([sys.executable, "-m", "Utils.MigrateConfig", "--input", str(config_copy),
                             "-t", str(tmp_path/"no_such_template")], cwd=RMS_ROOT, capture_output=True,
                            text=True, timeout=300)
    assert "using the repository default .config" not in result.stdout
    assert (result.returncode != 0) or ("rror" in result.stdout + result.stderr)
