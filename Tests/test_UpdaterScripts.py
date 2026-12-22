""" Unit tests for updater shell scripts and requirements.txt hygiene. """

from __future__ import print_function, division, absolute_import

import io
import os
import re
import shutil
import subprocess
import sys

import pytest


RMS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
posix_only = pytest.mark.skipif(sys.platform == 'win32', reason='POSIX bash only')


@posix_only
def testPostIncrementFromZeroAbortsUnderErrexit():
    """ Demonstrate why bare ((n++)) breaks set -e when n=0, while n=$((n + 1)) succeeds. """

    bad = subprocess.run(['bash', '-c', 'set -Eeuo pipefail; n=0; ((n++)); echo reached'],
        stdout=subprocess.PIPE, timeout=30)
    good = subprocess.run(['bash', '-c', 'set -Eeuo pipefail; n=0; n=$((n + 1)); echo reached $n'],
        stdout=subprocess.PIPE, timeout=30)

    assert bad.returncode != 0 and b'reached' not in bad.stdout
    assert good.returncode == 0 and good.stdout.strip() == b'reached 1'


@pytest.mark.parametrize('rel_path', ['Scripts/RMS_Update.sh', 'Scripts/MultiCamLinux/GRMSUpdater.sh'])
def testUpdateScriptsHaveNoBarePostIncrement(rel_path):
    """ Errexit update scripts must not use bare ((var++)) / ((var--)) statements. """

    with open(os.path.join(RMS_ROOT, rel_path)) as f:
        src = f.read()

    assert 'set -Eeuo pipefail' in src
    bare = re.findall(r'^\s*\(\(\s*\w+\s*(?:\+\+|--)\s*\)\)\s*$', src, re.MULTILINE)
    assert bare == []


@posix_only
@pytest.mark.parametrize('rel_path', ['Scripts/RMS_Update.sh', 'Scripts/MultiCamLinux/GRMSUpdater.sh'])
def testUpdateScriptsHaveValidBashSyntax(rel_path):
    """ Both update scripts must have valid bash syntax. """

    script = os.path.join(RMS_ROOT, rel_path)
    res = subprocess.run(['bash', '-n', script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    assert res.returncode == 0, res.stderr.decode('utf-8', errors='replace')


@posix_only
@pytest.mark.parametrize('args', [
    ['--term'], ['--term', ''], ['--term', '--force'],
    ['--profile'], ['--profile', ''], ['--profile', '--reboot'],
])
def testGRMSUpdaterRejectsMissingOptionValues(tmp_path, args):
    """ Missing or empty values for --term / --profile must print usage and exit 1 cleanly. """

    script = os.path.join(RMS_ROOT, 'Scripts/MultiCamLinux/GRMSUpdater.sh')

    # Isolate the test from host syslog (logger) and the global /tmp lock file
    stub_bin = tmp_path/'bin'
    stub_bin.mkdir()
    fake_logger = stub_bin/'logger'
    fake_logger.write_text('#!/bin/sh\nexit 0\n')
    os.chmod(str(fake_logger), 0o755)

    env = dict(os.environ)
    env['HOME'] = str(tmp_path)
    env['PATH'] = str(stub_bin) + os.pathsep + env.get('PATH', '')
    env['RMS_GRMS_UPDATER_LOCKFILE'] = str(tmp_path/'grms_updater.lock')

    res = subprocess.run(['bash', script] + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=30)
    combined = (res.stdout + res.stderr).decode('utf-8', errors='replace')

    assert res.returncode == 1
    assert 'unbound variable' not in combined.lower()
    assert 'Usage:' in combined


def testRequirementsExcludesUnusedImregDft():
    """ requirements.txt must not pull the unused unpinned imreg_dft repository. """

    with open(os.path.join(RMS_ROOT, 'requirements.txt')) as f:
        text = f.read()

    assert 'imreg_dft' not in text


# A stand-in for sudo: "sudo -n" works once the password was given, the password is "good", and a plain sudo waits for
# somebody to type the password. Everything which was run is written into a file
SUDO_STUB = """#!/bin/bash
case "$1" in
    -n) [ -e "$STUB_DIR/authorized" ] || exit 1; [ "$3" = --version ] || echo "$*" >> "$STUB_DIR/run" ;;
    -S) read -r password; [ "$password" = good ] && touch "$STUB_DIR/authorized" ;;
    *) sleep 14 ;;
esac
"""


def _runPackageInstall(tmp_path, typed, terminal=True, authorized=False):
    """ Run the installation of the missing packages of RMS_Update.sh, with one package missing and a stub of sudo.

    Arguments:
        tmp_path: [Path] Directory for the stubs.
        typed: [bytes] What the operator types.

    Keyword arguments:
        terminal: [bool] The script runs in a terminal. True by default.
        authorized: [bool] sudo works without a password. False by default.

    Return:
        (output, commands): [tuple of str] Output of the script, and the commands which were run by sudo.
    """

    import pty

    # Cut out the functions, as the script does the whole update when it is run
    with open(os.path.join(RMS_ROOT, 'Scripts/RMS_Update.sh')) as f:
        src = f.read()
    functions = re.findall(r'^(?:get_sudo|install_missing_dependencies)\(\) \{\n.*?^\}\n', src,
        re.MULTILINE | re.DOTALL)

    for name, content in [('sudo', SUDO_STUB), ('dpkg', '#!/bin/sh\nexit 1\n')]:
        stub = tmp_path/name
        stub.write_text(content)
        os.chmod(str(stub), 0o755)

    (tmp_path/'packages.txt').write_text('some-package\n')

    if authorized:
        (tmp_path/'authorized').write_text('')

    code = '\n'.join(['set -Eeuo pipefail', 'print_status() { echo "$2"; }', 'interactive_sleep() { :; }',
        'SYSTEM_PACKAGES="$STUB_DIR/packages.txt"', 'SUDO_PROMPT_TIMEOUT=2', 'USE_COLOR=false'] + functions
        + ['install_missing_dependencies', 'echo finished'])

    env = dict(os.environ, STUB_DIR=str(tmp_path), PATH=str(tmp_path) + os.pathsep + os.environ.get('PATH', ''))

    # The keyboard of the terminal
    keyboard, stdin = pty.openpty()

    try:
        if typed:
            os.write(keyboard, typed)

        res = subprocess.run(['bash', '-c', code], stdin=stdin if terminal else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, timeout=12)

    finally:
        os.close(keyboard)
        os.close(stdin)

    run_file = tmp_path/'run'

    return res.stdout.decode('utf-8'), run_file.read_text() if run_file.exists() else ''


@posix_only
@pytest.mark.parametrize('typed, terminal', [(b'', True), (b'', False), (b'bad\nbad\nbad\n', True)])
def testPackageInstallGoesOnWithoutSudo(tmp_path, typed, terminal):
    """ An update which nobody watches must not wait for the sudo password forever, as the station does not record. """

    output, commands = _runPackageInstall(tmp_path, typed, terminal=terminal)

    assert output.strip().endswith('finished')
    assert 'sudo apt-get install some-package' in output
    assert commands == ''


@posix_only
@pytest.mark.parametrize('typed, authorized, terminal', [(b'good\n', False, True), (b'bad\ngood\n', False, True),
    (b'', True, True), (b'', True, False)])
def testPackageInstallWithSudo(tmp_path, typed, authorized, terminal):
    """ With the right password, or without a password being needed, the packages are installed. """

    output, commands = _runPackageInstall(tmp_path, typed, terminal=terminal, authorized=authorized)

    assert output.strip().endswith('finished')
    assert commands.splitlines() == ['-n apt-get update', '-n apt-get install -y some-package']


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='The multi-camera scripts are for Linux')
@pytest.mark.parametrize('display, tmux_installed, args, launched', [
    ('', True, [], ['tmux']),
    ('', True, ['--term', 'gnome-terminal'], ['tmux']),
    (':0', True, [], ['lxterminal']),
    ('', False, [], []),
    ])
def testGRMSUpdaterStartsStationsWithoutDisplay(tmp_path, display, tmux_installed, args, launched):
    """ Without a display (cron on a Wayland desktop) the stations, which were stopped for the update, must be started
        again in tmux. With a display the terminal does not change. tmux must not inherit the lock of the updater.
    """

    # Everything which the updater runs is replaced, so it cannot touch the stations of this computer. The stubs of
    #   the terminals write their name, and if they have the lock file open
    launch = '#!/bin/bash\n[ "$1" = has-session ] && exit 1\necho "$(basename "$0")" >> "$HOME/launched"\n' \
        '[ -e /proc/$$/fd/200 ] && echo locked >> "$HOME/launched"\nexit 0\n'
    stubs = {name: '#!/bin/sh\nexit 0\n' for name in ['logger', 'who', 'sleep', 'git', 'pkill', 'ps', 'sudo',
        'shutdown']}
    stubs['pgrep'] = '#!/bin/sh\n[ -e "$HOME/launched" ]\n'
    stubs['lxterminal'] = stubs['gnome-terminal'] = launch
    if tmux_installed:
        stubs['tmux'] = launch

    bin_dir = tmp_path/'bin'
    bin_dir.mkdir()
    for name, content in stubs.items():
        (bin_dir/name).write_text(content)
        os.chmod(str(bin_dir/name), 0o755)

    # The other tools of the system, without a tmux which is installed here
    for name in ['bash', 'sh', 'awk', 'basename', 'cat', 'cut', 'date', 'dirname', 'flock', 'grep', 'id', 'ls', 'mkdir',
            'readlink', 'sed', 'setsid', 'sort', 'tail', 'tee', 'timeout', 'touch', 'tr', 'uname']:
        path = shutil.which(name)
        if path is not None:
            os.symlink(path, str(bin_dir/name))

    # One configured station, and an update which works
    (tmp_path/'source'/'Stations'/'XX0001').mkdir(parents=True)
    scripts_dir = tmp_path/'source'/'RMS'/'Scripts'
    scripts_dir.mkdir(parents=True)
    (scripts_dir/'RMS_Update.sh').write_text('#!/bin/sh\nexit 0\n')
    os.chmod(str(scripts_dir/'RMS_Update.sh'), 0o755)

    env = {'HOME': str(tmp_path), 'USER': 'rms', 'PATH': str(bin_dir), 'DISPLAY': display,
        'RMS_GRMS_UPDATER_LOCKFILE': str(tmp_path/'grms_updater.lock')}

    script = os.path.join(RMS_ROOT, 'Scripts/MultiCamLinux/GRMSUpdater.sh')
    res = subprocess.run([shutil.which('bash'), script, '--force'] + args, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, env=env, timeout=60)
    output = res.stdout.decode('utf-8', errors='replace')

    assert res.returncode == 0, output

    launched_file = tmp_path/'launched'
    assert (launched_file.read_text().split() if launched_file.exists() else []) == launched, output


@posix_only
@pytest.mark.parametrize('desktop_name', ['Desktop', u'Radna povr\u0161ina', None])
def testDesktopLinksOnTheDesktopOfTheSystem(tmp_path, desktop_name):
    """ The links to the RMS scripts are made on the Desktop whatever its name is in the language of the system,
        and nothing is made on a system without a Desktop (issue #193). """

    home = tmp_path/'home'
    home.mkdir()

    if desktop_name is not None:
        (home/desktop_name).mkdir()

    # Stand-in of xdg-user-dir, which gives the home directory if there is no Desktop
    stub_bin = tmp_path/'bin'
    stub_bin.mkdir()
    stub = stub_bin/'xdg-user-dir'
    with io.open(str(stub), 'w', encoding='utf-8') as f:
        f.write(u'#!/bin/sh\necho "$HOME/{}"\n'.format(desktop_name or ''))
    stub.chmod(0o755)

    env = dict(os.environ)
    env['HOME'] = str(home)
    env['PATH'] = str(stub_bin) + os.pathsep + env.get('PATH', '')

    script = os.path.join(RMS_ROOT, 'Scripts', 'GenerateDesktopLinks.sh')
    res = subprocess.run(['bash', script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=30)
    assert res.returncode == 0
    assert res.stderr == b''

    if desktop_name is None:
        assert os.listdir(str(home)) == []

    else:
        link = home/desktop_name/'RMS_StartCapture.sh'
        assert os.path.realpath(str(link)) == os.path.realpath(os.path.join(RMS_ROOT, 'Scripts',
            'RMS_StartCapture.sh'))
