import os
import subprocess
import sys

import pytest

import main


@pytest.mark.skipif(sys.platform == "win32", reason="check is skipped on Windows")
def test_only_a_live_anime_powers_counts_as_running(tmp_path, monkeypatch):
    f = tmp_path / ".running.pid"
    monkeypatch.setattr(main, "RUNNING_FILE", f)
    assert main.already_running() is None                 # no file
    f.write_text("not a number")
    assert main.already_running() is None                 # garbage
    f.write_text(str(os.getpid()))
    assert main.already_running() is None                 # ourselves
    other = subprocess.Popen(["sleep", "5"])              # alive, but not anime-powers (reused PID)
    try:
        f.write_text(str(other.pid))
        assert main.already_running() is None
    finally:
        other.kill()
    other.wait()
    assert main.already_running() is None                 # gone (left over after a crash)
