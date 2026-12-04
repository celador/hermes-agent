"""LOCAL PATCH (dashboard respawn argv on macOS): ``_dashboard_cmdline_for_pid`` returns the exact
argv of a ``python -I -c "<multi-line source>"`` backend, which ``ps -o command=`` + shlex splits."""
import subprocess
import sys
import textwrap

import pytest

from hermes_cli.main_dashboard import _dashboard_cmdline_for_pid


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS ps text only")
def test_inline_source_argv_keeps_its_boundaries():
    source = textwrap.dedent("""\
        import sys, time
        time.sleep(30)
    """)
    proc = subprocess.Popen([sys.executable, "-I", "-c", source, "dashboard", "--port", "1"])
    try:
        argv = None
        for _ in range(50):
            argv = _dashboard_cmdline_for_pid(proc.pid)
            if argv and "dashboard" in argv:
                break
            import time
            time.sleep(0.1)
        assert argv[-4:] == [source, "dashboard", "--port", "1"]
    finally:
        proc.kill()
        proc.wait()
