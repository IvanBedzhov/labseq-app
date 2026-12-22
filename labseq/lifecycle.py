"""Quit or restart the running IBlabSeq from inside the app (Sidebar: Restart / Quit).

Closing the browser window leaves the server running (it stops by itself after a while without a tab), so the app
offers an explicit Quit that ends the process, and a Restart that starts a fresh copy on the same address: the open
tab reconnects to it by itself.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

ARGV_ENV = "LABSEQ_ARGV"  # the command line IBlabSeq was started with (set by labseq.cli)
WAIT_ENV = "LABSEQ_RESTART_WAIT_PID"  # a restarted copy waits for this process to end before taking its port


def remember_argv(argv: list[str] | None) -> None:
    os.environ[ARGV_ENV] = json.dumps(list(sys.argv[1:] if argv is None else argv))


def restart_command() -> list[str]:
    """How to start IBlabSeq again: the frozen app's own executable, or this Python with labseq's entry point."""
    args = json.loads(os.environ.get(ARGV_ENV) or "[]")
    if getattr(sys, "frozen", False):
        return [sys.executable, *args]
    return [sys.executable, "-m", "labseq", *args]


def _forget_running() -> None:
    from labseq.paths import user_dir

    try:
        (user_dir() / "running.json").unlink(missing_ok=True)
    except OSError:
        pass


def _exit_soon(delay: float) -> None:
    def go() -> None:
        time.sleep(delay)
        save_last_changes()
        os._exit(0)

    threading.Thread(target=go, daemon=True).start()


def save_last_changes(timeout: float = 60.0) -> None:
    """Write the changes that automatic saving has not written yet (at most ``timeout`` seconds)."""
    from labseq import autosave

    t = threading.Thread(target=autosave.flush, daemon=True)
    t.start()
    t.join(timeout)


def quit_app(delay: float = 1.5) -> None:
    """End IBlabSeq (after ``delay`` seconds, so the page can still show that it has stopped)."""
    _forget_running()
    _exit_soon(delay)


def restart_app(delay: float = 1.0) -> subprocess.Popen:
    """Start a fresh IBlabSeq that takes over this one's port once this process has ended, then end this one."""
    env = dict(os.environ, **{WAIT_ENV: str(os.getpid()), "LABSEQ_NO_OPEN": "1"})
    for k in ("LABSEQ_LOADING_PORT", "LABSEQ_FETCH_EXAMPLES"):
        env.pop(k, None)
    kw: dict = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "env": env}
    if sys.platform.startswith("win"):
        kw["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kw["start_new_session"] = True
    proc = subprocess.Popen(restart_command(), **kw)  # noqa: S603 - our own command line
    _forget_running()
    _exit_soon(delay)
    return proc


def wait_for_previous(timeout: float = 20.0) -> None:
    """In a restarted copy: wait until the old process has ended (it frees the port the open tab is on)."""
    pid = os.environ.pop(WAIT_ENV, "")
    if not pid.isdigit():
        return
    end = time.time() + timeout
    while time.time() < end and pid_alive(int(pid)):
        time.sleep(0.2)


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform.startswith("win"):
        try:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True,
                                 timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return str(pid) in out.stdout
        except (OSError, subprocess.SubprocessError):
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
