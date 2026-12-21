"""IBlabSeq in its own app window on macOS, so it has an icon in the Dock and in the Cmd-Tab switcher.

A browser tab or a Chrome ``--app`` window is shown by macOS as the browser itself, so IBlabSeq got lost among
other windows. This module opens the app in a native window (pywebview: Apple's WebKit, no browser needed) with
the IBlabSeq name and icon, as a separate process:

    python -m labseq.window http://127.0.0.1:8501

:func:`open_native` starts that process. It returns False where a native window can't be used (not macOS,
pywebview missing, or ``LABSEQ_BROWSER_WINDOW=1`` to keep the browser), and the caller opens a browser instead.
Closing the window ends the browser session, so IBlabSeq stops shortly after (see ``cli._stop_when_idle``).
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

_opened: list[subprocess.Popen] = []
_lock = threading.Lock()


def native_available() -> bool:
    if sys.platform != "darwin" or os.environ.get("LABSEQ_BROWSER_WINDOW") == "1" or getattr(sys, "frozen", False):
        return False
    try:
        import importlib.util

        return importlib.util.find_spec("webview") is not None
    except Exception:  # noqa: BLE001
        return False


def open_native(url: str) -> bool:
    """Open ``url`` in IBlabSeq's own window (once; a second call brings the open one forward)."""
    if not native_available():
        return False
    with _lock:
        alive = [p for p in _opened if p.poll() is None]
        if alive:  # already open: macOS brings the app forward when it is opened again
            return True
        try:
            p = subprocess.Popen([sys.executable, "-m", "labseq.window", url], stdin=subprocess.DEVNULL,
                                 start_new_session=True)  # stays open over a Restart of the server
        except OSError:
            return False
        time.sleep(1.5)
        if p.poll() not in (None, 0):  # failed at once (pywebview could not start): use the browser
            return False
        _opened.append(p)
        return True


def _mac_identity(icon: str) -> None:
    """Dock / Cmd-Tab / menu bar name and icon of this process: IBlabSeq instead of Python."""
    try:
        from AppKit import NSApplication, NSImage  # type: ignore[import-not-found]
        from Foundation import NSBundle, NSProcessInfo  # type: ignore[import-not-found]

        info = NSBundle.mainBundle().localizedInfoDictionary() or NSBundle.mainBundle().infoDictionary()
        if info is not None:
            info["CFBundleName"] = "IBlabSeq"
            info["CFBundleDisplayName"] = "IBlabSeq"
        NSProcessInfo.processInfo().setProcessName_("IBlabSeq")
        app = NSApplication.sharedApplication()
        app.setActivationPolicy_(0)  # NSApplicationActivationPolicyRegular: in the Dock and Cmd-Tab
        img = NSImage.alloc().initWithContentsOfFile_(icon)
        if img is not None:
            app.setApplicationIconImage_(img)
    except Exception as e:  # noqa: BLE001 - the window still opens, only with Python's name / icon
        print(f"[labseq.window] could not set the Dock name / icon: {e}")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("usage: python -m labseq.window URL")
        return 2
    url = argv[0]
    import webview  # type: ignore[import-not-found]

    from labseq.paths import data_dir, user_dir

    icon = str(data_dir() / "app_icon.png")
    if sys.platform == "darwin":
        _mac_identity(icon)
    webview.settings["ALLOW_DOWNLOADS"] = True  # Download buttons save files (a Save dialog)
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True  # gene links (NCBI, Ensembl…) open in the browser
    webview.create_window("IBlabSeq", url, width=1440, height=900, min_size=(900, 600), maximized=True,
                          text_select=True)
    store = user_dir() / "window"
    store.mkdir(parents=True, exist_ok=True)
    webview.start(private_mode=False, storage_path=str(store), icon=icon)
    return 0


if __name__ == "__main__":
    sys.exit(main())
