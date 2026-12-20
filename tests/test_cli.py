"""Start the real launcher the way a double-click does: browser mode, no usable stdin, fresh home."""

import os
import subprocess
import sys
import time
import urllib.request


def test_launcher_starts_without_prompts(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path), LABSEQ_HOME=str(tmp_path / ".labseq"),
               BROWSER="true")  # webbrowser runs `true` instead of opening a real browser
    port = 8611
    proc = subprocess.Popen([sys.executable, "-m", "labseq", "--port", str(port)], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + 90
        ok = False
        while time.time() < deadline and proc.poll() is None:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as r:
                    ok = r.status == 200
                    break
            except Exception:
                time.sleep(1)
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=30)
    assert ok, out
    assert "Email" not in out, out


def test_check_export_writes_every_format(tmp_path):
    """`labseq --check-export` is what CI runs on the portable builds; it must pass from source too."""
    proc = subprocess.run([sys.executable, "-m", "labseq", "--check-export", str(tmp_path)], capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for ext in ("svg", "pdf", "png", "tiff"):
        assert (tmp_path / f"volcano.{ext}").stat().st_size > 1000


def test_spec_bundles_vector_backends():
    """PyInstaller only bundles backends named in matplotlib.use(); SVG/PDF export needs these too."""
    from pathlib import Path

    spec = (Path(__file__).parents[1] / "packaging" / "labseq.spec").read_text()
    for backend in ("backend_svg", "backend_pdf"):
        assert f"matplotlib.backends.{backend}" in spec
