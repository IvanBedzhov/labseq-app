"""IBlabSeq Launcher: picks a version, shows what will be downloaded, and starts IBlabSeq through uv.

Standard library only, so uv can run it with nothing installed:  uv run --python 3.13 --no-project iblabseq_launcher.py
The window is a small local web page (in a Chrome / Edge app window when one of those is installed, else the
default browser). Versions come from the GitHub releases; each version uv installs stays cached, so later starts
are quick and work offline. The latest version is used unless an older one is picked (pinned)."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LAUNCHER_VERSION = "1.1"
REPO = "IvanBedzhov/labseq-app"
PYTHON = "3.13"
YELLOW = "#F5C518"
HOME = Path(os.environ.get("LABSEQ_HOME") or Path.home() / ".labseq")
DIR = HOME / "launcher"
CONFIG = DIR / "launcher.json"
HERE = Path(__file__).resolve().parent

# What the launcher says about each version comes from packaging/launcher/sizes.json of that version ("texts"), so a
# version shows its own modules and add-ons. These are the texts of the versions up to 0.13.0, whose sizes.json has none.
MODULES = [
    ("rna", "Bulk RNA-seq", "Quality control, DESeq2 / limma, enrichment, GSEA, co-expression modules"),
    ("chromatin", "ChIP-seq · CUT&RUN · ATAC-seq", "Peaks, differential binding, motifs, TF activity, genome browser"),
    ("methylation", "DNA methylation", "EM-seq, E5hmC-seq, WGBS: QC, DMRs, 5mC + 5hmC, UMR/LMR/PMD, clock, locus view"),
    ("singlecell", "Single-cell RNA-seq", "Processed .h5ad: UMAPs, genes, markers, groups compared, cell cycle, scores"),
    ("integrate", "Integrate datasets", "RNA + chromatin + methylation: overlaps, TF networks, states, transposable elements"),
]
COMING = [("More single-cell", "scATAC-seq, multiome (10x, BD Rhapsody)")]  # listed greyed out
ADDONS = [
    ("scvi", "scVI batch integration", "for single-cell data (large data sets need a GPU)", False),
]
SIZES = {"python_mb": 20.0, "core_mb": 149.5,
         "modules": {"rna": 39.8, "chromatin": 8.9, "methylation": 0.5, "singlecell": 0.1, "integrate": 0.1}, "examples_mb": 30.7}
PLATFORMS = {"macos-arm64": "macOS M1", "macos-intel": "Mac Intel", "windows-x64": "Windows", "linux-x64": "Linux"}


# ----------------------------------------------------------------------------- settings and versions

def load_config() -> dict:
    try:
        return json.loads(CONFIG.read_text())
    except Exception:  # noqa: BLE001
        return {}


def save_config(cfg: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(cfg, indent=1))


def this_platform() -> str:
    m = platform.machine().lower()
    if sys.platform == "darwin":
        return "macos-arm64" if m in ("arm64", "aarch64") else "macos-intel"
    if sys.platform.startswith("win"):
        return "windows-x64"
    return "linux-x64"


def _get_json(url: str, timeout: float = 8):
    req = urllib.request.Request(url, headers={"User-Agent": "IBlabSeq-launcher", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
        return json.load(r)


def parse_releases(raw: list) -> list[dict]:
    """GitHub releases -> [{tag, version, beta, date, wheel, assets{platform: url}}], newest first."""
    out = []
    for r in raw:
        if r.get("draft"):
            continue
        assets = {a["name"]: a["browser_download_url"] for a in r.get("assets", [])}
        wheel = next((u for n, u in assets.items() if n.endswith(".whl")), "")
        apps = {}
        for plat in PLATFORMS:
            hit = next((u for n, u in assets.items() if n.startswith("IBlabSeq-") and
                        (n.endswith(f"-{plat}.zip") or n.endswith(f"-{plat}.tar.gz"))), "")
            if hit:
                apps[plat] = hit
        tag = r["tag_name"]
        out.append({"tag": tag, "version": tag.lstrip("v"), "beta": bool(r.get("prerelease")),
                    "date": (r.get("published_at") or "")[:10], "wheel": wheel, "apps": apps,
                    "page": r.get("html_url", "")})
    return out


def releases(refresh: bool = True) -> tuple[list[dict], str]:
    """Releases from GitHub (cached for offline starts). Returns (releases, note)."""
    cache = DIR / "releases.json"
    if refresh:
        try:
            raw = _get_json(f"https://api.github.com/repos/{REPO}/releases?per_page=30")
            rel = parse_releases(raw)
            DIR.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(rel))
            return rel, ""
        except Exception:  # noqa: BLE001 - offline: use what was seen last time
            pass
    try:
        return json.loads(cache.read_text()), "Offline: showing the versions seen last time."
    except Exception:  # noqa: BLE001
        return [], "Offline and no versions seen yet."


def choices(rel: list[dict], dev_ref: str) -> list[dict]:
    """Version choices: latest first (stable before beta), then every release, then the development version."""
    stable = [r for r in rel if not r["beta"]]
    latest = (stable or rel or [None])[0]
    out = []
    if latest:
        out.append({**latest, "id": "latest", "label": f"Latest ({latest['tag']})"})
    for r in rel:
        out.append({**r, "id": r["tag"], "label": r["tag"] + (" beta" if r["beta"] else "")
                    + (f" · {r['date']}" if r["date"] else "")})
    out.append({"id": "dev", "tag": dev_ref, "version": "dev", "beta": True, "wheel": "", "apps": {}, "page": "",
                "label": f"Development version ({dev_ref})", "date": ""})
    return out


def source_for(choice: dict) -> str:
    """What uv installs: the release wheel when there is one, else the git tag / branch."""
    if os.environ.get("LABSEQ_LAUNCHER_SOURCE"):  # testing: a local wheel or folder
        return os.environ["LABSEQ_LAUNCHER_SOURCE"]
    if choice.get("wheel"):
        return choice["wheel"]
    return f"git+https://github.com/{REPO}@{choice['tag']}"


def load_sizes(ref: str) -> dict:
    try:
        return _get_json(f"https://raw.githubusercontent.com/{REPO}/{ref}/packaging/launcher/sizes.json", 5)
    except Exception:  # noqa: BLE001
        local = HERE / "sizes.json"
        try:
            return json.loads(local.read_text())
        except Exception:  # noqa: BLE001
            return SIZES


def texts(sizes: dict) -> dict:
    """Modules, coming modules and add-ons as the chosen version describes them (older versions: the texts above)."""
    t = sizes.get("texts") or {}
    mods = [(m["id"], m["name"], m["desc"]) for m in t.get("modules", [])] or MODULES
    coming = [(c["name"], c["desc"]) for c in t.get("coming", [])] if "coming" in t else COMING
    adds = [{"id": a["id"], "name": a["name"], "desc": a["desc"], "available": bool(a.get("available")), "note": a.get("note", "")}
            for a in t.get("addons", [])] if "addons" in t else [{"id": a, "name": n, "desc": d, "available": ok, "note": ""}
                                                                  for a, n, d, ok in ADDONS]
    return {"modules": mods, "coming": coming, "addons": adds}


def download_plan(sizes: dict, examples: bool, addons: list[str], cached: bool) -> dict:
    mods = [{"id": k, "name": n, "desc": d, "mb": float(sizes.get("modules", {}).get(k, 0))} for k, n, d in texts(sizes)["modules"]]
    core = float(sizes.get("core_mb", 0)) + float(sizes.get("python_mb", 0))
    ex = float(sizes.get("examples_mb", 0)) if examples else 0.0
    total = 0.0 if cached else core + sum(m["mb"] for m in mods)
    total += ex if not cached or examples else 0.0
    return {"core_mb": round(core, 1), "modules": mods, "examples_mb": round(float(sizes.get("examples_mb", 0)), 1),
            "total_mb": round(total, 1), "cached": cached}


# ----------------------------------------------------------------------------- starting IBlabSeq

def find_uv() -> str | None:
    for c in (os.environ.get("UV"), shutil.which("uv"), str(Path.home() / ".local" / "bin" / "uv"),
              str(Path.home() / ".cargo" / "bin" / "uv"), str(Path.home() / ".local" / "bin" / "uv.exe")):
        if c and Path(c).exists():
            return c
    return None


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def app_running() -> str:
    try:
        info = json.loads((HOME / "running.json").read_text())
        url = f"http://localhost:{int(info['port'])}"
        with urllib.request.urlopen(url + "/_stcore/health", timeout=1.5) as r:  # noqa: S310
            return url if r.status == 200 else ""
    except Exception:  # noqa: BLE001
        return ""


def quit_running_app(timeout: float = 15.0) -> bool:
    """End the IBlabSeq that is running (pid from ~/.labseq/running.json). True once it no longer answers."""
    try:
        info = json.loads((HOME / "running.json").read_text())
        pid = int(info["pid"])
    except Exception:  # noqa: BLE001
        return not app_running()
    try:
        if sys.platform.startswith("win"):
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=15,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            import signal

            os.kill(pid, signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        pass
    end = time.time() + timeout
    while time.time() < end:
        if not app_running():
            break
        time.sleep(0.3)
    else:
        if not sys.platform.startswith("win"):
            try:
                import signal

                os.kill(pid, signal.SIGKILL)
                time.sleep(0.5)
            except OSError:
                pass
    try:
        (HOME / "running.json").unlink()
    except OSError:
        pass
    return not app_running()


class Run:
    """One start of IBlabSeq through uv, with progress read from uv's output."""

    PHASES = ["Getting Python", "Fetching IBlabSeq", "Downloading libraries", "Installing", "Starting IBlabSeq"]

    def __init__(self, choice: dict, examples: bool, expected_mb: float) -> None:
        self.choice, self.examples, self.expected = choice, examples, max(expected_mb, 1.0)
        self.phase = 0
        self.detail = ""
        self.done_mb = 0.0
        self.pending: dict[str, float] = {}
        self.error = ""
        self.loading_url = ""
        self.proc: subprocess.Popen | None = None
        self.log: list[str] = []
        self.started = time.time()

    def frac(self) -> float:
        base = [0.0, 0.08, 0.15, 0.85, 0.93][self.phase]
        if self.phase == 2:
            base += 0.70 * min(1.0, self.done_mb / self.expected)
        return min(base, 0.99)

    def feed(self, line: str) -> None:
        """Read one line of ``uv -v`` output."""
        line = line.rstrip()
        if not line or line.startswith("DEBUG"):
            return
        self.log = (self.log + [line])[-40:]
        low = line.lower()
        m = re.match(r"\s*Downloading (\S+) \(([\d.]+)\s*([KMG]i?B)\)", line)
        if m:
            name, num, unit = m.group(1), float(m.group(2)), m.group(3)[0]
            mb = num * {"K": 1 / 1024, "M": 1, "G": 1024}[unit]
            if name.startswith("cpython"):
                self.phase, self.detail = 0, f"Python {PYTHON} ({mb:.0f} MB)"
            else:
                self.phase = max(self.phase, 2)
                self.pending[name] = mb
                self.detail = f"{name} ({mb:.0f} MB)"
            return
        m = re.match(r"\s*Downloaded (\S+)", line)
        if m:
            self.done_mb += self.pending.pop(m.group(1), 0.0)
            return
        if low.startswith(("updating https://", "updated https://")) or "fetching" in low:
            self.phase, self.detail = max(self.phase, 1), "from GitHub"
        elif low.startswith("resolved"):
            self.phase, self.detail = max(self.phase, 2), line
        elif low.startswith("prepared") or low.startswith("installed"):
            self.phase, self.detail = max(self.phase, 3), line
        elif "iblabseq" in low and "starting" in low:
            self.phase, self.detail = 4, ""

    def start(self, uv: str) -> None:
        port = free_port()
        self.loading_port = port
        ref = self.choice["tag"]
        env = dict(os.environ, LABSEQ_NO_OPEN="1", LABSEQ_LOADING_PORT=str(port), LABSEQ_SOURCE_REF=ref,
                   PYTHONUNBUFFERED="1")
        if self.examples:
            env["LABSEQ_FETCH_EXAMPLES"] = "1"
        cmd = [uv, "tool", "run", "-v", "--python", PYTHON, "--from", source_for(self.choice), "iblabseq"]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
                                     encoding="utf-8", errors="replace", creationflags=flags)
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._watch, daemon=True).start()

    def _read(self) -> None:
        logf = None
        try:
            DIR.mkdir(parents=True, exist_ok=True)
            logf = open(DIR / "last_start.log", "w", encoding="utf-8")  # noqa: SIM115
        except OSError:
            pass
        for line in self.proc.stdout:
            if logf:
                logf.write(line)
                logf.flush()
            if "is starting at http" in line:
                self.phase, self.detail = 4, ""
            self.feed(line)
        code = self.proc.wait()
        if not self.loading_url and app_running():  # another copy was already open: it was shown instead
            self.loading_url = app_running()
            return
        if code and not self.loading_url:
            self.error = (f"IBlabSeq stopped (exit code {code}). Details: {DIR / 'last_start.log'}\n\n"
                          + "\n".join(self.log[-8:]))

    def _watch(self) -> None:
        """Hand over to IBlabSeq's own loading page once it answers."""
        url = f"http://127.0.0.1:{self.loading_port}"
        while self.proc and self.proc.poll() is None and not self.loading_url:
            try:
                with urllib.request.urlopen(url + "/status", timeout=1) as r:  # noqa: S310
                    if r.status == 200:
                        self.loading_url = url
                        return
            except Exception:  # noqa: BLE001
                pass
            if self.phase == 4 and time.time() - self.started > 15 and not self.loading_url:
                # an older version without the loading page opens its own browser tab
                self.detail = "IBlabSeq opens in your browser…"
                running = app_running()
                if running:
                    self.loading_url = running
                    return
            time.sleep(0.4)

    def status(self) -> dict:
        return {"phase": self.phase, "phases": self.PHASES, "frac": round(self.frac(), 3), "detail": self.detail,
                "error": self.error, "loading_url": self.loading_url, "elapsed": round(time.time() - self.started),
                "mb": round(self.done_mb, 1), "expected_mb": round(self.expected, 1), "log": self.log[-6:]}


# ----------------------------------------------------------------------------- the window

class Launcher:
    def __init__(self) -> None:
        self.cfg = load_config()
        self.dev_ref = os.environ.get("LABSEQ_REF") or self.cfg.get("dev_ref") or "main"
        self.rel, self.note = releases()
        self.run: Run | None = None
        self.last_ping = time.time()
        self.sizes: dict[str, dict] = {}

    def choice(self, cid: str | None = None) -> dict:
        ch = choices(self.rel, self.dev_ref)
        cid = cid or self.cfg.get("pinned") or ("latest" if len(ch) > 1 else "dev")
        return next((c for c in ch if c["id"] == cid), ch[0])

    def state(self) -> dict:
        ch = choices(self.rel, self.dev_ref)
        cur = self.choice()
        ref = cur["tag"]
        if ref not in self.sizes:
            self.sizes[ref] = load_sizes(ref)
        examples = bool(self.cfg.get("examples", True))
        cached = source_for(cur) in self.cfg.get("installed", []) and cur["id"] != "dev"
        plat = this_platform()
        latest = ch[0] if ch and ch[0]["id"] == "latest" else None
        offline = {p: cur["apps"].get(p, "") for p in PLATFORMS}
        rel_page = cur.get("page") or f"https://github.com/{REPO}/releases"
        return {"versions": [{"id": c["id"], "label": c["label"]} for c in ch], "selected": cur["id"],
                "version": cur["tag"], "pinned": cur["id"] not in ("latest",) and latest is not None
                and cur["tag"] != latest["tag"], "is_latest": cur["id"] == "latest", "note": self.note,
                "plan": download_plan(self.sizes[ref], examples, self.cfg.get("addons", []), cached),
                "examples": examples, "addons": [dict(a, on=a["id"] in self.cfg.get("addons", [])) for a in texts(self.sizes[ref])["addons"]],
                "platform": plat, "platform_label": PLATFORMS[plat], "platforms": PLATFORMS, "offline": offline,
                "release_page": rel_page, "coming": texts(self.sizes[ref])["coming"], "running": app_running(), "uv": bool(find_uv()),
                "launcher_version": LAUNCHER_VERSION}

    def set(self, data: dict) -> None:
        if "version" in data:
            v = data["version"]
            self.cfg["pinned"] = None if v == "latest" else v
        if "examples" in data:
            self.cfg["examples"] = bool(data["examples"])
        if "addons" in data:
            ok = {a["id"] for t in self.sizes.values() for a in texts(t)["addons"] if a["available"]} or {x[0] for x in ADDONS if x[3]}
            self.cfg["addons"] = [a for a in data["addons"] if a in ok]
        save_config(self.cfg)

    def start(self) -> dict:
        uv = find_uv()
        if not uv:
            return {"error": "uv is not installed. Run the IBlabSeq install command again (see README)."}
        if self.run and self.run.proc and self.run.proc.poll() is None:
            return {"ok": True}
        cur = self.choice()
        plan = self.state()["plan"]
        self.run = Run(cur, bool(self.cfg.get("examples", True)), plan["total_mb"] or 1)
        self.run.start(uv)
        threading.Thread(target=self._remember, args=(source_for(cur),), daemon=True).start()
        return {"ok": True}

    def _remember(self, src: str) -> None:
        while self.run and not self.run.loading_url and not self.run.error:
            time.sleep(1)
        if self.run and self.run.loading_url:
            inst = [s for s in self.cfg.get("installed", []) if s != src] + [src]
            self.cfg["installed"] = inst[-20:]
            save_config(self.cfg)


def page() -> str:
    icon = ""
    for p in (HERE / "logo_icon.svg", DIR / "logo_icon.svg"):
        if p.exists():
            icon = p.read_text(encoding="utf-8")
            break
    return PAGE.replace("{ICON}", icon).replace("{YELLOW}", YELLOW)


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>IBlabSeq Launcher</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}html,body{margin:0;background:#1c1c1e;color:#ededed;
font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;font-size:14px}
.wrap{max-width:470px;margin:0 auto;padding:22px 18px 26px}
.head{display:flex;align-items:center;gap:12px;margin-bottom:18px}
.head svg{width:46px;height:46px;flex:none}
.name{font-size:26px;font-weight:700;letter-spacing:.3px}
.name .y{color:{YELLOW}}.name .g{color:#9a9a9a}
.ver{margin-left:auto;text-align:right}
select{background:#2a2a2c;color:#ededed;border:1px solid #3d3d40;border-radius:7px;padding:6px 8px;font-size:13px;
max-width:210px}
.pill{display:inline-block;margin-top:5px;font-size:11px;padding:2px 8px;border-radius:10px}
.pill.ok{background:#22351f;color:#9fd88f}.pill.pin{background:#3d3214;color:{YELLOW}}
.box{background:#252527;border:1px solid #333336;border-radius:10px;padding:10px 14px;margin-bottom:12px}
.box h3{margin:2px 0 6px;font-size:12px;text-transform:uppercase;letter-spacing:.8px;color:#a0a0a0;font-weight:600}
.row{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:7px 0;border-top:1px solid #2f2f32}
.row:first-of-type{border-top:none}.row .t{font-weight:600}.row .d{color:#9a9a9a;font-size:12px;margin-top:1px}
.mb{color:#cfcfcf;white-space:nowrap;font-variant-numeric:tabular-nums}
.sw{position:relative;width:38px;height:22px;flex:none}.sw input{display:none}
.sw span{position:absolute;inset:0;background:#3d3d40;border-radius:11px;cursor:pointer;transition:.2s}
.sw span:before{content:"";position:absolute;width:16px;height:16px;left:3px;top:3px;background:#ededed;border-radius:50%;transition:.2s}
.sw input:checked+span{background:{YELLOW}}.sw input:checked+span:before{transform:translateX(16px);background:#1c1c1e}
.sw input:disabled+span{opacity:.35;cursor:default}
.total{display:flex;justify-content:space-between;font-size:15px;margin:14px 2px 12px}
.total b{color:#fff}
.start{display:block;width:100%;border:none;border-radius:9px;background:{YELLOW};color:#1c1c1e;font-size:17px;
font-weight:700;padding:14px;cursor:pointer}
.start:hover{filter:brightness(1.06)}.start:disabled{opacity:.6;cursor:default}
.dl{display:block;text-align:center;margin:14px 0 6px;color:{YELLOW};text-decoration:none;font-size:14px}
.dl:hover{text-decoration:underline}.dl.off{color:#777;pointer-events:none}
.other{text-align:center;color:#9a9a9a;font-size:12px;margin-top:10px}
.oss{display:flex;justify-content:center;gap:10px;margin-top:7px}
.os{display:flex;align-items:center;gap:6px;background:none;border:1px solid #3d3d40;color:#d6d6d6;border-radius:7px;
padding:6px 10px;font-size:12px;cursor:pointer;text-decoration:none}
.os:hover{border-color:#77777c}.os svg{width:15px;height:15px;fill:none;stroke:currentColor;stroke-width:1.6}
.os.off{opacity:.35;pointer-events:none}
.note{color:#a0a0a0;font-size:12px;text-align:center;margin:8px 0}
.running{background:#22351f;border:1px solid #33502c;color:#cfe8c5;border-radius:9px;padding:10px 12px;margin-bottom:12px;
display:flex;justify-content:space-between;align-items:center}.running a{color:{YELLOW};font-weight:600}
.racts{display:flex;gap:8px;align-items:center}.racts button{background:none;border:1px solid #4d6a45;color:#cfe8c5;
border-radius:6px;padding:3px 9px;font-size:12px;cursor:pointer}.racts button:hover{border-color:#8fbf80}
#prog{display:none}.bar{height:10px;border-radius:5px;background:#333336;overflow:hidden;margin-top:18px}
.fill{height:10px;width:0;background:{YELLOW};border-radius:5px;transition:width .35s}
.prow{display:flex;justify-content:space-between;margin:8px 2px 2px;color:#cfcfcf;font-size:13px}
.pdet{color:#8d8d8d;font-size:12px;min-height:16px;margin:0 2px 16px}
ul{list-style:none;padding:0;margin:0}li{margin:7px 0;color:#7c7c7c}li .m{display:inline-block;width:22px}
li.done{color:#cfcfcf}li.done .m{color:{YELLOW}}li.now{color:#fff;font-weight:600}
li.now .m:after{content:"";display:inline-block;width:9px;height:9px;border-radius:50%;background:{YELLOW};animation:p 1s infinite}
@keyframes p{0%,100%{opacity:.3}50%{opacity:1}}
.err{white-space:pre-wrap;background:#3a1f1f;color:#ffb4b4;border-radius:8px;padding:10px;font-size:12px;margin-top:14px;display:none}
</style></head><body><div class="wrap">
<div class="head">{ICON}<div class="name"><span class="y">IB</span><span class="g">lab</span><span class="y">Seq</span></div>
<div class="ver"><select id="ver" aria-label="Version"></select><br><span id="pill" class="pill"></span></div></div>
<div id="cfg">
<div id="running" class="running" style="display:none"><span>IBlabSeq is already running.</span>
<span class="racts"><a id="runlink" href="#">Open</a><button id="rrestart">Restart</button><button id="rquit">Quit</button></span></div>
<div class="box"><h3>Included</h3><div id="mods"></div>
<div class="row"><div><div class="t">Include example data</div><div class="d">Mouse RNA-seq, ATAC-seq, H3K27ac and DNA methylation examples</div></div>
<div style="display:flex;align-items:center;gap:10px"><span class="mb" id="exmb"></span>
<label class="sw"><input type="checkbox" id="ex"><span></span></label></div></div></div>
<div class="box"><h3>Optional add-ons</h3><div id="addons"></div></div>
<div class="total"><span id="totlab">Total download</span><b id="total"></b></div>
<button class="start" id="start">Start IBlabSeq</button>
<a class="dl" id="dl" href="#" target="_blank" rel="noopener"></a>
<div class="other">Other systems</div><div class="oss" id="oss"></div>
<div class="note" id="note"></div>
</div>
<div id="prog"><div class="bar"><div class="fill" id="fill"></div></div>
<div class="prow"><span id="pcur"></span><span id="ppct">0%</span></div><div class="pdet" id="pdet"></div>
<ul id="psteps"></ul><div class="err" id="perr"></div></div>
</div><script>
const ICONS={"macos-intel":'<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="12" rx="2"/><path d="M1 19h22"/></svg>',
"windows-x64":'<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="1.5"/><path d="M3 12h18M12 4v16"/></svg>',
"linux-x64":'<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 9l3 3-3 3M12 15h5"/></svg>',
"macos-arm64":'<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="12" rx="2"/><path d="M1 19h22"/></svg>'};
let S=null;const $=id=>document.getElementById(id);
function mb(x){return x>=1000?(x/1000).toFixed(1)+' GB':Math.round(x)+' MB'}
async function post(u,b){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});return r.json()}
async function load(){S=await (await fetch('/state')).json();draw()}
function draw(){
 const v=$('ver');v.innerHTML=S.versions.map(x=>'<option value="'+x.id+'"'+(x.id===S.selected?' selected':'')+'>'+x.label+'</option>').join('');
 const p=$('pill');p.className='pill '+(S.pinned?'pin':'ok');p.textContent=S.pinned?'pinned':(S.is_latest?'up to date':'development');
 const P=S.plan;
 $('mods').innerHTML='<div class="row"><div><div class="t">IBlabSeq core</div><div class="d">Python '+'3.13, app, plots, reports</div></div><span class="mb">'+mb(P.core_mb)+'</span></div>'+
  P.modules.map(m=>'<div class="row"><div><div class="t">'+m.name+'</div><div class="d">'+m.desc+'</div></div><span class="mb">'+(m.mb<1?'< 1 MB':mb(m.mb))+'</span></div>').join('')+
  S.coming.map(c=>'<div class="row" style="opacity:.45"><div><div class="t">'+c[0]+'</div><div class="d">'+c[1]+'</div></div><span class="mb">coming later</span></div>').join('');
 $('ex').checked=S.examples;$('exmb').textContent='+'+mb(P.examples_mb);
 $('addons').innerHTML=S.addons.map(a=>'<div class="row"><div><div class="t">'+a.name+'</div><div class="d">'+a.desc+(a.available?'':' · '+(a.note||'coming later'))+'</div></div>'+(a.note?'':'<label class="sw"><input type="checkbox" data-a="'+a.id+'"'+(a.on?' checked':'')+(a.available?'':' disabled')+'><span></span></label>')+'</div>').join('');
 if(P.cached){$('totlab').textContent='Core already installed';
  $('total').textContent=S.examples&&P.total_mb?mb(P.total_mb)+' to download (examples)':'nothing to download'}
 else{$('totlab').textContent='Total download';$('total').textContent='≈ '+mb(P.total_mb)}
 const vt=S.selected==='dev'?'(development)':S.version;
 $('start').textContent='Start IBlabSeq '+vt;
 const own=S.offline[S.platform];const vl=S.is_latest?'latest':vt;
 const dl=$('dl');dl.textContent='⬇ Download offline app '+vl+' ('+S.platform_label+')';dl.href=own||S.release_page;dl.className='dl'+(own?'':' off');
 if(!own)dl.textContent+=' · not available for this version';
 $('oss').innerHTML=Object.keys(S.platforms).filter(k=>k!==S.platform).map(k=>'<a class="os'+(S.offline[k]?'':' off')+'" href="'+(S.offline[k]||'#')+'" target="_blank" rel="noopener" title="Download the offline app '+vl+' for '+S.platforms[k]+'">'+ICONS[k]+S.platforms[k]+'</a>').join('');
 $('note').textContent=(S.note||'')+(S.uv?'':' uv is missing: run the install command again.');
 $('running').style.display=S.running?'flex':'none';$('runlink').href=S.running||'#';
}
document.addEventListener('change',async e=>{
 if(e.target.id==='ver'){await post('/config',{version:e.target.value})}
 else if(e.target.id==='ex'){await post('/config',{examples:e.target.checked})}
 else if(e.target.dataset.a){const on=[...document.querySelectorAll('[data-a]')].filter(x=>x.checked).map(x=>x.dataset.a);await post('/config',{addons:on})}
 load()});
$('start').onclick=async()=>{$('start').disabled=true;const r=await post('/start');
 if(r.error){$('note').textContent=r.error;$('start').disabled=false;return}
 $('cfg').style.display='none';$('ver').disabled=true;$('prog').style.display='block';poll()};
async function poll(){
 try{const s=await (await fetch('/progress')).json();
  $('fill').style.width=(100*s.frac).toFixed(1)+'%';$('ppct').textContent=Math.round(100*s.frac)+'%';
  $('pcur').textContent=s.phases[s.phase]||'';
  $('pdet').textContent=(s.detail||'')+(s.phase===2&&s.expected_mb>1?'  ·  '+mb(s.mb)+' of ≈ '+mb(s.expected_mb):'');
  $('psteps').innerHTML=s.phases.map((n,i)=>'<li class="'+(i<s.phase?'done':i===s.phase?'now':'todo')+'"><span class="m">'+(i<s.phase?'✓':i===s.phase?'':'○')+'</span>'+n+'</li>').join('');
  if(s.error){const e=$('perr');e.style.display='block';e.textContent=s.error;return}
  if(s.loading_url){handover(s.loading_url);return}
 }catch(e){}
 setTimeout(poll,400)}
async function handover(url){
 // IBlabSeq gets its own maximised window; this small one closes (or shows it, without such a browser)
 let r={};try{r=await post('/open_app',{url:url})}catch(e){}
 if(r.opened){window.close();setTimeout(()=>location.replace(url),1500)}else{location.replace(url)}}
$('runlink').onclick=e=>{e.preventDefault();if(S&&S.running)handover(S.running)};
$('rquit').onclick=async()=>{$('rquit').disabled=true;$('rquit').textContent='Quitting…';await post('/quit_app');load()};
$('rrestart').onclick=async()=>{$('rrestart').textContent='Restarting…';$('rrestart').disabled=true;
 $('cfg').style.display='none';$('ver').disabled=true;$('prog').style.display='block';
 const r=await post('/restart_app');if(r.error){$('perr').style.display='block';$('perr').textContent=r.error;return}poll()};
setInterval(()=>fetch('/ping').catch(()=>{}),3000);
load();
</script></body></html>"""


def serve(lau: Launcher, port: int = 0):
    class H(BaseHTTPRequestHandler):
        def _send(self, data, ctype="application/json"):
            body = data if isinstance(data, bytes) else (data.encode() if isinstance(data, str)
                                                         else json.dumps(data).encode())
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            lau.last_ping = time.time()
            if self.path in ("/", "/index.html"):
                self._send(page(), "text/html; charset=utf-8")
            elif self.path == "/state":
                self._send(lau.state())
            elif self.path == "/progress":
                self._send(lau.run.status() if lau.run else {"error": "not started"})
            elif self.path == "/ping":
                self._send({"ok": True})
            else:
                self.send_error(404)

        def do_POST(self):  # noqa: N802
            lau.last_ping = time.time()
            n = int(self.headers.get("Content-Length") or 0)
            data = json.loads(self.rfile.read(n) or b"{}") if n else {}
            if self.path == "/config":
                lau.set(data)
                self._send({"ok": True})
            elif self.path == "/start":
                self._send(lau.start())
            elif self.path == "/quit_app":
                self._send({"ok": quit_running_app()})
            elif self.path == "/restart_app":
                ok = quit_running_app()
                if ok and lau.run and lau.run.proc:  # started by this launcher: let uv finish before starting again
                    try:
                        lau.run.proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        lau.run.proc.kill()
                self._send(lau.start() if ok else {"error": "IBlabSeq did not stop; close it and try again."})
            elif self.path == "/open_app":
                self._send({"opened": open_window(str(data.get("url", "")), app=True)})
            else:
                self.send_error(404)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _app_browser() -> list[str] | None:
    """Chrome / Edge / Chromium for a small app window (no tabs or address bar), if installed."""
    if sys.platform == "darwin":
        for app in ("Google Chrome", "Microsoft Edge", "Chromium", "Brave Browser"):
            if Path(f"/Applications/{app}.app").exists():
                return ["open", "-na", app, "--args"]
        return None
    if sys.platform.startswith("win"):
        for base in (os.environ.get("PROGRAMFILES", ""), os.environ.get("PROGRAMFILES(X86)", ""),
                     os.environ.get("LOCALAPPDATA", "")):
            for rel in (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe"):
                p = Path(base) / rel
                if base and p.exists():
                    return [str(p)]
        return None
    for exe in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge", "brave-browser"):
        p = shutil.which(exe)
        if p:
            return [p]
    return None


def open_window(url: str, app: bool = False) -> bool:
    """Open ``url`` in a window without tabs or address bar: the small launcher window, or (``app``) IBlabSeq
    itself, maximised. False when no such browser is installed and a normal browser tab was used (or nothing)."""
    if os.environ.get("LABSEQ_NO_OPEN") or not url.startswith("http://127.0.0.1:") and \
            not url.startswith("http://localhost:"):
        return False
    if app and sys.platform == "darwin":  # IBlabSeq 0.6+ opens its own window (Dock and Cmd-Tab icon)
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/open-window", timeout=15) as r:  # noqa: S310
                if json.load(r).get("opened"):
                    return True
        except Exception:  # noqa: BLE001 - older versions: a browser app window as before
            pass
    browser = _app_browser()
    if browser:
        size = ["--start-maximized", "--window-position=0,0", "--window-size=3840,2160"] if app else \
            ["--window-size=520,860"]
        try:
            subprocess.Popen([*browser, f"--app={url}", *size], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return True
        except OSError:
            pass
    if not app:
        webbrowser.open(url)
    return False


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    running = DIR / "running.json"
    try:  # one launcher at a time: show the open one
        info = json.loads(running.read_text())
        with urllib.request.urlopen(info["url"] + "/ping", timeout=1) as r:  # noqa: S310
            if r.status == 200:
                open_window(info["url"])
                return
    except Exception:  # noqa: BLE001
        pass
    lau = Launcher()
    if os.environ.get("LABSEQ_REF"):  # the install command chose the development branch: remember it
        lau.cfg["dev_ref"] = os.environ["LABSEQ_REF"]
        save_config(lau.cfg)
    _srv, url = serve(lau, int(os.environ.get("LABSEQ_LAUNCHER_PORT", "0")))
    running.write_text(json.dumps({"url": url, "pid": os.getpid()}))
    print(f"IBlabSeq Launcher: {url}")
    open_window(url)
    # quit when the window has been closed before starting, or when IBlabSeq itself has stopped
    # quit when no launcher window is open and IBlabSeq (if started here) has stopped
    while True:
        time.sleep(2)
        run = lau.run
        if run is not None and run.proc is not None and run.proc.poll() is not None and not run.error:
            lau.run = None  # IBlabSeq has ended (Quit): an open launcher window can start it again
        if lau.run is None or lau.run.error:
            if time.time() - lau.last_ping > 30:
                break
    try:
        running.unlink()
    except OSError:
        pass


if __name__ == "__main__":
    main()
