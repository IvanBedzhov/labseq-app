"""Loading page shown while IBlabSeq starts: logo, name, version, a yellow progress bar with %, the current step
and the list of steps ticking off. Served by a tiny standard-library web server that is up within a second of a
double-click, long before the analysis libraries are loaded; the page moves on to the app once it answers."""

from __future__ import annotations

import html
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from labseq import __version__
from labseq.paths import package_dir

YELLOW = "#F5C518"
BG = "#1c1c1e"

# (name, share of the bar)
STEPS = [("Starting IBlabSeq", 0.05), ("Loading the web framework", 0.20), ("Loading the analysis libraries", 0.45),
         ("Starting the app server", 0.20), ("Opening the app", 0.10)]


class Startup:
    """Progress of the start, shared between the starting code and the loading page."""

    def __init__(self, steps=STEPS) -> None:
        self.steps = [s for s, _ in steps]
        self.weights = [w for _, w in steps]
        self.done = 0  # steps finished
        self.sub = 0.0  # progress inside the current step (0-1)
        self.detail = ""
        self.url = ""
        self.error = ""
        self.lock = threading.Lock()
        self.started = time.time()

    def finish(self, name: str, detail: str = "") -> None:
        """Step ``name`` is done (and every step before it)."""
        with self.lock:
            self.done = max(self.done, self.steps.index(name) + 1)
            self.sub = 0.0
            self.detail = detail

    def within(self, frac: float, detail: str = "") -> None:
        with self.lock:
            self.sub = max(0.0, min(0.99, frac))
            if detail:
                self.detail = detail

    def ready(self, url: str) -> None:
        with self.lock:
            self.done = len(self.steps)
            self.url = url

    def fail(self, message: str) -> None:
        with self.lock:
            self.error = message

    @property
    def frac(self) -> float:
        w = sum(self.weights)
        got = sum(self.weights[: self.done])
        if self.done < len(self.steps):
            got += self.weights[self.done] * self.sub
        return min(1.0, got / w)

    def status(self) -> dict:
        with self.lock:
            cur = self.steps[self.done] if self.done < len(self.steps) else "Ready"
            return {"frac": round(self.frac, 3), "current": cur, "detail": self.detail, "url": self.url,
                    "error": self.error, "elapsed": round(time.time() - self.started, 1),
                    "steps": [{"name": s, "state": "done" if i < self.done else "now" if i == self.done else "todo"}
                              for i, s in enumerate(self.steps)]}


def _wordmark() -> str:
    return (f'<span style="color:{YELLOW}">IB</span><span style="color:#9a9a9a">lab</span>'
            f'<span style="color:{YELLOW}">Seq</span>')


def page(version: str = __version__) -> str:
    try:
        icon = (package_dir() / "data" / "logo_icon.svg").read_text(encoding="utf-8")
    except OSError:
        icon = ""
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>IBlabSeq is starting…</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
html,body{{margin:0;height:100%;background:{BG};color:#ededed;font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}}
.wrap{{max-width:460px;margin:0 auto;padding-top:14vh;text-align:center}}
.icon svg{{width:96px;height:96px}}
h1{{font-size:44px;margin:14px 0 2px;letter-spacing:.5px;font-weight:700}}
.ver{{color:#a0a0a0;font-size:14px;margin-bottom:34px}}
.bar{{height:10px;border-radius:5px;background:#333336;overflow:hidden}}
.fill{{height:10px;width:0;background:{YELLOW};border-radius:5px;transition:width .35s ease}}
.row{{display:flex;justify-content:space-between;font-size:13px;color:#cfcfcf;margin:8px 2px 0}}
.detail{{font-size:12px;color:#8d8d8d;min-height:16px;text-align:left;margin:4px 2px 22px}}
ul{{list-style:none;padding:0;margin:0 auto;text-align:left;display:inline-block}}
li{{font-size:14px;margin:7px 0;color:#7c7c7c}}
li .m{{display:inline-block;width:22px}}
li.done{{color:#cfcfcf}} li.done .m{{color:{YELLOW}}}
li.now{{color:#ffffff;font-weight:600}}
li.now .m:after{{content:"";display:inline-block;width:9px;height:9px;border-radius:50%;background:{YELLOW};
  animation:p 1s ease-in-out infinite}}
@keyframes p{{0%,100%{{opacity:.3;transform:scale(.7)}}50%{{opacity:1;transform:scale(1.1)}}}}
.err{{display:none;margin-top:26px;padding:12px 14px;border-radius:8px;background:#3a1f1f;color:#ffb4b4;
  font-size:13px;text-align:left;white-space:pre-wrap}}
</style></head><body><div class="wrap">
<div class="icon">{icon}</div>
<h1>{_wordmark()}</h1>
<div class="ver">version {html.escape(version)}</div>
<div class="bar"><div class="fill" id="fill"></div></div>
<div class="row"><span id="cur">Starting IBlabSeq</span><span id="pct">0%</span></div>
<div class="detail" id="detail"></div>
<ul id="steps"></ul>
<div class="err" id="err"></div>
</div><script>
try{{if(window.outerWidth<screen.availWidth*0.8){{window.moveTo(0,0);window.resizeTo(screen.availWidth,screen.availHeight)}}}}catch(e){{}}
let shown=0;
function draw(s){{
  shown=Math.max(shown,s.frac);
  document.getElementById('fill').style.width=(100*shown).toFixed(1)+'%';
  document.getElementById('pct').textContent=Math.round(100*shown)+'%';
  document.getElementById('cur').textContent=s.current;
  document.getElementById('detail').textContent=s.detail||'';
  document.getElementById('steps').innerHTML=s.steps.map(x=>
    '<li class="'+x.state+'"><span class="m">'+(x.state==='done'?'✓':x.state==='now'?'':'○')+'</span>'+x.name+'</li>').join('');
  if(s.error){{const e=document.getElementById('err');e.style.display='block';e.textContent=s.error;}}
}}
async function poll(){{
  try{{
    const r=await fetch('/status',{{cache:'no-store'}});const s=await r.json();draw(s);
    if(s.url){{setTimeout(()=>location.replace(s.url),350);return}}
    if(s.error)return;
  }}catch(e){{}}
  setTimeout(poll,300);
}}
poll();
</script></body></html>"""


def serve(startup: Startup, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    """Start the loading page server on 127.0.0.1 (a free port when ``port`` is 0); returns (server, url)."""
    body = page().encode("utf-8")

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            if self.path.startswith("/status"):
                data, ctype = json.dumps(startup.status()).encode(), "application/json"
            elif self.path.startswith("/open-window"):  # the launcher asks for IBlabSeq's own window (macOS)
                from labseq import window

                host = self.headers.get("Host", "")
                ok = window.open_native(f"http://{host}/") if host.startswith("127.0.0.1:") else False
                data, ctype = json.dumps({"opened": ok}).encode(), "application/json"
            elif self.path in ("/", "/index.html"):
                data, ctype = body, "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):  # quiet
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def preload(startup: Startup) -> None:
    """Import what the app's first page needs, so the first view opens at once (runs in a thread)."""
    import importlib

    mods = ["numpy", "pandas", "scipy.stats", "matplotlib", "plotly.graph_objects", "labseq.plots",
            "labseq.static_plots", "labseq.app"]
    for i, m in enumerate(mods):
        startup.within(i / len(mods), m.split(".")[0])
        try:
            importlib.import_module(m)
        except Exception:  # noqa: BLE001 - the app shows its own error if something is really missing
            pass
    startup.finish("Loading the analysis libraries")
