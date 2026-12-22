"""CI: drive an installed IBlabSeq Launcher end to end (state -> start -> uv install -> loading page -> app).

python packaging/launcher/ci_check.py http://127.0.0.1:8811"""

import json
import sys
import time
import urllib.request


def get(url, data=None, timeout=10):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r) if "json" in r.headers.get("Content-Type", "") else r.read()


def wait(fn, what, limit):
    t = time.time()
    while time.time() - t < limit:
        try:
            v = fn()
            if v:
                return v
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1)
    raise SystemExit(f"FAIL: {what} not within {limit} s")


def main(base):
    page = wait(lambda: get(base + "/"), "launcher page", 300)
    assert b"IBlabSeq Launcher" in page and b"Start IBlabSeq" in page, "launcher page content"
    st = get(base + "/state")
    print("versions:", [v["label"] for v in st["versions"]], "| platform:", st["platform_label"])
    print("plan:", json.dumps(st["plan"]))
    assert st["uv"], "uv not found"
    assert {m["id"] for m in st["plan"]["modules"]} == {"rna", "chromatin", "methylation", "singlecell", "integrate"}
    get(base + "/config", {"examples": True})
    r = get(base + "/start", {})
    assert r.get("ok"), r
    last = None
    t0 = time.time()
    while True:
        s = get(base + "/progress")
        key = (s["phase"], s["detail"])
        if key != last:
            print(f"{time.time() - t0:6.0f} s  {s['frac']:.0%}  {s['phases'][s['phase']]}  {s['detail']}")
            last = key
        if s.get("error"):
            raise SystemExit("FAIL: " + s["error"])
        if s.get("loading_url"):
            break
        if time.time() - t0 > 1500:
            raise SystemExit("FAIL: launcher did not hand over to IBlabSeq")
        time.sleep(1)
    lurl = s["loading_url"]
    print("loading page:", lurl)
    app = wait(lambda: get(lurl + "/status").get("url"), "app ready on the loading page", 600)
    print("app:", app)
    assert get(app + "/_stcore/health") == b"ok"
    print(f"OK: launcher -> uv -> IBlabSeq in {time.time() - t0:.0f} s")
    # Restart and Quit from the launcher window ("IBlabSeq is already running" bar)
    assert get(base + "/state")["running"], "launcher does not see the running app"
    r = get(base + "/restart_app", {}, timeout=90)
    assert r.get("ok"), r
    wait(lambda: get(base + "/progress").get("loading_url"), "restarted app handed over", 600)
    wait(lambda: get(base + "/state")["running"], "restarted app answering", 600)
    print("OK: restart")
    assert get(base + "/quit_app", {}, timeout=60).get("ok"), "quit"
    assert not get(base + "/state")["running"], "app still running after Quit"
    time.sleep(5)
    assert get(base + "/ping").get("ok"), "launcher window should stay usable after Quit"
    print("OK: quit; launcher still open")


if __name__ == "__main__":
    main(sys.argv[1])
