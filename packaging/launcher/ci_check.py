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
    assert {m["id"] for m in st["plan"]["modules"]} == {"rna", "chromatin", "integrate"}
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


if __name__ == "__main__":
    main(sys.argv[1])
