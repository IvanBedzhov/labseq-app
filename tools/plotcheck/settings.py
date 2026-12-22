"""Change every setting of every page, one at a time, and see that the page still works and that its plots, tables or
texts change (a setting without an effect is either broken or needs a word about when it applies).

    LABSEQ_HOME=$(mktemp -d) PLOTCHECK_ONLY="^rna/" python tools/plotcheck/settings.py OUT_DIR

Writes ``settings.jsonl`` (one line per setting: error / no effect / ok) and prints the ones to look at. Pages with a
run button are run again when the new value changed nothing by itself. Slow (about a second or two per setting).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collect as K  # noqa: E402

from labseq import ui  # noqa: E402
from labseq.app import modules  # noqa: E402

HEAD = K.HEAD[: K.HEAD.index("def export(")] + '''
def rec(ws, key, fig, static=None, section="", title="", caption="", select=False, kind=None):
    ev = ui._plotcheck_orig(ws, key, fig, static, section, title, caption, select, kind)
    if hasattr(fig, "to_json"):
        ui._sweep[key] = fig.to_json()
    return ev
ui.figure = rec
''' + K.HEAD[K.HEAD.index('ws = workspace(); ws.assay'):]
OPTIONS: dict[str, list] = {}  # key -> the real option values (AppTest only knows their labels)


def _record_options() -> None:
    import streamlit as st
    from streamlit.delta_generator import DeltaGenerator as DG

    for name in ("selectbox", "radio", "select_slider", "segmented_control", "pills", "multiselect"):
        def wrap(f):
            def g(*a, **k):
                opts = k.get("options", next((x for x in a[1:] if isinstance(x, (list, tuple, range)) or hasattr(x, "tolist")
                                              or type(x).__name__.startswith("dict")), None))
                if k.get("key") and opts is not None:
                    OPTIONS[k["key"]] = list(opts)
                return f(*a, **k)
            return g
        setattr(DG, name, wrap(getattr(DG, name)))
        plain = getattr(st, name)
        setattr(st, name, lambda *a, _f=wrap(lambda _s, *a, _p=plain, **k: _p(*a, **k)), **k: _f(None, *a, **k))


RUN = re.compile(r"^(Run\b.*|Find .*|Combine|Compute.*|Calculate.*|Build.*|Test .*|Score.*|Compare$|Count.*|Search.*)", re.I)
# ap_: the "Appearance" panel is the same code for every plot; SWEEP_LOOKS=1 tries it too
SKIP = re.compile(r"(" + ("" if os.environ.get("SWEEP_LOOKS") else "^ap_|") + r"_dl_|download|_save|_path|_folder|_name$|_title$|_src$|_file)")
OUT = K.OUT / "settings.jsonl"
KEYS = re.compile(os.environ.get("SWEEP_KEYS", ""))  # try only the settings whose key matches
MAX_S = float(os.environ.get("SWEEP_MAX_S", "300"))  # per page


def look(at) -> tuple[str, str]:
    """What the page shows (plots, tables, texts), as a hash; and an error if there is one."""
    h = hashlib.sha1()
    for k in sorted(ui._sweep):
        h.update(k.encode() + re.sub(r'"uid":"[^"]*"', "", ui._sweep[k]).encode())
    for d in at.dataframe:
        try:
            h.update(d.value.to_csv().encode())
        except Exception:  # noqa: BLE001 - styled tables
            h.update(repr(d.value).encode())
    for t in [*at.markdown, *at.caption, *at.metric, *at.info, *at.warning, *at.success]:
        h.update(str(getattr(t, "value", "")).encode())
    err = [e.value for e in at.exception] + [e.value for e in at.error]
    return h.hexdigest(), " | ".join(map(str, err))[:300]


def other(w):
    """Another allowed value of a widget (None: nothing to try)."""
    kind, v = w.type, w.value
    if kind in ("checkbox", "toggle"):
        return [not v]
    if kind in ("selectbox", "radio", "select_slider", "button_group"):
        many = isinstance(v, (list, tuple))  # pills / segmented control with several choices, a range slider
        rest = [o for o in OPTIONS.get(w.key, []) if o != v and not (many and o in v)]
        if kind == "select_slider":
            return [] if many else rest[-1:] + rest[:1]
        return [[o] for o in rest] if many else rest
    if kind == "multiselect":
        opts, v = OPTIONS.get(w.key, []), list(v)
        return [v[:-1]] if len(v) > 1 else [opts[: min(len(opts), 3)]] if opts and len(v) == 0 else []
    if kind == "number_input":
        lo, hi, st = w.min, w.max, w.step or 1
        big = v + st if v is not None else lo
        alt = [x for x in ((v or 0) * 2 or big, (v or 0) / 2, big, (v or 0) - st) if lo is None or x >= lo]
        alt = [x for x in alt if hi is None or x <= hi]
        return [type(v)(x) for x in alt if v is None or type(v)(x) != v][:2]
    if kind == "slider":
        lo, hi = w.min, w.max
        if isinstance(v, (list, tuple)):
            return [(v[0], type(v[1])(v[0] + (v[1] - v[0]) / 2))]
        return [x for x in (hi, lo) if x != v]
    return []


def widgets(at):
    for kind in ("selectbox", "radio", "select_slider", "multiselect", "number_input", "slider", "checkbox", "toggle",
                 "button_group"):
        try:
            yield from ((kind, w.key, w.label) for w in getattr(at, kind) if w.key and not getattr(w, "disabled", False))
        except (AttributeError, KeyError):
            continue


def find(at, kind, key):
    return next((w for w in getattr(at, kind) if w.key == key), None)


def run(at):
    ui._sweep = {}
    at.run()
    return at


def click(at):
    b = next((b for b in at.button if RUN.match(b.label or "") and not b.disabled), None)
    if b is None:
        return False
    ui._sweep = {}
    b.click().run()
    if not at.exception:
        run(at)
    return True


class Rows(list):
    """Each result is written at once, so a stopped run keeps what it has."""

    def append(self, r):
        super().append(r)
        with OUT.open("a") as f:
            f.write(json.dumps(r) + "\n")


def sweep(ws, mod: str, assay: str, name: str, before=None) -> list[dict]:
    at = K.page(ws, mod, assay)
    ui._sweep = {}
    run(at)
    if before:
        before(at)
    ran = click(at)
    run(at)
    out, seen, t0 = Rows(), set(), time.time()
    todo = list(widgets(at))
    while todo:
        kind, key, label = todo.pop(0)
        w = find(at, kind, key)
        if key in seen or w is None or SKIP.search(key) or not KEYS.search(key):
            continue
        seen.add(key)
        if time.time() - t0 > MAX_S:
            out.append(dict(page=name, key=key, label=label, result="not tried (time)"))
            continue
        was = w.value
        base, _ = look(at)
        try:
            alts = other(w)
        except Exception as e:  # noqa: BLE001
            out.append(dict(page=name, key=key, label=label, result="skipped", why=repr(e)[:100]))
            continue
        if not alts:
            continue
        res = None
        # up to 6 choices of a list; two values of a number
        for v in alts[:6]:
            try:
                w = find(at, kind, key)
                if w is None:
                    break
                w.set_value(v)
                run(at)
                now, err = look(at)
                if now == base and not err and ran and click(at):
                    now, err = look(at)
                r = "error" if err else "ok" if now != base else "no effect"
            except Exception as e:  # noqa: BLE001
                r, err = "error", repr(e)[:300]
            if r == "error":
                out.append(dict(page=name, key=key, label=label, value=str(v), result=r, why=err))
            elif res != "ok":
                res = r
            if r != "error" and kind not in ("selectbox", "radio", "button_group") and r == "ok":
                break
            for new in widgets(at):  # settings that only exist with this choice
                if new[1] not in seen and new not in todo and len(todo) < 200:
                    todo.append(new)
        if res:
            out.append(dict(page=name, key=key, label=label, value=str(alts[0])[:60], result=res))
        try:
            w = find(at, kind, key)
            if w is not None:
                w.set_value(was)
                run(at)
            if at.exception or w is None:
                raise RuntimeError
        except Exception:  # noqa: BLE001 - start the page again
            at = run(K.page(ws, mod, assay))
    return out


def main() -> None:
    K.HEAD = HEAD
    _record_options()
    ws, _ = K.setup()
    OUT.write_text("")
    for assay in ("rna", "chip", "atac", "meth", "scrna"):
        if assay != "rna" and not ws.datasets(assay):
            continue
        for m in modules():
            name = f"{assay}/{m.id}"
            if assay not in m.assays or m.id in K.SKIP or not re.search(K.ONLY, name):
                continue
            t = time.time()
            try:
                rows = sweep(ws, m.__module__.split(".")[-1], assay, name)
            except Exception as e:  # noqa: BLE001
                rows = [dict(page=name, key="", result="error", why=repr(e)[:300])]
            n = {k: sum(r["result"] == k for r in rows) for k in ("ok", "no effect", "error")}
            print(name, n, f"{time.time() - t:.0f}s", flush=True)
            for r in rows:
                if r["result"] in ("error", "no effect"):
                    print("   ", r["result"], r["key"], "|", r.get("label"), "=", r.get("value"), r.get("why", ""),
                          flush=True)


if __name__ == "__main__":
    main()
