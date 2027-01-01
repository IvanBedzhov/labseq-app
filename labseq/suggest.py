"""Suggestions while you type a gene: a list under an ordinary text box.

Streamlit's own search box draws every option and freezes the browser for half a minute with 50,000 genes. Here the names are sent to the
browser once per page, the search runs there, and only the first matches are drawn. The text box itself stays a normal ``st.text_input``: if the
list cannot be shown, everything can still be typed.

    st.text_input("Gene", key="my_gene")
    suggest.genes("my_gene", names)            # names: a Series, index = gene ID, values = gene name
    suggest.genes("my_list", names, many=True)  # several genes in one box: completes the last one
"""

from __future__ import annotations

import logging
import re

import pandas as pd
import streamlit as st

PREFIX = "genesuggest_"  # the key of the invisible element that carries the names; hidden by the style in ui.tab_css
SHOWN = 40

JS = r"""
const SHOWN = LIMIT;
function setup() {
  const W = window.__iblabGenes = { boxes: {}, open: null };
  const el = document.createElement('div');
  el.id = 'iblab-genes'; el.setAttribute('role', 'listbox');
  el.style.cssText = 'position:fixed;display:none;z-index:1000000;overflow-y:auto;max-height:280px;border-radius:8px;padding:4px;box-shadow:0 6px 24px rgba(0,0,0,.22);font-size:14px;line-height:1.3;box-sizing:border-box';
  document.body.appendChild(el);
  const boxOf = (t) => {
    if (!t || t.tagName !== 'INPUT') return null;
    const host = t.closest('[data-testid="stTextInput"]') && t.closest('[class*="st-key-"]');
    if (!host) return null;
    for (const c of host.classList) if (c.startsWith('st-key-') && W.boxes[c.slice(7)]) return W.boxes[c.slice(7)];
    return null;
  };
  const close = () => { el.style.display = 'none'; W.open = null; };
  // the part of the text that is being typed: all of it, or the last gene of a list
  const part = (box, v) => { const m = box.many ? v.match(/[^\s,;]*$/)[0] : v; return [v.slice(0, v.length - m.length), m.trim()]; };
  const search = (box, q) => {
    const u = q.toLowerCase(), exact = [], start = [], inside = []; let n = 0;
    for (let i = 0; i < box.low.length; i++) {
      const at = box.low[i].indexOf(u);
      if (at < 0) continue;
      n++;
      if (at === 0) { if (box.low[i].length === u.length) exact.push(i); else if (start.length < SHOWN) start.push(i); }
      else if (inside.length < SHOWN) inside.push(i);
    }
    let byId = [];
    if (!n && u.length > 5) for (let i = 0; i < box.ids.length && byId.length < SHOWN; i++) if (box.ids[i].toLowerCase().startsWith(u)) { byId.push(i); n++; }
    return [exact.concat(start, inside, byId).slice(0, SHOWN), n, byId.length > 0];
  };
  const mark = (k) => {
    const o = W.open; if (!o || !o.hits.length) return;
    o.at = (k + o.hits.length) % o.hits.length;
    [...el.querySelectorAll('[role=option]')].forEach((r, i) => {
      const on = i === o.at; r.setAttribute('aria-selected', on); r.style.background = on ? 'rgba(0,114,178,.18)' : 'transparent';
      if (on) r.scrollIntoView({ block: 'nearest' });
    });
  };
  const row = (text, grey) => { const d = document.createElement('div'); d.textContent = text; d.style.cssText = 'padding:5px 10px;border-radius:5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;' + (grey ? 'opacity:.6;font-size:12px;' : 'cursor:pointer;'); return d; };
  const show = (input, box) => {
    const [, q] = part(box, input.value);
    if (!q) return close();
    const [hits, n, byId] = search(box, q);
    W.open = { input, box, hits, at: 0 };
    el.replaceChildren();
    hits.forEach((h, i) => {
      const r = row('', false); r.setAttribute('role', 'option');
      const name = box.names[h], a = box.low[h].indexOf(q.toLowerCase());
      if (a >= 0 && !byId) { const b = document.createElement('b'); b.textContent = name.slice(a, a + q.length); r.append(name.slice(0, a), b, name.slice(a + q.length)); }
      else r.textContent = byId ? name + '  (' + box.ids[h] + ')' : name;
      r.addEventListener('mousedown', (e) => { e.preventDefault(); pick(i); });
      r.addEventListener('mousemove', () => { if (W.open && W.open.at !== i) mark(i); });
      el.append(r);
    });
    if (!hits.length) el.append(row('No gene in this file has these letters', true));
    else if (n > hits.length) el.append(row('… and ' + (n - hits.length).toLocaleString('en-US') + ' more, keep typing', true));
    const at = (input.closest('[data-baseweb="input"]') || input.parentElement).getBoundingClientRect(), s = getComputedStyle(document.querySelector('[data-testid="stApp"]') || document.body);
    Object.assign(el.style, { display: 'block', left: at.left + 'px', width: Math.max(at.width, 180) + 'px', background: s.backgroundColor, color: s.color, fontFamily: s.fontFamily, border: '1px solid rgba(128,128,128,.4)' });
    const below = window.innerHeight - at.bottom;
    if (below < el.offsetHeight + 8 && at.top > below) { el.style.top = 'auto'; el.style.bottom = (window.innerHeight - at.top + 4) + 'px'; }
    else { el.style.bottom = 'auto'; el.style.top = (at.bottom + 4) + 'px'; }
    el.scrollTop = 0; mark(0);
  };
  const pick = (i) => {
    const { input, box, hits } = W.open, v = part(box, input.value)[0] + box.names[hits[i]];
    close();
    W.quiet = true;
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(input, v);
    input.dispatchEvent(new Event('input', { bubbles: true }));
    setTimeout(() => {  // after the box has taken the new text
      input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, bubbles: true, cancelable: true }));
      W.quiet = false;
    }, 60);
  };
  document.addEventListener('input', (e) => { if (W.quiet) return; const box = boxOf(e.target); if (box) show(e.target, box); else close(); }, true);
  document.addEventListener('keydown', (e) => {
    const o = W.open; if (!o || W.quiet || e.target !== o.input || e.isComposing) return;
    const eat = () => { e.preventDefault(); e.stopImmediatePropagation(); };
    if (e.key === 'Escape') { eat(); close(); }
    else if (e.key === 'ArrowDown' && o.hits.length) { eat(); mark(o.at + 1); }
    else if (e.key === 'ArrowUp' && o.hits.length) { eat(); mark(o.at - 1); }
    else if (e.key === 'Enter') { if (o.hits.length) { eat(); pick(o.at); } else close(); }
  }, true);
  document.addEventListener('focusout', (e) => { if (W.open && e.target === W.open.input) close(); }, true);
  document.addEventListener('scroll', (e) => { if (W.open && e.target !== el) close(); }, true);
  window.addEventListener('resize', close);
  return W;
}
export default function ({ data }) {
  const W = window.__iblabGenes || setup();
  const names = data.names.split('\n');
  const me = W.boxes[data.box] = { many: data.many, names, low: names.map((x) => x.toLowerCase()), ids: data.ids ? data.ids.split('\n') : [] };
  return () => { if (W.boxes[data.box] === me) delete W.boxes[data.box]; };
}
""".replace("LIMIT", str(SHOWN))


@st.cache_data(show_spinner=False, max_entries=6)
def _sorted(names: pd.Series) -> tuple[str, str]:
    """All names once, in reading order (Sox2 before Sox10), and their IDs where these are something else."""
    from labseq.core.singlecell import natural

    d = pd.DataFrame({"id": names.index.astype(str), "name": names.astype(str).to_numpy()})
    d = d[~d["name"].str.contains("\n") & d["name"].str.strip().ne("")].drop_duplicates("name")
    d = d.iloc[sorted(range(len(d)), key=[natural(x) for x in d["name"]].__getitem__)]
    same = (d["id"] == d["name"]).all() or d["id"].str.contains("\n").any()
    return "\n".join(d["name"]), "" if same else "\n".join(d["id"])


def genes(key: str, names: pd.Series, many: bool = False, box=st) -> None:
    """Add suggestions to the text box with this widget ``key``. Never fails: without them the box is an ordinary one."""
    try:
        text, ids = _sorted(names)
        comp = st.components.v2.component("iblabseq_gene_suggestions", js=JS)
        with box.container(key=f"{PREFIX}{key}"):
            comp(key=f"{PREFIX}{key}_c", data={"box": re.sub(r"[^a-zA-Z0-9_-]", "-", key.strip()), "many": many, "names": text, "ids": ids}, height=1)
    except Exception:
        logging.getLogger(__name__).warning("no gene suggestions for %s", key, exc_info=True)
