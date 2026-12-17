// Click-through test of the running IBlabSeq app: every assay, example, page, tab, button and dropdown.
//
//   node packaging/clickthrough/clickthrough.cjs http://127.0.0.1:8501 out_dir [--quick] [--only=page1,page2]
//
// Fails (exit 1) on any error note with "Technical details", Streamlit exception, browser JS error, or genome
// browser track that cannot load. Writes screenshots and report.json / report.md to out_dir.
const { chromium } = require("playwright");
const fs = require("node:fs");
const path = require("node:path");

const BASE = (process.argv[2] || "http://127.0.0.1:8501").replace(/\/$/, "");
const OUT = process.argv[3] || "clickthrough_out";
const QUICK = process.argv.includes("--quick");
const ONLY = (process.argv.find((a) => a.startsWith("--only=")) || "").slice(7).split(",").filter(Boolean);
const ASSAYS = (process.argv.find((a) => a.startsWith("--assays=")) || "--assays=rna,atac,chip,cutrun,integration").slice(9).split(",");
const MAX_TABS = QUICK ? 8 : 30;
const MAX_SELECTS = QUICK ? 2 : 6;
const SKIP_BUTTONS = /delete|remove|reset|undo|clear|save project|open project|new project|not now|load the integration example|load example|report a problem|copy/i;
const LABEL = { rna: "RNA-seq", chip: "ChIP-seq", cutrun: "CUT&RUN", atac: "ATAC-seq" };

fs.mkdirSync(OUT, { recursive: true });
const issues = [];
const visited = [];
let shot = 0;

function log(...a) { console.log(new Date().toISOString().slice(11, 19), ...a); }

// Is the page's script still running? The packaged app hides the toolbar (client.toolbarMode=minimal), which
// can hide the status widget, so also read the run state Streamlit puts on the app element.
async function running(p) {
  return p.evaluate(() => {
    if (document.querySelector('[data-testid="stStatusWidget"]')) return true;
    const app = document.querySelector('[data-testid="stApp"]');
    const s = app ? app.getAttribute("data-test-script-state") : null;
    return s === "running" || s === "rerunRequested";
  }).catch(() => false);
}

async function idle(p, max = 240000) {
  await p.waitForTimeout(500);
  const t0 = Date.now();
  while (Date.now() - t0 < max) {
    if (!(await running(p))) {
      await p.waitForTimeout(700);
      if (!(await running(p))) return true;
    }
    await p.waitForTimeout(500);
  }
  return false;
}

async function snap(p, name) {
  shot += 1;
  const f = path.join(OUT, `${String(shot).padStart(4, "0")}_${name.replace(/[^a-z0-9]+/gi, "_").slice(0, 80)}.png`);
  await p.screenshot({ path: f, fullPage: true }).catch(() => {});
  return f;
}

async function check(p, where, jsErrors) {
  const found = [];
  const main = p.locator('[data-testid="stMain"]');
  const exc = main.locator('[data-testid="stException"]');
  for (let i = 0; i < (await exc.count()); i++) found.push(["exception", (await exc.nth(i).innerText()).slice(0, 1500)]);
  const exps = main.locator('[data-testid="stExpander"]', { hasText: "Technical details" });
  for (let i = 0; i < (await exps.count()); i++) {
    const e = exps.nth(i);
    const tech = (await e.evaluate((el) => el.textContent || "")).slice(-1500);
    const note = await e.evaluate((el) => {
      let s = el.closest('[data-testid="stVerticalBlock"] > div') || el;
      let prev = s.previousElementSibling;
      return prev ? (prev.textContent || "").slice(0, 400) : "";
    });
    found.push(["error note", `${note}\n${tech}`]);
  }
  // plain-language notes that say something failed (limitations such as "needs 6 samples" are not flagged)
  const warns = main.locator('[data-testid="stAlertContentWarning"], [data-testid="stAlertContentError"]');
  for (let i = 0; i < (await warns.count()); i++) {
    const t = (await warns.nth(i).innerText().catch(() => "")).trim();
    // "This step could not be completed" alone is a limitation note (missing input); failures name what broke
    const failure = /could not be (read|loaded|reached|drawn|downloaded|found|built|computed|prepared)|could not download|failed|error|unexpected/i;
    if (failure.test(t) && !/Technical details/.test(t)) {
      found.push(["warning note", t.slice(0, 600)]);
    }
  }
  for (const f of p.frames()) {
    if (!f.url().includes("igv")) continue;
    // igv.js draws inside a shadow root: collect the text of every shadow tree too
    const t = await f.evaluate(() => {
      const out = [];
      const walk = (root) => {
        if (!root) return;
        if (root.innerText) out.push(root.innerText);
        root.querySelectorAll("*").forEach((el) => { if (el.shadowRoot) { out.push(el.shadowRoot.textContent || ""); walk(el.shadowRoot); } });
      };
      walk(document.body);
      return out.join("\n");
    }).catch(() => "");
    const m = t.match(/[^\n]*(could not be reached|Error loading|failed to load)[^\n]*/i);
    if (m) found.push(["browser track", m[0]]);
  }
  for (const e of jsErrors.splice(0)) found.push(["javascript", e]);
  for (const [kind, text] of found) {
    const key = `${where}|${kind}|${text.slice(0, 120)}`;
    if (issues.some((x) => x.key === key)) continue;
    // an outside server being down (the app explains it in a note) is not a fault of the app
    if (/Could not download/i.test(text) && /\b(50[0-9]|429) |Gateway Time-?out|timed out|Temporary failure/i.test(text)) {
      log("EXTERNAL (not counted)", where, text.split("\n")[0].slice(0, 160));
      continue;
    }
    const file = await snap(p, `ISSUE_${where}`);
    issues.push({ key, where, kind, text, screenshot: path.basename(file) });
    log("ISSUE", where, kind, text.split("\n")[0].slice(0, 160));
  }
}

async function goto(p, url) {
  // slow runners (Intel Macs) can take over 30 s to answer while the previous page's work finishes: retry once
  try { await p.goto(url, { waitUntil: "domcontentloaded", timeout: 120000 }); }
  catch (e) { log("  slow page load, retrying", url); await p.goto(url, { waitUntil: "domcontentloaded", timeout: 180000 }); }
  await p.waitForSelector('[data-testid="stMain"]', { timeout: 120000 });
  // the page title is drawn once the page's script has started: wait for it, then for the run to finish
  await p.waitForSelector('[data-testid="stMain"] h1', { timeout: 120000 }).catch(() => {});
  await p.waitForLoadState("networkidle", { timeout: 30000 }).catch(() => {});
  await idle(p);
}

async function mainText(p, n = 400) {
  const t = await p.locator('[data-testid="stMain"]').innerText().catch(() => "");
  return t.replace(/\s+/g, " ").slice(0, n);
}

async function setAssay(p, assay) {
  if (assay === "integration") assay = "rna";
  await goto(p, BASE + "/");
  const b = p.getByText(LABEL[assay], { exact: true }).first();
  await b.click();
  await idle(p);
}

async function clickButton(p, re) {
  const b = p.locator('[data-testid="stMain"] button', { hasText: re }).first();
  if (!(await b.count())) return false;
  await b.click();
  await idle(p, 600000);
  return true;
}

async function navPaths(p) {
  const more = p.locator('[data-testid="stSidebarNavViewButton"]');
  if (await more.count()) { await more.first().click().catch(() => {}); await p.waitForTimeout(500); }
  const hrefs = await p.locator('[data-testid="stSidebarNavLink"]').evaluateAll((els) => els.map((e) => e.getAttribute("href")));
  return [...new Set(hrefs.filter(Boolean).map((h) => new URL(h, "http://x").pathname.replace(/^\//, "")))];
}

async function panel(p) {
  const tp = p.locator('[data-testid="stMain"] [role="tabpanel"]:not([hidden])');
  const n = await tp.count();
  return n ? tp.nth(n - 1) : p.locator('[data-testid="stMain"]');
}

async function exercise(p, where, jsErrors) {
  const scope = await panel(p);
  // primary buttons (run / compute), by position; icon names are left out of the label
  const nprim = await scope.locator('[data-testid="stBaseButton-primary"]').count();
  for (let i = 0; i < nprim; i++) {
    const b = (await panel(p)).locator('[data-testid="stBaseButton-primary"]').nth(i);
    if (!(await b.count()) || (await b.isDisabled().catch(() => true))) continue;
    const lab = await b.evaluate((el) => {
      const c = el.cloneNode(true);
      c.querySelectorAll('[data-testid="stIconMaterial"]').forEach((x) => x.remove());
      return (c.textContent || "").trim();
    }).catch(() => "");
    if (!lab || SKIP_BUTTONS.test(lab)) continue;
    log("  button", lab);
    await b.click().catch(() => {});
    await idle(p, 900000);
    await check(p, `${where} › ${lab}`, jsErrors);
  }
  // dropdowns: pick the second option
  const sels = (await panel(p)).locator('[data-testid="stSelectbox"]');
  const n = Math.min(await sels.count(), MAX_SELECTS);
  for (let i = 0; i < n; i++) {
    const s = (await panel(p)).locator('[data-testid="stSelectbox"]').nth(i);
    if (!(await s.isVisible().catch(() => false))) continue;
    const label = (await s.locator("label").innerText().catch(() => `select ${i}`)).trim();
    try {
      await s.locator('input, [data-baseweb="select"]').first().click({ timeout: 5000 });
      const opts = p.locator('[role="option"]');
      await opts.first().waitFor({ timeout: 5000 });
      if ((await opts.count()) > 1) {
        await opts.nth(1).click();
        log("  select", label);
        await idle(p, 600000);
        await check(p, `${where} › ${label}`, jsErrors);
      } else {
        await p.keyboard.press("Escape");
      }
    } catch {
      await p.keyboard.press("Escape").catch(() => {});
    }
  }
  // segmented controls (views)
  const segs = (await panel(p)).locator('[data-testid="stButtonGroup"]');
  for (let i = 0; i < Math.min(await segs.count(), QUICK ? 1 : 4); i++) {
    const g = (await panel(p)).locator('[data-testid="stButtonGroup"]').nth(i);
    const nb = await g.locator("button").count();
    for (let j = 0; j < Math.min(nb, QUICK ? 2 : 8); j++) {
      const b = (await panel(p)).locator('[data-testid="stButtonGroup"]').nth(i).locator("button").nth(j);
      if (!(await b.isVisible().catch(() => false))) continue;
      const t = (await b.innerText().catch(() => "")).trim();
      if (/^(RNA-seq|ChIP-seq|CUT&RUN|ATAC-seq)$/.test(t)) continue;
      await b.click().catch(() => {});
      await idle(p, 600000);
      await check(p, `${where} › ${t}`, jsErrors);
    }
  }
}

async function page(p, assay, pth, jsErrors) {
  const where = `${assay}/${pth || "overview"}`;
  log("page", where);
  await goto(p, `${BASE}/${pth}`);
  await check(p, where, jsErrors);
  await snap(p, where);
  visited.push(where);
  const tabs = p.locator('[data-testid="stMain"] [role="tab"]');
  const nt = Math.min(await tabs.count(), MAX_TABS);
  if (!nt) log("  no tabs:", await mainText(p));
  if (!nt) { await exercise(p, where, jsErrors); return; }
  const names = [];
  for (let i = 0; i < nt; i++) names.push(await tabs.nth(i).evaluate((el) => {
    const c = el.cloneNode(true);
    c.querySelectorAll('[data-testid="stIconMaterial"]').forEach((x) => x.remove());
    return (c.textContent || "").trim();
  }).catch(() => `tab ${i}`));
  for (let i = 0; i < nt; i++) {
    const t = p.locator('[data-testid="stMain"] [role="tab"]', { hasText: names[i] }).first();
    if (!(await t.count())) continue;
    await t.click().catch(() => {});
    await idle(p);
    const w = `${where} › ${names[i]}`;
    await check(p, w, jsErrors);
    await snap(p, w);
    visited.push(w);
    await exercise(p, w, jsErrors);
  }
}

(async () => {
const b = await chromium.launch(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {});
const p = await b.newPage({ viewport: { width: 1500, height: 1000 } });
const jsErrors = [];
p.on("pageerror", (e) => jsErrors.push(String(e).slice(0, 500)));
p.on("dialog", (d) => d.dismiss().catch(() => {}));
const t0 = Date.now();
try {
  for (const assay of ASSAYS) {
    await setAssay(p, assay);
    // load the example of this assay
    if (assay === "rna") {
      await goto(p, `${BASE}/import`);
      const ex = p.locator('[data-testid="stMain"] [role="tab"]', { hasText: /Example/ });
      if (await ex.count()) { await ex.first().click(); await idle(p); }
      await clickButton(p, /Load example data/);
    } else if (assay === "integration") {
      await goto(p, `${BASE}/integrate`);
      const exp = p.locator('[data-testid="stExpander"] summary', { hasText: /try the example/i });
      if (await exp.count()) { await exp.first().click(); await p.waitForTimeout(500); }
      if (!(await clickButton(p, /Load the integration example/))) {
        issues.push({ key: "integration|no example", where: "integration", kind: "test step",
                      text: "The 'Load the integration example' button was not found." });
      }
      await check(p, "integration/load example", jsErrors);
      const comb = p.locator('[data-testid="stMain"] button', { hasText: /Combine/ });
      if (await comb.count() && !(await comb.first().isDisabled())) { await comb.first().click(); await idle(p, 900000); }
      else {
        const txt = await mainText(p, 1500);
        issues.push({ key: "integration|combine", where: "integration", kind: "test step",
                      text: "Combine was missing or disabled after loading the integration example. Page: " + txt });
        log("  integration page:", txt);
      }
      try { await page(p, "integration", "integrate", jsErrors); } catch (e) {
        issues.push({ key: "integration|crash", where: "integration", kind: "test step", text: String(e).slice(0, 800) });
      }
      continue;
    } else {
      await goto(p, `${BASE}/chrom_import`);
      const ex = p.locator('[data-testid="stMain"] [role="tab"]', { hasText: /Example/ });
      if (await ex.count()) { await ex.first().click(); await idle(p); }
      if (!(await clickButton(p, /Load example data/))) log("  no 'Load example data' button:", await mainText(p));
    }
    await check(p, `${assay}/load example`, jsErrors);
    const paths = await navPaths(p);
    for (const pth of paths) {
      if (ONLY.length && !ONLY.includes(pth || "overview")) continue;
      if (assay !== "rna" && ["overview", "", "figure_studio", "report", "history", "modules"].includes(pth)) continue;
      if (pth === "integrate") continue;  // tested with its own example (assay "integration")
      try { await page(p, assay, pth, jsErrors); } catch (e) {
        issues.push({ key: `${assay}/${pth}|crash`, where: `${assay}/${pth}`, kind: "test step", text: String(e).slice(0, 800) });
        log("STEP FAILED", assay, pth, String(e).slice(0, 200));
      }
    }
  }
} finally {
  const mins = ((Date.now() - t0) / 60000).toFixed(1);
  fs.writeFileSync(path.join(OUT, "report.json"), JSON.stringify({ base: BASE, minutes: mins, visited, issues }, null, 1));
  const md = [`# Click-through: ${issues.length} issue(s), ${visited.length} views, ${mins} min`, "",
    ...issues.map((i) => `- **${i.where}** (${i.kind}, ${i.screenshot || ""}): ${i.text.split("\n").slice(0, 3).join(" / ").slice(0, 400)}`)];
  fs.writeFileSync(path.join(OUT, "report.md"), md.join("\n"));
  for (const i of issues) log("ISSUE", i.where, i.kind, i.text.split("\n").slice(0, 2).join(" / ").slice(0, 300));
  log(`done: ${issues.length} issue(s), ${visited.length} views, ${mins} min`);
  await b.close();
  process.exit(issues.length ? 1 : 0);
}
})();
