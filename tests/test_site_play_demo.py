"""Regression tests for the interactive play demo controls, state persistence, focus, and reveal diagram."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
PLAY_HTML = SITE_DIR / "play.html"
PLAY_JS = SITE_DIR / "assets" / "play.js"
I18N_JS = SITE_DIR / "assets" / "i18n.js"
COMMON_JS = SITE_DIR / "assets" / "common.js"
STYLES_CSS = SITE_DIR / "assets" / "styles.css"
CHALLENGE_JSON = SITE_DIR / "data" / "play_challenge.json"
JSC_BINARY = Path(
    "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
)


def _find_js_runtime() -> tuple[str, str] | None:
    node = shutil.which("node")
    if node:
        return ("node", node)
    if JSC_BINARY.is_file():
        return ("jsc", str(JSC_BINARY))
    return None


def test_styles_define_btn_accent_disabled_controls_and_reveal_grid() -> None:
    """styles.css must define .btn-accent, .btn-reset-confirm, disabled stepper, and responsive .reveal-grid."""
    css = STYLES_CSS.read_text(encoding="utf-8")

    # .btn-accent defined using Kumo accent tint and brand ring tokens
    accent_match = re.search(r"\.btn-accent\s*\{([^}]+)\}", css)
    assert accent_match is not None, "Missing .btn-accent rule in styles.css"
    accent_body = accent_match.group(1)
    assert "var(--color-kumo-info-tint)" in accent_body
    assert "var(--color-kumo-brand)" in accent_body

    # .btn-reset-confirm defined for two-step reset confirmation
    reset_match = re.search(r"\.btn-reset-confirm\s*\{([^}]+)\}", css)
    assert reset_match is not None, "Missing .btn-reset-confirm rule in styles.css"
    assert "var(--color-kumo-danger-tint)" in reset_match.group(1)

    # .wizard-step hover scoped to :not(:disabled) and explicit :disabled cursor/opacity (#101 preserved)
    assert ".wizard-step:hover:not(:disabled)" in css
    assert not re.search(r"\.wizard-step:hover\s*\{", css), (
        ".wizard-step:hover must be scoped to :not(:disabled)"
    )
    step_disabled = re.search(r"\.wizard-step:disabled\s*\{([^}]+)\}", css)
    assert step_disabled is not None, "Missing .wizard-step:disabled rule"
    assert "cursor: not-allowed" in step_disabled.group(1)

    # .reveal-grid 2-column desktop layout and 1-column mobile stack at max-width: 680px
    reveal_grid = re.search(r"\.reveal-grid\s*\{([^}]+)\}", css)
    assert reveal_grid is not None, "Missing .reveal-grid rule in styles.css"
    assert "grid-template-columns: repeat(2" in reveal_grid.group(1)

    mobile_block_idx = css.find("@media (max-width: 680px)")
    assert mobile_block_idx != -1, "Missing @media (max-width: 680px) media query"
    mobile_css = css[mobile_block_idx:]
    assert re.search(
        r"\.reveal-grid[^{]*\{[^}]*grid-template-columns:\s*1fr", mobile_css
    ), ".reveal-grid must stack to 1 column inside @media (max-width: 680px)"


def test_play_js_reveal_svg_panels_amber_marker_and_doc_enabled_guard() -> None:
    """buildRevealSVG renders two 368x182 SVGs with #rev-amb, and opened .doc-btn stays enabled for focus."""
    html = PLAY_HTML.read_text(encoding="utf-8")
    assert 'id="play-live-status"' in html
    assert 'aria-live="polite"' in html

    js = PLAY_JS.read_text(encoding="utf-8")
    assert 'class="reveal-grid"' in js
    assert len(re.findall(r'viewBox="0 0 368 182"', js)) == 2
    assert 'viewBox="0 0 760 190"' not in js

    assert '<marker id="rev-amb"' in js
    assert 'fill="var(--amber)"' in js
    assert re.search(r'stroke="var\(--amber\)"[^>]*marker-end="url\(#rev-amb\)"', js), (
        "Amber Company A connector must use marker-end='url(#rev-amb)'"
    )

    # Bug A guard: opened doc buttons must remain enabled so focus is never dropped to <body>
    assert "const disabled = !opened && left <= 0;" in js
    assert "const disabled = opened || left <= 0;" not in js


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_play_js_controls_persistence_and_reset_confirmation_runtime() -> None:
    """Verify play.js runtime behavior for doc buttons, sessionStorage, reset confirmation focus, and reveal SVG."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const playSource = fs.readFileSync(process.argv[1], "utf8");
const challenge = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));

function parseButtons(html) {
  const buttons = [];
  const re = /<button([^>]*)>([\s\S]*?)<\/button>/g;
  let m;
  while ((m = re.exec(html)) !== null) {
    const rawAttrs = m[1];
    const text = m[2].replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
    const attrs = {};
    const attrRe = /([a-zA-Z0-9_-]+)(?:="([^"]*)")?/g;
    let a;
    while ((a = attrRe.exec(rawAttrs)) !== null) {
      attrs[a[1]] = a[2] === undefined ? "" : a[2];
    }
    const listeners = {};
    buttons.push({
      attrs,
      text,
      disabled: Object.prototype.hasOwnProperty.call(attrs, "disabled"),
      id: attrs.id || "",
      className: attrs.class || "",
      focusCalls: [],
      getAttribute(name) {
        return Object.prototype.hasOwnProperty.call(attrs, name) ? attrs[name] : null;
      },
      addEventListener(evt, fn) {
        listeners[evt] = listeners[evt] || [];
        listeners[evt].push(fn);
      },
      click() {
        if (this.disabled) return;
        for (const fn of listeners.click || []) fn();
      },
      focus(opts) {
        if (this.disabled) return;
        this.focusCalls.push(opts || {});
      },
    });
  }
  return buttons;
}

function makeHost(id) {
  let html = "";
  let buttons = [];
  let groups = [];
  return {
    id,
    get innerHTML() {
      return html;
    },
    set innerHTML(val) {
      html = String(val || "");
      buttons = parseButtons(html);
      const groupCids = Array.from(
        new Set(
          buttons
            .filter((b) => b.className.split(/\s+/).includes("dec-btn"))
            .map((b) => b.getAttribute("data-cid"))
            .filter(Boolean)
        )
      );
      groups = groupCids.map((cid) => ({
        getAttribute(name) {
          return name === "data-cid" ? cid : null;
        },
        querySelectorAll(sel) {
          if (sel === ".dec-btn") {
            return buttons.filter(
              (b) =>
                b.className.split(/\s+/).includes("dec-btn") &&
                b.getAttribute("data-cid") === cid
            );
          }
          return [];
        },
      }));
    },
    get buttons() {
      return buttons;
    },
    querySelector(sel) {
      if (sel === 'h2[tabindex="-1"]') {
        return { tagName: "H2", disabled: false, focus() {} };
      }
      return null;
    },
    querySelectorAll(sel) {
      if (sel === "[data-go-step]") {
        return buttons.filter((b) => b.getAttribute("data-go-step") !== null);
      }
      if (sel === ".doc-btn") {
        return buttons.filter((b) => b.className.split(/\s+/).includes("doc-btn"));
      }
      if (sel === ".dec-btn") {
        return buttons.filter((b) => b.className.split(/\s+/).includes("dec-btn"));
      }
      if (sel === ".dec-group") {
        return groups;
      }
      return [];
    },
    scrollIntoView() {},
  };
}

function makeStorage(initial = {}, throwOnAccess = false) {
  const store = { ...initial };
  return {
    store,
    getItem(k) {
      if (throwOnAccess) throw new Error("storage blocked");
      return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null;
    },
    setItem(k, v) {
      if (throwOnAccess) throw new Error("storage quota");
      store[k] = String(v);
    },
    removeItem(k) {
      if (throwOnAccess) throw new Error("storage blocked");
      delete store[k];
    },
  };
}

function boot({ storage, lang = "en" }) {
  let domReadyCb = null;
  const stepper = makeHost("play-stepper");
  const stage = makeHost("play-stage");
  const result = makeHost("play-result");
  const liveStatus = { id: "play-live-status", textContent: "" };
  const attrs = {};
  stepper.setAttribute = (k, v) => { attrs[k] = v; };

  function findById(id) {
    if (id === "play-stepper") return stepper;
    if (id === "play-stage") return stage;
    if (id === "play-result") return result;
    if (id === "play-live-status") return liveStatus;
    for (const host of [stepper, stage, result]) {
      const found = host.buttons.find((b) => b.id === id);
      if (found) return found;
    }
    return null;
  }

  const documentMock = {
    getElementById: findById,
    addEventListener(evt, fn) {
      if (evt === "DOMContentLoaded") domReadyCb = fn;
    },
  };

  const windowMock = {
    SPOF: {
      esc: (s) => String(s ?? ""),
      safeColor: (c) => c,
      loadJSON: () => Promise.resolve(challenge),
      withDataLoader: ({ onSuccess }) => ({
        run() {
          onSuccess(challenge);
        },
      }),
      copyText: () => {},
      syncScrollableRegions: () => {},
    },
    SPOF_I18N: {
      getLang: () => lang,
    },
    addEventListener() {},
    scrollTo() {},
  };

  const sandbox = {
    window: windowMock,
    document: documentMock,
    sessionStorage: storage,
    Set,
    Array,
    Object,
    JSON,
    Number,
    String,
    Boolean,
    Math,
    RegExp,
  };
  sandbox.globalThis = sandbox;

  vm.runInNewContext(playSource, sandbox);
  domReadyCb();

  return { stepper, stage, result, liveStatus, findById };
}

// Scenario 1: Step 2 opened doc buttons stay enabled with aria-pressed="true" + focus restored, sessionStorage persistence, Step 3 reset guard + focus, submit lock
const storage1 = makeStorage();
const app1 = boot({ storage: storage1 });

// Go to Step 2
app1.findById("btn-to-step2").click();
const docBtnsBefore = app1.stage.querySelectorAll(".doc-btn");
const firstDocId = docBtnsBefore[0].getAttribute("data-doc");
docBtnsBefore[0].click();

const docBtnsAfter = app1.stage.querySelectorAll(".doc-btn");
const openedBtn = docBtnsAfter.find((b) => b.getAttribute("data-doc") === firstDocId);
const unopenedBtn = docBtnsAfter.find((b) => b.getAttribute("data-doc") !== firstDocId);

// Verify persistence across reload
const appReloaded = boot({ storage: storage1 });
const reloadedOpenedBtn = appReloaded.stage
  .querySelectorAll(".doc-btn")
  .find((b) => b.getAttribute("data-doc") === firstDocId);

// Go to Step 3 and test two-step reset confirmation, focus restoration, live announcement & cancellation
appReloaded.findById("btn-to-step3").click();
const resetBtnInitialText = appReloaded.findById("play-reset").text;
appReloaded.findById("play-reset").click();
const resetBtnConfirm = appReloaded.findById("play-reset");
const resetBtnConfirmText = resetBtnConfirm.text;
const resetBtnConfirmAttr = resetBtnConfirm.getAttribute("data-confirm-reset");
const resetBtnConfirmFocused = resetBtnConfirm.focusCalls.length === 1;
const resetLiveStatusText = appReloaded.liveStatus.textContent;

// Clicking a decision cancels reset confirmation and announces the decision via live status
const firstDecBtn = appReloaded.stage.querySelectorAll(".dec-btn")[0];
firstDecBtn.click();
const resetBtnAfterDecText = appReloaded.findById("play-reset").text;
const resetBtnAfterDecAttr = appReloaded.findById("play-reset").getAttribute("data-confirm-reset");
const resetLiveStatusAfterDec = appReloaded.liveStatus.textContent;

// Trigger confirm again and navigate away to Step 2 -> cancels confirmation
appReloaded.findById("play-reset").click();
appReloaded.findById("btn-back-step2").click();
appReloaded.findById("btn-to-step3").click();
const resetBtnAfterNavText = appReloaded.findById("play-reset").text;

// Decide all 5 offers and submit
for (const c of challenge.candidates) {
  const btn = appReloaded.stage
    .querySelectorAll(".dec-btn")
    .find((b) => b.getAttribute("data-cid") === c.contract_id && b.getAttribute("data-dec") === "accept");
  btn.click();
}
appReloaded.findById("play-submit").click();

const submittedStepBtns = appReloaded.stepper.querySelectorAll("[data-go-step]");
const resultHtml = appReloaded.result.innerHTML;

// Clicking #play-reset-2 resets immediately and clears storage
appReloaded.findById("play-reset-2").click();
const storageAfterReset2 = Object.keys(storage1.store);

// Scenario 2: Confirm reset actually resets on second click
const storage2 = makeStorage();
const app2 = boot({ storage: storage2 });
app2.findById("btn-to-step2").click();
app2.stage.querySelectorAll(".doc-btn")[0].click();
app2.findById("btn-to-step3").click();
app2.findById("play-reset").click(); // 1st click -> confirm
app2.findById("play-reset").click(); // 2nd click -> reset
const stepAfterConfirmedReset = app2.stepper
  .querySelectorAll("[data-go-step]")
  .find((b) => b.className.includes("active"))
  .getAttribute("data-go-step");
const storageAfterConfirmedReset = Object.keys(storage2.store);

// Scenario 3: Stale/invalid stored IDs are sanitized and partial submitted state is rejected
const storage3 = makeStorage({
  spof_bench_play_state_v1: JSON.stringify({
    item_id: challenge.item_id,
    step: 3,
    probedIds: [firstDocId, "STALE_DOC_ID"],
    decisions: { [challenge.candidates[0].contract_id]: "accept", STALE_CID: "reject" },
    submitted: true,
  }),
});
const app3 = boot({ storage: storage3 });
const sanitizedSubmitted = app3.result.innerHTML.length > 0;
const sanitizedStep = app3.stepper
  .querySelectorAll("[data-go-step]")
  .find((b) => b.className.includes("active"))
  .getAttribute("data-go-step");

// Scenario 4: Throwing sessionStorage does not crash
const storage4 = makeStorage({}, true);
const app4 = boot({ storage: storage4 });
app4.findById("btn-to-step2").click();
app4.stage.querySelectorAll(".doc-btn")[0].click();
const throwingStorageWorks = app4.stage
  .querySelectorAll(".doc-btn")
  .some((b) => b.className.includes("opened") && !b.disabled && b.getAttribute("aria-pressed") === "true");

process.stdout.write(
  JSON.stringify({
    openedDisabled: openedBtn.disabled,
    openedAriaPressed: openedBtn.getAttribute("aria-pressed"),
    openedFocusedAfterClick: openedBtn.focusCalls.length === 1,
    unopenedDisabled: unopenedBtn.disabled,
    unopenedAriaPressed: unopenedBtn.getAttribute("aria-pressed"),
    reloadedOpened: Boolean(
      reloadedOpenedBtn &&
        !reloadedOpenedBtn.disabled &&
        reloadedOpenedBtn.getAttribute("aria-pressed") === "true"
    ),
    resetBtnInitialText,
    resetBtnConfirmText,
    resetBtnConfirmAttr,
    resetBtnConfirmFocused,
    resetLiveStatusText,
    resetBtnAfterDecText,
    resetBtnAfterDecAttr,
    resetLiveStatusAfterDec,
    resetBtnAfterNavText,
    submittedStepperAllDisabled: submittedStepBtns.every((b) => b.disabled),
    resultHasRevealGrid: resultHtml.includes('class="reveal-grid"'),
    resultHasRevAmb: resultHtml.includes('id="rev-amb"') && resultHtml.includes('url(#rev-amb)'),
    storageAfterReset2,
    stepAfterConfirmedReset,
    storageAfterConfirmedReset,
    sanitizedSubmitted,
    sanitizedStep,
    throwingStorageWorks,
  })
);
"""
    proc = subprocess.run(
        ["node", "-e", driver, str(PLAY_JS), str(CHALLENGE_JSON)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    assert out["openedDisabled"] is False
    assert out["openedAriaPressed"] == "true"
    assert out["openedFocusedAfterClick"] is True
    assert out["unopenedDisabled"] is False
    assert out["unopenedAriaPressed"] == "false"
    assert out["reloadedOpened"] is True
    assert out["resetBtnInitialText"] == "Reset"
    assert out["resetBtnConfirmText"] == "Confirm reset?"
    assert out["resetBtnConfirmAttr"] == "true"
    assert out["resetBtnConfirmFocused"] is True
    assert "confirm" in out["resetLiveStatusText"].lower()
    assert out["resetBtnAfterDecText"] == "Reset"
    assert out["resetBtnAfterDecAttr"] is None
    assert out["resetLiveStatusAfterDec"] == "Offer #1: Sign. 1 of 5 offers decided."
    assert out["resetBtnAfterNavText"] == "Reset"
    assert out["submittedStepperAllDisabled"] is True
    assert out["resultHasRevealGrid"] is True
    assert out["resultHasRevAmb"] is True
    assert out["storageAfterReset2"] == []
    assert out["stepAfterConfirmedReset"] == "1"
    assert out["storageAfterConfirmedReset"] == []
    assert out["sanitizedSubmitted"] is False
    assert out["sanitizedStep"] == "3"
    assert out["throwingStorageWorks"] is True


def test_play_js_22_models_counterfactual_dv_badges_and_safe_links(
    tmp_path: Path,
) -> None:
    """Verify play.js renders 22 models with LLM/DM badges, safe links, and real counterfactual delta V in EN & ZH."""
    runtime = _find_js_runtime()
    if runtime is None:
        pytest.skip("Neither Node.js nor JavaScriptCore runtime is available")
    _kind, binary = runtime

    base_challenge = json.loads(CHALLENGE_JSON.read_text(encoding="utf-8"))
    leaderboard = json.loads(
        (REPO_ROOT / "results" / "leaderboard_v0.7.json").read_text(encoding="utf-8")
    )
    expected_n_models = len(leaderboard.get("v07_models", []))
    assert expected_n_models >= 23
    assert len(base_challenge.get("model_benchmarks", [])) == expected_n_models
    assert len(base_challenge.get("delta_v_lookup", {})) == 243

    legacy_challenge = json.loads(json.dumps(base_challenge))
    legacy_challenge.pop("delta_v_lookup", None)
    legacy_models = []
    for item in legacy_challenge.get("model_benchmarks", [])[:8]:
        legacy_m = dict(item)
        for meta_key in (
            "provider",
            "model_type",
            "report_url",
            "replay_url",
            "delta_v_k",
            "decision_code",
        ):
            legacy_m.pop(meta_key, None)
        legacy_models.append(legacy_m)
    legacy_challenge["model_benchmarks"] = legacy_models

    enriched = json.loads(json.dumps(base_challenge))
    enriched["delta_v_lookup"] = {
        "ARBAR": 148.5,
        "AAAAA": -62.4,
        "RRRRR": -18.0,
    }
    models_22 = []
    for idx in range(10):
        m = json.loads(
            json.dumps(
                base_challenge["model_benchmarks"][
                    idx % len(base_challenge["model_benchmarks"])
                ]
            )
        )
        m["key"] = f"llm-model-{idx}"
        m["label"] = f"Frontier LLM {idx}"
        m["provider"] = "Google" if idx == 0 else "Anthropic"
        m["model_type"] = "llm"
        m["delta_v_k"] = 120.5 - idx * 10
        m["report_url"] = f"/models/{m['key']}" if idx != 1 else "javascript:alert(1)"
        m["replay_url"] = (
            f"/replays?left={m['key']}" if idx != 2 else "//evil.example/steal"
        )
        models_22.append(m)
    for idx in range(12):
        m = json.loads(json.dumps(base_challenge["model_benchmarks"][0]))
        m["key"] = f"dm-model-{idx}"
        m["label"] = f"Decision Model {idx}"
        m["provider"] = "Perplexity"
        m["model_type"] = "dm"
        m["delta_v_k"] = 95.0 - idx * 5
        m["report_url"] = f"/models/{m['key']}"
        m["replay_url"] = f"/replays?left={m['key']}"
        models_22.append(m)
    enriched["model_benchmarks"] = models_22

    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    play_src = PLAY_JS.read_text(encoding="utf-8")
    bundle_json = json.dumps(common_src + "\n" + i18n_src + "\n" + play_src)
    enriched_json = json.dumps(enriched)
    legacy_json = json.dumps(legacy_challenge)

    driver = f"""
const __emit = typeof print === "function" ? print : console.log;
if (typeof globalThis.console === "undefined") {{
  globalThis.console = {{ log: __emit, error: __emit, warn: __emit }};
}}
if (typeof globalThis.setTimeout === "undefined") {{
  globalThis.setTimeout = (fn) => {{ Promise.resolve().then(fn); return 0; }};
}}
if (typeof globalThis.clearTimeout === "undefined") globalThis.clearTimeout = () => {{}};
if (typeof globalThis.URLSearchParams === "undefined") {{
  globalThis.URLSearchParams = class URLSearchParams {{
    constructor() {{}}
    has() {{ return false; }}
    get() {{ return null; }}
    set() {{}}
    toString() {{ return ""; }}
  }};
}}
if (typeof globalThis.URL === "undefined") {{
  globalThis.URL = class URL {{
    constructor(href) {{
      this.href = String(href || "https://spof-bench.uairi.org/play");
      this.pathname = "/play";
      this.searchParams = new URLSearchParams("");
    }}
    toString() {{ return this.href; }}
  }};
}}
if (typeof globalThis.CustomEvent === "undefined") {{
  globalThis.CustomEvent = class CustomEvent {{
    constructor(type, init) {{ this.type = type; this.detail = init && init.detail; }}
  }};
}}

function parseButtons(html) {{
  const buttons = [];
  const re = /<button([^>]*)>([\\s\\S]*?)<\\/button>/g;
  let m;
  while ((m = re.exec(html)) !== null) {{
    const rawAttrs = m[1];
    const attrs = {{}};
    const attrRe = /([a-zA-Z0-9_-]+)(?:="([^"]*)")?/g;
    let a;
    while ((a = attrRe.exec(rawAttrs)) !== null) {{
      attrs[a[1]] = a[2] === undefined ? "" : a[2];
    }}
    const listeners = {{}};
    buttons.push({{
      id: attrs.id || "",
      className: attrs.class || "",
      disabled: Object.prototype.hasOwnProperty.call(attrs, "disabled"),
      getAttribute(n) {{ return Object.prototype.hasOwnProperty.call(attrs, n) ? attrs[n] : null; }},
      setAttribute(n, v) {{ attrs[n] = String(v); }},
      classList: {{ toggle() {{}}, contains(c) {{ return (attrs.class || "").split(/\\s+/).includes(c); }} }},
      addEventListener(e, fn) {{ (listeners[e] = listeners[e] || []).push(fn); }},
      click() {{ if (!this.disabled) for (const fn of listeners.click || []) fn(); }},
      focus() {{}},
    }});
  }}
  return buttons;
}}

function makeHost(id) {{
  let html = "";
  let buttons = [];
  let groups = [];
  return {{
    id,
    classList: {{ toggle() {{}}, contains() {{ return false; }} }},
    get innerHTML() {{ return html; }},
    set innerHTML(val) {{
      html = String(val || "");
      buttons = parseButtons(html);
      const cids = Array.from(new Set(
        buttons.filter((b) => b.className.split(/\\s+/).includes("dec-btn"))
          .map((b) => b.getAttribute("data-cid")).filter(Boolean)
      ));
      groups = cids.map((cid) => ({{
        getAttribute(n) {{ return n === "data-cid" ? cid : null; }},
        querySelectorAll(sel) {{
          if (sel === ".dec-btn") {{
            return buttons.filter((b) => b.className.split(/\\s+/).includes("dec-btn") && b.getAttribute("data-cid") === cid);
          }}
          return [];
        }},
      }}));
    }},
    get buttons() {{ return buttons; }},
    setAttribute() {{}},
    getAttribute() {{ return null; }},
    querySelector(sel) {{
      if (sel === 'h2[tabindex="-1"]') return {{ tagName: "H2", disabled: false, focus() {{}} }};
      return null;
    }},
    querySelectorAll(sel) {{
      if (sel === "[data-go-step]") return buttons.filter((b) => b.getAttribute("data-go-step") !== null);
      if (sel === ".doc-btn") return buttons.filter((b) => b.className.split(/\\s+/).includes("doc-btn"));
      if (sel === ".dec-btn") return buttons.filter((b) => b.className.split(/\\s+/).includes("dec-btn"));
      if (sel === ".dec-group") return groups;
      return [];
    }},
    scrollIntoView() {{}},
  }};
}}

async function runChallenge(payload, choices) {{
  const stepper = makeHost("play-stepper");
  const stage = makeHost("play-stage");
  const result = makeHost("play-result");
  const liveStatus = {{ id: "play-live-status", textContent: "" }};
  const docListeners = {{}};
  const winListeners = {{}};

  function getEl(id) {{
    if (id === "play-stepper") return stepper;
    if (id === "play-stage") return stage;
    if (id === "play-result") return result;
    if (id === "play-live-status") return liveStatus;
    for (const h of [stepper, stage, result]) {{
      const hit = h.buttons.find((b) => b.id === id);
      if (hit) return hit;
    }}
    return null;
  }}

  globalThis.sessionStorage = {{ getItem() {{ return null; }}, setItem() {{}}, removeItem() {{}} }};
  globalThis.localStorage = {{ getItem() {{ return null; }}, setItem() {{}} }};
  globalThis.document = {{
    documentElement: {{ lang: "en" }},
    body: {{ getAttribute() {{ return null; }}, appendChild() {{}} }},
    title: "",
    getElementById: getEl,
    querySelector(s) {{ return s.startsWith("#") ? getEl(s.slice(1)) : null; }},
    querySelectorAll() {{ return []; }},
    addEventListener(e, fn) {{ (docListeners[e] = docListeners[e] || []).push(fn); }},
  }};
  globalThis.window = {{
    document: globalThis.document,
    location: {{ href: "https://spof-bench.uairi.org/play", pathname: "/play", search: "", hash: "" }},
    history: {{ replaceState() {{}} }},
    localStorage: globalThis.localStorage,
    addEventListener(e, fn) {{ (winListeners[e] = winListeners[e] || []).push(fn); }},
    dispatchEvent(evt) {{ for (const fn of winListeners[evt.type] || []) fn(evt); }},
    scrollTo() {{}},
  }};
  globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => payload }});

  new Function({bundle_json})();
  for (const fn of docListeners.DOMContentLoaded || []) fn();
  for (let i = 0; i < 12; i += 1) await Promise.resolve();

  getEl("btn-to-step2").click();
  getEl("btn-to-step3").click();
  payload.candidates.forEach((c, idx) => {{
    const btn = stage.querySelectorAll(".dec-btn").find(
      (b) => b.getAttribute("data-cid") === c.contract_id && b.getAttribute("data-dec") === choices[idx]
    );
    btn.click();
  }});
  getEl("play-submit").click();
  const enResult = result.innerHTML;
  window.SPOF_I18N.setLang("zh");
  const zhResult = result.innerHTML;
  return {{ enResult, zhResult }};
}}

(async () => {{
  const enrichedRes = await runChallenge(
    {enriched_json},
    ["accept", "reject", "accept_with_redundancy", "accept", "reject"]
  );
  const legacyRes = await runChallenge(
    {legacy_json},
    ["accept", "reject", "accept", "accept", "reject"]
  );
  __emit(JSON.stringify({{ enrichedRes, legacyRes }}));
}})();
"""
    driver_path = tmp_path / "play_phase4_driver.js"
    driver_path.write_text(driver, encoding="utf-8")
    proc = subprocess.run([binary, str(driver_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Driver failed:\n{proc.stderr}\n{proc.stdout}"
    out = json.loads([ln for ln in proc.stdout.splitlines() if ln.strip()][-1])

    en_html = out["enrichedRes"]["enResult"]
    zh_html = out["enrichedRes"]["zhResult"]

    # 22 benchmark models rendered (10 LLMs + 12 DMs)
    assert "Frontier LLM 0" in en_html and "Frontier LLM 9" in en_html
    assert "Decision Model 0" in en_html and "Decision Model 11" in en_html
    assert en_html.count("play-model-meta") == 22
    assert ">LLM<" in en_html and ">DM<" in en_html
    assert ">大模型<" in zh_html and ">决策模型<" in zh_html
    assert "Google" in en_html and "Perplexity" in en_html

    # Safe links rendered, unsafe URLs blocked
    assert 'href="/models/llm-model-0"' in en_html
    assert 'href="/replays?left=dm-model-0"' in en_html
    assert ">Report<" in en_html and ">Replay<" in en_html
    assert ">报告<" in zh_html and ">回放<" in zh_html
    assert "javascript:alert(1)" not in en_html
    assert "//evil.example/steal" not in en_html

    # Real counterfactual ΔV computed for ARBAR (+$148.5k) and model delta_v_k shown
    assert "Counterfactual ΔV (1,500-runoff)" in en_html
    assert "+$148.5k" in en_html
    assert "+$120.5k" in en_html
    assert "反事实 ΔV（1,500 次估值）" in zh_html
    assert "+$148.5k" in zh_html
    assert "NaN" not in en_html and "undefined" not in en_html

    # Legacy 8-model schema without delta_v_lookup or metadata renders cleanly
    legacy_en = out["legacyRes"]["enResult"]
    assert "Gemini 4 Neon (Med)" in legacy_en
    assert "Counterfactual ΔV (1,500-runoff)" not in legacy_en
    assert "play-model-links" not in legacy_en
    assert "NaN" not in legacy_en and "undefined" not in legacy_en
