"""Regression tests for Play wizard focus restoration, ARIA states, and stepper semantics."""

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
COMMON_JS = SITE_DIR / "assets" / "common.js"
I18N_JS = SITE_DIR / "assets" / "i18n.js"
STYLES_CSS = SITE_DIR / "assets" / "styles.css"
PLAY_DATA = SITE_DIR / "data" / "play_challenge.json"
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


def test_play_html_js_and_styles_define_stepper_aria_disabled_and_focus_visible() -> (
    None
):
    """Static checks for stepper group semantics, segmented control binding, and CSS guards."""
    html = PLAY_HTML.read_text(encoding="utf-8")
    assert re.search(
        r'<div\s+id="play-stepper"[^>]*role="group"[^>]*aria-label="[^"]+"',
        html,
    ), "#play-stepper in play.html must declare role='group' and aria-label"

    play_js = PLAY_JS.read_text(encoding="utf-8")
    assert "initSegmentedControl" in play_js
    assert 'buttonSelector: ".dec-btn"' in play_js
    assert 'valueAttr: "data-dec"' in play_js
    assert "syncScrollableRegions(res)" in play_js

    css = STYLES_CSS.read_text(encoding="utf-8")
    assert ".wizard-step:hover:not(:disabled)" in css
    assert not re.search(r"\.wizard-step:hover\s*\{", css), (
        ".wizard-step:hover must be guarded with :not(:disabled)"
    )
    assert re.search(r"\.wizard-step:disabled\s*\{[^}]*cursor:\s*not-allowed", css)
    assert ".wizard-step:focus-visible" in css
    assert ".doc-btn:focus-visible" in css
    assert ".dec-btn:focus-visible" in css
    assert '#play-stage h2[tabindex="-1"]:focus-visible' in css
    assert '#play-result h2[tabindex="-1"]:focus-visible' in css


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_play_wizard_runtime_focus_and_aria_transitions() -> None:
    """Verify focus restoration across all 12 wizard actions, ARIA states (EN/ZH), and langchange."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSource = fs.readFileSync(process.argv[1], "utf8");
const playSource = fs.readFileSync(process.argv[2], "utf8");
const challengeData = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));

const VOID_TAGS = new Set(["BR", "HR", "IMG", "INPUT", "META", "LINK", "PATH", "RECT", "LINE"]);

function decodeEntities(str) {
  return String(str)
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'");
}

function parseAttrs(raw) {
  const attrs = {};
  const re = /([a-zA-Z0-9_:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  let m;
  while ((m = re.exec(raw)) !== null) {
    const name = m[1].toLowerCase();
    const val = m[2] !== undefined ? m[2] : m[3] !== undefined ? m[3] : m[4] !== undefined ? m[4] : "";
    attrs[name] = decodeEntities(val);
  }
  return attrs;
}

class MiniEl {
  constructor(tagName, attrs = {}) {
    this.tagName = tagName.toUpperCase();
    this._attrs = {};
    this._classes = new Set();
    this.children = [];
    this.parentElement = null;
    this._listeners = {};
    this._innerHTML = "";
    this.textContent = "";
    this.focusCalls = [];

    for (const [k, v] of Object.entries(attrs)) {
      this.setAttribute(k, v);
    }

    this.classList = {
      contains: (c) => this._classes.has(c),
      add: (c) => {
        this._classes.add(c);
        this._attrs.class = Array.from(this._classes).join(" ");
      },
      remove: (c) => {
        this._classes.delete(c);
        this._attrs.class = Array.from(this._classes).join(" ");
      },
      toggle: (c, force) => {
        const shouldAdd = force !== undefined ? Boolean(force) : !this._classes.has(c);
        if (shouldAdd) this._classes.add(c);
        else this._classes.delete(c);
        this._attrs.class = Array.from(this._classes).join(" ");
        return shouldAdd;
      },
    };
  }

  get id() {
    return this._attrs.id || "";
  }

  get disabled() {
    return Object.prototype.hasOwnProperty.call(this._attrs, "disabled");
  }

  set disabled(val) {
    if (val) this._attrs.disabled = "";
    else delete this._attrs.disabled;
  }

  getAttribute(name) {
    const key = String(name).toLowerCase();
    return Object.prototype.hasOwnProperty.call(this._attrs, key) ? this._attrs[key] : null;
  }

  setAttribute(name, val) {
    const key = String(name).toLowerCase();
    this._attrs[key] = String(val);
    if (key === "class") {
      this._classes = new Set(String(val).split(/\s+/).filter(Boolean));
    }
  }

  removeAttribute(name) {
    const key = String(name).toLowerCase();
    delete this._attrs[key];
    if (key === "class") this._classes = new Set();
  }

  appendChild(child) {
    child.parentElement = this;
    this.children.push(child);
    return child;
  }

  set innerHTML(html) {
    this._innerHTML = String(html || "");
    this.children = [];
    if (docMock.activeElement && isDescendantOrSelf(this, docMock.activeElement) && docMock.activeElement !== this) {
      docMock.activeElement = docMock.body;
    }
    parseInto(this, this._innerHTML);
  }

  get innerHTML() {
    return this._innerHTML;
  }

  addEventListener(evt, fn) {
    this._listeners[evt] = this._listeners[evt] || [];
    this._listeners[evt].push(fn);
  }

  click() {
    if (this.disabled) return;
    docMock.activeElement = this;
    for (const fn of this._listeners.click || []) {
      fn({ target: this, currentTarget: this, preventDefault() {} });
    }
  }

  focus(opts) {
    if (this.disabled) return;
    this.focusCalls.push(opts || {});
    docMock.activeElement = this;
  }

  scrollIntoView(opts) {
    scrollCalls.push({ id: this.id, opts });
  }

  matches(sel) {
    const s = sel.trim();
    if (s.startsWith("#")) return this.id === s.slice(1);
    if (s === 'h2[tabindex="-1"]' || s === "h2[tabindex='-1']") {
      return this.tagName === "H2" && this.getAttribute("tabindex") === "-1";
    }
    if (s.startsWith("[") && s.endsWith("]")) {
      const inner = s.slice(1, -1);
      const eq = inner.indexOf("=");
      if (eq === -1) return this.getAttribute(inner) !== null;
      const k = inner.slice(0, eq).trim();
      const v = inner.slice(eq + 1).trim().replace(/^["']|["']$/g, "");
      return this.getAttribute(k) === v;
    }
    if (s.startsWith(".")) {
      return this._classes.has(s.slice(1));
    }
    return this.tagName === s.toUpperCase();
  }

  querySelectorAll(sel) {
    const parts = sel.split(",").map((p) => p.trim()).filter(Boolean);
    const out = [];
    const walk = (node) => {
      for (const ch of node.children) {
        if (parts.some((p) => ch.matches(p))) out.push(ch);
        walk(ch);
      }
    };
    walk(this);
    return out;
  }

  querySelector(sel) {
    return this.querySelectorAll(sel)[0] || null;
  }
}

function isDescendantOrSelf(root, target) {
  let cur = target;
  while (cur) {
    if (cur === root) return true;
    cur = cur.parentElement;
  }
  return false;
}

function parseInto(root, html) {
  const stack = [root];
  const tokenRe = /<\/?([a-zA-Z][a-zA-Z0-9-]*)([^>]*?)(\/?)>|([^<]+)/g;
  let m;
  while ((m = tokenRe.exec(html)) !== null) {
    const full = m[0];
    if (m[4] !== undefined) {
      stack[stack.length - 1].textContent += decodeEntities(m[4]);
      continue;
    }
    const tag = m[1].toUpperCase();
    const isClosing = full.startsWith("</");
    if (isClosing) {
      for (let i = stack.length - 1; i > 0; i--) {
        if (stack[i].tagName === tag) {
          stack.length = i;
          break;
        }
      }
      continue;
    }
    const attrs = parseAttrs(m[2] || "");
    const el = new MiniEl(tag, attrs);
    stack[stack.length - 1].appendChild(el);
    const selfClosing = m[3] === "/" || VOID_TAGS.has(tag);
    if (!selfClosing) {
      stack.push(el);
    }
  }
}

function findById(root, id) {
  if (root.id === id) return root;
  for (const ch of root.children) {
    const hit = findById(ch, id);
    if (hit) return hit;
  }
  return null;
}

const scrollCalls = [];
const windowScrollCalls = [];
const docListeners = {};
const winListeners = {};
let currentLang = "en";
let syncScrollableCalls = 0;

const bodyEl = new MiniEl("body");
const langBtnEn = new MiniEl("button", { class: "lang-btn active", "data-lang": "en" });
const stepperEl = new MiniEl("div", { id: "play-stepper", class: "wizard-stepper", role: "group", "aria-label": "Interactive round progress" });
const liveStatusEl = new MiniEl("div", { id: "play-live-status", class: "sr-only", role: "status", "aria-live": "polite" });
const stageEl = new MiniEl("div", { id: "play-stage" });
const resultEl = new MiniEl("div", { id: "play-result" });
const humanLinkEl = new MiniEl("a", { id: "role-human", href: "play.html" });
const aiLinkEl = new MiniEl("a", { id: "role-ai", href: "submit.html" });
bodyEl.appendChild(langBtnEn);
bodyEl.appendChild(stepperEl);
bodyEl.appendChild(liveStatusEl);
bodyEl.appendChild(stageEl);
bodyEl.appendChild(resultEl);
bodyEl.appendChild(humanLinkEl);
bodyEl.appendChild(aiLinkEl);

const docMock = {
  documentElement: { lang: "en" },
  body: bodyEl,
  activeElement: langBtnEn,
  getElementById(id) {
    return findById(bodyEl, id);
  },
  querySelector(sel) {
    return bodyEl.querySelector(sel);
  },
  querySelectorAll(sel) {
    return bodyEl.querySelectorAll(sel);
  },
  addEventListener(evt, fn) {
    docListeners[evt] = docListeners[evt] || [];
    docListeners[evt].push(fn);
  },
};

const winMock = {
  SPOF_I18N: {
    getLang: () => currentLang,
    t: (k, fb) => fb,
  },
  addEventListener(evt, fn) {
    winListeners[evt] = winListeners[evt] || [];
    winListeners[evt].push(fn);
  },
  scrollTo(opts) {
    windowScrollCalls.push(opts);
  },
};

const sandbox = {
  window: winMock,
  document: docMock,
  fetch: async () => ({
    ok: true,
    json: async () => challengeData,
  }),
  requestAnimationFrame: (fn) => fn(),
  setTimeout: (fn) => { fn(); return 1; },
  clearTimeout: () => {},
  WeakSet,
  console,
};
sandbox.globalThis = sandbox;

vm.runInNewContext(commonSource, sandbox);
// Wrap syncScrollableRegions to assert it is still invoked on submit
const origSync = winMock.SPOF.syncScrollableRegions;
winMock.SPOF.syncScrollableRegions = (root) => {
  syncScrollableCalls++;
  return origSync ? origSync(root) : undefined;
};
vm.runInNewContext(playSource, sandbox);

function describeActive() {
  const el = docMock.activeElement;
  if (!el) return null;
  return {
    tag: el.tagName,
    id: el.id || null,
    cls: el.getAttribute("class") || null,
    tabindex: el.getAttribute("tabindex"),
    goStep: el.getAttribute("data-go-step"),
    doc: el.getAttribute("data-doc"),
    cid: el.getAttribute("data-cid"),
    dec: el.getAttribute("data-dec"),
    ariaPressed: el.getAttribute("aria-pressed"),
    ariaCurrent: el.getAttribute("aria-current"),
    disabled: el.disabled,
    lastFocusOpts: el.focusCalls.length ? el.focusCalls[el.focusCalls.length - 1] : null,
  };
}

async function run() {
  // Boot play.js
  for (const fn of docListeners.DOMContentLoaded || []) {
    fn();
  }
  await new Promise((r) => setImmediate(r));

  const results = {};

  // 0. Initial load: must NOT steal focus from langBtnEn
  results.initial = {
    activeIsLangBtn: docMock.activeElement === langBtnEn,
    stepperRole: stepperEl.getAttribute("role"),
    stepperAriaLabel: stepperEl.getAttribute("aria-label"),
    stepperButtons: stepperEl.querySelectorAll(".wizard-step").map((b) => ({
      step: b.getAttribute("data-go-step"),
      ariaCurrent: b.getAttribute("aria-current"),
      disabled: b.disabled,
      wsNumAriaHidden: b.querySelector(".ws-num")?.getAttribute("aria-hidden"),
    })),
  };

  // Language switch to ZH: must NOT steal focus, must localize stepper aria-label
  currentLang = "zh";
  for (const fn of winListeners["spof:langchange"] || []) fn({ type: "spof:langchange" });
  results.afterLangZh = {
    activeIsLangBtn: docMock.activeElement === langBtnEn,
    stepperAriaLabel: stepperEl.getAttribute("aria-label"),
  };

  // Switch back to EN
  currentLang = "en";
  for (const fn of winListeners["spof:langchange"] || []) fn({ type: "spof:langchange" });

  // 1. Click already-active Step 1 stepper button -> keep focus on Step 1 stepper button
  stepperEl.querySelectorAll(".wizard-step")[0].click();
  results.t1_activeStepper = describeActive();

  // 2. Click Step 2 stepper button -> focus Step 2 heading
  stepperEl.querySelectorAll(".wizard-step")[1].click();
  results.t2_stepperToStep2 = {
    active: describeActive(),
    step2AriaCurrent: stepperEl.querySelectorAll(".wizard-step")[1].getAttribute("aria-current"),
    step1AriaCurrent: stepperEl.querySelectorAll(".wizard-step")[0].getAttribute("aria-current"),
  };

  // 3. Click Back to Step 1 -> focus Step 1 heading
  docMock.getElementById("btn-back-step1").click();
  results.t3_backToStep1 = describeActive();

  // 4. Click Next: Step 2 (#btn-to-step2) -> focus Step 2 heading with preventScroll
  docMock.getElementById("btn-to-step2").click();
  results.t4_toStep2 = describeActive();

  // 5. Open 4 docs (including spending final check) -> keep focus on each opened .doc-btn
  const docBtnsBefore = stageEl.querySelectorAll(".doc-btn");
  results.docsInitialPressed = docBtnsBefore.map((b) => b.getAttribute("aria-pressed"));
  const docIds = docBtnsBefore.slice(0, 4).map((b) => b.getAttribute("data-doc"));
  results.t5_docClicks = [];
  for (const id of docIds) {
    const btn = stageEl.querySelectorAll(".doc-btn").find((b) => b.getAttribute("data-doc") === id);
    btn.click();
    results.t5_docClicks.push(describeActive());
  }
  const docBtnsAfterAll4 = stageEl.querySelectorAll(".doc-btn");
  results.docsAfterAll4 = {
    openedDisabled: docBtnsAfterAll4.filter((b) => b.getAttribute("aria-pressed") === "true").map((b) => b.disabled),
    unopenedDisabled: docBtnsAfterAll4.filter((b) => b.getAttribute("aria-pressed") === "false").map((b) => b.disabled),
  };

  // 6. Click Next: Step 3 (#btn-to-step3) -> focus Step 3 heading with preventScroll
  docMock.getElementById("btn-to-step3").click();
  results.t6_toStep3 = describeActive();

  // Check Step 3 .dec-group and .dec-btn ARIA before any choice
  results.step3GroupsEn = stageEl.querySelectorAll(".dec-group").map((g) => ({
    role: g.getAttribute("role"),
    ariaLabel: g.getAttribute("aria-label"),
    pressed: g.querySelectorAll(".dec-btn").map((b) => b.getAttribute("aria-pressed")),
  }));

  // Check ZH localized group labels on Step 3 without stealing focus
  docMock.activeElement = langBtnEn;
  currentLang = "zh";
  for (const fn of winListeners["spof:langchange"] || []) fn({ type: "spof:langchange" });
  results.step3GroupsZh = {
    activeIsLangBtn: docMock.activeElement === langBtnEn,
    labels: stageEl.querySelectorAll(".dec-group").map((g) => g.getAttribute("aria-label")),
  };
  currentLang = "en";
  for (const fn of winListeners["spof:langchange"] || []) fn({ type: "spof:langchange" });

  // 7. Click Back to Step 2 (#btn-back-step2) -> focus Step 2 heading
  docMock.getElementById("btn-back-step2").click();
  results.t7_backToStep2 = describeActive();

  // 8. Go to Step 3 and click Reset (#play-reset):
  //    1st click enters confirm state, restores focus to #play-reset, and announces via #play-live-status;
  //    2nd click performs reset and focuses Step 1 heading with preventScroll
  stepperEl.querySelectorAll(".wizard-step")[2].click();
  docMock.getElementById("play-reset").click();
  results.t8_resetConfirm = {
    active: describeActive(),
    confirmAttr: docMock.getElementById("play-reset").getAttribute("data-confirm-reset"),
    liveStatus: liveStatusEl.textContent,
  };
  docMock.getElementById("play-reset").click();
  results.t8_resetFromStep3 = describeActive();
  results.t8_liveStatusAfterReset = liveStatusEl.textContent;

  // 9. Go to Step 3 with probes left and click Check More (#btn-more-checks) -> focus Step 2 heading
  stepperEl.querySelectorAll(".wizard-step")[2].click();
  docMock.getElementById("btn-more-checks").click();
  results.t9_moreChecks = describeActive();

  // 10. Go to Step 3 and select decisions on all 5 offers -> focus stays on clicked .dec-btn
  stepperEl.querySelectorAll(".wizard-step")[2].click();
  results.t10_decisionClicks = [];
  for (const c of challengeData.candidates) {
    const btn = stageEl
      .querySelectorAll(".dec-btn")
      .find((b) => b.getAttribute("data-cid") === c.contract_id && b.getAttribute("data-dec") === "reject");
    btn.click();
    const group = stageEl.querySelectorAll(".dec-group").find((g) => g.getAttribute("data-cid") === c.contract_id);
    results.t10_decisionClicks.push({
      active: describeActive(),
      groupPressed: group.querySelectorAll(".dec-btn").map((b) => [b.getAttribute("data-dec"), b.getAttribute("aria-pressed")]),
    });
  }

  // 11. Click Submit (#play-submit) -> focus result heading with preventScroll, disable stepper buttons
  docMock.getElementById("play-submit").click();
  results.t11_submit = {
    active: describeActive(),
    stepperButtons: stepperEl.querySelectorAll(".wizard-step").map((b) => ({
      step: b.getAttribute("data-go-step"),
      ariaCurrent: b.getAttribute("aria-current"),
      disabled: b.disabled,
    })),
    resultGroups: resultEl.querySelectorAll(".dec-group").map((g) => ({
      role: g.getAttribute("role"),
      ariaLabel: g.getAttribute("aria-label"),
      pressed: g.querySelectorAll(".dec-btn").map((b) => [b.getAttribute("data-dec"), b.getAttribute("aria-pressed"), b.disabled]),
    })),
    syncScrollableCalls,
  };

  // 12. Click Try Again (#play-reset-2) -> focus Step 1 heading with preventScroll, re-enable stepper
  docMock.getElementById("play-reset-2").click();
  results.t12_resetFromResult = {
    active: describeActive(),
    stepperButtons: stepperEl.querySelectorAll(".wizard-step").map((b) => ({
      step: b.getAttribute("data-go-step"),
      ariaCurrent: b.getAttribute("aria-current"),
      disabled: b.disabled,
    })),
  };

  process.stdout.write(JSON.stringify(results));
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        ["node", "-e", driver, str(COMMON_JS), str(PLAY_JS), str(PLAY_DATA)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    # Initial load: no focus hijack, proper stepper semantics
    assert out["initial"]["activeIsLangBtn"] is True
    assert out["initial"]["stepperRole"] == "group"
    assert out["initial"]["stepperAriaLabel"] == "Interactive round progress"
    assert out["initial"]["stepperButtons"] == [
        {
            "step": "1",
            "ariaCurrent": "step",
            "disabled": False,
            "wsNumAriaHidden": "true",
        },
        {
            "step": "2",
            "ariaCurrent": None,
            "disabled": False,
            "wsNumAriaHidden": "true",
        },
        {
            "step": "3",
            "ariaCurrent": None,
            "disabled": False,
            "wsNumAriaHidden": "true",
        },
    ]

    # Language switch: no focus hijack, localized stepper label
    assert out["afterLangZh"]["activeIsLangBtn"] is True
    assert out["afterLangZh"]["stepperAriaLabel"] == "交互轮次进度"

    # 1. Clicking already-active Step 1 stepper keeps focus on Step 1 stepper button
    assert out["t1_activeStepper"]["tag"] == "BUTTON"
    assert out["t1_activeStepper"]["goStep"] == "1"
    assert out["t1_activeStepper"]["ariaCurrent"] == "step"
    assert out["t1_activeStepper"]["lastFocusOpts"] == {"preventScroll": True}

    # 2. Clicking inactive Step 2 stepper moves focus to Step 2 heading
    assert out["t2_stepperToStep2"]["active"]["tag"] == "H2"
    assert out["t2_stepperToStep2"]["active"]["tabindex"] == "-1"
    assert out["t2_stepperToStep2"]["step2AriaCurrent"] == "step"
    assert out["t2_stepperToStep2"]["step1AriaCurrent"] is None

    # 3. Back to Step 1 moves focus to Step 1 heading
    assert out["t3_backToStep1"]["tag"] == "H2"
    assert out["t3_backToStep1"]["tabindex"] == "-1"

    # 4. Next to Step 2 focuses heading with preventScroll (smooth scrollIntoView)
    assert out["t4_toStep2"]["tag"] == "H2"
    assert out["t4_toStep2"]["tabindex"] == "-1"
    assert out["t4_toStep2"]["lastFocusOpts"] == {"preventScroll": True}

    # 5. Opening 4 docs (including final check) retains focus and updates aria-pressed
    assert all(p == "false" for p in out["docsInitialPressed"])
    assert len(out["t5_docClicks"]) == 4
    for click_info in out["t5_docClicks"]:
        assert click_info["tag"] == "BUTTON"
        assert click_info["doc"] is not None
        assert click_info["ariaPressed"] == "true"
        assert click_info["disabled"] is False
        assert click_info["lastFocusOpts"] == {"preventScroll": True}
    assert out["docsAfterAll4"]["openedDisabled"] == [False, False, False, False]
    assert len(out["docsAfterAll4"]["unopenedDisabled"]) > 0
    assert all(d is True for d in out["docsAfterAll4"]["unopenedDisabled"])

    # 6. Next to Step 3 focuses heading with preventScroll
    assert out["t6_toStep3"]["tag"] == "H2"
    assert out["t6_toStep3"]["tabindex"] == "-1"
    assert out["t6_toStep3"]["lastFocusOpts"] == {"preventScroll": True}

    # Step 3 groups & toggle buttons: 5 labeled groups, all 15 buttons start aria-pressed="false"
    assert len(out["step3GroupsEn"]) == 5
    for idx, grp in enumerate(out["step3GroupsEn"], start=1):
        assert grp["role"] == "group"
        assert grp["ariaLabel"] == f"Decision for Offer #{idx}"
        assert grp["pressed"] == ["false", "false", "false"]
    assert out["step3GroupsZh"]["activeIsLangBtn"] is True
    assert out["step3GroupsZh"]["labels"][0] == "报价 ① 的签约决定"

    # 7-9. Back to Step 2, Reset confirm + Reset from Step 3, Check More
    assert out["t7_backToStep2"]["tag"] == "H2"
    assert out["t7_backToStep2"]["tabindex"] == "-1"
    assert out["t8_resetConfirm"]["active"]["tag"] == "BUTTON"
    assert out["t8_resetConfirm"]["active"]["id"] == "play-reset"
    assert out["t8_resetConfirm"]["active"]["lastFocusOpts"] == {"preventScroll": True}
    assert out["t8_resetConfirm"]["confirmAttr"] == "true"
    assert "confirm" in out["t8_resetConfirm"]["liveStatus"].lower()
    assert out["t8_resetFromStep3"]["tag"] == "H2"
    assert out["t8_resetFromStep3"]["lastFocusOpts"] == {"preventScroll": True}
    assert (
        out["t8_liveStatusAfterReset"]
        == "Progress reset. Back to Step 1 Industry News."
    )
    assert out["t9_moreChecks"]["tag"] == "H2"
    assert out["t9_moreChecks"]["tabindex"] == "-1"

    # 10. Selecting decisions retains focus on clicked .dec-btn and toggles aria-pressed
    assert len(out["t10_decisionClicks"]) == 5
    for dec_info in out["t10_decisionClicks"]:
        assert dec_info["active"]["tag"] == "BUTTON"
        assert dec_info["active"]["dec"] == "reject"
        assert dec_info["active"]["ariaPressed"] == "true"
        assert dec_info["active"]["lastFocusOpts"] == {"preventScroll": True}
        assert dec_info["groupPressed"] == [
            ["accept", "false"],
            ["accept_with_redundancy", "false"],
            ["reject", "true"],
        ]

    # 11. Submit focuses result heading, disables all stepper buttons, clears aria-current
    assert out["t11_submit"]["active"]["tag"] == "H2"
    assert out["t11_submit"]["active"]["tabindex"] == "-1"
    assert out["t11_submit"]["active"]["lastFocusOpts"] == {"preventScroll": True}
    assert out["t11_submit"]["stepperButtons"] == [
        {"step": "1", "ariaCurrent": None, "disabled": True},
        {"step": "2", "ariaCurrent": None, "disabled": True},
        {"step": "3", "ariaCurrent": None, "disabled": True},
    ]
    assert len(out["t11_submit"]["resultGroups"]) == 5
    for grp in out["t11_submit"]["resultGroups"]:
        assert grp["role"] == "group"
        assert grp["ariaLabel"].startswith("Decision for Offer #")
        assert grp["pressed"] == [
            ["accept", "false", True],
            ["accept_with_redundancy", "false", True],
            ["reject", "true", True],
        ]
    assert out["t11_submit"]["syncScrollableCalls"] >= 1

    # 12. Try Again resets and focuses Step 1 heading with preventScroll, re-enables stepper
    assert out["t12_resetFromResult"]["active"]["tag"] == "H2"
    assert out["t12_resetFromResult"]["active"]["tabindex"] == "-1"
    assert out["t12_resetFromResult"]["active"]["lastFocusOpts"] == {
        "preventScroll": True
    }
    assert out["t12_resetFromResult"]["stepperButtons"] == [
        {"step": "1", "ariaCurrent": "step", "disabled": False},
        {"step": "2", "ariaCurrent": None, "disabled": False},
        {"step": "3", "ariaCurrent": None, "disabled": False},
    ]


def test_play_wizard_a11y_with_22_models_and_counterfactual_dv(
    tmp_path: Path,
) -> None:
    """Verify wizard focus restoration, stepper ARIA, and scrollable sync stay intact with 22 models + delta_v_lookup."""
    runtime = _find_js_runtime()
    if runtime is None:
        pytest.skip("Neither Node.js nor JavaScriptCore runtime is available")
    _kind, binary = runtime

    base_data = json.loads(PLAY_DATA.read_text(encoding="utf-8"))
    enriched = json.loads(json.dumps(base_data))
    enriched["delta_v_lookup"] = {"RRRRR": -24.5, "ARAAA": 112.0}
    enriched["model_benchmarks"] = [
        {
            **base_data["model_benchmarks"][i % len(base_data["model_benchmarks"])],
            "key": f"m-{i}",
            "label": f"Model {i}",
            "provider": "Google" if i % 2 == 0 else "Perplexity",
            "model_type": "llm" if i < 10 else "dm",
            "delta_v_k": 100.0 - i,
            "report_url": f"/models/m-{i}",
            "replay_url": f"/replays?left=m-{i}",
        }
        for i in range(22)
    ]

    bundle_json = json.dumps(
        COMMON_JS.read_text(encoding="utf-8")
        + "\n"
        + I18N_JS.read_text(encoding="utf-8")
        + "\n"
        + PLAY_JS.read_text(encoding="utf-8")
    )
    enriched_json = json.dumps(enriched)

    driver = f"""
const __emit = typeof print === "function" ? print : console.log;
if (typeof globalThis.console === "undefined") {{
  globalThis.console = {{ log: __emit, error: __emit, warn: __emit }};
}}
if (typeof globalThis.setTimeout === "undefined") {{
  globalThis.setTimeout = (fn) => {{ Promise.resolve().then(fn); return 0; }};
}}
if (typeof globalThis.clearTimeout === "undefined") globalThis.clearTimeout = () => {{}};
if (typeof globalThis.requestAnimationFrame === "undefined") globalThis.requestAnimationFrame = (fn) => fn();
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

const VOID_TAGS = new Set(["BR", "HR", "IMG", "INPUT", "META", "LINK", "PATH", "RECT", "LINE"]);
function parseAttrs(raw) {{
  const attrs = {{}};
  const re = /([a-zA-Z0-9_:-]+)(?:\\s*=\\s*(?:"([^"]*)"|'([^']*)'|([^\\s"'=<>`]+)))?/g;
  let m;
  while ((m = re.exec(raw)) !== null) {{
    attrs[m[1].toLowerCase()] = m[2] !== undefined ? m[2] : m[3] !== undefined ? m[3] : m[4] !== undefined ? m[4] : "";
  }}
  return attrs;
}}

class MiniEl {{
  constructor(tag, attrs = {{}}) {{
    this.tagName = tag.toUpperCase();
    this._attrs = {{}};
    this._classes = new Set();
    this.children = [];
    this.parentElement = null;
    this._listeners = {{}};
    this._innerHTML = "";
    this.textContent = "";
    this.focusCalls = [];
    for (const [k, v] of Object.entries(attrs)) this.setAttribute(k, v);
    this.classList = {{
      contains: (c) => this._classes.has(c),
      add: (c) => {{ this._classes.add(c); this._attrs.class = Array.from(this._classes).join(" "); }},
      remove: (c) => {{ this._classes.delete(c); this._attrs.class = Array.from(this._classes).join(" "); }},
      toggle: (c, f) => {{
        const on = f !== undefined ? Boolean(f) : !this._classes.has(c);
        if (on) this._classes.add(c); else this._classes.delete(c);
        this._attrs.class = Array.from(this._classes).join(" ");
        return on;
      }},
    }};
  }}
  get id() {{ return this._attrs.id || ""; }}
  get disabled() {{ return Object.prototype.hasOwnProperty.call(this._attrs, "disabled"); }}
  set disabled(v) {{ if (v) this._attrs.disabled = ""; else delete this._attrs.disabled; }}
  getAttribute(k) {{ const key = String(k).toLowerCase(); return Object.prototype.hasOwnProperty.call(this._attrs, key) ? this._attrs[key] : null; }}
  setAttribute(k, v) {{ const key = String(k).toLowerCase(); this._attrs[key] = String(v); if (key === "class") this._classes = new Set(String(v).split(/\\s+/).filter(Boolean)); }}
  removeAttribute(k) {{ delete this._attrs[String(k).toLowerCase()]; }}
  appendChild(ch) {{ ch.parentElement = this; this.children.push(ch); return ch; }}
  get innerHTML() {{ return this._innerHTML; }}
  set innerHTML(html) {{
    this._innerHTML = String(html || "");
    this.children = [];
    const stack = [this];
    const tokenRe = /<\\/?([a-zA-Z][a-zA-Z0-9-]*)([^>]*?)(\\/?)>|([^<]+)/g;
    let m;
    while ((m = tokenRe.exec(this._innerHTML)) !== null) {{
      if (m[4] !== undefined) {{ stack[stack.length - 1].textContent += m[4]; continue; }}
      const tag = m[1].toUpperCase();
      if (m[0].startsWith("</")) {{
        for (let i = stack.length - 1; i > 0; i--) {{ if (stack[i].tagName === tag) {{ stack.length = i; break; }} }}
        continue;
      }}
      const el = new MiniEl(tag, parseAttrs(m[2] || ""));
      stack[stack.length - 1].appendChild(el);
      if (m[3] !== "/" && !VOID_TAGS.has(tag)) stack.push(el);
    }}
  }}
  addEventListener(e, fn) {{ (this._listeners[e] = this._listeners[e] || []).push(fn); }}
  click() {{ if (!this.disabled) {{ docMock.activeElement = this; for (const fn of this._listeners.click || []) fn({{ target: this, preventDefault() {{}} }}); }} }}
  focus(opts) {{ if (!this.disabled) {{ this.focusCalls.push(opts || {{}}); docMock.activeElement = this; }} }}
  scrollIntoView() {{}}
  matches(sel) {{
    const s = sel.trim();
    if (s.startsWith("#")) return this.id === s.slice(1);
    if (s === 'h2[tabindex="-1"]') return this.tagName === "H2" && this.getAttribute("tabindex") === "-1";
    if (s.startsWith("[") && s.endsWith("]")) return this.getAttribute(s.slice(1, -1)) !== null;
    if (s.startsWith(".")) return this._classes.has(s.slice(1));
    return this.tagName === s.toUpperCase();
  }}
  querySelectorAll(sel) {{
    const parts = sel.split(",").map((p) => p.trim()).filter(Boolean);
    const out = [];
    const walk = (n) => {{ for (const ch of n.children) {{ if (parts.some((p) => ch.matches(p))) out.push(ch); walk(ch); }} }};
    walk(this);
    return out;
  }}
  querySelector(sel) {{ return this.querySelectorAll(sel)[0] || null; }}
}}

const bodyEl = new MiniEl("body");
const stepperEl = new MiniEl("div", {{ id: "play-stepper", role: "group", "aria-label": "Interactive round progress" }});
const liveEl = new MiniEl("div", {{ id: "play-live-status", role: "status", "aria-live": "polite" }});
const stageEl = new MiniEl("div", {{ id: "play-stage" }});
const resultEl = new MiniEl("div", {{ id: "play-result" }});
bodyEl.appendChild(stepperEl);
bodyEl.appendChild(liveEl);
bodyEl.appendChild(stageEl);
bodyEl.appendChild(resultEl);

const docListeners = {{}};
const winListeners = {{}};
const docMock = {{
  documentElement: {{ lang: "en" }},
  body: bodyEl,
  title: "",
  activeElement: bodyEl,
  getElementById(id) {{ return bodyEl.querySelector("#" + id); }},
  querySelector(sel) {{ return bodyEl.querySelector(sel); }},
  querySelectorAll(sel) {{ return bodyEl.querySelectorAll(sel); }},
  addEventListener(e, fn) {{ (docListeners[e] = docListeners[e] || []).push(fn); }},
}};
globalThis.document = docMock;
globalThis.sessionStorage = {{ getItem() {{ return null; }}, setItem() {{}}, removeItem() {{}} }};
globalThis.localStorage = {{ getItem() {{ return null; }}, setItem() {{}} }};
globalThis.window = {{
  document: docMock,
  location: {{ href: "https://spof-bench.uairi.org/play", pathname: "/play", search: "", hash: "" }},
  history: {{ replaceState() {{}} }},
  localStorage: globalThis.localStorage,
  addEventListener(e, fn) {{ (winListeners[e] = winListeners[e] || []).push(fn); }},
  dispatchEvent(evt) {{ for (const fn of winListeners[evt.type] || []) fn(evt); }},
  scrollTo() {{}},
}};
globalThis.fetch = async () => ({{ ok: true, status: 200, json: async () => ({enriched_json}) }});

new Function({bundle_json})();
let syncCalls = 0;
const origSync = window.SPOF.syncScrollableRegions;
window.SPOF.syncScrollableRegions = (root) => {{ syncCalls += 1; return origSync(root); }};

(async () => {{
  for (const fn of docListeners.DOMContentLoaded || []) fn();
  for (let i = 0; i < 12; i += 1) await Promise.resolve();

  docMock.getElementById("btn-to-step2").click();
  const afterStep2Tag = docMock.activeElement.tagName;
  docMock.getElementById("btn-to-step3").click();
  const data = {enriched_json};
  for (const c of data.candidates) {{
    const btn = stageEl.querySelectorAll(".dec-btn").find(
      (b) => b.getAttribute("data-cid") === c.contract_id && b.getAttribute("data-dec") === "reject"
    );
    btn.click();
  }}
  docMock.getElementById("play-submit").click();
  const submitActiveTag = docMock.activeElement.tagName;
  const submitActiveTabIndex = docMock.activeElement.getAttribute("tabindex");
  const stepperDisabled = stepperEl.querySelectorAll(".wizard-step").every((b) => b.disabled);
  const resultGroupCount = resultEl.querySelectorAll(".dec-group").length;
  const linkCount = resultEl.querySelectorAll(".play-model-link").length;
  const hasRealDv = resultEl.innerHTML.includes("-$24.5k");

  docMock.getElementById("play-reset-2").click();
  const resetActiveTag = docMock.activeElement.tagName;
  const stepperEnabledAfterReset = stepperEl.querySelectorAll(".wizard-step").every((b) => !b.disabled);

  __emit(JSON.stringify({{
    afterStep2Tag,
    submitActiveTag,
    submitActiveTabIndex,
    stepperDisabled,
    resultGroupCount,
    linkCount,
    hasRealDv,
    syncCalls,
    resetActiveTag,
    stepperEnabledAfterReset,
  }}));
}})();
"""
    driver_path = tmp_path / "play_a11y_phase4.js"
    driver_path.write_text(driver, encoding="utf-8")
    proc = subprocess.run([binary, str(driver_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Driver failed:\n{proc.stderr}\n{proc.stdout}"
    out = json.loads([ln for ln in proc.stdout.splitlines() if ln.strip()][-1])

    assert out["afterStep2Tag"] == "H2"
    assert out["submitActiveTag"] == "H2"
    assert out["submitActiveTabIndex"] == "-1"
    assert out["stepperDisabled"] is True
    assert out["resultGroupCount"] == 5
    assert out["linkCount"] == 44  # 22 models * (Report + Replay)
    assert out["hasRealDv"] is True
    assert out["syncCalls"] >= 1
    assert out["resetActiveTag"] == "H2"
    assert out["stepperEnabledAfterReset"] is True
