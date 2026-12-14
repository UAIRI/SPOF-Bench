"""Regression tests for static site copy buttons (`data-copy-target` and `data-copy`)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
COMMON_JS = SITE_DIR / "assets" / "common.js"


class _SiteCopyHTMLParser(HTMLParser):
    """Collects element IDs, their text content, copy-button attributes, and script sources."""

    def __init__(self) -> None:
        super().__init__()
        self.copy_targets: list[str] = []
        self.ids: set[str] = set()
        self.text_by_id: dict[str, list[str]] = {}
        self.scripts: list[str] = []
        self._id_stack: list[str | None] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id:
            self.ids.add(elem_id)
            self.text_by_id.setdefault(elem_id, [])
        self._id_stack.append(elem_id)

        target = attr_map.get("data-copy-target")
        if target is not None:
            self.copy_targets.append(target)

        if tag == "script" and attr_map.get("src"):
            self.scripts.append(attr_map["src"] or "")

    def handle_endtag(self, tag: str) -> None:
        if self._id_stack:
            self._id_stack.pop()

    def handle_data(self, data: str) -> None:
        for elem_id in self._id_stack:
            if elem_id:
                self.text_by_id[elem_id].append(data)


def _parse_html(path: Path) -> _SiteCopyHTMLParser:
    parser = _SiteCopyHTMLParser()
    parser.feed(path.read_text(encoding="utf-8"))
    return parser


def test_site_copy_targets_match_existing_element_ids() -> None:
    """Every data-copy-target on index.html and submit.html must reference a non-empty element ID."""
    expected_pages = {
        "index.html": ["home-bibtex"],
        "submit.html": [
            "cmd-setup",
            "cmd-inspect",
            "cmd-cli",
            "cmd-dm",
            "cmd-verify",
            "bibtex-block",
        ],
    }

    for filename, expected_targets in expected_pages.items():
        page = SITE_DIR / filename
        assert page.exists(), f"Missing expected site page: {page}"
        parsed = _parse_html(page)

        assert parsed.copy_targets == expected_targets, (
            f"{filename}: expected copy targets {expected_targets}, found {parsed.copy_targets}"
        )
        assert any(src.endswith("assets/common.js") for src in parsed.scripts), (
            f"{filename} must load assets/common.js"
        )

        for raw_target in parsed.copy_targets:
            target_id = raw_target.strip().lstrip("#")
            assert target_id in parsed.ids, (
                f"{filename}: data-copy-target='{raw_target}' does not match any element id"
            )
            text = "".join(parsed.text_by_id.get(target_id, [])).strip()
            assert text, f"{filename}: target element #{target_id} has empty text content"


def test_common_js_binds_data_copy_target_and_resolves_ids() -> None:
    """site/assets/common.js must bind [data-copy-target] on DOMContentLoaded and resolve bare IDs."""
    js = COMMON_JS.read_text(encoding="utf-8")
    assert "function bindCopyButtons()" in js
    assert re.search(r'querySelectorAll\(\s*["\']\[data-copy\],\s*\[data-copy-target\]["\']\s*\)', js)
    assert 'getAttribute("data-copy-target")' in js
    assert "document.getElementById(" in js
    assert 'addEventListener("DOMContentLoaded"' in js
    assert "bindCopyButtons()" in js


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_common_js_copy_handler_runtime_behavior() -> None:
    """Verify bindCopyButtons runtime behavior for bare IDs, #-IDs, missing targets, data-copy, and fallback."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSource = fs.readFileSync(process.argv[1], "utf8");

function makeButton(attrs) {
  const listeners = {};
  return {
    dataset: {},
    getAttribute(name) {
      return Object.prototype.hasOwnProperty.call(attrs, name) ? attrs[name] : null;
    },
    addEventListener(evt, fn) {
      listeners[evt] = listeners[evt] || [];
      listeners[evt].push(fn);
    },
    click() {
      for (const fn of listeners.click || []) fn();
    },
  };
}

function runScenario({ failClipboard }) {
  const copied = [];
  const execCopied = [];
  const toasts = [];
  let domReadyCb = null;

  const elementsById = {
    "home-bibtex": { id: "home-bibtex", textContent: "  @misc{spofbench2026uairi}\n" },
    "cmd-setup": { id: "cmd-setup", textContent: "  pip install spof-bench  " },
  };

  const buttons = {
    bareTarget: makeButton({ "data-copy-target": "home-bibtex" }),
    hashTarget: makeButton({ "data-copy-target": "#cmd-setup", "data-copy-msg": "Command copied!" }),
    missingTarget: makeButton({ "data-copy-target": "does-not-exist" }),
    hashOnlyTarget: makeButton({ "data-copy-target": "#" }),
    literalCopy: makeButton({ "data-copy": "plain-literal-value" }),
    selectorCopy: makeButton({ "data-copy": "#home-bibtex" }),
  };

  let toastEl = null;
  const bodyChildren = [];

  const documentMock = {
    body: {
      appendChild(el) {
        bodyChildren.push(el);
        if (el.id === "spof-toast") toastEl = el;
      },
      removeChild(el) {
        const idx = bodyChildren.indexOf(el);
        if (idx >= 0) bodyChildren.splice(idx, 1);
      },
    },
    createElement(tag) {
      const classes = new Set();
      return {
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        value: "",
        _textContent: "",
        get textContent() {
          return this._textContent;
        },
        set textContent(v) {
          this._textContent = v;
          if (this.id === "spof-toast") toasts.push(v);
        },
        classList: {
          add(c) { classes.add(c); },
          remove(c) { classes.delete(c); },
          contains(c) { return classes.has(c); },
        },
        select() {},
      };
    },
    getElementById(id) {
      if (id === "spof-toast") return toastEl;
      return elementsById[id] || null;
    },
    querySelector(sel) {
      if (sel.startsWith("#")) return elementsById[sel.slice(1)] || null;
      return null;
    },
    querySelectorAll(sel) {
      if (sel.includes("[data-copy-target]")) {
        return Object.values(buttons);
      }
      return [];
    },
    execCommand(cmd) {
      if (cmd === "copy") {
        const ta = bodyChildren.find((el) => el.tagName === "TEXTAREA");
        if (ta) execCopied.push(ta.value);
      }
      return true;
    },
    addEventListener(evt, fn) {
      if (evt === "DOMContentLoaded") domReadyCb = fn;
    },
  };

  const sandbox = {
    window: {},
    document: documentMock,
    navigator: {
      clipboard: {
        writeText(text) {
          if (failClipboard) return Promise.reject(new Error("restricted context"));
          copied.push(text);
          return Promise.resolve();
        },
      },
    },
    setTimeout: () => 1,
    clearTimeout: () => {},
  };
  sandbox.globalThis = sandbox;

  vm.runInNewContext(commonSource, sandbox);
  if (domReadyCb) domReadyCb();

  buttons.bareTarget.click();
  buttons.hashTarget.click();
  buttons.missingTarget.click();
  buttons.hashOnlyTarget.click();
  buttons.literalCopy.click();
  buttons.selectorCopy.click();

  return new Promise((resolve) => {
    setImmediate(() => resolve({ copied, execCopied, toasts }));
  });
}

(async () => {
  const normal = await runScenario({ failClipboard: false });
  const fallback = await runScenario({ failClipboard: true });
  process.stdout.write(JSON.stringify({ normal, fallback }));
})();
"""
    proc = subprocess.run(
        ["node", "-e", driver, str(COMMON_JS)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    expected_texts = [
        "@misc{spofbench2026uairi}",
        "pip install spof-bench",
        "plain-literal-value",
        "@misc{spofbench2026uairi}",
    ]
    expected_toasts = [
        "Copied to clipboard",
        "Command copied!",
        "Copied to clipboard",
        "Copied to clipboard",
    ]

    assert out["normal"]["copied"] == expected_texts
    assert out["normal"]["execCopied"] == []
    assert out["normal"]["toasts"] == expected_toasts

    assert out["fallback"]["copied"] == []
    assert out["fallback"]["execCopied"] == expected_texts
    assert out["fallback"]["toasts"] == expected_toasts


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_common_js_copy_toast_uses_i18n_when_present() -> None:
    """copyText and bindCopyButtons must use SPOF_I18N.t('copy.copied') when data-copy-msg is absent."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSource = fs.readFileSync(process.argv[1], "utf8");
const i18nSource = fs.readFileSync(process.argv[2], "utf8");

function makeButton(attrs) {
  const listeners = {};
  return {
    dataset: {},
    getAttribute(name) {
      return Object.prototype.hasOwnProperty.call(attrs, name) ? attrs[name] : null;
    },
    addEventListener(evt, fn) {
      listeners[evt] = listeners[evt] || [];
      listeners[evt].push(fn);
    },
    click() {
      for (const fn of listeners.click || []) fn();
    },
  };
}

function runWithLang(lang) {
  const toasts = [];
  const domReady = [];
  const storage = {};
  const buttons = {
    defaultBtn: makeButton({ "data-copy": "hello" }),
    overrideBtn: makeButton({ "data-copy": "world", "data-copy-msg": "Custom override" }),
  };

  let toastEl = null;
  const documentMock = {
    documentElement: { lang: "en" },
    title: "",
    body: {
      getAttribute() { return null; },
      appendChild(el) { if (el.id === "spof-toast") toastEl = el; },
      removeChild() {},
    },
    createElement(tag) {
      const classes = new Set();
      return {
        tagName: tag.toUpperCase(),
        id: "",
        className: "",
        value: "",
        _textContent: "",
        get textContent() { return this._textContent; },
        set textContent(v) {
          this._textContent = v;
          if (this.id === "spof-toast") toasts.push(v);
        },
        classList: {
          add(c) { classes.add(c); },
          remove(c) { classes.delete(c); },
          contains(c) { return classes.has(c); },
        },
        select() {},
      };
    },
    getElementById(id) { return id === "spof-toast" ? toastEl : null; },
    querySelector() { return null; },
    querySelectorAll(sel) {
      if (sel.includes("[data-copy-target]")) return Object.values(buttons);
      return [];
    },
    execCommand() { return true; },
    addEventListener(evt, fn) { if (evt === "DOMContentLoaded") domReady.push(fn); },
  };

  const win = {
    location: { search: lang ? `?lang=${lang}` : "", href: `https://example.test/submit.html${lang ? `?lang=${lang}` : ""}` },
    dispatchEvent() {},
  };

  const sandbox = {
    window: win,
    document: documentMock,
    localStorage: {
      getItem(k) { return storage[k] || null; },
      setItem(k, v) { storage[k] = String(v); },
    },
    URL,
    URLSearchParams,
    CustomEvent: function (name, opts) { this.type = name; this.detail = opts && opts.detail; },
    history: { replaceState() {} },
    navigator: { clipboard: { writeText: () => Promise.resolve() } },
    setTimeout: () => 1,
    clearTimeout: () => {},
  };
  sandbox.globalThis = sandbox;

  vm.runInNewContext(i18nSource, sandbox);
  vm.runInNewContext(commonSource, sandbox);
  domReady.forEach((fn) => fn());

  buttons.defaultBtn.click();
  buttons.overrideBtn.click();
  win.SPOF.copyText("direct-call");

  return new Promise((resolve) => setImmediate(() => resolve(toasts)));
}

(async () => {
  const zhToasts = await runWithLang("zh");
  const enToasts = await runWithLang("en");
  process.stdout.write(JSON.stringify({ zhToasts, enToasts }));
})();
"""
    proc = subprocess.run(
        ["node", "-e", driver, str(COMMON_JS), str(SITE_DIR / "assets" / "i18n.js")],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)
    assert out["zhToasts"] == ["已复制到剪贴板", "Custom override", "已复制到剪贴板"]
    assert out["enToasts"] == ["Copied to clipboard", "Custom override", "Copied to clipboard"]


def test_site_static_i18n_estimator_and_lang_aria_attributes() -> None:
    """Verify static HTML i18n hooks, min='0' price attributes, preset aria-pressed, and lang-btn aria-pressed."""
    submit_html = (SITE_DIR / "submit.html").read_text(encoding="utf-8")
    assert 'data-i18n="sub.repoLink"' in submit_html
    assert 'data-i18n="sub.setupHead"' in submit_html
    for field_id in ("est-in", "est-cache", "est-out"):
        assert re.search(rf'id="{field_id}"[^>]*min="0"', submit_html), (
            f"submit.html #{field_id} must declare min='0'"
        )
    preset_matches = re.findall(r'<button[^>]*data-preset="[^"]+"[^>]*>', submit_html)
    assert len(preset_matches) == 5
    for tag in preset_matches:
        assert 'aria-pressed="' in tag, f"Preset button missing aria-pressed: {tag}"

    index_html = (SITE_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="xray-foot-pill" data-i18n="home.xray.pillXray"' in index_html

    lb_js = (SITE_DIR / "assets" / "leaderboard.js").read_text(encoding="utf-8")
    assert 't("home.xray.pillXray"' in lb_js
    assert 'pill.textContent = "min-cut: 2 vs. 1"' not in lb_js

    styles_css = (SITE_DIR / "assets" / "styles.css").read_text(encoding="utf-8")
    assert ".btn[data-preset].active:focus-visible" in styles_css
    assert '.btn[data-preset][aria-pressed="true"]:focus-visible' in styles_css

    for page_name in ("index.html", "submit.html", "play.html", "replays.html", "methodology.html", "404.html"):
        html = (SITE_DIR / page_name).read_text(encoding="utf-8")
        assert re.search(r'class="lang-btn active"[^>]*data-lang="en"[^>]*aria-pressed="true"', html), (
            f"{page_name} EN .lang-btn must have aria-pressed='true'"
        )
        assert re.search(r'class="lang-btn"[^>]*data-lang="zh"[^>]*aria-pressed="false"', html), (
            f"{page_name} ZH .lang-btn must have aria-pressed='false'"
        )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_submit_js_estimator_and_i18n_lang_btn_runtime() -> None:
    """Verify currency translation, cacheDefault sync, preset toggling, inline validation, and lang-btn aria-pressed."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSource = fs.readFileSync(process.argv[1], "utf8");
const i18nSource = fs.readFileSync(process.argv[2], "utf8");
const submitSource = fs.readFileSync(process.argv[3], "utf8");

function makeEl(tag, id, attrs = {}) {
  const classes = new Set((attrs.class || "").split(/\s+/).filter(Boolean));
  const listeners = {};
  const attrStore = { ...attrs };
  return {
    tagName: tag.toUpperCase(),
    id: id || "",
    value: attrs.value ?? "",
    textContent: attrs.textContent ?? "",
    innerHTML: "",
    hidden: Boolean(attrs.hidden),
    options: attrs.options || [],
    validity: { badInput: false },
    dataset: {},
    classList: {
      add(c) { classes.add(c); },
      remove(c) { classes.delete(c); },
      toggle(c, force) {
        if (force === undefined) {
          if (classes.has(c)) classes.delete(c); else classes.add(c);
        } else if (force) {
          classes.add(c);
        } else {
          classes.delete(c);
        }
      },
      contains(c) { return classes.has(c); },
    },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrStore, k) ? attrStore[k] : null; },
    setAttribute(k, v) { attrStore[k] = String(v); },
    removeAttribute(k) { delete attrStore[k]; },
    addEventListener(evt, fn) {
      listeners[evt] = listeners[evt] || [];
      listeners[evt].push(fn);
    },
    dispatch(evt) {
      for (const fn of listeners[evt] || []) fn({ target: this });
    },
  };
}

const byId = {
  "est-pack": makeEl("select", "est-pack", {
    value: "base_64",
    options: [
      { value: "mini_12", textContent: "Quick Test (12 games)" },
      { value: "base_64", textContent: "Primary Leaderboard (64 games)" },
      { value: "full_200", textContent: "Full Pack with Extensions (200 games)" },
    ],
  }),
  "est-profile": makeEl("select", "est-profile", {
    value: "reasoning_flagship",
    options: [
      { value: "reasoning_flagship", textContent: "Flagship Reasoning" },
      { value: "reasoning_compact", textContent: "Compact Reasoning" },
      { value: "non_reasoning", textContent: "Non-Reasoning" },
    ],
  }),
  "est-currency": makeEl("select", "est-currency", {
    value: "¥",
    options: [
      { value: "¥", textContent: "RMB (¥)" },
      { value: "$", textContent: "USD ($)" },
    ],
  }),
  "est-in": makeEl("input", "est-in", { value: "10.0" }),
  "est-cache": makeEl("input", "est-cache", { value: "2.0" }),
  "est-out": makeEl("input", "est-out", { value: "30.0" }),
  "est-hit": makeEl("input", "est-hit", { value: "64" }),
  "est-in-err": makeEl("p", "est-in-err", { hidden: true }),
  "est-cache-err": makeEl("p", "est-cache-err", { hidden: true }),
  "est-out-err": makeEl("p", "est-out-err", { hidden: true }),
  "est-hit-err": makeEl("p", "est-hit-err", { hidden: true }),
  "est-result": makeEl("div", "est-result"),
};

const presetBtns = [
  makeEl("button", "", { "data-preset": "qwen4_max", "aria-pressed": "true", class: "btn btn-sm active" }),
  makeEl("button", "", { "data-preset": "glm_54", "aria-pressed": "false", class: "btn btn-sm" }),
  makeEl("button", "", { "data-preset": "qwen4_35b", "aria-pressed": "false", class: "btn btn-sm" }),
  makeEl("button", "", { "data-preset": "usd_low", "aria-pressed": "false", class: "btn btn-sm" }),
  makeEl("button", "", { "data-preset": "usd_standard", "aria-pressed": "false", class: "btn btn-sm" }),
];

const langBtns = [
  makeEl("button", "", { "data-lang": "en", "aria-pressed": "true", class: "lang-btn active" }),
  makeEl("button", "", { "data-lang": "zh", "aria-pressed": "false", class: "lang-btn" }),
];

const domReady = [];
const winListeners = {};
const storage = {};

const documentMock = {
  documentElement: { lang: "en" },
  title: "",
  body: { getAttribute() { return null; }, appendChild() {}, removeChild() {} },
  getElementById(id) { return byId[id] || null; },
  querySelector() { return null; },
  querySelectorAll(sel) {
    if (sel === "[data-preset]") return presetBtns;
    if (sel === ".lang-btn") return langBtns;
    return [];
  },
  addEventListener(evt, fn) { if (evt === "DOMContentLoaded") domReady.push(fn); },
};

const win = {
  location: { search: "?lang=zh", href: "https://example.test/submit.html?lang=zh" },
  addEventListener(evt, fn) {
    winListeners[evt] = winListeners[evt] || [];
    winListeners[evt].push(fn);
  },
  dispatchEvent(evt) {
    for (const fn of winListeners[evt.type] || []) fn(evt);
  },
};

const sandbox = {
  window: win,
  document: documentMock,
  localStorage: {
    getItem(k) { return storage[k] || null; },
    setItem(k, v) { storage[k] = String(v); },
  },
  URL,
  URLSearchParams,
  CustomEvent: function (name, opts) { this.type = name; this.detail = opts && opts.detail; },
  history: { replaceState() {} },
  fetch: () => Promise.resolve({
    ok: true,
    json: () => Promise.resolve({
      packs: {
        core_v07: { path: "core", n_items: 64, sha256: "abc" },
        mini_v07: { path: "mini", n_items: 12, sha256: "def" },
        clean4t0_v07: { path: "clean", n_items: 32, sha256: "ghi" },
      },
    }),
  }),
  console,
  setTimeout: () => 1,
  clearTimeout: () => {},
};
sandbox.globalThis = sandbox;

vm.runInNewContext(commonSource, sandbox);
vm.runInNewContext(i18nSource, sandbox);
vm.runInNewContext(submitSource, sandbox);
domReady.forEach((fn) => fn());

const snapshot = {};

// 1. Initial ZH state: currency labels localized, lang-btn aria-pressed synced, qwen4_max active
snapshot.zhCurrency = byId["est-currency"].options.map((o) => o.textContent);
snapshot.zhLangAria = langBtns.map((b) => [b.getAttribute("data-lang"), b.getAttribute("aria-pressed"), b.classList.contains("active")]);
snapshot.initialPreset = presetBtns.map((b) => [b.getAttribute("data-preset"), b.getAttribute("aria-pressed"), b.classList.contains("active")]);

// 2. Click glm_54 preset -> active switches
presetBtns[1].dispatch("click");
snapshot.afterGlmPreset = presetBtns.map((b) => [b.getAttribute("data-preset"), b.getAttribute("aria-pressed"), b.classList.contains("active")]);

// 3. Manual edit of est-in clears preset highlight
byId["est-in"].value = "12.5";
byId["est-in"].dispatch("input");
snapshot.afterManualEdit = presetBtns.map((b) => [b.getAttribute("data-preset"), b.getAttribute("aria-pressed"), b.classList.contains("active")]);

// 4. Changing est-profile syncs est-hit to PROFILES[prof].cacheDefault
byId["est-profile"].value = "non_reasoning";
byId["est-profile"].dispatch("change");
snapshot.hitAfterNonReasoning = String(byId["est-hit"].value);
byId["est-profile"].value = "reasoning_compact";
byId["est-profile"].dispatch("change");
snapshot.hitAfterCompact = String(byId["est-hit"].value);

// 5. Validation: out-of-range hit rate (>95) & negative price in ZH
byId["est-hit"].value = "98";
byId["est-hit"].dispatch("input");
byId["est-in"].value = "-5";
byId["est-in"].dispatch("input");
snapshot.zhInvalidHit = {
  ariaInvalid: byId["est-hit"].getAttribute("aria-invalid"),
  errText: byId["est-hit-err"].textContent,
  hidden: byId["est-hit-err"].hidden,
  hasNaN: byId["est-result"].innerHTML.includes("NaN"),
};
snapshot.zhInvalidIn = {
  ariaInvalid: byId["est-in"].getAttribute("aria-invalid"),
  errText: byId["est-in-err"].textContent,
  hidden: byId["est-in-err"].hidden,
};

// 6. Empty and non-numeric values avoid NaN and clear stale aria-invalid when valid returns
byId["est-in"].value = "";
byId["est-in"].dispatch("input");
snapshot.emptyIn = {
  ariaInvalid: byId["est-in"].getAttribute("aria-invalid"),
  hasNaN: byId["est-result"].innerHTML.includes("NaN"),
};
byId["est-in"].value = "abc";
byId["est-in"].dispatch("input");
snapshot.nonNumericIn = {
  ariaInvalid: byId["est-in"].getAttribute("aria-invalid"),
  errText: byId["est-in-err"].textContent,
  hasNaN: byId["est-result"].innerHTML.includes("NaN"),
};
// Real browser <input type="number"> sanitizes invalid text (e.g. "e", "1e+") to "" with validity.badInput = true
byId["est-in"].value = "";
byId["est-in"].validity = { badInput: true };
byId["est-in"].dispatch("input");
byId["est-hit"].value = "";
byId["est-hit"].validity = { badInput: true };
byId["est-hit"].dispatch("input");
snapshot.zhBadInput = {
  inInvalid: byId["est-in"].getAttribute("aria-invalid"),
  inErr: byId["est-in-err"].textContent,
  inHidden: byId["est-in-err"].hidden,
  hitInvalid: byId["est-hit"].getAttribute("aria-invalid"),
  hitErr: byId["est-hit-err"].textContent,
  hitHidden: byId["est-hit-err"].hidden,
  hasNaN: byId["est-result"].innerHTML.includes("NaN"),
};
byId["est-in"].validity = { badInput: false };
byId["est-in"].value = "10.0";
byId["est-in"].dispatch("input");
byId["est-hit"].validity = { badInput: false };
byId["est-hit"].value = "64";
byId["est-hit"].dispatch("input");
snapshot.clearedValid = {
  inInvalid: byId["est-in"].getAttribute("aria-invalid"),
  hitInvalid: byId["est-hit"].getAttribute("aria-invalid"),
  hitErrHidden: byId["est-hit-err"].hidden,
};

// 7. Switch language to EN -> currency labels, lang-btn aria-pressed, and badInput message update
byId["est-in"].value = "";
byId["est-in"].validity = { badInput: true };
win.SPOF_I18N.setLang("en");
snapshot.enBadInputErr = byId["est-in-err"].textContent;
byId["est-in"].validity = { badInput: false };
byId["est-in"].value = "10.0";
byId["est-in"].dispatch("input");
snapshot.enCurrency = byId["est-currency"].options.map((o) => o.textContent);
snapshot.enLangAria = langBtns.map((b) => [b.getAttribute("data-lang"), b.getAttribute("aria-pressed"), b.classList.contains("active")]);

process.stdout.write(JSON.stringify(snapshot));
"""
    proc = subprocess.run(
        [
            "node",
            "-e",
            driver,
            str(COMMON_JS),
            str(SITE_DIR / "assets" / "i18n.js"),
            str(SITE_DIR / "assets" / "submit.js"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    assert out["zhCurrency"] == ["人民币 (¥)", "美元 ($)"]
    assert out["enCurrency"] == ["RMB (¥)", "USD ($)"]
    assert out["zhLangAria"] == [["en", "false", False], ["zh", "true", True]]
    assert out["enLangAria"] == [["en", "true", True], ["zh", "false", False]]

    assert out["initialPreset"][0] == ["qwen4_max", "true", True]
    assert all(p[1] == "false" and not p[2] for p in out["initialPreset"][1:])

    assert out["afterGlmPreset"][1] == ["glm_54", "true", True]
    assert out["afterGlmPreset"][0] == ["qwen4_max", "false", False]
    assert all(p[1] == "false" and not p[2] for p in out["afterManualEdit"])

    assert out["hitAfterNonReasoning"] == "36"
    assert out["hitAfterCompact"] == "65"

    assert out["zhInvalidHit"] == {
        "ariaInvalid": "true",
        "errText": "缓存命中率需在 0%–95% 之间（已按 95% 估算）",
        "hidden": False,
        "hasNaN": False,
    }
    assert out["zhInvalidIn"] == {
        "ariaInvalid": "true",
        "errText": "价格不能为负数（已按 0 估算）",
        "hidden": False,
    }
    assert out["emptyIn"] == {"ariaInvalid": None, "hasNaN": False}
    assert out["nonNumericIn"] == {
        "ariaInvalid": "true",
        "errText": "请输入有效数字",
        "hasNaN": False,
    }
    assert out["zhBadInput"] == {
        "inInvalid": "true",
        "inErr": "请输入有效数字",
        "inHidden": False,
        "hitInvalid": "true",
        "hitErr": "请输入有效数字",
        "hitHidden": False,
        "hasNaN": False,
    }
    assert out["enBadInputErr"] == "Enter a valid number"
    assert out["clearedValid"] == {"inInvalid": None, "hitInvalid": None, "hitErrHidden": True}

