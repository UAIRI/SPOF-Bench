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
        "index.html": ["home-quickstart", "home-eee-query", "home-bibtex"],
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
            assert text, (
                f"{filename}: target element #{target_id} has empty text content"
            )


def test_submit_html_command_blocks_are_single_runnable_commands_with_tabs() -> None:
    """submit.html command blocks must contain one runnable command without dummy API key exports."""
    parsed = _parse_html(SITE_DIR / "submit.html")
    for tab_id in (
        "setup-tabs",
        "inspect-tabs",
        "cli-tabs",
        "dm-tabs",
        "verify-tabs",
    ):
        assert tab_id in parsed.ids, (
            f"submit.html missing segmented tab group #{tab_id}"
        )

    for cmd_id in ("cmd-setup", "cmd-inspect", "cmd-cli", "cmd-dm", "cmd-verify"):
        text = "".join(parsed.text_by_id.get(cmd_id, [])).strip()
        assert text, f"#{cmd_id} must not be empty"
        assert "\n" not in text, (
            f"#{cmd_id} should be a single runnable command: {text!r}"
        )
        assert "export " not in text, f"#{cmd_id} must not embed dummy API key exports"
        assert "sk-" not in text, (
            f"#{cmd_id} must not contain dummy secret placeholders"
        )
        assert not text.startswith("#"), f"#{cmd_id} must not start with shell comments"
    verify_text = "".join(parsed.text_by_id.get("cmd-verify", [])).strip()
    assert "--strict-submission" in verify_text
    assert "--export-submission" in verify_text


def test_common_js_binds_data_copy_target_and_resolves_ids() -> None:
    """site/assets/common.js must bind [data-copy-target] on DOMContentLoaded and resolve bare IDs."""
    js = COMMON_JS.read_text(encoding="utf-8")
    assert "function bindCopyButtons()" in js
    assert re.search(
        r'querySelectorAll\(\s*["\']\[data-copy\],\s*\[data-copy-target\]["\']\s*\)', js
    )
    assert 'getAttribute("data-copy-target")' in js
    assert "document.getElementById(" in js
    assert 'addEventListener("DOMContentLoaded"' in js
    assert "bindCopyButtons()" in js


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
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


JSC_BINARY = Path(
    "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
)
I18N_JS = SITE_DIR / "assets" / "i18n.js"


def _find_js_runtime() -> tuple[str, str] | None:
    node = shutil.which("node")
    if node:
        return ("node", node)
    if JSC_BINARY.is_file():
        return ("jsc", str(JSC_BINARY))
    return None


def test_common_js_localized_copy_toast_and_segmented_control_keyboard_nav(
    tmp_path: Path,
) -> None:
    """Verify ZH/EN copy toast localization and Arrow/Home/End keyboard nav for group and tablist segmented controls."""
    runtime = _find_js_runtime()
    if runtime is None:
        pytest.skip("Neither Node.js nor JavaScriptCore runtime is available")
    _kind, binary = runtime

    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    driver = f"""
const __emit = typeof print === "function" ? print : console.log;
if (typeof globalThis.setTimeout === "undefined") {{
  globalThis.setTimeout = function () {{ return 1; }};
}}
if (typeof globalThis.clearTimeout === "undefined") {{
  globalThis.clearTimeout = function () {{}};
}}
if (typeof globalThis.URLSearchParams === "undefined") {{
  globalThis.URLSearchParams = class {{
    constructor() {{}}
    has() {{ return false; }}
    get() {{ return null; }}
  }};
}}
if (typeof globalThis.URL === "undefined") {{
  globalThis.URL = class {{
    constructor(h) {{ this.href = h; this.pathname = "/"; this.search = ""; this.hash = ""; this.searchParams = new URLSearchParams(); }}
  }};
}}
if (typeof globalThis.CustomEvent === "undefined") {{
  globalThis.CustomEvent = class {{
    constructor(t, i) {{ this.type = t; this.detail = i && i.detail; }}
  }};
}}

const toasts = [];
let toastEl = null;
const docListeners = {{}};
const copyBtnDefault = (() => {{
  const listeners = {{}};
  const attrs = {{ "data-copy-target": "code-sample" }};
  return {{
    dataset: {{}},
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; }},
    addEventListener(e, fn) {{ (listeners[e] = listeners[e] || []).push(fn); }},
    click() {{ for (const fn of listeners.click || []) fn(); }},
  }};
}})();
const copyBtnCustom = (() => {{
  const listeners = {{}};
  const attrs = {{ "data-copy-target": "code-sample", "data-copy-msg": "Custom toast" }};
  return {{
    dataset: {{}},
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; }},
    addEventListener(e, fn) {{ (listeners[e] = listeners[e] || []).push(fn); }},
    click() {{ for (const fn of listeners.click || []) fn(); }},
  }};
}})();

globalThis.document = {{
  documentElement: {{ lang: "en" }},
  body: {{
    getAttribute() {{ return null; }},
    appendChild(el) {{ if (el.id === "spof-toast") toastEl = el; }},
    removeChild() {{}},
  }},
  title: "",
  activeElement: null,
  createElement(tag) {{
    const classes = new Set();
    return {{
      tagName: tag.toUpperCase(),
      id: "",
      className: "",
      value: "",
      _text: "",
      get textContent() {{ return this._text; }},
      set textContent(v) {{ this._text = String(v); if (this.id === "spof-toast") toasts.push(this._text); }},
      setAttribute() {{}},
      getAttribute() {{ return null; }},
      classList: {{ add(c) {{ classes.add(c); }}, remove(c) {{ classes.delete(c); }} }},
      select() {{}},
    }};
  }},
  getElementById(id) {{
    if (id === "spof-toast") return toastEl;
    if (id === "code-sample") return {{ textContent: "spof-bench --pack core" }};
    return null;
  }},
  querySelector() {{ return null; }},
  querySelectorAll(sel) {{
    if (sel.includes("[data-copy-target]")) return [copyBtnDefault, copyBtnCustom];
    return [];
  }},
  execCommand() {{ return true; }},
  addEventListener(e, fn) {{ (docListeners[e] = docListeners[e] || []).push(fn); }},
}};
globalThis.window = {{
  document: globalThis.document,
  location: {{ href: "http://localhost/", search: "" }},
  history: {{ replaceState() {{}} }},
  localStorage: {{ getItem() {{ return null; }}, setItem() {{}} }},
  addEventListener() {{}},
  dispatchEvent() {{}},
}};
globalThis.localStorage = window.localStorage;
globalThis.navigator = {{ clipboard: {{ writeText: () => Promise.resolve() }} }};

{common_src}
{i18n_src}

(async () => {{
  for (const fn of docListeners.DOMContentLoaded || []) fn();

  // 1. Copy toast localization EN -> ZH -> custom override
  copyBtnDefault.click();
  await Promise.resolve();
  window.SPOF_I18N.setLang("zh");
  copyBtnDefault.click();
  await Promise.resolve();
  copyBtnCustom.click();
  await Promise.resolve();

  // 2. Segmented control keyboard navigation: role="group" (aria-pressed)
  function makeTabBtn(val, extraAttrs = {{}}, disabled = false) {{
    const attrs = {{ "data-value": val, ...extraAttrs }};
    const classes = new Set(["tab-btn"]);
    const listeners = {{}};
    return {{
      disabled,
      focused: false,
      classList: {{
        contains(c) {{ return classes.has(c); }},
        toggle(c, f) {{ if (f) classes.add(c); else classes.delete(c); }},
      }},
      getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; }},
      setAttribute(k, v) {{ attrs[k] = String(v); }},
      addEventListener(e, fn) {{ (listeners[e] = listeners[e] || []).push(fn); }},
      focus() {{ this.focused = true; document.activeElement = this; }},
      keydown(key) {{
        let prevented = false;
        let stopped = false;
        for (const fn of listeners.keydown || []) {{
          fn({{ key, preventDefault() {{ prevented = true; }}, stopPropagation() {{ stopped = true; }} }});
        }}
        return {{ prevented, stopped }};
      }},
      _attrs: attrs,
    }};
  }}

  const gBtns = [makeTabBtn("a"), makeTabBtn("b", {{}}, true), makeTabBtn("c")];
  const groupRoot = {{ getAttribute: (k) => (k === "role" ? "group" : null), querySelectorAll: () => gBtns }};
  const groupChanges = [];
  window.SPOF.initSegmentedControl(groupRoot, {{ initialValue: "a", onChange: (v) => groupChanges.push(v) }});
  const gRight = gBtns[0].keydown("ArrowRight"); // skips disabled "b" -> "c"
  const gWrap = gBtns[2].keydown("ArrowRight");  // wraps -> "a"
  const gEnd = gBtns[0].keydown("End");          // -> "c"
  const gHome = gBtns[2].keydown("Home");        // -> "a"
  const gLeft = gBtns[0].keydown("ArrowLeft");   // wraps -> "c"

  // 3. Segmented control keyboard navigation: role="tablist" / role="tab" (aria-selected + roving tabindex)
  const tBtns = [
    makeTabBtn("pypi", {{ role: "tab" }}),
    makeTabBtn("mock", {{ role: "tab" }}),
    makeTabBtn("source", {{ role: "tab" }}),
  ];
  const tabRoot = {{ getAttribute: (k) => (k === "role" ? "tablist" : null), querySelectorAll: () => tBtns }};
  const tabChanges = [];
  window.SPOF.initSegmentedControl(tabRoot, {{ initialValue: "pypi", onChange: (v) => tabChanges.push(v) }});
  const tabInitAttrs = tBtns.map((b) => ({{ sel: b._attrs["aria-selected"], ti: b._attrs.tabindex, pressed: b._attrs["aria-pressed"] ?? null }}));
  tBtns[0].keydown("ArrowRight");
  const tabAfterRight = tBtns.map((b) => ({{ sel: b._attrs["aria-selected"], ti: b._attrs.tabindex }}));
  const focusedAfterRight = document.activeElement === tBtns[1];

  __emit(JSON.stringify({{
    toasts,
    groupChanges,
    gRight,
    gWrap,
    gEnd,
    gHome,
    gLeft,
    groupFinalAttrs: gBtns.map((b) => b._attrs["aria-pressed"]),
    groupFocusFinal: document.activeElement === tBtns[1],
    tabChanges,
    tabInitAttrs,
    tabAfterRight,
    focusedAfterRight,
  }}));
}})();
"""
    driver_path = tmp_path / "copy_and_tabs_driver.js"
    driver_path.write_text(driver, encoding="utf-8")
    proc = subprocess.run([binary, str(driver_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"JS driver failed:\n{proc.stderr}\n{proc.stdout}"
    out = json.loads([ln for ln in proc.stdout.splitlines() if ln.strip()][-1])

    assert out["toasts"] == [
        "Copied to clipboard",
        "已复制到剪贴板",
        "Custom toast",
    ]
    assert out["groupChanges"] == ["c", "a", "c", "a", "c"]
    assert out["gRight"] == {"prevented": True, "stopped": True}
    assert out["groupFinalAttrs"] == ["false", "false", "true"]

    assert out["tabInitAttrs"] == [
        {"sel": "true", "ti": "0", "pressed": None},
        {"sel": "false", "ti": "-1", "pressed": None},
        {"sel": "false", "ti": "-1", "pressed": None},
    ]
    assert out["tabChanges"] == ["mock"]
    assert out["tabAfterRight"] == [
        {"sel": "false", "ti": "-1"},
        {"sel": "true", "ti": "0"},
        {"sel": "false", "ti": "-1"},
    ]
    assert out["focusedAfterRight"] is True
