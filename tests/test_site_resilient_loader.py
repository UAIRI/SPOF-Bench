"""Regression tests for shared resilient data loader, guarded i18n storage, and 404 root-relative paths."""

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
I18N_JS = SITE_DIR / "assets" / "i18n.js"
PAGE_404 = SITE_DIR / "404.html"
PAGE_SCRIPTS = [
    SITE_DIR / "assets" / "leaderboard.js",
    SITE_DIR / "assets" / "replays.js",
    SITE_DIR / "assets" / "play.js",
    SITE_DIR / "assets" / "methodology.js",
    SITE_DIR / "assets" / "submit.js",
]


class _AssetAndLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.stylesheets: list[str] = []
        self.icons: list[str] = []
        self.images: list[str] = []
        self.scripts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "a" and attr_map.get("href"):
            self.links.append(attr_map["href"] or "")
        elif tag == "link" and attr_map.get("href"):
            rel = (attr_map.get("rel") or "").lower()
            if "stylesheet" in rel:
                self.stylesheets.append(attr_map["href"] or "")
            elif "icon" in rel:
                self.icons.append(attr_map["href"] or "")
        elif tag == "img" and attr_map.get("src"):
            self.images.append(attr_map["src"] or "")
        elif tag == "script" and attr_map.get("src"):
            self.scripts.append(attr_map["src"] or "")


def test_404_page_uses_root_relative_assets_and_navigation_links() -> None:
    """site/404.html must use root-relative paths so nested unknown routes like /replays/missing work."""
    parser = _AssetAndLinkParser()
    parser.feed(PAGE_404.read_text(encoding="utf-8"))

    assert "/favicon.svg" in parser.icons
    assert "/favicon.svg" in parser.images
    assert "/assets/styles.css" in parser.stylesheets
    assert "/assets/common.js" in parser.scripts
    assert "/assets/i18n.js" in parser.scripts

    for expected_route in (
        "/",
        "/models",
        "/notes",
        "/replays",
        "/play",
        "/methodology",
        "/submit",
        "/cited-by",
    ):
        assert expected_route in parser.links, (
            f"404.html missing root-relative link {expected_route}"
        )

    # Ensure zero relative local links/assets remain
    all_local = [
        ref
        for ref in (
            parser.links
            + parser.stylesheets
            + parser.icons
            + parser.images
            + parser.scripts
        )
        if not ref.startswith(("http://", "https://", "mailto:", "#"))
    ]
    for ref in all_local:
        assert ref.startswith("/"), f"404.html contains non-root-relative path: {ref}"


def test_all_five_page_scripts_use_shared_loader_and_guard_listeners() -> None:
    """All five page scripts must use withDataLoader and guard one-time event listener binding."""
    for script in PAGE_SCRIPTS:
        src = script.read_text(encoding="utf-8")
        assert "withDataLoader" in src, f"{script.name} must use SPOF.withDataLoader"
        assert "init().catch(" not in src, (
            f"{script.name} must not have silent console-only catch"
        )
        assert re.search(
            r"let (controlsBound|langBound|estimatorBound) = false;", src
        ), (
            f"{script.name} must guard one-time listener binding against duplicate retry listeners"
        )


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_site_js_syntax_check() -> None:
    """All modified vanilla JS files must pass Node.js syntax check."""
    for js_file in [COMMON_JS, I18N_JS, *PAGE_SCRIPTS]:
        proc = subprocess.run(
            ["node", "--check", str(js_file)], capture_output=True, text=True
        )
        assert proc.returncode == 0, (
            f"node --check failed on {js_file.name}: {proc.stderr}"
        )


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_i18n_works_when_local_storage_throws_security_error() -> None:
    """i18n.js must initialize cleanly and switch EN <-> ZH when localStorage throws SecurityError."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const i18nSource = fs.readFileSync(process.argv[1], "utf8");
const dispatched = [];
const winListeners = {};
const docListeners = {};

const windowObj = {
  location: { search: "", href: "https://spof-bench.uairi.org/replays.html" },
  addEventListener(evt, fn) {
    winListeners[evt] = winListeners[evt] || [];
    winListeners[evt].push(fn);
  },
  dispatchEvent(evt) {
    dispatched.push(evt.detail);
  },
};

Object.defineProperty(windowObj, "localStorage", {
  get() {
    const err = new Error("Access is denied for this document.");
    err.name = "SecurityError";
    throw err;
  },
});

const sandbox = {
  window: windowObj,
  document: {
    documentElement: { lang: "en" },
    body: { getAttribute: () => null },
    title: "",
    querySelectorAll: () => [],
    addEventListener(evt, fn) {
      docListeners[evt] = docListeners[evt] || [];
      docListeners[evt].push(fn);
    },
  },
  URLSearchParams,
  URL,
  CustomEvent: class {
    constructor(type, init) {
      this.type = type;
      this.detail = init && init.detail;
    }
  },
  history: {
    replaceState() {
      throw new Error("blocked history");
    },
  },
};
sandbox.globalThis = sandbox;
Object.defineProperty(sandbox, "localStorage", {
  get() {
    return windowObj.localStorage;
  },
});

vm.runInNewContext(i18nSource, sandbox);
const api = sandbox.window.SPOF_I18N;
const initialLang = api.getLang();
const enRetry = api.t("load.retry");
api.setLang("zh");
const afterZh = api.getLang();
const zhRetry = api.t("load.retry");
api.setLang("en");
const afterEn = api.getLang();

process.stdout.write(JSON.stringify({
  defined: Boolean(api),
  initialLang,
  enRetry,
  afterZh,
  zhRetry,
  afterEn,
  dispatched,
}));
"""
    proc = subprocess.run(
        ["node", "-e", driver, str(I18N_JS)], check=True, capture_output=True, text=True
    )
    out = json.loads(proc.stdout)
    assert out["defined"] is True
    assert out["initialLang"] == "en"
    assert out["enRetry"] == "Retry loading"
    assert out["afterZh"] == "zh"
    assert out["zhRetry"] == "重新加载"
    assert out["afterEn"] == "en"
    assert out["dispatched"] == [{"lang": "zh"}, {"lang": "en"}]


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_i18n_static_bilingual_switcher_navigates_to_sibling_preserving_hash() -> None:
    """On static EN/ZH pages with distinct hreflang siblings, setLang persists localStorage and navigates with #hash."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const i18nSource = fs.readFileSync(process.argv[1], "utf8");

function runCase({ href, hash, htmlLang, enAlt, zhAlt, clickLang }) {
  const storage = new Map();
  let assignedUrl = null;
  const windowObj = {
    location: {
      href: href + hash,
      search: "",
      hash,
      assign(u) { assignedUrl = u; },
    },
    localStorage: {
      getItem: (k) => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, v),
    },
    addEventListener() {},
    dispatchEvent() {},
  };
  const docEl = { lang: htmlLang };
  const sandbox = {
    window: windowObj,
    document: {
      documentElement: docEl,
      body: { getAttribute: () => null },
      title: "Original SEO Title",
      querySelector(sel) {
        if (sel === 'link[rel="alternate"][hreflang="en"]' && enAlt) {
          return { getAttribute: () => enAlt };
        }
        if (sel === 'link[rel="alternate"][hreflang="zh-Hans"]' && zhAlt) {
          return { getAttribute: () => zhAlt };
        }
        return null;
      },
      querySelectorAll: () => [],
      addEventListener() {},
    },
    URLSearchParams,
    URL,
    CustomEvent: class { constructor(t, i) { this.type = t; this.detail = i && i.detail; } },
    history: { replaceState() {} },
  };
  sandbox.globalThis = sandbox;
  sandbox.localStorage = windowObj.localStorage;
  vm.runInNewContext(i18nSource, sandbox);
  const api = sandbox.window.SPOF_I18N;
  const detected = api.getLang();
  api.applyDOM();
  const langAfterApply = docEl.lang;
  if (clickLang) api.setLang(clickLang);
  return {
    detected,
    langAfterApply,
    assignedUrl,
    storedLang: storage.get("spof-lang") || null,
  };
}

const enToZh = runCase({
  href: "https://spof-bench.uairi.org/models/gemini-4-neon",
  hash: "#splits",
  htmlLang: "en",
  enAlt: "https://spof-bench.uairi.org/models/gemini-4-neon",
  zhAlt: "https://spof-bench.uairi.org/zh/models/gemini-4-neon",
  clickLang: "zh",
});
const zhStayAndToEn = runCase({
  href: "https://spof-bench.uairi.org/zh/notes/context-distraction",
  hash: "#sec-2",
  htmlLang: "zh-Hans",
  enAlt: "https://spof-bench.uairi.org/notes/context-distraction",
  zhAlt: "https://spof-bench.uairi.org/zh/notes/context-distraction",
  clickLang: "en",
});
process.stdout.write(JSON.stringify({ enToZh, zhStayAndToEn }));
"""
    proc = subprocess.run(
        ["node", "-e", driver, str(I18N_JS)], check=True, capture_output=True, text=True
    )
    out = json.loads(proc.stdout)
    assert out["enToZh"] == {
        "detected": "en",
        "langAfterApply": "en",
        "assignedUrl": "/zh/models/gemini-4-neon#splits",
        "storedLang": "zh",
    }
    assert out["zhStayAndToEn"] == {
        "detected": "zh",
        "langAfterApply": "zh-Hans",
        "assignedUrl": "/notes/context-distraction#sec-2",
        "storedLang": "en",
    }


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js runtime not available"
)
def test_common_js_resilient_loader_timeout_xss_and_retry() -> None:
    """Verify loadJSON timeout, XSS escaping in error cards, retry recovery, and langchange re-rendering."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSource = fs.readFileSync(process.argv[1], "utf8");
const winListeners = {};

function makeContainer(tag = "DIV") {
  let html = "";
  let retryBtn = null;
  const classes = new Set();
  return {
    tagName: tag,
    classList: {
      add(c) { classes.add(c); },
      remove(c) { classes.delete(c); },
      contains(c) { return classes.has(c); },
      toggle(c, f) {
        const on = f === undefined ? !classes.has(c) : Boolean(f);
        if (on) classes.add(c); else classes.delete(c);
        return on;
      },
    },
    get innerHTML() { return html; },
    set innerHTML(v) {
      html = String(v);
      retryBtn = html.includes("data-spof-retry") ? {
        disabled: false,
        textContent: "",
        _listeners: [],
        addEventListener(e, fn) { if (e === "click") this._listeners.push(fn); },
        click() { this._listeners.forEach((fn) => fn()); },
      } : null;
    },
    querySelector(sel) {
      if (sel === "[data-spof-retry]") return retryBtn;
      return null;
    },
  };
}

const targetEl = makeContainer("DIV");
const siblingEl = makeContainer("DIV");
let lang = "en";

const sandbox = {
  window: {
    SPOF_I18N: {
      t(key, fb) {
        const dict = {
          en: { "load.retry": "Retry loading", "load.badge": "Data unavailable" },
          zh: { "load.retry": "重新加载", "load.badge": "数据暂不可用" },
        };
        return (dict[lang] && dict[lang][key]) || fb || key;
      },
    },
    addEventListener(evt, fn) {
      winListeners[evt] = winListeners[evt] || [];
      winListeners[evt].push(fn);
    },
  },
  document: {
    getElementById(id) {
      if (id === "target") return targetEl;
      if (id === "sibling") return siblingEl;
      return null;
    },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    addEventListener() {},
  },
  AbortController,
  setTimeout,
  clearTimeout,
  console: { error() {}, log() {} },
  fetch(url, opts) {
    return new Promise((resolve, reject) => {
      if (url === "slow.json") {
        opts.signal.addEventListener("abort", () => {
          const e = new Error("Aborted");
          e.name = "AbortError";
          reject(e);
        });
      }
    });
  },
};
sandbox.globalThis = sandbox;
vm.runInNewContext(commonSource, sandbox);

const { loadJSON, withDataLoader } = sandbox.window.SPOF;

(async () => {
  // 1. Timeout check
  let timeoutMessage = "";
  let isTimeout = false;
  try {
    await loadJSON("slow.json", { timeoutMs: 25 });
  } catch (err) {
    timeoutMessage = err.message;
    isTimeout = Boolean(err.isTimeout);
  }

  // 2. withDataLoader error -> XSS escape -> langchange -> retry recovery
  let attempts = 0;
  let successPayload = null;
  const loader = withDataLoader({
    fetcher: async () => {
      attempts += 1;
      if (attempts === 1) {
        throw new Error('<img src=x onerror="alert(1)">');
      }
      return { ok: true };
    },
    targets: [{ target: "#target", variant: "card" }],
    hideWhileUnavailable: ["#sibling"],
    onSuccess: (data) => {
      successPayload = data;
      targetEl.innerHTML = "<p>Loaded</p>";
    },
  });

  await loader.run();
  const errorHtmlEn = targetEl.innerHTML;
  const hiddenDuringError = siblingEl.classList.contains("spof-load-hidden");

  // Switch language while in error state
  lang = "zh";
  (winListeners["spof:langchange"] || []).forEach((fn) => fn());
  const errorHtmlZh = targetEl.innerHTML;

  // Click retry button
  targetEl.querySelector("[data-spof-retry]").click();
  await new Promise((r) => setTimeout(r, 20));
  const finalHtml = targetEl.innerHTML;
  const hiddenAfterRecovery = siblingEl.classList.contains("spof-load-hidden");

  process.stdout.write(JSON.stringify({
    timeoutMessage,
    isTimeout,
    attempts,
    errorHtmlEn,
    errorHtmlZh,
    hiddenDuringError,
    hiddenAfterRecovery,
    finalHtml,
    successPayload,
  }));
})();
"""
    proc = subprocess.run(
        ["node", "-e", driver, str(COMMON_JS)],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)

    assert out["isTimeout"] is True
    assert "timed out" in out["timeoutMessage"].lower()
    assert 'role="alert"' in out["errorHtmlEn"]
    assert "<img" not in out["errorHtmlEn"]
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in out["errorHtmlEn"]
    assert "Data unavailable" in out["errorHtmlEn"]
    assert "数据暂不可用" in out["errorHtmlZh"]
    assert "重新加载" in out["errorHtmlZh"]
    assert out["hiddenDuringError"] is True
    assert out["hiddenAfterRecovery"] is False
    assert out["attempts"] == 2
    assert out["successPayload"] == {"ok": True}
    assert out["finalHtml"] == "<p>Loaded</p>"
