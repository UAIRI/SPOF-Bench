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


def _run_js_script(script_body: str, tmp_path: Path) -> dict:
    runtime = _find_js_runtime()
    if runtime is None:
        pytest.skip("Neither Node.js nor JavaScriptCore runtime is available")
    _kind, binary = runtime
    shim = r"""
const __emit = typeof print === "function" ? print : console.log;
if (typeof globalThis.console === "undefined") {
  globalThis.console = { log: __emit, error: __emit, warn: __emit };
}
if (typeof globalThis.clearTimeout === "undefined") {
  globalThis.clearTimeout = function () {};
}
if (typeof globalThis.setTimeout === "undefined") {
  globalThis.setTimeout = function (fn) { Promise.resolve().then(fn); return 0; };
}
if (typeof globalThis.URLSearchParams === "undefined") {
  globalThis.URLSearchParams = class URLSearchParams {
    constructor(search = "") {
      this._map = new Map();
      const s = String(search || "").replace(/^\?/, "");
      if (s) {
        for (const part of s.split("&")) {
          if (!part) continue;
          const [k, v = ""] = part.split("=");
          this._map.set(decodeURIComponent(k), decodeURIComponent(v));
        }
      }
    }
    has(k) { return this._map.has(k); }
    get(k) { return this._map.has(k) ? this._map.get(k) : null; }
    set(k, v) { this._map.set(String(k), String(v)); }
    delete(k) { this._map.delete(String(k)); }
    toString() {
      return [...this._map.entries()]
        .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`)
        .join("&");
    }
  };
}
if (typeof globalThis.URL === "undefined") {
  globalThis.URL = class URL {
    constructor(href) {
      const str = String(href || "http://localhost/");
      const qIdx = str.indexOf("?");
      const hIdx = str.indexOf("#");
      this.href = str;
      this.search = qIdx >= 0 ? str.slice(qIdx, hIdx >= 0 && hIdx > qIdx ? hIdx : undefined) : "";
      this.hash = hIdx >= 0 ? str.slice(hIdx) : "";
      this.pathname = "/";
      this.searchParams = new URLSearchParams(this.search);
    }
    toString() {
      const qs = this.searchParams.toString();
      return `http://localhost${this.pathname}${qs ? `?${qs}` : ""}${this.hash}`;
    }
  };
}
if (typeof globalThis.CustomEvent === "undefined") {
  globalThis.CustomEvent = class CustomEvent {
    constructor(type, init) {
      this.type = type;
      this.detail = init && init.detail;
    }
  };
}
"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    driver_path = tmp_path / "driver.js"
    driver_path.write_text(shim + "\n" + script_body, encoding="utf-8")
    proc = subprocess.run([binary, str(driver_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"JS driver failed:\n{proc.stderr}\n{proc.stdout}"
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert lines, f"JS driver produced no output (stderr={proc.stderr!r})"
    return json.loads(lines[-1])


def test_with_data_loader_preserves_ssr_during_hydration_and_recovers_on_error(
    tmp_path: Path,
) -> None:
    """withDataLoader must keep prerendered SSR DOM visible during initial hydration while handling failures and retries."""
    common_src = COMMON_JS.read_text(encoding="utf-8")
    script = f"""
const winListeners = {{}};

function makeContainer(tag = "DIV", initialHtml = "", initialClasses = []) {{
  let html = initialHtml;
  let retryBtn = null;
  const classes = new Set(initialClasses);
  return {{
    tagName: tag,
    children: initialHtml ? [{{ classList: {{ contains() {{ return false; }} }} }}] : [],
    classList: {{
      add(c) {{ classes.add(c); }},
      remove(c) {{ classes.delete(c); }},
      contains(c) {{ return classes.has(c); }},
      toggle(c, f) {{
        const on = f === undefined ? !classes.has(c) : Boolean(f);
        if (on) classes.add(c); else classes.delete(c);
        return on;
      }},
    }},
    get innerHTML() {{ return html; }},
    set innerHTML(v) {{
      html = String(v);
      this.children = html.trim() ? [{{ classList: {{ contains(c) {{ return html.includes(c); }} }} }}] : [];
      retryBtn = html.includes("data-spof-retry") ? {{
        disabled: false,
        textContent: "",
        _listeners: [],
        addEventListener(e, fn) {{ if (e === "click") this._listeners.push(fn); }},
        click() {{ this._listeners.forEach((fn) => fn()); }},
      }} : null;
    }},
    get textContent() {{ return html.replace(/<[^>]+>/g, ""); }},
    querySelector(sel) {{
      if (sel === "[data-spof-retry]") return retryBtn;
      return null;
    }},
  }};
}}

const ssrTarget = makeContainer("DIV", "<svg><text>SSR Chart</text></svg>", ["card"]);
const ssrSibling = makeContainer("DIV", "<button>Filter</button>");
const errTarget = makeContainer("DIV", "<p>SSR Briefing</p>", ["card"]);
const errSibling = makeContainer("DIV", "<button>Case</button>");

const byId = {{
  "ssr-target": ssrTarget,
  "ssr-sibling": ssrSibling,
  "err-target": errTarget,
  "err-sibling": errSibling,
}};

globalThis.window = {{
  SPOF_I18N: {{
    t(k, fb) {{ return fb || k; }},
  }},
  addEventListener(evt, fn) {{
    winListeners[evt] = winListeners[evt] || [];
    winListeners[evt].push(fn);
  }},
}};
globalThis.document = {{
  getElementById(id) {{ return byId[id] || null; }},
  querySelector(sel) {{ return sel.startsWith("#") ? byId[sel.slice(1)] || null : null; }},
  querySelectorAll() {{ return []; }},
  addEventListener() {{}},
}};

{common_src}

const {{ withDataLoader }} = window.SPOF;

(async () => {{
  // Case 1: SSR hydration succeeds without blanking/hiding prerendered DOM
  let resolveHydration;
  const loaderOk = withDataLoader({{
    fetcher: () => new Promise((r) => {{ resolveHydration = r; }}),
    targets: [{{ target: "#ssr-target", variant: "card" }}],
    hideWhileUnavailable: ["#ssr-sibling"],
    stripCardClassesOn: ["#ssr-target"],
    onSuccess: () => {{ ssrTarget.innerHTML = "<svg><text>Hydrated Chart</text></svg>"; }},
  }});
  const runOkPromise = loaderOk.run();
  const ssrHtmlWhileLoading = ssrTarget.innerHTML;
  const ssrCardKeptWhileLoading = ssrTarget.classList.contains("card");
  const ssrSiblingHiddenWhileLoading = ssrSibling.classList.contains("spof-load-hidden");

  // spof:langchange during initial SSR hydration must not overwrite SSR with spinner
  (winListeners["spof:langchange"] || []).forEach((fn) => fn());
  const ssrHtmlAfterLangChangeWhileLoading = ssrTarget.innerHTML;

  resolveHydration({{ ok: true }});
  await runOkPromise;
  const ssrHtmlAfterSuccess = ssrTarget.innerHTML;

  // Case 2: SSR hydration fails -> hides siblings, strips card class, renders error; retry shows spinner -> recovers
  let attempt = 0;
  let resolveRetry;
  const loaderErr = withDataLoader({{
    fetcher: () => {{
      attempt += 1;
      if (attempt === 1) return Promise.reject(new Error("Network down"));
      return new Promise((r) => {{ resolveRetry = r; }});
    }},
    targets: [{{ target: "#err-target", variant: "card" }}],
    hideWhileUnavailable: ["#err-sibling"],
    stripCardClassesOn: ["#err-target"],
    onSuccess: () => {{ errTarget.innerHTML = "<p>Recovered</p>"; }},
  }});
  await loaderErr.run();
  const errHasAlert = errTarget.innerHTML.includes('role="alert"');
  const errCardStrippedOnError = !errTarget.classList.contains("card");
  const errSiblingHiddenOnError = errSibling.classList.contains("spof-load-hidden");

  // Retry from error state MUST show loading spinner
  errTarget.querySelector("[data-spof-retry]").click();
  const retryShowsSpinner =
    errTarget.innerHTML.includes("spof-load-state") &&
    errTarget.innerHTML.includes("spof-spinner");
  resolveRetry({{ ok: true }});
  for (let i = 0; i < 8; i += 1) await Promise.resolve();
  const errHtmlAfterRetry = errTarget.innerHTML;
  const errCardRestored = errTarget.classList.contains("card");
  const errSiblingRestored = !errSibling.classList.contains("spof-load-hidden");

  __emit(JSON.stringify({{
    ssrHtmlWhileLoading,
    ssrCardKeptWhileLoading,
    ssrSiblingHiddenWhileLoading,
    ssrHtmlAfterLangChangeWhileLoading,
    ssrHtmlAfterSuccess,
    errHasAlert,
    errCardStrippedOnError,
    errSiblingHiddenOnError,
    retryShowsSpinner,
    errHtmlAfterRetry,
    errCardRestored,
    errSiblingRestored,
  }}));
}})();
"""
    out = _run_js_script(script, tmp_path / "ssr")
    assert out["ssrHtmlWhileLoading"] == "<svg><text>SSR Chart</text></svg>"
    assert out["ssrCardKeptWhileLoading"] is True
    assert out["ssrSiblingHiddenWhileLoading"] is False
    assert (
        out["ssrHtmlAfterLangChangeWhileLoading"] == "<svg><text>SSR Chart</text></svg>"
    )
    assert out["ssrHtmlAfterSuccess"] == "<svg><text>Hydrated Chart</text></svg>"
    assert out["errHasAlert"] is True
    assert out["errCardStrippedOnError"] is True
    assert out["errSiblingHiddenOnError"] is True
    assert out["retryShowsSpinner"] is True
    assert out["errHtmlAfterRetry"] == "<p>Recovered</p>"
    assert out["errCardRestored"] is True
    assert out["errSiblingRestored"] is True


def test_i18n_aria_contract_alt_and_single_pass_apply_dom(tmp_path: Path) -> None:
    """Verify 15 aria.* EN/ZH keys, [data-i18n-alt], single-pass applyDOM, and initial no-op DOM skip."""
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    expected_aria_keys = [
        "aria.heroXrayTabs",
        "aria.heroXraySvg",
        "aria.protocolTabs",
        "aria.splitTabs",
        "aria.xaxisTabs",
        "aria.paretoChart",
        "aria.paretoScroll",
        "aria.meth3dTabs",
        "aria.pairFilterTabs",
        "aria.klineModeTabs",
        "aria.klineChart",
        "aria.playStepper",
        "aria.noteThumb1",
        "aria.noteThumb2",
        "aria.noteThumb3",
    ]
    script = f"""
const expectedKeys = {json.dumps(expected_aria_keys)};

function makeMockEl(attrs = {{}}, text = "") {{
  const map = {{ ...attrs }};
  let _text = text;
  let textWrites = 0;
  let attrWrites = 0;
  return {{
    classList: {{ toggle() {{}} }},
    get textContent() {{ return _text; }},
    set textContent(v) {{ textWrites += 1; _text = String(v); }},
    getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(map, k) ? map[k] : null; }},
    setAttribute(k, v) {{ attrWrites += 1; map[k] = String(v); }},
    addEventListener() {{}},
    _stats: () => ({{ textWrites, attrWrites, attrs: {{ ...map }}, text: _text }}),
  }};
}}

function runInstance(search, htmlLang) {{
  const docListeners = {{}};
  const qsaCalls = [];
  const imgEl = makeMockEl({{ "data-i18n-alt": "aria.noteThumb1", alt: "Context distraction optical contrast" }});
  const textEl = makeMockEl({{ "data-i18n": "load.retry" }}, "Retry loading");
  const langEnBtn = makeMockEl({{ "data-lang": "en", "aria-pressed": "true" }});
  const langZhBtn = makeMockEl({{ "data-lang": "zh", "aria-pressed": "false" }});

  globalThis.document = {{
    documentElement: {{ lang: htmlLang }},
    body: {{ getAttribute() {{ return null; }} }},
    title: "",
    querySelector() {{ return null; }},
    querySelectorAll(sel) {{
      qsaCalls.push(sel);
      if (sel === ".lang-btn") return [langEnBtn, langZhBtn];
      if (sel.includes("[data-i18n-alt]")) return [imgEl, textEl];
      return [];
    }},
    addEventListener(evt, fn) {{ (docListeners[evt] = docListeners[evt] || []).push(fn); }},
  }};
  globalThis.window = {{
    location: {{ search, href: "https://spof-bench.uairi.org/" + search }},
    localStorage: {{ getItem() {{ return null; }}, setItem() {{}} }},
    addEventListener() {{}},
    dispatchEvent() {{}},
  }};
  globalThis.localStorage = window.localStorage;
  globalThis.history = {{ replaceState() {{}} }};

  const fn = new Function({json.dumps(i18n_src)});
  fn();

  for (const cb of docListeners.DOMContentLoaded || []) cb();
  const qsaAfterDomReady = [...qsaCalls];
  const imgAfterDomReady = imgEl._stats();
  const textAfterDomReady = textEl._stats();

  qsaCalls.length = 0;
  window.SPOF_I18N.setLang("zh");
  const qsaAfterSetZh = [...qsaCalls];
  const imgAfterZh = imgEl._stats();
  const textAfterZh = textEl._stats();

  const dict = window.SPOF_I18N.DICT;
  const missingEn = expectedKeys.filter((k) => !dict.en[k]);
  const missingZh = expectedKeys.filter((k) => !dict.zh[k]);
  const noteThumbs = {{
    en: [dict.en["aria.noteThumb1"], dict.en["aria.noteThumb2"], dict.en["aria.noteThumb3"]],
    zh: [dict.zh["aria.noteThumb1"], dict.zh["aria.noteThumb2"], dict.zh["aria.noteThumb3"]],
  }};

  return {{
    qsaAfterDomReady,
    imgAfterDomReady,
    textAfterDomReady,
    qsaAfterSetZh,
    imgAfterZh,
    textAfterZh,
    missingEn,
    missingZh,
    noteThumbs,
  }};
}}

const matched = runInstance("", "en");
const mismatched = runInstance("?lang=zh", "en");
__emit(JSON.stringify({{ matched, mismatched }}));
"""
    out = _run_js_script(script, tmp_path / "i18n_opt")
    m = out["matched"]
    assert m["missingEn"] == []
    assert m["missingZh"] == []
    assert m["noteThumbs"]["en"] == [
        "Context distraction optical contrast",
        "Fast System-1 vs slow System-2 routing",
        "Diagnosis to action network fracture",
    ]
    assert m["noteThumbs"]["zh"] == [
        "上下文干扰与光学对比示意图",
        "快思考系统一与慢思考系统二路由对比示意图",
        "诊断到行动的网络断裂示意图",
    ]

    # When initial <html lang="en"> matches currentLang "en", DOMContentLoaded skips attribute pass
    assert not any("[data-i18n" in sel for sel in m["qsaAfterDomReady"])
    assert m["imgAfterDomReady"]["attrWrites"] == 0
    assert m["textAfterDomReady"]["textWrites"] == 0

    # setLang("zh") performs a single combined attribute querySelectorAll and updates alt & text
    attr_queries = [s for s in m["qsaAfterSetZh"] if "[data-i18n" in s]
    assert len(attr_queries) == 1
    assert "[data-i18n-alt]" in attr_queries[0]
    assert m["imgAfterZh"]["attrs"]["alt"] == "上下文干扰与光学对比示意图"
    assert m["textAfterZh"]["text"] == "重新加载"

    # When initial <html lang="en"> mismatches ?lang=zh, DOMContentLoaded runs full applyDOM()
    mm = out["mismatched"]
    assert len([s for s in mm["qsaAfterDomReady"] if "[data-i18n" in s]) == 1
    assert mm["imgAfterDomReady"]["attrs"]["alt"] == "上下文干扰与光学对比示意图"


def test_show_toast_sets_polite_status_live_region(tmp_path: Path) -> None:
    """showToast must ensure #spof-toast exposes role='status' and aria-live='polite'."""
    common_src = COMMON_JS.read_text(encoding="utf-8")
    script = f"""
const attrs = {{}};
const classes = new Set();
const toastEl = {{
  id: "spof-toast",
  textContent: "",
  classList: {{
    add(c) {{ classes.add(c); }},
    remove(c) {{ classes.delete(c); }},
    contains(c) {{ return classes.has(c); }},
  }},
  getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; }},
  setAttribute(k, v) {{ attrs[k] = String(v); }},
}};
globalThis.window = {{ addEventListener() {{}} }};
globalThis.document = {{
  body: {{ appendChild() {{}} }},
  getElementById(id) {{ return id === "spof-toast" ? toastEl : null; }},
  querySelectorAll() {{ return []; }},
  addEventListener() {{}},
}};
{common_src}
window.SPOF.showToast("Link copied");
__emit(JSON.stringify({{ attrs, text: toastEl.textContent, visible: toastEl.classList.contains("show") }}));
"""
    out = _run_js_script(script, tmp_path / "toast")
    assert out["attrs"]["role"] == "status"
    assert out["attrs"]["aria-live"] == "polite"
    assert out["text"] == "Link copied"
    assert out["visible"] is True
