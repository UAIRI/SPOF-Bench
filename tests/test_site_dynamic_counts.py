"""Node/JSC-backed tests for dynamic UI counts and 4-pack rendering across the SPOF-Bench site."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
BENCHMARK_DATA_PATH = SITE_DIR / "data" / "benchmark_data.json"
COMMON_JS = SITE_DIR / "assets" / "common.js"
I18N_JS = SITE_DIR / "assets" / "i18n.js"
LEADERBOARD_JS = SITE_DIR / "assets" / "leaderboard.js"
METHODOLOGY_JS = SITE_DIR / "assets" / "methodology.js"
SUBMIT_JS = SITE_DIR / "assets" / "submit.js"
SUBMIT_HTML = SITE_DIR / "submit.html"

JSC_BINARY = Path(
    "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
)

STRESS_PACK_META = {
    "path": "artifacts/forkbench_core_stress_v0.7.2.json",
    "n_items": 168,
    "sha256": "9d67d3c646548a5862c68d4958ae2d6962eee2fdaf90fb1efc6e78968abc7187",
}

TEMPLATE_I18N_KEYS = [
    "home.proto.allTpl",
    "home.proto.llmTpl",
    "home.proto.dmTpl",
    "home.proto.dmFullctxTpl",
    "home.proto.noticeTpl",
    "meth.pf.llmTpl",
    "meth.pf.dmTpl",
    "meth.pf.crossTpl",
    "meth.pf.allTpl",
    "meth.st.titleTpl",
    "meth.st.descTpl",
    "meth.tech.summaryTpl",
    "meth.tech.introTpl",
]


def _find_js_runtime() -> tuple[str, str] | None:
    node = shutil.which("node")
    if node:
        return ("node", node)
    if JSC_BINARY.is_file():
        return ("jsc", str(JSC_BINARY))
    return None


def _run_js_script(script_body: str, tmp_path: Path) -> dict[str, Any]:
    """Execute a JS driver script in Node.js (preferred) or macOS JavaScriptCore."""
    runtime = _find_js_runtime()
    if runtime is None:
        pytest.skip("Neither Node.js nor JavaScriptCore runtime is available")
    _kind, binary = runtime
    shim = r"""
const __emit = typeof print === "function" ? print : console.log;
if (typeof globalThis.console === "undefined") {
  globalThis.console = { log: __emit, error: __emit, warn: __emit };
}
if (typeof globalThis.setTimeout === "undefined") {
  globalThis.setTimeout = function () { return 1; };
}
if (typeof globalThis.clearTimeout === "undefined") {
  globalThis.clearTimeout = function () {};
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

class FakeClassList {
  constructor(initial = []) {
    this._set = new Set(initial);
  }
  add(...cls) { cls.forEach((c) => c && this._set.add(c)); }
  remove(...cls) { cls.forEach((c) => this._set.delete(c)); }
  contains(c) { return this._set.has(c); }
  toggle(c, force) {
    if (force === undefined) {
      if (this._set.has(c)) { this._set.delete(c); return false; }
      this._set.add(c); return true;
    }
    if (force) { this._set.add(c); return true; }
    this._set.delete(c); return false;
  }
}

class FakeElement {
  constructor(tagName, attrs = {}, text = "") {
    this.tagName = String(tagName || "DIV").toUpperCase();
    this._attrs = { ...attrs };
    this.id = attrs.id || "";
    this.textContent = text;
    this.innerHTML = text;
    this.value = attrs.value !== undefined ? String(attrs.value) : "";
    this.checked = Boolean(attrs.checked);
    this.options = [];
    this.children = [];
    this.parentElement = null;
    this.dataset = {};
    this.style = {};
    this.classList = new FakeClassList((attrs.class || "").split(/\s+/).filter(Boolean));
    this._listeners = new Map();
  }
  appendChild(child) {
    child.parentElement = this;
    this.children.push(child);
    return child;
  }
  getAttribute(name) {
    if (name === "id") return this.id || null;
    return Object.prototype.hasOwnProperty.call(this._attrs, name) ? this._attrs[name] : null;
  }
  setAttribute(name, val) {
    this._attrs[name] = String(val);
    if (name === "id") this.id = String(val);
  }
  removeAttribute(name) {
    delete this._attrs[name];
    if (name === "id") this.id = "";
  }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push(fn);
  }
  dispatchEvent(ev) {
    const fns = this._listeners.get(ev.type) || [];
    for (const fn of fns) fn(ev);
  }
  matches(sel) {
    return sel.split(",").some((part) => this._matchesSingle(part.trim()));
  }
  _matchesSingle(sel) {
    if (!sel) return false;
    if (sel.includes(">")) {
      const parts = sel.split(">").map((s) => s.trim());
      if (parts.length === 2) {
        return this._matchesSingle(parts[1]) && Boolean(this.parentElement && this.parentElement._matchesSingle(parts[0]));
      }
    }
    if (sel.includes(" ")) {
      const parts = sel.split(/\s+/).filter(Boolean);
      if (parts.length === 2) {
        if (!this._matchesSingle(parts[1])) return false;
        let p = this.parentElement;
        while (p) {
          if (p._matchesSingle(parts[0])) return true;
          p = p.parentElement;
        }
        return false;
      }
    }
    let rest = sel;
    const attrRe = /\[([^\]=]+)(?:="([^"]*)")?\]/g;
    let m;
    while ((m = attrRe.exec(sel)) !== null) {
      const attrName = m[1];
      const attrVal = m[2];
      const actual = this.getAttribute(attrName);
      if (actual === null) return false;
      if (attrVal !== undefined && actual !== attrVal) return false;
    }
    rest = rest.replace(attrRe, "");
    const idMatch = rest.match(/#([A-Za-z0-9_-]+)/);
    if (idMatch) {
      if (this.id !== idMatch[1]) return false;
      rest = rest.replace(idMatch[0], "");
    }
    const clsMatches = [...rest.matchAll(/\.([A-Za-z0-9_-]+)/g)];
    for (const cm of clsMatches) {
      if (!this.classList.contains(cm[1])) return false;
      rest = rest.replace(cm[0], "");
    }
    const tag = rest.trim();
    if (tag && tag !== "*" && this.tagName !== tag.toUpperCase()) return false;
    return true;
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = (node) => {
      for (const ch of node.children) {
        if (ch.matches(sel)) out.push(ch);
        walk(ch);
      }
    };
    walk(this);
    return out;
  }
  querySelector(sel) {
    const all = this.querySelectorAll(sel);
    return all.length ? all[0] : null;
  }
  closest(sel) {
    let cur = this;
    while (cur) {
      if (cur.matches(sel)) return cur;
      cur = cur.parentElement;
    }
    return null;
  }
}

function createFakeEnv(root, fixtureData) {
  const winListeners = new Map();
  const docListeners = new Map();
  const storage = new Map();
  const win = {
    location: { search: "", href: "https://spof-bench.uairi.org/", hash: "" },
    localStorage: {
      getItem: (k) => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(String(k), String(v)),
    },
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, []);
      winListeners.get(type).push(fn);
    },
    dispatchEvent(ev) {
      const fns = winListeners.get(ev.type) || [];
      for (const fn of fns) fn(ev);
    },
  };
  const doc = {
    documentElement: { lang: "en" },
    body: root,
    title: "",
    activeElement: null,
    getElementById(id) {
      const stack = [root];
      while (stack.length) {
        const n = stack.shift();
        if (n.id === id) return n;
        for (const ch of n.children) stack.push(ch);
      }
      return null;
    },
    querySelectorAll(sel) { return root.querySelectorAll(sel); },
    querySelector(sel) { return root.querySelector(sel); },
    createElement(tag) { return new FakeElement(tag); },
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    dispatchEvent(ev) {
      const fns = docListeners.get(ev.type) || [];
      for (const fn of fns) fn(ev);
    },
  };
  globalThis.window = win;
  globalThis.document = doc;
  globalThis.location = win.location;
  globalThis.localStorage = win.localStorage;
  globalThis.history = { replaceState() {} };
  globalThis.fetch = async () => ({
    ok: true,
    status: 200,
    async json() { return fixtureData; },
  });
  return { win, doc };
}

async function flushMicrotasks(n = 12) {
  for (let i = 0; i < n; i += 1) {
    await Promise.resolve();
  }
}
"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    driver_path = tmp_path / "driver.js"
    driver_path.write_text(shim + "\n" + script_body, encoding="utf-8")
    proc = subprocess.run([binary, str(driver_path)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"JS driver failed ({binary}, rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert lines, f"JS driver produced no output (stderr={proc.stderr!r})"
    return json.loads(lines[-1])


def _load_benchmark_data() -> dict[str, Any]:
    return json.loads(BENCHMARK_DATA_PATH.read_text(encoding="utf-8"))


def _make_21_model_dataset(base_data: dict[str, Any]) -> dict[str, Any]:
    """Synthesize a 21-model dataset (11 LLMs + 10 Interactive DMs, 210 pairs) from benchmark_data.json."""
    data = copy.deepcopy(base_data)
    llm_template = next(m for m in data["v07_models"] if not m.get("is_decision_model"))
    new_llm = copy.deepcopy(llm_template)
    new_llm["key"] = "synthetic-llm-21"
    new_llm["label"] = "Synthetic LLM 21"
    new_llm["is_decision_model"] = False
    new_llm["is_full_context"] = False
    data["v07_models"].append(new_llm)

    # Add 20 new pairwise rows: 10 LLM-LLM pairs + 10 Cross-Protocol pairs -> 190 + 20 = 210
    sample_pair = copy.deepcopy(data["pairwise_choice_a"][0])
    for existing in base_data["v07_models"]:
        pair = copy.deepcopy(sample_pair)
        pair["model_a"] = new_llm["label"]
        pair["model_b"] = existing["label"]
        pair["pair_kind"] = "cross" if existing.get("is_decision_model") else "llm"
        data["pairwise_choice_a"].append(pair)

    return data


def _run_leaderboard_harness(fixture: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    lb_src = LEADERBOARD_JS.read_text(encoding="utf-8")
    fixture_json = json.dumps(fixture)
    script = f"""
const fixtureData = {fixture_json};
const root = new FakeElement("BODY");
const protoTabs = new FakeElement("DIV", {{ id: "protocol-tabs", class: "tab-group" }});
const btnAll = new FakeElement("BUTTON", {{ class: "tab-btn active", "data-protocol": "all", "data-i18n": "home.proto.all" }}, "All · Matched Budget (19)");
const btnLlm = new FakeElement("BUTTON", {{ class: "tab-btn", "data-protocol": "llm", "data-i18n": "home.proto.llm" }}, "Tool-Calling LLMs (9)");
const btnDm = new FakeElement("BUTTON", {{ class: "tab-btn", "data-protocol": "dm", "data-i18n": "home.proto.dm" }}, "Decision Models · Interactive (10)");
const btnFc = new FakeElement("BUTTON", {{ class: "tab-btn", "data-protocol": "dm_fullctx", "data-i18n": "home.proto.dmFullctx" }}, "Decision Models · Full-Ctx (10)");
protoTabs.appendChild(btnAll);
protoTabs.appendChild(btnLlm);
protoTabs.appendChild(btnDm);
protoTabs.appendChild(btnFc);
root.appendChild(protoTabs);

const notice = new FakeElement("DIV", {{ "data-i18n-html": "home.proto.notice" }}, "");
root.appendChild(notice);
root.appendChild(new FakeElement("DIV", {{ id: "pareto-chart-container" }}));
root.appendChild(new FakeElement("DIV", {{ id: "pareto-legend-items" }}));
root.appendChild(new FakeElement("DIV", {{ id: "lb-ref-strip" }}));
root.appendChild(new FakeElement("THEAD", {{ id: "lb-thead" }}));
root.appendChild(new FakeElement("TBODY", {{ id: "lb-tbody" }}));

const {{ doc }} = createFakeEnv(root, fixtureData);
{common_src}
{i18n_src}
{lb_src}

function snap() {{
  return {{
    all: btnAll.textContent,
    llm: btnLlm.textContent,
    dm: btnDm.textContent,
    dm_fullctx: btnFc.textContent,
    notice: notice.innerHTML,
  }};
}}

(async () => {{
  doc.dispatchEvent({{ type: "DOMContentLoaded" }});
  await flushMicrotasks();
  const enInitial = snap();
  window.SPOF_I18N.setLang("zh");
  const zhAfterToggle = snap();
  window.SPOF_I18N.setLang("en");
  const enAfterReturn = snap();
  __emit(JSON.stringify({{ enInitial, zhAfterToggle, enAfterReturn }}));
}})();
"""
    return _run_js_script(script, tmp_path)


def _run_methodology_harness(fixture: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    meth_src = METHODOLOGY_JS.read_text(encoding="utf-8")
    fixture_json = json.dumps(fixture)
    script = f"""
const fixtureData = {fixture_json};
const root = new FakeElement("BODY");
const details = new FakeElement("DETAILS", {{ id: "tech-details", class: "tech-drawer" }});
const summary = new FakeElement("SUMMARY", {{ "data-i18n": "meth.tech.summary" }}, "Technical appendix: POMDP formulation, pack validation (incl. L2 leakage), and all-171 Holm-Bonferroni tests");
const techIntro = new FakeElement("P", {{ "data-i18n": "meth.tech.intro" }}, "");
details.appendChild(summary);
details.appendChild(techIntro);
details.appendChild(new FakeElement("TBODY", {{ id: "gates-tbody" }}));

const pairwiseSec = new FakeElement("DIV", {{ id: "pairwise-stats" }});
const heading = new FakeElement("H3", {{ "data-i18n": "meth.st.title" }}, "Paired Student-t and Holm-Bonferroni tests across all 19 models (n = 64)");
const pairDesc = new FakeElement("P", {{ "data-i18n": "meth.st.desc" }}, "");
const pairTabs = new FakeElement("DIV", {{ id: "pair-filter-tabs", class: "tab-group" }});
const btnLlm = new FakeElement("BUTTON", {{ class: "tab-btn active", "data-pair-filter": "llm", "data-i18n": "meth.pf.llm" }}, "Tool-Calling LLMs (36)");
const btnDm = new FakeElement("BUTTON", {{ class: "tab-btn", "data-pair-filter": "dm", "data-i18n": "meth.pf.dm" }}, "Decision Models (45)");
const btnCross = new FakeElement("BUTTON", {{ class: "tab-btn", "data-pair-filter": "cross", "data-i18n": "meth.pf.cross" }}, "Cross-Protocol (90)");
const btnAll = new FakeElement("BUTTON", {{ class: "tab-btn", "data-pair-filter": "all", "data-i18n": "meth.pf.all" }}, "All Pairs (171)");
pairTabs.appendChild(btnLlm);
pairTabs.appendChild(btnDm);
pairTabs.appendChild(btnCross);
pairTabs.appendChild(btnAll);
pairwiseSec.appendChild(heading);
pairwiseSec.appendChild(pairTabs);
pairwiseSec.appendChild(pairDesc);
pairwiseSec.appendChild(new FakeElement("TBODY", {{ id: "pairwise-tbody" }}));
details.appendChild(pairwiseSec);
root.appendChild(details);

const {{ doc }} = createFakeEnv(root, fixtureData);
{common_src}
{i18n_src}
{meth_src}

function snap() {{
  return {{
    llm: btnLlm.textContent,
    dm: btnDm.textContent,
    cross: btnCross.textContent,
    all: btnAll.textContent,
    heading: heading.textContent,
    summary: summary.textContent,
    desc: pairDesc.textContent,
    intro: techIntro.textContent,
  }};
}}

(async () => {{
  doc.dispatchEvent({{ type: "DOMContentLoaded" }});
  await flushMicrotasks();
  const enInitial = snap();
  window.SPOF_I18N.setLang("zh");
  const zhAfterToggle = snap();
  window.SPOF_I18N.setLang("en");
  const enAfterReturn = snap();
  __emit(JSON.stringify({{ enInitial, zhAfterToggle, enAfterReturn }}));
}})();
"""
    return _run_js_script(script, tmp_path)


def _run_submit_harness(fixture: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    common_src = COMMON_JS.read_text(encoding="utf-8")
    i18n_src = I18N_JS.read_text(encoding="utf-8")
    submit_src = SUBMIT_JS.read_text(encoding="utf-8")
    fixture_json = json.dumps(fixture)
    script = f"""
const fixtureData = {fixture_json};
const root = new FakeElement("BODY");
const estPack = new FakeElement("SELECT", {{ id: "est-pack", value: "base_64" }});
const estProfile = new FakeElement("SELECT", {{ id: "est-profile", value: "reasoning_flagship" }});
const estCurrency = new FakeElement("SELECT", {{ id: "est-currency", value: "¥" }});
const estIn = new FakeElement("INPUT", {{ id: "est-in", value: "10.0" }});
const estCache = new FakeElement("INPUT", {{ id: "est-cache", value: "2.0" }});
const estOut = new FakeElement("INPUT", {{ id: "est-out", value: "30.0" }});
const estHit = new FakeElement("INPUT", {{ id: "est-hit", value: "64" }});
const estResult = new FakeElement("DIV", {{ id: "est-result" }});
const packTbody = new FakeElement("TBODY", {{ id: "pack-sha-tbody" }});
[estPack, estProfile, estCurrency, estIn, estCache, estOut, estHit, estResult, packTbody].forEach((el) => root.appendChild(el));

const {{ doc }} = createFakeEnv(root, fixtureData);
{common_src}
{i18n_src}
{submit_src}

(async () => {{
  doc.dispatchEvent({{ type: "DOMContentLoaded" }});
  await flushMicrotasks();
  const enHtml = packTbody.innerHTML;
  window.SPOF_I18N.setLang("zh");
  const zhHtml = packTbody.innerHTML;
  __emit(JSON.stringify({{ enHtml, zhHtml }}));
}})();
"""
    return _run_js_script(script, tmp_path)


def test_leaderboard_dynamic_protocol_tabs_real_20_and_synthetic_21_models(
    tmp_path: Path,
) -> None:
    """leaderboard.js must dynamically compute all 4 protocol tab labels in EN and ZH for 20 and 21 models."""
    real_data = _load_benchmark_data()
    res_20 = _run_leaderboard_harness(real_data, tmp_path / "lb20")

    for snap in (res_20["enInitial"], res_20["enAfterReturn"]):
        assert snap["all"] == "All · Matched Budget (20)"
        assert snap["llm"] == "Tool-Calling LLMs (10)"
        assert snap["dm"] == "Decision Models · Interactive (10)"
        assert snap["dm_fullctx"] == "Decision Models · Full-Ctx (10)"
        assert "All 20 primary leaderboard models" in snap["notice"]
        assert "(10 tool-calling LLMs and 10 " in snap["notice"]
        assert "Decision Models · Full-Ctx (10)" in snap["notice"]

    zh_20 = res_20["zhAfterToggle"]
    assert zh_20["all"] == "全部 · 同口径限额 (20)"
    assert zh_20["llm"] == "工具调用大模型 (10)"
    assert zh_20["dm"] == "决策型模型 · 交互查档 (10)"
    assert zh_20["dm_fullctx"] == "决策型模型 · 全量对照 (10)"
    assert "主榜全部 20 款模型" in zh_20["notice"]
    assert "10 款工具调用大模型与 10 款" in zh_20["notice"]
    assert "决策型模型 · 全量对照 (10)" in zh_20["notice"]

    # Synthetic 21-model dataset (+1 LLM -> 21 / 11 / 10 / 10)
    synth_21 = _make_21_model_dataset(real_data)
    res_21 = _run_leaderboard_harness(synth_21, tmp_path / "lb21")

    for snap in (res_21["enInitial"], res_21["enAfterReturn"]):
        assert snap["all"] == "All · Matched Budget (21)"
        assert snap["llm"] == "Tool-Calling LLMs (11)"
        assert snap["dm"] == "Decision Models · Interactive (10)"
        assert snap["dm_fullctx"] == "Decision Models · Full-Ctx (10)"
        assert "All 21 primary leaderboard models" in snap["notice"]
        assert "(11 tool-calling LLMs and 10 " in snap["notice"]
        assert "{n}" not in snap["all"]

    zh_21 = res_21["zhAfterToggle"]
    assert zh_21["all"] == "全部 · 同口径限额 (21)"
    assert zh_21["llm"] == "工具调用大模型 (11)"
    assert zh_21["dm"] == "决策型模型 · 交互查档 (10)"
    assert zh_21["dm_fullctx"] == "决策型模型 · 全量对照 (10)"
    assert "主榜全部 21 款模型" in zh_21["notice"]
    assert "11 款工具调用大模型与 10 款" in zh_21["notice"]


def test_methodology_dynamic_pair_tabs_heading_and_summary_20_and_21_models(
    tmp_path: Path,
) -> None:
    """methodology.js must dynamically compute all 4 pair tabs, heading, and appendix summary in EN and ZH."""
    real_data = _load_benchmark_data()
    res_20 = _run_methodology_harness(real_data, tmp_path / "meth20")

    for snap in (res_20["enInitial"], res_20["enAfterReturn"]):
        assert snap["llm"] == "Tool-Calling LLMs (45)"
        assert snap["dm"] == "Decision Models (45)"
        assert snap["cross"] == "Cross-Protocol (100)"
        assert snap["all"] == "All Pairs (190)"
        assert (
            snap["heading"]
            == "Paired Student-t and Holm-Bonferroni tests across all 20 models (n = 64)"
        )
        assert "all-190 Holm-Bonferroni tests" in snap["summary"]
        assert "All 20 models are paired" in snap["desc"]
        assert "all 190 pairs" in snap["desc"]
        assert "all 20 verified models" in snap["intro"]
        for field_val in snap.values():
            assert "{models}" not in field_val
            assert "{pairs}" not in field_val
            assert "{n}" not in field_val

    zh_20 = res_20["zhAfterToggle"]
    assert zh_20["llm"] == "工具调用大模型 (45)"
    assert zh_20["dm"] == "决策型模型 (45)"
    assert zh_20["cross"] == "跨协议对比 (100)"
    assert zh_20["all"] == "全部 190 对"
    assert (
        zh_20["heading"] == "全 20 模型配对 Student-t 与 Holm-Bonferroni 检验 (n = 64)"
    )
    assert "全 20 模型 190 对检验" in zh_20["summary"]
    assert "全部 20 款模型" in zh_20["desc"]
    assert "全部 190 对" in zh_20["desc"]
    assert "全部 20 款模型的 190 对" in zh_20["intro"]

    # Synthetic 21-model dataset (11 LLMs, 10 DMs -> 55 / 45 / 110 / 210)
    synth_21 = _make_21_model_dataset(real_data)
    res_21 = _run_methodology_harness(synth_21, tmp_path / "meth21")

    for snap in (res_21["enInitial"], res_21["enAfterReturn"]):
        assert snap["llm"] == "Tool-Calling LLMs (55)"
        assert snap["dm"] == "Decision Models (45)"
        assert snap["cross"] == "Cross-Protocol (110)"
        assert snap["all"] == "All Pairs (210)"
        assert (
            snap["heading"]
            == "Paired Student-t and Holm-Bonferroni tests across all 21 models (n = 64)"
        )
        assert "all-210 Holm-Bonferroni tests" in snap["summary"]
        assert "All 21 models are paired" in snap["desc"]
        assert "all 210 pairs" in snap["desc"]
        assert "all 21 verified models" in snap["intro"]
        for field_val in snap.values():
            assert "{models}" not in field_val
            assert "{pairs}" not in field_val
            assert "{n}" not in field_val

    zh_21 = res_21["zhAfterToggle"]
    assert zh_21["llm"] == "工具调用大模型 (55)"
    assert zh_21["dm"] == "决策型模型 (45)"
    assert zh_21["cross"] == "跨协议对比 (110)"
    assert zh_21["all"] == "全部 210 对"
    assert (
        zh_21["heading"] == "全 21 模型配对 Student-t 与 Holm-Bonferroni 检验 (n = 64)"
    )
    assert "全 21 模型 210 对检验" in zh_21["summary"]
    assert "全部 21 款模型" in zh_21["desc"]
    assert "全部 210 对" in zh_21["desc"]
    assert "全部 21 款模型的 210 对" in zh_21["intro"]


def test_submit_renders_four_packs_and_falls_back_cleanly_for_three_packs(
    tmp_path: Path,
) -> None:
    """submit.js must render core_stress_v072 alongside the 3 v0.7.0 packs, and handle 3-pack data safely."""
    real_data = _load_benchmark_data()

    # 4-pack dataset including core_stress_v072
    four_pack_data = copy.deepcopy(real_data)
    four_pack_data["packs"]["core_stress_v072"] = copy.deepcopy(STRESS_PACK_META)
    res_4 = _run_submit_harness(four_pack_data, tmp_path / "sub4")

    assert res_4["enHtml"].count("<tr>") == 4
    assert "Core v0.7.0" in res_4["enHtml"]
    assert "Core Stress v0.7.2" in res_4["enHtml"]
    assert "artifacts/forkbench_core_stress_v0.7.2.json" in res_4["enHtml"]
    assert "168 games (counterfactual)" in res_4["enHtml"]
    assert STRESS_PACK_META["sha256"] in res_4["enHtml"]
    assert "Mini v0.7.0" in res_4["enHtml"]
    assert "Clean 4×T0 Control" in res_4["enHtml"]

    assert res_4["zhHtml"].count("<tr>") == 4
    assert "反事实压力伴随包 v0.7.2" in res_4["zhHtml"]
    assert "168 局（反事实配对）" in res_4["zhHtml"]
    assert STRESS_PACK_META["sha256"] in res_4["zhHtml"]

    # 3-pack dataset omitting core_stress_v072
    three_pack_data = copy.deepcopy(real_data)
    three_pack_data["packs"].pop("core_stress_v072", None)
    res_3 = _run_submit_harness(three_pack_data, tmp_path / "sub3")

    assert res_3["enHtml"].count("<tr>") == 3
    assert "Core Stress v0.7.2" not in res_3["enHtml"]
    assert "Core v0.7.0" in res_3["enHtml"]
    assert "Mini v0.7.0" in res_3["enHtml"]
    assert "Clean 4×T0 Control" in res_3["enHtml"]
    assert res_3["zhHtml"].count("<tr>") == 3


def test_submit_copy_and_dynamic_i18n_templates_synchronized(tmp_path: Path) -> None:
    """submit.html and i18n.js must reflect 4 frozen v0.7.x packs and define all EN/ZH templates."""
    submit_html = SUBMIT_HTML.read_text(encoding="utf-8")
    assert "three frozen" not in submit_html.lower()
    assert "four frozen v0.7.x packs" in submit_html

    i18n_src = I18N_JS.read_text(encoding="utf-8")
    assert "three frozen" not in i18n_src.lower()
    assert "全部 3 个冻结" not in i18n_src
    assert "four frozen v0.7.x packs" in i18n_src
    assert "全部 4 个冻结 v0.7.x 题包" in i18n_src

    script = f"""
const root = new FakeElement("BODY");
createFakeEnv(root, {{}});
{i18n_src}
const keys = {json.dumps(TEMPLATE_I18N_KEYS)};
const dict = window.SPOF_I18N.DICT;
const missingEn = keys.filter((k) => !dict.en[k] || !dict.en[k].trim());
const missingZh = keys.filter((k) => !dict.zh[k] || !dict.zh[k].trim());
__emit(JSON.stringify({{ checked: keys.length, missingEn, missingZh }}));
"""
    res = _run_js_script(script, tmp_path / "i18n")
    assert res["checked"] == len(TEMPLATE_I18N_KEYS)
    assert res["missingEn"] == []
    assert res["missingZh"] == []
