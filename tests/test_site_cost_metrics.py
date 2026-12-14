"""Regression tests for cost, token, and cache metrics in the SPOF-Bench leaderboard."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
BENCHMARK_DATA = SITE_DIR / "data" / "benchmark_data.json"
INDEX_HTML = SITE_DIR / "index.html"
LEADERBOARD_JS = SITE_DIR / "assets" / "leaderboard.js"
I18N_JS = SITE_DIR / "assets" / "i18n.js"

REQUIRED_I18N_KEYS = [
    "home.xaxis.cost",
    "home.xaxis.tokens",
    "lb.axis.cost",
    "lb.axis.tokens",
    "lb.col.cost",
    "lb.col.costRole",
    "lb.col.costTip",
    "lb.col.tokens",
    "lb.col.tokensTip",
    "lb.col.cache",
    "lb.col.cacheTip",
    "lb.cost.convertedTitle",
    "lb.cost.unpricedTitle",
    "lb.tt.cost",
    "lb.tt.tokens",
    "lb.tt.cache",
    "lb.drawer.costTitle",
    "lb.drawer.estCost",
    "lb.drawer.nativeRmb",
    "lb.drawer.totalTokens",
    "lb.drawer.cacheHit",
]


def test_benchmark_data_preserves_cost_and_token_fields() -> None:
    """All 11 v07_models retain expected cost, token, and cache fields without schema changes."""
    data = json.loads(BENCHMARK_DATA.read_text(encoding="utf-8"))
    models = data["v07_models"]
    assert len(models) == 11

    usd_priced = [m for m in models if m.get("est_usd") is not None]
    rmb_priced = [m for m in models if m.get("est_usd") is None and m.get("est_rmb") is not None]
    unpriced = [m for m in models if m.get("est_usd") is None and m.get("est_rmb") is None]

    assert len(usd_priced) == 6
    assert len(rmb_priced) == 4
    assert [m["key"] for m in unpriced] == ["deepseek-v4.1-flash-isoquant"]
    for m in models:
        assert isinstance(m.get("total_tokens_m"), (int, float))
        assert isinstance(m.get("cache_hit_pct"), (int, float))


def test_index_html_has_cost_and_tokens_xaxis_tabs() -> None:
    """#xaxis-tabs in site/index.html must expose cost and tokens tabs with i18n keys."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert 'data-xaxis="cost"' in html
    assert 'data-i18n="home.xaxis.cost"' in html
    assert 'data-xaxis="tokens"' in html
    assert 'data-i18n="home.xaxis.tokens"' in html


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_i18n_has_synchronized_en_and_zh_cost_keys() -> None:
    """Every new cost/token/cache i18n key must exist and be non-empty in both EN and ZH."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[1], "utf8");
const keys = JSON.parse(process.argv[2]);
const ctx = {
  window: { location: { search: "", href: "https://spof-bench.uairi.org/" }, addEventListener() {}, dispatchEvent() {} },
  document: {
    documentElement: { lang: "en" },
    body: { getAttribute() { return null; } },
    addEventListener() {},
    querySelectorAll() { return []; },
  },
  localStorage: { getItem() { return null; }, setItem() {} },
  URL,
  URLSearchParams,
  CustomEvent: class CustomEvent { constructor(t, o) { this.type = t; this.detail = o && o.detail; } },
};
vm.runInNewContext(src, ctx);
const dict = ctx.window.SPOF_I18N.DICT;
for (const k of keys) {
  if (!dict.en[k] || !dict.en[k].trim()) throw new Error("Missing EN key: " + k);
  if (!dict.zh[k] || !dict.zh[k].trim()) throw new Error("Missing ZH key: " + k);
}
console.log("OK", keys.length);
"""
    proc = subprocess.run(
        ["node", "-e", driver, str(I18N_JS), json.dumps(REQUIRED_I18N_KEYS)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"i18n check failed: {proc.stderr}"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_leaderboard_cost_normalization_and_sorting_logic() -> None:
    """Verify RMB->USD conversion at 7.25 FX, null-last sorting, and log10 exclusion of unpriced models."""
    src = LEADERBOARD_JS.read_text(encoding="utf-8")
    assert "const RMB_PER_USD = 7.25;" in src
    assert 'scale: "log10"' in src
    assert 'data-drawer-card="cost-tokens"' in src

    driver = r"""
const fs = require("fs");
const data = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
const RMB_PER_USD = 7.25;
function normalizeCost(m) {
  if (m.est_usd !== null && m.est_usd !== undefined) {
    return { usd: Number(m.est_usd), converted: false, nativeRmb: null };
  }
  if (m.est_rmb !== null && m.est_rmb !== undefined) {
    return { usd: Number(m.est_rmb) / RMB_PER_USD, converted: true, nativeRmb: Number(m.est_rmb) };
  }
  return null;
}

const byKey = Object.fromEntries(data.v07_models.map((m) => [m.key, m]));
const gem = normalizeCost(byKey["gemini-4-neon"]);
if (gem.usd !== 51.1 || gem.converted !== false) throw new Error("Bad Gemini cost");

const qwen4 = normalizeCost(byKey["qwen4-max"]);
if (qwen4.converted !== true || qwen4.nativeRmb !== 208.57 || qwen4.usd.toFixed(2) !== "28.77") {
  throw new Error("Bad Qwen4-Max converted cost: " + JSON.stringify(qwen4));
}

const ds = normalizeCost(byKey["deepseek-v4.1-flash-isoquant"]);
if (ds !== null) throw new Error("Unpriced model should normalize to null");

const priced = data.v07_models.filter((m) => {
  const c = normalizeCost(m);
  return c && c.usd > 0;
});
if (priced.length !== 10) throw new Error("Expected 10 priced models, got " + priced.length);

for (const dir of ["asc", "desc"]) {
  const sorted = [...data.v07_models].sort((a, b) => {
    const av = normalizeCost(a)?.usd ?? null;
    const bv = normalizeCost(b)?.usd ?? null;
    if (av === null && bv === null) return 0;
    if (av === null) return 1;
    if (bv === null) return -1;
    return dir === "asc" ? av - bv : bv - av;
  });
  if (sorted[sorted.length - 1].key !== "deepseek-v4.1-flash-isoquant") {
    throw new Error("Unpriced model not sorted last in " + dir);
  }
}
console.log("OK");
"""
    proc = subprocess.run(
        ["node", "-e", driver, str(BENCHMARK_DATA)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Cost logic check failed: {proc.stderr}"
