"""Tests for private-split generation, lexicon parameterization, held-out metadata, and UI."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from spof_bench.benchmark_pack import (
    PRIVATE_SEED_MAX,
    PRIVATE_SEED_MIN,
    audit_pack_design_integrity,
    build_benchmark_pack,
)
from spof_bench.engine import (
    DEFAULT_PUBLIC_LEXICON,
    EntityLexicon,
    load_entity_lexicon,
)
from spof_bench.qc import (
    run_l2_qc_audit,
    run_paraphrase_qc_audit,
    run_structural_leakage_qc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
COMMON_JS = SITE_DIR / "assets" / "common.js"
I18N_JS = SITE_DIR / "assets" / "i18n.js"
LEADERBOARD_JS = SITE_DIR / "assets" / "leaderboard.js"
BENCHMARK_DATA_JSON = SITE_DIR / "data" / "benchmark_data.json"
LEADERBOARD_JSON = REPO_ROOT / "results" / "leaderboard_v0.7.json"

FROZEN_MINI_V07_HASH = "b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f"


def _make_private_lexicon_dict() -> dict[str, list[str]]:
    """Construct a valid disjoint fictional lexicon for test-only private split checks."""
    return {
        "upstream_names": [
            "Alabaster-Vault-Grid",
            "Bramble-Spire-Vault",
            "Cinder-Lattice-Core",
            "Dusk-Beacon-Grid",
            "Ember-Pillar-Mesh",
            "Fallow-Ridge-Vault",
            "Glimmer-Tide-Core",
            "Hearth-Crest-Store",
            "Iridium-Crest-Grid",
            "Javelin-Basin-Vault",
        ],
        "relay_names": [
            "Ivory-Span-Relay",
            "Juniper-Fold-Bridge",
            "Kestrel-Arc-Exchange",
            "Lichen-Weft-Router",
            "Meadow-Slip-Transit",
            "Nectar-Knot-Switch",
            "Orchard-Drift-Gateway",
            "Pebble-Loop-Fabric",
            "Quill-Shunt-Relay",
            "Rivulet-Step-Bridge",
            "Saffron-Fork-Transit",
            "Thicket-Veil-Router",
            "Upland-Chord-Relay",
            "Velvet-Spur-Bridge",
            "Willow-Link-Transit",
            "Xylem-Gate-Router",
            "Yonder-Mesh-Relay",
            "Zircon-Band-Bridge",
            "Amber-Trellis-Relay",
            "Basalt-Vane-Bridge",
        ],
        "vendor_names": [
            "Alder-Bay-Ops",
            "Bison-Cove-Systems",
            "Clover-Dell-Group",
            "Dahlia-Edge-Works",
            "Ermine-Fen-Logic",
            "Falcon-Grove-Labs",
            "Gorse-Heath-Cloud",
            "Heron-Inlet-Tech",
            "Indigo-Jetty-Ops",
            "Jackal-Knoll-Works",
            "Kelp-Ledge-Systems",
            "Linden-Marsh-Labs",
            "Mallow-Nook-Group",
            "Nettle-Oak-Logic",
            "Osprey-Pass-Cloud",
            "Poplar-Quay-Tech",
            "Quince-Reach-Ops",
            "Rowan-Shoal-Works",
            "Sorrel-Tarn-Labs",
            "Teasel-Upland-Group",
            "Umber-Vale-Systems",
            "Vervain-Weir-Logic",
            "Wren-Yard-Cloud",
            "Yarrow-Zone-Tech",
            "Zinnia-Arch-Ops",
            "Acorn-Brook-Works",
            "Birch-Crag-Systems",
            "Cedar-Dune-Labs",
            "Elder-Firth-Group",
            "Finch-Glen-Logic",
        ],
        "reviewer_names": [
            "Loom-Audit-Desk",
            "Spindle-Risk-Lab",
            "Weave-Signal-Desk",
            "Shuttle-Brief-Lab",
        ],
    }


def _write_private_lexicon_file(tmp_path: Path) -> Path:
    path = tmp_path / "private_lexicon_test.json"
    path.write_text(json.dumps(_make_private_lexicon_dict(), indent=2), encoding="utf-8")
    return path


def test_default_public_lexicon_valid_and_complete() -> None:
    DEFAULT_PUBLIC_LEXICON.validate()
    assert len(DEFAULT_PUBLIC_LEXICON.upstream_names) >= 10
    assert len(DEFAULT_PUBLIC_LEXICON.relay_names) >= 20
    assert len(DEFAULT_PUBLIC_LEXICON.vendor_names) >= 30
    assert len(DEFAULT_PUBLIC_LEXICON.reviewer_names) >= 4


def test_load_entity_lexicon_disjoint_and_validation(tmp_path: Path) -> None:
    lex_path = _write_private_lexicon_file(tmp_path)
    lex = load_entity_lexicon(lex_path, require_disjoint_from_public=True)
    assert lex.all_names().isdisjoint(DEFAULT_PUBLIC_LEXICON.all_names())
    assert len(lex.sha256()) == 64

    # Overlap with public lexicon must fail when require_disjoint_from_public=True
    bad_overlap = _make_private_lexicon_dict()
    bad_overlap["upstream_names"][0] = DEFAULT_PUBLIC_LEXICON.upstream_names[0]
    overlap_path = tmp_path / "overlap_lexicon.json"
    overlap_path.write_text(json.dumps(bad_overlap), encoding="utf-8")
    with pytest.raises(ValueError, match="overlapping names"):
        load_entity_lexicon(overlap_path, require_disjoint_from_public=True)

    # Banned real-world brand must fail validation
    bad_brand = _make_private_lexicon_dict()
    bad_brand["vendor_names"][0] = "Amazon-Bay-Ops"
    with pytest.raises(ValueError, match="banned real-world brand"):
        EntityLexicon(
            relay_names=tuple(bad_brand["relay_names"]),
            upstream_names=tuple(bad_brand["upstream_names"]),
            vendor_names=tuple(bad_brand["vendor_names"]),
            reviewer_names=tuple(bad_brand["reviewer_names"]),
        ).validate()

    # Duplicate Skin-B stem within a category must fail validation
    dup_stem = _make_private_lexicon_dict()
    dup_stem["upstream_names"][1] = "Alabaster-Spire-Vault"
    with pytest.raises(ValueError, match="Duplicate Skin-B stem"):
        EntityLexicon(
            relay_names=tuple(dup_stem["relay_names"]),
            upstream_names=tuple(dup_stem["upstream_names"]),
            vendor_names=tuple(dup_stem["vendor_names"]),
            reviewer_names=tuple(dup_stem["reviewer_names"]),
        ).validate()


def test_public_mini_pack_snapshots_and_frozen_hashes_unchanged() -> None:
    """Default lexicon parameterization must preserve frozen pack hashes and world snapshots bit-for-bit."""
    from spof_bench.benchmark_pack import BenchmarkPack

    frozen_mini = BenchmarkPack.load(REPO_ROOT / "artifacts" / "forkbench_mini_v0.7.json", verify=True)
    assert frozen_mini.pack_hash == FROZEN_MINI_V07_HASH

    rebuilt_default = build_benchmark_pack(preset="mini_v07", runoff_samples=100)
    rebuilt_explicit = build_benchmark_pack(
        preset="mini_v07",
        runoff_samples=100,
        lexicon=DEFAULT_PUBLIC_LEXICON,
    )
    assert rebuilt_default.pack_hash == rebuilt_explicit.pack_hash
    assert "is_private_split" not in rebuilt_default.metadata

    # Every base checkpoint world snapshot generated by the engine must be bit-for-bit identical to frozen v0.7
    frozen_base = [it for it in frozen_mini.items if it.group == "base"]
    rebuilt_base = [it for it in rebuilt_default.items if it.group == "base"]
    assert len(frozen_base) == len(rebuilt_base) == 12
    for f_it, r_it in zip(frozen_base, rebuilt_base):
        assert f_it.checkpoint_id == r_it.checkpoint_id
        assert f_it.snapshot.state_hash == r_it.snapshot.state_hash
        assert f_it.snapshot.world_state_json == r_it.snapshot.world_state_json


def test_private_mini_pack_generation_seed_isolation_and_lexicon_disjointness(tmp_path: Path) -> None:
    from dataclasses import asdict

    lex_path = _write_private_lexicon_file(tmp_path)
    lex = load_entity_lexicon(lex_path, require_disjoint_from_public=True)

    # Missing lexicon must be rejected for private presets
    with pytest.raises(ValueError, match="disjoint custom lexicon"):
        build_benchmark_pack(preset="private_mini_v07", runoff_samples=100)

    # Public lexicon must be rejected for private presets
    with pytest.raises(ValueError, match="overlapping names"):
        build_benchmark_pack(
            preset="private_mini_v07",
            lexicon=DEFAULT_PUBLIC_LEXICON,
            runoff_samples=100,
        )

    pack = build_benchmark_pack(
        preset="private_mini_v07",
        lexicon_path=lex_path,
        runoff_samples=100,
    )
    assert pack.metadata["is_private_split"] is True
    assert pack.metadata["lexicon_sha256"] == lex.sha256()
    assert pack.metadata["seed_range"] == [PRIVATE_SEED_MIN, PRIVATE_SEED_MAX]
    assert len(pack.items) == 42

    # All seeds must fall strictly inside 50000..59999 (zero overlap with public 1000..4999)
    public_seed_range = set(range(1000, 5000))
    for item in pack.items:
        seed = int(item.snapshot.metadata["seed"])
        assert PRIVATE_SEED_MIN <= seed <= PRIVATE_SEED_MAX
        assert seed not in public_seed_range

    # Zero public entity names may appear anywhere in the serialized private pack
    serialized = json.dumps(asdict(pack))
    for public_name in DEFAULT_PUBLIC_LEXICON.all_names():
        assert public_name not in serialized, f"Public entity leaked into private pack: {public_name}"

    audit = audit_pack_design_integrity(pack)
    assert audit["passed_all_gates"], f"Private pack failed design integrity audit: {audit}"


def test_private_lexicon_passes_offline_qc_gates(tmp_path: Path) -> None:
    from spof_bench.types import DifficultyTier

    lex_path = _write_private_lexicon_file(tmp_path)
    lex = load_entity_lexicon(lex_path, require_disjoint_from_public=True)

    l2 = run_l2_qc_audit(
        tier=DifficultyTier.D2_FRONTIER,
        seeds=list(range(50000, 50020)),
        periods_per_world=6,
        lexicon=lex,
    )
    assert l2.passed_all_gates, f"L2 QC failed on private lexicon: {l2.gate_details}"

    para = run_paraphrase_qc_audit(
        tier=DifficultyTier.D3_HIGH_CEILING,
        seeds=list(range(55000, 55020)),
        periods_per_world=5,
        lexicon=lex,
    )
    assert para["passed_all_gates"], f"Paraphrase QC failed on private lexicon: {para}"

    leak = run_structural_leakage_qc(
        tier=DifficultyTier.D2_FRONTIER,
        seeds=list(range(50000, 50030)),
        periods_per_world=8,
        lexicon=lex,
    )
    assert leak["passed_all_gates"], f"Structural leakage QC failed on private lexicon: {leak}"


def test_build_v07_packs_guard_blocks_tracked_directories(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import build_v07_packs  # type: ignore
    finally:
        sys.path.pop(0)

    with pytest.raises(SystemExit, match="Refusing to write private split"):
        build_v07_packs._guard_private_output_path(REPO_ROOT / "artifacts" / "private_core.json")

    with pytest.raises(SystemExit, match="Refusing to write private split"):
        build_v07_packs._guard_private_output_path(REPO_ROOT / "src" / "forkbench" / "private.json")

    # External temp path is allowed
    assert build_v07_packs._guard_private_output_path(tmp_path / "private_core.json") == (
        tmp_path / "private_core.json"
    ).resolve()


def test_ingest_submission_and_build_site_data_preserve_held_out_metadata(tmp_path: Path) -> None:
    tmp_lb = tmp_path / "leaderboard_v0.7.json"
    shutil.copy2(LEADERBOARD_JSON, tmp_lb)
    submission = REPO_ROOT / "results" / "submissions" / "gemini-4-neon.submission.json"
    assert submission.exists()

    # Invalid date format must fail
    bad_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "ingest_submission.py"),
            "--submission",
            str(submission),
            "--key",
            "gemini_4_neon_test",
            "--label",
            "Gemini 4 Neon Test",
            "--family",
            "Google",
            "--leaderboard",
            str(tmp_lb),
            "--held-out-verified",
            "--held-out-verified-date",
            "2026/12/10",
        ],
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode != 0

    # Valid ingestion with held-out metadata
    ok_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "ingest_submission.py"),
            "--submission",
            str(submission),
            "--key",
            "gemini_4_neon_test",
            "--label",
            "Gemini 4 Neon Test",
            "--family",
            "Google",
            "--leaderboard",
            str(tmp_lb),
            "--held-out-verified",
            "--held-out-split-version",
            "Private Split v0.7",
            "--held-out-verified-date",
            "2026-12-10",
            "--held-out-delta-v",
            "512.4",
        ],
        capture_output=True,
        text=True,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr + ok_proc.stdout

    lb_data = json.loads(tmp_lb.read_text(encoding="utf-8"))
    entry = next(m for m in lb_data["v07_models"] if m["key"] == "gemini_4_neon_test")
    assert entry["held_out_verified"] is True
    assert entry["held_out_split_version"] == "Private Split v0.7"
    assert entry["held_out_verified_date"] == "2026-12-10"
    assert entry["held_out_delta_v"] == pytest.approx(512.4)

    # Verify build_site_data helper preserves held-out metadata onto matching site models
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import build_site_data  # type: ignore
    finally:
        sys.path.pop(0)

    meta_map = build_site_data.load_held_out_metadata(tmp_lb)
    assert "gemini_4_neon_test" in meta_map
    site_models = [
        {"key": "gemini_4_neon_test", "label": "Gemini 4 Neon Test"},
        {"key": "unverified_model", "label": "Unverified"},
    ]
    build_site_data.merge_held_out_metadata(site_models, meta_map)
    assert site_models[0]["held_out_verified"] is True
    assert site_models[0]["held_out_split_version"] == "Private Split v0.7"
    assert site_models[0]["held_out_verified_date"] == "2026-12-10"
    assert site_models[0]["held_out_delta_v"] == pytest.approx(512.4)
    assert "held_out_verified" not in site_models[1]


def test_committed_data_has_no_fabricated_held_out_claims() -> None:
    lb = json.loads(LEADERBOARD_JSON.read_text(encoding="utf-8"))
    for m in lb.get("v07_models", []):
        assert not m.get("held_out_verified"), f"Unexpected held_out_verified on {m.get('key')}"

    site_data = json.loads(BENCHMARK_DATA_JSON.read_text(encoding="utf-8"))
    for m in site_data.get("v07_models", []):
        assert not m.get("held_out_verified"), f"Unexpected held_out_verified on {m.get('key')}"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not available")
def test_leaderboard_ui_held_out_badge_filter_and_expanded_row_en_zh() -> None:
    """Verify Held-Out Verified pill, filter toggle, empty state, and expanded strip in EN and ZH."""
    driver = r"""
const fs = require("fs");
const vm = require("vm");

const commonSrc = fs.readFileSync(process.argv[1], "utf8");
const i18nSrc = fs.readFileSync(process.argv[2], "utf8");
const lbSrc = fs.readFileSync(process.argv[3], "utf8");
const rawData = JSON.parse(fs.readFileSync(process.argv[4], "utf8"));

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add(c) { set.add(c); },
    remove(c) { set.delete(c); },
    contains(c) { return set.has(c); },
    toggle(c, force) {
      if (force === undefined) {
        if (set.has(c)) { set.delete(c); return false; }
        set.add(c); return true;
      }
      if (force) set.add(c); else set.delete(c);
      return !!force;
    },
  };
}

function makeEl(id = "", initialClasses = []) {
  const listeners = {};
  const attrs = {};
  return {
    id,
    innerHTML: "",
    textContent: "",
    checked: false,
    dataset: {},
    style: {},
    classList: makeClassList(initialClasses),
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    dispatch(ev, evtObj = {}) { (listeners[ev] || []).forEach(fn => fn(evtObj)); },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return attrs[k] ?? null; },
    querySelectorAll() { return []; },
    querySelector() { return null; },
  };
}

const byId = {
  "lb-tbody": makeEl("lb-tbody"),
  "lb-thead": makeEl("lb-thead"),
  "lb-table": makeEl("lb-table"),
  "lb-ref-strip": makeEl("lb-ref-strip"),
  "pareto-chart-container": makeEl("pareto-chart-container"),
  "pareto-tooltip": makeEl("pareto-tooltip"),
  "pareto-legend-items": makeEl("pareto-legend-items"),
  "toggle-advanced": makeEl("toggle-advanced"),
  "filter-held-out": makeEl("filter-held-out"),
  "hero-kpi-top": makeEl("hero-kpi-top"),
  "hero-kpi-sel": makeEl("hero-kpi-sel"),
  "hero-kpi-d3": makeEl("hero-kpi-d3"),
};

let clearBtnHandler = null;
let rowClickHandlers = {};
byId["lb-tbody"].querySelectorAll = function(sel) {
  if (sel === "[data-clear-held-out]") {
    const btn = makeEl("clear-btn");
    const origAdd = btn.addEventListener.bind(btn);
    btn.addEventListener = function(ev, fn) {
      if (ev === "click") clearBtnHandler = fn;
      origAdd(ev, fn);
    };
    return [btn];
  }
  if (sel === "tr[data-model-row]") {
    rowClickHandlers = {};
    const rows = [];
    const re = /data-model-row="([^"]+)"/g;
    let m;
    while ((m = re.exec(byId["lb-tbody"].innerHTML)) !== null) {
      const key = m[1];
      const tr = makeEl(`row-${key}`);
      tr.getAttribute = (attr) => (attr === "data-model-row" ? key : null);
      const origAdd = tr.addEventListener.bind(tr);
      tr.addEventListener = function(ev, fn) {
        if (ev === "click") rowClickHandlers[key] = fn;
        origAdd(ev, fn);
      };
      rows.push(tr);
    }
    return rows;
  }
  return [];
};

const docListeners = {};
const winListeners = {};
const doc = {
  documentElement: { lang: "en" },
  body: makeEl("body"),
  title: "",
  addEventListener(ev, fn) { (docListeners[ev] = docListeners[ev] || []).push(fn); },
  getElementById(id) { return byId[id] || null; },
  querySelectorAll() { return []; },
  querySelector() { return null; },
};

// Clone data and mark the first model as Held-Out Verified in memory (test-only)
const dataWithOneVerified = JSON.parse(JSON.stringify(rawData));
dataWithOneVerified.v07_models[0].held_out_verified = true;
dataWithOneVerified.v07_models[0].held_out_split_version = "Private Split v0.7";
dataWithOneVerified.v07_models[0].held_out_verified_date = "2026-12-10";
dataWithOneVerified.v07_models[0].held_out_delta_v = 512.4;

const ctx = {
  console, Math, Number, Array, Object, String, Boolean, Set, URLSearchParams,
  setTimeout, clearTimeout,
  fetch: async () => ({ ok: true, status: 200, json: async () => dataWithOneVerified }),
  localStorage: { getItem() { return null; }, setItem() {} },
  location: { search: "" },
  document: doc,
  window: {
    location: { search: "" },
    localStorage: { getItem() { return null; }, setItem() {} },
    addEventListener(ev, fn) { (winListeners[ev] = winListeners[ev] || []).push(fn); },
    dispatchEvent(ev) {
      const name = typeof ev === "string" ? ev : ev.type;
      (winListeners[name] || []).forEach(fn => fn(ev));
    },
  },
  CustomEvent: function(type, init) { return { type, detail: init && init.detail }; },
};
ctx.window.document = doc;
vm.createContext(ctx);
vm.runInContext(commonSrc, ctx);
vm.runInContext(i18nSrc, ctx);
vm.runInContext(lbSrc, ctx);

(async () => {
  (docListeners["DOMContentLoaded"] || []).forEach(fn => fn());
  await new Promise(r => setTimeout(r, 30));

  const enAllHtml = byId["lb-tbody"].innerHTML;
  const enBadgeCount = (enAllHtml.match(/class="verified-pill"/g) || []).length;
  const enHasBadgeText = enAllHtml.includes("Held-Out Verified");
  const enRowCountAll = (enAllHtml.match(/data-model-row="/g) || []).length;

  // Click the verified model row to expand it and inspect the held-out-strip
  const verifiedKey = dataWithOneVerified.v07_models[0].key;
  if (rowClickHandlers[verifiedKey]) {
    rowClickHandlers[verifiedKey]({ target: { closest: () => null } });
  }
  const enExpandedHtml = byId["lb-tbody"].innerHTML;
  const enHasStrip = enExpandedHtml.includes("held-out-strip");
  const enHasSplitVersion = enExpandedHtml.includes("Private Split v0.7");
  const enHasDate = enExpandedHtml.includes("2026-12-10");

  // Toggle Held-Out Verified only ON
  byId["filter-held-out"].checked = true;
  byId["filter-held-out"].dispatch("change");
  const enFilteredHtml = byId["lb-tbody"].innerHTML;
  const enFilteredRows = (enFilteredHtml.match(/data-model-row="/g) || []).length;

  // Switch to ZH
  ctx.window.SPOF_I18N.setLang("zh");
  const zhFilteredHtml = byId["lb-tbody"].innerHTML;
  const zhHasBadgeText = zhFilteredHtml.includes("保留集已验证");

  // Verify 0-match empty state when no model is verified
  ctx.window.SPOF_I18N.setLang("en");
  dataWithOneVerified.v07_models[0].held_out_verified = false;
  byId["filter-held-out"].checked = true;
  byId["filter-held-out"].dispatch("change");
  const emptyTableHtml = byId["lb-tbody"].innerHTML;
  const emptySvgHtml = byId["pareto-chart-container"].innerHTML;

  // Click clear button to reset filter
  if (clearBtnHandler) clearBtnHandler();
  const afterClearChecked = byId["filter-held-out"].checked;
  const afterClearRows = (byId["lb-tbody"].innerHTML.match(/data-model-row="/g) || []).length;

  console.log(JSON.stringify({
    enBadgeCount,
    enHasBadgeText,
    enHasStrip,
    enHasSplitVersion,
    enHasDate,
    enRowCountAll,
    enFilteredRows,
    zhHasBadgeText,
    emptyHasTitle: emptyTableHtml.includes("No entries currently have maintainer-hosted held-out verification"),
    emptySvgHasTitle: emptySvgHtml.includes("No Held-Out Verified models match this filter"),
    afterClearChecked,
    afterClearRows,
  }));
})();
"""
    proc = subprocess.run(
        ["node", "-e", driver, str(COMMON_JS), str(I18N_JS), str(LEADERBOARD_JS), str(BENCHMARK_DATA_JSON)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Node test failed:\n{proc.stderr}\n{proc.stdout}"
    res = json.loads(proc.stdout)
    assert res["enBadgeCount"] == 1
    assert res["enHasBadgeText"] is True
    assert res["enHasStrip"] is True
    assert res["enHasSplitVersion"] is True
    assert res["enHasDate"] is True
    assert res["enRowCountAll"] > 1
    assert res["enFilteredRows"] == 1
    assert res["zhHasBadgeText"] is True
    assert res["emptyHasTitle"] is True
    assert res["emptySvgHasTitle"] is True
    assert res["afterClearChecked"] is False
    assert res["afterClearRows"] == res["enRowCountAll"]


def test_held_out_docs_and_intake_surfaces_consistent() -> None:
    issue_tpl = (REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "held_out_eval_request.md").read_text(encoding="utf-8")
    guide = (REPO_ROOT / "docs" / "submission_guide.md").read_text(encoding="utf-8")
    submit_html = (REPO_ROOT / "site" / "submit.html").read_text(encoding="utf-8")

    for name, text in [
        ("held_out_eval_request.md", issue_tpl),
        ("submission_guide.md", guide),
        ("submit.html", submit_html),
    ]:
        assert "2 business days" in text, f"{name} missing triage SLA"
        assert "5–10 business days" in text, f"{name} missing completion SLA"
        assert "contact@uairi.org" in text, f"{name} missing maintainer contact channel"
        assert "API" in text and ("cost" in text.lower() or "costs" in text.lower()), f"{name} missing API cost terms"
        assert "never" in text.lower() and "api key" in text.lower(), f"{name} missing API key security warning"
