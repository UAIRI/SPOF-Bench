#!/usr/bin/env python3
"""Automated headless Chromium verification for Three.js loop gating and label compositing.

Usage:
  python3 scripts/verify_three_perf.py --mode baseline --out /tmp/three_baseline.json --screenshots-dir /tmp/baseline_shots
  python3 scripts/verify_three_perf.py --mode verify --baseline /tmp/three_baseline.json --out /tmp/three_after.json --screenshots-dir /tmp/after_shots
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import socketserver
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = REPO_ROOT / "site"

INIT_INSTRUMENTATION_JS = """
(() => {
  const stats = {
    rafCallbacks: 0,
    rafScheduled: 0,
    rafCancelled: 0,
    matchMediaCalls: 0,
    styleMutations: 0,
    leftTopWrites: 0,
    transformWrites: 0,
  };
  window.__PERF_STATS__ = stats;

  const origRAF = window.requestAnimationFrame.bind(window);
  const origCAF = window.cancelAnimationFrame.bind(window);
  window.requestAnimationFrame = function(cb) {
    stats.rafScheduled += 1;
    return origRAF((ts) => {
      stats.rafCallbacks += 1;
      return cb(ts);
    });
  };
  window.cancelAnimationFrame = function(id) {
    stats.rafCancelled += 1;
    return origCAF(id);
  };

  if (window.matchMedia) {
    const origMM = window.matchMedia.bind(window);
    window.matchMedia = function(q) {
      stats.matchMediaCalls += 1;
      return origMM(q);
    };
  }

  let simulatedHidden = null;
  const origHiddenDesc = Object.getOwnPropertyDescriptor(Document.prototype, "hidden");
  Object.defineProperty(document, "hidden", {
    configurable: true,
    get() {
      if (simulatedHidden !== null) return simulatedHidden;
      return origHiddenDesc ? origHiddenDesc.get.call(document) : false;
    },
  });
  window.__SET_TAB_HIDDEN__ = (hidden) => {
    simulatedHidden = Boolean(hidden);
    document.dispatchEvent(new Event("visibilitychange"));
  };

  let styleObserver = null;
  window.__START_LABEL_OBSERVER__ = (stageSelector) => {
    if (styleObserver) styleObserver.disconnect();
    const stage = document.querySelector(stageSelector);
    if (!stage) return;
    const prevStyles = new WeakMap();
    stage.querySelectorAll(".three-node-tag").forEach((el) => {
      prevStyles.set(el, {
        left: el.style.left,
        top: el.style.top,
        transform: el.style.transform,
      });
    });
    styleObserver = new MutationObserver((mutations) => {
      for (const m of mutations) {
        if (m.type === "attributes" && m.attributeName === "style") {
          const el = m.target;
          if (!el.classList || !el.classList.contains("three-node-tag")) continue;
          stats.styleMutations += 1;
          const prev = prevStyles.get(el) || { left: "", top: "", transform: "" };
          if (el.style.left !== prev.left || el.style.top !== prev.top) {
            stats.leftTopWrites += 1;
          }
          if (el.style.transform !== prev.transform) {
            stats.transformWrites += 1;
          }
          prevStyles.set(el, {
            left: el.style.left,
            top: el.style.top,
            transform: el.style.transform,
          });
        }
      }
    });
    styleObserver.observe(stage, {
      subtree: true,
      attributes: true,
      attributeFilter: ["style"],
    });
  };
  window.__STOP_LABEL_OBSERVER__ = () => {
    if (styleObserver) {
      styleObserver.disconnect();
      styleObserver = null;
    }
  };
  window.__RESET_PERF_STATS__ = () => {
    stats.rafCallbacks = 0;
    stats.rafScheduled = 0;
    stats.rafCancelled = 0;
    stats.matchMediaCalls = 0;
    stats.styleMutations = 0;
    stats.leftTopWrites = 0;
    stats.transformWrites = 0;
  };
})();
"""


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        pass


def start_server(directory: Path):
    handler = functools.partial(QuietHandler, directory=str(directory))
    server = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def get_cdp_layout_count(cdp) -> int:
    metrics = cdp.send("Performance.getMetrics")["metrics"]
    for item in metrics:
        if item["name"] == "LayoutCount":
            return int(item["value"])
    return 0


def measure_window(page, cdp, duration_ms: int = 1000, stage_selector: str | None = None) -> dict:
    if stage_selector:
        page.evaluate("(sel) => window.__START_LABEL_OBSERVER__(sel)", stage_selector)
    page.evaluate("() => window.__RESET_PERF_STATS__()")
    layout_before = get_cdp_layout_count(cdp)
    page.wait_for_timeout(duration_ms)
    layout_after = get_cdp_layout_count(cdp)
    stats = page.evaluate("() => ({ ...window.__PERF_STATS__ })")
    if stage_selector:
        page.evaluate("() => window.__STOP_LABEL_OBSERVER__()")
    scale = 1000.0 / duration_ms
    return {
        "raf_callbacks": stats["rafCallbacks"],
        "raf_per_sec": round(stats["rafCallbacks"] * scale, 2),
        "match_media_calls": stats["matchMediaCalls"],
        "style_mutations": stats["styleMutations"],
        "left_top_writes": stats["leftTopWrites"],
        "transform_writes": stats["transformWrites"],
        "layout_count": layout_after - layout_before,
    }


def collect_label_rects(page, stage_selector: str) -> list[dict]:
    return page.evaluate(
        """(sel) => {
          const stage = document.querySelector(sel);
          if (!stage) return [];
          const sr = stage.getBoundingClientRect();
          return Array.from(stage.querySelectorAll('.three-node-tag')).map((el) => {
            const r = el.getBoundingClientRect();
            const cs = getComputedStyle(el);
            return {
              text: el.textContent.trim(),
              x: Math.round(r.left - sr.left + r.width / 2),
              y: Math.round(r.top - sr.top + r.height / 2),
              width: Math.round(r.width),
              height: Math.round(r.height),
              opacity: cs.opacity,
              display: cs.display,
              hasLeftStyle: Boolean(el.style.left),
              hasTopStyle: Boolean(el.style.top),
              transformStyle: el.style.transform || '',
            };
          });
        }""",
        stage_selector,
    )


def run_suite(base_url: str, screenshots_dir: Path | None) -> dict:
    results: dict = {}

    if screenshots_dir:
        screenshots_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--no-sandbox",
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
            ],
        )

        # ---- 1. index.html (normal motion) ----
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        page = ctx.new_page()
        page.add_init_script(INIT_INSTRUMENTATION_JS)
        cdp = ctx.new_cdp_session(page)
        cdp.send("Performance.enable")

        page.goto(f"{base_url}/index.html", wait_until="networkidle")
        page.wait_for_timeout(500)

        if screenshots_dir:
            page.screenshot(path=str(screenshots_dir / "index_hero.png"))

        # Scroll past hero while #cap-view-3d is still hidden (2D tab active)
        page.evaluate("() => window.scrollTo(0, 1200)")
        page.wait_for_timeout(350)
        results["index_offscreen_2d"] = measure_window(page, cdp, 1000)

        # Scroll back to top (hero visible), then hide tab
        page.evaluate("() => window.scrollTo(0, 0)")
        page.wait_for_timeout(250)
        page.evaluate("() => window.__SET_TAB_HIDDEN__(true)")
        page.wait_for_timeout(250)
        results["index_tab_hidden"] = measure_window(page, cdp, 1000)
        page.evaluate("() => window.__SET_TAB_HIDDEN__(false)")
        page.wait_for_timeout(250)

        # Switch to 3D Capability Space
        btn_3d = page.locator('[data-cap-view="3d"]')
        btn_3d.scroll_into_view_if_needed()
        btn_3d.click()
        page.wait_for_timeout(500)
        page.locator("#pareto-3d-stage").scroll_into_view_if_needed()
        page.wait_for_timeout(300)

        results["index_cap3d_active"] = measure_window(page, cdp, 1000, "#pareto-3d-stage")
        results["index_cap3d_labels"] = collect_label_rects(page, "#pareto-3d-stage")

        if screenshots_dir:
            page.locator("#pareto-3d-stage").screenshot(path=str(screenshots_dir / "index_cap3d.png"))

        # Switch back to 2D tab and confirm loop stops
        page.locator('[data-cap-view="2d"]').click()
        page.wait_for_timeout(350)
        results["index_back_to_2d"] = measure_window(page, cdp, 1000)

        ctx.close()

        # ---- 2. index.html (reduced motion) ----
        ctx_rm = browser.new_context(
            viewport={"width": 1440, "height": 900},
            reduced_motion="reduce",
        )
        page_rm = ctx_rm.new_page()
        page_rm.add_init_script(INIT_INSTRUMENTATION_JS)
        cdp_rm = ctx_rm.new_cdp_session(page_rm)
        cdp_rm.send("Performance.enable")

        page_rm.goto(f"{base_url}/index.html", wait_until="networkidle")
        page_rm.wait_for_timeout(500)
        results["index_rm_hero_idle"] = measure_window(page_rm, cdp_rm, 1000)

        # Switch to 3D capability space under reduced motion
        btn_3d_rm = page_rm.locator('[data-cap-view="3d"]')
        btn_3d_rm.scroll_into_view_if_needed()
        btn_3d_rm.click()
        page_rm.wait_for_timeout(500)
        page_rm.locator("#pareto-3d-stage").scroll_into_view_if_needed()
        page_rm.wait_for_timeout(300)
        results["index_rm_cap3d_idle"] = measure_window(page_rm, cdp_rm, 1000, "#pareto-3d-stage")
        results["index_rm_cap3d_labels"] = collect_label_rects(page_rm, "#pareto-3d-stage")

        # Demand render on reset + drag
        page_rm.evaluate("() => window.__RESET_PERF_STATS__()")
        page_rm.locator("#btn-cap3d-reset").click()
        page_rm.wait_for_timeout(200)
        reset_rafs = page_rm.evaluate("() => window.__PERF_STATS__.rafCallbacks")
        results["index_rm_cap3d_reset_rafs"] = reset_rafs

        ctx_rm.close()

        # ---- 3. methodology.html (normal motion) ----
        ctx_m = browser.new_context(viewport={"width": 1440, "height": 900})
        page_m = ctx_m.new_page()
        page_m.add_init_script(INIT_INSTRUMENTATION_JS)
        cdp_m = ctx_m.new_cdp_session(page_m)
        cdp_m.send("Performance.enable")

        page_m.goto(f"{base_url}/methodology.html", wait_until="networkidle")
        page_m.locator("#meth-3d-stage").scroll_into_view_if_needed()
        page_m.wait_for_timeout(500)

        results["meth_active"] = measure_window(page_m, cdp_m, 1000, "#meth-3d-stage")
        results["meth_labels"] = collect_label_rects(page_m, "#meth-3d-stage")

        if screenshots_dir:
            page_m.locator("#meth-3d-stage").screenshot(path=str(screenshots_dir / "meth_3d.png"))

        # Scroll offscreen
        page_m.evaluate("() => window.scrollTo(0, document.body.scrollHeight)")
        page_m.wait_for_timeout(350)
        results["meth_offscreen"] = measure_window(page_m, cdp_m, 1000)

        # Scroll back into view and hide tab
        page_m.locator("#meth-3d-stage").scroll_into_view_if_needed()
        page_m.wait_for_timeout(300)
        page_m.evaluate("() => window.__SET_TAB_HIDDEN__(true)")
        page_m.wait_for_timeout(250)
        results["meth_tab_hidden"] = measure_window(page_m, cdp_m, 1000)
        page_m.evaluate("() => window.__SET_TAB_HIDDEN__(false)")

        ctx_m.close()

        # ---- 4. methodology.html (reduced motion) ----
        ctx_mrm = browser.new_context(
            viewport={"width": 1440, "height": 900},
            reduced_motion="reduce",
        )
        page_mrm = ctx_mrm.new_page()
        page_mrm.add_init_script(INIT_INSTRUMENTATION_JS)
        cdp_mrm = ctx_mrm.new_cdp_session(page_mrm)
        cdp_mrm.send("Performance.enable")

        page_mrm.goto(f"{base_url}/methodology.html", wait_until="networkidle")
        page_mrm.locator("#meth-3d-stage").scroll_into_view_if_needed()
        page_mrm.wait_for_timeout(500)

        results["meth_rm_idle"] = measure_window(page_mrm, cdp_mrm, 1000, "#meth-3d-stage")
        results["meth_rm_labels_before_drag"] = collect_label_rects(page_mrm, "#meth-3d-stage")

        # Test setMode("paper") demand frame under reduced motion
        page_mrm.evaluate("() => window.__RESET_PERF_STATS__()")
        page_mrm.locator('[data-3d-mode="paper"]').click()
        page_mrm.wait_for_timeout(250)
        paper_rafs = page_mrm.evaluate("() => window.__PERF_STATS__.rafCallbacks")
        paper_hidden_count = page_mrm.evaluate(
            """() => Array.from(document.querySelectorAll('#meth-3d-stage .three-node-tag'))
                .filter((el) => el.style.opacity === '0' || el.style.display === 'none').length"""
        )
        results["meth_rm_paper_mode"] = {
            "rafs": paper_rafs,
            "hidden_tags": paper_hidden_count,
        }

        # Switch back to d3, test triggerOutage, drag, resetCamera, langchange
        page_mrm.locator('[data-3d-mode="d3"]').click()
        page_mrm.wait_for_timeout(200)
        page_mrm.evaluate("() => window.__RESET_PERF_STATS__()")
        page_mrm.locator("[data-3d-outage]").click()
        page_mrm.wait_for_timeout(200)
        outage_rafs = page_mrm.evaluate("() => window.__PERF_STATS__.rafCallbacks")

        # Drag stage to rotate camera
        box = page_mrm.locator("#meth-3d-stage").bounding_box()
        page_mrm.evaluate("() => window.__RESET_PERF_STATS__()")
        page_mrm.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page_mrm.mouse.down()
        page_mrm.mouse.move(box["x"] + box["width"] / 2 + 120, box["y"] + box["height"] / 2 - 40, steps=4)
        page_mrm.mouse.up()
        page_mrm.wait_for_timeout(200)
        drag_rafs = page_mrm.evaluate("() => window.__PERF_STATS__.rafCallbacks")
        labels_after_drag = collect_label_rects(page_mrm, "#meth-3d-stage")

        # Reset camera
        page_mrm.evaluate("() => window.__RESET_PERF_STATS__()")
        page_mrm.locator("[data-3d-reset]").click()
        page_mrm.wait_for_timeout(200)
        reset_cam_rafs = page_mrm.evaluate("() => window.__PERF_STATS__.rafCallbacks")

        # Language change event
        page_mrm.evaluate("() => window.__RESET_PERF_STATS__()")
        page_mrm.evaluate('() => window.dispatchEvent(new Event("spof:langchange"))')
        page_mrm.wait_for_timeout(200)
        lang_rafs = page_mrm.evaluate("() => window.__PERF_STATS__.rafCallbacks")

        # Confirm returns to 0 idle rAFs after interactions
        after_interactions_idle = measure_window(page_mrm, cdp_mrm, 600, "#meth-3d-stage")

        results["meth_rm_interactions"] = {
            "outage_rafs": outage_rafs,
            "drag_rafs": drag_rafs,
            "reset_cam_rafs": reset_cam_rafs,
            "lang_rafs": lang_rafs,
            "post_interaction_idle_rafs": after_interactions_idle["raf_callbacks"],
            "labels_moved_on_drag": any(
                abs(a["x"] - b["x"]) > 5 or abs(a["y"] - b["y"]) > 5
                for a, b in zip(results["meth_rm_labels_before_drag"], labels_after_drag)
            ),
        }

        ctx_mrm.close()
        browser.close()

    return results


def assert_verify(results: dict, baseline: dict | None) -> list[str]:
    failures: list[str] = []

    def check(cond: bool, msg: str):
        if not cond:
            failures.append(msg)

    # 1. Idle / hidden / offscreen / reduced-motion rAF loops must be 0
    check(results["index_offscreen_2d"]["raf_callbacks"] == 0,
          f"Expected 0 rAFs when index hero offscreen & 2D active, got {results['index_offscreen_2d']['raf_callbacks']}")
    check(results["index_tab_hidden"]["raf_callbacks"] == 0,
          f"Expected 0 rAFs when index tab hidden, got {results['index_tab_hidden']['raf_callbacks']}")
    check(results["index_back_to_2d"]["raf_callbacks"] == 0,
          f"Expected 0 rAFs after switching back to 2D tab, got {results['index_back_to_2d']['raf_callbacks']}")
    check(results["index_rm_hero_idle"]["raf_callbacks"] == 0,
          f"Expected 0 idle rAFs on index hero in reduced motion, got {results['index_rm_hero_idle']['raf_callbacks']}")
    check(results["index_rm_cap3d_idle"]["raf_callbacks"] == 0,
          f"Expected 0 idle rAFs on cap3d in reduced motion, got {results['index_rm_cap3d_idle']['raf_callbacks']}")
    check(results["index_rm_cap3d_idle"]["style_mutations"] == 0,
          f"Expected 0 idle style mutations on cap3d in reduced motion, got {results['index_rm_cap3d_idle']['style_mutations']}")
    check(results["meth_offscreen"]["raf_callbacks"] == 0,
          f"Expected 0 rAFs when meth-3d-stage offscreen, got {results['meth_offscreen']['raf_callbacks']}")
    check(results["meth_tab_hidden"]["raf_callbacks"] == 0,
          f"Expected 0 rAFs when methodology tab hidden, got {results['meth_tab_hidden']['raf_callbacks']}")
    check(results["meth_rm_idle"]["raf_callbacks"] == 0,
          f"Expected 0 idle rAFs on meth-3d-stage in reduced motion, got {results['meth_rm_idle']['raf_callbacks']}")
    check(results["meth_rm_idle"]["style_mutations"] == 0,
          f"Expected 0 idle style mutations on meth-3d-stage in reduced motion, got {results['meth_rm_idle']['style_mutations']}")

    # 2. Zero per-frame matchMedia polling
    check(results["index_cap3d_active"]["match_media_calls"] == 0,
          f"Expected 0 matchMedia calls per frame in cap3d, got {results['index_cap3d_active']['match_media_calls']}")
    check(results["meth_active"]["match_media_calls"] == 0,
          f"Expected 0 matchMedia calls per frame in supply chain 3d, got {results['meth_active']['match_media_calls']}")

    # 3. Zero style.left / style.top writes on labels (must use translate3d)
    check(results["index_cap3d_active"]["left_top_writes"] == 0,
          f"Expected 0 left/top writes in cap3d, got {results['index_cap3d_active']['left_top_writes']}")
    check(results["meth_active"]["left_top_writes"] == 0,
          f"Expected 0 left/top writes in supply chain 3d, got {results['meth_active']['left_top_writes']}")
    check(all(not r["hasLeftStyle"] and not r["hasTopStyle"] for r in results["index_cap3d_labels"]),
          "cap3d labels must not have inline left/top styles")
    check(all(not r["hasLeftStyle"] and not r["hasTopStyle"] for r in results["meth_labels"]),
          "methodology labels must not have inline left/top styles")
    check(any("translate3d" in r["transformStyle"] for r in results["index_cap3d_labels"]),
          "cap3d labels must use translate3d transform")
    check(any("translate3d" in r["transformStyle"] for r in results["meth_labels"]),
          "methodology labels must use translate3d transform")

    # 4. Demand-driven rendering under reduced motion works on interactions
    check(results["index_rm_cap3d_reset_rafs"] >= 1,
          f"Expected >=1 demand rAF on cap3d reset, got {results['index_rm_cap3d_reset_rafs']}")
    check(results["meth_rm_paper_mode"]["rafs"] >= 1 and results["meth_rm_paper_mode"]["hidden_tags"] >= 7,
          f"Expected demand rAF and hidden lower-layer tags in paper mode, got {results['meth_rm_paper_mode']}")
    inter = results["meth_rm_interactions"]
    check(inter["outage_rafs"] >= 1, f"Expected >=1 demand rAF on triggerOutage, got {inter['outage_rafs']}")
    check(inter["drag_rafs"] >= 1 and inter["labels_moved_on_drag"],
          f"Expected demand rAFs and label movement on drag, got {inter}")
    check(inter["reset_cam_rafs"] >= 1, f"Expected >=1 demand rAF on resetCamera, got {inter['reset_cam_rafs']}")
    check(inter["lang_rafs"] >= 1, f"Expected >=1 demand rAF on spof:langchange, got {inter['lang_rafs']}")
    check(inter["post_interaction_idle_rafs"] == 0,
          f"Expected 0 idle rAFs after reduced-motion interactions, got {inter['post_interaction_idle_rafs']}")

    # 5. Compare label positions against baseline (if provided)
    if baseline:
        for key in ("index_cap3d_labels", "meth_labels"):
            b_map = {item["text"]: item for item in baseline.get(key, []) if item["opacity"] == "1" and item["display"] != "none"}
            a_map = {item["text"]: item for item in results.get(key, []) if item["opacity"] == "1" and item["display"] != "none"}
            check(len(a_map) == len(b_map) and len(a_map) > 0,
                  f"{key}: visible label count mismatch (after={len(a_map)}, baseline={len(b_map)})")
            for text, b_item in b_map.items():
                a_item = a_map.get(text)
                if not a_item:
                    failures.append(f"{key}: missing label '{text}'")
                    continue
                dx = abs(a_item["x"] - b_item["x"])
                dy = abs(a_item["y"] - b_item["y"])
                # Allow small tolerance for subtle idle sway phase difference
                if dx > 25 or dy > 15:
                    failures.append(f"{key}: label '{text}' shifted too far (dx={dx}, dy={dy})")

    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "verify"], default="verify")
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--screenshots-dir", type=Path, default=None)
    args = parser.parse_args()

    server, base_url = start_server(SITE_DIR)
    try:
        results = run_suite(base_url, args.screenshots_dir)
    finally:
        server.shutdown()

    if args.out:
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    summary_keys = [
        "index_offscreen_2d",
        "index_tab_hidden",
        "index_cap3d_active",
        "index_back_to_2d",
        "index_rm_hero_idle",
        "index_rm_cap3d_idle",
        "meth_active",
        "meth_offscreen",
        "meth_tab_hidden",
        "meth_rm_idle",
        "meth_rm_paper_mode",
        "meth_rm_interactions",
    ]
    print(f"=== Three.js Performance Report ({args.mode}) ===")
    for k in summary_keys:
        print(f"  {k}: {json.dumps(results.get(k))}")

    if args.mode == "verify":
        baseline_data = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline and args.baseline.exists() else None
        failures = assert_verify(results, baseline_data)
        if failures:
            print("\nFAILURES:", file=sys.stderr)
            for f in failures:
                print(f"  - {f}", file=sys.stderr)
            return 1
        print("\nALL CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
