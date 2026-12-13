#!/usr/bin/env python3
"""Deterministic offline replay verifier for SPOF-Bench v0.7.0 submissions.

Replays every saved action bundle in an evaluation JSON against the frozen
benchmark pack and confirms exact risk-adjusted valuation parity.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from forkbench.benchmark_pack import BenchmarkPack
from forkbench.harness import AgentHarness
from forkbench.renderer import ProseStyle, Skin
from forkbench.runner import BenchmarkRunner
from forkbench.types import ActionBundle, DifficultyTier, PerturbationType, Posture, WorldConfig


def extract_actions(rec: dict[str, Any]) -> list[ActionBundle]:
    acts: list[ActionBundle] = []
    for tr in rec.get("transcripts", []):
        msgs = tr.get("messages", [])
        tool_resp_by_id: dict[str, dict[str, Any]] = {}
        for m in msgs:
            if m.get("role") == "tool" and m.get("tool_call_id"):
                try:
                    parsed = json.loads(m.get("content") or "{}")
                    tool_resp_by_id[m["tool_call_id"]] = parsed if isinstance(parsed, dict) else {}
                except Exception:
                    tool_resp_by_id[m["tool_call_id"]] = {}

        accepted_args: dict[str, Any] | None = None
        for m in msgs:
            if m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") != "submit_actions":
                    continue
                resp = tool_resp_by_id.get(tc.get("id", ""), {})
                rstatus = str(resp.get("status", ""))
                if rstatus == "error_invalid_schema":
                    continue
                if rstatus == "accepted" or (rstatus == "" and accepted_args is None):
                    try:
                        parsed_args = json.loads(fn.get("arguments", "{}"))
                        if isinstance(parsed_args, dict):
                            accepted_args = parsed_args
                    except Exception:
                        pass

        if accepted_args is None:
            acts.append(ActionBundle(next_posture=Posture.BALANCED))
        else:
            acts.append(BenchmarkRunner._parse_action_bundle(None, accepted_args))
    return acts


def verify_eval(pack_path: Path, eval_path: Path, tol: float = 1e-4) -> int:
    pack = BenchmarkPack.load(pack_path, verify=True)
    items_by_id = {it.item_id: it for it in pack.items}
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    recs = eval_data.get("items", [])
    runoff_n = int(eval_data.get("run_metadata", {}).get("runoff_samples", 1500))

    if not recs:
        print(f"ERROR: no items found in {eval_path}", file=sys.stderr)
        return 1

    max_diff = 0.0
    mismatches = 0
    for rec in recs:
        iid = rec["item_id"]
        if iid not in items_by_id:
            print(f"ERROR: unknown item_id {iid}", file=sys.stderr)
            return 1
        it = items_by_id[iid]
        acts = extract_actions(rec)
        cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
        h, _ = AgentHarness.from_snapshot(
            it.snapshot,
            config=cfg,
            skin=Skin(it.skin),
            perturbation=PerturbationType(it.perturbation),
            perturbation_target=it.perturbation_target,
            window_horizon_k=it.horizon_k,
            prose_style=ProseStyle(getattr(it, "prose_style", "canonical")),
        )
        v0 = h.env.evaluate_current_runoff(n_samples=runoff_n, eval_seed=it.eval_seed).risk_adjusted_value
        for s_idx in range(it.horizon_k):
            if h.env.state.ruined:
                break
            h.get_period_overview(agent_memo=it.snapshot.agent_memo if s_idx == 0 else None)
            act = acts[s_idx] if s_idx < len(acts) else ActionBundle(next_posture=Posture.BALANCED)
            h.submit_actions(act)
        v1 = h.env.evaluate_current_runoff(n_samples=runoff_n, eval_seed=it.eval_seed).risk_adjusted_value
        replayed = round(v1 - v0, 2)
        reported = float(rec["delta_v"])
        diff = abs(replayed - reported)
        max_diff = max(max_diff, diff)
        if diff > tol:
            mismatches += 1
            print(f"MISMATCH {iid}: reported={reported:.2f} replayed={replayed:.2f} diff={diff:.4f}")

    status = "PASS" if mismatches == 0 else "FAIL"
    print(f"[{status}] verified {len(recs)} items against {pack_path.name}: max |ΔV_live - ΔV_replay| = {max_diff:.4f}")
    return 0 if mismatches == 0 else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify deterministic offline replay for a SPOF-Bench evaluation JSON.")
    ap.add_argument("--pack", default="artifacts/forkbench_core_v0.7.json", help="Frozen benchmark pack path.")
    ap.add_argument("--eval", required=True, help="Evaluation JSON output containing saved transcripts.")
    ap.add_argument("--tol", type=float, default=1e-4, help="Maximum allowed valuation difference.")
    args = ap.parse_args()
    raise SystemExit(verify_eval(Path(args.pack), Path(args.eval), tol=args.tol))


if __name__ == "__main__":
    main()
