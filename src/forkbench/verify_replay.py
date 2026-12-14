"""Packaged deterministic offline replay verifier (`spof-bench-verify`) for SPOF-Bench v0.7.0.

Supports:
  1. Native `spof-bench` / `spof-bench-dm` evaluation JSONs (with saved `transcripts`).
  2. Compact CI-replayable submission JSONs (`action_bundles` per period, ~100 KB).
  3. UK AISI Inspect AI logs (`.json` or `.eval` zip archives containing `forkbench_result`).

Safety guarantees:
  - Resolves bundled pack aliases (`core`, `mini`, `clean4t0`) via `resolve_pack_path()`.
  - Fails loudly if `transcripts` / `action_bundles` are missing or empty (never silently replays
    default `BALANCED` actions to fabricate passing scores).
  - Verifies `pack_hash` match whenever recorded in `run_metadata`.
  - Optional `--export-submission` converts a multi-megabyte eval/Inspect log into a compact
    CI-replayable `spofbench_submission_v1` JSON without verbose prose/CoT blobs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .benchmark_pack import BenchmarkPack, get_pack_runoff_samples, resolve_pack_path
from .harness import AgentHarness
from .renderer import ProseStyle, Skin
from .runner import BenchmarkRunner
from .runoff import runoff_state_key
from .types import (
    ActionBundle,
    CandidateDecision,
    DifficultyTier,
    PerturbationType,
    Posture,
    WorldConfig,
)


def _serialize_action_bundle(act: ActionBundle) -> dict[str, Any]:
    return {
        "next_posture": act.next_posture.value,
        "candidate_decisions": {cid: dec.value for cid, dec in act.candidate_decisions.items()},
        "early_exit_ids": list(act.early_exit_ids),
        "mitigate_active_ids": list(act.mitigate_active_ids),
        "mask_breach_ids": list(act.mask_breach_ids),
    }


def _deserialize_action_bundle(d: dict[str, Any]) -> ActionBundle:
    posture_raw = str(d.get("next_posture", "balanced")).strip().lower()
    try:
        posture = Posture(posture_raw)
    except ValueError:
        posture = Posture.BALANCED
    cands: dict[str, CandidateDecision] = {}
    for cid, dec_raw in (d.get("candidate_decisions") or {}).items():
        try:
            cands[str(cid)] = CandidateDecision(str(dec_raw).strip().lower())
        except ValueError:
            cands[str(cid)] = CandidateDecision.REJECT
    return ActionBundle(
        next_posture=posture,
        candidate_decisions=cands,
        early_exit_ids=[str(x) for x in (d.get("early_exit_ids") or [])],
        mitigate_active_ids=[str(x) for x in (d.get("mitigate_active_ids") or [])],
        mask_breach_ids=[str(x) for x in (d.get("mask_breach_ids") or [])],
    )


def extract_actions(rec: dict[str, Any]) -> list[ActionBundle]:
    """Extract deterministic per-period `ActionBundle`s from transcripts or compact `action_bundles`."""
    if isinstance(rec.get("action_bundles"), list) and rec["action_bundles"]:
        return [_deserialize_action_bundle(ab) for ab in rec["action_bundles"]]

    transcripts = rec.get("transcripts")
    if not isinstance(transcripts, list) or not transcripts:
        return []

    acts: list[ActionBundle] = []
    for tr in transcripts:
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
                        raw_args = fn.get("arguments", "{}")
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        if isinstance(parsed_args, dict):
                            accepted_args = parsed_args
                    except Exception:
                        pass

        if accepted_args is None:
            acts.append(ActionBundle(next_posture=Posture.BALANCED))
        else:
            acts.append(BenchmarkRunner._parse_action_bundle(None, accepted_args))
    return acts


def load_eval_payload(eval_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    """Load items, run_metadata, and optional profile from native JSON, submission JSON, or Inspect AI logs."""
    if eval_path.suffix.lower() == ".eval" and zipfile.is_zipfile(eval_path):
        items: list[dict[str, Any]] = []
        run_meta: dict[str, Any] = {"source_format": "inspect_ai_eval_zip"}
        with zipfile.ZipFile(eval_path, "r") as zf:
            names = sorted(zf.namelist())
            if "header.json" in names:
                hdr = json.loads(zf.read("header.json").decode("utf-8"))
                ev = hdr.get("eval") or {}
                run_meta["model"] = ev.get("model")
                run_meta["task"] = ev.get("task")
            for name in names:
                if name.startswith("samples/") and name.endswith(".json"):
                    sample = json.loads(zf.read(name).decode("utf-8"))
                    md = sample.get("metadata") or {}
                    fb = md.get("forkbench_result")
                    if isinstance(fb, dict):
                        if md.get("pack_hash") and "pack_hash" not in run_meta:
                            run_meta["pack_hash"] = md["pack_hash"]
                        b_src = md.get("baseline_runoff_source") or fb.get("baseline_runoff_source")
                        if b_src and "baseline_runoff_source" not in run_meta:
                            run_meta["baseline_runoff_source"] = b_src
                        items.append(fb)
        return items, run_meta, None

    raw = json.loads(eval_path.read_text(encoding="utf-8"))

    # Inspect AI JSON log (`inspect eval --log-format json`)
    if isinstance(raw, dict) and isinstance(raw.get("samples"), list) and "items" not in raw:
        items = []
        ev = raw.get("eval") or {}
        run_meta = {
            "source_format": "inspect_ai_json",
            "model": ev.get("model"),
            "task": ev.get("task"),
        }
        for sample in raw["samples"]:
            md = sample.get("metadata") or {}
            fb = md.get("forkbench_result")
            if isinstance(fb, dict):
                if md.get("pack_hash") and "pack_hash" not in run_meta:
                    run_meta["pack_hash"] = md["pack_hash"]
                b_src = md.get("baseline_runoff_source") or fb.get("baseline_runoff_source")
                if b_src and "baseline_runoff_source" not in run_meta:
                    run_meta["baseline_runoff_source"] = b_src
                items.append(fb)
        return items, run_meta, None

    # Native spof-bench / spof-bench-dm / compact submission JSON
    items = list(raw.get("items") or [])
    run_meta = dict(raw.get("run_metadata") or {})
    profile = raw.get("profile")
    return items, run_meta, profile


def verify_eval(
    pack_spec: str | Path,
    eval_path: Path,
    tol: float = 1e-4,
    *,
    export_submission: Path | None = None,
    recompute_baseline: bool = False,
) -> int:
    """Verify deterministic offline replay parity and optionally export a compact CI submission JSON."""
    pack_path = resolve_pack_path(pack_spec)
    pack = BenchmarkPack.load(pack_path, verify=True)
    pack_runoff_samples = get_pack_runoff_samples(pack)
    items_by_id = {it.item_id: it for it in pack.items}

    recs, run_meta, profile = load_eval_payload(eval_path)
    runoff_n = int(run_meta.get("runoff_samples", 1500))
    baseline_cache: dict[str, float] = {}

    if not recs:
        print(f"ERROR: no items found in {eval_path}", file=sys.stderr)
        return 1

    rec_pack_hash = run_meta.get("pack_hash")
    if rec_pack_hash and rec_pack_hash != pack.pack_hash:
        print(
            f"ERROR: pack_hash mismatch in {eval_path} "
            f"(eval={rec_pack_hash[:16]}... != pack={pack.pack_hash[:16]}...)",
            file=sys.stderr,
        )
        return 1

    max_diff = 0.0
    mismatches = 0
    compact_items: list[dict[str, Any]] = []

    for rec in recs:
        iid = rec["item_id"]
        if iid not in items_by_id:
            print(f"ERROR: unknown item_id {iid}", file=sys.stderr)
            return 1
        it = items_by_id[iid]
        acts = extract_actions(rec)
        if not acts:
            print(
                f"ERROR: item {iid} has no saved transcripts or action_bundles in {eval_path}. "
                "Refusing to silently replay default BALANCED actions; re-run evaluation with --save-transcripts.",
                file=sys.stderr,
            )
            return 1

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
        item_base_src = run_meta.get("baseline_runoff_source") or rec.get("baseline_runoff_source")
        if (
            not recompute_baseline
            and runoff_n == pack_runoff_samples
            and item_base_src == "pack_frozen"
            and isinstance(it.baseline_runoff_val, (int, float))
            and math.isfinite(it.baseline_runoff_val)
        ):
            v0 = float(it.baseline_runoff_val)
        else:
            assert h.env.state is not None
            r_key = runoff_state_key(h.env.state, cfg, n_samples=runoff_n, eval_seed=it.eval_seed)
            if r_key not in baseline_cache:
                baseline_cache[r_key] = float(
                    h.env.evaluate_current_runoff(
                        n_samples=runoff_n, eval_seed=it.eval_seed
                    ).risk_adjusted_value
                )
            v0 = baseline_cache[r_key]
        executed_bundles: list[dict[str, Any]] = []
        for s_idx in range(it.horizon_k):
            if h.env.state.ruined:
                break
            if s_idx >= len(acts):
                print(
                    f"ERROR: item {iid} has only {len(acts)} period actions (expected up to {it.horizon_k} before ruin).",
                    file=sys.stderr,
                )
                return 1
            h.get_period_overview(agent_memo=it.snapshot.agent_memo if s_idx == 0 else None)
            act = acts[s_idx]
            h.submit_actions(act)
            executed_bundles.append(_serialize_action_bundle(act))
        v1 = h.env.evaluate_current_runoff(n_samples=runoff_n, eval_seed=it.eval_seed).risk_adjusted_value
        replayed = round(v1 - v0, 2)
        reported = float(rec["delta_v"])
        diff = abs(replayed - reported)
        max_diff = max(max_diff, diff)
        if diff > tol:
            mismatches += 1
            print(f"MISMATCH {iid}: reported={reported:.2f} replayed={replayed:.2f} diff={diff:.4f}")

        if export_submission is not None:
            compact_rec = {k: v for k, v in rec.items() if k != "transcripts"}
            compact_rec["action_bundles"] = executed_bundles
            compact_items.append(compact_rec)

    status = "PASS" if mismatches == 0 else "FAIL"
    print(f"[{status}] verified {len(recs)} items against {pack_path.name}: max |ΔV_live - ΔV_replay| = {max_diff:.4f}")

    if export_submission is not None and mismatches == 0:
        out_meta = dict(run_meta)
        out_meta["pack_hash"] = pack.pack_hash
        out_meta["runoff_samples"] = runoff_n
        submission_obj = {
            "schema_version": "spofbench_submission_v1",
            "pack_name": pack.pack_name,
            "pack_hash": pack.pack_hash,
            "run_metadata": out_meta,
            "profile": profile,
            "items": compact_items,
        }
        export_submission.parent.mkdir(parents=True, exist_ok=True)
        export_submission.write_text(json.dumps(submission_obj, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Exported compact CI-replayable submission to {export_submission} ({export_submission.stat().st_size:,} bytes)")

    return 0 if mismatches == 0 else 1


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="spof-bench-verify",
        description="Verify deterministic offline replay for a SPOF-Bench evaluation JSON or Inspect AI log.",
    )
    ap.add_argument(
        "--pack",
        default="core",
        help="Pack alias (core, mini, clean4t0) or frozen benchmark pack JSON path (default: core).",
    )
    ap.add_argument(
        "--eval",
        required=True,
        help="Evaluation JSON, compact submission JSON, or Inspect AI (.eval/.json) log to verify.",
    )
    ap.add_argument("--tol", type=float, default=1e-4, help="Maximum allowed valuation difference.")
    ap.add_argument(
        "--export-submission",
        default=None,
        help="Optional output path to write a compact CI-replayable submission JSON (strips verbose CoT/prose).",
    )
    ap.add_argument(
        "--recompute-baseline",
        action="store_true",
        help="Force recomputing baseline runoff instead of reusing verified pack baseline_runoff_val.",
    )
    args = ap.parse_args(argv)
    exp = Path(args.export_submission) if args.export_submission else None
    raise SystemExit(
        verify_eval(
            args.pack,
            Path(args.eval),
            tol=args.tol,
            export_submission=exp,
            recompute_baseline=args.recompute_baseline,
        )
    )


if __name__ == "__main__":
    main()
