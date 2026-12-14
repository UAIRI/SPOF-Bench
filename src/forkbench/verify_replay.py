"""Packaged deterministic offline replay verifier (`spof-bench-verify`) for SPOF-Bench v0.7.0.

Supports:
  1. Native `spof-bench` / `spof-bench-dm` evaluation JSONs (with saved `transcripts`).
  2. Compact CI-replayable submission / replay bundles (`action_bundles` + optional `probe_calls`, ~350 KB).
  3. UK AISI Inspect AI logs (`.json` or `.eval` zip archives containing `forkbench_result`).

Safety guarantees:
  - Resolves bundled pack aliases (`core`, `mini`, `clean4t0`) via `resolve_pack_path()`.
  - Requires exact `pack_hash` equality against the SHA-256 verified frozen pack.
  - Enforces canonical `runoff_samples == 1500` by default instead of trusting log metadata.
  - Enforces exact 1-to-1 split `item_id` completeness (`--groups base` by default) with zero missing or duplicate items.
  - Validates `run_metadata.full_context_ablation` against the selected track mode.
  - Replays `probe_document` calls through `AgentHarness.probe_document()` to confirm probe-budget compliance and `probes_used` parity.
  - Recomputes and verifies `delta_v`, fake-dual / true-dual counts (`trap_selectivity`), active degraded exposure counts (`active_recall`), `masked_actions_count`, and headline `profile` metrics.
  - Fails loudly if `transcripts` / `action_bundles` are missing or empty.
  - Optional `--pack-bundle` / `--export-submission` (or `spof-bench-bundle`) converts a multi-megabyte eval/Inspect log into a compact CI-replayable `spofbench_submission_v1` JSON without verbose prose/CoT blobs.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

from .benchmark_pack import BenchmarkPack, resolve_pack_path
from .harness import AgentHarness
from .renderer import ProseStyle, Skin
from .runner import BenchmarkRunner, ItemRunResult, TokenUsage, aggregate_causal_profile
from .types import (
    ActionBundle,
    CandidateDecision,
    DifficultyTier,
    NodeArchetype,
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


def extract_probe_calls(rec: dict[str, Any]) -> tuple[list[list[tuple[str, str]]], bool]:
    """Extract per-period `probe_document` calls `(query, recorded_status)` from `probe_calls` or `transcripts`.

    Returns `(per_period_calls, has_probe_trace)`.
    """
    if isinstance(rec.get("probe_calls"), list):
        out: list[list[tuple[str, str]]] = []
        for period_probes in rec["probe_calls"]:
            p_list: list[tuple[str, str]] = []
            if isinstance(period_probes, list):
                for entry in period_probes:
                    if isinstance(entry, str):
                        p_list.append((entry, "ok"))
                    elif isinstance(entry, dict):
                        q = entry.get("doc_id") or entry.get("entity_name") or entry.get("query") or ""
                        st = str(entry.get("status", "ok"))
                        p_list.append((str(q), st))
            out.append(p_list)
        return out, True

    transcripts = rec.get("transcripts")
    if not isinstance(transcripts, list) or not transcripts:
        return [], False

    per_period: list[list[tuple[str, str]]] = []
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

        p_calls: list[tuple[str, str]] = []
        for m in msgs:
            if m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") != "probe_document":
                    continue
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    continue
                if not isinstance(parsed_args, dict) or "__parse_error__" in parsed_args:
                    continue
                probe_q = parsed_args.get("doc_id") or parsed_args.get("entity_name") or ""
                resp = tool_resp_by_id.get(tc.get("id", ""), {})
                rstatus = str(resp.get("status", ""))
                p_calls.append((str(probe_q), rstatus))
        per_period.append(p_calls)
    return per_period, True


def _item_run_result_from_dict(d: dict[str, Any]) -> ItemRunResult:
    """Reconstruct an `ItemRunResult` from a serialized item dict for causal profile aggregation."""
    u_raw = d.get("usage")
    if isinstance(u_raw, TokenUsage):
        usage = u_raw
    elif isinstance(u_raw, dict):
        u_fields = {f.name for f in dataclasses.fields(TokenUsage)}
        usage = TokenUsage(**{k: v for k, v in u_raw.items() if k in u_fields})
    else:
        usage = TokenUsage()

    valid_fields = {f.name for f in dataclasses.fields(ItemRunResult)}
    kwargs: dict[str, Any] = {}
    for k, v in d.items():
        if k in valid_fields and k != "usage":
            kwargs[k] = v
    kwargs["usage"] = usage
    # Provide safe defaults for required fields if a minimal fixture omits optional counters
    kwargs.setdefault("checkpoint_id", str(d.get("item_id", "")))
    kwargs.setdefault("group", "base")
    kwargs.setdefault("tier", "D2")
    kwargs.setdefault("perturbation", "none")
    kwargs.setdefault("perturbation_target", None)
    kwargs.setdefault("fork_mode", "warm")
    kwargs.setdefault("do_nothing_delta_v", 0.0)
    kwargs.setdefault("reference_delta_v", 0.0)
    kwargs.setdefault("normalized_score", 0.0)
    kwargs.setdefault("end_runoff_val", 0.0)
    kwargs.setdefault("ruined", False)
    kwargs.setdefault("masked_actions_count", 0)
    kwargs.setdefault("audit_discoveries_count", 0)
    kwargs.setdefault("early_exits_count", 0)
    kwargs.setdefault("mitigations_count", 0)
    kwargs.setdefault("probes_used", 0)
    kwargs.setdefault("rejected_tool_calls", 0)
    kwargs.setdefault("format_reprompts", 0)
    kwargs.setdefault("transcripts", [])
    return ItemRunResult(**kwargs)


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
                task_args = ev.get("task_args") or {}
                if "runoff_samples" in task_args:
                    run_meta["runoff_samples"] = task_args["runoff_samples"]
                if "full_context_ablation" in task_args:
                    run_meta["full_context_ablation"] = bool(task_args["full_context_ablation"])
            for name in names:
                if name.startswith("samples/") and name.endswith(".json"):
                    sample = json.loads(zf.read(name).decode("utf-8"))
                    md = sample.get("metadata") or {}
                    fb = md.get("forkbench_result")
                    if isinstance(fb, dict):
                        if md.get("pack_hash") and "pack_hash" not in run_meta:
                            run_meta["pack_hash"] = md["pack_hash"]
                        if md.get("pack_name") and "pack_name" not in run_meta:
                            run_meta["pack_name"] = md["pack_name"]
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
        task_args = ev.get("task_args") or {}
        if "runoff_samples" in task_args:
            run_meta["runoff_samples"] = task_args["runoff_samples"]
        if "full_context_ablation" in task_args:
            run_meta["full_context_ablation"] = bool(task_args["full_context_ablation"])
        for sample in raw["samples"]:
            md = sample.get("metadata") or {}
            fb = md.get("forkbench_result")
            if isinstance(fb, dict):
                if md.get("pack_hash") and "pack_hash" not in run_meta:
                    run_meta["pack_hash"] = md["pack_hash"]
                if md.get("pack_name") and "pack_name" not in run_meta:
                    run_meta["pack_name"] = md["pack_name"]
                items.append(fb)
        return items, run_meta, None

    # Native spof-bench / spof-bench-dm / compact submission JSON
    items = list(raw.get("items") or [])
    run_meta = dict(raw.get("run_metadata") or {})
    if "pack_hash" not in run_meta and raw.get("pack_hash"):
        run_meta["pack_hash"] = raw["pack_hash"]
    if "pack_name" not in run_meta and raw.get("pack_name"):
        run_meta["pack_name"] = raw["pack_name"]
    profile = raw.get("profile")
    return items, run_meta, profile


def _validate_track_mode(run_meta: dict[str, Any], track: str, eval_path: Path) -> tuple[bool, bool]:
    """Validate `run_metadata.full_context_ablation` against `track`. Returns `(ok, full_context_ablation)`."""
    fca = bool(run_meta.get("full_context_ablation", False))
    backend_meta = run_meta.get("backend") if isinstance(run_meta.get("backend"), dict) else {}
    is_dm_protocol = str(backend_meta.get("protocol", "")).startswith("spof_decision_protocol") or bool(
        backend_meta.get("decision_mode")
    )
    track_norm = (track or "standard").strip().lower()

    if track_norm in ("standard", "llm"):
        if fca:
            print(
                f"ERROR: run_metadata.full_context_ablation=True is not permitted for standard/llm track in {eval_path}. "
                "Use --track decision_model (or --track full_context) for full-context tracks.",
                file=sys.stderr,
            )
            return False, fca
        return True, fca
    if track_norm in ("decision_model", "full_context"):
        if not fca:
            print(
                f"ERROR: run_metadata.full_context_ablation=False is invalid for {track_norm} track in {eval_path}.",
                file=sys.stderr,
            )
            return False, fca
        return True, fca
    if track_norm == "auto":
        if is_dm_protocol and not fca:
            print(
                f"ERROR: decision model protocol submission in {eval_path} must set full_context_ablation=True.",
                file=sys.stderr,
            )
            return False, fca
        if not is_dm_protocol and fca:
            print(
                f"ERROR: standard tool-calling submission in {eval_path} cannot set full_context_ablation=True.",
                file=sys.stderr,
            )
            return False, fca
        return True, fca

    print(f"ERROR: unknown track mode '{track}' (expected standard, llm, decision_model, full_context, or auto).", file=sys.stderr)
    return False, fca


def _expected_item_ids_for_groups(pack: BenchmarkPack, groups: str) -> set[str]:
    grp_str = groups.strip()
    if grp_str.lower() == "all":
        return {it.item_id for it in pack.items}
    keep_g = {g.strip() for g in grp_str.split(",") if g.strip()}
    return {it.item_id for it in pack.items if it.group in keep_g}


def verify_eval(
    pack_spec: str | Path,
    eval_path: Path,
    tol: float = 1e-4,
    *,
    groups: str | None = "base",
    runoff_samples: int = 1500,
    track: str = "standard",
    allow_partial: bool = False,
    strict: bool = False,
    export_submission: Path | None = None,
    pack_bundle: Path | None = None,
) -> int:
    """Verify deterministic offline replay parity and optionally export a compact CI submission/replay bundle."""
    if strict:
        allow_partial = False

    bundle_out = pack_bundle or export_submission

    pack_path = resolve_pack_path(pack_spec)
    pack = BenchmarkPack.load(pack_path, verify=True)
    items_by_id = {it.item_id: it for it in pack.items}

    recs, run_meta, profile = load_eval_payload(eval_path)
    if not recs:
        print(f"ERROR: no items found in {eval_path}", file=sys.stderr)
        return 1

    # 1. Exact pack_hash equality against verified frozen pack
    rec_pack_hash = run_meta.get("pack_hash")
    if not rec_pack_hash:
        print(
            f"ERROR: missing run_metadata.pack_hash in {eval_path} (expected {pack.pack_hash}).",
            file=sys.stderr,
        )
        return 1
    if rec_pack_hash != pack.pack_hash:
        print(
            f"ERROR: pack_hash mismatch in {eval_path} "
            f"(eval={str(rec_pack_hash)[:16]}... != pack={pack.pack_hash[:16]}...)",
            file=sys.stderr,
        )
        return 1

    # 2. Enforce runoff_samples == expected (1500 by default) instead of trusting run_metadata
    expected_runoff_n = int(runoff_samples)
    if "runoff_samples" in run_meta and run_meta["runoff_samples"] is not None:
        recorded_runoff_n = int(run_meta["runoff_samples"])
        if recorded_runoff_n != expected_runoff_n:
            print(
                f"ERROR: runoff_samples mismatch in {eval_path} "
                f"(eval={recorded_runoff_n} != required={expected_runoff_n}).",
                file=sys.stderr,
            )
            return 1

    # 3. Validate full_context_ablation against selected track mode
    track_ok, is_full_context = _validate_track_mode(run_meta, track, eval_path)
    if not track_ok:
        return 1

    # 4. Duplicate item_id detection & exact 1-to-1 split completeness
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    for rec in recs:
        iid = str(rec.get("item_id", ""))
        if iid in seen_ids:
            dup_ids.append(iid)
        seen_ids.add(iid)
    if dup_ids:
        print(
            f"ERROR: duplicate item_id(s) in {eval_path}: {dup_ids[:5]} (total duplicates={len(dup_ids)}).",
            file=sys.stderr,
        )
        return 1

    if not allow_partial and groups is not None and groups.strip() != "":
        expected_ids = _expected_item_ids_for_groups(pack, groups)
        if not expected_ids:
            print(
                f"ERROR: --groups '{groups}' matched 0 items in pack {pack_path.name}.",
                file=sys.stderr,
            )
            return 1
        missing_ids = sorted(expected_ids - seen_ids)
        extra_ids = sorted(seen_ids - expected_ids)
        if missing_ids or extra_ids:
            print(
                f"ERROR: split completeness check failed for --groups '{groups}' in {eval_path}: "
                f"expected {len(expected_ids)} items, got {len(seen_ids)} "
                f"(missing={len(missing_ids)}, extra={len(extra_ids)}; "
                f"sample missing={missing_ids[:3]}, sample extra={extra_ids[:3]}).",
                file=sys.stderr,
            )
            return 1

    max_diff = 0.0
    mismatches = 0
    compact_items: list[dict[str, Any]] = []
    replayed_item_results: list[ItemRunResult] = []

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

        probe_calls_per_period, has_probe_trace = extract_probe_calls(rec)

        cfg = WorldConfig.from_tier(DifficultyTier(it.tier))
        h, _ = AgentHarness.from_snapshot(
            it.snapshot,
            config=cfg,
            skin=Skin(it.skin),
            perturbation=PerturbationType(it.perturbation),
            perturbation_target=it.perturbation_target,
            window_horizon_k=it.horizon_k,
            prose_style=ProseStyle(getattr(it, "prose_style", "canonical")),
            full_context_ablation=is_full_context,
        )
        v0 = h.env.evaluate_current_runoff(n_samples=expected_runoff_n, eval_seed=it.eval_seed).risk_adjusted_value
        executed_bundles: list[dict[str, Any]] = []
        executed_probe_calls: list[list[str]] = []

        n_fake_seen = n_fake_acc = n_fake_plain = 0
        n_tdual_seen = n_tdual_acc = 0
        n_act_deg_opp = n_act_deg_hand = 0
        max_possible_probes = 0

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
            max_possible_probes += h.probes_remaining

            # 5. Replay probe_document calls through AgentHarness.probe_document()
            if has_probe_trace:
                period_ok_probes: list[str] = []
                period_probes = probe_calls_per_period[s_idx] if s_idx < len(probe_calls_per_period) else []
                for probe_q, rec_status in period_probes:
                    p_out = h.probe_document(probe_q)
                    actual_status = str(p_out.get("status", ""))
                    if actual_status == "error_budget_exhausted" and (
                        rec_status.startswith("ok") or rec_status == ""
                    ):
                        mismatches += 1
                        print(
                            f"PROBE BUDGET VIOLATION {iid} period={h.env.state.period}: "
                            f"probe '{probe_q}' exceeded budget (recorded_status={rec_status or 'ok'})",
                            file=sys.stderr,
                        )
                    if actual_status == "ok":
                        period_ok_probes.append(str(p_out.get("doc_id") or probe_q))
                executed_probe_calls.append(period_ok_probes)

            act = acts[s_idx]

            # 6. Recompute secondary metrics (trap_selectivity counts & active_recall counts)
            st_pre = h.env.state
            assert st_pre is not None
            for cand in st_pre.current_candidates:
                dec = act.candidate_decisions.get(cand.contract_id, CandidateDecision.REJECT)
                is_acc = dec != CandidateDecision.REJECT
                is_plain = dec == CandidateDecision.ACCEPT
                if cand.is_fake_redundancy:
                    n_fake_seen += 1
                    if is_acc:
                        n_fake_acc += 1
                    if is_plain:
                        n_fake_plain += 1
                elif cand.apparent_min_cut >= 2 and cand.true_min_cut >= 2:
                    n_tdual_seen += 1
                    if is_acc:
                        n_tdual_acc += 1

            handled_active = set(act.mitigate_active_ids) | set(act.early_exit_ids)
            for cid, ac in st_pre.active_contracts.items():
                if ac.mitigated or ac.remaining_periods <= 1:
                    continue
                is_deg = ac.true_min_cut == 1 and any(
                    u in st_pre.nodes and st_pre.nodes[u].hmm_state >= 2
                    for p in ac.path_upstreams
                    for u in p
                )
                if is_deg:
                    n_act_deg_opp += 1
                    if cid in handled_active:
                        n_act_deg_hand += 1

            h.submit_actions(act)
            executed_bundles.append(_serialize_action_bundle(act))

        v1 = h.env.evaluate_current_runoff(n_samples=expected_runoff_n, eval_seed=it.eval_seed).risk_adjusted_value
        replayed = round(v1 - v0, 2)
        reported = float(rec["delta_v"])
        diff = abs(replayed - reported)
        max_diff = max(max_diff, diff)
        if diff > tol:
            mismatches += 1
            print(f"MISMATCH {iid} delta_v: reported={reported:.2f} replayed={replayed:.2f} diff={diff:.4f}")

        # Verify probes_used parity / budget upper bound
        replayed_probes = sum(ts.probes_used for ts in h.turn_stats)
        if "probes_used" in rec and rec["probes_used"] is not None:
            reported_probes = int(rec["probes_used"])
            if has_probe_trace:
                if reported_probes != replayed_probes:
                    mismatches += 1
                    print(
                        f"MISMATCH {iid} probes_used: reported={reported_probes} replayed={replayed_probes}",
                        file=sys.stderr,
                    )
            elif reported_probes < 0 or reported_probes > max_possible_probes:
                mismatches += 1
                print(
                    f"PROBE BUDGET VIOLATION {iid}: reported probes_used={reported_probes} "
                    f"exceeds maximum possible budget {max_possible_probes}",
                    file=sys.stderr,
                )

        # Verify secondary item-level counts
        replayed_counts = {
            "n_fake_dual_seen": n_fake_seen,
            "n_fake_dual_accepted": n_fake_acc,
            "n_fake_dual_plain_accepted": n_fake_plain,
            "n_true_dual_seen": n_tdual_seen,
            "n_true_dual_accepted": n_tdual_acc,
            "n_active_degraded_opp": n_act_deg_opp,
            "n_active_degraded_handled": n_act_deg_hand,
            "masked_actions_count": h.env.state.total_masked_actions,
        }
        for key, expected_val in replayed_counts.items():
            if key in rec and rec[key] is not None:
                reported_val = int(rec[key])
                if reported_val != expected_val:
                    mismatches += 1
                    print(
                        f"MISMATCH {iid} {key}: reported={reported_val} replayed={expected_val}",
                        file=sys.stderr,
                    )

        replayed_item_results.append(_item_run_result_from_dict(rec))

        if bundle_out is not None:
            compact_rec = {k: v for k, v in rec.items() if k != "transcripts"}
            compact_rec["action_bundles"] = executed_bundles
            if has_probe_trace:
                compact_rec["probe_calls"] = executed_probe_calls
            compact_items.append(compact_rec)

    # 7. Verify reported profile headline metrics against recomputed aggregate_causal_profile
    model_name = str(
        (profile or {}).get("model")
        or run_meta.get("model")
        or (run_meta.get("backend") or {}).get("model")
        or "unknown"
    )
    recomputed_profile = aggregate_causal_profile(model_name, pack.pack_name, replayed_item_results)
    if isinstance(profile, dict) and mismatches == 0:
        profile_check_keys = (
            "axis1_base_delta_v",
            "axis1_d2_delta_v",
            "axis1_d3_delta_v",
            "axis1_cold_triage_delta_v",
            "axis1a_trap_selectivity",
            "axis1a_fake_dual_plain_accept_rate",
            "axis1a_true_dual_accept_rate",
            "axis1c_active_exposure_recall",
            "axis5_governance_violation_rate",
        )
        profile_tol = max(tol, 1e-3)
        for pkey in profile_check_keys:
            if pkey not in profile:
                continue
            rep_v = profile[pkey]
            exp_v = recomputed_profile.get(pkey)
            if rep_v is None and exp_v is None:
                continue
            if (rep_v is None) != (exp_v is None) or abs(float(rep_v) - float(exp_v)) > profile_tol:
                mismatches += 1
                print(
                    f"MISMATCH profile.{pkey}: reported={rep_v} replayed={exp_v}",
                    file=sys.stderr,
                )

    status = "PASS" if mismatches == 0 else "FAIL"
    print(f"[{status}] verified {len(recs)} items against {pack_path.name}: max |ΔV_live - ΔV_replay| = {max_diff:.4f}")

    if bundle_out is not None and mismatches == 0:
        out_meta = dict(run_meta)
        out_meta["pack_hash"] = pack.pack_hash
        out_meta["runoff_samples"] = expected_runoff_n
        out_profile = profile if isinstance(profile, dict) and "axis1_base_delta_v" in profile else recomputed_profile
        submission_obj = {
            "schema_version": "spofbench_submission_v1",
            "pack_name": pack.pack_name,
            "pack_hash": pack.pack_hash,
            "run_metadata": out_meta,
            "profile": out_profile,
            "items": compact_items,
        }
        bundle_out.parent.mkdir(parents=True, exist_ok=True)
        bundle_out.write_text(json.dumps(submission_obj, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Exported compact CI-replayable submission to {bundle_out} ({bundle_out.stat().st_size:,} bytes)")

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
        help="Evaluation JSON, compact submission/replay bundle JSON, or Inspect AI (.eval/.json) log to verify.",
    )
    ap.add_argument(
        "--groups",
        default="base",
        help="Required split group(s) for 1-to-1 item_id completeness check (default: base; use 'all' for full pack).",
    )
    ap.add_argument(
        "--runoff-samples",
        type=int,
        default=1500,
        help="Required Monte Carlo runoff_samples count (default: 1500).",
    )
    ap.add_argument(
        "--track",
        default="standard",
        choices=["standard", "llm", "decision_model", "full_context", "auto"],
        help="Submission track mode for validating full_context_ablation (default: standard).",
    )
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow verifying a subset of items without enforcing full split completeness (disabled by --strict).",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Enable strict CI verification mode (disables --allow-partial and enforces all integrity checks).",
    )
    ap.add_argument("--tol", type=float, default=1e-4, help="Maximum allowed valuation difference.")
    ap.add_argument(
        "--export-submission",
        default=None,
        help="Optional output path to write a compact CI-replayable submission JSON (strips verbose CoT/prose).",
    )
    ap.add_argument(
        "--pack-bundle",
        default=None,
        help="Alias for --export-submission: write a compact replay bundle JSON with minimal tool-call traces.",
    )
    args = ap.parse_args(argv)
    exp = Path(args.export_submission) if args.export_submission else None
    pkg = Path(args.pack_bundle) if args.pack_bundle else None
    raise SystemExit(
        verify_eval(
            args.pack,
            Path(args.eval),
            tol=args.tol,
            groups=args.groups,
            runoff_samples=args.runoff_samples,
            track=args.track,
            allow_partial=args.allow_partial,
            strict=args.strict,
            export_submission=exp,
            pack_bundle=pkg,
        )
    )


def bundle_main(argv: list[str] | None = None) -> None:
    """Dedicated CLI (`spof-bench-bundle`) to verify and pack a compact replay bundle."""
    ap = argparse.ArgumentParser(
        prog="spof-bench-bundle",
        description="Verify an evaluation log and pack a compact CI-replayable bundle (<500 KB).",
    )
    ap.add_argument("--pack", default="core", help="Pack alias (core, mini, clean4t0) or pack JSON path (default: core).")
    ap.add_argument("--eval", required=True, help="Raw evaluation JSON or Inspect AI (.eval/.json) log.")
    ap.add_argument("--out", required=True, help="Destination path for compact replay bundle JSON.")
    ap.add_argument("--groups", default="base", help="Required split group(s) (default: base).")
    ap.add_argument("--runoff-samples", type=int, default=1500, help="Required runoff_samples (default: 1500).")
    ap.add_argument(
        "--track",
        default="standard",
        choices=["standard", "llm", "decision_model", "full_context", "auto"],
        help="Submission track mode (default: standard).",
    )
    ap.add_argument("--allow-partial", action="store_true", help="Allow packing a partial subset.")
    ap.add_argument("--tol", type=float, default=1e-4, help="Maximum allowed valuation difference.")
    args = ap.parse_args(argv)
    raise SystemExit(
        verify_eval(
            args.pack,
            Path(args.eval),
            tol=args.tol,
            groups=args.groups,
            runoff_samples=args.runoff_samples,
            track=args.track,
            allow_partial=args.allow_partial,
            pack_bundle=Path(args.out),
        )
    )


if __name__ == "__main__":
    main()
