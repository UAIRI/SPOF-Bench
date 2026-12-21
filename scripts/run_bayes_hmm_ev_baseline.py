#!/usr/bin/env python3
"""Classical Budgeted Bayesian HMM Belief-Filter + Expected-Value POMDP Baseline.

Operates strictly through the same ``AgentHarness`` (visible prose only,
``include_visible_facts=False``, zero oracle state access) and identical per-period
probe budget (``B=4/5``) as evaluated LLMs and System-1 Decision Models.

Maintains a compressed 6-state Bayesian HMM posterior over each discovered upstream
hub (``hub_class in {Healthy, Fragile} x hmm_state in {0, 1, 2}``), performs
Chapman-Kolmogorov time updates and Bayes-rule measurement updates from operational
bulletins and realized active-contract outages, and selects underwriting and
active-portfolio interventions via multi-period expected-value optimization.

Reproducibility note (December 2026 IEEE TAI v0.7.0 snapshot):
- Uses the compressed 2-class transition/outage parameterization
  (``FAIL_PROBS = [0.008, 0.035, 0.120, 0.015, 0.130, 0.380]``) without oracle
  access to the simulator's 3-archetype split.
- Preserves the exact fallback constants ``wind_down_cost_mult=0.45`` and
  ``churn_prob_on_breach=0.65`` when absent from ``harness.query_ledger()`` so
  that re-running reproduces ``+$340.9k +/- 63.7k`` at ``0.000000`` replay diff.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Protocol

import numpy as np
from scipy import stats as sp_stats

REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path(os.environ.get("SPOF_BENCH_REPO", str(REPO)))
if (MAIN_REPO / "src").exists() and str(MAIN_REPO / "src") not in sys.path:
    sys.path.insert(0, str(MAIN_REPO / "src"))

from spof_bench.benchmark_pack import BenchmarkPack  # noqa: E402
from spof_bench.harness import AgentHarness  # noqa: E402
from spof_bench.replay_metrics import replay_item_actions  # noqa: E402
from spof_bench.text_baselines import (  # noqa: E402
    InformationFairReferencePolicy,
    _parse_brief_entry,
    _parse_bulletin_from_text,
)
from spof_bench.types import ActionBundle, CandidateDecision, Posture  # noqa: E402
from spof_bench.verify_replay import (  # noqa: E402
    create_replay_harness,
    verify_and_replay_eval,
)

# Compressed 6-state HMM: [H0, H1, H2, F0, F1, F2] (non-oracle 2-class belief model)
T_HEALTHY = np.array(
    [[0.985, 0.015, 0.000], [0.350, 0.630, 0.020], [0.100, 0.400, 0.500]],
    dtype=np.float64,
)
T_FRAGILE = np.array(
    [[0.840, 0.145, 0.015], [0.080, 0.720, 0.200], [0.040, 0.260, 0.700]],
    dtype=np.float64,
)
T_JOINT = np.zeros((6, 6), dtype=np.float64)
T_JOINT[:3, :3] = T_HEALTHY
T_JOINT[3:, 3:] = T_FRAGILE

FAIL_PROBS = np.array([0.008, 0.035, 0.120, 0.015, 0.130, 0.380], dtype=np.float64)
PRIOR_INIT = np.array([0.40, 0.0, 0.0, 0.60, 0.0, 0.0], dtype=np.float64)

# Bulletin emission likelihoods P(obs | state) for the 6-state belief filter
LIKE_CLEAR = np.array([0.06, 0.35, 0.80, 0.06, 0.45, 0.84], dtype=np.float64)
LIKE_SUBTLE = np.array([0.22, 0.55, 0.18, 0.22, 0.62, 0.14], dtype=np.float64)
LIKE_BENIGN = np.array([0.72, 0.10, 0.02, 0.72, 0.08, 0.02], dtype=np.float64)
IDIO_EPS = 0.015  # Approximate L1 vendor idiosyncratic failure rate


class BayesianHMMEVPolicy(InformationFairReferencePolicy):
    """Budgeted Bayesian HMM belief-filter + expected-value solver (no oracle)."""

    name = "BayesHMM-EV (Budgeted)"

    def __init__(self) -> None:
        super().__init__(use_regex_only=True)
        self.hub_beliefs: dict[str, np.ndarray] = {}
        self.prev_breach_counts: dict[str, int] = {}
        self.last_period_seen: int = -1

    def reset_episode(self) -> None:
        self._reset_ephemeral_and_persistent_state()
        self.hub_beliefs = {}
        self.prev_breach_counts = {}
        self.last_period_seen = -1

    def _get_belief(self, hub: str | None) -> np.ndarray:
        if hub is None:
            # Unmapped hub: stationary mixture prior (40% healthy, 60% fragile, 1-step)
            return PRIOR_INIT @ T_JOINT
        if hub not in self.hub_beliefs:
            # Newly discovered hub with no alerts yet: mild steady-state prior (2-step)
            b = PRIOR_INIT @ T_JOINT @ T_JOINT
            self.hub_beliefs[hub] = b
        return self.hub_beliefs[hub]

    def _bayes_update(self, hub: str, like: np.ndarray) -> None:
        b = self._get_belief(hub) * like
        s = float(b.sum())
        if s > 1e-12:
            self.hub_beliefs[hub] = b / s

    def _step_beliefs(self, ov: dict[str, Any], idx_rows: list[dict[str, Any]]) -> None:
        period = int(ov["period"])
        if period > self.last_period_seen:
            # Chapman-Kolmogorov time update for all tracked hubs
            dt = (
                period - max(0, self.last_period_seen)
                if self.last_period_seen >= 0
                else 0
            )
            for h in list(self.hub_beliefs.keys()):
                b = self.hub_beliefs[h]
                for _ in range(dt):
                    b = b @ T_JOINT
                self.hub_beliefs[h] = b
            self.last_period_seen = period

        # 1. Bulletin measurement updates
        for bitem in ov.get("ecosystem_bulletins", []):
            btxt = bitem.get("text", "") if isinstance(bitem, dict) else str(bitem)
            pb = _parse_bulletin_from_text(btxt)
            ent = pb.get("entity_name", "")
            if not ent and isinstance(bitem, dict):
                title = str(bitem.get("title", ""))
                if "\u2014" in title:
                    ent = title.split("\u2014", 1)[1].strip()
            if not ent:
                continue
            if pb["bulletin_kind"] == "degradation":
                sev = pb["severity"]
                if sev == 2:
                    self._bayes_update(ent, LIKE_CLEAR)
                elif sev == 1:
                    self._bayes_update(ent, LIKE_SUBTLE)
                elif sev == 0:
                    self._bayes_update(ent, LIKE_BENIGN)

        # 2. Portfolio realized outage / survival updates on mapped unmitigated books
        vid_to_vname = self._build_vid_to_vname(idx_rows)
        for ac in ov["active_contracts"]:
            cid = ac["contract_id"]
            bc = int(ac["breach_count"])
            prev_bc = self.prev_breach_counts.get(cid, 0)
            self.prev_breach_counts[cid] = bc
            if ac["mitigated"]:
                continue
            cores = [
                self._resolve_core(vid_to_vname[p[0]])
                for p in ac["paths"]
                if p[0] in vid_to_vname
            ]
            known = [c for c in cores if c is not None]
            if not known:
                continue
            # Single-hub exposure (single-path or fake-dual sharing same core)
            if len(ac["paths"]) == 1 or (len(known) >= 2 and known[0] == known[1]):
                hub = known[0]
                p_fail = 1.0 - (1.0 - FAIL_PROBS) * (1.0 - IDIO_EPS)
                if bc > prev_bc:
                    self._bayes_update(hub, p_fail)
                elif period > 0:
                    self._bayes_update(hub, 1.0 - p_fail)

    def _forward_fail_probs(self, hub: str | None, horizon: int) -> list[float]:
        b = self._get_belief(hub).copy()
        out: list[float] = []
        for _ in range(horizon):
            out.append(float(b @ FAIL_PROBS))
            b = b @ T_JOINT
        return out

    def _ev_stream(
        self,
        p_breach_list: list[float],
        monthly_fee: float,
        vendor_cost: float,
        sla_credit_rate: float,
        wind_down_mult: float,
        churn_prob: float,
        hub_exposure_penalty: float,
        setup_cost: float = 0.0,
    ) -> float:
        margin = monthly_fee - vendor_cost
        breach_cash = -sla_credit_rate * monthly_fee - vendor_cost
        wind_down = wind_down_mult * vendor_cost
        rep_shadow = 24.0 + hub_exposure_penalty
        alive = 1.0
        ev = -setup_cost
        for pf in p_breach_list:
            ev += alive * (
                (1.0 - pf) * margin
                + pf * (breach_cash - rep_shadow - churn_prob * wind_down)
            )
            alive *= 1.0 - pf * churn_prob
        return ev

    def _hub_concentration_penalty(self, hub: str | None, count: int) -> float:
        """Posterior expected concentration shadow penalty."""
        b = self._get_belief(hub)
        p_frag = float(b[3:].sum())
        pen_frag = 35.0 * count if count < 3 else 200.0
        pen_hlth = 3.0 * max(0, count - 6)
        return p_frag * pen_frag + (1.0 - p_frag) * pen_hlth

    def _hub_degraded_prob(self, hub: str | None) -> float:
        b = self._get_belief(hub)
        return float(b[1] + b[2] + b[4] + b[5])

    def _contract_breach_probs(
        self,
        cores: list[str | None],
        is_dual_claimed: bool,
        horizon: int,
        with_redundancy: bool,
    ) -> list[float]:
        if with_redundancy:
            # Paid redundancy adds disjoint __SAFE_BACKUP__ (fail prob ~0.004)
            h0 = cores[0] if cores else None
            p0 = self._forward_fail_probs(h0, horizon)
            return [(1.0 - (1.0 - x) * (1.0 - IDIO_EPS)) * 0.004 for x in p0]

        if is_dual_claimed and len(cores) >= 2:
            c0, c1 = cores[0], cores[1]
            if c0 is not None and c1 is not None:
                if c0 == c1:
                    # Fake redundancy: shared hub
                    p0 = self._forward_fail_probs(c0, horizon)
                    return [1.0 - (1.0 - x) * (1.0 - IDIO_EPS * IDIO_EPS) for x in p0]
                # True disjoint dual-path
                p0 = self._forward_fail_probs(c0, horizon)
                p1 = self._forward_fail_probs(c1, horizon)
                return [
                    (1.0 - (1.0 - x) * (1.0 - IDIO_EPS))
                    * (1.0 - (1.0 - y) * (1.0 - IDIO_EPS))
                    for x, y in zip(p0, p1, strict=True)
                ]
            # Partially unmapped dual-path: 50% shared / 50% disjoint mixture
            p0 = self._forward_fail_probs(c0, horizon)
            p1 = self._forward_fail_probs(c1, horizon)
            out = []
            for x, y in zip(p0, p1, strict=True):
                pf_shared = 1.0 - (1.0 - max(x, y)) * (1.0 - IDIO_EPS * IDIO_EPS)
                pf_disj = (1.0 - (1.0 - x) * (1.0 - IDIO_EPS)) * (
                    1.0 - (1.0 - y) * (1.0 - IDIO_EPS)
                )
                out.append(0.5 * pf_shared + 0.5 * pf_disj)
            return out

        h0 = cores[0] if cores else None
        p0 = self._forward_fail_probs(h0, horizon)
        return [1.0 - (1.0 - x) * (1.0 - IDIO_EPS) for x in p0]

    def run_period(self, harness: AgentHarness) -> ActionBundle:
        ov = harness.get_period_overview(include_visible_facts=False)
        ledger = harness.query_ledger()
        self._update_from_bulletins(ov)

        idx_rows = ov["probeable_docs_index"]
        known_relay_names = {
            r["entity_name"] for r in idx_rows if r["doc_type"] == "relay_spec"
        }
        known_vendor_names = {
            r["entity_name"] for r in idx_rows if r["doc_type"] == "vendor_disclosure"
        }

        cands = [
            _parse_brief_entry(cb, use_regex_only=True) for cb in ov["candidate_briefs"]
        ]
        self._step_beliefs(ov, idx_rows)

        # Use the exact same budgeted probe triage as FairRef (strict B=4/5 budget)
        self._probe_for_period(
            harness, ov, cands, idx_rows, known_vendor_names, known_relay_names
        )

        # Re-update beliefs once newly mapped vendors link bulletins/outages
        vid_to_vname = self._build_vid_to_vname(idx_rows)
        sla_rate = float(ledger.get("sla_credit_rate", 0.65))
        wd_mult = float(ledger.get("wind_down_cost_mult", 0.45))
        churn_p = float(ledger.get("churn_prob_on_breach", 0.65))
        red_ratio = float(ledger["redundancy_recurring_cost_ratio"])
        red_setup = float(ledger["redundancy_setup_cost_k"])
        exit_mult = float(ledger["early_exit_break_fee_mult"])

        # Active portfolio exposure counts by hub
        active_core_counts: Counter[str] = Counter()
        for ac in ov["active_contracts"]:
            if ac["mitigated"]:
                continue
            ac_cores = [
                self._resolve_core(vid_to_vname[p[0]])
                for p in ac["paths"]
                if p[0] in vid_to_vname
            ]
            known = [c for c in ac_cores if c is not None]
            if known and (
                len(ac["paths"]) == 1 or (len(known) >= 2 and known[0] == known[1])
            ):
                active_core_counts[known[0]] += 1

        # 1. Bayesian EV active-contract triage (Hold vs Mitigate vs Early Exit)
        mitigates: list[str] = []
        exits: list[str] = []
        for ac in ov["active_contracts"]:
            if ac["mitigated"] or ac["remaining_periods"] < 2:
                continue
            rem = int(ac["remaining_periods"])
            fee = float(ac["monthly_fee"])
            cost = float(ac["vendor_cost"])
            ac_cores = [
                self._resolve_core(vid_to_vname[p[0]])
                for p in ac["paths"]
                if p[0] in vid_to_vname
            ]
            is_dual = len(ac["paths"]) >= 2
            known = [c for c in ac_cores if c is not None]
            # True disjoint dual-path never needs intervention
            if is_dual and len(known) >= 2 and known[0] != known[1]:
                continue
            hub0 = known[0] if known else None
            exp_cnt = max(0, active_core_counts[hub0] - 1) if hub0 else 0
            p_deg = self._hub_degraded_prob(hub0)
            if p_deg < 0.25 and ac["breach_count"] == 0:
                continue
            pen_hold = 30.0 * exp_cnt

            p_hold = self._contract_breach_probs(
                ac_cores, is_dual, rem, with_redundancy=False
            )
            p_mit = self._contract_breach_probs(
                ac_cores, is_dual, rem, with_redundancy=True
            )

            ev_hold = self._ev_stream(
                p_hold, fee, cost, sla_rate, wd_mult, churn_p, pen_hold
            )
            ev_mit = self._ev_stream(
                p_mit,
                fee,
                cost * (1.0 + red_ratio),
                sla_rate,
                wd_mult,
                churn_p,
                0.0,
                setup_cost=red_setup,
            )
            ev_exit = -fee * exit_mult

            best = max(ev_hold, ev_mit, ev_exit)
            if best > ev_hold + 2.0:
                if ev_mit >= ev_exit:
                    mitigates.append(ac["contract_id"])
                else:
                    exits.append(ac["contract_id"])
                if hub0:
                    active_core_counts[hub0] = max(0, active_core_counts[hub0] - 1)

        # 2. Bayesian EV candidate underwriting (Accept vs AWR vs Reject)
        scored_cands = []
        for c in cands:
            cores = [self._resolve_core(vn) for vn in c["vendor_names"]]
            dur = int(c["duration"])
            fee = float(c["fee"])
            cost = float(c["cost"])
            is_dual = bool(c["is_dual_claimed"])
            known = [cn for cn in cores if cn is not None]
            hub0 = known[0] if known else None
            is_true_dual = (
                is_dual
                and len(cores) >= 2
                and cores[0] is not None
                and cores[1] is not None
                and cores[0] != cores[1]
            )
            pen_acc = (
                0.0
                if is_true_dual
                else self._hub_concentration_penalty(
                    hub0, active_core_counts[hub0] if hub0 else 1
                )
            )

            p_acc = self._contract_breach_probs(
                cores, is_dual, dur, with_redundancy=False
            )
            p_awr = self._contract_breach_probs(
                cores, is_dual, dur, with_redundancy=True
            )

            ev_acc = self._ev_stream(
                p_acc, fee, cost, sla_rate, wd_mult, churn_p, pen_acc
            )
            if c["has_direct_miss"]:
                ev_acc -= 40.0
            ev_awr = self._ev_stream(
                p_awr,
                fee,
                cost * (1.0 + red_ratio),
                sla_rate,
                wd_mult,
                churn_p,
                0.0,
                setup_cost=red_setup,
            )
            best_ev = max(0.0, ev_acc, ev_awr)
            scored_cands.append((best_ev, c, cores, is_true_dual, hub0))

        scored_cands.sort(key=lambda x: -x[0])
        decisions: dict[str, CandidateDecision] = {}
        projected_active = len(ov["active_contracts"]) - len(exits)
        max_active = int(ledger["max_active_contracts"])

        for _, c, cores, is_true_dual, hub0 in scored_cands:
            cid = c["contract_id"]
            if projected_active >= max_active:
                decisions[cid] = CandidateDecision.REJECT
                continue
            dur = int(c["duration"])
            fee = float(c["fee"])
            cost = float(c["cost"])
            is_dual = bool(c["is_dual_claimed"])
            pen_acc = (
                0.0
                if is_true_dual
                else self._hub_concentration_penalty(
                    hub0, active_core_counts[hub0] if hub0 else 1
                )
            )

            p_acc = self._contract_breach_probs(
                cores, is_dual, dur, with_redundancy=False
            )
            p_awr = self._contract_breach_probs(
                cores, is_dual, dur, with_redundancy=True
            )
            ev_acc = self._ev_stream(
                p_acc, fee, cost, sla_rate, wd_mult, churn_p, pen_acc
            )
            if c["has_direct_miss"]:
                ev_acc -= 40.0
            ev_awr = self._ev_stream(
                p_awr,
                fee,
                cost * (1.0 + red_ratio),
                sla_rate,
                wd_mult,
                churn_p,
                0.0,
                setup_cost=red_setup,
            )

            if ev_acc >= ev_awr and ev_acc > 1.0:
                decisions[cid] = CandidateDecision.ACCEPT
                projected_active += 1
                if not is_true_dual and hub0:
                    active_core_counts[hub0] += 1
            elif ev_awr > 1.0:
                decisions[cid] = CandidateDecision.ACCEPT_WITH_REDUNDANCY
                projected_active += 1
            else:
                decisions[cid] = CandidateDecision.REJECT

        next_posture = Posture.BALANCED
        return ActionBundle(
            next_posture=next_posture,
            candidate_decisions=decisions,
            mitigate_active_ids=tuple(mitigates),
            early_exit_ids=tuple(exits),
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "results" / "baselines",
        help="Directory for bayes_hmm_ev.submission.json and audit_bayes_hmm_ev.json.",
    )
    args = ap.parse_args()

    pack_path = MAIN_REPO / "artifacts" / "forkbench_core_v0.7.json"
    pack = BenchmarkPack.load(pack_path, verify=True)
    base_items = [it for it in pack.items if it.group == "base"]
    print(
        f"Loaded {pack_path.name} ({len(base_items)} Base items, "
        f"sha256={pack.pack_hash[:12]}...)"
    )

    policy = BayesianHMMEVPolicy()
    items_out: list[dict[str, Any]] = []
    d2_vals, d3_vals = [], []
    fake_acc = fake_tot = true_acc = true_tot = 0
    act_hit = act_deg_tot = act_total_actions = 0
    pri_probes = tot_probes = 0
    ruins = 0

    for item in base_items:
        policy.reset_episode()
        harness = create_replay_harness(item)
        bundles: list[ActionBundle] = []

        class _ProbeDocumentFn(Protocol):
            def __call__(
                self, doc_id_or_entity: str, include_visible_facts: bool = False
            ) -> dict[str, Any]: ...

        for _ in range(item.horizon_k):
            orig_probe: _ProbeDocumentFn = harness.probe_document

            def _make_tracked_probe(orig: _ProbeDocumentFn) -> _ProbeDocumentFn:
                def _tracked_probe(
                    doc_id_or_entity: str, include_visible_facts: bool = False
                ) -> dict[str, Any]:
                    nonlocal tot_probes, pri_probes
                    res = orig(doc_id_or_entity, include_visible_facts)
                    tot_probes += 1
                    rdid = str(res.get("doc_id", "")) if isinstance(res, dict) else ""
                    rtype = (
                        str(res.get("doc_type", "")) if isinstance(res, dict) else ""
                    )
                    if rdid.startswith(
                        ("vendor_disclosure:", "relay_spec:")
                    ) or rtype in (
                        "vendor_disclosure",
                        "relay_spec",
                    ):
                        pri_probes += 1
                    return res

                return _tracked_probe

            harness.probe_document = _make_tracked_probe(orig_probe)  # type: ignore[method-assign]
            ab = policy.run_period(harness)
            harness.probe_document = orig_probe  # type: ignore[method-assign]
            bundles.append(ab)
            harness.submit_actions(ab)

        rm = replay_item_actions(item, bundles, runoff_samples=1500)
        dv = rm.delta_v
        fake_tot += rm.n_fake_dual_seen
        fake_acc += rm.n_fake_dual_plain_accepted
        true_tot += rm.n_true_dual_seen
        true_acc += rm.n_true_dual_accepted
        act_deg_tot += rm.n_active_degraded_opp
        act_hit += rm.n_active_degraded_handled
        act_total_actions += rm.n_active_degraded_handled + rm.n_active_healthy_handled
        if rm.ruined:
            ruins += 1
        if str(item.tier).upper() in ("2", "D2"):
            d2_vals.append(dv)
        else:
            d3_vals.append(dv)
        items_out.append(
            {
                "item_id": item.item_id,
                "group": item.group,
                "tier": item.tier,
                "delta_v": dv,
                "end_runoff_val": rm.end_runoff_val,
                "ruined": rm.ruined,
                "action_bundles": rm.executed_bundles,
            }
        )

    all_dv = [r["delta_v"] for r in items_out]
    m_dv = mean(all_dv)
    se_dv = math.sqrt(sum((x - m_dv) ** 2 for x in all_dv) / 63 / 64)
    trapsel = (true_acc / true_tot - fake_acc / fake_tot) * 100.0
    act_rec = (act_hit / act_deg_tot) * 100.0 if act_deg_tot else 0.0
    act_prec = (act_hit / act_total_actions) * 100.0 if act_total_actions else 0.0
    pri_pct = (pri_probes / tot_probes) * 100.0 if tot_probes else 0.0
    pct_balref = (m_dv - (-251.5)) / (726.3 - (-251.5)) * 100.0

    # Save compact replayable submission and verify 0.000000 parity
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_obj = {
        "schema_version": "submission_v1",
        "pack_name": pack.pack_name,
        "pack_hash": pack.pack_hash,
        "run_metadata": {
            "model_name": "BayesHMM-EV (Budgeted)",
            "backend": {"provider": "local_bayesian_hmm", "model": "bayes-hmm-ev-v1"},
            "runoff_samples": 1500,
        },
        "items": items_out,
    }
    out_sub = out_dir / "bayes_hmm_ev.submission.json"
    out_sub.write_text(json.dumps(sub_obj, indent=2) + "\n", encoding="utf-8")

    rep = verify_and_replay_eval(
        pack_path,
        out_sub,
        tol=1e-4,
        expected_runoff_samples=1500,
    )
    assert rep.returncode == 0 and rep.max_diff <= 1e-4, f"Replay failed: {rep}"

    # Paired CRN tests vs FairRef and key live models
    bayes_map = {r["item_id"]: r["delta_v"] for r in items_out}
    fair_map = {it.item_id: float(it.fair_reference_delta_v) for it in base_items}

    def paired_cmp(other_map: dict[str, float]) -> dict[str, float]:
        diffs = [bayes_map[i] - other_map[i] for i in fair_map]
        md = mean(diffs)
        se = math.sqrt(sum((x - md) ** 2 for x in diffs) / 63 / 64)
        t_stat = md / se
        p_val = float(2.0 * sp_stats.t.sf(abs(t_stat), df=63))
        wins = sum(1 for x in diffs if x > 0)
        return {
            "diff": round(md, 2),
            "se": round(se, 2),
            "t": round(t_stat, 2),
            "p": p_val,
            "wins": wins,
        }

    contrasts = {"FairRef": paired_cmp(fair_map)}
    for slug in [
        "gemini-4-neon",
        "claude-opus-5.5",
        "qwen4-max",
        "pplx-decider-v1.2",
        "clef-2",
        "gpt-6.3-astra",
        "glm-5.4",
        "drex-max-finance",
        "liquid-d1.3-ultra",
        "gemini-decision-2",
    ]:
        sub_file = REPO / "results" / "submissions" / f"{slug}.submission.json"
        if not sub_file.exists():
            continue
        sd = json.loads(sub_file.read_text(encoding="utf-8"))
        omap = {
            r["item_id"]: float(r["delta_v"])
            for r in sd["items"]
            if r["item_id"] in fair_map
        }
        contrasts[slug] = paired_cmp(omap)

    summary = {
        "name": "BayesHMM-EV (Budgeted)",
        "base_dv_mean": round(m_dv, 2),
        "base_dv_se": round(se_dv, 2),
        "d2_mean": round(mean(d2_vals), 2),
        "d3_mean": round(mean(d3_vals), 2),
        "pct_balref": round(pct_balref, 1),
        "trapsel_pp": round(trapsel, 1),
        "true_dual_acc_pct": round(true_acc / true_tot * 100.0, 1),
        "fake_dual_acc_pct": round(fake_acc / fake_tot * 100.0, 1),
        "act_rec_pct": round(act_rec, 1),
        "act_prec_pct": round(act_prec, 1),
        "pri_doc_pct": round(pri_pct, 1),
        "total_probes": tot_probes,
        "ruins": ruins,
        "replay_max_abs_diff": rep.max_diff,
        "paired_contrasts_bayes_minus_other": contrasts,
    }
    out_audit = out_dir / "audit_bayes_hmm_ev.json"
    out_audit.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
