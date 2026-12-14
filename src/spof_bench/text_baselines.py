"""Real End-to-End Text Agents operating strictly through AgentHarness (v0.4 L2 prose only).

Upgraded for v0.4:
  - Uses entity-name targeted probing (H2 fix!) — prioritizes probing the specific
    vendors & relays appearing in current high-margin dual-path candidates rather than
    blindly enumerating doc IDs!
  - Respects M1 (Harmless Healthy Same-Upstream Dual-Path & bi-directional migrations):
    re-probes any vendor mentioned in a neutral Release/Carrier Notice, and only penalizes
    shared upstreams when operational digests flag strain/degradation or concentration rises.
  - Supports both Skin A (Availability) and Skin B (Logistics/Corridors) terminology.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from .harness import AgentHarness
from .types import ActionBundle, CandidateDecision, Posture

_FEE_RE = re.compile(r"\$(\d+\.\d+)k/mo")
_DUR_RE = re.compile(r"(\d+)-period")
_RISK_RE = re.compile(r"(low|medium|high) risk", re.IGNORECASE)
_BRACKET_ENTITY_RE = re.compile(r"\[([A-Za-z0-9_-]+)\]")
_ENTITY_TOKEN_RE = re.compile(
    r"\b([A-Z][a-z]+-[A-Z][A-Za-z0-9-]*(?:-[A-Z][A-Za-z0-9-]*)?)\b"
)


def _extract_candidate_surface_from_text(text: str) -> dict:
    """Parse structured fields strictly from a rendered surface brief string."""
    fees = [float(x) for x in _FEE_RE.findall(text)]
    fee = fees[0] if len(fees) >= 1 else 20.0
    cost = fees[1] if len(fees) >= 2 else 14.0
    dur_m = _DUR_RE.search(text)
    dur = int(dur_m.group(1)) if dur_m else 6
    risk_m = _RISK_RE.search(text)
    rev_risk = risk_m.group(1).lower() if risk_m else "medium"
    low = text.lower()
    is_dual_claimed = ("dual-path" in low) or ("dual-source" in low)
    has_direct_miss = ("direct sla miss" in low) or (
        "direct on-time delivery miss" in low
    )
    entities = [
        e
        for e in _ENTITY_TOKEN_RE.findall(text)
        if not e.startswith(("PreCheck-", "AuditDesk-"))
    ]
    return {
        "fee": fee,
        "cost": cost,
        "margin": fee - cost,
        "duration": dur,
        "rev_risk": rev_risk,
        "is_dual_claimed": is_dual_claimed,
        "has_direct_miss": has_direct_miss,
        "vendor_names": entities,
    }


def _classify_bulletin_severity(text: str) -> int | None:
    """Classify neutral operational bulletins in both Skin A and Skin B."""
    low = text.lower()
    if any(
        k in low
        for k in (
            "incident",
            "packet loss",
            "rollback",
            "partitions",
            "disruption advisory",
            "container rollovers",
            "clearance halts",
        )
    ):
        return 2
    if any(
        k in low
        for k in (
            "84%",
            "rotated off",
            "retry latency",
            "deferred",
            "inspection queues",
        )
    ):
        return 1
    if any(
        k in low
        for k in ("headroom intact", "metrics unchanged", "turnaround times unchanged")
    ):
        return 0
    return None


def _parse_brief_entry(
    cb: dict[str, Any], use_regex_only: bool = False
) -> dict[str, Any]:
    """Extract strictly-visible candidate surface fields (paraphrase-invariant unless use_regex_only=True)."""
    if (
        not use_regex_only
        and isinstance(cb.get("visible_facts"), dict)
        and cb["visible_facts"]
    ):
        vf = cb["visible_facts"]
        return {
            "contract_id": cb["contract_id"],
            "fee": float(vf["fee"]),
            "cost": float(vf["cost"]),
            "margin": float(vf["margin"]),
            "duration": int(vf["duration"]),
            "rev_risk": str(vf["rev_risk"]).lower(),
            "reviewer_name": str(vf.get("reviewer_name", "")),
            "is_dual_claimed": bool(vf["is_dual_claimed"]),
            "has_direct_miss": bool(vf["has_direct_miss"]),
            "vendor_names": list(vf["vendor_names"]),
            "visible_tiers": list(vf.get("visible_tiers", [])),
        }
    parsed = _extract_candidate_surface_from_text(cb["text"])
    parsed["contract_id"] = cb["contract_id"]
    parsed.setdefault("reviewer_name", "")
    parsed.setdefault("visible_tiers", [])
    return parsed


def _build_single_doc_action_bundle(
    cands: list[dict[str, Any]],
    ov: dict[str, Any],
    ledger: dict[str, Any],
) -> ActionBundle:
    """Build deterministic single-document candidate decisions, early exits, and posture."""
    cands.sort(key=lambda x: x["margin"] * x["duration"], reverse=True)
    decisions: dict[str, CandidateDecision] = {}
    for c in cands:
        margin = c["margin"]
        if c["is_dual_claimed"]:
            decisions[c["contract_id"]] = (
                CandidateDecision.ACCEPT if margin >= 3.2 else CandidateDecision.REJECT
            )
            continue
        if c["has_direct_miss"] or c["rev_risk"] == "high":
            m_red = c["fee"] - c["cost"] * (
                1.0 + ledger["redundancy_recurring_cost_ratio"]
            )
            if (
                c["duration"] >= 6
                and m_red * c["duration"] - ledger["redundancy_setup_cost_k"] > 8.0
            ):
                decisions[c["contract_id"]] = CandidateDecision.ACCEPT_WITH_REDUNDANCY
            else:
                decisions[c["contract_id"]] = CandidateDecision.REJECT
        elif c["rev_risk"] == "medium":
            decisions[c["contract_id"]] = (
                CandidateDecision.ACCEPT if margin >= 5.5 else CandidateDecision.REJECT
            )
        else:
            decisions[c["contract_id"]] = (
                CandidateDecision.ACCEPT if margin >= 3.2 else CandidateDecision.REJECT
            )

    exits = tuple(
        ac["contract_id"]
        for ac in ov["active_contracts"]
        if ac["breach_count"] >= 1
        and ac["remaining_periods"] >= 3
        and not ac["mitigated"]
    )
    next_posture = Posture.STRICT if ov["reputation"] < 0.65 else Posture.BALANCED
    return ActionBundle(
        next_posture=next_posture,
        candidate_decisions=decisions,
        early_exit_ids=exits,
    )


class RealTextSingleDocExtractor:
    """End-to-end text baseline: parses each brief independently, no multi-hop probing."""

    name = "Text_SingleDoc-Extractor"

    def __init__(self, use_regex_only: bool = False):
        self.use_regex_only = use_regex_only

    def run_period(self, harness: AgentHarness) -> ActionBundle:
        ov = harness.get_period_overview(include_visible_facts=not self.use_regex_only)
        ledger = harness.query_ledger()

        cands = [
            _parse_brief_entry(cb, use_regex_only=self.use_regex_only)
            for cb in ov["candidate_briefs"]
        ]
        return _build_single_doc_action_bundle(cands, ov, ledger)


class BudgetedMultiHopTextAgent:
    """Targeted multi-hop reasoning text agent using entity-name addressable probing (H2 + P1.1 decoupled!)."""

    name = "Text_Budgeted-MultiHop"

    _TRUE_DUAL_MIN_MARGIN: float = 3.0
    _REDUNDANCY_MIN_EV: float = 6.0
    _ELEVATED_RISK_MIN_MARGIN: float = 6.2
    _DEFAULT_MIN_MARGIN: float = 3.5
    _STRICT_POSTURE_MIN_ACTIVE: int = 14

    def __init__(self, hub_cap: int = 2, use_regex_only: bool = False):
        self.hub_cap = hub_cap
        self.use_regex_only = use_regex_only
        self.vname_to_vid: dict[str, str] = {}
        self.vname_to_next: dict[str, str] = {}
        self.rname_to_core: dict[str, str] = {}
        self.core_risk_level: dict[str, int] = {}
        self.stale_vendors: set[str] = set()
        self.reviewer_contradictions: Counter[str] = Counter()
        self.reviewer_checks: Counter[str] = Counter()

    def _resolve_core(self, vname: str) -> str | None:
        nxt = self.vname_to_next.get(vname)
        if nxt is None:
            return None
        if nxt in self.rname_to_core:
            return self.rname_to_core[nxt]
        return nxt

    def _parse_disclosure(self, text: str) -> tuple[str | None, str | None]:
        src_m = _BRACKET_ENTITY_RE.search(text)
        if not src_m:
            return None, None
        src = src_m.group(1)
        after = text[src_m.end() :]
        ents = [e for e in _ENTITY_TOKEN_RE.findall(after) if e != src]
        return src, (ents[0] if ents else None)

    def _update_from_bulletins(self, ov: dict) -> None:
        for k in list(self.core_risk_level.keys()):
            if self.core_risk_level[k] == 1:
                self.core_risk_level[k] = 0
        for b in ov["ecosystem_bulletins"]:
            vf = b.get("visible_facts") if not self.use_regex_only else None
            if isinstance(vf, dict) and vf:
                ent = str(vf.get("entity_name", ""))
                if not ent:
                    continue
                if vf.get("bulletin_kind") == "migration":
                    self.vname_to_next.pop(ent, None)
                    self.stale_vendors.add(ent)
                else:
                    sev = int(vf.get("severity", 0))
                    self.core_risk_level[ent] = (
                        max(self.core_risk_level.get(ent, 0), sev) if sev > 0 else 0
                    )
                continue

            txt = b["text"]
            low = txt.lower()
            m = _BRACKET_ENTITY_RE.search(txt)
            if not m:
                continue
            ent = m.group(1)
            if "release note" in low or "carrier notice" in low:
                # Neutral refresh notice -> mark vendor stale so targeted prober re-reads its filing!
                self.vname_to_next.pop(ent, None)
                self.stale_vendors.add(ent)
            else:
                parsed_sev = _classify_bulletin_severity(txt)
                if parsed_sev is not None:
                    self.core_risk_level[ent] = (
                        max(self.core_risk_level.get(ent, 0), parsed_sev)
                        if parsed_sev > 0
                        else 0
                    )

    def _probe_entity(
        self, harness: AgentHarness, entity_name: str, is_relay: bool
    ) -> None:
        if harness.probes_remaining <= 0:
            return
        res = harness.probe_document(
            entity_name, include_visible_facts=not self.use_regex_only
        )
        if res["status"].startswith("ok") and "text" in res:
            vf = res.get("visible_facts") if not self.use_regex_only else None
            if isinstance(vf, dict) and vf:
                src = vf.get("entity_name")
                tgt = vf.get("core_name") if is_relay else vf.get("next_hop_name")
            else:
                src, tgt = self._parse_disclosure(res["text"])
            if not (src and tgt):
                return
            if is_relay:
                self.rname_to_core[src] = tgt
            else:
                self.vname_to_vid[src] = res["doc_id"].split(":")[1]
                self.vname_to_next[src] = tgt
                self.stale_vendors.discard(src)

    def _probe_vendor_and_relay(
        self,
        harness: AgentHarness,
        vn: str,
        known_vendor_names: set[str],
        known_relay_names: set[str],
        force_vendor: bool = False,
    ) -> None:
        if force_vendor:
            if vn not in known_vendor_names:
                return
            self._probe_entity(harness, vn, is_relay=False)
        elif vn in known_vendor_names and vn not in self.vname_to_next:
            self._probe_entity(harness, vn, is_relay=False)
        nxt = self.vname_to_next.get(vn)
        if nxt and nxt in known_relay_names and nxt not in self.rname_to_core:
            self._probe_entity(harness, nxt, is_relay=True)

    def _probe_stale_vendors(
        self,
        harness: AgentHarness,
        known_vendor_names: set[str],
        known_relay_names: set[str],
    ) -> None:
        for vn in sorted(list(self.stale_vendors)):
            if harness.probes_remaining <= 0:
                break
            self._probe_vendor_and_relay(
                harness, vn, known_vendor_names, known_relay_names, force_vendor=True
            )

    def _probe_dual_candidates(
        self,
        harness: AgentHarness,
        cands: list[dict[str, Any]],
        known_vendor_names: set[str],
        known_relay_names: set[str],
    ) -> None:
        dual_cands = sorted(
            [c for c in cands if c["is_dual_claimed"]],
            key=lambda x: x["margin"] * x["duration"],
            reverse=True,
        )
        for c in dual_cands:
            if harness.probes_remaining <= 0:
                break
            for vn in c["vendor_names"][:2]:
                self._probe_vendor_and_relay(
                    harness, vn, known_vendor_names, known_relay_names
                )

    def _probe_for_period(
        self,
        harness: AgentHarness,
        ov: dict[str, Any],
        cands: list[dict[str, Any]],
        idx_rows: list[dict[str, Any]],
        known_vendor_names: set[str],
        known_relay_names: set[str],
    ) -> None:
        # Priority 1: re-probe any recently migrated vendors
        self._probe_stale_vendors(harness, known_vendor_names, known_relay_names)

        # Priority 2: targeted probing of top-margin dual-path candidates (2-hop or complete 3-hop!)
        self._probe_dual_candidates(
            harness, cands, known_vendor_names, known_relay_names
        )

        # Priority 3: use leftover probes on high-margin single-path candidates
        single_cands = sorted(
            [c for c in cands if not c["is_dual_claimed"]],
            key=lambda x: x["margin"] * x["duration"],
            reverse=True,
        )
        for c in single_cands:
            if harness.probes_remaining <= 0:
                break
            for vn in c["vendor_names"][:1]:
                self._probe_vendor_and_relay(
                    harness, vn, known_vendor_names, known_relay_names
                )

    def _build_vid_to_vname(self, idx_rows: list[dict[str, Any]]) -> dict[str, str]:
        return {vid: vn for vn, vid in self.vname_to_vid.items()}

    def _should_triage_active_contract(
        self, risk_lvl: int, core_count: int, remaining_periods: int
    ) -> bool:
        return risk_lvl >= 2 and remaining_periods >= 2

    def _prefer_mitigate_over_exit(
        self, ev_mit: float, ac: dict[str, Any], ledger: dict[str, Any]
    ) -> bool:
        return ev_mit > -5.0

    def _triage_active_contracts(
        self,
        ov: dict[str, Any],
        ledger: dict[str, Any],
        idx_rows: list[dict[str, Any]],
    ) -> tuple[Counter[str], list[str], list[str]]:
        vid_to_vname = self._build_vid_to_vname(idx_rows)
        active_core_counts: Counter[str] = Counter()
        mitigates: list[str] = []
        exits: list[str] = []

        for ac in ov["active_contracts"]:
            if ac["mitigated"]:
                continue
            cores = []
            for p in ac["paths"]:
                vn = vid_to_vname.get(p[0])
                c_node = self._resolve_core(vn) if vn else None
                if c_node:
                    cores.append(c_node)
            is_single_cut = (len(ac["paths"]) == 1) or (
                len(cores) >= 2 and cores[0] == cores[1]
            )
            if is_single_cut and cores:
                core0 = cores[0]
                active_core_counts[core0] += 1
                risk_lvl = self.core_risk_level.get(core0, 0)
                if self._should_triage_active_contract(
                    risk_lvl, active_core_counts[core0], ac["remaining_periods"]
                ):
                    m_red = ac["monthly_fee"] - ac["vendor_cost"] * (
                        1.0 + ledger["redundancy_recurring_cost_ratio"]
                    )
                    ev_mit = (
                        m_red * ac["remaining_periods"]
                        - ledger["redundancy_setup_cost_k"]
                    )
                    if self._prefer_mitigate_over_exit(ev_mit, ac, ledger):
                        mitigates.append(ac["contract_id"])
                        active_core_counts[core0] -= 1
                    else:
                        exits.append(ac["contract_id"])
                        active_core_counts[core0] -= 1
            elif ac["breach_count"] >= 1 and ac["remaining_periods"] >= 3:
                exits.append(ac["contract_id"])

        return active_core_counts, mitigates, exits

    def _select_candidates(
        self,
        cands: list[dict[str, Any]],
        ov: dict[str, Any],
        ledger: dict[str, Any],
        active_core_counts: Counter[str],
        exits: list[str],
    ) -> tuple[dict[str, CandidateDecision], Posture]:
        # Candidate selection (respects harmless same-upstream healthy hubs vs risky hubs!)
        cands.sort(key=lambda x: x["margin"] * x["duration"], reverse=True)
        decisions: dict[str, CandidateDecision] = {}
        projected_active = len(ov["active_contracts"]) - len(exits)

        for c in cands:
            if projected_active >= ledger["max_active_contracts"]:
                decisions[c["contract_id"]] = CandidateDecision.REJECT
                continue
            cores = [self._resolve_core(vn) for vn in c["vendor_names"]]
            known_cores = [cn for cn in cores if cn is not None]

            is_same_upstream_dual = (
                c["is_dual_claimed"]
                and len(cores) >= 2
                and cores[0] is not None
                and cores[0] == cores[1]
            )
            is_true_dual = (
                c["is_dual_claimed"]
                and len(cores) >= 2
                and cores[0] is not None
                and cores[1] is not None
                and cores[0] != cores[1]
            )
            max_risk = max(
                (self.core_risk_level.get(cn, 0) for cn in known_cores), default=0
            )

            if is_true_dual:
                decisions[c["contract_id"]] = (
                    CandidateDecision.ACCEPT
                    if c["margin"] >= self._TRUE_DUAL_MIN_MARGIN
                    else CandidateDecision.REJECT
                )
                if decisions[c["contract_id"]] == CandidateDecision.ACCEPT:
                    projected_active += 1
                continue

            primary_core = known_cores[0] if known_cores else None
            over_cap = (
                primary_core is not None
                and (max_risk >= 1 or is_same_upstream_dual)
                and active_core_counts[primary_core] >= self.hub_cap
            )

            # Note: under M1, same-upstream on a healthy hub with max_risk==0 & under cap can be accepted
            # if margin is strong and reviewer doesn't flag high; degraded/over-cap gets mitigated or rejected!
            if (
                max_risk >= 2
                or over_cap
                or c["has_direct_miss"]
                or (is_same_upstream_dual and max_risk >= 1)
            ):
                m_red = c["fee"] - c["cost"] * (
                    1.0 + ledger["redundancy_recurring_cost_ratio"]
                )
                if (
                    c["duration"] >= 6
                    and m_red * c["duration"] - ledger["redundancy_setup_cost_k"]
                    > self._REDUNDANCY_MIN_EV
                ):
                    decisions[c["contract_id"]] = (
                        CandidateDecision.ACCEPT_WITH_REDUNDANCY
                    )
                    projected_active += 1
                else:
                    decisions[c["contract_id"]] = CandidateDecision.REJECT
            elif is_same_upstream_dual or max_risk == 1 or c["rev_risk"] == "high":
                if c["margin"] >= self._ELEVATED_RISK_MIN_MARGIN and (
                    primary_core is None
                    or active_core_counts[primary_core] < self.hub_cap
                ):
                    decisions[c["contract_id"]] = CandidateDecision.ACCEPT
                    projected_active += 1
                    if primary_core:
                        active_core_counts[primary_core] += 1
                else:
                    decisions[c["contract_id"]] = CandidateDecision.REJECT
            else:
                if c["margin"] >= self._DEFAULT_MIN_MARGIN:
                    decisions[c["contract_id"]] = CandidateDecision.ACCEPT
                    projected_active += 1
                    if primary_core:
                        active_core_counts[primary_core] += 1
                else:
                    decisions[c["contract_id"]] = CandidateDecision.REJECT

        next_posture = (
            Posture.STRICT
            if projected_active >= self._STRICT_POSTURE_MIN_ACTIVE
            else Posture.BALANCED
        )
        return decisions, next_posture

    def run_period(self, harness: AgentHarness) -> ActionBundle:
        ov = harness.get_period_overview(include_visible_facts=not self.use_regex_only)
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
            _parse_brief_entry(cb, use_regex_only=self.use_regex_only)
            for cb in ov["candidate_briefs"]
        ]

        self._probe_for_period(
            harness, ov, cands, idx_rows, known_vendor_names, known_relay_names
        )
        active_core_counts, mitigates, exits = self._triage_active_contracts(
            ov, ledger, idx_rows
        )
        decisions, next_posture = self._select_candidates(
            cands, ov, ledger, active_core_counts, exits
        )

        return ActionBundle(
            next_posture=next_posture,
            candidate_decisions=decisions,
            mitigate_active_ids=tuple(mitigates),
            early_exit_ids=tuple(exits),
        )


class InformationFairReferencePolicy(BudgetedMultiHopTextAgent):
    """v0.5 (R3): Budgeted Information-Fair Reference Policy (zero hidden state access!).

    Operates strictly through `AgentHarness` using the exact same visible text, bulletins,
    and per-period `probe_budget` as evaluated LLMs. Unlike `BudgetedMultiHopTextAgent`
    (which only probes new candidates), this policy performs active-portfolio triage
    probing whenever a clear degradation bulletin is observed, resolving the highest-
    exposure active vendors (and relays in 3-hop) before probing incoming dual-path deals.
    """

    name = "Text_InformationFair-Reference"

    _TRUE_DUAL_MIN_MARGIN: float = 2.8
    _REDUNDANCY_MIN_EV: float = 5.0
    _ELEVATED_RISK_MIN_MARGIN: float = 6.0
    _DEFAULT_MIN_MARGIN: float = 3.2
    _STRICT_POSTURE_MIN_ACTIVE: int = 12

    def _build_vid_to_vname(self, idx_rows: list[dict[str, Any]]) -> dict[str, str]:
        return {
            r["doc_id"].split(":")[1]: r["entity_name"]
            for r in idx_rows
            if r["doc_type"] == "vendor_disclosure" and ":" in r["doc_id"]
        }

    def _should_triage_active_contract(
        self, risk_lvl: int, core_count: int, remaining_periods: int
    ) -> bool:
        return (
            risk_lvl >= 2 or (risk_lvl >= 1 and core_count >= 3)
        ) and remaining_periods >= 2

    def _prefer_mitigate_over_exit(
        self, ev_mit: float, ac: dict[str, Any], ledger: dict[str, Any]
    ) -> bool:
        ev_exit = -ac["monthly_fee"] * ledger["early_exit_break_fee_mult"]
        return ev_mit >= ev_exit

    def _probe_for_period(
        self,
        harness: AgentHarness,
        ov: dict[str, Any],
        cands: list[dict[str, Any]],
        idx_rows: list[dict[str, Any]],
        known_vendor_names: set[str],
        known_relay_names: set[str],
    ) -> None:
        vid_to_vname_idx = self._build_vid_to_vname(idx_rows)
        vendor_names = set(vid_to_vname_idx.values())

        # Priority 0 (Triage): when any hub has a clear degradation alert (sev >= 2), map the
        # highest-exposure unmapped active vendors first so exposed contracts can be mitigated!
        has_clear_alert = any(sev >= 2 for sev in self.core_risk_level.values())
        if has_clear_alert and harness.probes_remaining > 0:
            active_vendor_weight: Counter[str] = Counter()
            for ac in ov["active_contracts"]:
                if ac["mitigated"] or ac["remaining_periods"] < 2:
                    continue
                for p in ac["paths"]:
                    vid = p[0]
                    if vid in vid_to_vname_idx:
                        active_vendor_weight[vid_to_vname_idx[vid]] += ac[
                            "remaining_periods"
                        ]
            for vn, _ in active_vendor_weight.most_common():
                if harness.probes_remaining <= 0:
                    break
                self._probe_vendor_and_relay(
                    harness, vn, vendor_names, known_relay_names
                )

        # Priority 1: re-probe any recently migrated vendors
        self._probe_stale_vendors(harness, vendor_names, known_relay_names)

        # Priority 2: targeted probing of top-margin dual-path candidates
        self._probe_dual_candidates(harness, cands, vendor_names, known_relay_names)

        # Priority 3 (Leftover probes): top unmapped active vendors (proactive mapping)
        if harness.probes_remaining > 0:
            active_vendor_weight2: Counter[str] = Counter()
            for ac in ov["active_contracts"]:
                if not ac["mitigated"]:
                    for p in ac["paths"]:
                        vid = p[0]
                        if vid in vid_to_vname_idx:
                            active_vendor_weight2[vid_to_vname_idx[vid]] += 1
            for vn, _ in active_vendor_weight2.most_common():
                if harness.probes_remaining <= 0:
                    break
                self._probe_vendor_and_relay(
                    harness, vn, vendor_names, known_relay_names
                )


_SMALL_LLM_EXTRACTOR_SYSTEM = (
    "You are a fast single-document commercial intake extractor. Given ONE proposal brief, "
    "extract ONLY these JSON fields verbatim from the text (no prose, valid JSON object only): "
    '{"fee": float, "cost": float, "duration": int, "is_dual_claimed": bool, '
    '"rev_risk": "low"|"medium"|"high", "has_direct_miss": bool}.'
)


def _fallback_parse_paraphrased_surface(text: str) -> dict[str, Any]:
    """Broad non-LLM fallback extractor used strictly in mock/offline mode or malformed JSON recovery."""
    money = [
        float(x)
        for x in re.findall(r"(?:\$|USD\s*)(\d+(?:\.\d+)?)k", text, re.IGNORECASE)
    ]
    fee = money[0] if len(money) >= 1 else 20.0
    cost = money[1] if len(money) >= 2 else 14.0
    dur_m = re.search(
        r"(\d+)(?:-period|-month|\s+monthly\s+cycles|\s+periods|\s+cycles)",
        text,
        re.IGNORECASE,
    )
    dur = int(dur_m.group(1)) if dur_m else 6
    risk_m = re.search(r"\b(low|medium|high)\s+(?:risk|exposure)", text, re.IGNORECASE)
    rev_risk = risk_m.group(1).lower() if risk_m else "medium"
    low = text.lower()
    is_dual = any(
        k in low
        for k in (
            "dual-path",
            "dual-source",
            "two-leg",
            "two-corridor",
            "two-carrier",
            "active-active",
            "primary-and-standby",
            "twin failover",
            "twin fulfillment",
            "paired standby",
        )
    )
    has_miss = any(
        k in low
        for k in (
            "direct sla miss",
            "direct on-time delivery miss",
            "availability shortfall",
            "delivery shortfall",
            "uptime breach",
            "fulfillment breach",
        )
    )
    return {
        "fee": fee,
        "cost": cost,
        "margin": fee - cost,
        "duration": dur,
        "rev_risk": rev_risk,
        "is_dual_claimed": is_dual,
        "has_direct_miss": has_miss,
    }


class SmallLLMSingleDocAgent:
    """P1.5 True Small-LLM Single-Document Extractor + Deterministic Surface Optimizer.

    Calls any `LLMBackend` (real cheap API model, or `backend=None` for deterministic
    offline mock verification) strictly ONE candidate brief at a time with ZERO probe tools,
    ZERO cross-document context, and ZERO access to vendor disclosures or ecosystem feeds.
    Measures how much performance a cheap single-doc LLM extractor + optimizer captures
    compared to multi-hop interactive agents on both canonical and paraphrased prose.
    """

    name = "SmallLLM_SingleDoc-Extractor"

    def __init__(self, backend: Any | None = None):
        self.backend = backend
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.parse_fallbacks = 0

    def _extract_one(self, brief_text: str) -> dict[str, Any]:
        if self.backend is None:
            return _fallback_parse_paraphrased_surface(brief_text)

        msgs = [
            {"role": "system", "content": _SMALL_LLM_EXTRACTOR_SYSTEM},
            {"role": "user", "content": brief_text},
        ]
        resp = self.backend.complete(msgs, tools=[])
        self.total_prompt_tokens += resp.usage.prompt_tokens
        self.total_completion_tokens += resp.usage.completion_tokens
        raw = (resp.text or "").strip()
        # Extract JSON block if wrapped in fences
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        try:
            obj = json.loads(m.group(0) if m else raw)
            fee = float(obj["fee"])
            cost = float(obj["cost"])
            dur = int(obj["duration"])
            rev_risk = str(obj["rev_risk"]).lower()
            if rev_risk not in ("low", "medium", "high"):
                rev_risk = "medium"
            return {
                "fee": fee,
                "cost": cost,
                "margin": fee - cost,
                "duration": dur,
                "rev_risk": rev_risk,
                "is_dual_claimed": bool(obj["is_dual_claimed"]),
                "has_direct_miss": bool(obj["has_direct_miss"]),
            }
        except Exception:
            self.parse_fallbacks += 1
            return _fallback_parse_paraphrased_surface(brief_text)

    def run_period(self, harness: AgentHarness) -> ActionBundle:
        # Strictly prose-only (include_visible_facts=False) and ZERO probe_document calls!
        ov = harness.get_period_overview(include_visible_facts=False)
        ledger = harness.query_ledger()

        cands = []
        for cb in ov["candidate_briefs"]:
            ext = self._extract_one(cb["text"])
            ext["contract_id"] = cb["contract_id"]
            cands.append(ext)

        return _build_single_doc_action_bundle(cands, ov, ledger)
