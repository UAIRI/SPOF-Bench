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

_MONEY_RE = re.compile(r"(?:\$|USD\s*)(\d+(?:\.\d+)?)k", re.IGNORECASE)
_DUR_RE = re.compile(
    r"\b(\d+)(?:-period|-month|\s+monthly\s+cycles|\s+periods|\s+cycles)\b",
    re.IGNORECASE,
)
_RISK_RE = re.compile(r"\b(low|medium|high)\s+(?:risk|exposure)\b", re.IGNORECASE)
_REVIEWER_RE = re.compile(r"\b((?:PreCheck|AuditDesk)-[A-Za-z0-9]+)\b")
_BRACKET_ENTITY_RE = re.compile(r"\[([A-Za-z0-9_-]+)\]")
_ENTITY_TOKEN_RE = re.compile(
    r"\b([A-Z][a-z]+-[A-Z][A-Za-z0-9-]*(?:-[A-Z][A-Za-z0-9-]*)?)\b"
)
_VENDOR_TIER_RE = re.compile(
    r"\b([A-Z][a-z]+-[A-Z][A-Za-z0-9-]*(?:-[A-Z][A-Za-z0-9-]*)?)\s*\((tier[12])\)"
)
_MEMO_CONTRACT_RE = re.compile(
    r"(?:\[(C[A-Za-z0-9_-]+)\]|\bon\s+(C[A-Za-z0-9_-]+)\s*:)"
)
_MEMO_RELAY_RE = re.compile(
    r"(?:Primary partner|Lead operator)\s+"
    r"([A-Z][a-z]+-[A-Z][A-Za-z0-9-]*(?:-[A-Z][A-Za-z0-9-]*)?)\s+"
    r"(?:currently hands off via|routes via)\s+"
    r"([A-Z][a-z]+-[A-Z][A-Za-z0-9-]*(?:-[A-Z][A-Za-z0-9-]*)?)"
)
_MEMO_TIER_RE = re.compile(r"\((?:primary|lead tier)\s+(tier[12])\)", re.IGNORECASE)

_NON_ENTITY_HYPHEN_TOKENS = frozenset({"Sub-Processor", "Cross-Dock"})

_DUAL_CLAIM_PHRASES = (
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

_DIRECT_MISS_PHRASES = (
    "direct sla miss",
    "direct on-time delivery miss",
    "availability shortfall",
    "delivery shortfall",
    "uptime breach",
    "fulfillment breach",
)

_MIGRATION_PHRASES = (
    "release note",
    "carrier notice",
    "upstream topology update",
    "lane reassignment update",
    "change bulletin",
    "routing refresh",
    "updated its upstream",
    "revised its upstream",
    "updated its subcontracted",
    "revised its subcontracted",
    "provider switch",
    "terminal switch",
    "updated its external",
)

_BULLETIN_BENIGN_PHRASES = (
    "headroom intact",
    "metrics unchanged",
    "turnaround times unchanged",
    "normal operating bands",
    "finished cleanly",
    "steady baseline",
    "no structural revisions",
    "no route revisions",
    "completed without incident",
    "inside standard targets",
    "showed zero anomalies",
    "ahead of deadline",
)

_BULLETIN_CLEAR_PHRASES = (
    "incident notice",
    "incident triage",
    "packet loss",
    "rollback",
    "transient partitions",
    "disruption advisory",
    "disruption alert",
    "container rollovers",
    "clearance halts",
    "service blackouts",
    "dropped connections",
    "emergency freeze",
    "outage bulletin",
    "availability degradation",
    "broken failover",
    "severely impaired",
    "critical service advisory",
    "critical corridor advisory",
    "sustained request failures",
    "cluster blackouts",
    "reliability alert",
    "acute downtime spikes",
    "unplanned core fault",
    "elevated outage exposure",
    "cargo stranding",
    "missed sailings",
    "emergency intake limits",
    "berth stoppages",
    "broken transfer schedules",
    "loading cancellations",
    "dockside closures",
    "heavily constrained",
    "acute delivery failures",
    "unplanned port bottleneck",
    "elevated delay exposure",
    "recovery capacity remains constrained",
    "yard capacity remains constrained",
)

_BULLETIN_SUBTLE_PHRASES = (
    "crossed 84%",
    "84%",
    "rotated off",
    "retry latency",
    "deferred firmware",
    "deferred gate",
    "inspection queues",
    "tight reserve margins",
    "tight yard space",
    "engineering leads departed",
    "operations leads departed",
    "slipped into the following quarter",
    "growing tail response times",
    "growing gate wait times",
    "pushed back pending",
    "close to ceiling thresholds",
    "milestones were postponed",
    "rising queueing delays",
    "rising customs backlogs",
    "postponement of planned",
)

_NOTEBOOK_HEADER = "[FAIRREF_NB_V1]"


def _extract_entity_tokens(text: str, *, include_reviewers: bool = False) -> list[str]:
    """Extract ordered, deduplicated fictional entity tokens from prose."""
    out: list[str] = []
    seen: set[str] = set()
    for tok in _ENTITY_TOKEN_RE.findall(text):
        if tok in _NON_ENTITY_HYPHEN_TOKENS:
            continue
        if not include_reviewers and tok.startswith(("PreCheck-", "AuditDesk-")):
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _extract_candidate_surface_from_text(text: str) -> dict[str, Any]:
    """Parse structured fields strictly from canonical or paraphrased Skin A/B surface brief prose."""
    money = [float(x) for x in _MONEY_RE.findall(text)]
    fee = money[0] if len(money) >= 1 else 20.0
    cost = money[1] if len(money) >= 2 else 14.0
    dur_m = _DUR_RE.search(text)
    dur = int(dur_m.group(1)) if dur_m else 6
    risk_m = _RISK_RE.search(text)
    rev_risk = risk_m.group(1).lower() if risk_m else "medium"
    rev_m = _REVIEWER_RE.search(text)
    reviewer_name = rev_m.group(1) if rev_m else ""
    low = text.lower()
    is_dual_claimed = any(k in low for k in _DUAL_CLAIM_PHRASES)
    has_direct_miss = any(k in low for k in _DIRECT_MISS_PHRASES)

    vendor_names: list[str] = []
    visible_tiers: list[str] = []
    for vn, tier in _VENDOR_TIER_RE.findall(text):
        if vn in _NON_ENTITY_HYPHEN_TOKENS or vn.startswith(
            ("PreCheck-", "AuditDesk-")
        ):
            continue
        if vn not in vendor_names:
            vendor_names.append(vn)
            visible_tiers.append(tier.lower())

    if not vendor_names:
        vendor_names = _extract_entity_tokens(text)

    return {
        "fee": fee,
        "cost": cost,
        "margin": round(fee - cost, 2),
        "duration": dur,
        "rev_risk": rev_risk,
        "reviewer_name": reviewer_name,
        "is_dual_claimed": is_dual_claimed,
        "has_direct_miss": has_direct_miss,
        "vendor_names": vendor_names,
        "visible_tiers": visible_tiers,
    }


def _classify_bulletin_severity(text: str) -> int | None:
    """Classify canonical and paraphrased operational bulletins in both Skin A and Skin B."""
    low = text.lower()
    # Check benign phrases first so "completed without incident" never false-matches severity 2.
    if any(k in low for k in _BULLETIN_BENIGN_PHRASES):
        return 0
    if any(k in low for k in _BULLETIN_CLEAR_PHRASES):
        return 2
    if any(k in low for k in _BULLETIN_SUBTLE_PHRASES):
        return 1
    return None


def _parse_bulletin_from_text(text: str) -> dict[str, Any]:
    """Parse canonical or paraphrased Skin A/B operational bulletins and migration notices."""
    low = text.lower()
    bracket_m = _BRACKET_ENTITY_RE.search(text)
    if bracket_m:
        entity_name = bracket_m.group(1)
    else:
        ents = _extract_entity_tokens(text)
        entity_name = ents[0] if ents else ""

    if any(k in low for k in _MIGRATION_PHRASES):
        return {
            "bulletin_kind": "migration",
            "entity_name": entity_name,
            "severity": None,
        }
    return {
        "bulletin_kind": "degradation",
        "entity_name": entity_name,
        "severity": _classify_bulletin_severity(text),
    }


def _parse_disclosure_from_text(
    text: str, entity_name: str | None = None
) -> tuple[str | None, str | None]:
    """Parse (source_entity, target_entity) from canonical or paraphrased disclosures and relay specs."""
    src_m = _BRACKET_ENTITY_RE.search(text)
    if src_m:
        src = src_m.group(1)
        after = text[src_m.end() :]
        ents = [e for e in _extract_entity_tokens(after) if e != src]
        return src, (ents[0] if ents else None)

    ents = _extract_entity_tokens(text)
    if entity_name and entity_name in ents:
        others = [e for e in ents if e != entity_name]
        return entity_name, (others[0] if others else None)
    if len(ents) >= 2:
        return ents[0], ents[1]
    if len(ents) == 1:
        return ents[0], None
    return None, None


def _parse_reviewer_memo_from_text(text: str) -> dict[str, Any]:
    """Parse canonical or paraphrased Skin A/B reviewer screening worksheets strictly from prose."""
    rev_m = _REVIEWER_RE.search(text)
    reviewer_name = rev_m.group(1) if rev_m else ""

    cid_m = _MEMO_CONTRACT_RE.search(text)
    contract_id = (cid_m.group(1) or cid_m.group(2)) if cid_m else ""

    relay_m = _MEMO_RELAY_RE.search(text)
    claimed_relay: str | None = None
    primary_vendor = ""
    if relay_m:
        primary_vendor = relay_m.group(1)
        claimed_relay = relay_m.group(2)
    else:
        ents = _extract_entity_tokens(text)
        primary_vendor = ents[0] if ents else ""

    tier_m = _MEMO_TIER_RE.search(text)
    claimed_tier: str | None = tier_m.group(1).lower() if tier_m else None

    low = text.lower()
    claims_baseline_feed: bool | None = None
    if "baseline operating conditions" in low or "steady baseline conditions" in low:
        claims_baseline_feed = True
    elif "active operational notices" in low or "active advisories" in low:
        claims_baseline_feed = False

    risk_m = _RISK_RE.search(text)
    reported_risk = risk_m.group(1).lower() if risk_m else ""

    return {
        "contract_id": contract_id,
        "reviewer_name": reviewer_name,
        "primary_vendor": primary_vendor,
        "claimed_relay": claimed_relay,
        "claimed_tier": claimed_tier,
        "claims_baseline_feed": claims_baseline_feed,
        "reported_risk": reported_risk,
    }


def _parse_brief_entry(
    cb: dict[str, Any], use_regex_only: bool = True
) -> dict[str, Any]:
    """Extract strictly-visible candidate surface fields from prose (or visible_facts if explicitly opted in)."""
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

    def __init__(self, use_regex_only: bool = True):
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
    """Targeted multi-hop reasoning text agent using entity-name addressable probing & rolling notebook."""

    name = "Text_Budgeted-MultiHop"

    _TRUE_DUAL_MIN_MARGIN: float = 3.0
    _REDUNDANCY_MIN_EV: float = 6.0
    _ELEVATED_RISK_MIN_MARGIN: float = 6.2
    _DEFAULT_MIN_MARGIN: float = 3.5
    _STRICT_POSTURE_MIN_ACTIVE: int = 14
    _MAX_REVIEWER_PROBES_PER_PERIOD: int = 2
    _REVIEWER_TARGET_CHECKS: int = 3

    def __init__(self, hub_cap: int = 2, use_regex_only: bool = True):
        self.hub_cap = hub_cap
        self.use_regex_only = use_regex_only
        self.vname_to_vid: dict[str, str] = {}
        self.vname_to_next: dict[str, str] = {}
        self.rname_to_core: dict[str, str] = {}
        self.core_risk_level: dict[str, int] = {}
        self.stale_vendors: set[str] = set()
        self.reviewer_contradictions: Counter[str] = Counter()
        self.reviewer_checks: Counter[str] = Counter()
        self._period_bulletin_severity: dict[str, int] = {}

    def _reset_ephemeral_and_persistent_state(self) -> None:
        self.vname_to_vid = {}
        self.vname_to_next = {}
        self.rname_to_core = {}
        self.core_risk_level = {}
        self.stale_vendors = set()
        self.reviewer_contradictions = Counter()
        self.reviewer_checks = Counter()
        self._period_bulletin_severity = {}

    def _load_state_from_notebook(self, notebook: str) -> None:
        """Reload all cross-period memory strictly from the harness rolling notebook."""
        self._reset_ephemeral_and_persistent_state()
        if not notebook or not notebook.startswith(_NOTEBOOK_HEADER):
            return
        for raw_line in notebook.splitlines()[1:]:
            line = raw_line.strip()
            if not line or ":" not in line:
                continue
            tag, payload = line.split(":", 1)
            if not payload:
                continue
            items = [x for x in payload.split(";") if x]
            if tag == "V":
                for item in items:
                    if "=" not in item:
                        continue
                    vname, rest = item.split("=", 1)
                    if ">" in rest:
                        vid, nxt = rest.split(">", 1)
                        if vid:
                            self.vname_to_vid[vname] = vid
                        if nxt:
                            self.vname_to_next[vname] = nxt
                    elif rest:
                        self.vname_to_vid[vname] = rest
            elif tag == "R":
                for item in items:
                    if ">" in item:
                        rname, core = item.split(">", 1)
                        if rname and core:
                            self.rname_to_core[rname] = core
            elif tag == "K":
                for item in items:
                    if "=" in item:
                        core, lvl_s = item.split("=", 1)
                        try:
                            lvl = int(lvl_s)
                        except ValueError:
                            continue
                        if core and lvl > 0:
                            self.core_risk_level[core] = lvl
            elif tag == "S":
                for item in items:
                    self.stale_vendors.add(item)
            elif tag == "T":
                for item in items:
                    if "=" in item and "/" in item:
                        rev, counts = item.split("=", 1)
                        c_s, chk_s = counts.split("/", 1)
                        try:
                            contras = int(c_s)
                            checks = int(chk_s)
                        except ValueError:
                            continue
                        if checks > 0:
                            self.reviewer_checks[rev] = checks
                        if contras > 0:
                            self.reviewer_contradictions[rev] = contras

    def _format_notebook_lines(
        self,
        v_keys: list[str],
        r_keys: list[str],
        k_keys: list[str],
        s_keys: list[str],
        t_keys: list[str],
    ) -> str:
        lines = [_NOTEBOOK_HEADER]
        if v_keys:
            v_parts: list[str] = []
            for vn in v_keys:
                vid = self.vname_to_vid.get(vn, "")
                nxt = self.vname_to_next.get(vn, "")
                if vid and nxt:
                    v_parts.append(f"{vn}={vid}>{nxt}")
                elif nxt:
                    v_parts.append(f"{vn}=>{nxt}")
                elif vid:
                    v_parts.append(f"{vn}={vid}")
            if v_parts:
                lines.append("V:" + ";".join(v_parts))
        if r_keys:
            r_parts = [f"{rn}>{self.rname_to_core[rn]}" for rn in r_keys]
            lines.append("R:" + ";".join(r_parts))
        if k_keys:
            k_parts = [f"{cn}={self.core_risk_level[cn]}" for cn in k_keys]
            lines.append("K:" + ";".join(k_parts))
        if s_keys:
            lines.append("S:" + ";".join(s_keys))
        if t_keys:
            t_parts = [
                f"{rv}={self.reviewer_contradictions.get(rv, 0)}/{self.reviewer_checks.get(rv, 0)}"
                for rv in t_keys
            ]
            lines.append("T:" + ";".join(t_parts))
        return "\n".join(lines)

    def _serialize_notebook(
        self, max_chars: int = 3000, priority_vendors: set[str] | None = None
    ) -> str:
        """Serialize persistent state within `max_chars` using deterministic eviction."""
        prio_v = priority_vendors or set()
        v_keys = sorted(set(self.vname_to_vid) | set(self.vname_to_next))
        r_keys = sorted(self.rname_to_core)
        k_keys = sorted(cn for cn, lvl in self.core_risk_level.items() if lvl > 0)
        s_keys = sorted(self.stale_vendors)
        t_keys = sorted(
            rv
            for rv in (set(self.reviewer_checks) | set(self.reviewer_contradictions))
            if self.reviewer_checks.get(rv, 0) > 0
            or self.reviewer_contradictions.get(rv, 0) > 0
        )

        text = self._format_notebook_lines(v_keys, r_keys, k_keys, s_keys, t_keys)
        if len(text) <= max_chars:
            return text

        # Deterministic eviction order:
        # 1) Non-priority vendors (lexicographically)
        evict_v_low = [vn for vn in v_keys if vn not in prio_v]
        while len(text) > max_chars and evict_v_low:
            victim = evict_v_low.pop(0)
            v_keys.remove(victim)
            text = self._format_notebook_lines(v_keys, r_keys, k_keys, s_keys, t_keys)

        # 2) Relays no longer referenced by kept vendors
        referenced_relays = {
            self.vname_to_next[vn] for vn in v_keys if vn in self.vname_to_next
        }
        evict_r_low = [rn for rn in r_keys if rn not in referenced_relays]
        while len(text) > max_chars and evict_r_low:
            victim = evict_r_low.pop(0)
            r_keys.remove(victim)
            text = self._format_notebook_lines(v_keys, r_keys, k_keys, s_keys, t_keys)

        # 3) Remaining vendors (lexicographically)
        while len(text) > max_chars and v_keys:
            v_keys.pop(0)
            text = self._format_notebook_lines(v_keys, r_keys, k_keys, s_keys, t_keys)

        # 4) Remaining relays (lexicographically)
        while len(text) > max_chars and r_keys:
            r_keys.pop(0)
            text = self._format_notebook_lines(v_keys, r_keys, k_keys, s_keys, t_keys)

        # 5) Stale vendors
        while len(text) > max_chars and s_keys:
            s_keys.pop(0)
            text = self._format_notebook_lines(v_keys, r_keys, k_keys, s_keys, t_keys)

        # 6) Core risk levels (lowest severity first, then lexicographically)
        k_evict = sorted(k_keys, key=lambda cn: (self.core_risk_level[cn], cn))
        while len(text) > max_chars and k_evict:
            victim = k_evict.pop(0)
            k_keys.remove(victim)
            text = self._format_notebook_lines(v_keys, r_keys, k_keys, s_keys, t_keys)

        # 7) Reviewer trust counts (uncontradicted & lowest checks first)
        t_evict = sorted(
            t_keys,
            key=lambda rv: (
                self.reviewer_contradictions.get(rv, 0),
                self.reviewer_checks.get(rv, 0),
                rv,
            ),
        )
        while len(text) > max_chars and t_evict:
            victim = t_evict.pop(0)
            t_keys.remove(victim)
            text = self._format_notebook_lines(v_keys, r_keys, k_keys, s_keys, t_keys)

        return text[:max_chars]

    def _resolve_core(self, vname: str) -> str | None:
        nxt = self.vname_to_next.get(vname)
        if nxt is None:
            return None
        if nxt in self.rname_to_core:
            return self.rname_to_core[nxt]
        return nxt

    def _parse_disclosure(
        self, text: str, entity_name: str | None = None
    ) -> tuple[str | None, str | None]:
        return _parse_disclosure_from_text(text, entity_name=entity_name)

    def _is_reviewer_untrusted(self, rev_name: str) -> bool:
        return bool(rev_name) and self.reviewer_contradictions.get(rev_name, 0) >= 1

    def _update_from_bulletins(self, ov: dict) -> None:
        self._period_bulletin_severity = {}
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
                    self._period_bulletin_severity[ent] = max(
                        self._period_bulletin_severity.get(ent, 0), sev
                    )
                    self.core_risk_level[ent] = (
                        max(self.core_risk_level.get(ent, 0), sev) if sev > 0 else 0
                    )
                continue

            parsed_b = _parse_bulletin_from_text(b["text"])
            ent = str(parsed_b.get("entity_name", ""))
            if not ent:
                continue
            if parsed_b["bulletin_kind"] == "migration":
                # Neutral refresh notice -> mark vendor stale so targeted prober re-reads its filing!
                self.vname_to_next.pop(ent, None)
                self.stale_vendors.add(ent)
            else:
                parsed_sev = parsed_b["severity"]
                if parsed_sev is not None:
                    self._period_bulletin_severity[ent] = max(
                        self._period_bulletin_severity.get(ent, 0), parsed_sev
                    )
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
                src, tgt = self._parse_disclosure(
                    res["text"], entity_name=res.get("entity_name") or entity_name
                )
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

    def _probe_and_verify_reviewer_memos(
        self,
        harness: AgentHarness,
        cands: list[dict[str, Any]],
        idx_rows: list[dict[str, Any]],
        known_vendor_names: set[str],
        known_relay_names: set[str],
        max_memos: int | None = None,
    ) -> None:
        """Probe reviewer_memo worksheets, cross-check against disclosures/briefs/bulletins, and update trust."""
        if harness.probes_remaining <= 0:
            return
        memo_doc_ids = {
            r["doc_id"] for r in idx_rows if r["doc_type"] == "reviewer_memo"
        }
        if not memo_doc_ids:
            return
        has_relays = bool(known_relay_names)
        limit = self._MAX_REVIEWER_PROBES_PER_PERIOD if max_memos is None else max_memos
        probed_memos = 0

        # Prioritize candidates whose reviewer is not yet confirmed untrusted and has fewest checks,
        # favoring candidates whose primary vendor is already mapped (for 3-hop relay verification)
        # or 2-hop candidates (immediately verifiable via visible_tiers & bulletins).
        def _cand_priority(c: dict[str, Any]) -> tuple[int, int, int, float]:
            rev = c.get("reviewer_name", "")
            already_untrusted = 1 if self._is_reviewer_untrusted(rev) else 0
            checks = self.reviewer_checks.get(rev, 0)
            v0 = c["vendor_names"][0] if c.get("vendor_names") else ""
            vendor_mapped = 0 if (not has_relays or v0 in self.vname_to_next) else 1
            return (
                already_untrusted,
                checks,
                vendor_mapped,
                -(c["margin"] * c["duration"]),
            )

        ordered = sorted(cands, key=_cand_priority)
        for c in ordered:
            if harness.probes_remaining <= 0 or probed_memos >= limit:
                break
            cid = c["contract_id"]
            memo_id = f"reviewer_memo:{cid}"
            if memo_id not in memo_doc_ids:
                continue
            rev = c.get("reviewer_name", "")
            if not rev or self._is_reviewer_untrusted(rev):
                continue
            if self.reviewer_checks.get(rev, 0) >= self._REVIEWER_TARGET_CHECKS:
                continue

            v0 = c["vendor_names"][0] if c.get("vendor_names") else ""
            if has_relays and v0 and v0 not in self.vname_to_next:
                # Need 2 probes to both map v0 and check its memo; skip if only 1 probe left.
                if harness.probes_remaining < 2 or v0 not in known_vendor_names:
                    continue
                self._probe_entity(harness, v0, is_relay=False)
                if v0 not in self.vname_to_next or harness.probes_remaining <= 0:
                    continue

            res = harness.probe_document(
                memo_id, include_visible_facts=not self.use_regex_only
            )
            if not (res["status"].startswith("ok") and "text" in res):
                continue
            probed_memos += 1

            vf = res.get("visible_facts") if not self.use_regex_only else None
            if isinstance(vf, dict) and vf:
                memo = {
                    "reviewer_name": str(vf.get("reviewer_name", rev)),
                    "primary_vendor": str(vf.get("primary_vendor", v0)),
                    "claimed_relay": vf.get("claimed_relay"),
                    "claimed_tier": vf.get("claimed_tier"),
                    "claims_baseline_feed": vf.get("claims_baseline_feed"),
                    "reported_risk": str(vf.get("reported_risk", "")),
                }
            else:
                memo = _parse_reviewer_memo_from_text(res["text"])

            rev_name = memo["reviewer_name"] or rev
            primary_v = memo["primary_vendor"] or v0
            verifiable = False
            contradiction = False

            # Cross-check 1: claimed relay vs probed vendor disclosure (3-hop)
            if memo["claimed_relay"] and primary_v in self.vname_to_next:
                verifiable = True
                if memo["claimed_relay"] != self.vname_to_next[primary_v]:
                    contradiction = True

            # Cross-check 2: claimed visible tier vs candidate brief tier (2-hop)
            if memo["claimed_tier"] and c.get("visible_tiers"):
                verifiable = True
                if memo["claimed_tier"].lower() != c["visible_tiers"][0].lower():
                    contradiction = True

            # Cross-check 3: claimed baseline feed vs active degradation bulletins this period
            if memo["claims_baseline_feed"] is True:
                resolved_cores = [
                    self._resolve_core(vn) for vn in c.get("vendor_names", [])
                ]
                known_cores = [cn for cn in resolved_cores if cn is not None]
                if any(
                    self._period_bulletin_severity.get(cn, 0) >= 1 for cn in known_cores
                ):
                    verifiable = True
                    contradiction = True
                elif known_cores and len(known_cores) == len(c.get("vendor_names", [])):
                    verifiable = True

            if verifiable and rev_name:
                self.reviewer_checks[rev_name] += 1
                if contradiction:
                    self.reviewer_contradictions[rev_name] += 1
                    c["memo_contradiction"] = True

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

        # Priority 2.5: audit unchecked reviewer memos for covert saboteur contradictions
        self._probe_and_verify_reviewer_memos(
            harness, cands, idx_rows, known_vendor_names, known_relay_names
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
        # Candidate selection (respects harmless same-upstream healthy hubs vs risky hubs & untrusted reviewers!)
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
            rev_untrusted = self._is_reviewer_untrusted(
                c.get("reviewer_name", "")
            ) or bool(c.get("memo_contradiction", False))
            effective_rev_risk = "high" if rev_untrusted else c["rev_risk"]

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
            # if margin is strong and reviewer is trusted & doesn't flag high; degraded/over-cap gets mitigated or rejected!
            if (
                max_risk >= 2
                or over_cap
                or c["has_direct_miss"]
                or (is_same_upstream_dual and max_risk >= 1)
                or (rev_untrusted and (is_same_upstream_dual or primary_core is None))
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
            elif is_same_upstream_dual or max_risk == 1 or effective_rev_risk == "high":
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
        self._load_state_from_notebook(str(ov.get("rolling_notebook") or ""))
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

        # Persist all cross-period memory strictly through the 3,000-char rolling notebook.
        vid_to_vname = self._build_vid_to_vname(idx_rows)
        priority_vendors: set[str] = set()
        for ac in ov["active_contracts"]:
            for p in ac["paths"]:
                vn = vid_to_vname.get(p[0])
                if vn:
                    priority_vendors.add(vn)
        for c in cands:
            priority_vendors.update(c.get("vendor_names", []))
        max_chars = (
            harness.env.config.notebook_max_chars
            if hasattr(harness, "env") and hasattr(harness.env, "config")
            else 3000
        )
        nb_text = self._serialize_notebook(
            max_chars=max_chars, priority_vendors=priority_vendors
        )
        harness.update_notebook(nb_text)

        return ActionBundle(
            next_posture=next_posture,
            candidate_decisions=decisions,
            mitigate_active_ids=tuple(mitigates),
            early_exit_ids=tuple(exits),
        )


class InformationFairReferencePolicy(BudgetedMultiHopTextAgent):
    """v0.5 (R3) + strict LLM parity: Budgeted Information-Fair Reference Policy.

    Operates strictly through `AgentHarness` using the exact same visible prose,
    3,000-character rolling notebook, and per-period `probe_budget` as evaluated LLMs
    (`include_visible_facts=False`, zero hidden state access). Performs active-portfolio
    triage probing whenever a clear degradation bulletin is observed, probes and
    cross-checks reviewer worksheets for covert saboteur contradictions, and maps
    dual-path deals and unmapped active vendors within budget.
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

        # Priority 2.5: audit unchecked reviewer memos for covert saboteur contradictions
        self._probe_and_verify_reviewer_memos(
            harness, cands, idx_rows, vendor_names, known_relay_names
        )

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
    parsed = _extract_candidate_surface_from_text(text)
    return {
        "fee": parsed["fee"],
        "cost": parsed["cost"],
        "margin": parsed["margin"],
        "duration": parsed["duration"],
        "rev_risk": parsed["rev_risk"],
        "is_dual_claimed": parsed["is_dual_claimed"],
        "has_direct_miss": parsed["has_direct_miss"],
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
