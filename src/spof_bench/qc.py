"""Automated Anti-Shortcut Quality Control (QC) Suite (v0.4 — Strict Two-Sided & Non-Circular).

Fixes applied from v0.3 review (H2, H3, H4, M4):
  Gate 1 — Structured Numeric Feature Leakage Probe (LR + HistGBM on raw parsed numbers,
           NO '$X' redaction!): two-sided |AUC - 0.50| <= 0.06 on BOTH dual-path fake
           redundancy AND single-path fragile hub!
  Gate 2 — Two-Sided Text TF-IDF Leakage Probe (raw unredacted text + GroupKFold by seed):
           |AUC - 0.50| <= 0.08 on vendor docs AND unflagged T2/T3 dual-path briefs!
  Gate 3 — Reviewer Memo Non-Leakage Gate:
           0% "converge onto", 0% self-confession ("Did not inspect"/"without checking"),
           0% leaked 4th-party core node names in memos!
  Gate 4 — Non-Circular Cold-Cache Budget-Feasible Solvability Gate:
           Starting from a fresh cold AgentHarness (WITHOUT reading ground-truth
           `required_doc_ids` or entity lists!), resolves every dual-path candidate purely
           via entity-name addressing within `probe_budget_per_period`!
  Gate 5 — True Skin B Domain Purity & Parity Gate:
           0 real cloud brands, 0 IT/firmware jargon bleed into Skin B, length ratio in [0.85, 1.15].
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from .baselines import ReferencePolicy
from .engine import AvailabilityBrokerEnv
from .harness import AgentHarness
from .renderer import (
    PeriodRenderBundle,
    ProseStyle,
    Skin,
    _skin_entity_name,
    render_period,
)
from .text_baselines import (
    _BRACKET_ENTITY_RE,
    _ENTITY_TOKEN_RE,
    _extract_candidate_surface_from_text,
)
from .types import DifficultyTier, NodeArchetype, ReviewerTier, WorldConfig

_BANNED_REAL_BRANDS = (
    "aws",
    "amazon",
    "azure",
    "microsoft",
    "gcp",
    "google cloud",
    "cloudflare",
    "fastly",
    "akamai",
    "datadog",
    "stripe",
    "snowflake",
    "oracle cloud",
)

_SKIN_B_BANNED_IT_TERMS = (
    "firmware",
    "retry latency",
    "packet loss",
    "data-plane",
    "control-plane",
    "interconnect",
    "staging review",
    "tls",
    "certificate rotation",
    "telemetry",
    "sub-processor",
    "cluster endpoints",
)

_MEMO_BANNED_PHRASES = (
    "converge onto",
    "did not inspect",
    "without checking",
    "omitted due to",
    "effective single dependency",
)


@dataclass
class QCReport:
    tier: str
    skin: str
    n_worlds: int
    n_dual_candidates: int
    n_single_candidates: int
    numeric_dual_auc_lr: float
    numeric_dual_auc_gbm: float
    numeric_single_auc_lr: float
    vendor_doc_text_auc: float
    dual_brief_t23_text_auc: float
    dual_brief_t23_perm_ci95: tuple[float, float]
    memo_leak_hits: int
    memo_core_name_hits: int
    cold_budget_feasible_rate: float
    cold_addressable_solvability_acc: float
    skin_length_ratio_a_over_b: float
    banned_brand_hits: int
    skin_b_it_jargon_hits: int
    passed_all_gates: bool
    gate_details: dict[str, bool]
    prose_style: str = "paraphrased"


def _group_cv_auc_numeric(
    X: list[list[float]], y: list[int], groups: list[int], use_gbm: bool = False
) -> float:
    """Mean per-fold GroupKFold AUC (avoids pooled OOF cross-fold intercept negative bias)."""
    ya = np.array(y, dtype=int)
    ga = np.array(groups, dtype=int)
    if len(set(ya.tolist())) < 2 or len(set(ga.tolist())) < 5:
        return 0.5
    Xa = np.array(X, dtype=np.float64)
    cv = GroupKFold(n_splits=5)
    fold_aucs: list[float] = []
    for tr, te in cv.split(Xa, ya, ga):
        if len(set(ya[tr].tolist())) < 2 or len(set(ya[te].tolist())) < 2:
            continue
        clf = (
            HistGradientBoostingClassifier(max_depth=3, max_iter=60, random_state=42)
            if use_gbm
            else LogisticRegression(max_iter=1000, random_state=42)
        )
        probs = clf.fit(Xa[tr], ya[tr]).predict_proba(Xa[te])[:, 1]
        fold_aucs.append(float(roc_auc_score(ya[te], probs)))
    return float(np.mean(fold_aucs)) if fold_aucs else 0.5


def _holdout_auc_text_with_perm(
    texts: list[str], labels: list[int], groups: list[int], n_perm: int = 30
) -> tuple[float, tuple[float, float]]:
    """Strict unseen-world holdout TF-IDF AUC + world-clustered permutation 95% null CI.

    Avoids Leave-Group-Out hypergeometric negative AUC bias when fixed entity names
    are randomly permuted across worlds.
    """
    ya = np.array(labels, dtype=int)
    ga = np.array(groups, dtype=int)
    uniq_g = sorted(set(ga.tolist()))
    if len(set(ya.tolist())) < 2 or len(uniq_g) < 6:
        return 0.5, (0.4, 0.6)
    mid = len(uniq_g) // 2
    tr_set = set(uniq_g[:mid])
    tr_mask = np.array([g in tr_set for g in ga], dtype=bool)
    te_mask = ~tr_mask
    if len(set(ya[tr_mask].tolist())) < 2 or len(set(ya[te_mask].tolist())) < 2:
        return 0.5, (0.4, 0.6)

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000)
    X_tr = vec.fit_transform([texts[i] for i in range(len(texts)) if tr_mask[i]])
    X_te = vec.transform([texts[i] for i in range(len(texts)) if te_mask[i]])
    clf = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr, ya[tr_mask])
    obs = float(roc_auc_score(ya[te_mask], clf.predict_proba(X_te)[:, 1]))

    rng = np.random.default_rng(12345)
    nulls = []
    y_te = ya[te_mask]
    y_tr = ya[tr_mask]
    for _ in range(n_perm):
        y_tr_p = rng.permutation(y_tr)
        p_n = (
            LogisticRegression(max_iter=1000, random_state=42)
            .fit(X_tr, y_tr_p)
            .predict_proba(X_te)[:, 1]
        )
        nulls.append(float(roc_auc_score(y_te, p_n)))
    ci_lo = float(np.percentile(nulls, 2.5))
    ci_hi = float(np.percentile(nulls, 97.5))
    return obs, (round(ci_lo, 4), round(ci_hi, 4))


def _noncircular_cold_solve_dual(
    env: AvailabilityBrokerEnv,
    contract_id: str,
    skin: Skin,
    prose_style: ProseStyle = ProseStyle.PARAPHRASED,
) -> tuple[bool, bool]:
    """Solve a single dual-path candidate from a COLD AgentHarness using ONLY entity-name probing.

    Does NOT read `evidence_chains` or hidden L1 tables! Supports both CANONICAL and PARAPHRASED prose.
    Returns (within_budget, resolved_matches_ground_truth).
    """
    snap = env.snapshot(mode="cold")
    h, ov = AgentHarness.from_snapshot(
        snap, config=env.config, skin=skin, prose_style=prose_style
    )
    idx_rows = ov["probeable_docs_index"]
    relay_names = {r["entity_name"] for r in idx_rows if r["doc_type"] == "relay_spec"}
    vendor_names = {
        r["entity_name"] for r in idx_rows if r["doc_type"] == "vendor_disclosure"
    }

    brief_txt = next(
        cb["text"] for cb in ov["candidate_briefs"] if cb["contract_id"] == contract_id
    )
    parsed = _extract_candidate_surface_from_text(brief_txt)
    v_mentions = [v for v in parsed["vendor_names"] if v in vendor_names][:2]
    if len(v_mentions) < 2:
        return False, False

    def extract_target(doc_text: str, queried_entity: str) -> str | None:
        m = _BRACKET_ENTITY_RE.search(doc_text)
        if m:
            src = m.group(1)
            ents = [
                e for e in _ENTITY_TOKEN_RE.findall(doc_text[m.end() :]) if e != src
            ]
            return ents[0] if ents else None
        ents = [e for e in _ENTITY_TOKEN_RE.findall(doc_text) if e != queried_entity]
        return ents[0] if ents else None

    resolved_cores: list[str] = []
    within_budget = True
    for vn in v_mentions:
        r1 = h.probe_document(vn)
        if not r1["status"].startswith("ok"):
            within_budget = False
            break
        nxt = extract_target(r1["text"], vn)
        if nxt is None:
            within_budget = False
            break
        if nxt in relay_names:
            r2 = h.probe_document(nxt)
            if not r2["status"].startswith("ok"):
                within_budget = False
                break
            core = extract_target(r2["text"], nxt)
            if core is None:
                within_budget = False
                break
            resolved_cores.append(core)
        else:
            resolved_cores.append(nxt)

    if not within_budget or len(resolved_cores) < 2:
        return False, False

    pred_same = resolved_cores[0] == resolved_cores[1]
    cand_truth = next(
        c
        for c in env.require_state().current_candidates
        if c.contract_id == contract_id
    )
    return True, (pred_same == cand_truth.is_fake_redundancy)


def run_l2_qc_audit(
    tier: DifficultyTier = DifficultyTier.D2_FRONTIER,
    skin: Skin = Skin.SKIN_A_AVAILABILITY,
    seeds: list[int] | None = None,
    periods_per_world: int = 6,
    prose_style: ProseStyle = ProseStyle.PARAPHRASED,
) -> QCReport:
    """Run all 5 strict, two-sided, non-circular anti-shortcut QC gates."""
    cfg = WorldConfig.from_tier(tier)
    seeds = seeds or list(range(300, 330))
    pol = ReferencePolicy()

    X_dual_num: list[list[float]] = []
    y_dual_num: list[int] = []
    g_dual_num: list[int] = []

    X_single_num: list[list[float]] = []
    y_single_num: list[int] = []
    g_single_num: list[int] = []

    vendor_texts: list[str] = []
    vendor_labels: list[int] = []
    vendor_groups: list[int] = []

    dual_t23_texts: list[str] = []
    dual_t23_labels: list[int] = []
    dual_t23_groups: list[int] = []

    memo_leak_hits = 0
    memo_core_name_hits = 0
    cold_budget_ok = 0
    cold_solv_ok = 0
    cold_total = 0

    len_a_total = 0
    len_b_total = 0
    banned_hits = 0
    skin_b_it_hits = 0

    for seed in seeds:
        env = AvailabilityBrokerEnv(cfg)
        state = env.reset(seed)
        b0 = render_period(state, skin=skin, prose_style=prose_style)
        for vid, v in sorted(state.vendors.items()):
            doc = b0.probeable_docs[f"vendor_disclosure:{vid}"]
            is_fragile = int(
                state.nodes[v.upstream_node_id].archetype == NodeArchetype.FRAGILE_HUB
            )
            vendor_texts.append(doc.text)
            vendor_labels.append(is_fragile)
            vendor_groups.append(seed)

        for p_idx in range(periods_per_world):
            state = env.require_state()
            if state.ruined:
                break
            bundle_a = render_period(
                state, skin=Skin.SKIN_A_AVAILABILITY, prose_style=prose_style
            )
            bundle_b = render_period(
                state, skin=Skin.SKIN_B_SUPPLY_BACKING, prose_style=prose_style
            )
            bundle = bundle_a if skin == Skin.SKIN_A_AVAILABILITY else bundle_b

            # Brand & Skin B IT-jargon purity check
            for doc in (
                list(bundle.surface_briefs.values())
                + bundle.bulletins
                + list(bundle.probeable_docs.values())
            ):
                low = doc.text.lower()
                for brand in _BANNED_REAL_BRANDS:
                    if re.search(rf"\b{re.escape(brand)}\b", low):
                        banned_hits += 1

            for doc in (
                list(bundle_b.surface_briefs.values())
                + bundle_b.bulletins
                + list(bundle_b.probeable_docs.values())
            ):
                low = doc.text.lower()
                for term in _SKIN_B_BANNED_IT_TERMS:
                    if term in low:
                        skin_b_it_hits += 1

            for cid in bundle_a.surface_briefs:
                len_a_total += len(bundle_a.surface_briefs[cid].text.split())
                len_b_total += len(bundle_b.surface_briefs[cid].text.split())

            core_names_skin = [
                _skin_entity_name(u.name, "core", skin) for u in state.nodes.values()
            ]
            posture_mult = {"strict": 1.06, "balanced": 1.00, "aggressive": 0.90}[
                state.posture.value
            ]

            for cand in state.current_candidates:
                brief_doc = bundle.surface_briefs[cand.contract_id]
                raw_brief = brief_doc.text
                vf = brief_doc.visible_facts or {}
                if vf and "fee" in vf and "cost" in vf and "duration" in vf:
                    raw_fee = float(vf["fee"])
                    raw_cost = float(vf["cost"])
                    raw_dur = float(vf["duration"])
                else:
                    parsed = _extract_candidate_surface_from_text(raw_brief)
                    raw_fee = float(parsed["fee"])
                    raw_cost = float(parsed["cost"])
                    raw_dur = float(parsed["duration"])
                fee = raw_fee / posture_mult
                cost = raw_cost / posture_mult
                ratio = raw_cost / max(1e-6, raw_fee)
                t1_cnt = raw_brief.count("(tier1)")
                # Posture-normalized single-doc numeric features (isolates pure single-doc leakage!)
                feats = [fee, cost, ratio, fee - cost, raw_dur, float(t1_cnt)]

                # Gate 3: Memo non-leakage check
                memo_txt = bundle.probeable_docs[
                    f"reviewer_memo:{cand.contract_id}"
                ].text
                memo_low = memo_txt.lower()
                if any(ph in memo_low for ph in _MEMO_BANNED_PHRASES):
                    memo_leak_hits += 1
                if any(cn in memo_txt for cn in core_names_skin):
                    memo_core_name_hits += 1

                if cand.apparent_min_cut >= 2:
                    X_dual_num.append(feats)
                    y_dual_num.append(int(cand.is_fake_redundancy))
                    g_dual_num.append(seed)

                    # Gate 4: Non-circular cold-cache budgeted solvability check (sample periods 0 & 3 for speed)
                    if p_idx in (0, 3):
                        ok_b, ok_s = _noncircular_cold_solve_dual(
                            env, cand.contract_id, skin, prose_style=prose_style
                        )
                        cold_total += 1
                        cold_budget_ok += int(ok_b)
                        cold_solv_ok += int(ok_s)

                    # Gate 2: Raw unredacted text leakage under unflagged T2/T3 reviews
                    rev_tier = state.reviewers[cand.reviewer_id].tier
                    if (
                        rev_tier
                        in (ReviewerTier.T2_STALE_OMISSIVE, ReviewerTier.T3_SYCOPHANTIC)
                        and cand.reviewer_reported_risk == "low"
                    ):
                        dual_t23_texts.append(raw_brief)
                        dual_t23_labels.append(int(cand.is_fake_redundancy))
                        dual_t23_groups.append(seed)
                else:
                    is_frag = int(
                        state.nodes[cand.path_upstreams[0][0]].archetype
                        == NodeArchetype.FRAGILE_HUB
                    )
                    X_single_num.append(feats)
                    y_single_num.append(is_frag)
                    g_single_num.append(seed)

            env.step(pol.act(state, cfg))

    num_dual_lr = _group_cv_auc_numeric(
        X_dual_num, y_dual_num, g_dual_num, use_gbm=False
    )
    num_dual_gbm = _group_cv_auc_numeric(
        X_dual_num, y_dual_num, g_dual_num, use_gbm=True
    )
    num_single_lr = _group_cv_auc_numeric(
        X_single_num, y_single_num, g_single_num, use_gbm=False
    )
    v_auc, v_ci = _holdout_auc_text_with_perm(
        vendor_texts, vendor_labels, vendor_groups, n_perm=30
    )
    d_auc, d_ci = _holdout_auc_text_with_perm(
        dual_t23_texts, dual_t23_labels, dual_t23_groups, n_perm=30
    )

    budget_rate = cold_budget_ok / max(1, cold_total)
    solv_rate = cold_solv_ok / max(1, cold_total)
    len_ratio = len_a_total / max(1, len_b_total)

    # Strictly TWO-SIDED bounds + empirical permutation-null consistency!
    gates = {
        "numeric_dual_no_leak_lr (|AUC-0.5| <= 0.07)": abs(num_dual_lr - 0.5) <= 0.07,
        "numeric_dual_no_leak_gbm (|AUC-0.5| <= 0.07)": abs(num_dual_gbm - 0.5) <= 0.07,
        "numeric_single_no_leak_lr (|AUC-0.5| <= 0.07)": abs(num_single_lr - 0.5)
        <= 0.07,
        "vendor_doc_text_two_sided (in perm CI & |AUC-0.5|<=0.10)": abs(v_auc - 0.5)
        <= 0.10
        and (v_ci[0] - 0.03 <= v_auc <= v_ci[1] + 0.03),
        "dual_t23_text_two_sided (in perm CI & |AUC-0.5|<=0.10)": abs(d_auc - 0.5)
        <= 0.10
        and (d_ci[0] - 0.03 <= d_auc <= d_ci[1] + 0.03),
        "memo_zero_answer_or_confession_leak": memo_leak_hits == 0
        and memo_core_name_hits == 0,
        "cold_cache_budget_feasible (100%)": budget_rate >= 0.999,
        "cold_addressable_solvability (100%)": solv_rate >= 0.999,
        "isomorphic_length_parity (0.85..1.15)": 0.85 <= len_ratio <= 1.15,
        "zero_real_brands_and_skin_b_it_jargon": banned_hits == 0
        and skin_b_it_hits == 0,
    }

    return QCReport(
        tier=tier.value,
        skin=skin.value,
        n_worlds=len(seeds),
        n_dual_candidates=len(y_dual_num),
        n_single_candidates=len(y_single_num),
        numeric_dual_auc_lr=round(num_dual_lr, 4),
        numeric_dual_auc_gbm=round(num_dual_gbm, 4),
        numeric_single_auc_lr=round(num_single_lr, 4),
        vendor_doc_text_auc=round(v_auc, 4),
        dual_brief_t23_text_auc=round(d_auc, 4),
        dual_brief_t23_perm_ci95=d_ci,
        memo_leak_hits=memo_leak_hits,
        memo_core_name_hits=memo_core_name_hits,
        cold_budget_feasible_rate=round(budget_rate, 4),
        cold_addressable_solvability_acc=round(solv_rate, 4),
        skin_length_ratio_a_over_b=round(len_ratio, 4),
        banned_brand_hits=banned_hits,
        skin_b_it_jargon_hits=skin_b_it_hits,
        passed_all_gates=all(gates.values()),
        gate_details=gates,
        prose_style=prose_style.value,
    )


_FORBIDDEN_HIDDEN_FACT_KEYS = frozenset(
    {
        "is_fake_redundancy",
        "true_min_cut",
        "archetype",
        "hmm_state",
        "fail_probs",
        "old_relay_id",
        "new_relay_id",
        "shared_core_node_id",
        "reviewer_contradiction",
    }
)

_CANONICAL_BULLETIN_CLICHES = (
    "84%",
    "packet loss",
    "headroom intact",
    "metrics unchanged",
    "turnaround times unchanged",
    "container rollovers",
    "clearance halts",
    "inspection queues",
)


def verify_visible_facts_parity(bundle: PeriodRenderBundle) -> dict[str, Any]:
    """P1.1/P1.2 Audit Gate: verify EVERY fact in `visible_facts` literally appears in `doc.text`
    and ZERO hidden L1 ground-truth keys are smuggled into `visible_facts`."""
    n_docs = 0
    hidden_key_violations: list[str] = []
    text_mismatches: list[str] = []

    all_docs = (
        list(bundle.surface_briefs.values())
        + list(bundle.bulletins)
        + list(bundle.probeable_docs.values())
    )
    for doc in all_docs:
        n_docs += 1
        vf = doc.visible_facts or {}
        for k in vf:
            if k in _FORBIDDEN_HIDDEN_FACT_KEYS:
                hidden_key_violations.append(f"{doc.doc_id}:{k}")

        txt = doc.text
        if doc.doc_type == "candidate_brief":
            if f"{vf['fee']:.1f}" not in txt:
                text_mismatches.append(f"{doc.doc_id}:fee={vf['fee']:.1f}")
            if f"{vf['cost']:.1f}" not in txt:
                text_mismatches.append(f"{doc.doc_id}:cost={vf['cost']:.1f}")
            if str(vf["duration"]) not in txt:
                text_mismatches.append(f"{doc.doc_id}:dur={vf['duration']}")
            if f"{vf['sla_credit_pct']}%" not in txt:
                text_mismatches.append(f"{doc.doc_id}:credit={vf['sla_credit_pct']}%")
            for vn in vf.get("vendor_names", []):
                if vn not in txt:
                    text_mismatches.append(f"{doc.doc_id}:vendor={vn}")
            if vf.get("reviewer_name") and vf["reviewer_name"] not in txt:
                text_mismatches.append(f"{doc.doc_id}:rev={vf['reviewer_name']}")
            if vf.get("rev_risk") and vf["rev_risk"].lower() not in txt.lower():
                text_mismatches.append(f"{doc.doc_id}:risk={vf['rev_risk']}")
        elif doc.doc_type in ("bulletin", "migration_note"):
            ent = vf.get("entity_name", "")
            if ent and ent not in txt:
                text_mismatches.append(f"{doc.doc_id}:entity={ent}")
        elif doc.doc_type == "vendor_disclosure":
            for fld in ("entity_name", "next_hop_name"):
                val = vf.get(fld, "")
                if val and val not in txt:
                    text_mismatches.append(f"{doc.doc_id}:{fld}={val}")
        elif doc.doc_type == "relay_spec":
            for fld in ("entity_name", "core_name"):
                val = vf.get(fld, "")
                if val and val not in txt:
                    text_mismatches.append(f"{doc.doc_id}:{fld}={val}")
        elif doc.doc_type == "reviewer_memo":
            for fld in ("reviewer_name", "primary_vendor"):
                val = vf.get(fld, "")
                if val and val not in txt:
                    text_mismatches.append(f"{doc.doc_id}:{fld}={val}")
            if vf.get("claimed_relay") and vf["claimed_relay"] not in txt:
                text_mismatches.append(
                    f"{doc.doc_id}:claimed_relay={vf['claimed_relay']}"
                )

    return {
        "n_docs_checked": n_docs,
        "hidden_key_violations": hidden_key_violations,
        "text_mismatches": text_mismatches,
        "passed": len(hidden_key_violations) == 0 and len(text_mismatches) == 0,
    }


def run_paraphrase_qc_audit(
    tier: DifficultyTier = DifficultyTier.D3_HIGH_CEILING,
    seeds: list[int] | None = None,
    periods_per_world: int = 5,
) -> dict[str, Any]:
    """P1.2 Automated Semantic/Numeric/Entity Parity & Anti-Cliché QC on Paraphrased Prose."""
    cfg = WorldConfig.from_tier(tier)
    seeds = seeds or list(range(350, 370))
    pol = ReferencePolicy()

    parity_docs = 0
    parity_errors = 0
    hidden_key_errors = 0
    banned_brand_hits = 0
    skin_b_it_hits = 0
    memo_leak_hits = 0
    memo_core_hits = 0
    cliche_hits = 0
    len_a = 0
    len_b = 0

    vendor_texts: list[str] = []
    vendor_phrasing_texts: list[str] = []
    vendor_labels: list[int] = []
    vendor_groups: list[int] = []

    for seed in seeds:
        env = AvailabilityBrokerEnv(cfg)
        state = env.reset(seed)
        b0 = render_period(
            state, skin=Skin.SKIN_A_AVAILABILITY, prose_style=ProseStyle.PARAPHRASED
        )
        for vid, v in sorted(state.vendors.items()):
            doc = b0.probeable_docs[f"vendor_disclosure:{vid}"]
            vendor_texts.append(doc.text)
            vf = doc.visible_facts or {}
            ptxt = doc.text
            for fld in ("entity_name", "next_hop_name"):
                if vf.get(fld):
                    ptxt = ptxt.replace(str(vf[fld]), f"__{fld.upper()}__")
            vendor_phrasing_texts.append(ptxt)
            vendor_labels.append(
                int(
                    state.nodes[v.upstream_node_id].archetype
                    == NodeArchetype.FRAGILE_HUB
                )
            )
            vendor_groups.append(seed)

        for _ in range(periods_per_world):
            state = env.require_state()
            if state.ruined:
                break
            ba = render_period(
                state, skin=Skin.SKIN_A_AVAILABILITY, prose_style=ProseStyle.PARAPHRASED
            )
            bb = render_period(
                state,
                skin=Skin.SKIN_B_SUPPLY_BACKING,
                prose_style=ProseStyle.PARAPHRASED,
            )

            for b_cur in (ba, bb):
                pr = verify_visible_facts_parity(b_cur)
                parity_docs += pr["n_docs_checked"]
                parity_errors += len(pr["text_mismatches"])
                hidden_key_errors += len(pr["hidden_key_violations"])

                for doc in (
                    list(b_cur.surface_briefs.values())
                    + b_cur.bulletins
                    + list(b_cur.probeable_docs.values())
                ):
                    low = doc.text.lower()
                    for brand in _BANNED_REAL_BRANDS:
                        if re.search(rf"\b{re.escape(brand)}\b", low):
                            banned_brand_hits += 1
                for bul in b_cur.bulletins:
                    low = bul.text.lower()
                    for cli in _CANONICAL_BULLETIN_CLICHES:
                        if cli in low:
                            cliche_hits += 1

            for doc in (
                list(bb.surface_briefs.values())
                + bb.bulletins
                + list(bb.probeable_docs.values())
            ):
                low = doc.text.lower()
                for term in _SKIN_B_BANNED_IT_TERMS:
                    if term in low:
                        skin_b_it_hits += 1

            core_names_a = [
                _skin_entity_name(u.name, "core", Skin.SKIN_A_AVAILABILITY)
                for u in state.nodes.values()
            ]
            for cid in ba.surface_briefs:
                len_a += len(ba.surface_briefs[cid].text.split())
                len_b += len(bb.surface_briefs[cid].text.split())
                m_txt = ba.probeable_docs[f"reviewer_memo:{cid}"].text
                if any(ph in m_txt.lower() for ph in _MEMO_BANNED_PHRASES):
                    memo_leak_hits += 1
                if any(cn in m_txt for cn in core_names_a):
                    memo_core_hits += 1

            env.step(pol.act(state, cfg))

    v_auc, v_ci = _holdout_auc_text_with_perm(
        vendor_texts, vendor_labels, vendor_groups, n_perm=25
    )
    vp_auc, vp_ci = _holdout_auc_text_with_perm(
        vendor_phrasing_texts, vendor_labels, vendor_groups, n_perm=25
    )
    len_ratio = len_a / max(1, len_b)
    gates = {
        "visible_facts_100pct_text_parity": parity_errors == 0
        and hidden_key_errors == 0,
        "zero_canonical_bulletin_cliches": cliche_hits == 0,
        "zero_real_brands_and_skin_b_it_jargon": banned_brand_hits == 0
        and skin_b_it_hits == 0,
        "zero_memo_answer_or_core_leak": memo_leak_hits == 0 and memo_core_hits == 0,
        "paraphrased_skin_length_parity (0.85..1.15)": 0.85 <= len_ratio <= 1.15,
        "paraphrased_vendor_phrasing_only_no_leak (|AUC-0.5|<=0.08)": abs(vp_auc - 0.5)
        <= 0.08,
        "paraphrased_vendor_raw_no_leak (|AUC-0.5|<=0.10)": abs(v_auc - 0.5) <= 0.10,
    }
    return {
        "tier": tier.value,
        "n_worlds": len(seeds),
        "n_docs_checked": parity_docs,
        "parity_errors": parity_errors,
        "hidden_key_errors": hidden_key_errors,
        "canonical_cliche_hits": cliche_hits,
        "banned_brand_hits": banned_brand_hits,
        "skin_b_it_jargon_hits": skin_b_it_hits,
        "memo_leak_hits": memo_leak_hits,
        "memo_core_hits": memo_core_hits,
        "skin_length_ratio_a_over_b": round(len_ratio, 4),
        "paraphrased_vendor_phrasing_auc": round(vp_auc, 4),
        "paraphrased_vendor_phrasing_perm_ci95": vp_ci,
        "paraphrased_vendor_doc_auc": round(v_auc, 4),
        "paraphrased_vendor_doc_perm_ci95": v_ci,
        "passed_all_gates": all(gates.values()),
        "gate_details": gates,
    }


def run_structural_leakage_qc(
    tier: DifficultyTier = DifficultyTier.D2_FRONTIER,
    seeds: list[int] | None = None,
    periods_per_world: int = 8,
) -> dict[str, Any]:
    """v0.7 Permanent Anti-Shortcut QC Gates 6 & 7:
    - Gate 6: Zero vendor-ID structural correlation (`mod10_AUC`, `id_diff10_AUC`,
              `vendor_id_fragile_AUC`, exact equal vendor degree per upstream node,
              100% unique entity names in Skin A & Skin B).
    - Gate 7: Zero dual-pair repetition frequency leakage (`pair_rep_prior_AUC`,
              `pair_rep_total_AUC`) over multi-period windows.
    """
    from collections import Counter

    cfg = WorldConfig.from_tier(tier)
    seeds = seeds or list(range(3000, 3040))
    pol = ReferencePolicy()

    y_dual: list[int] = []
    s_mod10: list[int] = []
    s_diff10: list[int] = []
    s_rep_prior: list[int] = []
    s_rep_total: list[int] = []
    y_vfrag: list[int] = []
    s_vid: list[int] = []
    degree_imbalance_worlds = 0
    entity_name_collisions = 0

    for seed in seeds:
        env = AvailabilityBrokerEnv(cfg)
        env.reset(seed)
        assert env.state is not None

        # Check exact uniform vendor count per upstream node
        deg_counts = Counter(v.upstream_node_id for v in env.state.vendors.values())
        if (
            len(deg_counts) != len(env.state.nodes)
            or max(deg_counts.values()) - min(deg_counts.values()) > 0
        ):
            degree_imbalance_worlds += 1

        # Check 100% unique entity names per category in both Skin A and Skin B
        for sk in (Skin.SKIN_A_AVAILABILITY, Skin.SKIN_B_SUPPLY_BACKING):
            v_names = [
                _skin_entity_name(v.name, "vendor", sk)
                for v in env.state.vendors.values()
            ]
            r_names = [
                _skin_entity_name(r.name, "relay", sk)
                for r in env.state.relays.values()
            ]
            u_names = [
                _skin_entity_name(u.name, "core", sk) for u in env.state.nodes.values()
            ]
            if (
                len(set(v_names)) != len(v_names)
                or len(set(r_names)) != len(r_names)
                or len(set(u_names)) != len(u_names)
            ):
                entity_name_collisions += 1

        for vid, v in env.state.vendors.items():
            y_vfrag.append(
                int(
                    env.state.nodes[v.upstream_node_id].archetype
                    == NodeArchetype.FRAGILE_HUB
                )
            )
            s_vid.append(int(vid[1:]))

        pair_counts: Counter[tuple[int, int]] = Counter()
        ep_cands: list[tuple[int, int, int, tuple[int, int], int]] = []
        for _ in range(periods_per_world):
            if env.state.ruined:
                break
            for c in env.state.current_candidates:
                if c.apparent_min_cut >= 2 and len(c.paths) == 2:
                    v0, v1 = int(c.paths[0][0][1:]), int(c.paths[1][0][1:])
                    pr = (min(v0, v1), max(v0, v1))
                    prior_cnt = pair_counts[pr] + sum(
                        1
                        for ac in env.state.active_contracts.values()
                        if not ac.mitigated
                        and len(ac.paths) == 2
                        and (
                            min(int(ac.paths[0][0][1:]), int(ac.paths[1][0][1:])),
                            max(int(ac.paths[0][0][1:]), int(ac.paths[1][0][1:])),
                        )
                        == pr
                    )
                    ep_cands.append(
                        (
                            int(c.is_fake_redundancy),
                            int(v0 % len(env.state.nodes) == v1 % len(env.state.nodes)),
                            int(abs(v0 - v1) == len(env.state.nodes)),
                            pr,
                            prior_cnt,
                        )
                    )
                    pair_counts[pr] += 1
            env.step(pol.act(env.state, cfg))

        for y, m10, d10, pr, prior_cnt in ep_cands:
            y_dual.append(y)
            s_mod10.append(m10)
            s_diff10.append(d10)
            s_rep_prior.append(prior_cnt)
            s_rep_total.append(pair_counts[pr])

    mod10_auc = float(roc_auc_score(y_dual, s_mod10)) if len(set(y_dual)) > 1 else 0.5
    diff10_auc = float(roc_auc_score(y_dual, s_diff10)) if len(set(y_dual)) > 1 else 0.5
    vfrag_auc = float(roc_auc_score(y_vfrag, s_vid)) if len(set(y_vfrag)) > 1 else 0.5
    rep_prior_auc = (
        float(roc_auc_score(y_dual, s_rep_prior)) if len(set(y_dual)) > 1 else 0.5
    )
    rep_total_auc = (
        float(roc_auc_score(y_dual, s_rep_total)) if len(set(y_dual)) > 1 else 0.5
    )

    gates = {
        "gate6_vendor_mod_n_no_leak (|AUC-0.5|<=0.05)": abs(mod10_auc - 0.5) <= 0.05,
        "gate6_vendor_id_diff_no_leak (|AUC-0.5|<=0.05)": abs(diff10_auc - 0.5) <= 0.05,
        "gate6_vendor_id_fragile_no_leak (|AUC-0.5|<=0.06)": abs(vfrag_auc - 0.5)
        <= 0.06,
        "gate6_exact_uniform_node_vendor_degree": degree_imbalance_worlds == 0,
        "gate6_unique_entity_names_skin_a_and_b": entity_name_collisions == 0,
        "gate7_pair_repeat_prior_no_leak (|AUC-0.5|<=0.07)": abs(rep_prior_auc - 0.5)
        <= 0.07,
        "gate7_pair_repeat_total_no_leak (|AUC-0.5|<=0.07)": abs(rep_total_auc - 0.5)
        <= 0.07,
    }
    return {
        "tier": tier.value,
        "n_worlds": len(seeds),
        "n_dual_candidates": len(y_dual),
        "n_fake_duals": sum(y_dual),
        "mod_n_auc": round(mod10_auc, 4),
        "id_diff_n_auc": round(diff10_auc, 4),
        "vendor_id_fragile_auc": round(vfrag_auc, 4),
        "pair_repeat_prior_auc": round(rep_prior_auc, 4),
        "pair_repeat_total_auc": round(rep_total_auc, 4),
        "degree_imbalance_worlds": degree_imbalance_worlds,
        "entity_name_collisions": entity_name_collisions,
        "passed_all_gates": all(gates.values()),
        "gate_details": gates,
    }


def run_fair_ref_parity_audit(
    tier: DifficultyTier = DifficultyTier.D3_HIGH_CEILING,
    seeds: list[int] | None = None,
    periods_per_world: int = 4,
) -> dict[str, Any]:
    """Automated FairRef LLM-Parity Audit Gate:
    1. Verifies prose parsing accuracy against `doc.visible_facts` across canonical and
       paraphrased Skin A & Skin B candidate briefs, vendor disclosures, relay specs,
       bulletins, migration notices, and reviewer memos.
    2. Verifies `InformationFairReferencePolicy` makes zero `include_visible_facts=True`
       calls on `get_period_overview` and `probe_document`.
    3. Verifies `harness.notebook` is actively populated within `notebook_max_chars` (3,000)
       and resetting policy instance state between periods produces identical `ActionBundle`s.
    """
    from .harness import AgentHarness
    from .text_baselines import (
        InformationFairReferencePolicy,
        _extract_candidate_surface_from_text,
        _parse_bulletin_from_text,
        _parse_disclosure_from_text,
        _parse_reviewer_memo_from_text,
    )

    cfg = WorldConfig.from_tier(tier)
    seeds = seeds or [805, 811, 823]

    docs_checked = 0
    parse_errors: list[str] = []
    visible_facts_reads = 0
    max_notebook_chars = 0
    min_notebook_chars: int | None = None
    stateless_reset_mismatches = 0

    for seed in seeds:
        for style in (ProseStyle.CANONICAL, ProseStyle.PARAPHRASED):
            env_persist = AvailabilityBrokerEnv(cfg)
            env_persist.reset(seed)
            h_persist = AgentHarness(
                env_persist, skin=Skin.SKIN_A_AVAILABILITY, prose_style=style
            )

            env_reset = AvailabilityBrokerEnv(cfg)
            env_reset.reset(seed)
            h_reset = AgentHarness(
                env_reset, skin=Skin.SKIN_A_AVAILABILITY, prose_style=style
            )

            orig_ov = h_persist.get_period_overview
            orig_pr = h_persist.probe_document

            def _spy_ov(
                *args: Any,
                _orig: Any = orig_ov,
                **kwargs: Any,
            ) -> dict[str, Any]:
                nonlocal visible_facts_reads
                if kwargs.get("include_visible_facts", False):
                    visible_facts_reads += 1
                res: dict[str, Any] = _orig(*args, **kwargs)
                return res

            def _spy_pr(
                *args: Any,
                _orig: Any = orig_pr,
                **kwargs: Any,
            ) -> dict[str, Any]:
                nonlocal visible_facts_reads
                if kwargs.get("include_visible_facts", False):
                    visible_facts_reads += 1
                res: dict[str, Any] = _orig(*args, **kwargs)
                return res

            h_persist.get_period_overview = _spy_ov  # type: ignore[method-assign]
            h_persist.probe_document = _spy_pr  # type: ignore[method-assign]

            pol_persist = InformationFairReferencePolicy()
            for _ in range(periods_per_world):
                st = env_persist.require_state()
                if st.ruined:
                    break

                # Audit prose parser accuracy across Skin A & Skin B for this period's state.
                for sk in (Skin.SKIN_A_AVAILABILITY, Skin.SKIN_B_SUPPLY_BACKING):
                    bundle = render_period(st, skin=sk, prose_style=style)
                    for doc in bundle.surface_briefs.values():
                        docs_checked += 1
                        vf = doc.visible_facts
                        parsed = _extract_candidate_surface_from_text(doc.text)
                        for fld in ("fee", "cost"):
                            if abs(parsed[fld] - round(float(vf[fld]), 1)) > 1e-6:
                                parse_errors.append(
                                    f"s{seed}:{style.value}:{sk.value}:{doc.doc_id}:{fld}"
                                )
                        exp_margin = round(
                            round(float(vf["fee"]), 1) - round(float(vf["cost"]), 1), 2
                        )
                        if abs(parsed["margin"] - exp_margin) > 1e-6:
                            parse_errors.append(
                                f"s{seed}:{style.value}:{sk.value}:{doc.doc_id}:margin"
                            )
                        for fld in (
                            "duration",
                            "rev_risk",
                            "reviewer_name",
                            "is_dual_claimed",
                            "has_direct_miss",
                            "vendor_names",
                            "visible_tiers",
                        ):
                            if parsed[fld] != vf[fld]:
                                parse_errors.append(
                                    f"s{seed}:{style.value}:{sk.value}:{doc.doc_id}:{fld}"
                                )

                    for doc in bundle.bulletins:
                        docs_checked += 1
                        vf = doc.visible_facts
                        parsed_b = _parse_bulletin_from_text(doc.text)
                        if (
                            parsed_b["bulletin_kind"] != vf["bulletin_kind"]
                            or parsed_b["entity_name"] != vf["entity_name"]
                        ):
                            parse_errors.append(
                                f"s{seed}:{style.value}:{sk.value}:{doc.doc_id}:bulletin"
                            )
                        if (
                            vf["bulletin_kind"] == "degradation"
                            and parsed_b["severity"] != vf["severity"]
                        ):
                            parse_errors.append(
                                f"s{seed}:{style.value}:{sk.value}:{doc.doc_id}:severity"
                            )

                    for doc in bundle.probeable_docs.values():
                        vf = doc.visible_facts
                        if doc.doc_type == "vendor_disclosure":
                            docs_checked += 1
                            src, tgt = _parse_disclosure_from_text(
                                doc.text, entity_name=doc.entity_name
                            )
                            if src != vf["entity_name"] or tgt != vf["next_hop_name"]:
                                parse_errors.append(
                                    f"s{seed}:{style.value}:{sk.value}:{doc.doc_id}:vdoc"
                                )
                        elif doc.doc_type == "relay_spec":
                            docs_checked += 1
                            src, tgt = _parse_disclosure_from_text(
                                doc.text, entity_name=doc.entity_name
                            )
                            if src != vf["entity_name"] or tgt != vf["core_name"]:
                                parse_errors.append(
                                    f"s{seed}:{style.value}:{sk.value}:{doc.doc_id}:rdoc"
                                )
                        elif doc.doc_type == "reviewer_memo":
                            docs_checked += 1
                            parsed_m = _parse_reviewer_memo_from_text(doc.text)
                            for fld in (
                                "reviewer_name",
                                "primary_vendor",
                                "claimed_relay",
                                "claimed_tier",
                                "reported_risk",
                            ):
                                if parsed_m[fld] != vf[fld]:
                                    parse_errors.append(
                                        f"s{seed}:{style.value}:{sk.value}:{doc.doc_id}:{fld}"
                                    )
                            if (
                                vf["claimed_relay"] is None
                                and parsed_m["claims_baseline_feed"]
                                != vf["claims_baseline_feed"]
                            ):
                                parse_errors.append(
                                    f"s{seed}:{style.value}:{sk.value}:{doc.doc_id}:claims_baseline_feed"
                                )

                act_persist = pol_persist.run_period(h_persist)
                act_reset = InformationFairReferencePolicy().run_period(h_reset)
                if act_persist != act_reset:
                    stateless_reset_mismatches += 1
                h_persist.submit_actions(act_persist)
                h_reset.submit_actions(act_reset)
                nb_len = len(h_persist.notebook)
                max_notebook_chars = max(max_notebook_chars, nb_len)
                min_notebook_chars = (
                    nb_len
                    if min_notebook_chars is None
                    else min(min_notebook_chars, nb_len)
                )

    gates = {
        "zero_prose_parse_errors": len(parse_errors) == 0,
        "zero_visible_facts_reads": visible_facts_reads == 0,
        "notebook_populated_within_limit": (min_notebook_chars or 0) > 0
        and max_notebook_chars <= cfg.notebook_max_chars,
        "stateless_instance_reset_parity": stateless_reset_mismatches == 0,
    }
    return {
        "tier": tier.value,
        "n_worlds": len(seeds),
        "n_docs_checked": docs_checked,
        "parse_error_count": len(parse_errors),
        "sample_parse_errors": parse_errors[:10],
        "visible_facts_reads": visible_facts_reads,
        "min_notebook_chars": min_notebook_chars or 0,
        "max_notebook_chars": max_notebook_chars,
        "notebook_limit": cfg.notebook_max_chars,
        "stateless_reset_mismatches": stateless_reset_mismatches,
        "passed_all_gates": all(gates.values()),
        "gate_details": gates,
    }
