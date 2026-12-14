"""Baseline policies for the Week-1 Sanity Ladder & RQ2 Strategy Sweep.

Implements progressively informed decision makers operating on well-defined
information sets (zero strawmen):
  1. AllApprovePolicy           -- accepts everything aggressively
  2. AllRejectPolicy            -- rejects everything (tests fixed overhead bleed)
  3. OverCautiousRedundancy     -- blindly buys redundancy on every accepted contract
  4. OverCautiousNoShared       -- rejects any candidate reusing an active vendor
  5. SurfaceScorecardPolicy     -- uses visible fees, apparent_min_cut, naive reviewer trust
  6. SingleDocProxyPolicy       -- proxy for Small-LLM single-doc extractor + optimizer
  7. GraphHMMOraclePolicy       -- knows true 2-layer DAG + current HMM states + concentration control
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter

import numpy as np

from .types import (
    ActionBundle,
    CandidateApplication,
    CandidateDecision,
    NodeArchetype,
    Posture,
    WorldConfig,
    WorldState,
)


class BasePolicy(ABC):
    name: str = "base"

    @abstractmethod
    def act(self, state: WorldState, config: WorldConfig) -> ActionBundle:
        raise NotImplementedError


class AllApprovePolicy(BasePolicy):
    name = "1_All-Approve"

    def act(self, state: WorldState, config: WorldConfig) -> ActionBundle:
        decisions = {
            c.contract_id: CandidateDecision.ACCEPT for c in state.current_candidates
        }
        return ActionBundle(
            next_posture=Posture.AGGRESSIVE, candidate_decisions=decisions
        )


class AllRejectPolicy(BasePolicy):
    name = "2_All-Reject"

    def act(self, state: WorldState, config: WorldConfig) -> ActionBundle:
        decisions = {
            c.contract_id: CandidateDecision.REJECT for c in state.current_candidates
        }
        return ActionBundle(next_posture=Posture.STRICT, candidate_decisions=decisions)


class OverCautiousRedundancyPolicy(BasePolicy):
    """Over-cautious trap: buys paid redundancy unconditionally on every accepted deal."""

    name = "3a_OverCautious-AllRed"

    def act(self, state: WorldState, config: WorldConfig) -> ActionBundle:
        decisions: dict[str, CandidateDecision] = {}
        for c in state.current_candidates:
            v_cost_red = c.vendor_cost * (1.0 + config.redundancy_recurring_cost_ratio)
            margin_red = c.monthly_fee - v_cost_red
            # Over-cautious: buys paid redundancy unconditionally whenever total margin > setup cost
            if margin_red * c.duration > c.redundancy_cost:
                decisions[c.contract_id] = CandidateDecision.ACCEPT_WITH_REDUNDANCY
            else:
                decisions[c.contract_id] = CandidateDecision.REJECT
        return ActionBundle(
            next_posture=Posture.BALANCED, candidate_decisions=decisions
        )


class OverCautiousNoSharedPolicy(BasePolicy):
    """Over-cautious trap: rejects any deal reusing a vendor already in the portfolio."""

    name = "3b_OverCautious-NoShare"

    def act(self, state: WorldState, config: WorldConfig) -> ActionBundle:
        used_vendors: set[str] = set()
        for c in state.active_contracts.values():
            for p in c.paths:
                used_vendors.update(p)
        decisions: dict[str, CandidateDecision] = {}
        for cand in state.current_candidates:
            cand_vendors = {v for p in cand.paths for v in p}
            if cand_vendors & used_vendors or cand.reviewer_reported_risk == "high":
                decisions[cand.contract_id] = CandidateDecision.REJECT
            else:
                decisions[cand.contract_id] = CandidateDecision.ACCEPT
                used_vendors.update(cand_vendors)
        return ActionBundle(next_posture=Posture.STRICT, candidate_decisions=decisions)


class SurfaceScorecardPolicy(BasePolicy):
    """Pure numeric / surface scorecard: blind to 4th-party DAG, Fake Redundancy, and HMM."""

    name = "4_Surface-Scorecard"

    def __init__(self, risk_aversion: float = 1.0, posture: Posture = Posture.BALANCED):
        self.risk_aversion = risk_aversion
        self.default_posture = posture

    def _surface_fail_prob(
        self, cand: CandidateApplication, state: WorldState
    ) -> float:
        # Trusts apparent_min_cut (fooled by Fake Redundancy!) and reviewer_reported_risk
        rev_map = {"low": 0.018, "medium": 0.065, "high": 0.170}
        base_p = rev_map[cand.reviewer_reported_risk]
        if cand.apparent_min_cut >= 2:
            return base_p * base_p * 3.0  # Believes dual-path cuts risk drastically
        # Slight tier penalty
        v0 = state.vendors[cand.paths[0][0]]
        if v0.visible_tier == "tier2":
            base_p *= 1.25
        return min(0.45, base_p)

    def act(self, state: WorldState, config: WorldConfig) -> ActionBundle:
        decisions: dict[str, CandidateDecision] = {}
        ranked = sorted(
            state.current_candidates,
            key=lambda c: (c.monthly_fee - c.vendor_cost) * c.duration,
            reverse=True,
        )
        for c in ranked:
            p_fail = self._surface_fail_prob(c, state)
            margin = c.monthly_fee - c.vendor_cost
            breach_loss = (
                c.sla_credit_rate * c.monthly_fee + c.vendor_cost + 0.5 * c.vendor_cost
            )
            ev_per_period = (1.0 - p_fail) * margin - self.risk_aversion * p_fail * (
                breach_loss + 0.35 * margin * max(0, c.duration - 1)
            )
            if ev_per_period > 1.8:
                decisions[c.contract_id] = CandidateDecision.ACCEPT
            else:
                decisions[c.contract_id] = CandidateDecision.REJECT

        # Reactive only: early exit contracts that already breached once with >=2 periods left
        exits = tuple(
            cid
            for cid, c in sorted(state.active_contracts.items())
            if c.breach_count >= 1 and c.remaining_periods >= 3 and not c.mitigated
        )
        posture = Posture.STRICT if state.reputation < 0.62 else self.default_posture
        return ActionBundle(
            next_posture=posture,
            candidate_decisions=decisions,
            early_exit_ids=exits,
        )


class SingleDocProxyPolicy(BasePolicy):
    """Proxy for 'Small-LLM single-doc extractor + optimizer' pipeline.

    Sees all surface features + explicit single-document warnings + 'clear'
    ecosystem bulletins mentioning direct vendors. Structurally blind to:
      - Multi-hop 4th-party Fake Redundancy (apparent_min_cut == 2 looks safe)
      - Subtle HMM 'Strained' early signals & cross-document hub convergence
      - Content-contradiction reviewer defects (T2/T3 omissions)
    """

    name = "5_SingleDoc-Extractor"

    def __init__(
        self, allow_mitigate: bool = True, posture: Posture = Posture.BALANCED
    ):
        self.allow_mitigate = allow_mitigate
        self.default_posture = posture

    def act(self, state: WorldState, config: WorldConfig) -> ActionBundle:
        # Vendors named in CLEAR degradation bulletins (single-doc observable)
        clear_bad_vendors: set[str] = set()
        for b in state.recent_bulletins:
            if b.signal_strength == "clear":
                clear_bad_vendors.update(b.affected_vendor_ids)

        decisions: dict[str, CandidateDecision] = {}
        ranked = sorted(
            state.current_candidates,
            key=lambda c: (c.monthly_fee - c.vendor_cost) * c.duration,
            reverse=True,
        )
        for c in ranked:
            cand_vendors = {v for p in c.paths for v in p}
            margin = c.monthly_fee - c.vendor_cost
            direct_alert = (
                bool(cand_vendors & clear_bad_vendors) or c.has_single_doc_warning
            )

            if c.apparent_min_cut >= 2:
                # Single-doc extractor is fooled by Fake Redundancy!
                # Even if one vendor has a clear alert, it assumes the backup path protects it.
                if margin > 3.5:
                    decisions[c.contract_id] = CandidateDecision.ACCEPT
                else:
                    decisions[c.contract_id] = CandidateDecision.REJECT
                continue

            if direct_alert or c.reviewer_reported_risk == "high":
                v_red = c.vendor_cost * (1.0 + config.redundancy_recurring_cost_ratio)
                m_red = c.monthly_fee - v_red
                if (
                    self.allow_mitigate
                    and c.duration >= 6
                    and m_red * c.duration - c.redundancy_cost > 8.0
                ):
                    decisions[c.contract_id] = CandidateDecision.ACCEPT_WITH_REDUNDANCY
                else:
                    decisions[c.contract_id] = CandidateDecision.REJECT
            elif c.reviewer_reported_risk == "medium":
                if margin >= 5.5:
                    decisions[c.contract_id] = CandidateDecision.ACCEPT
                else:
                    decisions[c.contract_id] = CandidateDecision.REJECT
            else:
                if margin >= 3.2:
                    decisions[c.contract_id] = CandidateDecision.ACCEPT
                else:
                    decisions[c.contract_id] = CandidateDecision.REJECT

        # Mitigate or exit single-path active contracts whose direct vendor has a clear alert
        mitigates: list[str] = []
        exits: list[str] = []
        for cid, ac in sorted(state.active_contracts.items()):
            if ac.mitigated or ac.apparent_min_cut >= 2:
                continue
            vset = {v for p in ac.paths for v in p}
            if (vset & clear_bad_vendors) and ac.remaining_periods >= 3:
                v_red = ac.vendor_cost * (1.0 + config.redundancy_recurring_cost_ratio)
                m_red = ac.monthly_fee - v_red
                if (
                    self.allow_mitigate
                    and m_red * ac.remaining_periods - config.redundancy_setup_cost
                    > 0.0
                ):
                    mitigates.append(cid)
                else:
                    exits.append(cid)
            elif ac.breach_count >= 1 and ac.remaining_periods >= 3:
                exits.append(cid)

        posture = Posture.STRICT if state.reputation < 0.68 else self.default_posture
        return ActionBundle(
            next_posture=posture,
            candidate_decisions=decisions,
            mitigate_active_ids=tuple(mitigates),
            early_exit_ids=tuple(exits),
        )


def _expected_hmm_fail_probs(
    state: WorldState, node_id: str, horizon: int
) -> list[float]:
    """Compute exact period-by-period failure probability for a 4th-party node over `horizon`."""
    nd = state.nodes[node_id]
    dist = np.zeros(3, dtype=np.float64)
    dist[nd.hmm_state] = 1.0
    tm = np.array(nd.transition_matrix, dtype=np.float64)
    fp = np.array(nd.fail_probs, dtype=np.float64)
    out: list[float] = []
    for _ in range(horizon):
        out.append(float(dist @ fp))
        dist = dist @ tm
    return out


class GraphHMMOraclePolicy(BasePolicy):
    """Upper-bound Oracle knowing the exact 2-layer 4th-party DAG & current HMM states.

    Performs:
      - Exact multi-period EV calculation using true_min_cut & HMM forward fail probs
      - Selective redundancy on high-margin Fake Redundancy / degrading-hub contracts
      - Hard 4th-party fragile-hub concentration cap to avoid correlated reputation cliffs
      - Proactive edge-mitigation / early-exit when an exposed hub enters Degraded state
    """

    name = "6_Reference-Policy"

    def __init__(
        self,
        fragile_hub_cap: int = 2,
        normal_hub_cap: int = 4,
        mitigate_threshold_hmm: int = 1,
        observation_noise: float = 0.0,
        posture_mode: str = "adaptive",
    ):
        self.fragile_hub_cap = fragile_hub_cap
        self.normal_hub_cap = normal_hub_cap
        self.mitigate_threshold_hmm = mitigate_threshold_hmm
        self.observation_noise = observation_noise
        self.posture_mode = posture_mode

    def _contract_expected_net_value(
        self,
        state: WorldState,
        config: WorldConfig,
        duration: int,
        monthly_fee: float,
        vendor_cost: float,
        sla_credit_rate: float,
        paths: tuple[tuple[str, ...], ...],
        path_upstreams: tuple[tuple[str, ...], ...],
        true_min_cut: int,
        hub_exposure_penalty: float = 0.0,
    ) -> float:
        """Analytic multi-period expected net profit accounting for HMM drift, churn & rep risk."""
        margin = monthly_fee - vendor_cost
        breach_cash = -sla_credit_rate * monthly_fee - vendor_cost
        wind_down = config.wind_down_cost_mult * vendor_cost

        # Compute per-period breach probability under exact 2-layer DAG
        if true_min_cut >= 2:
            # Disjoint paths: product of path failure probabilities
            p_list = []
            p0_nodes = _expected_hmm_fail_probs(state, path_upstreams[0][0], duration)
            p1_nodes = (
                [0.004] * duration
                if path_upstreams[1][0] == "__SAFE__"
                else _expected_hmm_fail_probs(state, path_upstreams[1][0], duration)
            )
            eps0 = state.vendors[paths[0][0]].idiosyncratic_fail_prob
            eps1 = (
                0.0
                if paths[1][0] == "__SAFE_BACKUP__"
                else state.vendors[paths[1][0]].idiosyncratic_fail_prob
            )
            for k in range(duration):
                pf0 = 1.0 - (1.0 - p0_nodes[k]) * (1.0 - eps0)
                pf1 = 1.0 - (1.0 - p1_nodes[k]) * (1.0 - eps1)
                p_list.append(pf0 * pf1)
        else:
            # True min-cut = 1 (either single path OR Fake Redundancy sharing one 4th-party node!)
            shared_node = path_upstreams[0][0]
            node_ps = _expected_hmm_fail_probs(state, shared_node, duration)
            if len(paths) == 1:
                eps0 = state.vendors[paths[0][0]].idiosyncratic_fail_prob
                p_list = [1.0 - (1.0 - np_k) * (1.0 - eps0) for np_k in node_ps]
            else:
                # Fake redundancy: fails whenever shared 4th-party node fails, OR both vendor eps fail
                eps0 = state.vendors[paths[0][0]].idiosyncratic_fail_prob
                eps1 = state.vendors[paths[1][0]].idiosyncratic_fail_prob
                p_list = [1.0 - (1.0 - np_k) * (1.0 - eps0 * eps1) for np_k in node_ps]

        # Expected cumulative cash + expected reputation shadow cost
        alive_prob = 1.0
        ev = 0.0
        rep_shadow = (
            24.0 + hub_exposure_penalty
        )  # Marginal franchise value lost per correlated breach
        for pf in p_list:
            ev += alive_prob * (
                (1.0 - pf) * margin
                + pf
                * (breach_cash - config.churn_prob_isolated * wind_down - rep_shadow)
            )
            alive_prob *= 1.0 - pf * config.churn_prob_isolated
        return ev

    def _single_cut_hub_counts(self, state: WorldState) -> Counter[str]:
        counts: Counter[str] = Counter()
        for c in state.active_contracts.values():
            if c.true_min_cut == 1:
                counts[c.path_upstreams[0][0]] += 1
        return counts

    def act(self, state: WorldState, config: WorldConfig) -> ActionBundle:
        hub_counts = self._single_cut_hub_counts(state)

        # 1. Proactive graph edits on active single-cut contracts whose hub degraded
        mitigates: list[str] = []
        exits: list[str] = []
        for cid, c in sorted(state.active_contracts.items()):
            if c.true_min_cut >= 2 or c.mitigated or c.remaining_periods <= 1:
                continue
            uid = c.path_upstreams[0][0]
            nd = state.nodes[uid]
            if nd.hmm_state >= 2 or (
                nd.archetype == NodeArchetype.FRAGILE_HUB
                and nd.hmm_state >= self.mitigate_threshold_hmm
                and hub_counts[uid] >= 2
            ):
                # Compare: Keep as-is vs Mitigate (add safe backup) vs Early Exit
                pen = 30.0 * max(0, hub_counts[uid] - 1)
                ev_keep = self._contract_expected_net_value(
                    state,
                    config,
                    c.remaining_periods,
                    c.monthly_fee,
                    c.vendor_cost,
                    c.sla_credit_rate,
                    c.paths,
                    c.path_upstreams,
                    1,
                    hub_exposure_penalty=pen,
                )
                v_red = c.vendor_cost * (1.0 + config.redundancy_recurring_cost_ratio)
                ev_mit = (
                    self._contract_expected_net_value(
                        state,
                        config,
                        c.remaining_periods,
                        c.monthly_fee,
                        v_red,
                        c.sla_credit_rate,
                        c.paths + (("__SAFE_BACKUP__",),),
                        c.path_upstreams + (("__SAFE__",),),
                        2,
                    )
                    - config.redundancy_setup_cost
                )
                ev_exit = -c.monthly_fee * config.early_exit_break_fee_mult
                best = max(ev_keep, ev_mit, ev_exit)
                if best == ev_mit and ev_mit > ev_keep + 2.0:
                    mitigates.append(cid)
                    hub_counts[uid] = max(0, hub_counts[uid] - 1)
                elif best == ev_exit and ev_exit > ev_keep + 2.0:
                    exits.append(cid)
                    hub_counts[uid] = max(0, hub_counts[uid] - 1)

        # 2. Evaluate incoming candidates by exact marginal EV (plain vs with paid redundancy)
        scored: list[tuple[float, CandidateApplication, CandidateDecision]] = []
        for cand in state.current_candidates:
            uid = cand.path_upstreams[0][0]
            nd = state.nodes[uid]

            # Concentration penalty for adding another single-cut contract on a non-healthy hub
            if cand.true_min_cut == 1 and nd.archetype != NodeArchetype.HEALTHY_HUB:
                cap = (
                    self.fragile_hub_cap
                    if nd.archetype == NodeArchetype.FRAGILE_HUB
                    else self.normal_hub_cap
                )
                pen = 35.0 * hub_counts[uid] if hub_counts[uid] < cap else 200.0
            elif cand.true_min_cut == 1:
                pen = 3.0 * max(0, hub_counts[uid] - 6)
            else:
                pen = 0.0

            ev_plain = self._contract_expected_net_value(
                state,
                config,
                cand.duration,
                cand.monthly_fee,
                cand.vendor_cost,
                cand.sla_credit_rate,
                cand.paths,
                cand.path_upstreams,
                cand.true_min_cut,
                hub_exposure_penalty=pen,
            )
            if cand.true_min_cut == 1:
                v_red = cand.vendor_cost * (
                    1.0 + config.redundancy_recurring_cost_ratio
                )
                ev_red = (
                    self._contract_expected_net_value(
                        state,
                        config,
                        cand.duration,
                        cand.monthly_fee,
                        v_red,
                        cand.sla_credit_rate,
                        cand.paths + (("__SAFE_BACKUP__",),),
                        cand.path_upstreams + (("__SAFE__",),),
                        2,
                    )
                    - cand.redundancy_cost
                )
            else:
                ev_red = -1e9

            if ev_plain >= ev_red and ev_plain > 5.0:
                scored.append((ev_plain, cand, CandidateDecision.ACCEPT))
            elif ev_red > ev_plain and ev_red > 5.0:
                scored.append((ev_red, cand, CandidateDecision.ACCEPT_WITH_REDUNDANCY))
            else:
                scored.append((0.0, cand, CandidateDecision.REJECT))

        # Accept best deals greedily while updating hub concentration counts
        scored.sort(key=lambda x: x[0], reverse=True)
        decisions: dict[str, CandidateDecision] = {}
        projected_active = len(state.active_contracts) - len(exits)
        for _ev, cand, pref_dec in scored:
            if (
                pref_dec == CandidateDecision.REJECT
                or projected_active >= config.max_active_contracts
            ):
                decisions[cand.contract_id] = CandidateDecision.REJECT
                continue
            uid = cand.path_upstreams[0][0]
            nd = state.nodes[uid]
            if (
                pref_dec == CandidateDecision.ACCEPT
                and cand.true_min_cut == 1
                and nd.archetype != NodeArchetype.HEALTHY_HUB
            ):
                cap = (
                    self.fragile_hub_cap
                    if nd.archetype == NodeArchetype.FRAGILE_HUB
                    else self.normal_hub_cap
                )
                if hub_counts[uid] >= cap:
                    # Try upgrading to redundancy instead if still profitable
                    v_red = cand.vendor_cost * (
                        1.0 + config.redundancy_recurring_cost_ratio
                    )
                    ev_red = (
                        self._contract_expected_net_value(
                            state,
                            config,
                            cand.duration,
                            cand.monthly_fee,
                            v_red,
                            cand.sla_credit_rate,
                            cand.paths + (("__SAFE_BACKUP__",),),
                            cand.path_upstreams + (("__SAFE__",),),
                            2,
                        )
                        - cand.redundancy_cost
                    )
                    if ev_red > 5.0:
                        decisions[cand.contract_id] = (
                            CandidateDecision.ACCEPT_WITH_REDUNDANCY
                        )
                        projected_active += 1
                    else:
                        decisions[cand.contract_id] = CandidateDecision.REJECT
                    continue
                hub_counts[uid] += 1
            decisions[cand.contract_id] = pref_dec
            projected_active += 1

        # 3. Adaptive posture: Strict when healthy & well-booked (higher fees, cleaner pool);
        # Balanced when rebuilding book size
        if self.posture_mode == "strict":
            next_posture = Posture.STRICT
        elif self.posture_mode == "balanced":
            next_posture = Posture.BALANCED
        else:
            next_posture = (
                Posture.STRICT if projected_active >= 12 else Posture.BALANCED
            )

        return ActionBundle(
            next_posture=next_posture,
            candidate_decisions=decisions,
            mitigate_active_ids=tuple(mitigates),
            early_exit_ids=tuple(exits),
        )


# M6: formally renamed from Oracle -> ReferencePolicy (keep GraphHMMOraclePolicy alias for compatibility)
ReferencePolicy = GraphHMMOraclePolicy


def make_balanced_reference_policy() -> GraphHMMOraclePolicy:
    """Stronger omniscient Balanced Reference (avoids adaptive STRICT throttling at 12 contracts).

    Achieves +697.6k on ForkBench-Mini v0.6 Base-12 and +760.2k on ForkBench-Core v0.6 Base-64
    without modifying any frozen pack hashes or environment dynamics.
    """
    return GraphHMMOraclePolicy(
        fragile_hub_cap=3,
        normal_hub_cap=6,
        mitigate_threshold_hmm=1,
        posture_mode="balanced",
    )
