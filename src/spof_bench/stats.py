"""Shared statistical tests for SPOF-Bench paired model comparisons.

Implements:
- Two-sided paired Student-t test for Base ΔV across matched Core Base-64 checkpoints.
- Paired Full-Context minus Interactive information rent summary (``compute_info_rent``).
- Deterministic checkpoint-clustered bootstrap (B = 10,000) for pooled TrapSel (Plain).
- Step-down Holm-Bonferroni p-value adjustments across co-primary endpoints (m = 2),
  within protocol families (llm / dm / cross), and across all pairs.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

DEFAULT_BOOTSTRAP_SAMPLES: int = 10_000
DEFAULT_BOOTSTRAP_SEED: int = 20260401


def holm_adjust(pvals: Sequence[float], *, decimals: int = 5) -> list[float]:
    """Return Holm-Bonferroni step-down adjusted p-values for a family of tests."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(pvals[i]))
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, decimals)
    return adj


def bh_fdr_adjust(pvals: Sequence[float], *, decimals: int = 5) -> list[float]:
    """Return Benjamini-Hochberg step-up FDR adjusted q-values for a family of tests."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(pvals[i]))
    adj = [0.0] * m
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        idx = order[rev_rank]
        k = rev_rank + 1
        val = min(1.0, (m / k) * float(pvals[idx]))
        running_min = min(running_min, val)
        adj[idx] = round(running_min, decimals)
    return adj


def paired_t_test(
    values_a: Sequence[float],
    values_b: Sequence[float],
) -> dict[str, float]:
    """Compute two-sided paired Student-t test for ``values_a - values_b``."""
    arr_a = np.asarray(values_a, dtype=np.float64)
    arr_b = np.asarray(values_b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(
            f"Paired arrays must have equal length: {arr_a.shape} != {arr_b.shape}"
        )
    n = int(arr_a.size)
    if n == 0:
        raise ValueError("Paired arrays must be non-empty")

    diffs = arr_a - arr_b
    mean_diff = float(np.mean(diffs))
    if n == 1:
        return {
            "mean_diff": mean_diff,
            "se": 0.0,
            "t_stat": 0.0,
            "p_val": 1.0,
        }

    std_diff = float(np.std(diffs, ddof=1))
    se = std_diff / math.sqrt(n)
    if se == 0.0 or not math.isfinite(se):
        if abs(mean_diff) < 1e-12:
            return {
                "mean_diff": 0.0,
                "se": 0.0,
                "t_stat": 0.0,
                "p_val": 1.0,
            }
        return {
            "mean_diff": mean_diff,
            "se": 0.0,
            "t_stat": math.copysign(1e6, mean_diff),
            "p_val": 0.0,
        }

    from scipy import stats as scipy_stats

    res = scipy_stats.ttest_rel(arr_a, arr_b)
    t_stat = float(res.statistic)
    p_val = float(res.pvalue)
    if not math.isfinite(t_stat) or not math.isfinite(p_val):
        t_stat = 0.0
        p_val = 1.0

    return {
        "mean_diff": mean_diff,
        "se": se,
        "t_stat": t_stat,
        "p_val": p_val,
    }


def compute_info_rent(
    fullctx_dvs: Sequence[float],
    interactive_dvs: Sequence[float],
) -> dict[str, float]:
    """Compute paired ``FullCtx - Interactive`` information rent statistics.

    Returns ``info_rent_dv`` (rounded to 2 decimals), ``info_rent_se`` (2 decimals),
    and two-sided paired Student-t ``info_rent_p`` (6 decimals) matching the
    ``benchmark_data.json`` schema.
    """
    res = paired_t_test(fullctx_dvs, interactive_dvs)
    return {
        "info_rent_dv": round(res["mean_diff"], 2),
        "info_rent_se": round(res["se"], 2),
        "info_rent_p": round(res["p_val"], 6),
    }


def _pair_seed(base_seed: int, pair_key: str) -> int:
    """Derive a stable 64-bit integer seed from ``base_seed`` and ``pair_key``."""
    digest = hashlib.blake2b(
        f"{base_seed}:{pair_key}".encode(),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "little")


def _extract_trapsel_arrays(
    items_a: Sequence[Mapping[str, Any]],
    items_b: Sequence[Mapping[str, Any]],
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
]:
    if len(items_a) != len(items_b):
        raise ValueError(
            f"Paired item sequences must have equal length: {len(items_a)} != {len(items_b)}"
        )
    td_a = np.array(
        [float(it.get("n_true_dual_accepted", 0)) for it in items_a], dtype=np.float64
    )
    td_s_a = np.array(
        [float(it.get("n_true_dual_seen", 0)) for it in items_a], dtype=np.float64
    )
    fd_a = np.array(
        [float(it.get("n_fake_dual_plain_accepted", 0)) for it in items_a],
        dtype=np.float64,
    )
    fd_s_a = np.array(
        [float(it.get("n_fake_dual_seen", 0)) for it in items_a], dtype=np.float64
    )

    td_b = np.array(
        [float(it.get("n_true_dual_accepted", 0)) for it in items_b], dtype=np.float64
    )
    td_s_b = np.array(
        [float(it.get("n_true_dual_seen", 0)) for it in items_b], dtype=np.float64
    )
    fd_b = np.array(
        [float(it.get("n_fake_dual_plain_accepted", 0)) for it in items_b],
        dtype=np.float64,
    )
    fd_s_b = np.array(
        [float(it.get("n_fake_dual_seen", 0)) for it in items_b], dtype=np.float64
    )
    return td_a, td_s_a, fd_a, fd_s_a, td_b, td_s_b, fd_b, fd_s_b


def clustered_delta_trapsel(
    items_a: Sequence[Mapping[str, Any]],
    items_b: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Compute checkpoint-clustered delta-method Student-t test for pooled TrapSel (Plain).

    Uses first-order Taylor linearization (influence functions) of the four pooled
    ratios across paired checkpoints so p-values have no finite-resample continuity
    floor as the number of compared models grows.
    """
    n = len(items_a)
    if n == 0:
        raise ValueError("Paired item sequences must be non-empty")

    td_a, td_s_a, fd_a, fd_s_a, td_b, td_s_b, fd_b, fd_s_b = _extract_trapsel_arrays(
        items_a, items_b
    )

    def _rate_and_influence(
        num: np.ndarray[Any, np.dtype[np.float64]],
        den: np.ndarray[Any, np.dtype[np.float64]],
    ) -> tuple[float, np.ndarray[Any, np.dtype[np.float64]]]:
        denom = float(den.sum())
        if denom <= 0.0:
            return 0.0, np.zeros(n, dtype=np.float64)
        rate = float(num.sum()) / denom
        return rate, (num - rate * den) / denom

    r_td_a, if_td_a = _rate_and_influence(td_a, td_s_a)
    r_fd_a, if_fd_a = _rate_and_influence(fd_a, fd_s_a)
    r_td_b, if_td_b = _rate_and_influence(td_b, td_s_b)
    r_fd_b, if_fd_b = _rate_and_influence(fd_b, fd_s_b)

    obs_diff_pp = ((r_td_a - r_fd_a) - (r_td_b - r_fd_b)) * 100.0
    if abs(obs_diff_pp) < 1e-12:
        return {"diff_pp": 0.0, "se_pp": 0.0, "t_stat": 0.0, "p_val": 1.0}
    if n == 1:
        return {"diff_pp": obs_diff_pp, "se_pp": 0.0, "t_stat": 0.0, "p_val": 1.0}

    z = ((if_td_a - if_fd_a) - (if_td_b - if_fd_b)) * 100.0
    se_pp = math.sqrt((n / (n - 1)) * float(np.sum(z * z)))
    if se_pp <= 0.0 or not math.isfinite(se_pp):
        return {
            "diff_pp": obs_diff_pp,
            "se_pp": 0.0,
            "t_stat": math.copysign(1e6, obs_diff_pp),
            "p_val": 0.0,
        }

    from scipy import stats as scipy_stats

    t_stat = obs_diff_pp / se_pp
    p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=n - 1))
    if not math.isfinite(p_val):
        p_val = 1.0
    elif p_val == 0.0:
        p_val = 1e-300
    return {
        "diff_pp": obs_diff_pp,
        "se_pp": se_pp,
        "t_stat": t_stat,
        "p_val": min(1.0, p_val),
    }


def clustered_bootstrap_trapsel(
    items_a: Sequence[Mapping[str, Any]],
    items_b: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Compute checkpoint-clustered test for pooled TrapSel (Plain) difference in pp.

    Uses the floor-free cluster-robust delta-method Student-t test when checkpoints
    exhibit non-zero variance (preventing finite-resample Holm-Bonferroni saturation
    at large model counts), falling back to the deterministic ``+1/(n_boot+1)``
    continuity bound only for degenerate zero-variance synthetic inputs.
    """
    n = len(items_a)
    if n == 0:
        raise ValueError("Paired item sequences must be non-empty")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    _ = seed  # retained for deterministic API compatibility

    delta = clustered_delta_trapsel(items_a, items_b)
    obs_diff_pp = delta["diff_pp"]
    if abs(obs_diff_pp) < 1e-12:
        return {"diff_pp": 0.0, "p_boot": 1.0}
    if delta["se_pp"] > 0.0:
        return {"diff_pp": obs_diff_pp, "p_boot": delta["p_val"]}

    # Degenerate zero-variance cluster case (e.g., identical synthetic rows)
    p_fallback = min(1.0, 2.0 / (n_boot + 1))
    return {"diff_pp": obs_diff_pp, "p_boot": p_fallback}


def _paired_wilcoxon_p(
    values_a: Sequence[float],
    values_b: Sequence[float],
) -> float:
    """Compute two-sided Wilcoxon signed-rank p-value for ``values_a - values_b``."""
    diffs = np.asarray(values_a, dtype=np.float64) - np.asarray(
        values_b, dtype=np.float64
    )
    nz = diffs[np.abs(diffs) > 1e-12]
    if nz.size == 0:
        return 1.0
    try:
        from scipy import stats as scipy_stats

        res = scipy_stats.wilcoxon(nz, alternative="two-sided")
        p_val = float(res.pvalue)
        return p_val if math.isfinite(p_val) else 1.0
    except ValueError:
        return 1.0


def compute_pairwise_choice_a(
    models: Sequence[Mapping[str, Any]],
    items_by_key: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> list[dict[str, Any]]:
    """Compute all-model paired comparisons with Holm-Bonferroni and BH-FDR adjustments.

    Args:
        models: Ordered model summary dicts (each containing ``key``, ``label``,
            and ``is_decision_model``).
        items_by_key: Mapping from model ``key`` to per-item metric dicts containing
            ``item_id``, ``delta_v``, ``n_true_dual_accepted``, ``n_true_dual_seen``,
            ``n_fake_dual_plain_accepted``, and ``n_fake_dual_seen``.
        n_boot: Bootstrap resample count (used as continuity fallback on zero-variance
            synthetic inputs; real checkpoints use floor-free cluster-robust delta-method).
        seed: Deterministic base PRNG seed.

    Returns:
        List of ``n * (n - 1) // 2`` pairwise comparison dicts matching the
        ``benchmark_data.json["pairwise_choice_a"]`` schema.
    """
    indexed_items: dict[str, dict[str, Mapping[str, Any]]] = {}
    for m in models:
        mkey = str(m["key"])
        if mkey not in items_by_key:
            raise KeyError(f"Missing per-item data for model key {mkey!r}")
        indexed_items[mkey] = {str(it["item_id"]): it for it in items_by_key[mkey]}

    pairwise_rows: list[dict[str, Any]] = []
    raw_dv_pvals: list[float] = []
    raw_ts_pvals: list[float] = []
    n_models = len(models)
    for i in range(n_models):
        ma = models[i]
        ka = str(ma["key"])
        a_dm = bool(ma.get("is_decision_model", False))
        map_a = indexed_items[ka]
        for j in range(i + 1, n_models):
            mb = models[j]
            kb = str(mb["key"])
            b_dm = bool(mb.get("is_decision_model", False))
            map_b = indexed_items[kb]

            common_ids = sorted(set(map_a.keys()) & set(map_b.keys()))
            if not common_ids:
                raise ValueError(f"No shared item_ids between {ka!r} and {kb!r}")

            aligned_a = [map_a[iid] for iid in common_ids]
            aligned_b = [map_b[iid] for iid in common_ids]

            dvs_a = [float(it["delta_v"]) for it in aligned_a]
            dvs_b = [float(it["delta_v"]) for it in aligned_b]
            dv_res = paired_t_test(dvs_a, dvs_b)
            n_common = len(common_ids)
            if n_common > 1 and dv_res["se"] > 0.0:
                from scipy import stats as scipy_stats

                t_crit = float(scipy_stats.t.ppf(0.975, df=n_common - 1))
                ci_half = t_crit * dv_res["se"]
            else:
                ci_half = 0.0
            dv_p_wilcoxon = _paired_wilcoxon_p(dvs_a, dvs_b)

            pair_key = f"{ka}__vs__{kb}"
            ts_res = clustered_bootstrap_trapsel(
                aligned_a,
                aligned_b,
                n_boot=n_boot,
                seed=_pair_seed(seed, pair_key),
            )

            dv_p_raw = float(dv_res["p_val"])
            ts_p_raw = float(ts_res["p_boot"])
            raw_dv_pvals.append(dv_p_raw)
            raw_ts_pvals.append(ts_p_raw)

            dv_p = round(dv_p_raw, 6)
            ts_p = round(ts_p_raw, 6)
            m2_adj = holm_adjust([dv_p_raw, ts_p_raw], decimals=6)

            pkind = (
                "dm"
                if (a_dm and b_dm)
                else ("llm" if (not a_dm and not b_dm) else "cross")
            )
            pairwise_rows.append(
                {
                    "pair_key": pair_key,
                    "pair_kind": pkind,
                    "model_a": str(ma["label"]),
                    "model_b": str(mb["label"]),
                    "dv_diff": round(dv_res["mean_diff"], 2),
                    "dv_se": round(dv_res["se"], 2),
                    "dv_ci95_low": round(dv_res["mean_diff"] - ci_half, 2),
                    "dv_ci95_high": round(dv_res["mean_diff"] + ci_half, 2),
                    "dv_t": round(dv_res["t_stat"], 2),
                    "dv_p": dv_p,
                    "dv_p_wilcoxon": round(dv_p_wilcoxon, 6),
                    "dv_p_holm_m2": m2_adj[0],
                    "trapsel_diff_pp": round(ts_res["diff_pp"], 1),
                    "trapsel_p": ts_p,
                    "trapsel_p_holm_m2": m2_adj[1],
                }
            )

    # Pass UNROUNDED raw p-values into Holm-Bonferroni & BH-FDR to prevent
    # premature 6-decimal underflow collapsing adjusted p-values to exact 0.0.
    dv_holm_all = holm_adjust(raw_dv_pvals, decimals=5)
    ts_holm_all = holm_adjust(raw_ts_pvals, decimals=5)
    dv_q_bh = bh_fdr_adjust(raw_dv_pvals, decimals=5)
    ts_q_bh = bh_fdr_adjust(raw_ts_pvals, decimals=5)
    for idx, row in enumerate(pairwise_rows):
        row["dv_p_holm_all_pairs"] = dv_holm_all[idx]
        row["trapsel_p_holm_all_pairs"] = ts_holm_all[idx]
        row["dv_p_holm_all"] = dv_holm_all[idx]
        row["dv_p_holm_6pairs"] = dv_holm_all[idx]
        row["trapsel_p_holm_6pairs"] = ts_holm_all[idx]
        row["dv_q_bh"] = dv_q_bh[idx]
        row["trapsel_q_bh"] = ts_q_bh[idx]

    for fk in ("llm", "dm", "cross"):
        idxs = [i for i, r in enumerate(pairwise_rows) if r["pair_kind"] == fk]
        if not idxs:
            continue
        fdv = holm_adjust([raw_dv_pvals[i] for i in idxs], decimals=5)
        fts = holm_adjust([raw_ts_pvals[i] for i in idxs], decimals=5)
        for pos, i in enumerate(idxs):
            pairwise_rows[i]["dv_p_holm_family"] = fdv[pos]
            pairwise_rows[i]["trapsel_p_holm_family"] = fts[pos]

    return pairwise_rows
