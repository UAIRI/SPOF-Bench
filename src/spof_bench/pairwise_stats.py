"""Shared pairwise statistical comparison builder for SPOF-Bench leaderboards.

Computes all N*(N-1)/2 paired model comparisons for ``pairwise_choice_a`` from
verified ``results/submissions/*.submission.json`` artifacts:
  - Paired two-sided ``delta_v`` t-tests (``dv_diff``, ``dv_se``, ``dv_t``, ``dv_p``).
  - Deterministic fixed-seed paired item-clustered bootstrap p-values for pooled
    ``trap_sel_plain`` (``trapsel_diff_pp``, ``trapsel_p``).
  - Two-endpoint Holm-Bonferroni per pair (``dv_p_holm_m2``, ``trapsel_p_holm_m2``).
  - Holm-Bonferroni adjustment across all pairs and within ``llm``, ``dm``, and
    ``cross`` protocol families matching ``scripts/build_site_data.py`` and
    ``site/assets/methodology.js``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

DEFAULT_N_BOOT: int = 10_000
DEFAULT_BOOT_SEED: int = 42


def holm_adjust(pvals: Sequence[float], *, decimals: int = 5) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values across all comparisons in a family."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, decimals)
    return adj


def resolve_submission_path(
    model_key: str,
    *,
    is_decision_model: bool,
    submissions_dir: Path,
) -> Path | None:
    """Resolve a ``v07_models`` key to its ``*.submission.json`` path.

    Decision model leaderboard keys carry a ``-dm`` suffix (e.g. ``clef-2-dm``)
    while their verified submission files may omit that suffix
    (``clef-2.submission.json``). Both exact and stripped-suffix names are checked.
    """
    candidates = [submissions_dir / f"{model_key}.submission.json"]
    if is_decision_model and model_key.endswith("-dm"):
        candidates.append(submissions_dir / f"{model_key[:-3]}.submission.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_submission_items_by_key(
    models: Sequence[Mapping[str, Any]],
    submissions_dir: Path,
    *,
    extra_items_by_key: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load per-item records for every model in ``models`` from verified submissions."""
    items_by_key: dict[str, list[dict[str, Any]]] = {}
    missing: list[str] = []

    for model in models:
        key = str(model["key"])
        if extra_items_by_key is not None and key in extra_items_by_key:
            items_by_key[key] = [dict(r) for r in extra_items_by_key[key]]
            continue
        is_dm = bool(model.get("is_decision_model"))
        sub_path = resolve_submission_path(
            key, is_decision_model=is_dm, submissions_dir=submissions_dir
        )
        if sub_path is None:
            missing.append(key)
            continue
        payload = json.loads(sub_path.read_text(encoding="utf-8"))
        raw_items = payload.get("items")
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError(
                f"Submission {sub_path} contains no items for model {key!r}"
            )
        items_by_key[key] = [dict(r) for r in raw_items]

    if missing:
        raise FileNotFoundError(
            f"Missing submission file(s) in {submissions_dir} for model key(s): {missing}"
        )
    return items_by_key


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.divide(
        num,
        den,
        out=np.zeros(num.shape, dtype=np.float64),
        where=den > 0,
    )


def _trapsel_from_counts(counts: np.ndarray) -> np.ndarray:
    """Compute pooled ``trap_sel_plain = true_accept_rate - fake_plain_accept_rate``.

    ``counts`` has last dimension 4:
    ``(n_true_dual_accepted, n_true_dual_seen, n_fake_dual_plain_accepted, n_fake_dual_seen)``.
    """
    true_rate = _safe_div(counts[..., 0], counts[..., 1])
    fake_rate = _safe_div(counts[..., 2], counts[..., 3])
    return true_rate - fake_rate


def _extract_model_arrays(
    items: Sequence[Mapping[str, Any]],
    shared_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(delta_v_arr, trapsel_counts_arr)`` aligned to ``shared_ids``."""
    by_id = {str(r["item_id"]): r for r in items}
    n = len(shared_ids)
    dvs = np.empty(n, dtype=np.float64)
    counts = np.empty((n, 4), dtype=np.int64)
    for idx, iid in enumerate(shared_ids):
        rec = by_id[iid]
        dvs[idx] = float(rec["delta_v"])
        fa_any = int(rec.get("n_fake_dual_accepted", 0))
        counts[idx] = (
            int(rec.get("n_true_dual_accepted", 0)),
            int(rec.get("n_true_dual_seen", 0)),
            int(rec.get("n_fake_dual_plain_accepted", fa_any)),
            int(rec.get("n_fake_dual_seen", 0)),
        )
    return dvs, counts


def _bootstrap_trapsel_rates(
    counts: np.ndarray,
    boot_idx: np.ndarray,
) -> np.ndarray:
    """Compute bootstrapped pooled ``trap_sel_plain`` rates for one model."""
    n_boot, n_items = boot_idx.shape
    max_chunk_elems = 1_000_000
    if n_boot * n_items <= max_chunk_elems:
        totals = counts[boot_idx].sum(axis=1)
        return _trapsel_from_counts(totals)

    rates = np.empty(n_boot, dtype=np.float64)
    chunk = max(1, max_chunk_elems // max(1, n_items))
    for start in range(0, n_boot, chunk):
        stop = min(start + chunk, n_boot)
        totals = counts[boot_idx[start:stop]].sum(axis=1)
        rates[start:stop] = _trapsel_from_counts(totals)
    return rates


def _bootstrap_two_sided_p(boot_diffs: np.ndarray) -> float:
    """Compute two-sided paired bootstrap p-value with +1/(B+1) continuity adjustment."""
    n_boot = len(boot_diffs)
    if n_boot == 0:
        return 1.0
    p_le = (int(np.sum(boot_diffs <= 0.0)) + 1) / (n_boot + 1)
    p_ge = (int(np.sum(boot_diffs >= 0.0)) + 1) / (n_boot + 1)
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def compute_pairwise_choice_a(
    models: Sequence[Mapping[str, Any]],
    items_by_key: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    group: str = "base",
    n_boot: int = DEFAULT_N_BOOT,
    boot_seed: int = DEFAULT_BOOT_SEED,
) -> list[dict[str, Any]]:
    """Compute all ``N*(N-1)/2`` pairwise rows for ``pairwise_choice_a``."""
    filtered_by_key: dict[str, list[Mapping[str, Any]]] = {}
    id_sets: dict[str, set[str]] = {}
    for model in models:
        key = str(model["key"])
        raw_items = items_by_key.get(key)
        if raw_items is None:
            raise KeyError(f"No items provided for model key {key!r}")
        grp_items = [r for r in raw_items if str(r.get("group", "base")) == group]
        filtered_by_key[key] = grp_items
        id_sets[key] = {str(r["item_id"]) for r in grp_items}

    # Fast path when all models share the exact same item_id set (the standard
    # Core Base-64 case): precompute deterministic bootstrap rates once per model.
    all_keys = [str(m["key"]) for m in models]
    common_ids: list[str] | None = None
    if all_keys:
        first_set = id_sets[all_keys[0]]
        if first_set and all(id_sets[k] == first_set for k in all_keys[1:]):
            common_ids = sorted(first_set)

    precomputed_dvs: dict[str, np.ndarray] = {}
    precomputed_counts: dict[str, np.ndarray] = {}
    precomputed_boot_ts: dict[str, np.ndarray] = {}
    if common_ids is not None:
        rng = np.random.default_rng(boot_seed)
        shared_boot_idx = rng.integers(
            0, len(common_ids), size=(n_boot, len(common_ids))
        )
        for key in all_keys:
            dvs, counts = _extract_model_arrays(filtered_by_key[key], common_ids)
            precomputed_dvs[key] = dvs
            precomputed_counts[key] = counts
            precomputed_boot_ts[key] = _bootstrap_trapsel_rates(counts, shared_boot_idx)

    pairwise_rows: list[dict[str, Any]] = []
    n_models = len(models)
    for i in range(n_models):
        ma = models[i]
        ka = str(ma["key"])
        a_dm = bool(ma.get("is_decision_model"))
        for j in range(i + 1, n_models):
            mb = models[j]
            kb = str(mb["key"])
            b_dm = bool(mb.get("is_decision_model"))
            pkind = (
                "dm"
                if (a_dm and b_dm)
                else ("llm" if (not a_dm and not b_dm) else "cross")
            )

            if common_ids is not None:
                dvs_a = precomputed_dvs[ka]
                dvs_b = precomputed_dvs[kb]
                counts_a = precomputed_counts[ka]
                counts_b = precomputed_counts[kb]
                boot_ts_diff = precomputed_boot_ts[ka] - precomputed_boot_ts[kb]
            else:
                shared = sorted(id_sets[ka] & id_sets[kb])
                if not shared:
                    raise ValueError(
                        f"No shared {group!r} items between {ka!r} and {kb!r}"
                    )
                dvs_a, counts_a = _extract_model_arrays(filtered_by_key[ka], shared)
                dvs_b, counts_b = _extract_model_arrays(filtered_by_key[kb], shared)
                pair_rng = np.random.default_rng(boot_seed)
                pair_idx = pair_rng.integers(0, len(shared), size=(n_boot, len(shared)))
                boot_ts_diff = _bootstrap_trapsel_rates(
                    counts_a, pair_idx
                ) - _bootstrap_trapsel_rates(counts_b, pair_idx)

            diffs = dvs_a - dvs_b
            n_eff = len(diffs)
            mean_d = float(diffs.mean())
            se_d = float(diffs.std(ddof=1) / np.sqrt(n_eff)) if n_eff > 1 else 0.0
            if n_eff > 1 and se_d > 1e-9:
                t_stat = mean_d / se_d
                dv_p = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=n_eff - 1))
            else:
                t_stat = 0.0
                dv_p = 1.0

            obs_ts_a = float(_trapsel_from_counts(counts_a.sum(axis=0)))
            obs_ts_b = float(_trapsel_from_counts(counts_b.sum(axis=0)))
            ts_diff_pp = (obs_ts_a - obs_ts_b) * 100.0
            ts_p = _bootstrap_two_sided_p(boot_ts_diff)

            m2_adj = holm_adjust([dv_p, ts_p], decimals=6)

            pairwise_rows.append(
                {
                    "pair_key": f"{ka}__vs__{kb}",
                    "pair_kind": pkind,
                    "model_a": str(ma["label"]),
                    "model_b": str(mb["label"]),
                    "dv_diff": round(mean_d, 2),
                    "dv_se": round(se_d, 2),
                    "dv_t": round(float(t_stat), 2),
                    "dv_p": round(dv_p, 6),
                    "dv_p_holm_m2": m2_adj[0],
                    "trapsel_diff_pp": round(ts_diff_pp, 1),
                    "trapsel_p": round(ts_p, 6),
                    "trapsel_p_holm_m2": m2_adj[1],
                }
            )

    # Apply Holm-Bonferroni both across all pairs AND within each protocol family (llm/dm/cross)
    dv_holm_all = holm_adjust([float(row["dv_p"]) for row in pairwise_rows])
    ts_holm_all = holm_adjust([float(row["trapsel_p"]) for row in pairwise_rows])
    for idx, row in enumerate(pairwise_rows):
        row["dv_p_holm_all_pairs"] = dv_holm_all[idx]
        row["trapsel_p_holm_all_pairs"] = ts_holm_all[idx]
        row["dv_p_holm_all"] = dv_holm_all[idx]
        row["dv_p_holm_6pairs"] = dv_holm_all[idx]
        row["trapsel_p_holm_6pairs"] = ts_holm_all[idx]

    for fk in ("llm", "dm", "cross"):
        idxs = [i for i, r in enumerate(pairwise_rows) if r["pair_kind"] == fk]
        if not idxs:
            continue
        fdv = holm_adjust([float(pairwise_rows[i]["dv_p"]) for i in idxs])
        fts = holm_adjust([float(pairwise_rows[i]["trapsel_p"]) for i in idxs])
        for pos, i in enumerate(idxs):
            pairwise_rows[i]["dv_p_holm_family"] = fdv[pos]
            pairwise_rows[i]["trapsel_p_holm_family"] = fts[pos]

    return pairwise_rows


def rebuild_pairwise_choice_a_from_submissions(
    models: Sequence[Mapping[str, Any]],
    submissions_dir: Path = Path("results/submissions"),
    *,
    extra_items_by_key: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    group: str = "base",
    n_boot: int = DEFAULT_N_BOOT,
    boot_seed: int = DEFAULT_BOOT_SEED,
) -> list[dict[str, Any]]:
    """Load verified submissions for ``models`` and compute ``pairwise_choice_a``."""
    items_by_key = load_submission_items_by_key(
        models,
        submissions_dir,
        extra_items_by_key=extra_items_by_key,
    )
    return compute_pairwise_choice_a(
        models,
        items_by_key,
        group=group,
        n_boot=n_boot,
        boot_seed=boot_seed,
    )
