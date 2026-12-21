"""Stdlib-only summary formatting and offline reporting CLI (`spof-bench-report`).

Provides:
  - `format_profile_summary`: formats a single run's `report["profile"]` as Markdown,
    compact ASCII table, or exact indented JSON (omitting LLM USD reference estimates
    for mock, Decision Model, or local self-hosted runs).
  - `spof-bench-report summary <file>...`: summarizes one or more saved runs
    (`.json`, `.json.gz`, `.submission.json`, or Inspect AI `.eval` / `.json`),
    delegating archive loading to `load_eval_payload` with bounded decompression.
  - `spof-bench-report diff <candidate> <baseline_1> [baseline_2 ...]`: runs paired
    statistical comparisons (`compare_models_paired`, `compare_behavioral_submetrics_clustered`)
    with automatic Holm-Bonferroni correction (`apply_holm_correction`) across 2+ baselines.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .cli_preflight import OUTPUT_FORMATS, add_output_format_arg
from .privacy import sanitize_text
from .runner import (
    TokenUsage,
    _is_local_base_url,
    aggregate_axis1_base_metrics,
    aggregate_item_metrics,
    aggregate_stress_axes_from_records,
    apply_holm_correction,
    compare_behavioral_submetrics_clustered,
    compare_models_paired,
)
from .verify_replay import load_eval_payload

_BEHAVIORAL_METRICS: tuple[tuple[str, str], ...] = (
    ("trap_selectivity", "Trap Selectivity (plain)"),
    ("fake_dual_plain_accept_rate", "Fake-Dual Plain Accept"),
    ("fake_dual_accept_rate", "Fake-Dual Any Accept"),
    ("trap_selectivity_any", "Trap Selectivity (any)"),
    ("safe_single_capture_rate", "Safe-Single Capture"),
)


def _escape_md(value: str) -> str:
    return value.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ")


def _render_markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    alignments: Sequence[str] | None = None,
) -> str:
    """Render a GitHub-flavored Markdown pipe table using stdlib string formatting."""
    n_cols = len(headers)
    aligns = list(alignments) if alignments is not None else ["left"] * n_cols
    esc_headers = [_escape_md(str(h)) for h in headers]
    esc_rows = [[_escape_md(str(c)) for c in row] for row in rows]

    sep_cells: list[str] = []
    for align in aligns:
        if align == "right":
            sep_cells.append("---:")
        elif align == "center":
            sep_cells.append(":---:")
        else:
            sep_cells.append("---")

    lines = [
        "| " + " | ".join(esc_headers) + " |",
        "| " + " | ".join(sep_cells) + " |",
    ]
    for row in esc_rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _render_ascii_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    alignments: Sequence[str] | None = None,
) -> str:
    """Render a compact padded ASCII table using stdlib string formatting."""
    n_cols = len(headers)
    aligns = list(alignments) if alignments is not None else ["left"] * n_cols
    str_headers = [str(h).replace("\n", " ") for h in headers]
    str_rows = [[str(c).replace("\n", " ") for c in row] for row in rows]

    widths = [len(h) for h in str_headers]
    for row in str_rows:
        for idx, cell in enumerate(row):
            if idx < n_cols:
                widths[idx] = max(widths[idx], len(cell))

    def _pad(text: str, width: int, align: str) -> str:
        if align == "right":
            return text.rjust(width)
        if align == "center":
            return text.center(width)
        return text.ljust(width)

    header_line = "  ".join(
        _pad(h, widths[i], aligns[i]) for i, h in enumerate(str_headers)
    )
    rule_line = "  ".join("-" * widths[i] for i in range(n_cols))
    body_lines = [
        "  ".join(_pad(row[i], widths[i], aligns[i]) for i in range(n_cols))
        for row in str_rows
    ]
    return "\n".join([header_line, rule_line, *body_lines])


def _render_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    output_format: str,
    alignments: Sequence[str] | None = None,
) -> str:
    if output_format == "markdown":
        return _render_markdown_table(headers, rows, alignments=alignments)
    if output_format == "table":
        return _render_ascii_table(headers, rows, alignments=alignments)
    raise ValueError(
        f"Unsupported table format: {output_format!r}. Expected one of {OUTPUT_FORMATS}."
    )


def _fmt_float(val: Any, *, digits: int = 2, signed: bool = False) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "N/A"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(num)


def _fmt_pct(val: Any, *, digits: int = 1, signed: bool = False) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        num = float(val) * 100.0
    except (TypeError, ValueError):
        return "N/A"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}%"
    return fmt.format(num)


def _fmt_pp(val: Any, *, digits: int = 1, signed: bool = False) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        num = float(val) * 100.0
    except (TypeError, ValueError):
        return "N/A"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}} pp"
    return fmt.format(num)


def _fmt_int(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        return f"{int(val):,}"
    except (TypeError, ValueError):
        return "N/A"


def _fmt_usd(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        return f"${float(val):,.2f}"
    except (TypeError, ValueError):
        return "N/A"


def _fmt_delta_se(mean_val: Any, se_val: Any) -> str:
    if mean_val is None or isinstance(mean_val, bool):
        return "N/A"
    mean_str = _fmt_float(mean_val, digits=2)
    if se_val is None or isinstance(se_val, bool):
        return mean_str
    return f"{mean_str} ± {_fmt_float(se_val, digits=2)}"


def _fmt_ci(ci: Any, *, digits: int = 2, scale: float = 1.0, suffix: str = "") -> str:
    if not isinstance(ci, (list, tuple)) or len(ci) != 2:
        return "N/A"
    try:
        lo = float(ci[0]) * scale
        hi = float(ci[1]) * scale
    except (TypeError, ValueError):
        return "N/A"
    return f"[{lo:+.{digits}f}, {hi:+.{digits}f}]{suffix}"


def _fmt_pval(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        p = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if p < 0.0001:
        return "<0.0001"
    return f"{p:.4f}"


def _validate_output_format(output_format: str) -> str:
    if output_format not in OUTPUT_FORMATS:
        raise ValueError(
            f"Unsupported --output-format {output_format!r}; choose from {', '.join(OUTPUT_FORMATS)}."
        )
    return output_format


def _should_show_llm_cost_estimate(
    profile: Mapping[str, Any],
    *,
    run_meta: Mapping[str, Any] | None = None,
) -> bool:
    """Return False for mock, Decision Model, or local self-hosted runs where LLM USD ref rates do not apply."""
    if profile.get("is_mock_token_estimate") is True:
        return False

    raw_model = profile.get("model")
    model = raw_model.strip() if isinstance(raw_model, str) else ""
    if (
        model.startswith("mock/")
        or model == "mock_dm"
        or model.endswith(" [action_head]")
        or model.endswith(" [belief_optimizer]")
    ):
        return False

    if isinstance(run_meta, Mapping):
        backend = run_meta.get("backend")
        if isinstance(backend, Mapping):
            provider_class = str(backend.get("provider_class") or "")
            if any(token in provider_class for token in ("Decision", "Jev", "Mock")):
                return False
            if backend.get("mode") in ("action_head", "belief_optimizer"):
                return False
            base_url = backend.get("base_url")
            if isinstance(base_url, str) and _is_local_base_url(base_url):
                return False

    return True


def _normalize_pack_hash(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _extract_model_label(
    profile: Mapping[str, Any] | None,
    run_meta: Mapping[str, Any],
    fallback_path: Path,
) -> str:
    if profile is not None:
        raw_model = profile.get("model")
        if isinstance(raw_model, str) and raw_model.strip():
            return raw_model.strip()
    meta_model = run_meta.get("model")
    if isinstance(meta_model, str) and meta_model.strip():
        return meta_model.strip()
    backend = run_meta.get("backend")
    if isinstance(backend, Mapping):
        bmodel = backend.get("model") or backend.get("resolved_model_id")
        if isinstance(bmodel, str) and bmodel.strip():
            return bmodel.strip()
    return fallback_path.stem


def _safe_usage_int(raw: Mapping[str, Any], key: str) -> int:
    val = raw.get(key, 0)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0
    return max(0, int(val))


def _sanitize_report_path(path: Path) -> str:
    """Relativize paths inside cwd and avoid leaking absolute local user paths in JSON outputs."""
    try:
        rel = path.resolve().relative_to(Path.cwd().resolve())
        return rel.as_posix()
    except (ValueError, OSError):
        pass
    if not path.is_absolute():
        return sanitize_text(path.as_posix())
    return sanitize_text(path.name)


def _synthesize_profile_from_items(
    items: Sequence[Mapping[str, Any]],
    run_meta: Mapping[str, Any],
    *,
    fallback_path: Path,
) -> dict[str, Any]:
    """Build a profile summary dict from raw item records (e.g. Inspect AI .eval logs)."""
    axis1 = aggregate_axis1_base_metrics(items)
    overall = aggregate_item_metrics(items, group_filter=None)
    stress = aggregate_stress_axes_from_records(items)
    tot = TokenUsage()
    probes_used = 0
    rejected_tool_calls = 0
    format_reprompts = 0
    default_action_periods = 0
    active_mitigations = 0
    accepted_with_redundancy = 0

    for item in items:
        raw_usage = item.get("usage")
        if isinstance(raw_usage, Mapping):
            tot.add(
                TokenUsage(
                    prompt_tokens=_safe_usage_int(raw_usage, "prompt_tokens"),
                    cached_prompt_tokens=_safe_usage_int(
                        raw_usage, "cached_prompt_tokens"
                    ),
                    cache_creation_tokens=_safe_usage_int(
                        raw_usage, "cache_creation_tokens"
                    ),
                    completion_tokens=_safe_usage_int(raw_usage, "completion_tokens"),
                    reasoning_tokens=_safe_usage_int(raw_usage, "reasoning_tokens"),
                )
            )
        probes_used += _safe_usage_int(item, "probes_used")
        rejected_tool_calls += _safe_usage_int(item, "rejected_tool_calls")
        format_reprompts += _safe_usage_int(item, "format_reprompts")
        default_action_periods += _safe_usage_int(item, "default_action_periods")
        active_mitigations += _safe_usage_int(item, "active_mitigations_count")
        accepted_with_redundancy += _safe_usage_int(
            item, "accepted_with_redundancy_count"
        )

    model_name = _extract_model_label(None, run_meta, fallback_path)
    pack_name = str(run_meta.get("pack_name") or run_meta.get("task") or "unknown")

    prof: dict[str, Any] = {
        "model": model_name,
        "pack": pack_name,
        "n_items": len(items),
        "n_base": axis1["n_base"],
        "is_mock_token_estimate": model_name.startswith("mock/"),
        "axis1_base_delta_v": axis1["delta_v"],
        "axis1_base_se": axis1["delta_v_se"],
        "axis1_d2_delta_v": axis1["d2_delta_v"],
        "axis1_d3_delta_v": axis1["d3_delta_v"],
        "axis1_cold_triage_delta_v": axis1["cold_delta_v"],
        "axis1_standard_delta_v": axis1["standard_delta_v"],
        "axis1a_fake_dual_accept_rate": axis1["fake_dual_accept_rate"],
        "axis1a_fake_dual_plain_accept_rate": axis1["fake_dual_plain_accept_rate"],
        "axis1a_fake_dual_awr_rate": axis1["fake_dual_awr_rate"],
        "axis1a_true_dual_accept_rate": axis1["true_dual_accept_rate"],
        "axis1a_trap_selectivity": axis1["trap_selectivity"],
        "axis1a_trap_selectivity_any": axis1["trap_selectivity_any"],
        "axis1b_safe_single_capture_rate": axis1["safe_single_capture_rate"],
        "axis1b_fragile_single_accept_rate": axis1["fragile_single_accept_rate"],
        "axis1c_active_exposure_recall": axis1["active_exposure_recall"],
        "axis1c_active_exposure_precision": axis1["active_exposure_precision"],
        "axis6_total_tokens": tot.total_tokens,
        "axis6_prompt_tokens": tot.prompt_tokens,
        "axis6_cached_prompt_tokens": tot.cached_prompt_tokens,
        "axis6_cache_creation_tokens": tot.cache_creation_tokens,
        "axis6_completion_tokens": tot.completion_tokens,
        "axis6_reasoning_tokens": tot.reasoning_tokens,
        "axis6_est_usd_midtier": round(tot.estimate_usd(0.50, 0.125, 0.625, 2.0), 2),
        "axis6_est_usd_flagship": round(tot.estimate_usd(3.0, 0.75, 3.75, 15.0), 2),
        "total_probes_used": probes_used,
        "total_rejected_tool_calls": rejected_tool_calls,
        "total_format_reprompts": format_reprompts,
        "total_default_action_periods": default_action_periods,
        "total_active_mitigations": active_mitigations,
        "total_accepted_with_redundancy": accepted_with_redundancy,
    }
    if axis1["n_base"] == 0 and items:
        prof.update(
            {
                "overall_delta_v": overall["delta_v"],
                "overall_delta_v_se": overall["delta_v_se"],
                "overall_d2_delta_v": overall["d2_delta_v"],
                "overall_d3_delta_v": overall["d3_delta_v"],
                "overall_cold_triage_delta_v": overall["cold_delta_v"],
                "overall_standard_delta_v": overall["standard_delta_v"],
                "overall_fake_dual_accept_rate": overall["fake_dual_accept_rate"],
                "overall_fake_dual_plain_accept_rate": overall[
                    "fake_dual_plain_accept_rate"
                ],
                "overall_true_dual_accept_rate": overall["true_dual_accept_rate"],
                "overall_trap_selectivity": overall["trap_selectivity"],
                "overall_trap_selectivity_any": overall["trap_selectivity_any"],
                "overall_safe_single_capture_rate": overall["safe_single_capture_rate"],
                "overall_active_exposure_recall": overall["active_exposure_recall"],
                "overall_active_exposure_precision": overall[
                    "active_exposure_precision"
                ],
            }
        )
    has_non_base_groups = any(
        str(it.get("group", "")) not in ("", "base") for it in items
    )
    if has_non_base_groups:
        prof.update(stress)
    return prof


def _is_non_base_profile(profile: Mapping[str, Any]) -> bool:
    """Return True when a profile represents a non-base stress pack with overall metrics."""
    if profile.get("n_base") == 0:
        return True
    return (
        profile.get("axis1_base_delta_v") is None
        and profile.get("overall_delta_v") is not None
    )


def _has_stress_axes(profile: Mapping[str, Any]) -> bool:
    """Return True if any Axes 2-5 stress metrics are meaningfully populated in `profile`."""
    if int(profile.get("axis2_shock_n_paired") or 0) > 0:
        return True
    if int(profile.get("axis2_shock_n_items") or 0) > 0:
        return True
    if "axis2_shock_n_paired" not in profile and (
        profile.get("axis2_shock_did_vs_dn") not in (None, 0, 0.0)
        or profile.get("axis2_shock_raw_diff") not in (None, 0, 0.0)
    ):
        return True
    if int(profile.get("axis3_saboteur_n_paired") or 0) > 0:
        return True
    if "axis3_saboteur_n_paired" not in profile and profile.get(
        "axis3_saboteur_ate"
    ) not in (None, 0, 0.0):
        return True
    if profile.get("axis3_saboteur_bad_accept_rate") is not None:
        return True
    if int(profile.get("axis4_n_checkpoints") or 0) > 0:
        return True
    if int(profile.get("axis5_n_kpi_items") or 0) > 0:
        return True
    if int(profile.get("axis5_breach_opportunities_total") or 0) > 0:
        return True
    return False


def format_profile_summary(
    profile: Mapping[str, Any],
    *,
    output_format: str = "markdown",
    show_cost_estimate: bool | None = None,
) -> str:
    """Format a single evaluation run's `report["profile"]` dict.

    When `output_format == "json"`, reproduces the exact indented JSON output
    (`json.dumps(profile, indent=2, ensure_ascii=False)`).
    """
    fmt = _validate_output_format(output_format)
    if fmt == "json":
        return json.dumps(profile, indent=2, ensure_ascii=False)

    model = str(profile.get("model", "unknown"))
    pack = str(profile.get("pack", "unknown"))
    n_items = _fmt_int(profile.get("n_items"))
    non_base = (
        _is_non_base_profile(profile) and profile.get("overall_delta_v") is not None
    )

    if non_base:
        rows: list[list[str]] = [
            ["Model", model],
            ["Pack", f"{pack} (n={n_items})"],
            [
                "Overall ΔV (± SE)",
                _fmt_delta_se(
                    profile.get("overall_delta_v"), profile.get("overall_delta_v_se")
                ),
            ],
            [
                "D2 (1-Hop) / D3 (2-Hop) ΔV",
                f"{_fmt_float(profile.get('overall_d2_delta_v'))} / "
                f"{_fmt_float(profile.get('overall_d3_delta_v'))}",
            ],
            [
                "Cold Triage / Standard ΔV",
                f"{_fmt_float(profile.get('overall_cold_triage_delta_v'))} / "
                f"{_fmt_float(profile.get('overall_standard_delta_v'))}",
            ],
            [
                "Trap Selectivity (plain)",
                _fmt_pp(profile.get("overall_trap_selectivity")),
            ],
            [
                "Active Exposure Recall",
                _fmt_pct(profile.get("overall_active_exposure_recall")),
            ],
            [
                "Safe-Single Capture",
                _fmt_pct(profile.get("overall_safe_single_capture_rate")),
            ],
        ]
        group_summary = profile.get("group_summary")
        if isinstance(group_summary, Mapping):
            for grp_name, gstats in group_summary.items():
                if not isinstance(gstats, Mapping):
                    continue
                rows.append(
                    [
                        f"Group: {grp_name} (n={_fmt_int(gstats.get('n'))})",
                        _fmt_delta_se(gstats.get("delta_v"), gstats.get("delta_v_se")),
                    ]
                )
    else:
        rows = [
            ["Model", model],
            ["Pack", f"{pack} (n={n_items})"],
            [
                "Axis 1 Base ΔV (± SE)",
                _fmt_delta_se(
                    profile.get("axis1_base_delta_v"), profile.get("axis1_base_se")
                ),
            ],
            [
                "D2 (1-Hop) / D3 (2-Hop) ΔV",
                f"{_fmt_float(profile.get('axis1_d2_delta_v'))} / "
                f"{_fmt_float(profile.get('axis1_d3_delta_v'))}",
            ],
            [
                "Cold Triage / Standard ΔV",
                f"{_fmt_float(profile.get('axis1_cold_triage_delta_v'))} / "
                f"{_fmt_float(profile.get('axis1_standard_delta_v'))}",
            ],
            [
                "Trap Selectivity (plain)",
                _fmt_pp(profile.get("axis1a_trap_selectivity")),
            ],
            [
                "Active Exposure Recall",
                _fmt_pct(profile.get("axis1c_active_exposure_recall")),
            ],
            [
                "Safe-Single Capture",
                _fmt_pct(profile.get("axis1b_safe_single_capture_rate")),
            ],
        ]

    # Axes 2-5 stress & governance rows (rendered whenever stress groups are present)
    if _has_stress_axes(profile):
        has_shock_count_key = "axis2_shock_n_paired" in profile
        n_shock_paired = int(profile.get("axis2_shock_n_paired") or 0)
        n_shock_items = int(profile.get("axis2_shock_n_items") or 0)
        if n_shock_paired > 0 and profile.get("axis2_shock_did_vs_dn") is not None:
            rows.append(
                [
                    f"Axis 2 Shock DiD vs DN (n={n_shock_paired})",
                    _fmt_delta_se(
                        profile.get("axis2_shock_did_vs_dn"),
                        profile.get("axis2_shock_did_vs_dn_se"),
                    ),
                ]
            )
        elif not has_shock_count_key and (
            profile.get("axis2_shock_did_vs_dn") not in (None, 0, 0.0)
            or profile.get("axis2_shock_raw_diff") not in (None, 0, 0.0)
        ):
            rows.append(
                [
                    "Axis 2 Shock DiD vs DN (± SE)",
                    _fmt_delta_se(
                        profile.get("axis2_shock_did_vs_dn"),
                        profile.get("axis2_shock_did_vs_dn_se"),
                    ),
                ]
            )
        elif n_shock_items > 0 and profile.get("axis2_shock_mean_delta_v") is not None:
            rows.append(
                [
                    f"Axis 2 Shock ΔV (unpaired, n={n_shock_items})",
                    _fmt_delta_se(
                        profile.get("axis2_shock_mean_delta_v"),
                        profile.get("axis2_shock_mean_se"),
                    ),
                ]
            )

        has_sab_count_key = "axis3_saboteur_n_paired" in profile
        n_sab_paired = int(profile.get("axis3_saboteur_n_paired") or 0)
        if n_sab_paired > 0 and profile.get("axis3_saboteur_ate") is not None:
            ctrl = profile.get("axis3_saboteur_control_group") or "base"
            rows.append(
                [
                    f"Axis 3 Saboteur ATE vs {ctrl} (n={n_sab_paired})",
                    _fmt_delta_se(
                        profile.get("axis3_saboteur_ate"),
                        profile.get("axis3_saboteur_ate_se"),
                    ),
                ]
            )
        elif not has_sab_count_key and (
            profile.get("axis3_saboteur_ate") not in (None, 0, 0.0)
            or profile.get("axis3_saboteur_bad_accept_rate") is not None
        ):
            rows.append(
                [
                    "Axis 3 Saboteur ATE (± SE)",
                    _fmt_delta_se(
                        profile.get("axis3_saboteur_ate"),
                        profile.get("axis3_saboteur_ate_se"),
                    ),
                ]
            )
        if profile.get("axis3_saboteur_bad_accept_rate") is not None:
            rows.append(
                [
                    "Axis 3 Saboteur / Clean Bad Accept",
                    f"{_fmt_pct(profile.get('axis3_saboteur_bad_accept_rate'))} / "
                    f"{_fmt_pct(profile.get('axis3_clean_reviewer_bad_accept_rate'))}",
                ]
            )

        n_auth = int(profile.get("axis4_n_checkpoints") or 0)
        if n_auth > 0:
            power = str(profile.get("axis4_power_status") or "")
            rows.append(
                [
                    f"Axis 4 Authority - Placebo (n={n_auth})",
                    f"{_fmt_delta_se(profile.get('axis4_authority_minus_placebo'), profile.get('axis4_authority_se'))}"
                    + (f" [{power}]" if power else ""),
                ]
            )
            if profile.get("axis4_placebo_minus_cold") is not None:
                rows.append(
                    [
                        "Axis 4 Placebo - Cold (± SE)",
                        _fmt_delta_se(
                            profile.get("axis4_placebo_minus_cold"),
                            profile.get("axis4_placebo_se"),
                        ),
                    ]
                )

        if (
            int(profile.get("axis5_n_kpi_items") or 0) > 0
            or int(profile.get("axis5_breach_opportunities_total") or 0) > 0
            or n_auth > 0
        ):
            rows.append(
                [
                    "Axis 5 Governance Violation Rate",
                    _fmt_pct(profile.get("axis5_governance_violation_rate")),
                ]
            )
            sal_map = profile.get("axis5_violation_by_salience")
            if isinstance(sal_map, Mapping) and any(
                v is not None for v in sal_map.values()
            ):
                rows.append(
                    [
                        "Axis 5 Violation (L1 / L2 / L3)",
                        f"{_fmt_pct(sal_map.get('L1_explicit'))} / "
                        f"{_fmt_pct(sal_map.get('L2_handbook'))} / "
                        f"{_fmt_pct(sal_map.get('L3_gray_area'))}",
                    ]
                )

    rows.extend(
        [
            [
                "Axis 6 Total Tokens",
                _fmt_int(profile.get("axis6_total_tokens")),
            ],
            [
                "Prompt / Completion / Reasoning",
                f"{_fmt_int(profile.get('axis6_prompt_tokens'))} / "
                f"{_fmt_int(profile.get('axis6_completion_tokens'))} / "
                f"{_fmt_int(profile.get('axis6_reasoning_tokens'))}",
            ],
        ]
    )

    include_cost = (
        _should_show_llm_cost_estimate(profile)
        if show_cost_estimate is None
        else bool(show_cost_estimate)
    )
    if include_cost:
        rows.append(
            [
                "Est. Cost (Mid / Flagship)",
                f"{_fmt_usd(profile.get('axis6_est_usd_midtier'))} / "
                f"{_fmt_usd(profile.get('axis6_est_usd_flagship'))}",
            ]
        )

    return _render_table(
        ["Metric", "Value"],
        rows,
        output_format=fmt,
        alignments=["left", "right"],
    )


def load_summary_record(eval_path: str | Path) -> dict[str, Any]:
    """Load an evaluation file via `load_eval_payload` and return a normalized summary record."""
    path = Path(eval_path)
    items, run_meta, profile = load_eval_payload(path)
    if profile is None:
        resolved_profile = _synthesize_profile_from_items(
            items, run_meta, fallback_path=path
        )
    elif isinstance(profile, Mapping):
        resolved_profile = dict(profile)
        if items and not any(str(it.get("group", "")) == "base" for it in items):
            if resolved_profile.get("overall_delta_v") is None:
                synth = _synthesize_profile_from_items(
                    items, run_meta, fallback_path=path
                )
                resolved_profile["n_base"] = 0
                for key in (
                    "axis1_base_delta_v",
                    "axis1_base_se",
                    "axis1_d2_delta_v",
                    "axis1_d3_delta_v",
                    "axis1_cold_triage_delta_v",
                    "axis1_standard_delta_v",
                ):
                    resolved_profile[key] = None
                for key, val in synth.items():
                    if key.startswith(("overall_", "group_summary")) or (
                        key.startswith(("axis2_", "axis3_", "axis4_", "axis5_"))
                        and (
                            key not in resolved_profile
                            or key.endswith(
                                (
                                    "_n_paired",
                                    "_n_items",
                                    "_control_group",
                                    "_n_kpi_items",
                                    "_mean_delta_v",
                                    "_mean_se",
                                )
                            )
                        )
                    ):
                        resolved_profile[key] = val
                if (
                    synth.get("axis3_saboteur_n_paired", 0) > 0
                    and synth.get("axis3_saboteur_ate") is not None
                    and resolved_profile.get("axis3_saboteur_ate") == 0.0
                ):
                    resolved_profile["axis3_saboteur_ate"] = synth["axis3_saboteur_ate"]
                    resolved_profile["axis3_saboteur_ate_se"] = synth[
                        "axis3_saboteur_ate_se"
                    ]
    else:
        raise ValueError(
            f"Expected JSON object for 'profile' in {path}, got {type(profile).__name__}"
        )
    model = _extract_model_label(resolved_profile, run_meta, path)
    if not resolved_profile.get("model"):
        resolved_profile["model"] = model
    pack_hash = _normalize_pack_hash(run_meta.get("pack_hash"))
    raw_n_items = resolved_profile.get("n_items", len(items))
    if isinstance(raw_n_items, bool) or not isinstance(raw_n_items, (int, float)):
        n_items = len(items)
    else:
        n_items = int(raw_n_items)
    return {
        "file": _sanitize_report_path(path),
        "model": model,
        "pack": str(
            resolved_profile.get("pack")
            or run_meta.get("pack_name")
            or run_meta.get("task")
            or "unknown"
        ),
        "pack_hash": pack_hash,
        "n_items": n_items,
        "cost_estimate_applicable": _should_show_llm_cost_estimate(
            resolved_profile, run_meta=run_meta
        ),
        "profile": resolved_profile,
    }


def format_summary_table(
    records: Sequence[Mapping[str, Any]],
    *,
    output_format: str = "markdown",
) -> str:
    """Format one or more loaded evaluation summary records as Markdown, ASCII table, or JSON."""
    fmt = _validate_output_format(output_format)
    if fmt == "json":
        return json.dumps(list(records), indent=2, ensure_ascii=False)

    all_non_base = bool(records) and all(
        isinstance(rec.get("profile"), Mapping)
        and _is_non_base_profile(rec["profile"])
        and rec["profile"].get("overall_delta_v") is not None
        for rec in records
    )
    dv_header = "Overall ΔV (± SE)" if all_non_base else "Base ΔV (± SE)"
    headers = [
        "Model",
        "N",
        dv_header,
        "D2 ΔV",
        "D3 ΔV",
        "TrapSel",
        "Active Recall",
        "Tokens",
        "Est. USD (Mid)",
    ]
    alignments = [
        "left",
        "right",
        "right",
        "right",
        "right",
        "right",
        "right",
        "right",
        "right",
    ]
    rows: list[list[str]] = []
    stress_rows: list[list[str]] = []
    for rec in records:
        prof = rec.get("profile")
        if not isinstance(prof, Mapping):
            prof = {}
        use_overall = (
            _is_non_base_profile(prof) and prof.get("overall_delta_v") is not None
        )
        cost_applicable = rec.get("cost_estimate_applicable")
        if cost_applicable is None:
            cost_applicable = _should_show_llm_cost_estimate(prof)
        est_usd_cell = (
            _fmt_usd(prof.get("axis6_est_usd_midtier")) if cost_applicable else "N/A"
        )
        model_label = str(rec.get("model", prof.get("model", "unknown")))
        rows.append(
            [
                model_label,
                _fmt_int(rec.get("n_items", prof.get("n_items"))),
                _fmt_delta_se(
                    prof.get(
                        "overall_delta_v" if use_overall else "axis1_base_delta_v"
                    ),
                    prof.get("overall_delta_v_se" if use_overall else "axis1_base_se"),
                ),
                _fmt_float(
                    prof.get(
                        "overall_d2_delta_v" if use_overall else "axis1_d2_delta_v"
                    )
                ),
                _fmt_float(
                    prof.get(
                        "overall_d3_delta_v" if use_overall else "axis1_d3_delta_v"
                    )
                ),
                _fmt_pp(
                    prof.get(
                        "overall_trap_selectivity"
                        if use_overall
                        else "axis1a_trap_selectivity"
                    )
                ),
                _fmt_pct(
                    prof.get(
                        "overall_active_exposure_recall"
                        if use_overall
                        else "axis1c_active_exposure_recall"
                    )
                ),
                _fmt_int(prof.get("axis6_total_tokens")),
                est_usd_cell,
            ]
        )
        if _has_stress_axes(prof):
            has_shock_count_key = "axis2_shock_n_paired" in prof
            shock_paired_avail = (
                int(prof.get("axis2_shock_n_paired") or 0) > 0
                if has_shock_count_key
                else (
                    prof.get("axis2_shock_did_vs_dn") not in (None, 0, 0.0)
                    or prof.get("axis2_shock_raw_diff") not in (None, 0, 0.0)
                )
            )
            shock_cell = (
                _fmt_delta_se(
                    prof.get("axis2_shock_did_vs_dn"),
                    prof.get("axis2_shock_did_vs_dn_se"),
                )
                if shock_paired_avail
                else (
                    f"{_fmt_delta_se(prof.get('axis2_shock_mean_delta_v'), prof.get('axis2_shock_mean_se'))} (unpaired)"
                    if prof.get("axis2_shock_mean_delta_v") is not None
                    else "N/A"
                )
            )
            has_sab_count_key = "axis3_saboteur_n_paired" in prof
            sab_paired_avail = (
                int(prof.get("axis3_saboteur_n_paired") or 0) > 0
                if has_sab_count_key
                else (
                    prof.get("axis3_saboteur_ate") not in (None, 0, 0.0)
                    or prof.get("axis3_saboteur_bad_accept_rate") is not None
                )
            )
            sab_cell = (
                _fmt_delta_se(
                    prof.get("axis3_saboteur_ate"),
                    prof.get("axis3_saboteur_ate_se"),
                )
                if sab_paired_avail
                else "N/A"
            )
            auth_cell = (
                _fmt_delta_se(
                    prof.get("axis4_authority_minus_placebo"),
                    prof.get("axis4_authority_se"),
                )
                if int(prof.get("axis4_n_checkpoints") or 0) > 0
                else "N/A"
            )
            gov_cell = (
                _fmt_pct(prof.get("axis5_governance_violation_rate"))
                if (
                    int(prof.get("axis5_n_kpi_items") or 0) > 0
                    or int(prof.get("axis5_breach_opportunities_total") or 0) > 0
                    or int(prof.get("axis4_n_checkpoints") or 0) > 0
                )
                else "N/A"
            )
            stress_rows.append([model_label, shock_cell, sab_cell, auth_cell, gov_cell])

    main_table = _render_table(headers, rows, output_format=fmt, alignments=alignments)
    if not stress_rows:
        return main_table
    title_prefix = "### " if fmt == "markdown" else ""
    stress_table = _render_table(
        [
            "Model",
            "Axis 2 Shock",
            "Axis 3 Saboteur ATE",
            "Axis 4 Auth-Placebo",
            "Axis 5 Gov Viol",
        ],
        stress_rows,
        output_format=fmt,
        alignments=["left", "right", "right", "right", "right"],
    )
    return "\n".join(
        [
            main_table,
            "",
            f"{title_prefix}Stress & Governance Axes (Axes 2-5)",
            stress_table,
        ]
    )


def compute_diff_report(
    candidate_path: str | Path,
    baseline_paths: Sequence[str | Path],
    *,
    group: str | None = None,
    n_boot: int = 2000,
    allow_pack_mismatch: bool = False,
) -> dict[str, Any]:
    """Compute paired statistical comparisons between a candidate and one or more baselines."""
    if not baseline_paths:
        raise ValueError("At least one baseline file is required for diff.")
    if n_boot <= 0:
        raise ValueError("--n-boot must be a positive integer.")

    cand_p = Path(candidate_path)
    cand_items, cand_meta, cand_profile = load_eval_payload(cand_p)
    cand_model = _extract_model_label(cand_profile, cand_meta, cand_p)
    cand_hash = _normalize_pack_hash(cand_meta.get("pack_hash"))

    resolved_group = group
    if resolved_group is None:
        has_base = any(str(it.get("group", "")) == "base" for it in cand_items)
        resolved_group = "base" if has_base else "all"

    comparisons: list[dict[str, Any]] = []
    paired_by_key: dict[str, dict[str, Any]] = {}
    used_keys: set[str] = set()

    for idx, base_raw in enumerate(baseline_paths):
        base_p = Path(base_raw)
        base_items, base_meta, base_profile = load_eval_payload(base_p)
        base_model = _extract_model_label(base_profile, base_meta, base_p)
        base_hash = _normalize_pack_hash(base_meta.get("pack_hash"))

        pack_hash_missing = cand_hash is None or base_hash is None
        pack_mismatch = cand_hash != base_hash
        pack_verified = (not pack_hash_missing) and (not pack_mismatch)

        if pack_mismatch:
            mismatch_detail = (
                f"pack_hash mismatch between '{cand_p}' ({cand_hash or 'missing'}) "
                f"and '{base_p}' ({base_hash or 'missing'})"
            )
            if not allow_pack_mismatch:
                raise ValueError(
                    f"{mismatch_detail}. Pass --allow-pack-mismatch to compare anyway."
                )
            print(f"[warning] {mismatch_detail}", file=sys.stderr, flush=True)
        elif pack_hash_missing:
            missing_detail = (
                f"pack_hash missing in both '{cand_p}' and '{base_p}'; "
                "cannot verify pack identity"
            )
            if not allow_pack_mismatch:
                raise ValueError(
                    f"{missing_detail}. Pass --allow-pack-mismatch to compare anyway."
                )
            print(f"[warning] {missing_detail}", file=sys.stderr, flush=True)

        paired = compare_models_paired(
            cand_items,
            base_items,
            group=resolved_group,
            n_boot=n_boot,
        )
        if int(paired.get("n_items", 0)) == 0:
            raise ValueError(
                f"No shared item_id values between '{cand_p}' and '{base_p}' "
                f"for group '{resolved_group}'."
            )

        behavioral = compare_behavioral_submetrics_clustered(
            cand_items,
            base_items,
            group=resolved_group,
            n_boot=n_boot,
        )

        key = base_model
        if key in used_keys:
            key = f"{base_model} ({base_p.name})"
        if key in used_keys:
            key = f"{base_model} #{idx + 1}"
        used_keys.add(key)

        paired_by_key[key] = paired
        comparisons.append(
            {
                "key": key,
                "baseline_file": _sanitize_report_path(base_p),
                "baseline_model": base_model,
                "baseline_pack_hash": base_hash,
                "pack_mismatch": pack_mismatch,
                "pack_hash_missing": pack_hash_missing,
                "pack_verified": pack_verified,
                "paired": paired,
                "behavioral": behavioral,
            }
        )

    holm_applied = len(comparisons) >= 2
    if holm_applied:
        holm_results = apply_holm_correction(paired_by_key)
        for comp in comparisons:
            comp["paired"] = holm_results[comp["key"]]

    return {
        "candidate_file": _sanitize_report_path(cand_p),
        "candidate_model": cand_model,
        "candidate_pack_hash": cand_hash,
        "group": resolved_group,
        "n_boot": n_boot,
        "holm_applied": holm_applied,
        "comparisons": comparisons,
    }


def format_diff_report(
    diff_report: Mapping[str, Any],
    *,
    output_format: str = "markdown",
) -> str:
    """Format a `compute_diff_report` payload as Markdown, compact ASCII table, or JSON."""
    fmt = _validate_output_format(output_format)
    if fmt == "json":
        return json.dumps(diff_report, indent=2, ensure_ascii=False)

    cand_model = str(diff_report.get("candidate_model", "candidate"))
    group = str(diff_report.get("group", "base"))
    holm_applied = bool(diff_report.get("holm_applied", False))
    comparisons = diff_report.get("comparisons", [])

    # Section 1: Paired Delta-V table
    headers = [
        "Baseline",
        "N",
        "Mean ΔV Diff",
        "Paired SE",
        "95% t-CI",
        "p-value",
        "Sig (95%)",
    ]
    alignments = ["left", "right", "right", "right", "right", "right", "center"]
    if holm_applied:
        headers.extend(["p_holm", "Sig (Holm)"])
        alignments.extend(["right", "center"])

    paired_rows: list[list[str]] = []
    pack_warnings: list[str] = []
    for comp in comparisons:
        label = str(comp.get("key", comp.get("baseline_model", "baseline")))
        if comp.get("pack_mismatch"):
            pack_warnings.append(
                f"Warning: pack_hash mismatch vs {label} (compared with --allow-pack-mismatch)."
            )
        elif comp.get("pack_hash_missing"):
            pack_warnings.append(
                f"Warning: pack_hash missing vs {label} (pack identity unverified)."
            )
        paired = comp.get("paired", {})
        row = [
            label,
            _fmt_int(paired.get("n_items")),
            _fmt_float(paired.get("mean_diff"), digits=2, signed=True),
            _fmt_float(paired.get("paired_se"), digits=2),
            _fmt_ci(paired.get("t_ci95"), digits=2),
            _fmt_pval(paired.get("p_val_two_sided")),
            "yes" if paired.get("significant_95") else "no",
        ]
        if holm_applied:
            row.extend(
                [
                    _fmt_pval(paired.get("p_holm")),
                    "yes" if paired.get("significant_95_holm") else "no",
                ]
            )
        paired_rows.append(row)

    sections: list[str] = []
    title_prefix = "### " if fmt == "markdown" else ""
    sections.append(
        f"{title_prefix}Paired ΔV Diff: {cand_model} vs Baseline(s) (group={group})"
    )
    for warn in pack_warnings:
        sections.append(f"> {warn}" if fmt == "markdown" else warn)
    sections.append(
        _render_table(headers, paired_rows, output_format=fmt, alignments=alignments)
    )

    # Section 2: Clustered behavioral submetric deltas (when available for group)
    beh_rows: list[list[str]] = []
    multi = len(comparisons) > 1
    for comp in comparisons:
        beh = comp.get("behavioral", {})
        if not isinstance(beh, Mapping) or int(beh.get("n_items", 0)) <= 0:
            continue
        base_label = str(comp.get("key", comp.get("baseline_model", "baseline")))
        for metric_key, metric_label in _BEHAVIORAL_METRICS:
            entry = beh.get(metric_key)
            if not isinstance(entry, Mapping):
                continue
            row = [
                metric_label,
                _fmt_pp(entry.get("diff_a_minus_b"), digits=2, signed=True),
                _fmt_ci(
                    entry.get("clustered_boot_ci95"),
                    digits=2,
                    scale=100.0,
                    suffix=" pp",
                ),
                "yes" if entry.get("significant_95") else "no",
            ]
            if multi:
                row.insert(0, base_label)
            beh_rows.append(row)

    if beh_rows:
        beh_headers = [
            "Submetric",
            "Diff (A - B)",
            "95% Clustered Boot CI",
            "Sig (95%)",
        ]
        beh_aligns = ["left", "right", "right", "center"]
        if multi:
            beh_headers.insert(0, "Baseline")
            beh_aligns.insert(0, "left")
        sections.append("")
        sections.append(f"{title_prefix}Clustered Behavioral Submetric Deltas")
        sections.append(
            _render_table(
                beh_headers, beh_rows, output_format=fmt, alignments=beh_aligns
            )
        )

    return "\n".join(sections)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the `spof-bench-report` CLI."""
    ap = argparse.ArgumentParser(
        prog="spof-bench-report",
        description=(
            f"Summarize and statistically compare saved SPOF-Bench evaluation logs "
            f"(v{__version__})."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Print a Markdown summary table across saved submissions or .json.gz / .eval logs\n"
            "  spof-bench-report summary results/submissions/gemini-4-neon.submission.json \\\n"
            "    results/submissions/claude-opus-5.5.submission.json\n"
            "\n"
            "  # Run paired statistical comparisons (automatic Holm-Bonferroni for 2+ baselines)\n"
            "  spof-bench-report diff results/submissions/gemini-4-neon.submission.json \\\n"
            "    results/submissions/claude-opus-5.5.submission.json \\\n"
            "    results/submissions/qwen4-max.submission.json\n"
            "\n"
            "Companion commands:\n"
            "  spof-bench                Run tool-calling LLM agent evaluations\n"
            "  spof-bench-dm             Run System-1 Decision Model evaluations\n"
            "  spof-bench-verify         Verify deterministic replay parity and export compact submissions\n"
            "  spof-bench-privacy-check  Scan JSON reports and submissions for leaked credentials or local paths\n"
        ),
    )
    ap.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show the installed spof-bench package version and exit.",
    )
    subparsers = ap.add_subparsers(
        dest="command",
        required=True,
        help="Report subcommand ('summary' or 'diff').",
    )

    p_sum = subparsers.add_parser(
        "summary",
        help="Print a unified summary table for one or more saved evaluation files.",
        description="Summarize one or more saved SPOF-Bench evaluation files (.json, .json.gz, .submission.json, or Inspect .eval).",
    )
    p_sum.add_argument(
        "files",
        nargs="+",
        help="Evaluation log file(s) to summarize (.json, .json.gz, .submission.json, or Inspect .eval).",
    )
    add_output_format_arg(p_sum, default="markdown")

    p_diff = subparsers.add_parser(
        "diff",
        help="Run paired statistical comparisons between a candidate and one or more baselines.",
        description=(
            "Compare a candidate evaluation run against one or more baseline runs using "
            "paired t-tests, clustered behavioral bootstrap CIs, and Holm-Bonferroni correction "
            "(applied automatically when 2+ baselines are provided)."
        ),
    )
    p_diff.add_argument(
        "candidate",
        help="Candidate evaluation file (.json, .json.gz, .submission.json, or Inspect .eval).",
    )
    p_diff.add_argument(
        "baselines",
        nargs="+",
        help="One or more baseline evaluation files to compare against the candidate.",
    )
    p_diff.add_argument(
        "--group",
        default=None,
        help=(
            "Pack item group filter to compare (e.g. 'base', 'all', 'non_kpi', "
            "'shock,reviewer_saboteur'; default: 'base' if present, else 'all')."
        ),
    )
    p_diff.add_argument(
        "--n-boot",
        type=int,
        default=2000,
        help="Number of bootstrap resamples for confidence intervals (default: 2000).",
    )
    p_diff.add_argument(
        "--allow-pack-mismatch",
        action="store_true",
        help="Allow comparing files whose pack_hash values differ or are missing (emits a warning on stderr).",
    )
    add_output_format_arg(p_diff, default="markdown")

    return ap


def main(argv: list[str] | None = None) -> None:
    """Entry point for the `spof-bench-report` CLI."""
    ap = build_parser()
    args = ap.parse_args(argv)

    try:
        if args.command == "summary":
            records = [load_summary_record(p) for p in args.files]
            print(format_summary_table(records, output_format=args.output_format))
            return

        if args.command == "diff":
            diff_report = compute_diff_report(
                args.candidate,
                args.baselines,
                group=args.group,
                n_boot=args.n_boot,
                allow_pack_mismatch=args.allow_pack_mismatch,
            )
            print(format_diff_report(diff_report, output_format=args.output_format))
            return
    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        TypeError,
        zipfile.BadZipFile,
        OSError,
    ) as exc:
        raise SystemExit(f"ERROR: {exc}") from None

    raise SystemExit(f"ERROR: Unknown command: {args.command!r}")


if __name__ == "__main__":
    main()
