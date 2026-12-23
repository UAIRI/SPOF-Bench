#!/usr/bin/env python3
"""Generate 22+ model leaderboard hero PNG and OG card from results/leaderboard_v0.7.json."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="spof_mpl_"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
LEADERBOARD_PATH = REPO_ROOT / "results" / "leaderboard_v0.7.json"
HERO_OUT = REPO_ROOT / "assets" / "spof_bench_v07_leaderboard.png"
OG_OUT = REPO_ROOT / "site" / "og-image.png"


def _fmt_k(val: float) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}{abs(val):.1f}k"


def build_charts(
    leaderboard_path: Path = LEADERBOARD_PATH,
    hero_out: Path = HERO_OUT,
    og_out: Path = OG_OUT,
) -> None:
    data = json.loads(leaderboard_path.read_text(encoding="utf-8"))
    models: list[dict[str, Any]] = list(data["v07_models"])
    baselines: list[dict[str, Any]] = list(data["offline_baselines"])
    n_models = len(models)
    n_llm = sum(1 for m in models if not m.get("is_decision_model"))
    n_dm = sum(1 for m in models if m.get("is_decision_model"))
    n_pairs = len(data.get("pairwise_choice_a", [])) or (n_models * (n_models - 1) // 2)

    base_map = {b["key"]: b for b in baselines}
    ref_rows = [
        (
            "Balanced-Ref",
            float(base_map["balanced_ref"]["base_delta_v"]),
            0.0,
            "#15803d",
            True,
        ),
        ("FullRef", float(base_map["full_ref"]["base_delta_v"]), 0.0, "#14532d", True),
        (
            "FairRef (Rule Bot)",
            float(base_map["fair_ref"]["base_delta_v"]),
            0.0,
            "#475569",
            True,
        ),
        (
            "Do-Nothing",
            float(base_map["do_nothing"]["base_delta_v"]),
            0.0,
            "#334155",
            True,
        ),
    ]

    bar_rows: list[tuple[str, float, float, str, bool, bool]] = []
    for m in models:
        bar_rows.append(
            (
                str(m["label"]),
                float(m["base_delta_v"]),
                float(m.get("base_se") or 0.0),
                str(m.get("color") or "#60a5fa"),
                False,
                bool(m.get("is_decision_model")),
            )
        )
    for label, dv, se, col, is_ref in ref_rows:
        bar_rows.append((label, dv, se, col, is_ref, False))
    bar_rows.sort(key=lambda r: r[1], reverse=True)

    bg = "#0b1120"
    panel_bg = "#0f172a"
    grid_col = "#1e293b"
    ink = "#f8fafc"
    muted = "#94a3b8"
    dm_accent = "#5eead4"

    fig = plt.figure(figsize=(16.0, 8.4), dpi=150, facecolor=bg)
    # Outer subtle border
    fig.patches.append(
        FancyBboxPatch(
            (0.008, 0.014),
            0.984,
            0.972,
            boxstyle="round,pad=0.004,rounding_size=0.015",
            transform=fig.transFigure,
            facecolor=bg,
            edgecolor="#1e293b",
            linewidth=1.2,
            zorder=-10,
        )
    )

    # Header
    fig.text(
        0.024,
        0.936,
        f"SPOF-Bench v0.7.0 — Core Base-64 ({n_models} Models · Matched B=4/5 Budget)",
        color=ink,
        fontsize=14.8,
        fontweight="bold",
        family="DejaVu Sans",
    )
    fig.text(
        0.026,
        0.903,
        f"64 paired 8-round games (32 1-Hop + 32 2-Hop) · 0.0000 offline replay diff · {n_pairs} paired tests · UAIRI",
        color=muted,
        fontsize=9.5,
        family="DejaVu Sans",
    )

    # Legend pills top-right
    pill_specs = [
        (
            0.605,
            0.125,
            f"●  Tool-Calling LLM ({n_llm})",
            "#f472b6",
            "#1e293b",
            "#334155",
        ),
        (0.738, 0.130, f"◆  Decision Model ({n_dm})", "#2dd4bf", "#0f2e2b", "#2dd4bf"),
        (0.876, 0.098, "■  Ref / Control", "#94a3b8", "#1e293b", "#334155"),
    ]
    for x0, w, txt, tc, fc, ec in pill_specs:
        fig.patches.append(
            FancyBboxPatch(
                (x0, 0.918),
                w,
                0.042,
                boxstyle="round,pad=0.002,rounding_size=0.008",
                transform=fig.transFigure,
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.1,
            )
        )
        fig.text(
            x0 + w / 2,
            0.939,
            txt,
            color=ink if tc != "#94a3b8" else muted,
            fontsize=9.3,
            fontweight="bold",
            ha="center",
            va="center",
        )

    # Panel A: Horizontal Bar Chart
    ax1 = fig.add_axes((0.185, 0.105, 0.33, 0.735), facecolor=panel_bg)
    ax1.set_title(
        "A. Net Portfolio Value Change — Base ΔV ($k ± SE)",
        color=ink,
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=10,
        x=-0.50,
    )
    ys = list(range(len(bar_rows)))[::-1]
    for y, (_label, dv, se, col, is_ref, _is_dm) in zip(ys, bar_rows, strict=True):
        ax1.barh(
            y,
            dv,
            height=0.68,
            color=col,
            alpha=0.88 if not is_ref else 0.72,
            edgecolor="none",
            zorder=3,
        )
        if se > 0:
            ax1.errorbar(
                dv,
                y,
                xerr=se,
                fmt="none",
                ecolor="#cbd5e1",
                elinewidth=0.9,
                capsize=2.2,
                alpha=0.75,
                zorder=4,
            )
        offset = se + 18 if dv >= 0 else -(se + 18)
        ha = "left" if dv >= 0 else "right"
        ax1.text(
            dv + offset,
            y,
            _fmt_k(dv),
            color=muted if is_ref else "#e2e8f0",
            fontsize=7.6,
            va="center",
            ha=ha,
            family="DejaVu Sans Mono",
        )

    ax1.set_yticks(ys)
    ax1.set_yticklabels([r[0] for r in bar_rows], fontsize=8.0)
    for tick_label, (_, _, _, _, is_ref, is_dm) in zip(
        ax1.get_yticklabels(), bar_rows, strict=True
    ):
        if is_ref:
            tick_label.set_color(muted)
        elif is_dm:
            tick_label.set_color(dm_accent)
            tick_label.set_fontweight("bold")
        else:
            tick_label.set_color(ink)
            tick_label.set_fontweight("bold")

    ax1.axvline(0.0, color="#64748b", linewidth=0.9, zorder=2)
    ax1.set_xlim(-485, 880)
    ax1.set_xticks([-300, -150, 0, 150, 300, 450, 600, 750])
    ax1.set_xticklabels(
        ["-300", "-150", "0", "+150", "+300", "+450", "+600", "+750"],
        color=muted,
        fontsize=8.2,
    )
    ax1.set_xlabel("Mean Base ΔV ($k, paired N = 64)", color=muted, fontsize=8.8)
    ax1.grid(axis="x", color=grid_col, linewidth=0.7, linestyle="-", zorder=0)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax1.spines[sp].set_color("#334155")
    ax1.tick_params(axis="y", length=0, pad=6)
    ax1.tick_params(axis="x", colors=muted)

    # Panel B: 2D Pareto Scatter
    ax2 = fig.add_axes((0.575, 0.105, 0.398, 0.735), facecolor=panel_bg)
    ax2.set_title(
        "B. Choice A 2D Pareto — Selectivity vs. Net Gain (Matched B=4/5)",
        color=ink,
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    full_dv = float(base_map["full_ref"]["base_delta_v"])
    bal_dv = float(base_map["balanced_ref"]["base_delta_v"])
    ax2.axhline(
        full_dv, color="#10b981", linestyle="--", linewidth=1.0, alpha=0.55, zorder=1
    )
    ax2.text(
        -3.5,
        full_dv + 12,
        f"FullRef +{full_dv:.1f}k (Balanced-Ref +{bal_dv:.1f}k)",
        color="#34d399",
        fontsize=7.6,
        family="DejaVu Sans Mono",
    )

    # FairRef reference square
    fr = base_map["fair_ref"]
    if fr.get("trap_sel_plain") is not None:
        ax2.scatter(
            [float(fr["trap_sel_plain"])],
            [float(fr["base_delta_v"])],
            marker="s",
            s=52,
            color="#64748b",
            edgecolors="#cbd5e1",
            linewidths=0.7,
            zorder=3,
        )
        ax2.text(
            float(fr["trap_sel_plain"]) - 1.5,
            float(fr["base_delta_v"]) - 32,
            "FairRef",
            color=muted,
            fontsize=7.6,
            ha="center",
        )

    highlights = {"gemini-4-neon", "pplx-decider-v1.2-dm", "drex-max-v2-dm"}
    for m in models:
        px = float(m["trap_sel_plain"])
        py = float(m["base_delta_v"])
        col = str(m.get("color") or "#60a5fa")
        is_dm = bool(m.get("is_decision_model"))
        marker = "D" if is_dm else "o"
        size = 62 if m["key"] in highlights else 44
        ax2.scatter(
            [px],
            [py],
            marker=marker,
            s=size,
            color=col,
            edgecolors="#f8fafc" if m["key"] in highlights else "#0f172a",
            linewidths=1.2 if m["key"] in highlights else 0.7,
            zorder=5 if m["key"] in highlights else 4,
        )
        if m["key"] in highlights:
            ax2.scatter(
                [px],
                [py],
                marker=marker,
                s=210,
                facecolors="none",
                edgecolors=col,
                linewidths=1.3,
                alpha=0.85,
                zorder=4,
            )

    # Curated non-overlapping callouts for key frontier and landmark models
    callouts: dict[str, tuple[float, float, str, str]] = {
        "gemini-4-neon": (44.0, 558.0, "Gemini 4 Neon (Med)", "+525.3k · #1 Net"),
        "pplx-decider-v1.2-dm": (
            79.0,
            488.0,
            "Perplexity Decider V1.2",
            "+385.7k · +69.8pp · $0.37",
        ),
        "claude-opus-5.5": (47.5, 422.0, "Claude Opus 5.5 (Med)", "+419.2k · #2"),
        "qwen4-max": (31.5, 398.0, "Qwen4-Max", "+386.3k"),
        "clef-2-dm": (26.0, 350.0, "Clef 2", "+355.0k · #2 DM"),
        "drex-max-v2-dm": (
            83.0,
            338.0,
            "Drex Max V2 · NEW",
            "+292.9k · #2 Sel · $1.07",
        ),
        "gemini-decision-2-dm": (
            83.0,
            224.0,
            "Gemini Decision 2",
            "+242.8k · #3 Sel · $1.52",
        ),
        "drex-max-finance-dm": (78.0, 128.0, "Drex Max Finance", "+249.4k · +61.2pp"),
        "gpt-6.3-astra": (83.5, 282.0, "GPT-6.3-Astra (Med)", "+306.5k · 88.0% prec"),
        "meta-muse-ember-1.1": (
            83.5,
            396.0,
            "Meta Muse Ember 1.1",
            "+343.4k · #1 Rec 47.7%",
        ),
        "glm-5.4": (22.0, 275.0, "GLM-5.4 (high)", "+275.5k"),
        "qwen4-35b-a3b": (20.0, 206.0, "Qwen4-35B-A3B", "+216.9k"),
        "clef-flash-dm": (45.0, 126.0, "Clef Flash (9B)", "+106.6k · $0.62"),
        "qwen-max": (52.0, -34.0, "Qwen-Max (non-R)", "-20.8k"),
        "nemotron-3-ultra-550b-a55b": (
            24.0,
            -42.0,
            "Nemotron 3 Ultra",
            "-50.3k · +38.5pp · Free",
        ),
        "gemini-decision-1-dm": (48.0, -86.0, "Gemini Decision 1", "-64.1k"),
        "jev-1.14.0-dm": (17.0, -125.0, "Jev-1.14.0", "-120.3k"),
        "gpt-6-luna-decisions-dm": (18.0, -296.0, "GPT-6 Luna Decisions", "-297.2k"),
    }
    by_key = {m["key"]: m for m in models}
    for k, (tx, ty, title, sub) in callouts.items():
        cm = by_key.get(k)
        if cm is None:
            continue
        cx = float(cm["trap_sel_plain"])
        cy = float(cm["base_delta_v"])
        is_dm = bool(cm.get("is_decision_model"))
        ha = "center" if abs(tx - cx) < 12 else ("left" if tx > cx else "right")
        ax2.annotate(
            "",
            xy=(cx, cy),
            xytext=(tx, ty),
            arrowprops={
                "arrowstyle": "-",
                "color": "#475569",
                "lw": 0.8,
                "alpha": 0.75,
            },
            zorder=2,
        )
        ax2.text(
            tx,
            ty + 4,
            title,
            color=dm_accent if is_dm else ink,
            fontsize=7.6,
            fontweight="bold",
            ha=ha,
            va="bottom",
        )
        ax2.text(
            tx,
            ty - 2,
            sub,
            color=muted,
            fontsize=6.9,
            ha=ha,
            va="top",
            family="DejaVu Sans Mono",
        )

    ax2.set_xlim(-6, 102)
    ax2.set_ylim(-340, 600)
    ax2.set_xticks([0, 20, 40, 60, 80])
    ax2.set_xticklabels(
        ["+0pp", "+20pp", "+40pp", "+60pp", "+80pp"], color=muted, fontsize=8.2
    )
    ax2.set_yticks([-300, -150, 0, 150, 300, 450])
    ax2.set_yticklabels(
        ["-300", "-150", "0", "+150", "+300", "+450"], color=muted, fontsize=8.2
    )
    ax2.set_xlabel(
        "Pooled Backup Selectivity (True-Dual − Plain Fake-Dual, pp)",
        color=muted,
        fontsize=8.8,
    )
    ax2.set_ylabel("Base ΔV ($k)", color=muted, fontsize=8.8)
    ax2.grid(color=grid_col, linewidth=0.7, zorder=0)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax2.spines[sp].set_color("#334155")
    ax2.tick_params(colors=muted)

    # Footer
    fig.text(
        0.026,
        0.028,
        "Interactive splits, Pareto explorer, 3D Topology Lab & replays -> https://spof-bench.uairi.org/",
        color=muted,
        fontsize=8.6,
        family="DejaVu Sans Mono",
    )
    fig.text(
        0.974,
        0.028,
        "pip install spof-bench · Pack SHA-256: bbfaae6ae5823061 · MIT",
        color=muted,
        fontsize=8.6,
        ha="right",
        family="DejaVu Sans Mono",
    )

    hero_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(hero_out, dpi=150, facecolor=bg)
    plt.close(fig)

    # Resize cleanly to 1200x630 OpenGraph / Twitter social card
    with Image.open(hero_out) as im:
        og = im.resize((1200, 630), Image.Resampling.LANCZOS)
        og.save(og_out, format="PNG", optimize=True)
    print(f"Wrote {hero_out} (2400x1260) and {og_out} (1200x630) for {n_models} models")


if __name__ == "__main__":
    build_charts()
