/* Validation Checks (with dynamic pass/fail badges & full qc_l2 reporting), All-55 Paired Statistical Tests & Technical Drawer */
(function () {
  const escHtml = (s) =>
    typeof window !== "undefined" && window.SPOF && window.SPOF.esc
      ? window.SPOF.esc(s)
      : String(s)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;");

  const isZh = () => typeof window !== "undefined" && window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh";

  let DATA = null;
  let pairFilter = "llm"; // llm (15) | dm (10) | cross (30) | all (55)

  function allGatesPass(section, keys) {
    if (!section) return false;
    const details = section.gate_details || {};
    if (Array.isArray(keys) && keys.length > 0) {
      return keys.every((k) => Boolean(details[k]));
    }
    const vals = Object.values(details);
    return Boolean(section.passed_all_gates) && (vals.length === 0 || vals.every(Boolean));
  }

  function resolveL2Tier(vc, tier) {
    const key = tier === "D2" ? "l2_d2" : "l2_d3";
    if (vc[key]) return vc[key];
    const l2 = vc.qc_l2;
    if (!l2) return null;
    const metrics = l2[tier] || l2[`${tier}_metrics`];
    if (!metrics) return null;
    return {
      ...metrics,
      passed_all_gates:
        metrics.passed_all_gates !== undefined ? Boolean(metrics.passed_all_gates) : Boolean(l2[`${tier}_passed`]),
      gate_details: metrics.gate_details || l2[`${tier}_gates`] || {},
    };
  }

  function buildValidationRows(data, zh) {
    const vc = (data && data.validation_checks) || {};
    const sd2 = vc.structural_d2 || {};
    const sd3 = vc.structural_d3 || {};
    const p0 = vc.core_p0_mod10 || {};
    const pd2 = vc.paraphrase_d2 || {};
    const pd3 = vc.paraphrase_d3 || {};
    const l2 = vc.qc_l2 || null;
    const l2d2 = resolveL2Tier(vc, "D2");
    const l2d3 = resolveL2Tier(vc, "D3");

    const modKeys = [
      "gate6_vendor_mod_n_no_leak (|AUC-0.5|<=0.05)",
      "gate6_vendor_id_diff_no_leak (|AUC-0.5|<=0.05)",
      "gate6_vendor_id_fragile_no_leak (|AUC-0.5|<=0.06)",
    ];
    const modPass =
      allGatesPass(sd2, modKeys) &&
      allGatesPass(sd3, modKeys) &&
      Boolean(sd2.passed_all_gates) &&
      Boolean(sd3.passed_all_gates) &&
      typeof p0.p0_mod_n_roc_auc === "number" &&
      Math.abs(p0.p0_mod_n_roc_auc - 0.5) <= 0.05;

    const degKeys = [
      "gate6_exact_uniform_node_vendor_degree",
      "gate6_unique_entity_names_skin_a_and_b",
      "gate7_pair_repeat_prior_no_leak (|AUC-0.5|<=0.07)",
      "gate7_pair_repeat_total_no_leak (|AUC-0.5|<=0.07)",
    ];
    const degPass =
      allGatesPass(sd2, degKeys) &&
      allGatesPass(sd3, degKeys) &&
      Boolean(sd2.passed_all_gates) &&
      Boolean(sd3.passed_all_gates);

    const paraKeys = [
      "visible_facts_100pct_text_parity",
      "zero_canonical_bulletin_cliches",
      "zero_memo_answer_or_core_leak",
      "paraphrased_skin_length_parity (0.85..1.15)",
      "paraphrased_vendor_phrasing_only_no_leak (|AUC-0.5|<=0.08)",
      "paraphrased_vendor_raw_no_leak (|AUC-0.5|<=0.10)",
    ];
    const paraPass =
      allGatesPass(pd2, paraKeys) &&
      allGatesPass(pd3, paraKeys) &&
      Boolean(pd2.passed_all_gates) &&
      Boolean(pd3.passed_all_gates);

    const rows = [
      [
        zh ? "供应商编号随机打乱（防找规律）" : "Permuted Vendor-to-Upstream Mapping",
        `1-Hop AUC ${Number(sd2.mod_n_auc).toFixed(3)} · 2-Hop AUC ${Number(sd3.mod_n_auc).toFixed(3)} · P0 ${Number(p0.p0_mod_n_roc_auc).toFixed(3)}`,
        "|AUC − 0.5| ≤ 0.05",
        modPass,
      ],
      [
        zh ? "上游度数与供应商组合频次均衡" : "Uniform Degree & Balanced Pair Frequency",
        `1-Hop AUC ${Number(sd2.pair_repeat_prior_auc).toFixed(3)} · 2-Hop AUC ${Number(sd3.pair_repeat_prior_auc).toFixed(3)}`,
        "|AUC − 0.5| ≤ 0.07",
        degPass,
      ],
      [
        zh ? "改写文本表层中性度（防猜字眼）" : "Paraphrased Document Neutrality",
        `1-Hop AUC ${Number(pd2.paraphrased_vendor_phrasing_auc).toFixed(3)} · 2-Hop AUC ${Number(pd3.paraphrased_vendor_phrasing_auc).toFixed(3)}`,
        "|AUC − 0.5| ≤ 0.08",
        paraPass,
      ],
    ];

    if (l2d2 && l2d3) {
      const lrGateKey = "numeric_dual_no_leak_lr (|AUC-0.5| <= 0.07)";
      const gbmGateKey = "numeric_dual_no_leak_gbm (|AUC-0.5| <= 0.07)";

      rows.push([
        zh ? "L2 双路数值泄漏检测 · 1-Hop (D2) LR" : "L2 Dual-Path Numeric Leakage · 1-Hop (D2) LR",
        `AUC ${Number(l2d2.numeric_dual_auc_lr).toFixed(3)} (n=${l2d2.n_dual_candidates}, ${l2d2.n_worlds}w)`,
        "|AUC − 0.5| ≤ 0.07",
        allGatesPass(l2d2, [lrGateKey]),
      ]);
      rows.push([
        zh ? "L2 双路数值泄漏检测 · 1-Hop (D2) GBM" : "L2 Dual-Path Numeric Leakage · 1-Hop (D2) GBM",
        `AUC ${Number(l2d2.numeric_dual_auc_gbm).toFixed(3)} (n=${l2d2.n_dual_candidates}, ${l2d2.n_worlds}w)`,
        "|AUC − 0.5| ≤ 0.07",
        allGatesPass(l2d2, [gbmGateKey]),
      ]);
      rows.push([
        zh ? "L2 双路数值泄漏检测 · 2-Hop (D3) LR" : "L2 Dual-Path Numeric Leakage · 2-Hop (D3) LR",
        `AUC ${Number(l2d3.numeric_dual_auc_lr).toFixed(3)} (n=${l2d3.n_dual_candidates}, ${l2d3.n_worlds}w)`,
        "|AUC − 0.5| ≤ 0.07",
        allGatesPass(l2d3, [lrGateKey]),
      ]);
      rows.push([
        zh ? "L2 双路数值泄漏检测 · 2-Hop (D3) GBM" : "L2 Dual-Path Numeric Leakage · 2-Hop (D3) GBM",
        `AUC ${Number(l2d3.numeric_dual_auc_gbm).toFixed(3)} (n=${l2d3.n_dual_candidates}, ${l2d3.n_worlds}w)`,
        "|AUC − 0.5| ≤ 0.07",
        allGatesPass(l2d3, [gbmGateKey]),
      ]);

      if (l2 && l2.D3_followup_200w) {
        const f2 = l2.D3_followup_200w;
        rows.push([
          zh ? "L2 数值泄漏大样本复检 · 2-Hop (200 世界)" : "L2 Numeric Leakage Follow-Up · 2-Hop (200-world check)",
          `LR ${Number(f2.numeric_dual_auc_lr).toFixed(3)} · GBM ${Number(f2.numeric_dual_auc_gbm).toFixed(3)} · Single LR ${Number(f2.numeric_single_auc_lr).toFixed(3)} (n=${f2.n_dual_candidates})`,
          "|AUC − 0.5| ≤ 0.07",
          Boolean(f2.passed_all_gates),
        ]);
      }
    }

    const brandHits = Number(pd2.banned_brand_hits) + Number(pd3.banned_brand_hits);
    const brandPass =
      allGatesPass(pd2, ["zero_real_brands_and_skin_b_it_jargon"]) &&
      allGatesPass(pd3, ["zero_real_brands_and_skin_b_it_jargon"]) &&
      brandHits === 0;

    const models = Array.isArray(data && data.v07_models) ? data.v07_models : [];
    const replayDiffs = models
      .map((m) => Math.abs(Number(m.replay_diff)))
      .filter((v) => Number.isFinite(v));
    const maxReplayDiff = replayDiffs.length === models.length && models.length > 0 ? Math.max(...replayDiffs) : NaN;
    const replayPass = Number.isFinite(maxReplayDiff) && maxReplayDiff === 0;

    rows.push(
      [
        zh ? "100% 虚构供应商名（无真实厂商）" : "Fictional Entity Vocabulary (No Real Brands)",
        zh ? `真实厂商名命中: ${brandHits}` : `Real brand matches: ${brandHits}`,
        "0",
        brandPass,
      ],
      [
        zh ? "离线确定性重放核验" : "Deterministic Offline Replay Parity",
        `max |ΔV_live − ΔV_replay| = ${Number.isFinite(maxReplayDiff) ? maxReplayDiff.toFixed(4) : "N/A"}`,
        "== 0.0000",
        replayPass,
      ]
    );

    return rows;
  }

  function renderValidationRowsHtml(data, zh) {
    return buildValidationRows(data, zh)
      .map(
        ([name, obs, thr, pass]) => `<tr>
            <td class="left"><strong>${escHtml(name)}</strong></td>
            <td class="left mono" style="font-size:12.5px;">${escHtml(obs)}</td>
            <td class="left mono" style="font-size:12px;color:var(--muted);">${escHtml(thr)}</td>
            <td><span class="pill ${pass ? "pill-green" : "pill-red"}" style="font-size:11px;padding:2px 8px;">${pass ? (zh ? "通过" : "PASS") : (zh ? "未过" : "FAIL")}</span></td>
          </tr>`
      )
      .join("");
  }

  function render() {
    if (!DATA || typeof document === "undefined") return;
    const { esc, fmtSigned, fmtP } = window.SPOF;
    const zh = isZh();

    const gBody = document.getElementById("gates-tbody");
    if (gBody) {
      gBody.innerHTML = renderValidationRowsHtml(DATA, zh);
    }

    const pBody = document.getElementById("pairwise-tbody");
    if (pBody) {
      const allRows = DATA.pairwise_choice_a || [];
      const visRows = pairFilter === "all" ? allRows : allRows.filter((r) => (r.pair_kind || "llm") === pairFilter);
      const useFamily = pairFilter !== "all";
      pBody.innerHTML = visRows
        .map((r) => {
          const pDv = useFamily && r.dv_p_holm_family !== undefined
            ? r.dv_p_holm_family
            : (r.dv_p_holm_all_pairs !== undefined ? r.dv_p_holm_all_pairs : r.dv_p_holm_all);
          const pTs = useFamily && r.trapsel_p_holm_family !== undefined
            ? r.trapsel_p_holm_family
            : (r.trapsel_p_holm_all_pairs !== undefined ? r.trapsel_p_holm_all_pairs : r.trapsel_p_holm_m2);
          const sigDv = pDv < 0.05;
          const sigTs = pTs < 0.05;
          const kindBadge = r.pair_kind === "cross"
            ? `<span class="edition-pill" style="margin-left:6px;">${zh ? "跨协议" : "Cross"}</span>`
            : r.pair_kind === "dm"
              ? `<span class="edition-pill" style="margin-left:6px;">${zh ? "决策型" : "DM"}</span>`
              : "";
          return `<tr>
            <td class="left"><strong>${esc(r.model_a)}</strong> <span style="color:var(--muted);">vs</span> ${esc(r.model_b)}${kindBadge}</td>
            <td class="num ${r.dv_diff >= 0 ? "val-pos" : "val-neg"}">${fmtSigned(r.dv_diff, 1)}<span class="se-muted">±${r.dv_se.toFixed(1)}</span></td>
            <td class="num">${r.dv_t.toFixed(2)}</td>
            <td class="num">${fmtP(r.dv_p)}</td>
            <td class="num" style="font-weight:${sigDv ? 600 : 400};color:${sigDv ? "var(--green)" : "var(--muted)"};">${fmtP(pDv)}</td>
            <td class="num">${fmtSigned(r.trapsel_diff_pp, 1, "pp")}</td>
            <td class="num" style="font-weight:${sigTs ? 600 : 400};color:${sigTs ? "var(--green)" : "var(--muted)"};">${fmtP(pTs)}</td>
          </tr>`;
        })
        .join("");
    }
  }

  function openDrawerIfTargeted() {
    if (typeof document === "undefined" || typeof location === "undefined") return;
    const hash = location.hash.replace(/^#/, "");
    if (hash === "stats" || hash === "tech-details" || hash === "validation") {
      const d = document.getElementById("tech-details");
      if (d) d.open = true;
      const target = document.getElementById(hash);
      if (target) setTimeout(() => target.scrollIntoView({ behavior: "smooth", block: "start" }), 60);
    }
  }

  async function init() {
    DATA = await window.SPOF.loadJSON("data/benchmark_data.json");
    document.querySelectorAll("#pair-filter-tabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        pairFilter = btn.getAttribute("data-pair-filter") || "llm";
        document.querySelectorAll("#pair-filter-tabs .tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        render();
      });
    });
    window.addEventListener("spof:langchange", render);
    window.addEventListener("hashchange", openDrawerIfTargeted);
    render();
    openDrawerIfTargeted();
  }

  if (typeof window !== "undefined") {
    window.SPOF_METHODOLOGY = { buildValidationRows, renderValidationRowsHtml };
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { buildValidationRows, renderValidationRowsHtml };
  }

  if (typeof document !== "undefined") {
    document.addEventListener("DOMContentLoaded", () => {
      if (document.getElementById("gates-tbody")) {
        init().catch((err) => console.error(err));
      }
    });
  }
})();
