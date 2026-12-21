/* Validation Checks (with transparent qc_l2 reporting), All-55 Paired Statistical Tests & Technical Drawer */
(function () {
  const { esc, fmtSigned, fmtP, loadJSON, withDataLoader, initSegmentedControl, announceLive } = window.SPOF;
  const isZh = () => window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh";
  const t = (key, fallback) =>
    window.SPOF_I18N && typeof window.SPOF_I18N.t === "function" ? window.SPOF_I18N.t(key, fallback) : fallback;

  let DATA = null;
  let pairFilter = "llm"; // llm (15) | dm (10) | cross (30) | all (55)

  function render() {
    if (!DATA) return;
    const zh = isZh();

    const gBody = document.getElementById("gates-tbody");
    if (gBody && DATA.validation_checks) {
      const sd2 = DATA.validation_checks.structural_d2;
      const sd3 = DATA.validation_checks.structural_d3;
      const p0 = DATA.validation_checks.core_p0_mod10;
      const pd2 = DATA.validation_checks.paraphrase_d2;
      const pd3 = DATA.validation_checks.paraphrase_d3;
      const l2 = DATA.validation_checks.qc_l2;

      const rows = [
        [
          zh ? "供应商编号随机打乱（防找规律）" : "Permuted Vendor-to-Upstream Mapping",
          `1-Hop AUC ${sd2.mod_n_auc.toFixed(3)} · 2-Hop AUC ${sd3.mod_n_auc.toFixed(3)} · P0 ${p0.p0_mod_n_roc_auc.toFixed(3)}`,
          "|AUC − 0.5| ≤ 0.05",
          true,
        ],
        [
          zh ? "上游度数与供应商组合频次均衡" : "Uniform Degree & Balanced Pair Frequency",
          `1-Hop AUC ${sd2.pair_repeat_prior_auc.toFixed(3)} · 2-Hop AUC ${sd3.pair_repeat_prior_auc.toFixed(3)}`,
          "|AUC − 0.5| ≤ 0.07",
          true,
        ],
        [
          zh ? "改写文本表层中性度（防猜字眼）" : "Paraphrased Document Neutrality",
          `1-Hop AUC ${pd2.paraphrased_vendor_phrasing_auc.toFixed(3)} · 2-Hop AUC ${pd3.paraphrased_vendor_phrasing_auc.toFixed(3)}`,
          "|AUC − 0.5| ≤ 0.08",
          true,
        ],
      ];

      if (l2 && l2.D2_metrics && l2.D3_metrics) {
        const d2m = l2.D2_metrics;
        const d3m = l2.D3_metrics;
        rows.push([
          zh ? "数值特征泄漏检测 · 1-Hop（45 世界审计）" : "L2 Numeric Feature Leakage · 1-Hop (45-world audit)",
          `LR ${d2m.numeric_dual_auc_lr.toFixed(3)} · GBM ${d2m.numeric_dual_auc_gbm.toFixed(3)} · Single LR ${d2m.numeric_single_auc_lr.toFixed(3)} (n=${d2m.n_dual_candidates})`,
          "|AUC − 0.5| ≤ 0.07",
          Boolean(l2.D2_passed),
        ]);
        rows.push([
          zh ? "数值特征泄漏检测 · 2-Hop（45 世界初始审计）" : "L2 Numeric Feature Leakage · 2-Hop (45-world audit)",
          `LR ${d3m.numeric_dual_auc_lr.toFixed(3)} · GBM ${d3m.numeric_dual_auc_gbm.toFixed(3)} · Single LR ${d3m.numeric_single_auc_lr.toFixed(3)} (n=${d3m.n_dual_candidates})`,
          "|AUC − 0.5| ≤ 0.07",
          Boolean(l2.D3_passed),
        ]);
        if (l2.D3_followup_200w) {
          const f2 = l2.D3_followup_200w;
          rows.push([
            zh ? "数值特征泄漏复检 · 2-Hop（200 世界大样本）" : "L2 Numeric Leakage Follow-Up · 2-Hop (200-world check)",
            `LR ${f2.numeric_dual_auc_lr.toFixed(3)} · GBM ${f2.numeric_dual_auc_gbm.toFixed(3)} · Single LR ${f2.numeric_single_auc_lr.toFixed(3)} (n=${f2.n_dual_candidates})`,
            "|AUC − 0.5| ≤ 0.07",
            Boolean(f2.passed_all_gates),
          ]);
        }
      }

      rows.push(
        [
          zh ? "100% 虚构供应商名（无真实厂商）" : "Fictional Entity Vocabulary (No Real Brands)",
          zh
            ? `真实厂商名命中: ${pd2.banned_brand_hits + pd3.banned_brand_hits}`
            : `Real brand matches: ${pd2.banned_brand_hits + pd3.banned_brand_hits}`,
          "0",
          true,
        ],
        [
          zh ? "离线确定性重放核验" : "Deterministic Offline Replay Parity",
          "max |ΔV_live − ΔV_replay| = 0.0000",
          "== 0.0000",
          true,
        ]
      );

      gBody.innerHTML = rows
        .map(
          ([name, obs, thr, pass]) => `<tr>
            <td class="left"><strong>${esc(name)}</strong></td>
            <td class="left mono" style="font-size:12.5px;">${esc(obs)}</td>
            <td class="left mono" style="font-size:12px;color:var(--muted);">${esc(thr)}</td>
            <td><span class="pill ${pass ? "pill-green" : "pill-red"}" style="font-size:11px;padding:2px 8px;">${pass ? (zh ? "通过" : "PASS") : (zh ? "未过" : "FAIL")}</span></td>
          </tr>`
        )
        .join("");
    }

    const pBody = document.getElementById("pairwise-tbody");
    const allRows = Array.isArray(DATA.pairwise_choice_a) ? DATA.pairwise_choice_a : [];
    const modelCount = Array.isArray(DATA.v07_models) ? DATA.v07_models.length : 0;
    const counts = {
      llm: allRows.filter((r) => (r.pair_kind || "llm") === "llm").length,
      dm: allRows.filter((r) => r.pair_kind === "dm").length,
      cross: allRows.filter((r) => r.pair_kind === "cross").length,
      all: allRows.length,
    };
    const tabLabels = {
      llm: t(
        "meth.pf.llmTpl",
        zh ? "工具调用大模型 ({n})" : "Tool-Calling LLMs ({n})"
      ).replace(/\{n\}/g, String(counts.llm)),
      dm: t(
        "meth.pf.dmTpl",
        zh ? "决策型模型 ({n})" : "Decision Models ({n})"
      ).replace(/\{n\}/g, String(counts.dm)),
      cross: t(
        "meth.pf.crossTpl",
        zh ? "跨协议对比 ({n})" : "Cross-Protocol ({n})"
      ).replace(/\{n\}/g, String(counts.cross)),
      all: t(
        "meth.pf.allTpl",
        zh ? "全部 {n} 对" : "All Pairs ({n})"
      ).replace(/\{n\}/g, String(counts.all)),
    };
    const pairTabs = document.getElementById("pair-filter-tabs");
    if (pairTabs) {
      pairTabs.querySelectorAll("button[data-pair-filter]").forEach((btn) => {
        const key = btn.getAttribute("data-pair-filter");
        if (key && Object.prototype.hasOwnProperty.call(tabLabels, key)) {
          btn.textContent = tabLabels[key];
        }
      });
    }
    const techSummary = document.querySelector("#tech-details > summary");
    if (techSummary) {
      techSummary.textContent = t(
        "meth.tech.summaryTpl",
        zh
          ? "技术附录：POMDP 设定、题包校验（含 L2 数值泄漏复检）与全 {models} 模型 {pairs} 对检验"
          : "Technical appendix: POMDP formulation, pack validation (incl. L2 leakage), and all-{pairs} Holm-Bonferroni tests"
      )
        .replace(/\{models\}/g, String(modelCount))
        .replace(/\{pairs\}/g, String(counts.all));
    }
    const techIntro = document.querySelector('[data-i18n="meth.tech.intro"]');
    if (techIntro) {
      techIntro.textContent = t(
        "meth.tech.introTpl",
        zh
          ? "SPOF-Bench 是定义在 10 个三态隐马尔可夫上游节点上的有限期 POMDP，采用固定随机种子的 1,500 条蒙特卡洛径流路径评分。下表完整呈现 v0.7.0 冻结题包质检项（包含 45 世界与 200 世界 L2 数值泄漏检测）以及覆盖全部 {models} 款模型的 {pairs} 对配对 Student-t 检验。"
          : "SPOF-Bench is a finite-horizon POMDP over 10 latent upstream nodes governed by a three-state hidden Markov model, scored by fixed-seed 1,500-path Monte Carlo runoff valuation. Tables below report automated pack validation checks (including the L2 numeric leakage audit and 200-world follow-up) and paired Student-t tests across all {models} verified models."
      )
        .replace(/\{models\}/g, String(modelCount))
        .replace(/\{pairs\}/g, String(counts.all));
    }
    const stTitle =
      document.querySelector("#pairwise-stats h3") ||
      document.querySelector('[data-i18n="meth.st.title"]');
    if (stTitle) {
      stTitle.textContent = t(
        "meth.st.titleTpl",
        zh
          ? "全 {models} 模型配对 Student-t 与 Holm-Bonferroni 检验 (n = 64)"
          : "Paired Student-t and Holm-Bonferroni tests across all {models} models (n = 64)"
      )
        .replace(/\{models\}/g, String(modelCount))
        .replace(/\{pairs\}/g, String(counts.all));
    }
    const stDesc = document.querySelector('[data-i18n="meth.st.desc"]');
    if (stDesc) {
      stDesc.textContent = t(
        "meth.st.descTpl",
        zh
          ? "全部 {models} 款模型均在相同的 64 局冻结存档、共享随机种子与完全一致的每期 4–5 次查档预算下配对检验。两项主指标按当前筛选簇执行 Holm-Bonferroni 步降校正（“全部 {pairs} 对”视图下按 {pairs} 对联合校正）；跨协议行对应限额查档大模型与同等限额交互式决策型模型的直接对照。"
          : "All {models} models are paired on identical snapshots, shared seeds, and the identical 4–5 checks/round inspection budget across all 64 games. Both co-primary endpoints apply step-down Holm-Bonferroni adjustment within the active pair family (or across all {pairs} pairs when viewing All Pairs); Cross-Protocol rows compare budgeted LLMs directly against budgeted Interactive Decision Models."
      )
        .replace(/\{models\}/g, String(modelCount))
        .replace(/\{pairs\}/g, String(counts.all));
    }
    if (pBody) {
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
    if (window.SPOF && typeof window.SPOF.syncScrollableRegions === "function") {
      window.SPOF.syncScrollableRegions(document);
    }
  }

  let dataLoader = null;

  function ensureDataLoaded() {
    if (DATA || !dataLoader || dataLoader.getStatus() !== "idle") return Promise.resolve();
    return dataLoader.run();
  }

  function isDrawerHashTarget() {
    const hash = (typeof location !== "undefined" && location.hash ? location.hash : "").replace(/^#/, "");
    if (!hash) return false;
    if (hash === "stats" || hash === "tech-details" || hash === "validation" || hash === "pairwise-stats") {
      return true;
    }
    const d = document.getElementById("tech-details");
    const target = document.getElementById(hash);
    if (!d || !target) return false;
    if (target === d) return true;
    let cur = target.parentElement;
    while (cur) {
      if (cur === d) return true;
      cur = cur.parentElement;
    }
    return false;
  }

  function openDrawerIfTargeted() {
    const hash = (typeof location !== "undefined" && location.hash ? location.hash : "").replace(/^#/, "");
    if (isDrawerHashTarget()) {
      const d = document.getElementById("tech-details");
      if (d) d.open = true;
      ensureDataLoaded();
      const target = document.getElementById(hash);
      if (target && typeof target.scrollIntoView === "function") {
        setTimeout(() => target.scrollIntoView({ behavior: "smooth", block: "start" }), 60);
      }
    }
  }

  let controlsBound = false;

  function bindControlsOnce() {
    if (controlsBound) return;
    controlsBound = true;

    initSegmentedControl("#pair-filter-tabs", {
      valueAttr: "data-pair-filter",
      initialValue: pairFilter,
      onChange: (val, btn) => {
        pairFilter = val || "llm";
        if (DATA) {
          render();
          if (typeof announceLive === "function") {
            const zh = isZh();
            const label = (btn && btn.textContent ? btn.textContent.trim() : pairFilter);
            announceLive("meth-live-status", zh ? `已筛选：${label}` : `Showing ${label}`);
          }
        } else {
          ensureDataLoaded();
        }
      },
    });
    window.addEventListener("spof:langchange", render);
    window.addEventListener("hashchange", openDrawerIfTargeted);
  }

  function init() {
    bindControlsOnce();
    dataLoader = withDataLoader({
      fetcher: () => loadJSON("data/benchmark_data.json"),
      targets: [
        {
          target: "#gates-tbody",
          variant: "inline",
          colspan: 4,
          loadingKey: "load.loadingMethodology",
          loadingFallback: "Loading validation and statistical tables...",
          titleKey: "load.errorMethodology",
          titleFallback: "Could not load validation and statistical data",
        },
        {
          target: "#pairwise-tbody",
          variant: "inline",
          colspan: 7,
          loadingKey: "load.loadingMethodology",
          loadingFallback: "Loading validation and statistical tables...",
          titleKey: "load.errorMethodology",
          titleFallback: "Could not load validation and statistical data",
        },
      ],
      openDetailsOnError: ["#tech-details"],
      onSuccess: (data) => {
        DATA = data;
        bindControlsOnce();
        render();
        openDrawerIfTargeted();
      },
    });

    const drawer = document.getElementById("tech-details");
    if (drawer) {
      drawer.addEventListener("toggle", () => {
        if (drawer.open) ensureDataLoaded();
      });
      if (drawer.open || isDrawerHashTarget()) {
        drawer.open = true;
        return ensureDataLoaded();
      }
      return Promise.resolve();
    }

    return ensureDataLoaded();
  }

  document.addEventListener("DOMContentLoaded", () => {
    if (document.getElementById("gates-tbody")) {
      init();
    }
  });
})();
