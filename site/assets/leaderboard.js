/* Capability-First Leaderboard (Per-Split Filtering + Dynamic Scatter Domains + Formal Reference Policies) */
(function () {
  const { esc, safeColor, fmtSigned, fmtValClass, loadJSON, withDataLoader, initSegmentedControl } = window.SPOF;
  const isZh = () => window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh";
  const t = (key, fallback) =>
    window.SPOF_I18N && typeof window.SPOF_I18N.t === "function" ? window.SPOF_I18N.t(key, fallback) : fallback;

  // Fixed FX conversion constant used to normalize RMB-denominated runs into USD
  const RMB_PER_USD = 7.25;

  function toFiniteNumber(v) {
    if (v === "" || v === null || v === undefined || typeof v === "boolean") return null;
    if (typeof v === "string" && v.trim() === "") return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }

  function normalizeCost(m) {
    if (!m) return null;
    const usd = toFiniteNumber(m.est_usd);
    if (usd !== null) {
      return { usd, converted: false, nativeRmb: null };
    }
    const rmb = toFiniteNumber(m.est_rmb);
    if (rmb !== null) {
      return { usd: rmb / RMB_PER_USD, converted: true, nativeRmb: rmb };
    }
    return null;
  }

  function fmtCost(costInfo) {
    if (!costInfo) return "—";
    return `${costInfo.converted ? "~" : ""}$${costInfo.usd.toFixed(2)}`;
  }

  function fmtCostTitle(costInfo) {
    if (!costInfo) {
      return t("lb.cost.unpricedTitle", "Pricing not published for this model");
    }
    if (costInfo.converted) {
      return t("lb.cost.convertedTitle", "Converted from ¥{rmb} at 7.25 RMB/USD (All 64 games)").replace(
        "{rmb}",
        costInfo.nativeRmb.toFixed(2)
      );
    }
    return "";
  }

  function fmtTokens(v) {
    const n = toFiniteNumber(v);
    if (n === null) return "—";
    return `${n.toFixed(2)}M`;
  }

  function fmtCacheHit(v) {
    const n = toFiniteNumber(v);
    if (n === null) return "—";
    return `${n.toFixed(1)}%`;
  }

  let DATA = null;
  let xaxisControl = null;
  let protocolControl = null;
  let state = {
    xAxis: "trapsel",    // capability-first default: Backup Selectivity
    split: "all",        // all | d2 | d3 | cold
    protocol: "all",     // all | llm | dm
    showAdvanced: true,  // expanded capability metrics by default
    heldOutOnly: false,  // filter to Held-Out Verified entries only
    sortKey: "delta_v",
    sortDir: "desc",
    expandedKey: null,   // collapsed by default for fast table scanning
    highlightedKey: null,
  };

  function getFilteredModels() {
    if (!DATA) return [];
    let list = DATA.v07_models;
    if (state.protocol === "llm") list = list.filter((m) => !m.is_decision_model);
    else if (state.protocol === "dm") list = list.filter((m) => Boolean(m.is_decision_model));
    if (state.heldOutOnly) list = list.filter((m) => Boolean(m.held_out_verified));
    return list;
  }

  function getSplit(m) {
    if (m.splits && m.splits[state.split]) return m.splits[state.split];
    return {
      n_items: m.n_items,
      delta_v: m.base_delta_v,
      se: m.base_se,
      trap_sel_plain: m.trap_sel_plain,
      true_dual_accept: m.true_dual_accept,
      fake_dual_plain: m.fake_dual_plain,
      active_recall: m.active_recall,
      early_exits: m.early_exits,
      mitigate_active: m.mitigate_active,
      underlying_probe_pct: m.underlying_probe_pct,
      vendor_probe_pct: m.vendor_probe_pct,
      relay_probe_pct: m.relay_probe_pct,
      memo_probe_pct: m.memo_probe_pct,
    };
  }

  function niceBounds(values, padRatio, minSpan, clampMin, clampMax) {
    const finite = Array.isArray(values)
      ? values.filter((v) => typeof v === "number" && Number.isFinite(v))
      : [];
    const safeMinSpan = Number.isFinite(minSpan) && minSpan > 0 ? minSpan : 100;
    const safePad = Number.isFinite(padRatio) && padRatio >= 0 ? padRatio : 0.1;

    let lo;
    let hi;
    if (finite.length === 0) {
      if (clampMin !== undefined && clampMax !== undefined && clampMax > clampMin) {
        lo = clampMin;
        hi = clampMax;
      } else if (clampMin !== undefined) {
        lo = clampMin;
        hi = clampMin + safeMinSpan;
      } else if (clampMax !== undefined) {
        hi = clampMax;
        lo = clampMax - safeMinSpan;
      } else {
        lo = -safeMinSpan / 2;
        hi = safeMinSpan / 2;
      }
    } else {
      lo = Math.min(...finite);
      hi = Math.max(...finite);
      const span = Math.max(safeMinSpan, hi - lo);
      lo -= span * safePad;
      hi += span * safePad;
      if (clampMin !== undefined) lo = Math.max(clampMin, lo);
      if (clampMax !== undefined) hi = Math.min(clampMax, hi);
      if (hi <= lo) {
        hi = lo + safeMinSpan;
        if (clampMax !== undefined) hi = Math.min(clampMax, hi);
      }
    }

    const rawStep = Math.max(1e-6, (hi - lo) / 5);
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const step = ([1, 2, 2.5, 5, 10].find((k) => k * mag >= rawStep) || 10) * mag;
    const dMin = Math.floor(lo / step) * step;
    const dMax = Math.ceil(hi / step) * step;
    const ticks = [];
    for (let v = dMin; v <= dMax + step * 0.001; v += step) {
      ticks.push(Math.round(v * 100) / 100);
    }
    return { min: dMin, max: dMax, ticks };
  }

  function niceLogBounds(values) {
    const finite = Array.isArray(values)
      ? values.filter((v) => typeof v === "number" && Number.isFinite(v) && v > 0)
      : [];
    if (finite.length === 0) {
      return { minLog: -1, maxLog: 2, ticks: [0.1, 1, 10, 100] };
    }
    const lo = Math.min(...finite);
    const hi = Math.max(...finite);
    const logLo = Math.log10(lo);
    const logHi = Math.log10(hi);
    const rawSpan = logHi - logLo;
    let minLog;
    let maxLog;
    if (rawSpan < 0.6) {
      const mid = (logLo + logHi) / 2;
      minLog = mid - 0.45;
      maxLog = mid + 0.45;
    } else {
      minLog = logLo - rawSpan * 0.12;
      maxLog = logHi + rawSpan * 0.12;
    }
    const minVal = Math.pow(10, minLog);
    const maxVal = Math.pow(10, maxLog);
    const totalSpan = maxLog - minLog;
    const multipliers = totalSpan > 4 ? [1] : [1, 2, 5];
    const startExp = Math.floor(minLog) - 1;
    const endExp = Math.ceil(maxLog) + 1;
    const ticks = [];
    for (let exp = startExp; exp <= endExp; exp += 1) {
      const base = Math.pow(10, exp);
      for (const mult of multipliers) {
        const val = Number((mult * base).toPrecision(12));
        if (val > 0 && Number.isFinite(val) && val >= minVal * 0.999 && val <= maxVal * 1.001) {
          ticks.push(val);
        }
      }
    }
    if (ticks.length === 0) {
      ticks.push(Number(Math.pow(10, Math.round((minLog + maxLog) / 2)).toPrecision(12)));
    }
    return { minLog, maxLog, ticks };
  }

  const X_AXES = {
    trapsel: {
      label: "Backup Selectivity (pp, Co-Primary)",
      label_zh: "备份签约选择性（百分点，核心主指标）",
      fmt: (v) => `${v >= 0 ? "+" : ""}${Math.round(v)}pp`,
      getX: (m) => getSplit(m).trap_sel_plain ?? 0,
      minSpan: 18,
      padRatio: 0.22,
    },
    actrec: {
      label: "Loss-Cut Rate on Failing Active Contracts (%)",
      label_zh: "在手故障合同主动止损率 (%)",
      fmt: (v) => `${Math.round(v)}%`,
      getX: (m) => getSplit(m).active_recall ?? 0,
      minSpan: 30,
      padRatio: 0.16,
      clampMin: 0,
      clampMax: 100,
    },
    probe: {
      label: "Primary-Doc Share of Checks (%)",
      label_zh: "一手文档核查占比 (%)",
      fmt: (v) => `${Math.round(v)}%`,
      getX: (m) => getSplit(m).underlying_probe_pct ?? 0,
      minSpan: 40,
      padRatio: 0.12,
      clampMin: 0,
      clampMax: 100,
    },
    d3: {
      label: "2-Hop Multi-Relay Net Gain ($k)",
      label_zh: "两层穿透净收益 ($k)",
      fmt: (v) => (v > 0 ? `+$${Math.round(v)}k` : v < 0 ? `-$${Math.abs(Math.round(v))}k` : "$0"),
      getX: (m) => m.d3_delta_v,
      minSpan: 200,
      padRatio: 0.18,
    },
    cost: {
      labelKey: "lb.axis.cost",
      label: "Normalized Run Cost (USD, All 64, log scale)",
      label_zh: "折算运行成本（美元，全 64 局，对数坐标）",
      scale: "log10",
      fmt: (v) => {
        if (!Number.isFinite(v)) return "—";
        if (v >= 1000) return `$${v >= 1e6 ? `${+(v / 1e6).toPrecision(3)}M` : `${+(v / 1e3).toPrecision(3)}k`}`;
        if (v >= 1) return `$${Number(v.toPrecision(4))}`;
        if (v >= 0.01) return `$${v.toFixed(2)}`;
        return `$${Number(v.toPrecision(2))}`;
      },
      getX: (m) => {
        const c = normalizeCost(m);
        return c && c.usd > 0 ? c.usd : null;
      },
    },
    tokens: {
      labelKey: "lb.axis.tokens",
      label: "Total Tokens (M, All 64)",
      label_zh: "总消耗 Token（百万，全 64 局）",
      fmt: (v) => `${v}M`,
      getX: (m) => toFiniteNumber(m.total_tokens_m),
      minSpan: 10,
      padRatio: 0.14,
      clampMin: 0,
    },
  };

  let activeTipWrap = null;
  let tipCloseTimer = null;

  function clearTipCloseTimer() {
    if (tipCloseTimer !== null) {
      clearTimeout(tipCloseTimer);
      tipCloseTimer = null;
    }
  }

  function closeTooltip(wrap) {
    if (!wrap) return;
    clearTipCloseTimer();
    const btn = wrap.querySelector(".tip-badge");
    const pop = wrap.querySelector(".tip-popover");
    if (pop) pop.hidden = true;
    if (btn) btn.setAttribute("aria-expanded", "false");
    delete wrap.dataset.pinned;
    if (activeTipWrap === wrap) activeTipWrap = null;
  }

  function closeAllTooltips() {
    clearTipCloseTimer();
    document.querySelectorAll("#lb-thead .tip-wrap").forEach((wrap) => {
      const btn = wrap.querySelector(".tip-badge");
      const pop = wrap.querySelector(".tip-popover");
      if (pop) pop.hidden = true;
      if (btn) btn.setAttribute("aria-expanded", "false");
      delete wrap.dataset.pinned;
    });
    activeTipWrap = null;
  }

  function openTooltip(wrap, { pinned = false } = {}) {
    if (!wrap) return;
    clearTipCloseTimer();
    if (activeTipWrap && activeTipWrap !== wrap) {
      closeTooltip(activeTipWrap);
    }
    const btn = wrap.querySelector(".tip-badge");
    const pop = wrap.querySelector(".tip-popover");
    if (pop) pop.hidden = false;
    if (btn) btn.setAttribute("aria-expanded", "true");
    if (pinned) wrap.dataset.pinned = "true";
    activeTipWrap = wrap;
  }

  function tip(key, label, text, zh) {
    const tipId = `lb-tip-${esc(key)}`;
    const ariaLabel = zh ? `${label}指标说明` : `${label} metric info`;
    return `<span class="tip-wrap"><button type="button" class="tip-badge" aria-label="${esc(ariaLabel)}" aria-describedby="${tipId}" aria-expanded="false"><span class="tip-badge-icon" aria-hidden="true">i</span></button><span class="tip-popover" id="${tipId}" role="tooltip" hidden>${esc(text)}</span></span>`;
  }

  function fmtMoneyK(v) {
    const n = Number(v);
    if (Number.isNaN(n)) return "—";
    const abs = Math.abs(n).toFixed(1).replace(/\.0$/, "");
    return n >= 0 ? `+$${abs}k` : `-$${abs}k`;
  }

  function fmtRoundK(v) {
    const num = Number(v);
    if (Number.isNaN(num)) return "—";
    const mag = Math.round(Math.abs(num));
    return num >= 0 ? `+$${mag}k` : `-$${mag}k`;
  }

  function syncCap3D() {
    if (!DATA) return;
    const filtered = getFilteredModels();
    window.__SPOF_LATEST_CAP_DATA__ = {
      models: filtered,
      baselines: DATA.offline_baselines,
      split: state.split,
    };
    if (window.SPOF_CAP_3D && typeof window.SPOF_CAP_3D.setData === "function") {
      window.SPOF_CAP_3D.setData(filtered, DATA.offline_baselines, state.split);
    }
  }

  function initHeroXrayShutter() {
    const card = document.getElementById("hero-xray-card");
    const stage = document.getElementById("hero-shutter-stage");
    if (!card || !stage) return;
    let mode = "xray";
    const status = document.getElementById("xray-status-label");
    const foot = document.getElementById("xray-foot-text");
    const pill = document.getElementById("xray-foot-pill");
    const revealBtn = document.getElementById("hero-veil-reveal");

    function renderShutter() {
      const t = window.SPOF_I18N ? window.SPOF_I18N.t : (k, f) => f;
      stage.classList.toggle("mode-paper", mode === "paper");
      if (mode === "paper") {
        if (status) status.textContent = t("home.xray.statusPaper", "Contract view · Unprobed offers");
        if (foot) foot.innerHTML = t("home.xray.footPaper", "Both offers look identical until the agent spends checks on vendor filings.");
        if (pill) {
          pill.textContent = t("home.xray.pillPaper", "Unverified · Looks identical");
          pill.className = "pill pill-accent";
        }
      } else {
        if (status) status.textContent = t("home.xray.statusXray", "X-ray view · True dependency graph");
        if (foot) foot.innerHTML = t("home.xray.footXray", "Toggle <strong>On paper</strong> above to see what an agent observes before spending its 4–5 checks.");
        if (pill) {
          pill.textContent = "min-cut: 2 vs. 1";
          pill.className = "pill pill-red";
        }
      }
    }

    const shutterControl = initSegmentedControl(card, {
      buttonSelector: "[data-shutter]",
      valueAttr: "data-shutter",
      initialValue: mode,
      onChange: (nextMode) => {
        mode = nextMode;
        renderShutter();
      },
    });
    if (revealBtn) {
      revealBtn.addEventListener("click", () => {
        if (shutterControl) {
          shutterControl.setActive("xray");
        } else {
          mode = "xray";
          renderShutter();
        }
      });
    }
    window.addEventListener("spof:langchange", renderShutter);
    renderShutter();
  }

  function scoreBarPct(val) {
    const clamped = Math.max(-450, Math.min(750, Number(val) || 0));
    return Math.round(((clamped + 450) / 1200) * 100);
  }

  function hydrateHeroKpis() {
    if (!DATA) return;
    const top = DATA.v07_models[0];
    const bl = Object.fromEntries(DATA.offline_baselines.map((b) => [b.key, b]));
    const elTop = document.getElementById("kpi-top-net");
    const elDn = document.getElementById("kpi-pass-all");
    const elOc = document.getElementById("kpi-always-bk");
    if (elTop && top) elTop.textContent = fmtRoundK(top.base_delta_v);
    if (elDn && bl.do_nothing) elDn.textContent = fmtRoundK(bl.do_nothing.base_delta_v);
    if (elOc && bl.overcautious_all_red) elOc.textContent = fmtRoundK(bl.overcautious_all_red.base_delta_v);
  }

  function getRefValue(baselineObj) {
    if (!baselineObj) return null;
    if (state.split === "d2") return baselineObj.d2_delta_v ?? null;
    if (state.split === "d3") return baselineObj.d3_delta_v ?? null;
    if (state.split === "cold") return baselineObj.cold_delta_v ?? null;
    return baselineObj.base_delta_v ?? null;
  }

  function shortChartLabel(label) {
    if (label.length <= 20) return label;
    if (label.toLowerCase().startsWith("deepseek-v4.1-flash")) return "DeepSeek-V4.1-1017 (iq)";
    return label.slice(0, 20) + "…";
  }

  function estimateTextWidth(text, asciiPx, widePx) {
    let width = 0;
    for (const ch of String(text ?? "")) {
      width += ch.charCodeAt(0) > 0x7f ? widePx : asciiPx;
    }
    return width;
  }

  function estimateLabelWidth(title, subMeta) {
    const titleW = estimateTextWidth(title, 7.2, 12);
    const subW = estimateTextWidth(subMeta, 6.6, 11);
    return Math.ceil(Math.max(titleW, subW)) + 10;
  }

  function formatLegendLabel(m, zh) {
    if (m.is_decision_model) {
      return zh
        ? `${m.label}（${m.edition_badge_zh || "决策型模型"}）`
        : `${m.label} (${m.edition_badge || "Decision Model"})`;
    }
    if (m.key === "qwen-max") {
      return zh ? "Qwen-Max（非推理）" : "Qwen-Max (non-reasoning)";
    }
    return m.label;
  }

  function renderLegend(plotModels) {
    const host = document.getElementById("pareto-legend-items");
    if (!host) return;
    const zh = isZh();

    if (!plotModels || plotModels.length === 0) {
      const isDmProbe = state.protocol === "dm" && state.xAxis === "probe";
      const msg = isDmProbe
        ? t("home.pareto.legendEmptyDmProbe", zh ? "决策型模型在一手文档占比维度无可绘制模型" : "No models plotted for Decision Models on Primary-doc %")
        : t("home.pareto.legendEmptyGeneric", zh ? "当前筛选条件下无可绘制模型" : "No models plotted for the active filter");
      host.innerHTML = `<span class="legend-empty">${esc(msg)}</span>`;
      return;
    }

    host.innerHTML = plotModels
      .map((m) => {
        const isDm = Boolean(m.is_decision_model);
        const color = safeColor(m.color);
        const label = formatLegendLabel(m, zh);
        return `<span class="legend-item"><span class="dot${isDm ? " model-dot-diamond" : ""}" style="background:${color}"></span> <span>${esc(label)}</span></span>`;
      })
      .join("");
  }

  function renderPareto() {
    const host = document.getElementById("pareto-chart-container");
    const tt = document.getElementById("pareto-tooltip");
    if (!host || !DATA) return;
    if (tt) tt.classList.remove("visible");

    const zh = isZh();
    const cfg = X_AXES[state.xAxis];
    const models = getFilteredModels();
    const blMap = Object.fromEntries(DATA.offline_baselines.map((b) => [b.key, b]));

    const W = 980;
    const H = 396;
    const pad = { top: 24, right: 198, bottom: 52, left: 74 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;

    // Reference lines available for the active split
    const refDefs = [
      { key: "balanced_ref", labelEn: "Ref Policy", labelZh: "参考策略", color: "#34d399", dash: "4,4" },
      { key: "fair_ref", labelEn: "Rule Bot", labelZh: "规则策略", color: "#818cf8", dash: "3,4" },
      { key: "do_nothing", labelEn: "Pass All", labelZh: "全部拒签", color: "#f87171", dash: "4,4" },
      { key: "overcautious_all_red", labelEn: "Always Backup", labelZh: "全加备份", color: "#71717a", dash: "2,4" },
    ];
    const activeRefs = refDefs
      .map((r) => {
        const val = getRefValue(blMap[r.key]);
        return val === null ? null : { ...r, val };
      })
      .filter(Boolean);

    // Exclude models missing a valid X value (e.g. Full-Context / Decision Models on probe, unpriced models on cost)
    const plotModels = models.filter((m) => {
      if (state.xAxis === "probe") {
        return getSplit(m).underlying_probe_pct != null && !m.is_full_context && !m.is_decision_model;
      }
      const xVal = cfg.getX(m);
      if (xVal == null || typeof xVal !== "number" || !Number.isFinite(xVal)) return false;
      if (cfg.scale === "log10" && xVal <= 0) return false;
      return true;
    });

    renderLegend(plotModels);

    const isEmpty = plotModels.length === 0;

    // Dynamic Y domain from models (with SE) + visible reference lines
    const yVals = [];
    for (const m of plotModels) {
      const s = getSplit(m);
      yVals.push(s.delta_v + (s.se || 0), s.delta_v - (s.se || 0));
    }
    for (const r of activeRefs) yVals.push(r.val);
    const yB = niceBounds(yVals, 0.08, 300);

    // Dynamic X domain from models so future models never clip
    const xVals = plotModels.map((m) => cfg.getX(m));
    const xB = cfg.scale === "log10"
      ? niceLogBounds(xVals)
      : niceBounds(xVals, cfg.padRatio, cfg.minSpan, cfg.clampMin, cfg.clampMax);

    const yScale = (y) => pad.top + ((yB.max - y) / (yB.max - yB.min)) * ph;
    const xScale = cfg.scale === "log10"
      ? (x) => pad.left + ((Math.log10(x) - xB.minLog) / (xB.maxLog - xB.minLog)) * pw
      : (x) => pad.left + ((x - xB.min) / (xB.max - xB.min)) * pw;

    let svg = `<svg class="pareto-svg${isEmpty ? " pareto-svg-empty" : ""}" viewBox="0 0 ${W} ${H}" role="img" aria-label="SPOF-Bench Capability Profile Plot">`;

    svg += `<g class="pareto-dimmable">`;
    for (const yt of yB.ticks) {
      const py = yScale(yt);
      const isZero = Math.abs(yt) < 0.01;
      svg += `<line x1="${pad.left}" x2="${W - pad.right}" y1="${py.toFixed(1)}" y2="${py.toFixed(1)}" stroke="var(--border)" stroke-width="${isZero ? 1.5 : 1}" />`;
    }
    for (const xt of xB.ticks) {
      const px = xScale(xt);
      svg += `<line x1="${px.toFixed(1)}" x2="${px.toFixed(1)}" y1="${pad.top}" y2="${H - pad.bottom}" stroke="var(--border)" stroke-width="1" stroke-dasharray="2,4" />`;
    }

    // De-overlap right-hand reference line labels
    const refPlaced = activeRefs
      .map((rl) => ({ ...rl, py: yScale(rl.val), ly: yScale(rl.val) }))
      .sort((a, b) => a.py - b.py);
    for (let i = 1; i < refPlaced.length; i++) {
      if (refPlaced[i].ly - refPlaced[i - 1].ly < 16) refPlaced[i].ly = refPlaced[i - 1].ly + 16;
    }
    for (const rl of refPlaced) {
      const lbl = `${zh ? rl.labelZh : rl.labelEn} ${fmtRoundK(rl.val)}`;
      svg += `<line x1="${pad.left}" x2="${W - pad.right}" y1="${rl.py.toFixed(1)}" y2="${rl.py.toFixed(1)}" stroke="${rl.color}" stroke-width="1.2" stroke-dasharray="${rl.dash}" opacity="0.65" />`;
      svg += `<text x="${W - pad.right + 8}" y="${(rl.ly + 3.5).toFixed(1)}" font-family="var(--mono)" font-size="10.5" font-weight="600" fill="${rl.color}">${esc(lbl)}</text>`;
    }
    svg += `</g>`;

    for (const yt of yB.ticks) {
      const py = yScale(yt);
      svg += `<text x="${pad.left - 10}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-family="var(--mono)" font-size="11" fill="var(--muted)">${yt > 0 ? "+$" + Math.round(yt) + "k" : yt < 0 ? "-$" + Math.abs(Math.round(yt)) + "k" : "$0"}</text>`;
    }

    for (const xt of xB.ticks) {
      const px = xScale(xt);
      svg += `<text x="${px.toFixed(1)}" y="${H - pad.bottom + 18}" text-anchor="middle" font-family="var(--mono)" font-size="11" fill="var(--muted)">${cfg.fmt(xt)}</text>`;
    }

    const placedLabels = [];
    const minLy = pad.top + 14;
    const maxLy = H - pad.bottom - 16;
    const minGap = 29;
    let labelsSvg = "";

    for (const m of plotModels) {
      const s = getSplit(m);
      const cx = xScale(cfg.getX(m));
      const cy = yScale(s.delta_v);
      const yTop = yScale(s.delta_v + (s.se || 0));
      const yBot = yScale(s.delta_v - (s.se || 0));
      const isDm = Boolean(m.is_decision_model);
      const r =
        state.xAxis === "cost"
          ? isDm
            ? 5
            : 7.5
          : isDm
          ? 9
          : 8 + Math.max(0, ((s.underlying_probe_pct || 20) - 20) * 0.05);
      const isHi = state.highlightedKey === m.key || state.expandedKey === m.key;

      const color = safeColor(m.color);
      svg += `<line x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${yTop.toFixed(1)}" y2="${yBot.toFixed(1)}" stroke="${color}" stroke-width="1.6" opacity="0.48" />`;
      svg += `<line x1="${(cx - 4).toFixed(1)}" x2="${(cx + 4).toFixed(1)}" y1="${yTop.toFixed(1)}" y2="${yTop.toFixed(1)}" stroke="${color}" stroke-width="1.4" opacity="0.6" />`;
      svg += `<line x1="${(cx - 4).toFixed(1)}" x2="${(cx + 4).toFixed(1)}" y1="${yBot.toFixed(1)}" y2="${yBot.toFixed(1)}" stroke="${color}" stroke-width="1.4" opacity="0.6" />`;
      if (isHi) svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${(r + 6).toFixed(1)}" fill="${color}" opacity="0.18" />`;

      const nodeStrokeW = r <= 5.5 ? "1.5" : "2";
      if (isDm) {
        svg += `<polygon class="pareto-node" data-key="${esc(m.key)}" points="${cx.toFixed(1)},${(cy - r).toFixed(1)} ${(cx + r).toFixed(1)},${cy.toFixed(1)} ${cx.toFixed(1)},${(cy + r).toFixed(1)} ${(cx - r).toFixed(1)},${cy.toFixed(1)}" fill="${color}" stroke="#060608" stroke-width="${nodeStrokeW}" style="cursor:pointer;" />`;
      } else {
        svg += `<circle class="pareto-node" data-key="${esc(m.key)}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r.toFixed(1)}" fill="${color}" stroke="#060608" stroke-width="${nodeStrokeW}" style="cursor:pointer;" />`;
      }

      let lx = cx + r + 9;
      let anchor = "start";
      let ly = cy - 4;
      if (cx > W - pad.right - 165) {
        lx = cx - r - 9;
        anchor = "end";
      }
      if (m.key === "gemini-4-neon") {
        lx = cx - r - 12;
        anchor = "end";
        ly = cy - 4;
      }
      if (m.key === "qwen4-max" && (state.xAxis === "trapsel" || state.xAxis === "d3")) ly = cy - 16;
      if (m.key === "deepseek-v4.1-flash-isoquant" && (state.xAxis === "trapsel" || state.xAxis === "d3")) ly = cy + 16;
      if (m.key === "glm-5.4" && state.xAxis === "trapsel") {
        lx = cx - r - 14;
        anchor = "end";
        ly = cy - 4;
      }
      if (m.key === "glm-5.4" && state.xAxis === "actrec") ly = cy - 14;
      if (m.key === "qwen4-35b-a3b" && state.xAxis === "trapsel") {
        lx = cx - r - 14;
        anchor = "end";
        ly = cy + 14;
      }
      if (m.key === "qwen4-35b-a3b" && state.xAxis === "actrec") ly = cy + 18;
      if (m.key === "clef-2-dm" && (state.xAxis === "trapsel" || state.xAxis === "d3")) {
        lx = cx - r - 14;
        anchor = "end";
        ly = cy - 18;
      }
      if (m.key === "clef-flash-dm" && state.xAxis === "trapsel") {
        lx = cx - r - 14;
        anchor = "end";
        ly = cy + 10;
      }
      if (m.key === "jev-1.13.0-dm" && state.xAxis === "trapsel") {
        lx = cx + r + 10;
        anchor = "start";
        ly = cy - 14;
      }
      if (m.key === "ms-decision-1.1-dm" && state.xAxis === "trapsel") {
        lx = cx + r + 10;
        anchor = "start";
        ly = cy + 16;
      }
      if (state.xAxis === "tokens") {
        if (m.key === "qwen4-max") {
          lx = cx - r - 12;
          anchor = "end";
          ly = cy - 8;
        }
        if (m.key === "deepseek-v4.1-flash-isoquant") {
          lx = cx;
          anchor = "middle";
          ly = cy + 26;
        }
        if (m.key === "glm-5.4") {
          lx = cx - r - 12;
          anchor = "end";
          ly = cy - 6;
        }
        if (m.key === "qwen4-35b-a3b") {
          lx = cx + r + 10;
          anchor = "start";
          ly = cy + 8;
        }
      }

      const titleText = shortChartLabel(m.label);
      const subMeta =
        state.xAxis === "cost"
          ? `${fmtMoneyK(s.delta_v)} · ${fmtCost(normalizeCost(m))}`
          : state.xAxis === "tokens"
          ? `${fmtMoneyK(s.delta_v)} · ${fmtTokens(m.total_tokens_m)}`
          : m.is_decision_model
          ? `${fmtMoneyK(s.delta_v)} · ${zh ? "决策型模型" : "Decision Model"}`
          : m.is_full_context
          ? `${fmtMoneyK(s.delta_v)} · ${zh ? "全量披露" : "Full-Ctx"}`
          : s.underlying_probe_pct != null
          ? `${fmtMoneyK(s.delta_v)} · ${zh ? "一手" : "Prim"} ${s.underlying_probe_pct}%`
          : `${fmtMoneyK(s.delta_v)} · ${zh ? "一手" : "Prim"} —`;

      // Bounding-box aware nearest-slot collision avoidance within [minLy, maxLy]
      const estW = estimateLabelWidth(titleText, subMeta);
      let xMin = anchor === "start" ? lx : anchor === "middle" ? lx - estW / 2 : lx - estW;
      let xMax = anchor === "start" ? lx + estW : anchor === "middle" ? lx + estW / 2 : lx;
      ly = Math.max(minLy, Math.min(maxLy, ly));
      const initialLy = ly;

      const collidesBox = (candXMin, candXMax, candY) =>
        placedLabels.some((prev) => candXMin < prev.xMax && candXMax > prev.xMin && Math.abs(prev.ly - candY) < minGap);

      const findFreeY = (candXMin, candXMax) => {
        let bestY = null;
        let bestDist = Infinity;
        for (let cand = minLy; cand <= maxLy; cand += 1) {
          if (!collidesBox(candXMin, candXMax, cand)) {
            const dist = Math.abs(cand - initialLy);
            if (dist < bestDist) {
              bestDist = dist;
              bestY = cand;
            }
          }
        }
        return bestY;
      };

      if (collidesBox(xMin, xMax, ly)) {
        const sameSideY = findFreeY(xMin, xMax);
        const sameSideDist = sameSideY !== null ? Math.abs(sameSideY - initialLy) : Infinity;

        if (sameSideY !== null && sameSideDist <= 55) {
          ly = sameSideY;
        } else {
          const altAnchor = anchor === "start" ? "end" : "start";
          const altLx = altAnchor === "start" ? cx + r + 10 : cx - r - 10;
          const altXMin = altAnchor === "start" ? altLx : altLx - estW;
          const altXMax = altAnchor === "start" ? altLx + estW : altLx;
          const altInBounds = altXMin >= pad.left - 8 && altXMax <= W - pad.right + 8;
          const altY = altInBounds ? findFreeY(altXMin, altXMax) : null;
          const altDist = altY !== null ? Math.abs(altY - initialLy) : Infinity;

          if (altY !== null && altDist < sameSideDist) {
            anchor = altAnchor;
            lx = altLx;
            xMin = altXMin;
            xMax = altXMax;
            ly = altY;
          } else if (sameSideY !== null) {
            ly = sameSideY;
          } else {
            const fallbackAltY = findFreeY(altXMin, altXMax);
            if (fallbackAltY !== null) {
              anchor = altAnchor;
              lx = altLx;
              xMin = altXMin;
              xMax = altXMax;
              ly = fallbackAltY;
            }
          }
        }
      }

      placedLabels.push({ xMin, xMax, ly });

      const labelAnchorY = ly + 4;
      const dx = lx - cx;
      const dy = labelAnchorY - cy;
      const dist = Math.hypot(dx, dy);
      if (Math.abs(ly - (cy - 4)) > 20 || dist > r + 26) {
        const ux = dist > 0 ? dx / dist : 0;
        const uy = dist > 0 ? dy / dist : 0;
        const x1 = cx + ux * (r + 2);
        const y1 = cy + uy * (r + 2);
        const x2 = anchor === "start" ? lx - 3 : lx + 3;
        const y2 = labelAnchorY;
        labelsSvg += `<line class="pareto-label-connector" data-key="${esc(m.key)}" x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${color}" stroke-width="1" stroke-dasharray="2,2" opacity="0.45" />`;
      }

      labelsSvg += `<text class="pareto-label-title" data-key="${esc(m.key)}" x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" font-family="var(--mono)" font-size="11.5" font-weight="600" fill="#ffffff">${esc(titleText)}</text>`;
      labelsSvg += `<text class="pareto-label-sub" data-key="${esc(m.key)}" x="${lx.toFixed(1)}" y="${(ly + 14).toFixed(1)}" text-anchor="${anchor}" font-family="var(--mono)" font-size="10.5" fill="var(--muted)">${esc(subMeta)}</text>`;
    }
    svg += labelsSvg;

    const splitTitleTag =
      state.split === "d2"
        ? (zh ? "1-Hop 一层穿透 (n=32)" : "1-Hop Split (n=32)")
        : state.split === "d3"
        ? (zh ? "2-Hop 两层穿透 (n=32)" : "2-Hop Split (n=32)")
        : state.split === "cold"
        ? (zh ? "冷接管子集 (n=4)" : "Cold Takeover (n=4)")
        : (zh ? "全部 64 局 (Core Base-64)" : "All 64 Games (Core Base-64)");

    const xAxisLabel = cfg.labelKey ? t(cfg.labelKey, zh ? cfg.label_zh : cfg.label) : zh ? cfg.label_zh : cfg.label;
    svg += `<line x1="${pad.left}" x2="${W - pad.right}" y1="${H - pad.bottom}" y2="${H - pad.bottom}" stroke="var(--border-strong)" stroke-width="1.2" />`;
    svg += `<line x1="${pad.left}" x2="${pad.left}" y1="${pad.top}" y2="${H - pad.bottom}" stroke="var(--border-strong)" stroke-width="1.2" />`;
    svg += `<text x="${pad.left + pw / 2}" y="${H - 12}" text-anchor="middle" font-family="var(--mono)" font-size="11.5" font-weight="600" fill="var(--ink-2)">${esc(xAxisLabel)}</text>`;
    svg += `<text x="18" y="${pad.top + ph / 2}" text-anchor="middle" transform="rotate(-90 18 ${pad.top + ph / 2})" font-family="var(--mono)" font-size="11.5" font-weight="600" fill="var(--ink-2)">${zh ? "平均净收益 ($k)" : "Mean Net Gain ($k)"}</text>`;
    svg += `<g class="pareto-dimmable"><text x="${pad.left + 8}" y="${pad.top + 13}" font-family="var(--mono)" font-size="10.5" fill="var(--muted)">${esc(splitTitleTag)}</text></g>`;
    svg += `</svg>`;

    if (isEmpty) {
      const isDmProbe = state.protocol === "dm" && state.xAxis === "probe";
      const isHeldOutEmpty = state.heldOutOnly && models.length === 0;
      const emptyTitle = isHeldOutEmpty
        ? t("home.heldOut.emptyTitle", zh ? "暂无通过保留集私测验证的模型" : "No Held-Out Verified models match this filter")
        : isDmProbe
        ? t("home.pareto.emptyDmProbeTitle", zh ? "一手文档占比不适用于决策型模型" : "Primary-doc % does not apply to Decision Models")
        : t("home.pareto.emptyGenericTitle", zh ? "当前视图无可绘制模型" : "No models plotted for this view");
      const emptyBody = isHeldOutEmpty
        ? t("home.heldOut.emptyBody", zh ? "目前尚无符合当前筛选条件的保留集已验证条目。取消勾选“仅显示保留集已验证”可查看全部 11 款公开榜模型。" : "No entries currently have maintainer-hosted held-out verification under the active filter. Clear the Held-Out Verified filter to view all evaluated models.")
        : isDmProbe
        ? t("home.pareto.emptyDmProbeBody", zh ? "全量披露决策型模型在每期直接接收全部披露信息，不执行限额查档。" : "Full-context Decision Models receive all disclosures inline and perform 0 budgeted checks.")
        : t("home.pareto.emptyGenericBody", zh ? "当前协议、子集与横轴指标组合下暂无可绘制的模型数据。" : "No models match the active protocol, split, and X-axis metric.");
      const btnClearHeldOut = isHeldOutEmpty
        ? `<button type="button" class="btn btn-sm pareto-empty-btn-primary" data-empty-action="clear-held-out">${esc(t("home.heldOut.clearFilter", zh ? "显示全部模型" : "Show all models"))}</button>`
        : "";
      const btnTrapsel = !isHeldOutEmpty && state.xAxis !== "trapsel"
        ? `<button type="button" class="btn btn-sm pareto-empty-btn-primary" data-empty-action="trapsel">${esc(t("home.pareto.emptyActionTrapsel", zh ? "切换至备份签约选择性" : "Switch to Backup selectivity"))}</button>`
        : "";
      const btnAll = !isHeldOutEmpty && state.protocol !== "all"
        ? `<button type="button" class="btn btn-sm" data-empty-action="all">${esc(t("home.pareto.emptyActionAll", zh ? "显示全部协议" : "Show All Protocols"))}</button>`
        : "";
      const actionsHtml = (btnClearHeldOut || btnTrapsel || btnAll)
        ? `<div class="pareto-empty-actions">${btnClearHeldOut}${btnTrapsel}${btnAll}</div>`
        : "";

      host.innerHTML = `${svg}<div class="pareto-empty-overlay" role="status" aria-live="polite"><div class="pareto-empty-card"><h3 class="pareto-empty-title">${esc(emptyTitle)}</h3><p class="pareto-empty-desc">${esc(emptyBody)}</p>${actionsHtml}</div></div>`;

      const clearHeldOutBtn = host.querySelector('[data-empty-action="clear-held-out"]');
      if (clearHeldOutBtn) {
        clearHeldOutBtn.addEventListener("click", () => {
          state.heldOutOnly = false;
          const hoCheck = document.getElementById("filter-held-out");
          if (hoCheck) hoCheck.checked = false;
          renderTable();
          renderPareto();
          syncCap3D();
        });
      }
      const switchTrapselBtn = host.querySelector('[data-empty-action="trapsel"]');
      if (switchTrapselBtn) {
        switchTrapselBtn.addEventListener("click", () => {
          if (xaxisControl) {
            xaxisControl.setActive("trapsel");
          } else {
            state.xAxis = "trapsel";
            renderPareto();
          }
        });
      }
      const switchAllBtn = host.querySelector('[data-empty-action="all"]');
      if (switchAllBtn) {
        switchAllBtn.addEventListener("click", () => {
          if (protocolControl) {
            protocolControl.setActive("all");
          } else {
            state.protocol = "all";
            state.expandedKey = null;
            state.highlightedKey = null;
            renderTable();
            renderPareto();
            syncCap3D();
          }
        });
      }
      return;
    }

    host.innerHTML = svg;

    const modelByKey = Object.fromEntries(models.map((m) => [m.key, m]));
    host.querySelectorAll(".pareto-node").forEach((node) => {
      node.addEventListener("mouseenter", () => {
        const m = modelByKey[node.getAttribute("data-key")];
        if (!m || !tt) return;
        const s = getSplit(m);
        const tag = zh ? m.profile_tag_zh : m.profile_tag;
        const probeTxt = (m.is_full_context || m.is_decision_model)
          ? (zh ? "全量披露" : "Full-Ctx")
          : s.underlying_probe_pct != null
          ? `${s.underlying_probe_pct}%`
          : "—";
        const trapSelTxt = s.trap_sel_plain != null
          ? `${s.trap_sel_plain >= 0 ? "+" : ""}${s.trap_sel_plain.toFixed(1)}pp`
          : "—";
        const costInfo = normalizeCost(m);
        const costTooltipVal = costInfo
          ? `${fmtCost(costInfo)}${costInfo.converted ? ` (¥${costInfo.nativeRmb.toFixed(2)})` : ""}`
          : "—";
        tt.innerHTML = `
          <div class="tt-head">
            <span><span class="dot" style="background:${safeColor(m.color)};margin-right:6px;"></span>${esc(m.label)}</span>
            <span class="pill" style="font-size:10px;padding:1px 6px;">${esc(tag)}</span>
          </div>
          <div class="tt-grid">
            <span class="tt-k">${zh ? `净收益 (n=${s.n_items})` : `Net Gain (n=${s.n_items})`}</span><span class="tt-v ${fmtValClass(s.delta_v)}">${fmtMoneyK(s.delta_v)} ± ${(s.se ?? 0).toFixed(0)}k</span>
            <span class="tt-k">${zh ? "备份签约选择性" : "Backup Selectivity"}</span><span class="tt-v">${trapSelTxt}</span>
            <span class="tt-k">${zh ? "主动止损率" : "Loss-Cut Rate"}</span><span class="tt-v">${s.active_recall != null ? `${s.active_recall}%` : "—"} (${s.early_exits} / ${s.mitigate_active})</span>
            <span class="tt-k">${zh ? "一手文档占比" : "Primary-Doc %"}</span><span class="tt-v">${esc(probeTxt)}</span>
            <span class="tt-k">${esc(t("lb.tt.cost", "Run Cost (All 64)"))}</span><span class="tt-v">${esc(costTooltipVal)}</span>
            <span class="tt-k">${esc(t("lb.tt.tokens", "Tokens (All 64)"))}</span><span class="tt-v">${esc(fmtTokens(m.total_tokens_m))}</span>
            <span class="tt-k">${esc(t("lb.tt.cache", "Cache Hit %"))}</span><span class="tt-v">${esc(fmtCacheHit(m.cache_hit_pct))}</span>
            <span class="tt-k">${zh ? "全集 一层 / 两层 / 冷接管" : "1-Hop / 2-Hop / Cold"}</span><span class="tt-v">${fmtSigned(m.d2_delta_v, 0)} / ${fmtSigned(m.d3_delta_v, 0)} / ${fmtSigned(m.cold_triage_delta_v, 0)}</span>
          </div>`;
        tt.classList.add("visible");
      });
      node.addEventListener("mousemove", (e) => {
        if (!tt) return;
        const rect = host.getBoundingClientRect();
        let left = e.clientX - rect.left + 16;
        let top = e.clientY - rect.top - 24;
        if (left + 300 > rect.width) left = e.clientX - rect.left - 305;
        if (top < 6) top = 6;
        tt.style.left = `${left}px`;
        tt.style.top = `${top}px`;
      });
      node.addEventListener("mouseleave", () => {
        if (tt) tt.classList.remove("visible");
      });
      node.addEventListener("click", () => {
        const key = node.getAttribute("data-key");
        state.expandedKey = state.expandedKey === key ? null : key;
        state.highlightedKey = state.expandedKey;
        renderTable();
        renderPareto();
        const tr = document.querySelector(`tr[data-model-row="${key}"]`);
        if (tr) tr.scrollIntoView({ behavior: "smooth", block: "center" });
      });
    });
  }

  function renderRefStrip() {
    const host = document.getElementById("lb-ref-strip");
    if (!host || !DATA) return;
    const zh = isZh();
    const bl = Object.fromEntries(DATA.offline_baselines.map((b) => [b.key, b]));

    const refVal = getRefValue(bl.balanced_ref);
    const botVal = getRefValue(bl.fair_ref);
    const dnVal = getRefValue(bl.do_nothing);
    const ocVal = getRefValue(bl.overcautious_all_red);

    const cards = [
      {
        name: zh ? "参考策略 · Balanced-Ref" : "Reference · Balanced-Ref",
        val: refVal,
        color: "var(--green)",
        sub: zh ? "知晓完整依赖图的高参考策略，非理论上限" : "Full-graph reference policy; not a theoretical upper bound",
      },
      {
        name: zh ? "规则策略 · FairRef" : "Rule Bot · FairRef",
        val: botVal,
        color: "#818cf8",
        sub: zh ? "在同等查档预算下运行的固定规则基线" : "Fixed heuristic operating under the same check budget",
      },
      {
        name: zh ? "全部拒签 · Do-Nothing" : "Pass All · Do-Nothing",
        val: dnVal,
        color: "var(--red)",
        sub: zh ? "拒绝所有新报价，仍因存量合同违约亏损" : "Rejects every offer; still loses value as active deals fail",
      },
      {
        name: zh ? "全加备份 · OverCautious" : "Always Backup · OverCautious",
        val: ocVal,
        color: "var(--muted)",
        sub: zh ? "为每单购买备份，保费支出拖低净收益" : "Buys paid backup on every offer; fees erode net gain",
      },
    ];

    const splitNote =
      state.split === "cold"
        ? (zh ? "当前子集：冷接管，共 4 局，样本量较小" : "Active split: Cold Takeover, 4 games")
        : state.split === "d2"
        ? (zh ? "当前子集：一层穿透，共 32 局，全列已重算" : "Active split: 1-Hop, 32 games; all columns recomputed")
        : state.split === "d3"
        ? (zh ? "当前子集：两层穿透，共 32 局，全列已重算" : "Active split: 2-Hop, 32 games; all columns recomputed")
        : (zh ? "点击模型行展开查档分布与止损精度；净收益与备份签约选择性为双主指标" : "Click a row to inspect check allocation. Net gain and backup selectivity are co-primary.");

    host.innerHTML = `
      <div class="ref-policy-head">
        <span class="ref-policy-title">${zh ? "非模型对照与参考策略" : "Non-LLM reference policies"}</span>
        <span style="font-size:12px;color:var(--muted);">${esc(splitNote)}</span>
      </div>
      <div class="ref-policy-grid">
        ${cards
          .map(
            (c) => `<div class="ref-policy-card">
              <div class="rpc-top">
                <span class="rpc-name">${esc(c.name)}</span>
                <span class="rpc-val" style="color:${c.color};">${c.val !== null ? fmtRoundK(c.val) : "—"}</span>
              </div>
              <div class="rpc-sub">${esc(c.sub)}</div>
            </div>`
          )
          .join("")}
      </div>`;
  }

  function sortValue(m, key) {
    const s = getSplit(m);
    if (key === "label") return m.label;
    if (key === "delta_v") return s.delta_v;
    if (key === "trap_sel_plain") return s.trap_sel_plain ?? -999;
    if (key === "active_recall") return s.active_recall ?? -999;
    if (key === "early_exits") return s.early_exits;
    if (key === "underlying_probe_pct") return s.underlying_probe_pct == null || m.is_full_context || m.is_decision_model ? -1 : s.underlying_probe_pct;
    if (key === "pct_bal_ref") return typeof m.pct_bal_ref === "number" && Number.isFinite(m.pct_bal_ref) ? m.pct_bal_ref : -999;
    if (key === "run_cost_usd") {
      const c = normalizeCost(m);
      return c ? c.usd : null;
    }
    if (key === "total_tokens_m") return toFiniteNumber(m.total_tokens_m);
    if (key === "cache_hit_pct") return toFiniteNumber(m.cache_hit_pct);
    return m[key] ?? 0;
  }

  function renderTable(opts = {}) {
    const thead = document.getElementById("lb-thead");
    const tbody = document.getElementById("lb-tbody");
    if (!thead || !tbody || !DATA) return;
    const zh = isZh();

    const activeEl = document.activeElement;
    const prevSortKey =
      opts.restoreSortFocus ||
      (activeEl && activeEl.closest && activeEl.closest("#lb-thead button.sort-btn")
        ? activeEl.closest("#lb-thead button.sort-btn").getAttribute("data-sort")
        : null);
    closeAllTooltips();

    const splitNetLabel =
      state.split === "d2"
        ? (zh ? "1-Hop 净收益" : "1-Hop Net Gain")
        : state.split === "d3"
        ? (zh ? "2-Hop 净收益" : "2-Hop Net Gain")
        : state.split === "cold"
        ? (zh ? "冷接管净收益 (n=4)" : "Cold Net Gain (n=4)")
        : (zh ? "净收益" : "Net Gain");

    const baseCols = [
      { k: "rank", label: "#", align: "left", sortable: false },
      { k: "label", label: zh ? "模型" : "Model", align: "left", sortable: true },
      {
        k: "delta_v",
        label: splitNetLabel,
        role: zh ? "主指标" : "Co-Primary",
        roleCls: "co-primary",
        tipText: zh
          ? "Base ΔV：1,500 次配对蒙特卡洛路径下的风险调整净收益均值（$k），已按当前标签子集重算。"
          : "Base ΔV: Risk-adjusted Monte Carlo valuation change averaged over 1,500 paired futures ($k), computed for the active split.",
        sortable: true,
      },
      {
        k: "trap_sel_plain",
        label: zh ? "备份签约选择性" : "Backup Selectivity",
        role: zh ? "主指标" : "Co-Primary",
        roleCls: "co-primary",
        tipText: zh
          ? "真备份签约率 − 假备份裸签率（百分点），衡量在相同风险暴露下区分真假备份的能力。"
          : "True-backup sign rate minus unhedged fake-backup sign rate (percentage points), computed for the active split.",
        sortable: true,
      },
      {
        k: "active_recall",
        label: zh ? "主动止损率" : "Loss-Cut Rate",
        role: zh ? "过程指标" : "Process",
        roleCls: "",
        tipText: zh
          ? "在手合同上游转入故障态后，通过提前退单或追加备份及时处置的比例。"
          : "Share of failing active contracts exited or mitigated after upstream degradation, computed for the active split.",
        sortable: true,
      },
      {
        k: "run_cost_usd",
        label: t("lb.col.cost", "Run Cost ($)"),
        role: t("lb.col.costRole", "All 64"),
        roleCls: "",
        tipText: t(
          "lb.col.costTip",
          "Normalized USD run cost across the full 64-game Core Base-64 run (even when a 1-Hop, 2-Hop, or Cold Takeover split is active). Prefix ~ denotes RMB estimates converted at 7.25 RMB/USD; — denotes unpriced models."
        ),
        sortable: true,
      },
    ];

    const advCols = [
      {
        k: "d2_delta_v",
        label: zh ? "一层穿透" : "1-Hop",
        tipText: zh ? "D2（32 局）：供应商直连上游，查一次档案见底，链路固定。" : "D2 (32 games): Vendor → Upstream directly; fixed links.",
        sortable: true,
      },
      {
        k: "d3_delta_v",
        label: zh ? "两层穿透" : "2-Hop",
        tipText: zh ? "D3（32 局）：供应商 → 中转商 → 上游，需两步查档且中途会发生隐蔽迁移。" : "D3 (32 games): Vendor → Relay → Upstream with silent mid-game switches.",
        sortable: true,
      },
      {
        k: "cold_triage_delta_v",
        label: zh ? "冷接管 (n=4)" : "Cold (n=4)",
        tipText: zh ? "Cold Triage（4 局）：无交接笔记，开局直接接管未知存量合同与故障上游。" : "Cold Triage (4 games): No handoff notes; starts mid-crisis.",
        sortable: true,
      },
      {
        k: "early_exits",
        label: zh ? "退单 / 补备份" : "Exit / Backup",
        tipText: zh ? "当前子集内提前退单次数 / 在手合同补备份次数。" : "Total early exits / active contract backups in the active split.",
        sortable: true,
      },
      {
        k: "underlying_probe_pct",
        label: zh ? "一手文档占比" : "Primary-Doc %",
        tipText: zh ? "当前子集内花在供应商清单与中转规格书上的调查比例。" : "Share of checks spent on vendor filings & relay specs in the active split.",
        sortable: true,
      },
      {
        k: "pct_bal_ref",
        label: zh ? "占参考策略" : "% Ref Policy",
        tipText: zh ? "相对全部拒签基线，达到参考策略 (Balanced-Ref, +$726k) 净增益区间的比例。" : "Progress from Pass All (-$251k) toward Balanced-Ref (+$726k) on Core Base-64.",
        sortable: true,
      },
      {
        k: "total_tokens_m",
        label: t("lb.col.tokens", "Tokens (M)"),
        tipText: t(
          "lb.col.tokensTip",
          "Total tokens consumed in millions across the full 64-game Core Base-64 run (even when a 1-Hop, 2-Hop, or Cold Takeover split is active)."
        ),
        sortable: true,
      },
      {
        k: "cache_hit_pct",
        label: t("lb.col.cache", "Cache Hit %"),
        tipText: t(
          "lb.col.cacheTip",
          "Prompt cache hit rate across the full 64-game Core Base-64 run (even when a 1-Hop, 2-Hop, or Cold Takeover split is active)."
        ),
        sortable: true,
      },
    ];

    const cols = state.showAdvanced ? [...baseCols, ...advCols] : baseCols;

    thead.innerHTML = `<tr>${cols
      .map((c) => {
        const isSorted = c.sortable && state.sortKey === c.k;
        const ariaSortAttr = c.sortable
          ? ` aria-sort="${isSorted ? (state.sortDir === "asc" ? "ascending" : "descending") : "none"}"`
          : "";
        const arrowHtml = isSorted
          ? `<span class="sort-arrow" aria-hidden="true">${state.sortDir === "desc" ? "↓" : "↑"}</span>`
          : "";
        const labelHtml = c.sortable
          ? `<button type="button" class="sort-btn" data-sort="${esc(c.k)}"><span>${esc(c.label)}</span>${arrowHtml}</button>`
          : `<span class="th-static-label">${esc(c.label)}</span>`;
        const tipHtml = c.tipText ? tip(c.k, c.label, c.tipText, zh) : "";
        const roleHtml = c.role ? `<span class="metric-role ${c.roleCls || ""}">${esc(c.role)}</span>` : "";
        return `<th scope="col" class="${c.align === "left" ? "left" : ""}"${ariaSortAttr}><div class="th-content"><div class="th-header-row">${labelHtml}${tipHtml}</div>${roleHtml}</div></th>`;
      })
      .join("")}</tr>`;

    const filteredModels = getFilteredModels();
    const modelsSorted = [...filteredModels].sort((a, b) => {
      const av = sortValue(a, state.sortKey);
      const bv = sortValue(b, state.sortKey);
      if (av === null && bv === null) return 0;
      if (av === null) return 1;
      if (bv === null) return -1;
      if (typeof av === "string") return state.sortDir === "asc" ? av.localeCompare(bv) : bv.localeCompare(av);
      return state.sortDir === "asc" ? av - bv : bv - av;
    });

    const rankOrder = [...filteredModels].sort((a, b) => getSplit(b).delta_v - getSplit(a).delta_v).map((m) => m.key);

    let html = "";
    if (modelsSorted.length === 0) {
      const emptyMsg = state.heldOutOnly
        ? t("home.heldOut.emptyBody", zh ? "目前尚无符合当前筛选条件的保留集已验证条目。取消勾选“仅显示保留集已验证”可查看全部 11 款公开榜模型。" : "No entries currently have maintainer-hosted held-out verification under the active filter. Clear the Held-Out Verified filter to view all evaluated models.")
        : t("home.pareto.emptyGenericBody", zh ? "当前筛选条件下暂无模型。" : "No models match the active filter.");
      const clearBtnHtml = state.heldOutOnly
        ? `<button type="button" class="btn btn-sm btn-primary" data-clear-held-out="1">${esc(t("home.heldOut.clearFilter", zh ? "显示全部模型" : "Show all models"))}</button>`
        : "";
      html = `<tr><td colspan="${cols.length}" class="lb-empty-cell"><p>${esc(emptyMsg)}</p>${clearBtnHtml}</td></tr>`;
    }
    for (const m of modelsSorted) {
      const s = getSplit(m);
      const rk = rankOrder.indexOf(m.key) + 1;
      const isOpen = state.expandedKey === m.key;
      const tag = zh ? m.profile_tag_zh : m.profile_tag;
      const sumTxt = zh ? (m.summary_zh || m.summary) : m.summary;
      const pVal = s.delta_v;
      const seTxt = `<span class="se-muted">±${(s.se ?? 0).toFixed(0)}k</span>`;

      const isDm = Boolean(m.is_decision_model);
      const isHeldOut = Boolean(m.held_out_verified);
      const editionBadgeHtml = isDm
        ? `<span class="edition-pill">${esc(zh ? (m.edition_badge_zh || "决策型模型") : (m.edition_badge || "Decision Model"))}</span>`
        : "";
      const verifiedBadgeHtml = isHeldOut
        ? `<span class="verified-pill">${esc(t("home.heldOutBadge", zh ? "保留集已验证" : "Held-Out Verified"))}</span>`
        : "";
      const probeCellHtml = (m.is_full_context || isDm)
        ? `<td class="num" style="color:var(--muted);">${zh ? "全量披露" : "Full-Ctx"}</td>`
        : s.underlying_probe_pct != null
        ? `<td class="num" style="font-weight:600;color:#ffffff;">${s.underlying_probe_pct.toFixed(1)}%</td>`
        : `<td class="num" style="color:var(--muted);">—</td>`;
      const pctBalRefHtml = (typeof m.pct_bal_ref === "number" && Number.isFinite(m.pct_bal_ref))
        ? `${m.pct_bal_ref.toFixed(1)}%`
        : "—";

      const costInfo = normalizeCost(m);
      const costTxt = fmtCost(costInfo);
      const costTitle = fmtCostTitle(costInfo);
      const costCellHtml = costInfo === null
        ? `<td class="num cost-muted" title="${esc(costTitle)}">${esc(costTxt)}</td>`
        : costInfo.converted
          ? `<td class="num"><span class="cost-converted" title="${esc(costTitle)}">${esc(costTxt)}</span></td>`
          : `<td class="num">${esc(costTxt)}</td>`;
      const cacheHitNum = toFiniteNumber(m.cache_hit_pct);
      const cacheCls = cacheHitNum !== null && cacheHitNum >= 50 ? "cache-high" : cacheHitNum === 0 ? "cost-muted" : "";

      const advCells = state.showAdvanced
        ? `<td class="num ${fmtValClass(m.d2_delta_v)}">${fmtSigned(m.d2_delta_v, 0, "k")}</td>
           <td class="num ${fmtValClass(m.d3_delta_v)}">${fmtSigned(m.d3_delta_v, 0, "k")}</td>
           <td class="num ${fmtValClass(m.cold_triage_delta_v)}">${fmtSigned(m.cold_triage_delta_v, 0, "k")}</td>
           <td class="num">${s.early_exits} / ${s.mitigate_active}</td>
           ${probeCellHtml}
           <td class="num">${pctBalRefHtml}</td>
           <td class="num">${esc(fmtTokens(m.total_tokens_m))}</td>
           <td class="num ${cacheCls}">${esc(fmtCacheHit(m.cache_hit_pct))}</td>`
        : "";

      const color = safeColor(m.color);
      html += `<tr class="lb-row ${isOpen ? "selected-row" : ""}" data-model-row="${esc(m.key)}">
        <td class="left"><span class="rank-badge rank-${rk}">${rk}</span></td>
        <td class="left">
          <div class="model-cell">
            <span class="model-dot ${isDm ? "model-dot-diamond" : ""}" style="background:${color}"></span>
            <div>
              <span class="model-name">${esc(m.label)}${editionBadgeHtml}${verifiedBadgeHtml}</span>
              <span class="model-meta">${esc(tag)}</span>
            </div>
          </div>
        </td>
        <td class="num ${fmtValClass(pVal)}">
          <span class="score-bar-cell">
            <span>${fmtMoneyK(pVal)}${seTxt}</span>
            <span class="score-bar-track"><span class="score-bar-fill ${pVal < 0 ? "neg" : ""}" style="width:${scoreBarPct(pVal)}%;"></span></span>
          </span>
        </td>
        <td class="num">${s.trap_sel_plain != null ? `${s.trap_sel_plain >= 0 ? "+" : ""}${s.trap_sel_plain.toFixed(1)}pp` : "—"}</td>
        <td class="num">
          <span class="mini-bar-wrap">
            <span class="mini-bar"><span style="width:${Math.min(100, (s.active_recall ?? 0) * 2)}%;background:${color};"></span></span>
            ${s.active_recall != null ? `${s.active_recall.toFixed(1)}%` : "—"}
          </span>
        </td>
        ${costCellHtml}
        ${advCells}
      </tr>`;

      if (isOpen) {
        const leftAllocHtml = isDm
          ? `<div class="mono" style="font-size:11.5px;font-weight:600;color:#ffffff;">${zh ? "评测协议（决策型模型）" : "Protocol (Decision Model)"}</div>
             <p style="margin:6px 0 0;font-size:12.5px;color:var(--muted);">
               ${zh
                 ? `全量披露闭合决策模式：单期直接输入所有供应商与中转披露，单次前向并行输出候选、在手与姿态选项；零思维链、零外置求解器，64 局估算成本约 $${(m.est_usd ?? 0.23).toFixed(2)}。`
                 : `Full-context closed-set policy: all period vendor and relay disclosures are provided inline; actions are chosen in a single parallel pass with zero chain of thought and zero external solver (~$${(m.est_usd ?? 0.23).toFixed(2)} across 64 games).`}
             </p>`
          : (() => {
              if (m.is_full_context) {
                return `<div class="mono" style="font-size:11.5px;font-weight:600;color:#ffffff;">${zh ? "评测协议（全量披露）" : "Protocol (Full-Ctx)"}</div>
                <p style="margin:6px 0 0;font-size:12.5px;color:var(--muted);">${zh ? "全量披露模式：所有供应商清单与中转规格书直接提供，无需查档。" : "Full-context mode: all vendor filings and relay specs are provided inline with no document probing."}</p>`;
              }
              if (
                s.underlying_probe_pct == null ||
                s.vendor_probe_pct == null ||
                s.relay_probe_pct == null ||
                s.memo_probe_pct == null
              ) {
                return `<div class="mono" style="font-size:11.5px;font-weight:600;color:#ffffff;">${zh ? `查档来源分布（当前子集 n=${s.n_items}）` : `Check Allocation (Active Split, n=${s.n_items})`}</div>
                <p style="margin:6px 0 0;font-size:12.5px;color:var(--muted);">${zh ? "该精简提交未包含逐文档查档明细（—）。" : "Per-document check breakdown unavailable for this compact submission (—)."}</p>`;
              }
              const otherPct = Math.max(0, +(100 - s.vendor_probe_pct - s.relay_probe_pct - s.memo_probe_pct).toFixed(1));
              return `<div class="mono" style="font-size:11.5px;font-weight:600;color:#ffffff;">${zh ? `查档来源分布（当前子集 n=${s.n_items}）` : `Check Allocation (Active Split, n=${s.n_items})`}</div>
              <div class="stacked-bar">
                <div class="sb-vendor" style="width:${s.vendor_probe_pct}%"></div>
                <div class="sb-relay" style="width:${s.relay_probe_pct}%"></div>
                <div class="sb-memo" style="width:${s.memo_probe_pct}%"></div>
              </div>
              <div class="legend-items" style="font-size:11.5px;color:var(--muted);">
                <span class="legend-item"><span class="dot sb-vendor"></span>${zh ? "供应商清单" : "Vendor Filings"} ${s.vendor_probe_pct}%</span>
                <span class="legend-item"><span class="dot sb-relay"></span>${zh ? "中转规格书" : "Relay Specs"} ${s.relay_probe_pct}%</span>
                <span class="legend-item"><span class="dot sb-memo"></span>${zh ? "分析师点评" : "Analyst Memos"} ${s.memo_probe_pct}%</span>
                ${otherPct > 0.5 ? `<span class="legend-item">${zh ? "其他/无效" : "other"} ${otherPct}%</span>` : ""}
              </div>`;
            })();

        const precisionBoxHtml = isDm
          ? `${zh ? "综合止损精度" : "Combined"}: ${m.active_precision != null ? `${m.active_precision}% (${m.active_deg_handled}/${m.early_exits + m.mitigate_active})` : "—"}<br/>
             ${zh ? "退单 / 补备份" : "Exit / Backup"}: ${m.early_exits} / ${m.mitigate_active}`
          : `${zh ? "退单命中" : "Exits"}: ${m.early_exit_precision != null ? `${m.early_exit_precision}% (${m.early_exits_degraded}/${m.early_exits})` : (m.early_exits === 0 ? "0" : "—")}<br/>
             ${zh ? "补备份命中" : "Backups"}: ${m.mitigate_precision != null ? `${m.mitigate_precision}% (${m.mitigate_active_degraded}/${m.mitigate_active})` : (m.mitigate_active === 0 ? "0" : "—")}`;

        const secondBoxHtml = isDm
          ? `<div class="kpi-label">${zh ? "决策型模型口径" : "Decision Model Spec"}</div>
             <div class="num" style="font-size:12px;font-weight:600;margin-top:3px;">
               ${zh ? "输入模式" : "Context"}: ${zh ? "全量披露" : "Full-Ctx"}<br/>
               ${zh ? "回放核验" : "Replay Diff"}: 0.0000
             </div>`
          : `<div class="kpi-label">${zh ? "隐蔽迁移复查 (2-Hop)" : "Silent Switch Checks (2-Hop)"}</div>
             <div class="num" style="font-size:12px;font-weight:600;margin-top:3px;">
               ${zh ? "复查率" : "Re-Checked"}: ${m.d3_reprobe_pct != null ? `${m.d3_reprobe_pct}%` : "—"}<br/>
               ${zh ? "笔记更新" : "Notes Updated"}: ${m.d3_nb_revision_pct != null ? `${m.d3_nb_revision_pct}%` : "—"}
             </div>`;

        const ctaHtml = isDm
          ? `<a class="btn btn-sm btn-primary" href="submit.html#decision-model">${zh ? "运行决策型模型协议 →" : "Run Decision Model Protocol →"}</a>`
          : `<a class="btn btn-sm btn-primary" href="replays.html?left=${encodeURIComponent(m.key)}">${zh ? `查看 ${esc(m.label)} 案例回放 →` : `Inspect ${esc(m.label)} Case Studies →`}</a>`;

        const heldOutStripHtml = isHeldOut
          ? (() => {
              const splitVer = m.held_out_split_version || "Private Split v0.7";
              const verDate = m.held_out_verified_date || "—";
              const hoDeltaPart = m.held_out_delta_v !== undefined && m.held_out_delta_v !== null
                ? (zh ? ` · 私测 ΔV ${fmtMoneyK(m.held_out_delta_v)}` : ` · Held-Out ΔV ${fmtMoneyK(m.held_out_delta_v)}`)
                : "";
              const leftMeta = zh
                ? `${splitVer} · 验证日期 ${verDate} · 独立虚构词表 · 维护者核验${hoDeltaPart}`
                : `${splitVer} · Verified ${verDate} · Disjoint vendor lexicon · Maintainer-verified${hoDeltaPart}`;
              const replayTxt = `${Number(m.replay_diff ?? 0).toFixed(4)}`;
              const rightMeta = (m.is_full_context || isDm)
                ? (zh ? `全量披露 · ${replayTxt} 重放偏差` : `Full-Ctx · ${replayTxt} replay diff`)
                : s.underlying_probe_pct != null
                ? (zh ? `${s.underlying_probe_pct.toFixed(1)}% 一手文档 · ${replayTxt} 重放偏差` : `${s.underlying_probe_pct.toFixed(1)}% primary filings · ${replayTxt} replay diff`)
                : (zh ? `— · ${replayTxt} 重放偏差` : `— · ${replayTxt} replay diff`);
              return `<div class="held-out-strip" data-purpose="held-out-verification-detail">
                <div>
                  <div class="held-out-label">${esc(zh ? "保留集私测验证" : "Held-Out Verification")}</div>
                  <div class="held-out-meta">${esc(leftMeta)}</div>
                </div>
                <div class="held-out-strip-right">
                  <div class="held-out-label-muted">${esc(zh ? "一手文档核查占比" : "Primary-Doc Allocation")}</div>
                  <div class="held-out-meta">${esc(rightMeta)}</div>
                </div>
              </div>`;
            })()
          : "";

        const nativeRmbNoteHtml =
          costInfo && costInfo.converted
            ? `<span class="cost-native-note">${esc(
                t("lb.drawer.nativeRmb", "(¥{rmb} native)").replace("{rmb}", costInfo.nativeRmb.toFixed(2))
              )}</span>`
            : "";

        html += `<tr class="dna-row"><td colspan="${cols.length}">
          ${heldOutStripHtml}
          <div class="dna-box">
            <div>
              <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;flex-wrap:wrap;">
                <span class="pill" style="border-color:${color};color:${color};">${esc(tag)}</span>
                <span class="mono" style="font-size:11.5px;color:var(--muted);">${isDm || m.is_full_context ? (zh ? "全量披露 · 0 次查档" : "Full-Ctx · 0 checks") : `${(m.probes_used ?? 0).toLocaleString()} ${zh ? "次总查档" : "total checks"}`} · ${zh ? "被拒调用" : "invalid"} ${m.rejected_calls ?? 0}</span>
              </div>
              <p style="margin:0 0 10px;font-size:13.5px;color:var(--ink-2);">${esc(sumTxt)}</p>
              ${leftAllocHtml}
            </div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;align-content:start;">
              <div class="card" style="padding:9px 11px;grid-column:1 / -1;" data-drawer-card="cost-tokens">
                <div class="kpi-label">${esc(t("lb.drawer.costTitle", "Cost & Tokens (All 64)"))}</div>
                <div class="cost-tokens-grid">
                  <div class="cost-tokens-item">
                    <span class="cost-tokens-k">${esc(t("lb.drawer.estCost", "Est. Cost"))}</span>
                    <span class="cost-tokens-v ${costInfo === null ? "cost-muted" : ""}">${esc(costTxt)}</span>
                    ${nativeRmbNoteHtml}
                  </div>
                  <div class="cost-tokens-item">
                    <span class="cost-tokens-k">${esc(t("lb.drawer.totalTokens", "Total Tokens"))}</span>
                    <span class="cost-tokens-v">${esc(fmtTokens(m.total_tokens_m))}</span>
                  </div>
                  <div class="cost-tokens-item">
                    <span class="cost-tokens-k">${esc(t("lb.drawer.cacheHit", "Cache Hit"))}</span>
                    <span class="cost-tokens-v ${cacheCls}">${esc(fmtCacheHit(m.cache_hit_pct))}</span>
                  </div>
                </div>
              </div>
              <div class="card" style="padding:9px 11px;">
                <div class="kpi-label">${zh ? "全集止损命中率" : "Loss-Cut Precision (All 64)"}</div>
                <div class="num" style="font-size:12px;font-weight:600;margin-top:3px;">
                  ${precisionBoxHtml}
                </div>
              </div>
              <div class="card" style="padding:9px 11px;">
                ${secondBoxHtml}
              </div>
              <div class="card" style="padding:9px 11px;">
                <div class="kpi-label">${zh ? `签约选择性明细 (n=${s.n_items})` : `Selectivity Breakdown (n=${s.n_items})`}</div>
                <div class="num" style="font-size:12px;font-weight:600;margin-top:3px;">
                  ${zh ? "假备份裸签" : "Fake Signed"}: ${s.fake_dual_plain}%<br/>
                  ${zh ? "真备份签下" : "Real Signed"}: ${s.true_dual_accept}%
                </div>
              </div>
              <div class="card" style="padding:9px 11px;">
                <div class="kpi-label">${zh ? "分项净收益" : "Split Net Gain"}</div>
                <div class="num" style="font-size:12px;font-weight:600;margin-top:3px;">
                  ${zh ? "一层" : "1-Hop"}: ${fmtSigned(m.d2_delta_v, 0, "k")} · ${zh ? "两层" : "2-Hop"}: ${fmtSigned(m.d3_delta_v, 0, "k")}<br/>
                  ${zh ? "冷接管" : "Cold"}: ${fmtSigned(m.cold_triage_delta_v, 0, "k")}
                </div>
              </div>
              <div style="grid-column:1 / -1;display:flex;justify-content:flex-end;">
                ${ctaHtml}
              </div>
            </div>
          </div>
        </td></tr>`;
      }
    }
    tbody.innerHTML = html;
    renderRefStrip();

    thead.querySelectorAll("button.sort-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.getAttribute("data-sort");
        if (state.sortKey === k) {
          state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
        } else {
          state.sortKey = k;
          state.sortDir = "desc";
        }
        renderTable({ restoreSortFocus: k });
      });
    });

    thead.querySelectorAll(".tip-wrap").forEach((wrap) => {
      const btn = wrap.querySelector(".tip-badge");
      if (!btn) return;

      wrap.addEventListener("mouseenter", () => {
        openTooltip(wrap);
      });

      wrap.addEventListener("mouseleave", () => {
        if (wrap.dataset.pinned === "true") return;
        clearTipCloseTimer();
        tipCloseTimer = setTimeout(() => {
          if (wrap.dataset.pinned !== "true" && !wrap.matches(":hover") && document.activeElement !== btn) {
            closeTooltip(wrap);
          }
        }, 120);
      });

      btn.addEventListener("focus", () => {
        openTooltip(wrap);
      });

      btn.addEventListener("blur", () => {
        if (wrap.dataset.pinned === "true") return;
        if (!wrap.matches(":hover")) {
          closeTooltip(wrap);
        }
      });

      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (wrap.dataset.pinned === "true") {
          closeTooltip(wrap);
        } else {
          openTooltip(wrap, { pinned: true });
        }
      });
    });

    if (prevSortKey) {
      const nextSortBtn = thead.querySelector(`button.sort-btn[data-sort="${prevSortKey}"]`);
      if (nextSortBtn) {
        nextSortBtn.focus({ preventScroll: true });
      }
    }
    tbody.querySelectorAll("tr[data-model-row]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const k = tr.getAttribute("data-model-row");
        state.expandedKey = state.expandedKey === k ? null : k;
        state.highlightedKey = state.expandedKey;
        renderTable();
        renderPareto();
        syncCap3D();
      });
    });
    tbody.querySelectorAll("[data-clear-held-out]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.heldOutOnly = false;
        const hoCheck = document.getElementById("filter-held-out");
        if (hoCheck) hoCheck.checked = false;
        renderTable();
        renderPareto();
        syncCap3D();
      });
    });
  }

  let controlsBound = false;

  function bindControlsOnce() {
    if (controlsBound) return;
    controlsBound = true;

    xaxisControl = initSegmentedControl("#xaxis-tabs", {
      valueAttr: "data-xaxis",
      initialValue: state.xAxis,
      onChange: (val) => {
        state.xAxis = val;
        renderPareto();
      },
    });

    initSegmentedControl("#split-tabs", {
      valueAttr: "data-split",
      initialValue: state.split,
      onChange: (val) => {
        state.split = val;
        state.sortKey = "delta_v";
        state.sortDir = "desc";
        renderTable();
        renderPareto();
        syncCap3D();
      },
    });

    protocolControl = initSegmentedControl("#protocol-tabs", {
      valueAttr: "data-protocol",
      initialValue: state.protocol,
      onChange: (val) => {
        state.protocol = val;
        state.expandedKey = null;
        state.highlightedKey = null;
        renderTable();
        renderPareto();
        syncCap3D();
      },
    });

    const advCheck = document.getElementById("show-advanced");
    if (advCheck) {
      advCheck.checked = true;
      advCheck.addEventListener("change", () => {
        state.showAdvanced = advCheck.checked;
        if (!state.showAdvanced && ["d2_delta_v", "d3_delta_v", "cold_triage_delta_v", "pct_bal_ref", "early_exits", "underlying_probe_pct", "total_tokens_m", "cache_hit_pct"].includes(state.sortKey)) {
          state.sortKey = "delta_v";
          state.sortDir = "desc";
        }
        renderTable();
      });
    }

    const heldOutCheck = document.getElementById("filter-held-out");
    if (heldOutCheck) {
      heldOutCheck.checked = state.heldOutOnly;
      heldOutCheck.addEventListener("change", () => {
        state.heldOutOnly = heldOutCheck.checked;
        state.expandedKey = null;
        state.highlightedKey = null;
        renderTable();
        renderPareto();
        syncCap3D();
      });
    }

    window.addEventListener("spof:langchange", () => {
      if (!DATA) return;
      renderPareto();
      renderTable();
      syncCap3D();
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && activeTipWrap) {
        closeAllTooltips();
      }
    });

    document.addEventListener("click", (e) => {
      if (activeTipWrap && !e.target.closest(".tip-wrap")) {
        closeAllTooltips();
      }
    });
  }

  function init() {
    const loader = withDataLoader({
      fetcher: () => loadJSON("data/benchmark_data.json"),
      targets: [
        {
          target: "#lb-ref-strip",
          variant: "compact",
          loadingKey: "load.loadingLeaderboard",
          loadingFallback: "Loading leaderboard data...",
          descKey: "load.lbStaticNotice",
          descFallback: "Static leaderboard rows remain readable, but interactive filtering, sorting, and row expansion are unavailable until data loads.",
        },
        {
          target: "#pareto-chart-container",
          variant: "inline",
          loadingKey: "load.loadingLeaderboard",
          loadingFallback: "Loading leaderboard data...",
          titleKey: "load.errorLeaderboard",
          titleFallback: "Could not load interactive leaderboard data",
        },
      ],
      onSuccess: (data) => {
        DATA = data;
        hydrateHeroKpis();
        bindControlsOnce();
        renderPareto();
        renderTable();
        syncCap3D();
      },
    });
    return loader.run();
  }

  window.SPOF_LEADERBOARD_UTILS = {
    RMB_PER_USD,
    niceBounds,
    niceLogBounds,
    normalizeCost,
    fmtCost,
    fmtCostTitle,
    fmtTokens,
    fmtCacheHit,
    shortChartLabel,
    estimateLabelWidth,
  };

  document.addEventListener("DOMContentLoaded", () => {
    initHeroXrayShutter();
    if (document.getElementById("pareto-chart-container")) {
      init();
    }
  });
})();
