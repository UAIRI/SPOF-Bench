/* Capability-First Leaderboard (Per-Split Filtering + Dynamic Scatter Domains + Formal Reference Policies) */
(function () {
  const { esc, safeColor, fmtSigned, fmtValClass, loadJSON, withDataLoader, initSegmentedControl, copyText, showToast } = window.SPOF;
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

  const MAX_COMPARE = 4;
  const VALID_SPLITS = new Set(["all", "d2", "d3", "cold"]);
  const VALID_PROTOCOLS = new Set(["all", "llm", "dm", "dm_fullctx"]);
  const VALID_REASONING = new Set(["all", "yes", "no"]);
  const VALID_XAXES = new Set(["trapsel", "actrec", "probe", "d3", "cost", "tokens"]);
  const VALID_SORT_DIRS = new Set(["asc", "desc"]);
  const BASE_SORT_KEYS = new Set(["label", "delta_v", "trap_sel_plain", "active_recall", "run_cost_usd"]);
  const ADV_SORT_KEYS = new Set([
    "d2_delta_v",
    "d3_delta_v",
    "cold_triage_delta_v",
    "early_exits",
    "underlying_probe_pct",
    "pct_bal_ref",
    "total_tokens_m",
    "cache_hit_pct",
  ]);
  const VALID_SORT_KEYS = new Set([...BASE_SORT_KEYS, ...ADV_SORT_KEYS]);

  let DATA = null;
  let xaxisControl = null;
  let splitControl = null;
  let protocolControl = null;
  let reasoningControl = null;
  let state = {
    xAxis: "trapsel",       // capability-first default: Backup Selectivity
    split: "all",           // all | d2 | d3 | cold
    protocol: "all",        // all | llm | dm | dm_fullctx
    search: "",
    family: "",
    reasoning: "all",       // all | yes | no
    showAdvanced: true,     // expanded capability metrics by default
    sortKey: "delta_v",
    sortDir: "desc",
    expandedKeys: new Set(),
    compareKeys: [],        // ordered unique keys, capped at MAX_COMPARE
    highlightedKey: null,
  };

  function getAllDatasetModels(data) {
    if (!data) return [];
    const primary = Array.isArray(data.v07_models) ? data.v07_models : [];
    const fullctx = Array.isArray(data.v07_fullctx_models) ? data.v07_fullctx_models : [];
    return [...primary, ...fullctx];
  }

  function getUniqueFamilies(data) {
    const seen = new Set();
    for (const m of getAllDatasetModels(data)) {
      if (m && typeof m.family === "string" && m.family.trim()) {
        seen.add(m.family.trim());
      }
    }
    return [...seen].sort((a, b) => a.localeCompare(b));
  }

  function filterModels(data, st) {
    if (!data) return [];
    const primary = Array.isArray(data.v07_models) ? data.v07_models : [];
    let pool;
    if (st.protocol === "llm") {
      pool = primary.filter((m) => !m.is_decision_model);
    } else if (st.protocol === "dm") {
      pool = primary.filter((m) => Boolean(m.is_decision_model));
    } else if (st.protocol === "dm_fullctx") {
      pool = Array.isArray(data.v07_fullctx_models) ? data.v07_fullctx_models : [];
    } else {
      pool = primary;
    }

    const q = typeof st.search === "string" ? st.search.trim().toLowerCase() : "";
    const fam = typeof st.family === "string" ? st.family.trim() : "";
    const reasoning = st.reasoning || "all";

    return pool.filter((m) => {
      if (q) {
        const label = String(m.label || "").toLowerCase();
        const family = String(m.family || "").toLowerCase();
        if (!label.includes(q) && !family.includes(q)) return false;
      }
      if (fam && m.family !== fam) return false;
      if (reasoning === "yes" && !m.is_reasoning) return false;
      if (reasoning === "no" && Boolean(m.is_reasoning)) return false;
      return true;
    });
  }

  function getFilteredModels() {
    return filterModels(DATA, state);
  }

  function parseUrlState(searchStr, data) {
    const params = new URLSearchParams(searchStr || "");
    const allModels = getAllDatasetModels(data);
    const validKeys = new Set(allModels.map((m) => m.key));
    const validFamilies = new Set(getUniqueFamilies(data));

    const rawSplit = (params.get("split") || "").trim();
    const split = VALID_SPLITS.has(rawSplit) ? rawSplit : "all";

    const rawProto = (params.get("protocol") || "").trim();
    const protocol = VALID_PROTOCOLS.has(rawProto) ? rawProto : "all";

    const search = (params.get("q") || "").trim();

    const rawFamily = (params.get("family") || "").trim();
    const family = validFamilies.has(rawFamily) ? rawFamily : "";

    const rawReasoning = (params.get("reasoning") || "").trim();
    const reasoning = VALID_REASONING.has(rawReasoning) ? rawReasoning : "all";

    const rawAdv = params.get("adv");
    const showAdvanced = rawAdv === "0" || rawAdv === "false" ? false : true;

    const rawSort = (params.get("sort") || "").trim();
    let sortKey = VALID_SORT_KEYS.has(rawSort) ? rawSort : "delta_v";
    if (!showAdvanced && ADV_SORT_KEYS.has(sortKey)) {
      sortKey = "delta_v";
    }

    const rawDir = (params.get("dir") || "").trim();
    const sortDir = VALID_SORT_DIRS.has(rawDir) ? rawDir : "desc";

    const rawXaxis = (params.get("xaxis") || "").trim();
    const xAxis = VALID_XAXES.has(rawXaxis) ? rawXaxis : "trapsel";

    const rawCompare = (params.get("compare") || "").trim();
    const compareKeys = [];
    if (rawCompare) {
      for (const part of rawCompare.split(",")) {
        const key = part.trim();
        if (key && validKeys.has(key) && !compareKeys.includes(key)) {
          compareKeys.push(key);
          if (compareKeys.length >= MAX_COMPARE) break;
        }
      }
    }

    return {
      split,
      protocol,
      search,
      family,
      reasoning,
      showAdvanced,
      sortKey,
      sortDir,
      xAxis,
      compareKeys,
    };
  }

  function serializeUrlState(st, currentSearch = "") {
    const params = new URLSearchParams(currentSearch || "");
    const setOrDel = (k, val, isDefault) => {
      if (isDefault || val === "" || val === null || val === undefined) {
        params.delete(k);
      } else {
        params.set(k, String(val));
      }
    };

    setOrDel("split", st.split, !st.split || st.split === "all");
    setOrDel("protocol", st.protocol, !st.protocol || st.protocol === "all");
    const trimmedQ = typeof st.search === "string" ? st.search.trim() : "";
    setOrDel("q", trimmedQ, trimmedQ === "");
    setOrDel("family", st.family, !st.family);
    setOrDel("reasoning", st.reasoning, !st.reasoning || st.reasoning === "all");
    setOrDel("sort", st.sortKey, !st.sortKey || st.sortKey === "delta_v");
    setOrDel("dir", st.sortDir, !st.sortDir || st.sortDir === "desc");
    setOrDel("adv", st.showAdvanced === false ? "0" : "", st.showAdvanced !== false);
    setOrDel("xaxis", st.xAxis, !st.xAxis || st.xAxis === "trapsel");
    const cmp = Array.isArray(st.compareKeys) ? st.compareKeys.slice(0, MAX_COMPARE) : [];
    setOrDel("compare", cmp.join(","), cmp.length === 0);

    return params.toString();
  }

  function syncUrlState() {
    if (typeof window === "undefined" || !window.location || typeof history === "undefined" || typeof history.replaceState !== "function") {
      return;
    }
    try {
      const qs = serializeUrlState(state, window.location.search);
      const pathname = window.location.pathname || "/";
      const hash = window.location.hash || "";
      const next = `${pathname}${qs ? `?${qs}` : ""}${hash}`;
      const current = `${pathname}${window.location.search || ""}${hash}`;
      if (next !== current) {
        history.replaceState(null, "", next);
      }
    } catch (_) {
      // Ignore history errors in restricted sandboxes
    }
  }

  function hydrateStateFromUrl() {
    if (!DATA || typeof window === "undefined" || !window.location) return;
    const parsed = parseUrlState(window.location.search || "", DATA);
    Object.assign(state, parsed);
  }

  function csvEscape(val) {
    if (val === null || val === undefined) return "";
    const str = String(val);
    if (/[",\r\n]/.test(str)) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  }

  function getSplitFor(m, splitKey) {
    if (m.splits && m.splits[splitKey]) return m.splits[splitKey];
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

  function getSplit(m) {
    return getSplitFor(m, state.split);
  }

  function buildLeaderboardCsv(modelsSorted, rankOrder, cols, splitKey, zh) {
    const dataCols = cols.filter((c) => c.k !== "compare");
    const lines = [dataCols.map((c) => csvEscape(c.label)).join(",")];

    for (const m of modelsSorted) {
      const s = getSplitFor(m, splitKey);
      const rk = rankOrder.indexOf(m.key) + 1;
      const costInfo = normalizeCost(m);
      const row = dataCols.map((c) => {
        switch (c.k) {
          case "rank":
            return rk;
          case "label":
            return m.label || "";
          case "delta_v":
            return Number.isFinite(s.delta_v) ? fmtMoneyK(s.delta_v) : "—";
          case "trap_sel_plain":
            return Number.isFinite(s.trap_sel_plain)
              ? `${s.trap_sel_plain >= 0 ? "+" : ""}${s.trap_sel_plain.toFixed(1)}pp`
              : "—";
          case "active_recall":
            return Number.isFinite(s.active_recall) ? `${s.active_recall.toFixed(1)}%` : "—";
          case "run_cost_usd":
            return fmtCost(costInfo);
          case "d2_delta_v":
            return fmtSigned(m.d2_delta_v, 0, "k");
          case "d3_delta_v":
            return fmtSigned(m.d3_delta_v, 0, "k");
          case "cold_triage_delta_v":
            return fmtSigned(m.cold_triage_delta_v, 0, "k");
          case "early_exits":
            return `${s.early_exits ?? "—"} / ${s.mitigate_active ?? "—"}`;
          case "underlying_probe_pct":
            if (m.is_full_context) return zh ? "全量披露" : "Full-Ctx";
            return Number.isFinite(s.underlying_probe_pct) ? `${s.underlying_probe_pct.toFixed(1)}%` : "—";
          case "pct_bal_ref":
            return Number.isFinite(m.pct_bal_ref) ? `${m.pct_bal_ref.toFixed(1)}%` : "—";
          case "total_tokens_m":
            return fmtTokens(m.total_tokens_m);
          case "cache_hit_pct":
            return fmtCacheHit(m.cache_hit_pct);
          default:
            return m[c.k] ?? "";
        }
      });
      lines.push(row.map(csvEscape).join(","));
    }

    return lines.join("\r\n");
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
    if (label.length <= 22) return label;
    if (label.toLowerCase().startsWith("deepseek-v4.1-flash")) return "DeepSeek-V4.1-1017 (iq)";
    return label.slice(0, 20) + "…";
  }

  const LABEL_BOX_H = 30;
  const LABEL_TITLE_OFFSET_Y = 11.5;
  const LABEL_SUB_OFFSET_Y = 25.0;
  const LABEL_GAP_X = 6;
  const LABEL_GAP_Y = 4;
  const MARKER_OBSTACLE_PAD = 8;

  function isWideChar(code) {
    return (
      (code >= 0x2e80 && code <= 0x9fff) ||
      (code >= 0xac00 && code <= 0xd7af) ||
      (code >= 0xf900 && code <= 0xfaff) ||
      (code >= 0xfe30 && code <= 0xfe4f) ||
      (code >= 0xff00 && code <= 0xffef) ||
      code === 0x2014 ||
      code === 0x2026
    );
  }

  function estimateTextWidth(text, asciiPx, widePx) {
    let width = 0;
    for (const ch of String(text ?? "")) {
      const code = ch.charCodeAt(0);
      width += isWideChar(code) ? widePx : asciiPx;
    }
    return width;
  }

  function estimateLabelWidth(title, subMeta) {
    // CJK/wide glyphs render at ~1.85x ASCII monospace advance; add 10px padding for stroke halo
    const titleW = estimateTextWidth(title, 7.3, 13.6);
    const subW = estimateTextWidth(subMeta, 6.7, 12.4);
    return Math.ceil(Math.max(titleW, subW)) + 10;
  }

  function computeMarkerRadius(m, splitData, xAxis) {
    if (m && m.is_decision_model) {
      return xAxis === "cost" ? 5.6 : 6.0;
    }
    if (xAxis === "cost") {
      return 5.8;
    }
    const rawProbe = splitData ? splitData.underlying_probe_pct : null;
    const probe = typeof rawProbe === "number" && Number.isFinite(rawProbe) ? Math.max(0, Math.min(100, rawProbe)) : 20;
    return Number((5.0 + probe * 0.024).toFixed(2));
  }

  function boxesOverlap(a, b, gapX = 0, gapY = 0) {
    return (
      a.xMin - gapX < b.xMax &&
      a.xMax + gapX > b.xMin &&
      a.yMin - gapY < b.yMax &&
      a.yMax + gapY > b.yMin
    );
  }

  function boxHitsMarker(box, marker, padPx = MARKER_OBSTACLE_PAD) {
    const nx = Math.max(box.xMin, Math.min(marker.cx, box.xMax));
    const ny = Math.max(box.yMin, Math.min(marker.cy, box.yMax));
    return Math.hypot(marker.cx - nx, marker.cy - ny) < marker.r + padPx;
  }

  function segmentHitsCircle(x1, y1, x2, y2, cx, cy, rad) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const lenSq = dx * dx + dy * dy;
    if (lenSq < 1e-6) return Math.hypot(cx - x1, cy - y1) < rad;
    let u = ((cx - x1) * dx + (cy - y1) * dy) / lenSq;
    u = Math.max(0, Math.min(1, u));
    return Math.hypot(cx - (x1 + u * dx), cy - (y1 + u * dy)) < rad;
  }

  function segmentsIntersect(ax, ay, bx, by, cx, cy, dx, dy) {
    const cross = (px, py, qx, qy, rx, ry) => (qx - px) * (ry - py) - (qy - py) * (rx - px);
    const d1 = cross(cx, cy, dx, dy, ax, ay);
    const d2 = cross(cx, cy, dx, dy, bx, by);
    const d3 = cross(ax, ay, bx, by, cx, cy);
    const d4 = cross(ax, ay, bx, by, dx, dy);
    return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
  }

  function segmentHitsBox(x1, y1, x2, y2, box) {
    if (Math.max(x1, x2) < box.xMin || Math.min(x1, x2) > box.xMax) return false;
    if (Math.max(y1, y2) < box.yMin || Math.min(y1, y2) > box.yMax) return false;
    if (
      (x1 >= box.xMin && x1 <= box.xMax && y1 >= box.yMin && y1 <= box.yMax) ||
      (x2 >= box.xMin && x2 <= box.xMax && y2 >= box.yMin && y2 <= box.yMax)
    ) {
      return true;
    }
    return (
      segmentsIntersect(x1, y1, x2, y2, box.xMin, box.yMin, box.xMax, box.yMin) ||
      segmentsIntersect(x1, y1, x2, y2, box.xMax, box.yMin, box.xMax, box.yMax) ||
      segmentsIntersect(x1, y1, x2, y2, box.xMax, box.yMax, box.xMin, box.yMax) ||
      segmentsIntersect(x1, y1, x2, y2, box.xMin, box.yMax, box.xMin, box.yMin)
    );
  }

  function computeLabelConnector(node, box) {
    const bx1 = box.xMin - 3;
    const bx2 = box.xMax + 3;
    const by1 = box.yMin - 1;
    const by2 = box.yMax + 1;
    const x2 = Math.max(bx1, Math.min(node.cx, bx2));
    const y2 = Math.max(by1, Math.min(node.cy, by2));
    const dx = x2 - node.cx;
    const dy = y2 - node.cy;
    const dist = Math.hypot(dx, dy);
    const ux = dist > 1e-6 ? dx / dist : 0;
    const uy = dist > 1e-6 ? dy / dist : 0;
    const x1 = node.cx + ux * (node.r + 2.5);
    const y1 = node.cy + uy * (node.r + 2.5);
    const connLen = Math.hypot(x2 - x1, y2 - y1);
    const show = connLen >= 10;
    return { x1, y1, x2, y2, dist, connLen, show };
  }

  const SEARCH_ANGLES_RAD = [
    0, 180, -15, 15, -165, 165, -30, 30, -150, 150, -45, 45, -135, 135, -60, 60, -120, 120, -75, 75, -105, 105, -90,
    90,
  ].map((deg) => (deg * Math.PI) / 180);

  const SEARCH_RADII = [12, 18, 26, 36, 48, 62, 78, 96, 116, 138, 162, 188];

  function placeParetoLabels(nodes, refBoxes, bounds) {
    if (!nodes.length) return [];

    // Rank placement order by local cluster density + plot-wall proximity
    // (wall-pinned & dense-cluster nodes have fewer open directions, so they claim clean nearby slots first)
    const priorityByKey = new Map();
    for (const a of nodes) {
      let neighbors = 0;
      let minDist = Infinity;
      for (const b of nodes) {
        if (a === b) continue;
        const d = Math.hypot(a.cx - b.cx, a.cy - b.cy);
        if (d < 95) neighbors += 1;
        if (d < minDist) minDist = d;
      }
      const nearWall = a.cx - bounds.left < 135 || bounds.right - a.cx < 135 ? 85 : 0;
      priorityByKey.set(a.key, neighbors * 100 + nearWall + (Number.isFinite(minDist) ? 100 / (1 + minDist) : 0));
    }

    const order = [...nodes].sort((a, b) => {
      const dd = priorityByKey.get(b.key) - priorityByKey.get(a.key);
      if (Math.abs(dd) > 1e-6) return dd;
      if (Math.abs(a.cy - b.cy) > 1e-6) return a.cy - b.cy;
      if (Math.abs(a.cx - b.cx) > 1e-6) return a.cx - b.cx;
      return a.key.localeCompare(b.key);
    });

    const placed = [];
    const placedByKey = new Map();
    const minX = bounds.left;
    const maxX = bounds.right;
    const minY = bounds.top;
    const maxY = bounds.bottom;

    const isHardValid = (box) => {
      if (box.xMin < minX || box.xMax > maxX || box.yMin < minY || box.yMax > maxY) return false;
      for (let i = 0; i < nodes.length; i++) {
        if (boxHitsMarker(box, nodes[i], MARKER_OBSTACLE_PAD)) return false;
      }
      for (let i = 0; i < placed.length; i++) {
        if (boxesOverlap(box, placed[i].box, LABEL_GAP_X, LABEL_GAP_Y)) return false;
      }
      for (let i = 0; i < refBoxes.length; i++) {
        if (boxesOverlap(box, refBoxes[i], 4, 2)) return false;
      }
      return true;
    };

    const scoreCandidate = (node, box, uyBias, isMiddle) => {
      const conn = computeLabelConnector(node, box);
      const gapDist = Math.max(0, conn.dist - node.r);
      let score = gapDist * 1.15 + uyBias * 8 + (isMiddle ? 5 : 0);

      for (let i = 0; i < nodes.length; i++) {
        const other = nodes[i];
        if (other !== node && segmentHitsCircle(conn.x1, conn.y1, conn.x2, conn.y2, other.cx, other.cy, other.r + 3.5)) {
          score += 55;
        }
        // Soft penalty for sitting over a vertical error bar
        if (
          other.cx >= box.xMin - 2 &&
          other.cx <= box.xMax + 2 &&
          Math.min(other.yTop, other.yBot) <= box.yMax &&
          Math.max(other.yTop, other.yBot) >= box.yMin
        ) {
          score += 8;
        }
      }

      for (let i = 0; i < placed.length; i++) {
        const prev = placed[i];
        if (conn.show && segmentHitsBox(conn.x1, conn.y1, conn.x2, conn.y2, prev.box)) {
          score += 75;
        }
        if (prev.conn.show && segmentHitsBox(prev.conn.x1, prev.conn.y1, prev.conn.x2, prev.conn.y2, box)) {
          score += 75;
        }
        if (
          conn.show &&
          prev.conn.show &&
          segmentsIntersect(conn.x1, conn.y1, conn.x2, conn.y2, prev.conn.x1, prev.conn.y1, prev.conn.x2, prev.conn.y2)
        ) {
          score += 40;
        }
      }

      return { score, conn };
    };

    let needsRelaxation = false;

    for (const node of order) {
      const w = node.estW;
      const h = node.boxH;
      let best = null;

      // 1. Multi-ring x 24-direction radial search around the marker
      for (let ri = 0; ri < SEARCH_RADII.length; ri++) {
        const dist = SEARCH_RADII[ri];
        if (best && dist * 1.15 > best.score + 12) break;

        for (let ai = 0; ai < SEARCH_ANGLES_RAD.length; ai++) {
          const ang = SEARCH_ANGLES_RAD[ai];
          const ux = Math.cos(ang);
          const uy = Math.sin(ang);
          const ax = node.cx + ux * (node.r + dist);
          const ay = node.cy + uy * (node.r + dist);

          let xMin;
          let yMin;
          let isMiddle = false;
          if (ux > 0.32) {
            xMin = ax;
            yMin = ay - h * (0.5 - 0.35 * uy);
          } else if (ux < -0.32) {
            xMin = ax - w;
            yMin = ay - h * (0.5 - 0.35 * uy);
          } else {
            xMin = ax - w / 2;
            yMin = uy < 0 ? ay - h : ay;
            isMiddle = true;
          }

          const rawBox = { xMin, xMax: xMin + w, yMin, yMax: yMin + h };
          const tryBoxes = [rawBox];

          // Also consider gently clamped-in-bounds variant if candidate touched plot edge
          if (rawBox.xMin < minX || rawBox.xMax > maxX || rawBox.yMin < minY || rawBox.yMax > maxY) {
            const cxMin = Math.max(minX, Math.min(maxX - w, xMin));
            const cyMin = Math.max(minY, Math.min(maxY - h, yMin));
            tryBoxes.push({ xMin: cxMin, xMax: cxMin + w, yMin: cyMin, yMax: cyMin + h });
          }

          for (const candBox of tryBoxes) {
            if (!isHardValid(candBox)) continue;
            const evalRes = scoreCandidate(node, candBox, Math.abs(uy), isMiddle);
            if (!best || evalRes.score < best.score) {
              best = { box: candBox, score: evalRes.score, conn: evalRes.conn };
            }
          }
        }
      }

      // 2. Deterministic interior grid sweep fallback (handles dense vertical edge stacks)
      if (!best) {
        for (let gx = minX; gx <= maxX - w; gx += 12) {
          for (let gy = minY; gy <= maxY - h; gy += 8) {
            const candBox = { xMin: gx, xMax: gx + w, yMin: gy, yMax: gy + h };
            if (!isHardValid(candBox)) continue;
            const evalRes = scoreCandidate(node, candBox, 0.25, false);
            if (!best || evalRes.score < best.score) {
              best = { box: candBox, score: evalRes.score, conn: evalRes.conn };
            }
          }
        }
      }

      // 3. Last-resort initial box (will be resolved by deterministic repulsion pass below)
      if (!best) {
        needsRelaxation = true;
        const xMin = Math.max(minX, Math.min(maxX - w, node.cx + node.r + 12));
        const yMin = Math.max(minY, Math.min(maxY - h, node.cy - h / 2));
        const fallbackBox = { xMin, xMax: xMin + w, yMin, yMax: yMin + h };
        best = { box: fallbackBox, score: Infinity, conn: computeLabelConnector(node, fallbackBox) };
      }

      const rec = { node, box: best.box, conn: best.conn };
      placed.push(rec);
      placedByKey.set(node.key, rec);
    }

    // 4. Deterministic repulsion/relaxation fallback if any box could not find an immediate collision-free slot
    if (needsRelaxation) {
      for (let iter = 0; iter < 60; iter++) {
        let moved = false;
        for (let i = 0; i < placed.length; i++) {
          const a = placed[i].box;
          const aw = a.xMax - a.xMin;
          const ah = a.yMax - a.yMin;
          let fx = 0;
          let fy = 0;

          // Repel from overlapping label boxes
          for (let j = 0; j < placed.length; j++) {
            if (i === j) continue;
            const b = placed[j].box;
            if (boxesOverlap(a, b, LABEL_GAP_X, LABEL_GAP_Y)) {
              const ox = Math.min(a.xMax + LABEL_GAP_X - b.xMin, b.xMax + LABEL_GAP_X - a.xMin);
              const oy = Math.min(a.yMax + LABEL_GAP_Y - b.yMin, b.yMax + LABEL_GAP_Y - a.yMin);
              const acx = (a.xMin + a.xMax) / 2;
              const acy = (a.yMin + a.yMax) / 2;
              const bcx = (b.xMin + b.xMax) / 2;
              const bcy = (b.yMin + b.yMax) / 2;
              if (oy <= ox) {
                fy += acy <= bcy ? -(oy * 0.55 + 1) : oy * 0.55 + 1;
              } else {
                fx += acx <= bcx ? -(ox * 0.55 + 1) : ox * 0.55 + 1;
              }
            }
          }

          // Repel from all markers
          for (let m = 0; m < nodes.length; m++) {
            const mk = nodes[m];
            if (boxHitsMarker(a, mk, MARKER_OBSTACLE_PAD)) {
              const acx = (a.xMin + a.xMax) / 2;
              const acy = (a.yMin + a.yMax) / 2;
              const dx = acx - mk.cx;
              const dy = acy - mk.cy;
              const d = Math.hypot(dx, dy) || 1;
              fx += (dx / d) * 6;
              fy += (dy / d) * 6;
            }
          }

          if (Math.abs(fx) > 0.1 || Math.abs(fy) > 0.1) {
            const nxMin = Math.max(minX, Math.min(maxX - aw, a.xMin + fx));
            const nyMin = Math.max(minY, Math.min(maxY - ah, a.yMin + fy));
            if (Math.abs(nxMin - a.xMin) > 0.1 || Math.abs(nyMin - a.yMin) > 0.1) {
              a.xMin = nxMin;
              a.xMax = nxMin + aw;
              a.yMin = nyMin;
              a.yMax = nyMin + ah;
              moved = true;
            }
          }
        }
        if (!moved) break;
      }
      for (const rec of placed) {
        rec.conn = computeLabelConnector(rec.node, rec.box);
      }
    }

    return nodes.map((node) => {
      const rec = placedByKey.get(node.key);
      const box = rec.box;
      let anchor;
      let lx;
      if (box.xMin >= node.cx) {
        anchor = "start";
        lx = box.xMin;
      } else if (box.xMax <= node.cx) {
        anchor = "end";
        lx = box.xMax;
      } else {
        anchor = "middle";
        lx = (box.xMin + box.xMax) / 2;
      }
      return {
        node,
        box,
        anchor,
        lx,
        ly: box.yMin + LABEL_TITLE_OFFSET_Y,
        subY: box.yMin + LABEL_SUB_OFFSET_Y,
        conn: rec.conn,
      };
    });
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
      const isDmProbe = (state.protocol === "dm_fullctx" || state.protocol === "dm") && state.xAxis === "probe";
      const msg = isDmProbe
        ? t("home.pareto.legendEmptyDmProbe", zh ? "全量披露决策型模型在一手文档占比维度无可绘制模型" : "No models plotted for Full-Context Decision Models on Primary-doc %")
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

    const W = 1000;
    const H = 540;
    const pad = { top: 36, right: 178, bottom: 58, left: 76 };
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

    // Exclude models missing a valid X value (e.g. Full-Context models on probe, unpriced models on cost)
    const plotModels = models.filter((m) => {
      if (state.xAxis === "probe") {
        return Number.isFinite(getSplit(m).underlying_probe_pct) && !m.is_full_context;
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

    // De-overlap right-hand reference line labels and record them as hard obstacles
    const refPlaced = activeRefs
      .map((rl) => ({ ...rl, py: yScale(rl.val), ly: yScale(rl.val) }))
      .sort((a, b) => a.py - b.py);
    for (let i = 1; i < refPlaced.length; i++) {
      if (refPlaced[i].ly - refPlaced[i - 1].ly < 18) refPlaced[i].ly = refPlaced[i - 1].ly + 18;
    }
    const refLabelBoxes = [];
    for (const rl of refPlaced) {
      const lbl = `${zh ? rl.labelZh : rl.labelEn} ${fmtRoundK(rl.val)}`;
      const refX = W - pad.right + 8;
      const refW = Math.ceil(estimateTextWidth(lbl, 6.7, 12.4)) + 8;
      refLabelBoxes.push({ xMin: refX - 4, xMax: refX + refW, yMin: rl.ly - 10, yMax: rl.ly + 8 });
      svg += `<line x1="${pad.left}" x2="${W - pad.right}" y1="${rl.py.toFixed(1)}" y2="${rl.py.toFixed(1)}" stroke="${rl.color}" stroke-width="1.2" stroke-dasharray="${rl.dash}" opacity="0.6" />`;
      svg += `<text class="pareto-ref-label" x="${refX}" y="${(rl.ly + 3.5).toFixed(1)}" font-family="var(--mono)" font-size="10.5" font-weight="600" fill="${rl.color}">${esc(lbl)}</text>`;
    }
    svg += `</g>`;

    for (const yt of yB.ticks) {
      const py = yScale(yt);
      svg += `<text x="${pad.left - 10}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-family="var(--mono)" font-size="11" fill="var(--muted)">${yt > 0 ? "+$" + Math.round(yt) + "k" : yt < 0 ? "-$" + Math.abs(Math.round(yt)) + "k" : "$0"}</text>`;
    }

    for (const xt of xB.ticks) {
      const px = xScale(xt);
      svg += `<text x="${px.toFixed(1)}" y="${H - pad.bottom + 20}" text-anchor="middle" font-family="var(--mono)" font-size="11" fill="var(--muted)">${cfg.fmt(xt)}</text>`;
    }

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
    svg += `<text x="${pad.left + pw / 2}" y="${H - 14}" text-anchor="middle" font-family="var(--mono)" font-size="11.5" font-weight="600" fill="var(--ink-2)">${esc(xAxisLabel)}</text>`;
    svg += `<text x="20" y="${pad.top + ph / 2}" text-anchor="middle" transform="rotate(-90 20 ${pad.top + ph / 2})" font-family="var(--mono)" font-size="11.5" font-weight="600" fill="var(--ink-2)">${zh ? "平均净收益 ($k)" : "Mean Net Gain ($k)"}</text>`;
    svg += `<g class="pareto-dimmable"><text x="${pad.left}" y="${pad.top - 14}" font-family="var(--mono)" font-size="10.5" fill="var(--muted)">${esc(splitTitleTag)}</text></g>`;

    // First pass: collect all plotted marker positions and label metrics so every marker is a hard obstacle
    const plotNodes = plotModels.map((m) => {
      const s = getSplit(m);
      const cx = xScale(cfg.getX(m));
      const cy = yScale(s.delta_v);
      const yTop = yScale(s.delta_v + (s.se || 0));
      const yBot = yScale(s.delta_v - (s.se || 0));
      const isDm = Boolean(m.is_decision_model);
      const r = computeMarkerRadius(m, s, state.xAxis);
      const isHi = state.highlightedKey === m.key || state.expandedKeys.has(m.key);
      const color = safeColor(m.color);
      const titleText = shortChartLabel(m.label);
      const subMeta =
        state.xAxis === "cost"
          ? `${fmtMoneyK(s.delta_v)} · ${fmtCost(normalizeCost(m))}`
          : state.xAxis === "tokens"
          ? `${fmtMoneyK(s.delta_v)} · ${fmtTokens(m.total_tokens_m)}`
          : m.is_full_context
          ? `${fmtMoneyK(s.delta_v)} · ${zh ? "全量披露" : "Full-Ctx"}`
          : m.is_decision_model
          ? `${fmtMoneyK(s.delta_v)} · ${zh ? "决策型模型" : "Decision Model"}`
          : Number.isFinite(s.underlying_probe_pct)
          ? `${fmtMoneyK(s.delta_v)} · ${zh ? "一手" : "Prim"} ${s.underlying_probe_pct}%`
          : `${fmtMoneyK(s.delta_v)} · ${zh ? "一手" : "Prim"} —`;
      const estW = estimateLabelWidth(titleText, subMeta);
      return { m, key: m.key, cx, cy, yTop, yBot, isDm, r, isHi, color, titleText, subMeta, estW, boxH: LABEL_BOX_H };
    });

    const labelBounds = {
      left: pad.left + 4,
      right: W - pad.right - 4,
      top: pad.top + 4,
      bottom: H - pad.bottom - 4,
    };
    const placedItems = placeParetoLabels(plotNodes, refLabelBoxes, labelBounds);

    let errorBarsSvg = "";
    let connectorsSvg = "";
    let markersSvg = "";
    let labelsSvg = "";

    for (const item of placedItems) {
      const { node, anchor, lx, ly, subY, conn } = item;
      const { key, cx, cy, yTop, yBot, isDm, r, isHi, color, titleText, subMeta } = node;

      errorBarsSvg += `<line x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${yTop.toFixed(1)}" y2="${yBot.toFixed(1)}" stroke="${color}" stroke-width="1.2" opacity="0.38" />`;
      errorBarsSvg += `<line x1="${(cx - 3).toFixed(1)}" x2="${(cx + 3).toFixed(1)}" y1="${yTop.toFixed(1)}" y2="${yTop.toFixed(1)}" stroke="${color}" stroke-width="1.2" opacity="0.5" />`;
      errorBarsSvg += `<line x1="${(cx - 3).toFixed(1)}" x2="${(cx + 3).toFixed(1)}" y1="${yBot.toFixed(1)}" y2="${yBot.toFixed(1)}" stroke="${color}" stroke-width="1.2" opacity="0.5" />`;

      if (conn.show) {
        connectorsSvg += `<line class="pareto-label-connector" data-key="${esc(key)}" x1="${conn.x1.toFixed(1)}" y1="${conn.y1.toFixed(1)}" x2="${conn.x2.toFixed(1)}" y2="${conn.y2.toFixed(1)}" stroke="${color}" stroke-width="1.1" stroke-dasharray="2.5,2.5" opacity="0.55" />`;
      }

      if (isHi) {
        markersSvg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${(r + 5).toFixed(1)}" fill="${color}" opacity="0.22" stroke="${color}" stroke-width="1" stroke-opacity="0.55" />`;
      }

      if (isDm) {
        markersSvg += `<polygon class="pareto-node" data-key="${esc(key)}" points="${cx.toFixed(1)},${(cy - r).toFixed(1)} ${(cx + r).toFixed(1)},${cy.toFixed(1)} ${cx.toFixed(1)},${(cy + r).toFixed(1)} ${(cx - r).toFixed(1)},${cy.toFixed(1)}" fill="${color}" stroke="var(--bg)" stroke-width="1.8" style="cursor:pointer;" />`;
      } else {
        markersSvg += `<circle class="pareto-node" data-key="${esc(key)}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r.toFixed(1)}" fill="${color}" stroke="var(--bg)" stroke-width="1.8" style="cursor:pointer;" />`;
      }

      labelsSvg += `<text class="pareto-label-title" data-key="${esc(key)}" x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" font-family="var(--mono)" font-size="11.5" font-weight="600" fill="#ffffff">${esc(titleText)}</text>`;
      labelsSvg += `<text class="pareto-label-sub" data-key="${esc(key)}" x="${lx.toFixed(1)}" y="${subY.toFixed(1)}" text-anchor="${anchor}" font-family="var(--mono)" font-size="10.5" fill="var(--muted)">${esc(subMeta)}</text>`;
    }

    svg += `<g class="pareto-errorbars">${errorBarsSvg}</g>`;
    svg += `<g class="pareto-connectors">${connectorsSvg}</g>`;
    svg += `<g class="pareto-markers">${markersSvg}</g>`;
    svg += `<g class="pareto-labels">${labelsSvg}</g>`;
    svg += `</svg>`;

    if (isEmpty) {
      const isDmProbe = (state.protocol === "dm_fullctx" || state.protocol === "dm") && state.xAxis === "probe";
      const emptyTitle = isDmProbe
        ? t("home.pareto.emptyDmProbeTitle", zh ? "一手文档占比不适用于全量披露模式" : "Primary-doc % does not apply to Full-Context mode")
        : t("home.pareto.emptyGenericTitle", zh ? "当前视图无可绘制模型" : "No models plotted for this view");
      const emptyBody = isDmProbe
        ? t("home.pareto.emptyDmProbeBody", zh ? "全量披露决策型模型在每期直接接收全部披露信息，不执行限额查档。" : "Full-context Decision Models receive all disclosures inline and perform 0 budgeted checks.")
        : t("home.pareto.emptyGenericBody", zh ? "当前协议、子集与横轴指标组合下暂无可绘制的模型数据。" : "No models match the active protocol, split, and X-axis metric.");
      const hasActiveFilters = Boolean(state.search.trim() || state.family || state.reasoning !== "all");
      const btnTrapsel = state.xAxis !== "trapsel" && !hasActiveFilters
        ? `<button type="button" class="btn btn-sm pareto-empty-btn-primary" data-empty-action="trapsel">${esc(t("home.pareto.emptyActionTrapsel", zh ? "切换至备份签约选择性" : "Switch to Backup selectivity"))}</button>`
        : "";
      const btnReset = hasActiveFilters
        ? `<button type="button" class="btn btn-sm pareto-empty-btn-primary" data-empty-action="reset-filters">${esc(t("lb.filter.reset", zh ? "重置筛选" : "Reset filters"))}</button>`
        : "";
      const btnAll = state.protocol !== "all"
        ? `<button type="button" class="btn btn-sm" data-empty-action="all">${esc(t("home.pareto.emptyActionAll", zh ? "显示全部协议" : "Show All Protocols"))}</button>`
        : "";
      const actionsHtml = (btnReset || btnTrapsel || btnAll)
        ? `<div class="pareto-empty-actions">${btnReset}${btnTrapsel}${btnAll}</div>`
        : "";

      host.innerHTML = `${svg}<div class="pareto-empty-overlay" role="status" aria-live="polite"><div class="pareto-empty-card"><h3 class="pareto-empty-title">${esc(emptyTitle)}</h3><p class="pareto-empty-desc">${esc(emptyBody)}</p>${actionsHtml}</div></div>`;

      const resetFiltersBtn = host.querySelector('[data-empty-action="reset-filters"]');
      if (resetFiltersBtn) {
        resetFiltersBtn.addEventListener("click", () => {
          resetFilters();
        });
      }
      const switchTrapselBtn = host.querySelector('[data-empty-action="trapsel"]');
      if (switchTrapselBtn) {
        switchTrapselBtn.addEventListener("click", () => {
          if (xaxisControl) {
            xaxisControl.setActive("trapsel");
          } else {
            state.xAxis = "trapsel";
            syncUrlState();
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
            state.expandedKeys.clear();
            state.highlightedKey = null;
            syncUrlState();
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
        const probeTxt = m.is_full_context
          ? (zh ? "全量披露" : "Full-Ctx")
          : Number.isFinite(s.underlying_probe_pct)
          ? `${s.underlying_probe_pct}%`
          : "—";
        const seTxt = Number.isFinite(s.se) ? ` ± ${s.se.toFixed(0)}k` : "";
        const trapTxt = Number.isFinite(s.trap_sel_plain)
          ? `${s.trap_sel_plain >= 0 ? "+" : ""}${s.trap_sel_plain.toFixed(1)}pp`
          : "—";
        const recallTxt = Number.isFinite(s.active_recall) ? `${s.active_recall}%` : "—";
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
            <span class="tt-k">${zh ? `净收益 (n=${s.n_items})` : `Net Gain (n=${s.n_items})`}</span><span class="tt-v ${fmtValClass(s.delta_v)}">${fmtMoneyK(s.delta_v)}${seTxt}</span>
            <span class="tt-k">${zh ? "备份签约选择性" : "Backup Selectivity"}</span><span class="tt-v">${trapTxt}</span>
            <span class="tt-k">${zh ? "主动止损率" : "Loss-Cut Rate"}</span><span class="tt-v">${recallTxt} (${s.early_exits ?? "—"} / ${s.mitigate_active ?? "—"})</span>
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
        if (state.expandedKeys.has(key)) {
          state.expandedKeys.delete(key);
          state.highlightedKey = null;
        } else {
          state.expandedKeys.add(key);
          state.highlightedKey = key;
        }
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
    if (key === "underlying_probe_pct") {
      return m.is_full_context || !Number.isFinite(s.underlying_probe_pct) ? -1 : s.underlying_probe_pct;
    }
    if (key === "pct_bal_ref") {
      return Number.isFinite(m.pct_bal_ref) ? m.pct_bal_ref : -999;
    }
    if (key === "run_cost_usd") {
      const c = normalizeCost(m);
      return c ? c.usd : null;
    }
    if (key === "total_tokens_m") return toFiniteNumber(m.total_tokens_m);
    if (key === "cache_hit_pct") return toFiniteNumber(m.cache_hit_pct);
    return m[key] ?? 0;
  }

  function getTableColumns(zh) {
    const splitNetLabel =
      state.split === "d2"
        ? (zh ? "1-Hop 净收益" : "1-Hop Net Gain")
        : state.split === "d3"
        ? (zh ? "2-Hop 净收益" : "2-Hop Net Gain")
        : state.split === "cold"
        ? (zh ? "冷接管净收益 (n=4)" : "Cold Net Gain (n=4)")
        : (zh ? "净收益" : "Net Gain");

    const baseCols = [
      { k: "compare", label: t("lb.compare.colAria", zh ? "对比" : "Compare"), align: "center", sortable: false },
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

    return state.showAdvanced ? [...baseCols, ...advCols] : baseCols;
  }

  function getSortedFilteredModels() {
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
    return { filteredModels, modelsSorted, rankOrder };
  }

  function toggleCompareModel(key) {
    const idx = state.compareKeys.indexOf(key);
    if (idx >= 0) {
      state.compareKeys.splice(idx, 1);
    } else if (state.compareKeys.length < MAX_COMPARE) {
      state.compareKeys.push(key);
    } else {
      return;
    }
    syncUrlState();
    renderTable();
    renderCompareDrawer();
  }

  function getSplitDisplayLabel(zh) {
    if (state.split === "d2") return t("home.split.d2", zh ? "一层穿透 (32)" : "1-Hop (32)");
    if (state.split === "d3") return t("home.split.d3", zh ? "两层穿透 (32)" : "2-Hop (32)");
    if (state.split === "cold") return t("home.split.cold", zh ? "冷接管 (4)" : "Cold Takeover (4)");
    return t("home.split.all", zh ? "全部 (64)" : "All (64)");
  }

  function renderCompareDrawer() {
    const drawer = document.getElementById("lb-compare-drawer");
    if (!drawer || !DATA) return;
    const zh = isZh();

    const byKey = new Map(getAllDatasetModels(DATA).map((m) => [m.key, m]));
    const selectedModels = state.compareKeys.map((k) => byKey.get(k)).filter(Boolean);

    if (selectedModels.length === 0) {
      drawer.hidden = true;
      drawer.innerHTML = "";
      if (document.body && document.body.classList) {
        document.body.classList.remove("has-compare-drawer");
      }
      return;
    }

    drawer.hidden = false;
    if (document.body && document.body.classList) {
      document.body.classList.add("has-compare-drawer");
    }

    const splitLabel = getSplitDisplayLabel(zh);
    const titleTpl =
      selectedModels.length === 1
        ? t("lb.compare.comparingOne", zh ? "已选 1 款模型 · {split}（最多选 4 款）" : "1 model selected · {split} (select up to 4)")
        : t("lb.compare.comparing", zh ? "正在对比 {count} 款模型 · {split}" : "Comparing {count} models · {split}");
    const titleTxt = titleTpl.replace("{count}", String(selectedModels.length)).replace("{split}", splitLabel);

    const selectedLlms = selectedModels.filter((m) => !m.is_decision_model);
    const replayLinkHtml =
      selectedLlms.length >= 2
        ? `<a class="btn btn-sm btn-primary lb-compare-replay-link" href="replays.html?left=${encodeURIComponent(selectedLlms[0].key)}&amp;right=${encodeURIComponent(selectedLlms[1].key)}">${esc(t("lb.compare.caseStudies", zh ? "在案例回放中对比 →" : "Compare in Case Studies →"))}</a>`
        : "";

    const lblNet = t("lb.compare.netGain", zh ? "净收益" : "Net Gain");
    const lblSel = t("lb.compare.selectivity", zh ? "备份选择性" : "Backup Selectivity");
    const lblLoss = t("lb.compare.lossCut", zh ? "主动止损率" : "Loss-Cut Rate");
    const lblCost = t("lb.compare.runCost", zh ? "运行成本" : "Run Cost");
    const lblPrim = t("lb.compare.primaryDoc", zh ? "一手文档" : "Primary-Doc");
    const removeTpl = t("lb.compare.remove", zh ? "移除 {model}" : "Remove {model} from comparison");

    const cardsHtml = selectedModels
      .map((m) => {
        const s = getSplit(m);
        const isDm = Boolean(m.is_decision_model);
        const color = safeColor(m.color);
        const netTxt = fmtMoneyK(s.delta_v);
        const selTxt = Number.isFinite(s.trap_sel_plain)
          ? `${s.trap_sel_plain >= 0 ? "+" : ""}${s.trap_sel_plain.toFixed(1)}pp`
          : "—";
        const lossTxt = Number.isFinite(s.active_recall) ? `${s.active_recall.toFixed(1)}%` : "—";
        const costTxt = fmtCost(normalizeCost(m));
        const primTxt = m.is_full_context
          ? (zh ? "全量披露" : "Full-Ctx")
          : Number.isFinite(s.underlying_probe_pct)
          ? `${s.underlying_probe_pct.toFixed(1)}%`
          : "—";
        const removeLabel = removeTpl.replace("{model}", m.label);

        return `<div class="lb-compare-card" data-compare-card="${esc(m.key)}">
          <div class="lb-compare-card-head">
            <span class="lb-compare-model">
              <span class="model-dot ${isDm ? "model-dot-diamond" : ""}" style="background:${color}"></span>
              <span class="lb-compare-name" title="${esc(m.label)}">${esc(m.label)}</span>
            </span>
            <button type="button" class="lb-compare-remove" data-compare-remove="${esc(m.key)}" aria-label="${esc(removeLabel)}" title="${esc(removeLabel)}">×</button>
          </div>
          <div class="lb-compare-metrics">
            <div class="lb-compare-metric">
              <span class="lb-compare-metric-k">${esc(lblNet)}</span>
              <span class="lb-compare-metric-v ${fmtValClass(s.delta_v)}">${esc(netTxt)}</span>
            </div>
            <div class="lb-compare-metric">
              <span class="lb-compare-metric-k">${esc(lblSel)}</span>
              <span class="lb-compare-metric-v">${esc(selTxt)}</span>
            </div>
            <div class="lb-compare-metric">
              <span class="lb-compare-metric-k">${esc(lblLoss)}</span>
              <span class="lb-compare-metric-v">${esc(lossTxt)}</span>
            </div>
            <div class="lb-compare-metric">
              <span class="lb-compare-metric-k">${esc(lblCost)}</span>
              <span class="lb-compare-metric-v">${esc(costTxt)}</span>
            </div>
            <div class="lb-compare-metric">
              <span class="lb-compare-metric-k">${esc(lblPrim)}</span>
              <span class="lb-compare-metric-v">${esc(primTxt)}</span>
            </div>
          </div>
        </div>`;
      })
      .join("");

    drawer.innerHTML = `<div class="lb-compare-inner">
      <div class="lb-compare-top">
        <div class="lb-compare-meta">
          <span class="lb-compare-title">${esc(titleTxt)}</span>
          <button type="button" class="lb-compare-clear" id="lb-compare-clear">${esc(t("lb.compare.clear", zh ? "清空" : "Clear"))}</button>
        </div>
        ${replayLinkHtml}
      </div>
      <div class="lb-compare-grid cols-${selectedModels.length}">
        ${cardsHtml}
      </div>
    </div>`;

    const clearBtn = drawer.querySelector("#lb-compare-clear");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        state.compareKeys = [];
        syncUrlState();
        renderTable();
        renderCompareDrawer();
      });
    }
    drawer.querySelectorAll("[data-compare-remove]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-compare-remove");
        if (key) toggleCompareModel(key);
      });
    });
  }

  function populateFamilyOptions() {
    const sel = document.getElementById("lb-family-select");
    if (!sel || !DATA) return;
    const zh = isZh();
    const families = getUniqueFamilies(DATA);
    const allLabel = t("lb.filter.allFamilies", zh ? "系列：全部系列" : "Family: All families");
    const optsHtml = [
      `<option value="">${esc(allLabel)}</option>`,
      ...families.map((f) => `<option value="${esc(f)}">${esc(f)}</option>`),
    ].join("");
    sel.innerHTML = optsHtml;
    sel.value = families.includes(state.family) ? state.family : "";
  }

  function syncControlsFromState() {
    if (protocolControl) protocolControl.setActive(state.protocol, { silent: true });
    if (splitControl) splitControl.setActive(state.split, { silent: true });
    if (xaxisControl) xaxisControl.setActive(state.xAxis, { silent: true });
    if (reasoningControl) reasoningControl.setActive(state.reasoning, { silent: true });

    const searchInput = document.getElementById("lb-search");
    if (searchInput && searchInput.value !== state.search) {
      searchInput.value = state.search;
    }
    const familySelect = document.getElementById("lb-family-select");
    if (familySelect && familySelect.value !== state.family) {
      familySelect.value = state.family;
    }
    const advCheck = document.getElementById("show-advanced");
    if (advCheck) {
      advCheck.checked = state.showAdvanced;
    }
  }

  function resetFilters() {
    state.search = "";
    state.family = "";
    state.reasoning = "all";
    state.protocol = "all";
    syncControlsFromState();
    syncUrlState();
    renderTable();
    renderPareto();
    syncCap3D();
    renderCompareDrawer();
  }

  function exportActiveCsv() {
    if (!DATA) return;
    const zh = isZh();
    const cols = getTableColumns(zh);
    const { modelsSorted, rankOrder } = getSortedFilteredModels();
    const csv = buildLeaderboardCsv(modelsSorted, rankOrder, cols, state.split, zh);
    const filename = `spof-bench-leaderboard-${state.protocol}-${state.split}.csv`;
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 0);
    if (typeof showToast === "function") {
      showToast(
        t("lb.filter.exportedCsv", zh ? "已导出 CSV（{count} 款模型）" : "Exported CSV ({count} models)").replace(
          "{count}",
          String(modelsSorted.length)
        )
      );
    }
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

    const cols = getTableColumns(zh);

    thead.innerHTML = `<tr>${cols
      .map((c) => {
        if (c.k === "compare") {
          return `<th scope="col" class="lb-compare-th"><span class="sr-only">${esc(c.label)}</span></th>`;
        }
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

    const { modelsSorted, rankOrder } = getSortedFilteredModels();
    const compareAtMax = state.compareKeys.length >= MAX_COMPARE;
    const compareSelectTpl = t("lb.compare.selectModel", zh ? "对比 {model}" : "Compare {model}");
    const compareMaxHint = t("lb.compare.maxHint", zh ? "最多同时对比 4 款模型" : "Up to 4 models can be compared at once");

    let html = "";
    if (modelsSorted.length === 0) {
      html = `<tr class="lb-empty-row"><td colspan="${cols.length}">
        <div class="lb-empty-box">
          <span>${esc(t("lb.filter.noMatches", zh ? "当前搜索与筛选条件下无匹配模型。" : "No models match the active search and filters."))}</span>
          <button type="button" class="btn btn-sm" id="lb-empty-reset">${esc(t("lb.filter.reset", zh ? "重置筛选" : "Reset filters"))}</button>
        </div>
      </td></tr>`;
    }
    for (const m of modelsSorted) {
      const s = getSplit(m);
      const rk = rankOrder.indexOf(m.key) + 1;
      const isOpen = state.expandedKeys.has(m.key);
      const isCompared = state.compareKeys.includes(m.key);
      const isCompareDisabled = !isCompared && compareAtMax;
      const compareAria = compareSelectTpl.replace("{model}", m.label);
      const tag = zh ? m.profile_tag_zh : m.profile_tag;
      const sumTxt = zh ? (m.summary_zh || m.summary) : m.summary;
      const pVal = s.delta_v;
      const seTxt = Number.isFinite(s.se) ? `<span class="se-muted">±${s.se.toFixed(0)}k</span>` : "";

      const isDm = Boolean(m.is_decision_model);
      const editionBadgeHtml = isDm
        ? `<span class="edition-pill">${esc(zh ? (m.edition_badge_zh || "决策型模型") : (m.edition_badge || "Decision Model"))}</span>`
        : "";
      const probeCellHtml = m.is_full_context
        ? `<td class="num" style="color:var(--muted);">${zh ? "全量披露" : "Full-Ctx"}</td>`
        : Number.isFinite(s.underlying_probe_pct)
        ? `<td class="num" style="font-weight:600;color:#ffffff;">${s.underlying_probe_pct.toFixed(1)}%</td>`
        : `<td class="num" style="color:var(--muted);">—</td>`;
      const pctBalRefTxt = Number.isFinite(m.pct_bal_ref) ? `${m.pct_bal_ref.toFixed(1)}%` : "—";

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
           <td class="num">${s.early_exits ?? "—"} / ${s.mitigate_active ?? "—"}</td>
           ${probeCellHtml}
           <td class="num">${pctBalRefTxt}</td>
           <td class="num">${esc(fmtTokens(m.total_tokens_m))}</td>
           <td class="num ${cacheCls}">${esc(fmtCacheHit(m.cache_hit_pct))}</td>`
        : "";

      const color = safeColor(m.color);
      const trapCellTxt = Number.isFinite(s.trap_sel_plain)
        ? `${s.trap_sel_plain >= 0 ? "+" : ""}${s.trap_sel_plain.toFixed(1)}pp`
        : "—";
      const recallCellTxt = Number.isFinite(s.active_recall) ? `${s.active_recall.toFixed(1)}%` : "—";
      const recallBarW = Number.isFinite(s.active_recall) ? Math.min(100, s.active_recall * 2) : 0;
      const rowClasses = ["lb-row", isOpen ? "selected-row" : "", isCompared ? "compared-row" : ""]
        .filter(Boolean)
        .join(" ");
      html += `<tr class="${rowClasses}" data-model-row="${esc(m.key)}">
        <td class="lb-compare-cell">
          <input
            type="checkbox"
            class="lb-compare-cb"
            data-compare-key="${esc(m.key)}"
            aria-label="${esc(compareAria)}"
            ${isCompared ? "checked" : ""}
            ${isCompareDisabled ? `disabled title="${esc(compareMaxHint)}"` : ""}
          />
        </td>
        <td class="left"><span class="rank-badge rank-${rk}">${rk}</span></td>
        <td class="left">
          <div class="model-cell">
            <span class="model-dot ${isDm ? "model-dot-diamond" : ""}" style="background:${color}"></span>
            <div>
              <span class="model-name">${esc(m.label)}${editionBadgeHtml}</span>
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
        <td class="num">${trapCellTxt}</td>
        <td class="num">
          <span class="mini-bar-wrap">
            <span class="mini-bar"><span style="width:${recallBarW}%;background:${color};"></span></span>
            ${recallCellTxt}
          </span>
        </td>
        ${costCellHtml}
        ${advCells}
      </tr>`;

      if (isOpen) {
        const leftAllocHtml = m.is_full_context
          ? `<div class="mono" style="font-size:11.5px;font-weight:600;color:#ffffff;">${zh ? "评测协议（全量披露对照）" : "Protocol (Full-Context Reference)"}</div>
             <p style="margin:6px 0 0;font-size:12.5px;color:var(--muted);">
               ${zh
                 ? `全量披露闭合决策对照模式：当期所有供应商与中转披露一次性输入，0 次查档、零思维链，用于量化决策型模型的信息红利（64 局估算成本约 $${(Number.isFinite(m.est_usd) ? m.est_usd : 0.23).toFixed(2)}）。`
                 : `Full-context upper-bound reference: all period vendor and relay disclosures are provided inline with 0 checks and zero chain of thought, quantifying full-context information rent (~$${(Number.isFinite(m.est_usd) ? m.est_usd : 0.23).toFixed(2)} across 64 games).`}
             </p>`
          : (() => {
              const hasProbeBreakdown =
                Number.isFinite(s.underlying_probe_pct) &&
                Number.isFinite(s.vendor_probe_pct) &&
                Number.isFinite(s.relay_probe_pct) &&
                Number.isFinite(s.memo_probe_pct);
              if (!hasProbeBreakdown) {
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

        const exitPrecTxt = Number.isFinite(m.early_exit_precision) && Number.isFinite(m.early_exits_degraded)
          ? `${m.early_exit_precision}% (${m.early_exits_degraded}/${m.early_exits})`
          : (m.early_exits === 0 ? "0" : "—");
        const mitPrecTxt = Number.isFinite(m.mitigate_precision) && Number.isFinite(m.mitigate_active_degraded)
          ? `${m.mitigate_precision}% (${m.mitigate_active_degraded}/${m.mitigate_active})`
          : (m.mitigate_active === 0 ? "0" : "—");
        const dmPrecTxt = Number.isFinite(m.active_precision) && Number.isFinite(m.active_deg_handled)
          ? `${m.active_precision}% (${m.active_deg_handled}/${(m.early_exits || 0) + (m.mitigate_active || 0)})`
          : "—";

        const precisionBoxHtml = isDm
          ? `${zh ? "综合止损精度" : "Combined"}: ${dmPrecTxt}<br/>
             ${zh ? "退单 / 补备份" : "Exit / Backup"}: ${m.early_exits ?? "—"} / ${m.mitigate_active ?? "—"}`
          : `${zh ? "退单命中" : "Exits"}: ${exitPrecTxt}<br/>
             ${zh ? "补备份命中" : "Backups"}: ${mitPrecTxt}`;

        const reprobeTxt = Number.isFinite(m.d3_reprobe_pct) ? `${m.d3_reprobe_pct}%` : "—";
        const nbRevTxt = Number.isFinite(m.d3_nb_revision_pct) ? `${m.d3_nb_revision_pct}%` : "—";
        const fcValTxt = Number.isFinite(m.full_ctx_delta_v) ? fmtMoneyK(m.full_ctx_delta_v) : "—";
        const intValTxt = Number.isFinite(m.interactive_delta_v) ? fmtMoneyK(m.interactive_delta_v) : "—";
        const rentValTxt = Number.isFinite(m.info_rent_dv) ? fmtMoneyK(m.info_rent_dv) : "—";
        const secondBoxHtml = isDm
          ? (m.is_full_context
              ? `<div class="kpi-label">${zh ? "与交互式主榜对照" : "vs. Matched Interactive"}</div>
                 <div class="num" style="font-size:12px;font-weight:600;margin-top:3px;">
                   ${zh ? "交互式主榜" : "Interactive"}: ${intValTxt}<br/>
                   ${zh ? "全量信息红利" : "Info Rent"}: ${rentValTxt}
                 </div>`
              : `<div class="kpi-label">${zh ? "信息红利对照（全量 vs 交互）" : "Info Rent (Full-Ctx vs. Inter.)"}</div>
                 <div class="num" style="font-size:12px;font-weight:600;margin-top:3px;">
                   ${zh ? "全量对照" : "Full-Ctx"}: ${fcValTxt}<br/>
                   ${zh ? "信息红利" : "Info Rent"}: ${rentValTxt}
                 </div>`)
          : `<div class="kpi-label">${zh ? "隐蔽迁移复查 (2-Hop)" : "Silent Switch Checks (2-Hop)"}</div>
             <div class="num" style="font-size:12px;font-weight:600;margin-top:3px;">
               ${zh ? "复查率" : "Re-Checked"}: ${reprobeTxt}<br/>
               ${zh ? "笔记更新" : "Notes Updated"}: ${nbRevTxt}
             </div>`;

        const ctaHtml = isDm
          ? `<a class="btn btn-sm btn-primary" href="submit.html#decision-model">${zh ? "运行决策型模型协议 →" : "Run Decision Model Protocol →"}</a>`
          : `<a class="btn btn-sm btn-primary" href="replays.html?left=${encodeURIComponent(m.key)}">${zh ? `查看 ${esc(m.label)} 案例回放 →` : `Inspect ${esc(m.label)} Case Studies →`}</a>`;

        const probesUsedTxt = Number.isFinite(m.probes_used) ? m.probes_used.toLocaleString() : "—";
        const fakeDualTxt = Number.isFinite(s.fake_dual_plain) ? `${s.fake_dual_plain}%` : "—";
        const trueDualTxt = Number.isFinite(s.true_dual_accept) ? `${s.true_dual_accept}%` : "—";
        const nativeRmbNoteHtml =
          costInfo && costInfo.converted
            ? `<span class="cost-native-note">${esc(
                t("lb.drawer.nativeRmb", "(¥{rmb} native)").replace("{rmb}", costInfo.nativeRmb.toFixed(2))
              )}</span>`
            : "";

        html += `<tr class="dna-row"><td colspan="${cols.length}">
          <div class="dna-box">
            <div>
              <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;flex-wrap:wrap;">
                <span class="pill" style="border-color:${color};color:${color};">${esc(tag)}</span>
                <span class="mono" style="font-size:11.5px;color:var(--muted);">${m.is_full_context ? (zh ? "全量披露 · 0 次查档" : "Full-Ctx · 0 checks") : `${probesUsedTxt} ${zh ? "次总查档" : "total checks"}`} · ${zh ? "被拒调用" : "invalid"} ${m.rejected_calls ?? "—"}</span>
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
                  ${zh ? "假备份裸签" : "Fake Signed"}: ${fakeDualTxt}<br/>
                  ${zh ? "真备份签下" : "Real Signed"}: ${trueDualTxt}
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
    if (window.SPOF && typeof window.SPOF.syncScrollableRegions === "function") {
      window.SPOF.syncScrollableRegions(thead.closest ? thead.closest(".table-scroll") || document : document);
    }

    thead.querySelectorAll("button.sort-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.getAttribute("data-sort");
        if (state.sortKey === k) {
          state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
        } else {
          state.sortKey = k;
          state.sortDir = "desc";
        }
        syncUrlState();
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
    tbody.querySelectorAll("#lb-empty-reset").forEach((btn) => {
      btn.addEventListener("click", () => resetFilters());
    });
    tbody.querySelectorAll(".lb-compare-cell").forEach((cell) => {
      cell.addEventListener("click", (e) => {
        e.stopPropagation();
      });
    });
    tbody.querySelectorAll("input.lb-compare-cb").forEach((cb) => {
      cb.addEventListener("click", (e) => {
        e.stopPropagation();
      });
      cb.addEventListener("change", (e) => {
        e.stopPropagation();
        const key = cb.getAttribute("data-compare-key");
        if (key) toggleCompareModel(key);
      });
    });
    tbody.querySelectorAll("tr[data-model-row]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const k = tr.getAttribute("data-model-row");
        if (state.expandedKeys.has(k)) {
          state.expandedKeys.delete(k);
          state.highlightedKey = null;
        } else {
          state.expandedKeys.add(k);
          state.highlightedKey = k;
        }
        renderTable();
        renderPareto();
        syncCap3D();
      });
    });
  }

  let controlsBound = false;

  function syncProtocolTabs() {
    if (!DATA || !Array.isArray(DATA.v07_models)) return;
    const allCount = DATA.v07_models.length;
    const dmCount = DATA.v07_models.filter((m) => Boolean(m.is_decision_model)).length;
    const llmCount = allCount - dmCount;
    const fullctxCount = Array.isArray(DATA.v07_fullctx_models)
      ? DATA.v07_fullctx_models.length
      : 0;
    const zh = isZh();
    const labels = {
      all: t(
        "home.proto.allTpl",
        zh ? "全部 · 同口径限额 ({n})" : "All · Matched Budget ({n})"
      ).replace(/\{n\}/g, String(allCount)),
      llm: t(
        "home.proto.llmTpl",
        zh ? "工具调用大模型 ({n})" : "Tool-Calling LLMs ({n})"
      ).replace(/\{n\}/g, String(llmCount)),
      dm: t(
        "home.proto.dmTpl",
        zh ? "决策型模型 · 交互查档 ({n})" : "Decision Models · Interactive ({n})"
      ).replace(/\{n\}/g, String(dmCount)),
      dm_fullctx: t(
        "home.proto.dmFullctxTpl",
        zh ? "决策型模型 · 全量对照 ({n})" : "Decision Models · Full-Ctx ({n})"
      ).replace(/\{n\}/g, String(fullctxCount)),
    };
    const root = document.getElementById("protocol-tabs");
    if (root) {
      root.querySelectorAll("button[data-protocol]").forEach((btn) => {
        const key = btn.getAttribute("data-protocol");
        if (key && Object.prototype.hasOwnProperty.call(labels, key)) {
          btn.textContent = labels[key];
        }
      });
    }
    const noticeEl = document.querySelector('[data-i18n-html="home.proto.notice"]');
    if (noticeEl) {
      const noticeTpl = t(
        "home.proto.noticeTpl",
        zh
          ? "<strong>统一同口径协议：</strong>主榜全部 {all} 款模型（{llm} 款工具调用大模型与 {dm} 款 <span class=\"edition-pill\">决策型模型</span>）均在完全一致的每期 4–5 次查档预算下完成评测（决策型模型全程无思维链）。点击上方 <strong>决策型模型 · 全量对照 ({fullctx})</strong> 可查看零查档全量披露上界及各模型的信息红利。"
          : "<strong>Unified matched-budget protocol:</strong> All {all} primary leaderboard models ({llm} tool-calling LLMs and {dm} <span class=\"edition-pill\">Decision Model</span> entries) operate under the identical 4–5 checks/round inspection budget with zero chain of thought for decision models. Switch to <strong>Decision Models · Full-Ctx ({fullctx})</strong> above to inspect zero-check full-context upper bounds and information rent."
      );
      noticeEl.innerHTML = noticeTpl
        .replace(/\{all\}/g, String(allCount))
        .replace(/\{llm\}/g, String(llmCount))
        .replace(/\{dm\}/g, String(dmCount))
        .replace(/\{fullctx\}/g, String(fullctxCount));
    }
  }

  function bindControlsOnce() {
    if (controlsBound) return;
    controlsBound = true;

    xaxisControl = initSegmentedControl("#xaxis-tabs", {
      valueAttr: "data-xaxis",
      initialValue: state.xAxis,
      onChange: (val) => {
        state.xAxis = val;
        syncUrlState();
        renderPareto();
      },
    });

    splitControl = initSegmentedControl("#split-tabs", {
      valueAttr: "data-split",
      initialValue: state.split,
      onChange: (val) => {
        state.split = val;
        syncUrlState();
        renderTable();
        renderPareto();
        syncCap3D();
        renderCompareDrawer();
      },
    });

    protocolControl = initSegmentedControl("#protocol-tabs", {
      valueAttr: "data-protocol",
      initialValue: state.protocol,
      onChange: (val) => {
        state.protocol = val;
        state.expandedKeys.clear();
        state.highlightedKey = null;
        syncUrlState();
        renderTable();
        renderPareto();
        syncCap3D();
      },
    });

    reasoningControl = initSegmentedControl("#reasoning-tabs", {
      valueAttr: "data-reasoning",
      initialValue: state.reasoning,
      onChange: (val) => {
        state.reasoning = val;
        syncUrlState();
        renderTable();
        renderPareto();
        syncCap3D();
      },
    });

    const searchInput = document.getElementById("lb-search");
    if (searchInput) {
      searchInput.value = state.search;
      searchInput.addEventListener("input", () => {
        state.search = searchInput.value;
        syncUrlState();
        renderTable();
        renderPareto();
        syncCap3D();
      });
    }

    const familySelect = document.getElementById("lb-family-select");
    if (familySelect) {
      familySelect.value = state.family;
      familySelect.addEventListener("change", () => {
        state.family = familySelect.value;
        syncUrlState();
        renderTable();
        renderPareto();
        syncCap3D();
      });
    }

    const copyLinkBtn = document.getElementById("lb-copy-link");
    if (copyLinkBtn) {
      copyLinkBtn.addEventListener("click", () => {
        syncUrlState();
        const url = typeof window !== "undefined" && window.location ? window.location.href : "";
        if (url && typeof copyText === "function") {
          copyText(url, t("lb.filter.copiedLink", isZh() ? "已复制榜单链接" : "Leaderboard link copied"));
        }
      });
    }

    const exportCsvBtn = document.getElementById("lb-export-csv");
    if (exportCsvBtn) {
      exportCsvBtn.addEventListener("click", () => {
        exportActiveCsv();
      });
    }

    const advCheck = document.getElementById("show-advanced");
    if (advCheck) {
      advCheck.checked = state.showAdvanced;
      advCheck.addEventListener("change", () => {
        state.showAdvanced = advCheck.checked;
        if (!state.showAdvanced && ADV_SORT_KEYS.has(state.sortKey)) {
          state.sortKey = "delta_v";
          state.sortDir = "desc";
        }
        syncUrlState();
        renderTable();
      });
    }

    window.addEventListener("popstate", () => {
      if (!DATA) return;
      hydrateStateFromUrl();
      syncControlsFromState();
      renderTable();
      renderPareto();
      syncCap3D();
      renderCompareDrawer();
    });

    window.addEventListener("spof:langchange", () => {
      if (!DATA) return;
      syncProtocolTabs();
      populateFamilyOptions();
      renderPareto();
      renderTable();
      syncCap3D();
      renderCompareDrawer();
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
        syncProtocolTabs();
        populateFamilyOptions();
        hydrateStateFromUrl();
        bindControlsOnce();
        syncControlsFromState();
        renderPareto();
        renderTable();
        syncCap3D();
        renderCompareDrawer();
      },
    });
    return loader.run();
  }

  window.SPOF_LEADERBOARD_UTILS = {
    RMB_PER_USD,
    MAX_COMPARE,
    LABEL_BOX_H,
    LABEL_TITLE_OFFSET_Y,
    MARKER_OBSTACLE_PAD,
    niceBounds,
    niceLogBounds,
    normalizeCost,
    fmtCost,
    fmtCostTitle,
    fmtTokens,
    fmtCacheHit,
    shortChartLabel,
    estimateLabelWidth,
    computeMarkerRadius,
    placeParetoLabels,
    getUniqueFamilies,
    filterModels,
    parseUrlState,
    serializeUrlState,
    csvEscape,
    buildLeaderboardCsv,
  };

  document.addEventListener("DOMContentLoaded", () => {
    initHeroXrayShutter();
    if (document.getElementById("pareto-chart-container")) {
      init();
    }
  });
})();
