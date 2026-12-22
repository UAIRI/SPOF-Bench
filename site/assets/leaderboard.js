/* Capability-First Leaderboard (Per-Split Filtering + Dynamic Scatter Domains + Formal Reference Policies) */
(function () {
  const { esc, safeColor, fmtSigned, fmtValClass, loadJSON, withDataLoader, initSegmentedControl, announceLive } = window.SPOF;
  const isZh = () => window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh";
  const t = (key, fallback) =>
    window.SPOF_I18N && typeof window.SPOF_I18N.t === "function" ? window.SPOF_I18N.t(key, fallback) : fallback;
  function announceLeaderboard(msg) {
    if (typeof announceLive === "function") {
      announceLive("lb-live-status", msg);
    }
  }

  // Fixed FX conversion constant used to normalize RMB-denominated runs into USD
  const RMB_PER_USD = 7.25;

  // All 23 verified primary model keys with multi-round replay traces in site/data/replays/
  const REPLAY_MODEL_KEYS = new Set([
    "gemini-4-neon",
    "claude-opus-5.5",
    "qwen4-max",
    "pplx-decider-v1.2-dm",
    "clef-2-dm",
    "deepseek-v4.1-flash-isoquant",
    "meta-muse-ember-1.1",
    "deepseek-v4.1-flash-1214",
    "gpt-6.3-astra",
    "drex-max-v2-dm",
    "glm-5.4",
    "drex-max-finance-dm",
    "liquid-d1.3-ultra-dm",
    "gemini-decision-2-dm",
    "qwen4-35b-a3b",
    "clef-flash-dm",
    "qwen-max",
    "nemotron-3-ultra-550b-a55b",
    "gemini-decision-1-dm",
    "jev-1.14.0-dm",
    "jev-1.13.0-dm",
    "ms-decision-1.1-dm",
    "gpt-6-luna-decisions-dm",
  ]);

  // Authentic dark-mode-native inline SVG brand marks (24x24 viewBox, zero duplicate <defs> IDs)
  const PROVIDER_BRANDS = {
    google: {
      id: "google",
      name: "Google",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" aria-hidden="true"><path d="M12 2.4C12.95 7.45 16.55 11.05 21.6 12C16.55 12.95 12.95 16.55 12 21.6C11.05 16.55 7.45 12.95 2.4 12C7.45 11.05 11.05 7.45 12 2.4Z" fill="#4285F4"/><path d="M12 2.4C12.95 7.45 16.55 11.05 21.6 12C16.55 12.95 12.95 16.55 12 21.6V2.4Z" fill="#A855F7" fill-opacity="0.58"/><path d="M12 12H21.6C16.55 12.95 12.95 16.55 12 21.6V12Z" fill="#EC4899" fill-opacity="0.45"/></svg>`,
    },
    anthropic: {
      id: "anthropic",
      name: "Anthropic",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" aria-hidden="true"><path d="M13.85 5H16.4L21.2 19H18.55L13.85 5Z" fill="#F5F0E8"/><path d="M8.6 5H11.2L16.05 19H13.4L12.32 15.65H7.45L6.35 19H3.75L8.6 5ZM11.55 13.3L9.88 8.05L8.2 13.3H11.55Z" fill="#F5F0E8"/></svg>`,
    },
    qwen: {
      id: "qwen",
      name: "Alibaba Qwen",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" aria-hidden="true"><path d="M12 2.5L15.1 6.3L20 5.9L18.4 10.6L21.4 14.5L16.7 16L15.1 20.6L11.2 17.6L6.6 19.3L7.1 14.4L3.2 11.4L7.7 9.4L8.2 4.5L12 2.5Z" fill="#615CED"/><path d="M12 7.2L15.8 9.4V14.2L12 16.4L8.2 14.2V9.4L12 7.2Z" fill="#14161C"/><circle cx="12" cy="11.8" r="2.1" fill="#A5B4FC"/></svg>`,
    },
    perplexity: {
      id: "perplexity",
      name: "Perplexity",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="#20B8CD" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3V21"/><path d="M5.5 7.5L12 11.5L18.5 7.5"/><path d="M5.5 16.5L12 12.5L18.5 16.5"/><path d="M5.5 7.5V16.5"/><path d="M18.5 7.5V16.5"/><path d="M7.5 4.2L12 8.2L16.5 4.2"/><path d="M7.5 19.8L12 15.8L16.5 19.8"/></svg>`,
    },
    cloudflare: {
      id: "cloudflare",
      name: "Cloudflare",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" aria-hidden="true"><path d="M16.9 16.5H6.6C4.85 16.5 3.5 15.2 3.5 13.55C3.5 12.1 4.55 10.88 5.95 10.65C6.32 8.25 8.4 6.5 10.9 6.5C13.18 6.5 15.1 8.02 15.72 10.12C16.1 9.96 16.52 9.88 16.95 9.88C18.78 9.88 20.25 11.35 20.25 13.18C20.25 15.02 18.75 16.5 16.9 16.5Z" fill="#F38020"/><path d="M17.2 16.5H20.6C21.35 16.5 21.9 15.85 21.8 15.1C21.65 13.92 20.68 13.05 19.48 13.05C18.92 13.05 18.42 13.25 18.02 13.58L17.2 16.5Z" fill="#FAAE40"/></svg>`,
    },
    deepseek: {
      id: "deepseek",
      name: "DeepSeek",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" aria-hidden="true"><path d="M19.8 8.3C18.9 7.6 17.6 8.1 16.9 9.1C16.4 9.8 16.1 10.7 15.4 11.2C14.7 11.7 13.7 11.3 13 10.5C11.9 9.2 10.3 8.4 8.5 8.4C5.4 8.4 3 10.8 3 13.8C3 16.8 5.5 19 8.9 19C12.5 19 15.3 16.9 16.8 13.7C17.4 12.4 18.1 11.6 19.3 11.2C20.4 10.8 20.8 9.1 19.8 8.3Z" fill="#4D6BFE"/><path d="M15.4 7.5C15.9 6.1 17.4 5.2 18.8 5.7C18.2 6.8 17.3 7.6 16.2 8.1L15.4 7.5Z" fill="#7C9BFF"/><circle cx="7.4" cy="13.2" r="1.15" fill="#F8FAFC"/></svg>`,
    },
    meta: {
      id: "meta",
      name: "Meta",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="#0081FB" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4.2 15.3C3.1 13.7 3.3 10.1 5.1 8.1C6.5 6.6 8.3 6.7 9.9 8.7L14.1 14.3C15.6 16.3 17.5 16.6 19 15.1C20.8 13.3 20.9 9.6 19.3 8C17.8 6.5 15.8 6.9 14.2 9L9.8 14.8C8.3 16.7 5.7 17.2 4.2 15.3Z"/></svg>`,
    },
    openai: {
      id: "openai",
      name: "OpenAI",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="16" height="16" fill="#F8FAFC" aria-hidden="true"><path d="M21.38 10.02A5.57 5.57 0 0 0 20.9 5.44A5.64 5.64 0 0 0 14.83 2.75A5.57 5.57 0 0 0 10.63 0.9C8.22 0.9 6.08 2.45 5.34 4.74A5.56 5.56 0 0 0 1.62 7.44A5.64 5.64 0 0 0 2.31 14.04A5.57 5.57 0 0 0 2.79 18.62A5.64 5.64 0 0 0 8.86 21.31A5.57 5.57 0 0 0 13.06 23.16C15.47 23.16 17.61 21.61 18.35 19.32A5.56 5.56 0 0 0 22.07 16.62A5.64 5.64 0 0 0 21.38 10.02ZM13.06 21.72C12.1 21.72 11.17 21.38 10.43 20.77L10.56 20.7L14.92 18.18C15.14 18.05 15.28 17.82 15.28 17.56V11.41L17.12 12.47C17.14 12.48 17.15 12.5 17.15 12.52V17.61C17.15 19.88 15.32 21.72 13.06 21.72ZM4.25 17.95C3.77 17.12 3.6 16.14 3.77 15.2L3.9 15.28L8.26 17.8C8.48 17.93 8.76 17.93 8.98 17.8L14.3 14.73V16.86C14.3 16.88 14.29 16.9 14.27 16.91L9.86 19.45C7.9 20.58 5.39 19.91 4.25 17.95ZM3.1 8.43C3.58 7.6 4.35 6.96 5.25 6.62V11.79C5.25 12.05 5.39 12.28 5.61 12.41L10.93 15.48L9.09 16.54C9.07 16.55 9.05 16.55 9.03 16.54L4.62 14C2.66 12.87 1.98 10.38 3.1 8.43ZM18.23 11.95L12.91 8.88L14.75 7.82C14.77 7.81 14.79 7.81 14.81 7.82L19.22 10.36C21.18 11.49 21.85 14 20.72 15.96C20.24 16.79 19.48 17.42 18.58 17.76V12.57C18.58 12.31 18.45 12.08 18.23 11.95ZM20.06 9.19L19.93 9.11L15.57 6.59C15.35 6.46 15.07 6.46 14.85 6.59L9.53 9.66V7.53C9.53 7.51 9.54 7.49 9.56 7.48L13.97 4.94C15.93 3.81 18.44 4.48 19.58 6.44C20.06 7.27 20.23 8.24 20.06 9.19ZM8.55 12.98L6.71 11.92C6.69 11.91 6.68 11.89 6.68 11.87V6.78C6.68 4.51 8.51 2.67 10.77 2.67C11.73 2.67 12.66 3.01 13.4 3.62L13.27 3.69L8.91 6.21C8.69 6.34 8.55 6.57 8.55 6.83V12.98ZM9.55 10.82L11.92 9.45L14.29 10.82V13.56L11.92 14.93L9.55 13.56V10.82Z"/></svg>`,
    },
    zhipu: {
      id: "zhipu",
      name: "Z.ai / Zhipu",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="15" height="15" fill="none" aria-hidden="true"><path d="M5.5 6.2H18.5V8.7L9.3 15.3H18.5V17.8H5.5V15.3L14.7 8.7H5.5V6.2Z" fill="#E2E8F0"/></svg>`,
    },
    nace: {
      id: "nace",
      name: "Nace.AI",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" aria-hidden="true"><path d="M12 2.8L20.4 12L12 21.2L3.6 12L12 2.8Z" stroke="#FACC15" stroke-width="1.8" fill="#FACC15" fill-opacity="0.16"/><path d="M9.6 8.6H12.3C14.1 8.6 15.3 9.9 15.3 12C15.3 14.1 14.1 15.4 12.3 15.4H9.6V8.6Z" stroke="#FACC15" stroke-width="1.6" stroke-linejoin="round"/></svg>`,
    },
    liquid: {
      id: "liquid",
      name: "Liquid AI",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" aria-hidden="true"><path d="M12 3C12 3 6.2 9.6 6.2 14.2C6.2 17.55 8.8 20.2 12 20.2C15.2 20.2 17.8 17.55 17.8 14.2C17.8 9.6 12 3 12 3Z" fill="#818CF8" fill-opacity="0.24" stroke="#818CF8" stroke-width="1.8"/><path d="M8.5 14.4C9.7 13.3 11.1 13.3 12.1 14.4C13.1 15.5 14.5 15.5 15.6 14.4" stroke="#C7D2FE" stroke-width="1.7" stroke-linecap="round"/></svg>`,
    },
    typesafe: {
      id: "typesafe",
      name: "TypeSafe",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" aria-hidden="true"><path d="M12 3L19.2 6.2V11.8C19.2 16.3 16.1 19.6 12 21C7.9 19.6 4.8 16.3 4.8 11.8V6.2L12 3Z" fill="#38BDF8" fill-opacity="0.18" stroke="#38BDF8" stroke-width="1.7" stroke-linejoin="round"/><path d="M8.8 9.2H15.2M12 9.2V15.6" stroke="#7DD3FC" stroke-width="1.9" stroke-linecap="round"/></svg>`,
    },
    microsoft: {
      id: "microsoft",
      name: "Microsoft",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="15" height="15" fill="none" aria-hidden="true"><rect x="3.5" y="3.5" width="7.7" height="7.7" rx="0.8" fill="#F25022"/><rect x="12.8" y="3.5" width="7.7" height="7.7" rx="0.8" fill="#7FBA00"/><rect x="3.5" y="12.8" width="7.7" height="7.7" rx="0.8" fill="#00A4EF"/><rect x="12.8" y="12.8" width="7.7" height="7.7" rx="0.8" fill="#FFB900"/></svg>`,
    },
    nvidia: {
      id: "nvidia",
      name: "NVIDIA",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" aria-hidden="true"><path d="M12 4.5C7.3 4.5 3.6 7.8 2.4 12C3.6 16.2 7.3 19.5 12 19.5C16.7 19.5 20.4 16.2 21.6 12C20.4 7.8 16.7 4.5 12 4.5Z" stroke="#76B900" stroke-width="1.8" fill="#76B900" fill-opacity="0.16"/><circle cx="12" cy="12" r="3.4" stroke="#76B900" stroke-width="1.8"/><circle cx="12" cy="12" r="1.3" fill="#A3E635"/></svg>`,
    },
  };

  function getProviderBrand(m) {
    const raw = `${(m && m.family) || ""} ${(m && m.key) || ""} ${(m && m.label) || ""}`.toLowerCase();
    if (raw.includes("google") || raw.includes("gemini")) return PROVIDER_BRANDS.google;
    if (raw.includes("anthropic") || raw.includes("claude")) return PROVIDER_BRANDS.anthropic;
    if (raw.includes("alibaba") || raw.includes("qwen")) return PROVIDER_BRANDS.qwen;
    if (raw.includes("perplexity") || raw.includes("pplx")) return PROVIDER_BRANDS.perplexity;
    if (raw.includes("cloudflare") || raw.includes("clef")) return PROVIDER_BRANDS.cloudflare;
    if (raw.includes("deepseek")) return PROVIDER_BRANDS.deepseek;
    if (raw.includes("meta") || raw.includes("muse") || raw.includes("llama")) return PROVIDER_BRANDS.meta;
    if (raw.includes("openai") || raw.includes("gpt")) return PROVIDER_BRANDS.openai;
    if (raw.includes("zhipu") || raw.includes("glm") || raw.includes("z.ai")) return PROVIDER_BRANDS.zhipu;
    if (raw.includes("nace") || raw.includes("drex")) return PROVIDER_BRANDS.nace;
    if (raw.includes("liquid")) return PROVIDER_BRANDS.liquid;
    if (raw.includes("typesafe") || raw.includes("jev")) return PROVIDER_BRANDS.typesafe;
    if (raw.includes("microsoft") || raw.includes("ms-decision")) return PROVIDER_BRANDS.microsoft;
    if (raw.includes("nvidia") || raw.includes("nemotron")) return PROVIDER_BRANDS.nvidia;
    const ch = ((m && (m.family || m.label)) || "M").trim().charAt(0).toUpperCase() || "M";
    const col = safeColor(m && m.color);
    return {
      id: "generic",
      name: (m && m.family) || "Model",
      tone: "dark",
      svg: `<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><text x="12" y="16" text-anchor="middle" font-family="var(--mono)" font-size="13" font-weight="700" fill="${col}">${esc(ch)}</text></svg>`,
    };
  }

  function renderProviderLogo(m, size) {
    const brand = getProviderBrand(m);
    const sizeCls = size === "sm" ? " provider-logo-sm" : "";
    const toneCls = brand.tone === "light" ? " provider-logo--light" : "";
    return `<span class="provider-logo provider-logo--${esc(brand.id)}${toneCls}${sizeCls}" title="${esc(brand.name)}" aria-hidden="true">${brand.svg}</span>`;
  }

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
    sortKey: "delta_v",
    sortDir: "desc",
    expandedKey: null,   // collapsed by default for fast table scanning
    highlightedKey: null,
  };

  function getFilteredModels() {
    if (!DATA) return [];
    if (state.protocol === "llm") return DATA.v07_models.filter((m) => !m.is_decision_model);
    if (state.protocol === "dm") return DATA.v07_models.filter((m) => Boolean(m.is_decision_model));
    if (state.protocol === "dm_fullctx") {
      return Array.isArray(DATA.v07_fullctx_models) ? DATA.v07_fullctx_models : [];
    }
    return DATA.v07_models;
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
      better: "high",
      quadEn: "Frontier · High selectivity & gain",
      quadZh: "前沿区 · 高甄别 × 高收益",
      fmt: (v) => `${v >= 0 ? "+" : ""}${Math.round(v)}pp`,
      getX: (m) => getSplit(m).trap_sel_plain ?? 0,
      minSpan: 18,
      padRatio: 0.14,
    },
    actrec: {
      label: "Loss-Cut Rate on Failing Active Contracts (%)",
      label_zh: "在手故障合同主动止损率 (%)",
      better: "high",
      quadEn: "Frontier · Strong loss cutting & gain",
      quadZh: "前沿区 · 强止损 × 高收益",
      fmt: (v) => `${Math.round(v)}%`,
      getX: (m) => getSplit(m).active_recall ?? 0,
      minSpan: 24,
      padRatio: 0.14,
      clampMin: 0,
      clampMax: 100,
    },
    probe: {
      label: "Primary-Doc Share of Checks (%)",
      label_zh: "一手文档核查占比 (%)",
      better: "high",
      quadEn: "Primary-filing frontier",
      quadZh: "一手查档密集前沿",
      fmt: (v) => `${Math.round(v)}%`,
      getX: (m) => getSplit(m).underlying_probe_pct ?? 0,
      minSpan: 35,
      padRatio: 0.1,
      clampMin: 0,
      clampMax: 100,
    },
    d3: {
      label: "2-Hop Multi-Relay Net Gain ($k)",
      label_zh: "两层穿透净收益 ($k)",
      better: "high",
      quadEn: "2-Hop resilience frontier",
      quadZh: "两层抗衰减前沿",
      fmt: (v) => (v > 0 ? `+$${Math.round(v)}k` : v < 0 ? `-$${Math.abs(Math.round(v))}k` : "$0"),
      getX: (m) => m.d3_delta_v,
      minSpan: 200,
      padRatio: 0.14,
    },
    cost: {
      labelKey: "lb.axis.cost",
      label: "Normalized Run Cost (USD, All 64, log scale)",
      label_zh: "折算运行成本（美元，全 64 局，对数坐标）",
      better: "low",
      quadEn: "Efficiency frontier · Low cost & high gain",
      quadZh: "前沿区 · 极低成本 × 高收益",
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
      better: "low",
      quadEn: "Token-efficiency frontier",
      quadZh: "低 Token 高效前沿",
      fmt: (v) => `${v}M`,
      getX: (m) => toFiniteNumber(m.total_tokens_m),
      minSpan: 10,
      padRatio: 0.12,
      clampMin: 0,
    },
  };

  let activeTipWrap = null;
  let tipCloseTimer = null;
  let paretoTipTimer = null;
  let paretoTipHovered = false;
  let paretoTipBound = false;
  let clearParetoFocusCb = null;

  function clearParetoTipTimer() {
    if (paretoTipTimer !== null) {
      clearTimeout(paretoTipTimer);
      paretoTipTimer = null;
    }
  }

  function hideParetoTooltip() {
    clearParetoTipTimer();
    paretoTipHovered = false;
    const tt = document.getElementById("pareto-tooltip");
    if (tt && tt.classList) {
      tt.classList.remove("visible");
      tt.classList.remove("is-pinned");
      if (tt.dataset) delete tt.dataset.pinnedKey;
    }
    if (typeof clearParetoFocusCb === "function") {
      clearParetoFocusCb();
    }
  }

  function scheduleParetoTipHide() {
    clearParetoTipTimer();
    paretoTipTimer = setTimeout(() => {
      paretoTipTimer = null;
      const tt = document.getElementById("pareto-tooltip");
      if (paretoTipHovered || (tt && tt.dataset && tt.dataset.pinnedKey)) return;
      if (tt && tt.classList) tt.classList.remove("visible");
      if (typeof clearParetoFocusCb === "function") {
        clearParetoFocusCb();
      }
    }, 160);
  }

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

  function initHeroXrayShutter() {
    const card = document.getElementById("hero-xray-card");
    const stage = document.getElementById("hero-shutter-stage");
    if (!card || !stage) return;
    let mode = "xray";
    const status = document.getElementById("xray-status-label");
    const veil = typeof stage.querySelector === "function" ? stage.querySelector(".shutter-veil") : null;
    const revealBtn = document.getElementById("hero-veil-reveal");

    function renderShutter({ shiftFocusToXray = false } = {}) {
      const tr = window.SPOF_I18N ? window.SPOF_I18N.t : (k, f) => f;
      const isPaper = mode === "paper";
      stage.classList.toggle("mode-paper", isPaper);
      if (veil) {
        const focusInsideVeil =
          typeof veil.contains === "function" &&
          document.activeElement &&
          veil.contains(document.activeElement);
        veil.inert = !isPaper;
        if (typeof veil.setAttribute === "function") {
          veil.setAttribute("aria-hidden", isPaper ? "false" : "true");
        }
        if (!isPaper && (shiftFocusToXray || focusInsideVeil)) {
          const xrayTab =
            typeof card.querySelector === "function" ? card.querySelector('[data-shutter="xray"]') : null;
          if (xrayTab && typeof xrayTab.focus === "function") {
            xrayTab.focus({ preventScroll: true });
          }
        }
      }
      if (isPaper) {
        if (status) status.textContent = tr("home.xray.statusPaper", "Unprobed offers");
      } else {
        if (status) status.textContent = tr("home.xray.statusXray", "Underlying dependency graph");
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
          shutterControl.setActive("xray", { silent: true });
        }
        mode = "xray";
        renderShutter({ shiftFocusToXray: true });
      });
    }
    window.addEventListener("spof:langchange", () => renderShutter());
    renderShutter();
  }

  function scoreBarPct(val) {
    const clamped = Math.max(-450, Math.min(750, Number(val) || 0));
    return Math.round(((clamped + 450) / 1200) * 100);
  }

  function getRefValue(baselineObj) {
    if (!baselineObj) return null;
    if (state.split === "d2") return baselineObj.d2_delta_v ?? null;
    if (state.split === "d3") return baselineObj.d3_delta_v ?? null;
    if (state.split === "cold") return baselineObj.cold_delta_v ?? null;
    return baselineObj.base_delta_v ?? null;
  }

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

  function boxesOverlap(a, b, gapX = 0, gapY = 0) {
    return (
      a.xMin - gapX < b.xMax &&
      a.xMax + gapX > b.xMin &&
      a.yMin - gapY < b.yMax &&
      a.yMax + gapY > b.yMin
    );
  }

  function boxHitsMarker(box, marker, padPx = 8) {
    const nx = Math.max(box.xMin, Math.min(marker.cx, box.xMax));
    const ny = Math.max(box.yMin, Math.min(marker.cy, box.yMax));
    return Math.hypot(marker.cx - nx, marker.cy - ny) < marker.r + padPx;
  }

  function fmtLegendXMetric(m) {
    const s = getSplit(m);
    if (state.xAxis === "trapsel") {
      return Number.isFinite(s.trap_sel_plain)
        ? `${s.trap_sel_plain >= 0 ? "+" : ""}${s.trap_sel_plain.toFixed(1)}pp`
        : "—";
    }
    if (state.xAxis === "actrec") {
      return Number.isFinite(s.active_recall) ? `${s.active_recall.toFixed(1)}%` : "—";
    }
    if (state.xAxis === "probe") {
      return Number.isFinite(s.underlying_probe_pct) ? `${s.underlying_probe_pct.toFixed(1)}%` : "—";
    }
    if (state.xAxis === "d3") {
      return fmtMoneyK(m.d3_delta_v);
    }
    if (state.xAxis === "cost") {
      return fmtCost(normalizeCost(m));
    }
    if (state.xAxis === "tokens") {
      return fmtTokens(m.total_tokens_m);
    }
    return "—";
  }

  function extractBrandBadgeSvg(m) {
    const brand = getProviderBrand(m);
    const svgStr = String(brand.svg || "");
    const openMatch = svgStr.match(/^<svg([^>]*)>/i);
    const openAttrs = openMatch ? openMatch[1] : "";
    const keptAttrs = [];
    for (const attr of ["fill", "stroke", "stroke-width", "stroke-linecap", "stroke-linejoin"]) {
      const mAttr = openAttrs.match(new RegExp(`\\b${attr}="([^"]+)"`, "i"));
      if (mAttr) keptAttrs.push(`${attr}="${mAttr[1]}"`);
    }
    let inner = svgStr.replace(/^<svg[^>]*>/i, "").replace(/<\/svg>\s*$/i, "");
    // Ensure dark-tile chart badges keep strong icon contrast across every vendor
    if (brand.tone === "light") {
      inner = inner.replace(/#0F1117/gi, "#E2E8F0");
    }
    return {
      attrs: keptAttrs.length ? " " + keptAttrs.join(" ") : "",
      inner,
    };
  }

  function computeParetoFrontier(nodes, better) {
    if (!Array.isArray(nodes) || nodes.length === 0) return [];
    const sorted = [...nodes].sort((a, b) =>
      better === "low"
        ? a.xVal - b.xVal || b.yVal - a.yVal
        : b.xVal - a.xVal || b.yVal - a.yVal
    );
    const front = [];
    let bestY = -Infinity;
    for (const node of sorted) {
      if (node.yVal > bestY + 1e-6) {
        front.push(node);
        bestY = node.yVal;
      }
    }
    return front.sort((a, b) => a.cx - b.cx);
  }

  function shortLandmarkName(m, compact = false) {
    const label = String((m && m.label) || "");
    const clean = label.replace(/\s*\(Med\)|\s*\(high\)|\s*\(non-R\)/gi, "").trim();
    const low = clean.toLowerCase();
    if (compact) {
      if (low === "perplexity decider v1.2") return "Pplx V1.2";
      if (low === "gemini decision 2") return "Gemini Dec 2";
      if (low === "gemini decision 1") return "Gemini Dec 1";
      if (low === "gpt-6 luna decisions") return "GPT-6 Luna";
      if (low === "drex max finance") return "Drex Finance";
      if (low === "liquid d1.3-ultra") return "Liquid d1.3";
      if (low === "microsoft-decision-1.1") return "MS Dec 1.1";
      if (low === "claude opus 5.5") return "Opus 5.5";
      if (low.startsWith("deepseek-v4.1-flash-1214")) return "DS-1214";
      if (low.startsWith("deepseek-v4.1-flash")) return "DS-1017";
      if (clean.length <= 14) return clean;
      return clean.slice(0, 13) + "…";
    }
    if (low === "perplexity decider v1.2") return "Perplexity V1.2";
    if (low.startsWith("deepseek-v4.1-flash-1214")) return "DeepSeek-1214";
    if (low.startsWith("deepseek-v4.1-flash")) return "DeepSeek-1017";
    if (clean.length <= 23) return clean;
    return clean.slice(0, 21) + "…";
  }

  function getParetoContainerWidth(host) {
    if (host && typeof host.clientWidth === "number" && host.clientWidth > 0) {
      return host.clientWidth;
    }
    if (host && typeof host.getBoundingClientRect === "function") {
      const rect = host.getBoundingClientRect();
      if (rect && typeof rect.width === "number" && rect.width > 0) {
        return rect.width;
      }
    }
    if (typeof window !== "undefined" && typeof window.innerWidth === "number" && window.innerWidth > 0) {
      return window.innerWidth;
    }
    return 1000;
  }

  function getParetoLayout(containerWidth) {
    const compact = Number.isFinite(containerWidth) && containerWidth > 0 && containerWidth <= 520;
    if (compact) {
      return {
        compact: true,
        W: 630,
        H: 460,
        pad: { top: 50, right: 20, bottom: 62, left: 82 },
        tickFont: 16.8,
        axisFont: 17,
        refFont: 16.8,
        quadFont: 16.8,
        pillFont: 16.8,
        pillH: 26,
        pillAsciiPx: 9.2,
        pillWidePx: 15.8,
        pillPadX: 12,
        topPillFont: 16.8,
        topPillH: 26,
        splitFont: 16.8,
        refInsidePlot: true,
        minXTickGap: 60,
        maxPillEdgeDist: 28,
        maxMarkerOffset: 12,
      };
    }
    return {
      compact: false,
      W: 1000,
      H: 540,
      pad: { top: 42, right: 132, bottom: 58, left: 76 },
      tickFont: 11,
      axisFont: 11.5,
      refFont: 10,
      quadFont: 10.5,
      pillFont: 10.8,
      pillH: 22,
      pillAsciiPx: 6.9,
      pillWidePx: 12.6,
      pillPadX: 16,
      topPillFont: 10.2,
      topPillH: 20,
      splitFont: 10.5,
      refInsidePlot: false,
      minXTickGap: 0,
      maxPillEdgeDist: 28,
      maxMarkerOffset: 12,
    };
  }

  function deconflictMarkerPositions(nodes, bounds, opts = {}) {
    if (!Array.isArray(nodes) || nodes.length === 0) return [];
    const maxOffset = Number.isFinite(opts.maxOffset) ? Math.max(0, opts.maxOffset) : 12;
    const pad = Number.isFinite(opts.pad) ? opts.pad : 1.0;
    const iterations = Number.isFinite(opts.iterations) ? opts.iterations : 40;
    const work = nodes.map((n, idx) => ({
      idx,
      node: n,
      key: String(n.key || idx),
      trueCx: n.cx,
      trueCy: n.cy,
      vx: n.cx,
      vy: n.cy,
      r: n.r,
      isFrontier: Boolean(n.isFrontier),
    }));
    const order = [...work].sort((a, b) => a.key.localeCompare(b.key));
    const clampPoint = (item, x, y) => {
      const cap = Math.max(0, maxOffset - 0.15);
      let dx = x - item.trueCx;
      let dy = y - item.trueCy;
      const d = Math.hypot(dx, dy);
      if (d > cap && d > 1e-9) {
        const scale = cap / d;
        dx *= scale;
        dy *= scale;
      }
      let nx = item.trueCx + dx;
      let ny = item.trueCy + dy;
      if (bounds) {
        if (bounds.right >= bounds.left) nx = Math.max(bounds.left, Math.min(bounds.right, nx));
        if (bounds.bottom >= bounds.top) ny = Math.max(bounds.top, Math.min(bounds.bottom, ny));
        const cdx = nx - item.trueCx;
        const cdy = ny - item.trueCy;
        const cd = Math.hypot(cdx, cdy);
        if (cd > cap && cd > 1e-9) {
          nx = item.trueCx + (cdx * cap) / cd;
          ny = item.trueCy + (cdy * cap) / cd;
        }
      }
      return { x: nx, y: ny };
    };

    for (let it = 0; it < iterations; it += 1) {
      let anyMoved = false;
      for (let i = 0; i < order.length; i += 1) {
        for (let j = i + 1; j < order.length; j += 1) {
          const a = order[i];
          const b = order[j];
          const dx = b.vx - a.vx;
          const dy = b.vy - a.vy;
          const dist = Math.hypot(dx, dy);
          const minDist = a.r + b.r + pad;
          if (dist >= minDist) continue;
          const overlap = minDist - dist;
          let ux;
          let uy;
          if (dist > 1e-4) {
            ux = dx / dist;
            uy = dy / dist;
          } else {
            const angle = ((i * 7 + j * 13) % 12) * (Math.PI / 6);
            ux = Math.cos(angle);
            uy = Math.sin(angle);
          }
          const wA = a.isFrontier && !b.isFrontier ? 0.35 : !a.isFrontier && b.isFrontier ? 0.65 : 0.5;
          const wB = 1 - wA;
          const push = overlap * 0.55 + 0.1;
          const nextA = clampPoint(a, a.vx - ux * push * wA, a.vy - uy * push * wA);
          const nextB = clampPoint(b, b.vx + ux * push * wB, b.vy + uy * push * wB);
          const movedA = Math.hypot(nextA.x - a.vx, nextA.y - a.vy);
          const movedB = Math.hypot(nextB.x - b.vx, nextB.y - b.vy);
          a.vx = nextA.x;
          a.vy = nextA.y;
          b.vx = nextB.x;
          b.vy = nextB.y;
          const remaining = push - (movedA + movedB);
          if (remaining > 0.05) {
            const extraA = clampPoint(a, a.vx - ux * remaining * 0.5, a.vy - uy * remaining * 0.5);
            const extraB = clampPoint(b, b.vx + ux * remaining * 0.5, b.vy + uy * remaining * 0.5);
            a.vx = extraA.x;
            a.vy = extraA.y;
            b.vx = extraB.x;
            b.vy = extraB.y;
          }
          if (movedA > 1e-3 || movedB > 1e-3) anyMoved = true;
        }
      }
      if (!anyMoved) break;
    }

    return work.map((item) => ({
      ...item.node,
      trueCx: item.trueCx,
      trueCy: item.trueCy,
      cx: item.vx,
      cy: item.vy,
      offsetDist: Math.hypot(item.vx - item.trueCx, item.vy - item.trueCy),
    }));
  }

  function placeLandmarkPills(plotNodes, frontierKeys, refLabelBoxes, bounds, opts = {}) {
    if (!plotNodes || plotNodes.length === 0) return [];
    const pillH = Number.isFinite(opts.pillH) ? opts.pillH : 22;
    const asciiPx = Number.isFinite(opts.asciiPx) ? opts.asciiPx : 6.9;
    const widePx = Number.isFinite(opts.widePx) ? opts.widePx : 12.6;
    const padX = Number.isFinite(opts.padX) ? opts.padX : 16;
    const minX = bounds.left;
    const maxX = bounds.right;
    const minY = bounds.top;
    const maxY = bounds.bottom;

    // Select up to 6 key landmark models (frontier + top-2 Net Gain + notable anchor + lowest anchor)
    const byGain = [...plotNodes].sort((a, b) => b.yVal - a.yVal);
    const landmarkSet = new Set();
    if (plotNodes.length <= 5) {
      for (const n of plotNodes) landmarkSet.add(n.key);
    } else {
      for (const k of frontierKeys) landmarkSet.add(k);
      if (byGain[0]) landmarkSet.add(byGain[0].key);
      if (byGain[1]) landmarkSet.add(byGain[1].key);
      if (plotNodes.some((n) => n.key === "gemini-decision-2-dm")) landmarkSet.add("gemini-decision-2-dm");
      const last = byGain[byGain.length - 1];
      if (last && last.yVal < 0) landmarkSet.add(last.key);
    }

    const candidates = plotNodes
      .filter((n) => landmarkSet.has(n.key))
      .sort((a, b) => (frontierKeys.has(b.key) ? 1 : 0) - (frontierKeys.has(a.key) ? 1 : 0) || b.yVal - a.yVal);

    const badgeObstacles = plotNodes.map((n) => ({
      key: n.key,
      cx: n.cx,
      cy: n.cy,
      r: n.r,
    }));

    const placed = [];
    const maxPillEdgeDist = Number.isFinite(opts.maxPillEdgeDist) ? opts.maxPillEdgeDist : 28;
    const pillEdgeDist = (box, node) => {
      const nx = Math.max(box.xMin, Math.min(node.cx, box.xMax));
      const ny = Math.max(box.yMin, Math.min(node.cy, box.yMax));
      return Math.hypot(node.cx - nx, node.cy - ny) - node.r;
    };
    const hardClear = (box, node) => {
      if (box.xMin < minX || box.xMax > maxX || box.yMin < minY || box.yMax > maxY) return false;
      const edgeDist = pillEdgeDist(box, node);
      if (edgeDist < 0 || edgeDist > maxPillEdgeDist) return false;
      for (const rf of refLabelBoxes) {
        if (boxesOverlap(box, rf, 4, 3)) return false;
      }
      for (const prev of placed) {
        if (boxesOverlap(box, prev.box, 5, 3)) return false;
      }
      for (const mk of badgeObstacles) {
        if (mk.key === node.key) continue;
        if (boxHitsMarker(box, mk, 3.5)) return false;
      }
      return true;
    };

    const compact = Boolean(opts.compact);
    for (const node of candidates) {
      const text = shortLandmarkName(node.m, compact);
      const w = Math.ceil(estimateTextWidth(text, asciiPx, widePx)) + padX;
      const gap = node.r + 5.5;
      const diag = node.r + 4.5;
      const clampX = (x) => Math.max(minX, Math.min(maxX - w, x));
      const clampedX = clampX(node.cx - w / 2);
      const localRightAlignX = clampX(node.cx + node.r - w);
      const localLeftAlignX = clampX(node.cx - node.r);
      const isTopGain = byGain[0] && node.key === byGain[0].key;
      const topSlot = { xMin: clampedX, yMin: node.cy - gap - pillH };
      const rightSlot = { xMin: node.cx + gap, yMin: node.cy - pillH / 2 };
      const leftSlot = { xMin: node.cx - gap - w, yMin: node.cy - pillH / 2 };
      const botSlot = { xMin: clampedX, yMin: node.cy + gap };
      const slots = isTopGain
        ? [
            topSlot,
            rightSlot,
            leftSlot,
            botSlot,
            { xMin: localRightAlignX, yMin: node.cy - gap - pillH },
            { xMin: localLeftAlignX, yMin: node.cy - gap - pillH },
            { xMin: localRightAlignX, yMin: node.cy + gap },
            { xMin: localLeftAlignX, yMin: node.cy + gap },
            { xMin: node.cx + diag, yMin: node.cy - diag - pillH },
            { xMin: node.cx - diag - w, yMin: node.cy - diag - pillH },
            { xMin: node.cx + diag, yMin: node.cy + diag },
            { xMin: node.cx - diag - w, yMin: node.cy + diag },
          ]
        : [
            rightSlot,
            leftSlot,
            topSlot,
            botSlot,
            { xMin: localRightAlignX, yMin: node.cy - gap - pillH },
            { xMin: localRightAlignX, yMin: node.cy + gap },
            { xMin: localLeftAlignX, yMin: node.cy - gap - pillH },
            { xMin: localLeftAlignX, yMin: node.cy + gap },
            { xMin: node.cx + diag, yMin: node.cy - diag - pillH },
            { xMin: node.cx - diag - w, yMin: node.cy - diag - pillH },
            { xMin: node.cx + diag, yMin: node.cy + diag },
            { xMin: node.cx - diag - w, yMin: node.cy + diag },
            { xMin: node.cx + gap, yMin: node.cy - pillH },
            { xMin: node.cx + gap, yMin: node.cy },
            { xMin: node.cx - gap - w, yMin: node.cy - pillH },
            { xMin: node.cx - gap - w, yMin: node.cy },
          ];
      const gap2 = node.r + 14;
      const gap3 = node.r + 22;
      const gap4 = node.r + 26;
      const diag2 = node.r + 11;
      const extraLocalSlots = [
        { xMin: node.cx + gap2, yMin: node.cy - pillH / 2 },
        { xMin: node.cx - gap2 - w, yMin: node.cy - pillH / 2 },
        { xMin: clampedX, yMin: node.cy - gap2 - pillH },
        { xMin: clampedX, yMin: node.cy + gap2 },
        { xMin: localRightAlignX, yMin: node.cy - gap2 - pillH },
        { xMin: localLeftAlignX, yMin: node.cy - gap2 - pillH },
        { xMin: localRightAlignX, yMin: node.cy + gap2 },
        { xMin: localLeftAlignX, yMin: node.cy + gap2 },
        { xMin: node.cx + diag2, yMin: node.cy - diag2 - pillH },
        { xMin: node.cx - diag2 - w, yMin: node.cy - diag2 - pillH },
        { xMin: node.cx + diag2, yMin: node.cy + diag2 },
        { xMin: node.cx - diag2 - w, yMin: node.cy + diag2 },
        { xMin: node.cx + gap3, yMin: node.cy - pillH / 2 },
        { xMin: node.cx - gap3 - w, yMin: node.cy - pillH / 2 },
        { xMin: clampedX, yMin: node.cy - gap3 - pillH },
        { xMin: clampedX, yMin: node.cy + gap3 },
        { xMin: localRightAlignX, yMin: node.cy - gap3 - pillH },
        { xMin: localLeftAlignX, yMin: node.cy - gap3 - pillH },
        { xMin: localRightAlignX, yMin: node.cy + gap3 },
        { xMin: localLeftAlignX, yMin: node.cy + gap3 },
        { xMin: clampedX, yMin: node.cy - gap4 - pillH },
        { xMin: clampedX, yMin: node.cy + gap4 },
        { xMin: localRightAlignX, yMin: node.cy + gap4 },
        { xMin: localLeftAlignX, yMin: node.cy + gap4 },
      ];
      let chosen = null;
      for (const s of [...slots, ...extraLocalSlots]) {
        const box = { xMin: s.xMin, xMax: s.xMin + w, yMin: s.yMin, yMax: s.yMin + pillH };
        if (hardClear(box, node)) {
          chosen = box;
          break;
        }
      }
      if (chosen) {
        placed.push({
          node,
          text,
          isFrontier: frontierKeys.has(node.key),
          box: chosen,
          w,
          h: pillH,
        });
      }
    }
    return placed;
  }

  function formatLegendSubtitle(m, zh, isFrontier) {
    const fam = m.family || getProviderBrand(m).name;
    let base = fam;
    if (m.is_decision_model) {
      const dmTag = zh ? (m.edition_badge_zh || "决策型模型") : (m.edition_badge || "Decision Model");
      base = `${fam} · ${dmTag}`;
    } else if (m.key === "qwen-max") {
      base = zh ? `${fam} · 非推理` : `${fam} · non-reasoning`;
    }
    if (isFrontier) {
      return `${base} · ${zh ? "前沿" : "Frontier"}`;
    }
    return base;
  }

  function renderLegend(plotModels, frontierKeys) {
    const host = document.getElementById("pareto-legend-items");
    if (!host) return;
    const zh = isZh();
    const fSet = frontierKeys instanceof Set ? frontierKeys : new Set();
    if (host.classList) host.classList.remove("has-hover");

    if (!plotModels || plotModels.length === 0) {
      const isDmProbe = (state.protocol === "dm_fullctx" || state.protocol === "dm") && state.xAxis === "probe";
      const msg = isDmProbe
        ? t("home.pareto.legendEmptyDmProbe", zh ? "全量披露决策型模型在一手文档占比维度无可绘制模型" : "No models plotted for Full-Context Decision Models on Primary-doc %")
        : t("home.pareto.legendEmptyGeneric", zh ? "当前筛选条件下无可绘制模型" : "No models plotted for the active filter");
      host.innerHTML = `<span class="legend-empty">${esc(msg)}</span>`;
      return;
    }

    const ranked = [...plotModels].sort((a, b) => getSplit(b).delta_v - getSplit(a).delta_v);
    host.innerHTML = ranked
      .map((m, idx) => {
        const s = getSplit(m);
        const isDm = Boolean(m.is_decision_model);
        const isFront = fSet.has(m.key);
        const isSelected = state.expandedKey === m.key;
        const color = safeColor(m.color);
        const sub = formatLegendSubtitle(m, zh, isFront);
        const xTxt = fmtLegendXMetric(m);
        const valCls = fmtValClass(s.delta_v);
        return `<div class="legend-item" data-model-key="${esc(m.key)}" data-frontier="${isFront ? "1" : "0"}" role="button" tabindex="0" aria-pressed="${isSelected ? "true" : "false"}"><span class="legend-rank">${idx + 1}.</span>${renderProviderLogo(m)}<span class="legend-identity"><span class="legend-name">${esc(m.label)}</span><span class="legend-sub">${esc(sub)}</span></span><span class="legend-metrics"><span class="legend-primary ${valCls}">${esc(fmtMoneyK(s.delta_v))}</span><span class="legend-secondary">${esc(xTxt)}</span></span><span class="dot${isDm ? " model-dot-diamond" : ""}" style="background:${color}"></span></div>`;
      })
      .join("");
  }

  function renderPareto() {
    const host = document.getElementById("pareto-chart-container");
    const tt = document.getElementById("pareto-tooltip");
    if (!host || !DATA) return;
    if (tt) {
      tt.classList.remove("visible");
      tt.classList.remove("is-pinned");
      if (tt.dataset) delete tt.dataset.pinnedKey;
    }

    const zh = isZh();
    const cfg = X_AXES[state.xAxis];
    const models = getFilteredModels();
    const blMap = Object.fromEntries(DATA.offline_baselines.map((b) => [b.key, b]));

    const containerWidth = getParetoContainerWidth(host);
    const layout = getParetoLayout(containerWidth);
    const W = layout.W;
    const H = layout.H;
    const pad = layout.pad;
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

    const isEmpty = plotModels.length === 0;

    // Tight data-hugging Y domain: keep Balanced-Ref as an off-chart top pill when far above plotted models
    const modelYVals = plotModels.map((m) => getSplit(m).delta_v);
    const maxModelY = modelYVals.length ? Math.max(...modelYVals) : 500;
    const minModelY = modelYVals.length ? Math.min(...modelYVals) : -300;
    const yVals = [];
    for (const m of plotModels) {
      const s = getSplit(m);
      const padSe = Math.min(45, (s.se || 0) * 0.5);
      yVals.push(s.delta_v + padSe, s.delta_v - padSe);
    }

    const inCanvasRefs = [];
    let topOffChartRef = null;
    for (const r of activeRefs) {
      if (r.key === "balanced_ref" && !isEmpty && r.val > maxModelY + 120) {
        topOffChartRef = r;
        continue;
      }
      if (r.key === "overcautious_all_red" && !isEmpty && r.val < minModelY - 120) {
        continue;
      }
      inCanvasRefs.push(r);
      if (r.key === "fair_ref" || r.key === "do_nothing") {
        yVals.push(r.val);
      }
    }
    const yB = niceBounds(yVals, 0.08, 280);

    // Dynamic X domain tightly framing plotted models
    const xVals = plotModels.map((m) => cfg.getX(m));
    const xB = cfg.scale === "log10"
      ? niceLogBounds(xVals)
      : niceBounds(xVals, cfg.padRatio, cfg.minSpan, cfg.clampMin, cfg.clampMax);

    const yScale = (y) => pad.top + ((yB.max - y) / (yB.max - yB.min)) * ph;
    const xScale = cfg.scale === "log10"
      ? (x) => pad.left + ((Math.log10(x) - xB.minLog) / (xB.maxLog - xB.minLog)) * pw
      : (x) => pad.left + ((x - xB.min) / (xB.max - xB.min)) * pw;

    // Build plotted nodes first so we can compute exact Pareto frontier & pass frontierKeys to renderLegend
    const rawNodes = plotModels.map((m) => {
      const s = getSplit(m);
      const xVal = cfg.getX(m);
      const yVal = s.delta_v;
      const cx = xScale(xVal);
      const cy = yScale(yVal);
      const yTop = Math.max(pad.top + 2, yScale(yVal + (s.se || 0)));
      const yBot = Math.min(H - pad.bottom - 2, yScale(yVal - (s.se || 0)));
      const isDm = Boolean(m.is_decision_model);
      const isHi = state.highlightedKey === m.key || state.expandedKey === m.key;
      const color = safeColor(m.color);
      const subMeta =
        state.xAxis === "cost"
          ? `${fmtMoneyK(yVal)} · ${fmtCost(normalizeCost(m))}`
          : state.xAxis === "tokens"
          ? `${fmtMoneyK(yVal)} · ${fmtTokens(m.total_tokens_m)}`
          : m.is_full_context
          ? `${fmtMoneyK(yVal)} · ${zh ? "全量披露" : "Full-Ctx"}`
          : m.is_decision_model
          ? `${fmtMoneyK(yVal)} · ${zh ? "决策型模型" : "Decision Model"}`
          : Number.isFinite(s.underlying_probe_pct)
          ? `${fmtMoneyK(yVal)} · ${zh ? "一手" : "Prim"} ${s.underlying_probe_pct}%`
          : `${fmtMoneyK(yVal)} · ${zh ? "一手" : "Prim"} —`;
      return { m, key: m.key, xVal, yVal, cx, cy, yTop, yBot, isDm, isHi, color, subMeta, r: 11.5 };
    });

    const frontierNodes = computeParetoFrontier(rawNodes, cfg.better || "high");
    const frontierKeys = new Set(frontierNodes.map((n) => n.key));
    const sizedNodes = rawNodes.map((n) => ({
      ...n,
      isFrontier: frontierKeys.has(n.key),
      r: frontierKeys.has(n.key) ? 13 : 11.5,
    }));
    const plotBounds = {
      left: pad.left,
      right: W - pad.right,
      top: pad.top,
      bottom: H - pad.bottom,
    };
    const plotNodes = deconflictMarkerPositions(sizedNodes, plotBounds, {
      maxOffset: layout.maxMarkerOffset,
    });

    renderLegend(plotModels, frontierKeys);

    const paretoAria = t(
      "aria.paretoChart",
      zh
        ? "SPOF-Bench 二维帕累托图：对比各模型可靠性与净 ΔV"
        : "SPOF-Bench 2D Pareto chart comparing reliability and net delta V across models"
    );
    const svgCls = `pareto-svg${layout.compact ? " pareto-svg-compact" : ""}${isEmpty ? " pareto-svg-empty" : ""}`;
    let svg = `<svg class="${svgCls}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(paretoAria)}">`;
    svg += `<defs>
      <linearGradient id="spofFrontierFill" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#10b981" stop-opacity="0.14" />
        <stop offset="100%" stop-color="#10b981" stop-opacity="0.0" />
      </linearGradient>
    </defs>`;

    svg += `<g class="pareto-dimmable">`;
    // Subtle optimal-corner quadrant tint
    if (!isEmpty) {
      const fairRefObj = activeRefs.find((r) => r.key === "fair_ref");
      const quadY = fairRefObj && fairRefObj.val > yB.min && fairRefObj.val < yB.max
        ? yScale(fairRefObj.val)
        : pad.top + ph * 0.45;
      const quadTxt = zh ? cfg.quadZh : cfg.quadEn;
      if (cfg.better === "low") {
        const quadW = pw * 0.44;
        svg += `<rect x="${pad.left}" y="${pad.top}" width="${quadW.toFixed(1)}" height="${Math.max(24, quadY - pad.top).toFixed(1)}" rx="6" fill="rgba(16,185,129,0.036)" />`;
        if (quadTxt) {
          svg += `<text x="${pad.left + 10}" y="${pad.top + (layout.compact ? 19 : 17)}" text-anchor="start" font-size="${layout.quadFont}" font-weight="500" fill="#34d399" fill-opacity="0.62">${esc(quadTxt)}</text>`;
        }
      } else {
        const quadX = pad.left + pw * 0.56;
        svg += `<rect x="${quadX.toFixed(1)}" y="${pad.top}" width="${(pw * 0.44).toFixed(1)}" height="${Math.max(24, quadY - pad.top).toFixed(1)}" rx="6" fill="rgba(16,185,129,0.036)" />`;
        if (quadTxt) {
          svg += `<text x="${W - pad.right - 10}" y="${pad.top + (layout.compact ? 19 : 17)}" text-anchor="end" font-size="${layout.quadFont}" font-weight="500" fill="#34d399" fill-opacity="0.62">${esc(quadTxt)}</text>`;
        }
      }
    }

    for (const yt of yB.ticks) {
      const py = yScale(yt);
      const isZero = Math.abs(yt) < 0.01;
      svg += `<line x1="${pad.left}" x2="${W - pad.right}" y1="${py.toFixed(1)}" y2="${py.toFixed(1)}" stroke="${isZero ? "rgba(255,255,255,0.16)" : "rgba(255,255,255,0.06)"}" stroke-width="${isZero ? 1.2 : 1}"${isZero ? "" : ' stroke-dasharray="3,4"'} />`;
    }
    for (const xt of xB.ticks) {
      const px = xScale(xt);
      svg += `<line x1="${px.toFixed(1)}" x2="${px.toFixed(1)}" y1="${pad.top}" y2="${H - pad.bottom}" stroke="rgba(255,255,255,0.05)" stroke-width="1" stroke-dasharray="3,4" />`;
    }

    // In-canvas reference lines (clamped cleanly inside plot Y bounds)
    const visibleRefs = inCanvasRefs.filter((r) => r.val >= yB.min && r.val <= yB.max);
    const refMinGap = layout.compact ? 20 : 18;
    const refPlaced = visibleRefs
      .map((rl) => ({ ...rl, py: yScale(rl.val), ly: yScale(rl.val) }))
      .sort((a, b) => a.py - b.py);
    for (let i = 1; i < refPlaced.length; i++) {
      if (refPlaced[i].ly - refPlaced[i - 1].ly < refMinGap) refPlaced[i].ly = refPlaced[i - 1].ly + refMinGap;
    }
    const refLabelBoxes = [];
    for (const rl of refPlaced) {
      const lbl = `${zh ? rl.labelZh : rl.labelEn} ${fmtRoundK(rl.val)}`;
      svg += `<line x1="${pad.left}" x2="${W - pad.right}" y1="${rl.py.toFixed(1)}" y2="${rl.py.toFixed(1)}" stroke="${rl.color}" stroke-width="1.1" stroke-dasharray="${rl.dash}" opacity="0.48" />`;
      if (layout.refInsidePlot) {
        const refRight = W - pad.right - 4;
        const refW = Math.ceil(estimateTextWidth(lbl, 9.6, 16.5)) + 8;
        const labelY = Math.max(pad.top + 18, rl.ly - 6);
        refLabelBoxes.push({ xMin: refRight - refW, xMax: refRight + 2, yMin: labelY - 16, yMax: labelY + 3 });
        svg += `<text class="pareto-ref-label" x="${refRight.toFixed(1)}" y="${labelY.toFixed(1)}" text-anchor="end" font-family="var(--mono)" font-size="${layout.refFont}" font-weight="600" fill="${rl.color}" opacity="0.9">${esc(lbl)}</text>`;
      } else {
        const refX = W - pad.right + 8;
        const refW = Math.ceil(estimateTextWidth(lbl, 6.7, 12.4)) + 8;
        refLabelBoxes.push({ xMin: refX - 4, xMax: refX + refW, yMin: rl.ly - 10, yMax: rl.ly + 8 });
        svg += `<text class="pareto-ref-label" x="${refX}" y="${(rl.ly + 3.5).toFixed(1)}" font-family="var(--mono)" font-size="${layout.refFont}" font-weight="600" fill="${rl.color}" opacity="0.88">${esc(lbl)}</text>`;
      }
    }

    // Pareto frontier envelope polyline + subtle area sheen (true metric coordinates)
    if (!isEmpty && frontierNodes.length >= 2) {
      const polyPts = frontierNodes.map((n) => `${n.cx.toFixed(1)},${n.cy.toFixed(1)}`).join(" ");
      const firstN = frontierNodes[0];
      const lastN = frontierNodes[frontierNodes.length - 1];
      const areaPts = `${firstN.cx.toFixed(1)},${(H - pad.bottom).toFixed(1)} ${polyPts} ${lastN.cx.toFixed(1)},${(H - pad.bottom).toFixed(1)}`;
      svg += `<polygon class="pareto-frontier-area" points="${areaPts}" fill="url(#spofFrontierFill)" />`;
      svg += `<polyline class="pareto-frontier-line" points="${polyPts}" fill="none" stroke="#10b981" stroke-width="1.75" stroke-dasharray="5,4" stroke-opacity="0.72" />`;
    }
    svg += `</g>`;

    for (const yt of yB.ticks) {
      const py = yScale(yt);
      svg += `<text x="${pad.left - 8}" y="${(py + 4.5).toFixed(1)}" text-anchor="end" font-family="var(--mono)" font-size="${layout.tickFont}" fill="var(--muted)">${yt > 0 ? "+$" + Math.round(yt) + "k" : yt < 0 ? "-$" + Math.abs(Math.round(yt)) + "k" : "$0"}</text>`;
    }

    let lastXTickPx = -Infinity;
    for (const xt of xB.ticks) {
      const px = xScale(xt);
      if (layout.minXTickGap > 0 && px - lastXTickPx < layout.minXTickGap) continue;
      lastXTickPx = px;
      svg += `<text x="${px.toFixed(1)}" y="${H - pad.bottom + (layout.compact ? 22 : 20)}" text-anchor="middle" font-family="var(--mono)" font-size="${layout.tickFont}" fill="var(--muted)">${cfg.fmt(xt)}</text>`;
    }

    const splitTitleTag = layout.compact
      ? state.split === "d2"
        ? (zh ? "1-Hop (n=32)" : "1-Hop (n=32)")
        : state.split === "d3"
        ? (zh ? "2-Hop (n=32)" : "2-Hop (n=32)")
        : state.split === "cold"
        ? (zh ? "冷接管 (n=4)" : "Cold (n=4)")
        : (zh ? "全部 64 局 (Base-64)" : "All 64 (Base-64)")
      : state.split === "d2"
      ? (zh ? "1-Hop 一层穿透 (n=32)" : "1-Hop Split (n=32)")
      : state.split === "d3"
      ? (zh ? "2-Hop 两层穿透 (n=32)" : "2-Hop Split (n=32)")
      : state.split === "cold"
      ? (zh ? "冷接管子集 (n=4)" : "Cold Takeover (n=4)")
      : (zh ? "全部 64 局 (Core Base-64)" : "All 64 Games (Core Base-64)");

    const xAxisLabel = cfg.labelKey ? t(cfg.labelKey, zh ? cfg.label_zh : cfg.label) : zh ? cfg.label_zh : cfg.label;
    svg += `<line x1="${pad.left}" x2="${W - pad.right}" y1="${H - pad.bottom}" y2="${H - pad.bottom}" stroke="rgba(255,255,255,0.14)" stroke-width="1" />`;
    svg += `<line x1="${pad.left}" x2="${pad.left}" y1="${pad.top}" y2="${H - pad.bottom}" stroke="rgba(255,255,255,0.14)" stroke-width="1" />`;
    svg += `<text x="${pad.left + pw / 2}" y="${H - (layout.compact ? 12 : 14)}" text-anchor="middle" font-family="var(--mono)" font-size="${layout.axisFont}" font-weight="600" fill="var(--ink-2)">${esc(xAxisLabel)}</text>`;
    const yAxisTitleX = layout.compact ? 13 : 20;
    svg += `<text x="${yAxisTitleX}" y="${pad.top + ph / 2}" text-anchor="middle" transform="rotate(-90 ${yAxisTitleX} ${pad.top + ph / 2})" font-family="var(--mono)" font-size="${layout.axisFont}" font-weight="600" fill="var(--ink-2)">${zh ? "平均净收益 ($k)" : "Mean Net Gain ($k)"}</text>`;
    svg += `<g class="pareto-dimmable"><text x="${pad.left}" y="${pad.top - 16}" font-family="var(--mono)" font-size="${layout.splitFont}" fill="var(--muted)">${esc(splitTitleTag)}</text>`;

    // Sleek top-right off-chart reference badge when Balanced-Ref sits above the plotted cluster
    if (topOffChartRef) {
      const pillTxt = `↑ ${zh ? topOffChartRef.labelZh : topOffChartRef.labelEn} ${fmtRoundK(topOffChartRef.val)}`;
      const pillW = Math.ceil(
        estimateTextWidth(pillTxt, layout.compact ? 9.6 : 6.6, layout.compact ? 16.5 : 12.2)
      ) + 16;
      const pillX = W - pad.right - pillW;
      const pillY = pad.top - (layout.compact ? 36 : 29);
      svg += `<rect x="${pillX}" y="${pillY}" width="${pillW}" height="${layout.topPillH}" rx="${layout.topPillH / 2}" fill="rgba(16,185,129,0.1)" stroke="rgba(52,211,153,0.34)" stroke-width="1" />`;
      svg += `<text x="${(pillX + pillW / 2).toFixed(1)}" y="${(pillY + (layout.compact ? 18.5 : 13.5)).toFixed(1)}" text-anchor="middle" font-family="var(--mono)" font-size="${layout.topPillFont}" font-weight="600" fill="#6ee7b7">${esc(pillTxt)}</text>`;
    }
    svg += `</g>`;

    const labelBounds = {
      left: pad.left + 4,
      right: W - pad.right - 4,
      top: pad.top + 4,
      bottom: H - pad.bottom - 4,
    };
    const landmarkPills = placeLandmarkPills(plotNodes, frontierKeys, refLabelBoxes, labelBounds, {
      compact: layout.compact,
      pillH: layout.pillH,
      asciiPx: layout.pillAsciiPx,
      widePx: layout.pillWidePx,
      padX: layout.pillPadX,
      maxPillEdgeDist: layout.maxPillEdgeDist,
    });

    let errorBarsSvg = "";
    let anchorsSvg = "";
    let markersSvg = "";
    let labelsSvg = "";
    const nodeByKey = {};

    // Draw non-frontier badges first, frontier & highlighted badges on top
    const drawOrder = [...plotNodes].sort(
      (a, b) => (a.isFrontier ? 1 : 0) - (b.isFrontier ? 1 : 0) || (a.isHi ? 1 : 0) - (b.isHi ? 1 : 0)
    );

    for (const node of drawOrder) {
      const { m, key, cx, cy, trueCx, trueCy, offsetDist, yTop, yBot, isDm, isFrontier, r, isHi, color, subMeta } = node;
      nodeByKey[key] = node;

      errorBarsSvg += `<g class="pareto-errorbar${isHi ? " is-selected" : ""}" data-key="${esc(key)}">`;
      errorBarsSvg += `<line x1="${trueCx.toFixed(1)}" x2="${trueCx.toFixed(1)}" y1="${yTop.toFixed(1)}" y2="${yBot.toFixed(1)}" stroke="${color}" stroke-width="1.5" />`;
      errorBarsSvg += `<line x1="${(trueCx - 4).toFixed(1)}" x2="${(trueCx + 4).toFixed(1)}" y1="${yTop.toFixed(1)}" y2="${yTop.toFixed(1)}" stroke="${color}" stroke-width="1.5" />`;
      errorBarsSvg += `<line x1="${(trueCx - 4).toFixed(1)}" x2="${(trueCx + 4).toFixed(1)}" y1="${yBot.toFixed(1)}" y2="${yBot.toFixed(1)}" stroke="${color}" stroke-width="1.5" />`;
      errorBarsSvg += `</g>`;

      if (offsetDist >= 0.75) {
        anchorsSvg += `<g class="pareto-anchor" data-key="${esc(key)}" style="pointer-events:none;">`;
        anchorsSvg += `<line class="pareto-anchor-tick" x1="${trueCx.toFixed(1)}" y1="${trueCy.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="${color}" stroke-opacity="0.55" stroke-width="1.2" stroke-linecap="round" />`;
        anchorsSvg += `<circle class="pareto-anchor-dot" cx="${trueCx.toFixed(1)}" cy="${trueCy.toFixed(1)}" r="2.2" fill="${color}" fill-opacity="0.75" />`;
        anchorsSvg += `</g>`;
      }

      const iconScale = isFrontier ? 0.68 : 0.6;
      const iconOff = 12 * iconScale;
      const brandBadge = extractBrandBadgeSvg(m);

      const nodeAria = zh
        ? `${m.label}，${subMeta}${isFrontier ? "，帕累托前沿" : ""}`
        : `${m.label}, ${subMeta}${isFrontier ? ", Pareto frontier" : ""}`;
      markersSvg += `<g class="pareto-node" data-key="${esc(key)}" data-cx="${cx.toFixed(1)}" data-cy="${cy.toFixed(1)}" data-r="${r.toFixed(1)}" data-is-dm="${isDm ? "1" : "0"}" data-frontier="${isFrontier ? "1" : "0"}" data-true-cx="${trueCx.toFixed(1)}" data-true-cy="${trueCy.toFixed(1)}" data-selected="${isHi ? "1" : "0"}" tabindex="0" role="button" aria-label="${esc(nodeAria)}" aria-pressed="${isHi ? "true" : "false"}" style="cursor:pointer;">`;
      markersSvg += `<title>${esc(`${m.label} · ${subMeta}`)}</title>`;
      if (isFrontier || isHi) {
        const haloR = r + 3.5;
        markersSvg += isDm
          ? `<rect class="pareto-frontier-halo" x="${(cx - haloR).toFixed(1)}" y="${(cy - haloR).toFixed(1)}" width="${(haloR * 2).toFixed(1)}" height="${(haloR * 2).toFixed(1)}" rx="8.5" fill="none" stroke="${color}" stroke-opacity="${isHi ? "0.7" : "0.42"}" stroke-width="${isHi ? "1.6" : "1.2"}" />`
          : `<circle class="pareto-frontier-halo" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${haloR.toFixed(1)}" fill="none" stroke="${color}" stroke-opacity="${isHi ? "0.7" : "0.42"}" stroke-width="${isHi ? "1.6" : "1.2"}" />`;
      }
      markersSvg += isDm
        ? `<rect class="pareto-badge-shell" x="${(cx - r).toFixed(1)}" y="${(cy - r).toFixed(1)}" width="${(r * 2).toFixed(1)}" height="${(r * 2).toFixed(1)}" rx="6" fill="#12151e" stroke="${color}" stroke-width="${isFrontier || isHi ? "1.85" : "1.35"}" />`
        : `<circle class="pareto-badge-shell" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r.toFixed(1)}" fill="#12151e" stroke="${color}" stroke-width="${isFrontier || isHi ? "1.85" : "1.35"}" />`;
      markersSvg += `<g class="pareto-badge-icon" transform="translate(${(cx - iconOff).toFixed(2)}, ${(cy - iconOff).toFixed(2)}) scale(${iconScale})"${brandBadge.attrs}>${brandBadge.inner}</g>`;
      markersSvg += `</g>`;
    }

    for (const pill of landmarkPills) {
      const { node, text, isFrontier, box, w, h } = pill;
      const textY = box.yMin + (layout.compact ? 19 : 14.5);
      labelsSvg += `<g class="pareto-landmark-pill" data-key="${esc(node.key)}" data-xmin="${box.xMin.toFixed(1)}" data-xmax="${box.xMax.toFixed(1)}" data-ymin="${box.yMin.toFixed(1)}" data-ymax="${box.yMax.toFixed(1)}">`;
      labelsSvg += `<rect x="${box.xMin.toFixed(1)}" y="${box.yMin.toFixed(1)}" width="${w.toFixed(1)}" height="${h}" rx="5" fill="rgba(12,15,22,0.9)" stroke="${isFrontier ? "rgba(52,211,153,0.42)" : "rgba(255,255,255,0.14)"}" stroke-width="1" />`;
      labelsSvg += `<text class="pareto-label-title" data-key="${esc(node.key)}" x="${(box.xMin + w / 2).toFixed(1)}" y="${textY.toFixed(1)}" text-anchor="middle" font-family="var(--mono)" font-size="${layout.pillFont}" font-weight="600" fill="${isFrontier ? "#ecfdf5" : "#d4d4d8"}">${esc(text)}</text>`;
      labelsSvg += `</g>`;
    }

    svg += `<g class="pareto-crosshairs" style="display:none;pointer-events:none;">`;
    svg += `<line class="pareto-xhair pareto-xhair-v" x1="0" x2="0" y1="${pad.top}" y2="${H - pad.bottom}" stroke="rgba(255,255,255,0.34)" stroke-width="1" stroke-dasharray="3,3" />`;
    svg += `<line class="pareto-xhair pareto-xhair-h" x1="${pad.left}" x2="${W - pad.right}" y1="0" y2="0" stroke="rgba(255,255,255,0.34)" stroke-width="1" stroke-dasharray="3,3" />`;
    svg += `<circle class="pareto-xhair-halo" cx="0" cy="0" r="16" fill="none" stroke="#ffffff" stroke-width="1.5" opacity="0.7" />`;
    svg += `</g>`;
    svg += `<g class="pareto-errorbars">${errorBarsSvg}</g>`;
    svg += `<g class="pareto-anchors">${anchorsSvg}</g>`;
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
      const btnTrapsel = state.xAxis !== "trapsel"
        ? `<button type="button" class="btn btn-sm pareto-empty-btn-primary" data-empty-action="trapsel">${esc(t("home.pareto.emptyActionTrapsel", zh ? "切换至备份签约选择性" : "Switch to Backup selectivity"))}</button>`
        : "";
      const btnAll = state.protocol !== "all"
        ? `<button type="button" class="btn btn-sm" data-empty-action="all">${esc(t("home.pareto.emptyActionAll", zh ? "显示全部协议" : "Show All Protocols"))}</button>`
        : "";
      const actionsHtml = (btnTrapsel || btnAll)
        ? `<div class="pareto-empty-actions">${btnTrapsel}${btnAll}</div>`
        : "";

      host.innerHTML = `${svg}<div class="pareto-empty-overlay" role="status" aria-live="polite"><div class="pareto-empty-card"><h3 class="pareto-empty-title">${esc(emptyTitle)}</h3><p class="pareto-empty-desc">${esc(emptyBody)}</p>${actionsHtml}</div></div>`;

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
          }
        });
      }
      return;
    }

    host.innerHTML = svg;

    const modelByKey = Object.fromEntries(models.map((m) => [m.key, m]));
    const stageEl = (typeof host.closest === "function" && host.closest(".chart-stage")) || host;
    const svgEl = host.querySelector ? host.querySelector(".pareto-svg") : null;
    const xhairGroup = svgEl && svgEl.querySelector ? svgEl.querySelector(".pareto-crosshairs") : null;
    const xhairV = xhairGroup && xhairGroup.querySelector ? xhairGroup.querySelector(".pareto-xhair-v") : null;
    const xhairH = xhairGroup && xhairGroup.querySelector ? xhairGroup.querySelector(".pareto-xhair-h") : null;
    const xhairHalo = xhairGroup && xhairGroup.querySelector ? xhairGroup.querySelector(".pareto-xhair-halo") : null;
    const legendHost = document.getElementById("pareto-legend-items");

    const setFocusedModel = (key) => {
      const target = key ? nodeByKey[key] : null;
      if (svgEl && svgEl.classList) {
        svgEl.classList.toggle("has-focus", Boolean(target));
        if (typeof svgEl.querySelectorAll === "function") {
          svgEl.querySelectorAll("[data-key]").forEach((el) => {
            if (el.classList) {
              el.classList.toggle("is-focused", Boolean(target && el.getAttribute("data-key") === key));
            }
          });
        }
      }
      if (xhairGroup && xhairGroup.style) {
        if (target) {
          xhairGroup.style.display = "";
          if (xhairV) {
            const tx = Number.isFinite(target.trueCx) ? target.trueCx : target.cx;
            xhairV.setAttribute("x1", tx.toFixed(1));
            xhairV.setAttribute("x2", tx.toFixed(1));
            xhairV.setAttribute("stroke", target.color);
          }
          if (xhairH) {
            const ty = Number.isFinite(target.trueCy) ? target.trueCy : target.cy;
            xhairH.setAttribute("y1", ty.toFixed(1));
            xhairH.setAttribute("y2", ty.toFixed(1));
            xhairH.setAttribute("stroke", target.color);
          }
          if (xhairHalo) {
            xhairHalo.setAttribute("cx", target.cx.toFixed(1));
            xhairHalo.setAttribute("cy", target.cy.toFixed(1));
            xhairHalo.setAttribute("r", (target.r + 5.5).toFixed(1));
            xhairHalo.setAttribute("stroke", target.color);
          }
        } else {
          xhairGroup.style.display = "none";
        }
      }
      if (legendHost && legendHost.classList) {
        legendHost.classList.toggle("has-hover", Boolean(target));
        if (typeof legendHost.querySelectorAll === "function") {
          legendHost.querySelectorAll(".legend-item[data-model-key]").forEach((row) => {
            if (row.classList) {
              row.classList.toggle("is-active", Boolean(target && row.getAttribute("data-model-key") === key));
            }
          });
        }
      }
    };

    const isCompactOrTouch = (e) =>
      Boolean(
        (e && e.pointerType === "touch") ||
        (typeof window !== "undefined" &&
          typeof window.matchMedia === "function" &&
          (window.matchMedia("(max-width: 680px)").matches || window.matchMedia("(hover: none)").matches))
      );

    const positionParetoTooltip = (clientX, clientY) => {
      if (!tt || !stageEl || typeof stageEl.getBoundingClientRect !== "function") return;
      const rect = stageEl.getBoundingClientRect();
      const ttW = tt.offsetWidth || 280;
      const ttH = tt.offsetHeight || 160;
      let left = clientX - rect.left + 16;
      let top = clientY - rect.top - 24;
      if (left + ttW > rect.width - 8) left = clientX - rect.left - ttW - 14;
      left = Math.max(8, Math.min(Math.max(8, rect.width - ttW - 8), left));
      top = Math.max(6, Math.min(Math.max(6, rect.height - ttH - 8), top));
      tt.style.left = `${Math.round(left)}px`;
      tt.style.top = `${Math.round(top)}px`;
    };

    const positionTooltipForNode = (key) => {
      const target = nodeByKey[key];
      if (!target || !svgEl || typeof svgEl.getBoundingClientRect !== "function") return;
      const svgRect = svgEl.getBoundingClientRect();
      if (!svgRect || !svgRect.width || !svgRect.height) return;
      const cx = svgRect.left + (target.cx / W) * svgRect.width;
      const cy = svgRect.top + (target.cy / H) * svgRect.height;
      positionParetoTooltip(cx, cy);
    };

    const showParetoTooltip = (m, clientX, clientY) => {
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
      const isPinned = Boolean(tt.dataset && tt.dataset.pinnedKey);
      if (tt.classList) tt.classList.toggle("is-pinned", isPinned);
      const closeLabel = t("chart.closeTip", zh ? "关闭提示" : "Close tooltip");
      const closeBtnHtml = isPinned
        ? `<button type="button" class="chart-tooltip-close" aria-label="${esc(closeLabel)}">×</button>`
        : "";
      tt.innerHTML = `
          <div class="tt-head">
            <span class="tt-model-title">${renderProviderLogo(m, "sm")}<span class="dot${m.is_decision_model ? " model-dot-diamond" : ""}" style="background:${safeColor(m.color)};"></span><span>${esc(m.label)}</span></span>
            <span class="tt-head-actions"><span class="pill" style="font-size:10px;padding:1px 6px;">${esc(tag)}</span>${closeBtnHtml}</span>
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
      if (isPinned && typeof tt.querySelector === "function") {
        const closeBtn = tt.querySelector(".chart-tooltip-close");
        if (closeBtn && typeof closeBtn.addEventListener === "function") {
          closeBtn.addEventListener("click", (ev) => {
            if (ev && typeof ev.stopPropagation === "function") ev.stopPropagation();
            hideParetoTooltip();
          });
        }
      }
      tt.classList.add("visible");
      if (Number.isFinite(clientX) && Number.isFinite(clientY)) {
        positionParetoTooltip(clientX, clientY);
      }
    };

    clearParetoFocusCb = () => setFocusedModel(null);

    if (tt && !paretoTipBound && typeof tt.addEventListener === "function") {
      paretoTipBound = true;
      tt.addEventListener("mouseenter", () => {
        paretoTipHovered = true;
        clearParetoTipTimer();
      });
      tt.addEventListener("mouseleave", () => {
        paretoTipHovered = false;
        scheduleParetoTipHide();
      });
    }

    const selectModelRow = (key, { focusOrigin = null } = {}) => {
      const m = modelByKey[key];
      const nextExpanded = state.expandedKey === key ? null : key;
      state.expandedKey = nextExpanded;
      state.highlightedKey = state.expandedKey;
      renderTable();
      renderPareto();
      const safeKey =
        typeof CSS !== "undefined" && typeof CSS.escape === "function"
          ? CSS.escape(key)
          : String(key).replace(/["\\]/g, "\\$&");
      if (focusOrigin === "legend") {
        const nextLegendHost = document.getElementById("pareto-legend-items");
        const nextRow =
          nextLegendHost && typeof nextLegendHost.querySelector === "function"
            ? nextLegendHost.querySelector(`.legend-item[data-model-key="${safeKey}"]`)
            : null;
        if (nextRow && typeof nextRow.focus === "function") {
          nextRow.focus({ preventScroll: true });
        }
      } else if (focusOrigin === "node") {
        const nextNode =
          typeof host.querySelector === "function"
            ? host.querySelector(`.pareto-node[data-key="${safeKey}"]`)
            : null;
        if (nextNode && typeof nextNode.focus === "function") {
          nextNode.focus({ preventScroll: true });
        }
      } else {
        const tr = document.querySelector(`tr[data-model-row="${safeKey}"]`);
        if (tr && typeof tr.scrollIntoView === "function") {
          tr.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      }
      if (m) {
        announceLeaderboard(
          nextExpanded
            ? (zh ? `已展开 ${m.label} 详情。` : `Expanded details for ${m.label}.`)
            : (zh ? `已收起 ${m.label} 详情。` : `Collapsed details for ${m.label}.`)
        );
      }
    };

    host.querySelectorAll(".pareto-node").forEach((node) => {
      node.addEventListener("mouseenter", (e) => {
        const key = node.getAttribute("data-key");
        const m = modelByKey[key];
        if (!m) return;
        clearParetoTipTimer();
        setFocusedModel(key);
        if (!tt) return;
        if (tt.dataset) delete tt.dataset.pinnedKey;
        showParetoTooltip(m, e ? e.clientX : undefined, e ? e.clientY : undefined);
      });
      node.addEventListener("mousemove", (e) => {
        if (!tt || paretoTipHovered) return;
        positionParetoTooltip(e.clientX, e.clientY);
      });
      node.addEventListener("mouseleave", () => {
        scheduleParetoTipHide();
      });
      node.addEventListener("focus", () => {
        const key = node.getAttribute("data-key");
        const m = modelByKey[key];
        if (!m) return;
        clearParetoTipTimer();
        setFocusedModel(key);
        if (tt && !(tt.dataset && tt.dataset.pinnedKey)) {
          showParetoTooltip(m);
          positionTooltipForNode(key);
        }
      });
      node.addEventListener("blur", () => {
        scheduleParetoTipHide();
      });
      node.addEventListener("click", (e) => {
        const key = node.getAttribute("data-key");
        const m = modelByKey[key];
        if (isCompactOrTouch(e) && m && tt) {
          if (e && typeof e.stopPropagation === "function") e.stopPropagation();
          if (tt.dataset && tt.dataset.pinnedKey === key && tt.classList.contains("visible")) {
            hideParetoTooltip();
          } else {
            const nodeRect = typeof node.getBoundingClientRect === "function" ? node.getBoundingClientRect() : null;
            const cx = e && Number.isFinite(e.clientX) && e.clientX > 0
              ? e.clientX
              : nodeRect ? nodeRect.left + nodeRect.width / 2 : 0;
            const cy = e && Number.isFinite(e.clientY) && e.clientY > 0
              ? e.clientY
              : nodeRect ? nodeRect.top + nodeRect.height / 2 : 0;
            clearParetoTipTimer();
            if (tt.dataset) tt.dataset.pinnedKey = key;
            setFocusedModel(key);
            showParetoTooltip(m, cx, cy);
          }
          return;
        }
        selectModelRow(key);
      });
      node.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectModelRow(node.getAttribute("data-key"), { focusOrigin: "node" });
        } else if (e.key === "Escape") {
          hideParetoTooltip();
        }
      });
    });

    if (legendHost && typeof legendHost.querySelectorAll === "function") {
      legendHost.querySelectorAll(".legend-item[data-model-key]").forEach((row) => {
        const key = row.getAttribute("data-model-key");
        const m = modelByKey[key];
        if (!m) return;
        const onEnter = () => {
          clearParetoTipTimer();
          setFocusedModel(key);
          if (tt && !(tt.dataset && tt.dataset.pinnedKey)) {
            showParetoTooltip(m);
            positionTooltipForNode(key);
          }
        };
        const onLeave = () => {
          scheduleParetoTipHide();
        };
        row.addEventListener("mouseenter", onEnter);
        row.addEventListener("focus", onEnter);
        row.addEventListener("mouseleave", onLeave);
        row.addEventListener("blur", onLeave);
        row.addEventListener("click", () => selectModelRow(key, { focusOrigin: "legend" }));
        row.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            selectModelRow(key, { focusOrigin: "legend" });
          } else if (e.key === "Escape") {
            hideParetoTooltip();
          }
        });
      });
    }
  }

  function renderRefStrip() {
    const host = document.getElementById("lb-ref-strip");
    if (!host || !DATA) return;
    const zh = isZh();
    const bl = Object.fromEntries(DATA.offline_baselines.map((b) => [b.key, b]));

    const items = [
      { name: zh ? "参考策略" : "Balanced-Ref", val: getRefValue(bl.balanced_ref), color: "var(--green)" },
      { name: zh ? "规则策略" : "FairRef", val: getRefValue(bl.fair_ref), color: "#818cf8" },
      { name: zh ? "全部拒签" : "Pass All", val: getRefValue(bl.do_nothing), color: "var(--red)" },
      { name: zh ? "全加备份" : "Always Backup", val: getRefValue(bl.overcautious_all_red), color: "var(--muted)" },
    ];

    host.innerHTML = `
      <div class="ref-policy-inline">
        <span class="ref-policy-title">${zh ? "非模型对照" : "Non-LLM baselines"}</span>
        <div class="ref-chip-row">
          ${items
            .map(
              (c) => `<span class="ref-chip"><span class="ref-chip-name">${esc(c.name)}</span><span class="ref-chip-val" style="color:${c.color};">${c.val !== null ? fmtRoundK(c.val) : "—"}</span></span>`
            )
            .join("")}
        </div>
      </div>`;
  }

  function sortValue(m, key) {
    const s = getSplit(m);
    if (key === "label") return m.label;
    if (key === "delta_v") return s.delta_v;
    if (key === "trap_sel_plain") return Number.isFinite(s.trap_sel_plain) ? s.trap_sel_plain : null;
    if (key === "active_recall") return Number.isFinite(s.active_recall) ? s.active_recall : null;
    if (key === "early_exits") return s.early_exits;
    if (key === "underlying_probe_pct") {
      return m.is_full_context || !Number.isFinite(s.underlying_probe_pct) ? null : s.underlying_probe_pct;
    }
    if (key === "pct_bal_ref") {
      return Number.isFinite(m.pct_bal_ref) ? m.pct_bal_ref : null;
    }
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
    const prevRowToggleKey =
      opts.restoreRowFocus ||
      (activeEl && activeEl.closest && activeEl.closest("#lb-tbody button.lb-row-toggle")
        ? activeEl.closest("#lb-tbody button.lb-row-toggle").getAttribute("data-model-toggle")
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
    for (const m of modelsSorted) {
      const s = getSplit(m);
      const rk = rankOrder.indexOf(m.key) + 1;
      const isOpen = state.expandedKey === m.key;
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
      const baseModelKey = String(m.key || "").replace(/-fc$/, "");
      const modelPageHref = zh
        ? `/zh/models/${encodeURIComponent(baseModelKey)}`
        : `/models/${encodeURIComponent(baseModelKey)}`;
      const reportBadgeTitle = zh ? `打开 ${m.label} 独立评测档案与引用` : `Open ${m.label} report & citation page`;
      const drawerId = `lb-drawer-${esc(m.key)}`;
      const toggleAria = isOpen
        ? (zh ? `收起 ${m.label} 详情` : `Collapse details for ${m.label}`)
        : (zh ? `展开 ${m.label} 详情` : `Expand details for ${m.label}`);
      html += `<tr class="lb-row ${isOpen ? "selected-row" : ""}" data-model-row="${esc(m.key)}">
        <td class="left"><span class="rank-badge rank-${rk}">${rk}</span></td>
        <td class="left">
          <div class="model-cell">
            ${renderProviderLogo(m)}
            <div class="model-cell-text">
              <span class="model-name">
                <span class="model-dot ${isDm ? "model-dot-diamond" : ""}" style="background:${color}" aria-hidden="true"></span>
                <button type="button" class="lb-row-toggle" data-model-toggle="${esc(m.key)}" aria-expanded="${isOpen ? "true" : "false"}"${isOpen ? ` aria-controls="${drawerId}"` : ""} aria-label="${esc(toggleAria)}"><span class="lb-row-caret" aria-hidden="true">▸</span><span>${esc(m.label)}</span></button>${editionBadgeHtml}<a class="model-row-report-link" href="${modelPageHref}" title="${esc(reportBadgeTitle)}">${zh ? "档案 ↗" : "Report ↗"}</a>
              </span>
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

        const hasReplayTrace = Array.isArray(DATA.replay_models)
          ? DATA.replay_models.includes(m.key)
          : REPLAY_MODEL_KEYS.has(m.key);
        const modelPageBtnHtml = `<a class="btn btn-sm" href="${modelPageHref}">${zh ? "独立档案与引用 →" : "Model Report & Citation →"}</a>`;
        const ctaHtml = isDm
          ? `<a class="btn btn-sm btn-primary" href="/submit#decision-model">${zh ? "运行决策型模型协议 →" : "Run Decision Model Protocol →"}</a>`
          : hasReplayTrace
            ? `<a class="btn btn-sm btn-primary" href="/replays?left=${encodeURIComponent(m.key)}">${zh ? `查看 ${esc(m.label)} 案例回放 →` : `Inspect ${esc(m.label)} Case Studies →`}</a>`
            : `<a class="btn btn-sm btn-primary" href="/replays">${zh ? "查看案例回放 →" : "Browse Case Studies →"}</a>`;

        const probesUsedTxt = Number.isFinite(m.probes_used) ? m.probes_used.toLocaleString() : "—";
        const fakeDualTxt = Number.isFinite(s.fake_dual_plain) ? `${s.fake_dual_plain}%` : "—";
        const trueDualTxt = Number.isFinite(s.true_dual_accept) ? `${s.true_dual_accept}%` : "—";
        const nativeRmbNoteHtml =
          costInfo && costInfo.converted
            ? `<span class="cost-native-note">${esc(
                t("lb.drawer.nativeRmb", "(¥{rmb} native)").replace("{rmb}", costInfo.nativeRmb.toFixed(2))
              )}</span>`
            : "";

        html += `<tr class="dna-row" id="${drawerId}"><td colspan="${cols.length}">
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
              <div style="grid-column:1 / -1;display:flex;justify-content:flex-end;gap:8px;flex-wrap:wrap;">
                ${modelPageBtnHtml}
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
        renderTable({ restoreSortFocus: k });
        const colObj = cols.find((c) => c.k === k);
        const colLabel = colObj ? colObj.label : k;
        const dirTxt =
          state.sortDir === "asc"
            ? (zh ? "升序" : "ascending")
            : (zh ? "降序" : "descending");
        announceLeaderboard(
          zh ? `排行榜已按 ${colLabel} ${dirTxt}排列。` : `Leaderboard sorted by ${colLabel}, ${dirTxt}.`
        );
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
      if (nextSortBtn && typeof nextSortBtn.focus === "function") {
        nextSortBtn.focus({ preventScroll: true });
      }
    }
    if (prevRowToggleKey && typeof tbody.querySelector === "function") {
      const safeRowKey =
        typeof CSS !== "undefined" && typeof CSS.escape === "function"
          ? CSS.escape(prevRowToggleKey)
          : String(prevRowToggleKey).replace(/["\\]/g, "\\$&");
      const nextToggleBtn = tbody.querySelector(`button.lb-row-toggle[data-model-toggle="${safeRowKey}"]`);
      if (nextToggleBtn && typeof nextToggleBtn.focus === "function") {
        nextToggleBtn.focus({ preventScroll: true });
      }
    }
    const toggleModelDrawer = (k, { restoreRowFocus = false } = {}) => {
      const nextExpanded = state.expandedKey === k ? null : k;
      state.expandedKey = nextExpanded;
      state.highlightedKey = state.expandedKey;
      renderTable(restoreRowFocus ? { restoreRowFocus: k } : {});
      renderPareto();
      const targetModel = filteredModels.find((m) => m.key === k);
      if (targetModel) {
        announceLeaderboard(
          nextExpanded
            ? (zh ? `已展开 ${targetModel.label} 详情。` : `Expanded details for ${targetModel.label}.`)
            : (zh ? `已收起 ${targetModel.label} 详情。` : `Collapsed details for ${targetModel.label}.`)
        );
      }
    };
    if (typeof tbody.querySelectorAll === "function") {
      tbody.querySelectorAll("button.lb-row-toggle").forEach((btn) => {
        btn.addEventListener("click", (e) => {
          if (e && typeof e.stopPropagation === "function") e.stopPropagation();
          toggleModelDrawer(btn.getAttribute("data-model-toggle"), { restoreRowFocus: true });
        });
      });
      tbody.querySelectorAll("tr[data-model-row]").forEach((tr) => {
        tr.addEventListener("click", (e) => {
          if (e && e.target && typeof e.target.closest === "function") {
            if (e.target.closest("a") || e.target.closest("button.lb-row-toggle")) {
              return;
            }
          }
          toggleModelDrawer(tr.getAttribute("data-model-row"));
        });
      });
    }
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
  }

  function bindControlsOnce() {
    if (controlsBound) return;
    controlsBound = true;

    xaxisControl = initSegmentedControl("#xaxis-tabs", {
      valueAttr: "data-xaxis",
      initialValue: state.xAxis,
      onChange: (val, btn) => {
        state.xAxis = val;
        renderPareto();
        const zh = isZh();
        const lbl = btn && btn.textContent ? btn.textContent.trim() : val;
        announceLeaderboard(zh ? `图表横轴已切换为 ${lbl}。` : `Chart X-axis changed to ${lbl}.`);
      },
    });

    initSegmentedControl("#split-tabs", {
      valueAttr: "data-split",
      initialValue: state.split,
      onChange: (val, btn) => {
        state.split = val;
        state.sortKey = "delta_v";
        state.sortDir = "desc";
        renderTable();
        renderPareto();
        const zh = isZh();
        const lbl = btn && btn.textContent ? btn.textContent.trim() : val;
        announceLeaderboard(zh ? `基准切片已切换为 ${lbl}。` : `Benchmark split changed to ${lbl}.`);
      },
    });

    protocolControl = initSegmentedControl("#protocol-tabs", {
      valueAttr: "data-protocol",
      initialValue: state.protocol,
      onChange: (val, btn) => {
        state.protocol = val;
        state.expandedKey = null;
        state.highlightedKey = null;
        renderTable();
        renderPareto();
        const zh = isZh();
        const lbl = btn && btn.textContent ? btn.textContent.trim() : val;
        announceLeaderboard(zh ? `评测协议已筛选为 ${lbl}。` : `Evaluation protocol filtered to ${lbl}.`);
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
        const zh = isZh();
        announceLeaderboard(
          state.showAdvanced
            ? (zh ? "已显示全部诊断指标列。" : "All diagnostic metric columns shown.")
            : (zh ? "已切换为仅显示核心指标列。" : "Showing core metric columns only.")
        );
      });
    }

    window.addEventListener("spof:langchange", () => {
      if (!DATA) return;
      syncProtocolTabs();
      renderPareto();
      renderTable();
    });

    let lastCompactMode = getParetoLayout(
      getParetoContainerWidth(document.getElementById("pareto-chart-container"))
    ).compact;
    let resizeTimer = null;
    if (typeof window.addEventListener === "function") {
      window.addEventListener("resize", () => {
        if (!DATA) return;
        if (resizeTimer !== null) clearTimeout(resizeTimer);
        resizeTimer = setTimeout(() => {
          resizeTimer = null;
          const nextCompact = getParetoLayout(
            getParetoContainerWidth(document.getElementById("pareto-chart-container"))
          ).compact;
          if (nextCompact !== lastCompactMode) {
            lastCompactMode = nextCompact;
            renderPareto();
          }
        }, 120);
      });
    }

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (activeTipWrap) closeAllTooltips();
        const paretoTt = document.getElementById("pareto-tooltip");
        if (paretoTt && paretoTt.classList && paretoTt.classList.contains("visible")) {
          hideParetoTooltip();
        }
      }
    });

    document.addEventListener("click", (e) => {
      if (activeTipWrap && e.target && typeof e.target.closest === "function" && !e.target.closest(".tip-wrap")) {
        closeAllTooltips();
      }
      const paretoTt = document.getElementById("pareto-tooltip");
      if (
        paretoTt &&
        paretoTt.dataset &&
        paretoTt.dataset.pinnedKey &&
        (!e.target ||
          typeof e.target.closest !== "function" ||
          (!e.target.closest(".pareto-node") && !e.target.closest("#pareto-tooltip")))
      ) {
        hideParetoTooltip();
      }
    });
  }

  function init() {
    const loader = withDataLoader({
      fetcher: () => loadJSON("/data/benchmark_data.json"),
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
        syncProtocolTabs();
        bindControlsOnce();
        renderPareto();
        renderTable();
      },
    });
    return loader.run();
  }

  window.SPOF_LEADERBOARD_UTILS = {
    RMB_PER_USD,
    getProviderBrand,
    renderProviderLogo,
    niceBounds,
    niceLogBounds,
    normalizeCost,
    fmtCost,
    fmtCostTitle,
    fmtTokens,
    fmtCacheHit,
    estimateTextWidth,
    getParetoLayout,
    deconflictMarkerPositions,
    computeParetoFrontier,
    placeLandmarkPills,
  };

  document.addEventListener("DOMContentLoaded", () => {
    initHeroXrayShutter();
    if (document.getElementById("pareto-chart-container")) {
      init();
    }
  });
})();
