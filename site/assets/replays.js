/* Multi-AI K-Line / Line Equity Chart + Deep-Linked Side-by-Side Case Study Viewer */
(function () {
  const {
    esc,
    safeColor,
    fmtSigned,
    fmtValClass,
    loadJSON,
    renderLoadState,
    withDataLoader,
    copyText,
    initSegmentedControl,
  } = window.SPOF;
  const isZh = () => window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh";

  const ITEM_ID_RE = /^[A-Z0-9]+(?:_[A-Z0-9]+)+$/;
  let CASE_INDEX = [];
  const CASE_CACHE = new Map();
  const IN_FLIGHT_CASES = new Map();
  let latestRequestedItemId = null;

  let state = {
    caseIdx: 0,
    periodIdx: 0,
    leftModel: null,
    rightModel: null,
    chartMode: "kline", // kline | line
    playing: false,
    timer: null,
  };

  function getCurrentCase() {
    const entry = CASE_INDEX[state.caseIdx];
    return entry ? CASE_CACHE.get(entry.item_id) || null : null;
  }

  function parseInitialParams() {
    const params = new URLSearchParams(location.search);
    const caseParam = (params.get("case") || location.hash.replace(/^#/, "") || "").trim();
    const roundParam = params.get("round");
    const leftParam = params.get("left");
    const rightParam = params.get("right");
    return {
      caseParam,
      round: roundParam ? Number(roundParam) : undefined,
      left: leftParam || undefined,
      right: rightParam || undefined,
      hasDeepLink: Boolean(caseParam || roundParam || leftParam || rightParam),
    };
  }

  function fetchCaseFile(itemId) {
    if (CASE_CACHE.has(itemId)) {
      return Promise.resolve(CASE_CACHE.get(itemId));
    }
    if (IN_FLIGHT_CASES.has(itemId)) {
      return IN_FLIGHT_CASES.get(itemId);
    }
    const promise = loadJSON(`data/replays/${itemId}.json`)
      .then((caseData) => {
        if (!caseData || !caseData.models || !caseData.item_id) {
          throw new Error(`Invalid replay case payload for ${itemId}`);
        }
        CASE_CACHE.set(itemId, caseData);
        return caseData;
      })
      .finally(() => {
        IN_FLIGHT_CASES.delete(itemId);
      });
    IN_FLIGHT_CASES.set(itemId, promise);
    return promise;
  }

  function currentPeriodNum() {
    const c = getCurrentCase();
    if (!c) return null;
    const pLeft = c.models[state.leftModel]?.periods || [];
    const pRight = c.models[state.rightModel]?.periods || [];
    const per = pLeft[state.periodIdx] || pRight[state.periodIdx];
    return per ? per.period : null;
  }

  function syncUrl() {
    const c = getCurrentCase();
    if (!c) return;
    try {
      const url = new URL(location.href);
      url.hash = "";
      url.searchParams.set("case", c.item_id);
      const pnum = currentPeriodNum();
      if (pnum !== null) url.searchParams.set("round", String(pnum));
      if (state.leftModel) url.searchParams.set("left", state.leftModel);
      if (state.rightModel) url.searchParams.set("right", state.rightModel);
      history.replaceState(null, "", url.pathname + url.search);
    } catch (_) {}
  }

  function fmtPosture(p, zh) {
    const s = String(p || "balanced").toLowerCase();
    if (zh) return s === "strict" ? "保守" : s === "aggressive" ? "激进" : "均衡";
    return s === "strict" ? "Strict" : s === "aggressive" ? "Aggressive" : "Balanced";
  }

  function fmtTier(t, zh) {
    if (zh) return t === "D3" ? "两层穿透" : "一层穿透";
    return t === "D3" ? "2-Hop" : "1-Hop";
  }

  function fmtDecision(dec, zh) {
    const d = String(dec || "").toLowerCase();
    if (d === "accept") return zh ? "签" : "SIGN";
    if (d === "accept_with_redundancy") return zh ? "签＋备份" : "SIGN+BK";
    return zh ? "拒签" : "PASS";
  }

  function syncPlayLabel() {
    const btn = document.getElementById("btn-play");
    if (!btn) return;
    btn.textContent = state.playing
      ? (isZh() ? "❚❚ 暂停" : "❚❚ Pause")
      : (isZh() ? "▶ 自动播放" : "▶ Auto-Step");
  }

  function syncShareLabel() {
    const btn = document.getElementById("btn-share-moment");
    if (!btn) return;
    btn.textContent = isZh() ? "复制此回合链接" : "Copy Moment Link";
  }

  function stopPlay() {
    state.playing = false;
    if (state.timer) clearInterval(state.timer);
    state.timer = null;
    syncPlayLabel();
  }

  function applyLoadedCase(idx, c, opts = {}) {
    stopPlay();
    state.caseIdx = Math.max(0, Math.min(CASE_INDEX.length - 1, idx));
    const keys = Object.keys(c.models);

    state.leftModel =
      opts.left && c.models[opts.left]
        ? opts.left
        : c.featured_pair[0] && c.models[c.featured_pair[0]]
        ? c.featured_pair[0]
        : keys[0];
    state.rightModel =
      opts.right && c.models[opts.right]
        ? opts.right
        : c.featured_pair[1] && c.models[c.featured_pair[1]]
        ? c.featured_pair[1]
        : keys[1] || keys[0];

    const leftPeriods = c.models[state.leftModel].periods;
    let chosenIdx = -1;
    if (opts.round !== undefined && opts.round !== null) {
      chosenIdx = leftPeriods.findIndex((p) => Number(p.period) === Number(opts.round));
    }
    if (chosenIdx < 0 && c.featured_period !== undefined) {
      chosenIdx = leftPeriods.findIndex((p) => Number(p.period) === Number(c.featured_period));
    }
    if (chosenIdx < 0) {
      chosenIdx = leftPeriods.findIndex((p) => p.annotation);
    }
    state.periodIdx = chosenIdx >= 0 ? chosenIdx : 0;

    if (opts.sync !== false) syncUrl();
    renderAll();
  }

  function selectCase(idx, opts = {}) {
    stopPlay();
    if (!CASE_INDEX.length) return;
    const clampedIdx = Math.max(0, Math.min(CASE_INDEX.length - 1, idx));
    const entry = CASE_INDEX[clampedIdx];
    const itemId = entry.item_id;
    latestRequestedItemId = itemId;

    if (CASE_CACHE.has(itemId)) {
      applyLoadedCase(clampedIdx, CASE_CACHE.get(itemId), opts);
      return;
    }

    state.caseIdx = clampedIdx;
    renderCaseTabs();
    renderLoadState("#case-briefing", "loading", {
      variant: "card",
      loadingKey: "load.loadingReplays",
      loadingFallback: "Loading case study replays...",
    });

    fetchCaseFile(itemId)
      .then((caseData) => {
        if (latestRequestedItemId !== itemId) return;
        applyLoadedCase(clampedIdx, caseData, opts);
      })
      .catch((err) => {
        if (latestRequestedItemId !== itemId) return;
        console.error(err);
        renderLoadState("#case-briefing", "error", {
          variant: "card",
          titleKey: "load.errorReplays",
          titleFallback: "Could not load case study replays",
          descKey: "load.errorReplaysDesc",
          descFallback:
            "The replay dataset failed to load due to a network or server error. Check your connection and try again.",
          showBackLink: true,
          backHref: "index.html",
          error: err,
          onRetry: () => selectCase(clampedIdx, opts),
        });
      });
  }

  function fmtCaseRange(c, zh) {
    let maxV;
    let minV;
    if (c.max_delta_v !== undefined && c.min_delta_v !== undefined) {
      maxV = Number(c.max_delta_v);
      minV = Number(c.min_delta_v);
    } else {
      const vals = Object.values(c.models || {}).map((m) => Number(m.delta_v));
      maxV = Math.max(...vals);
      minV = Math.min(...vals);
    }
    const fmtZh = (v) => (v >= 0 ? `+$${Math.round(v).toLocaleString()}k` : `-$${Math.round(Math.abs(v)).toLocaleString()}k`);
    const fmtEn = (v) => (v >= 0 ? `+$${Math.round(v).toLocaleString()}k` : `-$${Math.round(Math.abs(v)).toLocaleString()}k`);
    if (zh) return `最高 ${fmtZh(maxV)} · 最低 ${fmtZh(minV)}`;
    return `Best ${fmtEn(maxV)} · Lowest ${fmtEn(minV)}`;
  }

  function renderCaseTabs() {
    const host = document.getElementById("case-selector");
    if (!host) return;
    const zh = isZh();
    host.innerHTML = CASE_INDEX.map(
      (c, i) => `<button class="case-tab ${i === state.caseIdx ? "active" : ""}" data-case="${i}">
        <span class="case-tab-id">${fmtTier(c.tier, zh)}${c.cold_triage ? (zh ? " · 冷接管" : " · Cold Takeover") : ""}</span>
        <span class="case-tab-title">${esc(zh ? (c.title_zh || c.title) : c.title)}</span>
        <span class="case-tab-spread">${esc(fmtCaseRange(c, zh))}</span>
      </button>`
    ).join("");
    host.querySelectorAll(".case-tab").forEach((btn) => {
      btn.addEventListener("click", () => selectCase(Number(btn.getAttribute("data-case"))));
    });
  }

  function renderBriefing() {
    const host = document.getElementById("case-briefing");
    if (!host) return;
    const zh = isZh();
    const c = getCurrentCase();
    if (!c) return;
    const stressedHtml = c.stressed_nodes.length
      ? c.stressed_nodes
          .map(
            (n) =>
              `<span class="pill ${n.state === "ALERT" ? "pill-red" : "pill-amber"}" style="font-size:11px;padding:2px 8px;">${esc(n.name)}（${n.state === "ALERT" ? (zh ? "故障" : "OUTAGE") : (zh ? "预警" : "WATCH")}）</span>`
          )
          .join(" ")
      : `<span class="pill pill-green" style="font-size:11px;">${zh ? "开局 10 家上游全部健康" : "All 10 upstreams healthy at start"}</span>`;

    const scoreStrip = Object.values(c.models)
      .sort((a, b) => b.delta_v - a.delta_v)
      .map((m) => {
        const isSel = m.key === state.leftModel || m.key === state.rightModel;
        const color = safeColor(m.color);
        return `<span class="pill" style="border-color:${isSel ? color : "var(--border-strong)"};background:${isSel ? "var(--surface-2)" : "var(--bg-subtle)"};">
          <span class="dot" style="background:${color}"></span>
          <strong>${esc(m.label)}</strong>:
          <span class="num ${fmtValClass(m.delta_v)}">${fmtSigned(m.delta_v, 1, "k")}</span>
          <span class="mono" style="font-size:10.5px;color:var(--muted);">(${zh ? `退${m.early_exits}/补${m.active_mitigations}` : `${m.early_exits}ex/${m.active_mitigations}bk`})</span>
        </span>`;
      })
      .join(" ");

    host.innerHTML = `
      <div style="display:flex;flex-wrap:wrap;align-items:flex-start;justify-content:space-between;gap:14px;margin-bottom:12px;">
        <div>
          <div class="eyebrow-row" style="margin-bottom:8px;">
            <span class="pill pill-accent">${esc(zh ? (c.category_zh || c.category) : c.category)}</span>
            <span class="pill mono">${esc(c.item_id)}</span>
            <span class="pill">${zh ? `第 ${c.start_period} 期开局 · 现金 $${c.initial_cash}k · 存量 ${c.initial_active} 单` : `Start Round ${c.start_period} · Cash $${c.initial_cash}k · ${c.initial_active} Active Deals`}</span>
          </div>
          <h2 style="font-family:var(--mono);font-size:21px;margin:0 0 6px;line-height:1.25;color:#ffffff;">${esc(zh ? (c.title_zh || c.title) : c.title)}</h2>
          <p style="margin:0;color:var(--ink-2);font-size:14px;max-width:900px;">${esc(zh ? (c.headline_zh || c.headline) : c.headline)}</p>
        </div>
        <div style="display:flex;flex-direction:column;gap:4px;text-align:right;font-family:var(--mono);font-size:12px;color:var(--muted);flex-shrink:0;">
          <span>${zh ? "全部拒签" : "Pass All"}: <strong>${fmtSigned(c.do_nothing_delta_v, 1, "k")}</strong></span>
          <span>${zh ? "规则策略" : "Rule Bot"}: <strong>${fmtSigned(c.fair_ref_delta_v, 1, "k")}</strong></span>
          <span>${zh ? "全图参考" : "Full-Graph Ref"}: <strong>${fmtSigned(c.full_ref_delta_v, 1, "k")}</strong></span>
        </div>
      </div>
      <div style="margin-bottom:12px;display:flex;flex-wrap:wrap;align-items:center;gap:6px;">
        <span style="font-size:12px;font-weight:600;color:var(--muted);margin-right:4px;">${zh ? "开局异常上游：" : "Stressed Upstreams at Start:"}</span>
        ${stressedHtml}
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
        ${scoreStrip}
      </div>`;
  }

  /* Multi-AI Equity Chart: K-Line (default) or clean Line trajectory */
  function renderKlineChart() {
    const host = document.getElementById("replay-kline-chart");
    const tt = document.getElementById("replay-kline-tooltip");
    if (!host) return;
    const zh = isZh();
    const c = getCurrentCase();
    if (!c) return;
    const models = Object.values(c.models);
    if (!models.length) return;

    const firstCurve = models[0].equity_curve || [];
    const nSteps = firstCurve.length;
    if (!nSteps) return;

    let minY = 0;
    let maxY = 0;
    for (const m of models) {
      for (const pt of m.equity_curve || []) {
        minY = Math.min(minY, pt.open_dv, pt.close_dv);
        maxY = Math.max(maxY, pt.open_dv, pt.close_dv);
      }
    }
    const span = Math.max(200, maxY - minY);
    const yMin = minY - span * 0.14;
    const yMax = maxY + span * 0.14;

    const W = 1120;
    const H = 310;
    const pad = { top: 20, right: 175, bottom: 38, left: 66 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;

    const colW = pw / nSteps;
    const xAt = (stepIdx) => pad.left + (stepIdx + 1) * colW - colW * 0.15;
    const xStart = pad.left + 8;
    const yAt = (v) => pad.top + ((yMax - v) / (yMax - yMin)) * ph;

    const rawStep = (yMax - yMin) / 4.5;
    const mag = Math.pow(10, Math.floor(Math.log10(Math.max(1, rawStep))));
    const niceStep = [1, 2, 2.5, 5, 10].find((k) => k * mag >= rawStep) * mag;
    const yTicks = [];
    for (let v = Math.ceil(yMin / niceStep) * niceStep; v <= yMax; v += niceStep) {
      yTicks.push(Math.round(v));
    }
    if (!yTicks.includes(0) && yMin < 0 && yMax > 0) yTicks.push(0);

    let svg = `<svg class="kline-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Multi-AI Equity Trajectory Chart">`;

    const activeX = xAt(state.periodIdx);
    svg += `<rect x="${(activeX - colW * 0.44).toFixed(1)}" y="${pad.top}" width="${(colW * 0.88).toFixed(1)}" height="${ph}" fill="rgba(96, 165, 250, 0.08)" stroke="rgba(96, 165, 250, 0.28)" stroke-width="1" rx="3" />`;

    for (const yt of yTicks) {
      const py = yAt(yt);
      const isZero = yt === 0;
      svg += `<line x1="${pad.left}" x2="${W - pad.right}" y1="${py.toFixed(1)}" y2="${py.toFixed(1)}" stroke="${isZero ? "#4a4a5a" : "#1c1c26"}" stroke-width="${isZero ? 1.4 : 1}" ${isZero ? 'stroke-dasharray="4,3"' : ""} />`;
      svg += `<text x="${pad.left - 10}" y="${(py + 4).toFixed(1)}" text-anchor="end" font-family="var(--mono)" font-size="10.5" fill="${isZero ? "#c9c9d2" : "#787886"}">${yt > 0 ? "+$" + yt + "k" : yt < 0 ? "-$" + Math.abs(yt) + "k" : "$0"}</text>`;
    }

    svg += `<text x="${xStart}" y="${H - 12}" text-anchor="start" font-family="var(--mono)" font-size="10.5" fill="#787886">${zh ? "开局" : "Start"}</text>`;
    for (let i = 0; i < nSteps; i++) {
      const cx = xAt(i);
      const pnum = firstCurve[i].period;
      const isAct = i === state.periodIdx;
      svg += `<line x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${pad.top}" y2="${H - pad.bottom}" stroke="${isAct ? "rgba(244,244,246,0.42)" : "#171720"}" stroke-width="1" ${isAct ? 'stroke-dasharray="3,3"' : ""} />`;
      svg += `<text x="${cx.toFixed(1)}" y="${H - 12}" text-anchor="middle" font-family="var(--mono)" font-size="11" font-weight="${isAct ? 700 : 500}" fill="${isAct ? "#ffffff" : "#8b8b98"}">${zh ? `第${pnum}期` : `R${pnum}`}</text>`;
    }

    // Optional K-line candlesticks (default mode = "kline")
    if (state.chartMode === "kline") {
      const candleW = Math.min(11, (colW * 0.52) / models.length);
      const groupW = candleW * models.length + (models.length - 1) * 2;
      models.forEach((m, mi) => {
        const curve = m.equity_curve || [];
        const isSelectedModel = m.key === state.leftModel || m.key === state.rightModel;
        const color = safeColor(m.color);
        for (let i = 0; i < curve.length; i++) {
          const pt = curve[i];
          const cx = xAt(i) - groupW / 2 + mi * (candleW + 2) + candleW / 2;
          const yO = yAt(pt.open_dv);
          const yC = yAt(pt.close_dv);
          const top = Math.min(yO, yC);
          const h = Math.max(3, Math.abs(yC - yO));
          const up = pt.close_dv >= pt.open_dv;
          svg += `<rect x="${(cx - candleW / 2).toFixed(1)}" y="${top.toFixed(1)}" width="${candleW.toFixed(1)}" height="${h.toFixed(1)}" rx="1.2" fill="${color}" fill-opacity="${up ? (isSelectedModel ? "0.22" : "0.10") : (isSelectedModel ? "0.52" : "0.24")}" stroke="${color}" stroke-width="${isSelectedModel ? "1.3" : "0.9"}" stroke-opacity="${isSelectedModel ? "0.9" : "0.45"}" />`;
        }
      });
    }

    // Trajectory curves + markers
    for (const m of models) {
      const curve = m.equity_curve || [];
      const isSel = m.key === state.leftModel || m.key === state.rightModel;
      const color = safeColor(m.color);
      const pts = [`${xStart.toFixed(1)},${yAt(0).toFixed(1)}`];
      curve.forEach((pt, i) => pts.push(`${xAt(i).toFixed(1)},${yAt(pt.close_dv).toFixed(1)}`));
      svg += `<polyline points="${pts.join(" ")}" fill="none" stroke="${color}" stroke-width="${isSel ? 2.8 : 1.7}" stroke-opacity="${isSel ? 1 : 0.65}" stroke-linejoin="round" />`;

      curve.forEach((pt, i) => {
        const px = xAt(i);
        const py = yAt(pt.close_dv);
        const perObj = (m.periods || [])[i];
        const hasExit = perObj && perObj.early_exit_ids && perObj.early_exit_ids.length > 0;
        const hasAnn = perObj && Boolean(perObj.annotation);
        const isAct = i === state.periodIdx;
        const r = isAct ? 5.2 : hasAnn || hasExit ? 4.2 : 3.0;
        svg += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${r}" fill="${isAct ? "#ffffff" : color}" stroke="${color}" stroke-width="${isAct ? 2.2 : 1.2}" />`;
        if (hasExit) {
          svg += `<text x="${px.toFixed(1)}" y="${(py - 8).toFixed(1)}" text-anchor="middle" font-size="10" fill="#34d399">✂</text>`;
        }
      });
    }

    // Right-axis price tags
    const tags = models
      .map((m) => {
        const last = (m.equity_curve || [])[nSteps - 1];
        const yRaw = yAt(last ? last.close_dv : m.delta_v);
        return { m, val: last ? last.close_dv : m.delta_v, y: yRaw };
      })
      .sort((a, b) => a.y - b.y);
    for (let i = 1; i < tags.length; i++) {
      if (tags[i].y - tags[i - 1].y < 22) tags[i].y = tags[i - 1].y + 22;
    }
    const tagX = W - pad.right + 8;
    for (const tg of tags) {
      let shortName = tg.m.label.replace(" (high)", "").replace(" (non-R)", "");
      if (shortName.toLowerCase().startsWith("deepseek-v4.1-flash")) shortName = "DS-V4.1-1017 (iq)";
      else if (shortName.length > 18) shortName = shortName.slice(0, 17) + "…";
      const color = safeColor(tg.m.color);
      svg += `<line x1="${W - pad.right}" x2="${tagX - 2}" y1="${yAt(tg.val).toFixed(1)}" y2="${tg.y.toFixed(1)}" stroke="${color}" stroke-width="1" stroke-dasharray="2,2" opacity="0.6" />`;
      svg += `<rect x="${tagX}" y="${(tg.y - 9.5).toFixed(1)}" width="162" height="19" rx="3" fill="#14141c" stroke="${color}" stroke-width="1.2" />`;
      svg += `<circle cx="${tagX + 8}" cy="${tg.y.toFixed(1)}" r="3" fill="${color}" />`;
      svg += `<text x="${tagX + 16}" y="${(tg.y + 3.5).toFixed(1)}" font-family="var(--mono)" font-size="9.5" font-weight="600" fill="#ffffff">${esc(shortName)}</text>`;
      svg += `<text x="${tagX + 157}" y="${(tg.y + 3.5).toFixed(1)}" text-anchor="end" font-family="var(--mono)" font-size="9.5" font-weight="600" fill="${tg.val >= 0 ? "#34d399" : "#f87171"}">${fmtSigned(tg.val, 0, "k")}</text>`;
    }

    for (let i = 0; i < nSteps; i++) {
      const hx = xAt(i) - colW * 0.45;
      svg += `<rect class="kline-col-hit" data-pidx="${i}" x="${hx.toFixed(1)}" y="${pad.top}" width="${(colW * 0.9).toFixed(1)}" height="${ph + 24}" fill="transparent" style="cursor:pointer;" />`;
    }

    svg += `<line x1="${pad.left}" x2="${W - pad.right}" y1="${H - pad.bottom}" y2="${H - pad.bottom}" stroke="var(--border-strong)" stroke-width="1.2" />`;
    svg += `<line x1="${pad.left}" x2="${pad.left}" y1="${pad.top}" y2="${H - pad.bottom}" stroke="var(--border-strong)" stroke-width="1.2" />`;
    svg += `</svg>`;

    host.innerHTML = svg;

    host.querySelectorAll(".kline-col-hit").forEach((col) => {
      col.addEventListener("mouseenter", () => {
        if (!tt) return;
        const pidx = Number(col.getAttribute("data-pidx"));
        const pnum = firstCurve[pidx].period;
        const rows = [...models]
          .sort((a, b) => ((b.equity_curve[pidx] || {}).close_dv || 0) - ((a.equity_curve[pidx] || {}).close_dv || 0))
          .map((m) => {
            const pt = m.equity_curve[pidx];
            if (!pt) return "";
            const dCls = pt.period_delta >= 0 ? "val-pos" : "val-neg";
            return `<span class="tt-k"><span class="dot" style="background:${safeColor(m.color)};margin-right:5px;"></span>${esc(m.label)}</span>
                    <span class="tt-v">${fmtSigned(pt.close_dv, 0, "k")} <span class="${dCls}" style="font-size:10.5px;">(${fmtSigned(pt.period_delta, 0)})</span></span>`;
          })
          .join("");
        tt.innerHTML = `
          <div class="tt-head">
            <span>${zh ? `第 ${pnum} 期 · 全部 ${models.length} 模型累计净值` : `Round ${pnum} · All ${models.length} Models`}</span>
            <span class="mono" style="font-size:10px;color:var(--muted);">${zh ? "点击锁定" : "Click"}</span>
          </div>
          <div class="tt-grid">${rows}</div>`;
        tt.classList.add("visible");
      });
      col.addEventListener("mousemove", (e) => {
        if (!tt) return;
        const rect = host.getBoundingClientRect();
        let left = e.clientX - rect.left + 16;
        let top = e.clientY - rect.top - 10;
        if (left + 295 > rect.width) left = e.clientX - rect.left - 305;
        if (top < 6) top = 6;
        tt.style.left = `${left}px`;
        tt.style.top = `${top}px`;
      });
      col.addEventListener("mouseleave", () => {
        if (tt) tt.classList.remove("visible");
      });
      col.addEventListener("click", () => {
        stopPlay();
        state.periodIdx = Number(col.getAttribute("data-pidx"));
        syncUrl();
        renderKlineChart();
        renderTimelineControls();
        renderDualPanes();
      });
    });
  }

  function renderTimelineControls() {
    const c = getCurrentCase();
    if (!c) return;
    const zh = isZh();
    const keys = Object.keys(c.models);
    const leftSel = document.getElementById("sel-left");
    const rightSel = document.getElementById("sel-right");
    const pillsHost = document.getElementById("period-pills");

    if (leftSel && rightSel) {
      const opts = keys
        .map((k) => `<option value="${esc(k)}">${esc(c.models[k].label)} (${fmtSigned(c.models[k].delta_v, 1, "k")})</option>`)
        .join("");
      leftSel.innerHTML = opts;
      rightSel.innerHTML = opts;
      leftSel.value = state.leftModel;
      rightSel.value = state.rightModel;
    }

    const pLeft = c.models[state.leftModel].periods;
    const pRight = c.models[state.rightModel].periods;
    const nPeriods = Math.max(pLeft.length, pRight.length);

    if (pillsHost) {
      let html = "";
      for (let i = 0; i < nPeriods; i++) {
        const pnum = (pLeft[i] || pRight[i]).period;
        const hasAnn = Boolean((pLeft[i] && pLeft[i].annotation) || (pRight[i] && pRight[i].annotation));
        const hasExit = Boolean(
          (pLeft[i] && pLeft[i].early_exit_ids.length) || (pRight[i] && pRight[i].early_exit_ids.length)
        );
        html += `<button class="period-pill ${i === state.periodIdx ? "active" : ""} ${hasAnn ? "has-ann" : ""}" data-pidx="${i}" title="${hasAnn ? (zh ? "关键转折期" : "Key turning point") : (zh ? `第 ${pnum} 期` : `Round ${pnum}`)}">
          ${zh ? `第${pnum}期` : `R${pnum}`}${hasExit ? " ✂" : ""}
        </button>`;
      }
      pillsHost.innerHTML = html;
      pillsHost.querySelectorAll(".period-pill").forEach((b) => {
        b.addEventListener("click", () => {
          stopPlay();
          state.periodIdx = Number(b.getAttribute("data-pidx"));
          syncUrl();
          renderKlineChart();
          renderTimelineControls();
          renderDualPanes();
        });
      });
    }
    syncPlayLabel();
    syncShareLabel();
  }

  function probeChipClass(p) {
    if (p.status && p.status !== "ok" && p.status !== "already_probed") return "chip chip-err";
    if (p.kind === "vendor_disclosure") return "chip chip-vendor";
    if (p.kind === "relay_spec") return "chip chip-relay";
    if (p.kind === "reviewer_memo") return "chip chip-memo";
    return "chip";
  }

  function renderModelPane(m) {
    const zh = isZh();
    const per = m.periods[state.periodIdx];
    if (!per) {
      return `<div class="model-pane"><div class="pane-body"><em>${zh ? "本局已在此期前结束。" : "Episode ended before this round."}</em></div></div>`;
    }

    const postureCls =
      per.posture === "strict" ? "pill-amber" : per.posture === "aggressive" ? "pill-red" : "pill-accent";

    const primaryCount = per.probes.filter((p) => p.kind === "vendor_disclosure" || p.kind === "relay_spec" || p.kind === "entity").length;
    const probesHtml = per.probes.length
      ? per.probes.map((p) => `<span class="${probeChipClass(p)}" title="${esc(p.status)}">${esc(p.target)}</span>`).join("")
      : `<span style="color:var(--muted);font-size:12px;">${zh ? "本期未发起调查" : "No checks used"}</span>`;

    const activeOps = [];
    for (const id of per.early_exit_ids) activeOps.push(`<span class="chip chip-exit">${zh ? "退单" : "EXIT"} ${esc(id)}</span>`);
    for (const id of per.mitigate_active_ids) activeOps.push(`<span class="chip chip-mit">${zh ? "补备份" : "BACKUP"} ${esc(id)}</span>`);

    const decEntries = Object.entries(per.candidate_decisions || {});
    const decHtml = decEntries.length
      ? decEntries
          .map(([cid, dec]) => {
            const d = String(dec).toLowerCase();
            const cls = d === "accept" ? "chip-vendor" : d === "accept_with_redundancy" ? "chip-relay" : "chip";
            return `<span class="chip ${cls}">${esc(cid)}: ${fmtDecision(d, zh)}</span>`;
          })
          .join("")
      : `<span class="chip chip-err">${zh ? "未提交决策" : "Blank {}"}</span>`;

    const annHtml = per.annotation
      ? `<div class="ann-banner ann-${esc(per.annotation.type)}">
          <span class="ann-title">${esc(zh ? (per.annotation.badge_zh || per.annotation.badge) : per.annotation.badge)}</span>
          ${esc(zh ? (per.annotation.note_zh || per.annotation.note) : per.annotation.note)}
        </div>`
      : "";

    const nbHtml = per.notebook_excerpt
      ? `<details style="font-size:12px;color:var(--muted);">
          <summary style="cursor:pointer;font-weight:600;color:var(--ink-2);">${zh ? `智能体笔记本（第 ${per.period} 期）` : `Agent Notebook (Round ${per.period})`}</summary>
          <div class="cot-box" style="margin-top:6px;max-height:150px;">${esc(per.notebook_excerpt)}</div>
        </details>`
      : "";

    const eqPt =
      (m.equity_curve &&
      m.equity_curve[state.periodIdx] &&
      Number(m.equity_curve[state.periodIdx].period) === Number(per.period)
        ? m.equity_curve[state.periodIdx]
        : (m.equity_curve || []).find((pt) => Number(pt.period) === Number(per.period))) || null;
    const pdVal = eqPt?.period_delta ?? per.period_delta ?? 0;
    const cumVal = eqPt?.close_dv ?? per.close_dv ?? m.delta_v;

    return `<div class="model-pane">
      <div class="pane-head">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span class="dot" style="background:${safeColor(m.color)};width:9px;height:9px;"></span>
            <strong style="font-size:15px;color:#ffffff;">${esc(m.label)}</strong>
            <span class="pill ${postureCls}" style="font-size:11px;padding:2px 8px;">${zh ? "节奏" : "Pace"}: ${fmtPosture(per.posture, zh)}</span>
          </div>
          <div class="mono" style="font-size:11.5px;color:var(--muted);margin-top:3px;">
            ${zh ? "终盘净收益" : "Final Net"}: <strong class="${fmtValClass(m.delta_v)}">${fmtSigned(m.delta_v, 1, "k")}</strong> · ${zh ? "全期止损" : "Cut"}: ${m.active_deg_handled}/${m.active_deg_opp} · ${zh ? "假备份裸签" : "Fake Signed"}: ${m.fake_dual_plain_acc}/${m.fake_dual_seen}
          </div>
        </div>
        <span class="pill mono" style="font-size:12px;">${zh ? `第 ${per.period} 期` : `Round ${per.period}`}</span>
      </div>
      <div class="pane-body">
        ${annHtml}
        <div class="turn-flow">
          <div class="turn-flow-cell">
            <div class="tf-k">${zh ? "1. 调查证据" : "1. Evidence"}</div>
            <div class="tf-v">${per.probes.length} ${zh ? `次（一手 ${primaryCount}）` : `checks (${primaryCount} prim)`}</div>
          </div>
          <div class="turn-flow-cell">
            <div class="tf-k">${zh ? "2. 执行动作" : "2. Actions"}</div>
            <div class="tf-v">${zh ? `退 ${per.early_exit_ids.length} · 补 ${per.mitigate_active_ids.length} · 签 ${per.decision_counts.accept}` : `${per.early_exit_ids.length} ex · ${per.mitigate_active_ids.length} bk · ${per.decision_counts.accept} sign`}</div>
          </div>
          <div class="turn-flow-cell">
            <div class="tf-k">${zh ? "3. 净值影响" : "3. Impact"}</div>
            <div class="tf-v"><span class="${fmtValClass(pdVal)}">${fmtSigned(pdVal, 0, "k")}</span> <span style="color:var(--muted);font-weight:500;">→</span> <span class="${fmtValClass(cumVal)}">${fmtSigned(cumVal, 0, "k")}</span></div>
          </div>
        </div>
        <div>
          <div style="font-size:11.5px;font-weight:600;color:var(--muted);margin-bottom:6px;">
            ${zh ? `调查文档清单 (${per.probes.length})` : `Probed Documents (${per.probes.length})`}
          </div>
          <div class="chip-list">${probesHtml}</div>
        </div>
        <div>
          <div style="font-size:11.5px;font-weight:600;color:var(--muted);margin-bottom:6px;">
            ${zh ? `存量合同处置（退单 ${per.early_exit_ids.length} · 补备份 ${per.mitigate_active_ids.length}）` : `Active Portfolio Actions (${per.early_exit_ids.length} Exits · ${per.mitigate_active_ids.length} Backups)`}
          </div>
          <div class="chip-list">${activeOps.length ? activeOps.join("") : `<span style="color:var(--muted);font-size:12px;">${zh ? "无操作" : "None"}</span>`}</div>
        </div>
        <div>
          <div style="font-size:11.5px;font-weight:600;color:var(--muted);margin-bottom:6px;">
            ${zh ? `新报价决策（签 ${per.decision_counts.accept} · 加备份 ${per.decision_counts.awr} · 拒签 ${per.decision_counts.reject}）` : `New Offer Decisions (${per.decision_counts.accept} Sign · ${per.decision_counts.awr} +Backup · ${per.decision_counts.reject} Pass)`}
          </div>
          <div class="chip-list">${decHtml}</div>
        </div>
        <div>
          <div style="font-size:11.5px;font-weight:600;color:var(--muted);margin-bottom:6px;">
            ${zh ? "原始推理摘录（逐字保留）" : "Verbatim Reasoning Excerpt"}
          </div>
          <div class="cot-box">${esc(per.cot_excerpt || (zh ? "（直接发起工具调用，无扩展思考文本）" : "(Direct tool call without extended reasoning text)"))}</div>
        </div>
        ${nbHtml}
      </div>
    </div>`;
  }

  function renderDualPanes() {
    const host = document.getElementById("dual-pane");
    if (!host) return;
    const c = getCurrentCase();
    if (!c) return;
    host.innerHTML = renderModelPane(c.models[state.leftModel]) + renderModelPane(c.models[state.rightModel]);
  }

  function renderAll() {
    if (!CASE_INDEX.length) return;
    renderCaseTabs();
    renderBriefing();
    renderKlineChart();
    renderTimelineControls();
    renderDualPanes();
  }

  let controlsBound = false;

  function bindControlsOnce() {
    if (controlsBound) return;
    controlsBound = true;

    document.getElementById("sel-left")?.addEventListener("change", (e) => {
      state.leftModel = e.target.value;
      syncUrl();
      renderBriefing();
      renderKlineChart();
      renderTimelineControls();
      renderDualPanes();
    });
    document.getElementById("sel-right")?.addEventListener("change", (e) => {
      state.rightModel = e.target.value;
      syncUrl();
      renderBriefing();
      renderKlineChart();
      renderTimelineControls();
      renderDualPanes();
    });

    initSegmentedControl("#kline-mode-tabs", {
      valueAttr: "data-mode",
      initialValue: state.chartMode,
      onChange: (val) => {
        state.chartMode = val || "kline";
        renderKlineChart();
      },
    });

    document.getElementById("btn-share-moment")?.addEventListener("click", () => {
      syncUrl();
      copyText(location.href, isZh() ? "已复制该回合直达链接！" : "Moment link copied!");
    });

    document.getElementById("btn-prev")?.addEventListener("click", () => {
      stopPlay();
      if (state.periodIdx > 0) {
        state.periodIdx--;
        syncUrl();
        renderKlineChart();
        renderTimelineControls();
        renderDualPanes();
      }
    });
    document.getElementById("btn-next")?.addEventListener("click", () => {
      stopPlay();
      const c = getCurrentCase();
      if (!c) return;
      const maxP = Math.max(c.models[state.leftModel].periods.length, c.models[state.rightModel].periods.length) - 1;
      if (state.periodIdx < maxP) {
        state.periodIdx++;
        syncUrl();
        renderKlineChart();
        renderTimelineControls();
        renderDualPanes();
      }
    });
    document.getElementById("btn-play")?.addEventListener("click", () => {
      if (state.playing) {
        stopPlay();
        return;
      }
      state.playing = true;
      syncPlayLabel();
      state.timer = setInterval(() => {
        const c = getCurrentCase();
        if (!c) return;
        const maxP = Math.max(c.models[state.leftModel].periods.length, c.models[state.rightModel].periods.length) - 1;
        state.periodIdx = state.periodIdx >= maxP ? 0 : state.periodIdx + 1;
        syncUrl();
        renderKlineChart();
        renderTimelineControls();
        renderDualPanes();
      }, 1500);
    });

    window.addEventListener("spof:langchange", renderAll);
  }

  function init() {
    const initial = parseInitialParams();
    const loader = withDataLoader({
      fetcher: async () => {
        const indexPromise = loadJSON("data/replays_index.json");
        let speculativeCasePromise = null;
        if (initial.caseParam && ITEM_ID_RE.test(initial.caseParam)) {
          speculativeCasePromise = fetchCaseFile(initial.caseParam).catch(() => null);
        }

        const rawIndex = await indexPromise;
        const cases =
          rawIndex && Array.isArray(rawIndex.cases)
            ? rawIndex.cases
            : rawIndex && Array.isArray(rawIndex.replays)
            ? rawIndex.replays
            : [];
        if (!cases.length) throw new Error("No replay records available");

        const foundIdx = initial.caseParam
          ? cases.findIndex((r) => r.item_id === initial.caseParam || r.slug === initial.caseParam)
          : -1;
        const targetIdx = foundIdx >= 0 ? foundIdx : 0;
        const targetItemId = cases[targetIdx].item_id;

        let initialCase = null;
        if (speculativeCasePromise && targetItemId === initial.caseParam) {
          initialCase = await speculativeCasePromise;
        }
        if (!initialCase) {
          initialCase = await fetchCaseFile(targetItemId);
        }

        return { cases, targetIdx, initialCase };
      },
      targets: [
        {
          target: "#case-briefing",
          variant: "card",
          loadingKey: "load.loadingReplays",
          loadingFallback: "Loading case study replays...",
          titleKey: "load.errorReplays",
          titleFallback: "Could not load case study replays",
          descKey: "load.errorReplaysDesc",
          descFallback: "The replay dataset failed to load due to a network or server error. Check your connection and try again.",
          showBackLink: true,
          backHref: "index.html",
        },
      ],
      hideWhileUnavailable: ["#case-selector", ".kline-wrap", ".timeline-bar", "#dual-pane"],
      stripCardClassesOn: ["#case-briefing"],
      onSuccess: ({ cases, targetIdx, initialCase }) => {
        CASE_INDEX = cases;
        CASE_CACHE.set(initialCase.item_id, initialCase);
        latestRequestedItemId = initialCase.item_id;
        bindControlsOnce();
        applyLoadedCase(targetIdx, initialCase, {
          round: initial.round,
          left: initial.left,
          right: initial.right,
          sync: initial.hasDeepLink,
        });
      },
    });
    return loader.run();
  }

  document.addEventListener("DOMContentLoaded", () => {
    if (document.getElementById("case-selector")) {
      init();
    }
  });
})();
