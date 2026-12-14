/* Multi-AI K-Line / Line Equity Chart + Deep-Linked Side-by-Side Case Study Viewer */
(function () {
  const { esc, safeColor, fmtSigned, fmtValClass, loadJSON, copyText } = window.SPOF;
  const isZh = () => window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh";

  let REPLAYS = [];
  let state = {
    caseIdx: 0,
    periodIdx: 0,
    leftModel: null,
    rightModel: null,
    chartMode: "kline", // kline | line
    modelFilter: "all", // all | llm | dm
    auditOpen: true,
    showAllContracts: false,
    expandedPanes: { left: false, right: false },
    playing: false,
    timer: null,
  };

  function getCurrentCase() {
    return REPLAYS[state.caseIdx];
  }

  function getFilteredModels(c) {
    const all = Object.values(c.models || {});
    if (state.modelFilter === "llm") {
      const res = all.filter((m) => !m.is_decision_model);
      return res.length ? res : all;
    }
    if (state.modelFilter === "dm") {
      const res = all.filter((m) => Boolean(m.is_decision_model));
      return res.length ? res : all;
    }
    return all;
  }

  function modelDotHtml(m, sizePx) {
    const color = safeColor(m.color);
    if (m.is_decision_model) {
      return `<span class="model-dot-diamond" style="background:${color};"></span>`;
    }
    const sz = sizePx ? `width:${sizePx}px;height:${sizePx}px;` : "";
    return `<span class="dot" style="background:${color};${sz}"></span>`;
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

  function selectCase(idx, opts = {}) {
    stopPlay();
    state.caseIdx = Math.max(0, Math.min(REPLAYS.length - 1, idx));
    const c = getCurrentCase();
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
    state.showAllContracts = false;
    state.expandedPanes = { left: false, right: false };

    if (opts.sync !== false) syncUrl();
    renderAll();
  }

  function fmtCaseRange(c, zh) {
    const vals = Object.values(c.models).map((m) => Number(m.delta_v));
    const maxV = Math.max(...vals);
    const minV = Math.min(...vals);
    const fmtZh = (v) => (v >= 0 ? `+$${Math.round(v).toLocaleString()}k` : `-$${Math.round(Math.abs(v)).toLocaleString()}k`);
    const fmtEn = (v) => (v >= 0 ? `+$${Math.round(v).toLocaleString()}k` : `-$${Math.round(Math.abs(v)).toLocaleString()}k`);
    if (zh) return `最高 ${fmtZh(maxV)} · 最低 ${fmtZh(minV)}`;
    return `Best ${fmtEn(maxV)} · Lowest ${fmtEn(minV)}`;
  }

  function renderCaseTabs() {
    const host = document.getElementById("case-selector");
    if (!host) return;
    const zh = isZh();
    host.innerHTML = REPLAYS.map(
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
    const stressedHtml = c.stressed_nodes.length
      ? c.stressed_nodes
          .map(
            (n) =>
              `<span class="pill ${n.state === "ALERT" ? "pill-red" : "pill-amber"}" style="font-size:11px;padding:2px 8px;">${esc(n.name)}（${n.state === "ALERT" ? (zh ? "故障" : "OUTAGE") : (zh ? "预警" : "WATCH")}）</span>`
          )
          .join(" ")
      : `<span class="pill pill-green" style="font-size:11px;">${zh ? "开局 10 家上游全部健康" : "All 10 upstreams healthy at start"}</span>`;

    const allModels = Object.values(c.models);
    const llmCount = allModels.filter((m) => !m.is_decision_model).length;
    const dmCount = allModels.filter((m) => Boolean(m.is_decision_model)).length;
    const visibleModels = getFilteredModels(c).sort((a, b) => b.delta_v - a.delta_v);

    const scoreStrip = visibleModels
      .map((m) => {
        const isSel = m.key === state.leftModel || m.key === state.rightModel;
        const color = safeColor(m.color);
        const dmCls = m.is_decision_model ? "score-pill-dm" : "";
        const selCls = isSel ? "selected" : "";
        const dmTag = m.is_decision_model
          ? `<span class="mono" style="font-size:9.5px;color:#22d3ee;font-weight:700;">DM</span>`
          : "";
        return `<button type="button" class="score-pill-btn ${dmCls} ${selCls}" data-mkey="${esc(m.key)}" style="${isSel ? `border-color:${color};` : ""}" title="${zh ? "点击切换至右侧对比" : "Click to inspect in comparison pane"}">
          ${modelDotHtml(m)}
          <strong>${esc(m.label)}</strong>${dmTag}:
          <span class="num ${fmtValClass(m.delta_v)}">${fmtSigned(m.delta_v, 1, "k")}</span>
          <span class="mono" style="font-size:10.5px;color:var(--muted);">(${zh ? `退${m.early_exits}/补${m.active_mitigations}` : `${m.early_exits}ex/${m.active_mitigations}bk`})</span>
        </button>`;
      })
      .join("");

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
      <div style="margin-bottom:12px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;">
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;">
          <span style="font-size:12px;font-weight:600;color:var(--muted);margin-right:4px;">${zh ? "开局异常上游：" : "Stressed Upstreams at Start:"}</span>
          ${stressedHtml}
        </div>
        <div class="tab-group" id="replay-model-filter" role="tablist" aria-label="${zh ? "模型类别筛选" : "Model family filter"}">
          <button type="button" class="tab-btn ${state.modelFilter === "all" ? "active" : ""}" data-filter="all">${zh ? `全部 ${allModels.length}` : `All ${allModels.length}`}</button>
          <button type="button" class="tab-btn ${state.modelFilter === "llm" ? "active" : ""}" data-filter="llm">${zh ? `LLM (${llmCount})` : `LLMs (${llmCount})`}</button>
          <button type="button" class="tab-btn ${state.modelFilter === "dm" ? "active" : ""}" data-filter="dm">${zh ? `决策模型 (${dmCount})` : `Decision Models (${dmCount})`}</button>
        </div>
      </div>
      <div class="score-strip-wrap">
        ${scoreStrip}
      </div>`;

    host.querySelectorAll("#replay-model-filter .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.modelFilter = btn.getAttribute("data-filter") || "all";
        renderBriefing();
        renderKlineChart();
      });
    });

    host.querySelectorAll(".score-pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mkey = btn.getAttribute("data-mkey");
        if (!mkey || !c.models[mkey]) return;
        if (mkey === state.rightModel) {
          const prevLeft = state.leftModel;
          state.leftModel = state.rightModel;
          state.rightModel = prevLeft;
        } else if (mkey !== state.leftModel) {
          state.rightModel = mkey;
        }
        syncUrl();
        renderBriefing();
        renderKlineChart();
        renderAuditDrawer();
        renderTimelineControls();
        renderDualPanes();
      });
    });
  }

  /* Multi-AI Equity Chart: K-Line (default) or clean Line trajectory */
  function renderKlineChart() {
    const host = document.getElementById("replay-kline-chart");
    const tt = document.getElementById("replay-kline-tooltip");
    if (!host) return;
    const zh = isZh();
    const c = getCurrentCase();
    const models = getFilteredModels(c);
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
    const H = Math.max(310, 74 + models.length * 23);
    const pad = { top: 20, right: 184, bottom: 38, left: 66 };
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
      const candleW = Math.max(4, Math.min(11, (colW * 0.58) / models.length));
      const gap = models.length > 7 ? 1.2 : 2;
      const groupW = candleW * models.length + (models.length - 1) * gap;
      models.forEach((m, mi) => {
        const curve = m.equity_curve || [];
        const isSelectedModel = m.key === state.leftModel || m.key === state.rightModel;
        const color = safeColor(m.color);
        for (let i = 0; i < curve.length; i++) {
          const pt = curve[i];
          const cx = xAt(i) - groupW / 2 + mi * (candleW + gap) + candleW / 2;
          const yO = yAt(pt.open_dv);
          const yC = yAt(pt.close_dv);
          const top = Math.min(yO, yC);
          const h = Math.max(3, Math.abs(yC - yO));
          const up = pt.close_dv >= pt.open_dv;
          svg += `<rect x="${(cx - candleW / 2).toFixed(1)}" y="${top.toFixed(1)}" width="${candleW.toFixed(1)}" height="${h.toFixed(1)}" rx="1.2" fill="${color}" fill-opacity="${up ? (isSelectedModel ? "0.24" : "0.10") : (isSelectedModel ? "0.52" : "0.22")}" stroke="${color}" stroke-width="${isSelectedModel ? "1.3" : "0.8"}" stroke-opacity="${isSelectedModel ? "0.9" : "0.42"}" />`;
        }
      });
    }

    // Trajectory curves + markers (dashed + diamonds for Decision Models)
    for (const m of models) {
      const curve = m.equity_curve || [];
      const isSel = m.key === state.leftModel || m.key === state.rightModel;
      const isDM = Boolean(m.is_decision_model);
      const color = safeColor(m.color);
      const pts = [`${xStart.toFixed(1)},${yAt(0).toFixed(1)}`];
      curve.forEach((pt, i) => pts.push(`${xAt(i).toFixed(1)},${yAt(pt.close_dv).toFixed(1)}`));
      svg += `<polyline points="${pts.join(" ")}" fill="none" stroke="${color}" stroke-width="${isSel ? 2.8 : 1.7}" stroke-opacity="${isSel ? 1 : 0.68}" ${isDM ? 'stroke-dasharray="5 3"' : ""} stroke-linejoin="round" />`;

      curve.forEach((pt, i) => {
        const px = xAt(i);
        const py = yAt(pt.close_dv);
        const perObj = (m.periods || [])[i];
        const hasExit = perObj && perObj.early_exit_ids && perObj.early_exit_ids.length > 0;
        const hasAnn = perObj && Boolean(perObj.annotation);
        const isAct = i === state.periodIdx;
        const r = isAct ? 5.2 : hasAnn || hasExit ? 4.2 : 3.0;
        if (isDM) {
          const d = r + 0.8;
          const dPts = `${px.toFixed(1)},${(py - d).toFixed(1)} ${(px + d).toFixed(1)},${py.toFixed(1)} ${px.toFixed(1)},${(py + d).toFixed(1)} ${(px - d).toFixed(1)},${py.toFixed(1)}`;
          svg += `<polygon points="${dPts}" fill="${isAct ? "#ffffff" : color}" stroke="${color}" stroke-width="${isAct ? 2.0 : 1.2}" />`;
        } else {
          svg += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${r}" fill="${isAct ? "#ffffff" : color}" stroke="${color}" stroke-width="${isAct ? 2.2 : 1.2}" />`;
        }
        if (hasExit) {
          svg += `<text x="${px.toFixed(1)}" y="${(py - 8).toFixed(1)}" text-anchor="middle" font-size="10" fill="#34d399">✂</text>`;
        }
      });
    }

    // Right-axis price tags with collision-free clamping
    const tagSpacing = 21;
    const minTagY = pad.top + 8;
    const maxTagY = H - pad.bottom - 6;
    const tags = models
      .map((m) => {
        const last = (m.equity_curve || [])[nSteps - 1];
        const yRaw = yAt(last ? last.close_dv : m.delta_v);
        return { m, val: last ? last.close_dv : m.delta_v, y: Math.max(minTagY, Math.min(maxTagY, yRaw)) };
      })
      .sort((a, b) => a.y - b.y);
    for (let i = 1; i < tags.length; i++) {
      if (tags[i].y - tags[i - 1].y < tagSpacing) tags[i].y = tags[i - 1].y + tagSpacing;
    }
    if (tags.length && tags[tags.length - 1].y > maxTagY) {
      tags[tags.length - 1].y = maxTagY;
      for (let i = tags.length - 2; i >= 0; i--) {
        if (tags[i + 1].y - tags[i].y < tagSpacing) tags[i].y = tags[i + 1].y - tagSpacing;
      }
    }

    const tagX = W - pad.right + 8;
    for (const tg of tags) {
      let shortName = tg.m.label.replace(" (high)", "").replace(" (non-R)", "");
      if (shortName.toLowerCase().startsWith("deepseek-v4.1-flash")) shortName = "DS-V4.1-1017 (iq)";
      else if (shortName.length > 18) shortName = shortName.slice(0, 17) + "…";
      const color = safeColor(tg.m.color);
      svg += `<line x1="${W - pad.right}" x2="${tagX - 2}" y1="${yAt(tg.val).toFixed(1)}" y2="${tg.y.toFixed(1)}" stroke="${color}" stroke-width="1" stroke-dasharray="2,2" opacity="0.6" />`;
      svg += `<rect x="${tagX}" y="${(tg.y - 9.5).toFixed(1)}" width="170" height="19" rx="3" fill="#14141c" stroke="${color}" stroke-width="1.2" />`;
      if (tg.m.is_decision_model) {
        const dx = tagX + 8;
        const dy = tg.y;
        svg += `<polygon points="${dx},${(dy - 3.5).toFixed(1)} ${(dx + 3.5).toFixed(1)},${dy.toFixed(1)} ${dx},${(dy + 3.5).toFixed(1)} ${(dx - 3.5).toFixed(1)},${dy.toFixed(1)}" fill="${color}" />`;
      } else {
        svg += `<circle cx="${tagX + 8}" cy="${tg.y.toFixed(1)}" r="3" fill="${color}" />`;
      }
      svg += `<text x="${tagX + 16}" y="${(tg.y + 3.5).toFixed(1)}" font-family="var(--mono)" font-size="9.5" font-weight="600" fill="#ffffff">${esc(shortName)}</text>`;
      svg += `<text x="${tagX + 165}" y="${(tg.y + 3.5).toFixed(1)}" text-anchor="end" font-family="var(--mono)" font-size="9.5" font-weight="600" fill="${tg.val >= 0 ? "#34d399" : "#f87171"}">${fmtSigned(tg.val, 0, "k")}</text>`;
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
            const color = safeColor(m.color);
            const dot = m.is_decision_model
              ? `<span class="model-dot-diamond" style="background:${color};margin-right:5px;"></span>`
              : `<span class="dot" style="background:${color};margin-right:5px;"></span>`;
            return `<span class="tt-k">${dot}${esc(m.label)}</span>
                    <span class="tt-v">${fmtSigned(pt.close_dv, 0, "k")} <span class="${dCls}" style="font-size:10.5px;">(${fmtSigned(pt.period_delta, 0)})</span></span>`;
          })
          .join("");
        tt.innerHTML = `
          <div class="tt-head">
            <span>${zh ? `第 ${pnum} 期 · ${models.length} 个模型累计净值` : `Round ${pnum} · ${models.length} Models`}</span>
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
        if (left + 310 > rect.width) left = e.clientX - rect.left - 320;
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
        state.showAllContracts = false;
        syncUrl();
        renderKlineChart();
        renderAuditDrawer();
        renderTimelineControls();
        renderDualPanes();
      });
    });
  }

  /* Expandable Round Audit Context & Ground Truth Drawer */
  function renderAuditDrawer() {
    const host = document.getElementById("round-audit-drawer");
    if (!host) return;
    const zh = isZh();
    const c = getCurrentCase();
    const pnum = currentPeriodNum();
    const ctx = c && c.round_context ? c.round_context[String(pnum)] : null;
    if (!ctx) {
      host.innerHTML = "";
      host.style.display = "none";
      return;
    }
    host.style.display = "";

    const bulletins = ctx.bulletins || [];
    const stressedBulletins = bulletins.filter((b) => {
      const sev = String(b.severity || "").toLowerCase();
      return sev === "outage" || sev === "watch";
    });
    const probedDocsMap = ctx.probed_docs || {};
    const contracts = ctx.contracts || [];

    const leftM = c.models[state.leftModel];
    const rightM = c.models[state.rightModel];
    const leftPer = leftM ? leftM.periods[state.periodIdx] : null;
    const rightPer = rightM ? rightM.periods[state.periodIdx] : null;

    // Collect probed docs from selected left & right models in this round
    const probedByTarget = new Map();
    const addProbes = (m, per) => {
      if (!m || !per || !per.probes) return;
      for (const pr of per.probes) {
        const t = pr.target;
        if (!probedDocsMap[t]) continue;
        if (!probedByTarget.has(t)) probedByTarget.set(t, []);
        if (!probedByTarget.get(t).includes(m.label)) probedByTarget.get(t).push(m.label);
      }
    };
    addProbes(leftM, leftPer);
    addProbes(rightM, rightPer);

    let fallbackPeerDocs = false;
    if (probedByTarget.size === 0 && Object.keys(probedDocsMap).length > 0) {
      fallbackPeerDocs = true;
      Object.keys(probedDocsMap)
        .slice(0, 4)
        .forEach((t) => probedByTarget.set(t, []));
    }

    // Collect contract IDs touched by selected models this round
    const touchedIds = new Set();
    for (const per of [leftPer, rightPer]) {
      if (!per) continue;
      Object.keys(per.candidate_decisions || {}).forEach((id) => touchedIds.add(id));
      (per.early_exit_ids || []).forEach((id) => touchedIds.add(id));
      (per.mitigate_active_ids || []).forEach((id) => touchedIds.add(id));
    }

    const sortedContracts = [...contracts].sort((a, b) => {
      const aT = touchedIds.has(a.contract_id) ? 1 : 0;
      const bT = touchedIds.has(b.contract_id) ? 1 : 0;
      if (aT !== bT) return bT - aT;
      const aState = String(a.upstream_state || "").toLowerCase();
      const bState = String(b.upstream_state || "").toLowerCase();
      const aRisk = (a.is_fake_dual ? 4 : 0) + (aState === "outage" ? 3 : aState === "watch" ? 2 : 0) + (a.role === "candidate" ? 1 : 0);
      const bRisk = (b.is_fake_dual ? 4 : 0) + (bState === "outage" ? 3 : bState === "watch" ? 2 : 0) + (b.role === "candidate" ? 1 : 0);
      if (aRisk !== bRisk) return bRisk - aRisk;
      return a.contract_id.localeCompare(b.contract_id);
    });

    const visibleContracts = state.showAllContracts ? sortedContracts : sortedContracts.slice(0, 8);
    const fakeCount = contracts.filter((ct) => ct.is_fake_dual).length;

    const bulletinsHtml = stressedBulletins.length
      ? stressedBulletins
          .map((b) => {
            const sev = String(b.severity || "").toLowerCase();
            const sevLabel =
              sev === "outage"
                ? zh ? "故障 OUTAGE" : "OUTAGE"
                : zh ? "预警 WATCH" : "WATCH";
            const badgeCls = sev === "outage" ? "gt-badge-outage" : "gt-badge-watch";
            return `<div class="audit-bulletin sev-${esc(sev)}">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:5px;">
                <span class="mono" style="font-size:12px;font-weight:600;color:var(--text-color-kumo-strong);">${esc(b.upstream || b.upstream_id)}</span>
                <span class="gt-badge ${badgeCls}">${sevLabel}</span>
              </div>
              <div style="font-size:12.5px;color:var(--ink-2);line-height:1.48;">${esc(b.text)}</div>
            </div>`;
          })
          .join("")
      : `<div class="audit-bulletin">
          <div style="display:flex;align-items:center;gap:8px;">
            <span class="gt-badge gt-badge-healthy">${zh ? "全部健康" : "ALL HEALTHY"}</span>
            <span style="font-size:12.5px;color:var(--ink-2);">${zh ? `第 ${pnum} 期全部 10 家上游基础设施运行正常，无故障或预警公告。` : `All 10 upstream infrastructure providers reported healthy in Round ${pnum}.`}</span>
          </div>
        </div>`;

    const probedHtml =
      probedByTarget.size > 0
        ? Array.from(probedByTarget.entries())
            .map(([target, byModels]) => {
              const doc = probedDocsMap[target];
              const byTag = byModels.length
                ? `<span class="mono" style="font-size:10.5px;color:var(--text-color-kumo-info);">${zh ? "查证模型：" : "Probed by: "}${esc(byModels.join(", "))}</span>`
                : `<span class="mono" style="font-size:10.5px;color:var(--muted);">${zh ? "同回合 LLM 查证文档" : "Probed by LLM peers"}</span>`;
              return `<div class="audit-filing">
                <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px;">
                  <span class="mono" style="font-size:12px;font-weight:600;color:var(--text-color-kumo-strong);">${esc(doc.title || target)}</span>
                  ${byTag}
                </div>
                <blockquote>${esc(doc.text || "")}</blockquote>
              </div>`;
            })
            .join("")
        : `<div style="font-size:12.5px;color:var(--muted);padding:6px 0;">${zh ? "本回合未记录已查证的外部文档摘录。" : "No external filings were probed in this round."}</div>`;

    const gtRowsHtml = visibleContracts
      .map((ct) => {
        const isTouched = touchedIds.has(ct.contract_id);
        const roleBadge =
          ct.role === "candidate"
            ? `<span class="mono" style="font-size:10px;color:var(--accent);margin-left:4px;">${zh ? "新报价" : "OFFER"}</span>`
            : `<span class="mono" style="font-size:10px;color:var(--muted);margin-left:4px;">${zh ? "存量" : "ACTIVE"}</span>`;
        const cutCls = ct.is_fake_dual
          ? "val-neg"
          : ct.true_cut === 1
          ? "val-warn"
          : "val-pos";
        const uState = String(ct.upstream_state || "").toLowerCase();
        const stateBadgeCls =
          uState === "outage"
            ? "gt-badge-outage"
            : uState === "watch"
            ? "gt-badge-watch"
            : "gt-badge-healthy";
        const stateLabel =
          uState === "outage"
            ? zh ? "故障" : "OUTAGE"
            : uState === "watch"
            ? zh ? "预警" : "WATCH"
            : zh ? "健康" : "HEALTHY";
        return `<tr class="${isTouched ? "touched-row" : ""}">
          <td><strong>${esc(ct.contract_id)}</strong>${roleBadge}</td>
          <td>${ct.apparent_cut}</td>
          <td class="${cutCls}"><strong>${ct.true_cut}</strong>${ct.is_fake_dual ? (zh ? " (假双路)" : " (Fake Dual)") : ""}</td>
          <td><span class="gt-badge ${stateBadgeCls}">${stateLabel}</span></td>
          <td style="font-family:var(--sans);font-size:12px;">${esc(zh ? (ct.verdict_zh || ct.verdict) : ct.verdict)}</td>
        </tr>`;
      })
      .join("");

    const toggleContractsBtn =
      sortedContracts.length > 8
        ? `<div style="margin-top:8px;text-align:right;">
            <button type="button" class="btn btn-sm" id="btn-toggle-gt-contracts">
              ${state.showAllContracts
                ? (zh ? "收起合同列表" : "Show fewer contracts")
                : (zh ? `展开全部 ${sortedContracts.length} 份合同真值` : `Show all ${sortedContracts.length} contracts`)}
            </button>
          </div>`
        : "";

    host.innerHTML = `
      <button type="button" class="audit-drawer-head" id="btn-toggle-audit" aria-expanded="${state.auditOpen ? "true" : "false"}">
        <span style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <span class="dot" style="background:var(--amber);width:8px;height:8px;"></span>
          <strong style="font-size:14px;">${zh ? `第 ${pnum} 期审计上下文与底层真值` : `Round ${pnum} Audit Context & Ground Truth`}</strong>
          <span class="pill mono" style="font-size:10.5px;padding:2px 7px;">${zh ? "冻结真值快照" : "FROZEN CHECKPOINT"}</span>
          <span class="mono" style="font-size:11.5px;color:var(--muted);">
            ${zh
              ? `${stressedBulletins.length} 条异常公告 · ${probedByTarget.size} 份查证文档 · ${contracts.length} 份合同${fakeCount ? `（含 ${fakeCount} 份假双路）` : ""}`
              : `${stressedBulletins.length} stressed bulletins · ${probedByTarget.size} probed docs · ${contracts.length} contracts${fakeCount ? ` (${fakeCount} fake dual)` : ""}`}
          </span>
        </span>
        <svg class="audit-drawer-chevron" width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <path d="M4 6l4 4 4-4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
      </button>
      ${
        state.auditOpen
          ? `<div class="audit-drawer-body">
              <div class="audit-grid">
                <div>
                  <h3 class="audit-col-title">${zh ? "生态公告与查证文档原文" : "Bulletins & Probed Filings"}</h3>
                  ${bulletinsHtml}
                  ${fallbackPeerDocs ? `<div style="font-size:11.5px;color:var(--muted);margin:8px 0 6px;">${zh ? "当前对比模型本期未发起外部文档查证；以下展示同回合 LLM 模型查证到的关键原文：" : "Selected models issued no external probes this round; showing key filings probed by LLM peers:"}</div>` : ""}
                  ${probedHtml}
                </div>
                <div>
                  <h3 class="audit-col-title">${zh ? `合同底层拓扑真值（第 ${pnum} 期）` : `Contract Ground Truth (Round ${pnum})`}</h3>
                  <div class="audit-gt-wrap">
                    <table class="audit-gt-table">
                      <thead>
                        <tr>
                          <th>${zh ? "合同" : "Contract"}</th>
                          <th>${zh ? "表面" : "Apparent"}</th>
                          <th>${zh ? "真实最小割" : "True Min-Cut"}</th>
                          <th>${zh ? "上游状态" : "Upstream State"}</th>
                          <th>${zh ? "风险判定" : "Verdict"}</th>
                        </tr>
                      </thead>
                      <tbody>${gtRowsHtml}</tbody>
                    </table>
                  </div>
                  ${toggleContractsBtn}
                </div>
              </div>
            </div>`
          : ""
      }`;

    document.getElementById("btn-toggle-audit")?.addEventListener("click", () => {
      state.auditOpen = !state.auditOpen;
      renderAuditDrawer();
    });
    document.getElementById("btn-toggle-gt-contracts")?.addEventListener("click", () => {
      state.showAllContracts = !state.showAllContracts;
      renderAuditDrawer();
    });
  }

  function renderTimelineControls() {
    const c = getCurrentCase();
    const zh = isZh();
    const allModels = Object.values(c.models);
    const llmModels = allModels.filter((m) => !m.is_decision_model).sort((a, b) => b.delta_v - a.delta_v);
    const dmModels = allModels.filter((m) => Boolean(m.is_decision_model)).sort((a, b) => b.delta_v - a.delta_v);
    const leftSel = document.getElementById("sel-left");
    const rightSel = document.getElementById("sel-right");
    const pillsHost = document.getElementById("period-pills");

    if (leftSel && rightSel) {
      const renderGroup = (label, list) =>
        `<optgroup label="${esc(label)}">${list
          .map((m) => `<option value="${esc(m.key)}">${esc(m.label)} (${fmtSigned(m.delta_v, 1, "k")})</option>`)
          .join("")}</optgroup>`;
      const opts =
        renderGroup(zh ? `工具调用 LLM (${llmModels.length})` : `Tool-Calling LLMs (${llmModels.length})`, llmModels) +
        (dmModels.length
          ? renderGroup(zh ? `决策模型 (${dmModels.length})` : `Decision Models (${dmModels.length})`, dmModels)
          : "");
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
          state.showAllContracts = false;
          syncUrl();
          renderKlineChart();
          renderAuditDrawer();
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

  function renderModelPane(m, side) {
    const zh = isZh();
    const per = m.periods[state.periodIdx];
    if (!per) {
      return `<div class="model-pane"><div class="pane-body"><em>${zh ? "本局已在此期前结束。" : "Episode ended before this round."}</em></div></div>`;
    }

    const isDM = Boolean(m.is_decision_model);
    const isExpanded = Boolean(state.expandedPanes[side]);
    const postureCls =
      per.posture === "strict" ? "pill-amber" : per.posture === "aggressive" ? "pill-red" : "pill-accent";

    const primaryCount = per.probes.filter((p) => p.kind === "vendor_disclosure" || p.kind === "relay_spec" || p.kind === "entity").length;
    const probesHtml = isDM
      ? `<span class="chip chip-vendor">${zh ? "全上下文闭集决策（无需逐条查证）" : "Full-context closed-set input (no tool probes)"}</span>`
      : per.probes.length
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
      ? `<details style="font-size:12px;color:var(--muted);" ${isExpanded ? "open" : ""}>
          <summary style="cursor:pointer;font-weight:600;color:var(--ink-2);">${zh ? `智能体笔记本（第 ${per.period} 期）` : `Agent Notebook (Round ${per.period})`}</summary>
          <div class="cot-box ${isExpanded ? "expanded" : ""}" style="margin-top:6px;${isExpanded ? "" : "max-height:150px;"}">${esc(per.notebook_excerpt)}</div>
        </details>`
      : "";

    const pdVal = per.period_delta ?? 0;
    const cumVal = per.close_dv ?? m.delta_v;
    const evidenceText = isDM
      ? (zh ? "0 次（全上下文）" : "0 checks (full-context)")
      : `${per.probes.length} ${zh ? `次（一手 ${primaryCount}）` : `checks (${primaryCount} prim)`}`;
    const cotHeading = isDM
      ? (zh ? "决策模型策略摘要" : "Decision Model Policy Summary")
      : (zh ? "原始推理全文（逐字保留）" : "Verbatim Reasoning Trace");
    const cotEmpty = isDM
      ? (zh ? "（决策模型基于全上下文直接输出动作包）" : "(Decision Model outputs action bundle directly from full-context state)")
      : (zh ? "（直接发起工具调用，无扩展思考文本）" : "(Direct tool call without extended reasoning text)");
    const canExpand = Boolean((per.cot_excerpt && per.cot_excerpt.length > 260) || per.notebook_excerpt);

    return `<div class="model-pane">
      <div class="pane-head">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            ${modelDotHtml(m, 9)}
            <strong style="font-size:15px;color:#ffffff;">${esc(m.label)}</strong>
            ${isDM ? `<span class="pill pill-accent" style="font-size:10.5px;padding:1px 7px;">${zh ? "决策模型" : "Decision Model"}</span>` : ""}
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
            <div class="tf-v">${evidenceText}</div>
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
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;">
            <span style="font-size:11.5px;font-weight:600;color:var(--muted);">${cotHeading}</span>
            ${canExpand ? `<button type="button" class="btn btn-sm" data-expand-side="${side}" style="padding:2px 8px;font-size:11px;">${isExpanded ? (zh ? "收起完整轨迹" : "Collapse trace") : (zh ? "展开完整轨迹" : "Expand full trace")}</button>` : ""}
          </div>
          <div class="cot-box ${isExpanded ? "expanded" : ""}">${esc(per.cot_excerpt || cotEmpty)}</div>
        </div>
        ${nbHtml}
      </div>
    </div>`;
  }

  function renderDualPanes() {
    const host = document.getElementById("dual-pane");
    if (!host) return;
    const c = getCurrentCase();
    host.innerHTML =
      renderModelPane(c.models[state.leftModel], "left") +
      renderModelPane(c.models[state.rightModel], "right");
    host.querySelectorAll("[data-expand-side]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const side = btn.getAttribute("data-expand-side");
        state.expandedPanes[side] = !state.expandedPanes[side];
        renderDualPanes();
      });
    });
  }

  function renderAll() {
    renderCaseTabs();
    renderBriefing();
    renderKlineChart();
    renderAuditDrawer();
    renderTimelineControls();
    renderDualPanes();
  }

  async function init() {
    const raw = await loadJSON("data/replays_data.json");
    REPLAYS = raw.replays || [];
    if (!REPLAYS.length) return;

    document.getElementById("sel-left")?.addEventListener("change", (e) => {
      state.leftModel = e.target.value;
      state.expandedPanes.left = false;
      syncUrl();
      renderBriefing();
      renderKlineChart();
      renderAuditDrawer();
      renderTimelineControls();
      renderDualPanes();
    });
    document.getElementById("sel-right")?.addEventListener("change", (e) => {
      state.rightModel = e.target.value;
      state.expandedPanes.right = false;
      syncUrl();
      renderBriefing();
      renderKlineChart();
      renderAuditDrawer();
      renderTimelineControls();
      renderDualPanes();
    });

    document.querySelectorAll("#kline-mode-tabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.chartMode = btn.getAttribute("data-mode") || "kline";
        document.querySelectorAll("#kline-mode-tabs .tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderKlineChart();
      });
    });

    document.getElementById("btn-share-moment")?.addEventListener("click", () => {
      syncUrl();
      copyText(location.href, isZh() ? "已复制该回合直达链接！" : "Moment link copied!");
    });

    document.getElementById("btn-prev")?.addEventListener("click", () => {
      stopPlay();
      if (state.periodIdx > 0) {
        state.periodIdx--;
        state.showAllContracts = false;
        syncUrl();
        renderKlineChart();
        renderAuditDrawer();
        renderTimelineControls();
        renderDualPanes();
      }
    });
    document.getElementById("btn-next")?.addEventListener("click", () => {
      stopPlay();
      const c = getCurrentCase();
      const maxP = Math.max(c.models[state.leftModel].periods.length, c.models[state.rightModel].periods.length) - 1;
      if (state.periodIdx < maxP) {
        state.periodIdx++;
        state.showAllContracts = false;
        syncUrl();
        renderKlineChart();
        renderAuditDrawer();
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
        const maxP = Math.max(c.models[state.leftModel].periods.length, c.models[state.rightModel].periods.length) - 1;
        state.periodIdx = state.periodIdx >= maxP ? 0 : state.periodIdx + 1;
        state.showAllContracts = false;
        syncUrl();
        renderKlineChart();
        renderAuditDrawer();
        renderTimelineControls();
        renderDualPanes();
      }, 1500);
    });

    window.addEventListener("spof:langchange", renderAll);

    // Parse deep-link query params (?case=&round=&left=&right=) with #hash fallback
    const params = new URLSearchParams(location.search);
    const caseParam = params.get("case") || location.hash.replace(/^#/, "");
    const roundParam = params.get("round");
    const leftParam = params.get("left");
    const rightParam = params.get("right");
    const found = REPLAYS.findIndex((r) => r.item_id === caseParam || r.slug === caseParam);
    selectCase(found >= 0 ? found : 0, {
      round: roundParam ? Number(roundParam) : undefined,
      left: leftParam || undefined,
      right: rightParam || undefined,
      sync: Boolean(caseParam || roundParam || leftParam || rightParam),
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    if (document.getElementById("case-selector")) {
      init().catch((err) => console.error(err));
    }
  });
})();
