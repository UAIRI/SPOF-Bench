/* Multi-AI K-Line / Line Equity Chart + Deep-Linked Side-by-Side Case Study Viewer */
(function () {
  const {
    esc,
    safeColor,
    safeStorageGet,
    safeStorageSet,
    fmtSigned,
    fmtValClass,
    loadJSON,
    renderLoadState,
    withDataLoader,
    copyText,
    initSegmentedControl,
    announceLive,
  } = window.SPOF;
  const isZh = () => window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh";
  function announceReplays(msg) {
    if (typeof announceLive === "function") {
      announceLive("replays-live-status", msg);
    }
  }
  function t(key, fallback) {
    if (window.SPOF_I18N && typeof window.SPOF_I18N.t === "function") {
      const val = window.SPOF_I18N.t(key, fallback);
      if (val && val !== key) return val;
    }
    return fallback;
  }
  const readStorage = (key) => (typeof safeStorageGet === "function" ? safeStorageGet(key) : null);
  const writeStorage = (key, val) => {
    if (typeof safeStorageSet === "function") safeStorageSet(key, val);
  };

  const SHORTCUTS_STORAGE_KEY = "spof-replay-shortcuts";
  const ITEM_ID_RE = /^[A-Z0-9]+(?:_[A-Z0-9]+)+$/;
  let CASE_INDEX = [];
  const CASE_CACHE = new Map();
  const IN_FLIGHT_CASES = new Map();
  let latestRequestedItemId = null;
  let klineTipTimer = null;
  let klineTipHovered = false;
  let klineTipBound = false;

  function clearKlineTipTimer() {
    if (klineTipTimer !== null) {
      clearTimeout(klineTipTimer);
      klineTipTimer = null;
    }
  }

  function hideKlineTooltip() {
    clearKlineTipTimer();
    klineTipHovered = false;
    const tt = document.getElementById("replay-kline-tooltip");
    if (tt && tt.classList) tt.classList.remove("visible");
  }

  function scheduleKlineTipHide() {
    clearKlineTipTimer();
    klineTipTimer = setTimeout(() => {
      klineTipTimer = null;
      if (!klineTipHovered) {
        const tt = document.getElementById("replay-kline-tooltip");
        if (tt && tt.classList) tt.classList.remove("visible");
      }
    }, 160);
  }

  let state = {
    caseIdx: 0,
    periodIdx: 0,
    leftModel: null,
    rightModel: null,
    focusedModel: null,
    chartMode: "kline", // kline | line
    playing: false,
    timer: null,
    diffsOnly: false,
    shortcutsEnabled: readStorage(SHORTCUTS_STORAGE_KEY) !== "off",
    searchQuery: "",
    searchHitsByRound: new Map(),
    matchedRounds: [],
    auditDrawerOpen: false,
    activeProbeBySide: { left: null, right: null },
  };
  let klineModeCtrl = null;

  function getCurrentCase() {
    const entry = CASE_INDEX[state.caseIdx];
    return entry ? CASE_CACHE.get(entry.item_id) || null : null;
  }

  function parseInitialParams() {
    const params = new URLSearchParams(location.search);
    const caseParam = (params.get("case") || location.hash.replace(/^#/, "") || "").trim();
    const roundRaw = params.get("round");
    const hasRoundParam = roundRaw !== null && roundRaw.trim() !== "";
    const leftParam = (params.get("left") || "").trim();
    const rightParam = (params.get("right") || "").trim();
    const diffsRaw = (params.get("diffs") || "").trim().toLowerCase();
    const diffsOnly = diffsRaw === "1" || diffsRaw === "true";
    const searchQuery = params.get("q") || "";
    const modeRaw = (params.get("mode") || "").trim().toLowerCase();
    const chartMode = modeRaw === "line" || modeRaw === "kline" ? modeRaw : undefined;
    const invalidMode = Boolean(modeRaw && !chartMode);
    return {
      caseParam,
      round: hasRoundParam ? Number(roundRaw) : undefined,
      hasRoundParam,
      left: leftParam || undefined,
      right: rightParam || undefined,
      diffsOnly,
      searchQuery,
      chartMode,
      invalidMode,
      hasDeepLink: Boolean(caseParam || hasRoundParam || leftParam || rightParam || invalidMode),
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

  function syncUrl(mode = "push") {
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
      if (state.diffsOnly) {
        url.searchParams.set("diffs", "1");
      } else {
        url.searchParams.delete("diffs");
      }
      const qTrimmed = String(state.searchQuery || "").trim();
      if (qTrimmed) {
        url.searchParams.set("q", qTrimmed);
      } else {
        url.searchParams.delete("q");
      }
      if (state.chartMode && state.chartMode !== "kline") {
        url.searchParams.set("mode", state.chartMode);
      } else {
        url.searchParams.delete("mode");
      }
      const qs = url.searchParams.toString();
      const target = qs ? `${url.pathname}?${qs}` : url.pathname;
      const historyState = {
        caseId: c.item_id,
        round: pnum,
        left: state.leftModel,
        right: state.rightModel,
        diffsOnly: state.diffsOnly,
        searchQuery: state.searchQuery,
        chartMode: state.chartMode,
      };
      if (mode === "push" && typeof history.pushState === "function" && target !== location.pathname + location.search) {
        history.pushState(historyState, "", target);
      } else {
        history.replaceState(historyState, "", target);
      }
    } catch (_) {}
  }

  function highlightEsc(text, query) {
    const raw = String(text ?? "");
    const q = String(query || "").trim();
    if (!q) return esc(raw);
    const lowerRaw = raw.toLowerCase();
    const lowerQ = q.toLowerCase();
    const qLen = lowerQ.length;
    if (!qLen) return esc(raw);
    let out = "";
    let pos = 0;
    let idx = lowerRaw.indexOf(lowerQ, pos);
    if (idx === -1) return esc(raw);
    while (idx !== -1) {
      if (idx > pos) out += esc(raw.slice(pos, idx));
      out += `<mark class="search-hit">${esc(raw.slice(idx, idx + qLen))}</mark>`;
      pos = idx + qLen;
      idx = lowerRaw.indexOf(lowerQ, pos);
    }
    if (pos < raw.length) out += esc(raw.slice(pos));
    return out;
  }

  function countOccurrences(text, lowerQ) {
    if (!lowerQ || text === null || text === undefined) return 0;
    const lower = String(text).toLowerCase();
    let count = 0;
    let pos = 0;
    let idx = lower.indexOf(lowerQ, pos);
    while (idx !== -1) {
      count++;
      pos = idx + lowerQ.length;
      idx = lower.indexOf(lowerQ, pos);
    }
    return count;
  }

  function countPeriodHits(per, lowerQ) {
    if (!per || !lowerQ) return 0;
    const zh = isZh();
    let hits = 0;
    for (const p of per.probes || []) {
      hits += countOccurrences(p.target, lowerQ);
    }
    for (const id of per.early_exit_ids || []) {
      hits += countOccurrences(id, lowerQ);
    }
    for (const id of per.mitigate_active_ids || []) {
      hits += countOccurrences(id, lowerQ);
    }
    for (const [cid, dec] of Object.entries(per.candidate_decisions || {})) {
      hits += countOccurrences(cid, lowerQ);
      const renderedDec = fmtDecision(dec, zh);
      const renderedHits = countOccurrences(renderedDec, lowerQ);
      hits += renderedHits > 0 ? renderedHits : countOccurrences(dec, lowerQ);
    }
    hits += countOccurrences(per.cot_excerpt, lowerQ);
    hits += countOccurrences(per.notebook_excerpt, lowerQ);
    return hits;
  }

  function recomputeSearch() {
    const c = getCurrentCase();
    state.searchHitsByRound = new Map();
    state.matchedRounds = [];
    const lowerQ = String(state.searchQuery || "").trim().toLowerCase();
    if (!c || !lowerQ) return;
    const pLeft = c.models[state.leftModel]?.periods || [];
    const pRight = c.models[state.rightModel]?.periods || [];
    const nPeriods = Math.max(pLeft.length, pRight.length);
    for (let i = 0; i < nPeriods; i++) {
      const hits = countPeriodHits(pLeft[i], lowerQ) + countPeriodHits(pRight[i], lowerQ);
      if (hits > 0) {
        state.searchHitsByRound.set(i, hits);
        state.matchedRounds.push(i);
      }
    }
  }

  function syncSearchUI() {
    const input = document.getElementById("replay-search");
    const statusEl = document.getElementById("search-status");
    const prevBtn = document.getElementById("btn-search-prev");
    const nextBtn = document.getElementById("btn-search-next");
    const zh = isZh();
    const q = String(state.searchQuery || "").trim();

    if (input) {
      if (input.value !== state.searchQuery) input.value = state.searchQuery;
      if (input.classList && typeof input.classList.toggle === "function") {
        input.classList.toggle("has-query", Boolean(q));
      }
    }

    const nMatched = state.matchedRounds.length;
    if (prevBtn) prevBtn.disabled = nMatched === 0;
    if (nextBtn) nextBtn.disabled = nMatched === 0;

    if (statusEl) {
      if (!q) {
        statusEl.textContent = "";
        statusEl.classList.remove("no-match");
      } else if (nMatched === 0) {
        statusEl.textContent = zh ? "无命中" : "No matches";
        statusEl.classList.add("no-match");
      } else {
        statusEl.classList.remove("no-match");
        const curPos = state.matchedRounds.indexOf(state.periodIdx);
        const roundsLabel = zh
          ? `${nMatched} 期命中`
          : `${nMatched} ${nMatched === 1 ? "round" : "rounds"}`;
        statusEl.textContent = curPos >= 0 ? `${roundsLabel} · ${curPos + 1}/${nMatched}` : roundsLabel;
      }
    }
  }

  function syncDiffsToggle() {
    const btn = document.getElementById("btn-diffs-only");
    if (btn) {
      btn.setAttribute("aria-pressed", state.diffsOnly ? "true" : "false");
    }
  }

  function syncShortcutsToggle() {
    const on = Boolean(state.shortcutsEnabled);
    const toggleBtn = document.getElementById("btn-shortcuts-toggle");
    if (toggleBtn) {
      toggleBtn.setAttribute("aria-pressed", on ? "true" : "false");
    }

    const swapBtn = document.getElementById("btn-swap-models");
    if (swapBtn) {
      const swapAria = on
        ? t("rep.swap.aria", "Swap left and right models (s)")
        : t("rep.swap.ariaNoShortcut", "Swap left and right models");
      const swapTitle = on
        ? t("rep.swap.title", "Swap left and right models (s)")
        : t("rep.swap.titleNoShortcut", "Swap left and right models");
      swapBtn.setAttribute("aria-label", swapAria);
      swapBtn.setAttribute("title", swapTitle);
    }

    const searchInput = document.getElementById("replay-search");
    if (searchInput) {
      const placeholder = on
        ? t("rep.search.placeholder", "Search vendors, contracts, reasoning (/)")
        : t("rep.search.placeholderNoShortcut", "Search vendors, contracts, reasoning");
      searchInput.setAttribute("placeholder", placeholder);
    }

    const prevBtn = document.getElementById("btn-search-prev");
    if (prevBtn) {
      const prevLabel = on
        ? t("rep.search.prev", "Previous match (p)")
        : t("rep.search.prevNoShortcut", "Previous match");
      prevBtn.setAttribute("aria-label", prevLabel);
      prevBtn.setAttribute("title", prevLabel);
    }

    const nextBtn = document.getElementById("btn-search-next");
    if (nextBtn) {
      const nextLabel = on
        ? t("rep.search.next", "Next match (n)")
        : t("rep.search.nextNoShortcut", "Next match");
      nextBtn.setAttribute("aria-label", nextLabel);
      nextBtn.setAttribute("title", nextLabel);
    }

    const diffsBtn = document.getElementById("btn-diffs-only");
    if (diffsBtn) {
      const diffsTitle = on
        ? t("rep.diffsOnly.title", "Dim matching chips to focus on differences (d)")
        : t("rep.diffsOnly.titleNoShortcut", "Dim matching chips to focus on differences");
      diffsBtn.setAttribute("title", diffsTitle);
    }
  }

  function getTurningPointIndices(c) {
    if (!c) return [];
    const pLeft = c.models[state.leftModel]?.periods || [];
    const pRight = c.models[state.rightModel]?.periods || [];
    const nPeriods = Math.max(pLeft.length, pRight.length);
    const out = [];
    for (let i = 0; i < nPeriods; i++) {
      if ((pLeft[i] && pLeft[i].annotation) || (pRight[i] && pRight[i].annotation)) {
        out.push(i);
      }
    }
    return out;
  }

  function syncTurningPointButtons() {
    const prevBtn = document.getElementById("btn-jump-prev");
    const nextBtn = document.getElementById("btn-jump-next");
    if (!prevBtn && !nextBtn) return;
    const c = getCurrentCase();
    const tps = getTurningPointIndices(c);
    const hasPrev = tps.some((idx) => idx < state.periodIdx);
    const hasNext = tps.some((idx) => idx > state.periodIdx);
    if (prevBtn) {
      prevBtn.disabled = !hasPrev;
      const lbl = t("rep.jumpPrev", isZh() ? "上一转折点" : "Prev turning point");
      prevBtn.setAttribute("title", lbl);
      prevBtn.setAttribute("aria-label", lbl);
    }
    if (nextBtn) {
      nextBtn.disabled = !hasNext;
      const lbl = t("rep.jumpNext", isZh() ? "下一转折点" : "Next turning point");
      nextBtn.setAttribute("title", lbl);
      nextBtn.setAttribute("aria-label", lbl);
    }
  }

  function jumpTurningPoint(delta) {
    const c = getCurrentCase();
    if (!c) return;
    const tps = getTurningPointIndices(c);
    if (!tps.length) return;
    let targetIdx;
    if (delta > 0) {
      targetIdx = tps.find((idx) => idx > state.periodIdx);
    } else {
      const prevs = tps.filter((idx) => idx < state.periodIdx);
      targetIdx = prevs.length ? prevs[prevs.length - 1] : undefined;
    }
    if (targetIdx === undefined) return;
    stopPlay();
    state.periodIdx = targetIdx;
    state.activeProbeBySide = { left: null, right: null };
    syncUrl("push");
    renderKlineChart();
    renderTimelineControls();
    renderDualPanes();
    const pnum = currentPeriodNum();
    const pos = tps.indexOf(targetIdx) + 1;
    const zh = isZh();
    announceReplays(
      zh
        ? `已跳转至关键转折点第 ${pnum} 期（第 ${pos}/${tps.length} 处）。`
        : `Jumped to turning point Round ${pnum} (${pos} of ${tps.length}).`
    );
  }

  function buildExportPayload(c) {
    if (!c) return null;
    const leftM = c.models[state.leftModel] || null;
    const rightM = c.models[state.rightModel] || null;
    const pickModel = (m) =>
      m
        ? {
            key: m.key,
            label: m.label,
            model_type: m.model_type || "llm",
            replay_source: m.replay_source || "full_transcript",
            delta_v: m.delta_v,
            early_exits: Number(m.early_exits || 0),
            active_mitigations: Number(m.active_mitigations || 0),
            equity_curve: m.equity_curve || [],
            periods: m.periods || [],
          }
        : null;
    const exportedModels = {};
    if (leftM) exportedModels[leftM.key] = pickModel(leftM);
    if (rightM && rightM.key !== state.leftModel) exportedModels[rightM.key] = pickModel(rightM);
    return {
      schema_version: "spofbench_replay_export_v1",
      item_id: c.item_id,
      title: c.title,
      tier: c.tier,
      cold_triage: Boolean(c.cold_triage),
      active_round: currentPeriodNum(),
      left_model: state.leftModel,
      right_model: state.rightModel,
      models: exportedModels,
    };
  }

  function exportCurrentReplay() {
    const c = getCurrentCase();
    const payload = buildExportPayload(c);
    if (!payload) return;
    const jsonText = JSON.stringify(payload, null, 2);
    const filename = `${c.item_id}_${state.leftModel}_vs_${state.rightModel}.json`.replace(/[^a-zA-Z0-9._-]/g, "_");
    const zh = isZh();
    try {
      if (typeof Blob !== "function" || typeof URL === "undefined" || typeof URL.createObjectURL !== "function") {
        copyText(jsonText, zh ? "已复制轨迹 JSON！" : "Trajectory JSON copied!");
        return;
      }
      const blob = new Blob([jsonText], { type: "application/json" });
      const href = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.setAttribute("href", href);
      link.setAttribute("download", filename);
      if (link.style) link.style.display = "none";
      if (document.body && typeof document.body.appendChild === "function") {
        document.body.appendChild(link);
      }
      if (typeof link.click === "function") {
        link.click();
      }
      if (document.body && typeof document.body.removeChild === "function") {
        document.body.removeChild(link);
      } else if (typeof link.remove === "function") {
        link.remove();
      }
      if (typeof URL.revokeObjectURL === "function") {
        setTimeout(() => URL.revokeObjectURL(href), 1000);
      }
      const msg = zh ? `已导出 ${filename}` : `Exported ${filename}`;
      if (window.SPOF && typeof window.SPOF.showToast === "function") {
        window.SPOF.showToast(msg);
      }
      announceReplays(msg);
    } catch (_) {
      copyText(jsonText, zh ? "已复制轨迹 JSON！" : "Trajectory JSON copied!");
    }
  }

  function jumpSearchMatch(delta) {
    if (!state.matchedRounds.length) return;
    stopPlay();
    let targetIdx;
    if (delta > 0) {
      const next = state.matchedRounds.find((idx) => idx > state.periodIdx);
      targetIdx = next !== undefined ? next : state.matchedRounds[0];
    } else {
      const prevs = state.matchedRounds.filter((idx) => idx < state.periodIdx);
      targetIdx = prevs.length ? prevs[prevs.length - 1] : state.matchedRounds[state.matchedRounds.length - 1];
    }
    state.periodIdx = targetIdx;
    state.activeProbeBySide = { left: null, right: null };
    syncUrl("push");
    renderKlineChart();
    renderTimelineControls();
    renderDualPanes();
    const pnum = currentPeriodNum();
    const pos = state.matchedRounds.indexOf(targetIdx) + 1;
    const zh = isZh();
    announceReplays(
      zh
        ? `已跳转至第 ${pnum} 期（第 ${pos}/${state.matchedRounds.length} 处匹配）。`
        : `Jumped to Round ${pnum} (match ${pos} of ${state.matchedRounds.length}).`
    );
  }

  function swapModels() {
    const c = getCurrentCase();
    if (!c) return;
    const prevLeft = state.leftModel;
    state.leftModel = state.rightModel;
    state.rightModel = prevLeft;
    const prevLeftProbe = state.activeProbeBySide.left;
    state.activeProbeBySide.left = state.activeProbeBySide.right;
    state.activeProbeBySide.right = prevLeftProbe;
    recomputeSearch();
    syncUrl("push");
    renderBriefing();
    renderKlineChart();
    renderTimelineControls();
    renderDualPanes();
    const zh = isZh();
    const leftLabel = c.models[state.leftModel]?.label || state.leftModel;
    const rightLabel = c.models[state.rightModel]?.label || state.rightModel;
    announceReplays(
      zh
        ? `已交换对比模型：左侧 ${leftLabel}，右侧 ${rightLabel}。`
        : `Swapped models: ${leftLabel} on left, ${rightLabel} on right.`
    );
  }

  function stepPeriod(delta) {
    const c = getCurrentCase();
    if (!c) return;
    stopPlay();
    const maxP = Math.max(
      (c.models[state.leftModel]?.periods || []).length,
      (c.models[state.rightModel]?.periods || []).length
    ) - 1;
    const nextIdx = Math.max(0, Math.min(maxP, state.periodIdx + delta));
    if (nextIdx === state.periodIdx) return;
    state.periodIdx = nextIdx;
    state.activeProbeBySide = { left: null, right: null };
    syncUrl("push");
    renderKlineChart();
    renderTimelineControls();
    renderDualPanes();
    const pnum = currentPeriodNum();
    const zh = isZh();
    announceReplays(zh ? `当前第 ${pnum} 期。` : `Round ${pnum}.`);
  }

  function togglePlay() {
    if (state.playing) {
      stopPlay();
      return;
    }
    state.playing = true;
    syncPlayLabel();
    state.timer = setInterval(() => {
      const c = getCurrentCase();
      if (!c) return;
      const maxP = Math.max(
        (c.models[state.leftModel]?.periods || []).length,
        (c.models[state.rightModel]?.periods || []).length
      ) - 1;
      state.periodIdx = state.periodIdx >= maxP ? 0 : state.periodIdx + 1;
      state.activeProbeBySide = { left: null, right: null };
      syncUrl("replace");
      renderKlineChart();
      renderTimelineControls();
      renderDualPanes();
    }, 1500);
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
      ? t("rep.pause", isZh() ? "❚❚ 暂停" : "❚❚ Pause")
      : t("rep.play", isZh() ? "▶ 自动播放" : "▶ Auto-step");
  }

  function syncShareLabel() {
    const btn = document.getElementById("btn-share-moment");
    if (!btn) return;
    btn.textContent = t("rep.share", isZh() ? "复制回合链接" : "Copy moment link");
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
    const invalidParams = [];
    if (opts.invalidCase) invalidParams.push("case");
    if (opts.invalidMode) invalidParams.push("mode");

    if (opts.diffsOnly !== undefined) {
      state.diffsOnly = Boolean(opts.diffsOnly);
    }
    if (opts.searchQuery !== undefined) {
      state.searchQuery = String(opts.searchQuery || "");
    }
    if (opts.chartMode === "line" || opts.chartMode === "kline") {
      state.chartMode = opts.chartMode;
      if (klineModeCtrl && typeof klineModeCtrl.setActive === "function") {
        klineModeCtrl.setActive(state.chartMode, { silent: true });
      }
    }
    if (state.focusedModel && !c.models[state.focusedModel]) {
      state.focusedModel = null;
    }
    state.activeProbeBySide = { left: null, right: null };
    state.auditDrawerOpen = false;

    const hasValidLeft = Boolean(opts.left && c.models[opts.left]);
    if (opts.left !== undefined && !hasValidLeft) invalidParams.push("left");
    state.leftModel = hasValidLeft
      ? opts.left
      : c.featured_pair[0] && c.models[c.featured_pair[0]]
      ? c.featured_pair[0]
      : keys[0];

    const hasValidRight = Boolean(opts.right && c.models[opts.right]);
    if (opts.right !== undefined && !hasValidRight) invalidParams.push("right");
    state.rightModel = hasValidRight
      ? opts.right
      : c.featured_pair[1] && c.models[c.featured_pair[1]]
      ? c.featured_pair[1]
      : keys[1] || keys[0];

    if (state.leftModel === state.rightModel && keys.length > 1) {
      state.rightModel = keys.find((k) => k !== state.leftModel) || state.rightModel;
    }

    const leftPeriods = c.models[state.leftModel].periods;
    let chosenIdx = -1;
    const roundProvided = opts.hasRoundParam || (opts.round !== undefined && opts.round !== null);
    if (roundProvided) {
      if (Number.isFinite(opts.round)) {
        chosenIdx = leftPeriods.findIndex((p) => Number(p.period) === Number(opts.round));
      }
      if (chosenIdx < 0) invalidParams.push("round");
    }
    if (chosenIdx < 0 && c.featured_period !== undefined) {
      chosenIdx = leftPeriods.findIndex((p) => Number(p.period) === Number(c.featured_period));
    }
    if (chosenIdx < 0) {
      chosenIdx = leftPeriods.findIndex((p) => p.annotation);
    }
    state.periodIdx = chosenIdx >= 0 ? chosenIdx : 0;

    recomputeSearch();
    if (opts.sync !== false) syncUrl(opts.historyMode || "push");
    renderAll();

    if (opts.announce) {
      const zh = isZh();
      const title = zh ? (c.title_zh || c.title) : c.title;
      const pnum = currentPeriodNum();
      announceReplays(
        zh
          ? `已加载案例：${title}，第 ${pnum} 期。`
          : `Loaded case ${title}, Round ${pnum}.`
      );
    }

    if (opts.notifyInvalidParams && invalidParams.length > 0 && window.SPOF && typeof window.SPOF.showToast === "function") {
      window.SPOF.showToast(
        t(
          "rep.deeplink.reset",
          isZh() ? "链接中的部分无效参数已重置为默认值。" : "Some link parameters were invalid and reset to defaults."
        )
      );
    }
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
          backHref: "/",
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
    let buttons = Array.from(host.querySelectorAll(".case-tab"));

    if (buttons.length !== CASE_INDEX.length) {
      host.innerHTML = "";
      buttons = CASE_INDEX.map((_, i) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "case-tab";
        btn.setAttribute("data-case", String(i));
        btn.setAttribute("data-bound", "1");

        const idSpan = document.createElement("span");
        idSpan.className = "case-tab-id";
        const titleSpan = document.createElement("span");
        titleSpan.className = "case-tab-title";
        const spreadSpan = document.createElement("span");
        spreadSpan.className = "case-tab-spread";
        btn.append(idSpan, titleSpan, spreadSpan);

        btn.addEventListener("click", () => selectCase(Number(btn.getAttribute("data-case")), { historyMode: "push", announce: true }));
        host.appendChild(btn);
        return btn;
      });
    } else {
      buttons.forEach((btn) => {
        if (btn.getAttribute("data-bound") !== "1") {
          btn.setAttribute("data-bound", "1");
          btn.addEventListener("click", () => selectCase(Number(btn.getAttribute("data-case")), { historyMode: "push", announce: true }));
        }
      });
    }

    CASE_INDEX.forEach((c, i) => {
      const btn = buttons[i];
      if (!btn) return;
      const isAct = i === state.caseIdx;
      btn.classList.toggle("active", isAct);
      btn.setAttribute("aria-pressed", isAct ? "true" : "false");
      btn.setAttribute("data-case", String(i));
      const idSpan = btn.querySelector(".case-tab-id");
      const titleSpan = btn.querySelector(".case-tab-title");
      const spreadSpan = btn.querySelector(".case-tab-spread");
      if (idSpan) {
        idSpan.textContent = `${fmtTier(c.tier, zh)}${c.cold_triage ? (zh ? " · 冷接管" : " · Cold Takeover") : ""}`;
      }
      if (titleSpan) {
        titleSpan.textContent = zh ? (c.title_zh || c.title) : c.title;
      }
      if (spreadSpan) {
        spreadSpan.textContent = fmtCaseRange(c, zh);
      }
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
              `<span class="pill pill-wrap ${n.state === "ALERT" ? "pill-red" : "pill-amber"}" style="font-size:11px;padding:2px 8px;">${esc(n.name)}（${n.state === "ALERT" ? (zh ? "故障" : "OUTAGE") : (zh ? "预警" : "WATCH")}）</span>`
          )
          .join(" ")
      : `<span class="pill pill-wrap pill-green" style="font-size:11px;">${zh ? "开局 10 家上游全部健康" : "All 10 upstreams healthy at start"}</span>`;

    const scoreStrip = Object.values(c.models)
      .sort((a, b) => b.delta_v - a.delta_v)
      .map((m) => {
        const isSel = m.key === state.leftModel || m.key === state.rightModel;
        const color = safeColor(m.color);
        return `<span class="pill pill-wrap" style="border-color:${isSel ? color : "var(--border-strong)"};background:${isSel ? "var(--surface-2)" : "var(--bg-subtle)"};">
          <span class="dot" style="background:${color}"></span>
          <span class="pill-wrap-text"><strong>${esc(m.label)}</strong>: <span class="num ${fmtValClass(m.delta_v)}">${fmtSigned(m.delta_v, 1, "k")}</span> <span class="mono" style="font-size:10.5px;color:var(--muted);">(${zh ? `退${Number(m.early_exits || 0)}/补${Number(m.active_mitigations || 0)}` : `${Number(m.early_exits || 0)}ex/${Number(m.active_mitigations || 0)}bk`})</span></span>
        </span>`;
      })
      .join(" ");

    host.innerHTML = `
      <div style="display:flex;flex-wrap:wrap;align-items:flex-start;justify-content:space-between;gap:14px;margin-bottom:12px;">
        <div>
          <div class="eyebrow-row" style="margin-bottom:8px;">
            <span class="pill pill-wrap pill-accent">${esc(zh ? (c.category_zh || c.category) : c.category)}</span>
            <span class="pill pill-wrap mono">${esc(c.item_id)}</span>
            <span class="pill pill-wrap">${zh ? `第 ${c.start_period} 期开局 · 现金 $${c.initial_cash}k · 存量 ${c.initial_active} 单` : `Start Round ${c.start_period} · Cash $${c.initial_cash}k · ${c.initial_active} Active Deals`}</span>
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

  function syncKlineScrollFade() {
    const scrollHost = document.getElementById("replay-kline-scroll");
    const fadeEl =
      document.getElementById("replay-kline-fade") ||
      (document.querySelector ? document.querySelector(".kline-scroll-fade") : null);
    if (!scrollHost || !fadeEl) return;
    const sw = Number(scrollHost.scrollWidth) || 0;
    const cw = Number(scrollHost.clientWidth) || 0;
    const sl = Number(scrollHost.scrollLeft) || 0;
    const atRightEdge = sw <= cw + 1 || sl + cw >= sw - 2;
    fadeEl.classList.toggle("is-hidden", atRightEdge);
  }

  function formatChartTagName(m) {
    const raw = String((m && (m.label || m.key)) || "");
    if ((m && m.key === "deepseek-v4.1-flash-isoquant") || raw.toLowerCase().includes("isoquant")) {
      return "DS-V4.1-1017 (isoquant)";
    }
    let shortName = raw.replace(" (high)", "").replace(" (non-R)", "");
    if (shortName.length > 24) {
      shortName = shortName.slice(0, 23) + "…";
    }
    return shortName;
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
    const activeFocusKey = state.focusedModel && c.models[state.focusedModel] ? state.focusedModel : null;

    const legendHost = document.getElementById("replay-kline-legend");
    if (legendHost) {
      legendHost.innerHTML = models
        .map((m) => {
          const isFocused = activeFocusKey === m.key;
          const isSelected = m.key === state.leftModel || m.key === state.rightModel;
          const cls = `legend-item kline-legend-btn${isFocused ? " is-focused active" : ""}${isSelected ? " is-selected" : ""}`;
          return `<button type="button" class="${cls}" data-model-key="${esc(m.key)}" aria-pressed="${isFocused ? "true" : "false"}"><span class="dot" style="background:${safeColor(m.color)}"></span>${esc(m.label)}</button>`;
        })
        .join("");
      if (typeof legendHost.querySelectorAll === "function") {
        legendHost.querySelectorAll(".kline-legend-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            const key = btn.getAttribute("data-model-key");
            if (!key) return;
            const nextFocused = state.focusedModel === key ? null : key;
            state.focusedModel = nextFocused;
            renderKlineChart();
            const nextBtns = Array.from(legendHost.querySelectorAll(".kline-legend-btn"));
            const nextBtn = nextBtns.find((b) => b.getAttribute("data-model-key") === key);
            if (nextBtn && typeof nextBtn.focus === "function") {
              nextBtn.focus({ preventScroll: true });
            }
            const mLabel = (c.models[key] && c.models[key].label) || key;
            const zhCur = isZh();
            announceReplays(
              nextFocused
                ? (zhCur ? `已在走势图中聚焦高亮 ${mLabel}。` : `Highlighted ${mLabel} on trajectory chart.`)
                : (zhCur ? `已取消聚焦 ${mLabel}，恢复全部模型对比。` : `Cleared chart focus on ${mLabel}.`)
            );
          });
        });
      }
    }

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

    const W = 1180;
    const H = 310;
    const pad = { top: 20, right: 232, bottom: 38, left: 66 };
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

    const chartAria = t(
      "aria.klineChart",
      zh ? "双模型跨周期轨迹对比图" : "Dual-model trajectory chart across periods"
    );
    let svg = `<svg class="kline-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(chartAria)}">`;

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
      const candleGap = models.length > 10 ? 1 : 2;
      const candleW = Math.max(2, Math.min(11, (colW * (models.length > 10 ? 0.72 : 0.56) - (models.length - 1) * candleGap) / models.length));
      const groupW = candleW * models.length + (models.length - 1) * candleGap;
      models.forEach((m, mi) => {
        const curve = m.equity_curve || [];
        const isSelectedModel = m.key === state.leftModel || m.key === state.rightModel;
        const isFocused = activeFocusKey === m.key;
        const isDimmed = Boolean(activeFocusKey && !isFocused);
        const color = safeColor(m.color);
        const fillOp = isDimmed
          ? "0.06"
          : (up) => (up ? (isFocused || isSelectedModel ? "0.24" : "0.10") : (isFocused || isSelectedModel ? "0.55" : "0.24"));
        const strokeOp = isDimmed ? "0.14" : isFocused || isSelectedModel ? "0.9" : "0.45";
        const strokeW = isFocused ? "1.6" : isSelectedModel && !isDimmed ? "1.3" : "0.9";
        for (let i = 0; i < curve.length; i++) {
          const pt = curve[i];
          const cx = xAt(i) - groupW / 2 + mi * (candleW + candleGap) + candleW / 2;
          const yO = yAt(pt.open_dv);
          const yC = yAt(pt.close_dv);
          const top = Math.min(yO, yC);
          const h = Math.max(3, Math.abs(yC - yO));
          const up = pt.close_dv >= pt.open_dv;
          const fOp = typeof fillOp === "function" ? fillOp(up) : fillOp;
          svg += `<rect x="${(cx - candleW / 2).toFixed(1)}" y="${top.toFixed(1)}" width="${candleW.toFixed(1)}" height="${h.toFixed(1)}" rx="1.2" fill="${color}" fill-opacity="${fOp}" stroke="${color}" stroke-width="${strokeW}" stroke-opacity="${strokeOp}" />`;
        }
      });
    }

    // Trajectory curves + markers (draw focused/selected models last so they sit on top)
    const drawOrder = [...models].sort((a, b) => {
      const rank = (m) => {
        if (activeFocusKey === m.key) return 3;
        if (m.key === state.leftModel || m.key === state.rightModel) return 2;
        return 1;
      };
      return rank(a) - rank(b);
    });
    for (const m of drawOrder) {
      const curve = m.equity_curve || [];
      const isSel = m.key === state.leftModel || m.key === state.rightModel;
      const isFocused = activeFocusKey === m.key;
      const isDimmed = Boolean(activeFocusKey && !isFocused);
      const color = safeColor(m.color);
      const pts = [`${xStart.toFixed(1)},${yAt(0).toFixed(1)}`];
      curve.forEach((pt, i) => pts.push(`${xAt(i).toFixed(1)},${yAt(pt.close_dv).toFixed(1)}`));
      const strokeW = isFocused ? 3.2 : isDimmed ? 1.2 : isSel ? 2.8 : models.length > 10 ? 1.4 : 1.7;
      const strokeOp = isFocused ? 1 : isDimmed ? 0.16 : isSel ? 1 : models.length > 10 ? 0.45 : 0.65;
      const groupCls = `kline-series${isFocused ? " is-focused" : ""}${isDimmed ? " is-dimmed" : ""}`;
      svg += `<g class="${groupCls}" data-model-key="${esc(m.key)}">`;
      svg += `<polyline points="${pts.join(" ")}" fill="none" stroke="${color}" stroke-width="${strokeW}" stroke-opacity="${strokeOp}" stroke-linejoin="round" />`;

      curve.forEach((pt, i) => {
        const px = xAt(i);
        const py = yAt(pt.close_dv);
        const perObj = (m.periods || [])[i];
        const hasExit = perObj && Array.isArray(perObj.early_exit_ids) && perObj.early_exit_ids.length > 0;
        const hasAnn = perObj && Boolean(perObj.annotation);
        const isAct = i === state.periodIdx;
        const r = isAct ? (isFocused ? 5.8 : 5.2) : hasAnn || hasExit ? 4.2 : 3.0;
        const ptOp = isDimmed ? ' opacity="0.2"' : "";
        svg += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${r}" fill="${isAct ? "#ffffff" : color}" stroke="${color}" stroke-width="${isAct ? 2.2 : 1.2}"${ptOp} />`;
        if (hasExit && !isDimmed) {
          svg += `<text x="${px.toFixed(1)}" y="${(py - 8).toFixed(1)}" text-anchor="middle" font-size="10" fill="#34d399">✂</text>`;
        }
      });
      svg += `</g>`;
    }

    // Right-axis price tags (cap to <= 10 key models when >10 models are loaded so tags never clip vertically)
    let tagModels = models;
    if (models.length > 10) {
      const byEnd = [...models].sort((a, b) => {
        const va = ((a.equity_curve || [])[nSteps - 1] || {}).close_dv ?? a.delta_v;
        const vb = ((b.equity_curve || [])[nSteps - 1] || {}).close_dv ?? b.delta_v;
        return Number(vb) - Number(va);
      });
      const picked = new Set();
      const addKey = (k) => {
        if (k && c.models[k] && picked.size < 10) picked.add(k);
      };
      addKey(activeFocusKey);
      addKey(state.leftModel);
      addKey(state.rightModel);
      for (const m of byEnd.slice(0, 6)) addKey(m.key);
      for (const m of [...byEnd.slice(-3)].reverse()) addKey(m.key);
      for (const m of byEnd) addKey(m.key);
      tagModels = models.filter((m) => picked.has(m.key));
    }

    const tags = tagModels
      .map((m) => {
        const last = (m.equity_curve || [])[nSteps - 1];
        const yRaw = yAt(last ? last.close_dv : m.delta_v);
        return { m, val: last ? last.close_dv : m.delta_v, y: yRaw };
      })
      .sort((a, b) => a.y - b.y);
    const minTagGap = 21;
    for (let i = 1; i < tags.length; i++) {
      if (tags[i].y - tags[i - 1].y < minTagGap) tags[i].y = tags[i - 1].y + minTagGap;
    }
    const maxTagY = H - 14;
    if (tags.length && tags[tags.length - 1].y > maxTagY) {
      tags[tags.length - 1].y = maxTagY;
      for (let i = tags.length - 2; i >= 0; i--) {
        if (tags[i + 1].y - tags[i].y < minTagGap) {
          tags[i].y = tags[i + 1].y - minTagGap;
        }
      }
      const minTagY = pad.top + 8;
      if (tags[0].y < minTagY) {
        tags[0].y = minTagY;
        for (let i = 1; i < tags.length; i++) {
          if (tags[i].y - tags[i - 1].y < minTagGap) tags[i].y = tags[i - 1].y + minTagGap;
        }
      }
    }
    const tagX = W - pad.right + 8;
    const tagW = 218;
    for (const tg of tags) {
      const shortName = formatChartTagName(tg.m);
      const color = safeColor(tg.m.color);
      const isFocused = activeFocusKey === tg.m.key;
      const isDimmed = Boolean(activeFocusKey && !isFocused);
      const tagOp = isDimmed ? ' opacity="0.32"' : "";
      svg += `<g class="kline-right-tag${isFocused ? " is-focused" : ""}"${tagOp}>`;
      svg += `<line x1="${W - pad.right}" x2="${tagX - 2}" y1="${yAt(tg.val).toFixed(1)}" y2="${tg.y.toFixed(1)}" stroke="${color}" stroke-width="${isFocused ? 1.5 : 1}" stroke-dasharray="2,2" opacity="0.65" />`;
      svg += `<rect x="${tagX}" y="${(tg.y - 9.5).toFixed(1)}" width="${tagW}" height="19" rx="3" fill="#14141c" stroke="${color}" stroke-width="${isFocused ? 1.8 : 1.2}" />`;
      svg += `<circle cx="${tagX + 8}" cy="${tg.y.toFixed(1)}" r="3" fill="${color}" />`;
      svg += `<text x="${tagX + 16}" y="${(tg.y + 3.5).toFixed(1)}" font-family="var(--mono)" font-size="9.5" font-weight="600" fill="#ffffff">${esc(shortName)}</text>`;
      svg += `<text x="${tagX + tagW - 5}" y="${(tg.y + 3.5).toFixed(1)}" text-anchor="end" font-family="var(--mono)" font-size="9.5" font-weight="600" fill="${tg.val >= 0 ? "#34d399" : "#f87171"}">${fmtSigned(tg.val, 0, "k")}</text>`;
      svg += `</g>`;
    }

    for (let i = 0; i < nSteps; i++) {
      const hx = xAt(i) - colW * 0.45;
      const pnum = firstCurve[i].period;
      const isActCol = i === state.periodIdx;
      const colAria = zh
        ? `查看第 ${pnum} 期${isActCol ? "（当前回合）" : ""}`
        : `Select Round ${pnum}${isActCol ? " (current round)" : ""}`;
      svg += `<rect class="kline-col-hit" data-pidx="${i}" tabindex="0" role="button" aria-label="${esc(colAria)}" aria-pressed="${isActCol ? "true" : "false"}" x="${hx.toFixed(1)}" y="${pad.top}" width="${(colW * 0.9).toFixed(1)}" height="${ph + 24}" fill="transparent" style="cursor:pointer;" />`;
    }

    svg += `<line x1="${pad.left}" x2="${W - pad.right}" y1="${H - pad.bottom}" y2="${H - pad.bottom}" stroke="var(--border-strong)" stroke-width="1.2" />`;
    svg += `<line x1="${pad.left}" x2="${pad.left}" y1="${pad.top}" y2="${H - pad.bottom}" stroke="var(--border-strong)" stroke-width="1.2" />`;
    svg += `</svg>`;

    host.innerHTML = svg;

    // Docked tap-accessible round readout panel
    const readoutHost = document.getElementById("replay-kline-readout");
    if (readoutHost) {
      const activeStep = firstCurve[state.periodIdx] || firstCurve[0];
      const activeRoundNum = activeStep ? activeStep.period : "";
      const headTemplate = t(
        "rep.kline.readoutHead",
        zh ? "第 {round} 期 · 全部 {count} 模型" : "Round {round} · All {count} models"
      );
      const headText = headTemplate
        .replace("{round}", String(activeRoundNum))
        .replace("{count}", String(models.length));
      const readoutRows = [...models]
        .sort(
          (a, b) =>
            ((b.equity_curve[state.periodIdx] || {}).close_dv || 0) -
            ((a.equity_curve[state.periodIdx] || {}).close_dv || 0)
        )
        .map((m) => {
          const pt = (m.equity_curve || [])[state.periodIdx];
          if (!pt) return "";
          const isSel = m.key === state.leftModel || m.key === state.rightModel;
          const isFocused = activeFocusKey === m.key;
          const vCls = fmtValClass(pt.close_dv);
          const dCls = fmtValClass(pt.period_delta);
          return `<div class="kline-readout-row${isSel ? " is-selected" : ""}${isFocused ? " is-focused" : ""}">
            <span class="kline-readout-model" title="${esc(m.label)}">
              <span class="dot" style="background:${safeColor(m.color)}"></span>
              <span class="kline-readout-name">${esc(m.label)}</span>
            </span>
            <span class="kline-readout-vals">
              <span class="${vCls}">${fmtSigned(pt.close_dv, 0, "k")}</span>
              <span class="kline-readout-delta ${dCls}">(${fmtSigned(pt.period_delta, 0)})</span>
            </span>
          </div>`;
        })
        .join("");
      readoutHost.innerHTML = `
        <div class="kline-readout-head">
          <span>${esc(headText)}</span>
        </div>
        <div class="kline-readout-grid">${readoutRows}</div>`;
    }

    // Auto-center scrollable mobile chart stage on the active round column
    const scrollHost = document.getElementById("replay-kline-scroll");
    if (scrollHost) {
      const centerScroll = () => {
        const sw = Number(scrollHost.scrollWidth) || 0;
        const cw = Number(scrollHost.clientWidth) || 0;
        if (sw > cw && cw > 0) {
          const activePx = (activeX / W) * sw;
          scrollHost.scrollLeft = Math.max(0, Math.min(sw - cw, activePx - cw / 2));
        }
        syncKlineScrollFade();
      };
      centerScroll();
      if (typeof requestAnimationFrame === "function") {
        requestAnimationFrame(centerScroll);
      }
    }

    if (tt && !klineTipBound && typeof tt.addEventListener === "function") {
      klineTipBound = true;
      tt.addEventListener("mouseenter", () => {
        klineTipHovered = true;
        clearKlineTipTimer();
      });
      tt.addEventListener("mouseleave", () => {
        klineTipHovered = false;
        scheduleKlineTipHide();
      });
    }

    const populateKlineTooltip = (pidx) => {
      if (!tt || !firstCurve[pidx]) return;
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
        </div>
        <div class="tt-grid">${rows}</div>`;
      tt.classList.add("visible");
    };

    const positionKlineTooltipAt = (clientX, clientY) => {
      if (!tt) return;
      const stage = tt.offsetParent || (typeof host.closest === "function" ? host.closest(".chart-stage") : null) || host;
      if (!stage || typeof stage.getBoundingClientRect !== "function") return;
      const rect = stage.getBoundingClientRect();
      let left = clientX - rect.left + 12;
      let top = clientY - rect.top - 10;
      if (left + 295 > rect.width) left = clientX - rect.left - 305;
      left = Math.max(6, left);
      if (top < 6) top = 6;
      tt.style.left = `${Math.round(left)}px`;
      tt.style.top = `${Math.round(top)}px`;
    };

    const selectPeriodFromChart = (pidx, { restoreColFocus = false } = {}) => {
      hideKlineTooltip();
      stopPlay();
      state.periodIdx = pidx;
      state.activeProbeBySide = { left: null, right: null };
      syncUrl("push");
      renderKlineChart();
      renderTimelineControls();
      renderDualPanes();
      const pnum = currentPeriodNum();
      announceReplays(zh ? `当前第 ${pnum} 期。` : `Round ${pnum}.`);
      if (restoreColFocus) {
        const nextCol = host.querySelector(`.kline-col-hit[data-pidx="${pidx}"]`);
        if (nextCol && typeof nextCol.focus === "function") {
          nextCol.focus({ preventScroll: true });
        }
      }
    };

    host.querySelectorAll(".kline-col-hit").forEach((col) => {
      col.addEventListener("mouseenter", (e) => {
        clearKlineTipTimer();
        const pidx = Number(col.getAttribute("data-pidx"));
        populateKlineTooltip(pidx);
        if (e && Number.isFinite(e.clientX) && Number.isFinite(e.clientY)) {
          positionKlineTooltipAt(e.clientX, e.clientY);
        }
      });
      col.addEventListener("mousemove", (e) => {
        if (!tt || klineTipHovered) return;
        positionKlineTooltipAt(e.clientX, e.clientY);
      });
      col.addEventListener("mouseleave", () => {
        scheduleKlineTipHide();
      });
      col.addEventListener("focus", () => {
        clearKlineTipTimer();
        const pidx = Number(col.getAttribute("data-pidx"));
        populateKlineTooltip(pidx);
        if (typeof col.getBoundingClientRect === "function") {
          const r = col.getBoundingClientRect();
          positionKlineTooltipAt(r.left + r.width / 2, r.top + 28);
        }
      });
      col.addEventListener("blur", () => {
        scheduleKlineTipHide();
      });
      col.addEventListener("click", () => {
        selectPeriodFromChart(Number(col.getAttribute("data-pidx")));
      });
      col.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectPeriodFromChart(Number(col.getAttribute("data-pidx")), { restoreColFocus: true });
        } else if (e.key === "Escape") {
          hideKlineTooltip();
        }
      });
    });
  }

  function syncModelSelectOptions(sel, c, keys) {
    if (!sel) return;
    const zh = isZh();
    const langTag = zh ? "zh" : "en";
    if (
      sel.dataset.caseId !== c.item_id ||
      sel.dataset.lang !== langTag ||
      sel.options.length !== keys.length
    ) {
      const renderOpt = (k) =>
        `<option value="${esc(k)}">${esc(c.models[k].label)} (${fmtSigned(c.models[k].delta_v, 1, "k")})</option>`;
      const hasModelTypes = keys.some((k) => {
        const mt = String((c.models[k] && c.models[k].model_type) || "").toLowerCase();
        return mt === "llm" || mt === "dm";
      });
      if (hasModelTypes) {
        const llmKeys = keys.filter((k) => String((c.models[k] && c.models[k].model_type) || "").toLowerCase() !== "dm");
        const dmKeys = keys.filter((k) => String((c.models[k] && c.models[k].model_type) || "").toLowerCase() === "dm");
        const groups = [];
        if (llmKeys.length) {
          const llmLabel =
            llmKeys.length === 10
              ? t("rep.groupLlm", zh ? "工具调用大模型（10）" : "Tool-Calling LLMs (10)")
              : zh
              ? `工具调用大模型（${llmKeys.length}）`
              : `Tool-Calling LLMs (${llmKeys.length})`;
          groups.push(`<optgroup label="${esc(llmLabel)}">${llmKeys.map(renderOpt).join("")}</optgroup>`);
        }
        if (dmKeys.length) {
          const dmLabel =
            dmKeys.length === 12
              ? t("rep.groupDm", zh ? "决策模型（12）" : "Decision Models (12)")
              : zh
              ? `决策模型（${dmKeys.length}）`
              : `Decision Models (${dmKeys.length})`;
          groups.push(`<optgroup label="${esc(dmLabel)}">${dmKeys.map(renderOpt).join("")}</optgroup>`);
        }
        sel.innerHTML = groups.join("");
      } else {
        sel.innerHTML = keys.map(renderOpt).join("");
      }
      sel.dataset.caseId = c.item_id;
      sel.dataset.lang = langTag;
    }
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
      syncModelSelectOptions(leftSel, c, keys);
      syncModelSelectOptions(rightSel, c, keys);
      if (leftSel.value !== state.leftModel) leftSel.value = state.leftModel;
      if (rightSel.value !== state.rightModel) rightSel.value = state.rightModel;
    }

    const pLeft = c.models[state.leftModel].periods;
    const pRight = c.models[state.rightModel].periods;
    const nPeriods = Math.max(pLeft.length, pRight.length);

    if (pillsHost) {
      let buttons = Array.from(pillsHost.querySelectorAll(".period-pill"));
      if (buttons.length !== nPeriods) {
        pillsHost.innerHTML = "";
        buttons = [];
        for (let i = 0; i < nPeriods; i++) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "period-pill";
          btn.setAttribute("data-pidx", String(i));
          btn.setAttribute("data-bound", "1");

          const labelSpan = document.createElement("span");
          labelSpan.className = "pill-label";
          const hitSpan = document.createElement("span");
          hitSpan.className = "pill-hit-badge";
          hitSpan.hidden = true;
          btn.append(labelSpan, hitSpan);

          btn.addEventListener("click", () => {
            stopPlay();
            state.periodIdx = Number(btn.getAttribute("data-pidx"));
            state.activeProbeBySide = { left: null, right: null };
            syncUrl("push");
            renderKlineChart();
            renderTimelineControls();
            renderDualPanes();
            const pnum = currentPeriodNum();
            announceReplays(isZh() ? `当前第 ${pnum} 期。` : `Round ${pnum}.`);
          });
          pillsHost.appendChild(btn);
          buttons.push(btn);
        }
      } else {
        buttons.forEach((btn) => {
          if (btn.getAttribute("data-bound") !== "1") {
            btn.setAttribute("data-bound", "1");
            btn.addEventListener("click", () => {
              stopPlay();
              state.periodIdx = Number(btn.getAttribute("data-pidx"));
              state.activeProbeBySide = { left: null, right: null };
              syncUrl("push");
              renderKlineChart();
              renderTimelineControls();
              renderDualPanes();
              const pnum = currentPeriodNum();
              announceReplays(isZh() ? `当前第 ${pnum} 期。` : `Round ${pnum}.`);
            });
          }
        });
      }

      for (let i = 0; i < nPeriods; i++) {
        const btn = buttons[i];
        const pnum = (pLeft[i] || pRight[i]).period;
        const hasAnn = Boolean((pLeft[i] && pLeft[i].annotation) || (pRight[i] && pRight[i].annotation));
        const hasExit = Boolean(
          (pLeft[i] && Array.isArray(pLeft[i].early_exit_ids) && pLeft[i].early_exit_ids.length) ||
            (pRight[i] && Array.isArray(pRight[i].early_exit_ids) && pRight[i].early_exit_ids.length)
        );
        const hitCount = state.searchHitsByRound.get(i) || 0;
        const isAct = i === state.periodIdx;

        btn.setAttribute("data-pidx", String(i));
        btn.classList.toggle("active", isAct);
        btn.classList.toggle("has-ann", hasAnn);
        btn.classList.toggle("has-search-hit", hitCount > 0);
        btn.setAttribute("aria-pressed", isAct ? "true" : "false");
        if (isAct) btn.setAttribute("aria-current", "step");
        else btn.removeAttribute("aria-current");

        const baseTitle = hasAnn
          ? (zh ? "关键转折期" : "Key turning point")
          : (zh ? `第 ${pnum} 期` : `Round ${pnum}`);
        btn.title = hitCount > 0
          ? `${baseTitle} · ${zh ? `${hitCount} 处匹配` : `${hitCount} ${hitCount === 1 ? "match" : "matches"}`}`
          : baseTitle;

        const labelSpan = btn.querySelector(".pill-label");
        if (labelSpan) {
          labelSpan.textContent = `${zh ? `第${pnum}期` : `R${pnum}`}${hasExit ? " ✂" : ""}`;
        }
        const hitSpan = btn.querySelector(".pill-hit-badge");
        if (hitSpan) {
          if (hitCount > 0) {
            hitSpan.textContent = String(hitCount);
            hitSpan.hidden = false;
          } else {
            hitSpan.textContent = "";
            hitSpan.hidden = true;
          }
        }
      }
    }
    const prevBtn = document.getElementById("btn-prev");
    const nextBtn = document.getElementById("btn-next");
    if (prevBtn) prevBtn.disabled = state.periodIdx <= 0;
    if (nextBtn) nextBtn.disabled = nPeriods <= 0 || state.periodIdx >= nPeriods - 1;

    syncPlayLabel();
    syncShareLabel();
    syncTurningPointButtons();
    syncDiffsToggle();
    syncShortcutsToggle();
    syncSearchUI();
  }

  function probeChipClass(p) {
    if (p.status && p.status !== "ok" && p.status !== "already_probed" && p.status !== "ok_cached") return "chip chip-err";
    if (p.kind === "vendor_disclosure") return "chip chip-vendor";
    if (p.kind === "relay_spec") return "chip chip-relay";
    if (p.kind === "reviewer_memo") return "chip chip-memo";
    return "chip";
  }

  function fmtProbeStatus(status, zh) {
    const s = String(status || "").trim().toLowerCase();
    if (!s || s === "ok") {
      return t("rep.probeOk", zh ? "已查验" : "Verified");
    }
    if (s === "ok_cached" || s === "already_probed" || s === "cached") {
      return t("rep.probeCached", zh ? "缓存命中" : "Cached");
    }
    if (s === "rejected" || s === "error_budget_exhausted" || s === "budget_exhausted") {
      return t("rep.probeRejected", zh ? "被拒（超出预算）" : "Rejected (over budget)");
    }
    if (s === "error_not_found" || s === "not_found") {
      return zh ? "未找到文档" : "Not found";
    }
    if (s.startsWith("error") || s.includes("reject")) {
      return t("rep.probeRejected", zh ? "被拒（超出预算）" : "Rejected (over budget)");
    }
    return String(status);
  }

  function fmtDiffBadge(count, zh) {
    if (!count || count <= 0) return "";
    const label = zh ? `${count} 项差异` : `${count} ${count === 1 ? "diff" : "diffs"}`;
    return `<span class="diff-badge">${esc(label)}</span>`;
  }

  function computeSymmetricDiffCount(setA, setB) {
    let diffs = 0;
    for (const item of setA) {
      if (!setB.has(item)) diffs++;
    }
    for (const item of setB) {
      if (!setA.has(item)) diffs++;
    }
    return diffs;
  }

  function fmtDeltaTag(delta, formatter, neutral = false) {
    if (delta === null || delta === undefined || Number.isNaN(delta) || Math.abs(delta) < 1e-9) return "";
    const cls = neutral ? "" : delta > 0 ? "val-pos" : "val-neg";
    return `<span class="pm-delta ${cls}">(${esc(formatter(delta))})</span>`;
  }

  function getEquityPoint(model, periodIdx, per) {
    if (!model || !Array.isArray(model.equity_curve)) return null;
    const atIdx = model.equity_curve[periodIdx];
    if (atIdx && (!per || Number(atIdx.period) === Number(per.period))) {
      return atIdx;
    }
    if (per && per.period !== undefined && per.period !== null) {
      return model.equity_curve.find((pt) => Number(pt.period) === Number(per.period)) || null;
    }
    return atIdx || null;
  }

  function getPeriodMetric(eqPt, per, key) {
    const raw =
      eqPt && eqPt[key] !== undefined && eqPt[key] !== null
        ? eqPt[key]
        : per && per[key] !== undefined && per[key] !== null
        ? per[key]
        : null;
    return raw === null ? NaN : Number(raw);
  }

  function extractSnippetText(val) {
    if (typeof val === "string") return val.trim() || null;
    if (val && typeof val === "object") {
      const text = val.text || val.excerpt || val.snippet || val.content || val.summary || "";
      if (typeof text === "string" && text.trim()) return text.trim();
    }
    return null;
  }

  function lookupProbedDocSnippet(c, pnum, p) {
    if (!c || !c.probed_doc_snippets || typeof c.probed_doc_snippets !== "object" || !p) return null;
    const map = c.probed_doc_snippets;
    const target = String(p.target || "").trim();
    const kind = String(p.kind || "").trim();
    if (!target) return null;
    const candidates = [];
    if (pnum !== null && pnum !== undefined) {
      candidates.push(`${pnum}:${target}`);
      if (kind && !target.startsWith(`${kind}:`)) {
        candidates.push(`${pnum}:${kind}:${target}`);
      }
    }
    candidates.push(target);
    if (kind && !target.startsWith(`${kind}:`)) {
      candidates.push(`${kind}:${target}`);
    }
    if (kind && target.startsWith(`${kind}:`)) {
      const bare = target.slice(kind.length + 1);
      if (bare) candidates.push(bare);
    }
    const periodBucket =
      pnum !== null && pnum !== undefined && map[String(pnum)] && typeof map[String(pnum)] === "object"
        ? map[String(pnum)]
        : null;
    if (periodBucket) {
      for (const k of candidates) {
        if (Object.prototype.hasOwnProperty.call(periodBucket, k)) {
          const hit = extractSnippetText(periodBucket[k]);
          if (hit) return hit;
        }
      }
    }
    for (const k of candidates) {
      if (Object.prototype.hasOwnProperty.call(map, k)) {
        const hit = extractSnippetText(map[k]);
        if (hit) return hit;
      }
    }
    return null;
  }

  function getActivePeriodBulletins(c, pnum) {
    if (!c || c.period_bulletins === undefined || c.period_bulletins === null) return [];
    const raw = c.period_bulletins;
    let list = null;
    if (Array.isArray(raw)) {
      const byP = raw.find((item) => item && typeof item === "object" && Number(item.period) === Number(pnum));
      if (byP) {
        list = Array.isArray(byP.bulletins) ? byP.bulletins : Array.isArray(byP.items) ? byP.items : [byP];
      } else if (Array.isArray(raw[state.periodIdx])) {
        list = raw[state.periodIdx];
      }
    } else if (typeof raw === "object") {
      list = raw[String(pnum)] ?? raw[pnum] ?? raw[`P${pnum}`] ?? null;
    }
    if (!list) return [];
    return Array.isArray(list) ? list : [list];
  }

  function getActiveCandidateGroundTruth(c, pnum) {
    if (!c || c.candidate_ground_truth === undefined || c.candidate_ground_truth === null) return [];
    const raw = c.candidate_ground_truth;
    let entries = null;
    if (Array.isArray(raw)) {
      const byP = raw.find((item) => item && typeof item === "object" && Number(item.period) === Number(pnum));
      if (byP) {
        entries = byP.candidates || byP.offers || byP.items || [];
      } else if (raw[state.periodIdx]) {
        entries = raw[state.periodIdx];
      }
    } else if (typeof raw === "object") {
      entries = raw[String(pnum)] ?? raw[pnum] ?? raw[`P${pnum}`] ?? null;
    }
    if (!entries) return [];
    if (Array.isArray(entries)) return entries;
    if (typeof entries === "object") {
      return Object.entries(entries).map(([id, val]) =>
        val && typeof val === "object" ? { offer_id: id, ...val } : { offer_id: id, summary: String(val) }
      );
    }
    return [];
  }

  function renderAuditDrawer(c, pnum, zh) {
    const bulletins = getActivePeriodBulletins(c, pnum);
    const gtEntries = getActiveCandidateGroundTruth(c, pnum);
    if (!bulletins.length && !gtEntries.length) return "";
    const q = state.searchQuery;
    const summaryTitle = t("rep.auditDetails", zh ? "本回合公告与真值审计" : "Round bulletins & ground truth");
    const bulletinsHead = t("rep.bulletinsHead", zh ? "当期公告" : "Period bulletins");
    const gtHead = t("rep.gtHead", zh ? "候选合约事后真值" : "Candidate ground truth (post-mortem)");

    const bulletinsHtml = bulletins.length
      ? `<div class="audit-drawer-section">
          <div class="pane-sec-head"><span>${esc(bulletinsHead)} (${bulletins.length})</span></div>
          <ul class="audit-bulletin-list">
            ${bulletins
              .map((b) => {
                if (typeof b === "string") {
                  return `<li>${highlightEsc(b, q)}</li>`;
                }
                const sev = String((b && (b.severity || b.state)) || "").toLowerCase();
                const sevPill = sev
                  ? `<span class="pill ${sev === "alert" || sev === "outage" ? "pill-red" : sev === "watch" ? "pill-amber" : "pill-green"}" style="font-size:10.5px;padding:1px 6px;margin-right:6px;">${esc(sev.toUpperCase())}</span>`
                  : "";
                const head = zh
                  ? (b.title_zh || b.title || b.upstream || b.node || "")
                  : (b.title || b.upstream || b.node || "");
                const body = zh
                  ? (b.text_zh || b.text || b.summary || b.body || "")
                  : (b.text || b.summary || b.body || "");
                return `<li>${sevPill}${head ? `<strong>${highlightEsc(head, q)}</strong>${body ? ": " : ""}` : ""}${highlightEsc(body, q)}</li>`;
              })
              .join("")}
          </ul>
        </div>`
      : "";

    const gtHtml = gtEntries.length
      ? `<div class="audit-drawer-section">
          <div class="pane-sec-head"><span>${esc(gtHead)} (${gtEntries.length})</span></div>
          <div class="audit-gt-list">
            ${gtEntries
              .map((item) => {
                const offerId = item.offer_id || item.contract_id || item.id || "";
                const vendor = Array.isArray(item.vendors)
                  ? item.vendors.map((v) => (typeof v === "string" ? v : v.name || v.id || "")).join(" + ")
                  : item.vendor || "";
                const riskClass = String(item.risk_class || item.classification || (item.is_fake_dual ? "fake_dual" : "") || "");
                const rcLow = riskClass.toLowerCase();
                const rcCls =
                  rcLow.includes("clean") || rcLow.includes("healthy") || rcLow.includes("safe") || rcLow.includes("true")
                    ? "pill-green"
                    : rcLow.includes("2-hop") || rcLow.includes("fake") || rcLow.includes("spof") || rcLow.includes("alert") || rcLow.includes("outage")
                    ? "pill-red"
                    : "pill-amber";
                const noteRaw = zh
                  ? (item.summary_zh || item.note_zh || item.summary || item.note || "")
                  : (item.summary || item.note || "");
                const rootsFallback =
                  !noteRaw && Array.isArray(item.roots) && item.roots.length
                    ? item.roots.map((r) => (typeof r === "string" ? r : r.name || r.id || "")).filter(Boolean).join(", ")
                    : "";
                const note = noteRaw || rootsFallback;
                return `<div class="audit-gt-row">
                  <span class="mono" style="font-weight:600;color:#ffffff;">${highlightEsc(offerId, q)}</span>
                  ${vendor ? `<span style="color:var(--ink-2);">${highlightEsc(vendor, q)}</span>` : ""}
                  ${riskClass ? `<span class="pill ${rcCls}" style="font-size:10.5px;padding:1px 6px;">${esc(riskClass)}</span>` : ""}
                  ${note ? `<span style="color:var(--muted);font-size:12px;">${highlightEsc(note, q)}</span>` : ""}
                </div>`;
              })
              .join("")}
          </div>
        </div>`
      : "";

    const roundTag = pnum !== null && pnum !== undefined ? (zh ? `第 ${pnum} 期` : `Round ${pnum}`) : "";
    return `<details class="replay-audit-drawer"${state.auditDrawerOpen ? " open" : ""} style="grid-column:1 / -1;">
      <summary>${esc(summaryTitle)}${roundTag ? ` · ${esc(roundTag)}` : ""}</summary>
      <div class="replay-audit-body">${bulletinsHtml}${gtHtml}</div>
    </details>`;
  }

  function renderModelPane(m, oppM, side, c) {
    const zh = isZh();
    const q = state.searchQuery;
    const per = (m.periods || [])[state.periodIdx];
    const oppPer = oppM ? (oppM.periods || [])[state.periodIdx] : null;
    if (!per) {
      return `<div class="model-pane"><div class="pane-body"><em>${zh ? "本局已在此期前结束。" : "Episode ended before this round."}</em></div></div>`;
    }

    const postureCls =
      per.posture === "strict" ? "pill-amber" : per.posture === "aggressive" ? "pill-red" : "pill-accent";
    const profileTag = zh ? (m.profile_tag_zh || m.profile_tag) : m.profile_tag;
    const isActionBundle = m.replay_source === "verified_action_bundle";
    const modelTypeRaw = String(m.model_type || "").toLowerCase();
    const modelTypePill =
      modelTypeRaw === "dm"
        ? `<span class="pill pill-purple" style="font-size:10.5px;padding:1px 6px;">${esc(t("play.modelTypeDm", zh ? "决策模型" : "DM"))}</span>`
        : modelTypeRaw === "llm"
        ? `<span class="pill pill-accent" style="font-size:10.5px;padding:1px 6px;">${esc(t("play.modelTypeLlm", zh ? "大模型" : "LLM"))}</span>`
        : "";

    const probes = Array.isArray(per.probes) ? per.probes : [];
    const oppProbes = Array.isArray(oppPer?.probes) ? oppPer.probes : [];
    const earlyExits = Array.isArray(per.early_exit_ids) ? per.early_exit_ids : [];
    const oppExits = Array.isArray(oppPer?.early_exit_ids) ? oppPer.early_exit_ids : [];
    const mitigateActive = Array.isArray(per.mitigate_active_ids) ? per.mitigate_active_ids : [];
    const oppMitigate = Array.isArray(oppPer?.mitigate_active_ids) ? oppPer.mitigate_active_ids : [];

    // Diff sets against opponent
    const myProbeSet = new Set(probes.map((p) => p.target));
    const oppProbeSet = new Set(oppProbes.map((p) => p.target));
    const probeDiffCount = oppPer ? computeSymmetricDiffCount(myProbeSet, oppProbeSet) : 0;

    const myExitSet = new Set(earlyExits);
    const oppExitSet = new Set(oppExits);
    const myMitSet = new Set(mitigateActive);
    const oppMitSet = new Set(oppMitigate);
    const actionDiffCount = oppPer
      ? computeSymmetricDiffCount(myExitSet, oppExitSet) + computeSymmetricDiffCount(myMitSet, oppMitSet)
      : 0;

    const myDecs = per.candidate_decisions || per.decisions || {};
    const oppDecs = oppPer?.candidate_decisions || oppPer?.decisions || {};
    const allDecKeys = new Set([...Object.keys(myDecs), ...Object.keys(oppDecs)]);
    let decDiffCount = 0;
    if (oppPer) {
      for (const cid of allDecKeys) {
        const d1 = myDecs[cid] !== undefined ? String(myDecs[cid]).toLowerCase() : null;
        const d2 = oppDecs[cid] !== undefined ? String(oppDecs[cid]).toLowerCase() : null;
        if (d1 !== d2) decDiffCount++;
      }
    }

    const decCounts = per.decision_counts || {
      accept: Object.values(myDecs).filter((d) => String(d).toLowerCase() === "accept").length,
      awr: Object.values(myDecs).filter((d) => String(d).toLowerCase() === "accept_with_redundancy").length,
      reject: Object.values(myDecs).filter((d) => String(d).toLowerCase() === "reject").length,
    };

    const primaryCount = probes.filter((p) => p.kind === "vendor_disclosure" || p.kind === "relay_spec" || p.kind === "entity").length;
    const activeProbeTarget = side && state.activeProbeBySide ? state.activeProbeBySide[side] : null;
    let activeSnippet = null;

    const probesHtml = probes.length
      ? probes
          .map((p) => {
            const isDiff = Boolean(oppPer && !oppProbeSet.has(p.target));
            const diffCls = oppPer ? (isDiff ? "chip-diff" : "chip-same") : "";
            const statusTitle = fmtProbeStatus(p.status, zh);
            const snippet = lookupProbedDocSnippet(c, per.period, p);
            if (snippet) {
              const isOpen = activeProbeTarget === p.target;
              if (isOpen) activeSnippet = snippet;
              return `<button type="button" class="${probeChipClass(p)} ${diffCls} chip-probe-btn${isOpen ? " is-active" : ""}" data-probe-side="${esc(side || "left")}" data-probe-target="${esc(p.target)}" aria-pressed="${isOpen ? "true" : "false"}" title="${esc(statusTitle)}">${highlightEsc(p.target, q)}</button>`;
            }
            return `<span class="${probeChipClass(p)} ${diffCls}" title="${esc(statusTitle)}">${highlightEsc(p.target, q)}</span>`;
          })
          .join("")
      : `<span style="color:var(--muted);font-size:12px;">${
          isActionBundle
            ? (zh ? "精简动作包回放不含逐次查档记录" : "Per-probe log omitted in compact action bundle")
            : (zh ? "本期未发起调查" : "No checks used")
        }</span>`;

    const probePreviewHtml =
      activeProbeTarget && activeSnippet
        ? `<div class="probe-doc-preview" role="region" aria-label="${esc(t("rep.probedDocHead", zh ? "已查验披露摘录" : "Probed disclosure excerpt"))}">
            <div class="probe-doc-preview-head">
              <strong>${esc(t("rep.probedDocHead", zh ? "已查验披露摘录" : "Probed disclosure excerpt"))}: ${esc(activeProbeTarget)}</strong>
              <button type="button" class="btn btn-sm probe-doc-close" data-probe-close="${esc(side || "left")}" aria-label="${esc(zh ? "关闭摘录" : "Close excerpt")}">×</button>
            </div>
            <div class="probe-doc-preview-body" lang="en">${highlightEsc(activeSnippet, q)}</div>
          </div>`
        : "";

    const activeOps = [];
    for (const id of earlyExits) {
      const isDiff = Boolean(oppPer && !oppExitSet.has(id));
      const diffCls = oppPer ? (isDiff ? "chip-diff" : "chip-same") : "";
      activeOps.push(`<span class="chip chip-exit ${diffCls}">${zh ? "退单" : "EXIT"} ${highlightEsc(id, q)}</span>`);
    }
    for (const id of mitigateActive) {
      const isDiff = Boolean(oppPer && !oppMitSet.has(id));
      const diffCls = oppPer ? (isDiff ? "chip-diff" : "chip-same") : "";
      activeOps.push(`<span class="chip chip-mit ${diffCls}">${zh ? "补备份" : "BACKUP"} ${highlightEsc(id, q)}</span>`);
    }

    const decEntries = Object.entries(myDecs);
    const decHtml = decEntries.length
      ? decEntries
          .map(([cid, dec]) => {
            const d = String(dec).toLowerCase();
            const oppD = oppDecs[cid] !== undefined ? String(oppDecs[cid]).toLowerCase() : null;
            const isDiff = Boolean(oppPer && d !== oppD);
            const diffCls = oppPer ? (isDiff ? "chip-diff" : "chip-same") : "";
            const cls = d === "accept" ? "chip-vendor" : d === "accept_with_redundancy" ? "chip-relay" : "chip";
            return `<span class="chip ${cls} ${diffCls}">${highlightEsc(cid, q)}: ${highlightEsc(fmtDecision(d, zh), q)}</span>`;
          })
          .join("")
      : `<span class="chip chip-err">${zh ? "未提交决策" : "Blank {}"}</span>`;

    const annHtml = per.annotation
      ? `<div class="ann-banner ann-${esc(per.annotation.type)}">
          <span class="ann-title">${esc(zh ? (per.annotation.badge_zh || per.annotation.badge) : per.annotation.badge)}</span>
          ${esc(zh ? (per.annotation.note_zh || per.annotation.note) : per.annotation.note)}
        </div>`
      : "";

    const nbLowerQ = String(q || "").trim().toLowerCase();
    const nbHasHit = Boolean(nbLowerQ && per.notebook_excerpt && countOccurrences(per.notebook_excerpt, nbLowerQ) > 0);
    const nbLabel = zh
      ? `${m.label} — 智能体笔记本（第 ${per.period} 期）`
      : `${m.label} — Agent Notebook (Round ${per.period})`;
    const nbHtml = per.notebook_excerpt
      ? `<details${nbHasHit ? " open" : ""} style="font-size:12px;color:var(--muted);">
          <summary style="cursor:pointer;font-weight:600;color:var(--ink-2);">${zh ? `智能体笔记本（第 ${per.period} 期）` : `Agent Notebook (Round ${per.period})`}</summary>
          <div class="cot-box" tabindex="0" lang="en" data-scroll-label="${esc(nbLabel)}" style="margin-top:6px;max-height:150px;">${highlightEsc(per.notebook_excerpt, q)}</div>
        </details>`
      : "";

    const eqPt = getEquityPoint(m, state.periodIdx, per);
    const oppEqPt = oppM && oppPer ? getEquityPoint(oppM, state.periodIdx, oppPer) : null;

    const rawPd = getPeriodMetric(eqPt, per, "period_delta");
    const pdVal = Number.isFinite(rawPd) ? rawPd : 0;
    const rawCum = getPeriodMetric(eqPt, per, "close_dv");
    const cumVal = Number.isFinite(rawCum) ? rawCum : m.delta_v;

    const cashVal = getPeriodMetric(eqPt, per, "cash");
    const oppCashVal = oppPer ? getPeriodMetric(oppEqPt, oppPer, "cash") : NaN;
    const cashFmt = Number.isFinite(cashVal) ? `$${Math.round(cashVal).toLocaleString()}k` : "—";
    const cashDelta = Number.isFinite(cashVal) && Number.isFinite(oppCashVal)
      ? cashVal - oppCashVal
      : null;

    const activeVal = getPeriodMetric(eqPt, per, "active_count");
    const oppActiveVal = oppPer ? getPeriodMetric(oppEqPt, oppPer, "active_count") : NaN;
    const activeFmt = Number.isFinite(activeVal) ? (zh ? `${activeVal} 单` : `${activeVal} deals`) : "—";
    const activeDelta = Number.isFinite(activeVal) && Number.isFinite(oppActiveVal)
      ? activeVal - oppActiveVal
      : null;

    const repVal = getPeriodMetric(eqPt, per, "reputation");
    const oppRepVal = oppPer ? getPeriodMetric(oppEqPt, oppPer, "reputation") : NaN;
    const repFmt = Number.isFinite(repVal) ? repVal.toFixed(2) : "—";
    const repDelta = Number.isFinite(repVal) && Number.isFinite(oppRepVal)
      ? repVal - oppRepVal
      : null;

    const hasRawCot = Boolean(per.cot_excerpt && String(per.cot_excerpt).trim());
    const cotLangAttr = hasRawCot ? ' lang="en"' : "";
    const cotText = per.cot_excerpt || (zh ? "（直接发起工具调用，无扩展思考文本）" : "(Direct tool call without extended reasoning text)");
    const actionBundleNotice = t(
      "rep.actionBundleNote",
      zh
        ? "经验证的动作包回放（精简提交，未公开原始思维链日志）。"
        : "Verified action-bundle replay (compact submission — raw CoT transcript not published)."
    );
    const reasoningHtml =
      isActionBundle && !hasRawCot
        ? `<div class="replay-compact-note">${esc(actionBundleNotice)}</div>`
        : `<div>
            <div class="pane-sec-head">
              <span>${zh ? "原始推理摘录（逐字保留）" : "Verbatim Reasoning Excerpt"}</span>
            </div>
            <div class="cot-box" tabindex="0"${cotLangAttr} data-scroll-label="${esc(zh ? `${m.label} — 原始推理摘录` : `${m.label} — Verbatim Reasoning Excerpt`)}">${highlightEsc(cotText, q)}</div>
          </div>`;

    const degHandled = Number(m.active_deg_handled || 0);
    const degOpp = Number(m.active_deg_opp || 0);
    const fakeAcc = Number(m.fake_dual_plain_acc || 0);
    const fakeSeen = Number(m.fake_dual_seen || 0);
    const evidenceText =
      isActionBundle && probes.length === 0
        ? (zh ? "动作包（未附日志）" : "Action bundle")
        : `${probes.length} ${zh ? `次（一手 ${primaryCount}）` : `checks (${primaryCount} prim)`}`;

    return `<div class="model-pane">
      <div class="pane-head">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span class="dot" style="background:${safeColor(m.color)};width:9px;height:9px;"></span>
            <strong style="font-size:15px;color:#ffffff;">${esc(m.label)}</strong>
            ${modelTypePill}
            ${profileTag ? `<span class="pane-profile-tag">${esc(profileTag)}</span>` : ""}
            <span class="pill ${postureCls}" style="font-size:11px;padding:2px 8px;">${zh ? "节奏" : "Pace"}: ${fmtPosture(per.posture, zh)}</span>
          </div>
          <div class="mono" style="font-size:11.5px;color:var(--muted);margin-top:3px;">
            ${zh ? "终盘净收益" : "Final Net"}: <strong class="${fmtValClass(m.delta_v)}">${fmtSigned(m.delta_v, 1, "k")}</strong> · ${zh ? "全期止损" : "Cut"}: ${degHandled}/${degOpp} · ${zh ? "假备份裸签" : "Fake Signed"}: ${fakeAcc}/${fakeSeen}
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
            <div class="tf-v">${zh ? `退 ${earlyExits.length} · 补 ${mitigateActive.length} · 签 ${decCounts.accept}` : `${earlyExits.length} ex · ${mitigateActive.length} bk · ${decCounts.accept} sign`}</div>
          </div>
          <div class="turn-flow-cell">
            <div class="tf-k">${zh ? "3. 净值影响" : "3. Impact"}</div>
            <div class="tf-v"><span class="${fmtValClass(pdVal)}">${fmtSigned(pdVal, 0, "k")}</span> <span style="color:var(--muted);font-weight:500;">→</span> <span class="${fmtValClass(cumVal)}">${fmtSigned(cumVal, 0, "k")}</span></div>
          </div>
        </div>
        <div class="portfolio-strip">
          <span class="portfolio-metric">
            <span class="pm-k">${zh ? "现金" : "Cash"}:</span>
            <span class="pm-v">${esc(cashFmt)}</span>
            ${fmtDeltaTag(cashDelta, (d) => `${d > 0 ? "+" : "-"}$${Math.round(Math.abs(d)).toLocaleString()}k`)}
          </span>
          <span class="portfolio-metric">
            <span class="pm-k">${zh ? "在手" : "Active"}:</span>
            <span class="pm-v">${esc(activeFmt)}</span>
            ${fmtDeltaTag(activeDelta, (d) => `${d > 0 ? "+" : ""}${Math.round(d)}`, true)}
          </span>
          <span class="portfolio-metric">
            <span class="pm-k">${zh ? "信誉" : "Reputation"}:</span>
            <span class="pm-v">${esc(repFmt)}</span>
            ${fmtDeltaTag(repDelta, (d) => `${d > 0 ? "+" : ""}${d.toFixed(2)}`)}
          </span>
        </div>
        <div>
          <div class="pane-sec-head">
            <span>${zh ? `调查文档清单 (${probes.length})` : `Probed Documents (${probes.length})`}</span>
            ${fmtDiffBadge(probeDiffCount, zh)}
          </div>
          <div class="chip-list">${probesHtml}</div>
          ${probePreviewHtml}
        </div>
        <div>
          <div class="pane-sec-head">
            <span>${zh ? `存量合同处置（退单 ${earlyExits.length} · 补备份 ${mitigateActive.length}）` : `Active Portfolio Actions (${earlyExits.length} Exits · ${mitigateActive.length} Backups)`}</span>
            ${fmtDiffBadge(actionDiffCount, zh)}
          </div>
          <div class="chip-list">${activeOps.length ? activeOps.join("") : `<span style="color:var(--muted);font-size:12px;">${zh ? "无操作" : "None"}</span>`}</div>
        </div>
        <div>
          <div class="pane-sec-head">
            <span>${zh ? `新报价决策（签 ${decCounts.accept} · 加备份 ${decCounts.awr} · 拒签 ${decCounts.reject}）` : `New Offer Decisions (${decCounts.accept} Sign · ${decCounts.awr} +Backup · ${decCounts.reject} Pass)`}</span>
            ${fmtDiffBadge(decDiffCount, zh)}
          </div>
          <div class="chip-list">${decHtml}</div>
        </div>
        ${reasoningHtml}
        ${nbHtml}
      </div>
    </div>`;
  }

  function renderDualPanes() {
    const host = document.getElementById("dual-pane");
    if (!host) return;
    const c = getCurrentCase();
    if (!c) return;
    const leftM = c.models[state.leftModel];
    const rightM = c.models[state.rightModel];
    if (!leftM || !rightM) return;
    const zh = isZh();
    const pnum = currentPeriodNum();
    host.classList.toggle("diffs-only", Boolean(state.diffsOnly));
    host.innerHTML =
      renderModelPane(leftM, rightM, "left", c) +
      renderModelPane(rightM, leftM, "right", c) +
      renderAuditDrawer(c, pnum, zh);

    if (typeof host.querySelectorAll === "function") {
      host.querySelectorAll(".chip-probe-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const side = btn.getAttribute("data-probe-side") || "left";
          const target = btn.getAttribute("data-probe-target");
          if (!target) return;
          const next = state.activeProbeBySide[side] === target ? null : target;
          state.activeProbeBySide[side] = next;
          renderDualPanes();
          const nextBtns = Array.from(host.querySelectorAll(".chip-probe-btn"));
          const nextBtn = nextBtns.find(
            (b) => b.getAttribute("data-probe-side") === side && b.getAttribute("data-probe-target") === target
          );
          if (nextBtn && typeof nextBtn.focus === "function") {
            nextBtn.focus({ preventScroll: true });
          }
          const zhCur = isZh();
          announceReplays(
            next
              ? (zhCur ? `已展开 ${target} 披露摘录。` : `Expanded disclosure excerpt for ${target}.`)
              : (zhCur ? `已收起 ${target} 披露摘录。` : `Closed disclosure excerpt for ${target}.`)
          );
        });
      });
      host.querySelectorAll(".probe-doc-close").forEach((btn) => {
        btn.addEventListener("click", () => {
          const side = btn.getAttribute("data-probe-close") || "left";
          const closedTarget = state.activeProbeBySide[side];
          state.activeProbeBySide[side] = null;
          renderDualPanes();
          if (closedTarget) {
            const nextBtn = Array.from(host.querySelectorAll(".chip-probe-btn")).find(
              (b) => b.getAttribute("data-probe-side") === side && b.getAttribute("data-probe-target") === closedTarget
            );
            if (nextBtn && typeof nextBtn.focus === "function") {
              nextBtn.focus({ preventScroll: true });
            }
          }
        });
      });
      const drawer = typeof host.querySelector === "function" ? host.querySelector(".replay-audit-drawer") : null;
      if (drawer && typeof drawer.addEventListener === "function") {
        drawer.addEventListener("toggle", () => {
          state.auditDrawerOpen = Boolean(drawer.open);
        });
      }
    }

    if (window.SPOF && typeof window.SPOF.syncScrollableRegions === "function") {
      window.SPOF.syncScrollableRegions(host);
    }
  }

  function renderAll() {
    if (!CASE_INDEX.length) return;
    recomputeSearch();
    renderCaseTabs();
    renderBriefing();
    renderKlineChart();
    renderTimelineControls();
    renderDualPanes();
  }

  const INTERACTIVE_CONTROL_TAGS = new Set(["BUTTON", "A", "SUMMARY"]);
  const INTERACTIVE_CONTROL_ROLES = new Set(["button", "tab", "switch"]);

  function isInteractiveControl(el) {
    if (!el) return false;
    const tag = el.tagName ? String(el.tagName).toUpperCase() : "";
    if (INTERACTIVE_CONTROL_TAGS.has(tag)) return true;
    const role = typeof el.getAttribute === "function" ? String(el.getAttribute("role") || "").toLowerCase() : "";
    if (INTERACTIVE_CONTROL_ROLES.has(role)) return true;
    if (typeof el.closest === "function") {
      return Boolean(el.closest('button, a, summary, [role="button"], [role="tab"], [role="switch"]'));
    }
    return false;
  }

  let controlsBound = false;

  function bindControlsOnce() {
    if (controlsBound) return;
    controlsBound = true;

    document.getElementById("sel-left")?.addEventListener("change", (e) => {
      const nextLeft = e.target.value;
      if (nextLeft === state.rightModel) {
        state.rightModel = state.leftModel;
      }
      state.leftModel = nextLeft;
      state.activeProbeBySide = { left: null, right: null };
      recomputeSearch();
      syncUrl("push");
      renderBriefing();
      renderKlineChart();
      renderTimelineControls();
      renderDualPanes();
      const c = getCurrentCase();
      const leftLabel = (c && c.models[state.leftModel]?.label) || state.leftModel;
      const rightLabel = (c && c.models[state.rightModel]?.label) || state.rightModel;
      announceReplays(isZh() ? `当前对比：${leftLabel} 对 ${rightLabel}。` : `Comparing ${leftLabel} vs ${rightLabel}.`);
    });
    document.getElementById("sel-right")?.addEventListener("change", (e) => {
      const nextRight = e.target.value;
      if (nextRight === state.leftModel) {
        state.leftModel = state.rightModel;
      }
      state.rightModel = nextRight;
      state.activeProbeBySide = { left: null, right: null };
      recomputeSearch();
      syncUrl("push");
      renderBriefing();
      renderKlineChart();
      renderTimelineControls();
      renderDualPanes();
      const c = getCurrentCase();
      const leftLabel = (c && c.models[state.leftModel]?.label) || state.leftModel;
      const rightLabel = (c && c.models[state.rightModel]?.label) || state.rightModel;
      announceReplays(isZh() ? `当前对比：${leftLabel} 对 ${rightLabel}。` : `Comparing ${leftLabel} vs ${rightLabel}.`);
    });

    document.getElementById("btn-swap-models")?.addEventListener("click", swapModels);

    document.getElementById("btn-diffs-only")?.addEventListener("click", () => {
      state.diffsOnly = !state.diffsOnly;
      syncDiffsToggle();
      syncUrl("replace");
      renderDualPanes();
      const zh = isZh();
      announceReplays(
        state.diffsOnly
          ? (zh ? "已开启仅高亮差异模式。" : "Differences only enabled.")
          : (zh ? "已关闭仅高亮差异模式，显示全部项目。" : "Differences only disabled; showing all items.")
      );
    });

    const replaySearchInput = document.getElementById("replay-search");
    const onSearchChange = (e) => {
      state.searchQuery = (e && e.target && e.target.value) || "";
      recomputeSearch();
      syncUrl("replace");
      syncSearchUI();
      renderTimelineControls();
      renderDualPanes();
    };
    replaySearchInput?.addEventListener("input", onSearchChange);
    replaySearchInput?.addEventListener("search", onSearchChange);
    replaySearchInput?.addEventListener("change", onSearchChange);

    document.getElementById("btn-search-prev")?.addEventListener("click", () => jumpSearchMatch(-1));
    document.getElementById("btn-search-next")?.addEventListener("click", () => jumpSearchMatch(1));
    document.getElementById("btn-jump-prev")?.addEventListener("click", () => jumpTurningPoint(-1));
    document.getElementById("btn-jump-next")?.addEventListener("click", () => jumpTurningPoint(1));
    document.getElementById("btn-export-replay")?.addEventListener("click", exportCurrentReplay);

    klineModeCtrl = initSegmentedControl("#kline-mode-tabs", {
      valueAttr: "data-mode",
      initialValue: state.chartMode,
      onChange: (val) => {
        state.chartMode = val || "kline";
        syncUrl("replace");
        renderKlineChart();
        const zh = isZh();
        announceReplays(
          state.chartMode === "line"
            ? (zh ? "轨迹图已切换为折线图。" : "Chart mode switched to line trajectory.")
            : (zh ? "轨迹图已切换为 K 线图。" : "Chart mode switched to K-line candlesticks.")
        );
      },
    });

    document.getElementById("btn-share-moment")?.addEventListener("click", () => {
      syncUrl("replace");
      copyText(location.href, isZh() ? "已复制该回合直达链接！" : "Moment link copied!");
    });

    document.getElementById("btn-shortcuts-toggle")?.addEventListener("click", () => {
      state.shortcutsEnabled = !state.shortcutsEnabled;
      writeStorage(SHORTCUTS_STORAGE_KEY, state.shortcutsEnabled ? "on" : "off");
      syncShortcutsToggle();
    });
    syncShortcutsToggle();

    document.getElementById("replay-kline-scroll")?.addEventListener("scroll", syncKlineScrollFade, { passive: true });
    window.addEventListener("resize", syncKlineScrollFade);

    document.getElementById("btn-prev")?.addEventListener("click", () => stepPeriod(-1));
    document.getElementById("btn-next")?.addEventListener("click", () => stepPeriod(1));
    document.getElementById("btn-play")?.addEventListener("click", togglePlay);

    document.addEventListener("keydown", (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "Escape") {
        hideKlineTooltip();
      }
      const active = document.activeElement;
      const tag = active && active.tagName ? active.tagName.toUpperCase() : "";
      const isEditable = tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || Boolean(active && active.isContentEditable);

      if (isEditable) {
        if (active && active.id === "replay-search") {
          if (e.key === "Escape") {
            active.blur();
          } else if (e.key === "Enter" && state.matchedRounds.length) {
            e.preventDefault();
            jumpSearchMatch(e.shiftKey ? -1 : 1);
          }
        }
        return;
      }

      if (e.key === "Escape") {
        return;
      }

      if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepPeriod(-1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stepPeriod(1);
      } else if (e.key === " " || e.code === "Space") {
        if (isInteractiveControl(active) || isInteractiveControl(e.target)) {
          return;
        }
        e.preventDefault();
        togglePlay();
      } else {
        if (!state.shortcutsEnabled) return;
        if (e.key === "/") {
          e.preventDefault();
          const searchEl = document.getElementById("replay-search");
          if (searchEl) {
            searchEl.focus();
            searchEl.select();
          }
        } else if (e.key === "d" || e.key === "D") {
          state.diffsOnly = !state.diffsOnly;
          syncDiffsToggle();
          syncUrl("replace");
          renderDualPanes();
          const zh = isZh();
          announceReplays(
            state.diffsOnly
              ? (zh ? "已开启仅高亮差异模式。" : "Differences only enabled.")
              : (zh ? "已关闭仅高亮差异模式，显示全部项目。" : "Differences only disabled; showing all items.")
          );
        } else if (e.key === "s" || e.key === "S") {
          swapModels();
        } else if (e.key === "n" || e.key === "N") {
          if (state.matchedRounds.length) {
            e.preventDefault();
            jumpSearchMatch(1);
          }
        } else if (e.key === "p" || e.key === "P") {
          if (state.matchedRounds.length) {
            e.preventDefault();
            jumpSearchMatch(-1);
          }
        }
      }
    });

    window.addEventListener("popstate", (e) => {
      const st = e.state || {};
      const params = new URLSearchParams(location.search);
      const caseParam = st.caseId || params.get("case") || location.hash.replace(/^#/, "");
      const roundParam = st.round !== undefined && st.round !== null ? st.round : params.get("round");
      const leftParam = st.left || params.get("left");
      const rightParam = st.right || params.get("right");
      const diffsRaw = (params.get("diffs") || "").trim().toLowerCase();
      const diffsOnly = st.diffsOnly !== undefined ? Boolean(st.diffsOnly) : (diffsRaw === "1" || diffsRaw === "true");
      const searchQuery = st.searchQuery !== undefined ? String(st.searchQuery || "") : (params.get("q") || "");
      const modeRaw = String(st.chartMode || params.get("mode") || "").trim().toLowerCase();
      const chartMode = modeRaw === "line" ? "line" : "kline";
      const found = CASE_INDEX.findIndex((r) => r.item_id === caseParam || r.slug === caseParam);
      selectCase(found >= 0 ? found : 0, {
        round: roundParam !== null && roundParam !== undefined && roundParam !== "" ? Number(roundParam) : undefined,
        left: leftParam || undefined,
        right: rightParam || undefined,
        diffsOnly,
        searchQuery,
        chartMode,
        sync: false,
      });
    });

    window.addEventListener("spof:langchange", renderAll);
  }

  function init() {
    const initial = parseInitialParams();
    const selectorEl = document.getElementById("case-selector");
    const rawDefaultCase =
      (selectorEl && typeof selectorEl.getAttribute === "function" && selectorEl.getAttribute("data-default-case")) ||
      "CORE_V07_004_D2_BASE";
    const defaultCaseId = ITEM_ID_RE.test(rawDefaultCase.trim()) ? rawDefaultCase.trim() : "CORE_V07_004_D2_BASE";

    const loader = withDataLoader({
      fetcher: async () => {
        const indexPromise = loadJSON("data/replays_index.json");
        let speculativeCaseId = null;
        let speculativeCasePromise = null;
        if (initial.caseParam && ITEM_ID_RE.test(initial.caseParam)) {
          speculativeCaseId = initial.caseParam;
          speculativeCasePromise = fetchCaseFile(speculativeCaseId).catch(() => null);
        } else if (!initial.caseParam && defaultCaseId) {
          speculativeCaseId = defaultCaseId;
          speculativeCasePromise = fetchCaseFile(speculativeCaseId).catch(() => null);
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
        const invalidCase = Boolean(initial.caseParam && foundIdx < 0);
        const targetIdx = foundIdx >= 0 ? foundIdx : 0;
        const targetItemId = cases[targetIdx].item_id;

        let initialCase = null;
        if (speculativeCasePromise && targetItemId === speculativeCaseId) {
          initialCase = await speculativeCasePromise;
        }
        if (!initialCase) {
          initialCase = await fetchCaseFile(targetItemId);
        }

        return { cases, targetIdx, initialCase, invalidCase };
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
          backHref: "/",
        },
      ],
      hideWhileUnavailable: ["#case-selector", ".kline-wrap", ".timeline-bar", "#dual-pane"],
      stripCardClassesOn: ["#case-briefing"],
      onSuccess: ({ cases, targetIdx, initialCase, invalidCase }) => {
        CASE_INDEX = cases;
        CASE_CACHE.set(initialCase.item_id, initialCase);
        latestRequestedItemId = initialCase.item_id;
        state.diffsOnly = Boolean(initial.diffsOnly);
        state.searchQuery = String(initial.searchQuery || "");
        state.chartMode = initial.chartMode || "kline";
        bindControlsOnce();
        applyLoadedCase(targetIdx, initialCase, {
          round: initial.round,
          hasRoundParam: initial.hasRoundParam,
          left: initial.left,
          right: initial.right,
          diffsOnly: initial.diffsOnly,
          searchQuery: initial.searchQuery,
          chartMode: initial.chartMode || "kline",
          invalidCase,
          invalidMode: initial.invalidMode,
          notifyInvalidParams: initial.hasDeepLink,
          sync: true,
          historyMode: "replace",
        });
      },
    });
    return loader.run();
  }

  document.addEventListener("DOMContentLoaded", () => {
    if (document.getElementById("case-selector")) {
      syncShortcutsToggle();
      syncSearchUI();
      init();
    }
  });
})();
