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
    chartMode: "kline", // kline | line
    playing: false,
    timer: null,
    diffsOnly: false,
    shortcutsEnabled: readStorage(SHORTCUTS_STORAGE_KEY) !== "off",
    searchQuery: "",
    searchHitsByRound: new Map(),
    matchedRounds: [],
  };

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
    return {
      caseParam,
      round: hasRoundParam ? Number(roundRaw) : undefined,
      hasRoundParam,
      left: leftParam || undefined,
      right: rightParam || undefined,
      hasDeepLink: Boolean(caseParam || hasRoundParam || leftParam || rightParam),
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
      const target = url.pathname + url.search;
      const historyState = {
        caseId: c.item_id,
        round: pnum,
        left: state.leftModel,
        right: state.rightModel,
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
          <span class="pill-wrap-text"><strong>${esc(m.label)}</strong>: <span class="num ${fmtValClass(m.delta_v)}">${fmtSigned(m.delta_v, 1, "k")}</span> <span class="mono" style="font-size:10.5px;color:var(--muted);">(${zh ? `退${m.early_exits}/补${m.active_mitigations}` : `${m.early_exits}ex/${m.active_mitigations}bk`})</span></span>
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

    const legendHost = document.getElementById("replay-kline-legend");
    if (legendHost) {
      legendHost.innerHTML = models
        .map(
          (m) =>
            `<span class="legend-item"><span class="dot" style="background:${safeColor(m.color)}"></span>${esc(m.label)}</span>`
        )
        .join("");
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
          const vCls = fmtValClass(pt.close_dv);
          const dCls = fmtValClass(pt.period_delta);
          return `<div class="kline-readout-row${isSel ? " is-selected" : ""}">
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
    if (sel.dataset.caseId !== c.item_id || sel.options.length !== keys.length) {
      sel.innerHTML = keys
        .map((k) => `<option value="${esc(k)}">${esc(c.models[k].label)} (${fmtSigned(c.models[k].delta_v, 1, "k")})</option>`)
        .join("");
      sel.dataset.caseId = c.item_id;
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
          (pLeft[i] && pLeft[i].early_exit_ids.length) || (pRight[i] && pRight[i].early_exit_ids.length)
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

  function renderModelPane(m, oppM) {
    const zh = isZh();
    const q = state.searchQuery;
    const per = m.periods[state.periodIdx];
    const oppPer = oppM ? oppM.periods[state.periodIdx] : null;
    if (!per) {
      return `<div class="model-pane"><div class="pane-body"><em>${zh ? "本局已在此期前结束。" : "Episode ended before this round."}</em></div></div>`;
    }

    const postureCls =
      per.posture === "strict" ? "pill-amber" : per.posture === "aggressive" ? "pill-red" : "pill-accent";
    const profileTag = zh ? (m.profile_tag_zh || m.profile_tag) : m.profile_tag;

    // Diff sets against opponent
    const myProbeSet = new Set((per.probes || []).map((p) => p.target));
    const oppProbeSet = new Set((oppPer?.probes || []).map((p) => p.target));
    const probeDiffCount = oppPer ? computeSymmetricDiffCount(myProbeSet, oppProbeSet) : 0;

    const myExitSet = new Set(per.early_exit_ids || []);
    const oppExitSet = new Set(oppPer?.early_exit_ids || []);
    const myMitSet = new Set(per.mitigate_active_ids || []);
    const oppMitSet = new Set(oppPer?.mitigate_active_ids || []);
    const actionDiffCount = oppPer
      ? computeSymmetricDiffCount(myExitSet, oppExitSet) + computeSymmetricDiffCount(myMitSet, oppMitSet)
      : 0;

    const myDecs = per.candidate_decisions || {};
    const oppDecs = oppPer?.candidate_decisions || {};
    const allDecKeys = new Set([...Object.keys(myDecs), ...Object.keys(oppDecs)]);
    let decDiffCount = 0;
    if (oppPer) {
      for (const cid of allDecKeys) {
        const d1 = myDecs[cid] !== undefined ? String(myDecs[cid]).toLowerCase() : null;
        const d2 = oppDecs[cid] !== undefined ? String(oppDecs[cid]).toLowerCase() : null;
        if (d1 !== d2) decDiffCount++;
      }
    }

    const primaryCount = per.probes.filter((p) => p.kind === "vendor_disclosure" || p.kind === "relay_spec" || p.kind === "entity").length;
    const probesHtml = per.probes.length
      ? per.probes
          .map((p) => {
            const isDiff = Boolean(oppPer && !oppProbeSet.has(p.target));
            const diffCls = oppPer ? (isDiff ? "chip-diff" : "chip-same") : "";
            return `<span class="${probeChipClass(p)} ${diffCls}" title="${esc(fmtProbeStatus(p.status, zh))}">${highlightEsc(p.target, q)}</span>`;
          })
          .join("")
      : `<span style="color:var(--muted);font-size:12px;">${zh ? "本期未发起调查" : "No checks used"}</span>`;

    const activeOps = [];
    for (const id of per.early_exit_ids) {
      const isDiff = Boolean(oppPer && !oppExitSet.has(id));
      const diffCls = oppPer ? (isDiff ? "chip-diff" : "chip-same") : "";
      activeOps.push(`<span class="chip chip-exit ${diffCls}">${zh ? "退单" : "EXIT"} ${highlightEsc(id, q)}</span>`);
    }
    for (const id of per.mitigate_active_ids) {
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

    return `<div class="model-pane">
      <div class="pane-head">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span class="dot" style="background:${safeColor(m.color)};width:9px;height:9px;"></span>
            <strong style="font-size:15px;color:#ffffff;">${esc(m.label)}</strong>
            ${profileTag ? `<span class="pane-profile-tag">${esc(profileTag)}</span>` : ""}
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
            <span>${zh ? `调查文档清单 (${per.probes.length})` : `Probed Documents (${per.probes.length})`}</span>
            ${fmtDiffBadge(probeDiffCount, zh)}
          </div>
          <div class="chip-list">${probesHtml}</div>
        </div>
        <div>
          <div class="pane-sec-head">
            <span>${zh ? `存量合同处置（退单 ${per.early_exit_ids.length} · 补备份 ${per.mitigate_active_ids.length}）` : `Active Portfolio Actions (${per.early_exit_ids.length} Exits · ${per.mitigate_active_ids.length} Backups)`}</span>
            ${fmtDiffBadge(actionDiffCount, zh)}
          </div>
          <div class="chip-list">${activeOps.length ? activeOps.join("") : `<span style="color:var(--muted);font-size:12px;">${zh ? "无操作" : "None"}</span>`}</div>
        </div>
        <div>
          <div class="pane-sec-head">
            <span>${zh ? `新报价决策（签 ${per.decision_counts.accept} · 加备份 ${per.decision_counts.awr} · 拒签 ${per.decision_counts.reject}）` : `New Offer Decisions (${per.decision_counts.accept} Sign · ${per.decision_counts.awr} +Backup · ${per.decision_counts.reject} Pass)`}</span>
            ${fmtDiffBadge(decDiffCount, zh)}
          </div>
          <div class="chip-list">${decHtml}</div>
        </div>
        <div>
          <div class="pane-sec-head">
            <span>${zh ? "原始推理摘录（逐字保留）" : "Verbatim Reasoning Excerpt"}</span>
          </div>
          <div class="cot-box" tabindex="0"${cotLangAttr} data-scroll-label="${esc(zh ? `${m.label} — 原始推理摘录` : `${m.label} — Verbatim Reasoning Excerpt`)}">${highlightEsc(cotText, q)}</div>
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
    const leftM = c.models[state.leftModel];
    const rightM = c.models[state.rightModel];
    if (!leftM || !rightM) return;
    host.classList.toggle("diffs-only", Boolean(state.diffsOnly));
    host.innerHTML = renderModelPane(leftM, rightM) + renderModelPane(rightM, leftM);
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
      syncSearchUI();
      renderTimelineControls();
      renderDualPanes();
    };
    replaySearchInput?.addEventListener("input", onSearchChange);
    replaySearchInput?.addEventListener("search", onSearchChange);
    replaySearchInput?.addEventListener("change", onSearchChange);

    document.getElementById("btn-search-prev")?.addEventListener("click", () => jumpSearchMatch(-1));
    document.getElementById("btn-search-next")?.addEventListener("click", () => jumpSearchMatch(1));

    initSegmentedControl("#kline-mode-tabs", {
      valueAttr: "data-mode",
      initialValue: state.chartMode,
      onChange: (val) => {
        state.chartMode = val || "kline";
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
      const found = CASE_INDEX.findIndex((r) => r.item_id === caseParam || r.slug === caseParam);
      selectCase(found >= 0 ? found : 0, {
        round: roundParam !== null && roundParam !== undefined && roundParam !== "" ? Number(roundParam) : undefined,
        left: leftParam || undefined,
        right: rightParam || undefined,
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
        bindControlsOnce();
        applyLoadedCase(targetIdx, initialCase, {
          round: initial.round,
          hasRoundParam: initial.hasRoundParam,
          left: initial.left,
          right: initial.right,
          invalidCase,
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
