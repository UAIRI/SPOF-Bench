/* Pre-Run API Cost Estimator & Pack Checksum Registry for SPOF-Bench v0.7.0 */
(function () {
  const { esc, loadJSON, withDataLoader, initSegmentedControl, syncScrollableRegions, announceLive } = window.SPOF;
  const isZh = () => window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh";
  const t = (key, fallback) => {
    if (window.SPOF_I18N && typeof window.SPOF_I18N.t === "function") {
      const val = window.SPOF_I18N.t(key, fallback);
      if (val && val !== key) return val;
    }
    return fallback;
  };

  const COMMAND_TABS = {
    setup: {
      container: "#setup-tabs",
      targetId: "cmd-setup",
      defaultValue: "pypi",
      commands: {
        pypi: 'pip install "spof-bench[inspect]"',
        mock: "spof-bench --pack mini --provider mock --model frontier_multihop --max-items 2",
        source:
          'git clone https://github.com/UAIRI/SPOF-Bench.git && cd SPOF-Bench && pip install -e ".[inspect,dev]"',
      },
    },
    inspect: {
      container: "#inspect-tabs",
      targetId: "cmd-inspect",
      defaultValue: "primary",
      commands: {
        smoke: "inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model",
        primary: "inspect eval spof_bench/spofbench_core_v07 --model openai/your-model",
        stress: "inspect eval spof_bench/spofbench_core_stress_v07 --model openai/your-model",
      },
    },
    cli: {
      container: "#cli-tabs",
      targetId: "cmd-cli",
      defaultValue: "primary",
      commands: {
        smoke: "spof-bench --pack mini --groups base --provider openai --model your-model",
        primary: "spof-bench --pack core --groups base --provider openai --model your-model --workers 8",
        resume: "spof-bench --pack core --groups base --provider openai --model your-model --resume",
      },
    },
    dm: {
      container: "#dm-tabs",
      targetId: "cmd-dm",
      noteId: "dm-prereq",
      defaultValue: "openrouter",
      commands: {
        openrouter:
          "spof-bench-dm --provider openrouter --model perplexity/pplx-decider-v1.2 --interactive --pack core --groups base --workers 8",
        jev: "spof-bench-dm --provider jev --model jev-latest --interactive --pack core --groups base --workers 8",
        resume:
          "spof-bench-dm --provider openrouter --model perplexity/pplx-decider-v1.2 --interactive --pack core --groups base --resume",
      },
      noteKeys: {
        openrouter: "sub.optC.prereq.openrouter",
        jev: "sub.optC.prereq.jev",
        resume: "sub.optC.prereq.openrouter",
      },
    },
    verify: {
      container: "#verify-tabs",
      targetId: "cmd-verify",
      noteId: "verify-note",
      defaultValue: "native",
      commands: {
        native:
          "spof-bench-verify --pack core --eval logs/<run>/eval_<run>.json --strict-submission --export-submission results/submissions/<model>.submission.json",
        inspect:
          "spof-bench-verify --pack core --eval logs/<run>.eval --strict-submission --export-submission results/submissions/<model>.submission.json",
        report:
          "spof-bench-report diff logs/<run>/eval_<run>.json results/submissions/gemini-4-neon.submission.json",
      },
      noteKeys: {
        native: "sub.ver.note.native",
        inspect: "sub.ver.note.inspect",
        report: "sub.resumeNote",
      },
    },
  };

  let commandTabsBound = false;

  function applyCommandTab(cfg, value) {
    const cmd = cfg.commands[value];
    const codeEl = document.getElementById(cfg.targetId);
    if (codeEl && typeof cmd === "string") {
      codeEl.textContent = cmd;
      if (typeof syncScrollableRegions === "function") {
        syncScrollableRegions(codeEl);
      }
    }
    if (cfg.noteId && cfg.noteKeys && cfg.noteKeys[value]) {
      const noteEl = document.getElementById(cfg.noteId);
      const key = cfg.noteKeys[value];
      if (noteEl) {
        noteEl.setAttribute("data-i18n", key);
        if (window.SPOF_I18N && typeof window.SPOF_I18N.t === "function") {
          const translated = window.SPOF_I18N.t(key);
          if (translated && translated !== key) {
            noteEl.textContent = translated;
          }
        }
      }
    }
  }

  function bindCommandTabsOnce() {
    if (commandTabsBound || typeof initSegmentedControl !== "function") return;
    commandTabsBound = true;
    Object.values(COMMAND_TABS).forEach((cfg) => {
      initSegmentedControl(cfg.container, {
        initialValue: cfg.defaultValue,
        onChange: (value) => applyCommandTab(cfg, value),
      });
    });
  }

  let PACK_DATA = null;

  const PACK_SIZES = {
    mini_12: { n: 12 },
    base_64: { n: 64 },
    full_200: { n: 200 },
  };

  const PROFILES = {
    reasoning_flagship: { promptPerItem: 0.271, outPerItem: 0.049, cacheDefault: 64 },
    reasoning_compact: { promptPerItem: 0.259, outPerItem: 0.038, cacheDefault: 65 },
    non_reasoning: { promptPerItem: 0.289, outPerItem: 0.008, cacheDefault: 36 },
  };

  const PRESETS = {
    qwen4_max: { curr: "¥", pIn: 10.0, pCache: 2.0, pOut: 30.0, prof: "reasoning_flagship" },
    glm_54: { curr: "¥", pIn: 8.0, pCache: 2.0, pOut: 28.0, prof: "reasoning_flagship" },
    qwen4_35b: { curr: "¥", pIn: 0.4, pCache: 0.08, pOut: 2.4, prof: "reasoning_compact" },
    usd_low: { curr: "$", pIn: 2.0, pCache: 0.1, pOut: 10.0, prof: "reasoning_flagship" },
    usd_standard: { curr: "$", pIn: 3.0, pCache: 0.3, pOut: 15.0, prof: "reasoning_flagship" },
  };

  function syncSelectLabels() {
    const zh = isZh();
    const packSel = document.getElementById("est-pack");
    if (packSel) {
      const map = {
        mini_12: zh ? "快速试跑（12 局）" : "Quick Test (12 games)",
        base_64: zh ? "完整主榜（64 局）" : "Primary Leaderboard (64 games)",
        full_200: zh ? "含扩展全量（200 局）" : "Full Pack with Extensions (200 games)",
      };
      Array.from(packSel.options).forEach((o) => { if (map[o.value]) o.textContent = map[o.value]; });
    }
    const profSel = document.getElementById("est-profile");
    if (profSel) {
      const map = {
        reasoning_flagship: zh ? "旗舰思考模型（约 271k 入 / 49k 出）" : "Flagship Reasoning (~271k in / 49k out)",
        reasoning_compact: zh ? "紧凑思考模型（约 259k 入 / 38k 出）" : "Compact Reasoning (~259k in / 38k out)",
        non_reasoning: zh ? "不思考模型（约 289k 入 / 8k 出）" : "Non-Reasoning (~289k in / 8k out)",
      };
      Array.from(profSel.options).forEach((o) => { if (map[o.value]) o.textContent = map[o.value]; });
    }
    const currSel = document.getElementById("est-currency");
    if (currSel) {
      const map = {
        "¥": t("est.currRmb", zh ? "人民币 (¥)" : "RMB (¥)"),
        "$": t("est.currUsd", zh ? "美元 ($)" : "USD ($)"),
      };
      Array.from(currSel.options || []).forEach((o) => { if (map[o.value]) o.textContent = map[o.value]; });
    }
  }

  let activePresetKey = null;

  function setActivePreset(presetKey) {
    activePresetKey = presetKey || null;
    if (typeof document.querySelectorAll !== "function") return;
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      const isMatch = Boolean(activePresetKey && btn.getAttribute("data-preset") === activePresetKey);
      if (btn.classList && typeof btn.classList.toggle === "function") {
        btn.classList.toggle("active", isMatch);
      }
      if (typeof btn.setAttribute === "function") {
        btn.setAttribute("aria-pressed", isMatch ? "true" : "false");
      }
    });
  }

  function inputsMatchPreset(presetKey) {
    const p = presetKey ? PRESETS[presetKey] : null;
    if (!p) return false;
    const curr = document.getElementById("est-currency")?.value;
    const prof = document.getElementById("est-profile")?.value;
    const pIn = Number.parseFloat(document.getElementById("est-in")?.value ?? "");
    const pCache = Number.parseFloat(document.getElementById("est-cache")?.value ?? "");
    const pOut = Number.parseFloat(document.getElementById("est-out")?.value ?? "");
    if (curr !== p.curr || prof !== p.prof) return false;
    if (!Number.isFinite(pIn) || !Number.isFinite(pCache) || !Number.isFinite(pOut)) return false;
    return (
      Math.abs(pIn - p.pIn) < 1e-6 &&
      Math.abs(pCache - p.pCache) < 1e-6 &&
      Math.abs(pOut - p.pOut) < 1e-6
    );
  }

  function detectMatchingPreset() {
    for (const key of Object.keys(PRESETS)) {
      if (inputsMatchPreset(key)) return key;
    }
    return null;
  }

  function clearPresetIfDiverged() {
    if (activePresetKey && !inputsMatchPreset(activePresetKey)) {
      setActivePreset(null);
    }
  }

  function updateValidationHint(pIn, pCache, zh) {
    const hintEl = document.getElementById("est-validation-hint");
    if (!hintEl) return;
    if (pCache > pIn) {
      hintEl.textContent = t(
        "est.warnCacheGtIn",
        zh
          ? "缓存单价高于输入单价，请核对服务商定价。"
          : "Cache price exceeds input price; check provider pricing."
      );
      hintEl.hidden = false;
      if (typeof hintEl.removeAttribute === "function") hintEl.removeAttribute("hidden");
    } else {
      hintEl.textContent = "";
      hintEl.hidden = true;
      if (typeof hintEl.setAttribute === "function") hintEl.setAttribute("hidden", "");
    }
  }

  function parseNonNegNumber(raw) {
    const v = Number.parseFloat(raw ?? "0");
    return Number.isFinite(v) ? Math.max(0, v) : 0;
  }

  function calc(announce = false, statusPrefix = "") {
    const zh = isZh();
    const packKey = document.getElementById("est-pack")?.value || "base_64";
    const profKey = document.getElementById("est-profile")?.value || "reasoning_flagship";
    const curr = document.getElementById("est-currency")?.value || "¥";
    const pIn = parseNonNegNumber(document.getElementById("est-in")?.value);
    const pCache = parseNonNegNumber(document.getElementById("est-cache")?.value);
    const pOut = parseNonNegNumber(document.getElementById("est-out")?.value);
    const rawHit = Number.parseFloat(document.getElementById("est-hit")?.value ?? "64");
    const hitPct = Number.isFinite(rawHit) ? Math.max(0, Math.min(95, rawHit)) : 0;

    updateValidationHint(pIn, pCache, zh);

    const n = (PACK_SIZES[packKey] || PACK_SIZES.base_64).n;
    const pr = PROFILES[profKey] || PROFILES.reasoning_flagship;
    const totPromptM = n * pr.promptPerItem;
    const cachedM = totPromptM * (hitPct / 100);
    const uncachedM = totPromptM - cachedM;
    const outM = n * pr.outPerItem;

    const cUncached = uncachedM * pIn;
    const cCached = cachedM * pCache;
    const cOut = outM * pOut;
    const total = cUncached + cCached + cOut;
    const noCache = totPromptM * pIn + cOut;
    const saved = Math.max(0, noCache - total);

    const outEl = document.getElementById("est-result");
    if (!outEl) return;
    if (typeof outEl.getAttribute === "function" && typeof outEl.setAttribute === "function") {
      if (!outEl.getAttribute("aria-live")) outEl.setAttribute("aria-live", "polite");
      if (!outEl.getAttribute("aria-atomic")) outEl.setAttribute("aria-atomic", "false");
    }
    outEl.innerHTML = `
      <div class="kpi-strip" style="margin-top:16px;">
        <div class="kpi-card">
          <div class="kpi-label">${zh ? "预估总花费" : "Estimated Spend"}</div>
          <div class="kpi-value" style="color:var(--accent);">${esc(curr)}${total.toFixed(2)}</div>
          <div class="kpi-sub">${zh ? `${esc(curr)}${(total / n).toFixed(2)} / 局（共 ${n} 局）` : `${esc(curr)}${(total / n).toFixed(2)} / game (${n} games)`}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">${zh ? "输入与缓存 Token" : "Prompt Tokens"}</div>
          <div class="kpi-value">${totPromptM.toFixed(1)}M</div>
          <div class="kpi-sub">${zh ? `${uncachedM.toFixed(1)}M 新输入 + ${cachedM.toFixed(1)}M 缓存` : `${uncachedM.toFixed(1)}M fresh + ${cachedM.toFixed(1)}M cached`}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">${zh ? "输出与思考 Token" : "Output Tokens"}</div>
          <div class="kpi-value">${outM.toFixed(2)}M</div>
          <div class="kpi-sub">${esc(curr)}${cOut.toFixed(2)} (${total > 0 ? Math.round((100 * cOut) / total) : 0}%)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">${zh ? "缓存省下" : "Cache Savings"}</div>
          <div class="kpi-value" style="color:var(--green);">−${esc(curr)}${saved.toFixed(2)}</div>
          <div class="kpi-sub">${zh ? `无缓存原价 ${esc(curr)}${noCache.toFixed(2)}` : `vs ${esc(curr)}${noCache.toFixed(2)} uncached`}</div>
        </div>
      </div>`;
    if (announce && typeof announceLive === "function") {
      const estMsg = zh
        ? `预估总花费 ${curr}${total.toFixed(2)}（共 ${n} 局，每局 ${curr}${(total / n).toFixed(2)}，缓存省下 ${curr}${saved.toFixed(2)}）。`
        : `Estimated spend ${curr}${total.toFixed(2)} across ${n} games (${curr}${(total / n).toFixed(2)} per game, saving ${curr}${saved.toFixed(2)} with cache).`;
      announceLive("submit-live-status", statusPrefix ? `${statusPrefix} ${estMsg}` : estMsg);
    }
  }

  function renderPackTable() {
    const shaEl = document.getElementById("pack-sha-tbody");
    if (!shaEl || !PACK_DATA || !PACK_DATA.packs) return;
    const zh = isZh();
    const pk = PACK_DATA.packs;
    const rows = [];
    if (pk.core_v07) {
      rows.push([
        zh ? "主考题包 v0.7.0" : "Core v0.7.0",
        pk.core_v07.path,
        zh ? `${pk.core_v07.n_items} 局（64 主榜）` : `${pk.core_v07.n_items} games (64 primary)`,
        pk.core_v07.sha256,
      ]);
    }
    if (pk.core_stress_v072) {
      rows.push([
        zh ? "反事实压力伴随包 v0.7.2" : "Core Stress v0.7.2",
        pk.core_stress_v072.path,
        zh ? `${pk.core_stress_v072.n_items} 局（反事实配对）` : `${pk.core_stress_v072.n_items} games (counterfactual)`,
        pk.core_stress_v072.sha256,
      ]);
    }
    if (pk.mini_v07) {
      rows.push([
        zh ? "快速试跑包 v0.7.0" : "Mini v0.7.0",
        pk.mini_v07.path,
        zh ? `${pk.mini_v07.n_items} 局（12 基础）` : `${pk.mini_v07.n_items} games (12 base)`,
        pk.mini_v07.sha256,
      ]);
    }
    if (pk.clean4t0_v07) {
      rows.push([
        zh ? "Clean 4×T0 对照包" : "Clean 4×T0 Control",
        pk.clean4t0_v07.path,
        zh ? `${pk.clean4t0_v07.n_items} 局` : `${pk.clean4t0_v07.n_items} games`,
        pk.clean4t0_v07.sha256,
      ]);
    }
    shaEl.innerHTML = rows
      .map(
        ([name, path, cnt, sha]) => `<tr>
          <td class="left"><strong>${esc(name)}</strong></td>
          <td class="left mono" style="font-size:12px;">${esc(path)}</td>
          <td class="left">${esc(cnt)}</td>
          <td class="left mono" style="font-size:11.5px;color:var(--muted);">${esc(sha)}</td>
        </tr>`
      )
      .join("");
    if (window.SPOF && typeof window.SPOF.syncScrollableRegions === "function") {
      window.SPOF.syncScrollableRegions(document);
    }
  }

  let estimatorBound = false;

  function bindEstimatorOnce() {
    if (estimatorBound) return;
    estimatorBound = true;

    const presetClearIds = new Set(["est-in", "est-cache", "est-out", "est-currency", "est-profile"]);
    const ids = ["est-pack", "est-profile", "est-currency", "est-in", "est-cache", "est-out", "est-hit"];
    ids.forEach((id) => {
      const el = document.getElementById(id);
      if (!el) return;
      const handler = () => {
        let statusPrefix = "";
        if (id === "est-profile") {
          const pr = PROFILES[el.value];
          if (pr) {
            const hitEl = document.getElementById("est-hit");
            if (hitEl) hitEl.value = String(pr.cacheDefault);
            const zh = isZh();
            statusPrefix = t(
              "est.profileSynced",
              zh ? "已将缓存命中率同步为该档位默认值。" : "Updated cache hit rate to profile default."
            );
          }
        }
        if (presetClearIds.has(id)) {
          clearPresetIfDiverged();
        }
        calc(true, statusPrefix);
      };
      el.addEventListener("input", handler);
      el.addEventListener("change", handler);
    });

    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const presetKey = btn.getAttribute("data-preset");
        const p = PRESETS[presetKey];
        if (!p) return;
        document.getElementById("est-currency").value = p.curr;
        document.getElementById("est-in").value = String(p.pIn);
        document.getElementById("est-cache").value = String(p.pCache);
        document.getElementById("est-out").value = String(p.pOut);
        document.getElementById("est-profile").value = p.prof;
        document.getElementById("est-hit").value = String(PROFILES[p.prof].cacheDefault);
        setActivePreset(presetKey);
        calc(true);
      });
    });

    setActivePreset(detectMatchingPreset());

    window.addEventListener("spof:langchange", () => {
      syncSelectLabels();
      calc(false);
      renderPackTable();
    });
  }

  function isDrawerHashTarget(drawer) {
    const hash = (typeof location !== "undefined" && location.hash ? location.hash : "").replace(/^#/, "");
    if (!hash) return false;
    if (hash === "pack-sha-tbody" || hash === "checksums" || hash === "packs" || hash === "bibtex-block") {
      return true;
    }
    const target = document.getElementById(hash);
    if (!target || !drawer) return false;
    if (target === drawer) return true;
    let cur = target.parentElement;
    while (cur) {
      if (cur === drawer) return true;
      cur = cur.parentElement;
    }
    return false;
  }

  function init() {
    bindCommandTabsOnce();
    bindEstimatorOnce();
    syncSelectLabels();
    calc(false);

    const loader = withDataLoader({
      fetcher: () => loadJSON("data/benchmark_data.json"),
      targets: [
        {
          target: "#pack-sha-tbody",
          variant: "inline",
          colspan: 4,
          loadingKey: "load.loadingChecksums",
          loadingFallback: "Loading frozen pack checksums...",
          titleKey: "load.errorChecksums",
          titleFallback: "Could not load frozen pack checksums",
        },
      ],
      openDetailsOnError: ["details.tech-drawer"],
      onSuccess: (data) => {
        PACK_DATA = data;
        renderPackTable();
      },
    });

    const drawer = typeof document.querySelector === "function" ? document.querySelector("details.tech-drawer") : null;
    const ensurePackDataLoaded = () => {
      if (PACK_DATA || loader.getStatus() !== "idle") return Promise.resolve();
      return loader.run();
    };

    if (drawer) {
      drawer.addEventListener("toggle", () => {
        if (drawer.open) ensurePackDataLoaded();
      });
      window.addEventListener("hashchange", () => {
        if (isDrawerHashTarget(drawer)) {
          drawer.open = true;
          ensurePackDataLoaded();
        }
      });
      if (drawer.open || isDrawerHashTarget(drawer)) {
        drawer.open = true;
        return ensurePackDataLoaded();
      }
      return Promise.resolve();
    }

    return ensurePackDataLoaded();
  }

  document.addEventListener("DOMContentLoaded", () => {
    if (document.getElementById("est-pack")) {
      init();
    }
  });
})();
