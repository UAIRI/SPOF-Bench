/* Pre-Run API Cost Estimator & Pack Checksum Registry for SPOF-Bench v0.7.0 */
(function () {
  const { esc, loadJSON } = window.SPOF;
  const isZh = () => window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh";
  const t = (key, fallback) =>
    window.SPOF_I18N && typeof window.SPOF_I18N.t === "function"
      ? window.SPOF_I18N.t(key, fallback)
      : fallback;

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

  function setActivePreset(activeKey) {
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      const isMatch = Boolean(activeKey) && btn.getAttribute("data-preset") === activeKey;
      btn.classList.toggle("active", isMatch);
      btn.setAttribute("aria-pressed", isMatch ? "true" : "false");
    });
  }

  function syncPresetState() {
    const curr = document.getElementById("est-currency")?.value || "¥";
    const prof = document.getElementById("est-profile")?.value || "reasoning_flagship";
    const rawIn = String(document.getElementById("est-in")?.value ?? "").trim();
    const rawCache = String(document.getElementById("est-cache")?.value ?? "").trim();
    const rawOut = String(document.getElementById("est-out")?.value ?? "").trim();
    const pIn = rawIn === "" ? NaN : Number(rawIn);
    const pCache = rawCache === "" ? NaN : Number(rawCache);
    const pOut = rawOut === "" ? NaN : Number(rawOut);

    let matchedKey = null;
    if (Number.isFinite(pIn) && Number.isFinite(pCache) && Number.isFinite(pOut)) {
      for (const [key, p] of Object.entries(PRESETS)) {
        if (p.curr === curr && p.prof === prof && p.pIn === pIn && p.pCache === pCache && p.pOut === pOut) {
          matchedKey = key;
          break;
        }
      }
    }
    setActivePreset(matchedKey);
  }

  function setFieldError(inputEl, msg) {
    if (!inputEl) return;
    const errEl = document.getElementById(`${inputEl.id}-err`);
    if (msg) {
      inputEl.setAttribute("aria-invalid", "true");
      if (errEl) {
        errEl.textContent = msg;
        errEl.hidden = false;
        inputEl.setAttribute("aria-describedby", errEl.id);
      }
    } else {
      inputEl.removeAttribute("aria-invalid");
      if (errEl) {
        errEl.textContent = "";
        errEl.hidden = true;
        inputEl.removeAttribute("aria-describedby");
      }
    }
  }

  function parseNonNegativeField(id) {
    const el = document.getElementById(id);
    if (el?.validity?.badInput) {
      setFieldError(el, t("sub.err.invalidNum", "Enter a valid number"));
      return 0;
    }
    const raw = String(el?.value ?? "").trim();
    if (raw === "") {
      setFieldError(el, null);
      return 0;
    }
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) {
      setFieldError(el, t("sub.err.invalidNum", "Enter a valid number"));
      return 0;
    }
    if (parsed < 0) {
      setFieldError(el, t("sub.err.nonNeg", "Price cannot be negative (clamped to 0)"));
      return 0;
    }
    setFieldError(el, null);
    return parsed;
  }

  function parseHitRateField(defaultVal) {
    const el = document.getElementById("est-hit");
    if (el?.validity?.badInput) {
      setFieldError(el, t("sub.err.invalidNum", "Enter a valid number"));
      return defaultVal;
    }
    const raw = String(el?.value ?? "").trim();
    if (raw === "") {
      setFieldError(el, null);
      return defaultVal;
    }
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) {
      setFieldError(el, t("sub.err.invalidNum", "Enter a valid number"));
      return defaultVal;
    }
    if (parsed < 0) {
      setFieldError(el, t("sub.err.hitLow", "Cache hit rate must be between 0% and 95% (clamped to 0%)"));
      return 0;
    }
    if (parsed > 95) {
      setFieldError(el, t("sub.err.hitHigh", "Cache hit rate must be between 0% and 95% (clamped to 95%)"));
      return 95;
    }
    setFieldError(el, null);
    return parsed;
  }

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
        "¥": zh ? "人民币 (¥)" : "RMB (¥)",
        "$": zh ? "美元 ($)" : "USD ($)",
      };
      Array.from(currSel.options).forEach((o) => { if (map[o.value]) o.textContent = map[o.value]; });
    }
  }

  function calc() {
    const zh = isZh();
    const packKey = document.getElementById("est-pack")?.value || "base_64";
    const profKey = document.getElementById("est-profile")?.value || "reasoning_flagship";
    const curr = document.getElementById("est-currency")?.value || "¥";
    const pr = PROFILES[profKey] || PROFILES.reasoning_flagship;
    const pIn = parseNonNegativeField("est-in");
    const pCache = parseNonNegativeField("est-cache");
    const pOut = parseNonNegativeField("est-out");
    const hitPct = parseHitRateField(pr.cacheDefault);

    const n = (PACK_SIZES[packKey] || PACK_SIZES.base_64).n;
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
  }

  function renderPackTable() {
    const shaEl = document.getElementById("pack-sha-tbody");
    if (!shaEl || !PACK_DATA) return;
    const zh = isZh();
    const pk = PACK_DATA.packs;
    shaEl.innerHTML = [
      [zh ? "主考题包 v0.7.0" : "Core v0.7.0", pk.core_v07.path, zh ? `${pk.core_v07.n_items} 局（64 主榜）` : `${pk.core_v07.n_items} games (64 primary)`, pk.core_v07.sha256],
      [zh ? "快速试跑包 v0.7.0" : "Mini v0.7.0", pk.mini_v07.path, zh ? `${pk.mini_v07.n_items} 局（12 基础）` : `${pk.mini_v07.n_items} games (12 base)`, pk.mini_v07.sha256],
      [zh ? "Clean 4×T0 对照包" : "Clean 4×T0 Control", pk.clean4t0_v07.path, zh ? `${pk.clean4t0_v07.n_items} 局` : `${pk.clean4t0_v07.n_items} games`, pk.clean4t0_v07.sha256],
    ]
      .map(
        ([name, path, cnt, sha]) => `<tr>
          <td class="left"><strong>${esc(name)}</strong></td>
          <td class="left mono" style="font-size:12px;">${esc(path)}</td>
          <td class="left">${esc(cnt)}</td>
          <td class="left mono" style="font-size:11.5px;color:var(--muted);">${esc(sha)}</td>
        </tr>`
      )
      .join("");
  }

  async function init() {
    const profEl = document.getElementById("est-profile");
    const syncProfileCache = () => {
      const profKey = profEl?.value;
      const hitEl = document.getElementById("est-hit");
      if (profKey && PROFILES[profKey] && hitEl) {
        hitEl.value = PROFILES[profKey].cacheDefault;
      }
      syncPresetState();
      calc();
    };
    profEl?.addEventListener("change", syncProfileCache);

    const ids = ["est-pack", "est-currency", "est-in", "est-cache", "est-out", "est-hit"];
    ids.forEach((id) => {
      const onEdit = () => {
        syncPresetState();
        calc();
      };
      document.getElementById(id)?.addEventListener("input", onEdit);
      document.getElementById(id)?.addEventListener("change", onEdit);
    });

    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.getAttribute("data-preset");
        const p = PRESETS[key];
        if (!p) return;
        document.getElementById("est-currency").value = p.curr;
        document.getElementById("est-in").value = p.pIn;
        document.getElementById("est-cache").value = p.pCache;
        document.getElementById("est-out").value = p.pOut;
        document.getElementById("est-profile").value = p.prof;
        document.getElementById("est-hit").value = PROFILES[p.prof].cacheDefault;
        setActivePreset(key);
        calc();
      });
    });

    window.addEventListener("spof:langchange", () => {
      syncSelectLabels();
      calc();
      renderPackTable();
    });

    syncSelectLabels();
    syncPresetState();
    calc();
    PACK_DATA = await loadJSON("data/benchmark_data.json");
    renderPackTable();
  }

  document.addEventListener("DOMContentLoaded", () => {
    if (document.getElementById("est-pack")) {
      init().catch((err) => console.error(err));
    }
  });
})();
