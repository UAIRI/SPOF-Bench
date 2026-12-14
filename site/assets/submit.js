/* Interactive Run Configurator, Client-Side .submission.json Preflight Validator,
   Pre-Run API Cost Estimator & Pack Checksum Registry for SPOF-Bench v0.7.0 */
(function () {
  const { esc, loadJSON, copyText, withDataLoader } = window.SPOF;
  const isZh = () => window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh";

  const MAX_SUBMISSION_BYTES = 2 * 1024 * 1024; // 2 MB
  const EXPECTED_SCHEMA = "spofbench_submission_v1";
  const EXPECTED_BASE_ITEMS = 64;
  const EXPECTED_RUNOFF_SAMPLES = 1500;
  const FALLBACK_CORE_SHA = "bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07";

  let PACK_DATA = null;
  let activeRunner = "inspect";
  let slugManuallyEdited = false;
  let lastValidation = null;
  let lastLoadedFile = null;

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

  /* ---- Helpers ---- */
  function slugify(str) {
    return String(str || "")
      .trim()
      .toLowerCase()
      .replace(/^[^/]+\//, "")
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "") || "your-model";
  }

  function sanitizeArg(str, fallback) {
    const v = String(str || "").trim().replace(/\s+/g, "-");
    return v || fallback;
  }

  function fmtBytes(n) {
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  }

  function getCoreSha() {
    return (PACK_DATA && PACK_DATA.packs && PACK_DATA.packs.core_v07 && PACK_DATA.packs.core_v07.sha256) || FALLBACK_CORE_SHA;
  }

  function getConfigValues() {
    const provider = sanitizeArg(document.getElementById("cfg-provider")?.value, "openai");
    const model = sanitizeArg(document.getElementById("cfg-model")?.value, "gpt-5.2-mini");
    const slug = sanitizeArg(document.getElementById("cfg-slug")?.value, slugify(model));
    return { runner: activeRunner, provider, model, slug };
  }

  /* ---- Live Command Builder (Req 8 & Req 10) ---- */
  function updateLiveCommands() {
    const { runner, provider, model, slug } = getConfigValues();
    const inspectModel = model.includes("/") ? model : `${provider}/${model}`;
    const dmProvider = provider === "jev" ? "jev" : "openrouter";
    const dmModel = runner === "dm" ? model : (dmProvider === "jev" ? "jev-latest" : "cloudflare/clef-2");
    const evalFile = runner === "inspect" ? `eval_${slug}.eval` : `eval_${slug}.json`;

    const cmdInspect = document.getElementById("cmd-inspect");
    if (cmdInspect) {
      cmdInspect.textContent = [
        "# 1) Quick 12-game smoke test",
        `inspect eval forkbench/spofbench_mini_v07 \\`,
        `  --model ${inspectModel}`,
        "",
        "# 2) Full 64-game primary leaderboard run (saves transcripts)",
        `inspect eval forkbench/spofbench_core_v07 \\`,
        `  --model ${inspectModel}`,
        "# Equivalent alias: inspect eval spof_bench/spofbench_core_v07 ...",
      ].join("\n");
    }

    const cmdCli = document.getElementById("cmd-cli");
    if (cmdCli) {
      cmdCli.textContent = [
        "# 1) Quick 12-game smoke test",
        "spof-bench --pack mini --groups base \\",
        `  --provider ${provider} --model ${model} \\`,
        `  --checkpoint ckpt_${slug}_smoke.jsonl \\`,
        `  --save-transcripts --out smoke_${slug}.json`,
        "",
        "# 2) Full 64-game primary leaderboard run",
        "spof-bench --pack core --groups base \\",
        `  --provider ${provider} --model ${model} \\`,
        `  --checkpoint ckpt_${slug}.jsonl \\`,
        `  --save-transcripts --out eval_${slug}.json`,
      ].join("\n");
    }

    const cmdDm = document.getElementById("cmd-dm");
    if (cmdDm) {
      cmdDm.textContent = [
        "# Decision Model full 64-game run (OpenRouter Decisions API or TypeSafe Jev)",
        `spof-bench-dm --provider ${dmProvider} --model ${dmModel} \\`,
        "  --pack core --groups base --workers 8 \\",
        `  --checkpoint ckpt_${slug}.jsonl --save-transcripts --out eval_${slug}.json`,
      ].join("\n");
    }

    const cmdVerify = document.getElementById("cmd-verify");
    if (cmdVerify) {
      cmdVerify.textContent =
        `spof-bench-verify --pack core --eval ${evalFile} --strict-submission --export-submission results/submissions/${slug}.submission.json`;
    }

    // Highlight active runner card
    const cardMap = {
      inspect: document.getElementById("card-runner-inspect"),
      cli: document.getElementById("card-runner-cli"),
      dm: document.getElementById("decision-model"),
    };
    Object.entries(cardMap).forEach(([key, el]) => {
      if (el) el.classList.toggle("runner-card-active", key === runner);
    });

    // Update guided PR compare URLs
    const title = encodeURIComponent(`Leaderboard submission: ${slug}`);
    const prUrl = `https://github.com/UAIRI/SPOF-Bench/compare?expand=1&title=${title}`;
    const barLink = document.getElementById("guided-pr-link");
    const trackLink = document.getElementById("public-track-pr-link");
    if (barLink) barLink.href = prUrl;
    if (trackLink) trackLink.href = prUrl;
  }

  /* ---- Client-Side .submission.json Preflight Validator (Req 9) ---- */
  function checkSvg(status) {
    if (status === "pass") {
      return '<svg class="preflight-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" d="M5 13l4 4L19 7"/></svg>';
    }
    if (status === "fail") {
      return '<svg class="preflight-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" d="M6 18L18 6M6 6l12 12"/></svg>';
    }
    return '<svg class="preflight-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><circle cx="12" cy="12" r="7"/></svg>';
  }

  function validateSubmissionObject(data, fileSizeBytes) {
    const zh = isZh();
    const expectedSha = getCoreSha();
    const checks = [];

    // 1. File size < 2 MB
    const sizeOk = typeof fileSizeBytes === "number" && fileSizeBytes > 0 && fileSizeBytes <= MAX_SUBMISSION_BYTES;
    checks.push({
      id: "size",
      status: sizeOk ? "pass" : "fail",
      label: zh ? "文件大小与 JSON：" : "File size & JSON:",
      detail: sizeOk ? `${fmtBytes(fileSizeBytes)} (< 2 MB)` : `${fmtBytes(fileSizeBytes)} (> 2 MB)`,
      fix: sizeOk
        ? ""
        : zh
        ? "请使用 --export-submission 去除原始长文本日志，仅提交 < 2 MB 的轻量 JSON。"
        : "Re-export with --export-submission to strip raw CoT transcripts and keep the file under 2 MB.",
    });

    if (!data || typeof data !== "object" || Array.isArray(data)) {
      checks.push({
        id: "schema",
        status: "fail",
        label: zh ? "数据结构：" : "Schema:",
        detail: zh ? "无效 JSON 对象" : "invalid JSON object",
        fix: zh ? "请上传由 spof-bench-verify --export-submission 导出的 JSON 文件。" : "Select a valid JSON file exported by spof-bench-verify --export-submission.",
      });
      return { checks, passed: 0, total: 7, summary: null };
    }

    // 2. Schema version
    const schemaOk = data.schema_version === EXPECTED_SCHEMA;
    checks.push({
      id: "schema",
      status: schemaOk ? "pass" : "fail",
      label: zh ? "Schema 版本：" : "Schema:",
      detail: schemaOk ? EXPECTED_SCHEMA : String(data.schema_version || (zh ? "缺失" : "missing")),
      fix: schemaOk
        ? ""
        : zh
        ? "请运行 spof-bench-verify --strict-submission --export-submission 生成 spofbench_submission_v1 文件。"
        : "Run spof-bench-verify --strict-submission --export-submission to produce a spofbench_submission_v1 file.",
    });

    // 3. Core v0.7.0 pack_hash
    const rm = data.run_metadata && typeof data.run_metadata === "object" ? data.run_metadata : {};
    const subHash = data.pack_hash || rm.pack_hash || "";
    const hashOk = subHash === expectedSha;
    checks.push({
      id: "pack_hash",
      status: hashOk ? "pass" : "fail",
      label: zh ? "Core v0.7.0 SHA-256：" : "Core v0.7.0 SHA-256:",
      detail: hashOk
        ? (zh ? `已核验 (${subHash.slice(0, 12)}…)` : `verified (${subHash.slice(0, 12)}…)`)
        : (subHash ? `${String(subHash).slice(0, 12)}… ≠ ${expectedSha.slice(0, 12)}…` : (zh ? "缺失" : "missing")),
      fix: hashOk
        ? ""
        : zh
        ? "请使用冻结的 Core v0.7.0 题包（--pack core）重新评测并校验。"
        : "Re-run and verify against the frozen Core v0.7.0 pack (--pack core).",
    });

    // 4. Base-64 coverage
    const items = Array.isArray(data.items) ? data.items : [];
    const baseIds = new Set();
    let nonBaseCount = 0;
    items.forEach((it) => {
      if (it && typeof it === "object" && typeof it.item_id === "string") {
        if (it.group === "base" || it.item_id.endsWith("_BASE")) {
          baseIds.add(it.item_id);
        } else {
          nonBaseCount += 1;
        }
      }
    });
    const baseOk = baseIds.size === EXPECTED_BASE_ITEMS && nonBaseCount === 0 && items.length === EXPECTED_BASE_ITEMS;
    checks.push({
      id: "base64",
      status: baseOk ? "pass" : "fail",
      label: zh ? "Base-64 覆盖率：" : "Base-64 coverage:",
      detail: `${baseIds.size} / ${EXPECTED_BASE_ITEMS}` + (nonBaseCount > 0 ? ` (+${nonBaseCount} non-base)` : ""),
      fix: baseOk
        ? ""
        : zh
        ? "主榜要求完整 64 局 base 考题（--groups base），且不含多余或重复条目。"
        : "Run all 64 base items (--groups base) with no missing, duplicate, or extra items.",
    });

    // 5. runoff_samples == 1500
    const runoff = rm.runoff_samples;
    const runoffOk = Number.isInteger(runoff) && runoff === EXPECTED_RUNOFF_SAMPLES;
    checks.push({
      id: "runoff",
      status: runoffOk ? "pass" : "fail",
      label: zh ? "Runoff 采样数：" : "Runoff samples:",
      detail: runoff !== undefined && runoff !== null ? String(runoff) : (zh ? "缺失" : "missing"),
      fix: runoffOk
        ? ""
        : zh
        ? "请使用默认 1500 条蒙特卡洛路径（runoff_samples = 1500）运行并导出。"
        : "Re-run with the official runoff_samples = 1500 setting and re-verify with --strict-submission.",
    });

    // 6. Non-null profile & decoding/model metadata
    const prof = data.profile && typeof data.profile === "object" && !Array.isArray(data.profile) ? data.profile : null;
    const modelName =
      (typeof rm.model === "string" && rm.model.trim()) ||
      (rm.backend && typeof rm.backend === "object" && (rm.backend.model || rm.backend.resolved_model_id)) ||
      (prof && typeof prof.model === "string" && prof.model.trim()) ||
      "";
    const profOk = Boolean(prof && modelName);
    checks.push({
      id: "profile",
      status: profOk ? "pass" : "fail",
      label: zh ? "Profile 与模型元数据：" : "Profile & decoding metadata:",
      detail: profOk ? (zh ? `已包含 (${modelName})` : `present (${modelName})`) : (zh ? "profile 为空或缺少模型标识" : "null profile or missing model metadata"),
      fix: profOk
        ? ""
        : zh
        ? "请升级 spof-bench 并使用 --strict-submission --export-submission 重新导出以生成完整 profile。"
        : "Re-export using spof-bench-verify --strict-submission --export-submission to populate profile and model metadata.",
    });

    // 7. Per-item probe_counts
    let itemsWithProbes = 0;
    let totalVendor = 0;
    let totalRelay = 0;
    let totalMemo = 0;
    items.forEach((it) => {
      const ptc =
        it && typeof it === "object"
          ? it.probe_counts && typeof it.probe_counts === "object"
            ? it.probe_counts
            : it.probe_type_counts
          : null;
      if (ptc && typeof ptc === "object") {
        const hasKeys = ["vendor_disclosure", "entity_name", "relay_spec", "reviewer_memo", "other"].every(
          (k) => typeof ptc[k] === "number" && Number.isInteger(ptc[k]) && ptc[k] >= 0
        );
        if (hasKeys) {
          itemsWithProbes += 1;
          totalVendor += ptc.vendor_disclosure + ptc.entity_name;
          totalRelay += ptc.relay_spec;
          totalMemo += ptc.reviewer_memo;
        }
      }
    });
    const probeOk = items.length > 0 && itemsWithProbes === items.length;
    checks.push({
      id: "probes",
      status: probeOk ? "pass" : "fail",
      label: zh ? "查档分类计数：" : "Probe counters:",
      detail: probeOk
        ? `vendor ${totalVendor} / relay ${totalRelay} / memo ${totalMemo}`
        : `${itemsWithProbes} / ${items.length} ${zh ? "条含 probe_counts" : "items have probe_counts"}`,
      fix: probeOk
        ? ""
        : zh
        ? "请使用最新版 spof-bench-verify --export-submission 从原始含 transcripts 日志重新导出以保留查档统计。"
        : "Re-export from the raw eval log (with transcripts) using spof-bench-verify --export-submission to preserve probe_counts.",
    });

    const passed = checks.filter((c) => c.status === "pass").length;
    const summary = {
      model: modelName || getConfigValues().model,
      deltaV: prof && typeof prof.axis1_base_delta_v === "number" ? prof.axis1_base_delta_v : null,
      se: prof && typeof prof.axis1_base_se === "number" ? prof.axis1_base_se : null,
      d2: prof && typeof prof.axis1_d2_delta_v === "number" ? prof.axis1_d2_delta_v : null,
      d3: prof && typeof prof.axis1_d3_delta_v === "number" ? prof.axis1_d3_delta_v : null,
      cold: prof && typeof prof.axis1_cold_triage_delta_v === "number" ? prof.axis1_cold_triage_delta_v : null,
      passed,
      total: checks.length,
    };
    return { checks, passed, total: checks.length, summary };
  }

  function renderPendingPreflight() {
    const zh = isZh();
    const listEl = document.getElementById("preflight-checklist");
    const pillEl = document.getElementById("preflight-score-pill");
    const dotEl = document.getElementById("preflight-status-dot");
    const barStatus = document.getElementById("submit-bar-status");
    const fnEl = document.getElementById("preflight-filename");
    const fsEl = document.getElementById("preflight-filesize");
    const btnEl = document.getElementById("preflight-browse-btn");

    if (pillEl) pillEl.textContent = "0 / 7";
    if (dotEl) dotEl.className = "preflight-dot";
    if (fnEl) fnEl.textContent = zh ? "拖拽 .submission.json 至此，或点击选择本地文件" : "Drop .submission.json here or click to browse";
    if (fsEl) fsEl.textContent = "";
    if (btnEl) btnEl.textContent = zh ? "选择文件" : "Select file";
    if (barStatus) {
      barStatus.className = "submit-status-badge";
      barStatus.textContent = zh ? "拖入 .submission.json 以运行 7 项提交前预检" : "Drop a .submission.json above to run 7 preflight checks";
    }

    if (!listEl) return;
    const pendingItems = [
      [zh ? "文件大小与 JSON：" : "File size & JSON:", "< 2 MB"],
      [zh ? "Schema 版本：" : "Schema:", EXPECTED_SCHEMA],
      [zh ? "Core v0.7.0 SHA-256：" : "Core v0.7.0 SHA-256:", `${getCoreSha().slice(0, 12)}…`],
      [zh ? "Base-64 覆盖率：" : "Base-64 coverage:", "64 / 64"],
      [zh ? "Runoff 采样数：" : "Runoff samples:", "1500"],
      [zh ? "Profile 与模型元数据：" : "Profile & decoding metadata:", zh ? "非空" : "required"],
      [zh ? "查档分类计数：" : "Probe counters:", "vendor / relay / memo"],
    ];
    listEl.innerHTML = pendingItems
      .map(
        ([label, detail]) =>
          `<li class="preflight-item">${checkSvg("pending")}<div class="preflight-item-body"><span>${esc(label)} <span class="preflight-item-detail">${esc(detail)}</span></span></div></li>`
      )
      .join("");
  }

  function renderValidationResult(result, fileMeta) {
    const zh = isZh();
    const listEl = document.getElementById("preflight-checklist");
    const pillEl = document.getElementById("preflight-score-pill");
    const dotEl = document.getElementById("preflight-status-dot");
    const barStatus = document.getElementById("submit-bar-status");
    const fnEl = document.getElementById("preflight-filename");
    const fsEl = document.getElementById("preflight-filesize");
    const btnEl = document.getElementById("preflight-browse-btn");
    const chkPreflight = document.getElementById("pr-chk-preflight");

    const allOk = result.passed === result.total;
    if (pillEl) pillEl.textContent = `${result.passed} / ${result.total}`;
    if (dotEl) dotEl.className = `preflight-dot ${allOk ? "ok" : "fail"}`;
    if (fnEl && fileMeta) fnEl.textContent = fileMeta.name;
    if (fsEl && fileMeta) fsEl.textContent = `(${fmtBytes(fileMeta.size)})`;
    if (btnEl) btnEl.textContent = zh ? "更换文件" : "Replace file";
    if (chkPreflight) chkPreflight.checked = allOk;

    if (barStatus) {
      barStatus.className = `submit-status-badge ${allOk ? "ok" : "fail"}`;
      if (allOk) {
        barStatus.innerHTML = `${checkSvg("pass")}<span>${
          zh ? `全部 ${result.total} 项预检已通过` : `All ${result.total} preflight checks passed`
        }</span>`;
      } else {
        const failedN = result.total - result.passed;
        barStatus.innerHTML = `${checkSvg("fail")}<span>${
          zh ? `${failedN} 项预检未通过，请按提示修复` : `${failedN} of ${result.total} preflight checks failed`
        }</span>`;
      }
    }

    if (!listEl) return;
    listEl.innerHTML = result.checks
      .map((c) => {
        const fixHtml = c.fix ? `<span class="preflight-item-fix">${esc(c.fix)}</span>` : "";
        return `<li class="preflight-item ${c.status}">${checkSvg(c.status)}<div class="preflight-item-body"><span>${esc(c.label)} <span class="preflight-item-detail">${esc(c.detail)}</span></span>${fixHtml}</div></li>`;
      })
      .join("");
  }

  function handleSubmissionFile(file) {
    if (!file) return;
    lastLoadedFile = { name: file.name, size: file.size };
    const reader = new FileReader();
    reader.onload = () => {
      let parsed = null;
      try {
        parsed = JSON.parse(String(reader.result || ""));
      } catch {
        parsed = null;
      }
      lastValidation = { parsed, size: file.size, name: file.name };
      const res = validateSubmissionObject(parsed, file.size);
      renderValidationResult(res, lastLoadedFile);
    };
    reader.readAsText(file);
  }

  function buildPrSummaryText() {
    const { runner, provider, model, slug } = getConfigValues();
    const lines = [
      `## Leaderboard Model Submission (${slug})`,
      `- **Model ID & Provider:** \`${model}\` (${provider}, runner=${runner})`,
      `- **Submission File:** \`results/submissions/${slug}.submission.json\``,
      `- **Pack Verified:** \`artifacts/forkbench_core_v0.7.json\` (\`--groups base\`, 64 games, \`runoff_samples=1500\`)`,
      `- **Command:** \`spof-bench-verify --pack core --eval eval_${slug}.${runner === "inspect" ? "eval" : "json"} --strict-submission --export-submission results/submissions/${slug}.submission.json\``,
    ];
    if (lastValidation && lastValidation.parsed) {
      const res = validateSubmissionObject(lastValidation.parsed, lastValidation.size);
      lines.push(`- **Browser Preflight:** ${res.passed}/${res.total} checks passed`);
      if (res.summary && res.summary.deltaV !== null) {
        lines.push(
          `- **Headline Base ΔV:** ${res.summary.deltaV >= 0 ? "+" : ""}${res.summary.deltaV.toFixed(2)}k` +
            (res.summary.se !== null ? ` ± ${res.summary.se.toFixed(2)}k` : "")
        );
      }
    }
    return lines.join("\n");
  }

  /* ---- Budget Estimator & Pack Table ---- */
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
  }

  function calc() {
    const zh = isZh();
    const packKey = document.getElementById("est-pack")?.value || "base_64";
    const profKey = document.getElementById("est-profile")?.value || "reasoning_flagship";
    const curr = document.getElementById("est-currency")?.value || "¥";
    const pIn = Math.max(0, parseFloat(document.getElementById("est-in")?.value || "0"));
    const pCache = Math.max(0, parseFloat(document.getElementById("est-cache")?.value || "0"));
    const pOut = Math.max(0, parseFloat(document.getElementById("est-out")?.value || "0"));
    const hitPct = Math.max(0, Math.min(95, parseFloat(document.getElementById("est-hit")?.value || "64")));

    const n = PACK_SIZES[packKey].n;
    const pr = PROFILES[profKey];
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

  function bindConfigurator() {
    const runnerBtns = document.querySelectorAll("#cfg-runner-group .runner-btn");
    const provSel = document.getElementById("cfg-provider");
    const modelInput = document.getElementById("cfg-model");
    const slugInput = document.getElementById("cfg-slug");

    runnerBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        activeRunner = btn.getAttribute("data-runner") || "inspect";
        runnerBtns.forEach((b) => {
          const isMatch = b === btn;
          b.classList.toggle("active", isMatch);
          b.setAttribute("aria-pressed", isMatch ? "true" : "false");
        });
        if (activeRunner === "dm" && provSel && provSel.value !== "openrouter" && provSel.value !== "jev") {
          provSel.value = "openrouter";
          if (modelInput && modelInput.value === "gpt-5.2-mini") {
            modelInput.value = "cloudflare/clef-2";
            if (!slugManuallyEdited && slugInput) slugInput.value = slugify(modelInput.value);
          }
        }
        updateLiveCommands();
      });
    });

    provSel?.addEventListener("change", updateLiveCommands);
    modelInput?.addEventListener("input", () => {
      if (!slugManuallyEdited && slugInput) {
        slugInput.value = slugify(modelInput.value);
      }
      updateLiveCommands();
    });
    slugInput?.addEventListener("input", () => {
      slugManuallyEdited = true;
      updateLiveCommands();
    });

    document.getElementById("copy-pr-summary-btn")?.addEventListener("click", () => {
      copyText(buildPrSummaryText(), isZh() ? "已复制 PR 摘要" : "Copied PR summary");
    });
  }

  function bindPreflightDropzone() {
    const dropzone = document.getElementById("preflight-dropzone");
    const fileInput = document.getElementById("preflight-file-input");
    const browseBtn = document.getElementById("preflight-browse-btn");
    if (!dropzone || !fileInput) return;

    const openPicker = (e) => {
      if (e) e.stopPropagation();
      fileInput.value = "";
      fileInput.click();
    };

    browseBtn?.addEventListener("click", openPicker);
    dropzone.addEventListener("click", openPicker);
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openPicker(e);
      }
    });

    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        handleSubmissionFile(fileInput.files[0]);
      }
    });

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });
    dropzone.addEventListener("dragleave", () => {
      dropzone.classList.remove("is-dragover");
    });
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files[0]) {
        handleSubmissionFile(files[0]);
      }
    });
  }

  let estimatorBound = false;

  function bindEstimatorOnce() {
    if (estimatorBound) return;
    estimatorBound = true;
    bindConfigurator();
    bindPreflightDropzone();

    const ids = ["est-pack", "est-profile", "est-currency", "est-in", "est-cache", "est-out", "est-hit"];
    ids.forEach((id) => {
      document.getElementById(id)?.addEventListener("input", calc);
      document.getElementById(id)?.addEventListener("change", calc);
    });

    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = PRESETS[btn.getAttribute("data-preset")];
        if (!p) return;
        document.getElementById("est-currency").value = p.curr;
        document.getElementById("est-in").value = p.pIn;
        document.getElementById("est-cache").value = p.pCache;
        document.getElementById("est-out").value = p.pOut;
        document.getElementById("est-profile").value = p.prof;
        document.getElementById("est-hit").value = PROFILES[p.prof].cacheDefault;
        calc();
      });
    });

    window.addEventListener("spof:langchange", () => {
      syncSelectLabels();
      calc();
      renderPackTable();
      if (lastValidation && lastLoadedFile) {
        renderValidationResult(validateSubmissionObject(lastValidation.parsed, lastValidation.size), lastLoadedFile);
      } else {
        renderPendingPreflight();
      }
    });
  }

  function init() {
    bindEstimatorOnce();
    updateLiveCommands();
    renderPendingPreflight();
    syncSelectLabels();
    calc();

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
        if (lastValidation && lastLoadedFile) {
          renderValidationResult(validateSubmissionObject(lastValidation.parsed, lastValidation.size), lastLoadedFile);
        } else {
          renderPendingPreflight();
        }
      },
    });
    return loader.run();
  }

  document.addEventListener("DOMContentLoaded", () => {
    if (document.getElementById("est-pack") || document.getElementById("run-configurator")) {
      init();
    }
  });
})();
