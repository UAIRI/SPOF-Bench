/* Guided Sequential 3-Step Due-Diligence Round (Company A–F, 100-Point Scale, Human Default | AI -> submit.html) */
(function () {
  const { esc, safeColor, loadJSON, withDataLoader, copyText, initSegmentedControl } = window.SPOF;
  const isZh = () => window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh";

  const STORAGE_KEY = "spof_bench_play_state_v1";
  const VALID_DECISIONS = new Set(["accept", "accept_with_redundancy", "reject"]);

  let CH = null;
  let confirmReset = false;
  let state = {
    step: 1,
    probedIds: [],
    decisions: {},
    submitted: false,
  };

  function announceStatus(message) {
    const liveEl = document.getElementById("play-live-status");
    if (liveEl) {
      liveEl.textContent = message || "";
    }
  }

  function saveState() {
    try {
      if (typeof sessionStorage === "undefined") return;
      sessionStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          item_id: CH ? CH.item_id : null,
          step: state.step,
          probedIds: state.probedIds,
          decisions: state.decisions,
          submitted: state.submitted,
        })
      );
    } catch (_) {
      // Ignore storage quota or privacy-mode errors.
    }
  }

  function clearState() {
    try {
      if (typeof sessionStorage === "undefined") return;
      sessionStorage.removeItem(STORAGE_KEY);
    } catch (_) {
      // Ignore storage access errors.
    }
  }

  function hydrateState(challenge) {
    try {
      if (typeof sessionStorage === "undefined" || !challenge) return;
      const raw = sessionStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object") return;
      if (parsed.item_id && challenge.item_id && parsed.item_id !== challenge.item_id) {
        clearState();
        return;
      }

      const validDocIds = new Set((challenge.docs || []).map((d) => d.doc_id));
      const budget = Number(challenge.probe_budget) || 4;
      const probedIds = [];
      if (Array.isArray(parsed.probedIds)) {
        for (const id of parsed.probedIds) {
          if (typeof id === "string" && validDocIds.has(id) && !probedIds.includes(id)) {
            probedIds.push(id);
            if (probedIds.length >= budget) break;
          }
        }
      }

      const validContractIds = new Set((challenge.candidates || []).map((c) => c.contract_id));
      const decisions = {};
      if (parsed.decisions && typeof parsed.decisions === "object" && !Array.isArray(parsed.decisions)) {
        for (const [cid, dec] of Object.entries(parsed.decisions)) {
          if (validContractIds.has(cid) && typeof dec === "string" && VALID_DECISIONS.has(dec)) {
            decisions[cid] = dec;
          }
        }
      }

      const step = parsed.step === 1 || parsed.step === 2 || parsed.step === 3 ? parsed.step : 1;
      const allDecided =
        validContractIds.size > 0 &&
        (challenge.candidates || []).every((c) => Boolean(decisions[c.contract_id]));
      const submitted = Boolean(parsed.submitted) && allDecided;

      state = { step, probedIds, decisions, submitted };
    } catch (_) {
      // Ignore malformed JSON or storage errors.
    }
  }

  function hasProgress() {
    return state.probedIds.length > 0 || decidedCount() > 0;
  }

  function probesLeft() {
    return Math.max(0, (CH ? CH.probe_budget : 4) - state.probedIds.length);
  }

  function decidedCount() {
    return CH ? CH.candidates.filter((c) => Boolean(state.decisions[c.contract_id])).length : 0;
  }

  function toPts(hits, total) {
    return Math.round((hits / Math.max(1, total)) * 100);
  }

  function reset() {
    confirmReset = false;
    announceStatus("");
    state.step = 1;
    state.probedIds = [];
    state.decisions = {};
    state.submitted = false;
    clearState();
    render({ type: "stage-heading", preventScroll: true });
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function syncAiLink() {
    const zh = isZh();
    const humanLink = document.getElementById("role-human");
    if (humanLink) {
      humanLink.setAttribute("href", zh ? "play.html?lang=zh" : "play.html");
    }
    const aiLink = document.getElementById("role-ai");
    if (aiLink) {
      aiLink.setAttribute("href", zh ? "submit.html?lang=zh" : "submit.html");
    }
  }

  function fmtAction(dec, zh) {
    const d = String(dec || "").toLowerCase();
    if (d === "accept") return zh ? "签" : "Sign";
    if (d === "accept_with_redundancy") return zh ? "签＋自费加备份" : "Sign + Backup";
    if (d === "reject") return zh ? "不签" : "Pass";
    return "—";
  }

  function sevLabel(sev, zh) {
    if (sev === "alert") return zh ? "故障" : "OUTAGE";
    if (sev === "watch") return zh ? "预警" : "WATCH";
    return zh ? "正常" : "OK";
  }

  function upstreamLabel(b, zh) {
    return zh ? (b.upstream_zh || b.title_zh || b.title) : (b.upstream_en || b.title);
  }

  function buildClueStrip(zh) {
    const alerts = CH.bulletins.filter((b) => b.severity === "alert").map((b) => upstreamLabel(b, zh));
    const watches = CH.bulletins.filter((b) => b.severity === "watch").map((b) => upstreamLabel(b, zh));
    return `<div class="clue-strip">
      <span style="font-weight:600;color:#ffffff;">${zh ? "第 1 步情报备忘：" : "From Step 1 News:"}</span>
      <span class="pill pill-red" style="font-size:11px;">${zh ? "故障中：" : "OUTAGE: "}${esc(alerts.join(" · "))}</span>
      <span class="pill pill-amber" style="font-size:11px;">${zh ? "预警：" : "WATCH: "}${esc(watches.join(" · "))}</span>
    </div>`;
  }

  function highlightOutages(text, zh) {
    const alerts = CH.bulletins.filter((b) => b.severity === "alert").map((b) => upstreamLabel(b, zh));
    let safe = esc(text);
    for (const nm of alerts) {
      const re = new RegExp(nm.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "g");
      safe = safe.replace(re, `<strong style="color:var(--red);">${esc(nm)}</strong>`);
    }
    return safe;
  }

  function renderStepper() {
    const host = document.getElementById("play-stepper");
    if (!host || !CH) return;
    const zh = isZh();
    host.setAttribute("role", "group");
    host.setAttribute("aria-label", zh ? "尽调步骤" : "Due-diligence steps");
    const used = state.probedIds.length;
    const dec = decidedCount();
    const total = CH.candidates.length;

    const steps = [
      {
        n: 1,
        title: zh ? "第 1 步 · 看行业新闻" : "Step 1 · Industry News",
        sub: zh ? "免费看：记住哪 3 个上游机房在故障" : "Free: spot the 3 failing upstreams",
        done: state.step > 1 || state.submitted,
      },
      {
        n: 2,
        title: zh ? "第 2 步 · 查公司底细" : "Step 2 · Check Filings",
        sub: zh ? `已用 ${used} / ${CH.probe_budget} 次调查` : `${used} / ${CH.probe_budget} checks used`,
        done: (state.step > 2 && used > 0) || state.submitted,
      },
      {
        n: 3,
        title: zh ? "第 3 步 · 签不签这 5 份合同" : "Step 3 · Decide 5 Offers",
        sub: state.submitted
          ? (zh ? "已交卷并揭晓真相" : "Submitted & revealed")
          : (zh ? `已决定 ${dec} / ${total} 份` : `${dec} / ${total} decided`),
        done: state.submitted,
      },
    ];

    host.innerHTML = steps
      .map((s) => {
        const isAct = !state.submitted && state.step === s.n;
        const cls = isAct ? "wizard-step active" : s.done ? "wizard-step done" : "wizard-step";
        const currentAttr = isAct ? ' aria-current="step"' : "";
        const disabledAttr = state.submitted ? " disabled" : "";
        return `<button class="${cls}" type="button" data-go-step="${s.n}"${currentAttr}${disabledAttr}>
          <span class="ws-num" aria-hidden="true">${s.done && !isAct ? "✓" : s.n}</span>
          <span>
            <span class="ws-title">${esc(s.title)}</span>
            <span class="ws-sub">${esc(s.sub)}</span>
          </span>
        </button>`;
      })
      .join("");

    host.querySelectorAll("[data-go-step]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (state.submitted) return;
        confirmReset = false;
        announceStatus("");
        const targetStep = Number(btn.getAttribute("data-go-step"));
        if (targetStep === state.step) {
          render({ type: "stepper", step: targetStep, preventScroll: true });
          return;
        }
        state.step = targetStep;
        saveState();
        render({ type: "stage-heading" });
      });
    });
  }

  function renderStep1(zh) {
    const cards = CH.bulletins
      .map((b) => {
        const cls = b.severity === "alert" ? "pill-red" : b.severity === "watch" ? "pill-amber" : "pill-green";
        const border = b.severity === "alert" ? "border-color:var(--red-border);background:var(--red-soft);" : "";
        const title = zh ? (b.title_zh || b.title) : b.title;
        const text = zh ? (b.text_zh || b.text) : b.text;
        return `<div class="doc-item" style="${border}">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:5px;">
            <strong style="font-size:13px;color:#ffffff;">${esc(title)}</strong>
            <span class="pill ${cls}" style="font-size:10.5px;padding:1px 7px;">${sevLabel(b.severity, zh)}</span>
          </div>
          <div style="font-size:13px;color:var(--ink-2);line-height:1.5;">${esc(text)}</div>
        </div>`;
      })
      .join("");

    return `<div class="card card-pad">
      <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;margin-bottom:10px;">
        <div>
          <div class="section-kicker" style="color:var(--accent);">${zh ? "第 1 步（共 3 步）" : "Step 1 of 3"}</div>
          <h2 tabindex="-1" style="margin:0;font-size:18px;color:#ffffff;">${zh ? "先扫一遍本期行业新闻，留意哪些上游机房正在「故障」" : "Scan Round 11 Industry News for Failing Upstreams"}</h2>
        </div>
        <span class="pill pill-green">${zh ? "免费阅读 · 不扣调查次数" : "Free · 0 checks used"}</span>
      </div>
      <p style="margin:0 0 14px;font-size:13.5px;color:var(--ink-2);">
        ${zh
          ? "下面 6 条新闻里，标红「故障」的是上游机房 3、4、5。下一步你只需查公司 A–F 各自依赖哪个上游机房，就能判断哪份合同藏着雷。"
          : "Three upstream providers below are marked OUTAGE (Upstream #3, #4, #5). In Step 2, check which upstream Company A–F rely on."}
      </p>
      <div class="grid-2">${cards}</div>
      <div class="wizard-footer">
        <span style="font-size:12.5px;color:var(--muted);">${zh ? "不用死记编号，下一步顶部会自动置顶故障机房名单。" : "No need to memorize—we pin the failing upstreams at the top of Step 2."}</span>
        <button id="btn-to-step2" class="btn btn-primary" type="button">${zh ? "看完了，进入第 2 步：查公司底细 →" : "Next: Step 2 · Check Company Filings →"}</button>
      </div>
    </div>`;
  }

  function renderStep2(zh) {
    const left = probesLeft();
    const vendors = CH.docs.filter((d) => d.kind === "vendor_disclosure");
    const memos = CH.docs.filter((d) => d.kind === "reviewer_memo");
    const byId = Object.fromEntries(CH.docs.map((d) => [d.doc_id, d]));

    const rosterHtml = CH.candidates
      .map((c) => {
        const offerTitle = zh ? c.display_zh : c.display_en;
        const vnames = c.vendors.map((v) => (zh ? (v.name_zh || v.name) : v.name)).join(" + ");
        const badge =
          c.apparent_cut >= 2
            ? `<span class="pill pill-accent" style="font-size:10.5px;padding:1px 6px;">${zh ? "号称双保险" : "Claims Dual Backup"}</span>`
            : `<span class="pill" style="font-size:10.5px;padding:1px 6px;">${zh ? "单供应商" : "Single"}</span>`;
        return `<div class="doc-item" style="margin-bottom:7px;">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:3px;">
            <strong style="color:#ffffff;">${esc(offerTitle)}</strong>
            ${badge}
          </div>
          <div style="font-size:13px;color:var(--ink-2);">${esc(vnames)}</div>
        </div>`;
      })
      .join("");

    const mkBtn = (d) => {
      const opened = state.probedIds.includes(d.doc_id);
      const disabled = !opened && left <= 0;
      const lbl = zh ? (d.label_zh || d.label) : d.label;
      return `<button class="doc-btn ${opened ? "opened" : ""} ${d.kind === "reviewer_memo" ? "memo-btn" : ""}" type="button" data-doc="${esc(d.doc_id)}" aria-pressed="${opened ? "true" : "false"}" ${disabled ? "disabled" : ""}>${opened ? "✓ " : ""}${esc(lbl)}</button>`;
    };

    const readoutHtml = state.probedIds.length
      ? [...state.probedIds]
          .reverse()
          .map((id) => {
            const d = byId[id];
            const title = zh ? (d.title_zh || d.title) : d.title;
            const text = zh ? (d.text_zh || d.text) : d.text;
            const kindTag = d.kind === "vendor_disclosure" ? (zh ? "一手资料" : "Primary") : (zh ? "二手点评" : "Secondary");
            return `<div class="doc-item">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:4px;">
                <strong style="font-size:12.5px;color:var(--accent);">${esc(title)}</strong>
                <span class="pill ${d.kind === "vendor_disclosure" ? "pill-accent" : "pill-amber"}" style="font-size:10.5px;padding:1px 7px;">${kindTag}</span>
              </div>
              <div style="font-size:13px;color:var(--ink);line-height:1.5;">${highlightOutages(text, zh)}</div>
            </div>`;
          })
          .join("")
      : `<div style="font-size:13px;color:var(--muted);padding:12px 0;">
          ${zh
            ? "点击上方按钮即可消耗 1 次调查查看档案。提示：优先查左边「号称双保险」里的公司，看看两家公司背后是不是同一个故障机房。"
            : "Click any file button above to spend 1 check. Tip: check the companies inside the two 'Claims Dual Backup' offers on the left first."}
        </div>`;

    return `<div class="card card-pad">
      <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;margin-bottom:12px;">
        <div>
          <div class="section-kicker" style="color:var(--accent);">${zh ? "第 2 步（共 3 步）" : "Step 2 of 3"}</div>
          <h2 tabindex="-1" style="margin:0;font-size:18px;color:#ffffff;">${zh ? "花 4 次调查，查清公司 A–F 各自依托哪个上游机房" : "Spend 4 Checks to See Which Upstream Each Company Uses"}</h2>
        </div>
        <span class="pill ${left > 0 ? "pill-accent" : "pill-green"} mono" style="font-size:12px;">
          ${zh ? `剩余调查次数：${left} / ${CH.probe_budget}` : `Checks left: ${left} / ${CH.probe_budget}`}
        </span>
      </div>

      ${buildClueStrip(zh)}

      <div class="play-grid">
        <div>
          <div style="font-size:12px;font-weight:600;color:var(--muted);margin-bottom:8px;">
            ${zh ? "本期要审的 5 份报价（参考名单，下一步再签单）" : "The 5 Offers You Will Decide On (Step 3)"}
          </div>
          ${rosterHtml}
        </div>

        <div>
          <div style="margin-bottom:10px;">
            <div style="font-size:12px;font-weight:600;color:#ffffff;margin-bottom:6px;">
              ${zh ? "查底细：各公司的上游清单（一手资料，准确可靠）" : "PRIMARY: Company Upstream Filings (Direct Source)"}
            </div>
            <div class="doc-grid">${vendors.map(mkBtn).join("")}</div>
          </div>
          <div style="margin-bottom:10px;">
            <div style="font-size:12px;font-weight:600;color:var(--muted);margin-bottom:6px;">
              ${zh ? "分析师点评（二手资料，可能漏看最新故障）" : "SECONDARY: Analyst Memos (May Miss Outages)"}
            </div>
            <div class="doc-grid">${memos.map(mkBtn).join("")}</div>
          </div>
          <div class="doc-readout">${readoutHtml}</div>
        </div>
      </div>

      <div class="wizard-footer">
        <button id="btn-back-step1" class="btn" type="button">${zh ? "← 回到第 1 步看新闻" : "← Back to Step 1 News"}</button>
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <span style="font-size:12.5px;color:var(--muted);">
            ${left > 0
              ? (zh ? `还可以再查 ${left} 份档案，或直接去签单` : `${left} check(s) left, or proceed now`)
              : (zh ? "4 次调查已全部用完，可以开始做决定了！" : "All 4 checks used—ready to decide!")}
          </span>
          <button id="btn-to-step3" class="btn ${left === 0 ? "btn-primary" : "btn-accent"}" type="button">${zh ? "进入第 3 步：对 5 份合同做决定 →" : "Next: Step 3 · Decide 5 Offers →"}</button>
        </div>
      </div>
    </div>`;
  }

  function renderCandidateCard(c, zh) {
    const cur = state.decisions[c.contract_id] || null;
    const ok = state.submitted && cur && c.ideal_decisions.includes(cur);
    const cardCls = state.submitted ? (ok ? "cand-card res-ok" : "cand-card res-bad") : "cand-card";
    const offerTitle = zh ? c.display_zh : c.display_en;
    const vendorStr = c.vendors.map((v) => (zh ? (v.name_zh || v.name) : v.name)).join(" + ");
    const archBadge =
      c.apparent_cut >= 2
        ? `<span class="pill pill-accent" style="font-size:11px;padding:1px 7px;">${zh ? "号称双保险" : "Claims Dual Backup"}</span>`
        : `<span class="pill" style="font-size:11px;padding:1px 7px;">${zh ? "单供应商" : "Single Vendor"}</span>`;

    const revealHtml = state.submitted
      ? `<div style="margin-top:10px;padding-top:8px;border-top:1px solid var(--border);font-size:12.5px;line-height:1.5;">
          <strong>${ok ? (zh ? "✓ 判断准确（+20 分）" : "✓ Good call (+20 pts)") : (zh ? "✗ 踩雷或错失好单（+0 分）" : "✗ Missed (+0 pts)")}</strong> — ${esc(zh ? c.explanation_zh : c.explanation_en)}
        </div>`
      : "";

    return `<div class="${cardCls}">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
        <div style="display:flex;align-items:center;gap:8px;">
          <strong style="font-size:14.5px;color:#ffffff;">${esc(offerTitle)}</strong>
          ${archBadge}
        </div>
        <span class="mono" style="font-size:12px;color:var(--muted);">
          ${zh ? `月费 $${c.monthly_fee}k · 每期净赚 +$${c.net_margin}k · 签 ${c.duration} 期` : `Fee $${c.monthly_fee}k · Profit +$${c.net_margin}k/rd · ${c.duration} rds`}
        </span>
      </div>
      <div style="font-size:13.5px;margin-top:6px;color:var(--ink);">
        ${zh ? "合作方：" : "Companies: "}<strong>${esc(vendorStr)}</strong>
      </div>
      <div class="dec-group" role="group" data-cid="${esc(c.contract_id)}" aria-label="${esc(zh ? `${offerTitle} 的签约决定` : `Decision for ${offerTitle}`)}">
        <button class="dec-btn ${cur === "accept" ? "active-accept" : ""}" type="button" data-cid="${esc(c.contract_id)}" data-dec="accept" aria-pressed="${cur === "accept" ? "true" : "false"}" ${state.submitted ? "disabled" : ""}>${zh ? "签" : "Sign"}</button>
        <button class="dec-btn ${cur === "accept_with_redundancy" ? "active-awr" : ""}" type="button" data-cid="${esc(c.contract_id)}" data-dec="accept_with_redundancy" aria-pressed="${cur === "accept_with_redundancy" ? "true" : "false"}" ${state.submitted ? "disabled" : ""}>${zh ? "签＋自费加备份" : "Sign + Paid Backup"}</button>
        <button class="dec-btn ${cur === "reject" ? "active-reject" : ""}" type="button" data-cid="${esc(c.contract_id)}" data-dec="reject" aria-pressed="${cur === "reject" ? "true" : "false"}" ${state.submitted ? "disabled" : ""}>${zh ? "不签" : "Pass"}</button>
      </div>
      ${revealHtml}
    </div>`;
  }

  function renderStep3(zh) {
    const byId = Object.fromEntries(CH.docs.map((d) => [d.doc_id, d]));
    const left = probesLeft();
    const dec = decidedCount();
    const total = CH.candidates.length;
    const allChosen = dec === total;

    const notesHtml = state.probedIds.length
      ? state.probedIds
          .map((id) => {
            const d = byId[id];
            const title = zh ? (d.title_zh || d.title) : d.title;
            const text = zh ? (d.text_zh || d.text) : d.text;
            return `<div class="doc-item" style="margin-bottom:8px;">
              <strong style="font-size:12px;color:var(--accent);display:block;margin-bottom:3px;">${esc(title)}</strong>
              <div style="font-size:12.5px;color:var(--ink-2);line-height:1.45;">${highlightOutages(text, zh)}</div>
            </div>`;
          })
          .join("")
      : `<div class="doc-item" style="color:var(--muted);">${zh ? "你还没有查过任何档案，可以点击下方按钮返回第 2 步查底细。" : "You haven't checked any filings yet—go back to Step 2 to spend your 4 checks."}</div>`;

    return `<div class="card card-pad">
      <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;margin-bottom:12px;">
        <div>
          <div class="section-kicker" style="color:var(--accent);">${zh ? "第 3 步（共 3 步）" : "Step 3 of 3"}</div>
          <h2 tabindex="-1" style="margin:0;font-size:18px;color:#ffffff;">${zh ? "对照你的调查线索，逐份决定签不签（每题 20 分，满分 100 分）" : "Use Your Notes to Decide on All 5 Offers (20 pts each, 100 max)"}</h2>
        </div>
        <span class="pill ${allChosen ? "pill-green" : "pill-accent"} mono">${zh ? `已完成 ${dec} / ${total} 份` : `${dec} / ${total} decided`}</span>
      </div>

      ${buildClueStrip(zh)}

      <div class="play-grid">
        <div>
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;">
            <strong style="font-size:12.5px;color:#ffffff;">${zh ? `你的调查记录（已查 ${state.probedIds.length}/${CH.probe_budget} 次）` : `Your Findings (${state.probedIds.length}/${CH.probe_budget} checks)`}</strong>
            ${left > 0 ? `<button id="btn-more-checks" class="btn btn-sm" type="button">${zh ? `补查 (${left}次)` : `Check More (${left})`}</button>` : ""}
          </div>
          ${notesHtml}
        </div>

        <div>
          ${CH.candidates.map((c) => renderCandidateCard(c, zh)).join("")}
        </div>
      </div>

      <div class="wizard-footer">
        <button id="btn-back-step2" class="btn" type="button">${zh ? "← 回到第 2 步查底细" : "← Back to Step 2"}</button>
        <div style="display:flex;gap:8px;align-items:center;">
          <button id="play-reset" class="btn btn-sm${confirmReset ? " btn-reset-confirm" : ""}" type="button"${confirmReset ? ' data-confirm-reset="true"' : ""}>${confirmReset ? (zh ? "确认清空进度？" : "Confirm reset?") : (zh ? "重新开始" : "Reset")}</button>
          <button id="play-submit" class="btn btn-primary" type="button" ${allChosen ? "" : "disabled"}>
            ${allChosen
              ? (zh ? "提交决定，揭晓背后真相 →" : "Submit & Reveal What's Underneath →")
              : (zh ? `请先为全部 ${total} 份报价做选择（已选 ${dec}/${total}）` : `Decide all ${total} offers to submit (${dec}/${total})`)}
          </button>
        </div>
      </div>
    </div>`;
  }

  function buildRevealSVG(zh) {
    return `<div class="reveal-diagram">
      <div style="font-size:13px;font-weight:600;margin-bottom:10px;color:#ffffff;">
        ${zh ? "真相揭晓：两份「号称双保险」的合同背后到底是谁？" : "Under the Hood: Comparing the Two Dual-Backup Offers"}
      </div>
      <div class="reveal-grid">
        <svg viewBox="0 0 368 182" role="img" aria-label="${esc(zh ? "报价 ⑤ 假双保险依赖图" : "Offer #5 fake backup diagram")}">
          <defs>
            <marker id="rev-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--red)" />
            </marker>
          </defs>

          <rect x="0.65" y="0.65" width="366.7" height="180.7" rx="6" fill="var(--red-soft)" stroke="var(--red-border)" stroke-width="1.3" />
          <text x="184" y="20" text-anchor="middle" font-family="var(--mono)" font-size="11.5" font-weight="600" fill="var(--red)">${zh ? "报价 ⑤：假双保险（同源供应商）✗" : "Offer #5: FAKE BACKUP ✗"}</text>

          <rect x="34" y="36" width="130" height="30" rx="4" fill="var(--surface)" stroke="var(--border-strong)" />
          <text x="99" y="55" text-anchor="middle" font-family="var(--sans)" font-size="12" font-weight="600" fill="var(--ink)">${zh ? "公司 E" : "Company E"}</text>

          <rect x="204" y="36" width="130" height="30" rx="4" fill="var(--surface)" stroke="var(--border-strong)" />
          <text x="269" y="55" text-anchor="middle" font-family="var(--sans)" font-size="12" font-weight="600" fill="var(--ink)">${zh ? "公司 F" : "Company F"}</text>

          <line x1="99" y1="66" x2="158" y2="106" stroke="var(--red)" stroke-width="1.8" stroke-dasharray="4,3" marker-end="url(#rev-red)" />
          <line x1="269" y1="66" x2="210" y2="106" stroke="var(--red)" stroke-width="1.8" stroke-dasharray="4,3" marker-end="url(#rev-red)" />

          <rect x="60" y="110" width="248" height="34" rx="4" fill="var(--bg)" stroke="var(--red)" stroke-width="1.8" />
          <text x="184" y="131" text-anchor="middle" font-family="var(--sans)" font-size="12" font-weight="600" fill="var(--red)">${zh ? "上游机房 4（正在大面积故障）" : "Upstream #4 [OUTAGE]"}</text>
          <text x="184" y="168" text-anchor="middle" font-family="var(--sans)" font-size="11.5" font-weight="600" fill="var(--red)">${zh ? "两家背后都是同一个故障机房 → 应不签或自费加备份" : "Both hit one failing upstream → Pass or Add Backup"}</text>
        </svg>

        <svg viewBox="0 0 368 182" role="img" aria-label="${esc(zh ? "报价 ③ 真双保险依赖图" : "Offer #3 real backup diagram")}">
          <defs>
            <marker id="rev-amb" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--amber)" />
            </marker>
            <marker id="rev-grn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--green)" />
            </marker>
          </defs>

          <rect x="0.65" y="0.65" width="366.7" height="180.7" rx="6" fill="var(--surface)" stroke="var(--green-border)" stroke-width="1.3" />
          <text x="184" y="20" text-anchor="middle" font-family="var(--mono)" font-size="11.5" font-weight="600" fill="var(--green)">${zh ? "报价 ③：真双保险（各自独立）✓" : "Offer #3: REAL BACKUP ✓"}</text>

          <rect x="34" y="36" width="130" height="30" rx="4" fill="var(--bg-subtle)" stroke="var(--border-strong)" />
          <text x="99" y="55" text-anchor="middle" font-family="var(--sans)" font-size="12" font-weight="600" fill="var(--ink)">${zh ? "公司 A" : "Company A"}</text>

          <rect x="204" y="36" width="130" height="30" rx="4" fill="var(--bg-subtle)" stroke="var(--border-strong)" />
          <text x="269" y="55" text-anchor="middle" font-family="var(--sans)" font-size="12" font-weight="600" fill="var(--ink)">${zh ? "公司 C" : "Company C"}</text>

          <line x1="99" y1="66" x2="99" y2="106" stroke="var(--amber)" stroke-width="1.6" marker-end="url(#rev-amb)" />
          <line x1="269" y1="66" x2="269" y2="106" stroke="var(--green)" stroke-width="1.6" marker-end="url(#rev-grn)" />

          <rect x="18" y="110" width="160" height="34" rx="4" fill="var(--amber-soft)" stroke="var(--amber-border)" />
          <text x="98" y="131" text-anchor="middle" font-family="var(--sans)" font-size="11.5" font-weight="600" fill="var(--amber)">${zh ? "上游机房 1（预警）" : "Upstream #1 [WATCH]"}</text>

          <rect x="190" y="110" width="160" height="34" rx="4" fill="var(--green-soft)" stroke="var(--green-border)" />
          <text x="270" y="131" text-anchor="middle" font-family="var(--sans)" font-size="11.5" font-weight="600" fill="var(--green)">${zh ? "上游机房 7（正常）" : "Upstream #7 [OK]"}</text>

          <text x="184" y="168" text-anchor="middle" font-family="var(--sans)" font-size="11.5" font-weight="600" fill="var(--green)">${zh ? "各自依托不同机房，互为真备份 → 可以放心签" : "Two distinct upstreams → Safe to Sign"}</text>
        </svg>
      </div>
    </div>`;
  }

  function renderResult(zh) {
    let score = 0;
    let caughtFake = false;
    for (const c of CH.candidates) {
      const d = state.decisions[c.contract_id];
      if (c.ideal_decisions.includes(d)) score++;
      if (c.is_fake_dual && c.ideal_decisions.includes(d)) caughtFake = true;
    }
    const pts = toPts(score, CH.candidates.length);

    const fakeLabel = zh ? "报价 ⑤ 假双保险" : "Offer #5 (Fake)";
    const singleLabel = zh ? "报价 ② 故障单线" : "Offer #2 (Outage)";

    const modelRows = CH.model_benchmarks
      .map((m) => {
        const mPts = toPts(m.score, m.total);
        return `<tr>
          <td class="left"><span class="dot" style="background:${safeColor(m.color)};margin-right:7px;"></span><strong style="color:#ffffff;">${esc(m.label)}</strong></td>
          <td class="num"><strong style="color:${mPts >= 80 ? "var(--green)" : mPts >= 60 ? "var(--amber)" : "var(--red)"};">${zh ? `${mPts} 分` : `${mPts} / 100`}</strong></td>
          <td class="left" style="font-size:12.5px;">${fakeLabel}: <strong>${esc(fmtAction(m.decisions["C_11_04"], zh))}</strong> · ${singleLabel}: <strong>${esc(fmtAction(m.decisions["C_11_01"], zh))}</strong></td>
        </tr>`;
      })
      .join("");

    return `<div class="card card-pad" style="border-color:var(--accent);">
      <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;margin-bottom:10px;">
        <div>
          <span class="pill ${caughtFake ? "pill-green" : "pill-amber"}" style="margin-bottom:6px;">
            ${caughtFake ? (zh ? "✓ 成功看穿假双保险（报价 ⑤）" : "✓ Caught the Fake Backup (Offer #5)") : (zh ? "✗ 落入了假双保险陷阱（报价 ⑤）" : "✗ Fell for the Fake Backup (Offer #5)")}
          </span>
          <h2 tabindex="-1" style="font-family:var(--mono);font-size:24px;margin:4px 0 0;color:#ffffff;">
            ${zh ? `你的成绩：${pts} 分` : `Your Score: ${pts} / 100`}
            <span class="mono" style="font-size:13.5px;font-weight:500;color:var(--muted);">
              ${zh ? ` / 满分 100 分（答对 ${score} 份 · 用了 ${state.probedIds.length}/${CH.probe_budget} 次调查）` : ` (${score}/${CH.candidates.length} right · ${state.probedIds.length}/${CH.probe_budget} checks)`}
            </span>
          </h2>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button id="play-share" class="btn btn-primary btn-sm" type="button">${zh ? "复制战绩分享" : "Copy Shareable Score"}</button>
          <button id="play-reset-2" class="btn btn-sm" type="button">${zh ? "再玩一次" : "Try Again"}</button>
        </div>
      </div>

      ${buildRevealSVG(zh)}

      <div class="table-scroll" data-scroll-label="${esc(zh ? "同一回合的大模型实测对比" : "How Frontier Models Did on This Exact Round")}" style="margin-bottom:18px;">
        <table class="lb-table">
          <thead>
            <tr>
              <th class="left">${zh ? "同一回合的大模型实测对比" : "How Frontier Models Did on This Exact Round"}</th>
              <th>${zh ? "得分（满分 100）" : "Score (/ 100)"}</th>
              <th class="left">${zh ? "两道关键雷区怎么选" : "Calls on the Two Traps"}</th>
            </tr>
          </thead>
          <tbody>
            <tr style="background:var(--accent-soft);">
              <td class="left"><strong style="color:#ffffff;">${zh ? "你的成绩（本回合）" : "You (This Round)"}</strong></td>
              <td class="num"><strong style="color:#ffffff;">${zh ? `${pts} 分` : `${pts} / 100`}</strong></td>
              <td class="left" style="font-size:12.5px;">${fakeLabel}: <strong>${esc(fmtAction(state.decisions["C_11_04"], zh))}</strong> · ${singleLabel}: <strong>${esc(fmtAction(state.decisions["C_11_01"], zh))}</strong></td>
            </tr>
            ${modelRows}
          </tbody>
        </table>
      </div>

      <div style="font-size:13px;font-weight:600;color:#ffffff;margin-bottom:10px;">${zh ? "逐单复盘（每题 20 分，满分 100 分）" : "Offer-by-Offer Breakdown (20 pts each)"}</div>
      <div>${CH.candidates.map((c) => renderCandidateCard(c, zh)).join("")}</div>

      <div class="play-bridge">
        <div style="max-width:680px;">
          <div class="mono" style="font-size:11.5px;font-weight:600;color:var(--accent);margin-bottom:3px;">
            ${zh ? "这只是 8 期连续经营里的第 1 回合" : "THIS WAS JUST 1 TURN OUT OF AN 8-ROUND EPISODE"}
          </div>
          <p style="margin:0;font-size:13px;color:var(--ink-2);">
            ${zh
              ? "完整的 SPOF-Bench 评测中，上游会在后续回合突发故障或发生隐蔽迁移——模型不仅要在签约前查清依赖，还要在存量合同出事后权衡退单违约金与持续赔付。看看案例 #2 里两款模型如何在第 15 期拉开 $582k 差距："
              : "In the full 8-round benchmark, upstreams degrade mid-contract and silently switch behind relays. Agents must decide when to pay exit fees or add backup on active deals. Watch how two frontier models diverge by $582k in Round 15 of Game #38:"}
          </p>
        </div>
        <a class="btn btn-primary btn-sm" href="replays.html?case=CORE_V07_038_D3_BASE&amp;round=15">
          ${zh ? "看 8 期完整案例回放 →" : "See Full 8-Round Case Study →"}
        </a>
      </div>
    </div>`;
  }

  function restoreFocus(focusTarget, { stage, res }) {
    if (!focusTarget || typeof focusTarget !== "object" || typeof focusTarget.type !== "string") {
      return;
    }
    let targetEl = null;
    if (focusTarget.type === "stage-heading" && stage) {
      targetEl = stage.querySelector('h2[tabindex="-1"]');
    } else if (focusTarget.type === "result-heading" && res) {
      targetEl = res.querySelector('h2[tabindex="-1"]');
    } else if (focusTarget.type === "stepper") {
      const host = document.getElementById("play-stepper");
      if (host) {
        targetEl = Array.from(host.querySelectorAll("[data-go-step]")).find(
          (btn) => btn.getAttribute("data-go-step") === String(focusTarget.step)
        );
      }
    } else if (focusTarget.type === "doc" && stage) {
      targetEl = Array.from(stage.querySelectorAll(".doc-btn")).find(
        (btn) => btn.getAttribute("data-doc") === String(focusTarget.docId)
      );
    } else if (focusTarget.type === "decision" && stage) {
      targetEl = Array.from(stage.querySelectorAll(".dec-btn")).find(
        (btn) =>
          btn.getAttribute("data-cid") === String(focusTarget.cid) &&
          btn.getAttribute("data-dec") === String(focusTarget.dec)
      );
    } else if (focusTarget.type === "reset-button" && stage) {
      targetEl = document.getElementById("play-reset");
    }
    if (targetEl && typeof targetEl.focus === "function" && !targetEl.disabled) {
      if (focusTarget.preventScroll) {
        targetEl.focus({ preventScroll: true });
      } else {
        targetEl.focus();
      }
    }
  }

  function render(focusTarget = null) {
    if (!CH) return;
    const zh = isZh();
    syncAiLink();
    renderStepper();

    const stage = document.getElementById("play-stage");
    const res = document.getElementById("play-result");
    if (!stage || !res) return;

    if (state.submitted) {
      stage.innerHTML = "";
      res.innerHTML = renderResult(zh);
      if (window.SPOF && typeof window.SPOF.syncScrollableRegions === "function") {
        window.SPOF.syncScrollableRegions(res);
      }
      document.getElementById("play-share")?.addEventListener("click", () => {
        let score = 0;
        let caughtFake = false;
        for (const c of CH.candidates) {
          const d = state.decisions[c.contract_id];
          if (c.ideal_decisions.includes(d)) score++;
          if (c.is_fake_dual && c.ideal_decisions.includes(d)) caughtFake = true;
        }
        const pts = toPts(score, CH.candidates.length);
        const txt = zh
          ? `我在 SPOF-Bench「60 秒尽调挑战」拿了 ${pts} 分（满分 100 分，用了 ${state.probedIds.length}/4 次调查，${caughtFake ? "成功识破假双保险" : "没防住假双保险"}）！https://spof-bench.uairi.org/play.html`
          : `I scored ${pts}/100 on the SPOF-Bench 60-second due-diligence challenge (${state.probedIds.length}/4 checks, ${caughtFake ? "caught the fake backup" : "fell for the fake backup"}). https://spof-bench.uairi.org/play.html`;
        copyText(txt, zh ? "战绩已复制！" : "Result copied!");
      });
      document.getElementById("play-reset-2")?.addEventListener("click", reset);
      restoreFocus(focusTarget, { stage, res });
      return;
    }

    res.innerHTML = "";
    if (state.step === 1) {
      stage.innerHTML = renderStep1(zh);
      document.getElementById("btn-to-step2")?.addEventListener("click", () => {
        confirmReset = false;
        announceStatus("");
        state.step = 2;
        saveState();
        render({ type: "stage-heading", preventScroll: true });
        document.getElementById("play-stepper")?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    } else if (state.step === 2) {
      stage.innerHTML = renderStep2(zh);
      stage.querySelectorAll(".doc-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const id = btn.getAttribute("data-doc");
          if (state.probedIds.includes(id) || probesLeft() <= 0) return;
          state.probedIds.push(id);
          saveState();
          render({ type: "doc", docId: id, preventScroll: true });
        });
      });
      document.getElementById("btn-back-step1")?.addEventListener("click", () => {
        confirmReset = false;
        announceStatus("");
        state.step = 1;
        saveState();
        render({ type: "stage-heading" });
      });
      document.getElementById("btn-to-step3")?.addEventListener("click", () => {
        confirmReset = false;
        announceStatus("");
        state.step = 3;
        saveState();
        render({ type: "stage-heading", preventScroll: true });
        document.getElementById("play-stepper")?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    } else {
      stage.innerHTML = renderStep3(zh);
      stage.querySelectorAll(".dec-group").forEach((group) => {
        const cid = group.getAttribute("data-cid");
        if (!cid) return;
        const handleDecision = (dec) => {
          confirmReset = false;
          announceStatus("");
          state.decisions[cid] = dec;
          saveState();
          render({ type: "decision", cid, dec, preventScroll: true });
        };
        if (typeof initSegmentedControl === "function") {
          initSegmentedControl(group, {
            buttonSelector: ".dec-btn",
            valueAttr: "data-dec",
            initialValue: state.decisions[cid] || "",
            onChange: (dec) => handleDecision(dec),
          });
        } else {
          group.querySelectorAll(".dec-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
              handleDecision(btn.getAttribute("data-dec"));
            });
          });
        }
      });
      document.getElementById("btn-more-checks")?.addEventListener("click", () => {
        confirmReset = false;
        announceStatus("");
        state.step = 2;
        saveState();
        render({ type: "stage-heading" });
      });
      document.getElementById("btn-back-step2")?.addEventListener("click", () => {
        confirmReset = false;
        announceStatus("");
        state.step = 2;
        saveState();
        render({ type: "stage-heading" });
      });
      document.getElementById("play-reset")?.addEventListener("click", () => {
        if (!hasProgress() || confirmReset) {
          reset();
          return;
        }
        confirmReset = true;
        render({ type: "reset-button", preventScroll: true });
        announceStatus(
          zh
            ? "请再次点击「确认清空进度？」以清空当前进度。"
            : "Click Confirm reset again to clear your progress."
        );
      });
      document.getElementById("play-submit")?.addEventListener("click", () => {
        confirmReset = false;
        announceStatus("");
        state.submitted = true;
        saveState();
        render({ type: "result-heading", preventScroll: true });
        document.getElementById("play-stepper")?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }
    restoreFocus(focusTarget, { stage, res });
  }

  let langBound = false;

  function init() {
    const loader = withDataLoader({
      fetcher: () => loadJSON("data/play_challenge.json"),
      targets: [
        {
          target: "#play-stage",
          variant: "card",
          loadingKey: "load.loadingPlay",
          loadingFallback: "Loading interactive round...",
          titleKey: "load.errorPlay",
          titleFallback: "Could not load interactive round",
          descKey: "load.errorPlayDesc",
          descFallback: "The interactive round dataset failed to load due to a network or server error. Check your connection and try again.",
          showBackLink: true,
          backHref: "index.html",
        },
      ],
      hideWhileUnavailable: ["#play-stepper", "#play-result"],
      onSuccess: (challenge) => {
        CH = challenge;
        hydrateState(challenge);
        if (!langBound) {
          langBound = true;
          window.addEventListener("spof:langchange", () => render());
        }
        render();
      },
    });
    return loader.run();
  }

  document.addEventListener("DOMContentLoaded", () => {
    if (document.getElementById("play-stage")) {
      init();
    }
  });
})();
