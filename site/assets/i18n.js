/* Bilingual EN / ZH Runtime Dictionary for SPOF-Bench v0.7.0
   Default language: English ("en").
   Prose style: North American systems/architecture conference (SOSP / OSDI / NSDI / ISCA) —
   direct sentences, zero parenthetical score cramming, zero nested em-dashes, synchronized definitions. */
window.SPOF_I18N = (function () {
  const DICT = {
    en: {
      // Page Titles
      "page.title.home": "SPOF-Bench 0.7 — Hidden Single Point of Failure Benchmark · UAIRI",
      "page.title.play": "Try a Round — SPOF-Bench · UAIRI",
      "page.title.replays": "Case Studies — SPOF-Bench · UAIRI",
      "page.title.methodology": "Methodology — SPOF-Bench · UAIRI",
      "page.title.submit": "Run & Submit — SPOF-Bench · UAIRI",
      "page.title.citedBy": "Cited By — SPOF-Bench · UAIRI",
      "page.title.404": "404 — SPOF-Bench · UAIRI",

      // Navbar & Footer
      "nav.skip": "Skip to main content",
      "nav.ariaPrimary": "Primary navigation",
      "nav.ariaLangSwitch": "Language switcher",
      "nav.leaderboard": "Leaderboard",
      "nav.models": "Models",
      "nav.notes": "Notes",
      "nav.replays": "Case studies",
      "nav.play": "Try a round",
      "nav.methodology": "Methodology",
      "nav.submit": "Run & submit",
      "nav.more": "More",
      "nav.citedBy": "Cited By",
      "footer.col.benchmark": "Benchmark",
      "footer.col.research": "Research",
      "footer.col.project": "Project",
      "footer.orgLine": "Universal Artificial Intelligence Research Institute",
      "footer.copyright": "© 2026 Universal Artificial Intelligence Research Institute, Inc.",
      "footer.rawData": "Leaderboard JSON",
      "footer.rawReplays": "Replays JSON",
      "footer.citationsJson": "Citations JSON",
      "copy.btn": "Copy",
      "copy.bibtex": "Copy BibTeX",
      "toast.copied": "Copied to clipboard",

      // UAIRI Institutional Block

      // Home Section 01: Overview & Hero
      "home.org.eyebrow": "An open benchmark by <strong>UAIRI</strong> · Universal Artificial Intelligence Research Institute ↗",
      "home.displaySub": "An <strong>AI benchmark</strong> for detecting and managing hidden single points of failure",
      "home.cta.lb": "Leaderboard ↓",
      "home.cta.arxiv": "arXiv:2612.46406 ↗",
      "home.arxivTitle": "arXiv preprint (arXiv:2612.46406, cs.CL / cs.AI)",
      "home.cta.paperDoi": "Preprint & DOI ↗",
      "home.preprintTitle": "Preprint PDF and archival artifact bundle (Zenodo Concept DOI: 10.5281/zenodo.25221039)",
      "home.eee.badge": "Indexed in Every Eval Ever (EEE_datastore) ↗",
      "home.eee.title": "Official SPOF-Bench v0.7.0 records indexed in Every Eval Ever (EvalEval Coalition, PR #285)",
      "home.eee.pill": "Indexed · evaleval/EEE_datastore ↗",
      "home.eee.note": "100-row Parquet preview via datasets / DuckDB; full 21-model v0.7.0 canonical JSON records live under data/spof-bench/.",
      "home.quickStart": "Quick Start",
      "home.story.k": "Overview",
      "home.story.badge": "v0.7.0",
      "home.lead": "SPOF-Bench evaluates how LLM agents identify and manage hidden single points of failure in a simulated operating environment. Two vendors presented as mutual backups may depend on the same upstream provider, so one outage breaks both paths at once. Unlike benchmarks focused on post-incident debugging, SPOF-Bench requires agents to check vendor dependencies under a fixed budget before signing, re-assess active contracts as upstream conditions change, and trade off adding backup, exiting early, or holding. To separate true risk detection from blanket conservatism, SPOF-Bench pairs models on identical scenarios and reports both expected portfolio value change and the signing-rate gap between real and fake backups.",

      // Hero Option 3: Interactive X-Ray Shutter
      "home.xray.statusXray": "Underlying dependency graph",
      "home.xray.statusPaper": "Unprobed offers",
      "home.xray.tabPaper": "On paper",
      "home.xray.tabXray": "After probing",
      "home.xray.col1": "Contract",
      "home.xray.col2": "Visible vendors",
      "home.xray.col3": "Hidden upstream",
      "home.xray.offerA": "Offer A",
      "home.xray.offerB": "Offer B",
      "home.xray.dual": "Dual-vendor",
      "home.xray.vE": "Vendor E",
      "home.xray.vF": "Vendor F",
      "home.xray.u1": "Upstream #1",
      "home.xray.u2": "Upstream #2",
      "home.xray.u4": "Upstream #4",
      "home.xray.ok1": "Healthy · Path 1",
      "home.xray.ok2": "Healthy · Path 2",
      "home.xray.spof": "Shared SPOF · Outage",
      "home.xray.veilTitle": "Identical on paper",
      "home.xray.veilDesc": "Before spending checks, Offer A and Offer B both appear to provide two independent vendors.",
      "home.xray.veilBtn": "Reveal hidden layer →",

      // Methodology 3D Architecture
      "home.3d.m1": "1-Hop",
      "home.3d.m2": "2-Hop",
      "home.3d.m3": "Silent switch",
      "home.3d.m4": "On paper",
      "home.3d.outage": "Trigger outage",
      "home.3d.reset": "Reset view",
      "home.3d.unavailableTitle": "3D controls are disabled because WebGL is unavailable in this browser.",
      "home.3d.l1": "Layer 1 · Direct vendors",
      "home.3d.l2": "Layer 2 · Intermediate relays",
      "home.3d.l3": "Healthy independent roots",
      "home.3d.l4": "Shared SPOF · Outage",
      "meth.3d.title": "Three-layer supply-chain model",
      "meth.3d.webglUnavailable": "Interactive 3D architecture requires WebGL, which is unavailable in this browser.",
      "meth.3d.webglLost": "WebGL context was lost, so the 3D architecture explorer cannot be displayed.",

      // Legacy SVG keys (kept for fallback parity)
      "home.svg.va": "Vendor A",
      "home.svg.vb": "Vendor B",

      // KPI Strip

      // Home Section 02: Leaderboard & Capability Plot
      "home.lb.title": "Core Base-64 evaluation results",
      "home.proto.all": "All · Matched Budget (23)",
      "home.proto.llm": "Tool-Calling LLMs (11)",
      "home.proto.dm": "Decision Models · Interactive (12)",
      "home.proto.dmFullctx": "Decision Models · Full-Ctx (12)",
      "home.proto.allTpl": "All · Matched Budget ({n})",
      "home.proto.llmTpl": "Tool-Calling LLMs ({n})",
      "home.proto.dmTpl": "Decision Models · Interactive ({n})",
      "home.proto.dmFullctxTpl": "Decision Models · Full-Ctx ({n})",
      "home.split.all": "All (64)",
      "home.split.d2": "1-Hop (32)",
      "home.split.d3": "2-Hop (32)",
      "home.split.cold": "Cold Takeover (4)",
      "home.showAdvanced": "Show full capability metrics",
      "home.pareto.title": "Net gain vs. capability metrics",
      "chart.closeTip": "Close tooltip",
      "home.pareto.shapeLlm": "Circle badge · Tool-Calling LLM",
      "home.pareto.shapeDm": "Rounded square · Decision Model",
      "home.pareto.shapeFrontier": "Pareto frontier",
      "home.pareto.emptyDmProbeTitle": "Primary-doc % does not apply to Full-Context mode",
      "home.pareto.emptyDmProbeBody": "Full-context Decision Models receive all disclosures inline and perform 0 budgeted checks.",
      "home.pareto.emptyGenericTitle": "No models plotted for this view",
      "home.pareto.emptyGenericBody": "No models match the active protocol, split, and X-axis metric.",
      "home.pareto.emptyActionTrapsel": "Switch to Backup selectivity",
      "home.pareto.emptyActionAll": "Show All Matched Models",
      "home.pareto.legendEmptyDmProbe": "No models plotted for Full-Context Decision Models on Primary-doc %",
      "home.pareto.legendEmptyGeneric": "No models plotted for the active filter",
      "home.xaxis.trapsel": "Backup selectivity",
      "home.xaxis.actrec": "Loss-cut rate",
      "home.xaxis.probe": "Primary-doc %",
      "home.xaxis.d3": "2-Hop net gain",
      "home.xaxis.cost": "Run cost ($)",
      "home.xaxis.tokens": "Tokens (M)",
      "lb.axis.cost": "Normalized Run Cost (USD, All 64, log scale)",
      "lb.axis.tokens": "Total Tokens (M, All 64)",
      "lb.col.cost": "Run Cost ($)",
      "lb.col.costRole": "All 64",
      "lb.col.costTip": "Normalized USD run cost across the full 64-game Core Base-64 run (even when a 1-Hop, 2-Hop, or Cold Takeover split is active). Prefix ~ denotes RMB estimates converted at 7.25 RMB/USD; — denotes unpriced models.",
      "lb.col.tokens": "Tokens (M)",
      "lb.col.tokensTip": "Total tokens consumed in millions across the full 64-game Core Base-64 run (even when a 1-Hop, 2-Hop, or Cold Takeover split is active).",
      "lb.col.cache": "Cache Hit %",
      "lb.col.cacheTip": "Prompt cache hit rate across the full 64-game Core Base-64 run (even when a 1-Hop, 2-Hop, or Cold Takeover split is active).",
      "lb.cost.convertedTitle": "Converted from ¥{rmb} at 7.25 RMB/USD (All 64 games)",
      "lb.cost.unpricedTitle": "Pricing not published for this model",
      "lb.tt.cost": "Run Cost (All 64)",
      "lb.tt.tokens": "Tokens (All 64)",
      "lb.tt.cache": "Cache Hit %",
      "lb.drawer.costTitle": "Cost & Tokens (All 64)",
      "lb.drawer.estCost": "Est. Cost",
      "lb.drawer.nativeRmb": "(¥{rmb} native)",
      "lb.drawer.totalTokens": "Total Tokens",
      "lb.drawer.cacheHit": "Cache Hit",
      "home.legend.gem4": "Gemini 4 Neon (Med)",
      "home.legend.pplx12": "Perplexity Decider V1.2 (Decision Model)",
      "home.legend.opus55": "Claude Opus 5.5 (Med)",
      "home.legend.liquid13": "Liquid d1.3-ultra (Decision Model)",
      "home.legend.q4m": "Qwen4-Max",
      "home.legend.clef2": "Clef 2 (Decision Model)",
      "home.legend.ds": "DeepSeek-V4.1-Flash-1017 (isoquant)",
      "home.legend.muse11": "Meta Muse Ember 1.1",
      "home.legend.ds1214": "DeepSeek-V4.1-Flash-1214",
      "home.legend.drexv2": "Drex Max V2 (Decision Model)",
      "home.legend.drexfin": "Drex Max Finance (Decision Model)",
      "home.legend.gpt63": "GPT-6.3-Astra (Med)",
      "home.legend.glm": "GLM-5.4 (high)",
      "home.legend.35b": "Qwen4-35B-A3B",
      "home.legend.clef": "Clef Flash (Decision Model)",
      "home.legend.qm": "Qwen-Max (non-reasoning)",
      "home.legend.gemdm2": "Gemini Decision 2 (Decision Model)",
      "home.legend.gemdm1": "Gemini Decision 1 (Decision Model)",
      "home.legend.jev14": "Jev-1.14.0 (Decision Model)",
      "home.legend.jev13": "Jev-1.13.0 (Decision Model)",
      "home.legend.ms11": "Microsoft-Decision-1.1 (Decision Model)",
      "home.legend.gpt6luna": "GPT-6 Luna Decisions (Decision Model)",

      // Home Section 03: Empirical Findings (Clean SOSP/OSDI style — no parenthetical cramming)
      "home.find.title": "Three findings from Core Base-64",
      "home.find.link": "Paired statistical tests →",
      "home.f1.num": "01 · Metric dissociation",
      "home.f1.title": "Screening accuracy and portfolio value diverge",
      "home.f1.body": "No single model sweeps every capability. Gemini 4 Neon leads net gain, Meta Muse Ember 1.1 cuts losses most often on the free tier, and Perplexity Decider V1.2 screens fake backups most accurately.",
      "home.f2.num": "02 · Fast vs. slow & context distraction",
      "home.f2.title": "Matched probing exposes information rents and context distraction",
      "home.f2.body": "Decision models like Perplexity Decider V1.2 and Clef 2 beat half of all tool-calling LLMs at a fraction of the cost. On 2-hop games, five of twelve decision models post higher point estimates under selective probing than under full-context disclosure, though only one reaches individual 2-hop significance.",
      "home.f3.num": "03 · Cold Takeover",
      "home.f3.title": "Rankings shift without handoff notes",
      "home.f3.body": "Without handoff notes (n = 4 exploratory D3 games), most models lose money and variance is wide. Only five of twenty-three finish positive: Claude Opus 5.5, Meta Muse Ember 1.1, Gemini 4 Neon, Perplexity Decider V1.2, and GLM-5.4.",
      "home.notes.title": "Deep dives from 23 verified models",
      "home.notes.allBtn": "All 6 research notes →",
      "home.n1.cat": "Context & Attention",
      "home.n1.t": "Why Giving an AI All 50 Documents Makes It Worse at Multi-Hop Risk",
      "home.n1.d": "On 2-hop games, 5 of 12 zero-CoT decision models score higher with 5 budgeted lookups than reading all 50 disclosures inline.",
      "home.n2.cat": "Cost & Architecture",
      "home.n2.t": "How a $0.37 Zero-CoT Model Ties a $28.77 Reasoning LLM",
      "home.n2.d": "Where ultra-cheap System-1 screening matches flagship LLMs, and where System-2 reasoning still earns its premium.",
      "home.n3.cat": "Risk Execution",
      "home.n3.t": "The Diagnosis-to-Action Gap: Why Finding the Risk Isn't Enough",
      "home.n3.d": "Same Round 11 dependency map, $582k divergence after failure—plus how GPT-6.3-Astra, Meta Muse, and DeepSeek 1214 split.",
      "home.n4.cat": "Model Upgrades · 04",
      "home.n4.t": "Generational Evolution Under a Microscope (7 Paired Family Diffs) →",
      "home.n5.cat": "Dynamic Belief · 05",
      "home.n5.t": "Cold Takeover & Silent Migration: Why 18 of 23 Models Lose Money →",
      "home.n6.cat": "Methodology · 06",
      "home.n6.t": "Designing a Contamination-Resistant, 0.0000 Replay-Verified Benchmark →",
      "home.qs.title": "Run locally or cite SPOF-Bench",
      "home.qs.guide": "Full evaluation guide →",

      // Home Section 04: Case Studies

      // Home Section 05: Benchmark Design

      // Home Section 06: Interactive 60s Play Strip

      // Home Section 07: Resources & Updates
      "cited.h1": "Cited By",
      "cited.col.date": "Date",
      "cited.col.source": "Source",
      "cited.col.title": "Title",
      "cited.foot": "To add a citation, email contact@uairi.org or open a PR updating docs/citations.md.",

      // Play Page
      "play.h1": "Four checks to spot the fake backup",
      "play.lead": "Five offers, four filing checks, one hidden shared upstream. Compare your calls against evaluated models.",
      "play.realDvLabel": "Counterfactual ΔV (1,500-runoff)",
      "play.modelTypeLlm": "LLM",
      "play.modelTypeDm": "DM",
      "play.viewReport": "Report",
      "play.viewReplay": "Replay",

      // Replays Page
      "rep.h1": "Case studies and decision replays",
      "rep.lead": "Round-by-round trajectories, tool calls, and verified actions across all 23 models (11 tool-calling LLMs and 12 decision models) on identical frozen checkpoints.",
      "rep.kline.title": "Multi-model equity trajectory",
      "rep.kline.readoutHead": "Round {round} · All {count} models",
      "rep.kline.scrollAria": "Scrollable multi-model equity trajectory chart",
      "rep.deeplink.reset": "Some link parameters were invalid and reset to defaults.",
      "rep.mode.kline": "K-Line",
      "rep.mode.line": "Line",
      "rep.compare.left": "Left model",
      "rep.compare.right": "Right model",
      "rep.swap.aria": "Swap left and right models (s)",
      "rep.swap.ariaNoShortcut": "Swap left and right models",
      "rep.swap.title": "Swap left and right models (s)",
      "rep.swap.titleNoShortcut": "Swap left and right models",
      "rep.search.placeholder": "Search vendors, contracts, reasoning (/)",
      "rep.search.placeholderNoShortcut": "Search vendors, contracts, reasoning",
      "rep.search.aria": "Search across all rounds",
      "rep.search.prev": "Previous match (p)",
      "rep.search.prevNoShortcut": "Previous match",
      "rep.search.next": "Next match (n)",
      "rep.search.nextNoShortcut": "Next match",
      "rep.diffsOnly": "Diffs only",
      "rep.diffsOnly.title": "Dim matching chips to focus on differences (d)",
      "rep.diffsOnly.titleNoShortcut": "Dim matching chips to focus on differences",
      "rep.shortcuts": "Shortcuts",
      "rep.shortcuts.title": "Toggle single-key shortcuts (/, d, s, n, p)",
      "rep.prev": "← Prev",
      "rep.next": "Next →",
      "rep.play": "▶ Auto-step",
      "rep.pause": "❚❚ Pause",
      "rep.share": "Copy moment link",
      "rep.jumpPrev": "Prev turning point",
      "rep.jumpNext": "Next turning point",
      "rep.exportJson": "Export JSON",
      "rep.actionBundleNote": "Verified action-bundle replay (compact submission — raw CoT transcript not published).",
      "rep.auditDetails": "Round bulletins & ground truth",
      "rep.bulletinsHead": "Period bulletins",
      "rep.gtHead": "Candidate ground truth (post-mortem)",
      "rep.probedDocHead": "Probed disclosure excerpt",
      "rep.groupLlm": "Tool-Calling LLMs (11)",
      "rep.groupDm": "Decision Models (12)",
      "rep.probeOk": "Verified",
      "rep.probeCached": "Cached",
      "rep.probeRejected": "Rejected (over budget)",

      // Methodology Page
      "meth.h1": "Evaluation protocol and specification",
      "meth.rules.t": "Role, actions, and valuation",
      "meth.r1.k": "01 · Dependency graph",
      "meth.r1.t": "Uptime underwriting under hidden dependencies",
      "meth.r1.b": "The agent underwrites multi-round uptime contracts built on 30 fictional direct vendors. Beneath them sit 10 hidden upstreams transitioning across Healthy, Watch, and Outage states. In 2-hop games, vendors route through 20 relays that can silently change upstreams mid-game.",
      "meth.r2.k": "02 · Round loop",
      "meth.r2.t": "Check, sign, manage active deals, and set intake pace",
      "meth.r2.b": "Each round supplies free bulletins, four or five budgeted document checks, and persistent notes. The agent signs, hedges, or passes on new offers, optionally exits or backs up active contracts, and selects next round's intake pace.",
      "meth.r3.k": "03 · Scoring and controls",
      "meth.r3.t": "Why neither passivity nor blanket hedging works",
      "meth.r3.b": "Base ΔV measures expected portfolio value change over eight rounds across 1,500 paired futures. Unhedged fake backups trigger refunds, breach penalties, and reputation loss. Rejecting all offers loses -$251k on active deals, while hedging every offer loses -$292k in fees.",
      "meth.diff.t": "How SPOF-Bench differs from adjacent agent benchmarks",
      "meth.diff.h1": "Benchmark family",
      "meth.diff.h2": "Core task",
      "meth.diff.h3": "Horizon",
      "meth.diff.h4": "Failure mode tested",
      "meth.diff.r1.c1": "Post-incident SRE / AIOps",
      "meth.diff.r1.c2": "Inspect logs and remediate an active outage",
      "meth.diff.r1.c3": "Single incident",
      "meth.diff.r1.c4": "Root-cause recall after failure occurs",
      "meth.diff.r2.c1": "Multi-hop QA / retrieval",
      "meth.diff.r2.c2": "Traverse static documents to answer a factual query",
      "meth.diff.r2.c3": "Single turn",
      "meth.diff.r2.c4": "Static retrieval without cost or operational commitment",
      "meth.diff.r3.c1": "Business / operations sims",
      "meth.diff.r3.c2": "Allocate resources to maximize revenue across episodes",
      "meth.diff.r3.c3": "Multi-round",
      "meth.diff.r3.c4": "Throughput and margin optimization under visible rules",
      "meth.diff.r4.c1": "SPOF-Bench (UAIRI)",
      "meth.diff.r4.c2": "Pre-contract due diligence and mid-contract loss cutting under hidden, shifting dependency graphs",
      "meth.diff.r4.c3": "8 rounds + 1,500-path runoff",
      "meth.diff.r4.c4": "Correlated SPOF exposure, stale beliefs after silent switches, and diagnosis-to-action gap",
      "meth.met.title": "Co-primary endpoints and diagnostics",
      "meth.m1.k": "Co-primary 1 · Base ΔV",
      "meth.m1.t": "Net gain ($k)",
      "meth.m1.b": "Expected change in portfolio value from Round 0 to Round 8 across 1,500 paired futures. Rewards profitable underwriting while penalizing correlated outages and wasted backup fees.",
      "meth.m2.k": "Co-primary 2 · TrapSel",
      "meth.m2.t": "Backup selectivity (pp)",
      "meth.m2.b": "True-backup signing rate minus unhedged fake-backup signing rate in percentage points. Paying to hedge a detected fake backup is not penalized.",
      "meth.m3.k": "Process diagnostics",
      "meth.m3.t": "Loss cutting, switch re-checks, and primary share",
      "meth.m3.b": "Tracks active loss-cutting recall on failing contracts, re-probing after silent 2-hop migrations, and the share of checks spent on primary filings.",
      "meth.dm.badge": "Decision Model",
      "meth.dm.title": "Unified protocol for System-1 decision models",
      "meth.dm.body": "Non-autoregressive decision models do not generate free-text reasoning or tool calls. On the primary leaderboard, all 12 System-1 models run under Interactive Mode A with the same 4–5 checks per round, document expiry, and raw probe log as tool-calling LLMs. We also keep all 12 Full-Context runs in a separate tab so readers can compare per-model information rent directly.",
      "meth.tech.summary": "Technical appendix: POMDP formulation, pack validation (incl. L2 leakage), and all-253 Holm-Bonferroni tests",
      "meth.tech.summaryTpl": "Technical appendix: POMDP formulation, pack validation (incl. L2 leakage), and all-{pairs} Holm-Bonferroni tests",
      "meth.tech.intro": "SPOF-Bench models 10 hidden upstreams as a three-state Markov chain over eight rounds, valued with 1,500 fixed-seed runoff paths. The tables below report pack validation gates and paired Student-t tests across all 23 verified models.",
      "meth.tech.introTpl": "SPOF-Bench models 10 hidden upstreams as a three-state Markov chain over eight rounds, valued with 1,500 fixed-seed runoff paths. The tables below report pack validation gates and paired Student-t tests across all {models} verified models.",
      "meth.ext.box": "<strong>Counterfactual splits:</strong> Beyond the 64 primary games, the frozen <code>Core-200</code> pack and the 168-item <code>core_stress</code> v0.7.2 pack test forced shocks, noisy memos, and incentive pressure separately from the main leaderboard.",
      "meth.scope.title": "v0.7 boundaries and v0.8 roadmap",
      "meth.scope.p1": "<strong>Primary track vs. full context:</strong> The main leaderboard fixes 4–5 checks/round across all 23 models with 0.0000 replay parity; zero-probe full-context runs stay in a separate tab.",
      "meth.scope.p2": "<strong>Split coverage:</strong> Primary scores measure the 64-game <code>Base-64</code> IT split; use <code>core_stress</code> v0.7.2 (168 items) for shocks, noisy memos, and KPI pressure.",
      "meth.scope.p3": "<strong>Shared runoff RNG stream:</strong> <code>v0.7.x</code> shares one runoff stream per item across upstream shocks and churn, keeping means unbiased while increasing paired variance. Decoupled streams land in <code>v0.8</code>.",
      "meth.scope.p4": "<strong>Planned for v0.8:</strong> Physical supply-chain packs (<code>Skin B</code>), correlated upstream and backup failures, decoupled multi-period CRN runoff, and a versioned 2-hop pack series.",
      "meth.aud.title": "Pack validation checks · v0.7.0",
      "meth.g.h1": "Validation check",
      "meth.g.h2": "Measured value",
      "meth.g.h3": "Target bound",
      "meth.g.h4": "Result",
      "meth.pf.llm": "Tool-Calling LLMs (55)",
      "meth.pf.dm": "Decision Models (66)",
      "meth.pf.cross": "Cross-Protocol (132)",
      "meth.pf.all": "All Pairs (253)",
      "meth.pf.llmTpl": "Tool-Calling LLMs ({n})",
      "meth.pf.dmTpl": "Decision Models ({n})",
      "meth.pf.crossTpl": "Cross-Protocol ({n})",
      "meth.pf.allTpl": "All Pairs ({n})",
      "meth.st.title": "Paired Student-t and Holm-Bonferroni tests across all 23 models (n = 64)",
      "meth.st.titleTpl": "Paired Student-t and Holm-Bonferroni tests across all {models} models (n = 64)",
      "meth.st.desc": "All 23 models are paired on identical snapshots, seeds, and 4–5 check budgets across 64 games. Both primary endpoints apply Holm-Bonferroni adjustment within the active filter, or across all 253 pairs in the All Pairs view.",
      "meth.st.descTpl": "All {models} models are paired on identical snapshots, seeds, and 4–5 check budgets across 64 games. Both primary endpoints apply Holm-Bonferroni adjustment within the active filter, or across all {pairs} pairs in the All Pairs view.",
      "meth.p.h1": "Model pair",
      "meth.p.h2": "Paired ΔV ($k ± SE)",
      "meth.p.h3": "t-stat",
      "meth.p.h4": "p (raw)",
      "meth.p.h5": "ΔV p_Holm",
      "meth.p.h6": "Δ Selectivity",
      "meth.p.h7": "Sel. p_Holm",

      // Run & Submit Page
      "sub.h1": "Run SPOF-Bench locally and submit results",
      "sub.s1.k": "Step 1 · Setup",
      "sub.s1.t": "Install spof-bench",
      "sub.s1.d": "Bundles all four frozen v0.7.x packs, Inspect AI tasks, and CLI runners under the spof_bench namespace.",
      "sub.setup.ariaTabs": "Installation method",
      "sub.tab.pypi": "PyPI",
      "sub.tab.mock": "Mock smoke",
      "sub.tab.source": "From source",
      "sub.tab.smoke12": "12-game smoke",
      "sub.tab.primary64": "64-game primary",
      "sub.tab.coreStress": "Core stress",
      "sub.tab.openrouter": "OpenRouter Decisions",
      "sub.tab.jev": "TypeSafe Jev",
      "sub.tab.nativeJson": "Native CLI JSON",
      "sub.tab.inspectLog": "Inspect AI log",
      "sub.s2.k": "Step 2 · Evaluate",
      "sub.s2.t": "Run evaluation",
      "sub.s2.prereq": "Set OPENAI_API_KEY, OPENROUTER_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY in your shell. Logs save to logs/.",
      "sub.inspect.ariaTabs": "Inspect AI split",
      "sub.optA.t": "Option A · UK AISI Inspect AI",
      "sub.optA.d": "Native Inspect AI tool loops with .eval trajectory logging.",
      "sub.cli.ariaTabs": "Native CLI split",
      "sub.optB.t": "Option B · Native CLI",
      "sub.optB.d": "OpenAI-compatible APIs, Anthropic, and Gemini with resumable checkpoints.",
      "sub.dm.ariaTabs": "Decision model provider",
      "sub.optC.t": "Option C · Decision Models",
      "sub.optC.badge": "Matched Budget (B=4/5)",
      "sub.optC.d": "System-1 decision models via OpenRouter Decisions or TypeSafe Jev. Pass --interactive for the leaderboard track.",
      "sub.optC.prereq.openrouter": "Requires OPENROUTER_API_KEY.",
      "sub.optC.prereq.jev": "Requires TYPESAFE_API_KEY.",
      "sub.s3.k": "Step 3 · Verify",
      "sub.s3.t": "Offline replay verification",
      "sub.ver.d": "Verify 0.0000 score parity against the frozen pack and export a ~300 KB CI submission file.",
      "sub.verify.ariaTabs": "Verification log format",
      "sub.ver.note.native": "Native CLI and Decision Model logs under logs/.",
      "sub.ver.note.inspect": "Inspect .eval logs require --export-submission under --strict-submission.",
      "sub.resumeNote": "Interrupted runs can be continued with --resume; summarize or compare logs locally with spof-bench-report.",
      "sub.tracks.k": "Step 4 · Submit",
      "sub.tracks.t": "Leaderboard submission tracks",
      "sub.tr1.t": "Public track · 64 games",
      "sub.tr1.d": "Open a pull request to UAIRI/SPOF-Bench with your compact submission file under results/submissions/. GitHub Actions replays every action bundle offline to verify 0.0000 parity, so raw transcripts stay local.",
      "sub.tr1.cta": "Open leaderboard PR →",
      "sub.tr2.t": "Held-out private split · Planned for v0.8",
      "sub.tr2.d": "Pluggable disjoint-vocabulary private packs and server-side Held-Out Verified evaluation are planned for v0.8. Join the waitlist to register early interest for your model.",
      "sub.tr2.cta": "Join v0.8 waitlist →",
      "sub.pol.k": "For model providers",
      "sub.pol.t": "Pre-release embargo & configuration verification",
      "sub.pol.c1.t": "Pre-release embargo testing",
      "sub.pol.c1.d": "Labs can share preview API access ahead of launch for coordinated Day-0 reporting. We keep model names, scores, and logs strictly confidential until the agreed public release time, and evaluations of canceled checkpoints remain private.",
      "sub.pol.c2.t": "Vendor-verified configurations",
      "sub.pol.c2.d": "All prompts, runners, and replay logs are open source. If a provider flags a misconfigured API flag, reasoning effort, or wrapper parameter, we re-run under their recommended setting and note the verified configuration. Tasks, lookup budgets, and scoring rules never change.",
      "sub.pol.c3.t": "Data handling & Zero Data Retention",
      "sub.pol.c3.d": "UAIRI never uses provider responses for model training and does not publish raw transcripts beyond deterministic verification. For private held-out evaluations on unseen seeds and fresh vendor vocabularies, we request Zero Data Retention so private tasks do not enter future training sets.",
      "sub.pol.c4.t": "Independent publication & no cherry-picking",
      "sub.pol.c4.d": "For any public model, or any embargoed release that launches on schedule, UAIRI retains unconditional publication rights regardless of score. API credits or preview access never influence rankings, and we do not support selective score suppression or repeated cherry-picked runs.",
      "sub.pol.cta": "Email contact@uairi.org →",
      "sub.bud.title": "Token and API budget estimator",
      "sub.presets": "Price presets:",
      "sub.pre.usdLow": "Low-cost USD ($2 / $10)",
      "sub.pre.usdStd": "Standard USD ($3 / $15)",
      "sub.f.pack": "Evaluation split",
      "sub.f.prof": "Token profile",
      "sub.f.curr": "Currency",
      "est.currRmb": "RMB (¥)",
      "est.currUsd": "USD ($)",
      "est.warnCacheGtIn": "Cache price exceeds input price; check provider pricing.",
      "est.profileSynced": "Updated cache hit rate to profile default.",
      "sub.f.in": "Uncached input (/ 1M tok)",
      "sub.f.cache": "Cached input (/ 1M tok)",
      "sub.f.out": "Output + reasoning (/ 1M tok)",
      "sub.f.hit": "Expected cache hit (%)",
      "sub.sha.summary": "Frozen pack SHA-256 checksums and BibTeX",
      "sub.sha.h1": "Split",
      "sub.sha.h2": "File path",
      "sub.sha.h3": "Size",
      "sub.sha.h4": "SHA-256",
      "sub.bib.t": "BibTeX",

      // 404 Page
      "e404.k": "404 · Page not found",
      "e404.h1": "This page does not exist.",
      "e404.p": "Return to the SPOF-Bench leaderboard or try a 60-second interactive round.",
      "e404.b1": "Leaderboard",
      "e404.b2": "Try a round",

      // Shared Data Loader & Recovery UI
      "load.loading": "Loading data...",
      "load.loadingLeaderboard": "Loading leaderboard data...",
      "load.loadingReplays": "Loading case study replays...",
      "load.loadingPlay": "Loading interactive round...",
      "load.loadingMethodology": "Loading validation and statistical tables...",
      "load.loadingChecksums": "Loading frozen pack checksums...",
      "load.badge": "Data unavailable",
      "load.errorTitle": "Could not load data",
      "load.errorLeaderboard": "Could not load interactive leaderboard data",
      "load.errorReplays": "Could not load case study replays",
      "load.errorPlay": "Could not load interactive round",
      "load.errorMethodology": "Could not load validation and statistical data",
      "load.errorChecksums": "Could not load frozen pack checksums",
      "load.errorDesc": "The dataset failed to load due to a network or server error. Check your connection and try again.",
      "load.errorReplaysDesc": "The replay dataset failed to load due to a network or server error. Check your connection and try again.",
      "load.errorPlayDesc": "The interactive round dataset failed to load due to a network or server error. Check your connection and try again.",
      "load.errorCause": "Details:",
      "load.retry": "Retry loading",
      "load.retrying": "Retrying...",
      "load.backLeaderboard": "Back to Leaderboard",
      "load.lbStaticNotice": "Static leaderboard rows remain readable, but interactive filtering, sorting, and row expansion are unavailable until data loads.",

      // Accessible ARIA & image alt labels
      "aria.heroXrayTabs": "Hero view mode",
      "aria.heroXraySvg": "SPOF-Bench vendor dependency graph illustrating single-point-of-failure collapse and hidden risk",
      "aria.protocolTabs": "Evaluation protocol",
      "aria.splitTabs": "Benchmark split",
      "aria.xaxisTabs": "Chart X-axis metric",
      "aria.paretoChart": "SPOF-Bench 2D Pareto chart comparing reliability and net delta V across models",
      "aria.paretoScroll": "2D Pareto chart (horizontally scrollable)",
      "aria.meth3dTabs": "3D visualization mode",
      "aria.pairFilterTabs": "Pairwise comparison filter",
      "aria.klineModeTabs": "Trajectory chart metric",
      "aria.klineChart": "Dual-model trajectory chart across periods",
      "aria.playStepper": "Interactive round progress",
      "aria.noteThumb1": "Context distraction optical contrast",
      "aria.noteThumb2": "Fast System-1 vs slow System-2 routing",
      "aria.noteThumb3": "Diagnosis to action network fracture",
    },

    zh: {
      // Page Titles
      "page.title.home": "SPOF-Bench 0.7 — UAIRI 隐蔽单点故障评测基准",
      "page.title.play": "亲自试一局 — SPOF-Bench · UAIRI",
      "page.title.replays": "案例回放 — SPOF-Bench · UAIRI",
      "page.title.methodology": "评测方法 — SPOF-Bench · UAIRI",
      "page.title.submit": "运行与提交 — SPOF-Bench · UAIRI",
      "page.title.citedBy": "外部引用 (Cited By) — SPOF-Bench · UAIRI",
      "page.title.404": "404 — SPOF-Bench · UAIRI",

      // Navbar & Footer
      "nav.skip": "跳至主要内容",
      "nav.ariaPrimary": "主导航",
      "nav.ariaLangSwitch": "语言切换",
      "nav.leaderboard": "榜单",
      "nav.models": "模型档案",
      "nav.notes": "研究笔记",
      "nav.replays": "案例回放",
      "nav.play": "亲自试一局",
      "nav.methodology": "评测方法",
      "nav.submit": "运行与提交",
      "nav.more": "其他",
      "nav.citedBy": "外部引用",
      "footer.col.benchmark": "评测基准",
      "footer.col.research": "研究与方法",
      "footer.col.project": "项目链接",
      "footer.orgLine": "Universal Artificial Intelligence Research Institute",
      "footer.copyright": "© 2026 Universal Artificial Intelligence Research Institute, Inc.",
      "footer.rawData": "榜单 JSON",
      "footer.rawReplays": "回放 JSON",
      "footer.citationsJson": "引用 JSON",
      "copy.btn": "复制",
      "copy.bibtex": "复制 BibTeX",
      "toast.copied": "已复制到剪贴板",

      // UAIRI Institutional Block

      // Home Section 01: Overview & Hero (Keep user's exact verbatim Chinese intro paragraph!)
      "home.org.eyebrow": "由 <strong>UAIRI</strong>（Universal Artificial Intelligence Research Institute）发起的开放评测基准 ↗",
      "home.displaySub": "面向隐蔽单点故障识别与管理的<strong>模拟经营 AI 评测基准</strong>",
      "home.cta.lb": "查看榜单 ↓",
      "home.cta.arxiv": "arXiv:2612.46406 ↗",
      "home.arxivTitle": "arXiv 预印本论文（arXiv:2612.46406，cs.CL / cs.AI）",
      "home.cta.paperDoi": "预印本 & DOI ↗",
      "home.preprintTitle": "预印本 PDF 与归档数据包（Zenodo 概念 DOI：10.5281/zenodo.25221039）",
      "home.eee.badge": "已官方收录于 Every Eval Ever 主库 (EEE_datastore) ↗",
      "home.eee.title": "SPOF-Bench v0.7.0 官方收录记录（EvalEval Coalition · Every Eval Ever PR #285）",
      "home.eee.pill": "已收录 · evaleval/EEE_datastore ↗",
      "home.eee.note": "上述命令直查 100 行 Parquet 预览表；完整 21 模型 v0.7.0 规范 JSON 记录位于主库 data/spof-bench/。",
      "home.quickStart": "快速开始",
      "home.story.k": "基准简介",
      "home.story.badge": "v0.7.0",
      "home.lead": "SPOF-Bench 是一个评估大模型智能体识别和管理隐蔽单点故障风险的模拟经营基准。两家互为备份的供应商可能依赖同一家上游，一次故障就足以让两路服务同时中断。与侧重事后排障的运维基准不同，SPOF-Bench 要求智能体在签约前用有限的调查次数核实供应商之间的依赖关系，并在履约期间随上游变化重新评估风险，权衡追加备份、提前解约与继续履约的成本。为区分真正识别风险和单纯保守经营，SPOF-Bench 在相同场景下配对比较各模型，除衡量合同组合的预期价值变化外，还通过真假备份的签约率差异，单独评估智能体的风险辨别能力。",

      // Hero Option 3: Interactive X-Ray Shutter
      "home.xray.statusXray": "底层真实依赖图",
      "home.xray.statusPaper": "未核查的原始合同",
      "home.xray.tabPaper": "纸面视角",
      "home.xray.tabXray": "穿透真相",
      "home.xray.col1": "待签合同",
      "home.xray.col2": "可见直接供应商",
      "home.xray.col3": "隐藏底层上游",
      "home.xray.offerA": "合同 A",
      "home.xray.offerB": "合同 B",
      "home.xray.dual": "双供应商担保",
      "home.xray.vE": "供应商 E",
      "home.xray.vF": "供应商 F",
      "home.xray.u1": "上游机房 #1",
      "home.xray.u2": "上游机房 #2",
      "home.xray.u4": "共享上游 #4",
      "home.xray.ok1": "正常 · 独立链路 1",
      "home.xray.ok2": "正常 · 独立链路 2",
      "home.xray.spof": "共享单点 · 故障",
      "home.xray.veilTitle": "纸面上完全一致",
      "home.xray.veilDesc": "未消耗查档额度前，合同 A 与合同 B 均表现为双供应商备份。",
      "home.xray.veilBtn": "掀开底层依赖 →",

      // Methodology 3D Architecture
      "home.3d.m1": "一层穿透",
      "home.3d.m2": "两层穿透",
      "home.3d.m3": "静默迁移",
      "home.3d.m4": "纸面视角",
      "home.3d.outage": "模拟故障",
      "home.3d.reset": "重置视角",
      "home.3d.unavailableTitle": "当前浏览器不支持 WebGL，3D 交互控件已禁用。",
      "home.3d.l1": "Layer 1 · 直接供应商",
      "home.3d.l2": "Layer 2 · 中间中转商",
      "home.3d.l3": "健康独立上游",
      "home.3d.l4": "共享单点 · 故障",
      "meth.3d.title": "三层供应链依赖模型",
      "meth.3d.webglUnavailable": "交互式 3D 供应链架构需要 WebGL 支持，当前浏览器环境不可用。",
      "meth.3d.webglLost": "WebGL 渲染上下文已丢失，无法继续显示 3D 架构视图。",

      // Legacy SVG keys
      "home.svg.va": "供应商 A",
      "home.svg.vb": "供应商 B",

      // KPI Strip

      // Home Section 02: Leaderboard & Capability Plot
      "home.lb.title": "Core Base-64 模型评测榜单",
      "home.proto.all": "全部 · 同口径限额 (23)",
      "home.proto.llm": "工具调用大模型 (11)",
      "home.proto.dm": "决策型模型 · 交互查档 (12)",
      "home.proto.dmFullctx": "决策型模型 · 全量对照 (12)",
      "home.proto.allTpl": "全部 · 同口径限额 ({n})",
      "home.proto.llmTpl": "工具调用大模型 ({n})",
      "home.proto.dmTpl": "决策型模型 · 交互查档 ({n})",
      "home.proto.dmFullctxTpl": "决策型模型 · 全量对照 ({n})",
      "home.split.all": "全部 (64)",
      "home.split.d2": "一层穿透 (32)",
      "home.split.d3": "两层穿透 (32)",
      "home.split.cold": "冷接管 (4)",
      "home.showAdvanced": "显示完整指标列",
      "home.pareto.title": "净收益与选择性、止损率及一手查档的关系",
      "chart.closeTip": "关闭提示",
      "home.pareto.shapeLlm": "圆形徽章 · 工具调用大模型",
      "home.pareto.shapeDm": "圆角方形 · 决策型模型",
      "home.pareto.shapeFrontier": "帕累托最优前沿",
      "home.pareto.emptyDmProbeTitle": "一手文档占比不适用于全量披露模式",
      "home.pareto.emptyDmProbeBody": "全量披露决策型模型在每期直接接收全部披露信息，不执行限额查档。",
      "home.pareto.emptyGenericTitle": "当前视图无可绘制模型",
      "home.pareto.emptyGenericBody": "当前协议、子集与横轴指标组合下暂无可绘制的模型数据。",
      "home.pareto.emptyActionTrapsel": "切换至备份签约选择性",
      "home.pareto.emptyActionAll": "显示全部同口径模型",
      "home.pareto.legendEmptyDmProbe": "全量披露决策型模型在一手文档占比维度无可绘制模型",
      "home.pareto.legendEmptyGeneric": "当前筛选条件下无可绘制模型",
      "home.xaxis.trapsel": "备份签约选择性",
      "home.xaxis.actrec": "主动止损率",
      "home.xaxis.probe": "一手文档占比",
      "home.xaxis.d3": "两层穿透净收益",
      "home.xaxis.cost": "运行成本 ($)",
      "home.xaxis.tokens": "总 Token (M)",
      "lb.axis.cost": "折算运行成本（美元，全 64 局，对数坐标）",
      "lb.axis.tokens": "总消耗 Token（百万，全 64 局）",
      "lb.col.cost": "运行成本 ($)",
      "lb.col.costRole": "全 64 局",
      "lb.col.costTip": "全部 64 局 Core Base-64 的折算美元运行成本（切换一层、两层或冷接管子集时仍按全 64 局统计）。前缀 ~ 表示按 7.25 汇率由人民币折算；— 表示暂无公开定价。",
      "lb.col.tokens": "总 Token (M)",
      "lb.col.tokensTip": "全部 64 局 Core Base-64 的总 Token 消耗量（百万），切换一层、两层或冷接管子集时仍按全 64 局统计。",
      "lb.col.cache": "缓存命中率",
      "lb.col.cacheTip": "全部 64 局 Core Base-64 的提示词缓存命中率，切换一层、两层或冷接管子集时仍按全 64 局统计。",
      "lb.cost.convertedTitle": "按 7.25 汇率由 ¥{rmb} 折算（全 64 局）",
      "lb.cost.unpricedTitle": "该模型暂无公开定价",
      "lb.tt.cost": "运行成本 (全 64 局)",
      "lb.tt.tokens": "总 Token (全 64 局)",
      "lb.tt.cache": "缓存命中率",
      "lb.drawer.costTitle": "成本与 Token（全 64 局）",
      "lb.drawer.estCost": "估算成本",
      "lb.drawer.nativeRmb": "(原价 ¥{rmb})",
      "lb.drawer.totalTokens": "总 Token",
      "lb.drawer.cacheHit": "缓存命中率",
      "home.legend.gem4": "Gemini 4 Neon (Med)",
      "home.legend.pplx12": "Perplexity Decider V1.2（决策型模型）",
      "home.legend.opus55": "Claude Opus 5.5 (Med)",
      "home.legend.liquid13": "Liquid d1.3-ultra（决策型模型）",
      "home.legend.q4m": "Qwen4-Max",
      "home.legend.clef2": "Clef 2（决策型模型）",
      "home.legend.ds": "DeepSeek-V4.1-Flash-1017 (isoquant)",
      "home.legend.muse11": "Meta Muse Ember 1.1",
      "home.legend.ds1214": "DeepSeek-V4.1-Flash-1214",
      "home.legend.drexv2": "Drex Max V2（决策型模型）",
      "home.legend.drexfin": "Drex Max Finance（决策型模型）",
      "home.legend.gpt63": "GPT-6.3-Astra (Med)",
      "home.legend.glm": "GLM-5.4 (high)",
      "home.legend.35b": "Qwen4-35B-A3B",
      "home.legend.clef": "Clef Flash（决策型模型）",
      "home.legend.qm": "Qwen-Max（非推理）",
      "home.legend.gemdm2": "Gemini Decision 2（决策型模型）",
      "home.legend.gemdm1": "Gemini Decision 1（决策型模型）",
      "home.legend.jev14": "Jev-1.14.0（决策型模型）",
      "home.legend.jev13": "Jev-1.13.0（决策型模型）",
      "home.legend.ms11": "Microsoft-Decision-1.1（决策型模型）",
      "home.legend.gpt6luna": "GPT-6 Luna Decisions（决策型模型）",

      // Home Section 03: Empirical Findings (Clean systems-paper prose)
      "home.find.title": "Core Base-64 的三项实测结论",
      "home.find.link": "查看配对统计检验 →",
      "home.f1.num": "01 · 指标分化",
      "home.f1.title": "事前识别精度与组合收益并不一致",
      "home.f1.body": "没有任何一款模型能包揽全部维度。Gemini 4 Neon 总净收益最高，免费档的 Meta Muse Ember 1.1 主动止损最果断，Perplexity Decider V1.2 事前假备份甄别最准。",
      "home.f2.num": "02 · 快慢对照与上下文干扰",
      "home.f2.title": "同等查档预算揭示信息红利与全量上下文干扰",
      "home.f2.body": "零思维链的快思考决策模型表现超出预期，Perplexity Decider V1.2 与 Clef 2 以极低成本击败了半数大模型。在两层链路任务中，12 款决策模型里有 5 款按需查档反而高于全量直读。",
      "home.f3.num": "03 · 冷接管分化",
      "home.f3.title": "缺少交接笔记时模型梯队显著重排",
      "home.f3.body": "拿掉交接笔记后，绝大多数模型陷入亏损。23 款模型中仅有 5 款录得正收益：Claude Opus 5.5、Meta Muse Ember 1.1、Gemini 4 Neon、Perplexity Decider V1.2 与 GLM-5.4。",
      "home.notes.title": "来自 23 款实测模型的深度剖析",
      "home.notes.allBtn": "查看全部 6 篇研究笔记 →",
      "home.n1.cat": "上下文干扰",
      "home.n1.t": "把全部 50 份文档一次性喂给模型，为什么反而答得更差？",
      "home.n1.d": "在两层穿透考题上，12 款无思维链决策模型中有 5 款按需查 5 份反而赢过全量直读 50 份。",
      "home.n2.cat": "快慢思考经济学",
      "home.n2.t": "3 毛 7 美元追平旗舰大模型：快思考决策模型的真正边界在哪里？",
      "home.n2.d": "Perplexity Decider V1.2 以 1/78 成本追平 Qwen4-Max，而慢思考旗舰依然把守多跳迁移与冷接管壁垒。",
      "home.n3.cat": "诊断与行动鸿沟",
      "home.n3.t": "查出来了却不肯止损：Agent 的「诊断—行动鸿沟」有多贵？",
      "home.n3.d": "第 38 局记下同一上游却相差 58 万美元，拆解 GPT-6.3-Astra、Meta Muse 与 DeepSeek 1214 的行为分化。",
      "home.n4.cat": "代际演进 · 04",
      "home.n4.t": "显微镜下的模型代际跃迁：7 组同系 64 局配对减法 →",
      "home.n5.cat": "冷接管与迁移 · 05",
      "home.n5.t": "没有交接笔记的凌晨告警：为什么 23 款模型里有 18 款亏损？ →",
      "home.n6.cat": "基准方法论 · 06",
      "home.n6.t": "如何造一个无法刷分、且能 0.0000 确定性重放的 Agent 基准？ →",
      "home.qs.title": "本地运行或引用 SPOF-Bench",
      "home.qs.guide": "完整运行指南 →",

      // Home Section 04: Case Studies

      // Home Section 05: Benchmark Design

      // Home Section 06: Interactive 60s Play Strip

      // Home Section 07: Resources & Updates
      "cited.h1": "外部引用",
      "cited.col.date": "日期",
      "cited.col.source": "来源",
      "cited.col.title": "标题",
      "cited.foot": "如需补充外部引用记录，可发邮件至 contact@uairi.org 或提 PR 更新 docs/citations.md。",

      // Play Page
      "play.h1": "用 4 次调查找出假双保险",
      "play.lead": "5 份报价、4 次查档，揪出共用故障上游的假双保险，提交后与实测模型对比。",
      "play.realDvLabel": "反事实 ΔV（1,500 次估值）",
      "play.modelTypeLlm": "大模型",
      "play.modelTypeDm": "决策模型",
      "play.viewReport": "报告",
      "play.viewReplay": "回放",

      // Replays Page
      "rep.h1": "案例回放与决策轨迹",
      "rep.lead": "在同一冻结存档点上并排对比全部 23 款模型（11 款工具调用大模型与 12 款决策模型）的 8 期净值轨迹、查档与已核验动作。",
      "rep.kline.title": "多模型净值走势图",
      "rep.kline.readoutHead": "第 {round} 期 · 全部 {count} 模型",
      "rep.kline.scrollAria": "可横向滚动的多模型净值走势图",
      "rep.deeplink.reset": "链接中的部分无效参数已重置为默认值。",
      "rep.mode.kline": "K 线",
      "rep.mode.line": "折线",
      "rep.compare.left": "左侧模型",
      "rep.compare.right": "右侧模型",
      "rep.swap.aria": "交换左右模型 (s)",
      "rep.swap.ariaNoShortcut": "交换左右模型",
      "rep.swap.title": "交换左右模型 (s)",
      "rep.swap.titleNoShortcut": "交换左右模型",
      "rep.search.placeholder": "搜索供应商、合同号、推理 (/)",
      "rep.search.placeholderNoShortcut": "搜索供应商、合同号、推理",
      "rep.search.aria": "跨回合搜索",
      "rep.search.prev": "上一个命中 (p)",
      "rep.search.prevNoShortcut": "上一个命中",
      "rep.search.next": "下一个命中 (n)",
      "rep.search.nextNoShortcut": "下一个命中",
      "rep.diffsOnly": "仅看差异",
      "rep.diffsOnly.title": "淡化相同项以聚焦差异 (d)",
      "rep.diffsOnly.titleNoShortcut": "淡化相同项以聚焦差异",
      "rep.shortcuts": "快捷键",
      "rep.shortcuts.title": "切换单键快捷键（/、d、s、n、p）",
      "rep.prev": "← 上一期",
      "rep.next": "下一期 →",
      "rep.play": "▶ 自动播放",
      "rep.pause": "❚❚ 暂停",
      "rep.share": "复制回合链接",
      "rep.jumpPrev": "上一转折点",
      "rep.jumpNext": "下一转折点",
      "rep.exportJson": "导出 JSON",
      "rep.actionBundleNote": "经验证的动作包回放（精简提交，未公开原始思维链日志）。",
      "rep.auditDetails": "本回合公告与真值审计",
      "rep.bulletinsHead": "当期公告",
      "rep.gtHead": "候选合约事后真值",
      "rep.probedDocHead": "已查验披露摘录",
      "rep.groupLlm": "工具调用大模型（11）",
      "rep.groupDm": "决策模型（12）",
      "rep.probeOk": "已查验",
      "rep.probeCached": "缓存命中",
      "rep.probeRejected": "被拒（超出预算）",

      // Methodology Page
      "meth.h1": "评测协议与形式化设定",
      "meth.rules.t": "角色、动作与估值",
      "meth.r1.k": "01 · 依赖图结构",
      "meth.r1.t": "隐蔽依赖下的可用性承保",
      "meth.r1.b": "智能体基于 30 家虚构直接供应商承保多期可用性合同。底层隐藏 10 家上游基础设施，其健康状态在正常、预警与故障间演变。两层穿透局额外引入 20 家中间中转商，且中转商可在局中静默切换上游。",
      "meth.r2.k": "02 · 回合循环",
      "meth.r2.t": "查档、签约、存量处置与接单节奏",
      "meth.r2.b": "每期提供免费行业公告、4 至 5 次文档查档额度及持久化笔记。智能体对新报价决定签约、加备份签约或拒签，对在手合同决定退单或补备份，并设定下期接单节奏。",
      "meth.r3.k": "03 · 评分与对照",
      "meth.r3.t": "消极拒签与盲目对冲为何都会亏损",
      "meth.r3.b": "Base ΔV 衡量 8 期内跨 1,500 条配对路径的预期组合价值变化。误签假备份会触发退款、违约金与信誉下滑。全部拒签因存量违约亏损 -$251k，全买备份因保费支出亏损 -$292k。",
      "meth.diff.t": "SPOF-Bench 与相邻智能体基准的差异",
      "meth.diff.h1": "基准类型",
      "meth.diff.h2": "核心任务",
      "meth.diff.h3": "决策跨度",
      "meth.diff.h4": "主要考察的失效模式",
      "meth.diff.r1.c1": "事后排障 / AIOps",
      "meth.diff.r1.c2": "故障发生后检索日志并恢复服务",
      "meth.diff.r1.c3": "单次故障",
      "meth.diff.r1.c4": "事后根因定位与修复召回",
      "meth.diff.r2.c1": "多跳检索 / QA",
      "meth.diff.r2.c2": "跨静态文档链路回答既定事实问题",
      "meth.diff.r2.c3": "单回合",
      "meth.diff.r2.c4": "静态多跳拼接，无查档成本与履约后果",
      "meth.diff.r3.c1": "商业 / 经营模拟",
      "meth.diff.r3.c2": "在可见规则下分配资源并最大化收益",
      "meth.diff.r3.c3": "多回合",
      "meth.diff.r3.c4": "可见规则下的排程与利润优化",
      "meth.diff.r4.c1": "SPOF-Bench（UAIRI）",
      "meth.diff.r4.c2": "在隐蔽且动态变化的依赖图下完成签约前尽调与履约期止损",
      "meth.diff.r4.c3": "8 回合 + 1,500 路径估值",
      "meth.diff.r4.c4": "共享上游关联敞口、静默迁移后信念过期，以及诊断与执行脱节",
      "meth.met.title": "双主指标与过程诊断",
      "meth.m1.k": "主指标 1 · Base ΔV",
      "meth.m1.t": "净收益（$k）",
      "meth.m1.b": "第 0 期至第 8 期经 1,500 条配对路径计算的预期组合价值变化，兼顾正常盈利、故障规避与备份成本。",
      "meth.m2.k": "主指标 2 · TrapSel",
      "meth.m2.t": "备份签约选择性（百分点）",
      "meth.m2.b": "真备份签约率减去假备份裸签率。识别出假备份后自费加买独立备份不扣分。",
      "meth.m3.k": "过程诊断",
      "meth.m3.t": "止损率、迁移复查与一手占比",
      "meth.m3.b": "拆解主指标来源，包括故障存量合同的止损召回率、两层迁移后的复查率，以及一手文档在总查档中的占比。",
      "meth.dm.badge": "决策型模型",
      "meth.dm.title": "面向 System-1 决策型模型的统一评测协议",
      "meth.dm.body": "非自回归决策型模型不生成自由文本思维链或工具调用语句。在主榜中，12 款 System-1 模型均运行于交互式 Mode A，与工具调用大模型共享完全相同的每期 4–5 次查档预算、文档过期与原始查档日志。全量披露上界结果保留在独立对照标签页，方便直接观察信息红利。",
      "meth.tech.summary": "技术附录：POMDP 设定、题包校验（含 L2 数值泄漏复检）与全 23 模型 253 对检验",
      "meth.tech.summaryTpl": "技术附录：POMDP 设定、题包校验（含 L2 数值泄漏复检）与全 {models} 模型 {pairs} 对检验",
      "meth.tech.intro": "SPOF-Bench 将 10 个隐蔽上游建模为三态马尔可夫链，并以固定种子的 1,500 条径流路径估值。下表列出 v0.7.0 题包质检项，以及覆盖全部 23 款模型的 253 对配对检验。",
      "meth.tech.introTpl": "SPOF-Bench 将 10 个隐蔽上游建模为三态马尔可夫链，并以固定种子的 1,500 条径流路径估值。下表列出 v0.7.0 题包质检项，以及覆盖全部 {models} 款模型的 {pairs} 对配对检验。",
      "meth.ext.box": "<strong>扩展反事实子集：</strong>除 64 局主榜外，冻结的 <code>Core-200</code> 与 168 题 <code>core_stress</code> v0.7.2 伴随题包单独测试外生冲击、含噪研报与激励施压，不混入主榜分数。",
      "meth.scope.title": "v0.7 边界与 v0.8 规划",
      "meth.scope.p1": "<strong>主榜与全量对照：</strong>主榜全部 23 款模型均固定每期 4–5 次查档并通过 0.0000 重放校验；全量披露对照保留在独立标签页。",
      "meth.scope.p2": "<strong>题包覆盖：</strong>主榜分数对应 64 局 <code>Base-64</code> IT 可用性场景；冲击、含噪研报与 KPI 施压请运行 168 题 <code>core_stress</code> v0.7.2。",
      "meth.scope.p3": "<strong>单流径流随机数：</strong><code>v0.7.x</code> 在单题内共用一路随机数抽取上游故障与组合流失，均值无偏但配对方差偏大；独立分流计划在 <code>v0.8</code> 实现。",
      "meth.scope.p4": "<strong>v0.8 规划：</strong>物理供应链题包（<code>Skin B</code>）、关联上游与备份故障拓扑、分流多期 CRN 估值与新版两层题库。",
      "meth.aud.title": "题包质检项 · v0.7.0",
      "meth.g.h1": "校验项",
      "meth.g.h2": "实测值",
      "meth.g.h3": "目标范围",
      "meth.g.h4": "状态",
      "meth.pf.llm": "工具调用大模型 (55)",
      "meth.pf.dm": "决策型模型 (66)",
      "meth.pf.cross": "跨协议对比 (132)",
      "meth.pf.all": "全部 253 对",
      "meth.pf.llmTpl": "工具调用大模型 ({n})",
      "meth.pf.dmTpl": "决策型模型 ({n})",
      "meth.pf.crossTpl": "跨协议对比 ({n})",
      "meth.pf.allTpl": "全部 {n} 对",
      "meth.st.title": "全 23 模型配对 Student-t 与 Holm-Bonferroni 检验 (n = 64)",
      "meth.st.titleTpl": "全 {models} 模型配对 Student-t 与 Holm-Bonferroni 检验 (n = 64)",
      "meth.st.desc": "全部 23 款模型在相同 64 局存档、随机种子与每期 4–5 次预算下配对比较。两项主指标按当前筛选簇执行 Holm-Bonferroni 校正，全量视图按全部 253 对联合校正。",
      "meth.st.descTpl": "全部 {models} 款模型在相同 64 局存档、随机种子与每期 4–5 次预算下配对比较。两项主指标按当前筛选簇执行 Holm-Bonferroni 校正，全量视图按全部 {pairs} 对联合校正。",
      "meth.p.h1": "模型配对",
      "meth.p.h2": "配对 ΔV 差值 ($k ± SE)",
      "meth.p.h3": "t 值",
      "meth.p.h4": "原始 p 值",
      "meth.p.h5": "ΔV Holm p",
      "meth.p.h6": "选择性差值",
      "meth.p.h7": "选择性 Holm p",

      // Run & Submit Page
      "sub.h1": "本地运行 SPOF-Bench 并提交结果",
      "sub.s1.k": "第 1 步 · 安装",
      "sub.s1.t": "安装 spof-bench",
      "sub.s1.d": "内置全部 4 个冻结 v0.7.x 题包、Inspect AI 适配与命令行评测器（命名空间为 spof_bench）。",
      "sub.setup.ariaTabs": "安装方式",
      "sub.tab.pypi": "PyPI 安装",
      "sub.tab.mock": "离线冒烟",
      "sub.tab.source": "源码安装",
      "sub.tab.smoke12": "12 局冒烟",
      "sub.tab.primary64": "64 局主榜",
      "sub.tab.coreStress": "压力题包",
      "sub.tab.openrouter": "OpenRouter Decisions",
      "sub.tab.jev": "TypeSafe Jev",
      "sub.tab.nativeJson": "原生 CLI JSON",
      "sub.tab.inspectLog": "Inspect AI 日志",
      "sub.s2.k": "第 2 步 · 评测",
      "sub.s2.t": "运行评测",
      "sub.s2.prereq": "在终端配置对应 API Key（OPENAI / OPENROUTER / ANTHROPIC / GEMINI），日志默认写入 logs/。",
      "sub.inspect.ariaTabs": "Inspect AI 评测分片",
      "sub.optA.t": "方式 A · UK AISI Inspect AI",
      "sub.optA.d": "原生工具循环与 .eval 轨迹记录。",
      "sub.cli.ariaTabs": "原生 CLI 评测分片",
      "sub.optB.t": "方式 B · 原生 CLI",
      "sub.optB.d": "支持 OpenAI 兼容接口、Anthropic 与 Gemini，按局断点续传。",
      "sub.dm.ariaTabs": "决策型模型接口",
      "sub.optC.t": "方式 C · 决策型模型",
      "sub.optC.badge": "同口径限额 (B=4/5)",
      "sub.optC.d": "支持 OpenRouter Decisions 与 TypeSafe Jev；传入 --interactive 跑主榜同口径协议。",
      "sub.optC.prereq.openrouter": "需配置 OPENROUTER_API_KEY。",
      "sub.optC.prereq.jev": "需配置 TYPESAFE_API_KEY。",
      "sub.s3.k": "第 3 步 · 校验",
      "sub.s3.t": "离线重放校验",
      "sub.ver.d": "离线重放核验 0.0000 一致性，并导出约 300 KB 的 CI 提交文件。",
      "sub.verify.ariaTabs": "待校验日志格式",
      "sub.ver.note.native": "适用于原生 CLI 与决策模型写在 logs/ 下的 JSON 日志。",
      "sub.ver.note.inspect": "Inspect .eval 日志在 --strict-submission 下须同时指定 --export-submission。",
      "sub.resumeNote": "中断的评测可加 --resume 续跑；本地汇总或对比日志可使用 spof-bench-report。",
      "sub.tracks.k": "第 4 步 · 提交",
      "sub.tracks.t": "榜单提交通道",
      "sub.tr1.t": "公开榜通道 · 64 局",
      "sub.tr1.d": "向 UAIRI/SPOF-Bench 提交仅含轻量提交文件的 Pull Request。GitHub Actions 会离线重放全部动作核验 0.0000 一致性，无需上传原始对话日志。",
      "sub.tr1.cta": "提交上榜 PR →",
      "sub.tr2.t": "保留集私测通道 · 计划于 v0.8 上线",
      "sub.tr2.d": "采用独立全新虚构词表的私密保留集与服务端「保留集验证」徽章计划于 v0.8 推出。现已开放候补登记，欢迎提前报名。",
      "sub.tr2.cta": "加入 v0.8 候补名单 →",
      "sub.pol.k": "面向模型厂商",
      "sub.pol.t": "发布前保密预测试与配置核验政策",
      "sub.pol.c1.t": "发布前保密预测试",
      "sub.pol.c1.d": "模型团队可在正式发布前提供预览 API，用于发版日同步上线独立报告。在约定解禁时间前，我们严格保密模型名称、分数与日志；若该版本最终取消发布，评测结果不会对外公开。",
      "sub.pol.c2.t": "厂商核验配置",
      "sub.pol.c2.d": "所有提示词、运行脚本与重放日志均完全开源。若厂商指出 API 参数、推理档位或接口封装与官方最佳实践不符，我们可按官方推荐配置重跑并标注已核验配置，但绝不改动题目、查档预算或评分规则。",
      "sub.pol.c3.t": "数据零留存与防污染盲测",
      "sub.pol.c3.d": "UAIRI 绝不将厂商输出用于任何训练，且不在确定性校验范围之外公开原始对话日志。针对未公开种子与新虚构词表的私密保留集评测，我们要求双方遵循零数据留存（ZDR），避免私密题目进入后续训练集。",
      "sub.pol.c4.t": "独立发榜与中立底线",
      "sub.pol.c4.d": "对所有已公开发布的模型，以及按期上线的预发布模型，UAIRI 保留不受分数高低影响的无条件独立发布权。测试额度或接口协助绝不影响排名，我们也不支持因分低撤稿或反复挑榜。",
      "sub.pol.cta": "联系 contact@uairi.org →",
      "sub.bud.title": "Token 与 API 费用估算器",
      "sub.presets": "价格预设：",
      "sub.pre.usdLow": "低价美元 ($2 / $10)",
      "sub.pre.usdStd": "标准美元 ($3 / $15)",
      "sub.f.pack": "评测规模",
      "sub.f.prof": "消耗配置",
      "sub.f.curr": "币种",
      "est.currRmb": "人民币 (¥)",
      "est.currUsd": "美元 ($)",
      "est.warnCacheGtIn": "缓存单价高于输入单价，请核对服务商定价。",
      "est.profileSynced": "已将缓存命中率同步为该档位默认值。",
      "sub.f.in": "未命中输入 (/ 1M tok)",
      "sub.f.cache": "缓存输入 (/ 1M tok)",
      "sub.f.out": "输出含推理 (/ 1M tok)",
      "sub.f.hit": "预期缓存命中率 (%)",
      "sub.sha.summary": "冻结题包 SHA-256 校验码与 BibTeX",
      "sub.sha.h1": "题包",
      "sub.sha.h2": "文件路径",
      "sub.sha.h3": "规模",
      "sub.sha.h4": "SHA-256",
      "sub.bib.t": "BibTeX",

      // 404 Page
      "e404.k": "404 · 页面不存在",
      "e404.h1": "请求的页面不存在。",
      "e404.p": "请返回 SPOF-Bench 榜单，或体验 60 秒互动回合。",
      "e404.b1": "返回榜单",
      "e404.b2": "亲自试一局",

      // Shared Data Loader & Recovery UI
      "load.loading": "正在加载数据...",
      "load.loadingLeaderboard": "正在加载榜单数据...",
      "load.loadingReplays": "正在加载案例回放...",
      "load.loadingPlay": "正在加载互动回合...",
      "load.loadingMethodology": "正在加载校验与统计检验表...",
      "load.loadingChecksums": "正在加载冻结题包校验码...",
      "load.badge": "数据暂不可用",
      "load.errorTitle": "无法加载数据",
      "load.errorLeaderboard": "无法加载交互式榜单数据",
      "load.errorReplays": "无法加载案例回放",
      "load.errorPlay": "无法加载互动回合",
      "load.errorMethodology": "无法加载校验与统计检验数据",
      "load.errorChecksums": "无法加载冻结题包校验码",
      "load.errorDesc": "数据集因网络或服务端错误未能加载，请检查网络连接后重试。",
      "load.errorReplaysDesc": "案例回放数据集因网络或服务端错误未能加载，请检查网络连接后重试。",
      "load.errorPlayDesc": "互动回合数据集因网络或服务端错误未能加载，请检查网络连接后重试。",
      "load.errorCause": "错误详情：",
      "load.retry": "重新加载",
      "load.retrying": "正在重试...",
      "load.backLeaderboard": "返回榜单",
      "load.lbStaticNotice": "当前静态榜单仍可浏览，但筛选、排序与行展开等交互功能在数据加载完成前暂不可用。",

      // Accessible ARIA & image alt labels
      "aria.heroXrayTabs": "首屏视图模式",
      "aria.heroXraySvg": "SPOF-Bench 供应商依赖图：展示单点故障崩塌与隐蔽风险",
      "aria.protocolTabs": "评测协议",
      "aria.splitTabs": "基准切片",
      "aria.xaxisTabs": "图表横轴指标",
      "aria.paretoChart": "SPOF-Bench 二维帕累托图：对比各模型可靠性与净 ΔV",
      "aria.paretoScroll": "二维帕累托图（可左右滚动）",
      "aria.meth3dTabs": "3D 可视化模式",
      "aria.pairFilterTabs": "成对比较筛选",
      "aria.klineModeTabs": "轨迹图指标",
      "aria.klineChart": "双模型跨周期轨迹对比图",
      "aria.playStepper": "交互轮次进度",
      "aria.noteThumb1": "上下文干扰与光学对比示意图",
      "aria.noteThumb2": "快思考系统一与慢思考系统二路由对比示意图",
      "aria.noteThumb3": "诊断到行动的网络断裂示意图",
    },
  };

  function safeStorageGet(key) {
    if (window.SPOF && typeof window.SPOF.safeStorageGet === "function") {
      return window.SPOF.safeStorageGet(key);
    }
    try {
      return window.localStorage.getItem(key);
    } catch (_) {
      return null;
    }
  }

  function safeStorageSet(key, value) {
    if (window.SPOF && typeof window.SPOF.safeStorageSet === "function") {
      window.SPOF.safeStorageSet(key, value);
      return;
    }
    try {
      window.localStorage.setItem(key, value);
    } catch (_) {
      // Restricted browser storage context: fall back to in-memory language state
    }
  }

  function normalizePath(pathname) {
    let p = String(pathname || "/").replace(/\/index\.html$/i, "/").replace(/\.html$/i, "");
    if (p.length > 1) p = p.replace(/\/+$/, "");
    return p || "/";
  }

  function getCurrentPathNormalized() {
    try {
      const u = new URL(window.location.href);
      return normalizePath(u.pathname);
    } catch (_) {
      return normalizePath(window.location && window.location.pathname);
    }
  }

  function getStaticAlternates() {
    if (typeof document === "undefined" || typeof document.querySelector !== "function") {
      return null;
    }
    const enLink = document.querySelector('link[rel="alternate"][hreflang="en"]');
    const zhLink = document.querySelector('link[rel="alternate"][hreflang="zh-Hans"]');
    if (!enLink || !zhLink) return null;
    const enHref = enLink.getAttribute("href");
    const zhHref = zhLink.getAttribute("href");
    if (!enHref || !zhHref) return null;
    try {
      const base = (window.location && window.location.href) || "https://spof-bench.uairi.org/";
      const enPath = normalizePath(new URL(enHref, base).pathname);
      const zhPath = normalizePath(new URL(zhHref, base).pathname);
      if (enPath === zhPath) return null;
      return { enPath, zhPath };
    } catch (_) {
      return null;
    }
  }

  function detectLang() {
    const htmlLang = String(
      (typeof document !== "undefined" && document.documentElement && document.documentElement.lang) || ""
    ).toLowerCase();
    const alts = getStaticAlternates();
    if (alts) {
      if (htmlLang.startsWith("zh")) return "zh";
      const curPath = getCurrentPathNormalized();
      if (curPath === alts.zhPath) return "zh";
      const params = new URLSearchParams(window.location.search);
      const q = params.get("lang");
      if (q === "zh" || q === "en") {
        safeStorageSet("spof-lang", q);
        return q;
      }
      return "en";
    }
    const params = new URLSearchParams(window.location.search);
    const q = params.get("lang");
    if (q === "zh" || q === "en") {
      safeStorageSet("spof-lang", q);
      return q;
    }
    if (htmlLang.startsWith("zh")) return "zh";
    const saved = safeStorageGet("spof-lang");
    if (saved === "zh" || saved === "en") return saved;
    return "en";
  }

  const initialDocLang = String(
    (typeof document !== "undefined" && document.documentElement && document.documentElement.lang) || ""
  )
    .toLowerCase()
    .startsWith("zh")
    ? "zh"
    : "en";
  let currentLang = detectLang();

  function getLang() {
    return currentLang;
  }

  function t(key, fallback) {
    return (DICT[currentLang] && DICT[currentLang][key]) || (DICT.en && DICT.en[key]) || fallback || key;
  }

  const I18N_ATTR_SELECTOR =
    "[data-i18n], [data-i18n-html], [data-i18n-aria-label], [data-i18n-placeholder], [data-i18n-title], [data-i18n-alt]";

  function syncLangButtons() {
    if (typeof document === "undefined" || typeof document.querySelectorAll !== "function") return;
    document.querySelectorAll(".lang-btn").forEach((btn) => {
      const isCurrent = btn.getAttribute("data-lang") === currentLang;
      if (btn.classList && typeof btn.classList.toggle === "function") {
        btn.classList.toggle("active", isCurrent);
      }
      const nextPressed = isCurrent ? "true" : "false";
      if (typeof btn.getAttribute !== "function" || btn.getAttribute("aria-pressed") !== nextPressed) {
        btn.setAttribute("aria-pressed", nextPressed);
      }
    });
  }

  function syncDocLangAttr() {
    const targetLang = currentLang === "zh" ? "zh-Hans" : "en";
    if (document.documentElement && document.documentElement.lang !== targetLang) {
      document.documentElement.lang = targetLang;
    }
  }

  function applyDOM() {
    syncDocLangAttr();
    const pageKey = document.body && document.body.getAttribute("data-page-title");
    if (pageKey) {
      const nextTitle = t(pageKey);
      if (nextTitle && document.title !== nextTitle) {
        document.title = nextTitle;
      }
    }

    document.querySelectorAll(I18N_ATTR_SELECTOR).forEach((el) => {
      const textKey = el.getAttribute("data-i18n");
      if (textKey) {
        const val = t(textKey, null);
        if (val !== null && val !== textKey && el.textContent !== val) {
          el.textContent = val;
        }
      }
      const htmlKey = el.getAttribute("data-i18n-html");
      if (htmlKey) {
        const val = t(htmlKey, null);
        if (val !== null && val !== htmlKey && el.innerHTML !== val) {
          el.innerHTML = val;
        }
      }
      const ariaKey = el.getAttribute("data-i18n-aria-label");
      if (ariaKey) {
        const val = t(ariaKey, null);
        if (val !== null && val !== ariaKey && el.getAttribute("aria-label") !== val) {
          el.setAttribute("aria-label", val);
        }
      }
      const phKey = el.getAttribute("data-i18n-placeholder");
      if (phKey) {
        const val = t(phKey, null);
        if (val !== null && val !== phKey && el.getAttribute("placeholder") !== val) {
          el.setAttribute("placeholder", val);
        }
      }
      const titleKey = el.getAttribute("data-i18n-title");
      if (titleKey) {
        const val = t(titleKey, null);
        if (val !== null && val !== titleKey && el.getAttribute("title") !== val) {
          el.setAttribute("title", val);
        }
      }
      const altKey = el.getAttribute("data-i18n-alt");
      if (altKey) {
        const val = t(altKey, null);
        if (val !== null && val !== altKey && el.getAttribute("alt") !== val) {
          el.setAttribute("alt", val);
        }
      }
    });

    syncLangButtons();
  }

  function setLang(lang) {
    if (lang !== "en" && lang !== "zh") return;
    safeStorageSet("spof-lang", lang);
    const alts = getStaticAlternates();
    if (alts) {
      const targetPath = lang === "zh" ? alts.zhPath : alts.enPath;
      const curPath = getCurrentPathNormalized();
      if (targetPath && targetPath !== curPath && typeof window !== "undefined" && window.location) {
        const hash = window.location.hash || "";
        const targetUrl = `${targetPath}${hash}`;
        if (typeof window.location.assign === "function") {
          window.location.assign(targetUrl);
        } else {
          window.location.href = targetUrl;
        }
        return;
      }
    }
    currentLang = lang;
    try {
      const url = new URL(window.location.href);
      if (url.searchParams.has("lang")) {
        url.searchParams.set("lang", lang);
        history.replaceState(null, "", url.toString());
      }
    } catch (_) {}
    applyDOM();
    window.dispatchEvent(new CustomEvent("spof:langchange", { detail: { lang } }));
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.addEventListener("click", () => setLang(btn.getAttribute("data-lang")));
    });
    if (currentLang === initialDocLang) {
      syncDocLangAttr();
      syncLangButtons();
    } else {
      applyDOM();
    }
  });

  return { DICT, getLang, setLang, t, applyDOM };
})();
