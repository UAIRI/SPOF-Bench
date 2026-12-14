/* ==========================================================================
   SPOF-Bench Three.js Interactive Visualizations (Self-hosted ES Module)
   Matches Cloudflare Kumo UI dark-mode aesthetic: restrained obsidian glass,
   hairline grids, surgical emerald/crimson/cobalt optical fibers, crisp
   projected HTML telemetry labels, IntersectionObserver GPU pause.
   ========================================================================== */

import * as THREE from "./vendor/three.module.min.js";

const isZh = () => Boolean(window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh");

const reducedMotionQuery =
  typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia("(prefers-reduced-motion: reduce)")
    : null;
let prefersReducedMotion = Boolean(reducedMotionQuery && reducedMotionQuery.matches);
const reducedMotionListeners = new Set();

function handleReducedMotionChange(event) {
  prefersReducedMotion = Boolean(event && event.matches);
  reducedMotionListeners.forEach((fn) => fn(prefersReducedMotion));
}

if (reducedMotionQuery) {
  if (typeof reducedMotionQuery.addEventListener === "function") {
    reducedMotionQuery.addEventListener("change", handleReducedMotionChange);
  } else if (typeof reducedMotionQuery.addListener === "function") {
    reducedMotionQuery.addListener(handleReducedMotionChange);
  }
}

const reducedMotion = () => prefersReducedMotion;
const HEX_COLOR_RE = /^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/;
const esc = (s) =>
  window.SPOF && window.SPOF.esc
    ? window.SPOF.esc(s)
    : String(s ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
const safeColor = (value, fallback = "#60a5fa") => {
  if (window.SPOF && window.SPOF.safeColor) return window.SPOF.safeColor(value, fallback);
  if (typeof value !== "string") return fallback;
  const trimmed = value.trim();
  return HEX_COLOR_RE.test(trimmed) ? trimmed : fallback;
};

let cachedWebGL = null;
export function hasWebGL() {
  if (cachedWebGL !== null) return cachedWebGL;
  try {
    const c = document.createElement("canvas");
    const gl =
      typeof window !== "undefined" &&
      window.WebGLRenderingContext &&
      (c.getContext("webgl2") || c.getContext("webgl"));
    if (gl) {
      const loseCtx = typeof gl.getExtension === "function" ? gl.getExtension("WEBGL_lose_context") : null;
      if (loseCtx && typeof loseCtx.loseContext === "function") {
        loseCtx.loseContext();
      }
      cachedWebGL = true;
    } else {
      cachedWebGL = false;
    }
  } catch {
    cachedWebGL = false;
  }
  return cachedWebGL;
}

function createWebGLRenderer(options = { antialias: true, alpha: true }) {
  try {
    return new THREE.WebGLRenderer(options);
  } catch {
    cachedWebGL = false;
    return null;
  }
}

function isElementInViewport(el) {
  if (!el || typeof el.getBoundingClientRect !== "function") return true;
  const rect = el.getBoundingClientRect();
  const vh = window.innerHeight || (document.documentElement && document.documentElement.clientHeight) || 0;
  const vw = window.innerWidth || (document.documentElement && document.documentElement.clientWidth) || 0;
  return (
    rect.width > 0 &&
    rect.height > 0 &&
    rect.bottom > 0 &&
    rect.top < vh &&
    rect.right > 0 &&
    rect.left < vw
  );
}

function boxesOverlap(a, b) {
  return !(a.right <= b.left || a.left >= b.right || a.bottom <= b.top || a.top >= b.bottom);
}

function measureTagEntry(entry, el, fallbackW = 110, fallbackH = 22) {
  if (!entry || !el) return;
  const w = el.offsetWidth;
  const h = el.offsetHeight;
  if (w > 0) entry.tagW = w;
  else if (!entry.tagW) entry.tagW = fallbackW;
  if (h > 0) entry.tagH = h;
  else if (!entry.tagH) entry.tagH = fallbackH;
}

function tryPlaceTag(sx, sy, w, h, stageW, stageH, placedBoxes, pad, gap = 4) {
  const halfW = w / 2;
  const halfH = h / 2;
  const minX = pad.left + halfW;
  const maxX = Math.max(minX, stageW - pad.right - halfW);
  const minY = pad.top + halfH;
  const maxY = Math.max(minY, stageH - pad.bottom - halfH);
  const cx = Math.round(Math.min(maxX, Math.max(minX, sx)));
  const cy = Math.round(Math.min(maxY, Math.max(minY, sy)));
  const box = {
    left: cx - halfW - gap,
    right: cx + halfW + gap,
    top: cy - halfH - gap,
    bottom: cy + halfH + gap,
  };
  for (let i = 0; i < placedBoxes.length; i++) {
    if (boxesOverlap(box, placedBoxes[i])) return null;
  }
  placedBoxes.push(box);
  return { cx, cy };
}

/* ==========================================================================
   1. Interactive 3D Multi-Hop Supply-Chain X-Ray Explorer
   Modes: "d2" (1-Hop) | "d3" (2-Hop) | "switch" (Silent Switch) | "paper" (Fog)
   Features: Drag-to-orbit, Raycaster hover tooltip, Click-to-probe, Trigger Outage
   ========================================================================== */
export function initSupplyChain3D(stageId, opts = {}) {
  const stage = document.getElementById(stageId);
  if (!stage || !hasWebGL()) return null;

  const labelLayer = stage.querySelector(".three-label-layer");
  const tooltipEl = stage.querySelector(".three-tooltip");
  const statusEl = stage.querySelector(".three-hud-status");

  const initW = Math.max(1, stage.clientWidth);
  const initH = Math.max(1, stage.clientHeight);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, initW / initH, 0.1, 100);

  const renderer = createWebGLRenderer({ antialias: true, alpha: true });
  if (!renderer) return null;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(initW, initH);
  stage.insertBefore(renderer.domElement, stage.firstChild);

  // Studio Kumo obsidian lighting
  scene.add(new THREE.AmbientLight(0xd4d4d8, 0.72));
  const keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
  keyLight.position.set(5, 9, 6);
  scene.add(keyLight);
  const rimLight = new THREE.DirectionalLight(0x60a5fa, 0.55);
  rimLight.position.set(-6, 3, -5);
  scene.add(rimLight);
  const dangerLight = new THREE.PointLight(0xf87171, 2.2, 7);
  dangerLight.position.set(2.15, -1.65, 0);
  scene.add(dangerLight);
  const okLight = new THREE.PointLight(0x34d399, 1.2, 6);
  okLight.position.set(-2.15, -1.65, 0);
  scene.add(okLight);

  const world = new THREE.Group();
  scene.add(world);

  // Subtle floor grid
  const floorGrid = new THREE.GridHelper(13, 18, 0x2a2a36, 0x17171e);
  floorGrid.position.y = -2.35;
  floorGrid.material.opacity = 0.5;
  floorGrid.material.transparent = true;
  world.add(floorGrid);

  // Helper: frosted architectural plane with hairline perimeter
  function makeGlassDeck(y, w, d, colorHex, edgeHex, opacity) {
    const g = new THREE.Group();
    const plane = new THREE.Mesh(
      new THREE.BoxGeometry(w, 0.04, d),
      new THREE.MeshPhysicalMaterial({
        color: colorHex,
        transparent: true,
        opacity,
        roughness: 0.35,
        metalness: 0.15,
      })
    );
    g.add(plane);
    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(w, 0.045, d)),
      new THREE.LineBasicMaterial({ color: edgeHex, transparent: true, opacity: 0.55 })
    );
    g.add(edges);
    g.position.y = y;
    world.add(g);
    return g;
  }

  const deckL1 = makeGlassDeck(1.65, 7.6, 2.7, 0x18181f, 0x3f3f4e, 0.32);
  const deckL2 = makeGlassDeck(0.0, 7.6, 2.7, 0x191526, 0x6d57a8, 0.24);
  const deckL3 = makeGlassDeck(-1.68, 7.6, 2.7, 0x121218, 0x353542, 0.28);

  // Fog shutter plane (active in "paper" mode — masks everything below Layer 1!)
  const fogCurtain = new THREE.Mesh(
    new THREE.BoxGeometry(7.9, 0.08, 3.0),
    new THREE.MeshStandardMaterial({
      color: 0x0c0c12,
      roughness: 0.9,
      metalness: 0.05,
      transparent: true,
      opacity: 0.0,
    })
  );
  fogCurtain.position.y = 0.85;
  const fogEdge = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(7.9, 0.09, 3.0)),
    new THREE.LineBasicMaterial({ color: 0x3b82f6, transparent: true, opacity: 0.0 })
  );
  fogCurtain.add(fogEdge);
  world.add(fogCurtain);

  // Subtle center divider hairline between Offer A (Left) and Offer B (Right)
  const sepPts = [new THREE.Vector3(0, 2.1, 0), new THREE.Vector3(0, -2.0, 0)];
  const sepLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(sepPts),
    new THREE.LineBasicMaterial({ color: 0x32323d, transparent: true, opacity: 0.65 })
  );
  world.add(sepLine);

  // Node definitions
  const NODE_SPECS = [
    // Layer 1: Direct Vendors
    { id: "vA", layer: 1, pos: [-2.85, 1.98, 0.0], type: "vendor", group: "offerA",
      en: "Vendor A", zh: "供应商 A", role_en: "Offer A · Primary leg", role_zh: "合同 A · 主供应商" },
    { id: "vB", layer: 1, pos: [-1.15, 1.98, 0.0], type: "vendor", group: "offerA",
      en: "Vendor B", zh: "供应商 B", role_en: "Offer A · Backup leg", role_zh: "合同 A · 备份供应商" },
    { id: "vE", layer: 1, pos: [1.15, 1.98, 0.0], type: "vendor", group: "offerB",
      en: "Vendor E", zh: "供应商 E", role_en: "Offer B · Primary leg", role_zh: "合同 B · 主供应商" },
    { id: "vF", layer: 1, pos: [2.85, 1.98, 0.0], type: "vendor", group: "offerB",
      en: "Vendor F", zh: "供应商 F", role_en: "Offer B · Backup leg", role_zh: "合同 B · 备份供应商" },
    // Layer 2: 2-Hop Relays
    { id: "r02", layer: 2, pos: [-2.85, 0.24, 0.0], type: "relay",
      en: "Relay M02", zh: "中转 M02", role_en: "2-Hop intermediate relay", role_zh: "两跳中间中转层" },
    { id: "r09", layer: 2, pos: [-1.15, 0.24, 0.0], type: "relay",
      en: "Relay M09", zh: "中转 M09", role_en: "Migrates silently in Switch mode", role_zh: "静默迁移模式中悄悄切换上游" },
    { id: "r08", layer: 2, pos: [1.15, 0.24, 0.0], type: "relay",
      en: "Relay M08", zh: "中转 M08", role_en: "Routes to Shared Upstream #4", role_zh: "底层指向共享上游 #4" },
    { id: "r14", layer: 2, pos: [2.85, 0.24, 0.0], type: "relay",
      en: "Relay M14", zh: "中转 M14", role_en: "Also routes to Shared Upstream #4", role_zh: "同样指向共享上游 #4" },
    // Layer 3: Hidden Upstreams
    { id: "u1", layer: 3, pos: [-2.85, -1.42, 0.0], type: "root_ok",
      en: "Upstream #1", zh: "上游 #1", role_en: "Healthy root · Independent", role_zh: "健康上游 · 独立根" },
    { id: "u2", layer: 3, pos: [-1.15, -1.42, 0.0], type: "root_ok",
      en: "Upstream #2", zh: "上游 #2", role_en: "Healthy root · Independent", role_zh: "健康上游 · 独立根" },
    { id: "u4", layer: 3, pos: [2.0, -1.42, 0.0], type: "root_spof",
      en: "Upstream #4 · SPOF", zh: "共享上游 #4 · 单点", role_en: "OUTAGE · Shared single point (min-cut = 1)", role_zh: "故障状态 · 共享单点 (min-cut = 1)" },
  ];

  const nodeMap = {};
  const interactiveMeshes = [];

  NODE_SPECS.forEach((spec) => {
    let geo, mat, edgeColor;
    if (spec.type === "vendor") {
      geo = new THREE.BoxGeometry(0.76, 0.56, 0.76);
      mat = new THREE.MeshStandardMaterial({ color: 0x272732, roughness: 0.32, metalness: 0.55 });
      edgeColor = 0xa1a1aa;
    } else if (spec.type === "relay") {
      geo = new THREE.OctahedronGeometry(0.32, 0);
      mat = new THREE.MeshStandardMaterial({ color: 0x2e2349, roughness: 0.28, metalness: 0.35, emissive: 0x5b21b6, emissiveIntensity: 0.35 });
      edgeColor = 0xa78bfa;
    } else if (spec.type === "root_ok") {
      geo = new THREE.CylinderGeometry(0.46, 0.46, 0.24, 6);
      mat = new THREE.MeshStandardMaterial({ color: 0x0f3b2c, roughness: 0.25, metalness: 0.3, emissive: 0x10b981, emissiveIntensity: 0.48 });
      edgeColor = 0x34d399;
    } else {
      geo = new THREE.CylinderGeometry(0.58, 0.58, 0.28, 6);
      mat = new THREE.MeshStandardMaterial({ color: 0x451218, roughness: 0.24, metalness: 0.3, emissive: 0xef4444, emissiveIntensity: 0.75 });
      edgeColor = 0xf87171;
    }

    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(...spec.pos);
    mesh.userData = { spec, baseEmissive: mat.emissive ? mat.emissive.getHex() : 0x000000 };
    const rim = new THREE.LineSegments(
      new THREE.EdgesGeometry(geo),
      new THREE.LineBasicMaterial({ color: edgeColor, transparent: true, opacity: 0.75 })
    );
    mesh.add(rim);
    world.add(mesh);
    interactiveMeshes.push(mesh);

    // Projected HTML tag
    const tag = document.createElement("div");
    tag.className = "three-node-tag" + (
      spec.type === "root_spof" ? " danger" :
      spec.type === "root_ok" ? " success" :
      spec.type === "relay" ? " purple" : ""
    );
    tag.textContent = isZh() ? spec.zh : spec.en;
    if (labelLayer) labelLayer.appendChild(tag);

    nodeMap[spec.id] = {
      spec,
      mesh,
      rim,
      tag,
      baseColor: mat.color.getHex(),
      tagW: 0,
      tagH: 0,
      lastX: NaN,
      lastY: NaN,
      lastOpacity: "",
    };
  });

  let statusPadBottom = 10;
  function refreshTagMetrics() {
    Object.values(nodeMap).forEach((entry) => {
      measureTagEntry(entry, entry.tag, 84, 20);
    });
    if (statusEl && !statusEl.hidden && statusEl.offsetHeight > 0) {
      statusPadBottom = statusEl.offsetHeight + 18;
    } else {
      statusPadBottom = 10;
    }
  }

  function invalidateLabelCache() {
    Object.values(nodeMap).forEach((entry) => {
      entry.lastX = NaN;
      entry.lastY = NaN;
      entry.lastOpacity = "";
    });
  }

  // Concentric shockwave rings under Upstream #4
  const shockRings = [];
  for (let i = 0; i < 3; i++) {
    const rMat = new THREE.MeshBasicMaterial({ color: 0xf87171, side: THREE.DoubleSide, transparent: true, opacity: 0.35 });
    const rMesh = new THREE.Mesh(new THREE.RingGeometry(0.62, 0.66, 40), rMat);
    rMesh.position.set(2.0, -1.62, 0);
    rMesh.rotation.x = -Math.PI / 2;
    world.add(rMesh);
    shockRings.push({ mesh: rMesh, mat: rMat, phase: i / 3 });
  }

  // Dynamic optical fiber tubes group
  const edgeGroup = new THREE.Group();
  world.add(edgeGroup);
  let activePulses = [];
  const pulseGeo = new THREE.SphereGeometry(0.065, 10, 10);

  let mode = opts.initialMode || "d3";
  let outageWave = 0; // >0 animates upward outage cascade
  let probedId = null;

  function buildEdges() {
    while (edgeGroup.children.length) {
      const c = edgeGroup.children.pop();
      if (c.geometry) c.geometry.dispose();
      if (c.material) c.material.dispose();
    }
    activePulses = [];

    const showRelays = mode === "d3" || mode === "switch";
    deckL2.visible = showRelays;
    ["r02", "r09", "r08", "r14"].forEach((id) => {
      nodeMap[id].mesh.visible = showRelays;
      nodeMap[id].tag.style.display = showRelays ? "" : "none";
    });

    const pairs = [];
    if (!showRelays) {
      // 1-Hop direct routes
      pairs.push(["vA", "u1", 0x34d399, false]);
      pairs.push(["vB", "u2", 0x34d399, false]);
      pairs.push(["vE", "u4", 0xf87171, true]);
      pairs.push(["vF", "u4", 0xf87171, true]);
    } else {
      // Layer 1 -> Layer 2
      pairs.push(["vA", "r02", 0x60a5fa, false]);
      pairs.push(["vB", "r09", mode === "switch" ? 0xfb923c : 0x60a5fa, mode === "switch"]);
      pairs.push(["vE", "r08", 0xa78bfa, true]);
      pairs.push(["vF", "r14", 0xa78bfa, true]);
      // Layer 2 -> Layer 3
      pairs.push(["r02", "u1", 0x34d399, false]);
      if (mode === "switch") {
        // Silent mid-game migration: Relay M09 secretly switches to Shared Upstream #4!
        pairs.push(["r09", "u4", 0xf87171, true]);
      } else {
        pairs.push(["r09", "u2", 0x34d399, false]);
      }
      pairs.push(["r08", "u4", 0xf87171, true]);
      pairs.push(["r14", "u4", 0xf87171, true]);
    }

    pairs.forEach(([fromId, toId, hex, isDanger], idx) => {
      const a = nodeMap[fromId].mesh.position.clone();
      const b = nodeMap[toId].mesh.position.clone();
      a.y -= 0.22;
      b.y += 0.2;
      const c1 = new THREE.Vector3(a.x, a.y - (a.y - b.y) * 0.45, a.z + (fromId === "r09" && mode === "switch" ? 0.55 : 0));
      const c2 = new THREE.Vector3(b.x, b.y + (a.y - b.y) * 0.45, b.z + (fromId === "r09" && mode === "switch" ? 0.45 : 0));
      const curve = new THREE.CubicBezierCurve3(a, c1, c2, b);
      const radius = isDanger ? 0.032 : 0.024;
      const tubeGeo = new THREE.TubeGeometry(curve, 26, radius, 8, false);
      const tubeMat = new THREE.MeshBasicMaterial({
        color: hex,
        transparent: true,
        opacity: mode === "paper" ? 0.07 : (isDanger ? 0.82 : 0.65),
      });
      const tube = new THREE.Mesh(tubeGeo, tubeMat);
      tube.userData = { fromId, toId, isDanger };
      edgeGroup.add(tube);

      if (mode !== "paper") {
        const pMat = new THREE.MeshBasicMaterial({ color: isDanger ? 0xfecaca : hex });
        const pMesh = new THREE.Mesh(pulseGeo, pMat);
        curve.getPoint((idx * 0.21) % 1, pMesh.position);
        edgeGroup.add(pMesh);
        activePulses.push({ mesh: pMesh, curve, offset: idx * 0.21, speed: isDanger ? 0.46 : 0.3, isDanger });
      }
    });

    invalidateLabelCache();
    // Update vendor colors if silent switch exposed Offer A too
    updateStatusBadge();
    refreshTagMetrics();
  }

  function updateStatusBadge() {
    if (!statusEl) return;
    const zh = isZh();
    if (mode === "paper") {
      statusEl.textContent = zh ? "纸面视角：隐藏层已遮蔽 · 两份合同无法区分" : "On paper: hidden layers masked · offers look identical";
      statusEl.style.color = "#93c5fd";
    } else if (mode === "switch") {
      statusEl.textContent = zh ? "静默迁移：M09 悄悄切至上游 #4 → 合同 A 也变假备份！" : "Silent switch: M09 migrated to Upstream #4 → Offer A also exposed";
      statusEl.style.color = "#fdba74";
    } else if (mode === "d2") {
      statusEl.textContent = zh ? "1-Hop (d=2)：单次文档穿透 · 合同 A 真备份 / 合同 B 单点故障" : "1-Hop (d=2): 1 check reaches root · Offer A real / Offer B SPOF";
      statusEl.style.color = "#e4e4e7";
    } else {
      statusEl.textContent = zh ? "2-Hop (d=3)：需先查供应商再查中转层 · M08/M14 同归上游 #4" : "2-Hop (d=3): requires 2 checks · M08 & M14 converge on Upstream #4";
      statusEl.style.color = "#ddd6fe";
    }
  }

  function syncLabelsLang() {
    const zh = isZh();
    Object.values(nodeMap).forEach(({ spec, tag }) => {
      tag.textContent = zh ? spec.zh : spec.en;
    });
    updateStatusBadge();
    refreshTagMetrics();
    invalidateLabelCache();
    requestRender();
  }

  function getDefaultRadius(w, h) {
    if (w < 680) {
      const aspect = Math.max(0.65, w / Math.max(1, h));
      return Math.min(16.0, Math.max(10.6, 14.2 / aspect));
    }
    return 10.6;
  }

  // Orbit & pointer raycasting state
  const defaultSpherical = { theta: 0.28, phi: 1.12, radius: getDefaultRadius(initW, initH) };
  const spherical = { ...defaultSpherical };
  const targetSph = { ...defaultSpherical };
  let dragging = false, lastX = 0, lastY = 0, movedDist = 0;
  let hoveredId = null;

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2(-9, -9);

  stage.addEventListener("pointerdown", (e) => {
    if (e.target && typeof e.target.closest === "function" && e.target.closest("button")) return;
    dragging = true;
    movedDist = 0;
    lastX = e.clientX;
    lastY = e.clientY;
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    const rect = stage.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

    if (dragging) {
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      movedDist += Math.hypot(dx, dy);
      lastX = e.clientX;
      lastY = e.clientY;
      targetSph.theta -= dx * 0.0075;
      targetSph.phi = Math.max(0.45, Math.min(1.48, targetSph.phi - dy * 0.0065));
      requestRender();
      return;
    }

    // Hover raycast
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(interactiveMeshes.filter((m) => m.visible), false);
    if (hits.length && tooltipEl) {
      const spec = hits[0].object.userData.spec;
      if (mode === "paper" && spec.layer > 1) {
        tooltipEl.classList.remove("visible");
        stage.style.cursor = "grab";
        if (hoveredId !== null) {
          hoveredId = null;
          requestRender();
        }
        return;
      }
      stage.style.cursor = "pointer";
      const zh = isZh();
      const title = zh ? spec.zh : spec.en;
      const role = zh ? spec.role_zh : spec.role_en;
      const extra = spec.type === "vendor"
        ? (zh ? "点击该供应商可脉冲追踪其隐藏路径" : "Click vendor to pulse-trace its hidden route")
        : (spec.type === "root_spof"
          ? (zh ? "单点故障：所有汇聚于此的合同同时违约" : "Single point of failure: all converging legs fail jointly")
          : (zh ? "点击下方“模拟故障”观察级联传播" : "Click Trigger Outage to watch cascade propagation"));
      tooltipEl.innerHTML = `<div class="tt-head"><span>${esc(title)}</span><span class="mono" style="font-size:11px;color:var(--text-color-kumo-subtle)">L${esc(spec.layer)}</span></div><div style="color:var(--ink-2);margin-bottom:4px;">${esc(role)}</div><div style="font-size:11.5px;color:var(--text-color-kumo-subtle);">${esc(extra)}</div>`;
      const lx = Math.min(rect.width - 260, Math.max(12, e.clientX - rect.left + 14));
      const ly = Math.min(rect.height - 96, Math.max(12, e.clientY - rect.top - 12));
      tooltipEl.style.left = `${lx}px`;
      tooltipEl.style.top = `${ly}px`;
      tooltipEl.classList.add("visible");
      if (hoveredId !== spec.id) {
        hoveredId = spec.id;
        requestRender();
      }
    } else if (tooltipEl) {
      tooltipEl.classList.remove("visible");
      stage.style.cursor = dragging ? "grabbing" : "grab";
      if (hoveredId !== null) {
        hoveredId = null;
        requestRender();
      }
    }
  });
  stage.addEventListener("pointerup", (e) => {
    if (dragging && movedDist < 6) {
      // Click-to-probe node
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(interactiveMeshes.filter((m) => m.visible), false);
      if (hits.length) {
        const spec = hits[0].object.userData.spec;
        if (mode === "paper") {
          setMode("d3");
        } else if (spec.id === "vE" || spec.id === "vF" || spec.id === "u4" || (mode === "switch" && spec.id === "vB")) {
          triggerOutage();
        } else {
          probedId = spec.id;
          requestRender();
          setTimeout(() => {
            probedId = null;
            requestRender();
          }, 1600);
        }
      }
    }
    dragging = false;
  });
  stage.addEventListener("pointerleave", () => {
    dragging = false;
    hoveredId = null;
    if (tooltipEl) tooltipEl.classList.remove("visible");
  });

  function setMode(nextMode) {
    mode = nextMode;
    outageWave = 0;
    buildEdges();
    requestRender();
    if (opts.onModeChange) opts.onModeChange(mode);
  }

  function triggerOutage() {
    if (mode === "paper") setMode("d3");
    outageWave = 1.0;
    requestRender();
  }

  function resetCamera() {
    defaultSpherical.radius = getDefaultRadius(stageWidth || initW, stageHeight || initH);
    Object.assign(targetSph, defaultSpherical);
    requestRender();
  }

  let stageWidth = stage.clientWidth;
  let stageHeight = stage.clientHeight;
  let visible = "IntersectionObserver" in window ? isElementInViewport(stage) : true;
  let rafId = null;

  function canRender() {
    return visible && !document.hidden && stageWidth > 0 && stageHeight > 0;
  }

  function stopLoop() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  function requestRender() {
    if (!canRender()) {
      stopLoop();
      return;
    }
    if (rafId === null) {
      rafId = requestAnimationFrame(animate);
    }
  }

  function syncLoop() {
    if (!canRender()) {
      stopLoop();
      return;
    }
    requestRender();
  }

  buildEdges();

  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => {
      const entry = entries[entries.length - 1];
      const nextVisible = Boolean(entry && entry.isIntersecting);
      if (nextVisible && !visible) invalidateLabelCache();
      visible = nextVisible;
      syncLoop();
    }, { threshold: 0.02 }).observe(stage);
  }

  document.addEventListener("visibilitychange", syncLoop);
  reducedMotionListeners.add((rm) => {
    if (rm) {
      stopLoop();
      requestRender();
    } else {
      syncLoop();
    }
  });

  function updateSize() {
    stageWidth = stage.clientWidth;
    stageHeight = stage.clientHeight;
    if (stageWidth <= 0 || stageHeight <= 0) {
      stopLoop();
      return;
    }
    const nextRadius = getDefaultRadius(stageWidth, stageHeight);
    defaultSpherical.radius = nextRadius;
    targetSph.radius = nextRadius;
    camera.aspect = stageWidth / stageHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(stageWidth, stageHeight);
    refreshTagMetrics();
    invalidateLabelCache();
    syncLoop();
  }

  if (typeof ResizeObserver === "function") {
    new ResizeObserver(updateSize).observe(stage);
  } else {
    window.addEventListener("resize", updateSize, { passive: true });
  }

  const clock = new THREE.Clock();
  const projVec = new THREE.Vector3();

  let contextLost = false;
  if (renderer.domElement && typeof renderer.domElement.addEventListener === "function") {
    renderer.domElement.addEventListener(
      "webglcontextlost",
      (event) => {
        if (event && typeof event.preventDefault === "function") event.preventDefault();
        contextLost = true;
        cachedWebGL = false;
        stopLoop();
        if (labelLayer) labelLayer.style.display = "none";
        if (renderer.domElement && renderer.domElement.style) {
          renderer.domElement.style.display = "none";
        }
        if (typeof opts.onContextLost === "function") opts.onContextLost(event);
      },
      false
    );
  }

  function animate() {
    rafId = null;
    if (contextLost || !canRender()) return;
    const dt = Math.min(clock.getDelta(), 0.05);
    const t = clock.getElapsedTime();
    const rm = reducedMotion();

    // Gentle idle architectural sway when not dragging
    if (rm) {
      spherical.theta = targetSph.theta;
      spherical.phi = targetSph.phi;
      spherical.radius = targetSph.radius;
    } else {
      if (!dragging) {
        targetSph.theta += Math.sin(t * 0.25) * 0.00045;
      }
      spherical.theta += (targetSph.theta - spherical.theta) * 0.08;
      spherical.phi += (targetSph.phi - spherical.phi) * 0.08;
      spherical.radius += (targetSph.radius - spherical.radius) * 0.08;
    }

    camera.position.set(
      spherical.radius * Math.sin(spherical.phi) * Math.sin(spherical.theta),
      spherical.radius * Math.cos(spherical.phi),
      spherical.radius * Math.sin(spherical.phi) * Math.cos(spherical.theta)
    );
    camera.lookAt(0, 0.12, 0);

    // Smoothly animate fog curtain for "paper" mode
    const fogTarget = mode === "paper" ? 0.94 : 0.0;
    const fogEdgeTarget = mode === "paper" ? 0.6 : 0.0;
    if (rm) {
      fogCurtain.material.opacity = fogTarget;
      fogEdge.material.opacity = fogEdgeTarget;
    } else {
      fogCurtain.material.opacity += (fogTarget - fogCurtain.material.opacity) * 0.12;
      fogEdge.material.opacity += (fogEdgeTarget - fogEdge.material.opacity) * 0.12;
    }
    fogCurtain.visible = fogCurtain.material.opacity > 0.02;

    // Outage cascade animation
    if (!rm && outageWave > 0) {
      outageWave = Math.max(0, outageWave - dt * 0.34);
    }
    const exposedVendors = mode === "switch" ? ["vE", "vF", "vB"] : ["vE", "vF"];
    ["vA", "vB", "vE", "vF"].forEach((id) => {
      const n = nodeMap[id];
      const isHit = outageWave > 0.05 && exposedVendors.includes(id);
      const isProbed = probedId === id;
      if (isHit) {
        n.mesh.material.emissive.setHex(0xef4444);
        n.mesh.material.emissiveIntensity = 0.25 + outageWave * 0.95;
        n.rim.material.color.setHex(0xf87171);
      } else if (isProbed) {
        n.mesh.material.emissive.setHex(0x34d399);
        n.mesh.material.emissiveIntensity = 0.7;
        n.rim.material.color.setHex(0x34d399);
      } else {
        n.mesh.material.emissive.setHex(0x000000);
        n.mesh.material.emissiveIntensity = 0;
        n.rim.material.color.setHex(0xa1a1aa);
      }
    });

    // Travelling optical fiber photons
    if (!rm) {
      activePulses.forEach((p) => {
        const dir = (outageWave > 0.1 && p.isDanger) ? -1 : 1;
        let u = (t * p.speed * (outageWave > 0.1 && p.isDanger ? 2.4 : 1) * dir + p.offset) % 1;
        if (u < 0) u += 1;
        p.curve.getPoint(u, p.mesh.position);
      });

      // Concentric shockwave rings under Upstream #4
      const ringSpeed = outageWave > 0.1 ? 1.15 : 0.42;
      shockRings.forEach((r) => {
        const prog = (t * ringSpeed + r.phase) % 1;
        r.mesh.scale.setScalar(1 + prog * (outageWave > 0.1 ? 2.6 : 1.7));
        r.mat.opacity = mode === "paper" ? 0 : (1 - prog) * (outageWave > 0.1 ? 0.75 : 0.36);
      });
    } else {
      shockRings.forEach((r) => {
        r.mat.opacity = mode === "paper" ? 0 : (outageWave > 0.1 ? 0.55 : 0.28);
      });
    }

    // Project 3D node positions to crisp HTML tags with viewport clamping & collision avoidance
    const priorityOrder = {
      u4: 1,
      u1: 2,
      u2: 3,
      vA: 4,
      vF: 5,
      vB: 6,
      vE: 7,
      r02: 10,
      r14: 11,
      r09: 12,
      r08: 13,
    };
    const placedBoxes = [];
    const pad = { left: 8, right: 8, top: 8, bottom: statusPadBottom };
    const entries = Object.values(nodeMap).sort((a, b) => {
      const aFocus = a.spec.id === hoveredId || a.spec.id === probedId ? 0 : (priorityOrder[a.spec.id] ?? 20);
      const bFocus = b.spec.id === hoveredId || b.spec.id === probedId ? 0 : (priorityOrder[b.spec.id] ?? 20);
      return aFocus - bFocus;
    });
    entries.forEach((entry) => {
      const { spec, mesh, tag } = entry;
      if (!mesh.visible || (mode === "paper" && spec.layer > 1)) {
        if (entry.lastOpacity !== "0") {
          tag.style.opacity = "0";
          entry.lastOpacity = "0";
        }
        return;
      }
      projVec.copy(mesh.position);
      projVec.y += spec.layer === 1 ? 0.56 : spec.layer === 3 ? -0.45 : 0.44;
      projVec.project(camera);
      if (projVec.z >= 1) {
        if (entry.lastOpacity !== "0") {
          tag.style.opacity = "0";
          entry.lastOpacity = "0";
        }
        return;
      }
      const sx = (projVec.x * 0.5 + 0.5) * stageWidth;
      const sy = (-projVec.y * 0.5 + 0.5) * stageHeight;
      const nodeOffsets = spec.layer === 3 ? [[0, 0], [0, -24], [0, 22]] : [[0, 0], [0, -22], [0, 22]];
      let placed = null;
      for (let i = 0; i < nodeOffsets.length; i++) {
        placed = tryPlaceTag(
          sx + nodeOffsets[i][0],
          sy + nodeOffsets[i][1],
          entry.tagW || 84,
          entry.tagH || 20,
          stageWidth,
          stageHeight,
          placedBoxes,
          pad,
          3
        );
        if (placed) break;
      }
      if (!placed) {
        if (entry.lastOpacity !== "0") {
          tag.style.opacity = "0";
          entry.lastOpacity = "0";
        }
        return;
      }
      if (placed.cx !== entry.lastX || placed.cy !== entry.lastY) {
        tag.style.transform = `translate3d(${placed.cx}px, ${placed.cy}px, 0) translate(-50%, -50%)`;
        entry.lastX = placed.cx;
        entry.lastY = placed.cy;
      }
      if (entry.lastOpacity !== "1") {
        tag.style.opacity = "1";
        entry.lastOpacity = "1";
      }
    });

    renderer.render(scene, camera);

    if (!rm && canRender()) {
      rafId = requestAnimationFrame(animate);
    }
  }
  syncLoop();

  window.addEventListener("spof:langchange", syncLabelsLang);
  return { setMode, triggerOutage, resetCamera, syncLabelsLang };
}

/* ==========================================================================
   2. Leaderboard 3D Capability Space (Net Gain × Selectivity × Loss-Cut)
   ========================================================================== */
function computeCapability3DScale(models, baselines, splitKey) {
  const safeModels = Array.isArray(models) ? models : [];
  const safeBaselines = Array.isArray(baselines) ? baselines : [];

  const getSplit = (m) =>
    m && m.splits && m.splits[splitKey]
      ? m.splits[splitKey]
      : {
          delta_v: m?.base_delta_v,
          se: m?.base_se,
          trap_sel_plain: m?.trap_sel_plain,
          active_recall: m?.active_recall,
          underlying_probe_pct: m?.underlying_probe_pct,
        };

  const getBaselineDeltaV = (b) => {
    if (!b) return null;
    if (splitKey === "d2") return b.d2_delta_v ?? null;
    if (splitKey === "d3") return b.d3_delta_v ?? null;
    if (splitKey === "cold") return b.cold_delta_v ?? null;
    return b.base_delta_v ?? null;
  };

  const xVals = [];
  const absDeltaV = [];
  const zVals = [];

  for (const m of safeModels) {
    const sp = getSplit(m);
    const sel = Number(sp.trap_sel_plain);
    const dv = Number(sp.delta_v);
    const lc = Number(sp.active_recall);
    if (Number.isFinite(sel)) xVals.push(sel);
    if (Number.isFinite(dv)) absDeltaV.push(Math.abs(dv));
    if (Number.isFinite(lc)) zVals.push(lc);
  }

  let hasPlottedBaseline = false;
  for (const b of safeBaselines) {
    if (b && (b.key === "do_nothing" || b.key === "overcautious_all_red")) {
      const rawDv = getBaselineDeltaV(b);
      if (rawDv !== null && rawDv !== undefined && rawDv !== "" && typeof rawDv !== "boolean") {
        const dv = Number(rawDv);
        if (Number.isFinite(dv)) {
          absDeltaV.push(Math.abs(dv));
          hasPlottedBaseline = true;
        }
      }
    }
  }
  if (hasPlottedBaseline) {
    xVals.push(0);
  }

  // Dynamic X domain (Backup Selectivity, pp) with minimum span and padding
  const minXSpan = 20;
  let xMin = -20;
  let xMax = 60;
  if (xVals.length > 0) {
    const rawMin = Math.min(...xVals);
    const rawMax = Math.max(...xVals);
    const rawSpan = rawMax - rawMin;
    const span = Math.max(minXSpan, rawSpan);
    const pad = span * 0.12;
    if (rawSpan < minXSpan) {
      const mid = (rawMin + rawMax) / 2;
      xMin = mid - minXSpan / 2 - pad;
      xMax = mid + minXSpan / 2 + pad;
    } else {
      xMin = rawMin - pad;
      xMax = rawMax + pad;
    }
  }

  // Symmetric Y domain anchored at y = 0 ($0 Break-Even Plane) so top scores and cold lows never clip
  const maxAbsY = Math.max(450, ...absDeltaV) * 1.1;
  const yExtent = 2.0;

  // Dynamic Z domain (Loss-Cut Rate, %) covering at least [0, 100] and expanding if out of range
  let zMin = 0;
  let zMax = 100;
  if (zVals.length > 0) {
    const rawZMin = Math.min(...zVals);
    const rawZMax = Math.max(...zVals);
    if (rawZMin < zMin) zMin = rawZMin - Math.max(5, Math.abs(rawZMin) * 0.1);
    if (rawZMax > zMax) zMax = rawZMax + Math.max(5, (rawZMax - 100) * 0.1);
  }

  const xRange = xMax - xMin || 1;
  const zRange = zMax - zMin || 1;

  const mapX = (sel) => -3.0 + (((Number(sel) || 0) - xMin) / xRange) * 6.0;
  const mapY = (dv) => ((Number(dv) || 0) / maxAbsY) * yExtent;
  const mapZ = (lc) => -2.9 + (((Number(lc) || 0) - zMin) / zRange) * 5.8;

  return { xMin, xMax, maxAbsY, yExtent, zMin, zMax, mapX, mapY, mapZ, getSplit, getBaselineDeltaV };
}

export function initCapabilitySpace3D(stageId, opts = {}) {
  const stage = document.getElementById(stageId);
  if (!stage || !hasWebGL()) return null;

  const labelLayer = stage.querySelector(".three-label-layer");
  const tooltipEl = stage.querySelector(".three-tooltip");

  const initW = Math.max(1, stage.clientWidth);
  const initH = Math.max(1, stage.clientHeight);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, initW / initH, 0.1, 100);

  const renderer = createWebGLRenderer({ antialias: true, alpha: true });
  if (!renderer) return null;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(initW, initH);
  stage.insertBefore(renderer.domElement, stage.firstChild);

  scene.add(new THREE.AmbientLight(0xe4e4e7, 0.8));
  const dir = new THREE.DirectionalLight(0xffffff, 1.0);
  dir.position.set(6, 10, 6);
  scene.add(dir);

  const world = new THREE.Group();
  scene.add(world);

  // $0 Break-even glass plane + architectural grid
  const zeroGrid = new THREE.GridHelper(6.6, 12, 0x34d399, 0x22222c);
  zeroGrid.material.opacity = 0.52;
  zeroGrid.material.transparent = true;
  world.add(zeroGrid);

  const zeroPlane = new THREE.Mesh(
    new THREE.PlaneGeometry(6.6, 6.6),
    new THREE.MeshBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.14, side: THREE.DoubleSide })
  );
  zeroPlane.rotation.x = -Math.PI / 2;
  world.add(zeroPlane);

  // Subtle 3D bounding axes
  const axisMat = new THREE.LineBasicMaterial({ color: 0x3f3f4e, transparent: true, opacity: 0.7 });
  const makeAxis = (a, b) => world.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(...a), new THREE.Vector3(...b)]), axisMat));
  makeAxis([-3.3, 0, -3.3], [3.3, 0, -3.3]); // X: Backup Selectivity
  makeAxis([-3.3, -2.0, -3.3], [-3.3, 2.6, -3.3]); // Y: Net Gain ($k)
  makeAxis([-3.3, 0, -3.3], [-3.3, 0, 3.3]); // Z: Loss-Cut %

  // Fixed axis labels projected cleanly (ordered by display priority)
  const axisAnchors = [
    { pos: new THREE.Vector3(-3.65, 2.55, -3.3), en: "Y · Net Gain ($k) ↑", zh: "Y · 净收益 ($k) ↑" },
    { pos: new THREE.Vector3(3.1, 0.08, 3.1), en: "$0 Break-Even Plane", zh: "$0 盈亏平衡面" },
    { pos: new THREE.Vector3(-3.75, -0.2, 0.4), en: "Z · Loss-Cut Rate (%) →", zh: "Z · 主动止损率 (%) →" },
    { pos: new THREE.Vector3(0, -0.2, -3.75), en: "X · Backup Selectivity (+pp) →", zh: "X · 假备份辨别选择性 (+pp) →" },
  ];
  const axisEls = axisAnchors.map((a) => {
    const d = document.createElement("div");
    d.className = "three-node-tag muted";
    d.textContent = isZh() ? a.zh : a.en;
    if (labelLayer) labelLayer.appendChild(d);
    return { ...a, el: d, tagW: 0, tagH: 0, lastX: NaN, lastY: NaN, lastOpacity: "" };
  });

  const dataGroup = new THREE.Group();
  world.add(dataGroup);
  let pointEntries = [];
  let interactive = [];
  let labelMode = opts.initialLabelMode === "focus" ? "focus" : "top3";
  let selectedModelKey = null;

  function refreshTagMetrics() {
    pointEntries.forEach((entry) => measureTagEntry(entry, entry.el, 148, 22));
    axisEls.forEach((entry) => measureTagEntry(entry, entry.el, 150, 20));
  }
  refreshTagMetrics();

  function invalidateLabelCache() {
    pointEntries.forEach((entry) => {
      entry.lastX = NaN;
      entry.lastY = NaN;
      entry.lastOpacity = "";
    });
    axisEls.forEach((entry) => {
      entry.lastX = NaN;
      entry.lastY = NaN;
      entry.lastOpacity = "";
    });
  }

  function clearData() {
    while (dataGroup.children.length) {
      const c = dataGroup.children.pop();
      if (c.geometry) c.geometry.dispose();
      if (c.material) c.material.dispose();
    }
    pointEntries.forEach((p) => p.el && p.el.remove());
    pointEntries = [];
    interactive = [];
  }

  function setData(models, baselines, splitKey) {
    clearData();
    if (!models || !models.length) {
      invalidateLabelCache();
      requestRender();
      return;
    }

    const { mapX, mapY, mapZ, getSplit, getBaselineDeltaV } = computeCapability3DScale(models, baselines, splitKey);

    const rankedKeys = models
      .map((m) => {
        const sp = getSplit(m);
        const dv = Number(sp && sp.delta_v);
        return { key: m.key || m.label, dv: Number.isFinite(dv) ? dv : -Infinity };
      })
      .sort((a, b) => b.dv - a.dv);
    const rankByKey = new Map();
    rankedKeys.forEach((item, idx) => {
      if (!rankByKey.has(item.key)) rankByKey.set(item.key, idx);
    });
    if (selectedModelKey && !rankByKey.has(selectedModelKey)) {
      selectedModelKey = null;
      if (tooltipEl) tooltipEl.classList.remove("visible");
    }

    models.forEach((m) => {
      const sp = getSplit(m);
      const x = mapX(sp.trap_sel_plain);
      const y = mapY(sp.delta_v);
      const z = mapZ(sp.active_recall);
      const color = safeColor(m.color);
      const colorHex = parseInt(color.replace("#", ""), 16);

      // Vertical stem to $0 plane
      const stemPts = [new THREE.Vector3(x, 0, z), new THREE.Vector3(x, y, z)];
      const stem = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(stemPts),
        new THREE.LineBasicMaterial({ color: sp.delta_v >= 0 ? colorHex : 0xf87171, transparent: true, opacity: 0.65 })
      );
      dataGroup.add(stem);

      // Base ring on $0 plane
      const foot = new THREE.Mesh(
        new THREE.RingGeometry(0.08, 0.14, 20),
        new THREE.MeshBasicMaterial({ color: colorHex, side: THREE.DoubleSide, transparent: true, opacity: 0.7 })
      );
      foot.position.set(x, 0.01, z);
      foot.rotation.x = -Math.PI / 2;
      dataGroup.add(foot);

      // Glowing sphere for LLMs, octahedron for Decision Model Edition
      const orbGeo = m.is_decision_model ? new THREE.OctahedronGeometry(0.24, 0) : new THREE.SphereGeometry(0.22, 22, 22);
      const orb = new THREE.Mesh(
        orbGeo,
        new THREE.MeshStandardMaterial({
          color: colorHex,
          emissive: colorHex,
          emissiveIntensity: 0.42,
          roughness: 0.25,
          metalness: 0.25,
        })
      );
      orb.position.set(x, y, z);
      orb.userData = { model: m, sp };
      dataGroup.add(orb);
      interactive.push(orb);

      const tag = document.createElement("div");
      tag.className = "three-node-tag";
      tag.style.boxShadow = `0 0 0 1px ${color}`;
      const sign = sp.delta_v >= 0 ? "+" : "-";
      const shortName = m.label.replace(" (isoquant)", "");
      tag.textContent = `${shortName} (${sign}$${Math.abs(Math.round(sp.delta_v))}k)`;
      tag.style.opacity = "0";
      if (labelLayer) labelLayer.appendChild(tag);
      const modelKey = m.key || m.label;
      const rank = rankByKey.has(modelKey) ? rankByKey.get(modelKey) : 999;
      pointEntries.push({
        pos: orb.position,
        el: tag,
        modelKey,
        rank,
        isTop3: rank < 3,
        isBaseline: false,
        tagW: 0,
        tagH: 0,
        lastX: NaN,
        lastY: NaN,
        lastOpacity: "0",
      });
    });

    // Add non-AI reference floor markers (Do-Nothing / Pass All & OverCautious / Always Backup)
    if (baselines) {
      const refs = baselines.filter((b) => b.key === "do_nothing" || b.key === "overcautious_all_red");
      refs.forEach((b) => {
        const rawDv = getBaselineDeltaV(b);
        if (rawDv === null || rawDv === undefined || rawDv === "" || typeof rawDv === "boolean") return;
        const dv = Number(rawDv);
        if (!Number.isFinite(dv)) return;
        const y = mapY(dv);
        const x = mapX(0);
        const z = mapZ(0);
        const box = new THREE.Mesh(
          new THREE.BoxGeometry(0.22, 0.22, 0.22),
          new THREE.MeshStandardMaterial({ color: 0xf87171, emissive: 0xef4444, emissiveIntensity: 0.35 })
        );
        box.position.set(x, y, z);
        dataGroup.add(box);
        const stem = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(x, 0, z), new THREE.Vector3(x, y, z)]),
          new THREE.LineBasicMaterial({ color: 0xf87171, transparent: true, opacity: 0.4 })
        );
        dataGroup.add(stem);

        const tag = document.createElement("div");
        tag.className = "three-node-tag danger";
        const nm = b.key === "do_nothing" ? (isZh() ? "全部拒签" : "Pass All") : (isZh() ? "全加备份" : "Always Backup");
        tag.textContent = `${nm} (${dv >= 0 ? "+" : "-"}$${Math.abs(Math.round(dv))}k)`;
        tag.style.opacity = "0";
        if (labelLayer) labelLayer.appendChild(tag);
        pointEntries.push({
          pos: box.position,
          el: tag,
          modelKey: b.key,
          rank: 999,
          isTop3: false,
          isBaseline: true,
          tagW: 0,
          tagH: 0,
          lastX: NaN,
          lastY: NaN,
          lastOpacity: "0",
        });
      });
    }

    refreshTagMetrics();
    invalidateLabelCache();
    requestRender();
  }

  function getDefaultRadius(w, h) {
    if (w < 680) {
      const aspect = Math.max(0.65, w / Math.max(1, h));
      return Math.min(17.5, Math.max(11.2, 15.6 / aspect));
    }
    return 11.2;
  }

  // Orbit controls
  const sph = { theta: 0.62, phi: 1.05, radius: getDefaultRadius(initW, initH) };
  const tgt = { ...sph };
  let dragging = false, lx = 0, ly = 0, movedDist = 0;
  let hoveredModelKey = null;
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2(-9, -9);

  function renderModelTooltip(model, sp, clientX, clientY, rect) {
    if (!tooltipEl || !model || !sp || !rect) return;
    const zh = isZh();
    const t = (key, fallback) =>
      window.SPOF_I18N && typeof window.SPOF_I18N.t === "function" ? window.SPOF_I18N.t(key, fallback) : fallback;
    const utils = window.SPOF_LEADERBOARD_UTILS || {};
    const toFinite = (v) => {
      if (v === "" || v === null || v === undefined || typeof v === "boolean") return null;
      if (typeof v === "string" && v.trim() === "") return null;
      const n = Number(v);
      return Number.isFinite(n) ? n : null;
    };
    const fmtK = (v) => (
      v !== null && v !== undefined && v !== "" && Number.isFinite(Number(v))
        ? `${Number(v) >= 0 ? "+" : "-"}$${Math.abs(Number(v)).toFixed(1)}k`
        : "—"
    );
    const probeStr = model.is_full_context
      ? (zh ? "全量披露" : "Full-Ctx")
      : Number.isFinite(sp.underlying_probe_pct)
      ? `${Number(sp.underlying_probe_pct).toFixed(1)}%`
      : "—";
    const trapStr = Number.isFinite(sp.trap_sel_plain)
      ? `${sp.trap_sel_plain >= 0 ? "+" : ""}${Number(sp.trap_sel_plain).toFixed(1)}pp`
      : "—";
    const recallStr = Number.isFinite(sp.active_recall)
      ? `${Number(sp.active_recall).toFixed(1)}%`
      : "—";
    const costInfo = typeof utils.normalizeCost === "function"
      ? utils.normalizeCost(model)
      : (() => {
          const usd = toFinite(model.est_usd);
          if (usd !== null) return { usd, converted: false, nativeRmb: null };
          const rmb = toFinite(model.est_rmb);
          if (rmb !== null) return { usd: rmb / 7.25, converted: true, nativeRmb: rmb };
          return null;
        })();
    const fmtCostFn = typeof utils.fmtCost === "function"
      ? utils.fmtCost
      : (ci) => (ci ? `${ci.converted ? "~" : ""}$${ci.usd.toFixed(2)}` : "—");
    const costStr = costInfo
      ? `${fmtCostFn(costInfo)}${costInfo.converted ? ` (¥${costInfo.nativeRmb.toFixed(2)})` : ""}`
      : "—";
    const tokensStr = typeof utils.fmtTokens === "function"
      ? utils.fmtTokens(model.total_tokens_m)
      : (() => {
          const n = toFinite(model.total_tokens_m);
          return n === null ? "—" : `${n.toFixed(2)}M`;
        })();
    const cacheStr = typeof utils.fmtCacheHit === "function"
      ? utils.fmtCacheHit(model.cache_hit_pct)
      : (() => {
          const n = toFinite(model.cache_hit_pct);
          return n === null ? "—" : `${n.toFixed(1)}%`;
        })();
    const costLabel = t("lb.tt.cost", zh ? "运行成本 (全 64 局)" : "Run Cost (All 64)");
    const tokensLabel = t("lb.tt.tokens", zh ? "总 Token (全 64 局)" : "Tokens (All 64)");
    const cacheLabel = t("lb.tt.cache", zh ? "缓存命中率" : "Cache Hit %");
    tooltipEl.innerHTML = `
      <div class="tt-head"><span>${esc(model.label)}</span><span class="dot" style="background:${safeColor(model.color)}"></span></div>
      <div class="tt-grid">
        <span class="tt-k">${zh ? "净收益 (ΔV)" : "Net Gain (ΔV)"}</span><span class="tt-v">${fmtK(sp.delta_v)}</span>
        <span class="tt-k">${zh ? "假备份选择性" : "Backup Selectivity"}</span><span class="tt-v">${trapStr}</span>
        <span class="tt-k">${zh ? "主动止损率" : "Loss-Cut Rate"}</span><span class="tt-v">${recallStr}</span>
        <span class="tt-k">${zh ? "一手文档占比" : "Primary-Doc %"}</span><span class="tt-v">${esc(probeStr)}</span>
        <span class="tt-k">${esc(costLabel)}</span><span class="tt-v">${esc(costStr)}</span>
        <span class="tt-k">${esc(tokensLabel)}</span><span class="tt-v">${esc(tokensStr)}</span>
        <span class="tt-k">${esc(cacheLabel)}</span><span class="tt-v">${esc(cacheStr)}</span>
      </div>`;
    const ttW = tooltipEl.offsetWidth || 250;
    const ttH = tooltipEl.offsetHeight || 180;
    const maxLeft = Math.max(12, rect.width - ttW - 12);
    const maxTop = Math.max(12, rect.height - ttH - 12);
    tooltipEl.style.left = `${Math.min(maxLeft, Math.max(12, clientX - rect.left + 14))}px`;
    tooltipEl.style.top = `${Math.min(maxTop, Math.max(12, clientY - rect.top - 12))}px`;
    tooltipEl.classList.add("visible");
  }

  stage.addEventListener("pointerdown", (e) => {
    if (e.target && typeof e.target.closest === "function" && e.target.closest("button")) return;
    dragging = true;
    movedDist = 0;
    lx = e.clientX;
    ly = e.clientY;
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    const rect = stage.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    if (dragging) {
      const dx = e.clientX - lx;
      const dy = e.clientY - ly;
      movedDist += Math.hypot(dx, dy);
      tgt.theta -= dx * 0.0075;
      tgt.phi = Math.max(0.45, Math.min(1.42, tgt.phi - dy * 0.0065));
      lx = e.clientX;
      ly = e.clientY;
      requestRender();
      return;
    }
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(interactive, false);
    if (hits.length && tooltipEl) {
      const { model, sp } = hits[0].object.userData;
      renderModelTooltip(model, sp, e.clientX, e.clientY, rect);
      stage.style.cursor = "pointer";
      const nextKey = model.key || model.label;
      if (hoveredModelKey !== nextKey) {
        hoveredModelKey = nextKey;
        requestRender();
      }
    } else if (tooltipEl) {
      if (!selectedModelKey) {
        tooltipEl.classList.remove("visible");
      }
      stage.style.cursor = "grab";
      if (hoveredModelKey !== null) {
        hoveredModelKey = null;
        requestRender();
      }
    }
  });
  stage.addEventListener("pointerup", (e) => {
    const wasTap = dragging && movedDist < 6;
    dragging = false;
    if (!wasTap) return;
    const rect = stage.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(interactive, false);
    if (hits.length) {
      const { model, sp } = hits[0].object.userData;
      const nextKey = model.key || model.label;
      if (selectedModelKey === nextKey) {
        selectedModelKey = null;
        if (tooltipEl) tooltipEl.classList.remove("visible");
      } else {
        selectedModelKey = nextKey;
        renderModelTooltip(model, sp, e.clientX, e.clientY, rect);
      }
      requestRender();
    } else if (selectedModelKey !== null) {
      selectedModelKey = null;
      if (tooltipEl) tooltipEl.classList.remove("visible");
      requestRender();
    }
  });
  stage.addEventListener("pointerleave", () => {
    dragging = false;
    hoveredModelKey = null;
    if (!selectedModelKey && tooltipEl) tooltipEl.classList.remove("visible");
    requestRender();
  });

  let stageWidth = stage.clientWidth;
  let stageHeight = stage.clientHeight;
  let visible = "IntersectionObserver" in window ? isElementInViewport(stage) : true;
  let active = true;
  let rafId = null;

  function canRender() {
    return visible && active && !document.hidden && stageWidth >= 10 && stageHeight >= 10;
  }

  function stopLoop() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  function requestRender() {
    if (!canRender()) {
      stopLoop();
      return;
    }
    if (rafId === null) {
      rafId = requestAnimationFrame(animate);
    }
  }

  function syncLoop() {
    if (!canRender()) {
      stopLoop();
      return;
    }
    requestRender();
  }

  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => {
      const entry = entries[entries.length - 1];
      const nextVisible = Boolean(entry && entry.isIntersecting);
      if (nextVisible && !visible) invalidateLabelCache();
      visible = nextVisible;
      syncLoop();
    }, { threshold: 0.02 }).observe(stage);
  }

  document.addEventListener("visibilitychange", syncLoop);
  reducedMotionListeners.add((rm) => {
    if (rm) {
      stopLoop();
      requestRender();
    } else {
      syncLoop();
    }
  });

  function updateSize() {
    stageWidth = stage.clientWidth;
    stageHeight = stage.clientHeight;
    if (stageWidth < 10 || stageHeight < 10) {
      stopLoop();
      return;
    }
    tgt.radius = getDefaultRadius(stageWidth, stageHeight);
    camera.aspect = stageWidth / stageHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(stageWidth, stageHeight);
    refreshTagMetrics();
    invalidateLabelCache();
    syncLoop();
  }

  if (typeof ResizeObserver === "function") {
    new ResizeObserver(updateSize).observe(stage);
  } else {
    window.addEventListener("resize", updateSize, { passive: true });
  }

  let contextLost = false;
  if (renderer.domElement && typeof renderer.domElement.addEventListener === "function") {
    renderer.domElement.addEventListener(
      "webglcontextlost",
      (event) => {
        if (event && typeof event.preventDefault === "function") event.preventDefault();
        contextLost = true;
        cachedWebGL = false;
        stopLoop();
        if (labelLayer) labelLayer.style.display = "none";
        if (renderer.domElement && renderer.domElement.style) {
          renderer.domElement.style.display = "none";
        }
        if (typeof opts.onContextLost === "function") opts.onContextLost(event);
      },
      false
    );
  }

  const proj = new THREE.Vector3();
  const clock = new THREE.Clock();
  function animate() {
    rafId = null;
    if (contextLost || !canRender()) return;
    const t = clock.getElapsedTime();
    const rm = reducedMotion();

    if (rm) {
      sph.theta = tgt.theta;
      sph.phi = tgt.phi;
      sph.radius = tgt.radius;
    } else {
      if (!dragging) {
        tgt.theta += Math.sin(t * 0.2) * 0.0004;
      }
      sph.theta += (tgt.theta - sph.theta) * 0.08;
      sph.phi += (tgt.phi - sph.phi) * 0.08;
      sph.radius += (tgt.radius - sph.radius) * 0.08;
    }

    camera.position.set(
      sph.radius * Math.sin(sph.phi) * Math.sin(sph.theta),
      sph.radius * Math.cos(sph.phi),
      sph.radius * Math.sin(sph.phi) * Math.cos(sph.theta)
    );
    camera.lookAt(0, 0.25, 0);

    const placedBoxes = [];
    const pad = { left: 8, right: 8, top: 8, bottom: 8 };
    const hideEntry = (entry) => {
      if (entry.lastOpacity !== "0") {
        entry.el.style.opacity = "0";
        entry.lastOpacity = "0";
      }
    };
    const projectEntry = (entry, dy = 0, offsets = [[0, 0]]) => {
      proj.copy(entry.pos);
      proj.y += dy;
      proj.project(camera);
      if (proj.z >= 1) {
        hideEntry(entry);
        return false;
      }
      const sx = (proj.x * 0.5 + 0.5) * stageWidth;
      const sy = (-proj.y * 0.5 + 0.5) * stageHeight;
      const w = entry.tagW || 148;
      const h = entry.tagH || 22;
      let placed = null;
      for (let i = 0; i < offsets.length; i++) {
        placed = tryPlaceTag(sx + offsets[i][0], sy + offsets[i][1], w, h, stageWidth, stageHeight, placedBoxes, pad, 4);
        if (placed) break;
      }
      if (!placed) {
        hideEntry(entry);
        return false;
      }
      if (placed.cx !== entry.lastX || placed.cy !== entry.lastY) {
        entry.el.style.transform = `translate3d(${placed.cx}px, ${placed.cy}px, 0) translate(-50%, -50%)`;
        entry.lastX = placed.cx;
        entry.lastY = placed.cy;
      }
      if (entry.lastOpacity !== "1") {
        entry.el.style.opacity = "1";
        entry.lastOpacity = "1";
      }
      return true;
    };

    const prioritizedPoints = [];
    pointEntries.forEach((entry) => {
      const isHovered = hoveredModelKey !== null && entry.modelKey === hoveredModelKey;
      const isSelected = selectedModelKey !== null && entry.modelKey === selectedModelKey;
      const isDefaultVisible = labelMode === "top3" && entry.isTop3;
      if (isHovered || isSelected || isDefaultVisible) {
        const prio = isHovered ? 0 : isSelected ? 1 : 2 + entry.rank;
        prioritizedPoints.push({ entry, prio });
      } else {
        hideEntry(entry);
      }
    });
    prioritizedPoints.sort((a, b) => a.prio - b.prio);
    const modelOffsets = [
      [0, 0],
      [0, -26],
      [0, 34],
      [88, -14],
      [-88, -14],
      [88, 20],
      [-88, 20],
      [0, -52],
      [0, 56],
      [130, 0],
      [-130, 0],
    ];
    prioritizedPoints.forEach(({ entry }) => projectEntry(entry, 0.4, modelOffsets));
    axisEls.forEach((a) => projectEntry(a, 0, [[0, 0]]));

    renderer.render(scene, camera);

    if (!rm && canRender()) {
      rafId = requestAnimationFrame(animate);
    }
  }
  syncLoop();

  window.addEventListener("spof:langchange", () => {
    axisEls.forEach((a) => { a.el.textContent = isZh() ? a.zh : a.en; });
    refreshTagMetrics();
    invalidateLabelCache();
    requestRender();
  });

  return {
    setData,
    setLabelMode: (nextMode) => {
      labelMode = nextMode === "focus" ? "focus" : "top3";
      invalidateLabelCache();
      requestRender();
    },
    resize: updateSize,
    reset: () => {
      Object.assign(tgt, { theta: 0.62, phi: 1.05, radius: getDefaultRadius(stageWidth || initW, stageHeight || initH) });
      requestRender();
    },
    setActive: (nextActive) => {
      active = Boolean(nextActive);
      if (!active) {
        stopLoop();
      } else {
        stageWidth = stage.clientWidth;
        stageHeight = stage.clientHeight;
        visible = "IntersectionObserver" in window ? isElementInViewport(stage) : true;
        invalidateLabelCache();
        syncLoop();
      }
    },
  };
}

initCapabilitySpace3D.computeScale = computeCapability3DScale;
