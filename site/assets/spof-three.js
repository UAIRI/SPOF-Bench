/* ==========================================================================
   SPOF-Bench Three.js Interactive Visualizations (Self-hosted ES Module)
   Matches Cloudflare Kumo UI dark-mode aesthetic: restrained obsidian glass,
   hairline grids, surgical emerald/crimson/cobalt optical fibers, crisp
   projected HTML telemetry labels, IntersectionObserver GPU pause.
   ========================================================================== */

import * as THREE from "./vendor/three.module.min.js";

const isZh = () => Boolean(window.SPOF_I18N && window.SPOF_I18N.getLang() === "zh");
const reducedMotionQuery = typeof window !== "undefined" && window.matchMedia
  ? window.matchMedia("(prefers-reduced-motion: reduce)")
  : null;
let prefersReducedMotion = Boolean(reducedMotionQuery && reducedMotionQuery.matches);
const reducedMotionListeners = new Set();

function handleReducedMotionChange(e) {
  prefersReducedMotion = Boolean(e.matches);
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
const esc = (s) => (window.SPOF && window.SPOF.esc ? window.SPOF.esc(s) : String(s ?? ""));
const safeColor = (value, fallback = "#60a5fa") =>
  window.SPOF && window.SPOF.safeColor ? window.SPOF.safeColor(value, fallback) : fallback;

function hasWebGL() {
  try {
    const c = document.createElement("canvas");
    return Boolean(window.WebGLRenderingContext && (c.getContext("webgl2") || c.getContext("webgl")));
  } catch {
    return false;
  }
}

/* ==========================================================================
   1. Subtle Hero Ambient 3D Obsidian Dependency Lattice (#hero-three-bg)
   ========================================================================== */
export function initHeroAmbientLattice(containerId) {
  const el = document.getElementById(containerId);
  if (!el || !hasWebGL()) return;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, el.clientWidth / Math.max(1, el.clientHeight), 0.1, 100);
  camera.position.set(0, 1.4, 9.5);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "low-power" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(el.clientWidth, el.clientHeight);
  el.appendChild(renderer.domElement);

  const root = new THREE.Group();
  scene.add(root);

  // Architectural recessed floor grid
  const grid = new THREE.GridHelper(22, 26, 0x26262f, 0x181820);
  grid.position.y = -2.2;
  grid.material.opacity = 0.55;
  grid.material.transparent = true;
  root.add(grid);

  // Two subtle depth layers of dependency nodes (strictly green & red — no blue!)
  const nodes = [];
  const nodeGeo = new THREE.OctahedronGeometry(0.085, 0);
  const okMat = new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.78 });
  const redMat = new THREE.MeshBasicMaterial({ color: 0xf87171, transparent: true, opacity: 0.88 });

  const seedPts = [
    [-5.8, 1.2, -1.6], [-4.2, 1.3, -0.6], [-2.5, 1.1, -1.4], [-1.0, 1.3, -0.4],
    [1.1, 1.2, -0.8], [2.7, 1.3, -1.5], [4.3, 1.1, -0.5], [5.9, 1.2, -1.3],
    [-4.8, -0.9, -1.1], [-1.7, -0.9, -1.0], [1.8, -0.9, -1.2], [4.9, -0.9, -1.0],
  ];
  seedPts.forEach((p, i) => {
    const isSpofBranch = i === 4 || i === 5 || i === 6 || i === 10;
    const isSpofCore = i === 10;
    const m = new THREE.Mesh(nodeGeo, isSpofBranch ? redMat : okMat);
    m.position.set(p[0], p[1], p[2]);
    if (isSpofCore) m.scale.setScalar(1.45);
    root.add(m);
    nodes.push(m);
  });

  // Subtle curved links + travelling optical pulses (emerald green & crimson red only)
  const links = [
    [0, 8, 0x34d399], [1, 8, 0x34d399],
    [2, 9, 0x34d399], [3, 9, 0x34d399],
    [4, 10, 0xf87171], [5, 10, 0xf87171], [6, 10, 0xf87171],
    [7, 11, 0x34d399],
  ];
  const curves = [];
  const pulses = [];
  const pulseGeo = new THREE.SphereGeometry(0.055, 8, 8);

  links.forEach(([aIdx, bIdx, hex], i) => {
    const a = nodes[aIdx].position;
    const b = nodes[bIdx].position;
    const mid = new THREE.Vector3((a.x + b.x) * 0.5, (a.y + b.y) * 0.5 - 0.15, (a.z + b.z) * 0.5 + 0.35);
    const curve = new THREE.QuadraticBezierCurve3(a.clone(), mid, b.clone());
    const pts = curve.getPoints(24);
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineBasicMaterial({ color: hex, transparent: true, opacity: hex === 0xf87171 ? 0.34 : 0.22 });
    root.add(new THREE.Line(geo, mat));
    curves.push(curve);

    const pMesh = new THREE.Mesh(pulseGeo, new THREE.MeshBasicMaterial({ color: hex, transparent: true, opacity: 0.85 }));
    curve.getPoint((i * 0.17) % 1, pMesh.position);
    root.add(pMesh);
    pulses.push({ mesh: pMesh, curve, offset: i * 0.17, speed: hex === 0xf87171 ? 0.22 : 0.14 });
  });

  // Subtle radar ring around the single SPOF node
  const ringGeo = new THREE.RingGeometry(0.22, 0.25, 32);
  const ringMat = new THREE.MeshBasicMaterial({ color: 0xf87171, side: THREE.DoubleSide, transparent: true, opacity: 0.35 });
  const ring = new THREE.Mesh(ringGeo, ringMat);
  ring.position.copy(nodes[10].position);
  ring.rotation.x = -Math.PI / 2;
  root.add(ring);

  let targetX = 0, targetY = 0;
  window.addEventListener("pointermove", (e) => {
    targetX = ((e.clientX / window.innerWidth) - 0.5) * 0.6;
    targetY = ((e.clientY / window.innerHeight) - 0.5) * 0.35;
  }, { passive: true });

  let stageWidth = el.clientWidth;
  let stageHeight = el.clientHeight;
  let visible = !("IntersectionObserver" in window);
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

  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => {
      const entry = entries[entries.length - 1];
      visible = Boolean(entry && entry.isIntersecting);
      syncLoop();
    }, { threshold: 0.02 }).observe(el);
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

  const ro = new ResizeObserver(() => {
    stageWidth = el.clientWidth;
    stageHeight = el.clientHeight;
    if (stageWidth <= 0 || stageHeight <= 0) {
      stopLoop();
      return;
    }
    camera.aspect = stageWidth / stageHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(stageWidth, stageHeight);
    syncLoop();
  });
  ro.observe(el);

  const clock = new THREE.Clock();
  function animate() {
    rafId = null;
    if (!canRender()) return;
    const t = clock.getElapsedTime();
    const rm = reducedMotion();

    if (rm) {
      camera.position.x = targetX * 1.4;
      camera.position.y = 1.35 - targetY * 0.9;
    } else {
      camera.position.x += (targetX * 1.4 - camera.position.x) * 0.035;
      camera.position.y += (1.35 - targetY * 0.9 - camera.position.y) * 0.035;
    }
    camera.lookAt(0, 0.15, -1);

    if (!rm) {
      root.rotation.y = Math.sin(t * 0.12) * 0.05;
      pulses.forEach((p) => {
        const u = (t * p.speed + p.offset) % 1;
        p.curve.getPoint(u, p.mesh.position);
      });
      const rs = 1 + (t * 0.65) % 1.9;
      ring.scale.setScalar(rs);
      ringMat.opacity = Math.max(0, 0.38 * (1 - ((t * 0.65) % 1.9) / 1.9));
    }
    renderer.render(scene, camera);

    if (!rm && canRender()) {
      rafId = requestAnimationFrame(animate);
    }
  }
  syncLoop();
}

/* ==========================================================================
   2. Interactive 3D Multi-Hop Supply-Chain X-Ray Explorer
   Modes: "d2" (1-Hop) | "d3" (2-Hop) | "switch" (Silent Switch) | "paper" (Fog)
   Features: Drag-to-orbit, Raycaster hover tooltip, Click-to-probe, Trigger Outage
   ========================================================================== */
export function initSupplyChain3D(stageId, opts = {}) {
  const stage = document.getElementById(stageId);
  if (!stage || !hasWebGL()) return null;

  const labelLayer = stage.querySelector(".three-label-layer");
  const tooltipEl = stage.querySelector(".three-tooltip");
  const statusEl = stage.querySelector(".three-hud-status");

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, stage.clientWidth / Math.max(1, stage.clientHeight), 0.1, 100);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(stage.clientWidth, stage.clientHeight);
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

    nodeMap[spec.id] = { spec, mesh, rim, tag, baseColor: mat.color.getHex(), lastX: NaN, lastY: NaN, lastOpacity: "" };
  });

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
    requestRender();
  }

  // Orbit & pointer raycasting state
  const defaultSpherical = { theta: 0.28, phi: 1.12, radius: 10.6 };
  const spherical = { ...defaultSpherical };
  const targetSph = { ...defaultSpherical };
  let dragging = false, lastX = 0, lastY = 0, movedDist = 0;

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2(-9, -9);

  stage.addEventListener("pointerdown", (e) => {
    dragging = true;
    movedDist = 0;
    lastX = e.clientX;
    lastY = e.clientY;
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    const rect = stage.getBoundingClientRect();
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
      tooltipEl.innerHTML = `<div class="tt-head"><span>${title}</span><span class="mono" style="font-size:11px;color:var(--text-color-kumo-subtle)">L${spec.layer}</span></div><div style="color:var(--ink-2);margin-bottom:4px;">${role}</div><div style="font-size:11.5px;color:var(--text-color-kumo-subtle);">${extra}</div>`;
      const lx = Math.min(rect.width - 260, Math.max(12, e.clientX - rect.left + 14));
      const ly = Math.min(rect.height - 96, Math.max(12, e.clientY - rect.top - 12));
      tooltipEl.style.left = `${lx}px`;
      tooltipEl.style.top = `${ly}px`;
      tooltipEl.classList.add("visible");
    } else if (tooltipEl) {
      tooltipEl.classList.remove("visible");
      stage.style.cursor = dragging ? "grabbing" : "grab";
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
    Object.assign(targetSph, defaultSpherical);
    requestRender();
  }

  let stageWidth = stage.clientWidth;
  let stageHeight = stage.clientHeight;
  let visible = !("IntersectionObserver" in window);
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

  const ro = new ResizeObserver(() => {
    stageWidth = stage.clientWidth;
    stageHeight = stage.clientHeight;
    if (stageWidth <= 0 || stageHeight <= 0) {
      stopLoop();
      return;
    }
    camera.aspect = stageWidth / stageHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(stageWidth, stageHeight);
    invalidateLabelCache();
    syncLoop();
  });
  ro.observe(stage);

  const clock = new THREE.Clock();
  const projVec = new THREE.Vector3();

  function animate() {
    rafId = null;
    if (!canRender()) return;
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

    // Project 3D node positions to crisp HTML tags on the compositor thread
    Object.values(nodeMap).forEach((entry) => {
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
      const sx = Math.round((projVec.x * 0.5 + 0.5) * stageWidth);
      const sy = Math.round((-projVec.y * 0.5 + 0.5) * stageHeight);
      const opacity = projVec.z < 1 ? "1" : "0";
      if (sx !== entry.lastX || sy !== entry.lastY) {
        tag.style.transform = `translate3d(${sx}px, ${sy}px, 0) translate(-50%, -50%)`;
        entry.lastX = sx;
        entry.lastY = sy;
      }
      if (opacity !== entry.lastOpacity) {
        tag.style.opacity = opacity;
        entry.lastOpacity = opacity;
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
   3. Leaderboard 3D Capability Space (Net Gain × Selectivity × Loss-Cut)
   ========================================================================== */
export function initCapabilitySpace3D(stageId) {
  const stage = document.getElementById(stageId);
  if (!stage || !hasWebGL()) return null;

  const labelLayer = stage.querySelector(".three-label-layer");
  const tooltipEl = stage.querySelector(".three-tooltip");

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, stage.clientWidth / Math.max(1, stage.clientHeight), 0.1, 100);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(stage.clientWidth, stage.clientHeight);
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

  // Fixed axis labels projected cleanly
  const axisAnchors = [
    { pos: new THREE.Vector3(0, -0.2, -3.75), en: "X · Backup Selectivity (+pp) →", zh: "X · 假备份辨别选择性 (+pp) →" },
    { pos: new THREE.Vector3(-3.65, 2.55, -3.3), en: "Y · Net Gain ($k) ↑", zh: "Y · 净收益 ($k) ↑" },
    { pos: new THREE.Vector3(-3.75, -0.2, 0.4), en: "Z · Loss-Cut Rate (%) →", zh: "Z · 主动止损率 (%) →" },
    { pos: new THREE.Vector3(3.1, 0.08, 3.1), en: "$0 Break-Even Plane", zh: "$0 盈亏平衡面" },
  ];
  const axisEls = axisAnchors.map((a) => {
    const d = document.createElement("div");
    d.className = "three-node-tag muted";
    d.textContent = isZh() ? a.zh : a.en;
    if (labelLayer) labelLayer.appendChild(d);
    return { ...a, el: d, lastX: NaN, lastY: NaN, lastOpacity: "" };
  });

  const dataGroup = new THREE.Group();
  world.add(dataGroup);
  let pointEntries = [];
  let interactive = [];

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
    if (!models || !models.length) return;

    const getSplit = (m) => (m.splits && m.splits[splitKey]) ? m.splits[splitKey] : {
      delta_v: m.base_delta_v, se: m.base_se, trap_sel_plain: m.trap_sel_plain,
      active_recall: m.active_recall, underlying_probe_pct: m.underlying_probe_pct
    };

    const mapX = (sel) => Math.max(-3.0, Math.min(3.0, ((Number(sel) || 0) - 20) / 40 * 3.0));
    const mapY = (dv) => Math.max(-1.95, Math.min(2.45, (Number(dv) || 0) / 450 * 2.15));
    const mapZ = (lc) => Math.max(-3.0, Math.min(3.0, ((Number(lc) || 0) - 50) / 50 * 2.9));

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
      if (labelLayer) labelLayer.appendChild(tag);
      pointEntries.push({ pos: orb.position, el: tag, lastX: NaN, lastY: NaN, lastOpacity: "" });
    });

    // Add non-AI reference floor markers (Do-Nothing / Pass All & OverCautious / Always Backup)
    if (baselines) {
      const refs = baselines.filter((b) => b.key === "do_nothing" || b.key === "overcautious_all_red");
      refs.forEach((b, idx) => {
        const dv =
          splitKey === "d2" && b.d2_delta_v !== undefined
            ? b.d2_delta_v
            : splitKey === "d3" && b.d3_delta_v !== undefined
              ? b.d3_delta_v
              : splitKey === "cold" && b.cold_delta_v !== undefined
                ? b.cold_delta_v
                : b.base_delta_v;
        const y = mapY(dv);
        const x = idx === 0 ? -2.2 : -1.1;
        const z = -2.4;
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
        if (labelLayer) labelLayer.appendChild(tag);
        pointEntries.push({ pos: box.position, el: tag, lastX: NaN, lastY: NaN, lastOpacity: "" });
      });
    }

    invalidateLabelCache();
    requestRender();
  }

  // Orbit controls
  const sph = { theta: 0.62, phi: 1.05, radius: 11.2 };
  const tgt = { ...sph };
  let dragging = false, lx = 0, ly = 0;
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2(-9, -9);

  stage.addEventListener("pointerdown", (e) => {
    if (e.target && e.target.closest("button")) return;
    dragging = true; lx = e.clientX; ly = e.clientY;
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    const rect = stage.getBoundingClientRect();
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    if (dragging) {
      tgt.theta -= (e.clientX - lx) * 0.0075;
      tgt.phi = Math.max(0.45, Math.min(1.42, tgt.phi - (e.clientY - ly) * 0.0065));
      lx = e.clientX; ly = e.clientY;
      requestRender();
      return;
    }
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(interactive, false);
    if (hits.length && tooltipEl) {
      const { model, sp } = hits[0].object.userData;
      const zh = isZh();
      const fmtK = (v) => `${v >= 0 ? "+" : "-"}$${Math.abs(Number(v)).toFixed(1)}k`;
      const probeStr = (model.is_full_context || sp.underlying_probe_pct === null)
        ? (zh ? "全量披露" : "Full-Ctx")
        : `${Number(sp.underlying_probe_pct).toFixed(1)}%`;
      tooltipEl.innerHTML = `
        <div class="tt-head"><span>${esc(model.label)}</span><span class="dot" style="background:${safeColor(model.color)}"></span></div>
        <div class="tt-grid">
          <span class="tt-k">${zh ? "净收益 (ΔV)" : "Net Gain (ΔV)"}</span><span class="tt-v">${fmtK(sp.delta_v)}</span>
          <span class="tt-k">${zh ? "假备份选择性" : "Backup Selectivity"}</span><span class="tt-v">${sp.trap_sel_plain >= 0 ? "+" : ""}${Number(sp.trap_sel_plain).toFixed(1)}pp</span>
          <span class="tt-k">${zh ? "主动止损率" : "Loss-Cut Rate"}</span><span class="tt-v">${Number(sp.active_recall).toFixed(1)}%</span>
          <span class="tt-k">${zh ? "一手文档占比" : "Primary-Doc %"}</span><span class="tt-v">${esc(probeStr)}</span>
        </div>`;
      tooltipEl.style.left = `${Math.min(rect.width - 250, Math.max(12, e.clientX - rect.left + 14))}px`;
      tooltipEl.style.top = `${Math.min(rect.height - 120, Math.max(12, e.clientY - rect.top - 12))}px`;
      tooltipEl.classList.add("visible");
      stage.style.cursor = "pointer";
    } else if (tooltipEl) {
      tooltipEl.classList.remove("visible");
      stage.style.cursor = "grab";
    }
  });
  stage.addEventListener("pointerup", () => { dragging = false; });
  stage.addEventListener("pointerleave", () => { dragging = false; if (tooltipEl) tooltipEl.classList.remove("visible"); });

  let stageWidth = stage.clientWidth;
  let stageHeight = stage.clientHeight;
  let visible = !("IntersectionObserver" in window);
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
    camera.aspect = stageWidth / stageHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(stageWidth, stageHeight);
    invalidateLabelCache();
    syncLoop();
  }

  const ro = new ResizeObserver(updateSize);
  ro.observe(stage);

  const proj = new THREE.Vector3();
  const clock = new THREE.Clock();
  function animate() {
    rafId = null;
    if (!canRender()) return;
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

    const projectEntry = (entry, dy = 0) => {
      proj.copy(entry.pos);
      proj.y += dy;
      proj.project(camera);
      const sx = Math.round((proj.x * 0.5 + 0.5) * stageWidth);
      const sy = Math.round((-proj.y * 0.5 + 0.5) * stageHeight);
      const opacity = proj.z < 1 ? "1" : "0";
      if (sx !== entry.lastX || sy !== entry.lastY) {
        entry.el.style.transform = `translate3d(${sx}px, ${sy}px, 0) translate(-50%, -50%)`;
        entry.lastX = sx;
        entry.lastY = sy;
      }
      if (opacity !== entry.lastOpacity) {
        entry.el.style.opacity = opacity;
        entry.lastOpacity = opacity;
      }
    };
    pointEntries.forEach((p) => projectEntry(p, 0.4));
    axisEls.forEach((a) => projectEntry(a, 0));

    renderer.render(scene, camera);

    if (!rm && canRender()) {
      rafId = requestAnimationFrame(animate);
    }
  }
  syncLoop();

  window.addEventListener("spof:langchange", () => {
    axisEls.forEach((a) => { a.el.textContent = isZh() ? a.zh : a.en; });
    requestRender();
  });

  return {
    setData,
    resize: updateSize,
    reset: () => {
      Object.assign(tgt, { theta: 0.62, phi: 1.05, radius: 11.2 });
      requestRender();
    },
    setActive: (nextActive) => {
      active = Boolean(nextActive);
      if (!active) {
        stopLoop();
      } else {
        invalidateLabelCache();
        syncLoop();
      }
    },
  };
}

/* ==========================================================================
   Auto-bootstrap on pages that include data attributes or known stage IDs
   ========================================================================== */
window.addEventListener("DOMContentLoaded", () => {
  // 1. Hero ambient lattice on Home
  if (document.getElementById("hero-three-bg")) {
    initHeroAmbientLattice("hero-three-bg");
  }

  // 2. Interactive 3D Supply-Chain X-Ray Explorer (Home & Methodology)
  document.querySelectorAll("[data-spof-3d-explorer]").forEach((card) => {
    const stage = card.querySelector(".three-stage");
    if (!stage) return;
    const modeTabs = card.querySelectorAll("[data-3d-mode]");
    const controller = initSupplyChain3D(stage.id, {
      initialMode: stage.dataset.initialMode || "d3",
      onModeChange: (m) => {
        modeTabs.forEach((b) => b.classList.toggle("active", b.dataset["3dMode"] === m));
      },
    });
    if (!controller) return;
    modeTabs.forEach((btn) => {
      btn.addEventListener("click", () => controller.setMode(btn.dataset["3dMode"]));
    });
    const outBtn = card.querySelector("[data-3d-outage]");
    if (outBtn) outBtn.addEventListener("click", () => controller.triggerOutage());
    const resetBtn = card.querySelector("[data-3d-reset]");
    if (resetBtn) resetBtn.addEventListener("click", () => controller.resetCamera());
  });

  // 3. Leaderboard 3D Capability Space switcher
  const stage3d = document.getElementById("pareto-3d-stage");
  if (stage3d) {
    const cap3d = initCapabilitySpace3D("pareto-3d-stage");
    window.SPOF_CAP_3D = cap3d;
    const viewBtns = document.querySelectorAll("[data-cap-view]");
    const wrap2d = document.getElementById("cap-view-2d");
    const wrap3d = document.getElementById("cap-view-3d");
    const xaxisTabs = document.getElementById("xaxis-tabs");
    const reset3dBtn = document.getElementById("btn-cap3d-reset");
    if (reset3dBtn && cap3d) reset3dBtn.addEventListener("click", () => cap3d.reset());
    if (wrap3d && wrap3d.style.display === "none" && cap3d) {
      cap3d.setActive(false);
    }

    viewBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.capView;
        viewBtns.forEach((b) => b.classList.toggle("active", b === btn));
        if (wrap2d) wrap2d.style.display = mode === "2d" ? "" : "none";
        if (wrap3d) wrap3d.style.display = mode === "3d" ? "" : "none";
        if (xaxisTabs) xaxisTabs.style.display = mode === "2d" ? "" : "none";
        if (mode === "3d" && cap3d) {
          cap3d.setActive(true);
          requestAnimationFrame(() => cap3d.resize());
        } else if (cap3d) {
          cap3d.setActive(false);
        }
      });
    });

    // If leaderboard already loaded data before module init, sync immediately
    if (window.__SPOF_LATEST_CAP_DATA__ && cap3d) {
      const { models, baselines, split } = window.__SPOF_LATEST_CAP_DATA__;
      cap3d.setData(models, baselines, split);
    }
  }
});
