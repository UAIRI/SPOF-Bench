/* ==========================================================================
   SPOF-Bench Lazy Three.js Loader & Canvas2D Hero Ambient Lattice
   - Renders the subtle hero ambient obsidian lattice (#hero-three-bg) using
     lightweight Canvas2D with camera-space near-plane clipping (so all
     longitudinal floor-grid lines project cleanly to the viewport edge).
   - Caches prefers-reduced-motion MediaQueryList once (zero per-frame
     matchMedia polling) and renders a single crisp static frame under
     reduced motion, re-rendering only on resize or preference change.
   - Gates hero rAF strictly via IntersectionObserver, document.hidden, and
     non-zero stage size.
   - Lazily imports ./spof-three.js on demand:
     * Home (#pareto-3d-stage): only when the user activates "3D space" via
       window.SPOF.initSegmentedControl (preserving aria-pressed / a11y).
     * Methodology ([data-spof-3d-explorer]): via IntersectionObserver with
       200px rootMargin (or immediately on interaction / when IO is absent).
   - Handles dynamic import failures gracefully without unhandled rejections,
     resets the cached import promise for retry, and renders a localized
     fallback notice.
   ========================================================================== */

export const HERO_FOV_DEG = 42;
export const NEAR_PLANE = 0.1;

const TAN_HALF_FOV = Math.tan((HERO_FOV_DEG * Math.PI) / 360);
const TAU = Math.PI * 2;
const HERO_CAMERA_Z = 9.5;
const HERO_LOOK_AT = [0, 0.15, -1.0];
const HERO_REST_CAMERA_X = 0;
const HERO_REST_CAMERA_Y = 1.4;

const COLOR_RED = "#f87171";
const COLOR_GREEN = "#34d399";
const COLOR_GRID_CENTER = "#26262f";
const COLOR_GRID_MINOR = "#181820";

const HERO_FLOOR_Y = -2.2;
const HERO_GRID_HALF_SPAN = 11;
const HERO_GRID_DIVISIONS = 26;

const HERO_SEED_NODES = [
  [-5.8, 1.2, -1.6],
  [-4.2, 1.3, -0.6],
  [-2.5, 1.1, -1.4],
  [-1.0, 1.3, -0.4],
  [1.1, 1.2, -0.8],
  [2.7, 1.3, -1.5],
  [4.3, 1.1, -0.5],
  [5.9, 1.2, -1.3],
  [-4.8, -0.9, -1.1],
  [-1.7, -0.9, -1.0],
  [1.8, -0.9, -1.2],
  [4.9, -0.9, -1.0],
];

const HERO_SPOF_INDICES = new Set([4, 5, 6, 10]);
const HERO_SPOF_CORE_INDEX = 10;

const HERO_CURVES = [
  [0, 8, false],
  [1, 8, false],
  [2, 9, false],
  [3, 9, false],
  [4, 10, true],
  [5, 10, true],
  [6, 10, true],
  [7, 11, false],
].map(([startIdx, endIdx, isSpof], idx) => {
  const start = HERO_SEED_NODES[startIdx];
  const end = HERO_SEED_NODES[endIdx];
  const control = [
    (start[0] + end[0]) * 0.5,
    (start[1] + end[1]) * 0.5 - 0.15,
    (start[2] + end[2]) * 0.5 + 0.35,
  ];
  return {
    start,
    control,
    end,
    isSpof,
    offset: idx * 0.17,
    speed: isSpof ? 0.22 : 0.14,
  };
});

/* --------------------------------------------------------------------------
   Cached prefers-reduced-motion MediaQueryList (zero per-frame polling)
   -------------------------------------------------------------------------- */
const reducedMotionQuery =
  typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia("(prefers-reduced-motion: reduce)")
    : null;
let prefersReducedMotion = Boolean(reducedMotionQuery && reducedMotionQuery.matches);
const reducedMotionListeners = new Set();

function handleReducedMotionChange(event) {
  prefersReducedMotion = Boolean(event && event.matches);
  reducedMotionListeners.forEach((listener) => listener(prefersReducedMotion));
}

if (reducedMotionQuery) {
  if (typeof reducedMotionQuery.addEventListener === "function") {
    reducedMotionQuery.addEventListener("change", handleReducedMotionChange);
  } else if (typeof reducedMotionQuery.addListener === "function") {
    reducedMotionQuery.addListener(handleReducedMotionChange);
  }
}

export function isReducedMotion() {
  return prefersReducedMotion;
}

function isZh() {
  return Boolean(
    typeof window !== "undefined" &&
      window.SPOF_I18N &&
      typeof window.SPOF_I18N.getLang === "function" &&
      window.SPOF_I18N.getLang() === "zh"
  );
}

function tr(key, fallbackEn, fallbackZh) {
  if (
    typeof window !== "undefined" &&
    window.SPOF_I18N &&
    typeof window.SPOF_I18N.t === "function"
  ) {
    const val = window.SPOF_I18N.t(key, null);
    if (val && val !== key) return val;
  }
  return isZh() ? fallbackZh : fallbackEn;
}

let cachedWebGL = null;

function isWebGLApiAbsent() {
  return (
    typeof window !== "undefined" &&
    typeof HTMLCanvasElement !== "undefined" &&
    !window.WebGLRenderingContext
  );
}

export function hasWebGL() {
  if (cachedWebGL !== null) return cachedWebGL;
  try {
    if (typeof document === "undefined" || typeof document.createElement !== "function") {
      cachedWebGL = false;
      return cachedWebGL;
    }
    const canvas = document.createElement("canvas");
    if (!canvas || typeof canvas.getContext !== "function") {
      return true;
    }
    const gl =
      typeof window !== "undefined" &&
      window.WebGLRenderingContext &&
      (canvas.getContext("webgl2") || canvas.getContext("webgl"));
    if (gl) {
      const loseCtx =
        typeof gl.getExtension === "function" ? gl.getExtension("WEBGL_lose_context") : null;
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

export function resetWebGLCache() {
  cachedWebGL = null;
}

/* --------------------------------------------------------------------------
   Lazy Three.js module import with promise caching & failure reset
   -------------------------------------------------------------------------- */
let threeModulePromise = null;

export function loadThreeModule(importer = () => import("./spof-three.js")) {
  if (!threeModulePromise) {
    threeModulePromise = Promise.resolve()
      .then(() => importer())
      .catch((err) => {
        threeModulePromise = null;
        throw err;
      });
  }
  return threeModulePromise;
}

export function resetThreeModuleCache() {
  threeModulePromise = null;
}

/* --------------------------------------------------------------------------
   Localized fallback notice for failed dynamic imports or unavailable WebGL
   -------------------------------------------------------------------------- */
const FALLBACK_MESSAGES = {
  load_error_cap3d: {
    key: null,
    en: "Unable to load the interactive 3D view right now. Switch tabs or reload to retry.",
    zh: "暂时无法加载 3D 交互视图，请切换标签或刷新页面重试。",
  },
  load_error_explorer: {
    key: null,
    en: "Unable to load the interactive 3D architecture view right now. Click a mode or reload to retry.",
    zh: "暂时无法加载 3D 架构视图，请点击模式按钮或刷新页面重试。",
  },
  webgl_unavailable: {
    key: "meth.3d.webglUnavailable",
    en: "Interactive 3D architecture requires WebGL, which is unavailable in this browser.",
    zh: "交互式 3D 供应链架构需要 WebGL 支持，当前浏览器环境不可用。",
  },
  webgl_lost: {
    key: "meth.3d.webglLost",
    en: "WebGL context was lost, so the 3D architecture explorer cannot be displayed.",
    zh: "WebGL 渲染上下文已丢失，无法继续显示 3D 架构视图。",
  },
  cap3d_webgl_unavailable: {
    key: "home.cap3d.fallbackMsg",
    en: "3D capability space requires WebGL, which is unavailable in this browser.",
    zh: "3D 能力空间需要 WebGL 支持，当前浏览器环境不可用。",
  },
  cap3d_webgl_lost: {
    key: "home.cap3d.contextLost",
    en: "WebGL context was lost, so the 3D capability space cannot be displayed.",
    zh: "WebGL 渲染上下文已丢失，无法继续显示 3D 能力空间。",
  },
};

function getFallbackText(reasonKey) {
  const entry = FALLBACK_MESSAGES[reasonKey] || FALLBACK_MESSAGES.load_error_cap3d;
  return entry.key ? tr(entry.key, entry.en, entry.zh) : (isZh() ? entry.zh : entry.en);
}

function getCap3DUnavailableTitle() {
  return tr(
    "home.cap3d.unavailableTitle",
    "3D space is unavailable because WebGL is disabled or unsupported in this browser.",
    "当前浏览器未启用或不支持 WebGL，无法使用 3D 空间视图。"
  );
}

function getCap3DUnavailableInline() {
  return tr(
    "home.cap3d.unavailableInline",
    "3D unavailable · WebGL required",
    "3D 不可用 · 需要 WebGL"
  );
}

function getExplorerUnavailableTitle() {
  return tr(
    "home.3d.unavailableTitle",
    "3D controls are disabled because WebGL is unavailable in this browser.",
    "当前浏览器不支持 WebGL，3D 交互控件已禁用。"
  );
}

function findDynamicFallback(stage) {
  if (!stage) return null;
  const nodes = Array.from(stage.querySelectorAll(".three-fallback"));
  return nodes.find((el) => !el.classList.contains("three-fallback-panel")) || null;
}

function renderThreeFallback(stage, reasonKey) {
  if (!stage) return null;
  let notice = findDynamicFallback(stage);
  if (!notice) {
    notice = document.createElement("div");
    notice.className = "three-fallback";
    notice.setAttribute("role", "status");
    stage.appendChild(notice);
  }
  notice.dataset.fallbackReason = reasonKey;
  notice.textContent = getFallbackText(reasonKey);
  return notice;
}

function clearThreeFallback(stage) {
  if (!stage) return;
  const notice = findDynamicFallback(stage);
  if (notice && typeof notice.remove === "function") {
    notice.remove();
  }
}

/* --------------------------------------------------------------------------
   Shared segmented control wrapper (uses PR #18 window.SPOF.initSegmentedControl)
   -------------------------------------------------------------------------- */
function bindSegmentedControl(container, options) {
  if (!container) return null;
  if (
    typeof window !== "undefined" &&
    window.SPOF &&
    typeof window.SPOF.initSegmentedControl === "function"
  ) {
    return window.SPOF.initSegmentedControl(container, options);
  }

  // Fallback preserving aria-pressed semantics if common.js is not present.
  const { buttonSelector = ".tab-btn", valueAttr = "data-value", initialValue = null, onChange = null } = options;
  const buttons = Array.from(container.querySelectorAll(buttonSelector));
  if (!buttons.length) return null;

  function setActive(value, { silent = false } = {}) {
    let matched = null;
    buttons.forEach((btn) => {
      const isMatch = btn.getAttribute(valueAttr) === value;
      if (isMatch) matched = btn;
      btn.classList.toggle("active", isMatch);
      btn.setAttribute("aria-pressed", isMatch ? "true" : "false");
    });
    if (!silent && typeof onChange === "function" && matched) {
      onChange(value, matched);
    }
    return matched;
  }

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      setActive(btn.getAttribute(valueAttr));
    });
  });

  const defaultBtn = buttons.find((btn) => btn.classList.contains("active")) || buttons[0];
  const startVal =
    initialValue !== null && initialValue !== undefined
      ? initialValue
      : defaultBtn.getAttribute(valueAttr);
  setActive(startVal, { silent: true });

  return { setActive, buttons };
}

function isElementInViewport(el) {
  if (!el || typeof el.getBoundingClientRect !== "function") return true;
  const rect = el.getBoundingClientRect();
  const vh =
    (typeof window !== "undefined" && window.innerHeight) ||
    (typeof document !== "undefined" && document.documentElement && document.documentElement.clientHeight) ||
    0;
  const vw =
    (typeof window !== "undefined" && window.innerWidth) ||
    (typeof document !== "undefined" && document.documentElement && document.documentElement.clientWidth) ||
    0;
  return (
    rect.width > 0 &&
    rect.height > 0 &&
    rect.bottom > 0 &&
    rect.top < vh &&
    rect.right > 0 &&
    rect.left < vw
  );
}

/* --------------------------------------------------------------------------
   3D Camera Math & Near-Plane Segment Clipping (pure functions)
   -------------------------------------------------------------------------- */
export function createHeroCameraState(
  width,
  height,
  cameraX = HERO_REST_CAMERA_X,
  cameraY = HERO_REST_CAMERA_Y,
  rotationY = 0
) {
  const fx = HERO_LOOK_AT[0] - cameraX;
  const fy = HERO_LOOK_AT[1] - cameraY;
  const fz = HERO_LOOK_AT[2] - HERO_CAMERA_Z;
  const fLen = Math.hypot(fx, fy, fz) || 1;
  const forwardX = fx / fLen;
  const forwardY = fy / fLen;
  const forwardZ = fz / fLen;

  // Right = normalize(Forward x WorldUp(0, 1, 0)) = normalize(-forwardZ, 0, forwardX)
  const rLen = Math.hypot(-forwardZ, forwardX) || 1;
  const rightX = -forwardZ / rLen;
  const rightZ = forwardX / rLen;

  // Up = Right x Forward
  const upX = -rightZ * forwardY;
  const upY = rightZ * forwardX - rightX * forwardZ;
  const upZ = rightX * forwardY;

  return {
    width,
    height,
    halfWidth: width * 0.5,
    halfHeight: height * 0.5,
    focal: height / (2 * TAN_HALF_FOV),
    cameraX,
    cameraY,
    cameraZ: HERO_CAMERA_Z,
    cosY: Math.cos(rotationY),
    sinY: Math.sin(rotationY),
    forwardX,
    forwardY,
    forwardZ,
    rightX,
    rightZ,
    upX,
    upY,
    upZ,
  };
}

export function worldToCamera(point, cam) {
  const x = point[0];
  const y = point[1];
  const z = point[2];

  const worldX = x * cam.cosY + z * cam.sinY;
  const worldY = y;
  const worldZ = -x * cam.sinY + z * cam.cosY;

  const dx = worldX - cam.cameraX;
  const dy = worldY - cam.cameraY;
  const dz = worldZ - cam.cameraZ;

  const vx = dx * cam.rightX + dz * cam.rightZ;
  const vy = dx * cam.upX + dy * cam.upY + dz * cam.upZ;
  const vz = dx * cam.forwardX + dy * cam.forwardY + dz * cam.forwardZ;
  return [vx, vy, vz];
}

/**
 * Clip a 3D camera-space segment [aCam, bCam] against the near plane (vz >= near).
 * Returns null if both endpoints are behind the near plane, or [clippedA, clippedB]
 * with both endpoints guaranteed to have vz >= near.
 */
export function clipSegmentToNearPlane(aCam, bCam, near = NEAR_PLANE) {
  const az = aCam[2];
  const bz = bCam[2];

  if (az < near && bz < near) {
    return null;
  }
  if (az >= near && bz >= near) {
    return [aCam, bCam];
  }

  const t = (near - az) / (bz - az);
  const intersection = [
    aCam[0] + (bCam[0] - aCam[0]) * t,
    aCam[1] + (bCam[1] - aCam[1]) * t,
    near,
  ];

  return az < near ? [intersection, bCam] : [aCam, intersection];
}

export function projectCameraPoint(camPoint, cam) {
  const vz = camPoint[2];
  if (vz < NEAR_PLANE) return null;
  const scale = cam.focal / vz;
  return [
    cam.halfWidth + camPoint[0] * scale,
    cam.halfHeight - camPoint[1] * scale,
    scale,
  ];
}

function evalQuadraticBezier(curve, u) {
  const inv = 1 - u;
  const c0 = inv * inv;
  const c1 = 2 * inv * u;
  const c2 = u * u;
  return [
    c0 * curve.start[0] + c1 * curve.control[0] + c2 * curve.end[0],
    c0 * curve.start[1] + c1 * curve.control[1] + c2 * curve.end[1],
    c0 * curve.start[2] + c1 * curve.control[2] + c2 * curve.end[2],
  ];
}

function drawClippedSegment(ctx, aWorld, bWorld, cam) {
  const clipped = clipSegmentToNearPlane(worldToCamera(aWorld, cam), worldToCamera(bWorld, cam), NEAR_PLANE);
  if (!clipped) return false;
  const pA = projectCameraPoint(clipped[0], cam);
  const pB = projectCameraPoint(clipped[1], cam);
  if (!pA || !pB) return false;
  ctx.beginPath();
  ctx.moveTo(pA[0], pA[1]);
  ctx.lineTo(pB[0], pB[1]);
  ctx.stroke();
  return true;
}

function drawClippedPolyline(ctx, worldPoints, cam) {
  if (worldPoints.length < 2) return false;
  const camPoints = worldPoints.map((pt) => worldToCamera(pt, cam));
  ctx.beginPath();
  let hasSegment = false;
  let penActive = false;

  for (let i = 0; i < camPoints.length - 1; i++) {
    const clipped = clipSegmentToNearPlane(camPoints[i], camPoints[i + 1], NEAR_PLANE);
    if (!clipped) {
      penActive = false;
      continue;
    }
    const pA = projectCameraPoint(clipped[0], cam);
    const pB = projectCameraPoint(clipped[1], cam);
    if (!pA || !pB) {
      penActive = false;
      continue;
    }
    if (!penActive || clipped[0] !== camPoints[i]) {
      ctx.moveTo(pA[0], pA[1]);
    }
    ctx.lineTo(pB[0], pB[1]);
    hasSegment = true;
    penActive = clipped[1] === camPoints[i + 1];
  }

  if (hasSegment) {
    ctx.stroke();
  }
  return hasSegment;
}

export function renderHeroAmbientFrame(ctx, width, height, dpr, cam, elapsedSec, reduced) {
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  // 1. Recessed architectural floor grid (27 transverse X lines + 27 longitudinal Z lines)
  ctx.lineWidth = 1;
  ctx.globalAlpha = 0.55;
  const span = HERO_GRID_HALF_SPAN;
  const centerIdx = Math.floor(HERO_GRID_DIVISIONS / 2);
  let transverseDrawn = 0;
  let longitudinalDrawn = 0;

  for (let i = 0; i <= HERO_GRID_DIVISIONS; i++) {
    const coord = -span + (2 * span * i) / HERO_GRID_DIVISIONS;
    ctx.strokeStyle = i === centerIdx ? COLOR_GRID_CENTER : COLOR_GRID_MINOR;

    if (drawClippedSegment(ctx, [-span, HERO_FLOOR_Y, coord], [span, HERO_FLOOR_Y, coord], cam)) {
      transverseDrawn += 1;
    }
    if (drawClippedSegment(ctx, [coord, HERO_FLOOR_Y, -span], [coord, HERO_FLOOR_Y, span], cam)) {
      longitudinalDrawn += 1;
    }
  }

  // 2. Curved dependency links + travelling optical pulses
  const curveSteps = 24;
  HERO_CURVES.forEach((curve) => {
    const color = curve.isSpof ? COLOR_RED : COLOR_GREEN;
    const polyPts = [];
    for (let s = 0; s <= curveSteps; s++) {
      polyPts.push(evalQuadraticBezier(curve, s / curveSteps));
    }

    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.globalAlpha = curve.isSpof ? 0.34 : 0.22;
    drawClippedPolyline(ctx, polyPts, cam);

    const pulseU = reduced ? curve.offset % 1 : (elapsedSec * curve.speed + curve.offset) % 1;
    const pulseWorld = evalQuadraticBezier(curve, pulseU);
    const pulseProj = projectCameraPoint(worldToCamera(pulseWorld, cam), cam);
    if (pulseProj) {
      ctx.fillStyle = color;
      ctx.globalAlpha = 0.85;
      ctx.beginPath();
      ctx.arc(pulseProj[0], pulseProj[1], Math.max(1.5, 0.055 * pulseProj[2]), 0, TAU);
      ctx.fill();
    }
  });

  // 3. Expanding SPOF radar ring around core node
  const coreNode = HERO_SEED_NODES[HERO_SPOF_CORE_INDEX];
  const ringProgress = reduced ? 0 : (elapsedSec * 0.65) % 1.9;
  const ringScale = 1 + ringProgress;
  const ringAlpha = Math.max(0, 0.38 * (1 - ringProgress / 1.9));
  if (ringAlpha > 0.01) {
    const ringRadius = 0.235 * ringScale;
    const coreProj = projectCameraPoint(worldToCamera(coreNode, cam), cam);
    const ringPoints = [];
    const ringSegments = 32;
    for (let i = 0; i <= ringSegments; i++) {
      const angle = (i * TAU) / ringSegments;
      ringPoints.push([
        coreNode[0] + Math.cos(angle) * ringRadius,
        coreNode[1],
        coreNode[2] + Math.sin(angle) * ringRadius,
      ]);
    }
    ctx.strokeStyle = COLOR_RED;
    ctx.globalAlpha = ringAlpha;
    ctx.lineWidth = coreProj ? Math.max(1, 0.03 * ringScale * coreProj[2]) : 1.2;
    drawClippedPolyline(ctx, ringPoints, cam);
  }

  // 4. Dependency nodes (emerald healthy nodes & crimson SPOF branch/core)
  HERO_SEED_NODES.forEach((nodePos, idx) => {
    const proj = projectCameraPoint(worldToCamera(nodePos, cam), cam);
    if (!proj) return;
    const isSpof = HERO_SPOF_INDICES.has(idx);
    const baseRadius = idx === HERO_SPOF_CORE_INDEX ? 0.12325 : 0.085;
    const radius = Math.max(2, baseRadius * proj[2]);
    ctx.fillStyle = isSpof ? COLOR_RED : COLOR_GREEN;
    ctx.globalAlpha = isSpof ? 0.88 : 0.78;
    ctx.beginPath();
    ctx.moveTo(proj[0], proj[1] - radius);
    ctx.lineTo(proj[0] + radius, proj[1]);
    ctx.lineTo(proj[0], proj[1] + radius);
    ctx.lineTo(proj[0] - radius, proj[1]);
    ctx.closePath();
    ctx.fill();
  });

  ctx.globalAlpha = 1;
  return { transverseDrawn, longitudinalDrawn };
}

/* --------------------------------------------------------------------------
   1. Canvas2D Hero Ambient Lattice (#hero-three-bg)
   -------------------------------------------------------------------------- */
export function initHeroAmbientLattice(containerId) {
  const container = document.getElementById(containerId);
  if (!container) return null;

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  canvas.style.display = "block";
  canvas.style.width = "100%";
  canvas.style.height = "100%";
  container.appendChild(canvas);

  let stageWidth = 0;
  let stageHeight = 0;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);
  let sized = false;
  let cameraX = HERO_REST_CAMERA_X;
  let cameraY = HERO_REST_CAMERA_Y;
  let targetX = 0;
  let targetY = 0;
  let visible = "IntersectionObserver" in window ? isElementInViewport(container) : true;
  let rafId = null;
  const startTime = typeof performance !== "undefined" ? performance.now() : Date.now();

  function canRender() {
    return visible && !document.hidden && stageWidth > 0 && stageHeight > 0;
  }

  function stopLoop() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  function renderFrame(timestamp) {
    rafId = null;
    if (!canRender()) return;

    const rm = isReducedMotion();
    const now = typeof timestamp === "number" ? timestamp : (typeof performance !== "undefined" ? performance.now() : Date.now());
    const elapsedSec = rm ? 0 : Math.max(0, (now - startTime) / 1000);

    if (rm) {
      cameraX = HERO_REST_CAMERA_X;
      cameraY = HERO_REST_CAMERA_Y;
    } else {
      cameraX += (targetX * 1.4 - cameraX) * 0.035;
      cameraY += (1.35 - targetY * 0.9 - cameraY) * 0.035;
    }

    const rotationY = rm ? 0 : Math.sin(elapsedSec * 0.12) * 0.05;
    const cam = createHeroCameraState(stageWidth, stageHeight, cameraX, cameraY, rotationY);
    renderHeroAmbientFrame(ctx, stageWidth, stageHeight, dpr, cam, elapsedSec, rm);

    if (!rm && canRender()) {
      rafId = requestAnimationFrame(renderFrame);
    }
  }

  function requestRender() {
    if (!canRender()) {
      stopLoop();
      return;
    }
    if (rafId === null) {
      rafId = requestAnimationFrame(renderFrame);
    }
  }

  function syncLoop() {
    if (!canRender()) {
      stopLoop();
      return;
    }
    requestRender();
  }

  function updateSize() {
    const nextWidth = container.clientWidth;
    const nextHeight = container.clientHeight;
    const nextDpr = Math.min(window.devicePixelRatio || 1, 2);
    if (nextWidth <= 0 || nextHeight <= 0) {
      stageWidth = nextWidth;
      stageHeight = nextHeight;
      sized = false;
      stopLoop();
      return;
    }
    if (sized && nextWidth === stageWidth && nextHeight === stageHeight && nextDpr === dpr) {
      return;
    }
    stageWidth = nextWidth;
    stageHeight = nextHeight;
    dpr = nextDpr;
    sized = true;
    canvas.width = Math.round(stageWidth * dpr);
    canvas.height = Math.round(stageHeight * dpr);
    syncLoop();
  }

  window.addEventListener(
    "pointermove",
    (event) => {
      const vw = Math.max(1, window.innerWidth || 1);
      const vh = Math.max(1, window.innerHeight || 1);
      targetX = (event.clientX / vw - 0.5) * 0.6;
      targetY = (event.clientY / vh - 0.5) * 0.35;
    },
    { passive: true }
  );

  if ("IntersectionObserver" in window) {
    new IntersectionObserver(
      (entries) => {
        const entry = entries[entries.length - 1];
        const nextVisible = Boolean(entry && entry.isIntersecting);
        if (nextVisible === visible) return;
        visible = nextVisible;
        syncLoop();
      },
      { threshold: 0.02 }
    ).observe(container);
  }

  if (typeof ResizeObserver === "function") {
    new ResizeObserver(updateSize).observe(container);
  } else {
    window.addEventListener("resize", updateSize, { passive: true });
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

  updateSize();
  return {
    requestRender,
    stopLoop,
    updateSize,
  };
}

/* --------------------------------------------------------------------------
   2. On-Demand 3D Capability Space Switcher (Home #pareto-3d-stage)
   -------------------------------------------------------------------------- */
export function initCapabilitySpaceSwitcher(options = {}) {
  const stage = document.getElementById("pareto-3d-stage");
  if (!stage) return null;

  const importer = options.importer;
  const checkWebGL = () =>
    typeof options.webglSupported === "boolean" ? options.webglSupported : hasWebGL();
  const eagerWebGLUnavailable =
    options.webglSupported === false ||
    (options.webglSupported === undefined && isWebGLApiAbsent());
  const capViewGroup =
    document.getElementById("cap-view-tabs") ||
    (document.querySelector("[data-cap-view]") && document.querySelector("[data-cap-view]").closest(".tabs"));
  const wrap2d = document.getElementById("cap-view-2d");
  const wrap3d = document.getElementById("cap-view-3d");
  const xaxisTabs = document.getElementById("xaxis-tabs");
  const cap3dHeadControls = document.getElementById("cap3d-head-controls");
  const labelTabsGroup = document.getElementById("cap3d-label-tabs");
  const reset3dBtn = document.getElementById("btn-cap3d-reset");
  const inlineNote = document.getElementById("cap-3d-unavailable-note");
  const fallbackPanel =
    document.getElementById("pareto-3d-fallback") || stage.querySelector(".three-fallback-panel");
  const fallbackMsg = fallbackPanel ? fallbackPanel.querySelector(".three-fallback-msg") : null;
  const back2dBtn = fallbackPanel ? fallbackPanel.querySelector("[data-cap-back-2d]") : null;
  const hudCaption = wrap3d ? wrap3d.querySelector(".three-stage-caption") : null;
  const hudHint =
    stage.querySelector(".three-hud-hint") ||
    (wrap3d && wrap3d.querySelector(".three-hud-hint")) ||
    document.getElementById("pareto-3d-hint");
  const capButtons = capViewGroup
    ? Array.from(capViewGroup.querySelectorAll("[data-cap-view]"))
    : [];
  const btn2d = capButtons.find((b) => b.getAttribute("data-cap-view") === "2d") || null;
  const btn3d = capButtons.find((b) => b.getAttribute("data-cap-view") === "3d") || null;

  let cap3d = null;
  let mounting = false;
  let currentView = "2d";
  let currentLabelMode = "top3";
  let pendingReset = false;
  let webglDisabled = false;
  let fallbackReason = null;

  function syncCapFallbackLang() {
    if (webglDisabled && btn3d) {
      btn3d.setAttribute("title", getCap3DUnavailableTitle());
    }
    if (inlineNote && !inlineNote.hidden) {
      inlineNote.textContent = getCap3DUnavailableInline();
    }
    if (fallbackPanel && !fallbackPanel.hidden && fallbackMsg && fallbackReason) {
      fallbackMsg.textContent = getFallbackText(fallbackReason);
    }
    const dynNotice = findDynamicFallback(stage);
    if (dynNotice && dynNotice.dataset.fallbackReason) {
      dynNotice.textContent = getFallbackText(dynNotice.dataset.fallbackReason);
    }
  }

  function disable3DTab() {
    webglDisabled = true;
    if (btn3d) {
      btn3d.disabled = true;
      btn3d.setAttribute("aria-disabled", "true");
      btn3d.setAttribute("aria-pressed", "false");
      btn3d.classList.remove("active");
      btn3d.setAttribute("title", getCap3DUnavailableTitle());
    }
    if (inlineNote) {
      inlineNote.hidden = false;
      inlineNote.textContent = getCap3DUnavailableInline();
    }
  }

  function show2DView() {
    currentView = "2d";
    if (wrap2d) wrap2d.style.display = "";
    if (wrap3d) wrap3d.style.display = "none";
    if (xaxisTabs) xaxisTabs.style.display = "";
    if (cap3dHeadControls) {
      cap3dHeadControls.hidden = true;
      cap3dHeadControls.style.display = "none";
    }
    if (btn2d) {
      btn2d.classList.add("active");
      btn2d.setAttribute("aria-pressed", "true");
    }
    if (btn3d) {
      btn3d.classList.remove("active");
      btn3d.setAttribute("aria-pressed", "false");
    }
    if (cap3d && typeof cap3d.setActive === "function") {
      cap3d.setActive(false);
    }
  }

  function showCap3DFallback(reasonKey) {
    fallbackReason = reasonKey;
    cachedWebGL = false;
    disable3DTab();
    if (currentView === "3d" && btn2d) {
      btn2d.classList.remove("active");
      btn2d.setAttribute("aria-pressed", "false");
    }
    stage.classList.add("is-fallback");
    if (hudCaption) {
      hudCaption.hidden = true;
      hudCaption.style.display = "none";
    }
    if (hudHint) {
      hudHint.hidden = true;
      hudHint.style.display = "none";
    }
    if (cap3dHeadControls) {
      cap3dHeadControls.hidden = true;
      cap3dHeadControls.style.display = "none";
    }
    if (reset3dBtn) {
      reset3dBtn.hidden = true;
      reset3dBtn.style.display = "none";
    }
    if (fallbackPanel) {
      clearThreeFallback(stage);
      fallbackPanel.hidden = false;
      if (fallbackMsg) {
        fallbackMsg.textContent = getFallbackText(reasonKey);
      }
    } else {
      renderThreeFallback(stage, reasonKey);
    }
  }

  if (back2dBtn) {
    back2dBtn.addEventListener("click", show2DView);
  }

  window.addEventListener("spof:langchange", syncCapFallbackLang);

  if (eagerWebGLUnavailable) {
    disable3DTab();
    show2DView();
    return { viewControl: null, mountCap3D: async () => null };
  }

  function applyActiveState() {
    if (!cap3d) return;
    if (currentView === "3d") {
      if (typeof cap3d.setActive === "function") cap3d.setActive(true);
      requestAnimationFrame(() => {
        if (currentView === "3d" && cap3d && typeof cap3d.resize === "function") {
          cap3d.resize();
        }
      });
    } else if (typeof cap3d.setActive === "function") {
      cap3d.setActive(false);
    }
  }

  async function mountCap3D() {
    if (cap3d || mounting || webglDisabled) return cap3d;
    if (!checkWebGL()) {
      showCap3DFallback("cap3d_webgl_unavailable");
      return null;
    }
    mounting = true;
    try {
      const mod = await loadThreeModule(importer);
      const instance = mod.initCapabilitySpace3D("pareto-3d-stage", {
        onContextLost: () => {
          cap3d = null;
          window.SPOF_CAP_3D = null;
          showCap3DFallback("cap3d_webgl_lost");
        },
      });
      if (!instance) {
        showCap3DFallback("cap3d_webgl_unavailable");
        return null;
      }
      clearThreeFallback(stage);
      if (fallbackPanel) fallbackPanel.hidden = true;
      stage.classList.remove("is-fallback");
      cap3d = instance;
      window.SPOF_CAP_3D = cap3d;

      const latest = window.__SPOF_LATEST_CAP_DATA__;
      if (latest && typeof cap3d.setData === "function") {
        cap3d.setData(latest.models, latest.baselines, latest.split);
      }
      if (typeof cap3d.setLabelMode === "function") {
        cap3d.setLabelMode(currentLabelMode);
      }
      if (pendingReset && typeof cap3d.reset === "function") {
        cap3d.reset();
        pendingReset = false;
      }
      applyActiveState();
      return cap3d;
    } catch (err) {
      if (typeof console !== "undefined" && typeof console.error === "function") {
        console.error("Failed to load 3D capability space module:", err);
      }
      renderThreeFallback(stage, "load_error_cap3d");
      return null;
    } finally {
      mounting = false;
    }
  }

  if (reset3dBtn) {
    reset3dBtn.addEventListener("click", () => {
      if (webglDisabled) return;
      if (cap3d) {
        cap3d.reset();
      } else if (currentView === "3d") {
        pendingReset = true;
        mountCap3D();
      }
    });
  }

  if (labelTabsGroup) {
    bindSegmentedControl(labelTabsGroup, {
      buttonSelector: "[data-cap3d-labels]",
      valueAttr: "data-cap3d-labels",
      initialValue: currentLabelMode,
      onChange: (nextMode) => {
        currentLabelMode = nextMode === "focus" ? "focus" : "top3";
        if (cap3d && typeof cap3d.setLabelMode === "function") {
          cap3d.setLabelMode(currentLabelMode);
        }
      },
    });
  }

  const viewControl = bindSegmentedControl(capViewGroup, {
    buttonSelector: "[data-cap-view]",
    valueAttr: "data-cap-view",
    initialValue: "2d",
    onChange: (mode) => {
      if (mode === "3d" && (webglDisabled || !checkWebGL())) {
        disable3DTab();
        show2DView();
        return;
      }
      currentView = mode;
      if (wrap2d) wrap2d.style.display = mode === "2d" ? "" : "none";
      if (wrap3d) wrap3d.style.display = mode === "3d" ? "" : "none";
      if (xaxisTabs) xaxisTabs.style.display = mode === "2d" ? "" : "none";
      if (cap3dHeadControls) {
        const show3dControls = mode === "3d" && !webglDisabled;
        cap3dHeadControls.hidden = !show3dControls;
        cap3dHeadControls.style.display = show3dControls ? "" : "none";
      }

      if (mode === "3d") {
        if (cap3d) {
          applyActiveState();
        } else {
          mountCap3D();
        }
      } else if (cap3d && typeof cap3d.setActive === "function") {
        cap3d.setActive(false);
      }
    },
  });

  return { viewControl, mountCap3D };
}

/* --------------------------------------------------------------------------
   3. Lazy-Loaded 3D Supply-Chain Explorers (Methodology [data-spof-3d-explorer])
   -------------------------------------------------------------------------- */
export function initSupplyChainExplorers(options = {}) {
  const cards = Array.from(document.querySelectorAll("[data-spof-3d-explorer]"));
  if (!cards.length) return [];

  const importer = options.importer;
  const webglSupported =
    typeof options.webglSupported === "boolean" ? options.webglSupported : hasWebGL();
  const controllers = [];

  cards.forEach((card) => {
    const stage = card.querySelector(".three-stage");
    if (!stage || !stage.id) return;

    const initialMode = stage.dataset.initialMode || "d3";
    const modeBtns = Array.from(card.querySelectorAll("[data-3d-mode]"));
    const outBtn = card.querySelector("[data-3d-outage]");
    const resetBtn = card.querySelector("[data-3d-reset]");
    const hudCaption = card.querySelector(".three-stage-caption");
    const hudHint = stage.querySelector(".three-hud-hint") || card.querySelector(".three-hud-hint");
    const hudStatus = stage.querySelector(".three-hud-status");
    let controller = null;
    let mounting = false;
    let webglDisabled = false;
    let pendingMode = null;
    let pendingOutage = false;
    let pendingReset = false;
    let io = null;

    let modeControl = null;

    function getAllControls() {
      const list = [...modeBtns];
      if (outBtn) list.push(outBtn);
      if (resetBtn) list.push(resetBtn);
      return list;
    }

    function applyExplorerWebGLUnavailable(reasonKey = "webgl_unavailable") {
      webglDisabled = true;
      cachedWebGL = false;
      if (io) {
        io.disconnect();
        io = null;
      }
      const title = getExplorerUnavailableTitle();
      getAllControls().forEach((btn) => {
        btn.disabled = true;
        btn.setAttribute("aria-disabled", "true");
        btn.setAttribute("title", title);
      });
      stage.classList.add("is-fallback");
      if (hudCaption) {
        hudCaption.hidden = true;
        hudCaption.style.display = "none";
      }
      if (hudHint) {
        hudHint.hidden = true;
        hudHint.style.display = "none";
      }
      if (hudStatus) {
        hudStatus.hidden = true;
        hudStatus.style.display = "none";
      }
      renderThreeFallback(stage, reasonKey);
    }

    window.addEventListener("spof:langchange", () => {
      const notice = findDynamicFallback(stage);
      if (notice && notice.dataset.fallbackReason) {
        notice.textContent = getFallbackText(notice.dataset.fallbackReason);
      }
      if (webglDisabled) {
        const title = getExplorerUnavailableTitle();
        getAllControls().forEach((btn) => btn.setAttribute("title", title));
      }
    });

    if (!webglSupported) {
      applyExplorerWebGLUnavailable("webgl_unavailable");
      controllers.push({ stageId: stage.id, modeControl: null, mountExplorer: async () => null });
      return;
    }

    async function mountExplorer() {
      if (controller || mounting || webglDisabled) return controller;
      mounting = true;
      try {
        const mod = await loadThreeModule(importer);
        const startMode = pendingMode || initialMode;
        const instance = mod.initSupplyChain3D(stage.id, {
          initialMode: startMode,
          onModeChange: (nextMode) => {
            if (modeControl) modeControl.setActive(nextMode, { silent: true });
          },
          onContextLost: () => {
            controller = null;
            applyExplorerWebGLUnavailable("webgl_lost");
          },
        });
        if (!instance) {
          applyExplorerWebGLUnavailable("webgl_unavailable");
          return null;
        }
        clearThreeFallback(stage);
        stage.classList.remove("is-fallback");
        if (io) {
          io.disconnect();
          io = null;
        }
        controller = instance;

        if (pendingMode && pendingMode !== startMode) {
          controller.setMode(pendingMode);
        }
        if (pendingOutage) {
          controller.triggerOutage();
        }
        if (pendingReset) {
          controller.resetCamera();
        }
        pendingMode = null;
        pendingOutage = false;
        pendingReset = false;
        return controller;
      } catch (err) {
        if (typeof console !== "undefined" && typeof console.error === "function") {
          console.error("Failed to load 3D supply-chain explorer module:", err);
        }
        renderThreeFallback(stage, "load_error_explorer");
        return null;
      } finally {
        mounting = false;
      }
    }

    modeControl = bindSegmentedControl(card, {
      buttonSelector: "[data-3d-mode]",
      valueAttr: "data-3d-mode",
      initialValue: initialMode,
      onChange: (nextMode) => {
        if (webglDisabled) return;
        if (controller) {
          controller.setMode(nextMode);
        } else {
          pendingMode = nextMode;
          mountExplorer();
        }
      },
    });

    if (outBtn) {
      outBtn.addEventListener("click", () => {
        if (webglDisabled) return;
        if (controller) {
          controller.triggerOutage();
        } else {
          pendingOutage = true;
          mountExplorer();
        }
      });
    }

    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        if (webglDisabled) return;
        if (controller) {
          controller.resetCamera();
        } else {
          pendingReset = true;
          mountExplorer();
        }
      });
    }

    if ("IntersectionObserver" in window) {
      io = new IntersectionObserver(
        (entries) => {
          if (entries.some((entry) => entry.isIntersecting)) {
            mountExplorer();
          }
        },
        { rootMargin: "200px 0px" }
      );
      io.observe(stage);
    } else {
      mountExplorer();
    }

    controllers.push({ stageId: stage.id, modeControl, mountExplorer });
  });

  return controllers;
}

/* --------------------------------------------------------------------------
   Auto-bootstrap on browser pages
   -------------------------------------------------------------------------- */
export function bootstrapThreeLoader() {
  initHeroAmbientLattice("hero-three-bg");
  initSupplyChainExplorers();
  initCapabilitySpaceSwitcher();
}

if (typeof document !== "undefined" && typeof window !== "undefined") {
  if (document.readyState === "loading") {
    window.addEventListener("DOMContentLoaded", bootstrapThreeLoader, { once: true });
  } else {
    bootstrapThreeLoader();
  }
}
