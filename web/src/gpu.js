/**
 * gpu.js — adapter / vendor detection and per-adapter adaptation profiles.
 *
 * The renderer is a pure WebGL2 fragment-shader workload, so the same physics
 * runs on every adapter.  What differs between them is headroom, the driver
 * angle backend and a few robustness limits, so this module turns the WebGL2
 * identity strings + capability set into one profile that main.js consumes:
 *
 *   - NVIDIA (GeForce / RTX / Quadro)  -> discrete: full budgets
 *   - AMD Radeon RX / Pro              -> discrete: full budgets
 *   - Intel Arc A/B (dedicated)        -> discrete: full budgets
 *   - Intel UHD / Iris Xe, AMD Radeon  -> integrated: slightly lower trace
 *     (Vega / 780M / "Radeon Graphics")   pixel budget and render-scale cap,
 *                                         so the heavy geodesic pass cannot
 *                                         trip a TDR / device-loss on a hot
 *                                         or power-limited iGPU
 *   - SwiftShader / WARP / Basic Render-> software: small budgets, warning
 *
 * Nothing here is vendor-specific in the *image* path: the shader is identical
 * on all adapters.  The tiers only bound pixel counts and quality defaults.
 */

const VENDOR_LABEL = {
  nvidia: 'NVIDIA',
  amd: 'AMD',
  intel: 'Intel',
  apple: 'Apple',
  qualcomm: 'Qualcomm',
  arm: 'ARM',
  microsoft: 'Microsoft',
  software: '软件光栅化',
  unknown: '未知适配器',
};

/**
 * Per-tier budgets.  ``maxPixels`` caps the drawing buffer (same 2.2 Mpx as the
 * original device-loss guard), ``maxTracePixels`` caps the geodesic render
 * target *after* renderScale is applied, ``maxRenderScale`` caps the quality
 * preset slider, ``motionScale`` is the temporary factor used while the camera
 * is being dragged (autoQuality only).
 */
export const TIERS = {
  discrete: {
    label: '独立显卡',
    maxPixels: 2.2e6,
    maxTracePixels: 5.0e6,
    maxRenderScale: 1.5,
    dprCap: 1.5,
    minScale: 0.45,
    motionScale: 0.65,
  },
  integrated: {
    label: '核显/APU',
    maxPixels: 2.2e6,
    maxTracePixels: 3.6e6,
    maxRenderScale: 1.25,
    dprCap: 1.5,
    minScale: 0.45,
    motionScale: 0.6,
  },
  software: {
    label: '软件光栅化',
    maxPixels: 0.75e6,
    maxTracePixels: 1.0e6,
    maxRenderScale: 1.0,
    dprCap: 1.0,
    minScale: 0.30,
    motionScale: 0.75,
  },
};

function parseBackend(renderer) {
  if (/SwiftShader/i.test(renderer)) return 'SwiftShader';
  if (/WARP|Basic Render/i.test(renderer)) return 'WARP';
  if (/D3D11|Direct3D11|Direct3D 11/i.test(renderer)) return 'D3D11';
  if (/D3D9|Direct3D9/i.test(renderer)) return 'D3D9';
  if (/Vulkan/i.test(renderer)) return 'Vulkan';
  if (/Metal/i.test(renderer)) return 'Metal';
  if (/OpenGL/i.test(renderer)) return 'OpenGL';
  return 'unknown';
}

function classifyVendor(s) {
  if (/swiftshader|llvmpipe|softpipe|warp|basic render|software/i.test(s)) return 'software';
  if (/nvidia|geforce|quadro|tesla|\brtx\s*\d|\bgtx\s*\d/i.test(s)) return 'nvidia';
  if (/amd|radeon|advanced micro devices|firepro|\bati\b/i.test(s)) return 'amd';
  if (/intel/i.test(s)) return 'intel';
  if (/apple/i.test(s)) return 'apple';
  if (/qualcomm|adreno/i.test(s)) return 'qualcomm';
  if (/\barm\b|mali/i.test(s)) return 'arm';
  if (/microsoft/i.test(s)) return 'microsoft';
  return 'unknown';
}

function tierOf(vendor, s) {
  if (vendor === 'software' || vendor === 'microsoft') return 'software';
  if (vendor === 'nvidia') return 'discrete';
  if (vendor === 'amd') {
    // "Radeon RX 7900 XTX" / "Radeon PRO W6800" / "FirePro ..." are discrete;
    // "AMD Radeon(TM) Graphics", "Radeon Vega 8", "Radeon 780M" are APU iGPUs.
    if (/\bradeon\b.*\b(rx|pro|firepro|vii)\b/i.test(s) || /\brx\s?\d{3,4}m?\b/i.test(s)) return 'discrete';
    return 'integrated';
  }
  if (vendor === 'intel') {
    // "Intel(R) Arc(TM) A770 Graphics" is a discrete card; "Arc(TM) Graphics"
    // (no A/B model number) is the Meteor Lake iGPU.
    if (/arc/i.test(s) && /\b(?:a|b)\s?\d{3}\b/i.test(s)) return 'discrete';
    return 'integrated';
  }
  if (vendor === 'apple') return 'integrated';
  return 'integrated';
}

/**
 * @param {WebGL2RenderingContext} gl
 * @returns {{
 *   vendor: string, vendorLabel: string, tier: string, tierLabel: string,
 *   caps: typeof TIERS.discrete, backend: string, renderer: string,
 *   vendorString: string, software: boolean, hdr: boolean, timerQuery: boolean,
 *   badge: string, warn: string, maxTextureSize: number
 * }}
 */
export function detectGPU(gl) {
  let renderer = '';
  let vendorString = '';
  try {
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    renderer = String((dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)
                           : gl.getParameter(gl.RENDERER)) || '');
    vendorString = String((dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL)
                               : gl.getParameter(gl.VENDOR)) || '');
  } catch (e) {
    renderer = 'unavailable';
  }
  const combined = vendorString + ' | ' + renderer;
  const vendor = classifyVendor(combined);
  const tier = tierOf(vendor, combined);
  const caps = TIERS[tier];
  const backend = parseBackend(renderer);
  const hdr = !!(gl.getExtension('EXT_color_buffer_float') ||
                 gl.getExtension('EXT_color_buffer_half_float'));
  const timerQuery = !!gl.getExtension('EXT_disjoint_timer_query_webgl2');
  let maxTextureSize = 0;
  try { maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) | 0; } catch (e) { /* ignore */ }
  const badge = tier === 'software'
    ? '软件光栅化 · ' + backend
    : [VENDOR_LABEL[vendor] || vendor, caps.label, backend].filter(Boolean).join(' · ');
  const warn = tier === 'software'
    ? '检测到软件光栅化回退（' + renderer + '），已自动降低像素预算；建议更新显卡驱动或启用硬件 GPU 加速。'
    : '';
  return {
    vendor,
    vendorLabel: VENDOR_LABEL[vendor] || vendor,
    tier,
    tierLabel: caps.label,
    caps,
    backend,
    renderer,
    vendorString,
    software: tier === 'software',
    hdr,
    timerQuery,
    badge,
    warn,
    maxTextureSize,
  };
}
