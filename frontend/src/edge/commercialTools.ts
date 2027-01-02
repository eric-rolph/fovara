/**
 * Wave A Commercial & Everyday Utility Pack (100% Client-Side Canvas/TS, Zero External Deps)
 * - E-Commerce Product Studio (Amazon/Shopify/Square/Etsy presets, contact/drop shadows, floor reflection)
 * - Biometric Passport & Visa 4x6" Print Sheet Maker (US/UK/EU/IN/CN/JP templates + compliance checks)
 * - 4-Corner Document / Print Scanner (Gaussian-elimination homography unwarp, shadow clean, whiteboard, de-glare)
 * - Export Utilities (Batch Watermark, Binary-Search Target-KB Encoder, Contact Sheet Grid)
 */

export interface ProductPresetSpec {
  id: "amazon" | "shopify" | "square" | "etsy";
  label: string;
  labelZh: string;
  width: number;
  height: number;
  fillRatio: number;
  bgHex: string;
}

export const PRODUCT_PRESETS: ProductPresetSpec[] = [
  { id: "amazon", label: "Amazon 2000", labelZh: "亚马逊 2000", width: 2000, height: 2000, fillRatio: 0.85, bgHex: "#ffffff" },
  { id: "shopify", label: "Shopify 4:5", labelZh: "Shopify 4:5", width: 1600, height: 2000, fillRatio: 0.82, bgHex: "#f7f8fa" },
  { id: "square", label: "Square 1:1", labelZh: "方形 1:1", width: 1500, height: 1500, fillRatio: 0.82, bgHex: "#ffffff" },
  { id: "etsy", label: "Etsy 4:3", labelZh: "Etsy 4:3", width: 2000, height: 1500, fillRatio: 0.8, bgHex: "#f8f6f2" },
];

export interface PassportTemplateSpec {
  id: "us_2x2" | "uk_eu_35x45" | "india_2x2" | "china_33x48" | "japan_35x45";
  label: string;
  labelZh: string;
  width: number;
  height: number;
  cols: number;
  rows: number;
  specText: string;
}

export const PASSPORT_TEMPLATES: PassportTemplateSpec[] = [
  { id: "us_2x2", label: "US 2×2\"", labelZh: "美国 2×2\"", width: 600, height: 600, cols: 3, rows: 2, specText: "51×51 mm · 300 DPI" },
  { id: "uk_eu_35x45", label: "UK/EU 35×45mm", labelZh: "英/欧 35×45mm", width: 413, height: 531, cols: 4, rows: 2, specText: "35×45 mm · 300 DPI" },
  { id: "india_2x2", label: "India 2×2\"", labelZh: "印度 2×2\"", width: 600, height: 600, cols: 3, rows: 2, specText: "51×51 mm · 300 DPI" },
  { id: "china_33x48", label: "China 33×48mm", labelZh: "中国 33×48mm", width: 390, height: 567, cols: 4, rows: 2, specText: "33×48 mm · 300 DPI" },
  { id: "japan_35x45", label: "Japan 35×45mm", labelZh: "日本 35×45mm", width: 413, height: 531, cols: 4, rows: 2, specText: "35×45 mm · 300 DPI" },
];

export interface PassportCompliance {
  bgUniformityPct: number;
  subjectCoveragePct: number;
  brightnessOk: boolean;
  clippingOk: boolean;
  overallPass: boolean;
}

export interface QuadPoint {
  x: number;
  y: number;
}

export interface WatermarkOptions {
  text: string;
  opacity: number;
  position: "bottom-right" | "bottom-left" | "center" | "tiled";
  color?: string;
}

function sourceToCanvas(src: HTMLImageElement | HTMLCanvasElement, maxDim = 2400): HTMLCanvasElement {
  const sw = src instanceof HTMLImageElement ? src.naturalWidth : src.width;
  const sh = src instanceof HTMLImageElement ? src.naturalHeight : src.height;
  const sc = Math.min(1, maxDim / Math.max(1, Math.max(sw, sh)));
  const w = Math.max(1, Math.round(sw * sc));
  const h = Math.max(1, Math.round(sh * sc));
  const cv = document.createElement("canvas");
  cv.width = w;
  cv.height = h;
  cv.getContext("2d")!.drawImage(src, 0, 0, w, h);
  return cv;
}

function applyMaskToCanvas(srcCv: HTMLCanvasElement, mask: Float32Array): HTMLCanvasElement {
  const w = srcCv.width;
  const h = srcCv.height;
  const out = document.createElement("canvas");
  out.width = w;
  out.height = h;
  const ctx = out.getContext("2d")!;
  ctx.drawImage(srcCv, 0, 0);
  if (mask.length !== w * h) return out;
  const id = ctx.getImageData(0, 0, w, h);
  const d = id.data;
  for (let i = 0; i < w * h; i++) {
    const a = Math.max(0, Math.min(1, mask[i]));
    d[i * 4 + 3] = Math.round(d[i * 4 + 3] * a);
  }
  ctx.putImageData(id, 0, 0);
  return out;
}

function findOpaqueBounds(cv: HTMLCanvasElement, alphaThresh = 28): { x0: number; y0: number; x1: number; y1: number; coverage: number } {
  const w = cv.width;
  const h = cv.height;
  const d = cv.getContext("2d")!.getImageData(0, 0, w, h).data;
  let x0 = w, y0 = h, x1 = -1, y1 = -1, solid = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (d[(y * w + x) * 4 + 3] > alphaThresh) {
        solid++;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
  }
  if (x1 < x0 || y1 < y0) {
    return { x0: 0, y0: 0, x1: w - 1, y1: h - 1, coverage: 1 };
  }
  return { x0, y0, x1, y1, coverage: solid / Math.max(1, w * h) };
}

export function renderProductStudioCanvas(
  src: HTMLImageElement | HTMLCanvasElement,
  mask: Float32Array | null,
  opts: {
    presetId: ProductPresetSpec["id"];
    bgColor?: string;
    studioGradient?: boolean;
    contactShadow: number;
    dropShadow: number;
    reflection: number;
    previewMaxDim?: number;
  }
): { canvas: HTMLCanvasElement; width: number; height: number } {
  const preset = PRODUCT_PRESETS.find((p) => p.id === opts.presetId) ?? PRODUCT_PRESETS[0];
  const scale = opts.previewMaxDim ? Math.min(1, opts.previewMaxDim / Math.max(preset.width, preset.height)) : 1;
  const outW = Math.max(64, Math.round(preset.width * scale));
  const outH = Math.max(64, Math.round(preset.height * scale));
  const baseCv = sourceToCanvas(src, 1800);
  const cutCv = mask ? applyMaskToCanvas(baseCv, mask) : baseCv;
  const bounds = findOpaqueBounds(cutCv);
  const bw = Math.max(1, bounds.x1 - bounds.x0 + 1);
  const bh = Math.max(1, bounds.y1 - bounds.y0 + 1);

  const fitScale = Math.min((outW * preset.fillRatio) / bw, (outH * preset.fillRatio * (opts.reflection > 0.02 ? 0.88 : 1.0)) / bh);
  const dw = Math.max(1, Math.round(bw * fitScale));
  const dh = Math.max(1, Math.round(bh * fitScale));
  const dx = Math.round((outW - dw) / 2);
  const dy = Math.round((outH - dh) / 2 - (opts.reflection > 0.02 ? outH * 0.04 : 0));

  const out = document.createElement("canvas");
  out.width = outW;
  out.height = outH;
  const ctx = out.getContext("2d")!;
  const bg = opts.bgColor || preset.bgHex;
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, outW, outH);

  if (opts.studioGradient) {
    const grad = ctx.createRadialGradient(outW * 0.5, outH * 0.36, outW * 0.06, outW * 0.5, outH * 0.5, Math.max(outW, outH) * 0.72);
    grad.addColorStop(0, "rgba(255,255,255,0.42)");
    grad.addColorStop(1, "rgba(0,0,0,0.08)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, outW, outH);
  }

  // 1. Floor reflection (vertically flipped subject fading downward)
  const refl = Math.max(0, Math.min(1, opts.reflection));
  if (refl > 0.01) {
    const rCv = document.createElement("canvas");
    rCv.width = dw;
    rCv.height = Math.max(1, Math.round(dh * 0.55));
    const rCtx = rCv.getContext("2d")!;
    rCtx.save();
    rCtx.translate(0, rCv.height);
    rCtx.scale(1, -1);
    rCtx.drawImage(cutCv, bounds.x0, bounds.y0 + bh * 0.45, bw, bh * 0.55, 0, 0, dw, rCv.height);
    rCtx.restore();
    rCtx.globalCompositeOperation = "destination-in";
    const fade = rCtx.createLinearGradient(0, 0, 0, rCv.height);
    fade.addColorStop(0, `rgba(0,0,0,${(refl * 0.42).toFixed(3)})`);
    fade.addColorStop(1, "rgba(0,0,0,0)");
    rCtx.fillStyle = fade;
    rCtx.fillRect(0, 0, dw, rCv.height);
    ctx.drawImage(rCv, dx, dy + dh - 2);
  }

  // 2. Contact shadow ellipse directly beneath subject base
  const contact = Math.max(0, Math.min(1, opts.contactShadow));
  if (contact > 0.01) {
    ctx.save();
    const sy = dy + dh - Math.max(2, dh * 0.02);
    const rx = dw * 0.46;
    const ry = Math.max(4, dh * 0.048);
    ctx.filter = `blur(${Math.max(3, Math.round(outW * 0.014))}px)`;
    ctx.fillStyle = `rgba(12, 14, 18, ${(contact * 0.46).toFixed(3)})`;
    ctx.beginPath();
    ctx.ellipse(dx + dw / 2, sy, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  // 3. Directional drop shadow (soft offset silhouette)
  const drop = Math.max(0, Math.min(1, opts.dropShadow));
  if (drop > 0.01) {
    const sCv = document.createElement("canvas");
    sCv.width = dw;
    sCv.height = dh;
    const sCtx = sCv.getContext("2d")!;
    sCtx.drawImage(cutCv, bounds.x0, bounds.y0, bw, bh, 0, 0, dw, dh);
    sCtx.globalCompositeOperation = "source-in";
    sCtx.fillStyle = "#101218";
    sCtx.fillRect(0, 0, dw, dh);
    ctx.save();
    ctx.globalAlpha = drop * 0.34;
    ctx.filter = `blur(${Math.max(4, Math.round(outW * 0.022))}px)`;
    ctx.drawImage(sCv, dx + Math.round(outW * 0.02), dy + Math.round(outH * 0.028));
    ctx.restore();
  }

  // 4. Crisp centered product subject
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(cutCv, bounds.x0, bounds.y0, bw, bh, dx, dy, dw, dh);
  return { canvas: out, width: preset.width, height: preset.height };
}

export function renderPassportPhoto(
  src: HTMLImageElement | HTMLCanvasElement,
  mask: Float32Array | null,
  templateId: PassportTemplateSpec["id"],
  bgHex = "#ffffff"
): { canvas: HTMLCanvasElement; compliance: PassportCompliance; template: PassportTemplateSpec } {
  const tpl = PASSPORT_TEMPLATES.find((t) => t.id === templateId) ?? PASSPORT_TEMPLATES[0];
  const baseCv = sourceToCanvas(src, 1600);
  const cutCv = mask ? applyMaskToCanvas(baseCv, mask) : baseCv;
  const out = document.createElement("canvas");
  out.width = tpl.width;
  out.height = tpl.height;
  const ctx = out.getContext("2d")!;
  ctx.fillStyle = bgHex;
  ctx.fillRect(0, 0, tpl.width, tpl.height);

  // Upper-center cover crop sized to biometric head/shoulders framing
  const sw = cutCv.width;
  const sh = cutCv.height;
  const targetRatio = tpl.width / tpl.height;
  let cw = sw;
  let ch = sw / targetRatio;
  if (ch > sh) {
    ch = sh;
    cw = sh * targetRatio;
  }
  const cx = (sw - cw) * 0.5;
  const cy = Math.max(0, Math.min(sh - ch, (sh - ch) * 0.22));
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(cutCv, cx, cy, cw, ch, 0, 0, tpl.width, tpl.height);

  // Lightweight compliance inspection on rendered output
  const data = ctx.getImageData(0, 0, tpl.width, tpl.height).data;
  let borderSamples = 0, borderWhite = 0, lumSum = 0, clipHi = 0, total = tpl.width * tpl.height;
  for (let y = 0; y < tpl.height; y++) {
    for (let x = 0; x < tpl.width; x++) {
      const i = (y * tpl.width + x) * 4;
      const r = data[i], g = data[i + 1], b = data[i + 2];
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      lumSum += lum;
      if (r >= 253 && g >= 253 && b >= 253) clipHi++;
      const isBorder = y < tpl.height * 0.08 || x < tpl.width * 0.06 || x > tpl.width * 0.94;
      if (isBorder) {
        borderSamples++;
        if (lum >= 225 && Math.max(r, g, b) - Math.min(r, g, b) <= 22) borderWhite++;
      }
    }
  }
  const bgUniformityPct = Math.round((borderWhite / Math.max(1, borderSamples)) * 100);
  const meanLum = lumSum / Math.max(1, total);
  const subjCov = mask ? Math.round(findOpaqueBounds(cutCv).coverage * 100) : 64;
  const brightnessOk = meanLum >= 110 && meanLum <= 242;
  const clippingOk = clipHi / Math.max(1, total) < 0.72;
  return {
    canvas: out,
    template: tpl,
    compliance: {
      bgUniformityPct,
      subjectCoveragePct: subjCov,
      brightnessOk,
      clippingOk,
      overallPass: bgUniformityPct >= 70 && brightnessOk && clippingOk,
    },
  };
}

export function renderPassport4x6Sheet(singlePassport: HTMLCanvasElement, templateId: PassportTemplateSpec["id"]): HTMLCanvasElement {
  const tpl = PASSPORT_TEMPLATES.find((t) => t.id === templateId) ?? PASSPORT_TEMPLATES[0];
  const W = 1800; // 6 in @ 300 DPI
  const H = 1200; // 4 in @ 300 DPI
  const sheet = document.createElement("canvas");
  sheet.width = W;
  sheet.height = H;
  const ctx = sheet.getContext("2d")!;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  const gap = 14;
  const padX = 24;
  const padTop = 18;
  const padBot = 46;
  const fitS = Math.min(
    1,
    (W - 2 * padX - (tpl.cols - 1) * gap) / Math.max(1, tpl.cols * tpl.width),
    (H - padTop - padBot - (tpl.rows - 1) * gap) / Math.max(1, tpl.rows * tpl.height)
  );
  const tw = Math.max(1, Math.round(tpl.width * fitS));
  const th = Math.max(1, Math.round(tpl.height * fitS));
  const totalW = tpl.cols * tw + (tpl.cols - 1) * gap;
  const totalH = tpl.rows * th + (tpl.rows - 1) * gap;
  const startX = Math.round((W - totalW) / 2);
  const startY = Math.round(padTop + (H - padTop - padBot - totalH) / 2);

  for (let r = 0; r < tpl.rows; r++) {
    for (let c = 0; c < tpl.cols; c++) {
      const px = startX + c * (tw + gap);
      const py = startY + r * (th + gap);
      ctx.drawImage(singlePassport, px, py, tw, th);
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(px - 0.5, py - 0.5, tw + 1, th + 1);
    }
  }
  ctx.fillStyle = "#64748b";
  ctx.font = "500 20px system-ui, -apple-system, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(`Fovara · ${tpl.label} · 4×6\" Print Sheet (${tpl.specText})`, W / 2, H - 24);
  return sheet;
}

function solveLinear8x8(A: number[][], b: number[]): number[] {
  const n = 8;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(M[row][col]) > Math.abs(M[pivot][col])) pivot = row;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) return [1, 0, 0, 0, 1, 0, 0, 0];
    if (pivot !== col) [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= div;
    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const f = M[row][col];
      for (let j = col; j <= n; j++) M[row][j] -= f * M[col][j];
    }
  }
  return M.map((r) => r[n]);
}

/**
 * 4-corner perspective unwarp (dest -> src homography) with optional illumination shadow clean,
 * whiteboard ink enhancement, and specular glare suppression.
 */
export function unwarpDocumentQuad(
  src: HTMLImageElement | HTMLCanvasElement,
  corners: [QuadPoint, QuadPoint, QuadPoint, QuadPoint],
  opts: { cleanShadows?: boolean; whiteboardMode?: boolean; deglare?: boolean } = {}
): HTMLCanvasElement {
  const srcCv = sourceToCanvas(src, 2000);
  const sw = srcCv.width;
  const sh = srcCv.height;
  const sPts = corners.map((p) => ({ x: p.x * (sw - 1), y: p.y * (sh - 1) }));
  const dist = (a: QuadPoint, b: QuadPoint) => Math.hypot(a.x - b.x, a.y - b.y);
  const estW = Math.max(dist(sPts[0], sPts[1]), dist(sPts[3], sPts[2]));
  const estH = Math.max(dist(sPts[0], sPts[3]), dist(sPts[1], sPts[2]));
  const sc = Math.min(1, 1800 / Math.max(1, Math.max(estW, estH)));
  const outW = Math.max(64, Math.round(estW * sc));
  const outH = Math.max(64, Math.round(estH * sc));
  const dPts = [
    { x: 0, y: 0 },
    { x: outW - 1, y: 0 },
    { x: outW - 1, y: outH - 1 },
    { x: 0, y: outH - 1 },
  ];

  // Solve destination -> source homography H
  const A: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const { x: u, y: v } = dPts[i];
    const { x, y } = sPts[i];
    A.push([u, v, 1, 0, 0, 0, -u * x, -v * x]);
    b.push(x);
    A.push([0, 0, 0, u, v, 1, -u * y, -v * y]);
    b.push(y);
  }
  const h = solveLinear8x8(A, b);
  const srcD = srcCv.getContext("2d")!.getImageData(0, 0, sw, sh).data;
  const outCv = document.createElement("canvas");
  outCv.width = outW;
  outCv.height = outH;
  const oCtx = outCv.getContext("2d")!;
  const outImg = oCtx.createImageData(outW, outH);
  const outD = outImg.data;

  for (let v = 0; v < outH; v++) {
    for (let u = 0; u < outW; u++) {
      const denom = h[6] * u + h[7] * v + 1;
      const sx = (h[0] * u + h[1] * v + h[2]) / denom;
      const sy = (h[3] * u + h[4] * v + h[5]) / denom;
      const oi = (v * outW + u) * 4;
      if (sx < 0 || sx >= sw - 1 || sy < 0 || sy >= sh - 1) {
        outD[oi] = 255; outD[oi + 1] = 255; outD[oi + 2] = 255; outD[oi + 3] = 255;
        continue;
      }
      const x0 = Math.floor(sx), y0 = Math.floor(sy);
      const fx = sx - x0, fy = sy - y0;
      const i00 = (y0 * sw + x0) * 4;
      const i10 = i00 + 4;
      const i01 = i00 + sw * 4;
      const i11 = i01 + 4;
      for (let ch = 0; ch < 3; ch++) {
        const c0 = srcD[i00 + ch] * (1 - fx) + srcD[i10 + ch] * fx;
        const c1 = srcD[i01 + ch] * (1 - fx) + srcD[i11 + ch] * fx;
        outD[oi + ch] = Math.round(c0 * (1 - fy) + c1 * fy);
      }
      outD[oi + 3] = 255;
    }
  }
  oCtx.putImageData(outImg, 0, 0);

  if (opts.cleanShadows || opts.whiteboardMode || opts.deglare) {
    const bgCv = document.createElement("canvas");
    bgCv.width = Math.max(16, Math.round(outW / 4));
    bgCv.height = Math.max(16, Math.round(outH / 4));
    const bCtx = bgCv.getContext("2d")!;
    bCtx.filter = "blur(14px)";
    bCtx.drawImage(outCv, 0, 0, bgCv.width, bgCv.height);
    const fullBg = document.createElement("canvas");
    fullBg.width = outW; fullBg.height = outH;
    fullBg.getContext("2d")!.drawImage(bgCv, 0, 0, outW, outH);
    const bgD = fullBg.getContext("2d")!.getImageData(0, 0, outW, outH).data;
    const cur = oCtx.getImageData(0, 0, outW, outH);
    const d = cur.data;
    for (let i = 0; i < d.length; i += 4) {
      let r = d[i], g = d[i + 1], bl = d[i + 2];
      if (opts.deglare) {
        const mx = Math.max(r, g, bl);
        const mn = Math.min(r, g, bl);
        if (mx > 235 && mx - mn < 22) {
          r = Math.min(242, Math.round(r * 0.94));
          g = Math.min(242, Math.round(g * 0.94));
          bl = Math.min(242, Math.round(bl * 0.94));
        }
      }
      if (opts.cleanShadows) {
        const br = Math.max(36, bgD[i]), bg = Math.max(36, bgD[i + 1]), bb = Math.max(36, bgD[i + 2]);
        r = Math.min(255, Math.round((r / br) * 246));
        g = Math.min(255, Math.round((g / bg) * 246));
        bl = Math.min(255, Math.round((bl / bb) * 246));
      }
      if (opts.whiteboardMode) {
        const norm = (c: number) => {
          const x = Math.max(0, Math.min(1, (c - 32) / 195));
          return Math.round(x * x * (3 - 2 * x) * 255);
        };
        r = norm(r); g = norm(g); bl = norm(bl);
      }
      d[i] = r; d[i + 1] = g; d[i + 2] = bl;
    }
    oCtx.putImageData(cur, 0, 0);
  }
  return outCv;
}

export function applyWatermarkCanvas(src: HTMLCanvasElement, opts: WatermarkOptions): HTMLCanvasElement {
  const txt = opts.text.trim();
  if (!txt || opts.opacity <= 0.01) return src;
  const out = document.createElement("canvas");
  out.width = src.width;
  out.height = src.height;
  const ctx = out.getContext("2d")!;
  ctx.drawImage(src, 0, 0);
  const fSize = Math.max(14, Math.round(Math.min(src.width, src.height) * 0.036));
  ctx.font = `600 ${fSize}px "Plus Jakarta Sans", system-ui, sans-serif`;
  ctx.globalAlpha = Math.max(0.05, Math.min(1, opts.opacity));
  ctx.fillStyle = opts.color || "#ffffff";
  ctx.shadowColor = "rgba(0,0,0,0.45)";
  ctx.shadowBlur = Math.max(2, fSize * 0.25);

  if (opts.position === "tiled") {
    ctx.save();
    ctx.translate(src.width / 2, src.height / 2);
    ctx.rotate(-Math.PI / 6);
    const stepX = Math.max(ctx.measureText(txt).width + fSize * 2.5, fSize * 6);
    const stepY = fSize * 4.2;
    const span = Math.hypot(src.width, src.height);
    for (let y = -span; y <= span; y += stepY) {
      for (let x = -span; x <= span; x += stepX) {
        ctx.fillText(txt, x, y);
      }
    }
    ctx.restore();
  } else if (opts.position === "center") {
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(txt, src.width / 2, src.height / 2);
  } else if (opts.position === "bottom-left") {
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(txt, Math.round(fSize * 0.9), src.height - Math.round(fSize * 0.7));
  } else {
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText(txt, src.width - Math.round(fSize * 0.9), src.height - Math.round(fSize * 0.7));
  }
  return out;
}

export async function encodeCanvasToTargetKb(
  cv: HTMLCanvasElement,
  mime: "image/jpeg" | "image/webp",
  targetKb: number
): Promise<{ blob: Blob; qualityUsed: number; sizeKb: number }> {
  const targetBytes = Math.max(8, targetKb) * 1024;
  const encode = (q: number) => new Promise<Blob>((resolve, reject) => cv.toBlob((b) => (b ? resolve(b) : reject(new Error("Encode failed"))), mime, q));
  let lo = 0.12, hi = 0.98;
  let bestBlob = await encode(lo);
  let bestQ = lo;
  for (let i = 0; i < 8; i++) {
    const mid = (lo + hi) * 0.5;
    const blob = await encode(mid);
    if (blob.size <= targetBytes) {
      bestBlob = blob;
      bestQ = mid;
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return { blob: bestBlob, qualityUsed: Math.round(bestQ * 100), sizeKb: Math.round((bestBlob.size / 1024) * 10) / 10 };
}

export async function buildContactSheetCanvas(
  items: Array<{ name: string; width: number; height: number; src: string }>,
  title = "Fovara Contact Sheet"
): Promise<HTMLCanvasElement> {
  const cols = Math.min(4, Math.max(1, Math.ceil(Math.sqrt(items.length))));
  const rows = Math.max(1, Math.ceil(items.length / cols));
  const cellW = 420;
  const cellH = 340;
  const pad = 28;
  const headerH = 74;
  const W = pad + cols * (cellW + pad);
  const H = headerH + rows * (cellH + pad) + pad;

  const cv = document.createElement("canvas");
  cv.width = W;
  cv.height = H;
  const ctx = cv.getContext("2d")!;
  ctx.fillStyle = "#0d0e11";
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#e5a93c";
  ctx.font = "700 22px system-ui, sans-serif";
  ctx.fillText(title, pad, 42);
  ctx.fillStyle = "#98a0b3";
  ctx.font = "500 14px system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.fillText(`${items.length} photo(s) · ${new Date().toISOString().slice(0, 10)}`, W - pad, 42);
  ctx.textAlign = "left";

  const loadImg = (url: string) =>
    new Promise<HTMLImageElement>((resolve, reject) => {
      const im = new Image();
      im.crossOrigin = "anonymous";
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error("Failed to load contact sheet thumbnail"));
      im.src = url;
    });

  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const r = Math.floor(i / cols);
    const c = i % cols;
    const x = pad + c * (cellW + pad);
    const y = headerH + r * (cellH + pad);
    ctx.fillStyle = "#15171c";
    ctx.strokeStyle = "#282c36";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(x, y, cellW, cellH, 8);
    ctx.fill();
    ctx.stroke();

    try {
      const img = await loadImg(it.src);
      const boxW = cellW - 24;
      const boxH = cellH - 64;
      const sc = Math.min(boxW / Math.max(1, img.naturalWidth), boxH / Math.max(1, img.naturalHeight));
      const dw = img.naturalWidth * sc;
      const dh = img.naturalHeight * sc;
      ctx.drawImage(img, x + 12 + (boxW - dw) / 2, y + 12 + (boxH - dh) / 2, dw, dh);
    } catch {
      // skip missing thumb
    }
    ctx.fillStyle = "#f2f4f8";
    ctx.font = "600 13px system-ui, sans-serif";
    ctx.fillText(it.name.slice(0, 32), x + 14, y + cellH - 26);
    ctx.fillStyle = "#98a0b3";
    ctx.font = "500 11.5px system-ui, sans-serif";
    ctx.fillText(`${it.width}×${it.height}`, x + 14, y + cellH - 10);
  }
  return cv;
}
