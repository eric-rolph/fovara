/**
 * Zero-download client-side multi-scale harmonic diffusion inpainting for Browser mode.
 * Initializes masked regions via coarse-to-fine pyramid fill and refines with
 * boundary-preserving Gauss-Seidel relaxation while leaving unmasked pixels bit-identical.
 */

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Failed to decode inpaint mask"));
    img.src = src;
  });
}

function solveDiffusionLevel(
  rgb: Float32Array,
  mask: Uint8Array,
  w: number,
  h: number,
  iters: number
): void {
  const n = w * h;
  const indices: number[] = [];
  for (let i = 0; i < n; i++) {
    if (mask[i]) indices.push(i);
  }
  if (!indices.length) return;

  // Coarse pull-push seeding pass so large strokes converge fast
  for (let pass = 0; pass < Math.min(24, Math.max(6, Math.round(Math.max(w, h) / 16))); pass++) {
    for (let k = 0; k < indices.length; k++) {
      const i = indices[k];
      const y = (i / w) | 0;
      const x = i - y * w;
      let sr = 0, sg = 0, sb = 0, cnt = 0;
      if (x > 0 && !mask[i - 1]) { const j = (i - 1) * 3; sr += rgb[j]; sg += rgb[j + 1]; sb += rgb[j + 2]; cnt++; }
      if (x + 1 < w && !mask[i + 1]) { const j = (i + 1) * 3; sr += rgb[j]; sg += rgb[j + 1]; sb += rgb[j + 2]; cnt++; }
      if (y > 0 && !mask[i - w]) { const j = (i - w) * 3; sr += rgb[j]; sg += rgb[j + 1]; sb += rgb[j + 2]; cnt++; }
      if (y + 1 < h && !mask[i + w]) { const j = (i + w) * 3; sr += rgb[j]; sg += rgb[j + 1]; sb += rgb[j + 2]; cnt++; }
      if (cnt > 0) {
        const j = i * 3;
        rgb[j] = sr / cnt;
        rgb[j + 1] = sg / cnt;
        rgb[j + 2] = sb / cnt;
      }
    }
  }

  // Smooth Gauss-Seidel harmonic diffusion
  for (let it = 0; it < iters; it++) {
    for (let k = 0; k < indices.length; k++) {
      const i = indices[k];
      const y = (i / w) | 0;
      const x = i - y * w;
      let sr = 0, sg = 0, sb = 0, cnt = 0;
      if (x > 0) { const j = (i - 1) * 3; sr += rgb[j]; sg += rgb[j + 1]; sb += rgb[j + 2]; cnt++; }
      if (x + 1 < w) { const j = (i + 1) * 3; sr += rgb[j]; sg += rgb[j + 1]; sb += rgb[j + 2]; cnt++; }
      if (y > 0) { const j = (i - w) * 3; sr += rgb[j]; sg += rgb[j + 1]; sb += rgb[j + 2]; cnt++; }
      if (y + 1 < h) { const j = (i + w) * 3; sr += rgb[j]; sg += rgb[j + 1]; sb += rgb[j + 2]; cnt++; }
      if (cnt > 0) {
        const j = i * 3;
        rgb[j] = sr / cnt;
        rgb[j + 1] = sg / cnt;
        rgb[j + 2] = sb / cnt;
      }
    }
  }
}

export async function inpaintCanvasBrowser(
  srcCanvas: HTMLCanvasElement,
  maskDataUrl: string
): Promise<{ canvas: HTMLCanvasElement; maskedPixels: number }> {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const maskImg = await loadImage(maskDataUrl);

  const mCv = document.createElement("canvas");
  mCv.width = w;
  mCv.height = h;
  const mCtx = mCv.getContext("2d")!;
  mCtx.drawImage(maskImg, 0, 0, w, h);
  const mRgba = mCtx.getImageData(0, 0, w, h).data;

  const mask = new Uint8Array(w * h);
  let maskedPixels = 0;
  for (let i = 0; i < w * h; i++) {
    if (mRgba[i * 4] > 100 && mRgba[i * 4 + 3] > 100) {
      mask[i] = 1;
      maskedPixels++;
    }
  }
  if (maskedPixels === 0) return { canvas: srcCanvas, maskedPixels: 0 };

  const outCv = document.createElement("canvas");
  outCv.width = w;
  outCv.height = h;
  const oCtx = outCv.getContext("2d")!;
  oCtx.drawImage(srcCanvas, 0, 0);
  const imgData = oCtx.getImageData(0, 0, w, h);
  const d = imgData.data;

  // Build coarse-to-fine pyramid (up to 4 levels) for natural large-hole interpolation
  type Level = { w: number; h: number; rgb: Float32Array; mask: Uint8Array };
  const baseRgb = new Float32Array(w * h * 3);
  for (let i = 0; i < w * h; i++) {
    baseRgb[i * 3] = d[i * 4] / 255;
    baseRgb[i * 3 + 1] = d[i * 4 + 1] / 255;
    baseRgb[i * 3 + 2] = d[i * 4 + 2] / 255;
  }
  const levels: Level[] = [{ w, h, rgb: baseRgb, mask }];

  for (let lv = 0; lv < 3; lv++) {
    const prev = levels[lv];
    if (prev.w < 32 || prev.h < 32) break;
    const nw = Math.max(8, prev.w >> 1);
    const nh = Math.max(8, prev.h >> 1);
    const nRgb = new Float32Array(nw * nh * 3);
    const nMask = new Uint8Array(nw * nh);
    for (let y = 0; y < nh; y++) {
      for (let x = 0; x < nw; x++) {
        let sr = 0, sg = 0, sb = 0, known = 0;
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const sx = Math.min(prev.w - 1, x * 2 + dx);
            const sy = Math.min(prev.h - 1, y * 2 + dy);
            const si = sy * prev.w + sx;
            if (!prev.mask[si]) {
              sr += prev.rgb[si * 3];
              sg += prev.rgb[si * 3 + 1];
              sb += prev.rgb[si * 3 + 2];
              known++;
            }
          }
        }
        const di = y * nw + x;
        if (known > 0) {
          nRgb[di * 3] = sr / known;
          nRgb[di * 3 + 1] = sg / known;
          nRgb[di * 3 + 2] = sb / known;
        } else {
          nMask[di] = 1;
        }
      }
    }
    levels.push({ w: nw, h: nh, rgb: nRgb, mask: nMask });
  }

  for (let lv = levels.length - 1; lv >= 0; lv--) {
    const cur = levels[lv];
    if (lv < levels.length - 1) {
      const coarse = levels[lv + 1];
      for (let y = 0; y < cur.h; y++) {
        for (let x = 0; x < cur.w; x++) {
          const i = y * cur.w + x;
          if (!cur.mask[i]) continue;
          const cx = Math.min(coarse.w - 1, x >> 1);
          const cy = Math.min(coarse.h - 1, y >> 1);
          const ci = (cy * coarse.w + cx) * 3;
          cur.rgb[i * 3] = coarse.rgb[ci];
          cur.rgb[i * 3 + 1] = coarse.rgb[ci + 1];
          cur.rgb[i * 3 + 2] = coarse.rgb[ci + 2];
        }
      }
    }
    solveDiffusionLevel(cur.rgb, cur.mask, cur.w, cur.h, lv === 0 ? 18 : 28);
  }

  // Write ONLY masked pixels back so unmasked pixels remain bit-identical
  for (let i = 0; i < w * h; i++) {
    if (!mask[i]) continue;
    d[i * 4] = Math.round(Math.max(0, Math.min(1, baseRgb[i * 3])) * 255);
    d[i * 4 + 1] = Math.round(Math.max(0, Math.min(1, baseRgb[i * 3 + 1])) * 255);
    d[i * 4 + 2] = Math.round(Math.max(0, Math.min(1, baseRgb[i * 3 + 2])) * 255);
  }
  oCtx.putImageData(imgData, 0, 0);
  return { canvas: outCv, maskedPixels };
}

/**
 * Blend crisp Lanczos reference back inside user-painted protect mask regions (logos/text).
 */
export async function applyProtectMaskBrowser(
  enhanced: HTMLCanvasElement,
  reference: HTMLCanvasElement,
  protectMaskDataUrl: string
): Promise<boolean> {
  const w = enhanced.width;
  const h = enhanced.height;
  const maskImg = await loadImage(protectMaskDataUrl);
  const mCv = document.createElement("canvas");
  mCv.width = w;
  mCv.height = h;
  const mCtx = mCv.getContext("2d")!;
  mCtx.filter = "blur(1.5px)";
  mCtx.drawImage(maskImg, 0, 0, w, h);
  const mData = mCtx.getImageData(0, 0, w, h).data;

  const refCv = document.createElement("canvas");
  refCv.width = w;
  refCv.height = h;
  const rCtx = refCv.getContext("2d")!;
  rCtx.imageSmoothingEnabled = true;
  rCtx.imageSmoothingQuality = "high";
  rCtx.drawImage(reference, 0, 0, w, h);
  const rData = rCtx.getImageData(0, 0, w, h).data;

  const eCtx = enhanced.getContext("2d")!;
  const eImg = eCtx.getImageData(0, 0, w, h);
  const eData = eImg.data;
  let touched = false;
  for (let i = 0; i < w * h; i++) {
    const i4 = i * 4;
    const m = (mData[i4] / 255) * (mData[i4 + 3] / 255);
    if (m <= 0.01) continue;
    touched = true;
    const inv = 1 - m;
    eData[i4] = Math.round(eData[i4] * inv + rData[i4] * m);
    eData[i4 + 1] = Math.round(eData[i4 + 1] * inv + rData[i4 + 1] * m);
    eData[i4 + 2] = Math.round(eData[i4 + 2] * inv + rData[i4 + 2] * m);
  }
  if (touched) eCtx.putImageData(eImg, 0, 0);
  return touched;
}
