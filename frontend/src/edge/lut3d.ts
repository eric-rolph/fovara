import type { CubeLutData } from "../types";

/**
 * Parse an industry-standard Adobe/DaVinci Resolve `.cube` 3D LUT file.
 * Supports TITLE, DOMAIN_MIN/MAX comments, and sizes 2..65 (R-fastest ordering).
 */
export function parseCubeLut(text: string, fallbackName = "Custom LUT"): CubeLutData {
  let name = fallbackName;
  let size = 0;
  const values: number[] = [];
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line || line.startsWith("#")) continue;
    if (line.toUpperCase().startsWith("TITLE")) {
      const m = line.match(/TITLE\s+"?([^"]+)"?/i);
      if (m && m[1].trim()) name = m[1].trim();
      continue;
    }
    if (line.toUpperCase().startsWith("LUT_3D_SIZE")) {
      const parts = line.split(/\s+/);
      const parsed = Number(parts[1]);
      if (!Number.isInteger(parsed) || parsed < 2 || parsed > 65) {
        throw new Error(`Invalid LUT_3D_SIZE: ${parts[1]}`);
      }
      size = parsed;
      continue;
    }
    if (
      line.toUpperCase().startsWith("DOMAIN_MIN") ||
      line.toUpperCase().startsWith("DOMAIN_MAX") ||
      line.toUpperCase().startsWith("LUT_1D_SIZE") ||
      line.toUpperCase().startsWith("LUT_1D_INPUT_RANGE") ||
      line.toUpperCase().startsWith("LUT_3D_INPUT_RANGE")
    ) {
      continue;
    }
    const parts = line.split(/\s+/);
    if (parts.length >= 3) {
      const r = Number(parts[0]);
      const g = Number(parts[1]);
      const b = Number(parts[2]);
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
        values.push(Math.max(0, Math.min(1, r)), Math.max(0, Math.min(1, g)), Math.max(0, Math.min(1, b)));
      }
    }
  }
  if (!size) {
    throw new Error("Missing LUT_3D_SIZE header in .cube file");
  }
  const expected = size * size * size * 3;
  if (values.length !== expected) {
    throw new Error(`Expected ${expected / 3} RGB rows for size ${size} .cube LUT, found ${values.length / 3}`);
  }
  return { name, size, data: values };
}

/** Exact trilinear 3D LUT interpolation in R-fastest `.cube` order. */
export function evalLut3dPixel(
  r: number,
  g: number,
  b: number,
  size: number,
  data: ArrayLike<number>
): [number, number, number] {
  const maxIdx = size - 1;
  const rf = Math.max(0, Math.min(1, r)) * maxIdx;
  const gf = Math.max(0, Math.min(1, g)) * maxIdx;
  const bf = Math.max(0, Math.min(1, b)) * maxIdx;
  const r0 = Math.floor(rf);
  const g0 = Math.floor(gf);
  const b0 = Math.floor(bf);
  const r1 = Math.min(maxIdx, r0 + 1);
  const g1 = Math.min(maxIdx, g0 + 1);
  const b1 = Math.min(maxIdx, b0 + 1);
  const tr = rf - r0;
  const tg = gf - g0;
  const tb = bf - b0;
  const s2 = size * size;
  const at = (ri: number, gi: number, bi: number, ch: number) => data[(bi * s2 + gi * size + ri) * 3 + ch];
  const out: [number, number, number] = [0, 0, 0];
  for (let ch = 0; ch < 3; ch++) {
    const c00 = at(r0, g0, b0, ch) * (1 - tr) + at(r1, g0, b0, ch) * tr;
    const c10 = at(r0, g1, b0, ch) * (1 - tr) + at(r1, g1, b0, ch) * tr;
    const c01 = at(r0, g0, b1, ch) * (1 - tr) + at(r1, g0, b1, ch) * tr;
    const c11 = at(r0, g1, b1, ch) * (1 - tr) + at(r1, g1, b1, ch) * tr;
    const c0 = c00 * (1 - tg) + c10 * tg;
    const c1 = c01 * (1 - tg) + c11 * tg;
    out[ch] = Math.max(0, Math.min(1, c0 * (1 - tb) + c1 * tb));
  }
  return out;
}

/**
 * Convert a 3-way color wheel tuple `[hueDeg, sat, luma]` (hue 0..360, sat 0..1, luma -1..1)
 * into a zero-luma RGB chromaticity offset plus master luma offset.
 * Shared verbatim across WGSL, CPU fallback, Python, and `.cube` LUT export.
 */
export function wheelToRgbDelta(
  wheel: [number, number, number] | null | undefined,
  chromaScale = 0.28,
  lumaScale = 0.28
): [number, number, number] {
  if (!wheel) return [0, 0, 0];
  const hueRad = ((wheel[0] ?? 0) * Math.PI) / 180;
  const sat = Math.max(0, Math.min(1, wheel[1] ?? 0));
  const luma = Math.max(-1, Math.min(1, wheel[2] ?? 0));
  let cr = Math.cos(hueRad);
  let cg = Math.cos(hueRad - (2 * Math.PI) / 3);
  let cb = Math.cos(hueRad - (4 * Math.PI) / 3);
  const mean = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;
  cr -= mean;
  cg -= mean;
  cb -= mean;
  return [
    luma * lumaScale + cr * sat * chromaScale,
    luma * lumaScale + cg * sat * chromaScale,
    luma * lumaScale + cb * sat * chromaScale,
  ];
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function sCurve(v: number, amt: number): number {
  const c = clamp01(v);
  const s = c * c * (3 - 2 * c);
  return clamp01(c * (1 - amt) + s * amt);
}

function buildSynthesizedLut(
  name: string,
  size: number,
  fn: (r: number, g: number, b: number) => [number, number, number]
): CubeLutData {
  const data = new Array<number>(size * size * size * 3);
  const denom = Math.max(1, size - 1);
  let p = 0;
  for (let bi = 0; bi < size; bi++) {
    const b = bi / denom;
    for (let gi = 0; gi < size; gi++) {
      const g = gi / denom;
      for (let ri = 0; ri < size; ri++) {
        const r = ri / denom;
        const [or, og, ob] = fn(r, g, b);
        data[p++] = clamp01(or);
        data[p++] = clamp01(og);
        data[p++] = clamp01(ob);
      }
    }
  }
  return { name, size, data };
}

export interface BuiltinStudioLutSpec {
  id: string;
  name: string;
  nameZh: string;
  build: () => CubeLutData;
}

export const BUILTIN_STUDIO_LUTS: BuiltinStudioLutSpec[] = [
  {
    id: "kodak2383",
    name: "Kodak 2383",
    nameZh: "柯达 2383",
    build: () =>
      buildSynthesizedLut("Kodak 2383", 17, (r, g, b) => {
        // Cinema print S-curve, cool teal shadows, warm ivory highlights, gentle rolloff
        let cr = sCurve(r, 0.36);
        let cg = sCurve(g, 0.34);
        let cb = sCurve(b, 0.32);
        const lum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;
        const sh = Math.pow(1 - lum, 2.0);
        const hi = Math.pow(lum, 1.8);
        cr += -0.028 * sh + 0.042 * hi;
        cg += 0.008 * sh + 0.016 * hi;
        cb += 0.032 * sh - 0.038 * hi;
        // Subtle cinema saturation & lifted print black / soft white knee
        const l2 = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;
        cr = l2 + (cr - l2) * 1.08;
        cg = l2 + (cg - l2) * 1.04;
        cb = l2 + (cb - l2) * 1.02;
        const knee = (x: number) => 0.018 + clamp01(x) * 0.962;
        return [knee(cr), knee(cg), knee(cb)];
      }),
  },
  {
    id: "fuji3513",
    name: "Fuji 3513",
    nameZh: "富士 3513",
    build: () =>
      buildSynthesizedLut("Fuji 3513", 17, (r, g, b) => {
        // Muted emerald greens, creamy warm skin highlights, matte shadows
        let cr = sCurve(r, 0.24);
        let cg = sCurve(g, 0.22);
        let cb = sCurve(b, 0.20);
        const lum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;
        const greenness = Math.max(0, cg - Math.max(cr, cb));
        cr -= greenness * 0.06;
        cg += greenness * 0.03;
        cb += greenness * 0.08;
        const sh = Math.pow(1 - lum, 1.9);
        const hi = Math.pow(lum, 1.7);
        cr += -0.012 * sh + 0.036 * hi;
        cg += 0.014 * sh + 0.024 * hi;
        cb += 0.022 * sh - 0.018 * hi;
        const matte = (x: number) => 0.034 + clamp01(x) * 0.946;
        return [matte(cr), matte(cg), matte(cb)];
      }),
  },
  {
    id: "teal_orange",
    name: "Teal & Orange",
    nameZh: "青橙电影",
    build: () =>
      buildSynthesizedLut("Teal & Orange", 17, (r, g, b) => {
        // Smooth complementary shadow/highlight separation preserving neutral mid-skin
        let cr = sCurve(r, 0.30);
        let cg = sCurve(g, 0.30);
        let cb = sCurve(b, 0.30);
        const lum = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb;
        const sh = Math.pow(1 - lum, 2.2) * (1 - Math.pow(lum, 3.0));
        const hi = Math.pow(lum, 1.65);
        const midProtect = 1 - 0.45 * Math.exp(-Math.pow((lum - 0.56) / 0.16, 2));
        cr += (-0.075 * sh + 0.095 * hi) * midProtect;
        cg += (0.018 * sh + 0.014 * hi) * midProtect;
        cb += (0.088 * sh - 0.088 * hi) * midProtect;
        return [cr, cg, cb];
      }),
  },
  {
    id: "bleach_bypass",
    name: "Bleach Bypass",
    nameZh: "跳漂银留",
    build: () =>
      buildSynthesizedLut("Bleach Bypass", 17, (r, g, b) => {
        // Silver-retention high contrast, 55% saturation, cool metallic midtones
        const lum0 = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        const desat = 0.55;
        let cr = lum0 + (r - lum0) * desat;
        let cg = lum0 + (g - lum0) * desat;
        let cb = lum0 + (b - lum0) * desat;
        // Overlay blend with high-contrast silver luminance
        const sLum = sCurve(lum0, 0.72);
        const ov = (c: number) => (c < 0.5 ? 2 * c * sLum : 1 - 2 * (1 - c) * (1 - sLum));
        cr = sCurve(cr * 0.55 + ov(cr) * 0.45, 0.42);
        cg = sCurve(cg * 0.55 + ov(cg) * 0.45, 0.42);
        cb = sCurve(cb * 0.55 + ov(cb) * 0.45, 0.42);
        return [cr * 0.96, cg * 0.99, clamp01(cb * 1.04 + 0.012)];
      }),
  },
  {
    id: "trix400",
    name: "Tri-X 400",
    nameZh: "Tri-X 400 黑白",
    build: () =>
      buildSynthesizedLut("Tri-X 400", 17, (r, g, b) => {
        // Red-filter panchromatic high-contrast silver monochrome
        const mono = 0.46 * r + 0.42 * g + 0.12 * b;
        const toned = sCurve(mono, 0.58);
        const c = 0.02 + toned * 0.96;
        // Subtle warm selenium silver tone
        return [clamp01(c * 1.015), c, clamp01(c * 0.975)];
      }),
  },
];

const _BUILTIN_LUT_CACHE = new Map<string, CubeLutData>();

export function getBuiltinStudioLut(id: string): CubeLutData | null {
  const hit = _BUILTIN_LUT_CACHE.get(id);
  if (hit) return hit;
  const spec = BUILTIN_STUDIO_LUTS.find((s) => s.id === id);
  if (!spec) return null;
  const built = spec.build();
  _BUILTIN_LUT_CACHE.set(id, built);
  return built;
}

/** Generate a standards-compliant Adobe/DaVinci `.cube` 3D LUT file. */
export function generateCubeLutText(
  title: string,
  size: number,
  transform: (r: number, g: number, b: number) => [number, number, number]
): string {
  const safeTitle = (title || "Fovara Grade").replace(/"/g, "'");
  const lines: string[] = [
    "# Generated by Fovara Studio",
    `TITLE "${safeTitle}"`,
    `LUT_3D_SIZE ${size}`,
    "DOMAIN_MIN 0.0 0.0 0.0",
    "DOMAIN_MAX 1.0 1.0 1.0",
  ];
  const denom = Math.max(1, size - 1);
  for (let bi = 0; bi < size; bi++) {
    const b = bi / denom;
    for (let gi = 0; gi < size; gi++) {
      const g = gi / denom;
      for (let ri = 0; ri < size; ri++) {
        const r = ri / denom;
        const [or, og, ob] = transform(r, g, b);
        lines.push(
          `${Math.max(0, Math.min(1, or)).toFixed(6)} ${Math.max(0, Math.min(1, og)).toFixed(6)} ${Math.max(0, Math.min(1, ob)).toFixed(6)}`
        );
      }
    }
  }
  return lines.join("\n") + "\n";
}
