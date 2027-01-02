import type { PipelineOptions } from "../types";

const PNG_SIG = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
const RECIPE_KEYWORD = "fovara_recipe";

let crcTable: Uint32Array | null = null;
function getCrcTable(): Uint32Array {
  if (crcTable) return crcTable;
  const tbl = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    tbl[n] = c >>> 0;
  }
  crcTable = tbl;
  return tbl;
}

function crc32(bytes: Uint8Array): number {
  const tbl = getCrcTable();
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = tbl[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function isPng(bytes: Uint8Array): boolean {
  if (bytes.length < 24) return false;
  for (let i = 0; i < 8; i++) {
    if (bytes[i] !== PNG_SIG[i]) return false;
  }
  return true;
}

function buildTextChunk(keyword: string, text: string): Uint8Array {
  const enc = new TextEncoder();
  const kBytes = enc.encode(keyword);
  const tBytes = enc.encode(text);
  const dataLen = kBytes.length + 1 + tBytes.length;
  const chunk = new Uint8Array(4 + 4 + dataLen + 4);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, dataLen, false);
  chunk[4] = 0x74; // t
  chunk[5] = 0x45; // E
  chunk[6] = 0x58; // X
  chunk[7] = 0x74; // t
  chunk.set(kBytes, 8);
  chunk[8 + kBytes.length] = 0;
  chunk.set(tBytes, 9 + kBytes.length);
  const crc = crc32(chunk.subarray(4, 8 + dataLen));
  view.setUint32(8 + dataLen, crc, false);
  return chunk;
}

export async function injectPngRecipe(pngBlob: Blob, options: PipelineOptions): Promise<Blob> {
  try {
    const src = new Uint8Array(await pngBlob.arrayBuffer());
    if (!isPng(src)) return pngBlob;
    const sanitized = options.lut3d
      ? { ...options, lut3d: { name: options.lut3d.name, size: options.lut3d.size, data: [] } }
      : options;
    const json = JSON.stringify(sanitized);
    const textChunk = buildTextChunk(RECIPE_KEYWORD, json);
    // Insert right before IEND chunk
    let offset = 8;
    while (offset + 8 <= src.length) {
      const view = new DataView(src.buffer, src.byteOffset + offset, 8);
      const len = view.getUint32(0, false);
      const type = String.fromCharCode(src[offset + 4], src[offset + 5], src[offset + 6], src[offset + 7]);
      if (type === "IEND") {
        const out = new Uint8Array(src.length + textChunk.length);
        out.set(src.subarray(0, offset), 0);
        out.set(textChunk, offset);
        out.set(src.subarray(offset), offset + textChunk.length);
        return new Blob([out], { type: "image/png" });
      }
      offset += 12 + len;
    }
    return pngBlob;
  } catch {
    return pngBlob;
  }
}

export async function extractPngRecipe(file: File | Blob): Promise<Partial<PipelineOptions> | null> {
  try {
    if (file.type && file.type !== "image/png") return null;
    const src = new Uint8Array(await file.arrayBuffer());
    if (!isPng(src)) return null;
    const dec = new TextDecoder();
    let offset = 8;
    while (offset + 12 <= src.length) {
      const view = new DataView(src.buffer, src.byteOffset + offset, 8);
      const len = view.getUint32(0, false);
      const type = String.fromCharCode(src[offset + 4], src[offset + 5], src[offset + 6], src[offset + 7]);
      if (type === "tEXt" && offset + 8 + len <= src.length) {
        const payload = src.subarray(offset + 8, offset + 8 + len);
        const nul = payload.indexOf(0);
        if (nul > 0) {
          const kw = dec.decode(payload.subarray(0, nul));
          if (kw === RECIPE_KEYWORD) {
            const raw = dec.decode(payload.subarray(nul + 1));
            const parsed = JSON.parse(raw);
            if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
              return parsed as Partial<PipelineOptions>;
            }
          }
        }
      }
      if (type === "IEND") break;
      offset += 12 + len;
    }
    return null;
  } catch {
    return null;
  }
}
