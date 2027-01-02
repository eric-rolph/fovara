/**
 * Pure TypeScript Adobe Photoshop PSD v1 (8-bit RGB/RGBA, uncompressed) layered writer.
 * Generates standards-compliant files with named layers and a flattened composite preview.
 */

export interface PsdLayerInput {
  name: string;
  canvas: HTMLCanvasElement;
}

function pascalNamePadded4(name: string): Uint8Array {
  const clean = name.slice(0, 250);
  const len = clean.length;
  const total = 1 + len;
  const pad = (4 - (total % 4)) % 4;
  const out = new Uint8Array(total + pad);
  out[0] = len;
  for (let i = 0; i < len; i++) {
    const code = clean.charCodeAt(i);
    out[1 + i] = code < 128 ? code : 0x3f;
  }
  return out;
}

function writeAscii(dst: Uint8Array, offset: number, s: string): number {
  for (let i = 0; i < s.length; i++) dst[offset + i] = s.charCodeAt(i);
  return offset + s.length;
}

function concatBytes(parts: Uint8Array[]): Uint8Array<ArrayBuffer> {
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(new ArrayBuffer(total));
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.length;
  }
  return out;
}

export function buildLayeredPsdBlob(layers: PsdLayerInput[]): Blob {
  if (!layers.length) throw new Error("PSD export requires at least one layer");
  const w = layers[0].canvas.width;
  const h = layers[0].canvas.height;
  const planeLen = w * h;

  const layerRecParts: Uint8Array[] = [];
  const layerDataParts: Uint8Array[] = [];
  let topRgba: Uint8ClampedArray | null = null;

  for (const layer of layers) {
    const srcCv = document.createElement("canvas");
    srcCv.width = w;
    srcCv.height = h;
    srcCv.getContext("2d")!.drawImage(layer.canvas, 0, 0, w, h);
    const rgba = srcCv.getContext("2d")!.getImageData(0, 0, w, h).data;
    topRgba = rgba;

    const pname = pascalNamePadded4(layer.name);
    const extraInnerLen = 8 + pname.length;
    // Record: bbox(16) + chCount(2) + 4*chInfo(24) + 8BIM(4) + norm(4) + opacity/clip/flags/pad(4) + extraLen(4) + extraInner
    const rec = new Uint8Array(16 + 2 + 24 + 4 + 4 + 4 + 4 + extraInnerLen);
    const rv = new DataView(rec.buffer);
    let o = 0;
    rv.setInt32(o, 0, false); o += 4; // top
    rv.setInt32(o, 0, false); o += 4; // left
    rv.setInt32(o, h, false); o += 4; // bottom
    rv.setInt32(o, w, false); o += 4; // right
    rv.setUint16(o, 4, false); o += 2; // 4 channels: A, R, G, B
    for (const cid of [-1, 0, 1, 2]) {
      rv.setInt16(o, cid, false); o += 2;
      rv.setUint32(o, planeLen + 2, false); o += 4;
    }
    o = writeAscii(rec, o, "8BIM");
    o = writeAscii(rec, o, "norm");
    rec[o++] = 255; // opacity
    rec[o++] = 0;   // clipping
    rec[o++] = 0;   // flags
    rec[o++] = 0;   // filler
    rv.setUint32(o, extraInnerLen, false); o += 4;
    rv.setUint32(o, 0, false); o += 4; // mask data length = 0
    rv.setUint32(o, 0, false); o += 4; // blending ranges length = 0
    rec.set(pname, o);
    layerRecParts.push(rec);

    // Channel planar uncompressed data: A(3), R(0), G(1), B(2)
    for (const chIdx of [3, 0, 1, 2]) {
      const chBuf = new Uint8Array(2 + planeLen);
      // compression = 0 (raw)
      for (let i = 0; i < planeLen; i++) {
        chBuf[2 + i] = rgba[i * 4 + chIdx];
      }
      layerDataParts.push(chBuf);
    }
  }

  const layerInfoPayload = concatBytes([
    new Uint8Array(new Uint16Array([layers.length]).buffer).length
      ? (() => {
          const b = new Uint8Array(2);
          new DataView(b.buffer).setInt16(0, layers.length, false);
          return b;
        })()
      : new Uint8Array(2),
    ...layerRecParts,
    ...layerDataParts,
  ]);
  const paddedLayerInfo =
    layerInfoPayload.length % 2 === 1
      ? concatBytes([layerInfoPayload, new Uint8Array(1)])
      : layerInfoPayload;

  const layerInfoLenBuf = new Uint8Array(4);
  new DataView(layerInfoLenBuf.buffer).setUint32(0, paddedLayerInfo.length, false);
  const lmBody = concatBytes([layerInfoLenBuf, paddedLayerInfo, new Uint8Array(4)]); // global mask len = 0
  const lmLenBuf = new Uint8Array(4);
  new DataView(lmLenBuf.buffer).setUint32(0, lmBody.length, false);

  // Header (26 bytes) + color mode len (4) + image resources len (4)
  const header = new Uint8Array(26 + 4 + 4);
  const hv = new DataView(header.buffer);
  writeAscii(header, 0, "8BPS");
  hv.setUint16(4, 1, false);  // version 1
  hv.setUint16(12, 4, false); // 4 channels (RGBA)
  hv.setUint32(14, h, false);
  hv.setUint32(18, w, false);
  hv.setUint16(22, 8, false); // 8-bit depth
  hv.setUint16(24, 3, false); // RGB color mode
  // color mode len = 0, image resources len = 0

  // Flattened composite preview (R, G, B, A)
  const composite = new Uint8Array(2 + planeLen * 4);
  if (topRgba) {
    for (let i = 0; i < planeLen; i++) {
      composite[2 + i] = topRgba[i * 4];
      composite[2 + planeLen + i] = topRgba[i * 4 + 1];
      composite[2 + planeLen * 2 + i] = topRgba[i * 4 + 2];
      composite[2 + planeLen * 3 + i] = topRgba[i * 4 + 3];
    }
  }

  return new Blob([header, lmLenBuf, lmBody, composite], { type: "image/vnd.adobe.photoshop" });
}
