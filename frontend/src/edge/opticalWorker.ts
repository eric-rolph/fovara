import type { PipelineOptions } from "../types";
import { applyOpticalSharpenImageData } from "./opticalSharpen";

interface WorkerRequest {
  id: number;
  buffer: ArrayBuffer;
  w: number;
  h: number;
  opts: PipelineOptions;
  subjectBuffer?: ArrayBuffer | null;
}

self.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  const { id, buffer, w, h, opts, subjectBuffer } = ev.data;
  const data = new Uint8ClampedArray(buffer);
  const subjectMask = subjectBuffer ? new Float32Array(subjectBuffer) : null;
  const meta = applyOpticalSharpenImageData(data, w, h, opts, subjectMask);
  meta.backend = "worker-cpu";
  (self as unknown as Worker).postMessage(
    { id, buffer: data.buffer, meta },
    [data.buffer]
  );
};
