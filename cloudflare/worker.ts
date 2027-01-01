export interface Env {
  ASSETS: {
    fetch(request: Request): Promise<Response>;
  };
}

// Strict allowlist for streaming CORS proxy (zero Worker RAM buffering, <2 ms CPU)
const EDGE_MODEL_ALLOWLIST: Record<string, { url: string; contentType: string }> = {
  general: {
    url: "https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model.onnx",
    contentType: "application/octet-stream",
  },
  web_photo: {
    url: "https://huggingface.co/Xenova/swin2SR-compressed-sr-x4-48/resolve/main/onnx/model_quantized.onnx",
    contentType: "application/octet-stream",
  },
  balanced_2x: {
    url: "https://huggingface.co/Xenova/swin2SR-classical-sr-x2-64/resolve/main/onnx/model_quantized.onnx",
    contentType: "application/octet-stream",
  },
  text: {
    url: "https://github.com/starinspace/StarinspaceUpscale/releases/download/Models/2x_Text2HD_v.1-RealPLKSR.onnx",
    contentType: "application/octet-stream",
  },
  dejpeg: {
    url: "https://github.com/Phhofm/models/releases/download/1xDeJPG_realplksr_otf/1xDeJPG_realplksr_otf_fp32_fullyoptimized.onnx",
    contentType: "application/octet-stream",
  },
  subject_mask: {
    url: "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
    contentType: "application/octet-stream",
  },
  nafnet_deblur: {
    url: "https://huggingface.co/mlboydaisuke/NAFNet-GoPro-width32-OpenVINO/resolve/main/nafnet_fp16.onnx",
    contentType: "application/octet-stream",
  },
};

const EDGE_SAMPLES = [
  {
    id: "sample_compressed_landscape",
    name: "compressed_landscape.jpg",
    url: "/samples/compressed_landscape.jpg",
    width: 480,
    height: 320,
    has_alpha: false,
    bit_depth: 8,
    original_format: "JPEG",
    is_sample: true,
    size_bytes: 5866,
  },
  {
    id: "sample_soft_ui_screenshot",
    name: "soft_ui_screenshot.jpg",
    url: "/samples/soft_ui_screenshot.jpg",
    width: 280,
    height: 160,
    has_alpha: false,
    bit_depth: 8,
    original_format: "JPEG",
    is_sample: true,
    size_bytes: 4285,
  },
  {
    id: "sample_cel_illustration",
    name: "cel_illustration.png",
    url: "/samples/cel_illustration.png",
    width: 192,
    height: 192,
    has_alpha: false,
    bit_depth: 8,
    original_format: "PNG",
    is_sample: true,
    size_bytes: 7069,
  },
  {
    id: "sample_vintage_scratched_bw",
    name: "vintage_scratched_bw.png",
    url: "/samples/vintage_scratched_bw.png",
    width: 480,
    height: 320,
    has_alpha: false,
    bit_depth: 8,
    original_format: "PNG",
    is_sample: true,
    size_bytes: 142126,
  },
];

function corsHeaders(): Record<string, string> {
  return {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Range",
  };
}

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      ...corsHeaders(),
    },
  });
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);

    if (request.method === "OPTIONS" && url.pathname.startsWith("/api/")) {
      return new Response(null, { status: 204, headers: corsHeaders() });
    }

    if (url.pathname === "/api/system") {
      return jsonResponse({
        mode: "edge-webgpu",
        device: "webgpu",
        gpu_name: "Browser WebGPU (Edge)",
        cuda_version: null,
        torch_version: "onnxruntime-web",
        vram_total_mb: 0,
        vram_free_mb: 0,
        vram_used_mb: 0,
        supports_bf16: false,
        supports_fp16: true,
        platform_name: "Cloudflare Workers + Browser GPU",
        python_version: "WebGPU / WASM",
        models_dir: "Browser Cache API",
        outputs_dir: "Browser Download",
        disk_free_gb: 0,
        available_devices: [{ id: "webgpu", label: "Browser WebGPU / WASM" }],
        heif_available: false,
        kandinsky_available: false,
      });
    }

    if (url.pathname === "/api/samples") {
      return jsonResponse({ samples: EDGE_SAMPLES });
    }

    if (url.pathname.startsWith("/api/edge-model/")) {
      const modelId = url.pathname.slice("/api/edge-model/".length).replace(/[^a-z0-9_-]/gi, "");
      const target = EDGE_MODEL_ALLOWLIST[modelId];
      if (!target) {
        return jsonResponse({ detail: `Edge model not allowlisted: ${modelId}` }, 404);
      }
      const upstream = await fetch(target.url, {
        headers: { "User-Agent": "Fovara-Edge/1.0" },
        redirect: "follow",
      });
      if (!upstream.ok || !upstream.body) {
        return jsonResponse({ detail: `Upstream model fetch failed (HTTP ${upstream.status})` }, 502);
      }
      const headers = new Headers(corsHeaders());
      headers.set("Content-Type", target.contentType);
      headers.set("Cache-Control", "public, max-age=86400, immutable");
      const cl = upstream.headers.get("Content-Length");
      if (cl) headers.set("Content-Length", cl);
      return new Response(request.method === "HEAD" ? null : upstream.body, {
        status: 200,
        headers,
      });
    }

    if (url.pathname.startsWith("/api/")) {
      return jsonResponse(
        {
          detail: "Endpoint runs locally in the browser in Cloudflare Edge mode.",
          mode: "edge-webgpu",
        },
        404
      );
    }

    const assetResp = await env.ASSETS.fetch(request);
    const headers = new Headers(assetResp.headers);
    // Enable crossOriginIsolated for multi-threaded WASM SIMD while permitting CDN & 127.0.0.1 PNA fetches
    headers.set("Cross-Origin-Opener-Policy", "same-origin");
    headers.set("Cross-Origin-Embedder-Policy", "credentialless");
    headers.set("Cross-Origin-Resource-Policy", "cross-origin");
    return new Response(assetResp.body, {
      status: assetResp.status,
      statusText: assetResp.statusText,
      headers,
    });
  },
};
