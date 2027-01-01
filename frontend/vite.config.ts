import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Remove large onnxruntime-web WASM binaries from dist/assets because
// runtime loads them from jsDelivr CDN (keeps CF Workers assets < 1 MB).
function stripOrtWasmPlugin() {
  return {
    name: "strip-ort-wasm",
    closeBundle() {
      const assetsDir = path.resolve(__dirname, "dist/assets");
      if (!fs.existsSync(assetsDir)) return;
      for (const f of fs.readdirSync(assetsDir)) {
        if (f.endsWith(".wasm")) {
          fs.unlinkSync(path.join(assetsDir, f));
        }
      }
    },
  };
}

export default defineConfig({
  plugins: [react(), stripOrtWasmPlugin()],
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8765",
      "/ws": {
        target: "ws://127.0.0.1:8765",
        ws: true,
      },
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
});
