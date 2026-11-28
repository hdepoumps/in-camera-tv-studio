import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { resolve } from "node:path";

// Pages: tv (HDMI output), pilot (laptop console), calculator (Setup Calculator), gallery (scenes).
// In development, API and WebSocket calls are proxied to the Python orchestrator (port 8765).
export default defineConfig({
  plugins: [react()],
  root: resolve(__dirname),
  publicDir: false,
  server: {
    port: 5173,
    fs: { allow: [resolve(__dirname, "..")] },
    proxy: {
      "/api": "http://127.0.0.1:8765",
      "/stream": "http://127.0.0.1:8765",
      "/scene-files": "http://127.0.0.1:8765",
      "/ws": { target: "ws://127.0.0.1:8765", ws: true },
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    rollupOptions: {
      input: {
        tv: resolve(__dirname, "tv.html"),
        pilot: resolve(__dirname, "pilot.html"),
        calculator: resolve(__dirname, "calculator.html"),
        gallery: resolve(__dirname, "gallery.html"),
      },
    },
  },
  test: { environment: "node", include: ["src/**/*.test.ts"] },
} as any);
