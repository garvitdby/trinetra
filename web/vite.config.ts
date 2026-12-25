/// <reference types="vitest/config" />
import { defineConfig, type Plugin } from "vite";
import { CONFIG } from "./src/config.gen.ts";

// COOP/COEP make the page cross-origin isolated, which onnxruntime-web needs for WASM threads.
// Production sets the same headers in public/_headers.
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

/**
 * Emit sw.js that precaches the build and the models, so the demo works offline after load.
 * No skipWaiting(): a new version waits until every tab is closed. Taking over earlier deletes the
 * old cache under an open tab, whose hashed worker file no longer exists on the server.
 */
function serviceWorker(): Plugin {
  return {
    name: "trinetra-sw",
    apply: "build",
    generateBundle(_, bundle) {
      const files = Object.keys(bundle).map((f) => `/${f}`);
      const models = Object.values(CONFIG.models).map((m) => `/models/${m.file}`);
      const urls = ["/", ...files, ...models];
      const version = models.map((m) => m.slice(-12)).join("") + files.length + Date.now();
      this.emitFile({
        type: "asset",
        fileName: "sw.js",
        source: `const CACHE = ${JSON.stringify(`trinetra-${version}`)};
const URLS = ${JSON.stringify(urls)};
self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(URLS)));
});
self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});
self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin) return;
  const key = e.request.mode === "navigate" ? "/" : url.pathname;
  e.respondWith(caches.match(key).then((hit) => hit || fetch(e.request)));
});
`,
      });
    },
  };
}

export default defineConfig({
  plugins: [serviceWorker()],
  oxc: { jsx: { runtime: "automatic", importSource: "preact" } },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  worker: { format: "es" },
  server: { headers: isolation },
  preview: { headers: isolation },
  build: { target: "es2022", chunkSizeWarningLimit: 1000 },
  test: { include: ["test/**/*.test.ts"] },
});
