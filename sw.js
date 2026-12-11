/* Yazdi-YCCA-APCA-Lab Offline Service Worker (v5.5) */
const CACHE_NAME = "yazdi-ycca-apca-v55-nlc";
const PRECACHE_URLS = [
  "./",
  "./CHANGELOG.md",
  "./MOBILE_GITHUB_PAGES_GUIDE.md",
  "./README.md",
  "./REPORT_TEMPLATE.md",
  "./SCHEMA.md",
  "./V55_GUIDE.md",
  "./apcaWorker-C7_i6GfV.js",
  "./apple-touch-icon.png",
  "./benchmarkSuite-BiYSu74e.css",
  "./benchmarkSuite-DVqSX4Ys.js",
  "./bridge.js",
  "./demo.html",
  "./engine.html",
  "./experience-memory.v1.json",
  "./icon-512.png",
  "./icon.png",
  "./icon.svg",
  "./index.html",
  "./nlc.html",
  "./nlc-apca-v55.js",
  "./nlc-benchmark-v55.js",
  "./nlc-core-v55.js",
  "./nlc-datasets-v55.js",
  "./nlc-experience-v55.js",
  "./nlc-longcontext-v55.js",
  "./nlc-tools-v55.js",
  "./nlc-ui-v55.js",
  "./nlc-worker-v55.js",
  "./nlc-logic-train.json",
  "./nlc-logic-val.json",
  "./manifest.webmanifest",
  "./ort-wasm-simd-threaded.asyncify-CxOG5pUO.wasm.part00",
  "./ort-wasm-simd-threaded.asyncify-CxOG5pUO.wasm.part01",
  "./pwa-192x192.png",
  "./pwa-512x512.png",
  "./pwa-maskable-512x512.png",
  "./src-Bu3iPJYJ.js",
  "./strategy-selection-dataset.v2.json",
  "./tests-BLPnlJs6.js",
  "./tests.html",
  "./train_nlc_hybrid.py",
  "./transformers.web-D4xeUEgW.js",
  "./widget.js",
  "./ycca-scientist-enriched_3176c654.json"
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(PRECACHE_URLS))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => k.startsWith('yazdi-ycca-apca-') && k !== CACHE_NAME)
            .map((k) => caches.delete(k))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  if (req.mode === 'navigate') {
    event.respondWith(
      fetch(req)
        .then((resp) => {
          const clone = resp.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, clone));
          return resp;
        })
        .catch(() => caches.match(req).then((hit) => hit || caches.match('./index.html')))
    );
    return;
  }

  event.respondWith(
    caches.match(req).then((cached) => {
      if (cached) return cached;
      return fetch(req).then((resp) => {
        if (resp && resp.ok) {
          const clone = resp.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, clone));
        }
        return resp;
      });
    })
  );
});
