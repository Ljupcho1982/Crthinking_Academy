// Офлајн кеш за CRThinking AI академија. Верзијата се менува со секоја нова градба.
const CACHE = "crt-academy-14b75cd589";
const FILES = ["./", "manifest.webmanifest", "app.js", "pwa.js", "data/m01-05.js", "data/m06-10.js", "data/m11-15.js", "data/plan.js", "code/m01.py", "code/m02.py", "code/m03.py", "code/m04.py", "code/m05.py", "code/m06.py", "code/m07.py", "code/m08.py", "code/m09.py", "code/m10.py", "code/m11.py", "code/m12.py", "code/m13.py", "code/m14.py", "code/m15.py", "notebooks/m01.ipynb", "notebooks/m02.ipynb", "notebooks/m03.ipynb", "notebooks/m04.ipynb", "notebooks/m05.ipynb", "notebooks/m06.ipynb", "notebooks/m07.ipynb", "notebooks/m08.ipynb", "notebooks/m09.ipynb", "notebooks/m10.ipynb", "notebooks/m11.ipynb", "notebooks/m12.ipynb", "notebooks/m13.ipynb", "notebooks/m14.ipynb", "notebooks/m15.ipynb", "icons/apple-touch-icon.png", "icons/favicon-32.png", "icons/icon-192.png", "icons/icon-512.png", "icons/icon-maskable-512.png"];
self.addEventListener("install", e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k.startsWith("crt-academy-") && k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener("fetch", e => {
  const r = e.request;
  if (r.method !== "GET" || new URL(r.url).origin !== location.origin) return;
  if (r.mode === "navigate") {
    e.respondWith(caches.match("./", {cacheName: CACHE}).then(m => {
      if (!m) return fetch(r);
      return m.redirected ? m.blob().then(b => new Response(b, {status: 200, headers: m.headers})) : m;
    }).catch(() => fetch(r)));
    return;
  }
  e.respondWith(caches.match(r, {cacheName: CACHE, ignoreSearch: true}).then(m => m || fetch(r)).catch(() => fetch(r)));
});
