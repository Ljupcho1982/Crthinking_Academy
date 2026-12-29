// Инсталирање, офлајн кеш и известување за нова верзија. Во Claude артефакт не прави ништо освен текстот.
(() => {
  const $ = id => document.getElementById(id);
  const standalone = (self.matchMedia && matchMedia("(display-mode: standalone)").matches) || navigator.standalone === true;
  if (self.claude) {
    $("instText").textContent = "Кога академијата ќе биде поставена на твоја адреса, ќе може да се инсталира како апликација и да работи без интернет. Кодот се пушта во Colab, Kaggle или на твојот GPU.";
    return;
  }
  if (standalone) $("instText").textContent = "Академијата е инсталирана и работи без интернет. Кодот се пушта во Colab, Kaggle или на твојот GPU.";
  let deferred = null;
  addEventListener("beforeinstallprompt", e => { e.preventDefault(); deferred = e; $("installBtn").hidden = false; });
  addEventListener("appinstalled", () => { deferred = null; $("installBtn").hidden = true; $("instText").textContent = "Академијата е инсталирана. Отвори ја од иконата."; });
  $("installBtn").onclick = async () => { if (!deferred) return; deferred.prompt(); await deferred.userChoice.catch(() => {}); deferred = null; $("installBtn").hidden = true; };
  const ios = /iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  if (ios && !standalone) $("iosHint").hidden = false;
  const okOrigin = location.protocol === "https:" || location.hostname === "localhost" || location.hostname === "127.0.0.1";
  if (!("serviceWorker" in navigator) || !okOrigin) return;
  let reloading = false, hadController = !!navigator.serviceWorker.controller;
  navigator.serviceWorker.addEventListener("controllerchange", () => {
    if (!hadController) { hadController = true; return; }
    $("updBar").hidden = false;
  });
  $("updBtn").onclick = () => { if (reloading) return; reloading = true; location.reload(); };
  addEventListener("load", () => {
    navigator.serviceWorker.register("sw.js").then(reg => {
      setInterval(() => reg.update().catch(() => {}), 60 * 60 * 1000);
    }).catch(() => {});
  });
})();
