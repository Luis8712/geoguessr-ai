// Corre en el contexto de la página (world: MAIN) desde document_start.
// Envuelve google.maps.StreetViewPanorama para obtener la panorámica que crea
// GeoGuessr y poder girar la cámara (setPov) a N/E/S/O con precisión.
// Solo se usa la orientación de la cámara: nunca se lee la posición real.
(() => {
  let pano = null;

  function hook() {
    const maps = window.google && window.google.maps;
    if (!maps || !maps.StreetViewPanorama || maps.StreetViewPanorama.__geoaiHooked) return false;
    const Orig = maps.StreetViewPanorama;
    class Hooked extends Orig {
      constructor(...args) {
        super(...args);
        pano = this;
      }
    }
    Hooked.__geoaiHooked = true;
    maps.StreetViewPanorama = Hooked;
    return true;
  }

  // 1) en cuanto se carga el script de Google Maps
  new MutationObserver((muts) => {
    for (const m of muts) for (const n of m.addedNodes) {
      if (n.tagName === "SCRIPT" && /maps\.googleapis\.com/.test(n.src || "")) {
        n.addEventListener("load", hook);
      }
    }
  }).observe(document.documentElement, { childList: true, subtree: true });
  // 2) respaldo: sondeo
  const timer = setInterval(() => { if (hook()) clearInterval(timer); }, 20);

  window.addEventListener("message", (ev) => {
    const d = ev.data;
    if (ev.source !== window || !d || d.__geoai !== "to-page") return;
    const reply = (payload) => window.postMessage({ __geoai: "to-content", id: d.id, ...payload }, "*");
    if (!pano) return reply({ ok: false, error: "panorámica no encontrada" });
    try {
      if (d.type === "pov-get") {
        const p = pano.getPov();
        reply({ ok: true, heading: p.heading, pitch: p.pitch, zoom: pano.getZoom() });
      } else if (d.type === "pov-set") {
        pano.setPov({ heading: d.heading, pitch: d.pitch ?? 0 });
        if (d.zoom !== undefined) pano.setZoom(d.zoom);
        reply({ ok: true });
      }
    } catch (e) {
      reply({ ok: false, error: String(e) });
    }
  });
})();
