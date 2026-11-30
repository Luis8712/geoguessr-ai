// Corre en el contexto de la página (world: MAIN) desde document_start.
// Envuelve google.maps.StreetViewPanorama para obtener la panorámica que crea
// GeoGuessr y poder girar la cámara (setPov) a N/E/S/O con precisión.
// Solo se usa la orientación de la cámara: nunca se lee la posición real.
// También envuelve google.maps.Map para poder poner el marcador de la IA en el
// mapa de respuesta (solo marca: nunca aprieta "Adivinar").
(() => {
  let pano = null;
  const mapas = [];                 // mapas de Google creados por la página

  function hook() {
    const maps = window.google && window.google.maps;
    if (!maps || !maps.StreetViewPanorama || !maps.Map) return false;
    if (!maps.StreetViewPanorama.__geoaiHooked) {
      const Orig = maps.StreetViewPanorama;
      class Hooked extends Orig {
        constructor(...args) {
          super(...args);
          pano = this;
        }
      }
      Hooked.__geoaiHooked = true;
      maps.StreetViewPanorama = Hooked;
    }
    if (!maps.Map.__geoaiHooked) {
      const OrigMap = maps.Map;
      class HookedMap extends OrigMap {
        constructor(...args) {
          super(...args);
          mapas.push(this);
        }
      }
      HookedMap.__geoaiHooked = true;
      maps.Map = HookedMap;
    }
    return true;
  }

  // El mapa de respuesta: el último creado cuyo div sigue en la página.
  function mapaRespuesta() {
    for (let i = mapas.length - 1; i >= 0; i--) {
      const div = mapas[i].getDiv && mapas[i].getDiv();
      if (div && div.isConnected) return mapas[i];
    }
    return null;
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
    if (d.type === "marcar") {
      const map = mapaRespuesta();
      if (!map) return reply({ ok: false, error: "no encontré el mapa de respuesta" });
      try {
        const latLng = new window.google.maps.LatLng(d.lat, d.lon);
        // simula el clic del jugador en ese punto: GeoGuessr pone su marcador
        window.google.maps.event.trigger(map, "click", { latLng, domEvent: null });
        map.panTo(latLng);
        return reply({ ok: true });
      } catch (e) {
        return reply({ ok: false, error: String(e) });
      }
    }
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
