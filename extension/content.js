// Puente entre el service worker y la página + panel con el resultado.
(() => {
  let seq = 0;
  const pending = new Map();

  window.addEventListener("message", (ev) => {
    const d = ev.data;
    if (ev.source !== window || !d || d.__geoai !== "to-content") return;
    const cb = pending.get(d.id);
    if (cb) { pending.delete(d.id); cb(d); }
  });

  function toPage(msg, timeout = 1500) {
    return new Promise((resolve) => {
      const id = ++seq;
      pending.set(id, resolve);
      window.postMessage({ __geoai: "to-page", id, ...msg }, "*");
      setTimeout(() => { if (pending.delete(id)) resolve({ ok: false, error: "sin respuesta" }); }, timeout);
    });
  }

  // ---------- panel ----------
  let panel;
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function ensurePanel() {
    if (panel) return panel;
    panel = document.createElement("div");
    panel.id = "geoai-panel";
    panel.innerHTML = `<div class="geoai-head"><b>GeoAI</b>
      <span><button id="geoai-run" title="Alt+G">Analizar</button>
      <button id="geoai-min" title="Minimizar">–</button></span></div>
      <div id="geoai-body"><p class="geoai-muted">Pulsa <b>Alt+G</b> (o el ícono de la extensión) para analizar.</p></div>`;
    document.documentElement.appendChild(panel);
    panel.querySelector("#geoai-run").onclick = () => chrome.runtime.sendMessage({ type: "analyze-request" });
    panel.querySelector("#geoai-min").onclick = () => panel.classList.toggle("geoai-collapsed");
    return panel;
  }

  function setBody(html) { ensurePanel().querySelector("#geoai-body").innerHTML = html; }

  function renderResult(r) {
    const f = r.final, m = r.modelo;
    const pistas = (f.pistas || []).map((p) =>
      `<li><span class="geoai-w geoai-${esc(p.peso)}">${esc(p.peso)}</span> ${esc(p.pista)} → <i>${esc(p.sugiere)}</i></li>`).join("");
    const desc = (f.descartados || []).map((d) => `<li>✗ <b>${esc(d.pais)}</b>: ${esc(d.por_que)}</li>`).join("");
    setBody(`
      <div class="geoai-guess">${esc(f.pais)}<small>${esc(f.region || "")}</small></div>
      <div class="geoai-muted">(${Number(f.lat).toFixed(4)}, ${Number(f.lon).toFixed(4)}) · confianza ${esc(f.confianza)}
        · <a href="${esc(r.maps_url)}" target="_blank">mapa</a> · ${r.n_vistas} vistas · ${r.segundos}s</div>
      ${pistas ? `<h4>Pistas</h4><ul>${pistas}</ul>` : ""}
      ${desc ? `<h4>Descartados</h4><ul>${desc}</ul>` : ""}
      <h4>Razonamiento</h4><p>${esc(f.razonamiento)}</p>
      <h4>Modelo visual</h4><p class="geoai-muted">${m.paises.map((p) => `${esc(p.pais)} ${(p.prob * 100).toFixed(0)}%`).join(" · ")}</p>`);
  }

  // Oculta temporalmente la interfaz de GeoGuessr para capturas limpias (mejor esfuerzo).
  const HUD_CSS = `#geoai-panel,[class*="guess-map"],[class*="guessMap"],[class*="game_status"],
    [class*="game_controls"],[class*="compass"],[class*="game-layout__top-hud"]
    {visibility:hidden !important}`;
  let hudStyle;
  function hideHud(hide) {
    if (hide && !hudStyle) {
      hudStyle = document.createElement("style");
      hudStyle.textContent = HUD_CSS;
      document.documentElement.appendChild(hudStyle);
    } else if (!hide && hudStyle) { hudStyle.remove(); hudStyle = null; }
  }

  // ---------- marcar en el mapa ----------
  // Solo en partidas individuales clásicas (geoguessr.com/game/...). En duelos,
  // battle royale, competitivo, desafíos y fiestas no se marca nada.
  const MODO_PERMITIDO = /^(\/[a-z]{2})?\/game\//;

  function linea(html) {
    const p = document.createElement("p");
    p.className = "geoai-muted";
    p.innerHTML = html;
    ensurePanel().querySelector("#geoai-body").prepend(p);
  }

  async function marcar(f) {
    if (!f || !isFinite(f.lat) || !isFinite(f.lon)) return;
    if (!MODO_PERMITIDO.test(location.pathname)) {
      linea("📍 No marqué en el mapa: solo lo hago en partidas individuales clásicas.");
      return;
    }
    const r = await toPage({ type: "marcar", lat: Number(f.lat), lon: Number(f.lon) });
    linea(r.ok ? "📍 Marcado en el mapa. Revisa y aprieta <b>Adivinar</b> tú."
               : `📍 No pude marcar: ${esc(r.error)}`);
  }

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    (async () => {
      switch (msg.type) {
        case "pov-get": return sendResponse(await toPage({ type: "pov-get" }));
        case "pov-set": return sendResponse(await toPage({ type: "pov-set", heading: msg.heading, pitch: msg.pitch, zoom: msg.zoom }));
        case "hud": hideHud(msg.hide); return sendResponse({ ok: true });
        case "status": setBody(`<p class="geoai-muted">${esc(msg.text)}</p>`); return sendResponse({ ok: true });
        case "error": setBody(`<p class="geoai-err">${esc(msg.text)}</p>`); return sendResponse({ ok: true });
        case "result": {
          renderResult(msg.data);
          if (msg.marcar) await marcar(msg.data.final);
          return sendResponse({ ok: true });
        }
        default: return sendResponse({ ok: false });
      }
    })();
    return true;
  });

  ensurePanel();
})();
