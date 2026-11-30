// Service worker: orquesta el giro de cámara, las capturas y la llamada al servidor.
const DEFAULT_SERVER = "http://127.0.0.1:8765/predict";
const HEADINGS = [0, 90, 180, 270]; // N, E, S, O
const SETTLE_MS = 1100;             // espera a que carguen los tiles tras girar
let busy = false;

const POLL_MS = 2000;               // cada cuánto pregunta si terminó
const MAX_WAIT_MS = 4 * 60 * 1000;  // se rinde después de 4 minutos

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Petición corta con límite de tiempo: Chrome apaga la extensión si una
// petición tarda más de ~30 s, así que ninguna espera más de 20 s.
async function fetchJSON(url, options = {}, timeoutMs = 20000) {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const resp = await fetch(url, { ...options, signal: ctrl.signal });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok && !data.error) data.error = `HTTP ${resp.status}`;
    return data;
  } finally {
    clearTimeout(t);
  }
}
const send = (tabId, msg) => chrome.tabs.sendMessage(tabId, msg).catch(() => ({ ok: false }));

async function capture(windowId) {
  return chrome.tabs.captureVisibleTab(windowId, { format: "jpeg", quality: 85 });
}

async function analyze(tab) {
  if (!tab || !/^https:\/\/www\.geoguessr\.com\//.test(tab.url || "")) return;
  if (busy) return;
  busy = true;
  const tabId = tab.id;
  try {
    const { server = DEFAULT_SERVER, marcar = true } = await chrome.storage.sync.get(["server", "marcar"]);
    await send(tabId, { type: "status", text: "Capturando vistas…" });

    const images = [];
    const pov = await send(tabId, { type: "pov-get" });
    await send(tabId, { type: "hud", hide: true });
    await sleep(150);
    try {
      if (pov && pov.ok) {
        for (const h of HEADINGS) {
          await send(tabId, { type: "pov-set", heading: h, pitch: 0, zoom: 0 });
          await sleep(SETTLE_MS); // también respeta el límite de 2 capturas/seg de Chrome
          images.push(await capture(tab.windowId));
        }
        await send(tabId, { type: "pov-set", heading: pov.heading, pitch: pov.pitch, zoom: pov.zoom });
      } else {
        images.push(await capture(tab.windowId)); // respaldo: solo la vista actual
      }
    } finally {
      await send(tabId, { type: "hud", hide: false });
    }

    await send(tabId, { type: "status", text: `Analizando ${images.length} vista(s)…` });
    const base = server.replace(/\/predict\/?$/, "").replace(/\/$/, "");

    // 1) mandar las fotos: el servidor responde al instante con un número de trabajo
    const job = await fetchJSON(`${base}/jobs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      // el título de la pestaña lleva el nombre del mapa: el servidor lo ignora al leer texto
      body: JSON.stringify({ images, ignore: tab.title || "" }),
    });
    if (job.error || !job.id) throw new Error(job.error || "El servidor no devolvió un trabajo");

    // 2) preguntar cada 2 s si ya terminó (cada mensaje al panel también mantiene viva la extensión)
    const t0 = Date.now();
    let data = null;
    while (Date.now() - t0 < MAX_WAIT_MS) {
      await sleep(POLL_MS);
      const st = await fetchJSON(`${base}/jobs/${job.id}`);
      if (st.status === "listo") { data = st.result; break; }
      if (st.status === "error" || st.error) throw new Error(st.error || "Error del servidor");
      const secs = Math.round((Date.now() - t0) / 1000);
      await send(tabId, { type: "status", text: `Analizando ${images.length} vista(s)… ${secs} s` });
    }
    if (!data) throw new Error("El análisis tardó más de 4 minutos. Revisa la ventana del servidor.");
    if (images.length === 1) data.final.razonamiento =
      "(Solo 1 vista: no se pudo girar la cámara.) " + (data.final.razonamiento || "");
    await send(tabId, { type: "result", data, marcar });
  } catch (e) {
    let text = String(e && e.message ? e.message : e);
    if (/activeTab|permission|Cannot access/i.test(text)) text = "El navegador no permitió la captura: recarga la extensión (↻ en brave://extensions) y vuelve a intentar.";
    else if (/Failed to fetch|NetworkError|aborted/i.test(text)) text = "No hay conexión con el servidor. ¿Está corriendo `python server.py`?";
    await send(tabId, { type: "error", text });
  } finally {
    busy = false;
  }
}

chrome.commands.onCommand.addListener(async (cmd, tab) => {
  if (cmd !== "analizar") return;
  tab = tab || (await chrome.tabs.query({ active: true, currentWindow: true }))[0];
  analyze(tab);
});
chrome.action.onClicked.addListener((tab) => analyze(tab));
chrome.runtime.onMessage.addListener((msg, sender) => {
  if (msg.type === "analyze-request") analyze(sender.tab);
});
