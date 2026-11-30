const input = document.getElementById("s");
const marcar = document.getElementById("m");
chrome.storage.sync.get({ server: "http://127.0.0.1:8765/predict", marcar: true }, (v) => {
  input.value = v.server;
  marcar.checked = v.marcar;
});
document.getElementById("save").onclick = () =>
  chrome.storage.sync.set({ server: input.value.trim(), marcar: marcar.checked },
    () => (document.getElementById("ok").textContent = "✓ guardado"));
