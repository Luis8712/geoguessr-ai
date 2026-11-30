const input = document.getElementById("s");
chrome.storage.sync.get({ server: "http://127.0.0.1:8765/predict" }, (v) => (input.value = v.server));
document.getElementById("save").onclick = () =>
  chrome.storage.sync.set({ server: input.value.trim() }, () => (document.getElementById("ok").textContent = "✓ guardado"));
