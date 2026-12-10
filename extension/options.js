const DEFAULTS = { apiUrl: "http://127.0.0.1:8000", apiKey: "" };
const $ = (id) => document.getElementById(id);

chrome.storage.sync.get(DEFAULTS, (s) => { $("apiUrl").value = s.apiUrl; $("apiKey").value = s.apiKey; });
$("save").onclick = () => {
  const apiUrl = $("apiUrl").value.trim() || DEFAULTS.apiUrl;
  if (!/^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?\/?$/.test(apiUrl)) {
    $("saved").textContent = "Only a local address (127.0.0.1 or localhost) is allowed.";
    return;
  }
  chrome.storage.sync.set({ apiUrl, apiKey: $("apiKey").value.trim() }, () => { $("saved").textContent = "Saved"; });
};
