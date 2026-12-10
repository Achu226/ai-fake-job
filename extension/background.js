// Sends the job page the user is looking at to their own FraudShield API (localhost only, see host_permissions).
const DEFAULTS = { apiUrl: "http://127.0.0.1:8000", apiKey: "" };

chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  if (msg?.type !== "check") return false;
  chrome.storage.sync.get(DEFAULTS, async ({ apiUrl, apiKey }) => {
    try {
      const res = await fetch(`${apiUrl.replace(/\/+$/, "")}/v1/link?save=true`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...(apiKey ? { "X-API-Key": apiKey } : {}) },
        body: JSON.stringify({ url: msg.url, page_text: msg.text }),
      });
      const body = await res.json().catch(() => ({}));
      reply(res.ok ? { ok: true, result: body }
                   : { ok: false, error: typeof body.detail === "string" ? body.detail : `API error ${res.status}` });
    } catch {
      reply({ ok: false, error: `Can't reach FraudShield at ${apiUrl}. Start it with: ` +
                                ".venv\\Scripts\\python -m uvicorn api:app --host 127.0.0.1 --port 8000" });
    }
  });
  return true; // reply asynchronously
});
