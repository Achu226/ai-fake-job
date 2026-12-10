// Floating "Check this job" button. Reads only the text this page already shows the user; nothing is clicked or
// fetched from the job site. Everything is built with textContent (never innerHTML), so page text can't inject markup.
(() => {
  if (window.__fraudshield) return;
  window.__fraudshield = true;

  // Job-detail containers first (class names change often, so fall back to <main>, then the whole page).
  const JOB_SELECTORS = [".jobs-search__job-details--wrapper", ".jobs-details", ".job-view-layout",
    "[class*='jobDescription']", "[class*='job-desc']", "#jobDescriptionText", "main"];
  const COLORS = { Fake: "#C2493E", "Needs Review": "#C27A2C", Genuine: "#4C8A5C" };

  const host = document.createElement("div");
  host.style.cssText = "position:fixed;right:20px;bottom:20px;z-index:2147483647";
  const root = host.attachShadow({ mode: "closed" });
  const style = document.createElement("style");
  style.textContent = `
    button{font:600 14px system-ui,sans-serif;background:#1F3A5F;color:#fff;border:0;border-radius:24px;
      padding:12px 18px;cursor:pointer;box-shadow:0 4px 14px rgba(0,0,0,.25);transition:transform .14s,opacity .14s}
    button:hover{transform:translateY(-2px)} button:active{transform:scale(.97)} button:disabled{opacity:.6;cursor:wait}
    button:focus-visible{outline:3px solid #8FB3E0;outline-offset:2px}
    .panel{width:340px;max-height:70vh;overflow:auto;background:#FBF8F2;color:#222;border-radius:14px;margin-bottom:10px;
      padding:16px;font:14px/1.45 system-ui,sans-serif;box-shadow:0 8px 30px rgba(0,0,0,.25);border-top:6px solid #999;
      animation:rise .26s cubic-bezier(.22,.61,.36,1)}
    .v{font-size:20px;font-weight:700} .muted{color:#666;font-size:12px} ul{padding-left:18px;margin:8px 0}
    .x{float:right;background:none;color:#666;box-shadow:none;padding:0 4px;font-size:18px}
    @keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
    @media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}`;
  const btn = document.createElement("button");
  btn.textContent = "🛡 Check this job";
  btn.setAttribute("aria-label", "Check this job for scam signs with FraudShield");
  root.append(style, btn);
  document.documentElement.append(host);

  const el = (tag, text, cls) => { const e = document.createElement(tag); if (text) e.textContent = text;
    if (cls) e.className = cls; return e; };

  function show(build) {
    root.querySelector(".panel")?.remove();
    const panel = el("div", "", "panel");
    panel.setAttribute("role", "status");
    const close = el("button", "×", "x");
    close.setAttribute("aria-label", "Close");
    close.onclick = () => panel.remove();
    panel.append(close);
    build(panel);
    root.insertBefore(panel, btn);
  }

  function pageText() {
    const picked = window.getSelection()?.toString().trim();
    if (picked && picked.split(/\s+/).length >= 15) return picked;
    for (const sel of JOB_SELECTORS) {
      const node = document.querySelector(sel);
      if (node && node.innerText.split(/\s+/).length >= 40) return node.innerText;
    }
    return document.body.innerText;
  }

  btn.addEventListener("click", () => {
    btn.disabled = true;
    btn.textContent = "Checking…";
    chrome.runtime.sendMessage({ type: "check", url: location.href, text: pageText().slice(0, 60000) }, (res) => {
      btn.disabled = false;
      btn.textContent = "🛡 Check this job";
      if (!res?.ok) return show((p) => p.append(el("div", "Could not check this job", "v"),
                                                el("p", res?.error || "The extension could not reach FraudShield.")));
      const r = res.result;
      show((p) => {
        p.style.borderTopColor = COLORS[r.prediction] || "#999";
        p.append(el("div", r.prediction, "v"),
                 el("div", `${r.risk_category} risk · ${Math.round(r.risk_score)}/100 · ${r.recommended_action}`));
        if (r.link) p.append(el("p", r.link.status === "lookalike" ? "⚠ This is a look-alike site, not the real portal."
          : r.link.portal ? `Link: real ${r.link.portal} page.` : "", "muted"));
        const signs = (r.warning_signs || []).filter((s) => !s.weak).slice(0, 4);
        if (signs.length) { const ul = el("ul"); signs.forEach((s) => ul.append(el("li", s.description))); p.append(ul); }
        else p.append(el("p", "No warning signs matched. That does not prove the job is safe."));
        if (r.verification_steps?.length) p.append(el("p", `Next: ${r.verification_steps[0]}`));
        p.append(el("div", r.disclaimer, "muted"));
      });
    });
  });
})();
