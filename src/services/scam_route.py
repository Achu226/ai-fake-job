"""Scam route map and shareable receipt: a plain-language view of an existing decision.

The route places the triggered rules on the usual five stops of a job-fee scam. Rules can only show stops 1-3;
stops 4-5 describe what often follows and are never claimed as found. Nothing here changes the verdict.
"""
from __future__ import annotations

import io
import re

STOPS = (  # (title, text shown while the stop is still ahead)
    ("The bait", ""),
    ("The shortcut", "They skip the interview, rush you or move the chat to WhatsApp."),
    ("The ask", "They ask for a fee, ID documents, bank details or an OTP."),
    ("More demands", "More fees follow: training, a laptop, a “refundable” deposit."),
    ("Gone", "The money is gone and the recruiter stops replying."),
)
STOP_RULES = {  # rule -> (stop, short plain label)
    "unrealistic_pay": (1, "Big pay for little work"), "hinglish_easy_money": (1, "Easy money from home"),
    "no_experience_high_pay": (1, "No experience needed"), "home_typing_job": (1, "Simple work from home"),
    "mlm_recruitment": (1, "Earn by recruiting others"),
    "no_interview": (2, "No interview"), "urgency_pressure": (2, "Pushed to hurry"),
    "hinglish_urgency": (2, "Pushed to hurry"), "off_platform_contact": (2, "Moved to a chat app"),
    "url_shortener": (2, "Hidden link"), "placeholder_contact": (2, "Fake contact details"),
    "free_email_contact": (2, "Personal e-mail address"),
    "email_domain_mismatch": (2, "E-mail does not match the website"),
    "brand_free_email": (2, "Big company, personal e-mail"), "brand_domain_mismatch": (2, "Not the company's real site"),
    "upfront_payment": (3, "Pay a fee first"), "hinglish_payment": (3, "Pay a fee first"),
    "codemixed_payment": (3, "Pay a fee first"), "sensitive_info_request": (3, "Share ID or bank details"),
    "hinglish_documents": (3, "Share ID or bank details"), "crypto_giftcard": (3, "Crypto or gift cards"),
    "money_mule": (3, "Move money or parcels for them"), "remote_access": (3, "Give access to your device"),
    "task_scam": (3, "Do paid “tasks”"),
}
FEE_RULES = ("upfront_payment", "hinglish_payment", "codemixed_payment")
RECEIPT_ROWS = (  # (rules, item, price); fixed wording only, so the picture never carries personal data
    (FEE_RULES, "Fee before joining", "asked for"),
    (("sensitive_info_request", "hinglish_documents"), "Your ID or bank details", "asked for"),
    (("remote_access",), "Access to your device", "asked for"),
    (("crypto_giftcard",), "Crypto or gift cards", "mentioned"),
    (("money_mule",), "Moving others' money", "your risk"),
    (("task_scam",), "Paid “tasks”", "a known trick"),
    (("no_interview",), "Interview", "none"),
    (("brand_free_email", "brand_domain_mismatch"), "Company's real address", "no match"),
    (("placeholder_contact",), "Real contact details", "none"),
    (("urgency_pressure", "hinglish_urgency"), "Time to think", "none"),
    (("community_report",), "Reported by others", "yes"),
)
_MONEY = r"(?:₹|\$|rs\.?|inr|usd)\s?\d[\d,]*"
# An amount counts as the fee only when it sits right beside a fee word, so a salary is never shown as the fee.
_FEE = re.compile(rf"\b(?:pay|fees?|deposit|charges?)\b(?:(?!earn|salary|income|stipend)[^.\d]){{0,25}}?({_MONEY})|"
                  rf"({_MONEY})\s+(?:\w+\s+){{0,2}}(?:fees?|deposit|charges?)\b", re.I)


def build_route(decision: dict) -> dict | None:
    """Stops with their evidence, or None when the result is Genuine or only weak signs matched."""
    if decision["prediction"] == "Genuine":
        return None
    found = [(*STOP_RULES[i["rule_id"]], i) for i in decision["indicators"] if i["rule_id"] in STOP_RULES]
    current = max((n for n, _, i in found if not i["weak"]), default=0)
    if not current:
        return None
    stops = []
    for n, (title, ahead) in enumerate(STOPS, 1):
        items = list({label: (i["evidence"] or [""])[0] for stop, label, i in found if stop == n}.items())[:4]
        state = "here" if n == current else "next" if n > current else "seen" if items else "unseen"
        stops.append({"n": n, "title": title, "state": state, "ahead": ahead, "items": items})
    return {"current": current, "stops": stops}


def receipt_rows(decision: dict) -> list[tuple[str, str]]:
    indicators = {i["rule_id"]: i for i in decision["indicators"]}
    rows = [(item, price) for rules, item, price in RECEIPT_ROWS if indicators.keys() & set(rules)]
    quotes = " | ".join(e for r in FEE_RULES if r in indicators for e in indicators[r]["evidence"])
    fee = _FEE.search(quotes)
    if fee:
        rows = [(item, (fee[1] or fee[2]).rstrip(",") if item == "Fee before joining" else price)
                for item, price in rows]
    return rows


def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    for name in ("consolab.ttf", "DejaVuSansMono-Bold.ttf") if bold else ("consola.ttf", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def receipt_png(decision: dict) -> bytes:
    """The receipt as a picture to share. Holds no names, contacts or message text."""
    from PIL import Image, ImageDraw

    fake, rows = decision["prediction"] == "Fake", receipt_rows(decision)
    ink, soft, red = "#1D1B2E", "#5D5A73", "#B3261E"
    margin, pad, width, line = 40, 40, 720, 44
    left, right, middle = margin + pad, width - margin - pad, width // 2
    height = 2 * margin + 420 + line * len(rows)
    img = Image.new("RGB", (width, height), "#4B3FA7")
    draw = ImageDraw.Draw(img)
    draw.rectangle((margin, margin, width - margin, height - margin), fill="#FFFFFF")

    def rule(y):
        for x in range(left, right, 14):
            draw.line((x, y, x + 7, y), fill="#8E8BA3", width=2)

    y = margin + 58
    draw.text((middle, y), "The real price of this job", font=_font(32, True), fill=ink, anchor="mm")
    draw.text((middle, y + 42), "Checked by FraudShield", font=_font(22), fill=soft, anchor="mm")
    rule(y + 76)
    y += 108
    for item, price in rows:
        draw.text((left, y), item, font=_font(24), fill=ink, anchor="lm")
        draw.text((right, y), price, font=_font(24), fill=ink, anchor="rm")
        y += line
    rule(y)
    y += 42
    draw.text((left, y), "Scam risk", font=_font(32, True), fill=ink, anchor="lm")
    draw.text((right, y), f"{decision['risk_score']:.0f}/100", font=_font(32, True), fill=red, anchor="rm")
    y += 40
    draw.rectangle((left, y, right, y + 60), fill=ink)
    draw.text((middle, y + 30), "Do not pay this bill" if fake else "Not confirmed. Check before you pay",
              font=_font(24, True), fill="#FFFFFF", anchor="mm")
    draw.text((middle, y + 92), "Lost money in India? Call 1930", font=_font(22), fill=ink, anchor="mm")
    draw.text((middle, y + 124), "Automated check, not proof", font=_font(20), fill=soft, anchor="mm")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()
