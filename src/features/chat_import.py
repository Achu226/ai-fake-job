"""Parse exported WhatsApp (.txt / .zip) and Telegram Desktop (result.json) chats into messages.

Only text is read; media, system lines and deleted-message stubs are dropped. Nothing is executed.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from collections import Counter

MAX_BYTES = 5_000_000
_DATE = r"\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}"
_TIME = r"\d{1,2}[:.]\d{2}(?:[:.]\d{2})?(?:[\s ]*[apAP]\.?\s?[mM]\.?)?"
_ANDROID = re.compile(rf"^({_DATE}),?\s+({_TIME})\s+-\s+(.*)$")
_IOS = re.compile(rf"^\[({_DATE}),?\s+({_TIME})\]\s+(.*)$")
_SKIP = re.compile(r"<media omitted>|\b(image|video|audio|sticker|gif|document) omitted\b|this message was deleted|"
                   r"you deleted this message|messages and calls are end-to-end encrypted|<this message was edited>|"
                   r"^null$", re.I)


def _whatsapp(text: str) -> list[dict]:
    msgs: list[dict] = []
    for raw in text.splitlines():
        line = raw.replace("‎", "").replace("‏", "").strip()
        m = _ANDROID.match(line) or _IOS.match(line)
        if m:
            date, time, rest = m.groups()
            sender, sep, body = rest.partition(": ")
            if sep:  # lines without "Name: " are system notices (joined, changed number, ...)
                msgs.append({"sender": sender.strip(), "time": f"{date} {time}", "text": body})
        elif msgs and line:
            msgs[-1]["text"] += "\n" + line
    return msgs


def _telegram_text(value) -> str:
    if isinstance(value, str):
        return value
    return "".join(p if isinstance(p, str) else str(p.get("text", "")) for p in value or [])


def _telegram(data: dict) -> list[dict]:
    if "messages" not in data and isinstance(data.get("chats"), dict):  # full-account export: first chat
        chats = data["chats"].get("list") or []
        data = chats[0] if chats else {}
    return [{"sender": str(m.get("from") or "Unknown"), "time": str(m.get("date", "")),
             "text": _telegram_text(m.get("text"))}
            for m in data.get("messages", []) if m.get("type") == "message"]


def parse_chat(data: bytes, filename: str) -> list[dict]:
    """Return [{sender, time, text}] with empty / media / system messages removed."""
    if len(data) > MAX_BYTES:
        raise ValueError("Chat export is larger than 5 MB. Export the chat without media.")
    name = filename.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            txts = [i for i in z.infolist() if i.filename.lower().endswith(".txt") and i.file_size <= MAX_BYTES]
            if not txts:
                raise ValueError("No chat .txt file inside this zip.")
            data, name = z.read(txts[0]), txts[0].filename.lower()
    text = data.decode("utf-8-sig", errors="replace")
    if name.endswith(".json"):
        try:
            msgs = _telegram(json.loads(text))
        except (json.JSONDecodeError, AttributeError) as exc:
            raise ValueError("This JSON is not a Telegram chat export.") from exc
    else:
        msgs = _whatsapp(text)
    msgs = [m for m in msgs if m["text"].strip() and not _SKIP.search(m["text"].strip())]
    if not msgs:
        raise ValueError("No messages found. Use WhatsApp → Export chat (without media), or Telegram Desktop → "
                         "Export chat history → JSON.")
    return msgs


def senders(msgs: list[dict]) -> list[tuple[str, int]]:
    """Senders by how much they wrote, most first: the recruiter usually writes the long pitches."""
    words = Counter()
    for m in msgs:
        words[m["sender"]] += len(m["text"].split())
    return words.most_common()


def messages_from(msgs: list[dict], sender: str, max_chars: int = 30_000) -> str:
    return "\n".join(m["text"] for m in msgs if m["sender"] == sender)[:max_chars]
