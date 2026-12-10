"""WhatsApp / Telegram chat export parsing."""
import io
import json
import zipfile

import pytest

from src.features.chat_import import messages_from, parse_chat, senders

ANDROID = """12/03/24, 10:15 pm - Messages and calls are end-to-end encrypted. No one outside of this chat can read them.
12/03/24, 10:15 pm - HR Priya: Hello, your profile is shortlisted for a part time job.
You can earn Rs 3000 daily.
12/03/24, 10:16 pm - Me: ok what to do
12/03/24, 10:17 pm - HR Priya: <Media omitted>
12/03/24, 10:18 pm - HR Priya: Pay 999 registration fee to UPI priya.hr@ybl
"""
IOS = "‎[12/03/24, 10:15:22 PM] HR Priya: Hello from the hiring team\n[12/03/24, 10:16:01 PM] Me: hi\n"


def test_whatsapp_android_multiline_media_and_system_lines():
    msgs = parse_chat(ANDROID.encode(), "WhatsApp Chat with HR.txt")
    assert [m["sender"] for m in msgs] == ["HR Priya", "Me", "HR Priya"]
    assert "Rs 3000 daily" in msgs[0]["text"]
    assert senders(msgs)[0][0] == "HR Priya"
    text = messages_from(msgs, "HR Priya")
    assert "registration fee" in text and "ok what to do" not in text


def test_whatsapp_ios_and_zip():
    assert [m["sender"] for m in parse_chat(IOS.encode(), "_chat.txt")] == ["HR Priya", "Me"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("WhatsApp Chat - HR/_chat.txt", IOS)
    assert len(parse_chat(buf.getvalue(), "chat.zip")) == 2


def test_telegram_json_with_entities():
    data = {"name": "Job HR", "messages": [
        {"type": "service", "action": "create_group"},
        {"type": "message", "from": "Job HR", "date": "2026-11-01T10:00:00",
         "text": ["Pay the fee at ", {"type": "link", "text": "http://bit.ly/x"}]},
        {"type": "message", "from": "Me", "text": ""}]}
    msgs = parse_chat(json.dumps(data).encode(), "result.json")
    assert msgs == [{"sender": "Job HR", "time": "2026-11-01T10:00:00", "text": "Pay the fee at http://bit.ly/x"}]


@pytest.mark.parametrize("data,name", [(b"just some text", "x.txt"), (b"{\"a\": 1}", "result.json")])
def test_not_a_chat(data, name):
    with pytest.raises(ValueError):
        parse_chat(data, name)
