import zipfile

import streamlit as st

from src.features.chat_import import messages_from, parse_chat, senders
from src.features.language import analyze_language
from src.models.message_model import covers
from src.services.detection_service import analyze
from src.ui.components import actor, get_manager, render_result, setup_page

setup_page("Message Check", subtitle="Recruiter e-mails, WhatsApp/Telegram/SMS chats or notes from a phone call.")

EXAMPLE = ("Hi, I am Priya from the HR team. Your profile is shortlisted for a part-time online job. You can earn "
           "Rs 3000 per day. To activate your account please pay Rs 999 registration fee to the UPI ID below and send "
           "a screenshot. Offer valid only within 24 hours. Kindly share your Aadhaar card and bank account details "
           "for salary credit. Contact us on Telegram.")

if st.button("Load example message"):
    st.session_state["msg_text"] = EXAMPLE

with st.expander("Import a WhatsApp or Telegram chat", icon=":material/upload_file:"):
    st.markdown("<div class='how'><div>WhatsApp: open the chat → ⋮ → More → <b>Export chat</b> → "
                "<b>Without media</b>.</div><div>Telegram Desktop: ⋮ → <b>Export chat history</b> → format "
                "<b>JSON</b>.</div><div>Upload the file and pick who the recruiter is.</div></div>",
                unsafe_allow_html=True)
    up = st.file_uploader("Chat export", type=["txt", "zip", "json"], label_visibility="collapsed")
    if up:
        try:
            chat = parse_chat(up.getvalue(), up.name)
        except (ValueError, zipfile.BadZipFile) as exc:
            st.error(str(exc))
        else:
            people = senders(chat)
            who = st.selectbox("Who is the recruiter?", [p for p, _ in people],
                               format_func=lambda p: f"{p} ({dict(people)[p]:,} words)")
            st.caption(f"{len(chat):,} messages from {len(people)} people. Only the recruiter's messages are checked.")
            if st.button("Check the recruiter's messages", icon=":material/arrow_downward:"):
                st.session_state["msg_text"] = messages_from(chat, who)
                st.session_state["msg_channel"] = "Telegram" if up.name.lower().endswith(".json") else "WhatsApp"
                st.session_state["msg_sender"] = who
                st.rerun()

text = st.text_area("Paste the message or conversation", key="msg_text", height=240, max_chars=30000)
c1, c2 = st.columns(2)
sender = c1.text_input("Sender name / organisation claimed (optional)", key="msg_sender")
channel = c2.selectbox("Channel", key="msg_channel", options=["E-mail", "WhatsApp", "Telegram", "SMS", "LinkedIn", "Phone call notes", "Other"])
if text.strip():
    lang = analyze_language(text)
    if not covers(lang.script_shares):
        st.info(f"{lang.note} Detected: {lang.script_shares}")
st.caption("Messages in English, Hindi or Hinglish are scored by a model trained on Indian scam messages (SMS, "
           "WhatsApp, e-mail) and tested on real ones. Other languages rely on the warning-sign rules.")

if st.button("Analyze message", type="primary", disabled=not text.strip()):
    with st.spinner("Analysing…"):
        st.session_state["msg_result"] = analyze(
            {"description": text, "company_name": sender, "display_title": f"{channel} recruitment message"},
            "message", None, get_manager(), actor())
        st.session_state["msg_checked"] = text  # the box can be edited after the check
if st.session_state.get("msg_result"):
    st.divider()
    render_result(st.session_state["msg_result"], st.session_state.get("msg_checked"), kind=f"{channel} recruitment message")
