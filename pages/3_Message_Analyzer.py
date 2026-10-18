import streamlit as st

from src.features.language import analyze_language
from src.services.detection_service import analyze
from src.ui.components import actor, get_manager, mode_selector, render_result, setup_page

setup_page("Recruitment Message Analyzer", "💬",
           "Analyse recruiter e-mails, chats (WhatsApp/Telegram/SMS) or call notes. Messages are analysed as data; "
           "instructions inside them are never followed.")

EXAMPLE = ("Hi, I am Priya from the HR team. Your profile is shortlisted for a part-time online job. You can earn "
           "Rs 3000 per day. To activate your account please pay Rs 999 registration fee to the UPI ID below and send "
           "a screenshot. Offer valid only within 24 hours. Kindly share your Aadhaar card and bank account details "
           "for salary credit. Contact us on Telegram.")

if st.button("Load example message"):
    st.session_state["msg_text"] = EXAMPLE

text = st.text_area("Paste the message or conversation", key="msg_text", height=240, max_chars=30000)
c1, c2 = st.columns(2)
sender = c1.text_input("Sender name / organisation claimed (optional)")
channel = c2.selectbox("Channel", ["E-mail", "WhatsApp", "Telegram", "SMS", "LinkedIn", "Phone call notes", "Other"])
if text.strip():
    lang = analyze_language(text)
    if lang.code_mixed or not lang.validated_for_model:
        st.info(f"🌐 {lang.note} Detected: {lang.script_shares} {lang.romanised_hits or ''}")
st.caption("Note: the models were trained on job advertisements (EMSCAD), not on chat messages. For conversations, "
           "the transparent indicators carry most of the evidence and short messages are routed to review.")
mode = mode_selector("msg_mode")
if st.button("Analyze message", type="primary", disabled=not text.strip()):
    with st.spinner("Analysing…"):
        st.session_state["msg_result"] = analyze(
            {"description": text, "company_name": sender, "display_title": f"{channel} recruitment message"},
            "message", mode, get_manager(), actor())
if st.session_state.get("msg_result"):
    st.divider()
    render_result(st.session_state["msg_result"])
