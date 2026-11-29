import re
from html import escape

import streamlit as st

from src.documents.ocr import run_ocr, tesseract_status
from src.features.poster import find_qr_codes, poster_flags
from src.features.url_features import analyze_domain
from src.llm import ollama
from src.security.file_validation import validate_upload
from src.services.detection_service import analyze
from src.ui.components import (SEVERITY_PILL, actor, get_manager, mode_selector, pill, render_llm_opinion,
                               render_result, setup_page)

setup_page("Job Poster Check", subtitle="Got a job poster on WhatsApp, Instagram or a notice board? Upload a photo "
           "or screenshot of it. We read the text, look for QR codes and check it against known scam patterns.")

upload = st.file_uploader("Poster image", type=["png", "jpg", "jpeg", "webp", "bmp"])
if upload is None:
    st.markdown("<div class='note'>Tip: crop out anything that is not the poster. A sharp, straight photo reads "
                "much better than a tilted one.</div>", unsafe_allow_html=True)
    st.stop()

data = upload.getvalue()
check = validate_upload(data, upload.name, allowed_kinds={"image"})
if not check.ok:
    st.error(check.error)
    st.stop()

key = f"{upload.name}:{len(data)}"
if st.session_state.get("poster_key") != key:  # new image: OCR + QR once, reset everything else
    ocr = run_ocr(data, "eng") if tesseract_status()["available"] else None
    text = re.sub(r"\n\s*\n+", "\n", ocr.text).strip() if ocr and ocr.success else ""  # OCR spaces lines out
    st.session_state.update(poster_key=key, poster_text=text,
                            poster_ocr=ocr, poster_qr=find_qr_codes(data), poster_llm=None, poster_result=None)

left, right = st.columns([1, 1.25], gap="large")
with left:
    st.image(data, width="stretch")
with right:
    ocr = st.session_state["poster_ocr"]
    if ocr is None:
        st.caption("Tesseract OCR is not installed, so text was not read automatically. Use the local LLM below, "
                   "or type the poster text.")
    elif ocr.success:
        st.caption(f"Read {len(ocr.text.split())} words with Tesseract OCR"
                   + (f" (confidence {ocr.mean_confidence:.0f}%)." if ocr.mean_confidence is not None else "."))
    else:
        st.caption(f"OCR could not read this image: {ocr.error}")

    llm = ollama.status()
    if llm["available"]:
        if st.button("Read the poster with the local vision LLM", icon=":material/visibility:",
                     help=f"Uses {ollama.model_name()} through Ollama on this computer. Better on stylised posters; "
                          "takes 20-60 seconds without a GPU."):
            with st.spinner("The local model is reading the poster..."):
                out = ollama.read_poster(data)
            st.session_state["poster_llm"] = out
            if out.get("transcription") and len(out["transcription"]) > len(st.session_state["poster_text"]):
                st.session_state["poster_text"] = out["transcription"]
    text = st.text_area("Poster text (fix any misread words before checking)", key="poster_text", height=230,
                        max_chars=20000)

    qrs = st.session_state["poster_qr"]
    if qrs:
        st.markdown("**QR codes on the poster**")
        for q in qrs:
            st.code(q, language=None)
            if q.lower().startswith(("http://", "https://", "www.")):
                for f in analyze_domain(q).findings:
                    st.markdown(f"- {pill(f['severity'], SEVERITY_PILL.get(f['severity'], 'pill-grey'))} "
                                f"{escape(f['finding'])}", unsafe_allow_html=True)

    mode = mode_selector("poster_mode")
    if st.button("Check this poster", type="primary", disabled=not text.strip()):
        body = text + ("\nQR link: " + "\nQR link: ".join(qrs) if qrs else "")
        with st.spinner("Scoring with the ML and DL models..."):
            st.session_state["poster_result"] = analyze({"description": body, "display_title": "Job poster"},
                                                        "screenshot", mode, get_manager(), actor())
            st.session_state["poster_body"] = body

if st.session_state.get("poster_llm"):
    st.markdown("#### What the local vision model saw")
    render_llm_opinion(st.session_state["poster_llm"])

result = st.session_state.get("poster_result")
if result:
    st.divider()
    extra = poster_flags(st.session_state.get("poster_body", st.session_state["poster_text"]))  # includes QR links
    if extra:
        st.markdown("#### Poster-specific warning signs")
        for f in extra:
            ev = f" <span class='muted'>· “{escape(f['evidence'])}”</span>" if f["evidence"] else ""
            st.markdown(f"<div class='ind sev-{f['severity']}'><div class='head'>{escape(f['text'])}{ev}</div></div>",
                        unsafe_allow_html=True)
        st.write("")
    render_result(result, st.session_state.get("poster_body"), kind="job poster (text read from the image)")
