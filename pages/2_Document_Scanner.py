import streamlit as st

from src.documents.extractor import extract_text
from src.documents.ocr import tesseract_status
from src.features.image_features import compare_logo, list_references
from src.security.file_validation import validate_upload
from src.services.detection_service import analyze
from src.ui.components import actor, get_manager, mode_selector, render_result, setup_page

setup_page("Document or Screenshot", subtitle="Offer letters, appointment letters and screenshots (PDF, DOCX, TXT, "
           "PNG, JPG). You can correct the extracted text before it is checked.")

tab_doc, tab_logo = st.tabs(["Scan advertisement", "Logo impersonation check"])

with tab_doc:
    ocr = tesseract_status()
    if ocr["available"]:
        st.caption(f"Tesseract {ocr['version']} available · languages: {', '.join(ocr.get('languages', []))}")
    else:
        st.warning(f"OCR unavailable: {ocr['message']} PDF, DOCX and TXT extraction still work; for screenshots you can "
                   "type the text into the box below.")
    c1, c2 = st.columns([2, 1])
    upload = c1.file_uploader("Upload file", type=["png", "jpg", "jpeg", "webp", "bmp", "pdf", "docx", "txt"])
    lang = c2.selectbox("OCR language", ["eng", "eng+tam", "eng+hin"],
                        help="Tamil/Hindi OCR needs the matching Tesseract language packs installed.")
    if upload is not None:
        data = upload.getvalue()
        key = f"{upload.name}:{len(data)}:{lang}"
        if st.session_state.get("scan_key") != key:
            with st.spinner("Validating and extracting text…"):
                result, info = extract_text(data, upload.name, lang)
            st.session_state.update(scan_key=key, scan_result=result, scan_info=info,
                                    scan_text=result.text if result.success else "")
        result, info = st.session_state["scan_result"], st.session_state["scan_info"]
        if info.get("kind") == "image" and result.method != "validation":
            st.image(data, caption="Uploaded screenshot", width=420)
        if result.success:
            msg = f"Extracted {len(result.text.split())} words via {result.method}."
            if info.get("ocr_confidence") is not None:
                msg += f" Mean OCR confidence {info['ocr_confidence']:.0f}%."
            st.success(msg)
            for w in result.warnings or []:
                st.caption(w)
        else:
            st.error(result.error)

    source = "screenshot" if st.session_state.get("scan_info", {}).get("kind") == "image" else "document"
    text = st.text_area("Extracted text — review and correct before analysis", key="scan_text", height=260,
                        max_chars=30000)
    t1, t2 = st.columns(2)
    title = t1.text_input("Job title (optional)")
    company = t2.text_input("Company name (optional)")
    website = st.text_input("Company website (optional)")
    mode = mode_selector("scan_mode")
    if st.button("Analyze extracted text", type="primary", disabled=not text.strip()):
        with st.spinner("Analysing…"):
            st.session_state["scan_analysis"] = analyze(
                {"title": title, "company_name": company, "description": text, "company_website": website},
                source, mode, get_manager(), actor())
            st.session_state["scan_checked"] = text  # the box can be edited after the check
    if st.session_state.get("scan_analysis"):
        st.divider()
        render_result(st.session_state["scan_analysis"], st.session_state.get("scan_checked"), kind="recruitment document or screenshot text")

with tab_logo:
    refs = list_references()
    st.markdown("Compares an uploaded logo with **verified reference logos** stored in `data/reference_logos/<company>/`. "
                "Add only logos obtained from official company sources.")
    if refs:
        st.caption(f"{len(refs)} reference companies: {', '.join(refs)}")
    else:
        st.info("No reference logos configured — every comparison will be reported as Inconclusive.")
    logo = st.file_uploader("Logo image", type=["png", "jpg", "jpeg", "webp", "bmp"], key="logo_upload")
    claimed = st.text_input("Company the listing claims to be (optional)")
    if logo is not None and st.button("Compare logo"):
        data = logo.getvalue()
        check = validate_upload(data, logo.name, allowed_kinds={"image"})
        if not check.ok:
            st.error(check.error)
        else:
            res = compare_logo(data, claimed or None)
            st.subheader(res.status)
            st.write(res.explanation)
            if res.scores:
                st.dataframe(res.scores, hide_index=True, width="stretch")
            st.caption("Similarity thresholds are heuristic and have not been validated on a labeled impersonation dataset.")
