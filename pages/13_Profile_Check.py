from html import escape

import streamlit as st

from src.social.profile import assess_profile, load_bundle, load_metrics
from src.ui.components import llm_panel, pill, setup_page

setup_page("Recruiter Profile Check", subtitle="A “recruiter” messaged you from Instagram, Facebook or Telegram? "
           "Type in what you see on their profile. We never log in to or scrape the platform.")

if load_bundle() is None:
    st.warning("The profile model is not trained yet. Run `.venv\\Scripts\\python scripts\\train_social.py` "
               "(dataset: data/raw/social/instagram_fake_profiles.csv). Rule checks still work.")

EXAMPLE = {"username": "hr.jobs_hiring2024", "full_name": "Amazon HR Team", "bio": "Work from home jobs 💼 Earn ₹2000 "
           "daily. Part time. DM for job details. Registration fee refundable.", "link": "wa.me/919876500000",
           "posts": 3, "followers": 210, "follows": 1850, "pic": True, "private": False, "verified": False,
           "company": "Amazon", "age": 20}
st.session_state.setdefault("pf_pic", True)
if st.button("Fill in a typical scam profile", icon=":material/edit_note:"):
    for k, v in EXAMPLE.items():
        st.session_state[f"pf_{k}"] = v

with st.form("profile"):
    platform = st.segmented_control("Platform", ["Instagram", "Facebook", "Telegram", "LinkedIn", "Other"],
                                    default="Instagram")
    c1, c2 = st.columns(2)
    username = c1.text_input("Username / handle", key="pf_username", placeholder="@someone")
    full_name = c2.text_input("Display name", key="pf_full_name")
    bio = st.text_area("Bio / about text", key="pf_bio", height=90, max_chars=2000)
    link = st.text_input("Link in bio (if any)", key="pf_link")
    c3, c4, c5 = st.columns(3)
    posts = c3.number_input("Posts", 0, 10_000_000, key="pf_posts")
    followers = c4.number_input("Followers", 0, 1_000_000_000, key="pf_followers")
    follows = c5.number_input("Following", 0, 10_000_000, key="pf_follows")
    c6, c7, c8 = st.columns(3)
    pic = c6.checkbox("Has a profile picture", key="pf_pic")
    private = c7.checkbox("Account is private", key="pf_private")
    verified = c8.checkbox("Has the blue verified badge", key="pf_verified")
    c9, c10 = st.columns(2)
    company = c9.text_input("Company they claim to recruit for (optional)", key="pf_company")
    age = c10.number_input("Account age in days, if shown (0 = unknown)", 0, 10_000, key="pf_age")
    submitted = st.form_submit_button("Check profile", type="primary")

if submitted:
    if not (username.strip() or bio.strip()):
        st.error("Enter at least the username or the bio.")
        st.stop()
    st.session_state["pf_result"] = assess_profile(username, full_name, bio, link, pic, private, int(posts),
                                                   int(followers), int(follows), verified, company, int(age) or None)
    st.session_state["pf_platform"] = platform

res = st.session_state.get("pf_result")
if res:
    st.divider()
    vclass = {"Fake": "v-fake", "Genuine": "v-ok"}.get(res["verdict"], "v-warn")
    label = {"Fake": "Likely fake", "Genuine": "Looks genuine", "Needs Review": "Be careful"}[res["verdict"]]
    model_txt = ("not trained" if res["model_probability"] is None
                 else f"{res['model_probability']:.2f}")
    st.markdown(
        f"<div class='verdict-grid'><div class='vcard v-main {vclass}'><div class='label'>Profile verdict</div>"
        f"<div class='value'>{label}</div><div class='sub'>Combined risk from the account model and the "
        f"recruitment-scam checks.</div></div>"
        f"<div class='vcard'><div class='label'>Risk</div><div class='ring-holder'><div class='num'>{res['risk']:.0f}"
        f"<small>/ 100</small></div></div></div>"
        f"<div class='vcard'><div class='label'>Fake-account model</div><div class='value' style='font-size:1.6rem'>"
        f"{model_txt}</div><div class='sub'>{escape(res['model_name'] or '')} · threshold "
        f"{(res['threshold'] or 0):.2f}</div></div></div>", unsafe_allow_html=True)
    if st.session_state.get("pf_platform") != "Instagram":
        st.caption("The account model was trained on Instagram profiles; for other platforms rely more on the "
                   "warning signs below.")

    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.markdown("#### Warning signs")
        if not res["flags"]:
            st.markdown("<div class='muted'>No recruitment-scam signs in the bio, handle or link.</div>",
                        unsafe_allow_html=True)
        for f in res["flags"]:
            ev = f"<div class='ev'>{escape(f['evidence'])}</div>" if f["evidence"] else ""
            st.markdown(f"<div class='ind sev-{f['severity']}'><div class='head'>{escape(f['text'])}</div>{ev}</div>",
                        unsafe_allow_html=True)
    with right:
        st.markdown("#### This profile vs. typical accounts")
        t = res["typical"]
        if t:
            show = {"#followers": "Followers", "#follows": "Following", "#posts": "Posts",
                    "description length": "Bio length", "nums/length username": "Digits in username"}
            rows = "".join(f"<div class='factor'><span>{name}</span><span><b>{res['features'][k]:g}</b> · real "
                           f"{t['real'][k]:g} · fake {t['fake'][k]:g}</span></div>" for k, name in show.items())
            st.markdown(rows + "<div class='muted' style='font-size:.78rem;margin-top:6px'>Medians from the "
                        "training data.</div>", unsafe_allow_html=True)
    st.markdown("#### Before you reply")
    st.markdown("<ol class='steps'><li>Find the company's official careers page yourself and check the job is "
                "listed there.</li><li>Never pay a fee, buy a kit or share Aadhaar/PAN/bank details over DM.</li>"
                "<li>Ask for an official e-mail from the company's own domain and a video interview.</li></ol>",
                unsafe_allow_html=True)
    profile_text = (f"Platform: {st.session_state.get('pf_platform')}\nHandle: @{username}\nName: {full_name}\n"
                    f"Bio: {bio}\nLink: {link}\nPosts {posts}, followers {followers}, following {follows}, "
                    f"verified {verified}, claims to recruit for: {company or 'not stated'}")
    llm_panel(profile_text, "pf_llm", kind="social-media recruiter profile")

metrics = load_metrics()
if metrics:
    with st.expander("How the profile model was trained"):
        best = metrics["best"]
        st.markdown(f"Trained on **{metrics['rows']:,}** labeled Instagram profiles "
                    f"(train {metrics['split']['train']} / validation {metrics['split']['val']} / test "
                    f"{metrics['split']['test']}). The model with the best validation score is used: "
                    f"{pill(best, 'pill-info')}", unsafe_allow_html=True)
        st.dataframe([{"Model": n, "Kind": "DL" if n == "mlp_torch" else ("Hybrid" if n == "hybrid" else "ML"),
                       "Test AP": r["test"]["average_precision"], "Test F1": r["test"]["f1"],
                       "External AUC (InstaFake)": r.get("external_instafake", {}).get("roc_auc")}
                      for n, r in metrics["models"].items()], hide_index=True, width="stretch")
        st.caption("The test split comes from the same dataset, so it is optimistic. The InstaFake column is an "
                   "independent 2018 dataset and is the more honest number.")
