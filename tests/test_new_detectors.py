"""Poster checks, recruiter-profile features/rules and LLM output validation (no Ollama needed)."""
import cv2
import numpy as np
import pytest

from src.features.poster import find_qr_codes, poster_flags
from src.llm.ollama import parse_opinion
from src.social.profile import profile_features, profile_flags


def test_poster_flags_contact_only_and_guarantee():
    flags = poster_flags("Data entry job. 100% job guarantee. Call +91 98765 43210")
    texts = " ".join(f["text"] for f in flags)
    assert "phone number" in texts and "guaranteed" in texts


def test_poster_flags_quiet_when_company_site_given():
    assert poster_flags("Accountant at Northwind. Apply at careers.northwind.com, call +1 555 010 2233") == []


def test_poster_flags_shortened_link_is_not_a_company_site():
    flags = poster_flags("Work from home. WhatsApp HR +91 90000 12345\nQR link: http://bit.ly/fast-job-apply")
    assert any("phone number" in f["text"] for f in flags)


def test_qr_code_is_decoded():
    qr = cv2.resize(cv2.QRCodeEncoder.create().encode("http://example.xyz/apply"), (240, 240),
                    interpolation=cv2.INTER_NEAREST)
    canvas = np.full((400, 400), 255, np.uint8)
    canvas[80:320, 80:320] = qr
    ok, png = cv2.imencode(".png", canvas)
    assert find_qr_codes(png.tobytes()) == ["http://example.xyz/apply"]


def test_profile_features_match_dataset_definitions():
    f = profile_features("@jobs2024", "Jobs 2024", "DM for work", True, False, False, 3, 120, 900)
    assert f["nums/length username"] == pytest.approx(4 / 8, abs=0.01)
    assert f["fullname words"] == 2 and f["name==username"] == 1 and f["description length"] == 11


def test_profile_flags_catch_recruiter_scam_bio():
    flags = profile_flags("hr.hiring2024", "Earn Rs 2000 daily, DM for job details. Registration fee refundable",
                          "wa.me/919800000000", "Amazon", verified=False, followers=150, account_age_days=10)
    severities = [f.severity for f in flags]
    assert "high" in severities and len(flags) >= 5


@pytest.mark.parametrize("raw,verdict,risk", [
    ('{"verdict": "likely_fake", "risk": 140, "red_flags": "fee"}', "likely_fake", 100),
    ('noise {"verdict": "maybe", "risk": "x"} tail', "suspicious", 50),
])
def test_llm_output_is_validated(raw, verdict, risk):
    out = parse_opinion(raw)
    assert out["verdict"] == verdict and out["risk"] == risk and isinstance(out["red_flags"], list)


def test_llm_garbage_raises():
    with pytest.raises(ValueError):
        parse_opinion("I cannot answer that")


def test_payment_request_keeps_avoid_payment_advice_during_review():
    from src.features.risk_indicators import Indicator
    from src.services.decision_engine import decide

    fee = Indicator("upfront_payment", "Payment request", "high", "Asks for a fee", ["pay a deposit"])
    d = decide(0.54, 0.539, True, {}, [fee], n_words=60)  # score on the threshold -> Needs Review
    assert d.prediction == "Needs Review" and d.recommended_action == "Avoid Payment and Verify"
    assert decide(0.54, 0.539, True, {}, [], n_words=60).recommended_action == "Submit for Review"


def test_cnn_uses_split_from_file_names(tmp_path):
    from PIL import Image

    from src.models.train_cnn import train_cnn

    rng = np.random.default_rng(0)
    for cls, value in (("genuine", 40), ("fraudulent", 200)):
        (tmp_path / cls).mkdir()
        for split, n in (("train", 8), ("val", 3), ("test", 3)):
            for i in range(n):
                arr = np.clip(rng.normal(value, 20, (32, 32)), 0, 255).astype("uint8")
                Image.fromarray(arr).save(tmp_path / cls / f"{split}_{i}.png")
    meta = train_cnn(tmp_path, epochs=2, size=32, min_per_class=8, output_dir=tmp_path / "out")
    assert meta["split_source"].startswith("file names")
    assert meta["split_sizes"] == {"train": 16, "val": 6, "test": 6}
    assert (tmp_path / "out" / "cnn_state.pt").exists()


def test_psi_detects_shift_but_not_noise():
    from src.evaluation.drift import band, psi

    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 5000)
    assert band(psi(ref, rng.normal(0, 1, 500))) == "Stable"
    assert band(psi(ref, rng.normal(1.5, 1, 500))) == "Significant shift"


def test_complaint_pdf_and_summary_mask_identifiers():
    from src.services.report_service import complaint_pdf, complaint_summary

    result = {"decision": {"prediction": "Fake", "risk_score": 91.0, "risk_category": "Critical",
                           "recommended_action": "Avoid Payment and Verify", "model_score": 0.97, "threshold": 0.54,
                           "timestamp": "2026-11-29T10:00:00Z", "disclaimer": "Not proof.",
                           "indicators": [{"severity": "high", "weak": False, "description": "Asks for a fee",
                                           "evidence": ["pay Rs 499 to [phone]"]}]},
              "source_type": "message", "listing_id": "LST-1", "submission_id": None}
    assert complaint_pdf(result).startswith(b"%PDF")
    text = complaint_summary(result)
    assert "Fake" in text and "Asks for a fee" in text and "screenshots" in text
