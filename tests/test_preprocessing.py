import numpy as np
import pandas as pd
import pytest

from src.data.dataset_loader import DatasetError, apply_schema_mapping, load_csv, suggest_mapping
from src.data.preprocessing import (clean_text, combine_fields, light_clean, normalize_ocr_text, prepare_dataset,
                                    single_record_frame)
from src.data.splitting import SplitConfig, duplicate_groups, split_dataset
from src.data.validation import normalize_labels, validate_dataset


def test_clean_text_replaces_identifiers_and_placeholders():
    out = clean_text("Email HR@Example.com or call +1 555 123 4567, see #URL_abc123# and www.x.com. Pay $50!")
    assert "emailtoken" in out and "phonetoken" in out and "urltoken" in out and "dollarsign" in out
    assert "@" not in out and out == out.lower()


def test_light_clean_keeps_case_and_masks():
    out = light_clean("Contact John at john@corp.com")
    assert "[EMAIL]" in out and "John" in out


def test_joined_sentences_are_split():
    assert "experience. We" in combine_fields({"description": "experience.We are hiring"})


def test_missing_values_handled():
    df = pd.DataFrame({"title": ["A", None], "description": [None, "text here"], "fraudulent": [0, 1]})
    out = prepare_dataset(df)
    assert len(out) == 2
    assert out["text"].str.len().min() > 0
    assert np.isnan(out.loc[0, "has_company_logo"])  # missing binary field is unknown, not 0


def test_invalid_and_missing_labels_are_dropped_not_genuine():
    df = pd.DataFrame({"description": ["a b c", "d e f", "g h i", "j k l"], "fraudulent": [1, "maybe", None, 0]})
    out = prepare_dataset(df)
    assert sorted(out["label"].tolist()) == [0, 1]
    labels = normalize_labels(pd.Series(["fake", "Genuine", "??", None]))
    assert labels.tolist()[:2] == [1.0, 0.0] and labels.isna().sum() == 2


def test_validation_reports_problems():
    df = pd.DataFrame({"description": ["x", "x", "y"], "fraudulent": [0, 0, 0]})
    rep = validate_dataset(df)
    assert not rep.is_valid and any("one class" in e for e in rep.errors)
    assert rep.duplicate_texts == 1
    rep2 = validate_dataset(pd.DataFrame({"foo": [1]}))
    assert any("No usable text column" in e for e in rep2.errors)
    assert any("Label column" in e for e in rep2.errors)


def test_imbalance_warning(synthetic_df):
    df = synthetic_df.copy()
    df.loc[df.index[:-5], "fraudulent"] = 0
    df.loc[df.index[-5:], "fraudulent"] = 1
    rep = validate_dataset(df)
    assert rep.is_valid and any("imbalance" in w.lower() for w in rep.warnings)


def test_load_csv_errors(tmp_path):
    with pytest.raises(DatasetError):
        load_csv(tmp_path / "missing.csv")
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DatasetError):
        load_csv(empty)
    with pytest.raises(DatasetError):
        load_csv(b"a,b\n")


def test_schema_mapping():
    df = pd.DataFrame({"job_description": ["x"], "is_scam": [1]})
    mapping = suggest_mapping(list(df.columns))
    assert mapping == {"description": "job_description", "fraudulent": "is_scam"}
    assert list(apply_schema_mapping(df, mapping).columns) == ["description", "fraudulent"]
    with pytest.raises(DatasetError):
        apply_schema_mapping(df, {"description": "nope"})


def test_split_is_reproducible_and_group_aware(synthetic_df):
    df = pd.concat([synthetic_df, synthetic_df.head(40)], ignore_index=True)  # exact duplicates
    clean = prepare_dataset(df)
    cfg = SplitConfig(0.2, 0.2, 3, group_aware=True, near_duplicate_threshold=0.95)
    a, b = split_dataset(clean, cfg), split_dataset(clean, cfg)
    assert (a["split"] == b["split"]).all()
    merged = clean[["row_id", "text"]].merge(a, on="row_id")
    assert (merged.groupby("text")["split"].nunique() == 1).all()  # duplicates never cross splits
    assert set(a["split"]) == {"train", "val", "test"}


def test_near_duplicate_grouping():
    texts = pd.Series(["pay the registration fee now on whatsapp to start the job today",
                       "pay the registration fee now on whatsapp to start the job today!",
                       "senior accountant with five years of audit experience required"])
    groups = duplicate_groups(texts, near_threshold=0.8)
    assert groups[0] == groups[1] != groups[2]


def test_ocr_normalisation():
    assert normalize_ocr_text("regis-\ntration fee\n\n\n\n• pay now") == "registration fee\n\n- pay now"


def test_single_record_frame_has_model_columns():
    frame = single_record_frame({"description": "hello world", "has_company_logo": None})
    for col in ("text", "dl_text", "content_hash", "company_profile", "industry"):
        assert col in frame.columns
