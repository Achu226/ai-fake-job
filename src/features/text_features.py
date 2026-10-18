"""Text feature builders (TF-IDF) and shared column transformers per model family."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder

from src.data.dataset_loader import CATEGORICAL_FIELDS
from src.features.structured_features import CategoricalCleaner, StructuredFeatures


def word_tfidf(max_features: int = 50000, ngram_range=(1, 2), min_df: int = 2) -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=ngram_range, min_df=min_df, max_df=0.9, max_features=max_features,
                           sublinear_tf=True, strip_accents="unicode", token_pattern=r"(?u)\b\w\w+\b")


def text_only_features(max_features: int = 50000) -> ColumnTransformer:
    """TF-IDF over the normalised combined text column only (used by LR / Linear SVM)."""
    return ColumnTransformer([("tfidf", word_tfidf(max_features), "text")])


def text_and_structured_features(max_text_features: int = 5000) -> ColumnTransformer:
    """Compact TF-IDF + engineered numeric + one-hot categorical features (RF / XGBoost)."""
    categorical = Pipeline([("clean", CategoricalCleaner()),
                            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                     min_frequency=20, sparse_output=True))])
    return ColumnTransformer([
        ("tfidf", word_tfidf(max_text_features, ngram_range=(1, 1), min_df=3), "text"),
        ("numeric", Pipeline([("extract", StructuredFeatures()), ("scale", MaxAbsScaler())]),
         ["text", "title", "company_profile", "description", "requirements", "benefits",
          "telecommuting", "has_company_logo", "has_questions", "salary_range", "department",
          *CATEGORICAL_FIELDS]),
        ("categorical", categorical, CATEGORICAL_FIELDS),
    ], sparse_threshold=1.0)


def top_terms(pipeline, n: int = 25) -> dict[str, list[tuple[str, float]]]:
    """Top positive/negative TF-IDF coefficients of a fitted linear text model (true model weights)."""
    try:
        features = pipeline.named_steps["features"]
        clf = pipeline.named_steps["clf"]
        names = features.named_transformers_["tfidf"].get_feature_names_out()
        coef = getattr(clf, "coef_", None)
        if coef is None and hasattr(clf, "calibrated_classifiers_"):
            import numpy as np

            coef = np.mean([c.estimator.coef_ for c in clf.calibrated_classifiers_], axis=0)
        if coef is None:
            return {}
        weights = coef.ravel()[: len(names)]
        order = weights.argsort()
        return {"fraud": [(names[i], float(weights[i])) for i in order[::-1][:n]],
                "genuine": [(names[i], float(weights[i])) for i in order[:n]]}
    except Exception:
        return {}
