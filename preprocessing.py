"""Unified preprocessing — fixes notebook Path A vs Path B divergence."""

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from src.config import NUMERIC_COLS, ORDINAL_COL, ORDINAL_CATEGORIES, NOMINAL_COLS


def build_preprocessor():
    numeric_pipeline = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    ordinal_pipeline = Pipeline(steps=[
        ("encode", OrdinalEncoder(categories=ORDINAL_CATEGORIES, handle_unknown="use_encoded_value", unknown_value=-1)),
    ])

    nominal_pipeline = Pipeline(steps=[
        ("encode", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUMERIC_COLS),
        ("ord", ordinal_pipeline, ORDINAL_COL),
        ("nom", nominal_pipeline, NOMINAL_COLS),
    ], remainder="drop", verbose_feature_names_out=False)

    return preprocessor


def build_pipeline(classifier):
    """Wrap preprocessor + classifier into single Pipeline."""
    from sklearn.pipeline import Pipeline
    preprocessor = build_preprocessor()
    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("rf", classifier),
    ])
    return pipe
