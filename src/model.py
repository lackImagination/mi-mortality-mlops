import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, precision_score
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    BINARY_ALL,
    CONTINUOUS,
    NOMINAL_ALL,
    ORDINAL,
)
from src.transformers import Winsorizer

SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "f1": "f1",
    "recall": "recall",
    "precision": make_scorer(precision_score, zero_division=0),
}


def dropped_sparse_features(X_train: pd.DataFrame, threshold: float = 0.60) -> list[str]:
    return X_train.isna().mean().loc[lambda s: s > threshold].index.tolist()


def make_preprocessor(dropped_sparse: list[str]) -> ColumnTransformer:
    def keep(columns: list[str]) -> list[str]:
        return [c for c in columns if c not in dropped_sparse]

    continuous = SkPipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip", Winsorizer(0.01, 0.99)),
        ("scale", StandardScaler()),
    ])
    ordinal = SkPipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    nominal = SkPipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    binary = SimpleImputer(strategy="most_frequent")
    prep = ColumnTransformer([
        ("cont", continuous, keep(CONTINUOUS)),
        ("ord", ordinal, keep(ORDINAL)),
        ("nom", nominal, keep(NOMINAL_ALL)),
        ("bin", binary, keep(BINARY_ALL)),
    ])
    return prep.set_output(transform="pandas")


def build_pipeline(
    X_train: pd.DataFrame,
    model_params: dict,
    seed: int = 42,
    sparse_threshold: float = 0.60,
) -> tuple[Pipeline, list[str]]:
    dropped = dropped_sparse_features(X_train, sparse_threshold)
    classifier = HistGradientBoostingClassifier(
        random_state=seed,
        class_weight=model_params["class_weight"],
        learning_rate=model_params["learning_rate"],
        max_iter=model_params["max_iter"],
        max_leaf_nodes=model_params["max_leaf_nodes"],
        min_samples_leaf=model_params["min_samples_leaf"],
        l2_regularization=model_params["l2_regularization"],
    )
    pipeline = Pipeline([
        ("prep", make_preprocessor(dropped)),
        ("var", VarianceThreshold().set_output(transform="pandas")),
        ("sampler", "passthrough"),
        ("clf", classifier),
    ])
    return pipeline, dropped
