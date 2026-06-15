from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_SPLITS = 5
TUNING_CV_SPLITS = 3
MAX_TUNE_ROWS = {
    "creditcard": 50000,
    "fraud": 40000,
}

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_PATH = MODEL_DIR / "model_selection_summary.md"


def load_creditcard() -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(RAW_DIR / "creditcard.csv")
    target = data.pop("Class")
    return data, target


def load_fraud() -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(RAW_DIR / "Fraud_Data.csv")
    target = data.pop("class")

    data["signup_time"] = pd.to_datetime(data["signup_time"], errors="coerce")
    data["purchase_time"] = pd.to_datetime(data["purchase_time"], errors="coerce")

    data["signup_hour"] = data["signup_time"].dt.hour
    data["signup_dayofweek"] = data["signup_time"].dt.dayofweek
    data["purchase_hour"] = data["purchase_time"].dt.hour
    data["purchase_dayofweek"] = data["purchase_time"].dt.dayofweek
    data["purchase_weekend"] = data["purchase_dayofweek"].isin([5, 6]).astype(int)
    data["signup_weekend"] = data["signup_dayofweek"].isin([5, 6]).astype(int)
    data["seconds_to_purchase"] = (
        data["purchase_time"] - data["signup_time"]
    ).dt.total_seconds()

    data = data.drop(
        columns=["user_id", "device_id", "ip_address", "signup_time", "purchase_time"]
    )
    return data, target


def make_preprocessor(features: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    numeric_features = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = features.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=numeric_steps)
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if numeric_features:
        transformers.append(("num", numeric_transformer, numeric_features))
    if categorical_features:
        transformers.append(("cat", categorical_transformer, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def make_pipeline(model, features: pd.DataFrame, scale_numeric: bool) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(features, scale_numeric=scale_numeric)),
            ("classifier", model),
        ]
    )


def summarize_cv(model: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring={"pr_auc": "average_precision", "f1": "f1", "roc_auc": "roc_auc"},
        n_jobs=1,
        return_train_score=False,
    )

    return {
        "cv_pr_auc_mean": scores["test_pr_auc"].mean(),
        "cv_pr_auc_std": scores["test_pr_auc"].std(),
        "cv_f1_mean": scores["test_f1"].mean(),
        "cv_f1_std": scores["test_f1"].std(),
        "cv_roc_auc_mean": scores["test_roc_auc"].mean(),
        "cv_roc_auc_std": scores["test_roc_auc"].std(),
    }


def evaluate_holdout(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()

    return {
        "test_pr_auc": average_precision_score(y_test, probabilities),
        "test_f1": f1_score(y_test, predictions),
        "test_roc_auc": roc_auc_score(y_test, probabilities),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def fit_and_score_dataset(dataset_name: str, loader) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    features, target = loader()
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        stratify=target,
        random_state=RANDOM_STATE,
    )

    models = {
        "LogisticRegression": make_pipeline(
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            X_train,
            scale_numeric=True,
        ),
        "LightGBM": make_pipeline(
            LGBMClassifier(
                objective="binary",
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbosity=-1,
            ),
            X_train,
            scale_numeric=False,
        ),
    }

    tune_limit = min(MAX_TUNE_ROWS[dataset_name], len(X_train))
    if tune_limit < len(X_train):
        X_tune, _, y_tune, _ = train_test_split(
            X_train,
            y_train,
            train_size=tune_limit,
            stratify=y_train,
            random_state=RANDOM_STATE,
        )
    else:
        X_tune, y_tune = X_train, y_train

    tuned_models = {
        "LightGBM": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [-1, 10, 20],
        }
    }

    fitted_models: dict[str, Pipeline] = {}
    rows: list[dict] = []

    for model_name, pipeline in models.items():
        if model_name in tuned_models:
            search = GridSearchCV(
                pipeline,
                tuned_models[model_name],
                scoring="average_precision",
                cv=StratifiedKFold(
                    n_splits=TUNING_CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
                ),
                n_jobs=1,
                refit=True,
            )
            search.fit(X_tune, y_tune)
            best_model = search.best_estimator_
        else:
            pipeline.fit(X_train, y_train)
            best_model = pipeline
            search = None

        cv_summary = summarize_cv(best_model, X_train, y_train)
        test_summary = evaluate_holdout(best_model, X_test, y_test)

        row = {
            "dataset": dataset_name,
            "model": model_name,
            **cv_summary,
            **test_summary,
            "best_params": search.best_params_ if search is not None else {},
        }

        rows.append(row)
        fitted_models[model_name] = best_model

        joblib.dump(best_model, MODEL_DIR / f"{dataset_name}_{model_name}.joblib")

    summary = pd.DataFrame(rows).sort_values(
        by=["test_pr_auc", "test_f1"], ascending=False
    ).reset_index(drop=True)
    summary.to_csv(MODEL_DIR / f"{dataset_name}_model_comparison.csv", index=False)

    return summary, fitted_models


def choose_best_model(summary: pd.DataFrame) -> tuple[str, str]:
    top_row = summary.iloc[0]
    logistic_row = summary.loc[summary["model"] == "LogisticRegression"].iloc[0]
    pr_gap = float(top_row["test_pr_auc"] - logistic_row["test_pr_auc"])

    if top_row["model"] == "LogisticRegression":
        rationale = (
            "Logistic Regression is selected because it has the strongest PR-AUC on the hold-out set "
            "and is the most interpretable option."
        )
        return top_row["model"], rationale

    if pr_gap <= 0.01:
        rationale = (
            f"Logistic Regression is preferred because its PR-AUC is within {pr_gap:.4f} of the best model, "
            "so interpretability wins when performance is effectively tied."
        )
        return "LogisticRegression", rationale

    rationale = (
        f"{top_row['model']} is selected because it delivers materially better PR-AUC ({top_row['test_pr_auc']:.4f}) "
        f"and F1 ({top_row['test_f1']:.4f}) than Logistic Regression, which justifies the lower interpretability."
    )
    return top_row["model"], rationale


def build_report(results: dict[str, pd.DataFrame], selection_notes: dict[str, str]) -> str:
    lines = ["# Model Selection Summary", ""]
    lines.append("## Selection Rule")
    lines.append(
        "PR-AUC is the primary comparison metric because the fraud classes are highly imbalanced. "
        "If the best model is within 0.01 PR-AUC of Logistic Regression, the more interpretable Logistic Regression model is preferred."
    )
    lines.append("")

    for dataset_name, summary in results.items():
        lines.append(f"## {dataset_name}")
        lines.append("")
        lines.append("```text")
        lines.append(summary.drop(columns=["best_params"]).to_string(index=False))
        lines.append("```")
        lines.append("")
        lines.append(selection_notes[dataset_name])
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    all_results: dict[str, pd.DataFrame] = {}
    selection_notes: dict[str, str] = {}

    dataset_loaders = {
        "creditcard": load_creditcard,
        "fraud": load_fraud,
    }

    for dataset_name, loader in dataset_loaders.items():
        summary, _ = fit_and_score_dataset(dataset_name, loader)
        all_results[dataset_name] = summary
        selected_model, rationale = choose_best_model(summary)
        selection_notes[dataset_name] = (
            f"Selected model: **{selected_model}**. {rationale}"
        )

        print(f"\n=== {dataset_name.upper()} ===")
        print(summary.drop(columns=["best_params"]).to_string(index=False))
        print(selection_notes[dataset_name])

    report = build_report(all_results, selection_notes)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\nSaved model comparison report to {REPORT_PATH}")


if __name__ == "__main__":
    main()