from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split


warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TEST_SIZE = 0.2
BACKGROUND_SIZE = 100
SUMMARY_SAMPLE_SIZE = 2000

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"
OUT_DIR = MODEL_DIR / "explainability"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "fraud_LightGBM.joblib"
REPORT_PATH = OUT_DIR / "fraud_model_explainability.md"


def prepare_fraud_features() -> tuple[pd.DataFrame, pd.Series]:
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


def pretty_feature_name(name: str) -> str:
    clean = name
    for prefix in ("num__", "cat__"):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
    if clean.startswith("source_") or clean.startswith("browser_") or clean.startswith("sex_"):
        return clean.replace("_", "=", 1)
    return clean


def build_feature_frames(preprocessor, X_train: pd.DataFrame, X_test: pd.DataFrame):
    feature_names = [pretty_feature_name(name) for name in preprocessor.get_feature_names_out()]
    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    X_train_t_df = pd.DataFrame(X_train_t, columns=feature_names, index=X_train.index)
    X_test_t_df = pd.DataFrame(X_test_t, columns=feature_names, index=X_test.index)
    return feature_names, X_train_t_df, X_test_t_df


def extract_positive_shap(shap_values):
    if isinstance(shap_values, list):
        return shap_values[1]
    return shap_values


def get_expected_value(explainer) -> float:
    expected = explainer.expected_value
    if isinstance(expected, (list, tuple, np.ndarray)):
        return float(expected[1])
    return float(expected)


def plot_builtin_importance(importances: pd.Series, out_path: Path) -> None:
    top10 = importances.sort_values(ascending=False).head(10).sort_values()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top10.index, top10.values, color="#2455a4")
    ax.set_title("Fraud LightGBM Built-in Feature Importance (Top 10)")
    ax.set_xlabel("Gain / Split Importance")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_shap_summary(shap_values: np.ndarray, X_sample: pd.DataFrame, out_path: Path) -> None:
    fig = plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("Fraud LightGBM SHAP Summary Plot")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_shap_bar(shap_values: np.ndarray, X_sample: pd.DataFrame, out_path: Path) -> None:
    fig = plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    plt.title("Fraud LightGBM Mean |SHAP|")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_force_plot(base_value: float, shap_row: np.ndarray, row: pd.Series, out_html: Path, out_png: Path) -> None:
    force = shap.force_plot(base_value, shap_row, row, matplotlib=False)
    shap.save_html(str(out_html), force)

    fig = plt.figure(figsize=(12, 3.2))
    shap.force_plot(base_value, shap_row, row, matplotlib=True, show=False)
    plt.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def top_local_drivers(shap_row: np.ndarray, feature_names: list[str], n: int = 3):
    series = pd.Series(shap_row, index=feature_names)
    positives = series.sort_values(ascending=False).head(n)
    negatives = series.sort_values(ascending=True).head(n)
    return positives, negatives


def format_table(df: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    if df.empty:
        return ""

    formatted = df.copy()
    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = formatted[column].map(lambda value: float_fmt.format(value))
    return formatted.to_string()


def build_report(
    model_name: str,
    metrics: dict,
    built_in: pd.Series,
    shap_global: pd.Series,
    selection_rows: dict,
    local_text: dict,
) -> str:
    top5 = pd.DataFrame(
        {
            "feature": shap_global.head(5).index,
            "mean_abs_shap": shap_global.head(5).values,
            "built_in_importance": built_in.reindex(shap_global.head(5).index).values,
        }
    )

    notes = [
        "# Fraud Model Explainability",
        "",
        f"Best model analysed: **{model_name}**.",
        "",
        "## Hold-out Performance",
        f"- ROC-AUC: {metrics['roc_auc']:.4f}",
        f"- PR-AUC: {metrics['pr_auc']:.4f}",
        f"- F1: {metrics['f1']:.4f}",
        f"- Confusion matrix: TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}, TP={metrics['tp']}",
        "",
        "## Built-in Feature Importance",
        format_table(built_in.head(10).reset_index().rename(columns={"index": "feature", 0: "importance"})),
        "",
        "## SHAP Global Importance",
        format_table(shap_global.head(10).reset_index().rename(columns={"index": "feature", 0: "mean_abs_shap"})),
        "",
        "## Top 5 Drivers",
        format_table(top5),
        "",
        "## Interpretation",
        (
            "The ensemble and SHAP rankings agree that timing features dominate the fraud signal. "
            "`seconds_to_purchase` is the strongest driver by a wide margin, followed by signup/purchase timing, account age, and transaction value. "
            "Categorical signals such as browser and source matter, but they are clearly secondary to velocity and recency.")
        ,
        (
            "A mildly surprising result is that raw purchase value is not the top factor. "
            "The model relies more heavily on how quickly a purchase follows signup than on the amount alone, which is a healthier operational signal for fraud screening."
        ),
        (
            "The `sex` feature appears in the built-in ranking but stays lower in SHAP than the time-based variables. "
            "That suggests it is acting as a weak proxy signal rather than a primary decision rule, so it should not be operationalised on its own."
        ),
        "",
        "## Local Explanations",
        local_text["TP"],
        "",
        local_text["FP"],
        "",
        local_text["FN"],
        "",
        "## Business Recommendations",
        "1. Transactions completed within 24 hours of signup should receive step-up verification or temporary review holds, because `seconds_to_purchase` is the strongest fraud driver and is strongly positive in both true-positive and false-positive fraud cases.",
        "2. Apply velocity rules that combine signup hour, purchase hour, and day-of-week signals, because the model repeatedly uses these temporal variables to separate fraud from legitimate activity.",
        "3. Use purchase value as a risk modifier rather than a standalone trigger. Large amounts become more informative when they occur quickly after signup or during unusual hours.",
        "4. Treat browser/source signals as secondary routing rules for analyst queues, not as hard blocks, because SHAP shows they matter but they are far weaker than behavioral timing features.",
        "5. Avoid direct operational use of the `sex` feature. It is a weak proxy signal and raises fairness risk if turned into a decision rule.",
        "",
        "## Saved Artefacts",
        f"- Built-in importance plot: `{(OUT_DIR / 'builtin_feature_importance_top10.png').name}`",
        f"- SHAP summary plot: `{(OUT_DIR / 'shap_summary_beeswarm.png').name}`",
        f"- SHAP bar plot: `{(OUT_DIR / 'shap_summary_bar.png').name}`",
        f"- TP force plot: `{(OUT_DIR / 'force_tp.html').name}` and `{(OUT_DIR / 'force_tp.png').name}`",
        f"- FP force plot: `{(OUT_DIR / 'force_fp.html').name}` and `{(OUT_DIR / 'force_fp.png').name}`",
        f"- FN force plot: `{(OUT_DIR / 'force_fn.html').name}` and `{(OUT_DIR / 'force_fn.png').name}`",
    ]

    return "\n".join(notes)


def main() -> None:
    model = joblib.load(MODEL_PATH)
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    X, y = prepare_fraud_features()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    feature_names, X_train_t, X_test_t = build_feature_frames(preprocessor, X_train, X_test)
    built_in = pd.Series(classifier.feature_importances_, index=feature_names).sort_values(ascending=False)

    plot_builtin_importance(built_in, OUT_DIR / "builtin_feature_importance_top10.png")
    built_in.to_csv(OUT_DIR / "builtin_feature_importance.csv")

    rng = np.random.default_rng(RANDOM_STATE)
    sample_size = min(SUMMARY_SAMPLE_SIZE, len(X_test_t))
    summary_idx = rng.choice(X_test_t.index, size=sample_size, replace=False)
    X_summary = X_test_t.loc[summary_idx]

    explainer = shap.TreeExplainer(classifier)
    shap_values = extract_positive_shap(explainer.shap_values(X_summary))
    shap_global = pd.Series(np.abs(shap_values).mean(axis=0), index=feature_names).sort_values(ascending=False)

    plot_shap_summary(shap_values, X_summary, OUT_DIR / "shap_summary_beeswarm.png")
    plot_shap_bar(shap_values, X_summary, OUT_DIR / "shap_summary_bar.png")
    shap_global.to_csv(OUT_DIR / "shap_global_importance.csv")

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()

    metrics = {
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": np.nan,  # filled below
        "f1": f1_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
    from sklearn.metrics import average_precision_score

    metrics["pr_auc"] = average_precision_score(y_test, probabilities)

    results = pd.DataFrame(
        {
            "y_true": y_test.reset_index(drop=True),
            "y_pred": predictions,
            "prob": probabilities,
        }
    )
    results["idx"] = np.arange(len(results))

    selections = {
        "TP": results[(results.y_true == 1) & (results.y_pred == 1)].sort_values("prob", ascending=False).iloc[0],
        "FP": results[(results.y_true == 0) & (results.y_pred == 1)].sort_values("prob", ascending=False).iloc[0],
        "FN": results[(results.y_true == 1) & (results.y_pred == 0)].sort_values("prob", ascending=False).iloc[0],
    }

    base_value = get_expected_value(explainer)
    local_text = {}
    local_rows = []
    for label, row in selections.items():
        idx = int(row.idx)
        shap_row = extract_positive_shap(explainer.shap_values(X_test_t.iloc[[idx]]))[0]
        row_features = X_test_t.iloc[idx]
        local_rows.append(
            {
                "case": label,
                "row_index": idx,
                "y_true": int(row.y_true),
                "y_pred": int(row.y_pred),
                "probability": float(row.prob),
            }
        )

        save_force_plot(
            base_value,
            shap_row,
            row_features,
            OUT_DIR / f"force_{label.lower()}.html",
            OUT_DIR / f"force_{label.lower()}.png",
        )

        pos, neg = top_local_drivers(shap_row, feature_names)
        local_text[label] = (
            f"### {label}\n"
            f"- Row index: {idx}\n"
            f"- True label: {int(row.y_true)} | Predicted label: {int(row.y_pred)} | Fraud probability: {float(row.prob):.4f}\n"
            f"- Strongest positive SHAP drivers: {pos.index[0]} ({pos.iloc[0]:.4f}), {pos.index[1]} ({pos.iloc[1]:.4f}), {pos.index[2]} ({pos.iloc[2]:.4f})\n"
            f"- Strongest negative SHAP drivers: {neg.index[0]} ({neg.iloc[0]:.4f}), {neg.index[1]} ({neg.iloc[1]:.4f}), {neg.index[2]} ({neg.iloc[2]:.4f})"
        )

    pd.DataFrame(local_rows).to_csv(OUT_DIR / "local_explanations.csv", index=False)

    report = build_report(
        model_name="fraud_LightGBM",
        metrics=metrics,
        built_in=built_in,
        shap_global=shap_global,
        selection_rows=local_rows,
        local_text=local_text,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")

    print(f"Saved explainability outputs to {OUT_DIR}")
    print(f"Saved report to {REPORT_PATH}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f} | PR-AUC: {metrics['pr_auc']:.4f} | F1: {metrics['f1']:.4f}")


if __name__ == "__main__":
    main()