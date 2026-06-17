from __future__ import annotations

import argparse
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data_preparation import prepare_dataset
from utils import EVALUATION_REPORT_PATH, FIGURES_DIR, METRICS_PATH, MODELS_DIR, ensure_directories


MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
}


def _load_models() -> dict:
    models = {}
    missing = []
    for label, filename in MODEL_FILES.items():
        path = MODELS_DIR / filename
        if path.exists():
            models[label] = joblib.load(path)
        else:
            missing.append(str(path))
    if missing:
        raise FileNotFoundError("Missing trained models. Run python src/model_training.py first.")
    return models


def evaluate_models(scenario: str = "A") -> pd.DataFrame:
    ensure_directories()
    _, X_test, _, y_test, _, _, _ = prepare_dataset(scenario)
    models = _load_models()
    rows = []
    reports = {}

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None

        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision_risk": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
                "recall_risk": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
                "f1_risk": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
                "roc_auc": roc_auc,
            }
        )
        reports[name] = classification_report(y_test, y_pred, zero_division=0)

    metrics = pd.DataFrame(rows).sort_values(["f1_risk", "recall_risk"], ascending=False)
    metrics.to_csv(METRICS_PATH, index=False)

    best_name = metrics.iloc[0]["model"]
    best_model = models[best_name]
    best_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, best_pred)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_title(f"Matriz de confusion - {best_name}")
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Valor real")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_best_model.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    best_info = {
        "best_model": best_name,
        "selection_criterion": "Highest F1-score for class 1, using recall as tie-breaker.",
        "scenario": scenario.upper(),
    }
    with open(MODELS_DIR / "best_model_info.json", "w", encoding="utf-8") as f:
        json.dump(best_info, f, indent=2, ensure_ascii=False)

    report_lines = [
        "# Model Evaluation Report",
        "",
        "The academic-risk class is `1`. For this reason, recall and F1-score for class 1 are emphasized.",
        "",
        "## Comparative Metrics",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Selected Model",
        "",
        f"The selected model is **{best_name}** because it obtained the strongest F1-score for the risk class.",
        "This criterion balances correct identification of students who may require support with false positives.",
        "",
        "## Classification Reports",
        "",
    ]
    for name, report in reports.items():
        report_lines.extend([f"### {name}", "", "```text", report, "```", ""])

    EVALUATION_REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    print("Metrics saved to:", METRICS_PATH)
    print("Evaluation report saved to:", EVALUATION_REPORT_PATH)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained models.")
    parser.add_argument("--scenario", choices=["A", "B"], default="A")
    args = parser.parse_args()
    print(evaluate_models(args.scenario))


if __name__ == "__main__":
    main()
