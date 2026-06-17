from __future__ import annotations

import argparse
import json

import joblib
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from data_preparation import prepare_dataset
from utils import MODELS_DIR, PROJECT_ROOT, ensure_directories


MODEL_SPECS = {
    "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
    "decision_tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
    "random_forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    ),
}


def train_models(scenario: str = "A") -> dict:
    ensure_directories()
    X_train, X_test, y_train, y_test, preprocessor, prepared, summary = prepare_dataset(scenario)
    trained = {}

    for name, estimator in MODEL_SPECS.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        trained[name] = pipeline

        joblib.dump(pipeline, MODELS_DIR / f"{name}.pkl")
        joblib.dump(pipeline, MODELS_DIR / f"scenario_{scenario.lower()}_{name}.pkl")

    joblib.dump(trained["random_forest"].named_steps["preprocessor"], MODELS_DIR / "preprocessor.pkl")

    metadata = {
        "scenario": scenario.upper(),
        "feature_columns": X_train.columns.tolist(),
        "target": "riesgo_academico",
        "model_files": {name: f"models/{name}.pkl" for name in trained},
        "summary": summary,
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Trained {len(trained)} models for scenario {scenario.upper()}.")
    print("Models saved in:", MODELS_DIR)
    return trained


def main() -> None:
    parser = argparse.ArgumentParser(description="Train academic risk models.")
    parser.add_argument("--scenario", choices=["A", "B"], default="A")
    args = parser.parse_args()
    train_models(args.scenario)


if __name__ == "__main__":
    main()
