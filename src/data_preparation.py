from __future__ import annotations

import argparse

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils import (
    PROCESSED_DATA_PATH,
    add_target,
    ensure_directories,
    feature_type_lists,
    load_raw_data,
    split_features_target,
    validate_expected_columns,
)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features, categorical_features = feature_type_lists(X)
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([("scaler", StandardScaler())]), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ],
        remainder="drop",
    )


def prepare_dataset(scenario: str = "A"):
    ensure_directories()
    df = load_raw_data()
    validate_expected_columns(df)

    nulls = df.isna().sum().sum()
    duplicates = df.duplicated().sum()

    prepared = add_target(df)
    prepared.to_csv(PROCESSED_DATA_PATH, index=False)

    X, y = split_features_target(prepared, scenario=scenario)
    preprocessor = build_preprocessor(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    summary = {
        "rows": len(df),
        "columns": len(df.columns),
        "null_values": int(nulls),
        "duplicates": int(duplicates),
        "target_rate": float(y.mean()),
        "scenario": scenario.upper(),
    }
    return X_train, X_test, y_train, y_test, preprocessor, prepared, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Student Performance data.")
    parser.add_argument("--scenario", choices=["A", "B"], default="A")
    args = parser.parse_args()

    _, _, _, _, _, _, summary = prepare_dataset(args.scenario)
    print("Processed dataset saved to:", PROCESSED_DATA_PATH)
    print("Preparation summary:", summary)


if __name__ == "__main__":
    main()
