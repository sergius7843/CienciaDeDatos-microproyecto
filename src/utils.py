from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

RAW_DATA_PATH = DATA_RAW / "student-mat.csv"
PROCESSED_DATA_PATH = DATA_PROCESSED / "student_processed.csv"
METRICS_PATH = METRICS_DIR / "model_metrics.csv"
EVALUATION_REPORT_PATH = REPORTS_DIR / "model_evaluation_report.md"

EXPECTED_COLUMNS = [
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "traveltime",
    "studytime",
    "failures",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
    "G1",
    "G2",
    "G3",
]


def ensure_directories() -> None:
    """Create the project folders used by the pipeline."""
    for path in [
        DATA_RAW,
        DATA_PROCESSED,
        MODELS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        REPORTS_DIR,
        PROJECT_ROOT / "notebooks",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            "Dataset not found. Place student-mat.csv in data/raw/student-mat.csv "
            "or run the download step described in README.md."
        )
    return pd.read_csv(path, sep=";")


def validate_expected_columns(df: pd.DataFrame, expected: Iterable[str] = EXPECTED_COLUMNS) -> None:
    missing = sorted(set(expected) - set(df.columns))
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    validate_expected_columns(df)
    prepared = df.copy()
    prepared["riesgo_academico"] = (prepared["G3"] < 10).astype(int)
    return prepared


def split_features_target(df: pd.DataFrame, scenario: str = "A") -> tuple[pd.DataFrame, pd.Series]:
    if "riesgo_academico" not in df.columns:
        df = add_target(df)

    scenario = scenario.upper()
    if scenario == "A":
        drop_cols = ["G3", "riesgo_academico"]
    elif scenario == "B":
        drop_cols = ["G1", "G2", "G3", "riesgo_academico"]
    else:
        raise ValueError("scenario must be 'A' or 'B'")

    X = df.drop(columns=drop_cols)
    y = df["riesgo_academico"]
    return X, y


def feature_type_lists(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [col for col in X.columns if col not in categorical]
    return numeric, categorical
