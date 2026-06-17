from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from utils import FIGURES_DIR, PROCESSED_DATA_PATH, add_target, ensure_directories, load_raw_data


sns.set_theme(style="whitegrid", palette="Set2")


def _save(fig, filename: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def load_analysis_data() -> pd.DataFrame:
    if PROCESSED_DATA_PATH.exists():
        return pd.read_csv(PROCESSED_DATA_PATH)
    return add_target(load_raw_data())


def generate_eda_outputs() -> dict:
    ensure_directories()
    df = load_analysis_data()

    summary = {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "description": df.describe(include="all").to_string(),
        "risk_distribution": df["riesgo_academico"].value_counts().to_dict(),
    }

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["G3"], bins=20, kde=True, ax=ax, color="#3A7CA5")
    ax.set_title("Distribucion de la nota final G3")
    ax.set_xlabel("G3")
    ax.set_ylabel("Cantidad de estudiantes")
    _save(fig, "distribucion_g3.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(data=df, x="riesgo_academico", ax=ax, palette=["#4C956C", "#D95D39"])
    ax.set_title("Distribucion del riesgo academico")
    ax.set_xlabel("Riesgo academico (0 = bajo, 1 = posible riesgo)")
    ax.set_ylabel("Cantidad")
    _save(fig, "distribucion_riesgo.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="studytime", y="G3", ax=ax, color="#A1C181")
    ax.set_title("Relacion entre tiempo de estudio y G3")
    ax.set_xlabel("Tiempo de estudio")
    ax.set_ylabel("G3")
    _save(fig, "studytime_vs_g3.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    risk_by_failures = df.groupby("failures", as_index=False)["riesgo_academico"].mean()
    sns.barplot(data=risk_by_failures, x="failures", y="riesgo_academico", ax=ax, color="#D95D39")
    ax.set_title("Relacion entre reprobaciones previas y riesgo academico")
    ax.set_xlabel("Reprobaciones previas")
    ax.set_ylabel("Proporcion en posible riesgo")
    _save(fig, "failures_vs_riesgo.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df, x="absences", y="G3", hue="riesgo_academico", ax=ax, palette=["#4C956C", "#D95D39"])
    ax.set_title("Relacion entre ausencias y G3")
    ax.set_xlabel("Ausencias")
    ax.set_ylabel("G3")
    _save(fig, "absences_vs_g3.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(data=df, x="sex", y="G3", ax=ax, palette="Set2")
    ax.set_title("Comparacion de rendimiento por sexo")
    ax.set_xlabel("Sexo")
    ax.set_ylabel("G3")
    _save(fig, "rendimiento_por_sexo.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(data=df, x="school", y="G3", ax=ax, palette="Set2")
    ax.set_title("Comparacion de rendimiento por escuela")
    ax.set_xlabel("Escuela")
    ax.set_ylabel("G3")
    _save(fig, "rendimiento_por_escuela.png")

    numeric_df = df.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(numeric_df.corr(), cmap="vlag", center=0, ax=ax)
    ax.set_title("Matriz de correlacion de variables numericas")
    _save(fig, "matriz_correlacion.png")

    return summary


def main() -> None:
    summary = generate_eda_outputs()
    print("EDA figures saved to:", FIGURES_DIR)
    print("Dataset shape:", summary["shape"])
    print("Risk distribution:", summary["risk_distribution"])


if __name__ == "__main__":
    main()
