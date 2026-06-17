from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from data_preparation import prepare_dataset
from utils import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, ensure_directories


def generate_feature_importance(top_n: int = 15) -> pd.DataFrame:
    ensure_directories()
    _, _, _, _, _, _, _ = prepare_dataset("A")
    model_path = MODELS_DIR / "random_forest.pkl"
    if not model_path.exists():
        raise FileNotFoundError("Random Forest model not found. Run python src/model_training.py first.")

    pipeline = joblib.load(model_path)
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()
    importances = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    top = importances.head(top_n).copy()
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=top, y="feature", x="importance", ax=ax, color="#3A7CA5")
    ax.set_title(f"Top {top_n} variables mas relevantes segun Random Forest")
    ax.set_xlabel("Importancia")
    ax.set_ylabel("Variable")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    interpretations = [
        "# Interpretacion de variables",
        "",
        "La importancia de variables indica que atributos el modelo considera utiles para separar estudiantes con y sin posible riesgo academico.",
        "Estos resultados se interpretan como asociaciones dentro del dataset y no implican causalidad directa.",
        "",
        "## Variables mas relevantes",
        "",
    ]
    for _, row in top.head(10).iterrows():
        clean_name = row["feature"].replace("numeric__", "").replace("categorical__", "")
        interpretations.append(
            f"- `{clean_name}` presenta relacion con la prediccion del modelo "
            f"(importancia: {row['importance']:.4f})."
        )

    report_path = REPORTS_DIR / "feature_importance_interpretation.md"
    report_path.write_text("\n".join(interpretations), encoding="utf-8")
    importances.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    print("Feature importance figure saved to:", FIGURES_DIR / "feature_importance.png")
    print("Interpretation saved to:", report_path)
    return importances


def main() -> None:
    print(generate_feature_importance().head(15))


if __name__ == "__main__":
    main()
