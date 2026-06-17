from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "student_processed.csv"
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "student-mat.csv"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics" / "model_metrics.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
MODELS_DIR = PROJECT_ROOT / "models"


st.set_page_config(
    page_title="Riesgo academico estudiantil",
    layout="wide",
)


@st.cache_data
def load_data() -> pd.DataFrame | None:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    if RAW_DATA_PATH.exists():
        df = pd.read_csv(RAW_DATA_PATH, sep=";")
        df["riesgo_academico"] = (df["G3"] < 10).astype(int)
        return df
    return None


@st.cache_data
def load_metrics() -> pd.DataFrame | None:
    if METRICS_PATH.exists():
        return pd.read_csv(METRICS_PATH)
    return None


@st.cache_resource
def load_model():
    info_path = MODELS_DIR / "best_model_info.json"
    model_map = {
        "Logistic Regression": "logistic_regression.pkl",
        "Decision Tree": "decision_tree.pkl",
        "Random Forest": "random_forest.pkl",
    }
    selected = "random_forest.pkl"
    selected_label = "Random Forest"
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        selected_label = info.get("best_model", selected_label)
        selected = model_map.get(selected_label, selected)
    path = MODELS_DIR / selected
    if not path.exists():
        return None, selected_label
    return joblib.load(path), selected_label


def safe_image(path: Path, caption: str) -> None:
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"No se encontro `{path.name}`. Ejecuta los scripts del pipeline para generarlo.")


def filtered_data(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filtros")
    result = df.copy()
    for col in ["school", "sex", "studytime", "failures"]:
        if col in result.columns:
            values = sorted(result[col].dropna().unique().tolist())
            selected = st.sidebar.multiselect(col, values, default=values)
            result = result[result[col].isin(selected)]
    return result


def metric_cards(df: pd.DataFrame) -> None:
    risk_rate = df["riesgo_academico"].mean() * 100 if len(df) else 0
    cols = st.columns(4)
    cols[0].metric("Estudiantes", f"{len(df):,}")
    cols[1].metric("Posible riesgo", f"{risk_rate:.1f}%")
    cols[2].metric("Promedio G3", f"{df['G3'].mean():.2f}" if len(df) else "0")
    cols[3].metric("Variables", f"{df.shape[1]}")


def overview_tab(df: pd.DataFrame) -> None:
    metric_cards(df)
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(df, x="G3", nbins=20, title="Distribucion de G3")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        risk_labels = df["riesgo_academico"].map({0: "Sin riesgo", 1: "Posible riesgo"})
        fig = px.histogram(risk_labels, title="Distribucion de riesgo academico")
        st.plotly_chart(fig, use_container_width=True)


def eda_tab(df: pd.DataFrame) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            px.scatter(df, x="absences", y="G3", color="riesgo_academico", title="Ausencias y nota final"),
            use_container_width=True,
        )
        st.plotly_chart(
            px.box(df, x="studytime", y="G3", color="studytime", title="Tiempo de estudio y rendimiento"),
            use_container_width=True,
        )
    with c2:
        risk_by_failures = df.groupby("failures", as_index=False)["riesgo_academico"].mean()
        st.plotly_chart(
            px.bar(
                risk_by_failures,
                x="failures",
                y="riesgo_academico",
                title="Reprobaciones previas y proporcion en posible riesgo",
            ),
            use_container_width=True,
        )
        st.plotly_chart(
            px.box(df, x="school", y="G3", color="sex", title="Rendimiento por escuela y sexo"),
            use_container_width=True,
        )


def evaluation_tab() -> None:
    metrics = load_metrics()
    if metrics is None:
        st.info("No se encontraron metricas. Ejecuta `python src/model_evaluation.py`.")
        return
    st.dataframe(metrics, use_container_width=True)
    best = metrics.sort_values(["f1_risk", "recall_risk"], ascending=False).iloc[0]
    st.success(
        f"Modelo seleccionado: {best['model']}. Se prioriza F1 y recall de la clase 1 "
        "porque el objetivo es detectar estudiantes que podrian requerir apoyo."
    )
    safe_image(FIGURES_DIR / "confusion_matrix_best_model.png", "Matriz de confusion del mejor modelo")


def explainability_tab() -> None:
    safe_image(FIGURES_DIR / "feature_importance.png", "Importancia de variables")
    report_path = PROJECT_ROOT / "outputs" / "reports" / "feature_importance_interpretation.md"
    if report_path.exists():
        st.markdown(report_path.read_text(encoding="utf-8"))
    st.warning("La importancia de variables describe asociaciones aprendidas por el modelo; no implica causalidad directa.")


def prediction_tab(df: pd.DataFrame) -> None:
    model, model_label = load_model()
    if model is None:
        st.info("No se encontro un modelo entrenado. Ejecuta `python src/model_training.py` y luego la evaluacion.")
        return

    metadata_path = MODELS_DIR / "model_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        feature_columns = metadata.get("feature_columns", [])
    else:
        feature_columns = [c for c in df.columns if c not in ["G3", "riesgo_academico"]]

    st.caption(f"Modelo activo: {model_label}")
    with st.form("prediction_form"):
        st.subheader("Datos del estudiante")
        values = {}
        left, right = st.columns(2)
        for i, col in enumerate(feature_columns):
            container = left if i % 2 == 0 else right
            series = df[col] if col in df.columns else pd.Series(dtype="float")
            with container:
                if series.dtype == "object":
                    options = sorted(series.dropna().unique().tolist())
                    default = options.index(series.mode().iloc[0]) if len(options) and not series.mode().empty else 0
                    values[col] = st.selectbox(col, options, index=default)
                else:
                    min_value = float(series.min()) if len(series) else 0.0
                    max_value = float(series.max()) if len(series) else 20.0
                    default_value = float(series.median()) if len(series) else 0.0
                    step = 1.0 if pd.api.types.is_integer_dtype(series) else 0.1
                    values[col] = st.number_input(
                        col,
                        min_value=min_value,
                        max_value=max_value,
                        value=default_value,
                        step=step,
                    )
        submitted = st.form_submit_button("Predecir riesgo")

    if submitted:
        input_df = pd.DataFrame([values], columns=feature_columns)
        pred = int(model.predict(input_df)[0])
        probability = None
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(input_df)[0][1])

        if pred == 1:
            st.error("Riesgo academico alto: indicador preventivo de posible necesidad de apoyo.")
        else:
            st.success("Riesgo academico bajo segun el modelo.")
        if probability is not None:
            st.metric("Probabilidad estimada de posible riesgo", f"{probability:.1%}")
        st.write("Este resultado es un apoyo analitico y no debe reemplazar el criterio docente ni el seguimiento individual.")


def conclusions_tab() -> None:
    st.markdown(
        """
        - Las notas previas G1 y G2 suelen concentrar mucha informacion predictiva cuando se usa el escenario A.
        - Variables como reprobaciones previas, ausencias y habitos academicos pueden asociarse con el indicador de riesgo.
        - El dataset es limitado y no pertenece al contexto boliviano, por lo que debe tratarse como prototipo academico.
        - La herramienta debe usarse como apoyo preventivo, no como sistema definitivo de decision sobre estudiantes.
        """
    )


def main() -> None:
    st.title("Prediccion del Riesgo Academico Estudiantil")
    st.write(
        "Dashboard interactivo basado en el dataset Student Performance de UCI. "
        "El objetivo es describir patrones y estimar un indicador preventivo de posible riesgo academico."
    )
    st.caption("Fuente: UCI Machine Learning Repository - Student Performance")

    df = load_data()
    if df is None:
        st.error("No se encontro el dataset. Coloca `student-mat.csv` en `data/raw/` y ejecuta el pipeline.")
        return

    df_view = filtered_data(df)
    tabs = st.tabs(
        [
            "Vista general",
            "Analisis exploratorio",
            "Evaluacion de modelos",
            "Explicabilidad",
            "Prediccion individual",
            "Conclusiones",
        ]
    )
    with tabs[0]:
        overview_tab(df_view)
    with tabs[1]:
        eda_tab(df_view)
    with tabs[2]:
        evaluation_tab()
    with tabs[3]:
        explainability_tab()
    with tabs[4]:
        prediction_tab(df)
    with tabs[5]:
        conclusions_tab()


if __name__ == "__main__":
    main()
