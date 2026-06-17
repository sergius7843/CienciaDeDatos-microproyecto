# Prediccion del Riesgo Academico Estudiantil

Microproyecto de Ciencia de Datos en Python para analizar y predecir posible riesgo academico usando el dataset Student Performance de UCI Machine Learning Repository.

## Descripcion

El proyecto construye la variable objetivo `riesgo_academico` a partir de `G3`:

- `1`: estudiante con posible riesgo academico si `G3 < 10`.
- `0`: estudiante sin riesgo academico si `G3 >= 10`.

Incluye preparacion de datos, analisis exploratorio, entrenamiento de modelos, evaluacion, explicabilidad y dashboard interactivo con Streamlit.

## Fuente del dataset

- Dataset: Student Performance
- Fuente: UCI Machine Learning Repository
- Enlace: https://archive.ics.uci.edu/dataset/320/student+performance
- Archivo usado: `student-mat.csv`

## Requisitos

- Python 3.10 o superior recomendado.
- Dataset disponible en `data/raw/student-mat.csv`.
- Dependencias listadas en `requirements.txt`.

## Instalacion

Desde la carpeta del proyecto:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Ejecucion del pipeline

```powershell
.\.venv\Scripts\python.exe src\data_preparation.py
.\.venv\Scripts\python.exe src\eda.py
.\.venv\Scripts\python.exe src\model_training.py
.\.venv\Scripts\python.exe src\model_evaluation.py
.\.venv\Scripts\python.exe src\explainability.py
```

## Dashboard

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

El dashboard incluye:

- Vista general de datos.
- Analisis exploratorio interactivo.
- Comparacion de modelos.
- Explicabilidad con importancia de variables.
- Prediccion individual.
- Conclusiones y limitaciones.

## Estructura del proyecto

```text
student_performance_project/
|-- data/
|   |-- raw/
|   |   |-- student-mat.csv
|   |-- processed/
|       |-- student_processed.csv
|-- notebooks/
|   |-- exploracion_inicial.ipynb
|-- src/
|   |-- data_preparation.py
|   |-- eda.py
|   |-- model_training.py
|   |-- model_evaluation.py
|   |-- explainability.py
|   |-- utils.py
|-- models/
|-- outputs/
|   |-- figures/
|   |-- metrics/
|   |-- reports/
|-- app.py
|-- requirements.txt
|-- README.md
|-- DOCUMENTACION_PROYECTO.md
```

## Nota etica

Este proyecto es un prototipo academico. Sus predicciones son indicadores preventivos y no deben usarse como unica base para decisiones reales sobre estudiantes.
