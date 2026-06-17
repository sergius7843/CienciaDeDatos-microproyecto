# Prediccion del Riesgo Academico Estudiantil mediante Ciencia de Datos

## 1. Introduccion

El rendimiento academico estudiantil es un fenomeno relevante para instituciones educativas, docentes, familias y estudiantes. Detectar tempranamente estudiantes que podrian requerir apoyo permite orientar recursos pedagogicos, tutorias y seguimiento personalizado. Este proyecto desarrolla un prototipo academico de Ciencia de Datos para describir, explicar y predecir un indicador de posible riesgo academico a partir del dataset Student Performance.

El enfoque evita conclusiones deterministas. El modelo no afirma que un estudiante vaya a fracasar; solo estima una probabilidad asociada a bajo rendimiento final dentro de los patrones observados en el dataset.

## 2. Planteamiento del problema

La problematica abordada es la identificacion temprana de estudiantes con posible riesgo academico a partir de variables escolares, familiares, sociales y personales. En contextos reales, las instituciones pueden beneficiarse de herramientas analiticas que ayuden a priorizar acompanamiento, siempre que se usen de forma responsable y complementaria al criterio docente.

En este proyecto, el riesgo academico se define de forma operacional:

- `riesgo_academico = 1` si `G3 < 10`.
- `riesgo_academico = 0` si `G3 >= 10`.

## 3. Objetivo general

Desarrollar una solucion basada en Ciencia de Datos para analizar y predecir el riesgo academico estudiantil mediante tecnicas de analisis exploratorio, modelado predictivo y visualizacion interactiva.

## 4. Objetivos especificos

- Obtener y comprender el dataset Student Performance.
- Preparar los datos para analisis y modelado.
- Realizar analisis exploratorio de datos.
- Entrenar modelos predictivos de clasificacion.
- Evaluar el desempeno de los modelos.
- Interpretar las variables mas relevantes para el modelo.
- Desarrollar un dashboard interactivo para comunicar resultados.

## 5. Fuente de datos

El dataset utilizado es Student Performance, publicado en UCI Machine Learning Repository.

- Nombre: Student Performance
- Fuente: UCI Machine Learning Repository
- Enlace: https://archive.ics.uci.edu/dataset/320/student+performance
- Archivo principal: `student-mat.csv`
- Separador: punto y coma (`;`)
- Registros usados: 395 estudiantes
- Variables originales: 33

El dataset contiene informacion academica, familiar, social y personal de estudiantes, ademas de tres calificaciones: `G1`, `G2` y `G3`.

Limitaciones principales:

- No corresponde al contexto boliviano.
- Su tamano es reducido.
- Algunas variables son sensibles y requieren manejo etico.
- El dataset es observacional, por lo que no permite afirmar causalidad directa.

## 6. Metodologia CRISP-DM

### 6.1 Comprension del negocio

Se definio la necesidad de identificar estudiantes con posible riesgo academico para apoyar acciones preventivas. La solucion se plantea como prototipo academico de apoyo analitico, no como herramienta definitiva de decision.

### 6.2 Comprension de los datos

Se revisaron dimensiones, tipos de variables, valores nulos, duplicados y distribuciones. El dataset contiene variables categoricas y numericas relacionadas con escuela, sexo, contexto familiar, tiempo de estudio, ausencias, reprobaciones anteriores y notas.

### 6.3 Preparacion de los datos

La preparacion se implemento en `src/data_preparation.py`. Incluye:

- Carga desde `data/raw/student-mat.csv`.
- Validacion de columnas esperadas.
- Revision de nulos y duplicados.
- Creacion de `riesgo_academico`.
- Separacion de variables predictoras y objetivo.
- Escenario A: usa `G1` y `G2`, excluye `G3`.
- Escenario B: preparado para excluir `G1`, `G2` y `G3`.
- OneHotEncoder para variables categoricas.
- StandardScaler para variables numericas.
- Division train/test con `test_size=0.2`, `random_state=42` y `stratify=y`.

El dataset procesado se guarda en `data/processed/student_processed.csv`.

### 6.4 Analisis Exploratorio de Datos

El EDA se implemento en `src/eda.py` y en el notebook `notebooks/exploracion_inicial.ipynb`. Se generaron graficos de distribucion, comparaciones por grupos y matriz de correlacion.

### 6.5 Construccion del Modelo Predictivo

Se entrenaron tres modelos con Scikit-learn:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

Los modelos se guardaron en la carpeta `models/` como archivos `.pkl`.

### 6.6 Evaluacion del Modelo

La evaluacion se implemento en `src/model_evaluation.py`. Se calcularon accuracy, precision, recall, F1-score, matriz de confusion, classification report y ROC-AUC. Se priorizo la clase `1`, porque representa estudiantes con posible riesgo academico.

### 6.7 Interpretacion y Explicabilidad

La explicabilidad se implemento en `src/explainability.py`. Se calculo importancia de variables con Random Forest y se genero la figura `outputs/figures/feature_importance.png`. La interpretacion usa lenguaje asociativo y no causal.

### 6.8 Dashboard Interactivo

El dashboard se desarrollo en `app.py` con Streamlit. Permite explorar datos, revisar modelos, ver explicabilidad y realizar predicciones individuales.

## 7. Desarrollo del software

La estructura del proyecto separa datos, notebooks, codigo fuente, modelos y salidas. Los modulos principales son:

- `src/utils.py`: rutas, validaciones y funciones compartidas.
- `src/data_preparation.py`: preparacion y particion de datos.
- `src/eda.py`: generacion de graficos exploratorios.
- `src/model_training.py`: entrenamiento y guardado de modelos.
- `src/model_evaluation.py`: metricas y reporte de evaluacion.
- `src/explainability.py`: importancia de variables e interpretacion.
- `app.py`: dashboard interactivo.

El flujo recomendado es:

```powershell
.\.venv\Scripts\python.exe src\data_preparation.py
.\.venv\Scripts\python.exe src\eda.py
.\.venv\Scripts\python.exe src\model_training.py
.\.venv\Scripts\python.exe src\model_evaluation.py
.\.venv\Scripts\python.exe src\explainability.py
.\.venv\Scripts\streamlit.exe run app.py
```

## 8. Resultados del analisis exploratorio

El dataset procesado contiene 395 estudiantes. La variable objetivo quedo distribuida asi:

- Sin riesgo academico: 265 estudiantes.
- Posible riesgo academico: 130 estudiantes.
- Proporcion de posible riesgo: 32.9%.

Hallazgos principales:

- La nota final `G3` concentra valores en el rango medio, con presencia de estudiantes bajo el umbral de 10.
- `G1` y `G2` se relacionan fuertemente con `G3`, lo cual es esperable al tratarse de calificaciones previas.
- Las reprobaciones previas (`failures`) presentan relacion con mayor proporcion de posible riesgo.
- Las ausencias (`absences`) muestran variabilidad y pueden asociarse con diferencias en rendimiento, aunque no deben interpretarse como causa directa.
- Las comparaciones por sexo y escuela ayudan a observar diferencias de distribucion, pero no deben usarse para conclusiones discriminatorias.

## 9. Modelos predictivos implementados

### Logistic Regression

Modelo lineal interpretable y adecuado como linea base. Se uso `class_weight="balanced"` para considerar el desbalance entre clases.

### Decision Tree

Modelo basado en reglas, util para capturar relaciones no lineales simples. Se limito su profundidad para reducir sobreajuste.

### Random Forest

Modelo de ensamble que combina multiples arboles de decision. Fue el modelo seleccionado por su mejor F1-score en la clase de riesgo.

## 10. Evaluacion de resultados

Metricas obtenidas en el conjunto de prueba:

| Modelo | Accuracy | Precision riesgo | Recall riesgo | F1 riesgo | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.911 | 0.852 | 0.885 | 0.868 | 0.963 |
| Logistic Regression | 0.886 | 0.815 | 0.846 | 0.830 | 0.975 |
| Decision Tree | 0.873 | 0.786 | 0.846 | 0.815 | 0.878 |

El modelo seleccionado automaticamente fue Random Forest, porque obtuvo el mayor F1-score para la clase `1`. En este problema, el recall de la clase de riesgo tambien es importante, ya que interesa identificar estudiantes que podrian requerir apoyo.

## 11. Interpretacion del modelo

Segun la importancia de variables del Random Forest, las variables mas relevantes fueron principalmente:

- `G2`
- `G1`
- `absences`
- `failures`
- `goout`
- `age`
- `Walc`
- `famrel`
- `health`
- `Fedu`

Estas variables se asocian con la prediccion del modelo dentro del dataset. No se debe afirmar que causan bajo rendimiento. La importancia de variables representa utilidad predictiva, no causalidad directa.

## 12. Dashboard interactivo

El dashboard contiene:

- Portada e introduccion del proyecto.
- Vista general con total de estudiantes, proporcion de riesgo, promedio de `G3` y cantidad de variables.
- Analisis exploratorio con filtros por `school`, `sex`, `studytime` y `failures`.
- Evaluacion de modelos con tabla comparativa y matriz de confusion.
- Explicabilidad con importancia de variables.
- Formulario de prediccion individual.
- Conclusiones, limitaciones y recomendaciones de uso.

## 13. Limitaciones

- El dataset no pertenece al contexto boliviano.
- El numero de registros es limitado.
- Algunas variables pueden ser sensibles y deben tratarse con cuidado.
- El modelo no debe usarse para decisiones academicas reales sin validacion local.
- Correlacion e importancia de variables no implican causalidad.
- El escenario A usa notas previas (`G1`, `G2`), por lo que es menos temprano que el escenario B.

## 14. Conclusiones

El proyecto demuestra que es posible construir un prototipo de Ciencia de Datos para analizar rendimiento academico y estimar posible riesgo estudiantil. Random Forest fue el modelo con mejor F1-score para la clase de riesgo en este experimento. La explicabilidad muestra que las notas previas tienen gran peso cuando estan disponibles, mientras que variables como ausencias y reprobaciones previas tambien aportan informacion predictiva.

El dashboard permite comunicar resultados de forma accesible y realizar predicciones individuales como indicadores preventivos. Sin embargo, los resultados deben interpretarse con prudencia y en conjunto con evaluacion pedagogica real.

## 15. Recomendaciones

- Validar el enfoque con datos locales y actualizados.
- Ampliar el dataset con mas periodos, instituciones y contextos.
- Incorporar seguimiento temporal para detectar cambios en el rendimiento.
- Evaluar el escenario B para predicciones mas tempranas sin notas parciales.
- Usar el modelo como apoyo al criterio docente, no como sustituto.
- Revisar sesgos potenciales antes de cualquier uso institucional.
