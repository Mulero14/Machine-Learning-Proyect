# Proyecto de Machine Learning: predicción de contratación en campañas de telemarketing bancario

Dataset: **Bank Marketing** (UCI Machine Learning Repository, `bank-additional-full.csv`),
Moro, Cortez y Rita (2014).

Objetivo: segmentar a los clientes (K-Means) y predecir, **antes de llamar**, qué clientes
contratarán un depósito a plazo (Regresión Logística, CART y Random Forest).

## Qué hace `src/main.py`

1. Carga y limpia los datos (sin `duration`, que es fuga de información).
2. Divide en train (80 %) y test (20 %) estratificado, antes de ajustar nada.
3. Segmenta a los clientes con K-Means (solo con train).
4. Ajusta Dummy, Regresión Logística, CART y Random Forest con GridSearchCV (solo con train).
5. Evalúa en test: ROC-AUC, PR-AUC, precisión, recall y F1.
6. Análisis de negocio: umbral con costes, curva de ganancia e interpretación de los modelos.
7. Experimentos: E1 (con `duration`), E2 (con el segmento como variable) y E3 (profundidad del CART).

## Cómo ejecutar

Requisitos: Python 3.10 o superior.

```bash
# 1. Crear y activar un entorno virtual (opcional pero recomendado)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Instalar dependencias
python -m pip install -r requirements.txt

# 3. Ejecutar el proyecto completo (tarda entre 5 y 15 minutos según el ordenador)
python src/main.py

# 4. (Opcional) Abrir el análisis exploratorio en VS Code o Jupyter
#    notebooks/01_eda.ipynb  ->  "Run All"
```

Todos los gráficos y tablas se generan en `outputs/`. La semilla aleatoria está fijada
(`RANDOM_STATE = 42` en `src/config.py`), por lo que los resultados son reproducibles.

## Estructura del proyecto

```
data/
  bank-additional-full.csv   Dataset original
notebooks/
  01_eda.ipynb               Análisis exploratorio de datos
src/
  config.py                  Semilla, rutas y parámetros comunes
  data_prep.py               Carga, limpieza, división train/test y preprocesado
  clustering.py              Segmentación de clientes (K-Means + PCA)
  supervised.py              Modelos supervisados y ajuste de hiperparámetros (GridSearchCV)
  evaluation.py              Métricas, curvas y matrices de confusión en test
  main.py                    Ejecuta todo el proyecto en orden (incluye los experimentos E1, E2 y E3)
outputs/                     Se crea al ejecutar main.py (no se sube a Git)
  figures/                   Gráficos generados
  tables/                    Tablas de resultados (CSV)
report/
  memoria.pdf                Memoria técnica
```

## Librerías principales

- `pandas`, `numpy`: manipulación de datos
- `scikit-learn`: preprocesado, modelos, validación cruzada y métricas
- `scipy`: test chi-cuadrado de los segmentos
- `matplotlib`, `seaborn`: gráficos
- `jupyter`, `ipykernel`: notebook de análisis exploratorio
