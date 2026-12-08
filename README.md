# Proyecto de Machine Learning: predicción de contratación en campañas de telemarketing bancario

Dataset: **Bank Marketing** (UCI Machine Learning Repository, `bank-additional-full.csv`),
Moro, Cortez y Rita (2014).

Objetivo: segmentar a los clientes (K-Means) y predecir, **antes de llamar**, qué clientes
contratarán un depósito a plazo (Regresión Logística, CART y Random Forest).

## Cómo ejecutar

Requisitos: Python 3.10 o superior.

```bash
# 1. Crear y activar un entorno virtual (opcional pero recomendado)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Instalar dependencias
python -m pip install -r requirements.txt

# 3. Ejecutar el proyecto completo (tarda unos minutos)
python src/main.py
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
  main.py                    Ejecuta todo el proyecto en orden
outputs/
  figures/                   Gráficos generados
  tables/                    Tablas de resultados (CSV)
report/
  memoria.pdf                Memoria técnica
```

## Librerías principales

- `pandas`, `numpy`: manipulación de datos
- `scikit-learn`: preprocesado, modelos, validación cruzada y métricas
- `matplotlib`, `seaborn`: gráficos
- `jupyter`, `ipykernel`: notebook de análisis exploratorio
