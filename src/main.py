"""
Ejecuta el proyecto completo de principio a fin:
  1. Carga y limpieza de datos.
  2. División train/test (antes de ajustar nada).
  3. Segmentación de clientes con K-Means (ajustada solo con train).
  4. Entrenamiento de modelos supervisados con GridSearchCV (solo train).
  5. Evaluación final en test.

Uso (desde la carpeta raíz del proyecto):
    python src/main.py
"""

import numpy as np

from config import RANDOM_STATE, make_output_dirs
from data_prep import CAT_COLS, NUM_COLS, clean_data, load_data, split_data
from clustering import run_segmentation
from supervised import train_models
from evaluation import evaluate_models, plot_confusion, plot_curves

np.random.seed(RANDOM_STATE)


def main() -> None:
    make_output_dirs()

    print("\n=== 1. Carga y limpieza ===")
    df = clean_data(load_data())

    print("\n=== 2. División train/test ===")
    X_train, X_test, y_train, y_test = split_data(df)

    print("\n=== 3. Segmentación (K-Means) ===")
    clusters_train, clusters_test = run_segmentation(X_train, X_test, y_train)

    print("\n=== 4. Modelos supervisados (GridSearchCV en train) ===")
    models = train_models(X_train, y_train, NUM_COLS, CAT_COLS, label="base")

    print("\n=== 5. Evaluación en test ===")
    evaluate_models(models, X_test, y_test, label="base")
    plot_curves(models, X_test, y_test, label="base")
    plot_confusion(models, X_test, y_test, label="base")

    # TODO (Persona C): experimentos E1 (duration), E2 (segmento como variable) y E3 (sensibilidad CART)
    # TODO (Persona B): umbral con costes, curva de ganancia e interpretación de modelos

    print("\nProceso completado. Resultados en la carpeta outputs/")


if __name__ == "__main__":
    main()
