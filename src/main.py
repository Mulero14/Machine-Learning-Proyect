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
import pandas as pd

from config import RANDOM_STATE, TABLE_DIR, make_output_dirs
from data_prep import CAT_COLS, NUM_COLS, clean_data, load_data, split_data
from clustering import run_segmentation, segment_rates
from supervised import (add_segment_feature, plot_cart_depth_sensitivity, plot_cart_depth_sensitivity, plot_shallow_cart, train_models)
from evaluation import evaluate_models, plot_confusion, plot_curves, run_business_analysis

np.random.seed(RANDOM_STATE)


def main() -> None:
    make_output_dirs()

    print("\n=== 1. Carga y limpieza ===")
    df_raw = load_data()
    df = clean_data(df_raw, keep_duration=False)  # keep_duration=True solo para el experimento E1

    print("\n=== 2. División train/test ===")
    X_train, X_test, y_train, y_test = split_data(df)

    print("\n=== 3. Segmentación (K-Means) ===")
    clusters_train, clusters_test = run_segmentation(X_train, X_test, y_train)
    segment_rates(clusters_train, y_train, clusters_test, y_test)

    print("\n=== 4. Modelos supervisados (GridSearchCV en train) ===")
    models_base = train_models(X_train, y_train, NUM_COLS, CAT_COLS, label="base")

    print("\n=== 5. Evaluación en test ===")
    res_base = evaluate_models(models_base, X_test, y_test, label="base")  
    plot_curves(models_base, X_test, y_test, label="base")
    plot_confusion(models_base, X_test, y_test, label="base")

    run_business_analysis(models_base, X_train, y_train, X_test, y_test, label="base")

    #TODO PERSONA C: experimentos E1 (duration), E2 (segmento como variable) y E3 (sensibilidad CART)


    #Experimento E1 (con vs sin duration)
    print("\n=== 6. Experimento E1: con vs sin 'duration' ===")
    df_e1 = clean_data(df_raw, keep_duration=True)
    X_tr_e1, X_te_e1, y_tr_e1, y_te_e1 = split_data(df_e1)
    models_e1 = train_models(X_tr_e1, y_tr_e1, NUM_COLS + ["duration"], CAT_COLS, label="e1_con_duration")
    res_e1 = evaluate_models(models_e1, X_te_e1, y_te_e1, label="e1_con_duration")

    #Experimento E2 (con vs sin segmento de K-Means)
    print("\n=== 7. Experimento E2: con segmento de K-Means ===")
    X_tr_e2 = add_segment_feature(X_train, clusters_train)
    X_te_e2 = add_segment_feature(X_test, clusters_test)
    models_e2 = train_models(X_tr_e2, y_train, NUM_COLS, CAT_COLS + ["segmento"], label="e2_con_segmento")
    res_e2 = evaluate_models(models_e2, X_te_e2, y_test, label="e2_con_segmento")

    #Tabla comparativa base / E1 / E2
    resumen_exp = pd.concat(
        {
            "base_sin_duration": res_base[["ROC_AUC", "PR_AUC", "F1"]],
            "e1_con_duration": res_e1[["ROC_AUC", "PR_AUC", "F1"]],
            "e2_con_segmento": res_e2[["ROC_AUC", "PR_AUC", "F1"]],
        },
        names=["Experimento", "Modelo"],
    )
    resumen_exp.to_csv(TABLE_DIR / "resumen_experimentos_e1_e2.csv")

    #Experimento E3 y árbol de profundidad 3
    print("\n=== 8. Experimento E3: sensibilidad CART y árbol profundidad 3 ===")
    plot_cart_depth_sensitivity(X_train, y_train, NUM_COLS, CAT_COLS)
    plot_shallow_cart(X_train, y_train, NUM_COLS, CAT_COLS, max_depth=3)


    # TODO (Persona B): umbral con costes, curva de ganancia e interpretación de modelos

    print("\nProceso completado. Resultados en la carpeta outputs/")


if __name__ == "__main__":
    main()
