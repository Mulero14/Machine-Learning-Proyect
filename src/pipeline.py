"""
Pipeline de Machine Learning para Bank Marketing:
1. Carga, limpieza y exploración inicial de datos.
2. Segmentación no supervisada (Estandarización + PCA + K-Means).
3. Modelado supervisado para predecir la contratación ('y'), comparando
   usar o no la variable de segmento (clúster) y evaluando con validación cruzada/test.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from requests import head
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    classification_report,
    roc_auc_score,
    f1_score,
    ConfusionMatrixDisplay,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# Semilla global para reproducibilidad
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def load_bank_data(csv_path: Path) -> pd.DataFrame:
    """Carga el CSV del dataset Bank Marketing (habitualmente delimitado por ';')."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo en '{csv_path}'. "
            "Coloca el CSV de Bank Marketing en la carpeta data/ o ajusta la ruta."
        )
    df = pd.read_csv(csv_path, sep=";")
    df.columns = [c.strip() for c in df.columns]
    return df



def clean_and_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Limpieza básica, tratamiento de 'unknown' y codificación de la variable objetivo."""
    df = df.copy()
    before_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Filas iniciales: {before_rows} | Tras eliminar duplicados: {len(df)}")

    # En Bank Marketing, 'pdays == 999' indica que el cliente no fue contactado previamente.
    # Crear un indicador binario evita distorsionar distancias en K-Means y PCA.
    if "pdays" in df.columns:
        df["was_previously_contacted"] = (df["pdays"] != 999).astype(int)
        df["pdays_clean"] = np.where(df["pdays"] == 999, np.nan, df["pdays"])
        df = df.drop(columns=["pdays"])

    # Nota metodológica: en UCI Bank Marketing, 'duration' (duración de la última llamada)
    # solo se conoce tras terminar la llamada, por lo que en un escenario realista
    # previo a llamar sería fuga de información si se usa para decidir a quién llamar.
    # Aquí la conservamos opcionalmente o podemos excluirla según el enfoque del informe:
    # df = df.drop(columns=["duration"])

    # Variable objetivo binaria: 'yes' -> 1, 'no' -> 0
    if "y" not in df.columns:
        raise ValueError("No se encuentra la columna objetivo 'y'.")
    df["target"] = df["y"].map({"yes": 1, "no": 0})
    if df["target"].isna().any():
        raise ValueError("La columna 'y' contiene valores distintos de 'yes'/'no'.")

    df = df.drop(columns=["y"])
    return df


def run_segmentation(df: pd.DataFrame, out_dir: Path) -> tuple[pd.Series, PCA, KMeans, StandardScaler, list[str]]:
    """
    Aplica PCA y K-Means sobre las variables numéricas del perfil/campaña
    para descubrir segmentos de clientes y evaluar el número de clústeres (k).
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c != "target"]

    # Imputación simple de numéricos (ej. pdays_clean si existe) + escalado obligatorio
    num_imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_num = scaler.fit_transform(num_imputer.fit_transform(df[num_cols]))

    # PCA completo para analizar varianza explicada acumulada
    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(X_num)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)

    # Gráfico de varianza explicada por PCA
    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, len(cum_var) + 1), cum_var, marker="o")
    plt.axhline(0.80, linestyle="--", color="gray", label="80% varianza")
    plt.xlabel("Número de componentes principales")
    plt.ylabel("Varianza explicada acumulada")
    plt.title("PCA - Varianza explicada acumulada (variables numéricas)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "pca_varianza_acumulada.png", dpi=150)
    plt.close()

    # Selección de k en K-Means mediante inercia y silhouette (en submuestra si N es grande)
    n_samples = len(X_num)
    if n_samples > 10000:
        rng = np.random.default_rng(RANDOM_STATE)
        sample_idx = rng.choice(n_samples, size=10000, replace=False)
        X_sil = X_num[sample_idx]
    else:
        X_sil = X_num

    inertias = []
    silhouettes = []
    k_values = range(2, 7)

    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels_all = km.fit_predict(X_num)
        inertias.append(km.inertia_)
        labels_sil = km.predict(X_sil)
        silhouettes.append(silhouette_score(X_sil, labels_sil))

    best_k = list(k_values)[int(np.argmax(silhouettes))]
    print(f"\nEvaluación K-Means (k=2..6) | Mejor k por Silhouette: {best_k}")
    for k, iner, sil in zip(k_values, inertias, silhouettes):
        print(f"  k={k}: inercia={iner:,.1f} | silhouette={sil:.4f}")

    # Gráfico codo y silhouette
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(list(k_values), inertias, marker="o")
    axes[0].set_title("Método del Codo (Inercia)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inercia")

    axes[1].plot(list(k_values), silhouettes, marker="o")
    axes[1].set_title("Coeficiente de Silhouette")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette")
    plt.tight_layout()
    plt.savefig(out_dir / "kmeans_seleccion_k.png", dpi=150)
    plt.close()

    # Modelo final de K-Means con best_k y proyección 2D con PCA para visualizar
    kmeans_final = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE)
    clusters = pd.Series(kmeans_final.fit_predict(X_num), index=df.index, name="cluster")

    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    coords_2d = pca_2d.fit_transform(X_num)

    plt.figure(figsize=(7.5, 5.5))
    sns.scatterplot(
        x=coords_2d[:, 0],
        y=coords_2d[:, 1],
        hue=clusters.astype(str),
        alpha=0.45,
        s=15,
    )
    plt.title(f"Segmentación K-Means (k={best_k}) proyectada en 2D con PCA")
    plt.xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]*100:.1f}% var.)")
    plt.ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]*100:.1f}% var.)")
    plt.legend(title="Clúster")
    plt.tight_layout()
    plt.savefig(out_dir / "pca_kmeans_2d.png", dpi=150)
    plt.close()

    # Resumen descriptivo de cada clúster y tasa de conversión ('target')
    df_temp = df[num_cols].copy()
    df_temp["cluster"] = clusters
    df_temp["target"] = df["target"]
    summary = df_temp.groupby("cluster").agg(["count", "mean"])
    print("\nTasa de contratación ('target' media) por clúster:")
    print(df_temp.groupby("cluster")["target"].agg(["count", "mean"]))
    summary.to_csv(out_dir / "resumen_clusters.csv")

    return clusters, pca_2d, kmeans_final, scaler, num_cols


def build_classifier_pipeline(X: pd.DataFrame, model) -> Pipeline:
    """Construye un preprocesador sin fuga de datos + clasificador."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", cat_transformer, cat_cols),
        ]
    )

    return Pipeline(steps=[("prep", preprocessor), ("clf", model)])


def run_supervised_prediction(df: pd.DataFrame, clusters: pd.Series, out_dir: Path) -> None:
    """
    Entrena y compara modelos supervisados (Regresión Logística y Random Forest)
    en un conjunto de test estratificado, evaluando también si añadir 'cluster' aporta mejora.
    """
    y = df["target"]
    X_base = df.drop(columns=["target"])
    X_with_cluster = X_base.copy()
    X_with_cluster["cluster"] = clusters.astype(str)

    # División estratificada train/test (80/20)
    idx_train, idx_test = train_test_split(
        df.index, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    datasets = {
        "Sin clúster": (X_base.loc[idx_train], X_base.loc[idx_test]),
        "Con clúster": (X_with_cluster.loc[idx_train], X_with_cluster.loc[idx_test]),
    }

    models = {
        "LogReg": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []

    for feat_label, (X_tr, X_te) in datasets.items():
        y_tr, y_te = y.loc[idx_train], y.loc[idx_test]

        for model_name, clf in models.items():
            pipe = build_classifier_pipeline(X_tr, clf)

            # Validación cruzada en entrenamiento
            cv_scores = cross_validate(
                pipe,
                X_tr,
                y_tr,
                cv=cv,
                scoring=["roc_auc", "f1"],
                n_jobs=-1,
            )

            # Ajuste final en train y evaluación en test
            pipe.fit(X_tr, y_tr)
            y_pred = pipe.predict(X_te)
            y_proba = pipe.predict_proba(X_te)[:, 1]

            test_auc = roc_auc_score(y_te, y_proba)
            test_f1 = f1_score(y_te, y_pred)

            results.append(
                {
                    "Features": feat_label,
                    "Modelo": model_name,
                    "CV_ROC_AUC_mean": cv_scores["test_roc_auc"].mean(),
                    "CV_F1_mean": cv_scores["test_f1"].mean(),
                    "Test_ROC_AUC": test_auc,
                    "Test_F1": test_f1,
                }
            )

            print(f"\n--- {model_name} ({feat_label}) ---")
            print(f"Test ROC-AUC: {test_auc:.4f} | Test F1: {test_f1:.4f}")
            print(classification_report(y_te, y_pred, digits=4))

            # Guardar matriz de confusión del Random Forest con clúster como ejemplo
            if model_name == "RandomForest" and feat_label == "Con clúster":
                disp = ConfusionMatrixDisplay.from_predictions(y_te, y_pred)
                disp.ax_.set_title("Matriz de Confusión - Random Forest (Con clúster)")
                plt.tight_layout()
                plt.savefig(out_dir / "confusion_matrix_rf.png", dpi=150)
                plt.close()

    results_df = pd.DataFrame(results)
    print("\n=== Resumen comparativo de modelos ===")
    print(results_df.to_string(index=False))
    results_df.to_csv(out_dir / "comparacion_modelos.csv", index=False)


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "data" / "bank-additional-full.csv"
    out_dir = base_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_bank_data(data_path)
    df_clean = clean_and_prepare(df_raw)
    clusters, *_ = run_segmentation(df_clean, out_dir)
    run_supervised_prediction(df_clean, clusters, out_dir)
    print(f"\nProceso completado. Resultados y gráficos guardados en: {out_dir}")


if __name__ == "__main__":
    main()

    