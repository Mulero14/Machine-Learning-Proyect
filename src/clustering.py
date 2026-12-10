"""
Segmentación no supervisada de clientes: preprocesado + K-Means, visualización con PCA.

Decisiones:
  - K-Means se ajusta SOLO con los datos de entrenamiento; a los clientes de test se les
    asigna segmento con .predict(). Así el segmento puede usarse como variable en los
    modelos supervisados (experimento E2) sin fuga de información.
  - Solo se usan variables del PERFIL del cliente. Se excluyen las variables
    macroeconómicas (si se incluyen, los grupos separan el momento económico, no tipos
    de cliente) y las de la campaña actual.
  - Las variables binarias (0/1) NO se estandarizan: si se escalan, un indicador raro como
    'was_previously_contacted' (3,6 % de unos) toma valores de ~5 y domina la distancia;
    K-Means acababa separando simplemente "contactado antes / no contactado".

Elección de k: el silhouette es bajo para todos los k (~0,12-0,17), es decir, los clientes
no forman grupos muy separados. El máximo está en k=2, pero esos dos grupos tienen la misma
tasa de contratación (11 %) y no aportan nada. Se usa K_FINAL = 4: está en la zona del codo
y da grupos fáciles de interpretar y con tasas de contratación distintas.

Para comprobar que esas diferencias de tasa entre segmentos no son casualidad se usa un test
chi-cuadrado de independencia (segmento vs. contrata sí/no) en train y en test.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import FIG_DIR, RANDOM_STATE, TABLE_DIR

# Variables del perfil del cliente
CLUSTER_SCALED_COLS = ["age"]                                         # continua -> se estandariza
CLUSTER_BINARY_COLS = ["was_previously_contacted", "default_unknown"]  # 0/1 -> se deja tal cual
CLUSTER_CAT_COLS = ["job", "marital", "education", "housing", "loan"]  # -> one-hot (0/1)

K_VALUES = range(2, 9)        # valores de k que se prueban
K_FINAL = 4                   # k elegido (ver justificación arriba)
SILHOUETTE_SAMPLE = 5000      # submuestra para calcular silhouette (es O(n^2), muy lento con todo)

# Categorías cuyo porcentaje dentro de cada segmento se muestra en el perfil
PROFILE_CATEGORIES = [
    ("housing", "yes", "pct_hipoteca"),
    ("loan", "yes", "pct_prestamo_personal"),
    ("marital", "married", "pct_casado"),
    ("marital", "single", "pct_soltero"),
    ("education", "university.degree", "pct_universitario"),
    ("job", "blue-collar", "pct_blue_collar"),
    ("job", "admin.", "pct_admin"),
    ("job", "technician", "pct_technician"),
    ("job", "retired", "pct_retired"),
    ("job", "student", "pct_student"),
]


def build_cluster_preprocessor() -> ColumnTransformer:
    """Escala la edad, deja las binarias como 0/1 y codifica las categóricas con one-hot."""
    return ColumnTransformer([
        ("num", StandardScaler(), CLUSTER_SCALED_COLS),
        ("bin", "passthrough", CLUSTER_BINARY_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CLUSTER_CAT_COLS),
    ])


def choose_k(X_train: pd.DataFrame) -> int:
    """
    Prueba varios valores de k y guarda:
      - el gráfico del método del codo (inercia) y del silhouette,
      - una tabla con la inercia, su reducción en % respecto al k anterior y el silhouette.
    Devuelve el mejor k según el silhouette (solo como referencia; se usa K_FINAL).
    """
    X_tr = build_cluster_preprocessor().fit_transform(X_train)

    # Submuestra fija para el silhouette (calcularlo con 33.000 filas es muy lento)
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_tr), size=min(SILHOUETTE_SAMPLE, len(X_tr)), replace=False)

    inertias, silhouettes = [], []
    for k in K_VALUES:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_tr)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_tr[idx], km.labels_[idx]))
        print(f"  k={k}: inercia={km.inertia_:,.0f} | silhouette={silhouettes[-1]:.4f}")

    best_k = list(K_VALUES)[int(np.argmax(silhouettes))]
    print(f"Mejor k por silhouette: {best_k} (se usa k={K_FINAL}, ver docstring del módulo)")

    # Tabla: cuánto baja la inercia (en %) al pasar de k-1 a k
    reduction = [np.nan] + [100 * (inertias[i - 1] - inertias[i]) / inertias[i - 1]
                            for i in range(1, len(inertias))]
    pd.DataFrame({
        "k": list(K_VALUES),
        "inercia": inertias,
        "reduccion_inercia_pct": reduction,
        "silhouette": silhouettes,
    }).to_csv(TABLE_DIR / "seleccion_k.csv", index=False)

    # Gráfico: método del codo + silhouette
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(list(K_VALUES), inertias, marker="o")
    axes[0].set(title="Método del codo", xlabel="k", ylabel="Inercia")
    axes[1].plot(list(K_VALUES), silhouettes, marker="o")
    axes[1].set(title="Coeficiente de silhouette", xlabel="k", ylabel="Silhouette")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "kmeans_seleccion_k.png", dpi=150)
    plt.close()
    return best_k


def fit_segmentation(X_train: pd.DataFrame, k: int) -> Pipeline:
    """Ajusta el pipeline completo (preprocesado + K-Means) con los datos de train."""
    seg = Pipeline([
        ("prep", build_cluster_preprocessor()),
        ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)),
    ])
    seg.fit(X_train)
    return seg


def plot_pca_2d(seg: Pipeline, X_train: pd.DataFrame, clusters_train: np.ndarray) -> None:
    """Proyecta los datos de train en 2 componentes principales y colorea por segmento."""
    X_tr = seg.named_steps["prep"].transform(X_train)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_tr)

    plt.figure(figsize=(7.5, 5.5))
    sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=clusters_train.astype(str),
                    alpha=0.4, s=12)
    plt.title("Segmentos K-Means proyectados en 2D con PCA (train)")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f} % var.)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f} % var.)")
    plt.legend(title="Segmento")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "pca_segmentos_2d.png", dpi=150)
    plt.close()


def summarize_segments(X_train: pd.DataFrame, y_train: pd.Series, clusters_train: np.ndarray) -> pd.DataFrame:
    """
    Perfil de cada segmento (train): tamaño, tasa de contratación, edad (media y cuartiles),
    categoría más frecuente de cada variable y % de algunas categorías relevantes.
    """
    df = X_train.copy()
    df["segmento"] = clusters_train
    df["target"] = y_train.values
    groups = df.groupby("segmento")

    summary = groups.agg(
        n_clientes=("target", "size"),
        tasa_contratacion=("target", "mean"),
        edad_media=("age", "mean"),
        pct_contactado_antes=("was_previously_contacted", "mean"),
        pct_default_unknown=("default_unknown", "mean"),
    )
    summary["edad_q1"] = groups["age"].quantile(0.25)
    summary["edad_q3"] = groups["age"].quantile(0.75)

    # Categoría más frecuente de cada variable categórica dentro del segmento
    for col in CLUSTER_CAT_COLS:
        summary[f"{col}_mas_frecuente"] = groups[col].agg(lambda s: s.mode().iloc[0])

    # % de clientes de cada segmento que tienen una categoría concreta (p. ej. % de estudiantes)
    for col, value, name in PROFILE_CATEGORIES:
        summary[name] = groups[col].apply(lambda s, v=value: (s == v).mean())

    summary.to_csv(TABLE_DIR / "resumen_segmentos.csv")
    print(summary[["n_clientes", "tasa_contratacion", "edad_media", "edad_q1", "edad_q3"]].round(3))
    return summary


def segment_rates(clusters_train, y_train, clusters_test, y_test) -> pd.DataFrame:
    """
    Compara la tasa de contratación de cada segmento en train y en test, y comprueba con un
    test chi-cuadrado si las diferencias entre segmentos son estadísticamente significativas
    (p-valor < 0,05 = no son casualidad). Guarda una tabla y un gráfico de barras.
    """
    train = pd.DataFrame({"segmento": np.asarray(clusters_train), "target": np.asarray(y_train)})
    test = pd.DataFrame({"segmento": np.asarray(clusters_test), "target": np.asarray(y_test)})

    rates = pd.DataFrame({
        "n_train": train.groupby("segmento").size(),
        "tasa_train": train.groupby("segmento")["target"].mean(),
        "n_test": test.groupby("segmento").size(),
        "tasa_test": test.groupby("segmento")["target"].mean(),
    })

    # Test chi-cuadrado: ¿la tasa de contratación depende del segmento?
    chi2_rows = []
    for name, data in [("train", train), ("test", test)]:
        chi2, p_value, dof, _ = chi2_contingency(pd.crosstab(data["segmento"], data["target"]))
        chi2_rows.append({"conjunto": name, "chi2": chi2, "gl": dof, "p_valor": p_value})
    chi2_df = pd.DataFrame(chi2_rows)

    rates.to_csv(TABLE_DIR / "tasas_segmentos_train_test.csv")
    chi2_df.to_csv(TABLE_DIR / "chi2_segmentos.csv", index=False)
    print(rates.round(3))
    print(chi2_df.to_string(index=False))

    # Gráfico: tasa de contratación por segmento en train y en test, frente a la media
    x = np.arange(len(rates))
    width = 0.38
    plt.figure(figsize=(7, 4.2))
    plt.bar(x - width / 2, rates["tasa_train"] * 100, width, label="Train")
    plt.bar(x + width / 2, rates["tasa_test"] * 100, width, label="Test")
    mean_rate = train["target"].mean() * 100
    plt.axhline(mean_rate, color="red", linestyle="--", linewidth=1, label=f"Media ({mean_rate:.1f} %)")
    plt.xticks(x, [f"Segmento {i}" for i in rates.index])
    plt.ylabel("% de clientes que contratan")
    plt.title("Tasa de contratación por segmento de K-Means")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "tasas_segmentos.png", dpi=150)
    plt.close()
    return rates


def run_segmentation(X_train, X_test, y_train, y_test):
    """Ejecuta toda la segmentación y devuelve los segmentos de train y test."""
    choose_k(X_train)                       # gráficos de codo y silhouette para justificar k
    seg = fit_segmentation(X_train, K_FINAL)
    clusters_train = seg.predict(X_train)
    clusters_test = seg.predict(X_test)     # test solo se ASIGNA, nunca se usa para ajustar
    plot_pca_2d(seg, X_train, clusters_train)
    summarize_segments(X_train, y_train, clusters_train)
    segment_rates(clusters_train, y_train, clusters_test, y_test)
    return clusters_train, clusters_test
