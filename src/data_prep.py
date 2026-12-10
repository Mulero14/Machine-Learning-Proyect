"""
Carga, limpieza y preparación del dataset Bank Marketing (UCI, bank-additional-full).

Decisiones de preprocesado (cada una se justifica en la memoria, sección "Metodología y datos"):
  1. Se eliminan las filas duplicadas.
  2. Se elimina 'duration' (duración de la última llamada): solo se conoce DESPUÉS de llamar,
     así que usarla para decidir a quién llamar sería fuga de información (data leakage).
     La documentación oficial del dataset recomienda descartarla para modelos realistas.
  3. 'pdays' (días desde el último contacto) vale 999 en el ~96 % de los casos ("nunca contactado").
     Se sustituye por un indicador binario 'was_previously_contacted' y se elimina 'pdays'.
  4. 'default' tiene solo 3 "yes" frente a ~8.600 "unknown": la categoría "yes" no aporta nada.
     Se sustituye por un indicador binario 'default_unknown' (1 si el valor es "unknown").
  5. El resto de "unknown" (job, marital, education, housing, loan) se mantiene como una
     categoría propia: el hecho de que falte el dato puede ser informativo, e imputar con la
     moda introduciría un sesgo. El OneHotEncoder la trata como una categoría más.
  6. La división train/test (80/20, estratificada) se hace ANTES de ajustar nada
     (imputación, escalado, K-Means, modelos) para evitar fugas del conjunto de test.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import DATA_PATH, RANDOM_STATE, TEST_SIZE

# ---------------------------------------------------------------------------
# Listas de variables tras la limpieza
# ---------------------------------------------------------------------------

# Variables numéricas que entran en los modelos supervisados
NUM_COLS = [
    "age",                       # edad del cliente
    "campaign",                  # nº de contactos en esta campaña
    "previous",                  # nº de contactos en campañas anteriores
    "was_previously_contacted",  # 1 si se le contactó en una campaña anterior (antes pdays != 999)
    "default_unknown",           # 1 si se desconoce si tiene impagos
    "emp.var.rate",              # tasa de variación del empleo (trimestral)
    "cons.price.idx",            # índice de precios al consumo (mensual)
    "cons.conf.idx",             # índice de confianza del consumidor (mensual)
    "euribor3m",                 # euríbor a 3 meses (diario)
    "nr.employed",               # número de empleados (trimestral)
]

# Variables categóricas que entran en los modelos supervisados
CAT_COLS = [
    "job", "marital", "education", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]

TARGET = "target"


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Lee el CSV original (separado por ';')."""
    if not path.exists():
        raise FileNotFoundError(f"No se encuentra el dataset en '{path}'.")
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip() for c in df.columns]
    return df


def clean_data(df: pd.DataFrame, keep_duration: bool = False) -> pd.DataFrame:
    """
    Aplica las decisiones de limpieza descritas al inicio del módulo.

    keep_duration=True solo se usa en el experimento E1 (comparar con y sin 'duration')
    para cuantificar la fuga de información. El modelo principal usa keep_duration=False.
    """
    df = df.copy()

    # 1. Duplicados
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Filas: {n_before} -> {len(df)} tras eliminar {n_before - len(df)} duplicados")

    # 2. 'duration' (fuga de información)
    if not keep_duration:
        df = df.drop(columns=["duration"])

    # 3. 'pdays' -> indicador binario
    df["was_previously_contacted"] = (df["pdays"] != 999).astype(int)
    df = df.drop(columns=["pdays"])

    # 4. 'default' -> indicador binario de "unknown"
    df["default_unknown"] = (df["default"] == "unknown").astype(int)
    df = df.drop(columns=["default"])

    # 5. El resto de "unknown" se mantiene como categoría (no hace falta transformar nada).

    # Variable objetivo: 'yes' -> 1, 'no' -> 0
    df[TARGET] = df["y"].map({"yes": 1, "no": 0})
    if df[TARGET].isna().any():
        raise ValueError("La columna 'y' contiene valores distintos de 'yes'/'no'.")
    df = df.drop(columns=["y"])

    return df


def split_data(df: pd.DataFrame):
    """
    Divide en train (80 %) y test (20 %) de forma estratificada,
    para que ambos conjuntos tengan la misma proporción de clientes que contratan (~11 %).
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} filas | Test: {len(X_test)} filas | "
          f"Tasa de contratación train/test: {y_train.mean():.3f} / {y_test.mean():.3f}")
    return X_train, X_test, y_train, y_test


def build_preprocessor(num_cols, cat_cols, scale_numeric: bool = True) -> ColumnTransformer:
    """
    Transformador de columnas que se ajusta SOLO con los datos de entrenamiento
    (va dentro de un Pipeline, así que en la validación cruzada se reajusta en cada partición).
      - Numéricas: StandardScaler (necesario para Regresión Logística y K-Means;
        a los árboles no les afecta, por eso podemos usar el mismo preprocesado para todos).
        Con scale_numeric=False se dejan en su escala original (solo para dibujar el árbol
        CART con valores legibles, p. ej. "nr.employed <= 5088" en vez de "<= -1,09").
      - Categóricas: OneHotEncoder (las categorías no tienen orden).
        handle_unknown="ignore" evita errores si en test aparece una categoría no vista en train.
    No hace falta imputar: tras la limpieza no quedan valores NaN.
    """
    num_step = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", num_step, num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


def clean_feature_name(name: str) -> str:
    """
    Convierte los nombres que genera el preprocesado en nombres legibles para gráficos y tablas:
      'num__age'      -> 'age'
      'cat__job_student' -> 'job = student'
    """
    if name.startswith("num__"):
        return name[len("num__"):]
    name = name[len("cat__"):]
    for col in CAT_COLS + ["segmento"]:
        if name.startswith(col + "_"):
            return f"{col} = {name[len(col) + 1:]}"
    return name
