"""
Loading, cleaning and preparing the Bank Marketing dataset (UCI, bank-additional-full).

Preprocessing decisions (each one is explained in the report, section 2.3):
  1. Duplicated rows are removed.
  2. 'duration' is dropped. We only know how long the call was AFTER calling, so using it
     to decide whom to call would be data leakage. The dataset documentation also says
     to drop it if you want a realistic model.
  3. 'pdays' is 999 ("never contacted") in about 96 % of the rows, so it is not really a
     number. We replace it with a 0/1 flag 'was_previously_contacted' and drop 'pdays'.
  4. 'default' has only 3 "yes" against ~8,600 "unknown", so "yes" is useless.
     We replace it with a 0/1 flag 'default_unknown'.
  5. The other "unknown" values (job, marital, education, housing, loan) are kept as their
     own category. The missing value itself seems to carry information, and filling it with
     the mode would just invent data. OneHotEncoder treats it like any other category.
  6. The 80/20 stratified train/test split is done BEFORE fitting anything (scaling,
     K-Means, models), so nothing from the test set leaks into training.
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
