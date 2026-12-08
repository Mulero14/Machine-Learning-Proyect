"""
Configuración común del proyecto: semilla, rutas y parámetros generales.
Todos los módulos importan de aquí para que los valores sean siempre los mismos.
"""

from pathlib import Path

# Semilla global: se usa en el split, la validación cruzada, K-Means y los modelos
# para que cualquiera que ejecute el código obtenga exactamente los mismos resultados.
RANDOM_STATE = 42

# Rutas (relativas a la carpeta raíz del proyecto, independientemente de desde dónde se ejecute)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "bank-additional-full.csv"
FIG_DIR = BASE_DIR / "outputs" / "figures"
TABLE_DIR = BASE_DIR / "outputs" / "tables"

# Partición train/test y validación cruzada
TEST_SIZE = 0.20   # 20 % de los datos se reserva para la evaluación final
CV_FOLDS = 5       # número de particiones en la validación cruzada estratificada


def make_output_dirs() -> None:
    """Crea las carpetas de salida si no existen."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
