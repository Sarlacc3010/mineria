"""
train_full_data.py
==================
Entrena CatBoost (mejor modelo del proyecto) sobre el **100 % del dataset**
sin separar holdout, ya que en producción se aprovechan todos los datos.

Flujo:
  1. Carga `consumo_energia_regresion.csv`.
  2. Define el mismo preprocesador de árbol usado en el notebook.
  3. Ejecuta RandomizedSearchCV (CV 5-fold) sobre la totalidad de los datos
     para encontrar los mejores hiperparámetros.
  4. Reentreana el pipeline final con esos hiperparámetros sobre el 100 % de datos.
  5. Guarda el modelo en `models/produccion/catboost_full.joblib`.
  6. Imprime métricas de CV y los hiperparámetros seleccionados.

Uso:
    cd <raíz_del_proyecto>
    python modeling/produccion/train_full_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import loguniform, randint
from catboost import CatBoostRegressor

# ── Configuración ─────────────────────────────────────────────────────────────
RANDOM_STATE = 42
CV_FOLDS     = 5
N_ITER       = 40          # iteraciones de búsqueda (mismo que en notebook)

# ── Rutas ─────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
CSV_PATH    = BASE_DIR / 'consumo_energia_regresion.csv'
OUTPUT_DIR  = BASE_DIR / 'model'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH  = OUTPUT_DIR / 'catboost_full.joblib'

# ── Grupos de columnas (mismos que en 03_modeling.ipynb) ─────────────────────
TARGET           = 'consumo_kwh_mes'
NUMERIC_FEATURES = [
    'area_m2', 'empleados', 'horas_operacion_dia',
    'dias_operacion_mes', 'equipos_alta_potencia',
    'temp_promedio_c', 'humedad_promedio_pct',
]
ORDINAL_FEATURES = ['aislamiento_termico']
ORDINAL_CATS     = [['Bajo', 'Medio', 'Alto']]
NOMINAL_FEATURES = ['tipo_edificio', 'tarifa']
BINARY_FEATURES  = ['paneles_solares', 'hvac_eficiente']

# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    # 1. Cargar dataset completo
    print(f"Cargando datos desde: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    X  = df[[c for c in df.columns if c != TARGET]]
    y  = df[TARGET]
    print(f"Dataset completo: {X.shape[0]:,} filas × {X.shape[1]} columnas")

    # 2. Preprocesador de árbol (sin StandardScaler, igual al notebook)
    tree_preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough',                                               NUMERIC_FEATURES),
            ('ord', OrdinalEncoder(categories=ORDINAL_CATS),                     ORDINAL_FEATURES),
            ('nom', OneHotEncoder(drop='first', sparse_output=False,
                                  handle_unknown='ignore'),                      NOMINAL_FEATURES),
            ('bin', 'passthrough',                                               BINARY_FEATURES),
        ],
        remainder='drop',
    )

    # 3. Pipeline base de CatBoost
    cb_pipeline = Pipeline([
        ('preprocessor', tree_preprocessor),
        ('model', CatBoostRegressor(
            random_seed=RANDOM_STATE,
            verbose=0,
            allow_writing_files=False,
        )),
    ])

    # 4. Espacio de hiperparámetros 
    param_dist = {
        'model__iterations':        randint(200, 800),
        'model__learning_rate':     loguniform(1e-3, 0.3),
        'model__depth':             randint(3, 8),
        'model__l2_leaf_reg':       loguniform(1, 20),
        'model__subsample':         [0.6, 0.7, 0.8, 0.9, 1.0],
        'model__colsample_bylevel': [0.5, 0.6, 0.7, 0.8, 1.0],
        'model__min_data_in_leaf':  randint(1, 20),
    }

    # 5. Búsqueda de hiperparámetros con CV sobre el 100 % de datos
    print(f"\nEjecutando RandomizedSearchCV ({N_ITER} iter, CV={CV_FOLDS} folds) "
          f"sobre el 100 % de datos...")
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        cb_pipeline,
        param_distributions=param_dist,
        n_iter=N_ITER,
        scoring='neg_root_mean_squared_error',
        cv=kf,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        verbose=1,
    )
    search.fit(X, y)
    best_pipeline = search.best_estimator_

    # 6. Guardar modelo
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"\nModelo guardado en: {MODEL_PATH}")


if __name__ == '__main__':
    main()
