# Guía de Replicación del Proyecto

> Instrucciones para reproducir el entorno y ejecutar todos los notebooks en un PC nuevo.

---

## Requisitos previos

| Software | Versión mínima | Descarga |
|---|---|---|
| Python | 3.11+ | https://www.python.org/downloads/ |
| Git | 2.x | https://git-scm.com/ |
| VS Code (recomendado) | 1.85+ | https://code.visualstudio.com/ |

Extensiones de VS Code recomendadas: **Python** (ms-python.python) y **Jupyter** (ms-toolsai.jupyter).

---

## 1. Clonar el repositorio

```bash
git clone <URL_DEL_REPOSITORIO>
cd cpl
```

> Reemplaza `<URL_DEL_REPOSITORIO>` con la URL real de GitHub/GitLab.

---

## 2. Crear el entorno virtual

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

Verifica que el entorno está activo: el prompt debe mostrar `(.venv)`.

---

## 3. Instalar dependencias

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

La instalación completa tarda aproximadamente 2–5 minutos dependiendo de la conexión. CatBoost (~100 MB) y XGBoost son los paquetes más pesados.

### Verificar instalación

```bash
python -c "import sklearn, xgboost, catboost; print('OK')"
```

---

## 4. Registrar el entorno como kernel de Jupyter

```bash
python -m ipykernel install --user --name=cpl --display-name "Python (cpl)"
```

Esto hace que los notebooks encuentren el entorno `.venv` automáticamente al abrirlos en VS Code o Jupyter.

---

## 5. Estructura del proyecto

```
cpl/
├── consumo_energia_regresion.csv   # Dataset (debe estar presente)
├── requirements.txt
│
├── eda/
│   └── eda_consumo_energia.ipynb   # Punto 2 — EDA
│
├── modeling/
│   ├── 03_modeling.ipynb           # Puntos 3–7 — Entrenamiento (6 modelos)
│   ├── 04_final_evaluation.ipynb   # Punto 8 — Holdout XGBoost vs CatBoost
│   └── 05_mlp_regressor.ipynb      # Extra — MLPRegressor
│
├── models/saved/                   # Modelos .joblib (generados al ejecutar)
├── outputs/                        # Gráficos PNG y CSVs (generados al ejecutar)
├── metrics/                        # cv_results.csv (generado al ejecutar)
│
└── reporte/
    ├── 01_preliminares/
    ├── 02_cuerpo/
    └── 03_complementarios/
```

---

## 6. Orden de ejecución de los notebooks

Ejecuta los notebooks **en este orden exacto**, ya que los posteriores cargan archivos `.joblib` generados por los anteriores:

### Paso 1 — EDA
Abre `eda/eda_consumo_energia.ipynb` y ejecuta todas las celdas (`Run All`).

**Genera:** gráficos exploratorios, estadísticas descriptivas, análisis de outliers, pairplot y VIF.

---

### Paso 2 — Entrenamiento de modelos
Abre `modeling/03_modeling.ipynb` y ejecuta todas las celdas.

**Genera:**
- `models/saved/linear_regression.joblib`
- `models/saved/ridge.joblib`
- `models/saved/random_forest.joblib`
- `models/saved/gradient_boosting.joblib`
- `models/saved/xgboost.joblib`
- `models/saved/catboost.joblib`
- `metrics/cv_results.csv`
- `outputs/rmse_comparison.png`

> Este notebook tarda ~5–10 minutos por las búsquedas de hiperparámetros.

---

### Paso 3 — Evaluación final (holdout)
Abre `modeling/04_final_evaluation.ipynb` y ejecuta todas las celdas.

**Requiere:** los archivos `.joblib` del Paso 2.

**Genera:**
- `outputs/holdout_pred_vs_actual.png`
- `outputs/holdout_residuals.png`
- `outputs/holdout_feature_importance.png`
- `outputs/holdout_predictions_catboost.csv`

---

### Paso 4 — MLPRegressor (opcional)
Abre `modeling/05_mlp_regressor.ipynb` y ejecuta todas las celdas.

**Genera:**
- `models/saved/mlp_regressor.joblib`
- `outputs/mlp_loss_curve.png`
- `outputs/mlp_holdout_analysis.png`
- `outputs/mlp_vs_boosting_comparison.png`
- `outputs/holdout_predictions_mlp.csv`

> Este notebook tarda ~3–8 minutos dependiendo de la arquitectura encontrada.

---

## 7. Solución de problemas frecuentes

### El kernel no aparece en VS Code
```bash
# Reinstalar el kernel y reiniciar VS Code
python -m ipykernel install --user --name=cpl --display-name "Python (cpl)"
```

### Error `ModuleNotFoundError: No module named 'catboost'`
```bash
pip install catboost==1.2.10
```

### Error `ModuleNotFoundError: No module named 'xgboost'`
```bash
pip install xgboost==3.2.0
```

### Error al cargar `.joblib` en `04_final_evaluation.ipynb`
Asegúrate de haber ejecutado completamente `03_modeling.ipynb` primero. Los archivos en `models/saved/` deben existir.

### `root_mean_squared_error` no encontrado
Requiere `scikit-learn >= 1.4`. Verifica con:
```bash
python -c "import sklearn; print(sklearn.__version__)"
```
Si la versión es inferior, actualiza:
```bash
pip install scikit-learn==1.8.0
```

### Advertencias de `UserWarning` en pandas o matplotlib
Son advertencias de compatibilidad no críticas. No afectan los resultados. Puedes suprimirlas agregando al inicio del notebook:
```python
import warnings
warnings.filterwarnings('ignore')
```

---

## 8. Reproducibilidad

Todos los pasos aleatorios usan `random_state=42` de forma consistente:
- `train_test_split(..., random_state=42)`
- `KFold(..., random_state=42)`
- `RandomizedSearchCV(..., random_state=42)`
- Todos los modelos que aceptan `random_state`

Esto garantiza que los resultados (RMSE, R², hiperparámetros encontrados) sean idénticos entre ejecuciones y máquinas.

> **Excepción:** `MLPRegressor` puede mostrar variaciones menores entre sistemas operativos o versiones de BLAS/LAPACK, aunque el orden de magnitud de los resultados se mantiene estable.

---

## 9. Entorno de desarrollo original

| Componente | Versión |
|---|---|
| Python | 3.13.0 |
| Sistema operativo | Windows 11 |
| scikit-learn | 1.8.0 |
| XGBoost | 3.2.0 |
| CatBoost | 1.2.10 |
| pandas | 3.0.2 |
| numpy | 2.4.4 |
