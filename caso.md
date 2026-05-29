Predicción de Consumo Mensual de Energía (kWh)
Objetivo: Predecir consumo_kwh_mes usando modelos de regresión (lineales, no lineales y por componentes).
Contexto: Empresa de gestión energética estima consumo mensual para planificación y auditorías.
Diccionario de datos

# Diccionario de Datos

| Variable | Tipo | Descripción |
|---|---|---|
| area_m2 | Numérica | Área del edificio (m²). |
| empleados | Numérica | Número promedio de empleados. |
| horas_operacion_dia | Numérica | Horas de operación por día. |
| dias_operacion_mes | Numérica | Días de operación al mes. |
| equipos_alta_potencia | Numérica | Cantidad de equipos de alta potencia. |
| temp_promedio_c | Numérica | Temperatura promedio (°C). |
| humedad_promedio_pct | Numérica | Humedad promedio (%). |
| tipo_edificio | Categórica | Tipo de edificio: Oficinas, Retail, Industrial_ligero, Educativo o Salud. |
| aislamiento_termico | Categórica | Nivel de aislamiento térmico: Bajo, Medio o Alto. |
| tarifa | Categórica | Tipo de tarifa: Residencial_comercial, Comercial o Industrial. |
| paneles_solares | Binaria | Indica si posee paneles solares: 1 = Sí, 0 = No. |
| hvac_eficiente | Binaria | Indica si posee sistema HVAC eficiente: 1 = Sí, 0 = No. |
| consumo_kwh_mes | Objetivo | Consumo mensual de energía eléctrica (kWh). |

Instrucciones detalladas
1. Cargar el archivo CSV (consumo_energia_regresion.csv).
2. Realizar un análisis exploratorio del dataset:
- Verificar valores faltantes.
- Analizar rangos y estadísticas descriptivas de las variables numéricas.
- Examinar la distribución de la variable objetivo (consumo_kwh_mes).
- Identificar posibles valores atipicos (outliers) y comentar su impacto potencial.
3. Preparar los datos:
- Separar variables predictoras (X) y variable objetivo (y).
- Dividir el dataset en conjunto de entrenamiento (80%) y conjunto de prueba (20%) utilizando train_test_split.
- Aplicar One-Hot Encoding a las variables categóricas.
- Escalar las variables numéricas mediante StandardScaler cuando el modelo lo requiera (KNN, SVR, MLP, modelos lineales).
- Integrar el preprocesamiento dentro de un Pipeline para evitar data leakage.
4. Entrenar y comparar, como minimo 3 de los siguientes modelos de regresión:
Regresión Lineal (multiple)
Ridge
Lasso
Bayesian Ridge
KNN Regressor
SVR (kernel RBF o lineal)
Arbol de Decisión
Random Forest
Gradient Boosting
Redes Neuronales (MLPRegressor)
Regresión por Componentes Principales (ACP + modelo lineal o Ridge)
5. (Opcional avanzado) Incluir modelos de ensamble o boosting avanzado
oHistGradientBoostingRegressor
Extreme Gradient Boosting (XGBoost)
6. Evaluar los modelos utilizando validación cruzada K-Fold (K=5 o 10) aplicada exclusivamente al conjunto de entrenamiento, y reportar las métricas promedio:
RMSE
MAE
R²
7. Seleccionar el modelo final óptimo y justificar la decisión, considerando:
Desempeño comparativo en RMSE (prioritario)
°
Diferencia entre MAE y RMSE (sensibilidad a outliers)
Capacidad del modelo para capturar no linealidades
Estabilidad entre CV y desempeño en test
8. Realizar una evaluación final con el conjunto de prueba (holdout) e incluir:
RMSE final
MAE final
R² final
Análisis breve de los residuales y posible sobreajuste