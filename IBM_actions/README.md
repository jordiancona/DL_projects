# Predicción Financiera e Indicadores del Dow Jones

Proyecto enfocado en la evaluación de modelos de regresión y redes neuronales para la predicción de precios e indicadores de acciones bursátiles utilizando el conjunto de datos del índice Dow Jones (*Dow Jones Index Dataset*).

## 📁 Contenido del Repositorio

- **`errors.ipynb`**: Cuaderno de experimentación con modelos de aprendizaje automático (Regresión Lineal, Perceptrón Multicapa / MLPRegressor), análisis de componentes principales (PCA) y validación de predicciones.
- **`metrics.py`**: Módulo en Python que implementa desde cero métricas personalizadas de evaluación de modelos de regresión.
- **`dow_jones_index.data`**: Conjunto de datos financieros del primer semestre de 2011 con métricas semanales por acción (`open`, `high`, `low`, `close`, `volume`, rendimiento de dividendos, etc.).

## 📐 Métricas Personalizadas (`metrics.py`)

El módulo `metrics.py` provee las siguientes funciones matemáticas de evaluación:

- **`MSE(test, predictions)`**: Error Cuadrático Medio (*Mean Squared Error*).
- **`MAE(test, predictions)`**: Error Absoluto Medio (*Mean Absolute Error*).
- **`R2(test, predictions)`**: Coeficiente de Determinación ($R^2$).
- **`CC2(test, predictions)`**: Coeficiente de Correlación al Cuadrado ($CC^2$).

## 🛠️ Requisitos

Instala las dependencias requeridas ejecutando:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## 🚀 Uso

Puedes utilizar las métricas en tus scripts de Python de la siguiente manera:

```python
import metrics as mtr

mse = mtr.MSE(y_true, y_pred)
mae = mtr.MAE(y_true, y_pred)
r2 = mtr.R2(y_true, y_pred)
cc2 = mtr.CC2(y_true, y_pred)

print(f"MSE: {mse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f} | CC2: {cc2:.4f}")
```

Para explorar la evaluación de modelos:

```bash
jupyter notebook errors.ipynb
```
