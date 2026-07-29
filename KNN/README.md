# Clasificador y Regresor KNN desde Cero - Abalone Dataset

Este proyecto implementa el algoritmo **K-Nearest Neighbors (K-Vecinos Más Cercanos - KNN)** desarrollado desde cero en Python sin depender de módulos de clasificación de librerías de terceros. Se aplica en el análisis del conjunto de datos **Abalone** para predecir la edad (número de anillos) de abulones a partir de mediciones físicas.

## 📁 Contenido del Repositorio

- **`functions_knn.py`**: Módulo principal que contiene la implementación de la clase `KNN`, funciones de distancia, tratamiento de outliers mediante el Rango Intercuartílico (IQR) y la partición K-Fold.
- **`knn.ipynb`**: Cuaderno Jupyter con la carga de datos, limpieza, eliminación de valores atípicos, validación cruzada y pruebas del modelo KNN.
- **`abalone.data`**: Dataset físico del abulón (`Sex`, `Length`, `Diameter`, `Height`, `Whole Weight`, `Shucked weight`, `Viscera weight`, `Shell weight`, `Rings`).

## 🧠 Características Principales (`functions_knn.py`)

1. **Clase `KNN`**:
   - Inicialización configurable con parámetro `k` (número de vecinos), `metric` y `p` para Minkowski.
   - Métodos `fit(X_train, y_train)` y `predict(X_test)`.
   - Evaluación del modelo mediante Coeficiente de Determinación ($R^2$).
2. **Métricas de Distancia Soportadas**:
   - **Euclidiana** (`euclidean`)
   - **Manhattan** (`manhattan`)
   - **Minkowski** (`minkowski`, orden $p$)
   - **Hamming** (`hamming`)
3. **Limpieza de Datos**:
   - `IQR(df, cols)`: Ajuste e imputación de límites para outliers basados en el Rango Intercuartílico.
4. **Validación Cruzada**:
   - `Kfold(data, k)`: Generador de particiones de entrenamiento y prueba.

## 🛠️ Requisitos

Instala las dependencias necesarias:

```bash
pip install numpy pandas scipy matplotlib seaborn
```

## 🚀 Uso

```python
import numpy as np
from functions_knn import KNN

# Instanciar el modelo KNN
model = KNN(k=5, metric='euclidean')

# Entrenar y predecir
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Evaluar
r2_score = model.evaluate(predictions, y_test)
print(f"R^2 Score: {r2_score:.4f}")
```
