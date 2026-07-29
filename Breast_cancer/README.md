# Análisis de Componentes Principales (PCA) - Breast Cancer

Este proyecto aplica la técnica de **Análisis de Componentes Principales (PCA)** para la reducción de dimensionalidad y análisis exploratorio del conjunto de datos de cáncer de mama (*Wisconsin Breast Cancer Dataset*).

## 📁 Contenido del Repositorio

- **`PCA_breast_cancer.ipynb`**: Cuaderno Jupyter interactivo donde se realiza el preprocesamiento de datos, estandarización de características, cálculo de la matriz de covarianza, extracción de autovalores/autovectores y proyección en componentes principales.
- **`breast-cancer.csv`**: Conjunto de datos clínico con 30 características numéricas calculadas a partir de imágenes digitalizadas de una aspiración con aguja fina (FNA) de una masa mamaria, clasificadas en tumores benignos (B) y malignos (M).

## 📊 Metodología y Características

1. **Preprocesamiento**: Limpieza de datos y estandarización Z-score de las 30 variables numéricas (`radius_mean`, `texture_mean`, `perimeter_mean`, `area_mean`, etc.).
2. **Cálculo de PCA**:
   - Matriz de Covarianza.
   - Descomposición en autovalores (*eigenvalues*) y autovectores (*eigenvectors*).
   - Cálculo del porcentaje de varianza explicada por cada componente.
3. **Visualización**: Proyección de muestras en el espacio bidimensional y tridimensional para analizar la separabilidad de clases (Benigno vs Maligno).

## 🛠️ Requisitos

Para ejecutar el cuaderno se requieren las siguientes librerías de Python:

```bash
pip install numpy pandas matplotlib scikit-learn
```

## 🚀 Uso

Abre el cuaderno con Jupyter Lab o Jupyter Notebook:

```bash
jupyter notebook PCA_breast_cancer.ipynb
```
