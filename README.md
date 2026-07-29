# Deep Learning & Optimization Projects 🧬🤖

Repositorio central con proyectos de **Machine Learning**, **Reducción de Dimensionalidad**, **Modelos Predictive/Clasificación** y **Algoritmos de Optimización Evolutiva (Algoritmos Genéticos)**.

---

## 🗂️ Estructura del Repositorio

El repositorio se divide en proyectos independientes organizados por carpetas y scripts de optimización situados en la raíz:

```text
DL_projects/
├── Breast_cancer/            # PCA y Análisis del dataset Wisconsin Breast Cancer
├── Downsampling/             # Downsampling estratificado y PCA en Credit Approval
├── IBM_actions/              # Predicción financiera Dow Jones y métricas de error
├── KNN/                      # Clasificador/Regresor KNN desde cero y Abalone Dataset
├── BPP3.py                   # Algoritmo Genético para Bin Packing Problem (BPP)
├── ag_ackley.py              # Algoritmo Genético para Minimización de Función Ackley
└── paper_optimization_2.py   # Algoritmo Genético de Islas Paralelas (Island Model GA)
```

---

## 📂 Sub-Repositorios y Proyectos

| Proyecto | Descripción | Archivos Principales |
| :--- | :--- | :--- |
| 🌸 [**`Breast_cancer/`**](./Breast_cancer/) | Análisis de Componentes Principales (PCA) aplicado al diagnóstico de cáncer de mama. Proyección en 2D/3D. | `PCA_breast_cancer.ipynb`, `breast-cancer.csv` |
| 💳 [**`Downsampling/`**](./Downsampling/) | Preprocesamiento y balanceo de datos mediante downsampling estratificado e imputación de valores faltantes. | `Downsampling_estratificado.ipynb`, `cc.data` |
| 📈 [**`IBM_actions/`**](./IBM_actions/) | Predicción de tendencias e indicadores bursátiles del Dow Jones con Regresión Lineal, MLP Neural Networks y métricas custom (`metrics.py`). | `errors.ipynb`, `metrics.py`, `dow_jones_index.data` |
| 🐚 [**`KNN/`**](./KNN/) | Implementación desde cero de K-Nearest Neighbors (KNN), limpieza con IQR y K-Fold CV en el dataset Abalone. | `knn.ipynb`, `functions_knn.py`, `abalone.data` |

---

## 🧬 Scripts de Optimización (Algoritmos Genéticos en la Raíz)

### 📦 1. Bin Packing Problem (`BPP3.py`)
Resolución del problema de empaquetamiento de contenedores en 2D/3D mediante **Algoritmo Genético (AG)**.
- **Problema**: Acomodar 1,000 cajas de 5 dimensiones distintas ($2m, 3m, 5m, 6m, 8m$) en el menor número de contenedores de $12m \times 2.4m$.
- **Técnicas**:
  - Selección por Torneo.
  - Cruce Ordenado (*Ordered Crossover*).
  - Mutación por Intercambio (*Swap Mutation*).
  - Elitismo y visualización gráfica 2D del layout de contenedores con `matplotlib`.

### 🏔️ 2. Optimización de la Función Ackley (`ag_ackley.py`)
Minimización de la función no convexa de **Ackley** en 2D mediante Algoritmos Genéticos continuos/binarios.
- **Línea de comandos configurable**:
  ```bash
  python ag_ackley.py -et "on" -mu "on" -sl "tournament" -cr "one_point"
  ```
- **Opciones CLI**:
  - `-et` / `--elitism`: Conservación de los mejores individuos (`on`/`off`).
  - `-mu` / `--mutation`: Tasa de mutación adaptable (`on`/`off`).
  - `-sl` / `--selection`: Método de selección (`tournament`, `roulette`).
  - `-cr` / `--crossover`: Método de cruce (`one_point`, `two_point`, `uniform`).
- **Visualización**: Genera gráficos 2D y superficies 3D en tiempo de ejecución del avance poblacional hacia el mínimo global $(0,0)$.

### 📜 3. Optimización de Producción de Papel (`paper_optimization_2.py`)
Modelo de **Algoritmo Genético en Modelo de Islas Paralelas (*Island Model GA*)** con topología de migración en anillo.
- **Objetivo**: Maximizar la utilidad en un horizonte de 50 días de producción industrial de papel considerando secuencias de colores, gramajes, costos de cambio de color, demanda e inventarios.
- **Estructura**:
  - 4 Islas de evolución simultánea.
  - Frecuencia de migración periódica de los mejores especímenes entre islas contiguas.
  - Generación de curvas comparativas de aptitud (*fitness*) y análisis de impacto migratorio.

---

## 🛠️ Instalación y Requisitos Generales

Se recomienda utilizar Python 3.8+ y crear un entorno virtual para instalar los paquetes necesarios:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn
```

---

## 🚀 Uso Rápido

Para ejecutar cualquiera de los scripts de la raíz:

```bash
# Empaquetamiento de Cajas (BPP)
python BPP3.py

# Optimización de Ackley con CLI
python ag_ackley.py -et on -mu on -sl tournament -cr one_point

# Simulación de Producción de Papel (Multi-Isla)
python paper_optimization_2.py
```