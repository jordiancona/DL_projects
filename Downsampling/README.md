# Downsampling Estratificado y Análisis de Atributos - Credit Approval

Este proyecto implementa técnicas de **submuestreo estratificado (Downsampling)** y análisis de varianza con **PCA** sobre el conjunto de datos de aprobación de solicitudes de tarjetas de crédito (*Credit Approval Dataset*).

## 📁 Contenido del Repositorio

- **`Downsampling_estratificado.ipynb`**: Cuaderno Jupyter con el pipeline completo de limpieza de datos, imputación de valores faltantes, codificación categórica, reducción de datos mediante Downsampling estratificado y análisis de varianza con PCA.
- **`cc.data`**: Dataset original que contiene atributos sociodemográficos y financieros de solicitudes de crédito (`cc_approvals.data`).

## ⚙️ Flujo de Trabajo

1. **Tratamiento de Valores Faltantes**:
   - Imputación de variables continuas (`Age`, `Debt`, `YearsEmployed`, `CreditScore`, `Income`) mediante la media.
   - Imputación de variables categóricas mediante la moda.
2. **Transformación de Datos**:
   - Codificación de etiquetas (*Label Encoding*) para atributos cualitativos.
   - Estandarización de atributos numéricos.
3. **Análisis de Varianza y Reducción (PCA)**:
   - Evaluación del porcentaje de varianza explicada por cada atributo antes y después del submuestreo.
   - Contribución de variables numéricas en cada Componente Principal.
4. **Downsampling Estratificado**:
   - Balanceo de la clase objetivo (`ApprovalStatus`) preservando la distribución original de las características principales.

## 🛠️ Requisitos

Asegúrate de instalar las librerías necesarias:

```bash
pip install pandas numpy scikit-learn
```

## 🚀 Uso

Inicia el entorno de Jupyter y ejecuta el notebook:

```bash
jupyter notebook Downsampling_estratificado.ipynb
```
