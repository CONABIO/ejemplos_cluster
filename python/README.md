# Comparación de Modelos de ML en un Clúster Slurm

Este proyecto demuestra un flujo de trabajo de machine learning simple para entrenar múltiples modelos en paralelo en un clúster Slurm, y luego resumir y comparar sus resultados. Utiliza `uv` para una gestión de paquetes de Python.

La idea central es enviar trabajos de entrenamiento separados para diferentes arquitecturas de modelos al clúster y, una vez que se completan, ejecutar un único script para recopilar todos los resultados, realizar un análisis comparativo y generar informes y visualizaciones.

## 🚀 Características

- **Entrenamiento en Paralelo**: Diseñado para aprovechar un clúster Slurm para el entrenamiento concurrente de modelos.
- **Comparación de Modelos**: Compara múltiples modelos de clasificación estándar:
  - Regresión Logística
  - Bosque Aleatorio (Random Forest)
  - Máquina de Vectores de Soporte (SVM)
  - K-Vecinos más Cercanos (KNN)
- **Resumen Automatizado**: Un único script agrega los resultados de todos los modelos.
- **Informes Detallados**: Genera múltiples salidas:
  - Una tabla de resumen detallada en la consola.
  - Un gráfico de comparación completo (`model_comparison_comprehensive.png`).
  - Una cuadrícula con las matrices de confusión para cada modelo (`confusion_matrices.png`).
  - Un informe completo en formato markdown (`model_comparison_report.md`).
  - Un archivo pickle (`combined_results.pkl`) que contiene todos los datos procesados para análisis posteriores.
- **Herramientas Modernas**: Utiliza `uv` para la gestión del proyecto y el entorno.

## 📂 Estructura del Proyecto

```
.
├── README.md
├── iris_models.py # Script de entrenamiento de modelos
├── job_array.sbatch # Script de Slurm para enviar trabajos en paralelo
├── pyproject.toml 
├── single_job.sbatch # Script de Slurm para enviar trabajo
├── summarize_results.py # Script para generar el reporte final
└── uv.lock

```

## 🛠️ Configuración e Instalación

Este proyecto utiliza `uv` para gestionar el entorno Python y las dependencias.

1.  **Clonar el repositorio:**

    ```bash
    git clone <url-de-tu-repo>
    cd <directorio-de-tu-repo>/python
    ```

2.  **Crear, instalar dependencias y activar el entorno virtual:**

    ```bash
    # Crear el entorno virtual
    uv sync

    # Activar el entorno
    source .venv/bin/activate
    ```

## 🔁 Flujo de Trabajo

El flujo de trabajo se divide en dos pasos principales: entrenar los modelos en el clúster y luego resumir los resultados localmente.

### Paso 1: Entrenar Modelos en Slurm

Los trabajos de entrenamiento deben enviarse al gestor de carga de trabajo **Slurm**. Esto se hace típicamente a través de un *script* de envío (por ejemplo, `job_array.sbatch`) que ejecuta el *script* de entrenamiento para cada tipo de modelo.

Un ejemplo de comando `sbatch` podría ser:

```bash
# Este comando despacharía trabajos para 'logistic', 'rf', 'svm' y 'knn'
sbatch job_array.sbatch
```

Una vez que los trabajos finalicen, deberías tener un conjunto de archivos **`results_<tipo_de_modelo>.pkl`** en el directorio de tu proyecto.

### Paso 2: Resumir Resultados

Una vez que los artefactos de entrenamiento (los archivos `.pkl`) estén disponibles, ejecuta el *script* **`summarize_results.py`** desde tu máquina local (con el entorno virtual activado).

```bash
python summarize_results.py
```

Este *script* encontrará automáticamente todos los archivos `results_*.pkl`, los cargará y realizará el análisis.

-----

## 📊 Salida

La ejecución del *script* de resumen producirá los siguientes archivos:

1.  **`model_comparison_comprehensive.png`**: Un gráfico que muestra la precisión del modelo, el tiempo de entrenamiento y un diagrama de dispersión que compara ambas métricas.
2.  **`confusion_matrices.png`**: Una cuadrícula de gráficos, con una matriz de confusión para cada modelo.
3.  **`model_comparison_report.md`**: Un informe detallado en formato Markdown que contiene tablas de resumen y métricas por clase (precisión, *recall*, puntuación F1) para cada modelo.
4.  **`combined_results.pkl`**: Un archivo *pickle* de Python que contiene un diccionario con todos los datos brutos y resumidos, útil para el acceso programático en *notebooks* u otros *scripts*.
