# Comparación de Modelos de Machine Learning en R usando SLURM y renv

## Descripción General

Este proyecto demuestra cómo entrenar y comparar varios modelos de machine learning en el conjunto de datos Iris. Está diseñado para ser ejecutado en un clúster de computación de alto rendimiento (HPC) que utiliza el gestor de cargas de trabajo SLURM.

El proyecto utiliza el paquete `renv` para garantizar un entorno reproducible para las dependencias de los paquetes de R.

Los modelos que se entrenan y comparan son:
*   Regresión Logística Multinomial (`logistic`)
*   Random Forest (`rf`)
*   Support Vector Machine (`svm`)
*   K-Nearest Neighbors (`knn`)

## Estructura del Proyecto

```
.
├── R.Rproj
├── .Rprofile             
├── README.md
├── iris_models.R # Script para entrenar un único modelo
├── job_array.sbatch # Script para la ejecución en SLURM de un arreglo de trabajos
├── renv/ # Directorio de la librería de renv
├── renv.lock # Lockfile de renv para la reproducibilidad
├── run_models.sbatch 
├── single_job.sbatch # Script para la ejecución en SLURM de un trabajo
└── summarize_results.R # Script para combinar y resumir los resultados
```

## Configuración y Dependencias

Este proyecto utiliza `renv` para gestionar las dependencias de los paquetes. Para restaurar el entorno del proyecto y instalar todos los paquetes necesarios, sigue estos pasos:

1.  Clona el repositorio en tu entorno del clúster.
2.  Abre una sesión de R en el directorio del proyecto.
3.  Ejecuta el siguiente comando en R:

```R
renv::restore()
```

Esto instalará las versiones exactas de los paquetes que se usaron para este proyecto, tal como se especifica en el archivo `renv.lock`.

## Uso

El flujo de trabajo se divide en dos partes principales: entrenar los modelos individuales y luego combinar y visualizar los resultados.

### 1. Entrenamiento de los Modelos (Usando SLURM)

El script `iris_models.R` está diseñado para aceptar un tipo de modelo como argumento de línea de comandos. Para paralelizar el entrenamiento de los cuatro modelos, puedes usar un job array de SLURM.

He creado un script de envío de ejemplo, `job_array.sbatch`, para este propósito. Este script ejecutará el script `iris_models.R` cuatro veces, una para cada modelo.

Para enviar el job array al clúster, ejecuta:

```bash
sbatch job_array.sbatch
```

SLURM creará un trabajo para cada uno de los modelos definidos en el array (`logistic`, `rf`, `svm`, `knn`). Cada trabajo generará los siguientes archivos de salida:

*   `model_<model_type>.rds`: El objeto del modelo entrenado.
*   `results_<model_type>.rds`: Una lista que contiene la precisión, el tiempo de entrenamiento y otras métricas.
*   `slurm-<job_id>_<task_id>.out`: El archivo de salida estándar del trabajo de SLURM.

### 2. Resumen de Resultados

Una vez que todos los trabajos de entrenamiento hayan finalizado con éxito, puedes combinar y comparar los resultados.

El script `summarize_results.R` carga todos los archivos `results_*.rds`, crea una tabla de resumen y genera un gráfico de barras comparando la precisión de los modelos.

Para ejecutar este script, puedes iniciar una sesión interactiva de R o ejecutarlo directamente desde la línea de comandos:

```bash
Rscript summarize_results.R
```

Esto producirá los siguientes archivos:

*   `combined_results.rds`: Un archivo RDS que contiene el data frame del resumen y los resultados detallados de todos los modelos.
*   `model_comparison.png`: Un gráfico de barras que visualiza la precisión de cada modelo.

La salida en la consola mostrará una tabla de resumen como esta:

```
                        Model Accuracy Training_Time
1 Support Vector Machine    100.00         0.010
2    K-Nearest Neighbors     97.78         0.120
3          Random Forest     95.56         0.350
4 Multinomial Logistic Regression     95.56         0.050

Best model: Support Vector Machine with 100 % accuracy
Fastest model: Support Vector Machine trained in 0.01 seconds
```
