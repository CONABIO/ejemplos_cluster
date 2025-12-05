#!/bin/bash

# === Identificación del trabajo ===
#SBATCH --job-name=iris_array
#SBATCH --output=logs/iris_array_%A_%a.out
#SBATCH --error=logs/iris_array_%A_%a.err

# === Recursos solicitados ===
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --array=0-3

# === Tiempo y Partición ===
#SBATCH --partition=XXXX
#SBATCH --time=00:15:00


# Create logs directory if it doesn't exist
mkdir -p logs

# Define array of model types
MODELS=(logistic rf svm knn)

# Get the model type for this array task
MODEL_TYPE=${MODELS[$SLURM_ARRAY_TASK_ID]}

echo "========================================"
echo "Starting array job: $SLURM_JOB_NAME"
echo "Job ID: $SLURM_ARRAY_JOB_ID"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Node: $SLURM_NODELIST"
echo "Model type: $MODEL_TYPE"
echo "========================================"
echo ""

# Run R script with the specified model
Rscript iris_models.R $MODEL_TYPE

echo ""
echo "Array task $SLURM_ARRAY_TASK_ID completed at $(date)"