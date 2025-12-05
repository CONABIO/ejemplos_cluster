#!/bin/bash

# === Identificación del trabajo ===
#SBATCH --job-name=iris_array_py
#SBATCH --output=logs/iris_array_%A_%a.out
#SBATCH --error=logs/iris_array_%A_%a.err

# === Recursos solicitados ===
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --array=0-3

# === Tiempo y Partición ===
#SBATCH --time=00:15:00
#SBATCH --partition=XXXX

# Load Python module (adjust based on your cluster)
module load python/3.10

# Activate virtual environment if you have one
# source ~/venv/bin/activate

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
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Model type: $MODEL_TYPE"
echo "========================================"
echo ""

# Run Python script with the specified model
python iris_models.py $MODEL_TYPE

echo ""
echo "Array task $SLURM_ARRAY_TASK_ID completed at $(date)"