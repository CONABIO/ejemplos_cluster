#!/bin/bash
# === Identificación del trabajo ===
#SBATCH --job-name=iris_model
#SBATCH --output=logs/iris_%A_%a.out
#SBATCH --error=logs/iris_%A_%a.err

# === Recursos solicitados ===

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G

# === Tiempo y Partición ===
#SBATCH --time=00:10:00
#SBATCH --partition=XXXX

# Create logs directory if it doesn't exist
mkdir -p logs

# Get model type from command line or use default
MODEL_TYPE=${1:-rf}

echo "========================================"
echo "Starting job: $SLURM_JOB_NAME"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Model type: $MODEL_TYPE"
echo "========================================"
echo ""

# Run R script
Rscript iris_models.R $MODEL_TYPE

echo ""
echo "Job completed at $(date)"