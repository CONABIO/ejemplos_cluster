#!/bin/bash
# === Identificación del trabajo ===
#SBATCH --job-name=iris_model_py
#SBATCH --output=logs/iris_%A_%a.out
#SBATCH --error=logs/iris_%A_%a.err

# === Recursos solicitados ===

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G

# === Tiempo y Partición ===
#SBATCH --time=00:10:00
#SBATCH --partition=XXXXX

# Activate virtual environment if you have one
source $SLURM_SUBMIT_DIR/.venv/bin/activate

# Create logs directory if it doesn't exist
mkdir -p logs

# Get model type from command line or use default
MODEL_TYPE=${1:-rf}

echo "========================================"
echo "Starting job: $SLURM_JOB_NAME"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Model type: $MODEL_TYPE"
echo "========================================"
echo ""

# Run Python script
python iris_models.py $MODEL_TYPE

echo ""
echo "Job completed at $(date)"