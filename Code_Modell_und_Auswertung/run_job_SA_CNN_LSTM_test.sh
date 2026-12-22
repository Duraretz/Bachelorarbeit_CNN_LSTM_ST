#!/bin/bash
#SBATCH --job-name=cnn_lstm_sachsen_anhalt
#SBATCH --output=cnn_lstm_sachsen_anhalt_%j.log
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1                 # Request 1 GPU
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00              # Max time: 1 day


# Optional: Load modules if needed
module load singularity

# Set locale to UTF-8 to avoid zipfile encoding issues
export LC_ALL=en_US.UTF-8
export LANG=en_US.UTF-8
export PYTHONIOENCODING=utf-8

# Move to working directory
cd /beegfs/scratch/Kolya/HPC


# Run Python script inside the Singularity container with GPU support
singularity exec --nv \
  --bind /beegfs/scratch/Kolya/HPC:/mnt \
  --env LC_ALL=en_US.UTF-8 \
  --env LANG=en_US.UTF-8 \
  --env PYTHONIOENCODING=utf-8 \
  /beegfs/scratch/Kolya/lstm_shap.sif \
  python3 /mnt/SA_CNN_LSTM_test.py
