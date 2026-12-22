#!/bin/bash
#SBATCH --job-name=optuna_hyper_gpu
#SBATCH --output=optuna_hyper_gpu_%j.log
#SBATCH --partition=gpu_short               # Use 'gpu' partition for longer runs
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00             

# Set locale to UTF-8 to avoid zipfile encoding issues
export LC_ALL=en_US.UTF-8
export LANG=en_US.UTF-8
export PYTHONIOENCODING=utf-8

# Load Singularity
module load singularity

# Move to working directory
cd /beegfs/scratch/Kolya/HPC

# Run the hyperparameter optimization script inside Singularity container
singularity exec --nv \
  --bind /beegfs/scratch/Kolya/HPC:/mnt \
  --env LC_ALL=en_US.UTF-8 \
  --env LANG=en_US.UTF-8 \
  --env PYTHONIOENCODING=utf-8 \
  /beegfs/scratch/Kolya/lstm_shap.sif \
  /mnt/venv_optuna/bin/python /mnt/02_SA_opti_hyperparams_optuna_test.py

