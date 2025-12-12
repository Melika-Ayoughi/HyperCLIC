#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --time 60:00:00
#SBATCH --chdir=/home/mayough/
#SBATCH -o /home/mayough/output/clvision-challenge-2022/baseline/egoobject_icarl_1e/log.out

pwd
export PATH=/usr/local/cuda-11.3/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.3/lib64:$LD_LIBRARY_PATH
source ~/anaconda3/etc/profile.d/conda.sh
conda activate clvision_env_conda
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche
