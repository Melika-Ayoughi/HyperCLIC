#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 01:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/egoobject_hypericarl_val/log.out

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python real_qualitative_analysis.py