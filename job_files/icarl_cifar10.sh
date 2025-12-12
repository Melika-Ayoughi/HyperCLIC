#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 04:00:00
#SBATCH -o /home/XXXX-6/clvision-challenge-2022/output/baseline/icarl_cifar10_2/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python icarl_cifar10.py \
--EXP_NAME "icarl_cifar10_2" \
--seed 100