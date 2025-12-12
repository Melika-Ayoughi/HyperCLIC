#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 00:10:00
#SBATCH -o /home/XXXX-6/clvision-challenge-2022/output/baseline/debug/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "debug" \
--baseline "icarl" \
--batch_size 3 \
--train_epochs 1 \
--benchmark "cifar10" \
--val