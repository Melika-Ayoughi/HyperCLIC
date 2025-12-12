#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 15:00:00
#SBATCH -o /home/XXXX-6/clvision-challenge-2022/output/baseline/cifar100_hyperspherical_0.1/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/


python starting_template_instance_classification.py \
--EXP_NAME "cifar100_hyperspherical_0.1" \
--baseline "hypericarl" \
--batch_size 256 \
--benchmark "cifar100" \
--distil_type "mse" \
--lamb 0.02 \
--n_experiences 1 \
--prototypes "hyperspherical" \
--emb_size 99 \
--temperature 0.1 \
--train_epochs 200 \
--lr 0.1
