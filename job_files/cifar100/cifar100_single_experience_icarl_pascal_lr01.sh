#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 15:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/cifar100_single_experience_icarl_pascal_lr01/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/


python starting_template_instance_classification.py \
--EXP_NAME "cifar100_single_experience_icarl_pascal_lr01" \
--baseline "icarl" \
--batch_size 256 \
--train_epochs 200 \
--benchmark "cifar100" \
--distil_type "mse" \
--lamb 0.02 \
--n_experiences 1 \
--prototypes "hyperbolic" \
--emb_size 64 \
--temperature 0.1 \
--lr 0.1