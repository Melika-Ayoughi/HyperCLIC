#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 15:00:00
#SBATCH -o /home/XXXX-6/clvision-challenge-2022/output/baseline/cifar100_hypericarl_cesoftmax_crossentropy_ce2_NHP/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "cifar100_hypericarl_cesoftmax_crossentropy_ce2_NHP" \
--baseline "hypericarl" \
--batch_size 256 \
--train_epochs 70 \
--benchmark "cifar100" \
--distil_type "softmax_crossentropy" \
--lamb 1 \
--distil_type_ce "ce2" \
--evaluation "NHP"
