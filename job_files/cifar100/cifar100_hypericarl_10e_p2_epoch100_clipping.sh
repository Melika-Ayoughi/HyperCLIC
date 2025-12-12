#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 07:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/cifar100_hypericarl_10e_p2_epoch100_clipping/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "cifar100_hypericarl_10e_p2_epoch100_clipping" \
--baseline "hypericarl" \
--batch_size 128 \
--train_epochs 100 \
--benchmark "cifar100" \
--distil_type "softmax_crossentropy" \
--distil_type_ce "ce2" \
--lamb 1 \
--c 1 \
--evaluation "NCM" \
--embedding_dir "../embeddings/entailment/cifar100_pascal_epoch1500" \
--lr 0.1 \
--temperature 0.1 \
--enable_clipping
