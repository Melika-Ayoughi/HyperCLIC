#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 10:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/cifar100_hypericarl_pascal_10e_p3_separated_tejaswi_mse_lambda2/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "cifar100_hypericarl_pascal_10e_p3_separated_tejaswi_mse_lambda2" \
--baseline "hypericarl" \
--batch_size 128 \
--train_epochs 100 \
--benchmark "cifar100" \
--distil_type "mse" \
--distil_type_ce "ce2" \
--lamb 0.0025 \
--c 10 \
--evaluation "NCM" \
--embedding_dir "../embeddings/entailment/cifar100_max_separated_tejaswi" \
--lr 0.1 \
--temperature 0.1 \
--emb_size 32