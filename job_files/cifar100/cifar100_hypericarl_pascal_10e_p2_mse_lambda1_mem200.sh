#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 09:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/cifar100_hypericarl_pascal_10e_p2_mse_lambda1_mem200/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "cifar100_hypericarl_pascal_10e_p2_mse_lambda1_mem200" \
--baseline "hypericarl" \
--batch_size 128 \
--train_epochs 100 \
--benchmark "cifar100" \
--distil_type "mse" \
--distil_type_ce "ce2" \
--lamb 0.003 \
--c 10 \
--evaluation "NCM" \
--embedding_dir "../embeddings/entailment/cifar100_pascal_epoch1500" \
--lr 0.1 \
--memory_size 200 \
--temperature 0.1
