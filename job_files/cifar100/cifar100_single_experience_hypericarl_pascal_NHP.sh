#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 15:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/cifar100_single_experience_hypericarl_pascal_NHP/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

echo "running with tejaswi prototypes"
python starting_template_instance_classification.py \
--EXP_NAME "cifar100_single_experience_hypericarl_pascal_NHP" \
--baseline "hypericarl" \
--batch_size 128 \
--train_epochs 200 \
--benchmark "cifar100" \
--distil_type "mse" \
--lamb 0.02 \
--lr 0.1 \
--temperature 0.1 \
--n_experiences 1 \
--c 10 \
--evaluation "NHP" \
--embedding_dir "../embeddings/entailment/cifar100_pascal_epoch1500"