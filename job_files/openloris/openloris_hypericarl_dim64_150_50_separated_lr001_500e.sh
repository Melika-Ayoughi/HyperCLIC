#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 20:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/openloris_hypericarl_dim64_150_50_separated_lr001_500e/log.out

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "openloris_hypericarl_dim64_150_50_separated_lr001_500e" \
--baseline "hypericarl" \
--batch_size 90 \
--train_epochs 3 \
--benchmark "openloris" \
--distil_type "softmax_crossentropy" \
--distil_type_ce "ce2" \
--lamb 1 \
--c 10 \
--evaluation "NCM" \
--lr 0.01 \
--temperature 0.1 \
--memory_size 1380 \
--openloris_factor "mixture-iros" \
--embedding_dir "../embeddings/entailment/openloris/openloris_entailment_dim64_150_50_separated_lr001_500e" \
--emb_size 64
