#!/bin/bash
#SBATCH -p gpu_a100
#SBATCH --gpus=1
#SBATCH -t 20:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/core50_hyperspherical_lr01/log.out

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "core50_hyperspherical_lr01" \
--baseline "hypericarl" \
--n_experiences 15 \
--batch_size 90 \
--train_epochs 3 \
--benchmark "core50" \
--distil_type "softmax_crossentropy" \
--distil_type_ce "ce2" \
--lamb 1 \
--c 10 \
--evaluation "NCM" \
--lr 0.1 \
--temperature 0.1 \
--memory_size 1000 \
--core50_scenario "nc" \
--embedding_dir "../embeddings/hyperspherical/core50_maximum_separated.npy" \
--emb_size 49 \
--prototypes "hyperspherical"

