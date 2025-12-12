#!/bin/bash
#SBATCH -p gpu_a100
#SBATCH --gpus=1
#SBATCH -t 10:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/core50_complicated_hypericarl_dim64_150_50_mem150_pretrained/log.out

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "core50_complicated_hypericarl_dim64_150_50_mem150_pretrained" \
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
--lr 0.01 \
--temperature 0.1 \
--memory_size 150 \
--core50_scenario "nc" \
--embedding_dir "../embeddings/entailment/core50/core50_complicated_entailment_dim64_150_50" \
--emb_size 64 \
--enable_pretraining \
--pretrained_model "ResNet34_Weights.IMAGENET1K_V1" \
--fixed_backbone \
--n_trainable_layers 1