#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 10:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/egoobject_hypericarl_regnet_classifier/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "egoobject_hypericarl_regnet_classifier" \
--baseline "hypericarl" \
--n_experiences 15 \
--batch_size 90 \
--train_epochs 3 \
--benchmark "egoobjects_challenge" \
--distil_type "softmax_crossentropy" \
--distil_type_ce "ce2" \
--lamb 1 \
--c 10 \
--evaluation "NCM" \
--embedding_dir "../embeddings/entailment/egoobject_entailment_dim64_150_50_separated_lr1_500e" \
--lr 0.1 \
--temperature 0.1 \
--emb_size 64 \
--memory_size 3500 \
--enable_pretraining \
--pretrained_model "RegNet_X_16GF_Weights.IMAGENET1K_V2" \
--fixed_backbone \
--enable_clipping