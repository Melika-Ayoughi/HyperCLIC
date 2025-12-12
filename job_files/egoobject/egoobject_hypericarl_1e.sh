#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --time 60:00:00
#SBATCH --chdir=/home/mayough/
#SBATCH -o /home/mayough/output/clvision-challenge-2022/baseline/egoobbject_hypericarl_1e/log.out

pwd
export PATH=/usr/local/cuda-11.3/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.3/lib64:$LD_LIBRARY_PATH
source ~/anaconda3/etc/profile.d/conda.sh
conda activate clvision_env_conda
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "egoobbject_hypericarl_1e" \
--baseline "hypericarl" \
--n_experiences 1 \
--batch_size 100 \
--train_epochs 100 \
--benchmark "egoobjects_challenge" \
--distil_type "softmax_crossentropy" \
--distil_type_ce "ce2" \
--lamb 1 \
--c 10 \
--evaluation "NCM" \
--embedding_dir "./embeddings/entailment/egoobject_entailment_dim64_150_50_separated_lr1_500e" \
--lr 0.1 \
--temperature 0.1 \
--emb_size 64
