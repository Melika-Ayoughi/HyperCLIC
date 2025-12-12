#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH--cpus-per-task=16
#SBATCH -t 5-00:00:00
#SBATCH -o /var/scratch/XXXX-6/output/clvision-challenge-2022/baseline/egoobject_icarl_1e/log.out

module load cuda11.7/toolkit
source /var/scratch/XXXX-6/anaconda_2022/etc/profile.d/conda.sh
conda activate clvision_env_conda
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche
cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "egoobject_icarl_1e" \
--baseline "icarl" \
--n_experiences 1 \
--batch_size 90 \
--train_epochs 100 \
--benchmark "egoobjects_challenge" \
--distil_type "softmax_crossentropy" \
--distil_type_ce "ce2" \
--lamb 1 \
--c 10 \
--evaluation "NCM" \
--embedding_dir "../embeddings/entailment/egoobject_entailment_dim64_150_50_separated_lr1_500e" \
--lr 0.1 \
--temperature 0.1 \
--emb_size 64