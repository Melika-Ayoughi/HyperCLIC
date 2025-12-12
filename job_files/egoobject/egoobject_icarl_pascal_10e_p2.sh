#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 60:00:00
#SBATCH -o /home/XXXX-6/clvision-challenge-2022/output/baseline/egoobject_icarl_pascal_10e_p2/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "egoobject_icarl_pascal_10e_p2" \
--baseline "icarl" \
--batch_size 128 \
--train_epochs 70 \
--benchmark "egoobjects_challenge"
--distil_type "softmax_crossentropy" \
--distil_type_ce "ce2" \
--lamb 1 \ ?
--c 10 \
--evaluation "NCM" \
--embedding_dir "../embeddings/entailment/?" \
--lr 0.1 \ ?
--temperature 0.1 \
--emb_size ?