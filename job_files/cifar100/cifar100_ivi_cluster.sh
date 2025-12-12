#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --time 06:00:00
#SBATCH --chdir=/home/mayough/
#SBATCH -o /home/mayough/output/clvision-challenge-2022/baseline/test/log.out

pwd
export PATH=/usr/local/cuda-11.3/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.3/lib64:$LD_LIBRARY_PATH
source ~/anaconda3/etc/profile.d/conda.sh
conda activate clvision_env_conda
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "test" \
--baseline "hypericarl" \
--batch_size 128 \
--train_epochs 70 \
--benchmark "cifar100" \
--distil_type "softmax_crossentropy" \
--distil_type_ce "ce2" \
--lamb 1 \
--c 1 \
--evaluation "NCM" \
--lr 0.1 \
--embedding_dir "../embeddings/entailment/cifar100_tejaswi"
