#!/bin/bash
#SBATCH -p gpu_a100
#SBATCH --gpus=1
#SBATCH -t 10:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/core50_complicated_der_mem150/log.out

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "core50_complicated_der_mem150" \
--baseline "der" \
--n_experiences 15 \
--batch_size 50 \
--train_epochs 3 \
--benchmark "core50" \
--lr_scheduler "cosineannealinglr" \
--lr 0.03 \
--core50_scenario "nc" \
--memory_size 150