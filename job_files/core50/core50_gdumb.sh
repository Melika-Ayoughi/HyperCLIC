#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 20:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/core50_gdumb/log.out

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "core50_gdumb" \
--baseline "gdumb" \
--n_experiences 15 \
--batch_size 50 \
--train_epochs 3 \
--benchmark "core50" \
--memory_size 1000 \
--lr_scheduler "cosineannealinglr" \
--lr 0.05 \
--core50_scenario "nc"