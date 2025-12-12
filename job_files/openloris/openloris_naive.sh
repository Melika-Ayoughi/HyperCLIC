#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 20:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/openloris_naive/log.out

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "openloris_naive" \
--baseline "naive" \
--batch_size 90 \
--train_epochs 3 \
--benchmark "openloris" \
--memory_size 1380 \
--lr_scheduler "cosineannealinglr" \
--lr 0.02 \
--openloris_factor "mixture-iros"