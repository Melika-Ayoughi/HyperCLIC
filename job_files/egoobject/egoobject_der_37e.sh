#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 20:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/egoobject_gdumb_37e/log.out

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "egoobject_gdumb_37e" \
--baseline "gdumb" \
--n_experiences 37 \
--batch_size 90 \
--train_epochs 3 \
--benchmark "egoobjects_challenge" \
--memory_size 3500 \
--lr_scheduler "cosineannealinglr" \
--lr 0.05