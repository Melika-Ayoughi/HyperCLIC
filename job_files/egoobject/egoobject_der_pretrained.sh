#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 20:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/egoobject_der_pretrained_4/log.out

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "egoobject_der_pretrained_4" \
--baseline "der" \
--n_experiences 15 \
--batch_size 90 \
--train_epochs 3 \
--benchmark "egoobjects_challenge" \
--memory_size 3500 \
--lr_scheduler "cosineannealinglr" \
--enable_pretraining \
--pretrained_model "ResNet34_Weights.IMAGENET1K_V1" \
--fixed_backbone \
--n_trainable_layers 1 \
--lr 0.03 \
--seed 20324100