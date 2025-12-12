#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 20:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/egoobject_gdumb_pretrained/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "egoobject_gdumb_pretrained" \
--baseline "gdumb" \
--n_experiences 15 \
--batch_size 90 \
--train_epochs 3 \
--benchmark "egoobjects_challenge" \
--memory_size 3500 \
--enable_pretraining \
--pretrained_model "ResNet34_Weights.IMAGENET1K_V1" \
--fixed_backbone \
--n_trainable_layers 1 \
--lr_scheduler "cosineannealinglr" \
--lr 0.05