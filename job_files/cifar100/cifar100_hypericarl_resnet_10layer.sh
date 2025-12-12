#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 02:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/cifar100_hypericarl_resnet_10layer_last/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "cifar100_hypericarl_resnet_10layer_last" \
--baseline "hypericarl" \
--batch_size 128 \
--train_epochs 6 \
--benchmark "cifar100" \
--distil_type "mse" \
--distil_type_ce "ce2" \
--n_experiences 10 \
--lamb 0.00786 \
--c 10 \
--evaluation "NCM" \
--embedding_dir "../embeddings/entailment/cifar100_pascal_epoch1500" \
--lr 0.01 \
--temperature 0.1 \
--emb_size 64 \
--enable_pretraining \
--pretrained_model "ResNet34_Weights.IMAGENET1K_V1" \
--fixed_backbone \
--n_trainable_layers 10
