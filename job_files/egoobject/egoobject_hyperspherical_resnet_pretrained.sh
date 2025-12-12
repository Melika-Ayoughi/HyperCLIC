#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 10:00:00
#SBATCH -o /home/XXXX-6/output/clvision-challenge-2022/baseline/egoobject_hyperspherical_resnet_pretrained/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

python starting_template_instance_classification.py \
--EXP_NAME "egoobject_hyperspherical_resnet_pretrained" \
--baseline "hypericarl" \
--n_experiences 15 \
--batch_size 90 \
--train_epochs 3 \
--benchmark "egoobjects_challenge" \
--distil_type "softmax_crossentropy" \
--distil_type_ce "ce2" \
--lamb 1 \
--evaluation "NCM" \
--prototypes "hyperspherical" \
--emb_size 1109 \
--temperature 0.1 \
--lr 0.1 \
--memory_size 3500 \
--embedding_dir "../embeddings/hyperspherical/prototypes1110.npy" \
--enable_pretraining \
--pretrained_model "ResNet34_Weights.IMAGENET1K_V1"