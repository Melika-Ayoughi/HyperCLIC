#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 60:00:00
#SBATCH -o /home/XXXX-6/clvision-challenge-2022/output/baseline/lr_exp/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

for lr in 0.01 0.1 1.0 1.5
do
  echo "running with learning rate: $lr"
  python starting_template_instance_classification.py \
  --EXP_NAME "lr_$lr" \
  --baseline "hypericarl" \
  --batch_size 256 \
  --train_epochs 70 \
  --benchmark "cifar100" \
  --distil_type "mse" \
  --lamb 0.02 \
  --lr $lr
done

