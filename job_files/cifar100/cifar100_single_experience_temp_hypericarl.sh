#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 18:00:00
#SBATCH -o /home/XXXX-6/clvision-challenge-2022/output/baseline/single_hypericarl_temp_lr/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

for lr in 2.0 0.1
do
  echo "running with learning rate: $lr"
  echo "running with temperature: $t"
  python starting_template_instance_classification.py \
  --EXP_NAME "single_hypericarl_temp_0.1_lr_$lr" \
  --baseline "hypericarl" \
  --batch_size 256 \
  --train_epochs 200 \
  --benchmark "cifar100" \
  --distil_type "mse" \
  --lamb 0.02 \
  --lr $lr \
  --n_experiences 1 \
  --temperature 0.1
done