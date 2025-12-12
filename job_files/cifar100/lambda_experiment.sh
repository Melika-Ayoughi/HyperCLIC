#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 15:10:00
#SBATCH -o /home/XXXX-6/clvision-challenge-2022/output/baseline/debug/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

for lambda in 100000.0 20000.0
do
  echo "running with lambda: $lambda"
  python starting_template_instance_classification.py \
  --EXP_NAME "lambda_$lambda" \
  --baseline "hypericarl" \
  --batch_size 256 \
  --train_epochs 70 \
  --benchmark "cifar100" \
  --distil_type "mse" \
  --lamb $lambda
done

