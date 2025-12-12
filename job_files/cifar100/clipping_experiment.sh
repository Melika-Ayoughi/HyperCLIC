#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 60:00:00
#SBATCH -o /home/XXXX-6/clvision-challenge-2022/output/baseline/clipping_exp/log.out
export PYTHONPATH=$PYTHONPATH:$HOME/clvision-challenge-2022/avalanche

module list
module load 2022
module load CUDA/11.6.0

cd clvision-challenge-2022/

for r in 0.1 0.5 1.0 2.0 3.0 10.0
do
  echo "running clipping with r: $r"
  python starting_template_instance_classification.py \
  --EXP_NAME "clipping_$r" \
  --baseline "hypericarl" \
  --batch_size 256 \
  --train_epochs 70 \
  --benchmark "cifar100" \
  --distil_type "mse" \
  --lamb 1 \
  --enable_clipping \
  --r $r
done