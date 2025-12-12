#!/bin/bash
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 20:00:00
cd /projects/0/gusr0423/dataset
wget http://vps.continualai.org/data/3rd_clvision_challenge/challenge_files_public.zip
unzip challenge_files_public.zip
cp /lisa_migration/project/XXXX-6/dataset/*.json /projects/0/gusr0423/dataset/
echo "finished"