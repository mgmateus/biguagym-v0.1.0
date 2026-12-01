#!/usr/bin/env bash
# Job do Slurm com as seeds do HydroneGotoPilares-v1 (cuprl, 5M passos) de um nó, uma fila por seed (lancar_goto_v1_5m.sh).
# Pede as 2 GPUs do nó: o Unreal renderiza sempre na GPU 0 e o PyTorch vai na GPU 1 (GPUS=1 da fila).
# Uso (no login):  sbatch -p titan -w 2titancluster --export=ALL,SEEDS="0 1 2" treinos/cluster/goto_v1_5m.sbatch
#SBATCH -J goto_v1_5m
#SBATCH -c 12
#SBATCH --gres=gpu:2
#SBATCH -o goto_v1_5m_%N_%j.out
cd "$HOME/biguagym-v0.1.0" || exit 1
echo "$(date +%F_%T) $(hostname) job $SLURM_JOB_ID seeds ${SEEDS:-?} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi -L
AGUARDAR=1 bash treinos/cluster/lancar_goto_v1_5m.sh
