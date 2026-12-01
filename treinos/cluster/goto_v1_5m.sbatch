#!/usr/bin/env bash
# Job do Slurm com as seeds do HydroneGotoPilares-v1 (cuprl, 5M passos) de um nó, uma fila por seed (lancar_goto_v1_5m.sh).
# Pede as 2 GPUs do nó. GPUS=0 por padrão: no 2titancluster (driver 535) o Unreal não cria o dispositivo Vulkan quando o
# processo tem CUDA_VISIBLE_DEVICES=1 ("Vulkan device creation failed", testado em 2026-12-01); com 0 funciona. Assim o
# PyTorch e o Unreal ficam na GPU 0.
# Uso (no login):  sbatch -p titan -w 2titancluster treinos/cluster/goto_v1_5m.sbatch "1 2"
#                  sbatch -p v100 -w cluster1 treinos/cluster/goto_v1_5m.sbatch "0 3 4"
#SBATCH -J goto_v1_5m
#SBATCH -c 12
#SBATCH --gres=gpu:2
#SBATCH -o goto_v1_5m_%N_%j.out
export SEEDS=${1:-${SEEDS:-0 1 2 3 4}}
export GPUS=${GPUS:-0}
cd "$HOME/biguagym-v0.1.0" || exit 1
echo "$(date +%F_%T) $(hostname) job $SLURM_JOB_ID seeds $SEEDS GPUS=$GPUS CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi -L
AGUARDAR=1 bash treinos/cluster/lancar_goto_v1_5m.sh
