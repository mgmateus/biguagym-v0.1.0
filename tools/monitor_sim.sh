#!/usr/bin/env bash
# Amostra o nº de processos do simulador (binário Holodeck do BiguaSim) e a VRAM usada, para os critérios de aceitação
# da spec vazamento-simulador.
#
# Uso: bash tools/monitor_sim.sh <saida.csv> [intervalo_s=10]
#   Roda até ser interrompido (Ctrl+C, kill ou timeout). Uma linha por amostra:
#   hora,processos_holodeck,vram_mb   (vram_mb: soma das GPUs no nvidia-smi; -1 se ele falhar)
saida=${1:?uso: monitor_sim.sh <saida.csv> [intervalo_s]}
intervalo=${2:-10}
[ -s "$saida" ] || echo "hora,processos_holodeck,vram_mb" > "$saida"
while true; do
    n=$(pgrep -c -f '[B]inaries/Linux/Holodeck')
    # -1 se o nvidia-smi falhar (ex.: "Driver/library version mismatch" depois de atualizar o driver sem reiniciar)
    v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null) &&
        v=$(echo "$v" | awk '{s += $1} END {print (NR ? s : -1)}') || v=-1
    echo "$(date +%F_%T),${n:-0},${v:--1}" >> "$saida"
    sleep "$intervalo"
done
