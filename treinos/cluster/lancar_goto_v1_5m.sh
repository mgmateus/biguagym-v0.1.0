#!/usr/bin/env bash
# Lança as 5 seeds de 5M passos do HydroneGotoPilares-v1 (cuprl) no cluster2 EM PARALELO (pedido do usuário em 2026-12-01).
#
# A fila_cluster.sh roda as seeds de um mesmo ambiente uma depois da outra, porque o run.py escolhe a seed pelo CSV da
# curva (logger.seed_curves: última seed completa + 1). Com ~23 dias por run isso daria ~4 meses. Aqui cada seed s tem a
# sua própria fila, com OUT próprio (curves/logs separados), WORKERS=1. Para o run.py escolher a seed s sem alterar
# código, o CSV de curva da fila s começa com UMA linha marcando a seed s-1 como completa (frame = STEPS-1,
# episode_reward = 0, duration = 0, episode = -1). Ao juntar as curvas, descartar as linhas com episode == -1.
#
# Uso (no cluster2, na raiz do repositório):
#   nohup setsid bash treinos/cluster/lancar_goto_v1_5m.sh > ~/goto_v1_5m.log 2>&1 < /dev/null &
# Parar tudo: for f in treinos/cluster/goto_v1_5m/s*/fila.pgid; do kill -TERM -$(cat $f); done
set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CL=$REPO/treinos/cluster
BASE=${BASE:-$CL/goto_v1_5m}
ENV_ID=HydroneGotoPilares-v1
AGENTE=cuprl
STEPS=${STEPS:-5000000}
SEEDS=${SEEDS:-"0 1 2 3 4"}
ESPERA=${ESPERA:-120}          # segundos entre os inícios das filas (os simuladores não abrem juntos)
CURVA=${AGENTE//-/_}-pixel-${ENV_ID//-/_}.csv

cd "$REPO"
echo "$(date +%F_%T) git $(git --no-pager log --oneline -1 | cut -c1-60) | submódulo $(git -C biguagym --no-pager log --oneline -1 | cut -c1-60)"
for s in $SEEDS; do
    out=$BASE/s$s
    if [ -e "$out" ]; then echo "$(date +%T) $out já existe: seed $s não lançada"; continue; fi
    mkdir -p "$out/curves"
    printf 'ambiente,agente,seed\n%s,%s,%s\n' "$ENV_ID" "$AGENTE" "$s" > "$out/runs.csv"
    if [ "$s" -gt 0 ]; then
        printf 'episode,agent,observation_type,task,seed,frame,episode_reward,duration\n-1,%s,pixel,%s,%s,%s,0,0\n' \
            "$AGENTE" "${ENV_ID//-/_}" "$((s - 1))" "$((STEPS - 1))" > "$out/curves/$CURVA"
    fi
    RUNS=$out/runs.csv OUT=$out STEPS=$STEPS TIMEOUT=${TIMEOUT:-5184000} GPUS=${GPUS:-1} WORKERS=1 \
        MIN_RAM_MB=${MIN_RAM_MB:-8000} EXTRA=${EXTRA:-} \
        setsid bash "$CL/fila_cluster.sh" > "$out/fila.log" 2>&1 < /dev/null &
    echo "$(date +%T) seed $s: fila lançada (pid $!), saída em $out"
    sleep "$ESPERA"
done
echo "$(date +%T) disponível $(free -m | awk '/^Mem:/{print $7}') MB; simuladores $(pgrep -c -f '[B]inaries/Linux/Holodeck')"
echo FIM_LANCAMENTO
# Dentro de um job do Slurm (goto_v1_5m.sbatch) o job acaba quando este script sai e o Slurm mata as filas: esperar.
if [ "${AGUARDAR:-0}" = 1 ]; then wait; echo "$(date +%F_%T) FIM_FILAS"; fi
