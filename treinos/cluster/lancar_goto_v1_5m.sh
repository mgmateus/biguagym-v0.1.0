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
# Retomada (spec retomada-treino, R8): rodar o MESMO comando de novo depois de uma queda relança as seeds que não
# terminaram (sem .ok) e cuja fila não está viva; o run.py retoma do checkpoint. runs.csv e a linha de marcação da curva
# não são reescritos.
set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CL=$REPO/treinos/cluster
BASE=${BASE:-$CL/goto_v1_5m}
ENV_ID=${ENV_ID:-HydroneGotoPilares-v1}   # os testes da retomada usam FalsoGoto-v1 (com RUNPY=tools/run_falso.py)
AGENTE=cuprl
STEPS=${STEPS:-5000000}
SEEDS=${SEEDS:-"0 1 2 3 4"}
ESPERA=${ESPERA:-120}          # segundos entre os inícios das filas (os simuladores não abrem juntos)
CURVA=${AGENTE//-/_}-pixel-${ENV_ID//-/_}.csv

TENTATIVAS=${TENTATIVAS:-3}     # no titan, a 1ª seed de um job falhou 2x ao abrir o simulador de avaliação (semáforo de
FALHA_CEDO=${FALHA_CEDO:-1800}  # 30 s do biguasim); um run que dá erro em menos de FALHA_CEDO s é tentado de novo

preparar() {  # $1=seed $2=pasta. Idempotente: numa retomada, runs.csv e a marcação da curva ficam como estão
    mkdir -p "$2/curves"
    [ -f "$2/runs.csv" ] || printf 'ambiente,agente,seed\n%s,%s,%s\n' "$ENV_ID" "$AGENTE" "$1" > "$2/runs.csv"
    if [ "$1" -gt 0 ] && [ ! -f "$2/curves/$CURVA" ]; then
        printf 'episode,agent,observation_type,task,seed,frame,episode_reward,duration\n-1,%s,pixel,%s,%s,%s,0,0\n' \
            "$AGENTE" "${ENV_ID//-/_}" "$(($1 - 1))" "$((STEPS - 1))" > "$2/curves/$CURVA"
    fi
}

rodar_seed() {  # $1=seed: roda a fila da seed; se falhar cedo, guarda a pasta como .falhaN e tenta de novo
    local s=$1 out=$BASE/s$1 t ini
    for t in $(seq 1 "$TENTATIVAS"); do
        preparar "$s" "$out"
        ini=$(date +%s)
        echo "$(date +%F_%T) seed $s: tentativa $t" >> "$BASE/lancamento.log"
        RUNS=$out/runs.csv OUT=$out STEPS=$STEPS TIMEOUT=${TIMEOUT:-5184000} GPUS=${GPUS:-1} WORKERS=1 \
            MIN_RAM_MB=${MIN_RAM_MB:-8000} EXTRA=${EXTRA:-} \
            setsid bash "$CL/fila_cluster.sh" > "$out/fila.log" 2>&1 < /dev/null
        if ls "$out"/runs/*/.ok > /dev/null 2>&1; then
            echo "$(date +%F_%T) seed $s: concluída" >> "$BASE/lancamento.log"; return 0
        fi
        if [ -e "$out/logs/$AGENTE-pixel/$ENV_ID/run_$s/checkpoint" ]; then   # nunca mover uma pasta com checkpoint
            echo "$(date +%F_%T) seed $s: erro após $(( $(date +%s) - ini )) s; tem checkpoint: rode o lançador de novo para retomar" >> "$BASE/lancamento.log"
            return 1
        fi
        if [ $(( $(date +%s) - ini )) -ge "$FALHA_CEDO" ] || [ "$t" -ge "$TENTATIVAS" ]; then
            echo "$(date +%F_%T) seed $s: erro após $(( $(date +%s) - ini )) s, sem nova tentativa" >> "$BASE/lancamento.log"
            return 1
        fi
        echo "$(date +%F_%T) seed $s: erro cedo ($(( $(date +%s) - ini )) s), pasta guardada em $out.falha$t" >> "$BASE/lancamento.log"
        mv "$out" "$out.falha$t"
        sleep 60
    done
}

cd "$REPO"
mkdir -p "$BASE"
echo "$(date +%F_%T) git $(git --no-pager log --oneline -1 | cut -c1-60) | submódulo $(git -C biguagym --no-pager log --oneline -1 | cut -c1-60)"
for s in $SEEDS; do
    out=$BASE/s$s
    if [ -e "$out" ]; then
        if ls "$out"/runs/*/.ok > /dev/null 2>&1; then echo "$(date +%T) seed $s: já concluída (.ok), não lançada"; continue; fi
        if [ -f "$out/fila.pgid" ] && kill -0 -"$(cat "$out/fila.pgid")" 2> /dev/null; then
            echo "$(date +%T) seed $s: fila em andamento (pgid $(cat "$out/fila.pgid")), não lançada"; continue
        fi
        echo "$(date +%T) seed $s: pasta existe sem .ok e sem fila viva: retomando"
        echo "$(date +%F_%T) seed $s: retomando" >> "$BASE/lancamento.log"
    fi
    rodar_seed "$s" &
    echo "$(date +%T) seed $s: lançada (pid $!), saída em $out, registro em $BASE/lancamento.log"
    sleep "$ESPERA"
done
echo "$(date +%T) disponível $(free -m | awk '/^Mem:/{print $7}') MB; simuladores $(pgrep -c -f '[B]inaries/Linux/Holodeck')"
echo FIM_LANCAMENTO
# Dentro de um job do Slurm (goto_v1_5m.sbatch) o job acaba quando este script sai e o Slurm mata as filas: esperar.
if [ "${AGUARDAR:-0}" = 1 ]; then wait; echo "$(date +%F_%T) FIM_FILAS"; fi
