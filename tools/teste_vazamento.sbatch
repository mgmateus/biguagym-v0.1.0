#!/usr/bin/env bash
# Verificações da spec vazamento-simulador no cluster2 (mudança de 2026-12-06 no design: o notebook não tem os mundos
# da BiguaSim 1.1.0). Roda numa worktree própria (~/vazamento-simulador), sem mexer no checkout dos treinos.
#
# TESTE (obrigatório):
#   base  — T3/T5 (linha de base e R3/R4): run.py 2000 passos, eval_freq=500 + monitor; confere o eval_0.mp4 (R3)
#   close — T4 (R1/R2): smoke_test.py --steps 50 e tools/teste_close.py
#   r5    — T5 (R5): run.py 1000 passos, eval_freq=500, runs=2 + monitor
#   v1    — T8 (R7): HydroneGotoPilares-v1 + cuprl, 3000 passos, eval_freq=1000
#   r6    — T6 (R6): três rodadas (kill -INT numa avaliação, kill -TERM no treino, timeout -s TERM 90) e os processos
#           Holodeck 15 s depois de cada uma
# COMMIT (padrão origin/spec/vazamento-simulador): o que testar (git checkout --detach).
#
# Uso (no login 2titancluster):
#   TESTE=base sbatch --export=ALL ~/vazamento-simulador/tools/teste_vazamento.sbatch
# Resultados em ~/vazamento-simulador/logs/vazamento/<TESTE>_<job>/ (no cluster2) e resumo no .out do job.
# Todos os runs ≤ 3000 passos (regra 2 do CLAUDE.md).
#SBATCH -J vazamento
#SBATCH -p v100
#SBATCH -w cluster2
#SBATCH --exclusive
#SBATCH -c 16
#SBATCH --gres=gpu:2
#SBATCH -o vazamento_%j.out
TESTE=${TESTE:?defina TESTE=base|close|r5|r6}
COMMIT=${COMMIT:-origin/spec/vazamento-simulador}
REPO=$HOME/vazamento-simulador
PY=${PY:-$HOME/venv-biguagym/bin/python}
nsim() { pgrep -c -f '[B]inaries/Linux/Holodeck'; }

cd "$REPO" || exit 1
git fetch -q origin && git checkout -q --detach "$COMMIT" && git submodule update -q --init || exit 1
D=$REPO/logs/vazamento/${TESTE}_${SLURM_JOB_ID:-local}
mkdir -p "$D/curves"   # o seed_curves não cria a pasta
echo "$(date +%F_%T) $(hostname) TESTE=$TESTE git $(git log --oneline -1 | cut -c1-70) | submódulo $(git -C biguagym log --oneline -1 | cut -c1-50)"
echo "processos Holodeck no início: $(nsim)"
bash tools/monitor_sim.sh "$D/monitor.csv" 10 &
mon=$!
RUN=("$PY" run.py hydra/launcher=basic env=HydroneGotoPilares-v0 agent=td3 num_eval_episodes=1
     agent.learning_starts=500 logs_path="$D" curves_path="$D/curves")

espera_n() {  # $1=pid $2=nº de processos: espera até nsim >= $2 (ou o pid morrer); 0 se chegou
    while kill -0 "$1" 2> /dev/null; do [ "$(nsim)" -ge "$2" ] && return 0; sleep 1; done; return 1
}
sinal() {  # $1=nome $2=sinal $3=processos esperados antes do sinal $4=atraso depois de chegar neles
    # Processo em segundo plano de um bash sem controle de jobs nasce com SIGINT ignorado, e o Python então não instala
    # o KeyboardInterrupt (job 2744: o kill -INT foi ignorado). O embrulho volta o SIGINT ao padrão e faz exec do run.py.
    "$PY" -c 'import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execv(sys.argv[1], sys.argv[1:])' \
        "${RUN[@]}" num_train_steps=3000 eval_freq=500 runs=1 > "$D/saida_$1.log" 2>&1 &
    local pid=$!
    if espera_n "$pid" "$3"; then
        sleep "$4"
        echo "$(date +%T) $1: kill -$2 $pid com $(nsim) processos"
        kill -"$2" "$pid"
    fi
    wait "$pid"; local rc=$?
    sleep 15
    echo "$(date +%T) $1: saída $rc; processos Holodeck 15 s depois: $(nsim)"
}

case $TESTE in
base)
    "${RUN[@]}" num_train_steps=2000 eval_freq=500 runs=1 > "$D/saida.log" 2>&1
    echo "run.py: saída $?"
    v=$(find "$D" -name eval_0.mp4 | head -1)
    "$PY" -c "import cv2,sys; c=cv2.VideoCapture(sys.argv[1]); print('eval_0.mp4:', sys.argv[1], 'abre', c.isOpened(), 'quadros', int(c.get(cv2.CAP_PROP_FRAME_COUNT)))" "$v"
    ;;
close)
    "$PY" smoke_test.py --env HydroneGotoPilares-v0 --steps 50 --out "$D/smoke" > "$D/smoke.log" 2>&1
    echo "smoke_test: saída $?"
    grep -h '"sim_alive' "$D"/smoke/*/summary.json
    "$PY" tools/teste_close.py --env HydroneGotoPilares-v0 2>&1 | tee "$D/teste_close.log"
    ;;
r5)
    "${RUN[@]}" num_train_steps=1000 eval_freq=500 runs=2 > "$D/saida.log" 2>&1
    echo "run.py: saída $?"
    ;;
r6)
    sinal int INT 2 5          # durante a avaliação do passo 0 (treino + avaliação abertos)
    sinal term TERM 2 120      # a avaliação do passo 0 já fechou; no treino
    timeout -s TERM 90 "${RUN[@]}" num_train_steps=3000 eval_freq=500 runs=1 > "$D/saida_timeout.log" 2>&1
    rc=$?; sleep 15
    echo "$(date +%T) timeout: saída $rc; processos Holodeck 15 s depois: $(nsim)"
    grep -l "atexit\|Traceback" "$D"/saida_*.log 2> /dev/null | sed 's/^/com traceback: /'
    ;;
v1)  # T8 (R7): -v1 + cuprl, como nos treinos do artigo
    "$PY" run.py hydra/launcher=basic env=HydroneGotoPilares-v1 agent=cuprl num_train_steps=3000 eval_freq=1000 \
        num_eval_episodes=1 agent.learning_starts=500 runs=1 logs_path="$D" curves_path="$D/curves" > "$D/saida.log" 2>&1
    echo "run.py: saída $?"
    for f in $(find "$D" -name train.log -o -name eval.log); do echo "== $f"; tail -3 "$f"; done
    echo "linhas com nan/inf nos logs: $(find "$D" -name '*.log' ! -name 'saida*' -exec grep -ai -E '\bnan\b|\binf\b' {} + | wc -l)"
    ;;
*) echo "TESTE desconhecido: $TESTE"; kill "$mon"; exit 2 ;;
esac
sleep 15
echo "processos Holodeck no fim: $(nsim)"
kill "$mon"
awk -F, 'BEGIN {m = 0} NR > 1 && $2 > m {m = $2} NR > 1 {v = $3} END {print "monitor: máx. processos", m, "| VRAM no fim", v, "MB"}' "$D/monitor.csv"
echo "$(date +%F_%T) FIM_TESTE $D"
