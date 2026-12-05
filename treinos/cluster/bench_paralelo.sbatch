#!/usr/bin/env bash
# Mede passos/s do HydroneGotoPilares-v1 + cuprl com N treinos em paralelo num nó, para escolher quantas seeds pôr
# por nó no relançamento de 1M passos (pedido do usuário em 2026-12-02: "a melhor configuração em paralelo para que
# rode no menor tempo possível").
#
# Para cada N em NS, roda N seeds ao mesmo tempo (lancar_goto_v1_5m.sh, uma fila por seed) com STEPS passos,
# learning_starts=500 e avaliação só no passo 0 (eval_freq grande: 2 simuladores por run, como depois da correção da
# spec vazamento-simulador). Um amostrador grava a cada 30 s o último passo da curva de cada seed em
# $BASE/amostras.csv; o passos/s útil é a inclinação depois do passo 1000 (agente já atualizando).
# Todos os runs ficam abaixo de 5k passos (regra 2 do CLAUDE.md).
#
# Uso (no login 2titancluster, na raiz do repositório):
#   sbatch -p v100 -w cluster2 treinos/cluster/bench_paralelo.sbatch          # NS="1 2 3", GPUS=1 (PyTorch na GPU 1)
#   NS="3" GPUS=0 sbatch -p v100 -w cluster2 --export=ALL treinos/cluster/bench_paralelo.sbatch
#SBATCH -J bench_goto
#SBATCH -c 16
#SBATCH --gres=gpu:2
#SBATCH -o bench_goto_%N_%j.out
NS=${NS:-"1 2 3"}
export GPUS=${GPUS:-1}
export STEPS=${STEPS:-2500}
export ESPERA=${ESPERA:-45}
export TENTATIVAS=1
export EXTRA="eval_freq=10000000 num_eval_episodes=1 agent.learning_starts=500"
cd "$HOME/biguagym-v0.1.0" || exit 1
RAIZ=treinos/cluster/bench_paralelo/$(hostname)_gpu${GPUS}_$(date +%m%d_%H%M)
mkdir -p "$RAIZ"
echo "$(date +%F_%T) $(hostname) NS=$NS GPUS=$GPUS STEPS=$STEPS git $(git --no-pager log --oneline -1 | cut -c1-50)"
nvidia-smi -L
for n in $NS; do
    export BASE=$PWD/$RAIZ/N$n
    export SEEDS=$(seq -s' ' 0 $((n - 1)))
    mkdir -p "$BASE"
    ( while sleep 30; do
          for s in $SEEDS; do
              f=$(ls "$BASE"/s$s/curves/*.csv 2>/dev/null | head -1)
              p=$( [ -n "$f" ] && awk -F, -v s=$s '$1 != -1 && $5 == s {p = $6} END {print p}' "$f" )   # pula a linha de marcação
              echo "$(date +%s),$n,$s,${p:-0},$(pgrep -c -f '[B]inaries/Linux/Holodeck'),$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr '\n' ' ' | tr ',' '/')"
          done >> "$BASE/amostras.csv"
      done ) &
    amostrador=$!
    echo "$(date +%T) N=$n: seeds $SEEDS"
    AGUARDAR=1 bash treinos/cluster/lancar_goto_v1_5m.sh > "$BASE/lancar.log" 2>&1
    kill "$amostrador"
    echo "$(date +%T) N=$n: fim; $(cat "$BASE"/lancamento.log | tr '\n' ' ')"
    sleep 30   # os simuladores do N anterior terminam de fechar
done
# Resumo: passos/s por seed entre o primeiro e o último ponto com passo >= 1000.
python3 - "$RAIZ" <<'EOF'
import csv, glob, sys, collections
for f in sorted(glob.glob(sys.argv[1] + '/N*/amostras.csv')):
    pts = collections.defaultdict(list)
    for t, n, s, p, *_ in csv.reader(open(f)):
        if int(p) >= 1000: pts[s].append((int(t), int(p)))
    v = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in ((l[0], l[-1]) for l in pts.values()) if b[0] > a[0]]
    if v: print(f"{f}: N={len(v)} por seed {['%.2f' % x for x in v]} total {sum(v):.2f} passos/s; 1M passos em {1e6 / min(v) / 86400:.1f} dias")
EOF
echo "$(date +%F_%T) FIM_BENCH"
