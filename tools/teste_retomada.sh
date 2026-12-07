#!/usr/bin/env bash
# Teste de queda e retomada (spec retomada-treino, R2, R3, R4, R5, R7, R10).
#
# 1. roda o treino num grupo de processos próprio;
# 2. "queda": kill -9 no grupo inteiro (o atexit não roda, como numa falta de energia) quando o train.log passa de
#    MATAR_EM, ou, com PAUSA=<s>, durante a pausa da gravação do checkpoint do passo PASSO_PAUSA (teste do R2);
# 3. roda o MESMO comando de novo e confere:
#    - linha "[retomada] seed S: passo P" no saida2.log, com P = o último checkpoint completo;
#    - o run termina (saída 0) e a curva da seed chega ao fim, com episode sem repetição, frame crescente e nenhum salto
#      maior que SALTO_MAX passos (um episódio perdido na queda);
#    - train.log e eval.log com linhas de antes e de depois da queda;
#    - nenhuma sobra (ckpt_*.tmp, checkpoint.novo) e um só ckpt_*;
#    - cuprl: o alpha logo depois da retomada continua do checkpoint (não volta ao init_temperature).
#
# Variáveis: ENV (FalsoGoto-v0), AGENTE (td3), STEPS (3000), FREQ (1000), EVAL (1500), MATAR_EM (2300),
#   PAUSA (vazio; ex.: 30), PASSO_PAUSA (2000), SALTO_MAX (400), RUNPY (tools/run_falso.py), DIR (pasta do teste,
#   obrigatória), EXTRA (args extras do run.py), PY (~/venv-biguagym/bin/python).
# Uso: DIR=/tmp/.../t10_td3 bash tools/teste_retomada.sh
#      ENV=HydroneGotoPilares-v1 AGENTE=cuprl RUNPY=run.py SALTO_MAX=2000 DIR=... bash tools/teste_retomada.sh  (real)
# Todos os runs ficam <= STEPS passos (regra 2 do CLAUDE.md: STEPS <= 5000).
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PY:-$HOME/venv-biguagym/bin/python}
ENV=${ENV:-FalsoGoto-v0}; AGENTE=${AGENTE:-td3}; STEPS=${STEPS:-3000}; FREQ=${FREQ:-1000}; EVAL=${EVAL:-1500}
MATAR_EM=${MATAR_EM:-2300}; PAUSA=${PAUSA:-}; PASSO_PAUSA=${PASSO_PAUSA:-2000}; SALTO_MAX=${SALTO_MAX:-400}
RUNPY=${RUNPY:-$REPO/tools/run_falso.py}; [ "${RUNPY#/}" = "$RUNPY" ] && RUNPY=$REPO/$RUNPY
DIR=${DIR:?defina DIR=<pasta do teste>}; EXTRA=${EXTRA:-}
[ "$STEPS" -le 5000 ] || { echo "STEPS > 5000: pergunte antes (regra 2)"; exit 2; }
case $ENV in *-v1) OBS=pixel ;; *-v2) OBS=range ;; *) OBS=state ;; esac
RUN=$DIR/logs/$AGENTE-$OBS/$ENV/run_0
nsim() { pgrep -c -f '[B]inaries/Linux/Holodeck'; }
mkdir -p "$DIR/curves"; cd "$DIR" || exit 1
CMD=("$PY" "$RUNPY" hydra/launcher=basic env="$ENV" agent="$AGENTE" num_train_steps="$STEPS" eval_freq="$EVAL"
     checkpoint_freq="$FREQ" num_eval_episodes=1 runs=1 agent.learning_starts=500 logs_path="$DIR/logs"
     curves_path="$DIR/curves" $EXTRA)
if [ -n "$PAUSA" ]; then QUEDA="PAUSA=$PAUSA no checkpoint do passo $PASSO_PAUSA"; else QUEDA="MATAR_EM=$MATAR_EM"; fi
echo "$(date +%T) teste_retomada: $ENV $AGENTE STEPS=$STEPS FREQ=$FREQ $QUEDA; simuladores: $(nsim)"

# --- 1ª execução e queda ---
BIGUAGYM_CKPT_PAUSA=$PAUSA setsid "${CMD[@]}" > "$DIR/saida1.log" 2>&1 &
pid=$!   # setsid: o pid é o líder do grupo
ultimo_passo() { grep -o '"step": [0-9]*' "$RUN/train.log" 2>/dev/null | tail -1 | grep -o '[0-9]*$' || echo 0; }
while kill -0 "$pid" 2> /dev/null; do
    if [ -n "$PAUSA" ]; then
        grep -q "dormindo .*ckpt_$(printf %07d "$PASSO_PAUSA").tmp" "$DIR/saida1.log" && break
    else
        [ "$(ultimo_passo)" -ge "$MATAR_EM" ] && break
    fi
    sleep 1
done
if ! kill -0 "$pid" 2> /dev/null; then echo "ERRO: o run acabou antes da queda (ver saida1.log)"; exit 1; fi
sleep 2
echo "$(date +%T) queda: kill -9 no grupo $pid no passo $(ultimo_passo); simuladores antes: $(nsim)"
kill -9 -- -"$pid"; wait "$pid" 2> /dev/null
sleep 5
echo "$(date +%T) depois da queda: $(ls "$RUN" | tr '\n' ' '); link -> $(readlink "$RUN/checkpoint" 2>/dev/null)"
echo "simuladores depois da queda: $(nsim) (os do run morto ficam órfãos sem o atexit; ver regra 3)"

# --- 2ª execução: o mesmo comando ---
"${CMD[@]}" > "$DIR/saida2.log" 2>&1
rc=$?
echo "$(date +%T) 2ª execução: saída $rc; simuladores: $(nsim)"
grep -h '^\[retomada\]\|^\[checkpoint\]' "$DIR/saida2.log"

# --- conferências ---
"$PY" - "$DIR" "$RUN" "$STEPS" "$SALTO_MAX" "$rc" "$AGENTE" "${PAUSA:+$((PASSO_PAUSA - FREQ))}" "$FREQ" "$MATAR_EM" <<'EOF'
import glob, json, math, os, re, sys
import pandas as pd
d, run, steps, salto, rc, agente, esperado, freq, matar = sys.argv[1:10]
steps, salto, rc, freq, matar = int(steps), int(salto), int(rc), int(freq), int(matar)
esperado = int(esperado) if esperado else (matar // freq) * freq
ok = True
def chk(nome, c, extra=''):
    global ok; ok &= bool(c); print(f'[{"ok" if c else "ERRO"}] {nome}' + (f' — {extra}' if extra else ''))
s2 = open(f'{d}/saida2.log').read()
m = re.search(r'\[retomada\] seed (\d+): passo (\d+)', s2)
chk(f'retomou do passo {esperado}', m and int(m.group(2)) == esperado, m.group(0) if m else 'sem linha [retomada]')
chk('2ª execução terminou com saída 0', rc == 0)
csv = glob.glob(f'{d}/curves/*.csv')[0]
df = pd.read_csv(csv); df = df[df['episode'] >= 0]
fr = df['frame'].tolist()
chk('curva: episode sem repetição', df['episode'].is_unique, f'{len(df)} episódios')
chk('curva: frame crescente', all(b > a for a, b in zip(fr, fr[1:])))
saltos = [b - a for a, b in zip(fr, fr[1:])]
chk(f'curva: maior salto <= {salto}', max(saltos) <= salto, f'maior salto {max(saltos)}')
chk('curva: chega ao fim', fr[-1] + 1 >= steps, f'último frame {fr[-1]}')
def passos(nome):
    return [json.loads(l)['step'] for l in open(f'{run}/{nome}') if l.strip()]
tl, el = passos('train.log'), passos('eval.log')
chk('train.log com linhas de antes e de depois da retomada', min(tl) < esperado and max(tl) >= steps - salto,
    f'{len(tl)} linhas, passos {min(tl)}..{max(tl)}')
chk('eval.log com linhas de antes e de depois', min(el) < esperado and max(el) >= steps - 1, f'passos {el}')
sobras = glob.glob(f'{run}/ckpt_*.tmp') + glob.glob(f'{run}/checkpoint.novo')
chk('nenhuma sobra (.tmp, checkpoint.novo)', not sobras, str(sobras))
chk('um só ckpt_*', len(glob.glob(f'{run}/ckpt_*')) == 1, str([os.path.basename(p) for p in glob.glob(f'{run}/ckpt_*')]))
if agente == 'cuprl':
    import torch
    ck = os.path.realpath(f'{run}/checkpoint')
    meta = json.load(open(f'{ck}/meta.json'))
    la = float(torch.load(f'{ck}/agente.pt', map_location='cpu', weights_only=False)['log_alpha'])
    linhas = [json.loads(l) for l in open(f'{run}/train.log') if 'alpha_value' in l]
    depois = [l for l in linhas if l['step'] > meta['passo']]
    if meta['passo'] == esperado and depois:
        a_ck, a_dep = math.exp(la), depois[0]['alpha_value']
        chk('cuprl: alpha depois da retomada continua do checkpoint', abs(a_dep - a_ck) <= abs(a_dep - 0.1) + 1e-9,
            f'checkpoint {a_ck:.5f}, 1º depois {a_dep:.5f}, init 0.1')
    else:
        print('[--] cuprl: checkpoint final não é o da retomada; conferência do alpha pulada')
print('teste_retomada:', 'OK' if ok else 'FALHOU')
sys.exit(0 if ok else 1)
EOF
