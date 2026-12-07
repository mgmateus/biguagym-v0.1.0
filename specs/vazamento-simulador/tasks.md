Status: aprovado

# vazamento-simulador — Tarefas

Base: `requirements.md` e `design.md` aprovados (2026-12-03). Testes T3–T6 ~~no notebook~~ **no cluster2 via `tools/teste_vazamento.sbatch`** (mudança de 2026-12-06 no design), com o biguasim 1.1.0 do clone
de treino e `HydroneGotoPilares-v0` + td3. A T8 é no cluster2 e depende do Slurm voltar. Todos os treinos ≤ 3000
passos (regra 2). Depois de cada tarefa que abre o simulador: conferir órfãos (`ps aux | grep -i -E
"biguasim|holodeck|unreal"`, regra 3) e registrar no `specs/vazamento-simulador/log.md`.

- [x] T1 — Preparar as branches (R7)
  - Repositório (worktree `.claude/worktrees/vazamento-simulador`, branch `spec/vazamento-simulador`): merge da
    `spec/rotacao-hydrone`, sem reescrever o histórico publicado.
  - Submódulo `biguagym`: criar a branch `spec/vazamento-simulador` a partir da `spec/rotacao-hydrone` dele (`364ba77`).
  - Criar `specs/vazamento-simulador/log.md`.
  - Verificação: `git branch --show-current` (repositório e submódulo) → `spec/vazamento-simulador`;
    `git merge-base --is-ancestor spec/rotacao-hydrone HEAD && echo ok` → `ok`;
    `git -C biguagym log --oneline -1` → `364ba77`.

- [x] T2 — Ferramentas de teste: `tools/monitor_sim.sh` e `tools/teste_close.py` (R2, R4)
  - `monitor_sim.sh <saida.csv> [intervalo]`: a cada 10 s, grava `hora, nº de processos Holodeck, VRAM usada (MB)`.
  - `teste_close.py`: `gym.make` → `close()` → `close()`; e `close()` num `BiguaGymEnv` criado com `__new__` (sem
    `_env`). Imprime o nº de processos Holodeck antes e depois.
  - Verificação: `bash -n tools/monitor_sim.sh`; `timeout 25 bash tools/monitor_sim.sh /tmp/x.csv` → 2–3 linhas com
    0 processos; `python -c "import ast; ast.parse(open('tools/teste_close.py').read())"` → sem erro.

- [x] T2b — `tools/teste_vazamento.sbatch` e worktree no cluster2 (mudança de 2026-12-06)
  - Script com `TESTE=base|close|r4r5|r6` e `COMMIT=<sha>`, como no design; worktree `~/vazamento-simulador` no cluster2.
  - Verificação: `bash -n tools/teste_vazamento.sbatch`; no cluster2, `git -C ~/vazamento-simulador log --oneline -1` e
    `git -C ~/vazamento-simulador/biguagym log --oneline -1` → os commits da branch.

- [x] T3 — ⏱ Linha de base, antes da correção (reproduz o vazamento)
  - Verificação: `python run.py env=HydroneGotoPilares-v0 agent=td3 num_train_steps=2000 eval_freq=500
    num_eval_episodes=1 runs=1 agent.learning_starts=500` + `monitor_sim.sh` → o nº de processos sobe +1 a cada
    avaliação (passos 0, 500, 1000, 1500 e a final: até 6) e a VRAM sobe junto. Se a VRAM (32 GB no cluster2) chegar
    a ~90%, interromper. Com ≥ 4 processos o vazamento já está demonstrado. CSV e conclusão no `log.md`.

- [x] T4 — `BiguaGymEnv.close()` encerra o simulador (submódulo) (R1, R2, R3)
  - Mudança do design §1 em `biguagym/core/base_env.py`; commit no submódulo.
  - Verificação: `python smoke_test.py --env HydroneGotoPilares-v0 --steps 50` → `summary.json` com
    `sim_alive_after_env_close: false`; `python tools/teste_close.py` → sem exceção e 0 processos no fim.

- [x] T5 — ⏱ `try/finally` em `Workspace.evaluate()` e `Workspace.train()` + ponteiro do submódulo (R3, R4, R5)
  - Mudanças do design §2 e §3 em `workspace.py`; commit no repositório com o novo ponteiro do submódulo.
  - Verificação:
    - o comando da T3 + monitor → processos ≤ 2 em todas as amostras; VRAM no fim ≈ VRAM depois da 1ª avaliação
      (± 300 MB);
    - `eval/eval_0.mp4` abre com `cv2.VideoCapture` e tem o nº de quadros do episódio (R3);
    - `python run.py ... num_train_steps=1000 eval_freq=500 runs=2` + monitor → durante a 2ª seed, só os processos
      dela; 0 processos depois que o `run.py` sai (R5).

- [x] T6 — ⏱ Tratador de SIGTERM/SIGHUP no `run.py` (R6)
  - Mudança do design §4; commit.
  - Verificação, com o comando da T3 + monitor, em três rodadas: `kill -INT <pid>` durante uma avaliação; `kill -TERM
    <pid>` durante o treino; `timeout -s TERM 90 python run.py ...` → em todas, 0 processos Holodeck ~15 s depois, e o
    `saida.log` mostra a saída (sem traceback de `atexit`).

- [x] T7 — Levar a correção para a branch de treino (R7)
  - Merge da `spec/vazamento-simulador` na `spec/rotacao-hydrone`, no submódulo e no repositório (worktree `goto`);
    push só no `origin` (fork `mgmateus`) e nos forks `ttszin`. Nunca em `hydrone-furg/*`.
  - Verificação: `git -C .claude/worktrees/goto log --oneline -3` mostra o merge; `grep -n "__on_exit__"
    biguagym/biguagym/core/base_env.py` (ou o caminho do submódulo na worktree `goto`) → presente; `git status` limpo.

- [x] T8 — ⏱ Teste do `-v1` + cuprl no cluster2 (R7) — **depende do Slurm voltar**
  - `git pull` no login e no cluster2 (via `srun`); job curto com `HydroneGotoPilares-v1`, `agent=cuprl`,
    `num_train_steps=3000 eval_freq=1000 agent.learning_starts=500` + monitor.
  - Verificação: processos ≤ 2 em todas as amostras; observação com a mesma forma; recompensa e perdas finitas
    (`train.log`), como no piloto de novembro.

- [x] T9 — ⏱ Verificar todos os critérios de aceitação do `requirements.md`
  - Verificação: tabela "Critérios de aceitação" preenchida no `log.md` (linha de base, R1–R7: comando, resultado,
    passou/falhou, CSV do monitor); nenhum processo órfão; resumo também no `TESTES.md`.
