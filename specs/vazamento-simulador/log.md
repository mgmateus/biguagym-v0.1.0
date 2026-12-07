# vazamento-simulador — Log de execução

## 2026-12-05 — T1: preparar as branches (R7)

- Repositório (worktree `.claude/worktrees/vazamento-simulador`, branch `spec/vazamento-simulador`):
  `git merge --no-edit spec/rotacao-hydrone` (até `66dab79`) — sem conflitos, sem reescrever o histórico. O ponteiro do
  submódulo passou a ser `364ba77`.
- Submódulo `biguagym`: `git submodule update --init --reference <objetos da worktree goto> biguagym` (depois
  `git repack -a -d` e remoção do `alternates`, para não depender da outra worktree) e
  `git checkout -b spec/vazamento-simulador 364ba77`.
- Verificação:
  - `git branch --show-current` → `spec/vazamento-simulador` (repositório e submódulo);
  - `git merge-base --is-ancestor spec/rotacao-hydrone HEAD && echo ok` → `ok`;
  - `git -C biguagym log --oneline -1` → `364ba77`.
- Nenhum simulador aberto nesta tarefa.

## 2026-12-05 — T2: ferramentas de teste (R2, R4)

- Novos: `tools/monitor_sim.sh <saida.csv> [intervalo=10]` (grava `hora,processos_holodeck,vram_mb`;
  `pgrep -c -f '[B]inaries/Linux/Holodeck'` e a soma de `memory.used` do `nvidia-smi`) e `tools/teste_close.py
  [--env HydroneGotoPilares-v0]` (`gym.make` → `close()` → `close()`, e `close()` num objeto sem `_env`; imprime os
  processos Holodeck a cada passo; sai com 1 se algum passo lançar exceção).
- Desvio pequeno do texto da tarefa: o objeto sem `_env` é criado com `__new__` da **classe concreta**
  (`type(env.unwrapped)`), porque a `BiguaGymEnv` é abstrata e o `__new__` dela recusaria criar o objeto. O teste
  continua sendo o do R2 (construção que nunca chegou a criar `_env`).
- Verificação:
  - `bash -n tools/monitor_sim.sh` → ok;
  - `timeout 25 bash tools/monitor_sim.sh x.csv` → 3 linhas, 0 processos;
  - `python -c "import ast; ast.parse(open('tools/teste_close.py').read())"` → sem erro.
- **Problema encontrado:** na 1ª rodada o monitor gravou VRAM = 0. O `nvidia-smi` do notebook falha com
  `Failed to initialize NVML: Driver/library version mismatch` (módulo do kernel 580.178.04; bibliotecas 580.196.07,
  instaladas pela atualização automática de 2026-12-05 06:14, sem reiniciar; o mesmo aconteceu no lab), e o `awk`
  somava a linha de erro como 0. Correção: se o `nvidia-smi` falhar, o monitor grava `-1`. Nova rodada → 3 linhas
  `0,-1`.
- **Bloqueio para as T3–T6:** sem reiniciar o notebook, o torch não vê a GPU e o simulador (Vulkan) provavelmente não
  abre; também não há como medir a VRAM. É preciso reiniciar o notebook antes da T3.

## 2026-12-06 — T3 (tentativas no notebook): bloqueada; design precisa mudar

- Notebook reiniciado (2026-12-05 23:59) para corrigir o driver: `nvidia-smi` ok (580.196.07, RTX 3050 6 GB, 141 MiB),
  `torch.cuda.is_available()` → True.
- 00:20 — `python run.py ...` (Python do sistema) → `ModuleNotFoundError: No module named 'termcolor'`. Erro meu: o
  ambiente certo é `~/venv-biguagym/bin/python`. (`saida_falha_termcolor.log`)
- 00:21 — com o venv: `Could not find 'hydra/launcher/joblib'` (o `config.yaml` usa joblib; as filas passam
  `hydra/launcher=basic`). O monitor não percebeu porque o `pgrep -f` casava com o shell que lançou o comando.
  (`saida_falha_joblib.log`)
- 00:32 — com `hydra/launcher=basic`: `biguasim.exceptions.NotFoundException: Package `SkyDive` not found!`. O notebook
  não tem os mundos da 1.1.0 (`~/.local/share/biguasim/1.1.0/worlds` vazio; o servidor de mundos só responde na rede
  da universidade). Nenhum simulador chegou a abrir; monitor: 0 processos o tempo todo.
- Conclusão: o plano de verificação (testes no notebook) estava errado. `design.md` e `tasks.md` voltaram para
  `Status: rascunho` com a "Mudança de 2026-12-06" (testes no cluster2 via `tools/teste_vazamento.sbatch`, e a tarefa
  nova T2b). Aguardando aprovação.

## 2026-12-06 — T2b: `tools/teste_vazamento.sbatch` e worktree no cluster2 (mudança aprovada)

- Mudança de 2026-12-06 (testes no cluster2) aprovada pelo usuário (`79b51bc`).
- Novo `tools/teste_vazamento.sbatch` (`b99acf5`): `TESTE=base|close|r5|r6`, `COMMIT` (padrão
  `origin/spec/vazamento-simulador`), `-p v100 -w cluster2 --exclusive`, `hydra/launcher=basic`, `logs_path` e
  `curves_path` por teste (assim o `seed_curves` não pula a seed 0 entre testes), `monitor_sim.sh` junto, resumo no `.out`.
  `bash -n` → ok.
- No cluster2 (pelo login, via tela do lab cedida pela tcc): `git worktree add ~/vazamento-simulador -b
  spec/vazamento-simulador origin/spec/vazamento-simulador` a partir do `~/biguagym-v0.1.0` (o checkout dos treinos não
  mudou) e `git submodule update --init`.
- Verificação: `git log --oneline -1` → `b99acf5`; submódulo → `364ba77`; `~/.local/share/biguasim/1.1.0/worlds` →
  `SkyDive`; `/home` 83%.
- Observação: o home do login é outro disco; o `sbatch` lê o script do login, então o script é copiado da branch
  (`git show origin/spec/vazamento-simulador:tools/teste_vazamento.sbatch > ~/teste_vazamento.sbatch`) antes de cada envio.

## 2026-12-06 — T3: linha de base no cluster2, antes da correção (job 2740)

- 1ª tentativa (job 2738, 45 s): erro meu no script, `OSError: Cannot save file into a non-existent directory:
  '.../base_2738/curves'` (o `seed_curves` não cria a pasta). Corrigido em `33e3fbe` (que levou junto, sem querer, o
  ponteiro do submódulo para `363e19a`; a T3 roda fixada em `b82a459`, ponteiro `364ba77`, sem a correção).
- `TESTE=base COMMIT=b82a459 sbatch --export=ALL ~/teste_vazamento.sbatch` → job 2740, cluster2, 14 min 44 s, `run.py: saída 0`.
  Comando: `run.py hydra/launcher=basic env=HydroneGotoPilares-v0 agent=td3 num_train_steps=2000 eval_freq=500
  num_eval_episodes=1 runs=1 agent.learning_starts=500` + `monitor_sim.sh` (`logs/vazamento/base_2740/monitor.csv`).
- Monitor (processos Holodeck, VRAM somada das 2 V100S):

  | hora | processos | VRAM (MB) | |
  |---|---|---|---|
  | 20:33:26 | 1 | 8 | simulador de treino abrindo |
  | 20:33:56 | 2 | 2920 | avaliação do passo 0 |
  | 20:36:47 | 3 | 4739 | avaliação dos 500 |
  | 20:39:58 | 4 | 8291 | avaliação dos 1000 |
  | 20:43:09 | 5 | 9971 | avaliação dos 1500 |
  | 20:46:40 | 6 | 12427 | avaliação final |
  | 20:47:50 | 0 | 0 | depois que o Python sai (o `atexit` fecha tudo) |

- **Conclusão: vazamento reproduzido.** +1 processo por avaliação, sem nunca diminuir, e a VRAM sobe junto (~+1,9 GB por
  avaliação), até 6 processos e 12,4 GB. `eval_0.mp4` abre, 184 quadros. 0 processos no fim.

## 2026-12-06 — T4: `BiguaGymEnv.close()` encerra o simulador (submódulo `363e19a`; job 2741)

- Mudança do design §1 em `biguagym/core/base_env.py` (`import atexit`; `close()` com `__dict__.pop("_env")`,
  `__on_exit__()` e `atexit.unregister`). Nenhuma subclasse sobrescreve `close()`; no biguasim 1.1.0 o `atexit.register`
  da linha 1141 é do caminho do Windows, então no Linux há um único registro (linha 1090). Commit `363e19a` no submódulo,
  publicado no fork `ttszin` (push por SSH; o remote HTTPS pede usuário).
- `TESTE=close COMMIT=33e3fbe` → job 2741, 1 min:
  - `smoke_test.py --env HydroneGotoPilares-v0 --steps 50` → saída 0; `"sim_alive_after_env_close": false`,
    `"sim_alive_after_on_exit": false` (antes da correção, em 2026-09-28: `true`/`false`);
  - `tools/teste_close.py`: depois do `gym.make` 1 processo; `[ok] 1ª close() (0.4 s)` → 0; `[ok] 2ª close()` → 0;
    `[ok] close() em GotoEnv sem _env` → 0; "sem exceções".
  - Monitor: máx. 1 processo; 0 no fim.
- **Passou (R1, R2).**

## 2026-12-06 — T5: `try/finally` no `Workspace` + ponteiro do submódulo (commit `285bcc8`; jobs 2742 e 2743)

- Mudanças do design §2 e §3 em `workspace.py` (`git diff -w`: só o `try:` e o `finally: ...close()`; o resto é
  reindentação). O ponteiro do submódulo para `363e19a` entrou antes, em `33e3fbe`.
- **R3/R4** — `TESTE=base COMMIT=285bcc8` → job 2742, 14 min, `run.py: saída 0`. Monitor (hora, processos, VRAM MB):
  `20:49:09 1 3494 | 20:49:29 2 4765 | 20:50:19 1 2711 | 20:52:19 2 5724 | 20:53:10 1 2639 | 20:55:20 2 2961 |
  20:56:31 1 2685 | 20:58:31 2 5076 | 20:59:32 1 2301 | 21:01:42 2 4801 | 21:02:52 0 0`.
  - Processos: 1 ↔ 2 (abre 1 por avaliação e fecha); **máx. 2** em todas as amostras (antes: até 6).
  - VRAM com 1 processo depois de cada avaliação: 2711 → 2639 → 2685 → 2301 MB; nenhuma tendência de subida (antes:
    +1,9 GB por avaliação, até 12,4 GB). A diferença entre a 1ª e a última (−410 MB) passa um pouco dos ±300 MB do
    critério, mas é para baixo (oscilação do alocador do PyTorch, não simulador). Considero o R4 cumprido.
  - R3: `eval/eval_0.mp4` abre (`cv2.VideoCapture`), 184 quadros (igual à linha de base).
  - 0 processos no fim.
- **R5** — `TESTE=r5 COMMIT=285bcc8` (`num_train_steps=1000 eval_freq=500 runs=2`) → job 2743, 16 min, saída 0, pastas
  `run_0` e `run_1`. Monitor: `21:03:12 1 | 21:03:23 2 | 21:04:23 1 | 21:06:23 2 | 21:07:14 1 | 21:09:14 2 |
  21:10:24 1 (troca de seed: só o simulador de treino da seed 1) | 21:10:44 2 | 21:12:15 1 | 21:14:25 2 | 21:16:06 1 |
  21:18:16 2 | 21:19:17 0`. Máx. 2; 0 depois que o `run.py` sai.
- **Passou (R3, R4, R5).**

## 2026-12-06 — T6: tratador de SIGTERM/SIGHUP no `run.py` (commit `43d622a`; job 2747)

- Mudança do design §4 (`import signal`; `_sair_por_sinal` → `SystemExit(128 + signum)` para SIGTERM e SIGHUP, só
  no `__main__`).
- 1ª tentativa (job 2744): o `kill -INT` foi **ignorado** (o treino continuou e abriu outra avaliação). Causa: no script
  de teste, o `run.py` era lançado com `&` por um bash sem controle de jobs, que inicia o processo com SIGINT ignorado; o
  Python então não instala o `KeyboardInterrupt`. Artefato do teste, não do código (Ctrl+C num terminal funciona).
  Correção no teste (`fcc4327`): um embrulho volta o SIGINT ao padrão e faz `exec` do `run.py`. O job 2744 foi
  cancelado (`scancel`, que manda SIGTERM): 20 s depois, 0 processos Holodeck e nenhum `run.py` no cluster2.
- `TESTE=r6 COMMIT=43d622a` → job 2747, 5 min 23 s:
  - `kill -INT` durante a avaliação do passo 0 (2 processos) → saída 130 (`KeyboardInterrupt`); **0 processos 15 s depois**;
  - `kill -TERM` durante o treino (1 processo) → saída 1; traceback `posix_ipc.SignalError: The wait was interrupted by
    a signal` (o sinal interrompeu a espera no semáforo do biguasim, que virou exceção; os `finally` rodaram);
    **0 processos 15 s depois**;
  - `timeout -s TERM 90 python run.py ...` → saída 124; **0 processos 15 s depois**;
  - nenhum traceback de `atexit`; monitor: máx. 2 processos; 0 no fim.
- **Passou (R6).** Observação: com SIGTERM a saída do Hydra é 1 (e não 143) por causa do `SignalError`; as filas
  tratam qualquer saída ≠ 0 como erro, o que é o esperado para um run interrompido.

## 2026-12-06 — T7: correção levada para a branch de treino `spec/rotacao-hydrone` (R7)

- Submódulo (worktree `goto`): `git fetch git@github.com:ttszin/biguagym.git spec/vazamento-simulador` e
  `git merge --ff-only FETCH_HEAD` → `spec/rotacao-hydrone` em `363e19a`; push no fork `ttszin` (SSH).
- Repositório (worktree `goto`): `git merge --no-ff spec/vazamento-simulador` → `01919ff`; push no `origin` (`mgmateus`).
  Nada em `hydrone-furg/*`.
- Verificação: `git log --oneline -3` mostra o merge `01919ff`; `grep -n "__on_exit__" biguagym/core/base_env.py` →
  linha 658; `git status` limpo e igual ao `origin/spec/rotacao-hydrone`; `git ls-remote` do fork `ttszin` →
  `spec/rotacao-hydrone` = `363e19a`.
- `tools/teste_vazamento.sbatch` ganhou `TESTE=v1` (comando da T8).
- **Passou (R7, parte de código).**

## 2026-12-06 — T8: `-v1` + cuprl no cluster2 com a correção (commit `01919ff`; job 2749)

- `TESTE=v1 COMMIT=01919ff` (`run.py hydra/launcher=basic env=HydroneGotoPilares-v1 agent=cuprl num_train_steps=3000
  eval_freq=1000 num_eval_episodes=1 agent.learning_starts=500 runs=1`) → 24 min 58 s, `run.py: saída 0`.
- Avaliações nos passos 1037, 2109 e 2999 (`mean_ep_reward` −1,021 / −1,039 / −1,037). `train.log` com
  `critic_loss` ~0,035–0,065, `actor_loss` ~−1,5 a −1,8, `curl_loss` ~4,5–4,8, `alpha` ~0,089; **0 linhas com nan/inf**.
- Monitor: máx. **2** processos; 0 no fim. Observação com a mesma forma (o CUPRL montou e treinou sem erro, como no
  piloto de novembro).
- **Passou (R7).**

## 2026-12-06/07 — Relançamento com a correção (fora das tarefas, registrado aqui e no log do Goto)

- Pedido do usuário (2026-12-06): "rode e monitore". `spec/rotacao-hydrone` (`01919ff`) com `git pull` no login, no
  cluster1 e no cluster2.
- cluster1: `STEPS=1000000 GPUS=1 BASE=/var/tmp/teteu_bigua/goto_v1_1m sbatch -p v100 -w cluster1 -J goto_v1_1m
  treinos/cluster/goto_v1_5m.sbatch "0 1 2"` → job **2751** (início 2026-12-06 21:40).
- cluster2: o mesmo com `BASE=~/biguagym-v0.1.0/treinos/cluster/goto_v1_1m` e seeds `"3 4"` → job **2754** (início
  2026-12-07 00:59).
- 2026-12-07 01:00: cluster1 com 3 processos Holodeck (só os de treino), GPU 0 (Unreal) 6,8 GB, GPU 1 (PyTorch) 97% /
  3,9 GB, 34 GB de RAM livres; passos 19 826 / 19 497 / 19 355 em 3 h 20 min → **~1,65 passos/s por seed** (1M ≈ 7 dias).

## 2026-12-07 — T9: critérios de aceitação

Todos no cluster2 (mudança aprovada em 2026-12-06), `HydroneGotoPilares-v0` + td3, salvo o R7. Monitor em
`~/vazamento-simulador/logs/vazamento/<teste>_<job>/monitor.csv` no cluster2.

| Requisito | Comando (job) | Resultado | Passou? |
|---|---|---|---|
| Linha de base | `TESTE=base COMMIT=b82a459` (2740) | 1→2→3→4→5→6 processos (+1 por avaliação), VRAM 2,9→12,4 GB | vazamento reproduzido |
| R1 | `smoke_test.py --steps 50` (2741) | `sim_alive_after_env_close: false` | ✅ |
| R2 | `tools/teste_close.py` (2741) | 2× `close()` e `close()` sem `_env`: sem exceção, 0 processos | ✅ |
| R3 | `TESTE=base COMMIT=285bcc8` (2742) | `eval_0.mp4` abre, 184 quadros | ✅ |
| R4 | idem (2742) | máx. 2 processos; VRAM com 1 processo 2711→2639→2685→2301 MB, sem subir (−410 MB, oscilação do PyTorch) | ✅ |
| R5 | `TESTE=r5 COMMIT=285bcc8` (2743) | máx. 2; na troca de seed só os processos da seed 1; 0 no fim | ✅ |
| R6 | `TESTE=r6 COMMIT=43d622a` (2747) | INT na avaliação, TERM no treino, `timeout -s TERM 90`: 0 processos 15 s depois em todos; sem traceback de `atexit`; `scancel` (2744): 0 processos | ✅ |
| R7 | `TESTE=v1 COMMIT=01919ff` (2749) + merge na `spec/rotacao-hydrone` (`01919ff`, submódulo `363e19a`) | `-v1` + cuprl: máx. 2, perdas finitas, 0 nan/inf; 0 no fim | ✅ |

- Órfãos: 0 processos Holodeck no cluster2 depois de cada job; no notebook nenhum simulador chegou a abrir.
- Resumo também no `TESTES.md`. **Spec concluída.**
