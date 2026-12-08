Status: aprovado

# taxa-sucesso — Tarefas

- [x] T1 — Branch `spec/taxa-sucesso` a partir de `spec/retomada-treino` (aprovado nos requisitos) e `log.md`
  - Verificação: `git branch --show-current` → `spec/taxa-sucesso`; `git merge-base --is-ancestor ccff5d8 HEAD` → 0
- [x] T2 — `sucesso.py`: `resultado_info`, `sucesso`, `resumo` (taxa, média de alvos, motivos, IC95% de Wilson),
  `gravar_csv` (R1, R2, R5)
  - Verificação: `python tools/teste_sucesso.py --unidade` → `info` escalar, numpy, tensor, sem chaves, com
    `"success"` e com `termination_reason=None` + truncado dão o resultado esperado; Wilson de 10/20 ≈ [0,30; 0,70]
- [x] T3 — `FalsoGotoInfo-v0` em `tools/env_falso.py` (tabela de 4 episódios do design)
  - Verificação: `python tools/teste_sucesso.py --falso` → 8 episódios com duração, `reached_goals` e
    `termination_reason` da tabela; `FalsoGoto-v0`/`-v1` sem mudança (mesmas obs com o mesmo `rng`)
- [x] T4 — `workspace.py`: `_step_env` guarda `_ultimo_info`; `rodar_episodios`; `evaluate` registra
  `success_rate`, `mean_reached_goals`, `reason_*` e grava `eval/episodios_<passo>.csv`; `SR` no console (R1, R2, R3, R5)
  - Verificação: `python tools/teste_sucesso.py --workspace` → `_step_env` devolve o mesmo de antes; `rodar_episodios`
    em 8 episódios do `FalsoGotoInfo-v0` → taxa 0,5, alvos 0,75, motivos 4/2/2; com `FalsoGoto-v0` → sem campos novos
- [x] T5 — Treino: `train/reached_goals`, `train/success` e `episodios_treino.csv` (`logger.py`:
  `registrar_episodio_treino`, apagado com `retomar=False`) (R4, R5)
  - Verificação: `run_falso.py env=FalsoGotoInfo-v0 agent=td3 num_train_steps=3000 eval_freq=1500
    num_eval_episodes=8` → `eval.log` com os valores do T4 nas 3 avaliações; `eval/episodios_<passo>.csv` com 8 linhas;
    `episodios_treino.csv` com os mesmos `frame` da curva e motivos ciclando; `train.log` com `reached_goals`/`success`.
    O mesmo com `env=FalsoGoto-v0` → sem campos novos, curva com as mesmas colunas
- [x] T6 — Retomada: `checkpoint.cortar_episodios_treino` chamado no `run.py` depois de `cortar_curva` (R6)
  - Verificação: `ENV=FalsoGotoInfo-v0 DIR=... bash tools/teste_retomada.sh` → OK, e `episodios_treino.csv` sem
    episódio repetido, frames crescentes, linhas depois do passo 2000 cortadas. Retomar de um checkpoint gravado pelo
    código de `spec/retomada-treino` (worktree `retomada-treino`) com o código novo → roda até o fim
- [ ] T7 — `num_eval_episodes: 20` em `config/config.yaml` e `config/config.py` (R9)
  - Verificação: `grep num_eval_episodes config/config.*` → 20; run falso de 3000 passos sem `num_eval_episodes` na
    linha de comando → `eval/episodios_<passo>.csv` com 20 linhas
- [ ] T8 — `tools/avaliar_sucesso.py` (configuração pelo caminho e `meta.json`, `Workspace` com logger mínimo,
  `best`/`last`/`checkpoint` com cópia dos pesos, `try/finally close()`, `resumo.json` + `episodios.csv` fora do run) (R7)
  - Verificação: no run do T5, `--modelo checkpoint|best|last --episodios 8` → taxa 0,5, alvos 0,75, motivos 4/2/2;
    `find <run> -newer <marca>` vazio; com `FalsoGoto-v1` + cuprl (`--modelo checkpoint`) → roda sem alocar o buffer
    de treino (RSS < 2 GB)
- [ ] T9 — Regressão
  - Verificação: `tools/teste_checkpoint.py` (td3, sac, ddpg, cuprl, `--disco`) OK; `tools/teste_retomada.sh` td3 e
    cuprl OK; nenhum processo de teste sobrando
- [ ] T10 — ⏱ Script no simulador real, no PC do lab, ao lado dos 2 treinos do Goto (R7, R8)
  - Verificação: `tools/avaliar_sucesso.py --run treinos/goto_v1_1m_lab/s0/.../run_0 --modelo best --episodios 20`
    (e seed 1) → taxa com IC95%; `free`/`nvidia-smi` antes/durante/depois (disponível > 3 GB); passos dos treinos
    crescendo; 0 simuladores do script no fim. Repetir para os modelos `best` do backup do cluster (seeds 0–4, ~120k),
    copiados para o lab. Tela do lab combinada com a sessão "tcc".
- [ ] T11 — ⏱ Verificar todos os critérios de aceitação do requirements.md; resumo no `TESTES.md`
  - Verificação: tabela de critérios preenchida no `log.md`; proposta ao usuário de relançar os treinos do lab com o
    código novo depois do checkpoint de 250k (retomam do checkpoint, `num_eval_episodes=20`)
