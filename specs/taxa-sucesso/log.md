# taxa-sucesso — Log

## 2026-12-08 — Fases 1–3
- Requisitos aprovados pelo usuário em 2026-12-08:
  - critério de sucesso escolhido por mim a pedido dele: Goto = `reached_goals >= 1`, os outros = `"success"`;
  - `num_eval_episodes: 20`;
  - branch a partir da `spec/retomada-treino`.
- Design e tarefas aprovados no mesmo dia.

## 2026-12-08 — T1: branch
- `spec/taxa-sucesso` criada a partir da `spec/retomada-treino` (`28f92ec`), no worktree
  `.claude/worktrees/taxa-sucesso`. Submódulo em `363e19a`.
- Verificação: `git branch --show-current` → `spec/taxa-sucesso`; `git merge-base --is-ancestor ccff5d8 HEAD` → 0.

## 2026-12-08 — T2: `sucesso.py`
- Novo `sucesso.py`:
  - `resultado_info(info, truncado)`: escalar, lista, numpy ou tensor; motivo `None` + truncado → `"timeout"`;
  - `sucesso(res)`: a definição do requirements;
  - `wilson(k, n)`;
  - `nome_motivo`;
  - `resumo(episodios)`;
  - `gravar_csv(caminho, linhas, colunas, acrescentar)`;
  - `COLUNAS_EVAL` e `COLUNAS_TREINO`.
- Novo `tools/teste_sucesso.py` (por enquanto só `--unidade`).
- Verificação: `~/venv-biguagym/bin/python tools/teste_sucesso.py --unidade` → 18/18 `[ok]`.
  - Wilson 10/20 = [0,299; 0,701].
  - O resumo dos 4 episódios da tabela deu taxa 0,5, alvos 0,75 e motivos timeout 2 / parede 1 / obstaculo 1.

## 2026-12-08 — T3: `FalsoGotoInfo-v0`
- `tools/env_falso.py`:
  - nova classe `FalsoGotoInfo` (herda `FalsoGoto` de estado), registrada como `FalsoGotoInfo-v0`;
  - `TABELA_INFO` com 4 episódios: (200, 0, timeout, truncado), (120, 2, parede, terminado), (80, 0, obstaculo,
    terminado), (200, 1, timeout, truncado);
  - o `reached_goals` cresce ao longo do episódio e o `termination_reason` só aparece no último passo, como no Goto;
  - `FalsoGoto-v0` e `FalsoGoto-v1` não mudaram.
- `tools/teste_sucesso.py --falso`:
  - 8 episódios do `gym.make('FalsoGotoInfo-v0')` iguais à tabela, duas voltas;
  - motivo só no último passo;
  - `FalsoGoto-v0` e `-v1` com as mesmas observações e recompensa de um `FalsoGoto` montado à mão (seed 7).
- Verificação: 3/3 `[ok]`.

## 2026-12-08 — T4: avaliação com taxa de sucesso
- `workspace.py`:
  - `_step_env` guarda o `info` em `self._ultimo_info` (iniciado com `None` no `__init__`); o retorno não mudou.
  - Novo `rodar_episodios(env, n, step, gravar_video=True)`: é o laço que estava no `evaluate`, mais o
    `resultado_info`/`sucesso` de cada episódio.
  - O `evaluate` chama `rodar_episodios` e registra, além dos campos antigos, `eval/success_rate`,
    `eval/mean_reached_goals` e `eval/reason_<motivo>` (só quando o ambiente informa). Também grava
    `eval/episodios_<passo>.csv`.
- `logger.py`: `COMMON_EVAL_FORMAT` com `('success_rate', 'SR', 'float')` no console.
- `tools/teste_sucesso.py --workspace` usa o `Workspace` real com agente e logger falsos (sem simulador):
  - `_step_env` devolve o mesmo que um `env.step` direto (130 passos) e `_ultimo_info == info`;
  - `evaluate` com 8 episódios do `FalsoGotoInfo-v0`: taxa 0,5, alvos 0,75, `reason_timeout` 4, `parede` 2,
    `obstaculo` 2, mais os campos antigos; `episodios_1500.csv` com 8 linhas;
  - `FalsoGoto-v0`, sem `info`: sem campos novos e sem erro; CSV com colunas de sucesso vazias.
- Na 1ª execução uma checagem falhou, e o erro estava no teste. O `_build_eval_env` já faz um `reset(seed=...)` e cada
  episódio faz outro, então o falso começa na 2ª linha da tabela. As contagens não mudam. Corrigi a ordem esperada
  no teste; o código não mudou.
- Verificação: `tools/teste_sucesso.py` (todos) → 27/27 `[ok]`.
