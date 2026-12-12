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

## 2026-12-08 — T5: sucesso nos episódios de treino
- `logger.py`:
  - `Logger.episodios_treino_path` = `<run>/episodios_treino.csv`, apagado no início quando `retomar=False` (como o
    `train.log`);
  - `registrar_episodio_treino(linha)` acrescenta a linha na hora, com cabeçalho se o arquivo for novo.
- `workspace.py`:
  - `self._info_treino` guarda o `info` do passo de treino logo depois do `_step_env`. É preciso porque a avaliação
    roda **antes** do bloco de fim de episódio, na mesma iteração, e sobrescreve o `_ultimo_info`.
  - Novo `_registrar_sucesso_treino(step, truncado)`: `train/reached_goals` e `train/success` (se o ambiente
    informa) e a linha do CSV.
  - É chamado no fim de cada episódio (junto do `record_curve`, e não no episódio interrompido pela retomada) e no
    bloco final do treino.
- Runs (no notebook, td3, 3000 passos, `eval_freq=1500`, `num_eval_episodes=8`, `learning_starts=500`):
  `run_falso.py env=FalsoGotoInfo-v0 ...` e `env=FalsoGoto-v0 ...` → saída 0 nos dois.
- **`FalsoGotoInfo-v0`:**
  - `eval.log` com `success_rate` 0,5, `mean_reached_goals` 0,75 e `reason_timeout`/`parede`/`obstaculo`
    4/2/2 nas 3 avaliações;
  - `eval/episodios_{0,1500,2999}.csv` com 8 linhas cada;
  - `episodios_treino.csv` com os mesmos 21 `frame` da curva;
  - 19 episódios completos com alvos, motivos e durações da tabela, começando na 2ª linha (o `reset` inicial do
    harness conta um episódio do falso, como na avaliação);
  - `sucesso` = alvos ≥ 1;
  - `train.log` com `reached_goals`/`success`.
- **`FalsoGoto-v0`:** `eval.log` e `train.log` sem campos novos; `episodios_treino.csv` com os frames da curva e as
  colunas de sucesso vazias; curva com as mesmas 8 colunas de antes.
- **Notas:**
  - A 1ª linha de `episodios_treino.csv` (frame 0, sem `info`) é o "episódio 0" artificial que o harness já grava
    na curva no passo 0 (`done=True` inicial, recompensa `-inf`). Ela foi mantida para os dois arquivos se
    cruzarem linha a linha.
  - No `eval.log`, a avaliação do passo 1500 aparece com `step` 1600, porque os medidores de avaliação são gravados
    no próximo `dump` do treino (comportamento anterior). O CSV usa o passo real (1500).
  - Na conferência, duas checagens do roteiro erraram a ordem esperada (o mesmo deslocamento de 1 episódio). Os
    dados estavam certos e não houve mudança de código.
- Nenhum processo de teste sobrou.

## 2026-12-08 — T6: retomada
- `checkpoint.py`: `cortar_episodios_treino(csv, passo)` tira as linhas com `frame > passo`, com arquivo temporário
  + fsync + `os.replace`. Devolve 0 se o arquivo não existe (checkpoint anterior à spec).
- `run.py`: depois de `cortar_curva` (só depois de uma carga bem-sucedida), chama `cortar_episodios_treino` no
  `logger.episodios_treino_path`. A linha `[retomada]` ganhou `(N de episodios_treino.csv)` no fim (o prefixo que o
  `teste_retomada.sh` procura não mudou).
- **Queda e retomada:** `OMP_NUM_THREADS=4 ENV=FalsoGotoInfo-v0 DIR=.../ts6 bash tools/teste_retomada.sh`
  → `teste_retomada: OK` (10/10).
  - Queda no passo 2520, retomada do 2000, `3 de episodios_treino.csv` cortadas.
  - `episodios_treino.csv` com 22 linhas, sem episódio repetido, frames crescentes e iguais aos da curva.
- **Checkpoint antigo** (`t6b.sh` no scratchpad):
  - Run td3 + `FalsoGoto-v0` com o código da `spec/retomada-treino` (worktree `retomada-treino`), morto com `kill -9`
    logo depois do checkpoint do passo 2000 (sem `episodios_treino.csv`).
  - O mesmo comando com o código novo → saída 0, `[retomada] seed 0: passo 2000`. Curva com 16 episódios, sem
    repetição, até 2999. `episodios_treino.csv` criado na retomada, com as 5 linhas de 2200 a 2999.
- **Tentativas inválidas, antes do script:**
  - A 1ª usou o `FalsoGotoInfo-v0`, que o código antigo não tem, e o run antigo morreu ao montar o ambiente.
  - As 2 seguintes rodaram direto no shell da ferramenta, onde o `setsid` bifurca e o `$!` não é o treino (o mesmo
    problema da T11 da retomada). O run antigo seguiu até o fim, em paralelo com o novo, na mesma pasta.
  - Refeito como script (`bash t6b.sh`).
- Nenhum processo de teste sobrou.

## 2026-12-08 — T7: 20 episódios por avaliação (R9)
- `config/config.yaml:16` e `config/config.py:31`: `num_eval_episodes` passou de 5 para 20.
- Verificação:
  - `grep` → 20 nos dois arquivos.
  - Run falso de 1000 passos (`FalsoGotoInfo-v0`, td3, `eval_freq=1000`), **sem** `num_eval_episodes` na linha de
    comando → saída 0. `eval/episodios_0.csv` e `episodios_999.csv` com 20 episódios cada; `success_rate` 0,5 (20 =
    5 voltas da tabela de 4).

## 2026-12-08 — T8: `tools/avaliar_sucesso.py`
- Script novo, como no design:
  - agente, observação, ambiente e seed vêm do caminho do run; com `--modelo checkpoint`, confere o `meta.json`;
  - compõe a configuração com Hydra (`agent.buffer_size=100`) e passa pelo `_resolve_env` do `run.py`;
  - monta o `Workspace` com um logger mínimo e roda `rodar_episodios` dentro de `try/finally: env.close()`;
  - copia os pesos (`best`, `last` ou `checkpoint/agente.pt`) para `<saida>/pesos/` antes de carregar;
  - recusa uma pasta de saída dentro do run;
  - grava `episodios.csv` e `resumo.json` (taxa, IC95%, alvos, motivos, recompensa, passo do checkpoint, data dos
    pesos, commits, RSS máximo);
  - seed do ambiente 1000 por padrão; `--video` e `--cpu` opcionais.
- **Verificação no run do teste de retomada da T6** (`FalsoGotoInfo-v0`, td3, checkpoint do passo 2000), 8 episódios:

| `--modelo` | Sucesso | Alvos | Motivos | Recompensa média | RSS máx. |
|---|---|---|---|---|---|
| checkpoint (passo 2000) | 4/8 = 50% (IC95% 21,5–78,5%) | 0,75 (máx. 2) | timeout 4, parede 2, obstaculo 2 | −0,744 | 860 MB |
| best | 4/8 = 50% | 0,75 | 4/2/2 | −0,035 | 857 MB |
| last | 4/8 = 50% | 0,75 | 4/2/2 | −0,505 | 857 MB |

  - As recompensas diferentes mostram que cada modo carregou pesos diferentes. As taxas são iguais porque o
    resultado do falso não depende da ação.
  - `find <run> -newer <marca>` → 0 arquivos: nada foi escrito no run.
- **CUPRL + `FalsoGoto-v1`** (run do teste T10 da `retomada-treino`, checkpoint com `buffer_size` 10000),
  `--modelo checkpoint --episodios 3`:
  - saída 0, "o ambiente não informa reached_goals/termination_reason: sem taxa de sucesso";
  - RSS máximo de **1232 MB** (< 2 GB): o buffer de treino não foi alocado.

## 2026-12-08 — T9: regressão
Com `TMPDIR` no scratchpad e `OMP_NUM_THREADS=4`, todos com saída 0:

| Teste | Resultado |
|---|---|
| `tools/teste_checkpoint.py --agente td3/sac/ddpg/cuprl` | OK nos 4 (equivalência bit a bit depois de salvar e carregar) |
| `tools/teste_checkpoint.py --agente td3/cuprl --disco` | OK nos 2 |
| `tools/teste_retomada.sh`, td3 + `FalsoGoto-v0` | OK |
| `tools/teste_retomada.sh`, cuprl + `FalsoGoto-v1` | OK (cuprl: alpha depois da retomada continua do checkpoint — checkpoint 0.09285, 1º depois 0.09240, init 0.1) |

- Nenhum processo de teste sobrou.

## 2026-12-08 — T10 (em andamento): avaliação no simulador real, no PC do lab
- **Preparação no lab:** worktree `~/biguagym-taxa-sucesso` (`spec/taxa-sucesso`, `7182d0a`), com o submódulo em
  `363e19a` clonado com `--reference` do clone existente. O repositório dos treinos (`~/biguagym-v0.1.0`, branch
  `spec/retomada-treino`) não foi tocado.
- **Modelos do Goto cancelado no cluster:**
  - Extraídos do backup no login (`~/backup_goto_v1_1m_20261207/modelos`, só os `.pt` e o `eval.log`, 585 MB).
  - Copiados com `scp` para `~/goto_modelos_cluster` no lab: `actor_best.pt` das seeds 0–4.
- **12:45:** `tools/avaliar_sucesso.py --run <s0 do lab> --modelo best --episodios 20` em segundo plano
  (`~/aval_s0_best.log`). Monitor de RAM e simuladores a cada 10 s em `~/aval_mem.log` (1 h): 3 simuladores (2
  treinos + o script), ~4,8–5,2 GB disponíveis.
- **Fila no lab** (um de cada vez, depois do s0): s1 do lab e depois s0–s4 do cluster, todos `best` com 20
  episódios. Logs em `~/aval_s1_best.log` e `~/aval_cluster_s<k>_best.log`; `~/aval_fim.txt` marca o fim.
- **12:52:** a sessão do AnyDesk caiu e a janela do AnyDesk foi fechada ao tentar reconectar, então a tela do lab
  ficou inacessível daqui. Os resultados ainda não foram lidos. Os processos no lab rodam com `nohup` e não dependem
  do AnyDesk.
- **Achado:** no notebook, ~30 abas do Chrome em `anydesk.com/pt/encomendar`. O clique de reconexão do helper
  (`lab2.py`, ponto (1126, 667)) às vezes caía no botão "Subscribe..." da caixa "Session Closed", e não em "Retry".
  Nenhuma aba foi fechada por mim (o navegador é do usuário).
- **14:04–15:40:** a reconexão ao lab ficou em "Connecting…", com `desk_rt_ipc_error`. Às ~15:37 a sessão do tcc
  clicou em Retry e conectou por alguns segundos. A tela do lab mostrava alguém usando o PC (Google Agenda aberto),
  e a sessão foi fechada pelo usuário remoto ("closed by the remote user"). Não reconecto sem falar com o usuário.
  Os resultados da T10 ainda não foram lidos.
- **20:55 (leitura no lab):** o PC do lab reiniciou por volta das 15:03 (`uptime` às 20:57: `up 5:52`).
  - **Avaliação:** `~/aval_s0_best.log` termina só com os avisos do simulador. A avaliação da seed 0 começou às 12:45
    e não terminou em ~2h18 com 20 episódios, então pode ter travado (ainda não sei). Os outros logs da fila nem foram
    criados.
  - **Treinos:** nenhuma pasta `checkpoint*` em `treinos/goto_v1_1m_lab/s*`, porque o reinício veio antes do 1º
    checkpoint (250k, previsto para ~18:30). O `best_models` da s0 é das 21:36 de 07/12.
  - Os treinos do Goto no lab (seeds 0 e 1) e a fila de avaliações morreram no reinício. Nada foi relançado.
  - **T10 continua aberta:** nenhuma taxa de sucesso real foi medida.

## 2026-12-10 — Teste de velocidade do Goto no notebook (pedido do usuário: "E até quando ficaria se rodássemos no notebook?" → "Sim")
- **Motivo:** o PC do lab ficou indisponível (outra pessoa usando, sem querer acesso remoto). Antes de propor o
  notebook para o Goto 1M, medir a velocidade e a RAM com 2000 passos.
- **Comando:** `~/venv-biguagym/bin/python run.py env=HydroneGotoPilares-v1 agent=cuprl num_train_steps=2000 runs=1
  eval_freq=100000 num_eval_episodes=1 hydra/launcher=basic`. Monitoramento a cada 10 s em
  `scratchpad/bench_nb/mem.log`.
- **Resultado:** falhou ao abrir o ambiente, antes do simulador:
  `biguasim.exceptions.NotFoundException: Package 'SkyDive' not found!`
  (em `packagemanager.get_binary_path_for_package`).
  - **Causa:** o notebook não tem mundos da 1.1.0: `~/.local/share/biguasim/1.1.0/worlds` está vazio, e o SkyDive de
    21 GB é o da 1.0.0. O servidor de mundos só responde na rede da universidade, e o disco tem 9,8 GB livres (98%).
- **Limpeza:** 0 processos do simulador. Removido o `curves/cuprl-pixel-HydroneGotoPilares_v1.csv` vazio que o run
  criou. Nada foi instalado nem alterado.

## 2026-12-12 — Limpeza do disco do notebook (pedido do usuário: "pode limpar o que não for útil do armazenamento")
- **Apagado:**
  - `~/.local/share/biguasim/1.0.0/worlds/SkyDive.backup_20260821_045522` (1,5 GB) e `.../SkyDive_broken_biguasim_repack`
    (1,4 GB). Eram duas cópias com `"name": "SkyDive"`, já anotadas no TESTES.md como risco (o `os.listdir` podia
    escolher uma delas no lugar do SkyDive bom).
  - `~/.cache/pip`.
- **Mantido:** `SkyDive` (1.0.0, 21 GB, usado pelo `~/biguasim` do notebook), `SkyDive_test` e `Hydrone`. O cache do
  Chrome ficou, porque o Chrome estava aberto. O instalador `opera-stable_*.deb` dos Downloads também ficou, porque o
  `dpkg` não mostra o Opera instalado.
- **Disco:** de 5,8 para 8,6 GB livres.
- **Ainda bloqueia o treino no notebook:** o SkyDive 1.1.0. O notebook está na rede de casa (192.168.0.x) e não
  alcança o servidor de mundos (10.228.0.40) nem o cluster (10.230.108.173).

## 2026-12-12 — Tentativa de rodar o Goto no notebook com o mundo 1.0.0 (pedido: "Dê um jeito de rodar aqui")
- **Ideia:** o BiguaSim 1.1.0 lê os mundos de `$HOLODECKPATH/1.1.0/worlds`. Criei `~/biguasim_hp_notebook/1.1.0/worlds/SkyDive`
  como link para o SkyDive 1.0.0, sem mexer na pasta compartilhada.
- **Smokes** (`HOLODECKPATH=~/biguasim_hp_notebook ~/venv-biguagym/bin/python smoke_test.py --env <id> --steps 100|200`):

  | Ambiente | Resultado |
  |---|---|
  | `DjiMatriceLand-v0` | ok, 16,2 passos/s (o código 1.1.0 conversa com o binário 1.0.0) |
  | `HydroneGotoPilares-v1` | `posix_ipc.BusyError: Semaphore is busy` no 1º `tick` do `reset` (`biguasimclient.py:84`) |
  | `HydroneGotoPilares-v0` | mesmo erro (as câmeras não são a causa) |
  | `HydroneNav-v0` | mesmo erro (os pilares não são a causa) |

- **Conclusão:** o binário do mundo 1.0.0 não cria o agente `Hydrone`, que só existe a partir da 1.1.0 (o
  `~/biguasim` 1.0.0 nem tem a classe). Não há como treinar o Hydrone no notebook sem o mundo 1.1.0.
- **Procura no disco:** `~/leva/SkyDive.tar.zst` (1,3 GB, de 2/10) e `~/biguasim/biguasim_docs/packages/SkyDive.zip`
  também são da 1.0.0. Não há perfil de VPN no notebook.
- **Achado:** dois `Holodeck` órfãos (pids 1084613 e 1084741, pai = systemd, do pacote `Hydrone` 1.0.0), abertos em
  10/12 às 10:03, ocupando ~3 GB de RAM. Não fui eu; não mexi.
- **Limpeza:** link e pasta `~/biguasim_hp_notebook` removidos. Saídas dos smokes copiadas para o scratchpad e
  `smoke_results/DjiMatriceLand-v0/summary.json` restaurado. 0 simuladores meus.
