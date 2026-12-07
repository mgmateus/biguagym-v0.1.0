Status: aprovado

# retomada-treino — Tarefas

Base: `requirements.md` (2026-12-03) e `design.md` (2026-12-07) aprovados. T2–T13 rodam no notebook, sem simulador:
o ambiente falso (`FalsoGoto-v0`/`-v1`) roda milhares de passos em segundos ou minutos, e nenhum teste passa de 5k
passos (regra 2). Só a T14 abre o simulador real (num nó do cluster, quando houver um livre). Cada tarefa vira um
commit na branch `spec/retomada-treino` e uma entrada no `specs/retomada-treino/log.md`. O submódulo `biguagym` não
muda.

- [x] T1 — Preparar a branch
  - Merge de `spec/rotacao-hydrone` (`1525649`, com a `vazamento-simulador`) na `spec/retomada-treino`, sem reescrever
    o histórico publicado. Criar `specs/retomada-treino/log.md`.
  - Verificação: `git branch --show-current` → `spec/retomada-treino`;
    `git merge-base --is-ancestor spec/vazamento-simulador HEAD && echo ok` → `ok`;
    `grep -c "finally" workspace.py` → 2.

- [x] T2 — Parâmetros `checkpoint_freq` e `resume` (R1, R6)
  - `config/config.yaml`: `checkpoint_freq: 250000` e `resume: true`; os mesmos campos em `config/config.py` (`Run`).
  - Verificação: `python run.py --cfg job hydra/launcher=basic | grep -E "checkpoint_freq|resume"` →
    `checkpoint_freq: 250000` e `resume: true`.

- [x] T3 — `checkpoint.py`: estado do agente, do buffer e dos geradores aleatórios (R1, R10)
  - `estado_agente`/`carregar_agente` (introspecção de `vars(agente)`: `nn.Module`, `Optimizer`, tensores; carga no
    mesmo lugar), `salvar_buffer`/`carregar_buffer` (um `.npy` por array, trecho `[:n]`, `buffer.json`, `mmap`),
    `estado_aleatorio`/`restaurar_aleatorio` (random, numpy, torch CPU e CUDA, `action_space`, `env.unwrapped.rng`).
  - Verificação: `python -c "import checkpoint"` → sem erro (o teste de verdade é a T4).

- [x] T4 — `tools/teste_checkpoint.py`: teste de equivalência (R1, R4, R10)
  - Monta o runner pelo `make_runner` com espaços falsos (formas do `-v0` e do `-v1`), enche o buffer, faz
    atualizações, salva, carrega num runner novo e compara. Depois, faz uma atualização nos dois com os mesmos sorteios.
  - Verificação: `python tools/teste_checkpoint.py --agente td3|sac|ddpg|cuprl` (CPU) → `OK` em todos:
    `torch.equal` nos `state_dict` (redes, alvos, otimizadores), `log_alpha`, buffer (`pos`, `full`, `frame`,
    prioridades), geradores, encoder amarrado (`is`), perdas e pesos iguais depois da atualização.

- [x] T5 — `checkpoint.py`: gravação atômica, `localizar`, `ler_meta`, `conferir`, `cortar_curva`, `descartar` (R2, R3, R6, R9)
  - Pasta `ckpt_<passo>.tmp` → `fsync` → `rename` → link `checkpoint` trocado com `os.replace`, `meta.json` por
    último com os tamanhos, limpeza das sobras, `checkpoint.log` com GB e segundos, `BIGUAGYM_CKPT_PAUSA` para o teste.
  - Verificação: casos novos no `teste_checkpoint.py`: salvar duas vezes → um só `ckpt_*` e nenhum `.tmp`; truncar um
    `.npy` → `CheckpointInvalido` com o nome do arquivo; `buffer_size` diferente em `conferir` → erro;
    `cortar_curva` num CSV de exemplo → só somem as linhas da seed com `frame > S`.

- [x] T6 — `tools/env_falso.py` e `tools/run_falso.py`
  - `FalsoGoto-v0` (Box) e `FalsoGoto-v1` (Dict `rgb`/`depth`/`state` com as formas do `HydroneGotoPilares-v1`),
    episódios de 200 passos, `self.rng`, `start_recording`/`stop_recording`/`render`/`close` sem efeito.
  - Verificação: `python tools/run_falso.py hydra/launcher=basic env=FalsoGoto-v0 agent=td3 num_train_steps=600
    eval_freq=300 num_eval_episodes=1 runs=1 agent.learning_starts=200 logs_path=… curves_path=…` → saída 0, curva
    com 3 episódios; o mesmo com `FalsoGoto-v1 agent=cuprl` → saída 0, perdas finitas.

- [x] T7 — `logger.py`: `seed_curves(tem_checkpoint=…)`, `Logger/MetersGroup(retomar=…)`, `caminho_run()` (R5, R7)
  - Verificação: script curto com CSV de exemplo: seed incompleta com `tem_checkpoint` verdadeiro → mesma seed e CSV
    inalterado (`md5sum`); sem checkpoint → linhas apagadas, como hoje. `MetersGroup(retomar=True)` mantém o arquivo;
    `retomar=False` apaga, como hoje.

- [x] T8 — `workspace.py`: checkpoint periódico e laço retomável (R1, R3, R4)
  - `checkpoint_freq`, `passo_inicial`, `retomado`, `_recomeco_sem_registro`, `self.max_average`; `flush_curve` +
    `checkpoint.salvar` no início da iteração múltipla de `checkpoint_freq`; sem avaliação nem checkpoint no passo da
    retomada.
  - Verificação: run da T6 (td3, 3000 passos, `checkpoint_freq=1000`) → `checkpoint.log` com os passos 1000 e 2000;
    só `ckpt_0002000/` e o link; sem `*.tmp`; com `checkpoint_freq=0` a curva tem as mesmas colunas e o mesmo nº de
    episódios de um run sem a mudança.

- [x] T9 — `run.py`: localizar, conferir, cortar a curva e carregar (R4, R6, R7)
  - Verificação: run da T8 interrompido com `kill -9` no passo ~2300 e repetido → `[retomada] seed 0: passo 2000` no
    `saida.log`, termina em 3000 com saída 0.

- [x] T10 — `tools/teste_retomada.sh` e testes de queda com o ambiente falso (R2, R3, R4, R5, R7, R10)
  - Roteiro: run → `kill -9` no grupo num passo escolhido → mesmo comando → conferências automáticas.
  - Verificação, td3 e cuprl:
    - curva: `episode` sem repetição, `frame` crescente, nenhum salto maior que um episódio além do perdido;
    - `train.log`/`eval.log` com linhas de antes e de depois da queda;
    - cuprl: `log_alpha` logo depois da retomada igual ao do checkpoint;
    - R2: `BIGUAGYM_CKPT_PAUSA=30` e `kill -9` durante a pausa do passo 2000 → retoma do 1000 e limpa o `.tmp`.

- [ ] T11 — Testes de recusa (R6)
  - Verificação: retomar com `agent.buffer_size` diferente e com um `.npy` truncado → erro claro, saída ≠ 0,
    `ls -lR` do run igual antes e depois; com `resume=false` → começa do 0 e o antigo vira `checkpoint_descartado_*`.

- [ ] T12 — Lançadores (R8)
  - `fila_cluster.sh`: `.erro` com o código, limpeza de `.erro` por sinal ou timeout com checkpoint, `RUNPY`.
    `lancar_goto_v1_5m.sh`: relança seed sem `.ok` e sem fila viva, `preparar()` idempotente, sem `.falhaN` com
    checkpoint, `ENV_ID`.
  - Verificação: `ENV_ID=FalsoGoto-v1 RUNPY=tools/run_falso.py STEPS=3000 EXTRA="checkpoint_freq=1000 …"
    SEEDS="0 1"` no notebook, `kill -9` em todos os grupos no meio e o mesmo comando de novo → "retomando", `md5sum`
    de `runs.csv` e da linha de marcação iguais, `.ok` nas duas seeds; `.erro` com 137 é limpo e com 1 continua.

- [ ] T13 — Custo do checkpoint (R9)
  - Verificação: `teste_checkpoint.py --agente cuprl --cheio` (10 000 transições com as formas do `-v1`) → tamanho e
    tempo no `checkpoint.log`; tempo < 2 min no notebook.

- [ ] T14 — ⏱ Critérios de aceitação e teste com o simulador real
  - Tabela dos critérios do `requirements.md` preenchida no `log.md` com os resultados das T4–T13.
  - Teste real (R4 com CUPRL): `tools/teste_retomada.sh` com `HydroneGotoPilares-v1` + cuprl, 3000 passos,
    `checkpoint_freq=1000`, `kill -9` no ~2300, num nó do cluster (~30 min). Precisa de um nó livre: hoje os jobs
    2751/2754 ocupam as duas GPUs dos dois nós. Se nenhum vagar, fica marcado como pendente e é feito na implantação
    (T15). Conferir órfãos depois (regra 3).
  - Verificação: tabela completa no `log.md`; 0 processos Holodeck meus depois do teste real.

- [ ] T15 — Implantação (decisão do usuário)
  - Merge da `spec/retomada-treino` na `spec/rotacao-hydrone`. Relançar ou não os runs de 1M com checkpoint é decisão
    do usuário (perde o que já andaram). Registro em `TESTES.md`.
  - Verificação: `git merge-base --is-ancestor spec/retomada-treino spec/rotacao-hydrone && echo ok` → `ok`;
    resumo no `TESTES.md`.
