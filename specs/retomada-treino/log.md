# retomada-treino — Log

## 2026-12-07 — fases 1–3
- Requisitos aprovados em 2026-12-03 (`0432806`); design escrito e aprovado em 2026-12-07 (`be98f2c`, `846da26`);
  tarefas aprovadas em 2026-12-07.

## 2026-12-07 — T1: preparar a branch
- Merge de `spec/rotacao-hydrone` (`1525649`, branch dos treinos de 1M, que já contém a `vazamento-simulador`) na
  `spec/retomada-treino`, sem conflitos e sem reescrever histórico. Submódulo em `363e19a` (o da correção do
  vazamento); a spec não muda o submódulo.
- Verificação:
  - `git branch --show-current` → `spec/retomada-treino`;
  - `git merge-base --is-ancestor spec/vazamento-simulador HEAD && echo ok` → `ok`;
  - `grep -c "finally" workspace.py` → `2`.
- Arquivos: `specs/retomada-treino/log.md` (novo), `tasks.md` (T1 marcada).

## 2026-12-07 — T2: parâmetros `checkpoint_freq` e `resume`
- `config/config.yaml`: `checkpoint_freq: 250000` (0 desliga) e `resume: true`, depois de `init_steps`, com comentário.
  Motivo: R1 (frequência escolhida pelo usuário em 2026-12-03) e R6 (`resume=false` força começar do zero).
- `config/config.py` (`Run`): os mesmos campos, para documentar o esquema.
- Ainda não têm efeito: o `Workspace` e o `run.py` passam a lê-los nas T8 e T9.
- Verificação:
  - `python run.py --cfg job hydra/launcher=basic | grep -E "checkpoint_freq|resume"` → `checkpoint_freq: 250000`,
    `resume: true`;
  - com `checkpoint_freq=0 resume=false` → `0` e `false` (os overrides do Hydra funcionam).
- O `--cfg job` importa o `logger.py`, que cria `crash.log`/`fault.log` no diretório atual (ignorados pelo git);
  apaguei os dois que o teste criou.

## 2026-12-07 — T3: `checkpoint.py` (estado do agente, do buffer e dos geradores aleatórios)
- Novo `checkpoint.py` (raiz), primeira parte (R1, R10):
  - `estado_agente`/`carregar_agente`: introspecção de `vars(agente)` (`nn.Module`, `Optimizer`, tensores soltos como
    `log_alpha`); carga no mesmo lugar (`load_state_dict`, `copy_`) para manter os pesos amarrados do CUPRL e a
    referência do `log_alpha_optimizer`. Atributo a mais ou a menos → `CheckpointInvalido`.
  - `salvar_buffer`/`carregar_buffer`: arrays com 1º eixo = `buffer_size`, só o trecho `[:n]`, um `.npy` cada;
    `buffer.json` com classe, `buffer_size`, `n`, `pos`/`full`/`frame` e forma/dtype de cada array; a carga confere
    tudo (R6) e copia com `mmap_mode='r'` para os arrays já alocados.
  - `estado_aleatorio`/`restaurar_aleatorio`: `random`, `np.random` global, torch CPU e CUDA, `action_space` e
    `env.unwrapped.rng`. Com outro nº de GPUs visíveis, restaura só a GPU atual.
  - `CheckpointInvalido(RuntimeError)`.
- Nota para a T5: o `torch.load` do estado aleatório precisa de `weights_only=False` (o estado do numpy tem ndarray).
- Verificação: `python -c "import checkpoint"` → sem erro (o teste funcional é a T4).

## 2026-12-07 — T4: `tools/teste_checkpoint.py` (teste de equivalência)
- Novo `tools/teste_checkpoint.py` (R1, R4, R10), sem simulador e na CPU:
  - monta o runner do harness (`make_runner`, config real do agente via `hydra.compose`) com um ambiente falso nas
    formas do HydroneGotoPilares: `-v0` (obs 12, ação 3) para td3/sac/ddpg; `-v1` (rgb 9×100×100 uint8, depth
    9×100×100 float32, state 9; ação 3) para cuprl;
  - `buffer_size = n = 300` e 400 transições (o buffer dá a volta: `full=True`, `pos=100`); 3 atualizações;
  - grava agente, buffer e geradores no disco, carrega num runner novo com outros pesos iniciais e compara tudo;
    depois faz mais uma atualização nos dois, com os mesmos sorteios, e compara de novo;
  - `--controle`: apaga o estado dos otimizadores depois da carga (controle negativo); a pasta temporária fica em
    `$TMPDIR` e é apagada no fim.
- Resultado (`CUDA_VISIBLE_DEVICES= python tools/teste_checkpoint.py --agente X`):

| Agente | Resultado | Saída | Observação |
|---|---|---|---|
| td3 | OK (6 arrays do buffer, alvos, 2 otimizadores) | 0 | gravação 0,05 s |
| sac | OK (inclui `log_alpha`) | 0 | |
| ddpg | OK | 0 | |
| cuprl | OK (9 arrays do PER, `frame=4`, prioridades; encoder amarrado; `log_alpha_optimizer` → `log_alpha`) | 0 | 38 s no total (CPU) |
| td3/ddpg `--controle` | FALHOU (92 diferenças: `*_optimizer.state` e pesos depois da atualização) | 1 | o teste detecta otimizadores não restaurados |

- A atualização depois da carga é idêntica bit a bit nos 4 agentes: a introspecção de `vars(agente)` cobre todo o
  estado que influencia o treino.
- A 1ª rodada gravou as pastas temporárias em `/tmp` (apagadas); as seguintes usaram o scratchpad (`TMPDIR`).
- Arquivos: `tools/teste_checkpoint.py` (novo).
