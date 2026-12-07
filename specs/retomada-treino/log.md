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
