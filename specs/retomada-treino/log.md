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

## 2026-12-07 — T5: gravação atômica, `localizar`, `ler_meta`, `conferir`, `carregar`, `cortar_curva`, `descartar`
- `checkpoint.py`, segunda parte (R2, R3, R6, R9):
  - `salvar(run_dir, passo, runner, env, contadores, cfg)`: `ckpt_<passo>.tmp/` (agente.pt, buffer/, aleatorio.pt,
    workspace.json, config.yaml) → fsync de cada arquivo → `BIGUAGYM_CKPT_PAUSA` (só teste) → `meta.json` por último,
    com versão, passo, git, env, agente, seed, `buffer_size`, espaços e o tamanho de cada arquivo → `rename` →
    link `checkpoint` via `os.replace` → apaga os `ckpt_*` antigos → linha no `checkpoint.log` e no stdout
    (`[checkpoint] gravado passo N: X GB em Y s`, R9).
  - `localizar(run_dir)`: link → pasta; sem link, o `ckpt_*` completo mais recente; apaga `*.tmp`, `checkpoint.novo`
    e `ckpt_*` não escolhidos.
  - `ler_meta(ck)`: `meta.json` legível e tamanhos conferidos → senão `CheckpointInvalido` com o arquivo.
  - `conferir(meta, cfg, env)`: recusa env/agente/seed/`buffer_size`/espaços/versão diferentes; só avisa
    `num_train_steps`/`eval_freq` diferentes.
  - `carregar(ck, runner, env)`: agente (`map_location='cpu'`, `weights_only=False`), buffer, geradores; devolve os
    contadores; qualquer exceção vira `CheckpointInvalido`.
  - `cortar_curva(csv, seed, passo)`: tira as linhas da seed com `frame > passo` (temporário + `os.replace`).
  - `descartar(run_dir)`: move ckpt e link para `checkpoint_descartado_<data>/`.
- `tools/teste_checkpoint.py --disco`: 14 conferências numa pasta de run temporária. Resultado
  (`CUDA_VISIBLE_DEVICES= python tools/teste_checkpoint.py --agente td3|cuprl --disco`): **OK nos dois**, saída 0.
  - duas gravações → só `ckpt_0002000`, link nele, sem `.tmp`; `checkpoint.log` com 2 linhas;
  - sobras `.tmp`/`checkpoint.novo` apagadas; sem link → `ckpt_*` mais recente;
  - `buffer_size` 300→600 → "checkpoint incompatível… buffer_size: checkpoint 300, run 600"; `num_train_steps`
    diferente → 1 aviso;
  - `observations.npy` truncado em 1000 bytes → "buffer/observations.npy com 9928 bytes, esperado 10928 (truncado?)";
  - `cortar_curva` tira só a linha da seed 1 com frame 2600 (marcação da seed 0 intacta); `descartar` move tudo.
- Tamanho: cuprl com 225 transições → 302 MB em 1,1 s (notebook). Estimativa para o buffer cheio (10 000): ~5–6 GB
  por seed (a T13 mede).
- O teste de equivalência (T4) continua OK depois da mudança.

## 2026-12-07 — T6: `tools/env_falso.py` e `tools/run_falso.py`
- `tools/env_falso.py` (novo): registra `FalsoGoto-v0` (Box 12) e `FalsoGoto-v1` (Dict rgb 9×100×100 uint8, depth
  9×100×100 float32, state 9); ação Box(3); truncado em 200 passos; observações e recompensa do `self.rng`
  (re-semeado no `reset(seed=)`); gravação de vídeo/render/close sem efeito; ignora os kwargs do `run.py`.
- `tools/run_falso.py` (novo): registra os falsos e executa o `run.py` com `runpy.run_path(..., run_name='__main__')`.
  1ª versão importava `run` e chamava `run.main()`: o Hydra falhou com "Primary config module 'config' not found"
  (ele resolve `config_path` relativo ao script principal); trocado pelo `runpy`, que mantém também o tratamento de
  sinais do `run.py`.
- Verificação (no scratchpad, cwd próprio para os `crash.log`/`fault.log`):
  - `run_falso.py hydra/launcher=basic env=FalsoGoto-v0 agent=td3 num_train_steps=600 eval_freq=300
    num_eval_episodes=1 runs=1 agent.learning_starts=200 logs_path=… curves_path=…` → saída 0 em 18 s; curva com 3
    episódios (frames 200, 400, 599) + a linha inicial do passo 0 com `-inf` (comportamento já existente do harness).
  - o mesmo com `env=FalsoGoto-v1 agent=cuprl` → saída 0 em 1 min 48 s (RTX 3050 do notebook); 3 episódios; perdas
    finitas (`critic_loss` 6e-4, `actor_loss` -0,54, `curl_loss` 4,85); o único `-inf` do `train.log` é a mesma linha
    do passo 0.

## 2026-12-07 — T7: `logger.py` (seed_curves, MetersGroup/Logger, caminho_run)
- `seed_curves(..., tem_checkpoint=None)` (R5): se a última seed está incompleta e `tem_checkpoint(seed)` é verdadeiro,
  devolve a seed sem apagar as linhas dela; sem o parâmetro ou sem checkpoint, o comportamento é o de antes (docstring
  nova explica).
- `MetersGroup(..., retomar=False)` e `Logger(..., retomar=False)` (R7): com `retomar=True`, `train.log`/`eval.log`
  continuam em vez de ser apagados (o `_dump_to_file` já abre com `'a'`).
- `caminho_run(...)` (nova): o mesmo caminho do `make_log_dir`, sem criar pastas.
- Verificação (script curto no scratchpad, CSV de exemplo com a marcação da seed 0 e a seed 1 incompleta):
  seed incompleta com checkpoint → seed 1 e `md5sum` do CSV igual; sem checkpoint → seed 1 e linhas apagadas; chamada
  antiga (sem `tem_checkpoint`) → igual a antes; `MetersGroup(retomar=True)` mantém o `train.log`, `MetersGroup()`
  apaga; `caminho_run` não cria pastas e é igual ao `make_log_dir`. **T7 OK**, saída 0.
