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

## 2026-12-07 — T8: `workspace.py` (checkpoint periódico e laço retomável)
- `__init__`: `self.cfg`, `self.checkpoint_freq` (PPO → desligado com aviso, fora do escopo), `self.passo_inicial`,
  `self.retomado`, `self._recomeco_sem_registro`, `self.max_average` (era local de `train()`).
- Novos `salvar_checkpoint(step)` (`flush_curve` + `checkpoint.salvar` com passo, episódio, `max_episode_reward`,
  `max_average`, `flops_profiled`) e `carregar_checkpoint(ck)` (restaura e marca a retomada).
- `train()`: laço a partir de `passo_inicial`; no passo da retomada não avalia nem grava checkpoint; o 1º fim de
  episódio depois da retomada só faz `reset` (não registra o episódio interrompido nem incrementa o número); checkpoint
  no início da iteração múltipla de `checkpoint_freq` (depois da avaliação e do fim de episódio, antes da ação).
- Verificação (scratchpad `t8`, td3 + `FalsoGoto-v0`, 3000 passos, `eval_freq=1500`, CPU, `OMP_NUM_THREADS=4`; 3 runs:
  código antigo (`git archive spec/rotacao-hydrone`), novo com `checkpoint_freq=0`, novo com `checkpoint_freq=1000`):
  - os 3 terminam com saída 0; curvas com as mesmas colunas, 16 linhas e os mesmos `frame`;
  - `checkpoint_freq=1000`: `checkpoint.log` com "gravado passo 1000: 0.004 GB em 0.1 s" e "passo 2000"; na pasta só
    `ckpt_0002000/` e o link `checkpoint -> ckpt_0002000`; nenhum `.tmp`.
- **Achado (anterior à spec):** as recompensas são iguais nos 3 runs só nos 2 primeiros episódios (ações aleatórias do
  `action_space`, que tem semente) e divergem depois, **inclusive entre o código antigo e o novo sem checkpoint**. O
  harness não chama `torch.manual_seed` nem `np.random.seed` em lugar nenhum (`grep` em run.py, workspace.py, utils.py,
  logger.py, src/agents): os pesos iniciais das redes e os sorteios do buffer mudam a cada execução, mesmo com a mesma
  seed. Consequência: não dá para provar bit a bit que o checkpoint não muda o caminho do treino (a T4 prova que a
  gravação não altera o estado), e as seeds do artigo hoje só controlam o ambiente e o aquecimento. Fica como
  sugestão de spec à parte (semear torch/numpy/random pela seed do run), a decidir com o usuário.
- 1ª tentativa da comparação: 3 processos sem limite de threads na CPU (carga 38, ~800 passos em 13 min); parada e
  refeita com 4 threads cada. Ao parar, um `pkill -f` com o caminho do teste acertou o próprio shell da ferramenta
  (sem efeito nos treinos; nenhum processo de teste sobrou).

## 2026-12-07 — T9: `run.py` (localizar, conferir, carregar e cortar a curva)
- `Experiment.__init__`: `seed_curves(..., tem_checkpoint=…)`: com `resume=true`, a seed incompleta que tem checkpoint
  (`checkpoint.localizar(..., limpar=False)` no `caminho_run` da seed) é retomada sem apagar as linhas (R5).
- `Experiment._checkpoint_do_run(cfg, env, idx)`: `resume=false` → `checkpoint.descartar` (move, não apaga) e começa
  do zero; senão `localizar` (limpa sobras) → `ler_meta` → ignora checkpoint com passo >= `num_train_steps` →
  `conferir` (avisos impressos).
- `Experiment.train`: `CheckpointInvalido` (na conferência ou na carga) → `env.close()` (o Workspace ainda não fecha
  esse simulador), mensagem `[retomada] ERRO, retomada recusada (nada foi apagado): …` no stderr e `SystemExit(3)`;
  `Logger(..., retomar=ck is not None)`; `workspace.carregar_checkpoint(ck)`; **só depois** da carga dar certo,
  `cortar_curva` (uma recusa não apaga nada) e a linha `[retomada] seed S: passo P de <ck>; N linhas da curva depois
  dele descartadas` (R7).
- Verificação com `tools/teste_retomada.sh` (td3 + `FalsoGoto-v0`, 3000 passos, `checkpoint_freq=1000`, CPU):
  - `MATAR_EM=2300` (queda no passo 2400): retoma do 2000, saída 0, curva com 16 episódios, sem repetição, frame
    crescente, maior salto 200, último frame 2999; `train.log` (0..2999) e `eval.log` com linhas de antes e de depois;
    um só `ckpt_0002000`, sem sobras. Nenhuma linha da curva para cortar (nenhuma avaliação entre 2000 e a queda).
  - `EVAL=500 MATAR_EM=2700` (queda no 2800, depois da avaliação do 2500, que gravou a curva): retoma do 2000 e
    **descarta 2 linhas** da curva (frames 2200 e 2400 da execução morta); todas as conferências OK.
  - O `eval.log` fica com a avaliação do 2500 duas vezes (passo 2600 da execução morta e da retomada): esperado pelo
    R7 (os logs são continuados, não cortados); a curva, que vai para o artigo, não repete episódio.

## 2026-12-07 — T10: `tools/teste_retomada.sh` e testes de queda (R2, R3, R4, R5, R7, R10)
- `tools/teste_retomada.sh` (novo): roda o treino com `setsid` (grupo próprio), faz `kill -9` no grupo quando o
  `train.log` passa de `MATAR_EM` ou, com `PAUSA=<s>`, durante a pausa da gravação do checkpoint `PASSO_PAUSA`; roda o
  mesmo comando de novo e confere (Python): linha `[retomada]` com o passo esperado, saída 0, curva (episode único,
  frame crescente, salto <= `SALTO_MAX`, chega ao fim), `train.log`/`eval.log` com linhas de antes e de depois, sem
  sobras, um só `ckpt_*`; no cuprl, o alpha logo depois da retomada mais perto do checkpoint que do `init_temperature`
  (0,1). Conta os simuladores antes e depois (para o teste real). Recusa `STEPS > 5000` (regra 2).
- Resultados (notebook, ambiente falso, 3000 passos, `checkpoint_freq=1000`):

| Caso | Queda | Retomou de | Curva | Resultado |
|---|---|---|---|---|
| td3 (T9) | passo 2400 | 2000 | 16 ep., 0 linhas cortadas | OK |
| td3, `EVAL=500` (T9) | passo 2800 | 2000 | 16 ep., 2 linhas cortadas | OK |
| td3, `PAUSA=30` (R2) | durante a gravação do passo 2000: `ckpt_0002000.tmp` incompleto, link → `ckpt_0001000` | 1000 (`sobra apagada: ckpt_0002000.tmp`) | 16 ep., 5 linhas cortadas; novo checkpoint 2000 gravado | OK |
| cuprl + `FalsoGoto-v1` (GPU RTX 3050) | passo 2400 | 2000 | 16 ep. | OK; alpha: checkpoint 0,09283, 1º depois 0,09238 (init 0,1) |

- Correção só de texto no cabeçalho do roteiro (com `PAUSA` imprimia "no passo 200030").
- Simuladores: 0 antes e depois em todos (ambiente falso).

## 2026-12-07 — T11: testes de recusa (R6)
- Roteiro no scratchpad (`t11.sh`): td3 + `FalsoGoto-v0`, 3000 passos, `checkpoint_freq=1000`; `kill -9` no grupo logo
  depois do checkpoint do passo 2000; depois, com `find -printf '%p %s %T@'` antes e depois de cada tentativa:

| Caso | Saída | Mensagem | Arquivos |
|---|---|---|---|
| (a) `agent.buffer_size=5000` (checkpoint com 1 000 000) | 3 | `[retomada] ERRO, retomada recusada (nada foi apagado): checkpoint incompatível com o run pedido: buffer_size: checkpoint 1000000, run 5000 (use resume=false para começar do zero)` | iguais (nome, tamanho, data) |
| (b) `buffer/observations.npy` truncado em 1000 bytes | 3 | `… ckpt_0002000: buffer/observations.npy com 95128 bytes, esperado 96128 (truncado?)` | iguais |
| (c) `resume=false` | 0 | `resume=false: checkpoint movido para …/checkpoint_descartado_20261207_121956`; `seed 0 começa do zero`; novos checkpoints 1000 e 2000 | o antigo (`checkpoint`, `ckpt_0002000`) dentro de `checkpoint_descartado_*`; curva com 16 linhas, frames crescentes até 2999 |

- 1ª tentativa inválida: rodei os comandos direto no shell da ferramenta, onde o `setsid` bifurca (o shell é líder do
  grupo) e o `$!` não era o treino; o 1º run seguiu solto em paralelo com o caso (a) na mesma pasta. Refeito como
  script (`bash t11.sh`), onde o `setsid` não bifurca (como no `teste_retomada.sh`). Nenhum processo de teste sobrou.
- Sem mudança de código nesta tarefa.

## 2026-12-07 — T12: lançadores (R8)
Alterações:
- `treinos/cluster/fila_cluster.sh`:
  - `RUNPY` configurável (padrão `run.py`; nos testes, `tools/run_falso.py`).
  - O `.erro` guarda o código de saída.
  - No início, remove o `.erro` de runs mortos por sinal (124/129/130/137/143) que já têm checkpoint, para que voltem à fila.
  - `curva_externa_pronta` procura a marcação da seed anterior em **qualquer** linha da curva, não só na última (ver abaixo).
- `treinos/cluster/lancar_goto_v1_5m.sh`:
  - `ENV_ID` configurável.
  - `preparar()` idempotente: não reescreve `runs.csv` nem a marcação da curva.
  - Nunca move uma pasta que tenha checkpoint.
  - Pasta sem `.ok` e sem fila viva → relança ("retomando"), e o `run.py` retoma do checkpoint.

Teste parte 2 (`t12b.sh`, só a fila), código de saída em cada `.erro`:

| Caso | Resultado |
|---|---|
| EnvA: 137, com checkpoint | voltou à fila e ganhou `.ok` |
| EnvB: 1 | ficou bloqueado |
| EnvC: 143, sem checkpoint | ficou bloqueado |

Teste parte 1 (`t12.sh`):
- **Montagem:** `FalsoGoto-v1` + cuprl, seeds 0 e 1, 3000 passos, `checkpoint_freq=1000`. Primeiro lançamento com
  `AGUARDAR=1`. Depois do 1º checkpoint das duas seeds, `kill -9` nos grupos do lançador, das filas e dos runs. Em
  seguida, o mesmo comando de novo.
- **1ª tentativa, inválida:** sem `AGUARDAR=1` o lançador sai logo, e a "queda" veio antes de qualquer checkpoint. Um run
  ainda sem pgid escapou do kill. Corrigido com `AGUARDAR=1` e `pkill -9` dos processos do teste.
- **2ª tentativa, bug encontrado:**
  - A seed 0 retomou e terminou. A fila da seed 1 ficou presa em "esperando curvas do notebook" das 12:31 às 17:26.
  - Causa: o `curva_externa_pronta` olhava só a última linha da curva (`tail -1`). Na retomada, a última linha já é um
    episódio da própria seed 1, depois da marcação da seed 0.
  - Correção (aprovada pelo usuário): `awk` sobre todas as linhas (`NR > 1 && $5 == s && $6 + 1 >= n`).
  - No cluster, toda seed ≥ 1 que caísse depois do 1º checkpoint teria travado assim.
- **3ª tentativa, OK (17:46–17:54):**
  - Queda com checkpoints s0 = s1 = `ckpt_0001000`; marcas depois da queda: `.rodando` nas duas; 0 processos de teste vivos.
  - No 2º lançamento, "pasta existe sem .ok e sem fila viva: retomando" para as duas seeds; depois
    `[retomada] seed 0: passo 1000` e `[retomada] seed 1: passo 1000`.
  - As duas terminaram com `.ok`, e a curva chegou a 2999 nas duas.
  - O `runs.csv` e a linha de marcação não mudaram (md5 igual).
  - Nenhum processo de teste nem simulador sobrou.
- **Cuidado anotado:** o `pkill -f "[f]ila_cluster.sh"` do roteiro de teste é largo. Antes de rodar, conferi que as únicas
  filas vivas eram as do teste.

## 2026-12-07 — Goto 1M sai do cluster e vai para o PC do lab (pedido do usuário, fora das tarefas)
- **Cluster:**
  - O usuário pediu para cancelar o Goto do cluster e liberar os nós para a sessão "tcc".
  - Antes, salvei os dados em `~/backup_goto_v1_1m_20261207/` no login: `cluster1.tar` com 478 MB (seeds 0–2) e
    `cluster2.tar` com 323 MB (seeds 3–4). As seeds estavam em ~121–123 mil passos, sem checkpoint.
  - `scancel 2751 2754` às ~17:45. Depois, nenhum processo meu nos nós e as GPUs com 0 MiB.
- **Disco do lab:** estava 100% cheio, com 4,2 GB livres. Com o "Sim" do usuário, removi `~/.cache/pip` (14 GB) e
  `~/.cache/uv` (11 GB) e rodei `conda clean -a`. O disco ficou com 23 GB livres. Nada do TCC foi tocado.
- **Lançamento no lab:**
  - Repositório do lab trocado para a branch `spec/retomada-treino` (`ccff5d8`), submódulo em `363e19a` (estava em `58674b3`,
    sem o `close()` corrigido nem o `pixel_channels`).
  - Comando: `STEPS=1000000 GPUS=0 SEEDS="0 1" BASE=~/biguagym-v0.1.0/treinos/goto_v1_1m_lab nohup setsid bash
    treinos/cluster/lancar_goto_v1_5m.sh` às 21:34. `checkpoint_freq` padrão: 250 000.
  - Só 2 seeds: no cluster1, 3 seeds usaram ~28 GB de RAM, e o lab tem 28 GB disponíveis.
  - Às 21:42: 2 Holodeck (o da avaliação inicial fechou), 6,2 GB de VRAM, GPU a 78%, 8 GB de RAM em uso, `train.log` com
    perdas. As seeds 2, 3 e 4 entram depois de medir a RAM com o buffer cheio (com `SEEDS="2"`).
- Este lançamento é a 1ª verificação real do checkpoint (R1 do T14): o 1º checkpoint sai no passo 250 000.
