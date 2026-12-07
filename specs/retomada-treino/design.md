Status: rascunho

# retomada-treino — Design

Base: a branch `spec/retomada-treino` saiu de `9bcede7`, antes da correção do vazamento. A T1 faz merge de
`spec/rotacao-hydrone` (`1af5e49`, a branch dos treinos de 1M, que já contém a `vazamento-simulador`), como decidido
na pergunta 2 dos requisitos. As linhas citadas abaixo são as dessa versão.

## Arquivos afetados
| Arquivo | Mudança |
|---|---|
| `checkpoint.py` (novo, raiz) | Grava, localiza, confere e carrega o checkpoint: `salvar()`, `localizar()`, `ler_meta()`, `conferir()`, `carregar()`, `cortar_curva()`. Funções genéricas de estado do agente, do buffer e dos geradores aleatórios. |
| `workspace.py` | `__init__` lê `checkpoint_freq`; novo `self.passo_inicial`. `train()` começa em `passo_inicial`, pula a avaliação desse passo na retomada, recomeça o episódio sem registrá-lo e chama `checkpoint.salvar()` a cada `checkpoint_freq` passos (com `flush_curve` antes). |
| `run.py` | `Experiment.__init__` passa a `seed_curves` uma função que diz se a seed tem checkpoint. `Experiment.train` localiza e confere o checkpoint, corta a curva, cria o `Logger` em modo de retomada, carrega o checkpoint no `Workspace` e imprime a linha de retomada. Com `resume=false`, renomeia o checkpoint antigo. |
| `logger.py` | `seed_curves(..., tem_checkpoint=None)`: seed incompleta com checkpoint é devolvida sem apagar as linhas (R5). `MetersGroup(..., retomar=False)` e `Logger(..., retomar=False)`: com `retomar=True` não apaga `train.log`/`eval.log` (R7). Nova `caminho_run()` (o mesmo caminho do `make_log_dir`, sem criar pastas). |
| `config/config.yaml`, `config/config.py` | `checkpoint_freq: 250000` e `resume: true`. |
| `treinos/cluster/fila_cluster.sh` | O `.erro` guarda o código de saída. No início da fila, apaga o `.erro` de runs mortos por sinal ou timeout (códigos 124, 129, 130, 137 e 143) que têm checkpoint. O comentário "recomeçam do zero" muda para "retomam do checkpoint". Nova `RUNPY=${RUNPY:-$REPO/run.py}` (o teste usa `tools/run_falso.py`). |
| `treinos/cluster/lancar_goto_v1_5m.sh` | Relança uma seed cuja pasta existe e não está `.ok`, se a fila dela não estiver viva (`fila.pgid`). `preparar()` só escreve `runs.csv` e a linha de marcação se eles não existirem. Não move para `.falhaN` uma pasta que tem checkpoint. `ENV_ID=${ENV_ID:-HydroneGotoPilares-v1}` (o teste usa `FalsoGoto-v1`). |
| `tools/env_falso.py` (novo) | Registra `FalsoGoto-v0` (estado) e `FalsoGoto-v1` (Dict `rgb`/`depth`/`state` com as formas do `HydroneGotoPilares-v1`). Não abre simulador: episódios de 200 passos, recompensa aleatória do `self.rng`, gravação de vídeo sem efeito. Serve para testar a retomada no notebook sem GPU livre no cluster. |
| `tools/run_falso.py` (novo) | Importa `env_falso` e chama o `main()` do `run.py` com os mesmos argumentos do Hydra. |
| `tools/teste_checkpoint.py` (novo) | Teste de equivalência (R1, R4, R10): monta o runner, enche o buffer, faz atualizações, salva, carrega num runner novo e compara tudo. |
| `tools/teste_retomada.sh` (novo) | Roteiro dos testes de queda (`kill -9`) com o ambiente falso, e depois com o real (`ENV=`). |
| `TESTES.md`, `specs/retomada-treino/log.md` | Registros. |

Não mudam: os agentes (`src/agents/*.py`), `replay_buffer.py`, `runner.py`, o submódulo `biguagym` e os arquivos de
apoio. O estado é lido por introspecção dos objetos, então os `save()`/`load()` dos agentes ficam como estão (o
`logger.save` dos modelos `*_last.pt` e `*_best.pt` continua igual).

## Solução proposta

### 1. Conteúdo e formato (R1)

```
<logs_path>/<agente>-<obs>/<env>/run_<seed>/
    checkpoint -> ckpt_0250000          # link simbólico; trocado com os.replace (atômico)
    ckpt_0250000/
        agente.pt       # torch.save: state_dict de cada nn.Module e Optimizer do agente + tensores soltos (log_alpha)
        buffer/         # um .npy por array do buffer (só o trecho preenchido [:n]) + buffer.json (pos, full, frame, n,
                        # buffer_size, formas e dtypes)
        aleatorio.pt    # random, np.random (global), torch CPU, torch CUDA (todas), action_space.np_random, env.unwrapped.rng
        workspace.json  # passo, episódio, max_episode_reward, max_average, _flops_profiled
        config.yaml     # cfg resolvido (OmegaConf), para conferência e registro
        meta.json       # versão do formato, passo, env, agente, seed, git, data, tamanho de cada arquivo. Gravado POR ÚLTIMO
    checkpoint.log      # uma linha por gravação/retomada (passo, GB, s)
```

**Agente, por introspecção.** Cobre CUPRL, TD3, SAC e DDPG sem mexer neles (R10):

```python
def estado_agente(agente):
    est = {}
    for nome, v in vars(agente).items():
        if isinstance(v, (nn.Module, torch.optim.Optimizer)):
            est[nome] = v.state_dict()             # actor, critic, critic_target, actor_target, CURL, *_optimizer
        elif isinstance(v, torch.Tensor):
            est[nome] = v.detach().clone()          # log_alpha (CUPRL/SAC)
    return est

def carregar_agente(agente, est):
    for nome, v in vars(agente).items():
        if nome not in est: continue
        if isinstance(v, (nn.Module, torch.optim.Optimizer)):
            v.load_state_dict(est[nome])            # cópia IN PLACE: mantém os pesos amarrados (encoder do ator =
        elif isinstance(v, torch.Tensor):           # convs do crítico; CURL.encoder = critic.encoder) e as referências
            with torch.no_grad(): v.copy_(est[nome])  # do otimizador ao log_alpha
    faltando = set(est) - set(vars(agente))         # erro claro se o agente mudou (R6)
```

A cópia no mesmo lugar (`load_state_dict` e `copy_`) é essencial. Trocar os objetos quebraria o encoder
compartilhado do CUPRL (`copy_conv_weights_from`) e o `log_alpha_optimizer`, que aponta para o tensor `log_alpha`
antigo. Os agentes não têm contadores próprios: `update(buffer, logger, step)` recebe o passo do `Workspace`.

**Buffer.** Os buffers guardam o estado em arrays numpy, `pos`, `full` e, no PER, `frame`. Grava-se cada atributo
`np.ndarray` com `np.save`, só no trecho preenchido (`n = buffer_size if full else pos`). Na carga, os arrays são
abertos com `np.load(..., mmap_mode='r')` e copiados para os arrays que o buffer novo já alocou
(`buf.observations[:n] = arr`), sem ter duas cópias na memória. O `buffer.json` confere `buffer_size`, as formas e os
dtypes (R6).

**Geradores aleatórios.** `random.getstate()`, `np.random.get_state()` (o `ReplayBuffer` e o PER sorteiam com
`np.random` global, `replay_buffer.py:394`, `:765`), `torch.get_rng_state()`, `torch.cuda.get_rng_state_all()`,
`env.action_space.np_random.bit_generator.state` e `env.unwrapped.rng.bit_generator.state` (o rng dos alvos,
`base_env.py:518`). Na retomada, o `env.reset(seed=idx)` do `run.py` vem antes, e o estado salvo o sobrescreve depois.

### 2. Gravação atômica (R2)

```python
def salvar(ws, passo):
    run = ws.logger.log_path
    tmp = f'{run}/ckpt_{passo:07d}.tmp'; final = tmp[:-4]
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(f'{tmp}/buffer')
    t = time.time()
    ... grava agente.pt, buffer/*.npy, aleatorio.pt, workspace.json, config.yaml (cada um com flush + os.fsync)
    _pausa_de_teste()                      # BIGUAGYM_CKPT_PAUSA=<s>: dorme aqui (só para o teste do R2)
    escreve meta.json com os tamanhos; fsync; fsync da pasta
    os.rename(tmp, final); fsync(run)
    os.symlink(os.path.basename(final), f'{run}/checkpoint.novo'); os.replace(f'{run}/checkpoint.novo', f'{run}/checkpoint')
    fsync(run)
    remove os ckpt_* que não são o apontado; anota em checkpoint.log e imprime
        "[checkpoint] passo 250000: 3,1 GB em 42 s -> .../ckpt_0250000"            # R9
```

O nó pode morrer em qualquer ponto. O link `checkpoint` só muda com `os.replace`, que é atômico, e sempre aponta para
uma pasta completa: a antiga ou a nova. O que sobra (`*.tmp`, `checkpoint.novo`, um `ckpt_*` velho) é limpo por
`localizar()` na retomada. Durante a troca existem por um instante dois checkpoints. Logo depois fica só um (R2).

**Validade.** `ler_meta()` exige um `meta.json` legível e que cada arquivo listado exista com o tamanho anotado.
Arquivos truncados ou faltando dão um `CheckpointInvalido` com o caminho e o arquivo com problema (R6). Não há hash:
ler 3 GB a cada retomada custaria pouco, mas o tamanho já pega o caso realista (gravação interrompida, disco cheio).

### 3. Laço de treino (R1, R3, R4)

O checkpoint do passo S é tirado **no início da iteração S**, depois da avaliação e do tratamento de fim de episódio
desse passo e antes da ação. Ele guarda o estado de "antes de executar o passo S", então a retomada executa a partir
de S (que equivale ao "passo seguinte" do R4: os passos 0…S-1 já estão no checkpoint).

```python
for step in range(self.passo_inicial, self.num_train_steps):
    retomando = self.retomado and step == self.passo_inicial
    if step % self.eval_freq == 0 and not retomando:          # a avaliação de S já rodou antes do checkpoint
        ...
    if done or truncated:
        if not self._recomeco_sem_registro:                  # retomada: o episódio interrompido não entra na curva
            ... log / record_curve / dump (como hoje)
            self.episode += 1                                  # na retomada, o episódio refeito reusa o número
        self._recomeco_sem_registro = False
        obs = self._reset_env(self.env); ...
    if self.checkpoint_freq and step > 0 and step % self.checkpoint_freq == 0 and not retomando:
        self.logger.flush_curve()                              # R3: curva em disco até S
        checkpoint.salvar(self, step)
    ... ação, update, env.step, store (como hoje)
```

`carregar()` ajusta `passo_inicial = S`, `retomado = True`, `done = truncated = True` e `_recomeco_sem_registro = True`
(isso obriga um `reset` sem registrar o episódio perdido). Também restaura `episode`, `max_episode_reward` e
`max_average`. Hoje `max_average` é local de `train()` e vira `self.max_average`. As transições do episódio
interrompido que já estão no buffer ficam (cada transição guarda `obs` e `next_obs`, então não há mistura entre
episódios).

**Curva (R3, R5).** Ao gravar, `flush_curve()` deixa no CSV todos os episódios com `frame ≤ S`. Na retomada,
`cortar_curva(csv, seed, S)` reescreve o CSV sem as linhas **dessa seed** com `frame > S` (as que foram gravadas
em avaliações depois do checkpoint, antes da queda), em arquivo temporário e com `os.replace`. A linha de marcação
(`episode == -1`, seed anterior) não é tocada. `seed_curves` recebe `tem_checkpoint(seed) -> bool`:

```python
if last_frame + 1 < num_train_steps:
    if tem_checkpoint is not None and tem_checkpoint(last_seed):
        return (last_seed, current_curve_path)          # R5: não apaga; o corte é o do R3
    df = df[df['seed'] != last_seed]; ...               # como hoje
```

Em `Experiment`, `tem_checkpoint = lambda s: cfg.resume and checkpoint.localizar(caminho_run(..., s)) is not None`.

### 4. Retomada no `run.py` (R4, R6, R7)

```python
for idx in range(self.seed, cfg.runs):
    env = gym.make(...); env.reset(seed=idx); env.action_space.seed(idx); cfg.seed = idx
    run_dir = caminho_run(...)                     # sem criar pastas
    ck = checkpoint.localizar(run_dir) if cfg.resume else None
    if not cfg.resume: checkpoint.descartar(run_dir)   # renomeia para checkpoint_descartado_<data> (não apaga)
    if ck:
        meta = checkpoint.ler_meta(ck)             # CheckpointInvalido -> mensagem clara, sai com erro, nada apagado
        checkpoint.conferir(meta, cfg, env)        # env, agente, seed, buffer_size, formas/dtypes da obs e da ação
        checkpoint.cortar_curva(self.curves_path, idx, meta['passo'])
    logs_path = make_log_dir(...)
    logger = Logger(cfg, logs_path, self.curves_path, env.action_space, cfg.tensorboard, retomar=bool(ck))
    workspace = Workspace(cfg, env, ...)
    if ck:
        checkpoint.carregar(workspace, ck)
        print(f'[retomada] seed {idx}: passo {meta["passo"]} de {ck} ({meta["data"]})', flush=True)  # R7, no saida.log
    workspace.train()
```

`conferir` recusa diferenças de ambiente, agente, seed, `agent.buffer_size` e formas e dtypes do espaço de
observação e de ação. Diferenças em `num_train_steps` e `eval_freq` só geram aviso, para permitir estender um run.
Se `passo ≥ num_train_steps`, o checkpoint é ignorado (o run está completo; `seed_curves` já trata disso).

### 5. Lançadores (R8)

- `fila_cluster.sh`: hoje já apaga os `.rodando` ao começar. Passa a gravar `echo $rc > .erro`. No começo, apaga os
  `.erro` cujo código é 124 (timeout), 129, 130, 137 ou 143 (sinais) **e** cujo run tem `checkpoint`. Assim um
  `scancel`, um timeout ou a morte do nó retomam, e um erro de Python (código 1) continua bloqueado para eu olhar.
  `seed_previsto` continua igual: com checkpoint, a seed incompleta é a última, como no `seed_curves`.
- `lancar_goto_v1_5m.sh`: troca o "já existe: seed não lançada" por:
  - `.ok` → pula;
  - fila viva (`kill -0 -$(cat fila.pgid)`) → pula, "em andamento";
  - senão → `rodar_seed` com `preparar()` idempotente (só cria `runs.csv` e a marcação se não existirem). Uma pasta
    com checkpoint nunca vai para `.falhaN`.

## Alternativas consideradas
- **Salvar só a cada avaliação, junto com `logger.save`** — descartada: amarra a frequência ao `eval_freq` (100k)
  e o usuário escolheu 250k. O checkpoint e a avaliação são independentes, e `checkpoint_freq=0` desliga.
- **Um `torch.save` único com tudo (pickle)** — descartada: o buffer do CUPRL tem alguns GB, e o pickle duplica a
  memória ao gravar e ao ler. Com um `.npy` por array dá para usar `mmap` e gravar só o trecho preenchido.
- **Métodos `state_dict()`/`load_state_dict()` em cada agente e buffer** — descartada por ora: mexe em 4 agentes e 2
  buffers. A introspecção genérica cobre todos sem tocar neles, e o teste de equivalência pega o caso de um atributo
  novo que ela não veja.
- **Manter os N últimos checkpoints** — descartada: o R2 pede um só (disco). O link simbólico já protege contra a
  queda no meio da gravação.
- **Troca por `rename` de pastas (`checkpoint` → `checkpoint.old`)** — descartada: entre os dois `rename` não existe
  `checkpoint`. O link com `os.replace` nunca deixa um intervalo sem checkpoint.
- **Retomar exatamente no meio do episódio** — impossível: o estado do Unreal não é salvável. O episódio é
  recomeçado com `reset` (fora de escopo nos requisitos).
- **`--requeue` do Slurm** — fora de escopo (R8 só pede que relançar o mesmo comando retome).
- **Testar com o simulador real em todos os casos** — descartada: os jobs 2751 e 2754 pedem `--gres=gpu:2` e ocupam
  as duas GPUs do cluster1 e do cluster2, e o notebook não tem os mundos da BiguaSim 1.1.0. O ambiente falso testa a
  lógica no notebook. O real entra num teste final (ver o plano).

## Riscos
- **Atributo de estado fora de `vars(agente)`** (ex.: um otimizador numa lista) → o teste de equivalência compara
  também uma atualização feita depois da carga nos dois agentes (mesmos geradores → mesmas perdas e pesos, na CPU).
- **Pesos amarrados do CUPRL** quebrados pela carga → `load_state_dict` no mesmo lugar. O teste confere
  `actor.encoder.convs[i].weight is critic.encoder.convs[i].weight` depois da carga.
- **Disco cheio** (home do cluster1 a 97%) → `meta.json` por último e conferência de tamanhos. A gravação que falha
  levanta exceção, e o checkpoint anterior fica. Os runs do cluster1 já usam `/var/tmp` (198 GB livres).
  Tamanho estimado no `-v1` (10 000 transições: rgb e próxima rgb em uint8 e profundidade em float32) é de alguns GB;
  o valor exato sai do R9.
- **Pausa de gravação** de dezenas de segundos a cada 250k passos (~40 h) → desprezível (R9).
- **Mudança no caminho sem checkpoint** → com `checkpoint_freq` ligado, o treino só ganha um `flush_curve` extra e a
  gravação. A ordem dos sorteios não muda (a gravação não consome números aleatórios), então runs novos sem queda
  seguem o mesmo caminho dos antigos (impacto nos experimentos: nenhum).
- **`resume=true` por padrão** retomaria por engano um run antigo de mesmo nome → `conferir` recusa configurações
  diferentes, e a linha `[retomada]` fica no `saida.log`. Para recomeçar de propósito, `resume=false`.
- **`seed_previsto` do `fila_cluster.sh` divergir do `seed_curves`** → nos dois, a seed incompleta continua sendo a
  última. Só deixa de apagar as linhas.
- **Profiler e monitor de sistema** (`profiler/*.json`, `system_*.csv`) são reescritos na retomada → fora de escopo
  (são diagnósticos e não entram no artigo). Fica anotado no log.
- **Runs de 1M em andamento** (jobs 2751 e 2754, sem checkpoint) só ganham retomada se forem relançados com o código
  novo, perdendo o que já andaram (~1–2 dias). Decisão do usuário na hora de implantar.

## Plano de verificação

Todos os testes ficam abaixo de 5k passos. Os testes com `FalsoGoto` rodam no notebook, sem simulador (milhares de
passos em segundos a minutos). A "queda" é `kill -9` no grupo de processos. Depois de cada teste com simulador real,
confiro processos órfãos (regra 3).

| Requisito | Como verificar |
|---|---|
| R1, R2 | `python tools/run_falso.py hydra/launcher=basic env=FalsoGoto-v0 agent=td3 num_train_steps=3000 checkpoint_freq=1000 eval_freq=1500 runs=1 agent.learning_starts=500 logs_path=… curves_path=…` → `checkpoint.log` com os passos 1000 e 2000; só `ckpt_0002000/` e o link; nenhum `*.tmp`; o `meta.json` lista agente, buffer, aleatório, workspace e config. |
| R2 | Mesmo comando com `BIGUAGYM_CKPT_PAUSA=30` e `kill -9` durante a pausa do checkpoint do passo 2000 → o link aponta para `ckpt_0001000`, que carrega. Ao rodar de novo, retoma do 1000 e apaga o `.tmp`. |
| R1, R4, R10 | `python tools/teste_checkpoint.py --agente td3` e `--agente cuprl` (também `sac` e `ddpg`) → `torch.equal` em todos os `state_dict` (redes, alvos, otimizadores), `log_alpha` igual, `np.array_equal` no buffer (`pos`, `full`, `frame`, prioridades), geradores iguais, encoder amarrado (`is`). Depois, uma atualização nos dois agentes com os mesmos sorteios dá perdas e pesos iguais. |
| R3, R4, R5 | `tools/teste_retomada.sh` (FalsoGoto-v0 + td3): `kill -9` no passo ~2300 e o mesmo comando de novo → `[retomada] seed 0: passo 2000` no `saida.log`. Termina em 3000 e o run sai com código 0. Na curva: `episode` sem repetição, `frame` crescente, nenhum salto maior que um episódio (200 passos) além do episódio perdido. |
| R4 (CUPRL) | O mesmo com `env=FalsoGoto-v1 agent=cuprl` → perdas finitas depois da retomada. O `log_alpha` no `train.log` logo depois da retomada é o do checkpoint, não `log(init_temperature)`. |
| R6 | Retomar com `agent.buffer_size=…` diferente, e com `buffer/observations.npy` truncado (`truncate -s -1000`) → erro com a causa e o arquivo, saída ≠ 0, nada apagado (o `ls -R` antes e depois é igual). Com `resume=false` → começa do 0 e o antigo vira `checkpoint_descartado_*`. |
| R7 | Depois do teste R4: o `train.log` e o `eval.log` têm as linhas de antes (passos < 2300) e de depois da queda. |
| R8 | `STEPS=3000 EXTRA="checkpoint_freq=1000 …" lancar_goto_v1_5m.sh` com o ambiente falso (`ENV_ID=FalsoGoto-v1 RUNPY=tools/run_falso.py`), `kill -9` em todos os grupos no meio e o mesmo comando de novo → as seeds retomam ("retomando", não "já existe"), `md5sum` de `runs.csv` e da linha de marcação iguais, `.ok` no fim. Também com `fila_cluster.sh` sozinho: `.erro` com 137 é limpo, e um `.erro` com 1 continua. |
| R9 | `tools/teste_checkpoint.py --agente cuprl --cheio` (buffer de 10 000 com as formas do `-v1`) → tamanho e tempo no `checkpoint.log`, < 2 min no notebook. No cluster, confirmo pela linha do primeiro checkpoint real (250k). |
| R4 real | Na implantação, antes de relançar os treinos: `tools/teste_retomada.sh` com `ENV=HydroneGotoPilares-v1 agent=cuprl`, 3000 passos, `checkpoint_freq=1000`, `kill -9` no ~2300, num nó do cluster (~30 min, com o nó livre). |
