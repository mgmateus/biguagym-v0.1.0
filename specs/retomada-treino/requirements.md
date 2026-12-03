Status: aprovado

# retomada-treino — Requisitos

## Contexto

Os treinos longos do Goto (5 seeds × 1M passos, ~1,5–2 passos/s por seed, ou seja, 6–8 dias) rodam no cluster, e a
energia cai com frequência. Em 2026-12-02, por volta das 17:32, o PC do lab e o login 2titancluster reiniciaram às
19:55, e o `slurmctld` não voltou (`specs/hydrone-goto-dique/log.md`). Hoje uma queda faz o treino **recomeçar do
zero**:

1. **O que é salvo.** `Workspace.train()` (`workspace.py:141`) chama `logger.save(agent, new_best, step)`
   (`logger.py:842`) só a cada avaliação (`eval_freq: 100000`, `config/config.yaml`). `logger.save` chama
   `agent.save(model_dir)`, que para o CUPRL (`src/agents/cuprl.py:494`) grava apenas `actor_last.pt`,
   `critic_last.pt` e `curl_last.pt`; os outros agentes (`td3.py:212`, `sac.py:254`, `ddpg.py:186`) gravam só ator e
   crítico. **Não** são salvos:
   - as redes-alvo (`critic_target`; no TD3 também `actor_target`);
   - os otimizadores (no CUPRL, `actor_optimizer`, `critic_optimizer`, `log_alpha_optimizer`, `encoder_optimizer` e
     `cpc_optimizer`, `cuprl.py:331–353`);
   - a temperatura `log_alpha` (`cuprl.py:325`);
   - o buffer de replay. No CUPRL, `PrioritizedReplayBuffer` (`replay_buffer.py:654`) guarda arrays numpy de quadros
     brutos, prioridades, posição, `full` e `frame` (o recozimento do beta). No TD3/SAC/DDPG é `ReplayBuffer`
     (`replay_buffer.py:252`);
   - o passo, o episódio e a recompensa acumulada de `Workspace` (`episode`, `max_episode_reward`, `max_average` da
     melhor avaliação);
   - os estados dos geradores aleatórios (torch, CUDA, numpy, `random`, e o `self.rng` do ambiente).
2. **Não há como carregar.** `run.py` (`Experiment.train`, linha 154) e `workspace.py` não têm caminho de retomada.
   Os `load()` dos agentes (`td3.py:228` etc.) leem só ator e crítico de um passo, e não são chamados.
3. **Curva.** `logger.record_curve` só acumula em memória; `flush_curve` (`logger.py:822`) grava no CSV apenas a cada
   avaliação. Uma queda perde até 100k passos de curva. Além disso, `seed_curves` (`logger.py:607`), ao achar uma seed
   incompleta no CSV, **apaga as linhas dela** e devolve a mesma seed, ou seja, recomeça do zero.
4. **Logs.** `MetersGroup.__init__` (`logger.py:520`) apaga `train.log`/`eval.log` ao abrir; `fault.log`/`crash.log`
   abrem com `"w"` (`logger.py:56`).
5. **Lançadores.** `treinos/cluster/fila_cluster.sh` marca o run com `.rodando` e, ao terminar, com `.ok` ou `.erro`.
   Depois de uma queda, o `.rodando` fica para trás e o run é pulado (linha 93). `lancar_goto_v1_5m.sh` não lança uma
   seed cuja pasta `sN` já existe (`"já existe: seed não lançada"`), e o `preparar()` reescreve `runs.csv` e a linha
   de marcação da curva.

**Correção de uma medida anterior** (descoberta lendo o item 3): o último ponto da curva do job 2707 lido em
2026-12-02 às 16:52 (passo 99 909) era o da avaliação dos 100k passos (~08:13), não o passo daquela hora. O ritmo
real foi ~100k passos em 17,7 h, ou seja, **~1,57 passos/s por seed** (e não 1,05).

## Objetivo

Salvar periodicamente um checkpoint completo de cada run e, ao relançar o mesmo comando depois de uma queda de
energia ou do nó, continuar o treino do último checkpoint. As curvas e os logs devem ficar iguais (na estrutura) aos
de um treino sem interrupção, perdendo no máximo o trecho desde o último checkpoint.

## Fora de escopo

- PPO (`PPORunner`, buffer de rollout por atualização): os treinos longos usam CUPRL e TD3. Pode virar outra spec.
- Reprodutibilidade bit a bit entre um treino interrompido e um contínuo. O simulador Unreal não é determinístico, e o
  episódio em curso na hora da queda é perdido. O objetivo é continuidade estatística, não igualdade exata.
- Relançar automaticamente depois da queda (cron, `--requeue` do Slurm, systemd). Se o `slurmctld` não voltar, nenhum
  mecanismo dentro do job resolve. Aqui basta que **rodar o mesmo comando de novo** retome.
- Correção do vazamento de simuladores (spec `vazamento-simulador`).
- Logs por run (`fault.log`/`crash.log`), spec `logs-por-run`. Aqui só se exige não apagar `train.log`/`eval.log`
  ao retomar.
- Mudar `eval_freq`, `num_eval_episodes` ou outros hiperparâmetros.
- Alterar `smoke_test.py` ou outros arquivos de apoio.

## Requisitos

- **R1 — checkpoint periódico.** QUANDO o passo de treino é múltiplo de `checkpoint_freq` (novo parâmetro do
  `config.yaml`; padrão: 250 000, decisão do usuário em 2026-12-03; `0` desliga), O SISTEMA DEVE gravar em `<logs_path>/.../run_<seed>/checkpoint/`
  um checkpoint completo com:
  - todas as redes (incluindo as redes-alvo), os otimizadores e os parâmetros aprendidos fora das redes
    (`log_alpha` do CUPRL/SAC);
  - o buffer de replay inteiro, com os campos de controle (`pos`, `full`) e, no PER, as prioridades e o `frame`;
  - o estado do `Workspace` (passo, episódio, `max_episode_reward`, `max_average`);
  - os estados dos geradores aleatórios (torch, CUDA, numpy, `random`, `action_space`, e o `rng` do ambiente de
    treino);
  - a configuração do run (para conferir na retomada).
- **R2 — gravação atômica.** QUANDO o processo ou o nó morre no meio da gravação de um checkpoint, O SISTEMA DEVE manter
  intacto o checkpoint anterior: grava numa pasta temporária, sincroniza (`fsync`) e só então troca pelo nome final.
  Fica no máximo um checkpoint completo por run, além do temporário.
- **R3 — curva sem perda nem duplicata.** QUANDO um checkpoint é gravado, O SISTEMA DEVE gravar no CSV de curva os
  episódios acumulados até ali. QUANDO o run é retomado, O SISTEMA DEVE descartar do CSV as linhas dessa seed com
  `frame` maior que o passo do checkpoint, para que cada episódio apareça uma única vez.
- **R4 — retomada automática.** QUANDO o `run.py` é iniciado para um ambiente/agente/seed que tem um checkpoint
  válido e incompleto (passo do checkpoint < `num_train_steps`), O SISTEMA DEVE carregar tudo o que o R1 lista e
  continuar o laço de treino a partir do passo seguinte ao checkpoint, sem rodar a avaliação do passo 0 de novo. O
  episódio em curso recomeça com um `reset` do ambiente.
- **R5 — escolha da seed.** QUANDO `seed_curves` encontra uma seed incompleta que tem checkpoint, O SISTEMA DEVE
  devolver essa seed **sem apagar** as linhas dela (o corte é o do R3). QUANDO não há checkpoint, o comportamento atual
  é mantido (apaga e recomeça).
- **R6 — conferência.** QUANDO o checkpoint não combina com o run pedido (ambiente, agente, seed, tamanho do buffer,
  forma das observações) ou está corrompido, O SISTEMA DEVE recusar a retomada com uma mensagem clara e não apagar
  nada. Um parâmetro `resume=false` força começar do zero.
- **R7 — logs preservados.** QUANDO o run é retomado, O SISTEMA DEVE continuar `train.log` e `eval.log` (abrir em
  modo de acréscimo) e escrever no `saida.log` uma linha com o passo de retomada e o checkpoint usado.
- **R8 — lançadores.** QUANDO `fila_cluster.sh` / `lancar_goto_v1_5m.sh` são rodados de novo depois de uma queda,
  ELES DEVEM retomar os runs que ficaram com `.rodando` (sem processo vivo) ou `.erro` por morte do processo, e as
  seeds cujas pastas já existem e não estão `.ok`, sem reescrever `runs.csv` nem a linha de marcação da curva.
- **R9 — custo.** QUANDO o checkpoint é gravado, O SISTEMA DEVE registrar no log de treino o tamanho e o tempo da
  gravação. A gravação não deve passar de ~1% do tempo de treino entre dois checkpoints (com 250k passos a 1,5–2 passos/s há
  ~35–46 h entre checkpoints; na prática, a meta é < 5 min por gravação).
- **R10 — agentes.** Os requisitos R1–R7 valem para CUPRL e para os agentes off-policy (TD3, SAC, DDPG), pelos
  runners `CuprlRunner` e `OffPolicyRunner` (`src/agents/runner.py`).

## Critérios de aceitação

Todos os treinos de teste ficam abaixo de 5k passos (regra 2 do CLAUDE.md). A "queda" é simulada com `kill -9` no
grupo de processos (o `atexit` não roda, como numa queda de energia). Depois de cada teste, conferir processos órfãos
do simulador (regra 3) e matar só os que eu abri.

| Requisito | Comando | Resultado esperado |
|---|---|---|
| R1, R2 | `python run.py env=HydroneGotoPilares-v0 agent=td3 num_train_steps=3000 checkpoint_freq=1000 eval_freq=1500 runs=1 agent.learning_starts=500` | Pastas de checkpoint nos passos 1000 e 2000 (uma substitui a outra); conteúdo lista todos os itens do R1; nenhuma pasta temporária sobrando. |
| R2 | script que mata o processo (`kill -9`) durante a gravação do checkpoint (gravação lenta forçada por variável de ambiente de teste) | O checkpoint anterior continua carregável; a pasta temporária é ignorada e limpa na retomada. |
| R1, R4 | script de equivalência: carrega o checkpoint do passo 2000 num `Workspace` novo e compara com o original | Pesos, otimizadores (`state_dict`), `log_alpha`, buffer (arrays, `pos`, `full`, prioridades, `frame`) e contadores idênticos (`torch.equal` / `np.array_equal`). |
| R3, R4, R5 | o `run.py` acima, com `kill -9` no passo ~2300, e depois o **mesmo comando** de novo | Retoma do passo 2000 (linha no `saida.log`); termina em 3000; o CSV da curva tem cada episódio uma vez, com `frame` crescente e sem buraco maior que um episódio; existe `.ok`. |
| R4 (CUPRL) | o mesmo teste com `env=HydroneGotoPilares-v1 agent=cuprl num_train_steps=3000 checkpoint_freq=1000` num nó do cluster | Igual ao anterior; perdas finitas depois da retomada; o `log_alpha` continua do valor salvo (não volta a `log(init_temperature)`). |
| R6 | retomar com `agent.buffer_size` diferente; e com o arquivo do checkpoint truncado | Erro claro, nada apagado; com `resume=false`, começa do zero. |
| R7 | depois do teste R4, ver `train.log`/`eval.log` | Contêm as linhas de antes e de depois da queda. |
| R8 | `lancar_goto_v1_5m.sh` com `STEPS=3000`, `kill -9` em tudo no meio, e o mesmo comando de novo | As seeds retomam (não ficam puladas por `.rodando` ou por pasta existente); `runs.csv` e a linha de marcação inalterados. |
| R9 | `-v1` + cuprl com `agent.buffer_size=10000` cheio | Tamanho e tempo do checkpoint no log; tempo < 2 min no cluster. |
| R10 | testes R4 com td3 e com cuprl (acima) | Passam nos dois. |

## Impacto nos experimentos

- Sem queda, o treino segue exatamente o mesmo caminho (o checkpoint só lê o estado, mais as pausas de gravação). As
  curvas, os hiperparâmetros, os ambientes e os agentes não mudam, e runs antigas continuam comparáveis.
- Com queda, o run retomado perde o trecho desde o último checkpoint e o episódio em curso, e o simulador recomeça
  com outro estado interno. As curvas ficam estatisticamente equivalentes, mas não idênticas às de um run contínuo.
  Cada retomada deve ser registrada no `log.md` (seed, passo da queda, passo do checkpoint) e citada no artigo, se
  houver.
- **Disco:** com o `-v1`, o buffer do CUPRL (10 000 transições com quadros 9×100×100 uint8 e profundidade float32,
  obs e próxima obs) dá alguns GB por seed (o tamanho exato vem do R9). No cluster1 cabe em `/var/tmp` (198 GB
  livres); o home de lá está 97% cheio, então `logs_path` precisa apontar para `/var/tmp`.

## Perguntas em aberto

1. **Frequência do checkpoint:** 25 000 passos (~4 h a 1,5–2 passos/s) é um bom equilíbrio entre perder trabalho e o
   custo de gravar alguns GB? Ou prefere por tempo (por exemplo, a cada 2 h)?
   **Resposta do usuário (2026-12-03): a cada 250 000 passos** (padrão de `checkpoint_freq`). Num run de 1M são 3
   checkpoints intermediários (250k, 500k, 750k); uma queda perde no máximo ~250k passos (~1,5–2 dias).
2. **Ordem com a `vazamento-simulador`:** as duas mexem em `workspace.py` e `run.py`. Proposta: terminar a
   `vazamento-simulador` primeiro e criar a `retomada-treino` em cima dela, para não ter conflito.
   **Resposta do usuário (2026-12-03): sim**, a `retomada-treino` é feita em cima da `vazamento-simulador`.
3. **PPO fora do escopo:** algum treino longo do artigo vai usar PPO? Se sim, incluo o `PPORunner` (retomar na
   fronteira de um rollout).
   **Resposta do usuário (2026-12-03): não.** Os treinos do artigo que precisam disso são os 2 ambientes do Hydrone
   (`-v1` + cuprl, `-v2` + td3); PPO continua fora do escopo.
