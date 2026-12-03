Status: rascunho

# vazamento-simulador — Requisitos

> Revisão de 2026-12-02. A versão de 2026-09-28 (BiguaSim 1.0.0) estava parada em rascunho. Agora o vazamento
> está confirmado num treino real: o job 2707 no cluster1, seeds 0 1 2 do `HydroneGotoPilares-v1` + cuprl,
> lançado para 5M passos.

## Contexto

Cada ambiente biguagym abre um processo próprio do simulador (Unreal) em `biguasim.make(...)`
(`biguagym/core/base_env.py:538`, `_build_env()`, e `biguagym/core/environments.py:182`). No biguasim 1.1.0
instalado (`~/biguasim/src/biguasim/environments.py`), esse processo só é encerrado por `__on_exit__()`
(linha 1053), que faz `self._client.unlink()`, `self._world_process.kill()` e `wait(10)`. O `__exit__`
(linha 1069) também chama `__on_exit__()`. O construtor registra `atexit.register(self.__on_exit__)`
(linha 997).

O problema está em três pontos (linhas da branch de treino `spec/rotacao-hydrone`):

1. **`BiguaGymEnv.close()`** (`biguagym/core/base_env.py:646`) só faz `stop_recording()` e `del self._env`.
   Como o `atexit` guarda uma referência ao ambiente do biguasim, o `del` não libera nada, e o processo do
   simulador continua vivo até o Python sair.
2. **`Workspace.evaluate()`** (`workspace.py:90`) chama `_build_eval_env()` (`workspace.py:43`, um `gym.make`
   novo) **a cada avaliação** e, no fim, `eval_env.close()` (`workspace.py:122`). Cada avaliação deixa um
   simulador aberto.
3. **`Workspace.train()`** (`workspace.py:218`) chama `self.env.close()` no fim. Com `runs > 1` no mesmo
   processo (`run.py:154`), o simulador de treino de cada seed continua vivo enquanto a seguinte roda.

**Evidência (2026-12-02, cluster1, job 2707):** cada `run.py` tem 3 processos Holodeck: o de treino e o da
avaliação do passo 0 (abertos em 01/12, entre 14:29 e 14:33) e o da avaliação dos 100k passos (aberto em
02/12, entre 08:13 e 08:20). O da avaliação do passo 0 continua vivo. Cada simulador ocupa ~2 GB de RAM e
~2,8 GB de VRAM. A GPU 0 está com 23,1/32 GB, e restam 18 GB de RAM disponíveis. Com `eval_freq: 100000`
(`config/config.yaml`), 5M passos dariam 50 avaliações e 50 simuladores por run. O treino deve cair por
falta de VRAM entre 200k e 300k passos, e não há retomada de checkpoint. Os smoke tests de 2026-09-28
(`TESTES.md`) já mostravam `sim_alive_after_env_close: true` e `sim_alive_after_on_exit: false`.

Hoje a fila do cluster (`treinos/cluster/fila_cluster.sh`) contorna o problema com um processo `run.py` por
seed e poucas avaliações. Isso não serve para treinos longos.

## Objetivo

Garantir que todo simulador aberto pelo harness seja encerrado quando o ambiente correspondente é fechado.
Assim, o número de processos e a VRAM ficam constantes ao longo de um treino de 1M+ passos com avaliações
periódicas, sem mudar os resultados dos experimentos.

## Fora de escopo

- Reutilizar o ambiente de avaliação entre avaliações (economiza a carga do Unreal; muda o `workspace.py` e
  exige re-semear o sorteio; ver Pergunta 1).
- Retomada de treino por checkpoint.
- Velocidade do treino e distribuição entre GPUs (é configuração de lançamento, não código desta spec).
- Logs por run (`fault.log` / `crash.log` com modo `"w"`): spec `logs-por-run`.
- Alterações no pacote `biguasim` (`~/biguasim`, `~/biguasim_tcc`, `~/biguasim_gold`): a correção usa a API
  existente (`__on_exit__`).
- Corrigir a semente do sorteio de alvos (Pergunta 3).
- Processos mortos por `SIGKILL` / OOM-killer (o `atexit` não roda nesses casos).
- Alterar `smoke_test.py` ou outros arquivos de apoio.

## Requisitos

- **R1** — QUANDO `close()` é chamado num ambiente biguagym, O SISTEMA DEVE encerrar o processo do
  simulador associado (via `__on_exit__()` do biguasim) e só retornar depois que o processo terminou
  (com o limite de espera de 10 s que o próprio biguasim usa).
- **R2** — QUANDO `close()` é chamado mais de uma vez no mesmo ambiente, ou num ambiente cuja construção
  falhou antes de `self._env` existir, O SISTEMA DEVE retornar sem lançar exceção.
- **R3** — QUANDO uma gravação está ativa no momento do `close()`, O SISTEMA DEVE finalizar o arquivo de
  vídeo (`stop_recording()`) antes de encerrar o simulador, como faz hoje.
- **R4** — QUANDO ocorrem várias avaliações durante um mesmo run, O SISTEMA DEVE manter no máximo **um**
  simulador de avaliação vivo por vez, além do simulador de treino. Ou seja, o número de processos do
  simulador por `run.py` nunca passa de 2.
- **R5** — QUANDO um run (seed) termina em `Workspace.train()`, O SISTEMA DEVE encerrar os simuladores de
  treino e de avaliação desse run antes de a próxima seed começar.
- **R6** — QUANDO o treino é interrompido por exceção ou por `SIGINT`/`SIGTERM` (Ctrl+C, `timeout`,
  `scancel` do Slurm), O SISTEMA DEVE encerrar todos os simuladores abertos pelo processo, sem deixar órfãos.
- **R7** — QUANDO a correção estiver pronta, ELA DEVE chegar ao código usado nos treinos do Goto
  (branch `spec/rotacao-hydrone` do repositório e do submódulo) sem mudar a dinâmica, as recompensas nem
  os agentes.

## Critérios de aceitação

Medição: `pgrep -c -f "Binaries/Linux/Holodeck"` e
`nvidia-smi --query-gpu=memory.used --format=csv,noheader`, amostrados a cada 10 s e salvos em CSV.
Ambiente de teste: `HydroneGotoPilares-v0` + td3 no notebook (biguasim 1.1.0 do clone de treino; ~5–7
passos/s), e depois um teste curto do `-v1` + cuprl num nó do cluster.

| Requisito | Comando | Resultado esperado |
|---|---|---|
| (linha de base, antes da correção) | `python run.py env=HydroneGotoPilares-v0 agent=td3 num_train_steps=2000 eval_freq=500 num_eval_episodes=1 runs=1 agent.learning_starts=500` + monitor | O número de processos cresce +1 a cada avaliação (passos 0, 500, 1000, 1500 e final: até 1 + 5 = 6), e a VRAM sobe junto. Registrado no `log.md`. |
| R1 | `python smoke_test.py --env HydroneGotoPilares-v0 --steps 50` | `summary.json`: `sim_alive_after_env_close: false`. |
| R2 | script: `env = gym.make(id); env.close(); env.close()` e um `close()` num ambiente com construção forçada a falhar | Sem exceção; 0 processos do simulador depois. |
| R3 | o `run.py` de R4 com gravação de avaliação ligada | `.mp4` de avaliação abre e tem a duração do episódio. |
| R4 | o mesmo `run.py` da linha de base, depois da correção, + monitor | Processos ≤ 2 em todas as amostras; VRAM no fim ≈ VRAM depois da 1ª avaliação (variação < 300 MB). |
| R5 | `python run.py ... num_train_steps=1000 eval_freq=500 runs=2` + monitor | Ao começar a seed 2, só há os processos dela; ao terminar o `run.py`, 0 processos. |
| R6 | o `run.py` de R4 interrompido com `kill -INT` e, noutro teste, `kill -TERM` durante uma avaliação | 0 processos do simulador ~15 s depois. |
| R7 | `HydroneGotoPilares-v1` + cuprl, `num_train_steps=3000 eval_freq=1000 agent.learning_starts=500`, num nó do cluster | Processos ≤ 2 o tempo todo; mesma forma de observação, recompensa finita e perdas finitas, como antes da correção. |

Todos os comandos têm ≤ 3000 passos (abaixo do limite de 5k da regra 2). Depois de cada um, conferir
processos órfãos (regra 3).

## Impacto nos experimentos

- Nenhum requisito muda a dinâmica dos ambientes, as recompensas ou os agentes: só o ciclo de vida dos
  processos. Como cada avaliação já recria o ambiente hoje, as avaliações continuam vendo a mesma sequência
  de episódios. Runs antigas continuam comparáveis.
- Efeito esperado: menos VRAM e RAM por run (2 simuladores em vez de 2 + nº de avaliações). Isso permite
  mais runs por nó e treinos longos.
- O job 2707 (seeds 0 1 2, 5M) não recebe a correção e deve ser cancelado quando as 5 seeds forem
  relançadas com ela (1M passos, decisão do usuário em 2026-12-02).

## Perguntas em aberto

1. **Só fechar direito ou também reutilizar o ambiente de avaliação?** Proposta: só fechar direito (R1–R6)
   nesta spec. Reutilizar fica para uma spec de velocidade.
2. **Branches.** A correção do `close()` fica no submódulo `biguagym`. Proposta: fazer o commit na branch
   `spec/vazamento-simulador` do submódulo a partir da `spec/rotacao-hydrone` dele (o código que treina
   hoje), e então levá-lo para a `spec/rotacao-hydrone` (R7). O regulamento pede criar a branch da spec a
   partir da `testes-ambientes`, mas a `testes-ambientes` não tem o Goto e não serve para o teste do R7.
   Posso usar essa base?
   **Resposta do usuário (2026-12-03): sim.**
3. **Achado (fora de escopo, mas importa para o relançamento):** `run.py:157` faz `env.reset(seed=idx)`,
   mas o sorteio de alvos do Goto (`biguagym/core/goto.py:320–323`) usa `self.rng`, criado com
   `default_rng(seed=42)` (`base_env.py:517`) e nunca re-semeado. Ou seja, as 5 seeds treinariam com a
   **mesma sequência de alvos**, e a variação entre seeds viria só do agente e do simulador. Corrigir antes de
   relançar (outra spec, `seeds-ambiente`) ou aceitar e registrar?
   **Decisão (2026-12-03, delegada pelo usuário): manter `default_rng(42)` e registrar.** Os outros 8 ambientes do artigo já
   foram treinados assim; mudar só no Goto deixaria o protocolo diferente entre ambientes. A variação entre seeds vem
   do agente (inicialização, exploração) e do simulador. Registrar no texto do artigo. Corrigir para todos fica como
   trabalho futuro (spec `seeds-ambiente`).
