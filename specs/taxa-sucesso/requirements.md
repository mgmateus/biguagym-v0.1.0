Status: aprovado

# taxa-sucesso — Requisitos

## Contexto

O usuário quer acompanhar a **taxa de sucesso** dos treinos do Goto (e dos outros ambientes), não só a recompensa.
Hoje isso não é possível:

1. **Os ambientes já informam o resultado, mas o harness descarta.** O `info` de cada passo traz:
   - Goto (`biguagym/core/goto.py:607`): `reached_goals` (alvos atingidos no episódio; ao chegar, o ambiente sorteia
     outro alvo e o episódio continua) e `termination_reason` (o nome da colisão, `"timeout"` ou `None`);
   - os outros ambientes (`biguagym/core/environments.py:385, 540, 671, 1140`): `reached_goals` e
     `termination_reason` (`"success"`, o nome da falha, `"timeout"` ou `None`, por `_termination_reason`, linha 326).
     O `LandEnv` da linha 1833 tem `reached_goals`, mas não `termination_reason`.

   `Workspace._step_env` (`workspace.py:117`) faz `next_obs, reward, done, truncated, _ = env.step(action)` e ignora o
   `info`. `Workspace.evaluate` (`workspace.py:128`) registra só `episode`, `mean_ep_reward`, `best_ep_reward` e
   `duration` no `eval.log`. O treino (`workspace.py:206–264`) registra a recompensa do episódio e a curva
   (`logger.record_curve`) com `episode, frame, episode_reward, duration`.
2. **Não há como avaliar um modelo salvo à parte.** Os modelos ficam em `models/actor_last.pt` (sobrescrito a cada
   avaliação), em `best_models/*_best.pt` e, com a spec `retomada-treino`, no checkpoint (`ckpt_*/agente.pt`). Os
   `load()` dos agentes (`cuprl.py:517` etc.) esperam `actor_<passo>.pt`, que não existe, e nenhum script roda
   episódios a partir de um modelo salvo.
3. **Situação atual (2026-12-08 11:20).** Goto 1M no PC do lab, seeds 0 e 1 em ~163k passos. A recompensa média da
   avaliação continua em ~−1,03, como no passo 0, e na curva de treino também (últimos 400 episódios: −1,029 e
   −1,030). Sem a taxa de sucesso não dá para saber se o Hydrone já chega a algum alvo.

## Objetivo

Registrar em cada avaliação, e por episódio de treino, quantos alvos o agente atingiu e por que o episódio terminou,
com a taxa de sucesso no `eval.log`. Ter um script que avalie um modelo salvo (ou um checkpoint) em N episódios e
mostre a taxa de sucesso, sem mexer no treino em andamento.

## Fora de escopo
- Mudar a recompensa, os ambientes, os agentes ou o critério de término dos episódios.
- Mudar o formato do CSV de curva (`curves/*.csv`): o `seed_curves` e os gráficos dependem dele.
- Gráficos da taxa de sucesso (podem vir depois, a partir dos arquivos novos).
- Parar ou relançar os treinos em andamento: isso é decisão do usuário (ver "Impacto").

## Definição de sucesso de um episódio
Decidida em 2026-12-08: o usuário pediu que eu escolhesse o melhor critério.
- **Goto: sucesso = chegar ao 1º alvo (a menos de `RAIO_CHEGADA` = 0,4 m) antes de qualquer colisão e antes do fim do
  tempo, ou seja, `reached_goals >= 1` no fim do episódio.**
  - Como toda colisão (`contato`, `parede`, `altura`, `obstaculo`/pilar) termina o episódio, `reached_goals >= 1`
    equivale a "chegou ao alvo sem colidir no caminho".
  - É o critério padrão de navegação até um ponto (Anderson et al., 2018, "On Evaluation of Embodied Navigation
    Agents": sucesso = parar a menos de um raio do alvo dentro do limite de passos), aplicado ao 1º alvo.
  - Não uso "terminar o episódio sem colidir": depois de cada alvo o Goto sorteia outro e o episódio só acaba por
    colisão ou tempo, então isso misturaria "não chegou" com "chegou a vários alvos e bateu depois".
  - Métricas complementares, registradas junto:
    - **média de alvos por episódio** (`mean_reached_goals`): a medida contínua do trabalho do Dranaju, com alvos
      encadeados;
    - **taxa de colisão** (episódios que acabaram em colisão, por tipo);
    - **taxa de tempo esgotado**.
- **Outros ambientes:** sucesso = o episódio terminou com `termination_reason == "success"`. Se o ambiente não tiver
  `termination_reason`, vale `reached_goals >= 1`.
- **Ambientes sem `reached_goals` nem `termination_reason` no `info`:** sem taxa de sucesso (campo ausente), sem erro.

## Requisitos
- **R1** — QUANDO um passo de treino ou de avaliação devolver `info`, O SISTEMA DEVE guardar o `reached_goals` e o
  `termination_reason` do último passo do episódio, sem mudar observação, ação, recompensa, `done` nem `truncated`.
- **R2** — QUANDO uma avaliação terminar, O SISTEMA DEVE registrar no `eval.log`, junto dos campos atuais:
  `success_rate` (fração dos episódios com sucesso, pela definição acima), `mean_reached_goals` e a contagem de cada
  `termination_reason` (ex.: `reason_timeout`, `reason_colisao_pilar`).
- **R3** — QUANDO uma avaliação terminar, O SISTEMA DEVE gravar um CSV por avaliação
  (`eval/episodios_<passo>.csv`) com uma linha por episódio: `passo, episodio, recompensa, alvos, motivo, sucesso,
  passos`.
- **R4** — QUANDO um episódio de treino terminar, O SISTEMA DEVE registrar no `train.log` `reached_goals` e
  `success` do episódio, e acrescentar uma linha a `episodios_treino.csv` na pasta do run
  (`episodio, frame, recompensa, alvos, motivo, sucesso`). O CSV de curva não muda.
- **R5** — QUANDO o ambiente não informar `reached_goals` nem `termination_reason`, O SISTEMA DEVE seguir como hoje,
  sem os campos novos e sem erro.
- **R6** — QUANDO um treino com checkpoint for retomado (spec `retomada-treino`), O SISTEMA DEVE continuar o
  `episodios_treino.csv` sem duplicar episódios (corta as linhas com `frame` depois do passo do checkpoint, como a curva),
  e aceitar checkpoints gravados antes desta spec.
- **R7** — QUANDO o usuário rodar `tools/avaliar_sucesso.py --run <pasta do run> [--modelo last|best|checkpoint]
  --episodios N --seed S`, O SISTEMA DEVE montar o ambiente e o agente com a configuração do run (`.hydra/config.yaml`),
  carregar os pesos escolhidos, rodar N episódios em modo de avaliação e mostrar a taxa de sucesso (com IC95%), a
  média de alvos, a contagem de motivos e a recompensa média, além de gravar um CSV por episódio. Sem gravar nada
  dentro da pasta do run, e encerrando o simulador ao terminar.
- **R9** — QUANDO um treino novo for lançado com a configuração padrão, O SISTEMA DEVE avaliar com 20 episódios
  (`num_eval_episodes: 20` em `config/config.yaml` e `config/config.py`; decisão do usuário em 2026-12-08), para a
  taxa sair em degraus de 5% e não de 20%.
- **R8** — QUANDO o script rodar ao lado de treinos em andamento, O SISTEMA DEVE abrir um único simulador e não ler
  nem escrever arquivos que o treino esteja gravando (exceto ler os pesos e a configuração).

## Critérios de aceitação
| Requisito | Comando | Resultado esperado |
|---|---|---|
| R1, R5 | `tools/teste_sucesso.py` (novo): `Workspace._step_env` com o `FalsoGoto-v0` (sem `info`) e com um `FalsoGotoInfo-v0` que devolve `reached_goals`/`termination_reason` conhecidos | obs, recompensa, `done` e `truncated` iguais aos de hoje; `info` guardado igual ao injetado; sem `info`, nada guardado e sem erro |
| R2, R3 | `run_falso.py env=FalsoGotoInfo-v0 agent=td3 num_train_steps=3000 eval_freq=1500 num_eval_episodes=4` | `eval.log` com `success_rate`, `mean_reached_goals`, `reason_*` corretos para os episódios injetados; `eval/episodios_<passo>.csv` com 4 linhas |
| R4 | o mesmo | `episodios_treino.csv` com uma linha por episódio, `frame` igual ao da curva; `train.log` com `reached_goals` e `success` |
| R5 | o mesmo com `FalsoGoto-v0` (sem `info`) | `eval.log` e curva como hoje, sem erro |
| R6 | `tools/teste_retomada.sh` com o ambiente que devolve `info` | `episodios_treino.csv` sem episódio repetido e com frames crescentes; retomada de checkpoint anterior à spec sem erro |
| R7 | `tools/avaliar_sucesso.py --run <run do teste R2> --modelo checkpoint --episodios 5` | taxa, alvos e motivos iguais aos dos episódios injetados; CSV gravado fora do run |
| R9 | `grep num_eval_episodes config/config.yaml` e um run falso sem `num_eval_episodes` na linha de comando | `20`; `eval/episodios_<passo>.csv` com 20 linhas |
| R7, R8 (real) | no PC do lab, com os treinos rodando: `tools/avaliar_sucesso.py --run <run_0 do Goto> --modelo best --episodios 20` | roda com 1 simulador a mais, mostra a taxa; os treinos seguem (passos crescendo), e 0 simuladores do script sobram no fim |

## Impacto nos experimentos
- Não muda ambientes, agentes, recompensas nem a curva: runs antigas e novas continuam comparáveis.
- O R9 muda o número de episódios de avaliação dos runs novos (5 → 20). Isso deixa a média da avaliação mais estável,
  mas não muda o treino. Nos treinos em andamento, ao relançar, é preciso passar `num_eval_episodes=20`: o
  `conferir` da retomada só avisa sobre `eval_freq`, então convém confirmar no design que não recusa.
- Só acrescenta campos ao `eval.log`/`train.log` e arquivos novos (`eval/episodios_*.csv`, `episodios_treino.csv`).
- Para os treinos do Goto em andamento no lab (seeds 0 e 1, desde 2026-12-07 21:34) passarem a registrar o sucesso, é
  preciso pará-los depois de um checkpoint (o 1º sai no passo 250k), atualizar o código e relançar (retomam do
  checkpoint). Os episódios anteriores ao relançamento ficam sem o registro novo; para eles vale o script do R7.
- O script do R7 roda um simulador a mais no lab: hoje há ~7 GB de RAM disponíveis com os 2 treinos. Um simulador com
  o agente em modo de avaliação (sem buffer) deve caber, mas será medido no teste real.

## Perguntas em aberto
Respondidas em 2026-12-08:
- Avaliação periódica: subir para 20 episódios (R9). Custa ~4× o tempo de cada avaliação (~3,5 min → ~14 min a cada
  100k passos por seed, ~2% do tempo de treino).
- Critério de sucesso: escolhido por mim a pedido do usuário (ver "Definição de sucesso").
- Branch `spec/taxa-sucesso` a partir da `spec/retomada-treino`: aprovado.
