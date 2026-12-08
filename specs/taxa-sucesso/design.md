Status: aprovado

# taxa-sucesso — Design

## Arquivos afetados
| Arquivo | Mudança |
|---|---|
| `sucesso.py` (novo, raiz) | Funções puras: `resultado_info(info)` (tira `reached_goals` e `termination_reason` do `info`, escalar ou vetorizado), `sucesso(res)` (a definição do requirements), `resumo(episodios)` (taxa, média de alvos, contagem de motivos, IC95% de Wilson), `COLUNAS_*` e `gravar_csv(caminho, linhas)`. |
| `workspace.py` | `_step_env` guarda o `info` do último passo em `self._ultimo_info` (a assinatura e o retorno não mudam). Laço de avaliação extraído para `rodar_episodios(env, n, step)`, que devolve uma lista de episódios (`recompensa`, `alvos`, `motivo`, `sucesso`, `passos`). O `evaluate` passa a chamá-lo e registra no `eval.log` `success_rate`, `mean_reached_goals` e `reason_<motivo>`, além de gravar `eval/episodios_<passo>.csv`. No fim de cada episódio de treino: `train/reached_goals`, `train/success` e uma linha em `episodios_treino.csv`. |
| `logger.py` | `Logger.episodios_treino_path` (`<run>/episodios_treino.csv`). Com `retomar=False`, apaga o arquivo velho no início (como faz com `train.log`). Método `registrar_episodio_treino(linha)`, que acrescenta uma linha com cabeçalho se o arquivo for novo. |
| `checkpoint.py` | `cortar_episodios_treino(csv, passo)`: tira as linhas com `frame > passo`, com arquivo temporário + `os.replace` (como `cortar_curva`). Não muda o formato do checkpoint. |
| `run.py` | Depois de `cortar_curva`, chama `cortar_episodios_treino` no `episodios_treino.csv` do run (R6). |
| `config/config.yaml`, `config/config.py` | `num_eval_episodes: 20` (R9). |
| `tools/avaliar_sucesso.py` (novo) | Script do R7/R8 (abaixo). |
| `tools/env_falso.py` | Novo `FalsoGotoInfo-v0`: como o `FalsoGoto-v0`, mas com `info` conhecido e reprodutível (abaixo). |
| `tools/teste_sucesso.py` (novo) | Testes de unidade do R1/R2/R5 (`sucesso.py` e `_step_env`/`rodar_episodios` com ambiente falso, sem simulador). |
| `specs/taxa-sucesso/log.md`, `TESTES.md` | Registro. |

## Solução proposta

### 1. Ler o `info` sem mudar o resto (R1, R5)
```python
# workspace.py
def _step_env(self, env, action) -> tuple:
    next_obs, reward, done, truncated, info = env.step(action)
    self._ultimo_info = info            # R1: só guarda; o retorno é o mesmo de antes
    ...
    return next_obs, reward_scalar, done, truncated
```
```python
# sucesso.py
def _escalar(v):
    a = np.asarray(v.cpu() if hasattr(v, 'cpu') else v, dtype=object).reshape(-1)
    return a[0] if a.size else None

def resultado_info(info) -> dict:
    """{'alvos': int|None, 'motivo': str|None} do último passo do episódio; {} se o ambiente não informa nada (R5)."""
    if not isinstance(info, dict) or not ({'reached_goals', 'termination_reason'} & info.keys()):
        return {}
    alvos = info.get('reached_goals')
    return {'alvos': None if alvos is None else int(_escalar(alvos)),
            'motivo': None if info.get('termination_reason') is None else str(_escalar(info['termination_reason']))}

def sucesso(res: dict):
    """Definição do requirements: 'success' no motivo, senão alvos >= 1 (Goto); None se não há informação."""
    if not res:
        return None
    if res.get('motivo') == 'success':
        return True
    return bool(res.get('alvos') or 0) if res.get('alvos') is not None else (False if res.get('motivo') else None)
```
- Basta o `info` do **último** passo: `reached_goals` é cumulativo no episódio (Goto e os outros) e o
  `termination_reason` do fim é o que decide.
- O `info` vem do `gym.make` (wrappers padrão: `OrderEnforcing`, `PassiveEnvChecker`, `TimeLimit` quando houver),
  que o repassam sem mudar. Se o `TimeLimit` cortar antes do ambiente, o `termination_reason` fica `None` e o
  `truncated` é `True`: nesse caso o motivo gravado é `"timeout"`.

### 2. Avaliação (R2, R3, R9)
```python
def rodar_episodios(self, env, n, step, gravar_video=True) -> list:
    eps = []
    for k in range(n):
        if gravar_video: env.unwrapped.start_recording(f"{self.logger.eval_dir}/eval_{k}.mp4")
        obs = self._reset_env(env); self._ultimo_info = None; total, passos, fim = 0.0, 0, False
        while not fim:
            with torch.no_grad(), _eval_mode(self.agent):
                action = self._select_action(obs, step, eval_mode=True)
            obs, r, done, trunc = self._step_env(env, action)
            env.unwrapped.render(); total += r; passos += 1; fim = done or trunc
        if gravar_video: env.unwrapped.stop_recording()
        res = sucesso_mod.resultado_info(self._ultimo_info)
        if res and res['motivo'] is None and trunc: res['motivo'] = 'timeout'
        eps.append({'episodio': k, 'recompensa': total, 'passos': passos, **res, 'sucesso': sucesso_mod.sucesso(res)})
    return eps
```
- `evaluate` continua igual por fora (cria o ambiente, `try/finally` com `close()`, `mean_ep_reward`, `best_ep_reward`,
  vídeo do melhor), só que a partir da lista. Se algum episódio tiver `sucesso` não `None`:
  `logger.log('eval/success_rate', ...)`, `eval/mean_reached_goals` e `eval/reason_<motivo>` (contagem; o nome do
  motivo passa por `re.sub(r'\W', '_', ...)`).
- `eval/episodios_<passo>.csv` (`passo, episodio, recompensa, alvos, motivo, sucesso, passos`) em
  `logger.eval_dir`, gravado sempre (com colunas vazias se o ambiente não informar).
- Console: `COMMON_EVAL_FORMAT` ganha `('success_rate', 'SR', 'float')`. Quando o campo falta, o console já mostra 0
  (`data.get(key, 0)`), e o `eval.log` (JSON) só tem o campo quando ele existe.
- R9: `num_eval_episodes: 20`. Só a avaliação periódica muda. Os vídeos de avaliação passam de 5 para 20 por avaliação
  (~mesmo tamanho por vídeo): com 10 avaliações por run, ~200 vídeos por run. A pasta `eval/` é sobrescrita a cada
  avaliação (`eval_<k>.mp4`), então o disco não cresce com o número de avaliações.

### 3. Treino (R4, R6)
- No bloco de fim de episódio do `train` (onde hoje se registra `train/episode_reward` e `record_curve`), com o
  `self._ultimo_info` do último passo do episódio anterior:
  ```python
  res = sucesso_mod.resultado_info(self._ultimo_info)
  if res:
      self.logger.log('train/reached_goals', res.get('alvos') or 0, step)
      self.logger.log('train/success', float(bool(sucesso_mod.sucesso(res))), step)
  self.logger.registrar_episodio_treino({'episodio': self.episode, 'frame': step, 'recompensa': ...,
                                         'alvos': ..., 'motivo': ..., 'sucesso': ...})
  ```
  O `frame` é o mesmo `step` passado ao `record_curve`, para os dois arquivos se cruzarem por `frame`.
- O episódio interrompido pela retomada já não é registrado (`_recomeco_sem_registro`, spec `retomada-treino`);
  o mesmo `if` vale para a linha nova.
- `episodios_treino.csv` recebe a linha na hora (`open(..., 'a')`, uma linha por episódio, ~150 passos, nenhum custo
  perceptível). Numa queda, as linhas depois do checkpoint são cortadas por `cortar_episodios_treino` no `run.py`,
  logo depois de `cortar_curva` e só depois de um `load` bem-sucedido, como a curva.
- Checkpoint: nada novo no `meta.json` nem no estado. Um checkpoint gravado antes da spec retoma igual. O
  `episodios_treino.csv` só começa a ter linhas do ponto da retomada em diante (R6: "aceitar checkpoints antigos").

### 4. Script `tools/avaliar_sucesso.py` (R7, R8)
```
python tools/avaliar_sucesso.py --run <logs/cuprl-pixel/HydroneGotoPilares-v1/run_0> \
    [--modelo best|last|checkpoint] [--episodios 20] [--seed 1000] [--saida <pasta>] [--video] [-- <overrides Hydra>]
```
1. **Configuração:** deduz agente, observação, ambiente e seed do caminho (`logs/<agente>-<obs>/<env>/run_<s>`).
   Se houver checkpoint, confere com o `meta.json` (`env`, `agente`, `seed`). Compõe o `config/config.yaml` com Hydra
   (`env=<env> agent=<agente> agent.buffer_size=100` + overrides extras depois de `--`, ex.:
   `+env_kwargs.reward_version=v0`) e aplica o `_resolve_env` do `run.py`, para ter os mesmos `env.kwargs` do treino
   (ex.: `pixel_channels` do CUPRL). O buffer de 100 posições evita alocar os ~5,4 GB do buffer de treino.
2. **Agente:** monta um `Workspace(cfg, env, ...)` com um logger mínimo (`eval_dir` = pasta de saída, `log` sem
   efeito), para usar **o mesmo** `rodar_episodios` do treino (mesmas `_reset_env`, `_select_action(eval_mode=True)`,
   `eval_mode`).
3. **Pesos:**
   - `best`: `best_models/actor_best.pt` → `agent.actor.load_state_dict`;
   - `last`: `models/actor_last.pt`;
   - `checkpoint`: `checkpoint.carregar_agente(agent, torch.load(ck/agente.pt))`, com o estado inteiro.

   Só o ator é usado em modo de avaliação, e no CUPRL o encoder do ator está dentro do `state_dict` dele. Os arquivos são
   lidos uma vez, com cópia: primeiro copiados para a pasta de saída, depois carregados de lá. Assim uma gravação do
   treino no meio da leitura não corrompe a avaliação, e o script nunca escreve na pasta do run (R8).
4. **Execução:** `env = gym.make(...)`, `env.reset(seed=--seed)` e `rodar_episodios(env, N, passo, gravar_video=--video)`
   dentro de `try/finally: env.close()` (1 simulador; o `close()` da spec `vazamento-simulador` encerra o processo).
   A seed padrão 1000 é diferente das do treino (0–4), para não repetir a sequência de alvos da avaliação periódica.
5. **Saída:** na tela, a taxa de sucesso com IC95% (Wilson), a média e o máximo de alvos, a contagem de motivos e a
   recompensa média. Também grava `<saida>/episodios.csv` e `<saida>/resumo.json`, com o modelo, o passo de origem
   (do `meta.json`, ou a data de modificação do `.pt`), a seed e os commits do repositório e do submódulo. A saída
   padrão é `avaliacoes/<env>/run_<s>_<modelo>_<data>/`, fora da pasta do run.

### 5. Ambiente falso com `info` (testes)
`FalsoGotoInfo-v0` herda o `FalsoGoto` (estado, Box(12)) e define o resultado de cada episódio por uma tabela fixa,
ciclando pelo número do episódio (contado no `reset`):

| episódio % 4 | duração | `reached_goals` no fim | `termination_reason` | sucesso esperado |
|---|---|---|---|---|
| 0 | 200 (truncado) | 0 | `"timeout"` | não |
| 1 | 120 (terminado) | 2 | `"parede"` | sim |
| 2 | 80 (terminado) | 0 | `"obstaculo"` | não |
| 3 | 200 (truncado) | 1 | `"timeout"` | sim |

Os valores esperados de cada avaliação e da curva saem da tabela. Os episódios não têm sempre 200 passos, e isso
também testa o `frame` do `episodios_treino.csv`.

## Alternativas consideradas
- **Mudar `_step_env` para devolver o `info`** — descartada: muda a assinatura usada em `train` e `evaluate`, e
  quem chama teria de desempacotar mais um valor. Guardar em `self._ultimo_info` não muda nada para quem não usa.
- **Acrescentar colunas no CSV de curva** — descartada pelo requisito: o `seed_curves`, o `seed_previsto` da
  `fila_cluster.sh` (coluna 5 = seed, 6 = frame) e os gráficos leem esse CSV por posição/nome.
- **Gravar `episodios_treino.csv` só no `flush_curve`, como a curva** — descartada: o `flush` só roda na avaliação
  e no checkpoint (até 100k passos de atraso). Gravar na hora e cortar na retomada é mais simples, e o arquivo
  pode ser lido durante o treino.
- **Script carregando o agente sem `Workspace`** — descartada: teria de repetir `_reset_env`, `_select_action`,
  `eval_mode` e a construção do agente, que mudam por família (CUPRL com Dict de pixels). Reusar o `Workspace`
  garante o mesmo caminho da avaliação periódica.
- **Sucesso do Goto = terminar sem colidir** ou **= N alvos** — descartadas na definição (ver requirements).

## Riscos
- **Ambientes vetorizados ou wrappers que mudam o `info`** → o `_escalar` pega o 1º elemento, como o `_step_env`
  já faz com `done`/`reward`. Os ambientes do artigo devolvem `dict` simples. Teste com o `FalsoGotoInfo`.
- **PPO** → conferido: há um só `Workspace` (`workspace.py:13`), e todo agente, PPO incluído, passa pelo mesmo
  `_step_env` e `evaluate`. Ganha os campos como os outros, sem caminho especial.
- **Avaliação 4× mais longa (R9)** → ~14 min a cada 100k por seed (~2% do tempo). Registrado no requirements.
- **Script no lab com 2 treinos** → ~7 GB disponíveis: 1 simulador (~2–3 GB) + ator na GPU (~1 GB) + buffer de 100.
  Medir com `free`/`nvidia-smi` antes e durante. Se o disponível cair abaixo de 3 GB, parar o script (o treino tem
  prioridade).
- **Os treinos em andamento não ganham os campos** até serem relançados com o código novo (decisão do usuário, depois
  do checkpoint de 250k). Até lá, o script é a fonte da taxa de sucesso.
- **Runs antigos** (sem `episodios_treino.csv`, `eval.log` sem `success_rate`) continuam legíveis. Nada lê os campos
  novos obrigatoriamente.

## Plano de verificação
| Requisito | Como verificar |
|---|---|
| R1 | `tools/teste_sucesso.py`: `_step_env` com `FalsoGoto-v0` e `FalsoGotoInfo-v0` devolve exatamente o que devolvia antes (mesmas obs/recompensas com o mesmo `rng`), e `_ultimo_info` igual ao `info` do último passo. `resultado_info`/`sucesso` com `info` escalar, array numpy, tensor, sem chaves e com `"success"`. |
| R2, R3 | `run_falso.py env=FalsoGotoInfo-v0 agent=td3 num_train_steps=3000 eval_freq=1500 num_eval_episodes=8`: `eval.log` com `success_rate = 0.5`, `mean_reached_goals = 0.75`, `reason_timeout = 4`, `reason_parede = 2`, `reason_obstaculo = 2` em cada avaliação; `eval/episodios_<passo>.csv` com 8 linhas iguais à tabela. |
| R4 | o mesmo run: `episodios_treino.csv` com uma linha por episódio da curva (mesmos `frame`), motivos e alvos ciclando como na tabela; `train.log` com `reached_goals` e `success`. |
| R5 | o mesmo com `env=FalsoGoto-v0`: `eval.log` sem os campos novos e sem erro; `episodios_treino.csv` com `alvos`/`motivo`/`sucesso` vazios; curva igual à de antes (mesmas colunas, mesmos frames). |
| R6 | `ENV=FalsoGotoInfo-v0 tools/teste_retomada.sh` (queda no passo 2300, retomada do 2000): `episodios_treino.csv` sem episódio repetido, frames crescentes, linhas depois do 2000 cortadas. Checkpoint antigo: retomar de um `ckpt_*` gravado pelo código da `spec/retomada-treino` (sem a spec) e ver que roda. |
| R7 | `tools/avaliar_sucesso.py --run <run do teste R2> --modelo checkpoint --episodios 8` (e `best`, `last`): taxa 0,5, alvos 0,75, motivos como na tabela; `resumo.json` e `episodios.csv` fora do run; `find <run> -newer <marca>` vazio (nada escrito no run). |
| R8 (real) | no PC do lab, com os 2 treinos rodando: `tools/avaliar_sucesso.py --run treinos/goto_v1_1m_lab/s0/logs/.../run_0 --modelo best --episodios 20`. Mostra a taxa; `free`/`nvidia-smi` antes, durante e depois; passos dos 2 treinos crescendo; 0 simuladores do script no fim. Repetir para os modelos do backup do cluster (seeds 0–4, ~120k). |
| R9 | `grep num_eval_episodes config/config.yaml config/config.py` → 20; um run falso sem `num_eval_episodes` → `eval/episodios_<passo>.csv` com 20 linhas. |
| Regressão | `tools/teste_checkpoint.py` (4 agentes) e `tools/teste_retomada.sh` (td3 e cuprl) continuam OK. |
