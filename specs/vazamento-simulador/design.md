Status: rascunho

# vazamento-simulador — Design

Base: requisitos aprovados em 2026-12-03 (`requirements.md`). Código lido na branch de treino `spec/rotacao-hydrone`
(repositório `9bcede7`, submódulo `364ba77`) e no biguasim 1.1.0 instalado (`~/biguasim/src/biguasim/environments.py`),
sem modificar nada.

## Arquivos afetados

| Arquivo | Mudança |
|---|---|
| `biguagym/core/base_env.py` (submódulo), `BiguaGymEnv.close()` | Chama `__on_exit__()` do ambiente do biguasim (mata o Unreal e espera até 10 s), tira o registro do `atexit` e é idempotente. Funciona também quando `self._env` nunca foi criado. |
| `workspace.py`, `Workspace.evaluate()` | O laço de avaliação fica dentro de `try/finally: eval_env.close()`, para que uma exceção no meio da avaliação também feche o simulador. |
| `workspace.py`, `Workspace.train()` | O laço de treino e a avaliação final ficam dentro de `try/finally: self.env.close()` (R5 com `runs > 1` e R6 com exceção). |
| `run.py`, `main()` / `__main__` | Instala um tratador de `SIGTERM` e `SIGHUP` que converte o sinal em `SystemExit`. Assim `finally` e `atexit` rodam também com `timeout`, `scancel` e queda da sessão ssh (R6). |
| `specs/vazamento-simulador/log.md` (novo) | Registro de cada tarefa, comando e resultado. |
| `tools/monitor_sim.sh` (novo, ferramenta de teste) | Amostra a cada 10 s `pgrep -c -f Binaries/Linux/Holodeck` e a VRAM usada para um CSV (critérios de aceitação). |
| `tools/teste_close.py` (novo, ferramenta de teste) | `gym.make` + `close()` duas vezes, e `close()` num ambiente cuja construção falhou (R2). |

Nada muda em `smoke_test.py`, nos ambientes (dinâmica, recompensas, observações), nos agentes, no biguasim nem nos
arquivos de configuração.

## Solução proposta

### 1. `BiguaGymEnv.close()` (R1, R2, R3)

No biguasim 1.1.0, `BiguaSimEnvironment.__on_exit__()` (`environments.py:1053`) faz `_client.unlink()` (memória
compartilhada e semáforos), `_world_process.kill()` e `_world_process.wait(10)`, e marca `_exited`. Uma segunda chamada
retorna logo. O processo é o próprio binário `Holodeck` (`subprocess.Popen(arguments)`, linha 991, sem shell no meio),
então o `kill()` encerra o Unreal. O nome `__on_exit__` termina com dois sublinhados, logo não sofre *name mangling* e
pode ser chamado de fora da classe.

```python
# biguagym/core/base_env.py
import atexit

    def close(self) -> None:
        """Fecha a gravação e encerra o processo do simulador (idempotente)."""
        if getattr(self, "_recording", False):
            self.stop_recording()                      # R3: fecha o .mp4 antes de matar o Unreal
        env = self.__dict__.pop("_env", None)          # R2: 2ª chamada, ou construção que falhou, chega aqui com None
        if env is None:
            return
        on_exit = getattr(env, "__on_exit__", None)
        if on_exit is not None:
            on_exit()                                  # R1: kill() + wait(10) do processo Holodeck
            atexit.unregister(on_exit)                 # o atexit deixa de segurar uma referência ao ambiente
```

Quando a construção falha dentro de `biguasim.make` (por exemplo, "Timed out waiting for binary to load"), o
`self._env` nunca é atribuído. O processo já iniciado fica com o `atexit` do próprio biguasim, como hoje (fora de
escopo).

### 2. `Workspace.evaluate()` (R4)

Hoje um `close()` correto já basta para cumprir o R4: abre um simulador por avaliação e fecha no fim. O `try/finally`
cobre o caso de exceção no meio da avaliação:

```python
    def evaluate(self, max_average, step, record_path: str = None) -> tuple:
        from utils import eval_mode as _eval_mode
        eval_env = self._build_eval_env()
        try:
            ...  # laço atual, sem mudanças
        finally:
            eval_env.close()
        mean_ep_reward = float(np.mean(all_ep_rewards))
        ...
```

`eval_env` é o ambiente embrulhado pelo `gym.make` (`OrderEnforcing`, `PassiveEnvChecker`). O `close()` dos wrappers
do gymnasium repassa para o `BiguaGymEnv.close()`.

### 3. `Workspace.train()` (R5, R6)

```python
    def train(self) -> None:
        self.logger.system_monitor.start()
        try:
            ...  # laço de treino + avaliação final, sem mudanças
        finally:
            self.env.close()      # já era chamado no fim; agora também em exceção
        self.logger.save_profilers()
        ...
```

Com `runs > 1`, o próximo `gym.make` do `run.py` (linha 156) só acontece depois do `train()` retornar, então o
simulador de treino da seed anterior já foi encerrado (R5).

### 4. Sinais no `run.py` (R6)

O Python já roda `finally` e `atexit` em `KeyboardInterrupt` (SIGINT) e em exceção (o Hydra captura e chama
`sys.exit(1)`). Com **SIGTERM** (enviado por `timeout -k 60` da fila e pelo `scancel` do Slurm) e **SIGHUP** (queda
da sessão), o comportamento padrão termina o processo **sem** rodar `atexit`, e o simulador fica órfão. Por isso:

```python
# run.py
import signal, sys

def _sair_por_sinal(signum, frame):
    raise SystemExit(128 + signum)     # vira exceção no thread principal: roda finally e atexit

if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn')
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, _sair_por_sinal)
    main()
```

O `timeout -k 60` manda SIGKILL 60 s depois do SIGTERM, e o Slurm 30 s depois (`KillWait`). Fechar 2–3 simuladores
leva bem menos que isso (`wait(10)` cada). Com SIGKILL e OOM-killer nada roda (fora de escopo).

### 5. Branches (R7; resposta do usuário à Pergunta 2)

- **Submódulo:** branch `spec/vazamento-simulador` criada a partir da `spec/rotacao-hydrone` do submódulo (`364ba77`),
  com a mudança do `close()`.
- **Repositório:** a branch `spec/vazamento-simulador` existente (só com commits da spec, criada de uma
  `testes-ambientes` antiga) recebe um **merge** da `spec/rotacao-hydrone`, sem reescrever o histórico já publicado.
  As mudanças de `workspace.py`/`run.py` e o novo ponteiro do submódulo vão nela.
- **Ao concluir:** merge da `spec/vazamento-simulador` na `spec/rotacao-hydrone` (repositório e submódulo), que é de onde
  os treinos do cluster saem. Push só no `origin` (fork `mgmateus`) e nos forks `ttszin`, nunca em `hydrone-furg/*`.

## Alternativas consideradas

- **Reutilizar um único ambiente de avaliação entre avaliações** — economiza a carga do Unreal (~10–20 s) a cada
  avaliação. Descartada nesta spec (Pergunta 1): exige re-semear o sorteio para manter as avaliações iguais às de
  hoje e muda mais o `workspace.py`. Fica para uma spec de velocidade.
- **Corrigir no harness sem tocar no submódulo** (por exemplo, `eval_env.unwrapped._env.__on_exit__()` no
  `workspace.py`) — descartada: deixaria `close()` errado para todo outro usuário do `biguagym` (smoke tests,
  scripts de diagnóstico) e acessaria um atributo privado de fora.
- **Usar `with biguasim.make(...) as env`** — o ambiente precisa viver além de um bloco (é atributo do `BiguaGymEnv`).
  O `__exit__` só chama `__on_exit__`, que é o que o `close()` passa a fazer.
- **Matar os processos pelo nome no fim do run** (`pkill -f Holodeck`) — descartada: mataria simuladores de outros
  runs e de outras pessoas no mesmo nó (regra 3 do CLAUDE.md).
- **Alterar o biguasim** (por exemplo, um `close()` próprio) — fora de escopo; não se mexe nos clones do BiguaSim.

## Riscos

- **O `kill()` (SIGKILL) do Unreal no meio de uma escrita do simulador** (log, memória compartilhada) → é o mesmo
  que o `atexit` já faz hoje no fim de todo processo. O `_client.unlink()` vem antes e libera a memória compartilhada.
- **Algum código usar o ambiente depois do `close()`** → `self._env` some, e um `step()` depois do `close()` dá
  `AttributeError` em vez de usar um simulador morto. Procurar usos com `grep` na execução. Hoje, depois do
  `close()`, o `workspace` só faz `del`.
- **Fechar o ambiente de avaliação e abrir o próximo em seguida** (a cada `eval_freq`) → o `wait(10)` garante que o
  processo terminou antes do `return`. O `uuid4` novo evita colisão de nomes de memória compartilhada.
- **Tratador de SIGTERM e o Hydra/multiprocessing** → o tratador só é instalado no processo principal do
  `run.py` (`__main__`). Os runs usam `hydra/launcher=basic`, sem processos filhos do Python.
- **Mudar resultados** → não muda a dinâmica, as recompensas, a ordem das avaliações nem os sorteios (cada avaliação
  continua recriando o ambiente com `reset(seed=self.seed)`). Runs antigas continuam comparáveis.
- **Outros usuários do submódulo** (sessão tcc, outros clones) → a mudança fica só nas branches `spec/*` dos forks
  permitidos e não toca em `~/biguasim_tcc` nem em `~/biguasim_gold`.

## Plano de verificação

Medição em todos os testes: `tools/monitor_sim.sh <saida.csv>` em paralelo (processos Holodeck e VRAM a cada 10 s).
~~Testes no notebook~~ **Testes no cluster2** (ver "Mudança de 2026-12-06" abaixo) com `HydroneGotoPilares-v0` + td3 (biguasim 1.1.0), e o R7 com `-v1` + cuprl. Todos
≤ 3000 passos. Depois de cada um, conferir órfãos (regra 3).

| Requisito | Como verificar |
|---|---|
| Linha de base (antes da correção) | `python run.py env=HydroneGotoPilares-v0 agent=td3 num_train_steps=2000 eval_freq=500 num_eval_episodes=1 runs=1 agent.learning_starts=500` + monitor → processos sobem +1 por avaliação (até 6) e a VRAM sobe junto. CSV e conclusão no `log.md`. |
| R1 | `python smoke_test.py --env HydroneGotoPilares-v0 --steps 50` → `summary.json` com `sim_alive_after_env_close: false`. |
| R2 | `python tools/teste_close.py` → `close()` duas vezes sem exceção; `close()` num `BiguaGymEnv` sem `_env` (objeto criado com `__new__`) sem exceção; 0 processos no fim. |
| R3 | o `run.py` da linha de base, depois da correção → `eval/eval_0.mp4` abre (`cv2.VideoCapture`) e tem o número de quadros do episódio. |
| R4 | o mesmo `run.py` depois da correção + monitor → processos ≤ 2 em todas as amostras; VRAM no fim ≈ VRAM depois da 1ª avaliação (± 300 MB). |
| R5 | `python run.py ... num_train_steps=1000 eval_freq=500 runs=2` + monitor → durante a seed 1, só os processos dela; 0 processos depois que o `run.py` sai. |
| R6 | o `run.py` de R4, com `kill -INT <pid>` durante uma avaliação; depois `kill -TERM <pid>`; depois `timeout -s TERM 60 python run.py ...` → em todos, 0 processos Holodeck ~15 s depois, e o `saida.log` mostra a saída limpa. |
| R7 | depois do merge na `spec/rotacao-hydrone`, no cluster2: `HydroneGotoPilares-v1` + cuprl, `num_train_steps=3000 eval_freq=1000 agent.learning_starts=500` + monitor → processos ≤ 2; observação com a mesma forma, recompensa e perdas finitas, como no piloto de novembro. Junto, o benchmark (`bench_paralelo.sbatch`) já roda com a correção. |

## Mudança de 2026-12-06 — testes no cluster2, não no notebook (aguarda aprovação)

**O que estava errado:** o plano previa as T3–T6 no notebook. Ao rodar a T3 (2026-12-06 00:32), o `run.py` falhou com
`biguasim.exceptions.NotFoundException: Package `SkyDive` not found!`. O notebook só tem os mundos da 1.0.0
(`~/.local/share/biguasim/1.1.0/worlds` está vazio), e o servidor de mundos da 1.1.0 só responde na rede da universidade.
O `HydroneGotoPilares` (e qualquer ambiente na 1.1.0) não abre no notebook. O lab tem a 1.1.0, mas está ocupado pela
sessão tcc (pediu para não abrir outro BiguaSim lá).

**Mudança proposta:** rodar as verificações das T3–T6 no **cluster2** (livre; 1.1.0 com SkyDive; V100S 32 GB), via Slurm:
- uma worktree própria no cluster2 (`~/vazamento-simulador`, branch `spec/vazamento-simulador`, com o submódulo), sem
  mexer no checkout usado pelos treinos (`~/biguagym-v0.1.0`);
- um script novo `tools/teste_vazamento.sbatch` (ferramenta de teste, como o `monitor_sim.sh`) que recebe `TESTE=base|close|
  r4r5|r6`, faz `git checkout` do commit pedido, roda o `monitor_sim.sh` junto e grava tudo em
  `logs/vazamento/<teste>_<job>/` (CSV do monitor, `saida.log`, `summary`). No R6, o próprio script manda `kill -INT` (durante
  uma avaliação), `kill -TERM` (durante o treino) e usa `timeout -s TERM`, e mede os processos 15 s depois;
- leio os resultados pelo login (via a tela do lab, pedindo a vez à tcc).

**O que não muda:** a solução (§1–§5), os comandos de cada verificação, os critérios (≤ 2 processos, VRAM estável ± 300 MB,
`.mp4` íntegro, 0 processos depois de sinais), o limite de ≤ 3000 passos. Só o lugar onde os testes rodam. O critério
"VRAM até ~90% dos 6 GB" da T3 vira "até ~90% dos 32 GB"; com ≥ 4 processos o vazamento já está demonstrado.

**Risco:** o monitor conta os processos Holodeck do nó inteiro (`pgrep`). Rodo com `-w cluster2 --exclusive` para não haver
simuladores de outras pessoas no nó durante a medição.
