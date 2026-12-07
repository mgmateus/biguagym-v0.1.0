"""Teste de equivalência do checkpoint (spec retomada-treino, R1, R4, R10), sem simulador.

Monta o runner do harness (``make_runner``) com espaços falsos nas formas do HydroneGotoPilares (-v0 para td3/sac/ddpg,
-v1 para cuprl), enche o buffer, faz algumas atualizações, grava o estado em disco, carrega num runner novo (pesos
iniciais diferentes) e compara:
  - todos os ``state_dict`` (redes, redes-alvo, otimizadores) e tensores soltos (``log_alpha``);
  - o buffer (arrays preenchidos, ``pos``, ``full``, ``frame``, prioridades);
  - os geradores aleatórios (``action_space`` e ``rng`` do ambiente);
  - no cuprl, os encoders continuam amarrados (o mesmo ``Parameter`` no ator e no crítico);
  - uma atualização a mais nos dois runners, com os mesmos sorteios, dá pesos iguais (pega estado que a introspecção
    não visse).
Roda na CPU (comparação bit a bit). Sai com código 1 se algo diferir.

Uso: python tools/teste_checkpoint.py --agente td3|sac|ddpg|cuprl [--n 300] [--atualizacoes 3] [--controle]
"""
import argparse
import os
import random
import shutil
import sys
import tempfile
import time

import numpy as np
import torch
from gymnasium import spaces

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

import checkpoint  # noqa: E402


class AmbienteFalso:
    """Só o que o ``make_runner`` e o checkpoint usam: espaços, ``unwrapped`` e ``rng``."""

    def __init__(self, pixel: bool, seed: int):
        if pixel:   # formas do HydroneGotoPilares-v1 com pixel_channels [rgb, depth] e pilha de 3 quadros 100×100
            self.observation_space = spaces.Dict({
                'rgb': spaces.Box(0, 255, (9, 100, 100), np.uint8),
                'depth': spaces.Box(0, np.inf, (9, 100, 100), np.float32),
                'state': spaces.Box(-np.inf, np.inf, (9,), np.float32),
            })
        else:       # HydroneGotoPilares-v0
            self.observation_space = spaces.Box(-np.inf, np.inf, (12,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.observation_space.seed(seed)
        self.action_space.seed(seed)
        self.rng = np.random.default_rng(seed)
        self.unwrapped = self


class LoggerMudo:
    """Os agentes chamam ``logger.log(...)`` nas atualizações; aqui não grava nada."""

    def __getattr__(self, nome):
        return lambda *a, **k: None


def compor_cfg(agente: str, n: int):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=os.path.join(RAIZ, 'config'), version_base=None):
        return compose('config', overrides=[f'agent={agente}', 'hydra/launcher=basic', f'agent.buffer_size={n}'])


def montar(cfg, pixel: bool, seed: int):
    from src.agents.runner import make_runner
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = AmbienteFalso(pixel, seed)
    return env, make_runner(cfg, env, torch.device('cpu'), total_steps=cfg.num_train_steps)


def amostra_obs(env):
    o = env.observation_space.sample()
    if isinstance(o, dict):
        o['depth'] = np.minimum(o['depth'], 10.0).astype(np.float32)   # Box com inf amostra valores enormes
        o['state'] = np.clip(o['state'], -10, 10).astype(np.float32)
        return o
    return np.clip(o, -10, 10).astype(np.float32)


def encher(env, runner, n: int):
    obs = amostra_obs(env)
    for i in range(n):
        prox = amostra_obs(env)
        a = env.action_space.sample()
        runner.store(obs, a, float(env.rng.normal()), prox, i % 50 == 49, False)
        obs = prox


def igual(a, b, caminho='') -> list:
    """Diferenças entre duas estruturas (tensores, arrays, dicts, listas, escalares)."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        ok = isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.shape == b.shape and torch.equal(a, b)
        return [] if ok else [caminho]
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return [] if np.array_equal(a, b) else [caminho]
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f'{caminho} (chaves {sorted(map(str, set(a) ^ set(b)))})']
        return [d for k in a for d in igual(a[k], b[k], f'{caminho}.{k}')]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [f'{caminho} (tamanho)']
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in igual(x, y, f'{caminho}[{i}]')]
    return [] if a == b else [caminho]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--agente', required=True, choices=['td3', 'sac', 'ddpg', 'cuprl'])
    ap.add_argument('--n', type=int, default=300, help='transições no buffer (= buffer_size: enche e dá a volta)')
    ap.add_argument('--atualizacoes', type=int, default=3)
    ap.add_argument('--disco', action='store_true',
                    help='testa a gravação atômica e as funções de disco (salvar/localizar/ler_meta/conferir/carregar/'
                         'cortar_curva/descartar) em vez do teste de equivalência direto')
    ap.add_argument('--controle', action='store_true',
                    help='controle negativo: apaga o estado dos otimizadores depois da carga (o teste TEM que falhar)')
    a = ap.parse_args()
    pixel = a.agente == 'cuprl'
    cfg = compor_cfg(a.agente, a.n)
    if a.disco:
        return teste_disco(cfg, pixel, a)
    falhas = []

    def confere(nome, difs):
        print(f'[{"ok" if not difs else "ERRO"}] {nome}' + ('' if not difs else f': {difs[:8]}'), flush=True)
        falhas.extend(difs)

    # --- run original: enche (dá a volta no buffer: full=True, pos>0), atualiza, grava ---
    env_a, ra = montar(cfg, pixel, seed=1)
    encher(env_a, ra, a.n + a.n // 3)
    for s in range(a.atualizacoes):
        ra.update(LoggerMudo(), 1000 + s)
    pasta = tempfile.mkdtemp(prefix='teste_ckpt_')
    t = time.time()
    torch.save(checkpoint.estado_agente(ra.agent), f'{pasta}/agente.pt')
    checkpoint.salvar_buffer(ra.buffer, f'{pasta}/buffer')
    est_rng = checkpoint.estado_aleatorio(env_a)
    torch.save(est_rng, f'{pasta}/aleatorio.pt')
    print(f'gravado em {pasta} ({time.time() - t:.2f} s); buffer pos={ra.buffer.pos} full={ra.buffer.full}'
          f'{" frame=" + str(ra.buffer.frame) if hasattr(ra.buffer, "frame") else ""}', flush=True)

    # --- run novo: outros pesos iniciais; carrega do disco ---
    env_b, rb = montar(cfg, pixel, seed=2)
    checkpoint.carregar_agente(rb.agent, torch.load(f'{pasta}/agente.pt', weights_only=False))
    checkpoint.carregar_buffer(rb.buffer, f'{pasta}/buffer')
    checkpoint.restaurar_aleatorio(env_b, torch.load(f'{pasta}/aleatorio.pt', weights_only=False))
    if a.controle:
        for v in vars(rb.agent).values():
            if isinstance(v, torch.optim.Optimizer):
                v.state.clear()

    confere('agente (redes, alvos, otimizadores, tensores)',
            igual(checkpoint.estado_agente(ra.agent), checkpoint.estado_agente(rb.agent), 'agente'))
    na = ra.buffer.buffer_size if ra.buffer.full else ra.buffer.pos
    arr_a, arr_b = checkpoint._arrays_buffer(ra.buffer), checkpoint._arrays_buffer(rb.buffer)
    confere(f'buffer ({len(arr_a)} arrays: {", ".join(arr_a)})',
            igual({k: v[:na] for k, v in arr_a.items()}, {k: v[:na] for k, v in arr_b.items()}, 'buffer'))
    confere('buffer pos/full/frame', igual({k: getattr(ra.buffer, k) for k in checkpoint.ESTADO_BUFFER if hasattr(ra.buffer, k)},
                                           {k: getattr(rb.buffer, k) for k in checkpoint.ESTADO_BUFFER if hasattr(rb.buffer, k)}, 'buffer'))
    confere('geradores do ambiente (action_space, rng)',
            igual([env_a.action_space.np_random.bit_generator.state, env_a.rng.bit_generator.state],
                  [env_b.action_space.np_random.bit_generator.state, env_b.rng.bit_generator.state], 'rng'))
    if pixel:
        ag = rb.agent
        amarrados = all(ag.actor.encoder.convs[i].weight is ag.critic.encoder.convs[i].weight
                        for i in range(ag.critic.encoder.num_layers))
        confere('encoder do ator amarrado ao do crítico depois da carga', [] if amarrados else ['convs'])
        confere('log_alpha_optimizer aponta para o log_alpha', [] if
                ag.log_alpha_optimizer.param_groups[0]['params'][0] is ag.log_alpha else ['log_alpha_optimizer'])

    # --- mais uma atualização nos dois, com os mesmos sorteios globais ---
    for r in (ra, rb):
        random.setstate(est_rng['random']); np.random.set_state(est_rng['numpy']); torch.set_rng_state(est_rng['torch'])
        r.update(LoggerMudo(), 2000)
    confere('atualização depois da carga dá o mesmo resultado',
            igual(checkpoint.estado_agente(ra.agent), checkpoint.estado_agente(rb.agent), 'pos_update'))
    if hasattr(ra.buffer, 'priorities'):
        confere('prioridades depois da atualização', igual(ra.buffer.priorities, rb.buffer.priorities, 'prioridades'))

    shutil.rmtree(pasta, ignore_errors=True)
    print(f'{a.agente}: {"OK" if not falhas else "FALHOU (" + str(len(falhas)) + " diferenças)"}', flush=True)
    return 0 if not falhas else 1


def teste_disco(cfg, pixel: bool, a) -> int:
    """T5: gravação atômica, sobras, link ausente, arquivo truncado, run incompatível, corte da curva e descarte."""
    import glob
    import pandas as pd
    from omegaconf import OmegaConf
    falhas = []

    def confere(nome, ok, extra=''):
        print(f'[{"ok" if ok else "ERRO"}] {nome}{" — " + extra if extra else ""}', flush=True)
        if not ok:
            falhas.append(nome)

    OmegaConf.set_struct(cfg, False)
    cfg.env = {'name': 'FalsoGoto-v1' if pixel else 'FalsoGoto-v0'}   # o run.py expande env assim (_resolve_env)
    cfg.seed = 0
    base = tempfile.mkdtemp(prefix='teste_ckpt_disco_')
    run = os.path.join(base, 'run_0')
    os.makedirs(run)
    env_a, ra = montar(cfg, pixel, seed=1)
    encher(env_a, ra, a.n // 2)            # buffer pela metade: grava só [:pos]
    ra.update(LoggerMudo(), 1000)
    cont = {'passo': 1000, 'episodio': 7, 'max_episode_reward': -0.5, 'max_average': -0.9}
    checkpoint.salvar(run, 1000, ra, env_a, cont, cfg)
    encher(env_a, ra, a.n // 4)
    cont = dict(cont, passo=2000, episodio=9)
    final = checkpoint.salvar(run, 2000, ra, env_a, cont, cfg)
    ckpts = sorted(os.path.basename(p) for p in glob.glob(os.path.join(run, 'ckpt_*')))
    confere('duas gravações → só ckpt_0002000, link nele, nenhum .tmp',
            ckpts == ['ckpt_0002000'] and os.path.realpath(os.path.join(run, 'checkpoint')) == os.path.realpath(final),
            str(ckpts))
    with open(os.path.join(run, 'checkpoint.log')) as f:
        log = f.read().splitlines()
    confere('checkpoint.log com tamanho e tempo das 2 gravações', len(log) == 2 and ' GB em ' in log[-1], log[-1])
    ck = checkpoint.localizar(run)
    meta = checkpoint.ler_meta(ck)
    confere('localizar + ler_meta', ck == os.path.realpath(final) and meta['passo'] == 2000,
            f'{len(meta["arquivos"])} arquivos, {sum(meta["arquivos"].values()) / 1e6:.1f} MB')
    confere('conferir com o mesmo run → sem erro nem aviso', checkpoint.conferir(meta, cfg, env_a) == [])

    env_b, rb = montar(cfg, pixel, seed=2)
    cont_b = checkpoint.carregar(ck, rb, env_b)
    confere('carregar: contadores', cont_b == cont, str(cont_b))
    confere('carregar: agente igual', not igual(checkpoint.estado_agente(ra.agent), checkpoint.estado_agente(rb.agent)))
    confere('carregar: buffer igual (pos/full e arrays)',
            (ra.buffer.pos, ra.buffer.full) == (rb.buffer.pos, rb.buffer.full) and not igual(
                {k: v[:ra.buffer.pos] for k, v in checkpoint._arrays_buffer(ra.buffer).items()},
                {k: v[:rb.buffer.pos] for k, v in checkpoint._arrays_buffer(rb.buffer).items()}))

    # sobras de uma gravação interrompida e link novo pela metade → limpas; o checkpoint continua o mesmo
    os.makedirs(os.path.join(run, 'ckpt_0003000.tmp', 'buffer'))
    os.symlink('ckpt_0003000.tmp', os.path.join(run, 'checkpoint.novo'))
    ck2 = checkpoint.localizar(run)
    confere('sobras (.tmp, checkpoint.novo) apagadas pelo localizar', ck2 == ck and not glob.glob(os.path.join(run, '*.tmp'))
            and not os.path.lexists(os.path.join(run, 'checkpoint.novo')))
    # queda entre o rename e o link (1º checkpoint): sem link, usa o ckpt_* completo mais recente
    os.remove(os.path.join(run, 'checkpoint'))
    confere('sem link → ckpt_* completo mais recente', checkpoint.localizar(run, limpar=False) == ck)
    os.symlink(os.path.basename(ck), os.path.join(run, 'checkpoint'))

    # run incompatível (R6)
    cfg_b = OmegaConf.create(OmegaConf.to_container(cfg))
    cfg_b.agent.buffer_size = a.n * 2
    try:
        checkpoint.conferir(meta, cfg_b, env_a)
        confere('buffer_size diferente → CheckpointInvalido', False)
    except checkpoint.CheckpointInvalido as e:
        confere('buffer_size diferente → CheckpointInvalido', 'buffer_size' in str(e), str(e)[:120])
    cfg_c = OmegaConf.create(OmegaConf.to_container(cfg))
    cfg_c.num_train_steps = 5_000_000
    confere('num_train_steps diferente → só aviso', len(checkpoint.conferir(meta, cfg_c, env_a)) == 1)

    # arquivo truncado (R6): numa cópia, para não estragar o original
    copia = os.path.join(base, 'copia')
    shutil.copytree(ck, copia)
    p = os.path.join(copia, 'buffer', 'observations.npy')
    os.truncate(p, os.path.getsize(p) - 1000)
    try:
        checkpoint.ler_meta(copia)
        confere('observations.npy truncado → CheckpointInvalido', False)
    except checkpoint.CheckpointInvalido as e:
        confere('observations.npy truncado → CheckpointInvalido', 'observations.npy' in str(e), str(e)[-90:])

    # corte da curva (R3): seed 1 com frames antes e depois do checkpoint; marcação da seed 0 intacta
    csv = os.path.join(base, 'curva.csv')
    pd.DataFrame({'episode': [-1, 0, 1, 2, 3], 'agent': 'td3', 'observation_type': 'state', 'task': 'x',
                  'seed': [0, 1, 1, 1, 1], 'frame': [999, 500, 1500, 2000, 2600], 'episode_reward': 0.0,
                  'duration': 0.0}).to_csv(csv, index=False)
    n = checkpoint.cortar_curva(csv, 1, 2000)
    df = pd.read_csv(csv)
    confere('cortar_curva tira só seed 1 com frame > 2000', n == 1 and list(df['frame']) == [999, 500, 1500, 2000])

    # resume=false: move para checkpoint_descartado_*, não apaga
    dest = checkpoint.descartar(run)
    confere('descartar move ckpt e link', dest is not None and checkpoint.localizar(run) is None
            and os.path.isfile(os.path.join(dest, os.path.basename(ck), 'meta.json')), str(dest))

    shutil.rmtree(base, ignore_errors=True)
    print(f'{cfg.agent.name} disco: {"OK" if not falhas else "FALHOU: " + str(falhas)}', flush=True)
    return 0 if not falhas else 1


if __name__ == '__main__':
    sys.exit(main())
