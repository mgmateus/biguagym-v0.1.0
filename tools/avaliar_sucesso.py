"""Taxa de sucesso de um modelo salvo, sem mexer no treino (spec taxa-sucesso, R7 e R8).

Uso:
  python tools/avaliar_sucesso.py --run <logs/<agente>-<obs>/<env>/run_<s>> [--modelo best|last|checkpoint]
      [--episodios 20] [--seed 1000] [--saida <pasta>] [--video] [--cpu] [-- <overrides Hydra, ex.: +env_kwargs.x=y>]

- Agente, observação, ambiente e seed vêm do caminho do run (conferidos com o ``meta.json`` do checkpoint, se houver).
- A configuração é a do ``config/config.yaml`` com ``env=<env> agent=<agente>`` + os overrides depois de ``--``, e passa
  pelo mesmo ``_resolve_env`` do ``run.py`` (mesmos ``env.kwargs`` do treino). ``agent.buffer_size=100``: o script não
  treina e não precisa do buffer de treino (~5,4 GB no CUPRL).
- Os episódios rodam pelo **mesmo** ``Workspace.rodar_episodios`` da avaliação periódica, com 1 simulador, fechado no fim
  (``try/finally``).
- Pesos: ``best`` = ``best_models/actor_best.pt``, ``last`` = ``models/actor_last.pt`` (só o ator, que tem o encoder,
  é usado em modo de avaliação), ``checkpoint`` = ``checkpoint/agente.pt`` (estado inteiro). Copiados para a pasta de
  saída antes de carregar; nada é escrito na pasta do run.
- Saída padrão: ``avaliacoes/<env>/run_<s>_<modelo>_<data>/`` com ``episodios.csv`` e ``resumo.json``.
"""
import argparse
import contextlib
import datetime
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, 'tools'))


class _Perfil:
    def record(self, _nome):
        return contextlib.nullcontext()


class LoggerMinimo:
    """O que o ``Workspace.rodar_episodios`` usa do Logger (vídeos vão para a pasta de saída)."""

    def __init__(self, pasta):
        self.eval_dir, self.eval_profiler, self.best_record = pasta, _Perfil(), None

    def log(self, *_a, **_k):
        pass


def ler_run(run: str) -> dict:
    """``logs/<agente>-<obs>/<env>/run_<s>`` → agente, obs, env, seed."""
    run = os.path.abspath(run.rstrip('/'))
    m = re.match(r'run_(\d+)$', os.path.basename(run))
    env = os.path.basename(os.path.dirname(run))
    pasta_ag = os.path.basename(os.path.dirname(os.path.dirname(run)))
    if not m or '-' not in pasta_ag:
        raise SystemExit(f'caminho de run inesperado (esperado logs/<agente>-<obs>/<env>/run_<s>): {run}')
    agente, obs = pasta_ag.rsplit('-', 1)
    return {'run': run, 'agente': agente, 'obs': obs, 'env': env, 'seed': int(m.group(1))}


def _git(pasta):
    try:
        return subprocess.run(['git', '-C', pasta, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:
        return ''


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True)
    ap.add_argument('--modelo', choices=['best', 'last', 'checkpoint'], default='best')
    ap.add_argument('--episodios', type=int, default=20)
    ap.add_argument('--seed', type=int, default=1000, help='seed do ambiente (padrão 1000, diferente das de treino)')
    ap.add_argument('--saida')
    ap.add_argument('--video', action='store_true', help='grava eval_<k>.mp4 na pasta de saída')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('overrides', nargs='*', help='overrides do Hydra (depois de --)')
    a = ap.parse_args()

    info = ler_run(a.run)
    run = info['run']
    if info['env'].startswith('Falso'):
        import env_falso  # noqa: F401  (ambientes falsos dos testes)

    # --- pesos (copiados antes de qualquer coisa: o treino pode estar gravando) ---
    data = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    saida = os.path.abspath(a.saida or os.path.join(RAIZ, 'avaliacoes', info['env'],
                                                    f"run_{info['seed']}_{a.modelo}_{data}"))
    if os.path.commonpath([saida, run]) == run:
        raise SystemExit('a pasta de saída não pode ficar dentro do run (R8)')
    os.makedirs(os.path.join(saida, 'pesos'), exist_ok=True)
    meta = None
    if a.modelo == 'checkpoint':
        import checkpoint
        ck = checkpoint.localizar(run, limpar=False)   # limpar=False: não mexe no run
        if ck is None:
            raise SystemExit(f'sem checkpoint completo em {run}')
        meta = checkpoint.ler_meta(ck)
        origem = os.path.join(ck, 'agente.pt')
        passo = int(meta['passo'])
    else:
        origem = os.path.join(run, 'best_models', 'actor_best.pt') if a.modelo == 'best' else \
            os.path.join(run, 'models', 'actor_last.pt')
        if not os.path.isfile(origem):
            raise SystemExit(f'não existe {origem}')
        passo = None
    copia = os.path.join(saida, 'pesos', os.path.basename(origem))
    shutil.copy2(origem, copia)
    mtime = datetime.datetime.fromtimestamp(os.path.getmtime(origem)).isoformat(timespec='seconds')
    if meta and (meta.get('env') != info['env'] or int(meta.get('seed', info['seed'])) != info['seed']):
        raise SystemExit(f"checkpoint de outro run: meta {meta.get('env')} seed {meta.get('seed')}, caminho {info}")

    # --- configuração, ambiente e agente ---
    import gymnasium as gym
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    import run as run_mod   # registra os ambientes do biguagym e dá o _resolve_env
    import sucesso
    from workspace import Workspace

    with initialize_config_dir(config_dir=os.path.join(RAIZ, 'config'), version_base=None):
        cfg = compose('config', overrides=[f"env={info['env']}", f"agent={info['agente']}",
                                           'agent.buffer_size=100', 'hydra/launcher=basic',
                                           f"seed={info['seed']}"] + list(a.overrides))
    cfg = run_mod._resolve_env(cfg)
    dev = torch.device('cuda:0' if torch.cuda.is_available() and not a.cpu else 'cpu')
    kwargs = OmegaConf.to_container(cfg.env.kwargs, resolve=True)
    print(f"[avaliar] {info['env']} {info['agente']} seed {info['seed']}, modelo {a.modelo} ({origem}), "
          f"{a.episodios} episódios, seed do ambiente {a.seed}, {dev}", flush=True)

    env = gym.make(cfg.env.name, render_mode='rgb_array', **kwargs)
    t0 = time.time()
    try:
        env.reset(seed=a.seed)
        env.action_space.seed(a.seed)
        ws = Workspace(cfg, env, env.action_space.shape, LoggerMinimo(saida), dev)
        est = torch.load(copia, map_location='cpu', weights_only=False)
        if a.modelo == 'checkpoint':
            import checkpoint
            checkpoint.carregar_agente(ws.agent.agent, est)
        else:
            ws.agent.agent.actor.load_state_dict(est)
        episodios = ws.rodar_episodios(env, a.episodios, passo or 0, gravar_video=a.video)
    finally:
        env.close()
    duracao = time.time() - t0

    # --- saída ---
    for e in episodios:
        e['passo'] = passo
    sucesso.gravar_csv(os.path.join(saida, 'episodios.csv'), episodios, sucesso.COLUNAS_EVAL)
    r = sucesso.resumo(episodios)
    import numpy as np
    resumo = {'run': run, **{k: info[k] for k in ('env', 'agente', 'seed')}, 'modelo': a.modelo, 'origem': origem,
              'passo_checkpoint': passo, 'data_pesos': mtime, 'episodios': a.episodios, 'seed_ambiente': a.seed,
              'mean_reward': float(np.mean([e['recompensa'] for e in episodios])), 'duracao_s': round(duracao, 1),
              'git': _git(RAIZ), 'git_biguagym': _git(os.path.join(RAIZ, 'biguagym')),
              'overrides': list(a.overrides), 'max_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
              **{k: v for k, v in r.items() if k != 'mean_reward'}}
    with open(os.path.join(saida, 'resumo.json'), 'w') as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    print(f"\n{info['env']} run_{info['seed']} — modelo {a.modelo}"
          + (f' (checkpoint do passo {passo})' if passo is not None else f' (pesos de {mtime})'))
    if r:
        lo, hi = r['ic95']
        print(f"sucesso: {r['n_sucessos']}/{r['n_episodios']} = {100 * r['success_rate']:.1f}% "
              f"(IC95% {100 * lo:.1f}–{100 * hi:.1f}%)")
        if 'mean_reached_goals' in r:
            print(f"alvos por episódio: média {r['mean_reached_goals']:.2f}, máximo {r['max_reached_goals']}")
        print('motivos do fim:', ', '.join(f'{m} {k}' for m, k in sorted(r['motivos'].items(), key=lambda x: -x[1])))
    else:
        print('o ambiente não informa reached_goals/termination_reason: sem taxa de sucesso')
    print(f"recompensa média: {resumo['mean_reward']:.3f}; {duracao:.0f} s; RSS máx. {resumo['max_rss_mb']} MB")
    print(f'arquivos: {saida}')


if __name__ == '__main__':
    main()
