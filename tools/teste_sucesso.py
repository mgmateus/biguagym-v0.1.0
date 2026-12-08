"""Testes da spec taxa-sucesso, sem simulador.

  --unidade    sucesso.py: resultado_info, sucesso, wilson, resumo, gravar_csv (T2)
  --falso      FalsoGotoInfo-v0 segue a tabela do design; FalsoGoto-v0/-v1 sem mudança (T3)
  --workspace  _step_env e rodar_episodios do Workspace com os ambientes falsos (T4)

Uso: python tools/teste_sucesso.py --unidade [--falso] [--workspace]   (sem opção: todos)
Saída 0 se tudo passar.
"""
import argparse
import os
import sys
import tempfile

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, 'tools'))

ok = True


def chk(nome, c, extra=''):
    global ok
    ok &= bool(c)
    print(f'[{"ok" if c else "ERRO"}] {nome}' + (f' — {extra}' if extra else ''))


def unidade():
    import torch
    import sucesso as S
    ri = S.resultado_info
    chk('sem info → {}', ri({}) == {} and ri(None) == {} and ri({'outra': 1}) == {})
    chk('escalar', ri({'reached_goals': 2, 'termination_reason': 'parede'}) == {'alvos': 2, 'motivo': 'parede'})
    chk('numpy', ri({'reached_goals': np.array([3]), 'termination_reason': np.array(['timeout'])})
        == {'alvos': 3, 'motivo': 'timeout'})
    chk('tensor', ri({'reached_goals': torch.tensor([1]), 'termination_reason': 'contato'})
        == {'alvos': 1, 'motivo': 'contato'})
    chk('motivo None + truncado → timeout', ri({'reached_goals': 0, 'termination_reason': None}, truncado=True)
        == {'alvos': 0, 'motivo': 'timeout'})
    chk('motivo None sem truncar → None', ri({'reached_goals': 0, 'termination_reason': None})['motivo'] is None)
    chk('só reached_goals (LandEnv da linha 1833)', ri({'reached_goals': 5}) == {'alvos': 5, 'motivo': None})
    su = S.sucesso
    chk('sucesso: "success"', su({'alvos': 0, 'motivo': 'success'}) is True)
    chk('sucesso: Goto 1 alvo e colisão', su({'alvos': 1, 'motivo': 'obstaculo'}) is True)
    chk('sucesso: Goto 0 alvos', su({'alvos': 0, 'motivo': 'timeout'}) is False)
    chk('sucesso: falha sem alvos (chave ausente)', su({'alvos': None, 'motivo': 'tilt'}) is False)
    chk('sucesso: sem info → None', su({}) is None and su({'alvos': None, 'motivo': None}) is None)
    lo, hi = S.wilson(10, 20)
    chk('Wilson 10/20 ≈ [0,30; 0,70]', abs(lo - 0.299) < 0.005 and abs(hi - 0.701) < 0.005, f'[{lo:.3f}; {hi:.3f}]')
    chk('Wilson 0/20 começa em 0', S.wilson(0, 20)[0] == 0.0, f'{S.wilson(0, 20)}')
    eps = [{'sucesso': False, 'alvos': 0, 'motivo': 'timeout', 'recompensa': -1.0},
           {'sucesso': True, 'alvos': 2, 'motivo': 'parede', 'recompensa': 1.0},
           {'sucesso': False, 'alvos': 0, 'motivo': 'obstaculo', 'recompensa': -2.0},
           {'sucesso': True, 'alvos': 1, 'motivo': 'timeout', 'recompensa': 0.0}]
    r = S.resumo(eps)
    chk('resumo: taxa 0,5, alvos 0,75, motivos 2/1/1', r['success_rate'] == 0.5 and r['mean_reached_goals'] == 0.75
        and r['motivos'] == {'timeout': 2, 'parede': 1, 'obstaculo': 1} and r['mean_reward'] == -0.5, str(r))
    chk('resumo sem info → {}', S.resumo([{'sucesso': None, 'recompensa': 1.0}]) == {})
    chk('nome_motivo', S.nome_motivo('colisão pilar') == 'reason_colisão_pilar', S.nome_motivo('colisão pilar'))
    with tempfile.TemporaryDirectory() as d:
        c = os.path.join(d, 'a.csv')
        S.gravar_csv(c, eps[:2], S.COLUNAS_TREINO, acrescentar=True)
        S.gravar_csv(c, [{'episodio': 3, 'alvos': None}], S.COLUNAS_TREINO, acrescentar=True)
        linhas = open(c).read().splitlines()
        chk('gravar_csv: 1 cabeçalho e linhas acrescentadas, None vazio',
            len(linhas) == 4 and linhas[0] == ','.join(S.COLUNAS_TREINO) and linhas[3] == '3,,,,,', str(linhas))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--unidade', action='store_true')
    ap.add_argument('--falso', action='store_true')
    ap.add_argument('--workspace', action='store_true')
    a = ap.parse_args()
    todos = not (a.unidade or a.falso or a.workspace)
    if a.unidade or todos:
        unidade()
    if a.falso or todos:
        falso()
    if a.workspace or todos:
        workspace()
    print('teste_sucesso:', 'OK' if ok else 'FALHOU')
    sys.exit(0 if ok else 1)


def falso():
    import gymnasium as gym
    import env_falso
    env = gym.make('FalsoGotoInfo-v0')
    env.reset(seed=0)
    vistos = []
    for k in range(8):
        if k:
            env.reset()
        t, alvos_max, fim = 0, 0, False
        while not fim:
            _, _, term, trunc, info = env.step(env.action_space.sample())
            t += 1
            alvos_max = max(alvos_max, info['reached_goals'])
            fim = term or trunc
            if not fim and info['termination_reason'] is not None:
                chk('motivo só no último passo', False, f'ep {k} passo {t}')
        vistos.append((t, info['reached_goals'], info['termination_reason'], trunc))
    esperado = [tuple(l) for l in env_falso.TABELA_INFO] * 2
    chk('FalsoGotoInfo-v0: 8 episódios seguem a tabela', vistos == esperado, str(vistos))
    env.close()
    # FalsoGoto-v0/-v1 sem mudança: as mesmas observações com o mesmo rng que um FalsoGoto montado à mão
    for idd, pixel in (('FalsoGoto-v0', False), ('FalsoGoto-v1', True)):
        e1, e2 = gym.make(idd), env_falso.FalsoGoto(pixel=pixel)
        o1, _ = e1.reset(seed=7)
        o2, _ = e2.reset(seed=7)
        a = np.zeros(3, np.float32)
        p1, r1, *_ = e1.step(a)
        p2, r2, *_ = e2.step(a)
        igual = (all(np.array_equal(o1[c], o2[c]) and np.array_equal(p1[c], p2[c]) for c in o1) if pixel
                 else np.array_equal(o1, o2) and np.array_equal(p1, p2)) and r1 == r2
        chk(f'{idd} sem mudança', igual)
        e1.close()


class _Perfil:
    def record(self, _nome):
        import contextlib
        return contextlib.nullcontext()


class LoggerFalso:
    """O que o ``evaluate``/``rodar_episodios`` usam do Logger: ``eval_dir``, ``eval_profiler``, ``log`` e
    ``best_record``."""

    def __init__(self, d):
        self.eval_dir, self.eval_profiler, self.registros, self.best_record = d, _Perfil(), {}, None

    def log(self, chave, valor, step, n=1):
        self.registros[chave] = valor


class AgenteFalso:
    training = False

    def train(self, modo=True):
        self.training = modo

    def act(self, obs, eval_mode=False, step=0):
        return np.zeros(3, np.float32)


def ws_falso(env_id, n, d):
    from workspace import Workspace
    ws = object.__new__(Workspace)   # só o que o evaluate usa (sem agente/simulador reais)
    ws.agent, ws.logger, ws.num_eval_episodes = AgenteFalso(), LoggerFalso(d), n
    ws.eval_env, ws.eval_env_kwargs, ws.seed, ws.episode, ws._ultimo_info = env_id, {}, 0, 0, None
    return ws


def workspace():
    import csv
    import gymnasium as gym
    import env_falso  # noqa: F401
    # R1: _step_env devolve o mesmo que antes (obs, recompensa, done, truncated de um env.step direto) e guarda o info
    with tempfile.TemporaryDirectory() as d:
        ws = ws_falso('FalsoGotoInfo-v0', 8, d)
        e1, e2 = gym.make('FalsoGotoInfo-v0'), gym.make('FalsoGotoInfo-v0')
        e1.reset(seed=3), e2.reset(seed=3)
        iguais = True
        for _ in range(130):
            a = np.zeros(3, np.float32)
            o1, r1, d1, t1 = ws._step_env(e1, a)
            o2, r2, d2, t2, info = e2.step(a)
            iguais &= np.array_equal(o1, o2) and r1 == r2 and d1 == d2 and t1 == t2 and ws._ultimo_info == info
            if d1 or t1:
                e1.reset(), e2.reset()
        chk('_step_env: mesmo retorno de antes e _ultimo_info = info', iguais)

        # R2, R3: evaluate com 8 episódios do FalsoGotoInfo-v0
        ws.evaluate(-np.inf, 1500)
        reg = ws.logger.registros
        esperado = {'eval/success_rate': 0.5, 'eval/mean_reached_goals': 0.75, 'eval/reason_timeout': 4,
                    'eval/reason_parede': 2, 'eval/reason_obstaculo': 2}
        chk('evaluate: taxa 0,5, alvos 0,75, motivos 4/2/2', all(reg.get(k) == v for k, v in esperado.items()),
            str({k: reg.get(k) for k in esperado}))
        chk('evaluate: campos antigos', {'eval/mean_ep_reward', 'eval/best_ep_reward', 'eval/episode'} <= set(reg))
        linhas = list(csv.DictReader(open(os.path.join(d, 'episodios_1500.csv'))))
        # o _build_eval_env já faz um reset(seed=...) e cada episódio faz outro: o FalsoGotoInfo começa na 2ª linha
        tab = [(str(p), str(a), m, str(s)) for p, a, m, s in
               ([(120, 2, 'parede', True), (80, 0, 'obstaculo', False), (200, 1, 'timeout', True),
                 (200, 0, 'timeout', False)] * 2)]
        chk('eval/episodios_1500.csv: 8 linhas iguais à tabela',
            [(l['passos'], l['alvos'], l['motivo'], l['sucesso']) for l in linhas] == tab
            and all(l['passo'] == '1500' for l in linhas), str([(l['passos'], l['alvos'], l['motivo']) for l in linhas]))

    # R5: ambiente sem info → sem campos novos e sem erro
    with tempfile.TemporaryDirectory() as d:
        ws = ws_falso('FalsoGoto-v0', 3, d)
        ws.evaluate(-np.inf, 1500)
        reg = ws.logger.registros
        chk('FalsoGoto-v0: sem campos novos', not any(k.startswith(('eval/success', 'eval/reason', 'eval/mean_reached'))
                                                      for k in reg) and 'eval/mean_ep_reward' in reg, str(sorted(reg)))
        linhas = list(csv.DictReader(open(os.path.join(d, 'episodios_1500.csv'))))
        chk('FalsoGoto-v0: CSV com 3 linhas e colunas de sucesso vazias',
            len(linhas) == 3 and all(l['alvos'] == l['motivo'] == l['sucesso'] == '' for l in linhas))


if __name__ == '__main__':
    main()
