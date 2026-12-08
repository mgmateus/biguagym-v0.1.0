"""Taxa de sucesso dos episódios (spec taxa-sucesso).

Os ambientes informam no ``info`` de cada passo ``reached_goals`` (alvos atingidos no episódio, cumulativo) e
``termination_reason`` (``"success"``, o nome da falha/colisão, ``"timeout"`` ou ``None``). Basta o ``info`` do
último passo do episódio.

Definição de sucesso (requirements.md):
- ``termination_reason == "success"`` → sucesso (BlueBoat, BlueROV, drones...);
- senão, ``reached_goals >= 1`` → sucesso (Goto: chegou ao 1º alvo antes de colidir ou do fim do tempo; toda colisão
  termina o episódio);
- sem nenhuma das duas chaves → sem informação (``None``), e o harness segue como antes (R5).
"""
import csv
import math
import os
import re
from collections import Counter

import numpy as np

COLUNAS_EVAL = ['passo', 'episodio', 'recompensa', 'alvos', 'motivo', 'sucesso', 'passos']
COLUNAS_TREINO = ['episodio', 'frame', 'recompensa', 'alvos', 'motivo', 'sucesso']


def _escalar(v):
    """1º elemento de um escalar, lista, array numpy ou tensor (ambientes vetorizados), como o ``_step_env`` faz com
    ``done``/``reward``."""
    if hasattr(v, 'detach'):
        v = v.detach().cpu().numpy()
    a = np.asarray(v, dtype=object).reshape(-1)
    return a[0] if a.size else None


def resultado_info(info, truncado: bool = False) -> dict:
    """``{'alvos': int|None, 'motivo': str|None}`` a partir do ``info`` do último passo do episódio; ``{}`` se o
    ambiente não informa ``reached_goals`` nem ``termination_reason`` (R5). Se o episódio foi truncado (ex.: pelo
    ``TimeLimit`` do gym) e o ambiente não deu motivo, o motivo é ``"timeout"``."""
    if not isinstance(info, dict) or not ({'reached_goals', 'termination_reason'} & set(info)):
        return {}
    alvos = info.get('reached_goals')
    alvos = None if alvos is None else _escalar(alvos)
    motivo = info.get('termination_reason')
    motivo = None if motivo is None else _escalar(motivo)
    res = {'alvos': None if alvos is None else int(alvos), 'motivo': None if motivo is None else str(motivo)}
    if res['motivo'] is None and truncado:
        res['motivo'] = 'timeout'
    return res


def sucesso(res: dict):
    """``True``/``False`` pela definição do módulo; ``None`` se não há informação."""
    if not res:
        return None
    if res.get('motivo') == 'success':
        return True
    if res.get('alvos') is not None:
        return res['alvos'] >= 1
    return False if res.get('motivo') is not None else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    """Intervalo de confiança de Wilson (95% por padrão) para k sucessos em n episódios."""
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    den = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / den
    meia = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centro - meia), min(1.0, centro + meia))


def nome_motivo(motivo) -> str:
    """Nome de campo do log para um motivo (``reason_<motivo>``, só letras, dígitos e ``_``)."""
    return 'reason_' + re.sub(r'\W', '_', str(motivo))


def resumo(episodios: list) -> dict:
    """Resumo de uma lista de episódios (dicts com ``sucesso``, ``alvos``, ``motivo``, ``recompensa``). Só conta os
    episódios com informação; ``{}`` se nenhum tem (R5)."""
    com = [e for e in episodios if e.get('sucesso') is not None]
    if not com:
        return {}
    k, n = sum(bool(e['sucesso']) for e in com), len(com)
    alvos = [e['alvos'] for e in com if e.get('alvos') is not None]
    r = {'success_rate': k / n, 'n_episodios': n, 'n_sucessos': k, 'ic95': wilson(k, n)}
    if alvos:
        r['mean_reached_goals'] = float(np.mean(alvos))
        r['max_reached_goals'] = int(max(alvos))
    r['motivos'] = dict(Counter(e['motivo'] for e in com if e.get('motivo') is not None))
    if all('recompensa' in e for e in com):
        r['mean_reward'] = float(np.mean([e['recompensa'] for e in com]))
    return r


def gravar_csv(caminho: str, linhas: list, colunas: list, acrescentar: bool = False) -> None:
    """Grava ``linhas`` (dicts) em CSV; com ``acrescentar``, põe o cabeçalho só se o arquivo for novo."""
    novo = not (acrescentar and os.path.isfile(caminho) and os.path.getsize(caminho) > 0)
    with open(caminho, 'a' if acrescentar else 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=colunas, extrasaction='ignore')
        if novo:
            w.writeheader()
        for linha in linhas:
            w.writerow({c: ('' if linha.get(c) is None else linha.get(c)) for c in colunas})
