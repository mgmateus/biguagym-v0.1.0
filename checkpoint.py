"""Checkpoint completo de um run, para retomar o treino depois de uma queda (spec retomada-treino).

Estado guardado (R1): o agente (todas as redes, redes-alvo, otimizadores e tensores soltos como ``log_alpha``), o
buffer de replay (arrays preenchidos + ``pos``/``full``/``frame``), os geradores aleatórios e os contadores do
``Workspace``. O estado é lido por introspecção dos objetos, sem mexer nos agentes (``src/agents``) nem nos buffers
(``replay_buffer.py``): vale para CUPRL, TD3, SAC e DDPG (R10).
"""
import json
import os
import random

import numpy as np
import torch
from torch import nn

# ---------------------------------------------------------------------------
# Agente
# ---------------------------------------------------------------------------


def _com_estado(v) -> bool:
    return isinstance(v, (nn.Module, torch.optim.Optimizer))


def estado_agente(agente) -> dict:
    """``state_dict`` de cada ``nn.Module``/``Optimizer`` do agente e cópia de cada tensor solto (``log_alpha``)."""
    est = {}
    for nome, v in vars(agente).items():
        if _com_estado(v):
            est[nome] = v.state_dict()
        elif isinstance(v, torch.Tensor):
            est[nome] = v.detach().clone()
    return est


def carregar_agente(agente, est: dict) -> None:
    """Carrega ``est`` no agente **no mesmo lugar**: ``load_state_dict`` e ``copy_`` mantêm os pesos amarrados (encoder
    do ator = convs do crítico no CUPRL; ``CURL.encoder`` = ``critic.encoder``) e as referências dos otimizadores ao
    tensor ``log_alpha``. Trocar os objetos quebraria as duas coisas."""
    atuais = {n for n, v in vars(agente).items() if _com_estado(v) or isinstance(v, torch.Tensor)}
    faltando, sobrando = atuais - set(est), set(est) - atuais
    if faltando or sobrando:
        raise CheckpointInvalido(f'o agente mudou desde o checkpoint: faltam no checkpoint {sorted(faltando)}, '
                                 f'sobram {sorted(sobrando)}')
    for nome, v in vars(agente).items():
        if nome not in est:
            continue
        if _com_estado(v):
            v.load_state_dict(est[nome])
        elif isinstance(v, torch.Tensor):
            with torch.no_grad():
                v.copy_(est[nome].to(v.device))


# ---------------------------------------------------------------------------
# Buffer de replay
# ---------------------------------------------------------------------------

ESTADO_BUFFER = ('pos', 'full', 'frame')   # o que muda durante o treino (frame: recozimento do beta, só no PER)


def _arrays_buffer(buf) -> dict:
    """Arrays de dados do buffer: atributos ``np.ndarray`` cujo 1º eixo é ``buffer_size``."""
    return {n: v for n, v in vars(buf).items() if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == buf.buffer_size}


def _preenchido(buf) -> int:
    return buf.buffer_size if buf.full else buf.pos


def salvar_buffer(buf, pasta: str) -> list:
    """Grava cada array (só o trecho preenchido ``[:n]``) em ``<pasta>/<nome>.npy`` e o estado e a descrição em
    ``buffer.json``. Devolve os caminhos gravados (para o fsync e o meta.json)."""
    os.makedirs(pasta, exist_ok=True)
    n = _preenchido(buf)
    arrays = _arrays_buffer(buf)
    gravados = []
    for nome, arr in arrays.items():
        p = os.path.join(pasta, f'{nome}.npy')
        np.save(p, arr[:n])
        gravados.append(p)
    desc = {
        'classe': type(buf).__name__,
        'buffer_size': int(buf.buffer_size),
        'n': int(n),
        'estado': {k: _escalar(getattr(buf, k)) for k in ESTADO_BUFFER if hasattr(buf, k)},
        'arrays': {nome: {'forma': list(arr.shape), 'dtype': str(arr.dtype)} for nome, arr in arrays.items()},
    }
    p = os.path.join(pasta, 'buffer.json')
    with open(p, 'w') as f:
        json.dump(desc, f, indent=1)
    gravados.append(p)
    return gravados


def carregar_buffer(buf, pasta: str) -> None:
    """Confere a descrição contra o buffer novo (R6) e copia os arrays para os que ele já alocou, lendo com ``mmap``
    (não fica uma 2ª cópia do buffer inteiro na memória)."""
    with open(os.path.join(pasta, 'buffer.json')) as f:
        desc = json.load(f)
    arrays = _arrays_buffer(buf)
    atual = {nome: {'forma': list(a.shape), 'dtype': str(a.dtype)} for nome, a in arrays.items()}
    if desc['classe'] != type(buf).__name__ or desc['buffer_size'] != buf.buffer_size or desc['arrays'] != atual:
        raise CheckpointInvalido(
            f'buffer incompatível: checkpoint {desc["classe"]} buffer_size={desc["buffer_size"]} '
            f'arrays={desc["arrays"]}; run atual {type(buf).__name__} buffer_size={buf.buffer_size} arrays={atual}')
    n = desc['n']
    for nome, dst in arrays.items():
        src = np.load(os.path.join(pasta, f'{nome}.npy'), mmap_mode='r')
        if src.shape[0] != n or src.shape[1:] != dst.shape[1:]:
            raise CheckpointInvalido(f'{pasta}/{nome}.npy com forma {src.shape}, esperado ({n}, *{dst.shape[1:]})')
        dst[:n] = src
    for k, v in desc['estado'].items():
        setattr(buf, k, v)


# ---------------------------------------------------------------------------
# Geradores aleatórios
# ---------------------------------------------------------------------------


def estado_aleatorio(env) -> dict:
    """random, numpy global (o ReplayBuffer e o PER sorteiam com ``np.random``), torch CPU e CUDA, o ``action_space``
    (sorteio da fase de aquecimento) e o ``rng`` do ambiente biguagym (alvos; ``base_env.py``)."""
    est = {
        'random': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        'action_space': env.action_space.np_random.bit_generator.state,
    }
    rng = getattr(env.unwrapped, 'rng', None)
    est['env_rng'] = rng.bit_generator.state if isinstance(rng, np.random.Generator) else None
    return est


def restaurar_aleatorio(env, est: dict) -> None:
    random.setstate(est['random'])
    np.random.set_state(est['numpy'])
    torch.set_rng_state(est['torch'])
    if est['cuda'] is not None and torch.cuda.is_available():
        if len(est['cuda']) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(est['cuda'])
        else:   # outro nº de GPUs visíveis: restaura só a atual (continuidade estatística, não bit a bit)
            torch.cuda.set_rng_state(est['cuda'][0])
    env.action_space.np_random.bit_generator.state = est['action_space']
    rng = getattr(env.unwrapped, 'rng', None)
    if est['env_rng'] is not None and isinstance(rng, np.random.Generator):
        rng.bit_generator.state = est['env_rng']


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


class CheckpointInvalido(RuntimeError):
    """Checkpoint corrompido ou incompatível com o run pedido (R6): a retomada é recusada e nada é apagado."""


def _escalar(v):
    """numpy/torch escalar -> tipo Python (para o JSON)."""
    if isinstance(v, (np.generic,)):
        return v.item()
    return v
