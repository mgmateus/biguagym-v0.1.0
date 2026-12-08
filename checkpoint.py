"""Checkpoint completo de um run, para retomar o treino depois de uma queda (spec retomada-treino).

Estado guardado (R1): o agente (todas as redes, redes-alvo, otimizadores e tensores soltos como ``log_alpha``), o
buffer de replay (arrays preenchidos + ``pos``/``full``/``frame``), os geradores aleatórios e os contadores do
``Workspace``. O estado é lido por introspecção dos objetos, sem mexer nos agentes (``src/agents``) nem nos buffers
(``replay_buffer.py``): vale para CUPRL, TD3, SAC e DDPG (R10).
"""
import datetime
import glob
import json
import os
import random
import shutil
import subprocess
import time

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
# Gravação atômica (R2), localização, conferência (R6) e curva (R3)
# ---------------------------------------------------------------------------

VERSAO = 1
LINK = 'checkpoint'


def _fsync_arquivo(p: str) -> None:
    fd = os.open(p, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_pasta(p: str) -> None:
    fd = os.open(p, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _git() -> str:
    try:
        raiz = os.path.dirname(os.path.abspath(__file__))
        return subprocess.run(['git', '-C', raiz, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return ''


def descrever_espacos(env) -> dict:
    """Formas e dtypes dos espaços de observação e de ação (para conferir na retomada)."""
    def d(sp):
        if hasattr(sp, 'spaces') and isinstance(sp.spaces, dict):
            return {k: d(v) for k, v in sp.spaces.items()}
        return {'forma': list(sp.shape), 'dtype': str(sp.dtype)}
    return {'observacao': d(env.observation_space), 'acao': d(env.action_space)}


def salvar(run_dir: str, passo: int, runner, env, contadores: dict, cfg) -> str:
    """Grava o checkpoint do passo ``passo`` em ``run_dir`` e devolve a pasta final.

    ``ckpt_<passo>.tmp/`` → fsync de cada arquivo → ``meta.json`` (por último, com os tamanhos) → ``rename`` para
    ``ckpt_<passo>/`` → link ``checkpoint`` trocado com ``os.replace`` (atômico) → apaga os ``ckpt_*`` antigos. Se o
    processo ou o nó morrer em qualquer ponto, o link aponta para um checkpoint completo (o antigo ou o novo).
    """
    from omegaconf import OmegaConf
    t0 = time.time()
    final = os.path.join(run_dir, f'ckpt_{passo:07d}')
    tmp = final + '.tmp'
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    arquivos = []
    p = os.path.join(tmp, 'agente.pt'); torch.save(estado_agente(runner.agent), p); arquivos.append(p)
    arquivos += salvar_buffer(runner.buffer, os.path.join(tmp, 'buffer'))
    p = os.path.join(tmp, 'aleatorio.pt'); torch.save(estado_aleatorio(env), p); arquivos.append(p)
    p = os.path.join(tmp, 'workspace.json')
    with open(p, 'w') as f:
        json.dump({k: _escalar(v) for k, v in contadores.items()}, f, indent=1)
    arquivos.append(p)
    p = os.path.join(tmp, 'config.yaml')
    with open(p, 'w') as f:
        f.write(OmegaConf.to_yaml(cfg, resolve=True))
    arquivos.append(p)
    for p in arquivos:
        _fsync_arquivo(p)
    _fsync_pasta(os.path.join(tmp, 'buffer'))
    pausa = float(os.environ.get('BIGUAGYM_CKPT_PAUSA', 0) or 0)
    if pausa:   # só para o teste do R2 (kill -9 no meio da gravação)
        print(f'[checkpoint] BIGUAGYM_CKPT_PAUSA: dormindo {pausa:.0f} s antes de concluir {tmp}', flush=True)
        time.sleep(pausa)
    meta = {
        'versao': VERSAO, 'passo': int(passo), 'data': datetime.datetime.now().isoformat(timespec='seconds'),
        'git': _git(), 'env': cfg.env.name, 'agente': cfg.agent.name, 'seed': int(cfg.seed),
        'buffer_size': int(runner.buffer.buffer_size), 'espacos': descrever_espacos(env),
        'num_train_steps': int(cfg.num_train_steps), 'eval_freq': int(cfg.eval_freq),
        'arquivos': {os.path.relpath(p, tmp): os.path.getsize(p) for p in arquivos},
    }
    p = os.path.join(tmp, 'meta.json')
    with open(p, 'w') as f:
        json.dump(meta, f, indent=1)
    _fsync_arquivo(p)
    _fsync_pasta(tmp)
    shutil.rmtree(final, ignore_errors=True)   # só existe se um checkpoint do mesmo passo foi gravado antes
    os.rename(tmp, final)
    _fsync_pasta(run_dir)
    novo = os.path.join(run_dir, LINK + '.novo')
    if os.path.lexists(novo):
        os.remove(novo)
    os.symlink(os.path.basename(final), novo)
    os.replace(novo, os.path.join(run_dir, LINK))
    _fsync_pasta(run_dir)
    for velho in glob.glob(os.path.join(run_dir, 'ckpt_*')):
        if os.path.abspath(velho) != os.path.abspath(final):
            shutil.rmtree(velho, ignore_errors=True)
    gb = sum(meta['arquivos'].values()) / 1e9
    _anotar(run_dir, f'gravado passo {passo}: {gb:.3f} GB em {time.time() - t0:.1f} s -> {final}')
    return final


def _anotar(run_dir: str, msg: str) -> None:
    linha = f'{datetime.datetime.now().isoformat(timespec="seconds")} {msg}'
    print(f'[checkpoint] {msg}', flush=True)
    with open(os.path.join(run_dir, 'checkpoint.log'), 'a') as f:
        f.write(linha + '\n')


def ler_meta(ck: str) -> dict:
    """Lê o ``meta.json`` e confere que cada arquivo listado existe com o tamanho anotado (R6)."""
    try:
        with open(os.path.join(ck, 'meta.json')) as f:
            meta = json.load(f)
    except Exception as e:
        raise CheckpointInvalido(f'{ck}: meta.json ausente ou ilegível ({e})') from e
    for rel, tam in meta.get('arquivos', {}).items():
        p = os.path.join(ck, rel)
        if not os.path.isfile(p):
            raise CheckpointInvalido(f'{ck}: falta {rel}')
        if os.path.getsize(p) != tam:
            raise CheckpointInvalido(f'{ck}: {rel} com {os.path.getsize(p)} bytes, esperado {tam} (truncado?)')
    return meta


def localizar(run_dir: str, limpar: bool = True):
    """Pasta do checkpoint válido do run (ou ``None``). Usa o link ``checkpoint``; sem link (queda entre o ``rename``
    e o link, no 1º checkpoint), o ``ckpt_*`` completo mais recente. Com ``limpar``, apaga as sobras (``*.tmp``,
    ``checkpoint.novo`` e ``ckpt_*`` que não são o escolhido)."""
    if not os.path.isdir(run_dir):
        return None
    escolhido = None
    link = os.path.join(run_dir, LINK)
    if os.path.islink(link) and os.path.isdir(link):
        escolhido = os.path.realpath(link)
    else:
        for c in sorted(glob.glob(os.path.join(run_dir, 'ckpt_*')), reverse=True):
            if not c.endswith('.tmp') and os.path.isfile(os.path.join(c, 'meta.json')):
                escolhido = os.path.realpath(c)
                break
    if limpar:
        sobras = glob.glob(os.path.join(run_dir, 'ckpt_*.tmp')) + [
            c for c in glob.glob(os.path.join(run_dir, 'ckpt_*'))
            if not c.endswith('.tmp') and escolhido and os.path.realpath(c) != escolhido]
        for c in sobras:
            shutil.rmtree(c, ignore_errors=True)
            _anotar(run_dir, f'sobra apagada: {os.path.basename(c)}')
        novo = os.path.join(run_dir, LINK + '.novo')
        if os.path.lexists(novo):
            os.remove(novo)
    return escolhido


def conferir(meta: dict, cfg, env) -> list:
    """Recusa (``CheckpointInvalido``) um checkpoint de outro run: ambiente, agente, seed, ``buffer_size`` ou espaços
    diferentes (R6). Devolve avisos para diferenças toleradas (``num_train_steps``, ``eval_freq``)."""
    pedido = {'env': cfg.env.name, 'agente': cfg.agent.name, 'seed': int(cfg.seed),
              'buffer_size': int(cfg.agent.buffer_size), 'espacos': descrever_espacos(env)}
    difs = [f'{k}: checkpoint {meta.get(k)!r}, run {v!r}' for k, v in pedido.items() if meta.get(k) != v]
    if meta.get('versao') != VERSAO:
        difs.append(f'versão do formato {meta.get("versao")} (esperado {VERSAO})')
    if difs:
        raise CheckpointInvalido('checkpoint incompatível com o run pedido: ' + '; '.join(difs)
                                 + ' (use resume=false para começar do zero)')
    return [f'{k}: checkpoint {meta.get(k)}, run {cfg[k]}' for k in ('num_train_steps', 'eval_freq')
            if meta.get(k) != int(cfg[k])]


def carregar(ck: str, runner, env) -> dict:
    """Carrega agente, buffer e geradores no runner/ambiente; devolve os contadores do ``Workspace``."""
    try:
        carregar_agente(runner.agent, torch.load(os.path.join(ck, 'agente.pt'), map_location='cpu',
                                                 weights_only=False))
        carregar_buffer(runner.buffer, os.path.join(ck, 'buffer'))
        restaurar_aleatorio(env, torch.load(os.path.join(ck, 'aleatorio.pt'), weights_only=False))
        with open(os.path.join(ck, 'workspace.json')) as f:
            return json.load(f)
    except CheckpointInvalido:
        raise
    except Exception as e:
        raise CheckpointInvalido(f'{ck}: falha ao carregar ({type(e).__name__}: {e})') from e


def cortar_curva(csv: str, seed: int, passo: int) -> int:
    """Tira do CSV de curva as linhas da ``seed`` com ``frame > passo`` (gravadas depois do checkpoint, antes da
    queda), para cada episódio aparecer uma vez (R3). Reescreve com arquivo temporário + ``os.replace``. Devolve o nº
    de linhas tiradas."""
    import pandas as pd
    if not os.path.isfile(csv):
        return 0
    df = pd.read_csv(csv)
    fora = (df['seed'] == seed) & (df['frame'] > passo)
    n = int(fora.sum())
    if n:
        tmp = csv + '.tmp'
        df[~fora].to_csv(tmp, index=False)
        _fsync_arquivo(tmp)
        os.replace(tmp, csv)
    return n


def cortar_episodios_treino(csv: str, passo: int) -> int:
    """Tira de ``episodios_treino.csv`` (spec taxa-sucesso) as linhas com ``frame > passo``, como ``cortar_curva``
    (o arquivo é de um run só, então não filtra por seed). Devolve o nº de linhas tiradas; 0 se o arquivo não existe
    (checkpoint gravado antes da spec)."""
    import pandas as pd
    if not os.path.isfile(csv) or os.path.getsize(csv) == 0:
        return 0
    df = pd.read_csv(csv)
    fora = df['frame'] > passo
    n = int(fora.sum())
    if n:
        tmp = csv + '.tmp'
        df[~fora].to_csv(tmp, index=False)
        _fsync_arquivo(tmp)
        os.replace(tmp, csv)
    return n


def descartar(run_dir: str):
    """``resume=false``: move o checkpoint do run para ``checkpoint_descartado_<data>/`` (não apaga). Devolve o
    destino ou ``None``."""
    itens = [p for p in glob.glob(os.path.join(run_dir, 'ckpt_*')) + [os.path.join(run_dir, LINK)]
             if os.path.lexists(p)]
    if not itens:
        return None
    dest = os.path.join(run_dir, f'checkpoint_descartado_{datetime.datetime.now():%Y%m%d_%H%M%S}')
    os.makedirs(dest)
    for p in itens:
        os.rename(p, os.path.join(dest, os.path.basename(p)))
    _anotar(run_dir, f'resume=false: checkpoint movido para {dest}')
    return dest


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
