"""Teste do R2 (e do R1) da spec vazamento-simulador: `BiguaGymEnv.close()` encerra o simulador e é idempotente.

Passos:
  1. gym.make(id) -> close() -> close()  (a 2ª chamada não pode lançar exceção);
  2. close() num ambiente cujo `_env` nunca existiu (objeto criado com __new__, como se a construção tivesse falhado).
Imprime o nº de processos Holodeck antes, depois do make e depois de cada close. Sai com código 1 se algum passo lançar
exceção. Antes da correção, os processos continuam vivos depois do close() (o atexit do biguasim fecha na saída).

Uso: python tools/teste_close.py [--env HydroneGotoPilares-v0]
"""
import argparse
import os
import subprocess
import sys
import time
import traceback

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, 'biguagym'))


def n_sim() -> int:
    r = subprocess.run(['pgrep', '-c', '-f', '[B]inaries/Linux/Holodeck'], capture_output=True, text=True)
    return int(r.stdout.strip() or 0)


def passo(nome, fn) -> bool:
    t = time.time()
    try:
        fn()
        print(f'[ok]   {nome} ({time.time() - t:.1f} s); processos Holodeck: {n_sim()}', flush=True)
        return True
    except Exception:
        print(f'[ERRO] {nome}; processos Holodeck: {n_sim()}', flush=True)
        traceback.print_exc()
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', default='HydroneGotoPilares-v0')
    a = ap.parse_args()
    import gymnasium as gym
    import register  # noqa: F401  (registra os ids do biguagym, como o run.py)

    print(f'processos Holodeck no início: {n_sim()}', flush=True)
    env = gym.make(a.env)
    print(f'depois do gym.make({a.env}): {n_sim()}', flush=True)
    ok = passo('1ª close()', env.close)
    ok &= passo('2ª close()', env.close)

    cls = type(env.unwrapped)  # classe concreta (a BiguaGymEnv é abstrata e o __new__ dela recusaria)
    vazio = cls.__new__(cls)   # sem __init__: nunca teve _env, como numa construção que falhou
    ok &= passo(f'close() em {cls.__name__} sem _env', vazio.close)

    print(f'fim: processos Holodeck = {n_sim()}; {"sem exceções" if ok else "COM EXCEÇÕES"}', flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
