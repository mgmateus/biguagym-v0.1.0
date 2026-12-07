"""Roda o ``run.py`` do harness com os ambientes falsos de ``tools/env_falso.py`` registrados (spec retomada-treino).

Executa o próprio ``run.py`` como ``__main__`` (``runpy``), depois de registrar os ambientes falsos: mesmos argumentos
do Hydra (ex.: ``env=FalsoGoto-v0 agent=td3 num_train_steps=3000``) e o mesmo tratamento de sinais. O Hydra acha a
pasta ``config/`` relativa ao script principal, por isso não basta importar o ``main``. Serve para testar a retomada
no notebook, sem simulador.

Uso: python tools/run_falso.py hydra/launcher=basic env=FalsoGoto-v0 agent=td3 num_train_steps=3000 ...
"""
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, 'tools'))

import runpy  # noqa: E402

import env_falso  # noqa: E402,F401  (registra FalsoGoto-v0/-v1 neste processo)

if __name__ == '__main__':
    sys.argv[0] = os.path.join(RAIZ, 'run.py')
    runpy.run_path(sys.argv[0], run_name='__main__')
