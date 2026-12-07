"""Ambiente falso para testar a retomada do treino sem simulador (spec retomada-treino).

Registra no gymnasium:
  - ``FalsoGoto-v0``: observação Box(12,), como o HydroneGotoPilares-v0;
  - ``FalsoGoto-v1``: Dict ``rgb`` (9×100×100 uint8), ``depth`` (9×100×100 float32), ``state`` (9,), como o
    HydroneGotoPilares-v1 com ``pixel_channels=[rgb, depth]``.
Ação Box(3,) em [-1, 1]. Episódios truncados em 200 passos. Observações e recompensas vêm do ``self.rng`` (como o
``rng`` dos alvos do biguagym), então a retomada precisa restaurá-lo. A gravação de vídeo não faz nada.
Aceita e ignora os kwargs que o ``run.py`` passa aos ambientes reais (``pixel_channels``, ``frame_size``...).
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

PASSOS_EPISODIO = 200


class FalsoGoto(gym.Env):
    metadata = {'render_modes': ['rgb_array']}

    def __init__(self, pixel: bool = False, render_mode=None, **_kwargs):
        self.pixel = pixel
        self.render_mode = render_mode
        if pixel:
            self.observation_space = spaces.Dict({
                'rgb': spaces.Box(0, 255, (9, 100, 100), np.uint8),
                'depth': spaces.Box(0.0, 100.0, (9, 100, 100), np.float32),
                'state': spaces.Box(-np.inf, np.inf, (9,), np.float32),
            })
        else:
            self.observation_space = spaces.Box(-np.inf, np.inf, (12,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.rng = np.random.default_rng(42)
        self._t = 0

    def _obs(self):
        if self.pixel:
            return {
                'rgb': self.rng.integers(0, 256, (9, 100, 100), dtype=np.uint8),
                'depth': self.rng.random((9, 100, 100), dtype=np.float32) * 10,
                'state': self.rng.normal(size=9).astype(np.float32),
            }
        return self.rng.normal(size=12).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._t = 0
        return self._obs(), {}

    def step(self, action):
        self._t += 1
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        recompensa = float(-0.01 * np.sum(a ** 2) + 0.001 * self.rng.normal())
        return self._obs(), recompensa, False, self._t >= PASSOS_EPISODIO, {}

    # o Workspace.evaluate grava vídeo pelo ambiente biguagym; aqui não há imagem
    def start_recording(self, *a, **k):
        pass

    def stop_recording(self, *a, **k):
        pass

    def render(self):
        return None

    def close(self):
        pass


def registrar():
    for versao, pixel in (('v0', False), ('v1', True)):
        idd = f'FalsoGoto-{versao}'
        if idd not in gym.registry:
            gym.register(id=idd, entry_point=FalsoGoto, kwargs={'pixel': pixel})


registrar()
