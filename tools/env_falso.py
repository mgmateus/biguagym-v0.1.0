"""Ambiente falso para testar a retomada do treino sem simulador (spec retomada-treino).

Registra no gymnasium:
  - ``FalsoGoto-v0``: observação Box(12,), como o HydroneGotoPilares-v0;
  - ``FalsoGoto-v1``: Dict ``rgb`` (9×100×100 uint8), ``depth`` (9×100×100 float32), ``state`` (9,), como o
    HydroneGotoPilares-v1 com ``pixel_channels=[rgb, depth]``.
  - ``FalsoGotoInfo-v0`` (spec taxa-sucesso): como o ``FalsoGoto-v0``, mas cada episódio segue a ``TABELA_INFO``
    (duração, ``reached_goals`` e ``termination_reason`` conhecidos, ciclando pelo nº do episódio).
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


# (duração, reached_goals no fim, termination_reason no fim, truncado?) por episódio % 4 (design da spec taxa-sucesso)
TABELA_INFO = [
    (200, 0, 'timeout', True),
    (120, 2, 'parede', False),
    (80, 0, 'obstaculo', False),
    (200, 1, 'timeout', True),
]


class FalsoGotoInfo(FalsoGoto):
    """Episódios com resultado conhecido: os alvos são atingidos no meio do episódio (``reached_goals`` cresce), e o
    ``termination_reason`` só aparece no último passo, como no Goto real."""

    def __init__(self, **kwargs):
        super().__init__(pixel=False, **kwargs)
        self._ep = -1

    def reset(self, *, seed=None, options=None):
        self._ep += 1
        self._linha = TABELA_INFO[self._ep % len(TABELA_INFO)]
        return super().reset(seed=seed, options=options)

    def step(self, action):
        obs, r, _, _, _ = super().step(action)
        dur, alvos, motivo, truncado = self._linha
        fim = self._t >= dur
        atingidos = min(alvos, self._t * (alvos + 1) // dur)   # sobe ao longo do episódio, chega a ``alvos`` no fim
        info = {'reached_goals': alvos if fim else atingidos, 'termination_reason': motivo if fim else None}
        return obs, r, fim and not truncado, fim and truncado, info


def registrar():
    for versao, pixel in (('v0', False), ('v1', True)):
        idd = f'FalsoGoto-{versao}'
        if idd not in gym.registry:
            gym.register(id=idd, entry_point=FalsoGoto, kwargs={'pixel': pixel})
    if 'FalsoGotoInfo-v0' not in gym.registry:
        gym.register(id='FalsoGotoInfo-v0', entry_point=FalsoGotoInfo)


registrar()
