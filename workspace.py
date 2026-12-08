import gc
import os
import time

import torch
import gymnasium as gym
import numpy as np
from omegaconf import OmegaConf

import checkpoint
import sucesso as sucesso_mod
from src.agents.runner import make_runner


class Workspace:
    """Training infrastructure for the packaged ``src/agents`` agents.

    Builds the requested agent (SAC / DDPG / TD3 / PPO / CUPRL) from the Hydra
    config and wraps it in a family runner that owns its replay/rollout buffer,
    then drives the shared train / evaluate loop. The runner exposes a uniform
    ``act / store / ready / update`` interface so this loop stays agent-agnostic.
    """

    def __init__(self, cfg, env, action_shape, logger, device):
        self.obs_type = cfg.env.obs_params.get('anchor', cfg.env.obs_params.type)
        self.init_steps = cfg.init_steps
        self.num_eval_episodes = cfg.num_eval_episodes
        self.num_train_steps = cfg.num_train_steps
        self.eval_freq = cfg.eval_freq
        self.eval_env = cfg.env.name
        self.eval_env_kwargs = OmegaConf.to_container(cfg.env.kwargs, resolve=True)  # mesmos kwargs do treino
        self.seed = cfg.seed
        self.logger = logger
        self.env = env
        
        self.device = device
        self.action_shape = action_shape

        self.episode_reward = -np.inf
        self.max_episode_reward = -np.inf
        self.max_average = -np.inf   # melhor média de avaliação (era local de train(); vai para o checkpoint)
        self.episode_step = 0
        self.episode = 0

        # spec retomada-treino: checkpoint completo a cada checkpoint_freq passos (0 desliga) e retomada
        self.cfg = cfg
        self.checkpoint_freq = int(cfg.get('checkpoint_freq', 0) or 0)
        if self.checkpoint_freq and cfg.agent.family == 'ppo':
            print('[checkpoint] PPO fora do escopo da retomada: checkpoint desligado', flush=True)
            self.checkpoint_freq = 0
        self.passo_inicial = 0
        self.retomado = False
        self._recomeco_sem_registro = False
        self._ultimo_info = None   # spec taxa-sucesso: info do último passo (reached_goals, termination_reason)
        self._info_treino = None   # o mesmo, só do ambiente de treino (a avaliação sobrescreve o _ultimo_info)

        self.agent = self._build_agent(cfg)

    def _build_eval_env(self):
        eval_env = gym.make(self.eval_env, render_mode="rgb_array", **self.eval_env_kwargs)
        eval_env.reset(seed=self.seed)
        eval_env.action_space.seed(self.seed)

        return eval_env

    # ------------------------------------------------------------------
    # Agent construction
    # ------------------------------------------------------------------

    def _build_agent(self, cfg):
        """Build the packaged agent + its buffer, wrapped in a family runner."""
        return make_runner(cfg, self.env, self.device, total_steps=self.num_train_steps)

    # ------------------------------------------------------------------
    # Agent hooks (delegated to the runner)
    # ------------------------------------------------------------------

    def _select_action(self, obs, step, eval_mode):
        return self.agent.act(obs, eval_mode=eval_mode, step=step)

    def _store_transition(self, obs, action, reward, next_obs, done, truncated):
        self.agent.store(obs, action, reward, next_obs, done, truncated)

    def _cleanup(self):
        pass

    # ------------------------------------------------------------------
    # Checkpoint (spec retomada-treino)
    # ------------------------------------------------------------------

    def _contadores(self, step) -> dict:
        return {'passo': int(step), 'episodio': int(self.episode), 'max_episode_reward': float(self.max_episode_reward),
                'max_average': float(self.max_average), 'flops_profiled': bool(self.logger._flops_profiled)}

    def salvar_checkpoint(self, step) -> str:
        """Estado de "antes de executar o passo ``step``": curva em disco até aqui (R3) e checkpoint completo (R1)."""
        self.logger.flush_curve()
        return checkpoint.salvar(self.logger.log_path, step, self.agent, self.env, self._contadores(step), self.cfg)

    def carregar_checkpoint(self, ck) -> int:
        """Carrega o checkpoint ``ck``; o laço de ``train()`` recomeça no passo dele, com um ``reset`` do ambiente e sem
        registrar o episódio interrompido (R4). Devolve o passo."""
        c = checkpoint.carregar(ck, self.agent, self.env)
        self.episode = int(c['episodio'])
        self.max_episode_reward = float(c['max_episode_reward'])
        self.max_average = float(c['max_average'])
        self.logger._flops_profiled = bool(c.get('flops_profiled', False))
        self.passo_inicial = int(c['passo'])
        self.retomado = True
        self._recomeco_sem_registro = True
        return self.passo_inicial

    # ------------------------------------------------------------------
    # Shared utilities
    # ------------------------------------------------------------------

    def _reset_env(self, env):
        obs, _ = env.reset()
        return obs

    def _step_env(self, env, action) -> tuple:
        next_obs, reward, done, truncated, info = env.step(action)
        self._ultimo_info = info   # spec taxa-sucesso, R1: só guarda (o retorno não muda)
        done = done.cpu().item() if isinstance(done, torch.Tensor) else bool(np.asarray(done).reshape(-1)[0])
        truncated = truncated.cpu().item() if isinstance(truncated, torch.Tensor) else bool(np.asarray(truncated).reshape(-1)[0])
        reward_scalar = reward.cpu().item() if isinstance(reward, torch.Tensor) else float(np.asarray(reward).reshape(-1)[0])
        return next_obs, reward_scalar, done, truncated

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------

    def rodar_episodios(self, env, n: int, step: int, gravar_video: bool = True) -> list:
        """Roda ``n`` episódios em modo de avaliação e devolve um dict por episódio (``episodio``, ``recompensa``,
        ``passos``, ``alvos``, ``motivo``, ``sucesso``). Usado pelo ``evaluate`` e pelo ``tools/avaliar_sucesso.py``
        (spec taxa-sucesso)."""
        from utils import eval_mode as _eval_mode
        episodios = []
        for episode_num in range(n):
            if gravar_video:
                env.unwrapped.start_recording(f"{self.logger.eval_dir}/eval_{episode_num}.mp4")

            obs = self._reset_env(env)
            self._ultimo_info = None
            episode_reward, passos = 0, 0
            episode_over = truncated = False

            while not episode_over:
                with torch.no_grad(), _eval_mode(self.agent):
                    with self.logger.eval_profiler.record("action_select"):
                        action = self._select_action(obs, step, eval_mode=True)

                with self.logger.eval_profiler.record("env_step"):
                    obs, reward_scalar, episode_over, truncated = self._step_env(env, action)

                env.unwrapped.render()
                episode_over = episode_over or truncated
                episode_reward += reward_scalar
                passos += 1

            if gravar_video:
                env.unwrapped.stop_recording()
            res = sucesso_mod.resultado_info(self._ultimo_info, truncado=truncated)
            episodios.append({'episodio': episode_num, 'recompensa': episode_reward, 'passos': passos,
                              'alvos': res.get('alvos'), 'motivo': res.get('motivo'),
                              'sucesso': sucesso_mod.sucesso(res)})
        return episodios

    def _registrar_sucesso_treino(self, step: int, truncado: bool) -> None:
        """Fim de um episódio de treino (spec taxa-sucesso, R4): ``train/reached_goals`` e ``train/success`` (se o
        ambiente informa) e uma linha em ``episodios_treino.csv``, com o mesmo ``frame`` da curva."""
        res = sucesso_mod.resultado_info(self._info_treino, truncado=truncado)
        ok = sucesso_mod.sucesso(res)
        if res:
            self.logger.log('train/reached_goals', res.get('alvos') or 0, step)
            if ok is not None:
                self.logger.log('train/success', float(ok), step)
        self.logger.registrar_episodio_treino({'episodio': self.episode, 'frame': step,
                                               'recompensa': self.episode_reward, 'alvos': res.get('alvos'),
                                               'motivo': res.get('motivo'), 'sucesso': ok})

    def evaluate(self, max_average, step, record_path: str = None) -> tuple:
        eval_env = self._build_eval_env()
        try:
            start = time.time()
            episodios = self.rodar_episodios(eval_env, self.num_eval_episodes, step)
        finally:
            eval_env.close()   # R4: fecha o simulador de avaliação mesmo com exceção (spec vazamento-simulador)
        all_ep_rewards = [e['recompensa'] for e in episodios]
        mean_ep_reward = float(np.mean(all_ep_rewards))
        best_id = int(np.argmax(all_ep_rewards))
        best_ep_reward = all_ep_rewards[best_id]

        self.logger.best_record = record_path or f"{self.logger.eval_dir}/eval_{best_id}.mp4"
        self.logger.log('eval/episode', self.episode, step)
        self.logger.log('eval/mean_ep_reward', mean_ep_reward, step)
        self.logger.log('eval/best_ep_reward', best_ep_reward, step)
        self.logger.log('eval/duration', time.time() - start, step)

        # spec taxa-sucesso (R2, R3): taxa de sucesso, alvos e motivos, e um CSV por avaliação
        r = sucesso_mod.resumo(episodios)
        if r:
            self.logger.log('eval/success_rate', r['success_rate'], step)
            if 'mean_reached_goals' in r:
                self.logger.log('eval/mean_reached_goals', r['mean_reached_goals'], step)
            for motivo, k in r['motivos'].items():
                self.logger.log('eval/' + sucesso_mod.nome_motivo(motivo), k, step)
        sucesso_mod.gravar_csv(os.path.join(self.logger.eval_dir, f'episodios_{step}.csv'),
                               [dict(e, passo=step) for e in episodios], sucesso_mod.COLUNAS_EVAL)

        if mean_ep_reward >= max_average:
            return True, mean_ep_reward
        return False, max_average

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------

    def train(self) -> None:
        self.logger.system_monitor.start()

        try:
            start = time.time()
            eval_duration = 0

            new_best = False
            done, truncated = True, True

            for step in range(self.passo_inicial, self.num_train_steps):
                # passo da retomada: a avaliação e o checkpoint dele já foram feitos antes da queda
                retomando = self.retomado and step == self.passo_inicial

                if step % self.eval_freq == 0 and not retomando:
                    start_eval = time.time()
                    new_best, self.max_average = self.evaluate(self.max_average, step)
                    self.logger.save(self.agent, new_best, step)
                    self.logger.flush_curve()
                    eval_duration = time.time() - start_eval

                if done or truncated:
                    if self._recomeco_sem_registro:
                        # retomada: o episódio interrompido pela queda não entra na curva, e o refeito reusa o número
                        self._recomeco_sem_registro = False
                    else:
                        if self.max_episode_reward < self.episode_reward:
                            self.max_episode_reward = self.episode_reward

                        duration = (time.time() - start) - eval_duration
                        self.logger.log('train/episode_reward', self.episode_reward, step)
                        self.logger.log('train/max_reward', self.max_episode_reward, step)
                        self.logger.log('train/episode', self.episode, step)
                        self.logger.log('train/duration', duration, step)
                        self.logger.record_curve(self.episode, step, self.episode_reward, duration)
                        self._registrar_sucesso_treino(step, truncated)
                        self.logger.dump(step)
                        self.episode += 1

                    obs = self._reset_env(self.env)
                    done, truncated = False, False
                    self.episode_reward = 0
                    self.episode_step = 0
                    start = time.time()
                    eval_duration = 0

                if self.checkpoint_freq and step > 0 and step % self.checkpoint_freq == 0 and not retomando:
                    self.salvar_checkpoint(step)

                # Action selection (the RL wrapper handles its own exploration and
                # caches the transition for _store_transition -> observe).
                with torch.no_grad():
                    with self.logger.train_profiler.record("action_select"):
                        action = self._select_action(obs, step, eval_mode=False)

                if step >= self.init_steps and self.agent.ready(step):
                    if not self.logger._flops_profiled:
                        # First eligible update: profile FLOPs (this IS the update).
                        self.logger.profile_agent_flops(self.agent.update, self.logger, step)
                    else:
                        with self.logger.train_profiler.record("agent_update"):
                            self.agent.update(self.logger, step)

                with self.logger.train_profiler.record("env_step"):
                    next_obs, reward_scalar, done, truncated = self._step_env(self.env, action)
                self._info_treino = self._ultimo_info
                self.logger.log('train/reward', reward_scalar, step)
                self.episode_reward += reward_scalar

                with self.logger.train_profiler.record("store_transition"):
                    self._store_transition(obs, action, reward_scalar, next_obs, done, truncated)

                obs = next_obs
                self.episode_step += 1

            # --- final eval and flush ---
            duration = time.time() - start
            new_best, self.max_average = self.evaluate(self.max_average, step)
            self.logger.save(self.agent, new_best, step)

            self.logger.log('train/episode_reward', self.episode_reward, step)
            self.logger.log('train/max_reward', self.max_episode_reward, step)
            self.logger.log('train/episode', self.episode, step)
            self.logger.log('train/duration', duration, step)
            self._registrar_sucesso_treino(step, truncated)
            self.logger.dump(step)

            self.logger.record_curve(self.episode, step, self.episode_reward, duration)
            self.logger.flush_curve()
        finally:
            self.env.close()   # R5/R6: fecha o simulador de treino também em exceção (spec vazamento-simulador)
        self.logger.save_profilers()

        self._cleanup()
        del self.agent
        del self.env
        del self.eval_env

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
