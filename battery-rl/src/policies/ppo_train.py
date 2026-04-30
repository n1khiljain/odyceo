"""
PPO fine-tuning of the BC-initialized policy.

Key design choices:
  1. KL regularization via reward shaping: at each step subtract
       β * (a_PPO - a_BC)² from the reward (quick-and-dirty KL surrogate).
     β decays to zero over training so the policy eventually optimises
     only revenue.

  2. BC weight transplant: copy BC actor MLP → SB3 mlp_extractor.policy_net
     and action_net. Value network stays randomly initialised.

  3. DummyVecEnv (not SubprocVecEnv) on CPU — avoids pickling overhead for
     small n_envs while each env step is cheap (no solver calls).
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

logger = logging.getLogger(__name__)


# ── KL penalty wrapper ────────────────────────────────────────────────────────

class KLPenaltyWrapper(gym.Wrapper):
    """
    Subtracts β*(a - a_BC)² from the reward at every step.
    β is stored per-env and decayed externally by BetaDecayCallback.
    """

    def __init__(self, env: gym.Env, bc_policy: nn.Module, beta_init: float = 0.5):
        super().__init__(env)
        self.bc_policy = bc_policy
        self.bc_policy.eval()
        self.beta = beta_init
        self._last_obs: Optional[np.ndarray] = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        kl_penalty = 0.0
        if self.beta > 1e-6 and self._last_obs is not None:
            with torch.no_grad():
                x = torch.from_numpy(self._last_obs).unsqueeze(0)
                a_bc = float(self.bc_policy(x).squeeze())
            a_ppo = float(action[0]) if hasattr(action, "__len__") else float(action)
            kl_penalty = self.beta * (a_ppo - a_bc) ** 2

        obs, reward, terminated, truncated, info = self.env.step(action)
        self._last_obs = obs if not terminated else None
        info["kl_penalty"] = kl_penalty
        return obs, reward - kl_penalty, terminated, truncated, info


class BetaDecayCallback(BaseCallback):
    """Decay β on all envs every step."""

    def __init__(self, beta_decay: float = 0.9999, verbose: int = 0):
        super().__init__(verbose)
        self.beta_decay = beta_decay

    def _on_step(self) -> bool:
        for env in self.training_env.envs:
            # unwrap through VecEnv → KLPenaltyWrapper
            inner = env
            while hasattr(inner, "env"):
                inner = inner.env
                if isinstance(inner, KLPenaltyWrapper):
                    inner.beta *= self.beta_decay
                    break
        return True


# ── BC → SB3 weight transplant ────────────────────────────────────────────────

def copy_bc_weights_to_sb3(sb3_ppo: PPO, bc_state_dict: dict) -> None:
    """
    Copy BC actor MLP weights into SB3's mlp_extractor.policy_net + action_net.

    BC PolicyNet.net layout (ReLU):
      [0] Linear(obs_dim, 256)  [1] ReLU
      [2] Linear(256, 256)      [3] ReLU
      [4] Linear(256, 256)      [5] ReLU
      [6] Linear(256, 1)        [7] Tanh

    SB3 mlp_extractor.policy_net (ReLU, matching net_arch=[256,256,256]):
      [0] Linear(obs_dim, 256)  [1] ReLU
      [2] Linear(256, 256)      [3] ReLU
      [4] Linear(256, 256)      [5] ReLU
    SB3 action_net: Linear(256, 1)
    """
    actor = sb3_ppo.policy

    # Shared hidden layers
    for sb3_idx, bc_key in [(0, "net.0"), (2, "net.2"), (4, "net.4")]:
        actor.mlp_extractor.policy_net[sb3_idx].weight.data.copy_(
            bc_state_dict[f"{bc_key}.weight"]
        )
        actor.mlp_extractor.policy_net[sb3_idx].bias.data.copy_(
            bc_state_dict[f"{bc_key}.bias"]
        )

    # Final action layer (BC's net.6 → SB3's action_net)
    actor.action_net.weight.data.copy_(bc_state_dict["net.6.weight"])
    actor.action_net.bias.data.copy_(bc_state_dict["net.6.bias"])

    logger.info("BC weights transplanted into SB3 actor (hidden + action_net).")


# ── Env factory ───────────────────────────────────────────────────────────────

def make_battery_env(
    split: str,
    bc_policy: Optional[nn.Module],
    beta_init: float,
    seed: int = 0,
):
    """Returns a callable that creates one KL-wrapped BatteryEnv."""
    def _init():
        from src.env.battery_env import BatteryEnv
        env = BatteryEnv.from_split(split)
        env.reset(seed=seed)
        if bc_policy is not None and beta_init > 0:
            env = KLPenaltyWrapper(env, bc_policy, beta_init=beta_init)
        return env
    return _init


# ── Main training function ────────────────────────────────────────────────────

def train_ppo(
    bc_model_path: str = "models/bc_policy.pt",
    total_timesteps: int = 2_000_000,
    n_envs: int = 4,
    n_steps: int = 2048,
    batch_size: int = 256,
    n_epochs: int = 10,
    learning_rate: float = 1e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    ent_coef: float = 0.0,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    bc_kl_coef_init: float = 0.5,
    bc_kl_coef_decay: float = 0.9999,
    tensorboard_log: str = "runs/ppo",
    model_save_path: str = "models/ppo_policy",
    eval_freq: int = 20_000,
    device: str = "cpu",
) -> PPO:

    from src.policies.bc import load_bc_policy

    # ── Load frozen BC policy for KL penalty ──────────────────────────────────
    bc_policy = load_bc_policy(bc_model_path, device=device)
    bc_state_dict = torch.load(bc_model_path, map_location=device)["state_dict"]
    logger.info("Loaded BC policy from %s", bc_model_path)

    # ── Create vectorised training envs ───────────────────────────────────────
    env_fns = [
        make_battery_env("train", bc_policy, beta_init=bc_kl_coef_init, seed=i)
        for i in range(n_envs)
    ]
    venv = DummyVecEnv(env_fns)

    # ── Eval env (no KL penalty, val split) ───────────────────────────────────
    eval_env = DummyVecEnv([make_battery_env("val", None, beta_init=0.0, seed=999)])

    # ── PPO model (ReLU to match BC architecture) ─────────────────────────────
    policy_kwargs = dict(
        net_arch=dict(pi=[256, 256, 256], vf=[256, 256, 256]),
        activation_fn=nn.ReLU,
        ortho_init=False,  # we'll init from BC, not orthogonal
    )

    model = PPO(
        "MlpPolicy",
        venv,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        policy_kwargs=policy_kwargs,
        tensorboard_log=tensorboard_log,
        verbose=1,
        device=device,
        seed=0,
    )

    # Transplant BC weights into actor
    copy_bc_weights_to_sb3(model, bc_state_dict)

    # ── Callbacks ─────────────────────────────────────────────────────────────
    Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=model_save_path + "_best",
        log_path="runs/ppo_eval",
        eval_freq=max(eval_freq // n_envs, 1),
        n_eval_episodes=20,
        deterministic=True,
        verbose=1,
    )
    beta_cb = BetaDecayCallback(beta_decay=bc_kl_coef_decay)

    # ── Train ─────────────────────────────────────────────────────────────────
    logger.info(
        "Starting PPO training: %d timesteps, %d envs, device=%s",
        total_timesteps, n_envs, device,
    )
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_cb, beta_cb],
        progress_bar=False,
    )

    model.save(model_save_path)
    logger.info("Saved PPO model to %s", model_save_path)

    venv.close()
    eval_env.close()
    return model
