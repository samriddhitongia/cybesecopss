"""
CyberSecOps Ultra v4 — PPO Training Script (Stable-Baselines3)

Trains a PPO agent on the CyberSecOps environment using a flattened
observation space compatible with SB3's MlpPolicy.

Usage:
    pip install stable-baselines3 gymnasium torch
    python training/train_ppo.py --task phishing_triage --timesteps 200000
    python training/train_ppo.py --task apt_campaign --timesteps 1000000 --curriculum

The training wrapper converts our async env into a synchronous Gym-compatible
environment for SB3 compatibility.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# Gym-compatible synchronous wrapper
# ---------------------------------------------------------------------------

try:
    import gymnasium as gym
    from gymnasium import spaces
    GYM_AVAILABLE = True
except ImportError:
    GYM_AVAILABLE = False
    print("gymnasium not installed. Run: pip install gymnasium", file=sys.stderr)


class CyberSecGymEnv(gym.Env if GYM_AVAILABLE else object):
    """
    Gymnasium wrapper around CyberSecEnv for SB3 compatibility.

    Observation space: flat float32 vector encoding key signals
    Action space: Discrete (18 actions)
    """
    metadata = {"render_modes": []}

    ACTION_LIST = [
        "analyze_logs", "block_ip", "isolate_host", "reset_credentials",
        "restore_backup", "scan_host", "deploy_edr", "revoke_token",
        "patch_vulnerability", "escalate_incident", "close_incident",
        "quarantine_email", "disable_account", "collect_forensics",
        "threat_hunt", "deploy_honeypot", "network_segment", "ignore",
    ]
    N_ACTIONS = len(ACTION_LIST)

    # Observation vector size:
    # [risk_score, risk_confidence, stage/2, step/max_steps, budget_remaining/budget,
    #  attacker_activity_score, hidden_nodes_count/10,
    #  max_malicious_prob (top log), mean_malicious_prob,
    #  has_c2_beacon, has_compromised_host, has_active_vuln,
    #  forensics_collected, hidden_iocs_revealed,
    #  recent_reward_1, recent_reward_2, recent_reward_3]
    OBS_DIM = 17

    def __init__(self, task_id: Optional[str] = None, seed: Optional[int] = None):
        super().__init__()
        if not GYM_AVAILABLE:
            raise RuntimeError("gymnasium not installed")

        from env.environment import CyberSecEnv, CURRICULUM_ORDER
        self._env = CyberSecEnv()
        self._task_id = task_id
        self._seed = seed
        self._loop = asyncio.new_event_loop()
        self._recent_rewards: List[float] = [0.0, 0.0, 0.0]
        self._forensics_collected = False
        self._hidden_revealed = False
        self._curriculum_idx = 0
        self._curriculum_order = CURRICULUM_ORDER

        self.observation_space = spaces.Box(
            low=-1.0, high=2.0,
            shape=(self.OBS_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self.N_ACTIONS)

    def _run(self, coro):
        return self._loop.run_until_complete(coro)

    def _obs_to_vec(self, obs) -> np.ndarray:
        """Convert rich Observation object to flat float32 vector."""
        # Log signals
        probs = [l.malicious_probability for l in obs.logs]
        max_prob = max(probs) if probs else 0.0
        mean_prob = sum(probs) / len(probs) if probs else 0.0

        # C2 beacon signal
        has_beacon = float(any(
            f.beacon_score > 0.7 for f in obs.network_flows
        ))

        # Compromised host
        has_comp = float(any(
            s.status == "compromised" for s in obs.system_statuses
        ))

        # Active vuln
        has_vuln = float(any(
            v.actively_exploited for v in obs.vulnerability_alerts
        ))

        vec = np.array([
            obs.risk_score,
            obs.risk_confidence,
            obs.stage / 2.0,
            obs.step / max(obs.max_steps, 1),
            obs.budget_remaining / max(obs.max_steps, 1),
            obs.attacker_activity_score,
            min(obs.hidden_nodes_count / 10.0, 1.0),
            max_prob,
            mean_prob,
            has_beacon,
            has_comp,
            has_vuln,
            float(self._forensics_collected),
            float(self._hidden_revealed),
            self._recent_rewards[0],
            self._recent_rewards[1],
            self._recent_rewards[2],
        ], dtype=np.float32)
        return vec

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        task_id = self._task_id
        if task_id is None:
            # Curriculum: cycle through tasks
            task_id = self._curriculum_order[self._curriculum_idx % len(self._curriculum_order)]

        actual_seed = seed if seed is not None else self._seed
        obs = self._run(self._env.reset(task_id, seed=actual_seed))
        self._recent_rewards = [0.0, 0.0, 0.0]
        self._forensics_collected = False
        self._hidden_revealed = False
        return self._obs_to_vec(obs), {"task_id": task_id}

    def step(self, action_idx: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        from env.models import Action
        action_type = self.ACTION_LIST[action_idx]

        # Context-aware target inference (heuristic for RL)
        target = None
        if action_type == "block_ip":
            # Pick highest-confidence malicious IP from last obs
            pass  # Target not required for RL reward

        action = Action(action_type=action_type, target=target)
        obs, reward, done, info = self._run(self._env.step(action))

        # Update state tracking
        if action_type == "collect_forensics":
            self._forensics_collected = True
        if "hidden_iocs_revealed" in info and info["hidden_iocs_revealed"]:
            self._hidden_revealed = True

        # Shift recent rewards
        self._recent_rewards = [
            reward.shaped_reward,
            self._recent_rewards[0],
            self._recent_rewards[1],
        ]

        vec = self._obs_to_vec(obs)
        # SB3 expects (obs, reward, terminated, truncated, info)
        terminated = done and (obs.step < obs.max_steps)
        truncated = done and (obs.step >= obs.max_steps)

        return vec, float(reward.shaped_reward), terminated, truncated, info

    def close(self):
        self._loop.run_until_complete(self._env.close())
        self._loop.close()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(
    task_id: Optional[str],
    timesteps: int,
    save_path: str,
    use_curriculum: bool,
    n_envs: int,
    learning_rate: float,
    seed: int,
) -> None:
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env
        from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
        from stable_baselines3.common.monitor import Monitor
    except ImportError:
        print("stable-baselines3 not installed. Run: pip install stable-baselines3", file=sys.stderr)
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"CyberSecOps Ultra v4 — PPO Training")
    print(f"Task: {task_id or 'curriculum'}")
    print(f"Timesteps: {timesteps:,} | Envs: {n_envs} | LR: {learning_rate}")
    print(f"Save path: {save_path}")
    print(f"{'='*60}\n")

    os.makedirs(save_path, exist_ok=True)
    os.makedirs(f"{save_path}/eval", exist_ok=True)

    def make_env():
        env = CyberSecGymEnv(task_id=task_id, seed=seed)
        return Monitor(env, filename=None)

    # Vectorized environments
    vec_env = make_vec_env(make_env, n_envs=n_envs, seed=seed)
    eval_env = make_vec_env(make_env, n_envs=1, seed=seed + 100)

    # PPO with tuned hyperparameters for this environment
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=learning_rate,
        n_steps=512,            # rollout length per env
        batch_size=64,
        n_epochs=10,
        gamma=0.99,             # matches PBRS gamma
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.02,          # encourage exploration
        vf_coef=0.5,
        max_grad_norm=0.5,
        use_sde=False,
        policy_kwargs=dict(
            net_arch=[dict(pi=[256, 256], vf=[256, 256])],
        ),
        verbose=1,
        seed=seed,
        tensorboard_log=f"{save_path}/tensorboard",
    )

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=f"{save_path}/best",
            log_path=f"{save_path}/eval",
            eval_freq=10_000 // n_envs,
            n_eval_episodes=5,
            deterministic=True,
            render=False,
        ),
        CheckpointCallback(
            save_freq=50_000 // n_envs,
            save_path=f"{save_path}/checkpoints",
            name_prefix="cybersecops_ppo",
        ),
    ]

    model.learn(
        total_timesteps=timesteps,
        callback=callbacks,
        progress_bar=True,
    )

    model.save(f"{save_path}/final_model")
    print(f"\n✓ Training complete. Model saved to {save_path}/final_model")

    # Quick eval
    print("\nRunning final evaluation (10 episodes)...")
    obs = eval_env.reset()
    scores = []
    for ep in range(10):
        done = False
        ep_reward = 0.0
        obs = eval_env.reset()
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = eval_env.step(action)
            ep_reward += reward[0]
        scores.append(ep_reward)

    print(f"Eval: mean_ep_reward={sum(scores)/len(scores):.4f} "
          f"min={min(scores):.4f} max={max(scores):.4f}")

    vec_env.close()
    eval_env.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train PPO on CyberSecOps Ultra v4")
    parser.add_argument("--task", type=str, default=None,
                        help="Task ID to train on (None = curriculum)")
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--save-path", type=str, default="./training/outputs")
    parser.add_argument("--curriculum", action="store_true",
                        help="Use curriculum learning (cycle through tasks)")
    parser.add_argument("--n-envs", type=int, default=4,
                        help="Number of parallel environments")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not GYM_AVAILABLE:
        print("Install gymnasium: pip install gymnasium stable-baselines3")
        sys.exit(1)

    train(
        task_id=args.task if not args.curriculum else None,
        timesteps=args.timesteps,
        save_path=args.save_path,
        use_curriculum=args.curriculum,
        n_envs=args.n_envs,
        learning_rate=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
