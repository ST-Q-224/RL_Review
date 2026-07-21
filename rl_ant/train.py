"""
Training script — PPO on Ant-v4.

Usage
-----
    python train.py                          # use config.yaml defaults
    python train.py --config config.yaml     # explicit config path
    python train.py --run-name my_run        # override run name
    python train.py --resume checkpoints/ppo_ant_step500000.pt

TensorBoard
-----------
    tensorboard --logdir runs/
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import yaml
import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter

from ppo_agent import PPOAgent, PPOConfig


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def make_env(env_id: str, seed: int, idx: int):
    """Factory for a single environment (for use with SyncVectorEnv)."""
    def _thunk():
        env = gym.make(env_id)
        env.action_space.seed(seed + idx)
        return env
    return _thunk


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ──────────────────────────────────────────────────────────────
# Main training loop
# ──────────────────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    # ── Config ──────────────────────────────────────────────────
    raw_cfg = load_config(args.config)
    if args.run_name:
        raw_cfg["logging"]["run_name"] = args.run_name

    env_cfg  = raw_cfg["env"]
    log_cfg  = raw_cfg["logging"]
    ppo_cfg  = PPOConfig.from_dict(raw_cfg)

    env_id   = env_cfg["id"]
    seed     = env_cfg["seed"]
    num_envs = ppo_cfg.num_envs

    # ── Reproducibility ────────────────────────────────────────
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Environments ───────────────────────────────────────────
    envs = gym.vector.SyncVectorEnv([make_env(env_id, seed, i) for i in range(num_envs)])
    envs = gym.wrappers.vector.RecordEpisodeStatistics(envs)
    obs_dim = int(np.prod(envs.single_observation_space.shape))
    act_dim = int(np.prod(envs.single_action_space.shape))
    print(f"Env: {env_id}  |  obs_dim={obs_dim}  act_dim={act_dim}  num_envs={num_envs}")

    # ── Agent ───────────────────────────────────────────────────
    agent = PPOAgent(obs_dim, act_dim, ppo_cfg, device)
    if args.resume:
        agent.load(args.resume)
        print(f"Resumed from {args.resume}")

    # ── Logging / checkpointing dirs ───────────────────────────
    run_name = log_cfg["run_name"]
    logdir   = Path(log_cfg["logdir"]) / run_name
    ckpt_dir = Path(log_cfg["ckpt_dir"]) / run_name
    logdir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(str(logdir))
    writer.add_text("config", f"```yaml\n{yaml.dump(raw_cfg)}\n```")

    # ── Rollout state ───────────────────────────────────────────
    obs, _     = envs.reset(seed=seed)
    obs        = torch.from_numpy(obs).float().to(device)
    done       = torch.zeros(num_envs, device=device)

    from collections import deque
    recent_returns = deque(maxlen=50)

    global_step   = 0
    total_updates = ppo_cfg.total_timesteps // (ppo_cfg.n_steps * num_envs)
    start_time    = time.time()

    print(f"\nStarting training  –  {ppo_cfg.total_timesteps:,} total timesteps  ({total_updates} updates)\n")

    for update in range(1, total_updates + 1):
        # ── Collect rollout ─────────────────────────────────────
        agent.ac.eval()
        for step in range(ppo_cfg.n_steps):
            global_step += num_envs

            with torch.no_grad():
                action_np, log_prob, value = agent.collect_step(obs.cpu().numpy())
                value = value.to(device)
                log_prob = log_prob.to(device)

            action_t = torch.from_numpy(action_np).to(device)

            next_obs_np, reward_np, terminated_np, truncated_np, infos = envs.step(action_np)

            reward = torch.from_numpy(reward_np).float().to(device)
            done_  = torch.from_numpy(terminated_np | truncated_np).float().to(device)

            agent.buffer.add(obs, action_t, log_prob, reward, done, value)

            obs  = torch.from_numpy(next_obs_np).float().to(device)
            done = done_

            # Log completed episodes (gymnasium 1.x vector API)
            if "episode" in infos:
                mask = infos["_episode"]
                for ep_ret, ep_len in zip(infos["episode"]["r"][mask], infos["episode"]["l"][mask]):
                    writer.add_scalar("charts/episodic_return", ep_ret, global_step)
                    writer.add_scalar("charts/episodic_length", ep_len, global_step)
                    recent_returns.append(float(ep_ret))

        # ── Compute GAE ─────────────────────────────────────────
        with torch.no_grad():
            last_value = agent.ac.get_value(obs)
        agent.buffer.compute_gae(last_value, done, ppo_cfg.gamma, ppo_cfg.gae_lambda)

        # ── PPO update ──────────────────────────────────────────
        agent.ac.train()
        stats = agent.update(update)

        # ── Logging ─────────────────────────────────────────────
        if update % log_cfg["log_interval"] == 0:
            elapsed = time.time() - start_time
            sps     = int(global_step / elapsed)
            pct     = 100.0 * global_step / ppo_cfg.total_timesteps

            writer.add_scalar("charts/learning_rate",    agent.optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("charts/SPS",              sps,                    global_step)
            writer.add_scalar("losses/policy_loss",      stats["policy_loss"],   global_step)
            writer.add_scalar("losses/value_loss",       stats["value_loss"],    global_step)
            writer.add_scalar("losses/entropy",          stats["entropy"],       global_step)
            writer.add_scalar("losses/approx_kl",        stats["approx_kl"],    global_step)
            writer.add_scalar("losses/clip_frac",        stats["clip_frac"],    global_step)

            print(
                f"Update {update:5d}/{total_updates}  "
                f"step {global_step:>10,}  ({pct:4.1f}%)  "
                f"SPS={sps:>6,}  "
                f"pg={stats['policy_loss']:+.4f}  "
                f"vf={stats['value_loss']:.4f}  "
                f"ent={stats['entropy']:.4f}  "
                f"kl={stats['approx_kl']:.4f}  "
                f"ret={np.mean(recent_returns) if recent_returns else float('nan'):.1f}"
            )

        # ── Checkpoint ──────────────────────────────────────────
        if update % log_cfg["save_interval"] == 0 or update == total_updates:
            ckpt_path = ckpt_dir / f"{run_name}_step{global_step}.pt"
            agent.save(str(ckpt_path))
            print(f"  → saved checkpoint: {ckpt_path}")

    # ── Cleanup ─────────────────────────────────────────────────
    envs.close()
    writer.close()
    print("\nTraining complete.")
    print(f"Checkpoints saved to: {ckpt_dir}")
    print(f"TensorBoard logs:     tensorboard --logdir {logdir.parent}")


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PPO on a MuJoCo environment")
    p.add_argument("--config",    type=str, default="config.yaml")
    p.add_argument("--run-name",  type=str, default=None, help="Override logging.run_name")
    p.add_argument("--resume",    type=str, default=None, help="Path to checkpoint to resume from")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
