"""
Evaluation script — load a PPO checkpoint, run episodes, optionally record video.

Usage
-----
    # Run 10 eval episodes and print stats
    python evaluate.py --checkpoint checkpoints/ppo_ant/ppo_ant_step5000000.pt

    # Record an MP4 of the best episode
    python evaluate.py --checkpoint <ckpt.pt> --record --video-dir videos/

    # Stochastic evaluation (use action sampling)
    python evaluate.py --checkpoint <ckpt.pt> --stochastic
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import torch
import yaml
import gymnasium as gym

from ppo_agent import PPOAgent, PPOConfig


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_episodes(
    agent: PPOAgent,
    env_id: str,
    n_episodes: int,
    device: torch.device,
    deterministic: bool = True,
    record: bool = False,
    video_dir: str = "videos",
) -> List[float]:
    """
    Run `n_episodes` and return a list of episode returns.
    If `record=True`, saves an MP4 of the first episode using imageio.
    """
    returns: List[float] = []
    frames_to_record: List[np.ndarray] = []

    for ep in range(n_episodes):
        capture_this = record and ep == 0  # only capture episode 0
        env = gym.make(env_id, render_mode="rgb_array" if capture_this else None)

        obs, _ = env.reset()
        ep_return = 0.0
        done = False

        while not done:
            obs_t  = torch.from_numpy(obs).float().unsqueeze(0).to(device)
            with torch.no_grad():
                action, _, _ = agent.ac.get_action(obs_t, deterministic=deterministic)
            action_np = action.squeeze(0).cpu().numpy()
            obs, reward, terminated, truncated, _ = env.step(action_np)
            ep_return += float(reward)
            done = terminated or truncated

            if capture_this:
                frame = env.render()
                if frame is not None:
                    frames_to_record.append(frame)

        env.close()
        returns.append(ep_return)
        print(f"  Episode {ep + 1:3d}/{n_episodes}  return = {ep_return:.2f}")

    # ── Save video ──────────────────────────────────────────────
    if record and frames_to_record:
        try:
            import imageio
            video_path = Path(video_dir)
            video_path.mkdir(parents=True, exist_ok=True)
            out_file = video_path / "eval_episode.mp4"
            imageio.mimwrite(str(out_file), frames_to_record, fps=30, quality=8)
            print(f"\n  Video saved → {out_file}")
        except ImportError:
            print("\n  [warn] imageio not installed — skipping video save. `pip install imageio imageio-ffmpeg`")

    return returns


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a saved PPO checkpoint on Ant-v4")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint file")
    p.add_argument("--config",     type=str, default="config.yaml")
    p.add_argument("--n-episodes", type=int, default=None,  help="Override eval.n_episodes from config")
    p.add_argument("--record",     action="store_true",     help="Record a video of episode 0")
    p.add_argument("--video-dir",  type=str, default=None,  help="Override eval.video_dir from config")
    p.add_argument("--stochastic", action="store_true",     help="Sample actions instead of using mean")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    raw_cfg  = load_config(args.config)
    ppo_cfg  = PPOConfig.from_dict(raw_cfg)
    env_cfg  = raw_cfg["env"]
    eval_cfg = raw_cfg["eval"]

    env_id      = env_cfg["id"]
    n_episodes  = args.n_episodes or eval_cfg["n_episodes"]
    record      = args.record or eval_cfg.get("record_video", False)
    video_dir   = args.video_dir or eval_cfg.get("video_dir", "videos")
    deterministic = not args.stochastic

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Build a single-env agent and load checkpoint ────────────
    probe_env = gym.make(env_id)
    obs_dim   = int(np.prod(probe_env.observation_space.shape))
    act_dim   = int(np.prod(probe_env.action_space.shape))
    probe_env.close()

    # Eval uses num_envs=1
    eval_ppo_cfg         = PPOConfig.from_dict(raw_cfg)
    eval_ppo_cfg.num_envs = 1

    agent = PPOAgent(obs_dim, act_dim, eval_ppo_cfg, device)
    agent.load(args.checkpoint)
    agent.ac.eval()
    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Evaluating {n_episodes} episodes on {env_id}  (deterministic={deterministic})\n")

    returns = run_episodes(
        agent       = agent,
        env_id      = env_id,
        n_episodes  = n_episodes,
        device      = device,
        deterministic = deterministic,
        record      = record,
        video_dir   = video_dir,
    )

    # ── Summary stats ────────────────────────────────────────────
    print(f"\n{'─'*45}")
    print(f"  Episodes   : {n_episodes}")
    print(f"  Mean return: {np.mean(returns):.2f}")
    print(f"  Std return : {np.std(returns):.2f}")
    print(f"  Min / Max  : {np.min(returns):.2f} / {np.max(returns):.2f}")
    print(f"{'─'*45}")


if __name__ == "__main__":
    main()
