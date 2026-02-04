import argparse
import os
import sys
import torch
import numpy as np

# 确保能 import src.*
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import deepracer_gym  # noqa: F401
from gymnasium.wrappers import FlattenObservation, RecordEpisodeStatistics
import gymnasium as gym
from gymnasium.spaces import Box

from src.agents import PPOTimeTrialAgent
from src.utils import (
    demo,                 
    ENVIRONMENT_NAME,
)


def load_agent(model_path: str, device: str = "cpu") -> PPOTimeTrialAgent:
    """
    用当前环境的 obs_dim / action_dim / action_low / action_high
    构造 PPOTimeTrialAgent，然后加载权重。
    """
    env = gym.make(ENVIRONMENT_NAME, render_mode=None)
    env = RecordEpisodeStatistics(FlattenObservation(env))

    obs_dim = env.observation_space.shape[0]
    assert isinstance(env.action_space, Box)
    action_dim = env.action_space.shape[0]
    action_low = env.action_space.low
    action_high = env.action_space.high
    env.close()

    agent = PPOTimeTrialAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        action_low=action_low,
        action_high=action_high,
        device=device,
        name="ppo_time_trial_agent_demo",  # name 会体现在视频文件名里
    )
    state_dict = torch.load(model_path, map_location=device)
    agent.load_state_dict(state_dict)
    agent.eval()
    return agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to PPO model .pt (usually *_best.pt).",
    )
    parser.add_argument(
        "--directory",
        type=str,
        default="./demos",
        help="Directory to save videos (demo() will name the file).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="cpu / cuda",
    )
    args = parser.parse_args()

    os.makedirs(args.directory, exist_ok=True)

    agent = load_agent(args.model_path, device=args.device)

    # 调用原来的 demo(agent, environment_name, directory)
    demo(
        agent=agent,
        environment_name=ENVIRONMENT_NAME,
        directory=args.directory,
    )

    print(f"[INFO] Demo video(s) saved under: {args.directory}")


if __name__ == "__main__":
    main()
