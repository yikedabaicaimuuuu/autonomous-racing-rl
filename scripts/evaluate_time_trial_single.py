import argparse
import os
import sys
import numpy as np
import torch
import gymnasium as gym

# 保证可以 import src.*
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import deepracer_gym  # noqa: F401
from gymnasium.wrappers import FlattenObservation, RecordEpisodeStatistics
from gymnasium import spaces

from src.agents import PPOTimeTrialAgent
from src.utils import (
    get_race_type,
    get_world_name,
    lap_time,
    run_command,
    PROGRESS_MANAGER,
    MAX_EVAL_STEPS,
    EVAL_EPISODES,
    ENVIRONMENT_PARAMS_PATH,
    ENVIRONMENT_NAME,
)


def make_flat_env(render_mode=None):
    """
    和训练 PPO 时保持一致：使用 FlattenObservation + RecordEpisodeStatistics
    """
    env = gym.make(ENVIRONMENT_NAME, render_mode=render_mode)
    env = RecordEpisodeStatistics(FlattenObservation(env))
    env.action_space.seed(42)
    env.observation_space.seed(42)
    return env


def load_ppo_agent(model_path: str, device: str = "cpu") -> PPOTimeTrialAgent:
    """
    根据当前环境的 obs_dim / action_dim / action_range 构造连续动作版 PPOTimeTrialAgent，
    然后加载训练好的权重。
    """
    env = make_flat_env()
    obs_dim = env.observation_space.shape[0]

    # ★ 现在是连续动作空间：Box(low, high, shape=(action_dim,))
    assert isinstance(env.action_space, spaces.Box), \
        f"Expected Box action space, got {env.action_space}"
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
        name="ppo_time_trial_agent_continuous_eval",
    )

    state_dict = torch.load(model_path, map_location=device)
    agent.load_state_dict(state_dict)
    agent.eval()
    return agent


def evaluate_single_track(
    agent: PPOTimeTrialAgent,
    world_name: str,
    episodes: int = EVAL_EPISODES,
    device: str = "cpu",
    out_json: str | None = None,
):
    """
    在单个 track 上跑若干 episode，使用 deterministic policy（均值动作）
    每个 episode 都重新启动 simulator + 创建 env，保证状态干净。
    """
    race_type = get_race_type(environment_params_path=ENVIRONMENT_PARAMS_PATH)
    print(f"===== Evaluating PPO agent on track: {world_name} ({race_type}) =====")

    device_t = torch.device(device)
    metrics = {"progress": [], "lap_time": []}

    eval_bar = PROGRESS_MANAGER.counter(
        total=episodes,
        desc=f"Evaluating {world_name}",
        unit="episodes",
    )

    for ep in range(episodes):
        # 1) 重启 simulator，确保内部状态干净
        run_command(
            [
                "/bin/bash",
                "./scripts/restart_deepracer.sh",
                "-E",
                "true",
                "-W",
                world_name,
            ]
        )

        # 2) 重新创建 env，并 reset
        env = make_flat_env(render_mode=None)
        obs, info = env.reset()

        ep_steps = 0

        for t in range(MAX_EVAL_STEPS):
            # 这里直接用原始 obs（np.ndarray），Agent 内部会转成 tensor
            with torch.no_grad():
                action_tensor = agent.get_action(obs, deterministic=True)

            # 连续动作：get_action 返回 shape=(action_dim,) 的 tensor
            action = action_tensor.cpu().numpy()

            obs, reward, terminated, truncated, info = env.step(action)
            ep_steps += 1

            done = terminated or truncated
            if done or t == MAX_EVAL_STEPS - 1:
                rp = info.get("reward_params", {})
                prog = float(rp.get("progress", 0.0))
                lt = lap_time(info)

                metrics["progress"].append(prog)
                metrics["lap_time"].append(lt)

                print(
                    f"[{world_name}] Episode {ep}: "
                    f"progress={prog:.1f}, lap_time={lt}"
                )

                break

        env.close()
        eval_bar.update()
        eval_bar.refresh()

    eval_bar.close()

    # 可选保存 JSON
    if out_json is not None:
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        import json

        if os.path.exists(out_json):
            with open(out_json, "r") as f:
                old = json.load(f)
        else:
            old = {"progress": [], "lap_time": []}

        # 2) 追加当前 metrics
        old["progress"].extend(metrics["progress"])
        old["lap_time"].extend(metrics["lap_time"])

        # 3) 写回 JSON（覆盖旧文件，但内容是累计的）
        with open(out_json, "w") as f:
            json.dump(old, f, indent=4)

        print(f"[INFO] Appended results to {out_json}")

    return metrics



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path", type=str, required=True, help="Path to PPO .pt file"
    )
    parser.add_argument(
        "--world-name",
        type=str,
        default="reInvent2019_wide",
        help="Track name (WORLD_NAME)",
    )
    parser.add_argument(
        "--episodes", type=int, default=20, help="Number of eval episodes"
    )
    parser.add_argument(
        "--device", type=str, default="cpu", help="cpu / cuda"
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default="evaluations/single_wide_ppo_continuous.json",
        help="Where to save metrics JSON",
    )

    args = parser.parse_args()

    # 1) 加载 PPO 模型
    agent = load_ppo_agent(args.model_path, device=args.device)

    # 2) 单轨评估
    evaluate_single_track(
        agent=agent,
        world_name=args.world_name,
        episodes=args.episodes,
        device=args.device,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
