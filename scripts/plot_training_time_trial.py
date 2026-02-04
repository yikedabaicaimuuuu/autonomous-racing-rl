import argparse
import os

import pandas as pd
import matplotlib.pyplot as plt


def build_continuous_steps(step_series):
    """
    把多次续训产生的 global_step 接成一条连续横轴。

    逻辑：
    - 正常情况下 step 递增；
    - 一旦发现 step 变小（说明是新一轮训练的起点），
      就把之前的最大值加到 offset 上。
    """
    steps = step_series.to_list()
    if not steps:
        return []

    continuous = []
    offset = 0
    prev = steps[0]

    for s in steps:
        if s < prev:
            # 说明重新从小步数开始（续训）
            offset += prev
        continuous.append(s + offset)
        prev = s

    return continuous


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv-path",
        type=str,
        default="logs/ppo_single_track/training_log.csv",
        help="Path to training_log.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="figures/time_trial_training",
        help="Where to save plots",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.csv_path)

    # ---- 处理 global_step 接续 ----
    if "global_step" not in df.columns:
        raise ValueError("CSV must have a 'global_step' column.")

    df["global_step_cont"] = build_continuous_steps(df["global_step"])

    x = df["global_step_cont"]

    # ---------- Plot 1: mean_reward_in_rollout ----------
    if "mean_reward_in_rollout" in df.columns:
        plt.figure()
        plt.plot(x, df["mean_reward_in_rollout"])
        plt.xlabel("Global step (continuous)")
        plt.ylabel("Mean reward in rollout")
        plt.title("Time-Trial Training: Mean Reward vs Steps")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "train_mean_reward_vs_steps.png"))
        plt.close()
    else:
        print("[WARN] No 'mean_reward_in_rollout' column found.")

    # ---------- Plot 2: value loss (v_loss) ----------
    if "v_loss" in df.columns:
        plt.figure()
        plt.plot(x, df["v_loss"])
        plt.xlabel("Global step (continuous)")
        plt.ylabel("Value loss (v_loss)")
        plt.title("Time-Trial Training: Value Loss vs Steps")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "train_v_loss_vs_steps.png"))
        plt.close()
    else:
        print("[WARN] No 'v_loss' column found.")

    # ---------- Plot 3: entropy ----------
    if "entropy" in df.columns:
        plt.figure()
        plt.plot(x, df["entropy"])
        plt.xlabel("Global step (continuous)")
        plt.ylabel("Entropy")
        plt.title("Time-Trial Training: Policy Entropy vs Steps")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "train_entropy_vs_steps.png"))
        plt.close()
    else:
        print("[WARN] No 'entropy' column found.")

    print(f"[INFO] Training plots saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
