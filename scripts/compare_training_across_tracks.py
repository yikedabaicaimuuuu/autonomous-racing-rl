import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd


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


def plot_metric_across_tracks(log_paths, labels, out_dir,
                              metric_col, y_label, title, filename):
    os.makedirs(out_dir, exist_ok=True)

    plt.figure()

    for log_path, label in zip(log_paths, labels):
        df = pd.read_csv(log_path)

        if "global_step" not in df.columns:
            raise ValueError(f"{log_path} 中找不到 'global_step' 列")

        if metric_col not in df.columns:
            raise ValueError(f"{log_path} 中找不到列 '{metric_col}'")

        # 用连续步数（处理续训）
        df["global_step_cont"] = build_continuous_steps(df["global_step"])
        x = df["global_step_cont"]
        y = df[metric_col]

        plt.plot(x, y, label=label)

    plt.xlabel("Global step (continuous)")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(out_dir, filename)
    plt.savefig(out_path)
    plt.close()
    print(f"[INFO] Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--logs",
        type=str,
        nargs="+",
        required=True,
        help="List of training_log.csv files, one per track.",
    )
    parser.add_argument(
        "--labels",
        type=str,
        nargs="+",
        required=True,
        help="Labels for each track (same order as --logs).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="figures/time_trial_train_compare",
        help="Directory to save comparison plots.",
    )
    args = parser.parse_args()

    if len(args.logs) != len(args.labels):
        raise ValueError("logs 和 labels 数量不一致！")

    # 1) Entropy 对比
    plot_metric_across_tracks(
        log_paths=args.logs,
        labels=args.labels,
        out_dir=args.out_dir,
        metric_col="entropy",
        y_label="Entropy",
        title="Adaption Training: Policy Entropy vs Steps (reInvent2019_wide)",
        filename="train_compare_entropy.png",
    )

    # 2) Mean reward 对比
    plot_metric_across_tracks(
        log_paths=args.logs,
        labels=args.labels,
        out_dir=args.out_dir,
        metric_col="mean_reward_in_rollout",
        y_label="Mean reward in rollout",
        title="Adaption Training: Mean Reward vs Steps (reInvent2019_wide)",
        filename="train_compare_mean_reward.png",
    )

    # 3) Value loss 对比
    plot_metric_across_tracks(
        log_paths=args.logs,
        labels=args.labels,
        out_dir=args.out_dir,
        metric_col="v_loss",
        y_label="Value loss (v_loss)",
        title="Adaption Training: Value Loss vs Steps (reInvent2019_wide)",
        filename="train_compare_v_loss.png",
    )

    print(f"[INFO] All comparison plots saved to {args.out_dir}")


if __name__ == "__main__":
    main()
