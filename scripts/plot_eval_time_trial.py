import argparse
import os
import json

import numpy as np
import matplotlib.pyplot as plt


def longest_streak_100(progress_list, threshold=100.0, tol=1e-6):
    """
    计算 progress == 100 的最长连续段长度。
    tol 用于浮点误差容忍度。
    """
    best = 0
    cur = 0
    for p in progress_list:
        if p is None:
            cur = 0
            continue
        if abs(p - threshold) <= tol:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eval-json",
        type=str,
        default="evaluations/reInvent2019_wide_ppo_best.json",
        help="Path to evaluation metrics JSON (with 'progress' and 'lap_time').",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="figures/time_trial_eval",
        help="Where to save plots.",
    )
    parser.add_argument(
        "--streak-threshold",
        type=int,
        default=5,
        help="How many consecutive 100%% episodes are required (e.g., 5).",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.eval_json, "r") as f:
        metrics = json.load(f)

    progress = metrics.get("progress", [])
    lap_time = metrics.get("lap_time", [])

    episodes = np.arange(len(progress))

    # ---- Plot 1: progress vs episode ----
    plt.figure()
    plt.plot(episodes, progress, marker="o")
    plt.xlabel("Episode")
    plt.ylabel("Progress (%)")
    plt.title("Time-Trial Evaluation: Progress per Episode")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "eval_progress_vs_episode.png"))
    plt.close()

    # ---- Plot 2: lap_time vs episode（只画成功跑完的） ----
    lap_time_arr = np.array(
        [lt if lt is not None else np.nan for lt in lap_time], dtype=float
    )

    plt.figure()
    plt.plot(episodes, lap_time_arr, marker="o")
    plt.xlabel("Episode")
    plt.ylabel("Lap time (seconds)")
    plt.title("Time-Trial Evaluation: Lap Time per Episode")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "eval_lap_time_vs_episode.png"))
    plt.close()

    # ---- 额外：计算连续 100% 的最长长度 ----
    longest = longest_streak_100(progress)
    solved = longest >= args.streak_threshold

    print(f"[INFO] Longest consecutive 100% progress streak = {longest}")
    if solved:
        print(
            f"[INFO] ✅ Requirement satisfied: at least {args.streak_threshold} consecutive episodes with 100% progress."
        )
    else:
        print(
            f"[INFO] ❌ Not yet satisfied: need {args.streak_threshold} consecutive 100% episodes, "
            f"currently max is {longest}."
        )

    print(f"[INFO] Eval plots saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
