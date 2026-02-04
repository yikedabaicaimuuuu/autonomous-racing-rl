import argparse
import os
import json

import numpy as np
import matplotlib.pyplot as plt


def load_eval_json(path):
    """
    读取单个赛道的 evaluation JSON，返回 progress 和 lap_time 的 numpy 数组。
    lap_time 中的 None 会被转成 np.nan。
    """
    with open(path, "r") as f:
        metrics = json.load(f)

    progress = np.array(metrics.get("progress", []), dtype=float)

    raw_lap_time = metrics.get("lap_time", [])
    lap_time = np.array(
        [lt if lt is not None else np.nan for lt in raw_lap_time],
        dtype=float,
    )

    return progress, lap_time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eval-jsons",
        type=str,
        nargs="+",
        required=True,
        help="List of evaluation JSON files, one per track.",
    )
    parser.add_argument(
        "--labels",
        type=str,
        nargs="+",
        default=None,
        help="Optional labels for each track (same length as eval-jsons). "
             "If not provided, file basenames will be used.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="figures/time_trial_eval_compare",
        help="Directory to save comparison figures.",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    eval_paths = args.eval_jsons

    if args.labels is not None:
        if len(args.labels) != len(eval_paths):
            raise ValueError(
                f"--labels length ({len(args.labels)}) must match "
                f"--eval-jsons length ({len(eval_paths)})."
            )
        labels = args.labels
    else:
        # 默认用文件名（去掉路径和 .json）
        labels = [os.path.splitext(os.path.basename(p))[0] for p in eval_paths]

    all_progress = []
    all_lap_time = []

    print("[INFO] Loading evaluation files...")
    for path, label in zip(eval_paths, labels):
        progress, lap_time = load_eval_json(path)
        all_progress.append(progress)
        all_lap_time.append(lap_time)
        print(f"  - {label}: {len(progress)} episodes")

    # ------------- 图 1：Progress vs Episode（多赛道对比） -------------
    plt.figure()
    for progress, label in zip(all_progress, labels):
        episodes = np.arange(len(progress))
        plt.plot(episodes, progress, marker="o", label=label)

    plt.xlabel("Episode")
    plt.ylabel("Progress (%)")
    plt.title("Final Policy: Progress per Episode in reInvent2019_wide Tracks")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    out_path_progress = os.path.join(args.out_dir, "compare_progress_vs_episode.png")
    plt.savefig(out_path_progress)
    plt.close()
    print(f"[INFO] Saved progress comparison figure to: {out_path_progress}")

    # ------------- 图 2：成功圈的 Lap Time 对比（柱状图） -------------
    mean_lap_times = []
    success_rates = []

    for progress, lap_time, label in zip(all_progress, all_lap_time, labels):
        # 成功跑完圈：progress == 100 & lap_time 非 nan
        success_mask = (np.abs(progress - 100.0) < 1e-6) & ~np.isnan(lap_time)

        successes = success_mask.sum()
        total_eps = len(progress)
        success_rate = successes / total_eps if total_eps > 0 else 0.0

        # 只统计成功圈的 lap time 均值
        if successes > 0:
            mean_lt = np.nanmean(lap_time[success_mask])
        else:
            mean_lt = np.nan

        mean_lap_times.append(mean_lt)
        success_rates.append(success_rate)

        print(
            f"[STATS] {label}: "
            f"successes={successes}/{total_eps} "
            f"(rate={success_rate:.2%}), "
            f"mean_lap_time_success={mean_lt:.3f} sec"
        )

    x = np.arange(len(labels))
    plt.figure()
    plt.bar(x, mean_lap_times)
    plt.xticks(x, labels, rotation=20)
    plt.ylabel("Mean Lap Time (successful episodes only, sec)")
    plt.title("Final Policy: Mean Lap Time Comparison in reInvent2019_wide Tracks")
    plt.tight_layout()

    out_path_lap = os.path.join(args.out_dir, "compare_mean_lap_time_success.png")
    plt.savefig(out_path_lap)
    plt.close()
    print(f"[INFO] Saved mean lap time comparison figure to: {out_path_lap}")

    print("[INFO] Done.")


if __name__ == "__main__":
    main()
