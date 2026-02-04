import math

def reward_function(params):
    progress = params["progress"]     # 0 ~ 100
    steps    = params["steps"]
    is_off   = params["is_offtrack"]
    is_crash = params["is_crashed"]

    # 1) 出轨 / 撞车：直接极小值，明确告诉 agent：这条路是垃圾
    if is_off or is_crash:
        return 1e-3

    # 2) 基础奖励：避免完全 0
    reward = 0.1

    # 3) 平均每步进度：越快推进进度，越高
    if steps > 0:
        progress_per_step = progress / steps    # ≈ 每步前进多少 %
    else:
        progress_per_step = 0.0

    # 主信号：跑得快就给大钱（这个值通常不会太大）
    reward += 3.0 * progress_per_step

    # 4) 高进度区加成：逼着 agent 想办法冲过 50%、80%、100%
    if progress > 50.0:
        reward *= 1.2
    if progress > 80.0:
        reward *= 1.5
    if progress > 99.0:
        reward += 5.0  # 完赛 bonus，训练里会被 clip 到 5 再 /5

    return float(reward)



