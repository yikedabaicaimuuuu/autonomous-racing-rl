import math

DEBUG_REWARD = False
_debug_cnt = 0

def reward_function(params):
    global _debug_cnt

    # ========== Debug（需要时打开）==========
    if DEBUG_REWARD and _debug_cnt < 5:
        print("[HB DEBUG] keys:", list(params.keys()))
        print("[HB DEBUG] progress, steps, speed:",
              params.get("progress"),
              params.get("steps"),
              params.get("speed"))
        print("[HB DEBUG] closest_objects:", params.get("closest_objects"))
        print("[HB DEBUG] objects_location:", params.get("objects_location"))
        _debug_cnt += 1

    # -------- 基本参数 --------
    progress = params["progress"]     # 0 ~ 100
    steps    = params["steps"]
    is_off   = params["is_offtrack"]
    is_crash = params["is_crashed"]
    speed    = params.get("speed", 0.0)

    # ========== 1) 出轨 / 撞车：直接强罚 ==========
    if is_off or is_crash:
        # 训练时 clip 到 [-5,5] 再 /5，所以大概是 -0.4
        return -2.0

    # ========== 2) 主干：多走路 + 稍微考虑速度 ==========
    reward = 0.1  # baseline

    if steps > 0:
        progress_per_step = progress / steps
    else:
        progress_per_step = 0.0

    # 前进奖励（主信号）
    reward += 1.5 * progress_per_step

    # 轻微速度奖励：不要太怂就行，不追求极限 lap-time
    TARGET_SPEED = 3.0
    speed_norm = min(speed / TARGET_SPEED, 1.0)  # clamp 到 [0,1]
    reward += 0.3 * speed_norm

    # 中高进度加成：逼它珍惜后半圈
    if progress >= 30.0:
        reward *= 1.1
    if progress >= 60.0:
        reward *= 1.25
    if progress >= 80.0:
        reward *= 1.4

    # 完赛 bonus：让 100% progress 明显更香
    if progress >= 99.0:
        reward += 5.0

    # ========== 3) 避车 / 避障 shaping ==========
    closest_objects   = params.get("closest_objects")
    objects_location  = params.get("objects_location")
    car_x             = params.get("x")
    car_y             = params.get("y")

    if (
        closest_objects is not None
        and objects_location is not None
        and car_x is not None
        and car_y is not None
    ):
        front_obj_idx = closest_objects[1]

        if 0 <= front_obj_idx < len(objects_location):
            obj_x, obj_y = objects_location[front_obj_idx]
            dist = math.sqrt((obj_x - car_x)**2 + (obj_y - car_y)**2)
        else:
            # 保险写法，基本不会真用到
            dist = 0.0

        SAFE_DIST = 0.8
        # tanh ∈ (-1,1) → avoid_bonus ∈ (-0.5, 0.5)
        # 权重比 OA 稍微小一点，避免喧宾夺主
        avoid_bonus = 0.5 * math.tanh(dist - SAFE_DIST)

        reward += avoid_bonus

    return float(reward)
