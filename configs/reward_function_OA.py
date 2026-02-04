import math

# ========== 全局 debug 计数器 ==========
# _debug_cnt = 0

def reward_function(params):
    # global _debug_cnt

    # =========================
    #   Debug（只打印前 5 次）
    # =========================
    # if _debug_cnt < 5:
    #     print("[DEBUG REWARD] keys:", list(params.keys()))
    #     print("[DEBUG REWARD] closest_objects:", params.get("closest_objects"))
    #     print("[DEBUG REWARD] objects_location:", params.get("objects_location"))
    #     print("[DEBUG REWARD] x,y:", params.get("x"), params.get("y"))
    #     _debug_cnt += 1

    progress = params["progress"]     # 0 ~ 100
    steps    = params["steps"]
    is_off   = params["is_offtrack"]
    is_crash = params["is_crashed"]

    # ========== 1) 硬约束：出轨 / 撞车 ==========
    # 对 OA 更狠一点：撞 + 出轨 直接给一个明显比正常步小很多的值
    if is_off or is_crash:
        # 注意：训练里会 /5，所以  -2.0 会变成 -0.4，真的会被 critic/actor 记住
        return -2.0

    # ========== 2) Time-Trial 主干：鼓励跑得快 ==========
    reward = 0.1

    if steps > 0:
        progress_per_step = progress / steps    # 大概 0.2–0.4
    else:
        progress_per_step = 0.0

    # 稍微加大一点系数，让“多走路”仍然是主目标之一
    reward += 1.5 * progress_per_step

    # 中高进度加成：越后面越不想 agent 轻易撞
    if progress >= 30.0:
        reward *= 1.1
    if progress >= 60.0:
        reward *= 1.25
    if progress >= 80.0:
        reward *= 1.4

    # 完赛大 bonus：clip 前写大一点，clip 后大概是 +1.0
    if progress >= 99.0:
        reward += 5.0

    # ========== 3) 避障 shaping ==========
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
            dist = 0.0  # 防御性写法，基本不会走到这里

        SAFE_DIST = 0.8

        # 放大权重：让远离障碍真的变“有利可图”
        # tanh ∈ (-1,1)，所以 avoid_bonus ∈ (-0.8, 0.8)
        avoid_bonus = 0.8 * math.tanh(dist - SAFE_DIST)

        reward += avoid_bonus

    return float(reward)
