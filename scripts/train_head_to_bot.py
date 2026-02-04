import os
import sys

# 把项目根目录加到 sys.path，方便 import src.*
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import csv
import time
import argparse
import math


import numpy as np
import torch
import torch.nn.functional as F

from src.utils import make_environment, set_seed
from src.agents import PPOTimeTrialAgent

DEBUG_MODE = False


def ppo_update(
    agent,
    optimizer,
    obs_batch,
    actions_batch,      # ★ 现在是 float, shape (N, action_dim) = raw_action
    old_logp_batch,
    returns_batch,
    advantages_batch,
    clip_ratio=0.1,
    vf_coef=0.25,
    ent_coef=0.01,
    epochs=2,
    batch_size=256,
    target_kl=0.01,
    clip_vf=0.5,
    adv_clip=2.0,
):
    agent.train()
    device = obs_batch.device
    n_steps = obs_batch.size(0)

    # ---------- 1. Advantage 归一化 + 裁剪 ----------
    advantages_norm = (advantages_batch - advantages_batch.mean()) / (
        advantages_batch.std() + 1e-8
    )
    advantages_norm = torch.clamp(advantages_norm, -adv_clip, adv_clip)

    
    with torch.no_grad():
        # ★ 连续动作：forward 返回 mu, log_std, value
        _, _, old_values_all = agent.forward(obs_batch)
        old_values_all = old_values_all.detach()

    last_pg, last_v, last_ent = 0.0, 0.0, 0.0
    early_stop = False

    for epoch in range(epochs):
        idx = torch.randperm(n_steps, device=device)
        for start in range(0, n_steps, batch_size):
            mb_idx = idx[start : start + batch_size]

            mb_obs        = obs_batch[mb_idx]
            mb_actions    = actions_batch[mb_idx]      # (B, action_dim)
            mb_old_logp   = old_logp_batch[mb_idx]
            mb_returns    = returns_batch[mb_idx]
            mb_advantages = advantages_norm[mb_idx]
            mb_old_values = old_values_all[mb_idx]

            # ---------- 2. 前向：新策略 / 新 value ----------
            mu, log_std, values = agent.forward(mb_obs)
            std = log_std.exp()
            values = values  # (B,)

            dist = torch.distributions.Normal(mu, std)
            # ★ 连续动作：每维 log_prob 相加
            logp = dist.log_prob(mb_actions).sum(dim=-1)

            # ---------- 3. KL 监控 ----------
            approx_kl = (mb_old_logp - logp).mean().item()
            if target_kl is not None and approx_kl > 1.5 * target_kl:
                print(f"[INFO] Early stop PPO epoch due to KL: {approx_kl:.4f}")
                early_stop = True
                break

            # ---------- 4. ratio + clip ----------
            log_ratio = logp - mb_old_logp
            log_ratio = torch.clamp(log_ratio, -10.0, 10.0)
            ratio = torch.exp(log_ratio)

            clipped_ratio = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio)
            surr1 = ratio * mb_advantages
            surr2 = clipped_ratio * mb_advantages
            pg_loss = -torch.min(surr1, surr2).mean()

            # ---------- 5. value function clipping ----------
            v_pred = values
            v_clipped = mb_old_values + torch.clamp(
                v_pred - mb_old_values, -clip_vf, clip_vf
            )

            v_loss_unclipped = F.mse_loss(v_pred, mb_returns)
            v_loss_clipped   = F.mse_loss(v_clipped, mb_returns)
            v_loss = torch.max(v_loss_unclipped, v_loss_clipped)

            # ---------- 6. entropy ----------
            # ★ 连续动作：每维 entropy 相加再平均
            entropy = dist.entropy().sum(dim=-1).mean()

            # ---------- 7. 总 loss ----------
            loss = pg_loss + vf_coef * v_loss - ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()

            # ---------- 8. grad norm clipping ----------
            if hasattr(agent, "actor_parameters") and hasattr(agent, "critic_parameters"):
                torch.nn.utils.clip_grad_norm_(agent.actor_parameters(), 0.25)
                torch.nn.utils.clip_grad_norm_(agent.critic_parameters(), 0.5)
            else:
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)

            optimizer.step()

            last_pg  = pg_loss.item()
            last_v   = v_loss.item()
            last_ent = entropy.item()

        if early_stop:
            break

    return last_pg, last_v, last_ent






def train_head_to_bot(
    env_name="deepracer-v0",
    total_timesteps=100000,
    rollout_steps=2048,
    model_path="logs/ppo_head_to_bot_multitrack_best.pt",
    log_dir="logs/ppo_head_to_bot_multitrack",
    device="cpu",
):
    """
    单赛道 Time-Trial 训练：
    - PPO + GAE(λ)
    - KL early stop
    - 训练过程的 abort 条件（entropy / mean_reward / param_change_norm）
    """
    os.makedirs(log_dir, exist_ok=True)

    device = torch.device(device)
    set_seed(42)

    # CSV 日志文件（保持原 9 列，不额外加 progress，避免出错）
    csv_path = os.path.join(log_dir, "training_log.csv")
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "global_step",
                    "mean_reward_in_rollout",
                    "pg_loss",
                    "v_loss",
                    "entropy",
                    "elapsed_minutes",
                    "episodes_finished_in_rollout",
                    "mean_episode_length_in_rollout",
                    "max_episode_progress_in_rollout",  
                    "param_change_norm",
                ]
            )

    env = make_environment(env_name)
    obs_shape = env.observation_space.shape
    assert len(obs_shape) == 1, f"Expected flat obs, got shape={obs_shape}"
    obs_dim = obs_shape[0]

    # ★ 连续动作空间：Box(low, high, shape=(2,))
    from gymnasium.spaces import Box  # 如果项目里已经有就不用再 import

    assert isinstance(env.action_space, Box), f"Expected continuous Box, got {env.action_space}"
    action_shape = env.action_space.shape
    assert len(action_shape) == 1, f"Expected 1D action space, got shape={action_shape}"
    action_dim = action_shape[0]

    action_low = env.action_space.low
    action_high = env.action_space.high

    agent = PPOTimeTrialAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        action_low=action_low,
        action_high=action_high,
        device=device,
    )

    # --------- 初始化 / Resume 策略 ----------
    # 1) 当前任务自己的 checkpoint（比如 ppo_obj_avoid_wide.pt）
    # 2) 如果没有，就从 Time-Trial 母模型 warm start
    # 3) 再没有，才真正从随机初始化开始

    master_ckpt = "logs/ppo_time_trial_master_HB.pt"   # 你提前 cp 好的母盘

    if os.path.exists(model_path):
        # 如果已经有 HB 自己的 ckpt，就接着训 HB
        print(f"[RESUME] Found existing HB model at {model_path}, loading to continue training...")
        state_dict = torch.load(model_path, map_location=device)
        agent.load_state_dict(state_dict)
    else:
        # 否则，第一次训练 HB，从 Time-Trial best 初始化
        if os.path.exists(init_from_tt_path):
            print(f"[INIT] No HB model found, initializing from Time-Trial policy: {init_from_tt_path}")
            state_dict = torch.load(init_from_tt_path, map_location=device)
            agent.load_state_dict(state_dict)
        else:
            print("[INIT] No HB model and no TT checkpoint found, training HB from scratch.")

        # ★ 计算总更新次数（线性学习率退火用）
    total_updates = math.ceil(total_timesteps / rollout_steps)
    update_idx = 0

    # ---------- Optimizer：先对所有参数用统一 LR，避免依赖具体 head 名字 ----------
    optimizer = torch.optim.Adam(
        [
            {
                "params": agent.parameters(),
                "lr": 2e-4,          # 可以用 3e-4（偏激进）或 3e-5（偏保守）
                "initial_lr": 2e-4,  # 供后面 LR decay 使用
            }
        ],
        eps=1e-5,
    )


    prev_params = None

    obs, _ = env.reset()
    obs = np.array(obs, dtype=np.float32)

    # ★ DEBUG 1：确认 rollout_steps / obs / action_dim
    if DEBUG_MODE:
        print("==== DEBUG ENV / AGENT INFO ====")
        print(f"[DEBUG] rollout_steps = {rollout_steps}")
        print(f"[DEBUG] obs_shape     = {obs.shape}")
        print(f"[DEBUG] action_dim    = {action_dim}")
        print(f"[DEBUG] first_obs[0:5] = {obs[:5]}")
        print("==== END DEBUG ENV / AGENT INFO ====")


    global_step = 0
    start_time = time.time()

    print(f"=== Training PPO on single track for {total_timesteps} steps ===")

    # ★ 记录历史最好的“稳定性得分”
    best_score = -1.0               # 综合分数：越大越好
    best_max_ep_prog = 0.0          # 仅用于 log 和 rollback 判断
    best_frac_complete = 0.0        # 用于打印
    best_mean_ep_prog = 0.0         # 用于打印

    # 默认 best 模型路径：在原来名字后面加 _best
    base, ext = os.path.splitext(model_path)
    best_model_path = base + "_best" + ext

    # Entropy 自适应
    ent_coef = 0.1
    target_entropy = 0.7 * math.log(action_dim + 1e-8)

    # GAE 配置
    gamma = 0.99
    gae_lambda = 0.95

    # abort 阈值
    MIN_ENTROPY = 0.05
    MIN_PARAM_CHANGE = 1e-6
    MIN_MEAN_REWARD = 1.0

    while global_step < total_timesteps:
        obs_buffer = []
        actions_buffer = []
        logp_buffer = []
        rewards_buffer = []
        dones_buffer = []
        values_buffer = []

        episode_lengths = []
        episode_final_progress = []   # ★ 记录每一局 progress
        current_ep_len = 0

        # ---------- Rollout ----------
        for _ in range(rollout_steps):
            with torch.no_grad():
                obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device)
                action_env, action_raw, logp, value = agent.act(obs_tensor.unsqueeze(0))

            # ★ env 用 clamped action_env
            next_obs, reward, terminated, truncated, info = env.step(
                action_env.cpu().numpy()[0]  # shape (action_dim,)
            )
            done = terminated or truncated

            obs_buffer.append(obs_tensor)
            # ★ 存 raw_action，和 logp 对应
            actions_buffer.append(action_raw.squeeze(0).detach())
            logp_buffer.append(logp.squeeze(0).detach())
            values_buffer.append(value.squeeze(0).detach())


            # ★ 建议加一层 clip 再缩放，避免极端值
            r = float(reward)
            r_clipped = max(min(r, 5.0), -5.0)   # 限制在 [-5, 5]

            # 再做一个保守一点的 scale
            scaled_reward = r_clipped / 5.0          # 现在 scaled ∈ [-1, 1]

            rewards_buffer.append(scaled_reward)
            dones_buffer.append(done)

            # ★ DEBUG 2：查看奖励缩放效果
            if DEBUG_MODE and global_step in (0, 1000):
                print(f"[DEBUG] step={global_step}, raw_reward={r:.3f}, "
                    f"clipped={r_clipped:.3f}, scaled={scaled_reward:.3f}")


            current_ep_len += 1

            obs = np.array(next_obs, dtype=np.float32)
            global_step += 1

            if done:
                episode_lengths.append(current_ep_len)

                # ★ 改这里：从 info["reward_params"]["progress"] 取进度
                ep_prog = 0.0
                if isinstance(info, dict):
                    rp = info.get("reward_params", {})
                    if isinstance(rp, dict):
                        ep_prog = float(rp.get("progress", 0.0))
                episode_final_progress.append(ep_prog)

                # 
                # print("[DEBUG] info at episode end:", info)

                current_ep_len = 0
                obs, _ = env.reset()
                obs = np.array(obs, dtype=np.float32)

            if global_step >= total_timesteps:
                break

        if current_ep_len > 0 and len(episode_lengths) == 0:
            episode_lengths.append(current_ep_len)

        # ---------- GAE(λ) ----------
        with torch.no_grad():
            last_value = agent.get_value(
                torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            ).item()

        values_list = [v.item() for v in values_buffer]

        advantages = []
        returns = []
        gae = 0.0
        next_value = last_value

        for t in reversed(range(len(rewards_buffer))):
            r_t = rewards_buffer[t]
            v_t = values_list[t]
            done_t = dones_buffer[t]

            mask = 0.0 if done_t else 1.0
            delta = r_t + gamma * next_value * mask - v_t
            gae = delta + gamma * gae_lambda * mask * gae

            adv_t = gae
            ret_t = adv_t + v_t

            advantages.insert(0, adv_t)
            returns.insert(0, ret_t)

            next_value = v_t

        returns_t = torch.tensor(returns, dtype=torch.float32, device=device)
        advantages_t = torch.tensor(advantages, dtype=torch.float32, device=device)
        obs_batch = torch.stack(obs_buffer).to(device)
        actions_batch = torch.stack(actions_buffer).to(device)
        old_logp_batch = torch.stack(logp_buffer).to(device)

        # ---------- DEBUG 4：检查 returns / values / advantages 规模 ----------
        if DEBUG_MODE:
            print("==== DEBUG GAE / RETURNS ====")
            print(
                f"[DEBUG] returns_t min/max = "
                f"{returns_t.min().item():.3f} / {returns_t.max().item():.3f}"
            )
            print(
                f"[DEBUG] advantages_t min/max = "
                f"{advantages_t.min().item():.3f} / {advantages_t.max().item():.3f}"
            )
            # values_list 是普通 python list
            v_min = min(values_list) if len(values_list) > 0 else 0.0
            v_max = max(values_list) if len(values_list) > 0 else 0.0
            print(f"[DEBUG] values (list) min/max = {v_min:.3f} / {v_max:.3f}")
            print("==== END DEBUG GAE / RETURNS ====")


        # ---------- PPO 更新 ----------
        pg_loss, v_loss, entropy = ppo_update(
            agent,
            optimizer,
            obs_batch,
            actions_batch,
            old_logp_batch,
            returns_t,
            advantages_t,
            clip_ratio = 0.2,      # 放宽到论文常见值
            vf_coef    = 0.5,      # critic 权重大一点
            ent_coef   = 0.01,     # 先保持 0.01，足够了
            epochs     = 4,        # 每个 batch 反复训练几轮
            target_kl  = 0.03,     # 放宽，不要 0.01 那么紧
            clip_vf    = 0.5,
            adv_clip   = 2.0,
            batch_size = 256,
        )


        # ---------- 学习率线性退火 ----------
        update_idx += 1
        frac = 1.0 - update_idx / total_updates   # 1 → 0
        frac = max(frac, 0.0)                     # 防止负数
        for g in optimizer.param_groups:
            g["lr"] = g["initial_lr"] * frac

        #  确认是不是“梯度太小”的问题
        with torch.no_grad():
            print(
                "[DEBUG] log_std =", agent.log_std.cpu().numpy(),
                "std =", agent.log_std.exp().cpu().numpy()
            )


        # ---------- 参数检查 ----------
        with torch.no_grad():
            for name, p in agent.named_parameters():
                if torch.isnan(p).any() or torch.isinf(p).any():
                    print(f"[WARN] NaN/Inf detected in param: {name}")
                    break

        param_change_norm = float("nan")
        with torch.no_grad():
            if prev_params is None:
                prev_params = [p.detach().clone() for p in agent.parameters()]
            else:
                sq_sum = 0.0
                for p, p_old in zip(agent.parameters(), prev_params):
                    diff = p - p_old
                    diff = torch.nan_to_num(diff, nan=0.0, posinf=0.0, neginf=0.0)
                    sq_sum += (diff ** 2).sum().item()
                param_change_norm = sq_sum ** 0.5
                prev_params = [p.detach().clone() for p in agent.parameters()]

        elapsed = (time.time() - start_time) / 60
        mean_reward = float(np.mean(rewards_buffer)) if rewards_buffer else 0.0
        mean_ep_len = float(np.mean(episode_lengths)) if episode_lengths else 0.0

        # ★ 新：统计每局 progress & 完成比例
        mean_ep_prog = (
            float(np.mean(episode_final_progress))
            if episode_final_progress else 0.0
        )
        max_ep_prog = (
            float(np.max(episode_final_progress)) if len(episode_final_progress) > 0 else 0.0
        )
        frac_complete = (
            float(np.mean([1.0 if p >= 99.9 else 0.0 for p in episode_final_progress]))
            if episode_final_progress else 0.0
        )

        if np.isnan(param_change_norm):
            pcn_str = "N/A"
        else:
            pcn_str = f"{param_change_norm:.4e}"


        # ---------- 更新 best checkpoint（考虑稳定性） ----------
        # 综合得分：优先成功率，其次平均进度
        score = frac_complete * 100.0 + mean_ep_prog

        # 如果当前得分更好（或者相同得分但 max_ep_prog 更高），就更新 best
        if (score > best_score) or (
            score == best_score and max_ep_prog > best_max_ep_prog
        ):
            best_score = score
            best_max_ep_prog = max_ep_prog
            best_frac_complete = frac_complete
            best_mean_ep_prog = mean_ep_prog

            torch.save(agent.state_dict(), best_model_path)
            print(
                f"[BEST] New best score={best_score:.1f} "
                f"(frac_complete={best_frac_complete:.2f}, "
                f"mean_ep_prog={best_mean_ep_prog:.1f}, "
                f"max_ep_prog={best_max_ep_prog:.1f}) "
                f"at step {global_step}, saved to {best_model_path}"
            )


        # 如果当前 score 比历史 best 差太多，就回滚
        # if best_score > 0 and (best_score - score) > 30.0:  # 30 是一个经验阈值，可以再调
        #     print(
        #         f"[ROLLBACK] score dropped from best={best_score:.1f} "
        #         f"to current={score:.1f} at step {global_step}, "
        #         f"reloading best checkpoint from {best_model_path}"
        #     )
        #     state_dict = torch.load(best_model_path, map_location=device)
        #     agent.load_state_dict(state_dict)




        print(
            f"param_change_norm={pcn_str}\n"
            f"[step {global_step}] "
            f"mean_reward={mean_reward:.3f}, "
            f"pg_loss={pg_loss:.4f}, v_loss={v_loss:.2f}, entropy={entropy:.2f}, "
            f"mean_ep_prog={mean_ep_prog:.1f}, max_ep_prog={max_ep_prog:.1f}, "
            f"frac_complete={frac_complete:.2f}, "
            f"episodes={len(episode_lengths)}, mean_ep_len={mean_ep_len:.1f}, "
            f"elapsed={elapsed:.1f} min"
        )

        # 写 CSV（保持原格式，不加新列）
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    global_step,
                    mean_reward,
                    pg_loss,
                    v_loss,
                    entropy,
                    elapsed,
                    len(episode_lengths),
                    mean_ep_len,
                    max_ep_prog,
                    param_change_norm,
                ]
            )

        # ---------- Abort 条件 ----------
        early_abort = False

        if entropy < MIN_ENTROPY and global_step > rollout_steps:
            print(
                f"[ABORT] Entropy too low ({entropy:.3f}) at step {global_step}, "
                "possible policy collapse."
            )
            early_abort = True

        if (
            (not np.isnan(param_change_norm))
            and param_change_norm < MIN_PARAM_CHANGE
            and global_step > 3 * rollout_steps
        ):
            print(
                f"[ABORT] param_change_norm too small ({param_change_norm:.3e}) "
                f"at step {global_step}, training may be stuck."
            )
            early_abort = True

        # if (
        #     mean_reward < MIN_MEAN_REWARD
        #     and global_step > 3 * rollout_steps
        # ):
        #     print(
        #         f"[ABORT] mean_reward collapsed ({mean_reward:.3f}) "
        #         f"at step {global_step}, stop for inspection."
        #     )
        #     early_abort = True

        if early_abort:
            break

    torch.save(agent.state_dict(), model_path)
    env.close()
    print(f"\n=== Saved PPO agent to {model_path} ===")
    print(f"Best checkpoint (by max_ep_prog) is at {best_model_path}, best_max_ep_prog={best_max_ep_prog:.1f}")
    print(f"Training log saved to {csv_path}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-timesteps", type=int, default=100000)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--model-path", type=str, default="logs/ppo_head_to_bot_multitrack_best.pt")
    parser.add_argument("--log-dir", type=str, default="logs/ppo_head_to_bot_multitrack")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    train_head_to_bot(
        total_timesteps=args.total_timesteps,
        rollout_steps=args.rollout_steps,
        model_path=args.model_path,
        log_dir=args.log_dir,
        device=args.device,
    )