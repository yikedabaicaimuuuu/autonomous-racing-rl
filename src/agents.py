import abc
import torch
import torch.nn as nn
import torch.nn.functional as F

from .transforms import (
    EncodeObservation,
    CAMERA_LATENT_DIMENSION,
    LIDAR_LATENT_DIMENSION,
    initialize,
    activation,
)

try:
    from train_time_trial_single import DEBUG_MODE
except:
    DEBUG_MODE = False

class Agent(nn.Module, abc.ABC):
    """Base Agent interface."""
    def __init__(self, name: str):
        super().__init__()
        self.name = name

    @abc.abstractmethod
    def get_action(self, x):
        raise NotImplementedError


class RandomAgent(Agent):
    """
    A random agent for demonstrating usage of the environment.
    """

    def __init__(self, environment, name: str = "random"):
        super().__init__(name=name)
        self.action_space = environment.action_space

    def get_action(self, x):
        return self.action_space.sample()


class MyFancyAgent(Agent):
    """
    A simple policy+value agent that:
      - takes obs dict from env: {"STEREO_CAMERAS", "LIDAR"}
      - flattens LiDAR + camera
      - uses EncodeObservation to get latent features
      - outputs:
          logits: (batch, action_dim)
          value:  (batch,)
    NOTE: 这个 agent 主要用于示例，不参与当前 PPO 训练。
    """

    def __init__(self, action_dim: int, device: str = "cpu", name: str = "my_fancy_agent"):
        super().__init__(name=name)
        self.device = torch.device(device)

        # encoder: from src.transforms
        self.encoder = EncodeObservation().to(self.device)

        latent_dim = CAMERA_LATENT_DIMENSION + LIDAR_LATENT_DIMENSION

        # policy head
        self.policy_head = nn.Sequential(
            initialize(nn.Linear(latent_dim, 64)),
            activation(),
            initialize(nn.Linear(64, action_dim)),
        )

        # value head
        self.value_head = nn.Sequential(
            initialize(nn.Linear(latent_dim, 64)),
            activation(),
            initialize(nn.Linear(64, 1)),
        )

        self.to(self.device)

    def encode_obs_dict(self, obs_dict):
        """
        obs_dict:
          - "STEREO_CAMERAS": np.array / tensor, shape (2,120,160) or (B,2,120,160)
          - "LIDAR":          np.array / tensor, shape (64,) or (B,64)
        返回: latent 特征，shape (B, latent_dim)
        """
        stereo = obs_dict["STEREO_CAMERAS"]
        lidar = obs_dict["LIDAR"]

        stereo = torch.as_tensor(stereo, dtype=torch.float32, device=self.device)
        lidar = torch.as_tensor(lidar, dtype=torch.float32, device=self.device)

        # 加 batch 维
        if stereo.dim() == 3:
            # (2,120,160) -> (1,2,120,160)
            stereo = stereo.unsqueeze(0)
        if lidar.dim() == 1:
            # (64,) -> (1,64)
            lidar = lidar.unsqueeze(0)

        # flatten: LiDAR 在前，camera 在后，对应 UnflattenObservation 的写法
        lidar_flat = lidar.reshape(lidar.shape[0], -1)     # (B, 64)
        stereo_flat = stereo.reshape(stereo.shape[0], -1)  # (B, 38400)
        flat = torch.cat([lidar_flat, stereo_flat], dim=-1)  # (B, 38464)

        latent = self.encoder(flat)  # (B, CAMERA_LATENT + LIDAR_LATENT)
        return latent

    def forward(self, obs_dict):
        """
        obs_dict: 字典形式的观测
        返回:
        - logits: (B, action_dim)
        - value:  (B,)
        """
        latent = self.encode_obs_dict(obs_dict)

        # 1. 先算 raw logits / value
        logits = self.policy_head(latent)              # (B, action_dim)

        # 温度缩放：降低 logits 的“锐度”，避免 softmax 太极端
        temperature = 2.0
        logits = logits / temperature

        value = self.value_head(latent).squeeze(-1)    # (B,)

        # 2. NaN/Inf 防御
        logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
        value  = torch.nan_to_num(value,  nan=0.0, posinf=0.0,  neginf=0.0)

        # 3. 再做一次安全 clamp（范围稍微收窄一点）
        logits = torch.clamp(logits, -10.0, 10.0)
        # value = torch.clamp(value, -200.0, 200.0)

        return logits, value


    @torch.no_grad()
    def get_action(self, obs_dict, deterministic: bool = False):
        """
        obs_dict: 原始 dict 观测
        deterministic: True -> argmax, False -> 采样
        返回：int action（适用于 Discrete action space）
        """
        logits, _ = self.forward(obs_dict)

        if logits.dim() == 1:
            logits = logits.unsqueeze(0)

        if deterministic:
            action_idx = torch.argmax(logits, dim=-1).item()
        else:
            dist = torch.distributions.Categorical(logits=logits)
            action_idx = dist.sample().item()

        return action_idx


# class PPOTimeTrialAgent(Agent):
#     """
#     PPO-style agent for Time-Trial using flattened observations.

#     Pipeline:
#     - Input: flattened observation vector from utils.make_environment
#              （FlattenObservation(env) 之后的 obs）
#     - EncodeObservation: unflattens into (camera, lidar) and runs CNN encoders
#     - Shared MLP → policy logits + value
#     """

#     def __init__(
#         self,
#         obs_dim: int,
#         action_dim: int,
#         device: str = "cpu",
#         name: str = "ppo_time_trial_agent",
#     ):
#         super().__init__(name=name)
#         self.device = torch.device(device)

#         # CNN encoder: expects flattened observation
#         self.encoder = EncodeObservation().to(self.device)


#         latent_dim = CAMERA_LATENT_DIMENSION + LIDAR_LATENT_DIMENSION

#         # # shared torso
#         # self.torso = nn.Sequential(
#         #     initialize(nn.Linear(latent_dim, 128)),
#         #     activation(),
#         #     initialize(nn.Linear(128, 128)),
#         #     activation(),
#         # )

#         # # policy head
#         # self.policy_head = initialize(nn.Linear(128, action_dim))

#         # # value head
#         # self.value_head = initialize(nn.Linear(128, 1))

#         # actor torso
#         self.actor_torso = nn.Sequential(
#             initialize(nn.Linear(latent_dim, 128)),
#             activation(),
#             initialize(nn.Linear(128, 128)),
#             activation(),
#         )
#         self.policy_head = initialize(nn.Linear(128, action_dim))

#         # critic torso
#         self.critic_torso = nn.Sequential(
#             initialize(nn.Linear(latent_dim, 128)),
#             activation(),
#             initialize(nn.Linear(128, 128)),
#             activation(),
#         )
#         self.value_head = initialize(nn.Linear(128, 1))

#         self.to(self.device)

#     def encode_obs(self, x):
#         """
#         x: np.ndarray or torch.Tensor of shape (obs_dim,) or (B, obs_dim)
#         returns: latent features of shape (B, latent_dim)
#         """
#         if not isinstance(x, torch.Tensor):
#             x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
#         else:
#             x = x.to(self.device)

#         if x.dim() == 1:
#             x = x.unsqueeze(0)  # (1, obs_dim)

#         # EncodeObservation: unflatten + CNNs → latent
#         latent = self.encoder(x)  # (B, latent_dim)
#         return latent

#     def forward(self, x):
#         """
#         x: flattened observation (or batch)
#         Returns:
#           logits: (B, action_dim) for categorical policy
#           value:  (B,) state-value
#         """
#         # #shared
#         # latent = self.encode_obs(x)
#         # h = self.torso(latent)
#         # logits = self.policy_head(h)
#         # value = self.value_head(h).squeeze(-1)

#         latent = self.encode_obs(x)

#         # actor 分支
#         h_pi = self.actor_torso(latent)
#         logits = self.policy_head(h_pi)

#         # critic 分支
#         h_v = self.critic_torso(latent)
#         value = self.value_head(h_v).squeeze(-1)

        

#         # ---------- 4. NaN/Inf 防御 ----------
#         # logits：限制到 [-20, 20] 这个级别（softmax 还算安全）
#         logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
#         # value：出现 Inf / NaN 的时候，先拉回 0，后面由 loss 慢慢修
#         value  = torch.nan_to_num(value,  nan=0.0, posinf=0.0,  neginf=0.0)

#         # 再做一次安全 clamp（logits 收窄一点，value 先不强行夹死到 ±200）
#         logits = torch.clamp(logits, -10.0, 10.0)
#         # 如果发现 value 还经常爆到特别大，可以再加一行温和的：
#         # value = torch.clamp(value, -200.0, 200.0)

#         # ---------- 5. DEBUG：只打印一次输出范围 ----------
#         if DEBUG_MODE and not hasattr(self, "_debug_head_printed"):
#             print("==== DEBUG AGENT HEAD OUTPUT ====")
#             print(
#                 f"[DEBUG] logits min/max = "
#                 f"{logits.min().item():.3f} / {logits.max().item():.3f}"
#             )
#             print(
#                 f"[DEBUG] value  min/max = "
#                 f"{value.min().item():.3f} / {value.max().item():.3f}"
#             )
#             self._debug_head_printed = True
#             print("==== END DEBUG AGENT HEAD OUTPUT ====")

#         return logits, value

#     @torch.no_grad()
#     def get_action(self, x, deterministic: bool = False):
#         """
#         x: observation (np or tensor), shape (obs_dim,) or (B, obs_dim)
#         这里直接调用 forward(x)，避免再次错误 encode。

#         返回：
#           - torch.Tensor action（标量），方便 evaluate 里的逻辑
#         """
#         logits, _ = self.forward(x)

#         if logits.dim() == 1:
#             logits = logits.unsqueeze(0)

#         if deterministic:
#             action = torch.argmax(logits, dim=-1)
#         else:
#             dist = torch.distributions.Categorical(logits=logits)
#             action = dist.sample()

#         return action  # tensor, shape (1,) 或 batch

#     @torch.no_grad()
#     def get_value(self, x):
#         _, value = self.forward(x)
#         return value

#     # 可选：方便以后单独裁剪 actor / critic 梯度
#     # def actor_parameters(self):
#     #     return list(self.torso.parameters()) + list(self.policy_head.parameters())

#     # def critic_parameters(self):
#     #     return self.value_head.parameters()
#     def actor_parameters(self):
#         return list(self.actor_torso.parameters()) + list(self.policy_head.parameters())

#     def critic_parameters(self):
#         return list(self.critic_torso.parameters()) + list(self.value_head.parameters())

class PPOTimeTrialAgent(Agent):
    """
    连续动作空间版本：
    - action = [steering, speed] (2 维)
    - policy: 高斯分布 N(mu, sigma)，每维一个
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        action_low,
        action_high,
        device: str = "cpu",
        name: str = "ppo_time_trial_agent_continuous",
    ):
        super().__init__(name=name)
        self.device = torch.device(device)

        # ★ 把动作范围存起来，用来 clamp
        self.action_dim = action_dim
        self.action_low = torch.as_tensor(
            action_low, dtype=torch.float32, device=self.device
        )
        self.action_high = torch.as_tensor(
            action_high, dtype=torch.float32, device=self.device
        )

        # CNN encoder: expects flattened observation
        self.encoder = EncodeObservation().to(self.device)

        latent_dim = CAMERA_LATENT_DIMENSION + LIDAR_LATENT_DIMENSION

        # ★ actor / critic 分支 torso 分离
        self.actor_torso = nn.Sequential(
            initialize(nn.Linear(latent_dim, 128)),
            activation(),
            initialize(nn.Linear(128, 128)),
            activation(),
        )

        self.critic_torso = nn.Sequential(
            initialize(nn.Linear(latent_dim, 128)),
            activation(),
            initialize(nn.Linear(128, 128)),
            activation(),
        )

        # ★ policy head 输出均值 mu (B, action_dim)
        self.mu_head = initialize(nn.Linear(128, action_dim))
        # ★ log_std 是可学习参数（每一维一个）
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        # value head
        self.value_head = initialize(nn.Linear(128, 1))

        self.to(self.device)

    def encode_obs(self, x):
        """
        x: np.ndarray or torch.Tensor of shape (obs_dim,) or (B, obs_dim)
        returns: latent features of shape (B, latent_dim)
        """
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        else:
            x = x.to(self.device)

        if x.dim() == 1:
            x = x.unsqueeze(0)  # (1, obs_dim)

        latent = self.encoder(x)  # (B, latent_dim)
        return latent

    def forward(self, x):
        """
        x: flattened observation (or batch)
        Returns:
          mu:       (B, action_dim)   — 高斯均值
          log_std:  (B, action_dim)   — 对数标准差（broadcast 后）
          value:    (B,)              — 状态价值
        """
        latent = self.encode_obs(x)

        # actor 分支
        h_pi = self.actor_torso(latent)
        mu = self.mu_head(h_pi)

        # critic 分支
        h_v = self.critic_torso(latent)
        value = self.value_head(h_v).squeeze(-1)

        # log_std 展开成和 mu 一样的 shape
        log_std = self.log_std.expand_as(mu)

        # ★ 防御性数值处理
        mu = torch.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        log_std = torch.nan_to_num(log_std, nan=0.0, posinf=0.0, neginf=0.0)

        # 稍微 clamp 一下（避免 sigma 过大过小）
        mu = torch.clamp(mu, -5.0, 5.0)
        log_std = torch.clamp(log_std, -5.0, 2.0)

        return mu, log_std, value

    def _clamp_action(self, raw_action):
        """
        raw_action: (B, action_dim)
        简单 clamp 到 env 的 action_low / action_high。
        """
        return torch.max(
            torch.min(raw_action, self.action_high),
            self.action_low,
        )

    @torch.no_grad()
    def act(self, x, deterministic: bool = False):
        """
        用于 rollout：
        输入 obs，返回：
          - action_env: 送进 env.step() 的动作 (B, action_dim)
          - action_raw: PPO 里算 log_prob / ratio 用的“原始动作” (B, action_dim)
          - logp:       对应 action_raw 的 log_prob (B,)
          - value:      状态价值 (B,)
        """
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        else:
            x = x.to(self.device)

        if x.dim() == 1:
            x = x.unsqueeze(0)  # (1, obs_dim)

        mu, log_std, value = self.forward(x)
        std = log_std.exp()

        dist = torch.distributions.Normal(mu, std)

        if deterministic:
            raw_action = mu
        else:
            # 使用 rsample 以支持 reparameterization
            raw_action = dist.rsample()

        # env 用 clamped action
        action_env = self._clamp_action(raw_action)

        # 连续动作：对每一维的 log_prob 求和
        logp = dist.log_prob(raw_action).sum(dim=-1)

        return action_env, raw_action, logp, value

    @torch.no_grad()
    def get_action(self, x, deterministic: bool = False):
        """
        eval 用：只返回给 env 的动作 (action_env)
        """
        action_env, _, _, _ = self.act(x, deterministic=deterministic)
        if action_env.dim() == 2 and action_env.size(0) == 1:
            return action_env[0]
        return action_env

    @torch.no_grad()
    def get_value(self, x):
        _, _, value = self.forward(x)
        return value

    # 方便 PPO 裁剪不同分支的梯度
    def actor_parameters(self):
        return list(self.actor_torso.parameters()) + list(self.mu_head.parameters()) + [self.log_std]

    def critic_parameters(self):
        return list(self.critic_torso.parameters()) + list(self.value_head.parameters())
