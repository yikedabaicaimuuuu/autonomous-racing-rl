import torch
import numpy as np
from math import prod
import torch.nn as nn
from deepracer_gym.envs.utils import (
    # un-flattened observation shapes
    LIDAR_SHAPE,
    STEREO_CAMERA_SHAPE,
    FRONT_FACING_CAMERA_SHAPE
)

DEBUG_MODE = False

# pre-processing parameters
LIDAR_RANGE_MAX: float=1.00
LIDAR_RANGE_MIN: float=0.15
CAMERA_MAX_MEASUREMENT: int=255

# encoder params
HIDDEN_CHANNELS: int=16
LIDAR_LATENT_DIMENSION: int=32
CAMERA_LATENT_DIMENSION: int=96

# flattened observation shapes
LIDAR_FLATTEN_SHAPE: int=prod(LIDAR_SHAPE)
STEREO_FLATTEN_CAMERA_SHAPE: int=prod(STEREO_CAMERA_SHAPE)
FRONT_FLATTEN_FACING_CAMERA_SHAPE: int=prod(FRONT_FACING_CAMERA_SHAPE)


def initialize(layer, bias_const=0.01, std=np.sqrt(2)):
    '''Example NN weight initializaiton strategy.'''
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def activation():
    '''Example NN activation function.'''
    return nn.LeakyReLU()


class CNN(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            hidden_channels: int=HIDDEN_CHANNELS,
            one_dimensional: bool=False
        ):
        super().__init__()
        conv = nn.Conv1d if one_dimensional else nn.Conv2d
        self.network = nn.Sequential(
            initialize(conv(
                in_channels, hidden_channels, kernel_size=4, stride=2,
            )),
            activation(),
            initialize(conv(
                hidden_channels, out_channels, kernel_size=4, stride=2
            )),
            activation(),
        )

    def forward(self, x):
        return self.network(x)


class PreprocessLiDAR(nn.Module):
    """
    LiDAR 预处理：
    - 替换 NaN / Inf
    - 截断到 [LIDAR_RANGE_MIN, LIDAR_RANGE_MAX]
    - 归一化到 [0, 1]
    """
    def forward(self, x):
        # 确保 float
        x = x.float()

        # 替换 NaN / Inf
        x = torch.nan_to_num(
            x,
            nan=LIDAR_RANGE_MAX,
            posinf=LIDAR_RANGE_MAX,
            neginf=LIDAR_RANGE_MIN,
        )

        # 截断到合理范围
        x = torch.clamp(x, min=LIDAR_RANGE_MIN, max=LIDAR_RANGE_MAX)

        # 归一化到 [0, 1]
        x = (x - LIDAR_RANGE_MIN) / (LIDAR_RANGE_MAX - LIDAR_RANGE_MIN + 1e-8)

        return x


class PreprocessCamera(nn.Module):
    """
    相机预处理：
    - 转 float
    - 清理 NaN / Inf
    - 截断到 [0, 255]
    - 除以 255 → [0,1]
    """
    def forward(self, x):
        x = x.to(torch.float32)

        # 清理异常值
        x = torch.nan_to_num(
            x,
            nan=0.0,
            posinf=CAMERA_MAX_MEASUREMENT,
            neginf=0.0,
        )

        # 限制范围
        x = torch.clamp(x, 0.0, CAMERA_MAX_MEASUREMENT)

        # 归一化
        x = x / CAMERA_MAX_MEASUREMENT

        return x


class PreprocessStereoCameras(PreprocessCamera):
    """boiler-plate, in case customisation is required"""


class PreprocessFrontFacingCamera(PreprocessCamera):
    """boiler-plate, in case customisation is required"""



class EncodeStereoCameras(nn.Module):
    '''
    example CNN encoder for Stereo Camera observations.
    '''
    def __init__(self, latent_dim=CAMERA_LATENT_DIMENSION):
        super().__init__()
        self.image_encoder = nn.Sequential(
            PreprocessStereoCameras(),
            CNN(
                in_channels=1,
                out_channels=HIDDEN_CHANNELS//2
            )
        )
        self.stereo_encoder = nn.Sequential(
            CNN(
                in_channels=HIDDEN_CHANNELS,
                out_channels=4*HIDDEN_CHANNELS # 64
            ),
        )
        self.output_layer = nn.Sequential(
            nn.Flatten(),
            initialize(
                nn.Linear(
                    10*16*HIDDEN_CHANNELS,     # 2560
                    latent_dim,
                )
            ),
            activation(),
        )

    
    def forward(self, x):
        left = x[:, 0:1, :, :]
        right = x[:, 1:2, :, :]
        left_encoded = self.image_encoder(left)
        right_encoded = self.image_encoder(right)

        stereo = torch.cat(
            (left_encoded, right_encoded), 1
        )
        stereo_encoded = self.stereo_encoder(
            stereo
        )

        return self.output_layer(
            stereo_encoded
        )


class EncodeFrontFacingCamera(nn.Module):
    '''
    example CNN encoder for Front Facing Camera observations.
    '''
    def __init__(self, latent_dim=CAMERA_LATENT_DIMENSION):
        super().__init__()
        self.image_encoder = nn.Sequential(
            PreprocessFrontFacingCamera(),
            CNN(
                in_channels=3,
                out_channels=HIDDEN_CHANNELS
            ),
            CNN(
                in_channels=HIDDEN_CHANNELS,
                out_channels=HIDDEN_CHANNELS
            )
        )
        self.output_layer = nn.Sequential(
            nn.Flatten(),
            initialize(
                nn.Linear(
                    10*16*HIDDEN_CHANNELS,     # 2560
                    latent_dim,
                )
            ),
            activation(),
        )
    
    def forward(self, x):
        image_encoded = self.image_encoder(x)

        return self.output_layer(
            image_encoded
        )


class EncodeLiDAR(nn.Module):
    '''
    example CNN encoder for LiDAR observations.
    '''
    def __init__(
            self,
            latent_dim=LIDAR_LATENT_DIMENSION,
        ):
        super().__init__()
        self.lidar_encoder = nn.Sequential(
            PreprocessLiDAR(),
            CNN(
                in_channels=1,
                out_channels=HIDDEN_CHANNELS,
                one_dimensional=True,
            ),
        )
        self.output_layer = nn.Sequential(
            nn.Flatten(),
            initialize(
                nn.Linear(
                    14*HIDDEN_CHANNELS,     # 2560
                    latent_dim,
                )
            ),
            activation(),
        )
    
    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)  # Add channel dim if missing
        
        lidar_encoded = self.lidar_encoder(x)
        return self.output_layer(
            lidar_encoded
        )



class UnflattenObservation(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        """
        x: (..., flat_dim)
        约定：最后一段是 LiDAR，其余是相机
        """
        # ★ 新：统一做一次基础清洗，防止 flatten 里有 NaN/Inf
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float32)
        else:
            x = x.to(torch.float32)

        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        # trailing values are LiDAR
        camera_flat = x[..., :-LIDAR_FLATTEN_SHAPE]
        lidar_flat  = x[..., -LIDAR_FLATTEN_SHAPE:]

        # reshape 回原始形状
        camera = camera_flat.view(-1, *STEREO_CAMERA_SHAPE)
        lidar  = lidar_flat.view(-1, *LIDAR_SHAPE)

        return camera, lidar


class EncodeObservation(nn.Module):
    def __init__(self):
        super().__init__()
        self.unflatten = UnflattenObservation()
        self.camera_encoder = EncodeStereoCameras()
        self.lidar_encoder = EncodeLiDAR()

    def forward(self, x):
        camera, lidar = self.unflatten(x)

        # ★ DEBUG：只打印一次 camera/lidar 的 shape & 数值范围
        if DEBUG_MODE and not getattr(self, "_debug_printed", False):
            print(f"\n==== DEBUG ENCODER SHAPES ====")
            print(f"[DEBUG] input x.shape = {x.shape}")

            print(f"[DEBUG] camera.shape = {camera.shape}")
            print(f"[DEBUG] camera min/max = {camera.min().item():.3f}/{camera.max().item():.3f}")

            print(f"[DEBUG] lidar.shape  = {lidar.shape}")
            print(f"[DEBUG] lidar min/max = {lidar.min().item():.3f}/{lidar.max().item():.3f}")

            print(f"==== END DEBUG ENCODER SHAPES ====\n")
            self._debug_printed = True

        camera_encoded = self.camera_encoder(camera)
        lidar_encoded  = self.lidar_encoder(lidar)

        latent = torch.cat((camera_encoded, lidar_encoded), dim=-1)

        latent = torch.nan_to_num(latent, nan=0.0, posinf=0.0, neginf=0.0)
        latent = torch.clamp(latent, -10.0, 10.0)

        return latent


