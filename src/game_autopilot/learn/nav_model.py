"""双视觉流 + 时序记忆 + 多标签动作策略（Dual-Stream Temporal Navigation Policy）。

结构：

    主画面 [T,3,H,W] ── CNN ── 512 ┐
    小地图 [T,3,h,w] ── CNN ── 256 ┤── 拼接 + MLP ── GRU ── 动作头 [5]
    历史动作 [T,5]   ── MLP ──  64 ┘                └── 成功头 [1]（仅训练用）

几个刻意的设计决定：

1. **两路图像不在输入端拼接。** 主画面和小地图的视觉语义、尺寸、信息价值
   都不同；拼成一张图会让同一个卷积核同时被迫理解"平台边缘"和"地图形状"。
   两路各自编码，在网络内部融合。

2. **不用 ResNet 预训练权重。** 数据是游戏截图，ImageNet 的纹理/物体先验
   帮助有限，而 3 通道 160×96 的小图上 BatchNorm 统计会很吵。用自带
   GroupNorm 的小型 CNN，训练更快也更稳。要换 ResNet-18 只需替换 encoder。

3. **动作头用逐键 sigmoid，不是 softmax。** 五个键是多标签：斜向、跑跳
   必须同时为真。softmax 会把它们压成互斥，直接丢掉斜向。

4. **成功头只在训练时用。** 它是辅助任务，让 GRU 隐状态学到"这段视觉
   上下文会不会把房间走成"，不作为推理时的控制依据。
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .act_spec import ACTION_KEYS


class NavPolicyNet:
    """延迟 import torch，保证无 torch 环境也能 import 本模块。"""

    @staticmethod
    def build(
        frame_shape: tuple[int, int, int],
        minimap_shape: tuple[int, int, int],
        action_dim: int = len(ACTION_KEYS),
        game_features: int = 512,
        map_features: int = 256,
        action_features: int = 64,
        fused_features: int = 512,
        hidden_size: int = 512,
        num_layers: int = 2,
        dropout: float = 0.15,
        map_pool: tuple[int, int] = (3, 4),
    ):
        import torch
        from torch import nn

        def to_float_chw(x, channels: int, name: str):
            """[N,H,W,C] uint8 或 float -> [N,C,H,W] float，值域 [-1,1]。

            归一化放在模型内部而不是数据侧：训练与推理必须用完全相同的
            变换，散落在两处迟早会偏斜，而偏斜不会报错，只会让模型变笨。

            显式校验最后一维是通道：录制器存 HWC，若上游传成 CHW，
            conv2d 会把它当成"160 个通道"的图像继续算下去，不报错但全错。
            """
            if x.shape[-1] != channels:
                raise ValueError(
                    f"{name} 期望 HWC 布局（最后一维={channels}），"
                    f"实际形状 {tuple(x.shape)}；录制器存的是 HWC，不要手工转置"
                )
            if x.dtype == torch.uint8:
                x = x.float().div_(127.5).sub_(1.0)
            else:
                x = x.float()
                # 已是 float 但还在 [0,255] 时也拉回 [-1,1]，避免同一份代码
                # 因为上游 dtype 不同而喂进两种量纲。
                if x.max() > 2.0:
                    x = x.div_(127.5).sub_(1.0)
            return x.permute(0, 3, 1, 2)

        class GameEncoder(nn.Module):
            """主画面编码器：局部场景、平台、角色运动上下文。"""

            def __init__(self) -> None:
                super().__init__()
                channels = frame_shape[2]
                self.body = nn.Sequential(
                    nn.Conv2d(channels, 32, 5, stride=2, padding=2),
                    nn.GroupNorm(8, 32),
                    nn.GELU(),
                    nn.Conv2d(32, 64, 3, stride=2, padding=1),
                    nn.GroupNorm(8, 64),
                    nn.GELU(),
                    nn.Conv2d(64, 96, 3, stride=2, padding=1),
                    nn.GroupNorm(8, 96),
                    nn.GELU(),
                    nn.Conv2d(96, 128, 3, stride=2, padding=1),
                    nn.GroupNorm(8, 128),
                    nn.GELU(),
                    nn.Conv2d(128, game_features, 3, stride=2, padding=1),
                    nn.GroupNorm(8, game_features),
                    nn.GELU(),
                )
                # 保留空间结构再做池化，而不是直接 global average：
                # 门在左侧还是右侧必须能从特征里区分出来。
                self.pool = nn.AdaptiveAvgPool2d((3, 5))
                self.proj = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(game_features * 15, game_features),
                    nn.LayerNorm(game_features),
                    nn.GELU(),
                )

            def forward(self, x):
                feat = self.body(to_float_chw(x, frame_shape[2], "主画面"))
                feat = self.pool(feat)
                return self.proj(feat)

        class MinimapEncoder(nn.Module):
            """小地图编码器：房间布局、方向、出口位置关系。

            比主画面浅，但保留更细的空间网格：小地图的有效信息是
            "哪个格子亮着"，过早压成向量会丢掉方位关系。
            """

            def __init__(self) -> None:
                super().__init__()
                channels = minimap_shape[2]
                self.body = nn.Sequential(
                    nn.Conv2d(channels, 32, 5, stride=2, padding=2),
                    nn.GroupNorm(8, 32),
                    nn.GELU(),
                    nn.Conv2d(32, 64, 3, stride=2, padding=1),
                    nn.GroupNorm(8, 64),
                    nn.GELU(),
                    nn.Conv2d(64, map_features, 3, stride=2, padding=1),
                    nn.GroupNorm(8, map_features),
                    nn.GELU(),
                )
                self.pool = nn.AdaptiveAvgPool2d(map_pool)
                self.proj = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(map_features * map_pool[0] * map_pool[1], map_features),
                    nn.LayerNorm(map_features),
                    nn.GELU(),
                )

            def forward(self, x):
                feat = self.body(to_float_chw(x, minimap_shape[2], "小地图"))
                feat = self.pool(feat)
                return self.proj(feat)

        class MaskedGRU(nn.Module):
            """只在真实帧更新隐状态的 GRU。

            为什么必须自己写：`pack_padded_sequence` 假定填充在尾部，而我们
            的窗口用最早一帧补齐**左侧**（填充在头部）。把填充帧输入置零也
            不够——GRU 在零输入上仍会推进隐状态（有 bias），所以填充帧照样
            影响后续输出。实测把填充帧像素改掉，输出会变 0.35。

            这里的做法是标准的 masked RNN 更新：

                h_new = GRU(x_t, h)
                h     = m_t * h_new + (1 - m_t) * h

            填充位置保持隐状态不变，等价于"序列从第一个真实帧开始"。

            代价是逐时间步调用。T 只有 16/32，同一 batch 内填充数量不同的
            样本本来就需要各自的起点，这里按步循环是最直接的实现。
            """

            def __init__(self, gru):
                super().__init__()
                self.gru = gru

            def forward(self, x, mask):
                """x [B,T,D]，mask [B,T] bool。返回 [B,T,H]。"""
                import torch

                batch, steps, _ = x.shape
                hidden = x.new_zeros(self.gru.num_layers, batch, self.gru.hidden_size)
                outputs = []
                for step in range(steps):
                    # out [B,1,H] 是这一步的顶层输出；updated [L,B,H] 是全部层
                    out, updated = self.gru(x[:, step : step + 1], hidden)
                    keep = mask[:, step].view(1, batch, 1).to(hidden.dtype)
                    # 填充位置不推进隐状态：保持上一步的 h
                    hidden = updated * keep + hidden * (1.0 - keep)
                    # 该步的输出取更新后的顶层 h：填充位置就是"未变化"
                    outputs.append(hidden[-1:].transpose(0, 1))
                return torch.cat(outputs, dim=1)

        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.hidden_size = hidden_size
                self.num_layers = num_layers
                self.game = GameEncoder()
                self.minimap = MinimapEncoder()
                self.action_mlp = nn.Sequential(
                    nn.Linear(action_dim, action_features),
                    nn.LayerNorm(action_features),
                    nn.GELU(),
                )
                self.fusion = nn.Sequential(
                    nn.Linear(
                        game_features + map_features + action_features, fused_features
                    ),
                    nn.LayerNorm(fused_features),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                self.gru = MaskedGRU(
                    nn.GRU(
                        input_size=fused_features,
                        hidden_size=hidden_size,
                        num_layers=num_layers,
                        batch_first=True,
                        dropout=dropout if num_layers > 1 else 0.0,
                    )
                )
                self.norm = nn.LayerNorm(hidden_size)
                # 逐键 sigmoid：多标签，斜向/跑跳可以同时成立
                self.action_head = nn.Linear(hidden_size, action_dim)
                # 成功头：只在训练时提供辅助梯度，推理不使用
                self.outcome_head = nn.Linear(hidden_size, 1)

            def encode_step(self, frames, minimaps, actions):
                """单步三路编码并融合 -> [B, fused]。"""
                game = self.game(frames)
                minimap = self.minimap(minimaps)
                act = self.action_mlp(actions)
                import torch

                return self.fusion(torch.cat([game, minimap, act], dim=-1))

            def forward(self, frames, minimaps, actions, mask=None):
                """frames [B,T,H,W,C], minimaps [B,T,h,w,C], actions [B,T,A]。

                返回 (action_logits [B,T,A], outcome_logits [B])。

                **不使用 `pack_padded_sequence`。** 时序窗口的填充在**头部**
                （用最早一帧补齐左侧），而 pack_padded_sequence 假定填充在
                尾部，会把前 `lengths` 帧当作有效数据 —— 恰好全是填充帧。
                实测这会让方向准确率从 1.000 掉到 0.833，而且不报任何错。

                mask 的处理交给 `MaskedGRU`：填充位置不推进隐状态。
                把填充帧像素置零是不够的（GRU 在零输入上仍会推进），
                用 pack_padded_sequence 更是错的（它假定填充在尾部）。
                """
                batch, steps = frames.shape[0], frames.shape[1]
                flat_frames = frames.reshape(batch * steps, *frames.shape[2:])
                flat_maps = minimaps.reshape(batch * steps, *minimaps.shape[2:])
                flat_actions = actions.reshape(batch * steps, actions.shape[-1])
                fused = self.encode_step(flat_frames, flat_maps, flat_actions)
                fused = fused.reshape(batch, steps, -1)

                if mask is None:
                    mask = fused.new_ones(batch, steps, dtype=fused.dtype).bool()

                output = self.gru(fused, mask)
                normed = self.norm(output)
                logits = self.action_head(normed)

                # 成功头取每个样本最后一个真实时刻。填充在头部，
                # 所以真实段的最后一帧就是整个窗口的最后一格。
                last = normed[:, -1]
                outcome = self.outcome_head(last).squeeze(-1)
                return logits, outcome

        return Net()


def action_loss(logits, target, pos_weight=None, sample_weight=None):
    """逐键 BCE，多标签。`pos_weight` 处理稀有键。

    `sample_weight` 是逐样本权重 [B]：传 0 表示该样本不参与损失。
    用于排除开场 buff 段 —— 那几帧的按键是固定宏（`[up,up,space]` /
    `[right,right,space]`），与画面无关，拿它监督"看画面往哪走"
    只会让模型去背时间序列。
    """
    import torch.nn.functional as F

    raw = F.binary_cross_entropy_with_logits(
        logits.float(), target.float(), pos_weight=pos_weight, reduction="none"
    )
    if sample_weight is None:
        return raw.mean()
    # raw 是 [B, A]（只取当前时刻），所以逐样本权重是 [B, 1]
    weight = sample_weight.to(raw.dtype).unsqueeze(-1)
    weighted = raw * weight
    count = weight.sum() * raw.shape[-1]
    return weighted.sum() / count.clamp(min=1.0)


def current_step(logits):
    """取当前时刻的输出：[B,T,A] -> [B,A]。

    时序窗口的填充在**头部**（用首帧补齐左侧），所以当前时刻永远是
    最后一格。这个事实集中在这里，避免训练/评估/推理三处各写一遍索引
    而写错方向。
    """
    return logits[:, -1]


def outcome_loss(logits, target):
    """房间成功辅助损失。target 里的 NaN 表示该房间不参与（截断局）。"""
    import torch.nn.functional as F

    valid = ~target.isnan()
    if not bool(valid.any()):
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(
        logits[valid].float(), target[valid].float()
    )


def positive_weights(actions: np.ndarray, cap: float = 20.0) -> np.ndarray:
    """按稀有程度给每个键算正样本权重。全零键给 1（训练它没有意义）。

    必须先统计再决定是否加权：不加统计就统一加权会把常见键（右移）
    也一起放大，让模型过度预测移动。
    """
    positives = actions.reshape(-1, actions.shape[-1]).sum(axis=0)
    total = actions.reshape(-1, actions.shape[-1]).shape[0]
    negatives = total - positives
    weight = np.ones_like(positives, dtype=np.float32)
    valid = positives > 0
    weight[valid] = np.clip(negatives[valid] / positives[valid], 1.0, cap)
    return weight
