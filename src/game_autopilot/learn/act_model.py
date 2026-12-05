"""ACT（Action Chunking Transformer）：视觉历史 -> 动作分块。

针对键盘二值动作的两处关键改造（对应方案里的路线 B）：

1. **动作头输出 logits，损失用多标签 BCE。**
   标准 ACT 用 L1 重建损失，适合机械臂连续控制；按键是离散多标签
   （右+跳可以同时为真），L1 会把它们平均成"都按一点点"的模糊状态。

2. **动作不参与 mean/std 标准化。**
   跳跃键在数据里可能只占 1%，标准化后会被放大成大幅波动，
   模型学到噪声而非按键意图。

结构：CNN 视觉编码器（各帧共享权重）→ 时序 Transformer → 分块动作头。
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


class ActPolicyNet:
    """延迟 import torch，保证无 torch 环境也能 import 本模块。"""

    @staticmethod
    def build(
        obs_shape: tuple[int, int, int, int],
        action_dim: int,
        chunk: int,
        hidden: int = 256,
        layers: int = 3,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        import torch
        from torch import nn

        history, height, width, channels = obs_shape

        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.chunk = chunk
                self.history = history
                self.action_dim = action_dim

                # 视觉编码器：所有历史帧共享，输出每帧一个向量。
                # 不做过深：160x96 的分辨率下，房间结构靠整体布局而非细节。
                self.encoder = nn.Sequential(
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
                    nn.AdaptiveAvgPool2d((3, 5)),
                    nn.Flatten(),
                )
                feat_dim = 128 * 3 * 5

                self.frame_proj = nn.Linear(feat_dim, hidden)
                # 时间位置编码：让模型知道哪一帧是"当前"，哪一帧更早。
                self.time_embed = nn.Parameter(torch.zeros(1, history, hidden))
                nn.init.trunc_normal_(self.time_embed, std=0.02)

                layer = nn.TransformerEncoderLayer(
                    d_model=hidden,
                    nhead=heads,
                    dim_feedforward=hidden * 4,
                    dropout=dropout,
                    batch_first=True,
                    activation="gelu",
                    norm_first=True,
                )
                self.temporal = nn.TransformerEncoder(layer, num_layers=layers)

                # 分块动作头：一次性输出未来 chunk 步的 logits。
                self.action_head = nn.Linear(hidden, chunk * action_dim)
                self.pool_norm = nn.LayerNorm(hidden)

            def forward(self, obs):
                """obs: [B, T, H, W, C] -> logits [B, chunk, action_dim]。"""
                import torch

                batch, steps, height_, width_, channels_ = obs.shape
                flat = obs.reshape(batch * steps, height_, width_, channels_)
                # uint8 [0,255] -> float [-1,1]
                x = flat.permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
                feat = self.encoder(x).reshape(batch, steps, -1)
                tokens = self.frame_proj(feat) + self.time_embed[:, :steps]
                encoded = self.temporal(tokens)
                # 取最后一帧的表征做决策：它是"现在"，历史已并入注意力
                hidden = self.pool_norm(encoded[:, -1])
                logits = self.action_head(hidden).reshape(
                    batch, self.chunk, self.action_dim
                )
                return logits

        return Net()


def action_loss(logits, target, pos_weight=None):
    """多标签 BCE（带正权重）。

    `pos_weight` 解决极端不平衡：跳跃/普攻这类键正样本不到 1%，
    标准 BCE 下最优解是"全预测 0"，模型永远不会按它们。
    """
    import torch.nn.functional as F

    return F.binary_cross_entropy_with_logits(
        logits.float(), target.float(), pos_weight=pos_weight
    )


def positive_weights(actions: np.ndarray, cap: float = 30.0) -> np.ndarray:
    """按稀有程度给每个动作维度算正样本权重。

    全零维度（数据里从没按过的键）权重给 1：训练它们没有意义，
    给大权重只会把模型推向噪声。
    """
    positives = actions.sum(axis=0)
    total = actions.shape[0]
    negatives = total - positives
    weight = np.ones_like(positives, dtype=np.float32)
    valid = positives > 0
    weight[valid] = np.clip(negatives[valid] / positives[valid], 1.0, cap)
    return weight


class ActTrainer:
    """训练循环：动作分块监督 + 早停。"""

    @staticmethod
    def fit(
        obs: np.ndarray,
        actions: np.ndarray,
        *,
        chunk: int,
        epochs: int = 40,
        batch: int = 32,
        lr: float = 3e-4,
        weight_decay: float = 1e-3,
        val_ratio: float = 0.1,
        patience: int = 10,
        hidden: int = 256,
        layers: int = 3,
        dropout: float = 0.1,
        device: Optional[str] = None,
        seed: int = 0,
        log=print,
    ):
        """训练并返回 (net, 指标)。数据按分块切窗，不跨 episode。"""
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(seed)
        np.random.seed(seed)

        windows, targets = build_chunks(obs, actions, chunk)
        if len(windows) == 0:
            raise SystemExit(
                f"样本不足：{len(actions)} 步，chunk={chunk}，至少需要 {chunk + 1} 步"
            )

        dev = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        net = ActPolicyNet.build(
            windows.shape[1:], actions.shape[1], chunk,
            hidden=hidden, layers=layers, dropout=dropout,
        ).to(dev)

        pos = torch.from_numpy(positive_weights(actions)).to(dev)
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=lr, weight_decay=weight_decay
        )

        split = max(1, int(len(windows) * (1 - val_ratio)))
        train_set = TensorDataset(
            torch.from_numpy(windows[:split]), torch.from_numpy(targets[:split])
        )
        val_set = TensorDataset(
            torch.from_numpy(windows[split:]), torch.from_numpy(targets[split:])
        )
        loader = DataLoader(train_set, batch_size=batch, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_set, batch_size=batch)

        best = -math.inf
        stale = 0
        best_state = None
        history = []

        for epoch in range(1, epochs + 1):
            net.train()
            total = 0.0
            for batch_obs, batch_act in loader:
                batch_obs = batch_obs.to(dev)
                batch_act = batch_act.to(dev)
                logits = net(batch_obs)
                loss = action_loss(logits, batch_act, pos)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                total += float(loss.item())

            metrics = ActTrainer.evaluate(net, val_loader, dev)
            history.append(metrics)
            log(
                f"epoch {epoch:>3}  loss {total / max(1, len(loader)):.4f}  "
                f"按键F1 {metrics['f1']:.3f}  "
                f"精确 {metrics['precision']:.3f}  召回 {metrics['recall']:.3f}  "
                f"逐帧准确 {metrics['exact']:.3f}"
            )
            score = metrics["f1"]
            if score > best:
                best = score
                stale = 0
                best_state = {
                    k: v.detach().clone() for k, v in net.state_dict().items()
                }
            else:
                stale += 1
                if patience > 0 and stale >= patience:
                    log(f"val F1 连续 {stale} 轮未改善，早停于 epoch {epoch}")
                    break

        if best_state is not None:
            net.load_state_dict(best_state)
        return net, {"best_f1": best, "history": history}

    @staticmethod
    def evaluate(net, loader, device) -> dict:
        import torch

        net.eval()
        tp = fp = fn = 0
        exact = 0
        count = 0
        total_abs = 0.0
        with torch.no_grad():
            for batch_obs, batch_act in loader:
                batch_obs = batch_obs.to(device)
                batch_act = batch_act.to(device)
                logits = net(batch_obs)
                pred = (torch.sigmoid(logits) >= 0.5).float()
                tp += int(((pred == 1) & (batch_act == 1)).sum())
                fp += int(((pred == 1) & (batch_act == 0)).sum())
                fn += int(((pred == 0) & (batch_act == 1)).sum())
                # 逐帧整体正确率：一个动作向量 5 维全对才算对
                per_frame = (pred == batch_act).all(dim=-1).all(dim=-1)
                exact += int(per_frame.sum())
                count += int(per_frame.numel())
                total_abs += float((pred - batch_act).abs().sum())
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        return {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / max(1e-9, precision + recall),
            "exact": exact / max(1, count),
            "abs_error": total_abs / max(1, count),
        }


def build_chunks(
    obs: np.ndarray, actions: np.ndarray, chunk: int, episode_lengths=None
) -> tuple[np.ndarray, np.ndarray]:
    """把连续序列切成 (观测窗口, 未来 chunk 步动作)。

    必须按 episode 切分：跨房间的窗口会让模型看到"上一间结尾 + 这一间开头"
    这种现实中不存在的序列，学出的动作没有意义。
    """
    windows: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    if episode_lengths is None:
        bounds = [(0, len(actions))]
    else:
        bounds = []
        start = 0
        for length in episode_lengths:
            bounds.append((start, start + length))
            start += length

    for start, end in bounds:
        for index in range(start, end - chunk + 1):
            windows.append(obs[index])
            targets.append(actions[index : index + chunk])
    if not windows:
        return (
            np.zeros((0, *obs.shape[1:]), dtype=np.uint8),
            np.zeros((0, chunk, actions.shape[1]), dtype=np.float32),
        )
    return np.stack(windows), np.stack(targets)
