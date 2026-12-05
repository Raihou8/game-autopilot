"""特征级 ACT 风格策略训练（在独立 venv 里跑，不属于运行时依赖）。

为什么是 action chunking：逐帧单步预测会把人的微小抖动原样学回去，
表现就是"每帧换个方向"的机械感。预测未来 K 帧的动作、推理时做时序集成，
能同时得到平滑和响应。

双头输出：
- 方向：4 类（左/右/上/下），无方向时代表松开，用 argmax。
- 按键：每个键一个 sigmoid，多标签，允许同时按（技能取消后摇必需）。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from game_autopilot.learn.features import (
    AXIS_CLASSES,
    AXIS_NEGATIVE,
    AXIS_NONE,
    AXIS_POSITIVE,
)


def load_dataset(path: Path):
    data = np.load(path, allow_pickle=False)
    features = data["features"].astype(np.float32)
    held = data["held"].astype(np.int64)
    mean = data["mean"].astype(np.float32)
    std = data["std"].astype(np.float32)
    manifest = {}
    meta_path = path.parent / "manifest.json"
    if meta_path.is_file():
        manifest = json.loads(meta_path.read_text(encoding="utf-8"))
    return features, held, mean, std, manifest


def masks_to_targets(
    masks: np.ndarray,
    direction_bits: tuple[int, ...],
    action_bits: tuple[int, ...],
    require_direction: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """掩码 -> (2 轴方向类别, 按键多标签)。

    方向拆成两个互斥轴，而不是压成 5 类（上/下/左/右/无）：

    - x 轴：left / right / none
    - y 轴：up / down / none

    DNF 是 8 向移动，斜向（left+up）必须能表达。v1 压成 5 类且只取第一个
    被按下的方向位，斜向走位在标签里被直接丢掉，模型学不到斜跑。
    两个轴各 3 类，与"无方向"天然兼容，也天然禁止了 up+down 这种非法组合。
    """
    direction_mask = 0
    for bit in direction_bits:
        direction_mask |= 1 << bit
    action_mask = 0
    for bit in action_bits:
        action_mask |= 1 << bit
    action_mask &= ~direction_mask

    index = {bit: i for i, bit in enumerate(direction_bits)}
    # direction_bits 的顺序由训练入口固定为 (left, right, up, down)
    left_i = index.get(0)
    right_i = index.get(1)
    up_i = index.get(2)
    down_i = index.get(3)

    count = len(masks)
    axis_x = np.zeros(count, dtype=np.int64)
    axis_y = np.zeros(count, dtype=np.int64)
    labels = np.zeros((count, len(action_bits)), dtype=np.float32)
    for row, value in enumerate(masks):
        bits = int(value)
        has_left = left_i is not None and bool(bits & (1 << direction_bits[left_i]))
        has_right = right_i is not None and bool(bits & (1 << direction_bits[right_i]))
        has_up = up_i is not None and bool(bits & (1 << direction_bits[up_i]))
        has_down = down_i is not None and bool(bits & (1 << direction_bits[down_i]))
        # 同轴同时按下是录制抖动，取后按下的没有意义，按 0 处理（不动）
        if has_left and not has_right:
            axis_x[row] = AXIS_NEGATIVE
        elif has_right and not has_left:
            axis_x[row] = AXIS_POSITIVE
        if has_up and not has_down:
            axis_y[row] = AXIS_NEGATIVE
        elif has_down and not has_up:
            axis_y[row] = AXIS_POSITIVE
        for column, bit in enumerate(action_bits):
            labels[row, column] = 1.0 if bits & (1 << bit) else 0.0
    if require_direction:
        pass
    return axis_x, axis_y, labels


def make_windows(
    features: np.ndarray,
    axis_x: np.ndarray,
    axis_y: np.ndarray,
    labels: np.ndarray,
    chunk: int,
    history: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """切成 (历史帧特征, 未来 chunk x轴, 未来 chunk y轴, 未来 chunk 按键)。"""
    total = len(features)
    rows: list[np.ndarray] = []
    dirs_x: list[np.ndarray] = []
    dirs_y: list[np.ndarray] = []
    acts: list[np.ndarray] = []
    for index in range(history - 1, total - chunk):
        rows.append(features[index - history + 1 : index + 1])
        dirs_x.append(axis_x[index : index + chunk])
        dirs_y.append(axis_y[index : index + chunk])
        acts.append(labels[index : index + chunk])
    empty_x = np.zeros((0, chunk), np.int64)
    return (
        np.stack(rows) if rows else np.zeros((0, history, features.shape[1]), np.float32),
        np.stack(dirs_x) if dirs_x else empty_x,
        np.stack(dirs_y) if dirs_y else empty_x,
        np.stack(acts) if acts else np.zeros((0, chunk, labels.shape[1]), np.float32),
    )


class ChunkPolicyNet:
    """延迟 import torch，保证没有 torch 的环境也能 import 本模块。"""

    @staticmethod
    def build(
        input_dim: int,
        frames: int,
        action_dim: int,
        chunk: int,
        width: int,
        dropout: float = 0.3,
    ):
        import torch
        from torch import nn

        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.chunk = chunk
                # 输入是 input_dim * frames，566 维 × 15 帧 ≈ 8500 维；
                # 9000 个样本下宽层极容易过拟合（实测 train 0.99 / val 0.66），
                # 所以默认窄 + 高 dropout，并由 CLI 暴露。
                self.encoder = nn.Sequential(
                    nn.Linear(input_dim * frames, width),
                    nn.LayerNorm(width),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(width, width),
                    nn.LayerNorm(width),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                # 两个移动轴各 3 类，斜向由"两轴同时非零"自然表达
                self.axis_x = nn.Linear(width, chunk * AXIS_CLASSES)
                self.axis_y = nn.Linear(width, chunk * AXIS_CLASSES)
                # 按键头输出 logits，sigmoid 交给损失函数做，数值更稳；
                # 也才能用 pos_weight 处理极稀少正样本（技能键）。
                self.actions = nn.Linear(width, chunk * action_dim)

            def forward(self, batch):
                shape = batch.shape
                flat = batch.reshape(shape[0], -1)
                hidden = self.encoder(flat)
                now = shape[0]
                return (
                    self.axis_x(hidden).reshape(now, self.chunk, AXIS_CLASSES),
                    self.axis_y(hidden).reshape(now, self.chunk, AXIS_CLASSES),
                    self.actions(hidden).reshape(now, self.chunk, -1),
                )

        return Net()


def key_pos_weight(labels: np.ndarray, cap: float = 50.0) -> np.ndarray:
    """正样本越少，权重越大。

    按键正样本率极低（技能键 <1%、部分键为 0），标准 BCE 下最优解是
    "全预测 0"，于是按键 F1 恒为 0、技能永远按不出来。pos_weight 让
    漏掉一个技能键的代价与其稀有程度成正比。

    上限 cap 防止全零键（正样本 0）把权重推到无穷：这类键训练时
    没有意义，权重给 1 即可。
    """
    positives = labels.sum(axis=0)
    total = labels.shape[0]
    negatives = total - positives
    weight = np.ones_like(positives, dtype=np.float32)
    valid = positives > 0
    weight[valid] = np.clip(negatives[valid] / positives[valid], 1.0, cap)
    return weight


def train(args) -> int:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    features, held, mean, std, manifest = load_dataset(Path(args.data))
    action_keys = list(manifest.get("action_keys") or [])
    if not action_keys:
        raise SystemExit("manifest.json 缺少 action_keys；请先运行 tools/build_dataset.py")

    from game_autopilot.learn.action_space import ActionSpace

    space = ActionSpace(tuple(action_keys))
    direction_keys = [key for key in ("left", "right", "up", "down") if key in space.index()]
    direction_bits = tuple(space.index()[key] for key in direction_keys)
    action_bits = tuple(
        index for index in range(space.size) if index not in direction_bits
    )

    axis_x, axis_y, labels = masks_to_targets(held, direction_bits, action_bits)
    normalized = (features - mean) / std

    windows, ax_windows, ay_windows, act_windows = make_windows(
        normalized, axis_x, axis_y, labels, args.chunk, args.history
    )
    if len(windows) == 0:
        raise SystemExit(
            f"样本不足：{len(features)} 帧，chunk={args.chunk} history={args.history}"
        )
    print(
        f"{len(windows)} 个训练窗口 / {len(action_bits)} 个按键 / "
        f"{len(direction_keys)} 个移动轴位 / 分块 {args.chunk} / 历史 {args.history}"
    )

    split = int(len(windows) * (1 - args.val_ratio))
    train_set = TensorDataset(
        torch.from_numpy(windows[:split]),
        torch.from_numpy(ax_windows[:split]),
        torch.from_numpy(ay_windows[:split]),
        torch.from_numpy(act_windows[:split]),
    )
    val_set = TensorDataset(
        torch.from_numpy(windows[split:]),
        torch.from_numpy(ax_windows[split:]),
        torch.from_numpy(ay_windows[split:]),
        torch.from_numpy(act_windows[split:]),
    )
    loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    net = ChunkPolicyNet.build(
        input_dim=windows.shape[2],
        frames=args.history,
        action_dim=len(action_bits),
        chunk=args.chunk,
        width=args.width,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    # 按键正样本极少（技能键 <1%，部分为 0），标准 BCE 下最优解是"全预测 0"，
    # 结果是按键 F1 恒为 0、技能永远按不出来。pos_weight 按稀有程度加权。
    weights_np = key_pos_weight(labels)
    pos_weight = torch.from_numpy(weights_np).to(device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(
        "按键正样本权重："
        + ", ".join(
            f"{space.keys[bit]}={weights_np[i]:.0f}"
            for i, bit in enumerate(action_bits)
            if weights_np[i] > 1.5
        )
    )

    # 用 F1 选模型时要取最大；v1 写成 `< best`（best 初值 inf），
    # 结果是每轮只要更差就覆盖保存，最终留下的是最差的一轮。
    best = -math.inf
    stale = 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        net.train()
        total = 0.0
        for batch_x, batch_x_axis, batch_y_axis, batch_a in loader:
            batch_x = batch_x.to(device)
            batch_x_axis = batch_x_axis.to(device)
            batch_y_axis = batch_y_axis.to(device)
            batch_a = batch_a.to(device)
            pred_x, pred_y, pred_a = net(batch_x)
            loss = (
                nn.functional.cross_entropy(
                    pred_x.reshape(-1, AXIS_CLASSES), batch_x_axis.reshape(-1)
                )
                + nn.functional.cross_entropy(
                    pred_y.reshape(-1, AXIS_CLASSES), batch_y_axis.reshape(-1)
                )
                + bce(pred_a, batch_a)
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total += float(loss.item())
        scheduler.step()

        metrics = evaluate(net, val_loader, device)
        print(
            f"epoch {epoch:>3}  loss {total / max(1, len(loader)):.4f}  "
            f"x轴(动了){metrics['axis_x_moved_acc']:.3f}  "
            f"y轴(动了){metrics['axis_y_moved_acc']:.3f}  "
            f"按键P {metrics['key_precision']:.3f} R {metrics['key_recall']:.3f} "
            f"F1 {metrics['key_f1']:.3f}"
        )
        # 选模型看「动了的时候方向对不对」，而不是被大量"不动"样本撑高的全局 acc。
        # x 轴权重大于 y 轴：y 轴样本少、信号弱（最强特征相关仅 0.37），
        # 让它主导选型会选出"乱按上下"的模型。
        score = metrics["axis_x_moved_acc"] * 0.7 + metrics["axis_y_moved_acc"] * 0.3
        if score > best:
            best = score
            stale = 0
            save(
                out, net, args, space, direction_keys, action_bits,
                mean, std, metrics["key_f1"], manifest,
            )
        else:
            stale += 1
            # 早停：val 连续多轮不改善说明在过拟合，继续训只会更差
            if args.patience > 0 and stale >= args.patience:
                print(f"val 连续 {stale} 轮未改善，早停于 epoch {epoch}")
                break
    print(f"最佳移动方向得分 {best:.3f}，已保存到 {out / 'policy.onnx'}")
    return 0


def evaluate(net, loader, device) -> dict:
    import torch

    net.eval()
    x_correct = y_correct = 0
    moved_total = 0
    total = 0
    tp = fp = fn = 0
    # 只在"真的动了"的帧上统计方向正确率：全预测不动能拿 65%/88%，
    # 全局 acc 完全看不出模型会不会走位。
    x_moved_correct = y_moved_correct = 0
    x_moved = y_moved = 0
    with torch.no_grad():
        for batch_x, batch_x_axis, batch_y_axis, batch_a in loader:
            batch_x = batch_x.to(device)
            batch_x_axis = batch_x_axis.to(device)
            batch_y_axis = batch_y_axis.to(device)
            batch_a = batch_a.to(device)
            pred_x, pred_y, pred_logits = net(batch_x)
            pred_a = torch.sigmoid(pred_logits)

            guess_x = pred_x.reshape(-1, AXIS_CLASSES).argmax(dim=1)
            guess_y = pred_y.reshape(-1, AXIS_CLASSES).argmax(dim=1)
            truth_x = batch_x_axis.reshape(-1)
            truth_y = batch_y_axis.reshape(-1)

            x_correct += int((guess_x == truth_x).sum())
            y_correct += int((guess_y == truth_y).sum())
            total += int(truth_x.numel())

            x_mask = truth_x != AXIS_NONE
            y_mask = truth_y != AXIS_NONE
            x_moved += int(x_mask.sum())
            y_moved += int(y_mask.sum())
            if int(x_mask.sum()):
                x_moved_correct += int((guess_x[x_mask] == truth_x[x_mask]).sum())
            if int(y_mask.sum()):
                y_moved_correct += int((guess_y[y_mask] == truth_y[y_mask]).sum())

            binary = (pred_a >= 0.5).float()
            tp += int(((binary == 1) & (batch_a == 1)).sum())
            fp += int(((binary == 1) & (batch_a == 0)).sum())
            fn += int(((binary == 0) & (batch_a == 1)).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {
        "axis_x_acc": x_correct / max(1, total),
        "axis_y_acc": y_correct / max(1, total),
        "axis_x_moved_acc": x_moved_correct / max(1, x_moved),
        "axis_y_moved_acc": y_moved_correct / max(1, y_moved),
        "key_precision": precision,
        "key_recall": recall,
        "key_f1": 2 * precision * recall / max(1e-9, precision + recall),
    }


def save(
    out, net, args, space, direction_keys, action_bits, mean, std, score, manifest
) -> None:
    import torch

    from game_autopilot.learn.features import FEATURE_VERSION

    key_slots = [space.keys[bit] for bit in action_bits]
    path = out / "policy.pt"
    torch.save(
        {
            "state_dict": net.state_dict(),
            "input_dim": int(mean.shape[0]),
            "frames": args.history,
            "chunk": args.chunk,
            "width": args.width,
            "action_keys": list(space.keys),
            "direction_keys": direction_keys,
            "key_slots": key_slots,
            "action_bits": list(action_bits),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "key_f1": score,
            "feature_version": FEATURE_VERSION,
        },
        path,
    )
    meta = {
        "feature_version": FEATURE_VERSION,
        "feature_names": list(manifest.get("feature_names") or []),
        "feature_size": int(mean.shape[0]),
        "action_keys": list(space.keys),
        "direction_keys": direction_keys,
        "key_slots": key_slots,
        "frames": args.history,
        "chunk": args.chunk,
        "width": args.width,
        "align_frames": manifest.get("align_frames"),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "key_f1": score,
        "axis_layout": (
            "两个移动轴各 3 类（0=不动/1=正/2=负），两轴同时非零即斜向；"
            "方向位不从按键头里出现"
        ),
        "input_layout": (
            f"{args.history} 帧特征展平；x/y 轴头各 {AXIS_CLASSES} 类 × {args.chunk} 步；"
            f"按键头 {len(key_slots)} 个 sigmoid × {args.chunk} 步"
        ),
    }
    (out / "policy.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    export_onnx(net, out / "policy.onnx", int(mean.shape[0]), args.history)


def export_onnx(net, path: Path, input_dim: int, frames: int) -> None:
    """导出 ONNX。必须在 CPU 上做。

    dummy tensor 默认在 CPU，而训练后模型在 CUDA 上；不搬过去就会抛
    「found at least two devices」，而 v1 只是 print 一下继续，结果训练
    显示成功、实际没有可用的 ONNX。这里导出失败直接抛，不让它静默通过。
    """
    import torch

    device = next(net.parameters()).device
    net.eval()
    cpu_net = net.to("cpu")
    dummy = torch.zeros(1, frames, input_dim)
    try:
        torch.onnx.export(
            cpu_net,
            dummy,
            str(path),
            input_names=["features"],
            output_names=["axis_x", "axis_y", "actions"],
            dynamic_axes={
                "features": {0: "batch"},
                "axis_x": {0: "batch"},
                "axis_y": {0: "batch"},
                "actions": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
    finally:
        net.to(device)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"ONNX 导出后文件为空：{path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="训练特征级动作分块策略")
    parser.add_argument("--data", default="data/dataset_v2/dataset.npz")
    parser.add_argument("--out", default="data/models")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--width", type=int, default=128, help="隐藏层宽度（输入 566×15 维，别设太大）"
    )
    parser.add_argument(
        "--dropout", type=float, default=0.3, help="两层各自的 dropout"
    )
    parser.add_argument(
        "--weight-decay", type=float, default=1e-3, help="AdamW 权重衰减"
    )
    parser.add_argument(
        "--patience", type=int, default=12, help="val 连续多少轮不改善就早停（0=关闭）"
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=15,
        help="预测未来多少帧（30fps 下 15 帧 = 0.5 秒）",
    )
    parser.add_argument(
        "--history",
        type=int,
        default=15,
        help="看过去多少帧（30fps 下 15 帧 = 0.5 秒）",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--device", default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
