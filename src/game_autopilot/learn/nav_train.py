"""双流 GRU 导航策略训练。

用法：
    python -m game_autopilot.learn.nav_train --data data/nav_demos --history 16
    python -m game_autopilot.learn.nav_train --data data/nav_demos --history 32 --out data/nav16

训练/验证/测试**按 run_id 划分**，不按房间、不按窗口。同一趟刷图的不同房间
如果同时出现在训练和测试里，测试指标会明显好于真实表现，而这种乐观不会
自己暴露出来。

**必须同时报常数基线**：永远输出训练集最常见的动作。房间集合固定、数据有限时，
绝对准确率很容易被"不动"或"一路向右"这类常数预测撑高，只有超过基线
才说明模型真的在看画面。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from .act_spec import NAV_KEYS, ObservationSpec
from .nav_dataset import (
    WindowDataset,
    assign_run_ids,
    dataset_summary,
    load_rooms,
    resplit_rooms,
    save_manifest,
    split_by_run,
)
from .nav_model import (
    NavPolicyNet,
    action_loss,
    current_step,
    outcome_loss,
    positive_weights,
)

# 动作空间就是四个方向键（见 act_spec.NAV_KEYS）。
# 白图里 right 是主推进、其余键负责微调找门；space 是 buff 键，
# 由进房流程按固定节拍施放，不属于导航决策。
MOVE_KEYS = NAV_KEYS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="训练双流 GRU 导航策略")
    parser.add_argument("--data", default="data/nav_demos", help="录制目录")
    parser.add_argument("--out", default="data/nav_models", help="模型输出目录")
    parser.add_argument("--history", type=int, default=16, help="时序窗口长度（16 / 32）")
    parser.add_argument("--stride", type=int, default=1, help="窗口滑动步长")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--game-features", type=int, default=512)
    parser.add_argument("--map-features", type=int, default=256)
    parser.add_argument("--fused-features", type=int, default=512)
    parser.add_argument(
        "--success-weight", type=float, default=0.2, help="房间成功辅助损失权重 lambda"
    )
    parser.add_argument("--patience", type=int, default=10, help="早停耐心（0=关闭）")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="")
    parser.add_argument(
        "--resplit",
        action="store_true",
        help="用已存的小地图把整局重切成房间（老录制没有房间切分时用）",
    )
    parser.add_argument(
        "--report", default="", help="把指标写成 JSON 到该路径（不填则写 out/report.json）"
    )
    args = parser.parse_args(argv)

    return train(args)


def train(args) -> int:
    import torch
    from torch import nn

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data)
    rooms = assign_run_ids(load_rooms(data_dir))
    if args.resplit:
        before = len(rooms)
        rooms = resplit_rooms(rooms)
        print(f"重切房间：{before} 个整局 -> {len(rooms)} 个房间")
    summary = dataset_summary(rooms)
    print(
        f"数据：{summary['rooms']} 个房间 / {summary['runs']} 趟刷图 / "
        f"{summary['frames']} 个采样 / {summary['seconds']} 秒"
    )
    print(
        f"    成功 {summary['success_rooms']}，失败 {summary['failed_rooms']}，"
        f"截断 {summary['truncated_rooms']}"
    )
    print(
        f"    开场 buff 帧 {summary['buff_frames']} 个 "
        f"({summary['buff_frames'] / max(1, summary['frames']):.1%})，已排除出动作损失"
    )
    print(
        "    按键占比："
        + "  ".join(
            f"{key}={value['ratio']:.3f}" for key, value in summary["per_key"].items()
        )
    )
    if summary["runs"] < 3:
        raise SystemExit(
            f"只有 {summary['runs']} 趟刷图，无法划分 train/val/test。请多录几趟完整刷图。"
        )
    for key, value in summary["per_key"].items():
        if value["held_frames"] == 0:
            print(f"    注意：{key} 在全部数据里从未被按下，模型学不会这个键")

    train_rooms, val_rooms, test_rooms = split_by_run(
        rooms,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    print(
        f"划分：train {len(train_rooms)} 房间 / "
        f"val {len(val_rooms)} 房间 / test {len(test_rooms)} 房间"
    )

    train_set = WindowDataset(train_rooms, history=args.history, stride=args.stride)
    val_set = WindowDataset(val_rooms, history=args.history, stride=args.stride)
    test_set = WindowDataset(test_rooms, history=args.history, stride=args.stride)
    print(f"窗口：train {len(train_set)} / val {len(val_set)} / test {len(test_set)}")

    # 成功头只在标签里同时存在成功与失败时才有信息量。
    # 全成功（或全失败）时它只会把 logit 推向同一个方向，白白占用容量，
    # 还会让 AUC 恒为 0.5、看起来像"辅助任务没学到东西"。
    outcomes = np.asarray(
        [np.nan if r.outcome is None else r.outcome for r in rooms], dtype=np.float32
    )
    valid_outcomes = outcomes[~np.isnan(outcomes)]
    if len(valid_outcomes) > 0 and float(valid_outcomes.std()) < 1e-6:
        print(
            f"注意：全部 {len(valid_outcomes)} 个房间的成功标签都是 "
            f"{'成功' if valid_outcomes[0] >= 0.5 else '失败'}，"
            "成功辅助头没有可学信号，本次自动关闭（lambda=0）"
        )
        args.success_weight = 0.0

    spec = ObservationSpec()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net = NavPolicyNet.build(
        frame_shape=spec.frame_shape,
        minimap_shape=spec.minimap_shape,
        action_dim=len(NAV_KEYS),
        game_features=args.game_features,
        map_features=args.map_features,
        fused_features=args.fused_features,
        hidden_size=args.hidden,
        num_layers=args.layers,
        dropout=args.dropout,
    ).to(device)
    params = sum(p.numel() for p in net.parameters())
    print(f"模型：{params / 1e6:.2f}M 参数，device={device}")

    # pos_weight 必须先统计再决定：不加统计统一加权会把常见键（右移）
    # 也一起放大，让模型过度预测移动。
    weights = positive_weights(train_set.data["labels"])
    print(
        "正样本权重："
        + "  ".join(f"{key}={weights[i]:.1f}" for i, key in enumerate(NAV_KEYS))
    )
    pos_weight = torch.from_numpy(weights).to(device)

    optimizer = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    best = -math.inf
    stale = 0
    history: list[dict] = []

    train_loader = _make_loader(train_set, args.batch, True, args.seed)
    val_loader = _make_loader(val_set, args.batch, False, args.seed)
    baseline = constant_move_dir_baseline(
        train_set.data["labels"], val_set.data["labels"]
    )

    for epoch in range(1, args.epochs + 1):
        net.train()
        total = 0.0
        batches = 0
        for batch in train_loader(epoch):
            frames = batch["frames"].to(device)
            minimaps = batch["minimaps"].to(device)
            actions = batch["actions"].to(device)
            labels = batch["labels"].to(device)
            mask = batch["mask"].to(device)
            outcome = batch["outcome"].to(device)

            logits, outcome_logits = net(frames, minimaps, actions, mask=mask)
            # 模型输出整段 [B,T,A]，但标签只有当前时刻 a_t。
            # 填充在窗口头部，当前时刻永远是最后一格。
            #
            # label_valid 排除开场 buff 段：那几帧按的是固定宏
            # （[up,up,space] / [right,right,space]），与画面无关。
            valid = batch["label_valid"].to(device).float()
            action_l = action_loss(
                current_step(logits),
                labels,
                pos_weight=pos_weight,
                sample_weight=valid,
            )
            success_l = outcome_loss(outcome_logits, outcome)

            loss = action_l + args.success_weight * success_l
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total += float(loss.item())
            batches += 1
        if batches == 0:
            # 空 loader 会让 total/1 = 0，指标也全是 0，看起来像"训练失败"
            # 而不是"数据没喂进去"。直接报错，别让它伪装成正常结果。
            raise RuntimeError(
                f"epoch {epoch} 没有产生任何 batch：数据集大小 {len(train_set)}，"
                f"batch_size {args.batch}。这是数据/切片问题，不是模型问题。"
            )
        scheduler.step()

        metrics = evaluate(net, val_loader(), device)
        metrics["epoch"] = epoch
        metrics["train_loss"] = round(total / max(1, batches), 5)
        metrics["const_baseline_move_dir"] = baseline
        history.append(metrics)
        above = metrics["move_dir_acc"] - baseline
        print(
            f"epoch {epoch:>3}  loss {metrics['train_loss']:.4f}  "
            f"按键 F1 {metrics['key_f1']:.3f} (P {metrics['key_precision']:.3f} "
            f"R {metrics['key_recall']:.3f})  "
            f"移动方向 {metrics['move_dir_acc']:.3f}"
            f"(基线 {baseline:.3f}, {above:+.3f})  "
            f"该停时停 {metrics['idle_acc']:.3f}  "
            f"成功头 AUC {metrics['outcome_auc']:.3f}"
        )

        # 选模型看"移动方向超过基线多少"，而不是绝对准确率：
        # 绝对准确率会被大量静止帧和一路向右撑高。
        score = above * 0.7 + metrics["key_f1"] * 0.3
        if score > best:
            best = score
            stale = 0
            save(out, net, args, spec, weights, metrics, summary)
        else:
            stale += 1
            if args.patience > 0 and stale >= args.patience:
                print(f"val 连续 {stale} 轮未改善，早停于 epoch {epoch}")
                break

    print(f"\n最佳验证得分 {best:.3f}（基线之上的提升），模型已保存到 {out}")

    test_loader = _make_loader(test_set, args.batch, False, args.seed)
    test_metrics = evaluate(net, test_loader(), device)
    test_baseline = constant_move_dir_baseline(
        train_set.data["labels"], test_set.data["labels"]
    )
    test_metrics["const_baseline_move_dir"] = test_baseline
    above = test_metrics["move_dir_acc"] - test_baseline

    print()
    print("=" * 66)
    print("测试集")
    print("=" * 66)
    print(
        f"  按键 F1        {test_metrics['key_f1']:.3f}"
        f"  (P {test_metrics['key_precision']:.3f} R {test_metrics['key_recall']:.3f})"
    )
    print(
        f"  移动方向准确率 {test_metrics['move_dir_acc']:.3f}"
        f"  ({test_metrics['move_frames']} 个移动帧)"
        f"  常数基线 {test_baseline:.3f}"
        f"  -> {above:+.3f}"
    )
    print(
        f"  该停时停住     {test_metrics['idle_acc']:.3f}"
        f"  ({test_metrics['idle_frames']} 个静止帧)"
    )
    print(f"  成功头 AUC     {test_metrics['outcome_auc']:.3f}")
    print()
    print("  逐键 F1（括号内是样本数，太少的键不可信）")
    for key in NAV_KEYS:
        support = test_metrics["per_key_support"][key]
        flag = "  <- 样本太少" if support < 30 else ""
        print(
            f"    {key:>6}  F1 {test_metrics['per_key_f1'][key]:.3f}"
            f"  ({support:>4} 帧){flag}"
        )
    if above <= 0.03:
        print()
        print(
            "  !! 移动方向没有明显超过常数基线：模型可能只学到了数据分布，"
            "部署前需要先确认它真的在看画面。"
        )

    report = {
        "history": args.history,
        "params": int(sum(p.numel() for p in net.parameters())),
        "data": summary,
        "split": {
            "train_rooms": len(train_rooms),
            "val_rooms": len(val_rooms),
            "test_rooms": len(test_rooms),
            "train_runs": sorted({r.run_id for r in train_rooms}),
            "val_runs": sorted({r.run_id for r in val_rooms}),
            "test_runs": sorted({r.run_id for r in test_rooms}),
        },
        "windows": {
            "train": len(train_set),
            "val": len(val_set),
            "test": len(test_set),
        },
        "best_val_score": best,
        "test": test_metrics,
        "epochs": history,
    }
    target = Path(args.report) if args.report else out / "report.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    save_manifest(out / "manifest.json", summary, spec, args.history)
    print(f"报告：{target}")
    return 0


def _make_loader(dataset: WindowDataset, batch_size: int, shuffle: bool, seed: int):
    """返回一个**每轮都能重新创建**的批迭代器工厂。

    不能直接返回 generator：generator 只能迭代一次，第二轮起训练循环和
    验证循环都会静默地拿到空序列——训练 loss 显示 0.0000（0/1 的结果），
    验证指标全部归零、AUC 退化成 0.5，而整个过程不报任何错。
    """
    import torch

    batch_size = max(1, int(batch_size))

    def factory(epoch: int = 0):
        order = np.arange(len(dataset))
        if shuffle:
            # 每轮用不同种子打乱，但同一个 seed+epoch 可复现
            np.random.default_rng(seed + epoch).shuffle(order)
        for start in range(0, len(order), batch_size):
            chosen = order[start : start + batch_size]
            if len(chosen) == 0:
                continue
            batch = dataset.batch(chosen)
            yield {
                key: torch.from_numpy(np.ascontiguousarray(value))
                for key, value in batch.items()
            }

    return factory


def constant_move_dir_baseline(train_labels: np.ndarray, eval_labels: np.ndarray) -> float:
    """常数基线的方向准确率：永远输出训练集最常见的动作向量。

    这是模型必须越过的下限。"不动"通常占一半以上，所以只看绝对准确率
    很容易被这个数字欺骗 —— 0.78 里有 0.57 是"不动"贡献的。
    """
    move_indices = [NAV_KEYS.index(key) for key in MOVE_KEYS]
    uniq, counts = np.unique(train_labels, axis=0, return_counts=True)
    most_common = uniq[int(np.argmax(counts))]
    const = np.tile(most_common, (len(eval_labels), 1))
    return round(
        float(
            (const[:, move_indices] == eval_labels[:, move_indices]).all(axis=1).mean()
        ),
        4,
    )


def evaluate(net, loader, device) -> dict:
    """验证指标。

    `move_dir_acc` 只在真值确实移动的帧上统计四向是否正确：
    全预测"不动"可以拿到很高的全局准确率，那个数字看不出模型会不会走位。
    `idle_acc` 反向统计"该停下时是否停住"，避免模型过度按键。

    两者都只在**真实导航帧**上算：开场 buff 段的按键是固定宏，
    把它算进来会虚高（那些帧"预测对了"只说明背下了施放顺序）。
    """
    import torch

    net.eval()
    tp = fp = fn = 0
    per_key_tp = np.zeros(len(NAV_KEYS))
    per_key_fp = np.zeros(len(NAV_KEYS))
    per_key_fn = np.zeros(len(NAV_KEYS))

    move_total = 0
    move_correct = 0
    idle_total = 0
    idle_correct = 0
    outcome_probs: list[float] = []
    outcome_labels: list[float] = []
    move_indices = [NAV_KEYS.index(key) for key in MOVE_KEYS]

    with torch.no_grad():
        for batch in loader:
            frames = batch["frames"].to(device)
            minimaps = batch["minimaps"].to(device)
            actions = batch["actions"].to(device)
            labels = batch["labels"].to(device)
            mask = batch["mask"].to(device)
            outcome = batch["outcome"].to(device)
            valid_label = batch["label_valid"].to(device)

            logits, outcome_logits = net(frames, minimaps, actions, mask=mask)
            # 与训练一致：只评估当前时刻，取最后一个真实帧的输出。
            # 阈值用严格大于，与推理端一致：sigmoid(0)=0.5 时不能判成按下。
            probs = torch.sigmoid(current_step(logits))
            binary = (probs > 0.5).float()

            preds = binary.cpu().numpy()
            truths = labels.cpu().numpy()
            usable = valid_label.cpu().numpy()

            preds = preds[usable]
            truths = truths[usable]
            if len(preds) == 0:
                continue

            tp += int(((preds == 1) & (truths == 1)).sum())
            fp += int(((preds == 1) & (truths == 0)).sum())
            fn += int(((preds == 0) & (truths == 1)).sum())
            for index in range(len(NAV_KEYS)):
                per_key_tp[index] += int(
                    ((preds[:, index] == 1) & (truths[:, index] == 1)).sum()
                )
                per_key_fp[index] += int(
                    ((preds[:, index] == 1) & (truths[:, index] == 0)).sum()
                )
                per_key_fn[index] += int(
                    ((preds[:, index] == 0) & (truths[:, index] == 1)).sum()
                )

            truth_move = truths[:, move_indices]
            pred_move = preds[:, move_indices]
            moved = truth_move.sum(axis=1) > 0
            move_total += int(moved.sum())
            if int(moved.sum()):
                move_correct += int(
                    (pred_move[moved] == truth_move[moved]).all(axis=1).sum()
                )
            idle = ~moved
            idle_total += int(idle.sum())
            if int(idle.sum()):
                idle_correct += int((pred_move[idle] == 0).all(axis=1).sum())

            valid_outcome = ~outcome.isnan()
            if bool(valid_outcome.any()):
                outcome_probs.extend(
                    torch.sigmoid(outcome_logits[valid_outcome]).cpu().tolist()
                )
                outcome_labels.extend(outcome[valid_outcome].cpu().tolist())

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    per_key_f1 = {}
    for index, key in enumerate(NAV_KEYS):
        p = per_key_tp[index] / max(1.0, per_key_tp[index] + per_key_fp[index])
        r = per_key_tp[index] / max(1.0, per_key_tp[index] + per_key_fn[index])
        per_key_f1[key] = round(float(2 * p * r / max(1e-9, p + r)), 3)

    return {
        "key_precision": round(float(precision), 4),
        "key_recall": round(float(recall), 4),
        "key_f1": round(float(2 * precision * recall / max(1e-9, precision + recall)), 4),
        "move_dir_acc": round(move_correct / max(1, move_total), 4),
        "idle_acc": round(idle_correct / max(1, idle_total), 4),
        "move_frames": move_total,
        "idle_frames": idle_total,
        "outcome_auc": round(_auc(outcome_probs, outcome_labels), 4),
        "outcome_count": len(outcome_labels),
        "per_key_f1": per_key_f1,
        "per_key_support": {
            key: int(per_key_tp[index] + per_key_fn[index])
            for index, key in enumerate(NAV_KEYS)
        },
    }


def _auc(probs: list[float], labels: list[float]) -> float:
    """房间级 AUC。只有一个类别时返回 0.5（无信息），不报错。

    样本很少时 AUC 会很不稳定，所以同时回报 outcome_count：
    验证集里只有 3 个房间的话，这个数字基本别当真。
    """
    positives = [p for p, label in zip(probs, labels) if label >= 0.5]
    negatives = [p for p, label in zip(probs, labels) if label < 0.5]
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def save(out: Path, net, args, spec: ObservationSpec, weights, metrics, summary) -> None:
    """保存权重与元数据。

    元数据里必须写清历史长度、观测契约、动作顺序和归一化方式：
    推理端任何一项对不上都会静默产出错误动作，而不会报错。
    """
    import torch

    out.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": net.state_dict(),
        "history": args.history,
        "observation": spec.to_dict(),
        "action_keys": list(NAV_KEYS),
        "game_features": args.game_features,
        "map_features": args.map_features,
        "fused_features": args.fused_features,
        "hidden": args.hidden,
        "layers": args.layers,
        "dropout": args.dropout,
        "pos_weight": np.asarray(weights).tolist(),
        "metrics": metrics,
    }
    torch.save(checkpoint, out / "nav_policy.pt")
    meta = {
        "schema": "dual_stream_gru_v1",
        "history": args.history,
        "observation": spec.to_dict(),
        "action_keys": list(NAV_KEYS),
        "game_features": args.game_features,
        "map_features": args.map_features,
        "fused_features": args.fused_features,
        "hidden": args.hidden,
        "layers": args.layers,
        "dropout": args.dropout,
        "normalization": "模型内部：uint8 [0,255] -> float [-1,1]，HWC -> CHW",
        "output": "4 维逐键 sigmoid（left/right/up/down，多标签可组合）；成功头仅训练用",
        "excluded_keys": "jump(space) 是 buff 键，由进房流程施放，不参与导航决策",
        "metrics": metrics,
        "data": summary,
    }
    (out / "nav_policy.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    sys.exit(main())
