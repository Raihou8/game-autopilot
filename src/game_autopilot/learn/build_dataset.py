"""建库：把逐局 npz 转成可训练的张量，并检测动作对齐偏移。

分开做的理由：动作对齐偏移（人有反应延迟）只能靠数据估计，不能靠猜。
如果录制时就把偏移写死，调参就得重录。这里离线扫一遍候选偏移，
用"动作与画面变化的相关性"挑最优值。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .action_space import ActionSpace

DEFAULT_DEMOS = Path("data/demos")
DEFAULT_OUT = Path("data/dataset_v2")


@dataclass
class Episode:
    features: np.ndarray
    held: np.ndarray
    pressed: np.ndarray
    states: np.ndarray
    timestamps: np.ndarray
    finished: bool

    def __len__(self) -> int:
        return len(self.features)


def load_episodes(source: Path) -> tuple[list[Episode], dict]:
    meta_path = source / "dataset_meta.json"
    if not meta_path.is_file():
        raise SystemExit(f"缺少 {meta_path}；请先用 tools/record_demos.py 录制")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    episodes: list[Episode] = []
    warnings: list[str] = []
    for path in sorted(source.glob("episode_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            features = data["features"].astype(np.float32)
            if features.ndim != 2:
                raise SystemExit(f"{path.name} 的 features 维度异常：{features.shape}")
            expected = meta.get("feature_size")
            if expected is not None and features.shape[1] != int(expected):
                raise SystemExit(
                    f"{path.name} 特征维度 {features.shape[1]} 与 dataset_meta.json "
                    f"的 {expected} 不一致；这批录制来自不同版本的特征契约，"
                    "不能混在一起训练"
                )
            episodes.append(
                Episode(
                    features=features,
                    held=data["held"].astype(np.int64),
                    pressed=data["pressed"].astype(np.int64),
                    states=data["states"],
                    timestamps=data["timestamps"],
                    finished=bool(data["finished"][0]) if "finished" in data else False,
                )
            )
        # 小地图恒零 = 录制时没进白图模式。这类数据看起来完全正常，
        # 只会让模型学不到"看小地图找路"，必须在建库阶段就喊出来。
        if meta.get("use_minimap") and "minimap_valid" in (meta.get("feature_names") or []):
            column = meta["feature_names"].index("minimap_valid")
            if float(episodes[-1].features[:, column].mean()) < 0.01:
                warnings.append(path.name)
    if not episodes:
        raise SystemExit(f"{source} 下没有 episode_*.npz")
    if warnings:
        raise SystemExit(
            f"以下录制的小地图通道恒为零，说明录制时没有启用白图模式：\n  "
            + "\n  ".join(warnings)
            + "\n请用 --mode white_map --white-map doors 重新录制，或删除这些文件"
        )
    return episodes, meta


def shift_actions(values: np.ndarray, offset: int) -> np.ndarray:
    """把第 t 帧的动作换成 t+offset 帧的，即"看这一帧时人准备做的动作"。

    末尾不足 offset 的帧用最后一个动作填充，避免出现全零的假"松手"标签。
    """
    if offset < 0:
        raise ValueError("偏移必须非负（向未来取）")
    if offset == 0:
        return values.copy()
    length = len(values)
    if offset >= length:
        return np.repeat(values[-1:], length, axis=0)
    tail = np.repeat(values[-1:], offset, axis=0)
    return np.concatenate([values[offset:], tail], axis=0)


def alignment_score(
    features: np.ndarray, actions: np.ndarray, offset: int
) -> float:
    """用画面变化与按键变化的一致性给偏移打分，越高越可信。

    不需要真值：人在"按键之前"画面里已经出现了触发按键的线索（敌人靠近、
    门出现）。偏移太小，特征里还没有线索，模型只能学到噪声。
    """
    if offset == 0:
        shifted = actions
    else:
        shifted = np.concatenate([actions[offset:], np.repeat(actions[-1:], offset)])
    if len(shifted) < 8:
        return 0.0
    motion = np.abs(np.diff(features, axis=0)).mean(axis=1)
    press = (np.diff(shifted.astype(np.int64)) != 0).astype(np.float32)
    if press.std() < 1e-6 or motion.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(motion, press)[0, 1])


def choose_alignment(
    episodes: list[Episode], candidates: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 8)
) -> tuple[int, dict[int, float]]:
    scores: dict[int, float] = {}
    for offset in candidates:
        values = []
        for episode in episodes:
            if len(episode) <= max(offset, 8):
                continue
            values.append(alignment_score(episode.features, episode.held, offset))
        scores[offset] = float(np.mean(values)) if values else 0.0
    best = max(scores, key=lambda key: scores[key]) if scores else 0
    return best, scores


def summarize(episodes: list[Episode], space: ActionSpace) -> dict:
    total = sum(len(episode) for episode in episodes)
    duration = sum(
        float(episode.timestamps[-1] - episode.timestamps[0])
        for episode in episodes
        if len(episode.timestamps) > 1
    )
    per_key = {}
    for index, key in enumerate(space.keys):
        bit = 1 << index
        presses = sum(
            int((np.bitwise_and(episode.pressed, bit) != 0).sum())
            for episode in episodes
        )
        holds = sum(
            int((np.bitwise_and(episode.held, bit) != 0).sum()) for episode in episodes
        )
        per_key[key] = {"presses": presses, "held_frames": holds}
    unfinished = sum(1 for episode in episodes if not episode.finished)
    return {
        "episodes": len(episodes),
        "frames": total,
        "seconds": round(duration, 1),
        "unfinished_episodes": unfinished,
        "per_key": per_key,
    }


def build(
    source: Path,
    out: Path,
    align_frames: int | None = None,
    drop_unfinished: bool = True,
    min_episode_frames: int = 60,
) -> dict:
    episodes, meta = load_episodes(source)
    space = ActionSpace(tuple(meta["action_keys"]))

    kept: list[Episode] = []
    for episode in episodes:
        if len(episode) < min_episode_frames:
            continue
        if drop_unfinished and not episode.finished:
            continue
        kept.append(episode)
    if not kept:
        raise SystemExit("剔除后没有可用数据：检查录制质量或放宽 --keep-unfinished")

    if align_frames is None:
        align_frames, scores = choose_alignment(kept)
        print(f"自动选择动作对齐：{align_frames} 帧  {scores}")
    else:
        scores = {align_frames: 0.0}

    names = meta["feature_names"]
    feature_blocks, held_blocks, pressed_blocks, state_blocks = [], [], [], []
    for episode in kept:
        feature_blocks.append(episode.features)
        held_blocks.append(shift_actions(episode.held, align_frames))
        pressed_blocks.append(shift_actions(episode.pressed, align_frames))
        state_blocks.append(episode.states)

    features = np.concatenate(feature_blocks).astype(np.float32)
    held = np.concatenate(held_blocks).astype(np.int64)
    pressed = np.concatenate(pressed_blocks).astype(np.int64)
    states = np.concatenate(state_blocks)

    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std[std < 1e-6] = 1.0

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "dataset.npz",
        features=features,
        held=held,
        pressed=pressed,
        states=states,
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
    )
    stats = summarize(kept, space)
    manifest = {
        **meta,
        "feature_names": names,
        "action_keys": list(space.keys),
        "align_frames": align_frames,
        "alignment_scores": scores,
        "dropped_episodes": len(episodes) - len(kept),
        "frames": int(features.shape[0]),
        "stats": stats,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把录制数据建成训练集")
    parser.add_argument("--demos", default=str(DEFAULT_DEMOS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument(
        "--align-frames", type=int, default=None, help="动作对齐偏移帧数（默认自动估计）"
    )
    parser.add_argument(
        "--keep-unfinished", action="store_true", help="保留没走到通关提示的局"
    )
    parser.add_argument("--min-frames", type=int, default=60)
    args = parser.parse_args(argv)

    manifest = build(
        Path(args.demos),
        Path(args.out),
        align_frames=args.align_frames,
        drop_unfinished=not args.keep_unfinished,
        min_episode_frames=args.min_frames,
    )
    stats = manifest["stats"]
    print(
        f"完成：{stats['episodes']} 局 / {stats['frames']} 帧 / "
        f"{stats['seconds']} 秒，丢弃 {manifest['dropped_episodes']} 局"
    )
    if stats["unfinished_episodes"]:
        print(f"注意：仍含 {stats['unfinished_episodes']} 局未完成通关")
    print("每个按键的按下次数：")
    for key, counts in stats["per_key"].items():
        print(f"  {key:>12} 按下 {counts['presses']:>7}  按住 {counts['held_frames']:>8}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
