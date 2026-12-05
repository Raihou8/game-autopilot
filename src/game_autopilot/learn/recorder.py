"""人工演示录制器。

设计取舍（都是为了之后不重录）：
- 按键存原始时间戳，动作对齐偏移留到建库阶段再定（人有 100-200ms 反应延迟）。
- 不发送任何输入，也不修改游戏；默认只在游戏窗口前台时记录。
- 逐帧复用 DnfPerception + 真实状态机，保证训练/推理同一套代码，避免特征偏斜。
- 每局（episode）单独一个 npz，便于剔除坏的局。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..core.capture.base import create_screen_source
from ..core.capture.window import GameWindow
from ..core.types import Frame
from ..core.vision.base import create_detector
from ..games.dnf.config import DnfConfig
from ..games.dnf.perception import DnfPerception, needs_minimap
from ..games.dnf.states import build_state_machine
from .action_space import (
    FORBIDDEN,
    VK_NAMES,
    ActionSpace,
    KeyTimeline,
    build_action_space,
    union_ability_keys,
)
from .features import (
    FEATURE_VERSION,
    CooldownTracker,
    FeatureExtractor,
    feature_spec_from_config,
    scene_channels,
)

log = logging.getLogger(__name__)

DEFAULT_OUT = Path("data/demos")

HOTKEY_TOGGLE = "f8"
HOTKEY_DISCARD = "f9"


@dataclass
class EpisodeBuffer:
    frames: list[int] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    features: list[np.ndarray] = field(default_factory=list)
    held_masks: list[int] = field(default_factory=list)
    pressed_masks: list[int] = field(default_factory=list)
    states: list[str] = field(default_factory=list)
    unknown_vks: set[int] = field(default_factory=set)
    started_at: float = 0.0
    finished: bool = False

    def __len__(self) -> int:
        return len(self.features)


def ability_cooldowns(game_config: DnfConfig, ability_keys: list[str]) -> list[float]:
    """按键 -> 冷却秒数。多角色共用同一按键时取最大值（保守，避免提前释放）。"""
    table: dict[str, float] = {}
    for role in game_config.characters.roles:
        for ability in role.abilities:
            for key in ability.keys:
                table[key] = max(table.get(key, 0.0), float(ability.cooldown))
    return [table.get(key, 0.0) for key in ability_keys]


class DemoRecorder:
    def __init__(
        self,
        core_config,
        game_config: DnfConfig,
        out_dir: Path = DEFAULT_OUT,
        require_foreground: bool = True,
        dump_grid_dir: Optional[Path] = None,
        auto_split: bool = False,
    ):
        self.core = core_config
        self.game = game_config
        self.out_dir = Path(out_dir)
        self.require_foreground = require_foreground
        # 非 None 时逐帧落场景网格预览图，用来肉眼确认通道是否有效
        self.dump_grid_dir = Path(dump_grid_dir) if dump_grid_dir else None
        # 连续录制：通关提示消失时自动结束本局并开下一局，不必手动按 F8
        self.auto_split = auto_split
        self._prompt_seen = False

        ability_keys = union_ability_keys(game_config.characters.roles)
        keys = game_config.keys
        self.action_space: ActionSpace = build_action_space(
            move_keys=(keys.move.left, keys.move.right, keys.move.up, keys.move.down),
            attack_key=keys.attack,
            jump_key=keys.jump,
            pickup_key=keys.pickup,
            ability_keys=ability_keys,
        )
        self.ability_keys = ability_keys
        # 是否纳入小地图特征由配置决定，与感知层同一个判据；
        # 用命令行开关会导致录制的特征维度和推理时的维度对不上。
        self.spec = feature_spec_from_config(
            game_config, use_minimap=needs_minimap(game_config)
        )
        self.extractor = FeatureExtractor(self.spec)
        self.cooldowns = CooldownTracker(ability_cooldowns(game_config, ability_keys))

        self.window = GameWindow(core_config.window.title)
        self.capture = None
        self.detector = None
        self.perception: Optional[DnfPerception] = None
        self.states = build_state_machine(game_config)
        self.episode: Optional[EpisodeBuffer] = None
        self.timeline = KeyTimeline()
        self._saved = 0
        self._frame_index = 0
        # 录制会话开始时间：用于给文件名和元数据打时间戳，
        # 区分不同批次（不同副本模式、不同参数）的数据。
        self._session_started = time.time()

    # ---------- 装配 ----------

    def open(self) -> None:
        if not self.window.find():
            raise RuntimeError(
                f"未找到游戏窗口：{self.core.window.title!r}；"
                "可用 `uv run autopilot --list-windows` 查看标题"
            )
        info = self.window.refresh()
        log.info(
            "窗口 %r，客户区 %dx%d —— 录制期间不要改变窗口尺寸或系统缩放",
            info.title,
            info.client_rect.width,
            info.client_rect.height,
        )
        self.capture = create_screen_source(
            backend=self.core.capture.backend,
            monitor_index=self.core.capture.monitor,
            target_fps=self.core.runtime.target_fps,
        )
        self.detector = create_detector(
            model_configs=self.core.detection.models,
            device=self.core.detection.device,
            backend=self.core.detection.backend,
            cpu_threads=self.core.detection.cpu_threads,
        )
        self.perception = DnfPerception(
            self.detector, self.game, fps=self.core.runtime.target_fps
        )
        self.out_dir.mkdir(parents=True, exist_ok=True)
        log.info("动作标签空间：%s", ", ".join(self.action_space.keys))
        log.info(
            "特征契约：版本 %d，%d 维（小地图=%s，场景网格=%dx%d）",
            FEATURE_VERSION,
            self.extractor.size,
            "开" if self.spec.use_minimap else "关",
            self.spec.scene_cols,
            self.spec.scene_rows,
        )

    def close(self) -> None:
        self.end_episode(reason="退出")
        if self.capture is not None:
            self.capture.close()
        if self.detector is not None:
            self.detector.close()

    def metadata(self) -> dict:
        return {
            "feature_version": FEATURE_VERSION,
            "feature_names": list(self.extractor.names),
            "feature_size": self.extractor.size,
            "feature_spec": self.spec.to_dict(),
            "action_keys": list(self.action_space.keys),
            "ability_keys": list(self.ability_keys),
            "forbidden_keys": sorted(FORBIDDEN),
            "target_fps": self.core.runtime.target_fps,
            "window_title": self.core.window.title,
            "use_minimap": self.spec.use_minimap,
            "dungeon_mode": self.game.dungeon.mode.value,
            "dungeon_target": self.game.dungeon.target,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "action_alignment": (
                "按键为原始时间戳；建库时用 --align-frames 决定动作对齐偏移"
            ),
        }

    # ---------- 局记录 ----------

    def start_episode(self) -> None:
        if self.episode is not None:
            self.end_episode(reason="重新开始")
        self.episode = EpisodeBuffer(started_at=time.monotonic())
        self.cooldowns = CooldownTracker(ability_cooldowns(self.game, self.ability_keys))
        # 房间计时与航位推算按局归零：它们表达的是"本房间内走了多远"，
        # 跨局累加会让新一局一开局就带着上一局的位置偏置。
        self.extractor.reset()
        self._prompt_seen = False
        log.info("开始记录新一局")

    def _session_stamp(self) -> str:
        return time.strftime("%Y%m%d_%H%M%S", time.localtime(self._session_started))

    def _episode_path(self, index: int) -> Path:
        """每局文件名带录制会话时间戳，绝不覆盖已有文件。

        之前用 episode_0000 递增命名，换个会话重新录制就从 0 开始，
        把上一次的数据静默覆盖掉——两批不同录制参数的数据混在一起，
        而且没有任何报错。
        """
        stamp = self._session_stamp()
        base = self.out_dir / f"episode_{stamp}_{index:04d}"
        target = base.with_suffix(".npz")
        if target.exists():
            # 同一秒内重名（极少见）：加后缀而不是覆盖
            for suffix in range(1, 1000):
                candidate = self.out_dir / f"episode_{stamp}_{index:04d}_{suffix}.npz"
                if not candidate.exists():
                    return candidate
            raise RuntimeError(f"无法为第 {index} 局找到未占用的文件名")
        return target

    def discard_episode(self) -> None:
        if self.episode is not None:
            log.info("放弃当前局（%d 帧）", len(self.episode))
        self.episode = None

    def end_episode(self, reason: str = "") -> Optional[Path]:
        episode = self.episode
        self.episode = None
        if episode is None:
            return None
        if len(episode) < 30:
            log.info("这局只有 %d 帧，丢弃", len(episode))
            return None
        if not episode.finished:
            log.warning(
                "这局没看到通关提示（%s），已保存但建库时建议剔除",
                reason or "未完成",
            )
        index = self._saved
        self._saved += 1
        target = self._episode_path(index)
        np.savez_compressed(
            target,
            frames=np.asarray(episode.frames, dtype=np.int64),
            timestamps=np.asarray(episode.timestamps, dtype=np.float64),
            features=np.stack(episode.features),
            held=np.asarray(episode.held_masks, dtype=np.int64),
            pressed=np.asarray(episode.pressed_masks, dtype=np.int64),
            states=np.asarray(episode.states, dtype="U24"),
            finished=np.asarray([episode.finished]),
            unknown_vks=np.asarray(sorted(episode.unknown_vks), dtype=np.int64),
        )
        if episode.unknown_vks:
            log.warning(
                "本局出现未映射的虚拟键码 %s，请确认是否为需要的键",
                sorted(episode.unknown_vks),
            )
        # 元数据按会话命名：不同批次的副本模式/参数可能不同，
        # 覆盖会让建库阶段拿错特征契约去校验旧数据。
        meta_name = f"dataset_meta_{self._session_stamp()}.json"
        (self.out_dir / meta_name).write_text(
            json.dumps(self.metadata(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # 同时维护一个"最新批次"指针，工具脚本默认读它
        (self.out_dir / "dataset_meta.json").write_text(
            json.dumps(
                {**self.metadata(), "batch": meta_name},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        duration = (
            episode.timestamps[-1] - episode.timestamps[0]
            if len(episode.timestamps) > 1
            else 0.0
        )
        log.info("已保存 %s（%d 帧，%.1f 秒）", target.name, len(episode), duration)
        return target

    # ---------- 按键 ----------

    def on_key(self, event) -> None:
        name = VK_NAMES.get(event.vk)
        self.timeline.add(event.timestamp, event.vk, event.down)
        if not event.down:
            return
        if name == HOTKEY_TOGGLE:
            if self.episode is None:
                self.start_episode()
            else:
                self.end_episode(reason="手动结束")
        elif name == HOTKEY_DISCARD:
            self.discard_episode()
        elif name is None and self.episode is not None:
            if name not in FORBIDDEN:
                self.episode.unknown_vks.add(event.vk)

    # ---------- 主循环 ----------

    def run(self) -> None:
        interval = 1.0 / max(1, self.core.runtime.target_fps)
        if self.auto_split:
            log.info(
                "连续录制：%s 开始（之后每局自动切分，不需要再按），%s 放弃当前局，Ctrl+C 退出",
                HOTKEY_TOGGLE.upper(),
                HOTKEY_DISCARD.upper(),
            )
        else:
            log.info(
                "录制中：%s 开始/结束一局，%s 放弃当前局，Ctrl+C 退出",
                HOTKEY_TOGGLE.upper(),
                HOTKEY_DISCARD.upper(),
            )
        if self.dump_grid_dir is not None:
            log.info("场景网格预览写入：%s", self.dump_grid_dir)
        try:
            while True:
                loop_start = time.perf_counter()
                if self.require_foreground and not self.window.is_foreground():
                    time.sleep(interval)
                    continue
                self._tick()
                remaining = interval - (time.perf_counter() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)
        except KeyboardInterrupt:
            log.info("收到 Ctrl+C，退出录制")

    def _dump_grid(self, image, stamp: float) -> None:
        """把场景网格画成一张预览图，用来确认通道是否反映柱子和门。

        这是调试通道，不参与训练：可走网格看起来是噪声的话，
        后续任何模型改动都没有意义，先修感知。
        """
        if self.dump_grid_dir is None:
            return
        import cv2

        _, walkable = scene_channels(image, self.spec)
        grid = walkable.reshape(self.spec.scene_rows, self.spec.scene_cols)
        canvas = (grid * 255.0).astype(np.uint8)
        canvas = cv2.resize(
            canvas,
            (self.spec.scene_cols * 24, self.spec.scene_rows * 24),
            interpolation=cv2.INTER_NEAREST,
        )
        canvas = cv2.applyColorMap(canvas, cv2.COLORMAP_VIRIDIS)
        target = self.dump_grid_dir / f"grid_{int(stamp * 1000) % 100000:05d}.png"
        cv2.imwrite(str(target), canvas)

    def _tick(self) -> None:
        episode = self.episode
        if episode is None:
            return
        try:
            rect = self.window.client_screen_rect()
            image = self.capture.capture_region(rect.as_region())
        except Exception as error:
            log.warning("捕获失败：%s", error)
            return

        now = time.monotonic()
        self._frame_index += 1
        frame = Frame(image=image, index=self._frame_index, captured_at=now)
        try:
            obs = self.perception.observe(frame)
        except Exception as error:
            log.warning("感知失败：%s", error)
            return

        state = self.states.update(obs).value
        held_vk, pressed_vk = self.timeline.advance(now)
        held_names = {VK_NAMES[vk] for vk in held_vk if vk in VK_NAMES}
        pressed_names = {VK_NAMES[vk] for vk in pressed_vk if vk in VK_NAMES}

        # 顺序必须和推理端一致：先标记本帧新按下的技能键，再推进时钟，
        # 最后取 normalized()。反过来会让冷却通道恒定差一帧。
        self._mark_cooldowns(pressed_names, now)
        self.cooldowns.advance(now)

        feature = self.extractor.extract(
            obs,
            state=state,
            image=image,
            cooldowns=self.cooldowns.normalized(),
            held_keys=held_names,
            now=now,
        )
        episode.frames.append(self._frame_index)
        episode.timestamps.append(now)
        episode.features.append(feature)
        episode.held_masks.append(self.action_space.encode(held_names))
        episode.pressed_masks.append(self.action_space.encode(pressed_names))
        episode.states.append(state)
        if "continue_prompt" in obs.ui:
            episode.finished = True
            self._prompt_seen = True
        elif self._prompt_seen and self.auto_split:
            # 通关提示消失 = 已经按了继续键进入下一局。
            # 此时自动切分，不必每局手动按 F8。
            self._prompt_seen = False
            self.end_episode(reason="自动切分")
            self.start_episode()
            return
        if self.dump_grid_dir is not None and len(episode.frames) % 15 == 0:
            try:
                self.dump_grid_dir.mkdir(parents=True, exist_ok=True)
                self._dump_grid(image, now)
            except Exception as error:
                log.debug("网格预览写入失败：%s", error)

    def _mark_cooldowns(self, pressed_names: set[str], now: float) -> None:
        index = self.action_space.index()
        for key in pressed_names:
            slot = index.get(key)
            if slot is None:
                continue
            try:
                ability_index = self.ability_keys.index(key)
            except ValueError:
                continue
            self.cooldowns.mark(ability_index, now)

    def summary(self) -> dict:
        return {
            "episodes": self._saved,
            "action_space": self.action_space.to_dict(),
            "feature_size": self.extractor.size,
        }


def _profile_path(name: Optional[str]) -> Optional[Path]:
    """档位名 -> 配置文件路径；留空返回 None（用配置里的默认档）。

    档位文件不存在时直接报出可用档位，而不是把名字当路径抛「文件不存在」。
    """
    if not name:
        return None
    from ..app.config_loader import project_root

    root = project_root()
    path = root / "config" / "profiles" / f"{name}.yaml"
    if not path.is_file():
        available = sorted(
            item.stem for item in (root / "config" / "profiles").glob("*.yaml")
        )
        raise SystemExit(
            f"未知档位 {name!r}；可用档位：{', '.join(available) or '（无）'}"
        )
    return path


def _write_overrides(params) -> Path:
    """把 --mode / --white-map 写成临时覆盖文件，不改仓库里的配置。

    直接改 config/games/dnf/default.yaml 会让「录制用的模式」和
    「跑图用的模式」互相污染，而两者经常不一样。
    """
    import tempfile

    import yaml

    game: dict = {}
    if params.mode:
        game["dungeon"] = {"mode": params.mode}
    if params.white_map:
        white_map = game.setdefault("white_map", {})
        white_map["navigation"] = params.white_map

    handle = tempfile.NamedTemporaryFile(
        "w", suffix=".yaml", delete=False, encoding="utf-8"
    )
    with handle:
        yaml.safe_dump({"dnf": game}, handle, allow_unicode=True)
    return Path(handle.name)


def main(argv: list[str] | None = None) -> int:
    from ..app.config_loader import load_config

    parser = argparse.ArgumentParser(description="录制人工演示数据（只录刷图过程）")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--config", "-c", default=None)
    parser.add_argument(
        "--profile",
        default=None,
        help="硬件档（high=30fps+CUDA / cpu=10fps+ONNX）；留空用配置里的值",
    )
    parser.add_argument(
        "--mode",
        default=None,
        choices=("abyss", "white_map"),
        help="副本模式；白图录制必须用 white_map，否则特征里没有小地图通道",
    )
    parser.add_argument(
        "--white-map",
        default=None,
        choices=("doors", "rooms"),
        help="白图导航方式（配合 --mode white_map）",
    )
    parser.add_argument(
        "--allow-background", action="store_true", help="不要求游戏窗口在前台"
    )
    parser.add_argument(
        "--auto-split",
        action="store_true",
        help="连续录制：通关提示消失时自动切分到下一局，只需按一次 F8 开始",
    )
    parser.add_argument(
        "--dump-grid",
        default=None,
        help="逐帧落场景网格预览图到该目录（确认可走区域是否有效）",
    )
    params = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    explicit = Path(params.config) if params.config else None
    temporary: Optional[Path] = None
    if params.mode or params.white_map:
        temporary = _write_overrides(params)
        explicit = temporary
    # load_config 的 profile 参数要的是文件路径，不是档位名；
    # 名字 -> 路径的映射是 config/profiles/<name>.yaml。
    profile_path = _profile_path(params.profile)
    try:
        loaded = load_config(explicit=explicit, profile=profile_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    mode = loaded.game.dungeon.mode.value
    log.info(
        "录制配置：profile=%s 模式=%s 白图导航=%s 目标帧率=%d",
        params.profile or "配置默认",
        mode,
        loaded.game.white_map.navigation,
        loaded.core.runtime.target_fps,
    )
    # 白图数据必须带小地图通道，否则整条导航特征恒为零——这批数据看起来
    # 完全正常，只会让模型学不到"看小地图找路"。默认配置是 abyss，
    # 忘了加 --mode white_map 就会静默录出废数据。
    if mode != "white_map":
        log.warning(
            "当前副本模式是 %s，特征里不会有小地图通道。"
            "要录白图请显式加 --mode white_map --white-map doors",
            mode,
        )

    recorder = DemoRecorder(
        loaded.core,
        loaded.game,
        out_dir=Path(params.out),
        require_foreground=not params.allow_background,
        dump_grid_dir=Path(params.dump_grid) if params.dump_grid else None,
        auto_split=params.auto_split,
    )
    recorder.open()

    from .keyboard_hook import KeyboardRecorder

    keyboard = KeyboardRecorder(on_event=recorder.on_key)
    keyboard.start()
    log.info("键盘钩子已启动（已过滤注入事件）")
    try:
        recorder.run()
    finally:
        keyboard.stop()
        recorder.close()
        log.info("录制结束：%s", json.dumps(recorder.summary(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
