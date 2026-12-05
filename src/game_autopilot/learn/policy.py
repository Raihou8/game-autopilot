"""学习策略：特征 -> 按键掩码 -> 真实键事件。

接入方式与 AbyssPolicy 平级（core/ports.py 的 Policy 协议），可以 A/B 对比。
关键点：
- 动作是"当前应该按住哪些键"，执行时只发差量（新按下的按下、不再按住的抬起），
  这样长按移动和同时按键才表达得出来。
- 通关/取消键永远不在动作空间里，避免模型误按吞掉一次通关。
- 头槽位映射从 policy.meta.json 读，不靠猜：训练时方向位已从按键头剔除，
  索引对不上会静默按错键。
- 推理失败/置信度低/失焦后回退确定性策略；BC 不知道自己错了，必须有兜底。
"""

from __future__ import annotations

import json
import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..core.actions import Action, Attack, Move, Press
from ..core.session import StepContext
from ..core.types import Direction
from ..games.dnf.config import DnfConfig
from ..games.dnf.states import GameState
from .action_space import ActionSpace
from .features import (
    AXIS_CLASSES,
    AXIS_NEGATIVE,
    AXIS_POSITIVE,
    FEATURE_VERSION,
    CooldownTracker,
    FeatureExtractor,
    FeatureSpec,
    state_label,
)

log = logging.getLogger(__name__)

NO_DIRECTION = "none"

# 时序集成最多保留多少条重叠预测；太大响应变慢，太小平滑不足。
MAX_PENDING_CHUNKS = 8


@dataclass
class LearnedPolicyConfig:
    model_path: str = ""
    meta_path: str = ""
    confidence_threshold: float = 0.4
    hold_threshold: float = 0.5
    allow_states: tuple[str, ...] = (
        GameState.COMBAT.value,
        GameState.PLAYING.value,
        GameState.TRANSITIONING.value,
    )


@dataclass
class HeadLayout:
    """模型两个头的槽位含义。"""

    direction_keys: tuple[str, ...]
    key_slots: tuple[str, ...]

    @classmethod
    def from_meta(cls, meta: dict) -> "HeadLayout":
        return cls(
            direction_keys=tuple(meta["direction_keys"]),
            key_slots=tuple(meta["key_slots"]),
        )


class LearnedPolicy:
    """直接驱动键盘差量，tick 返回空动作列表。

    不使用语义动作：语义动作每帧一个动作，无法表达同时按键和取消后摇，
    机械感正是从这里来的。
    """

    def __init__(
        self,
        config: DnfConfig,
        controller,
        action_space: ActionSpace,
        feature_spec: FeatureSpec,
        settings: LearnedPolicyConfig,
        fallback=None,
        log_: Optional[logging.Logger] = None,
        target_fps: int = 30,
    ):
        self.config = config
        self.controller = controller
        self.action_space = action_space
        self.spec = feature_spec
        self.settings = settings
        self.fallback = fallback
        self.log = log_ or log
        self.extractor = FeatureExtractor(feature_spec)
        self._target_fps = max(int(target_fps or 30), 1)

        self._ability_keys = union_ability_keys(config)
        move = config.keys.move
        self._move_keys: tuple[str, str, str, str] = (
            move.left,
            move.right,
            move.up,
            move.down,
        )
        self.cooldowns = CooldownTracker(
            [cooldown_for(config, key) for key in self._ability_keys]
        )

        self._held: set[str] = set()
        self._pressed_this_tick: set[str] = set()
        self._last_tick_at: Optional[float] = None
        self._target_fps = 30
        self._chunk = 1
        self._pending: list[list] = []
        self._runner = None
        self._layout: Optional[HeadLayout] = None
        self._mean = np.zeros(feature_spec.size, dtype=np.float32)
        self._std = np.ones(feature_spec.size, dtype=np.float32)
        self._frames = 1
        self._history: deque[np.ndarray] = deque(maxlen=1)
        self._predictions = 0
        self._fallbacks = 0
        self._active = False
        self._mimic = False
        self._shadow_frames = 0
        self._shadow_low_conf = 0
        self._shadow_idle = 0
        self._shadow_agreement = 0.0
        self._shadow_path: Optional[Path] = None
        self._shadow_limit = 0

    # ---------- 模型 ----------

    def load(self) -> None:
        if not self.settings.model_path:
            raise ValueError("learned.model_path 未配置")
        model_path = Path(self.settings.model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"模型不存在：{model_path}")

        meta_path = Path(self.settings.meta_path) if self.settings.meta_path else (
            model_path.with_suffix(".meta.json")
        )
        if not meta_path.is_file():
            raise FileNotFoundError(f"缺少模型元数据：{meta_path}（训练时会自动生成）")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        names = tuple(meta.get("feature_names") or ())
        if names and names != self.extractor.names:
            raise ValueError(
                "特征契约与模型不一致：模型训练时的特征顺序和当前代码不同，"
                "必须用同一版本代码重新录制/训练，否则线上会静默按错键"
            )
        model_version = meta.get("feature_version")
        if model_version is not None and int(model_version) != FEATURE_VERSION:
            raise ValueError(
                f"特征版本不一致：模型 {model_version}，代码 {FEATURE_VERSION}；"
                "重新录制并训练，不要试图兼容"
            )
        self._layout = HeadLayout.from_meta(meta)

        # 训练时特征做过标准化；推理不套同一组 mean/std 等于喂错数据，
        # 而且不会报错，只会表现成"模型很笨"。
        mean = meta.get("mean")
        std = meta.get("std")
        if mean is None or std is None:
            raise ValueError("模型元数据缺少 mean/std，无法保证与训练一致")
        self._mean = np.asarray(mean, dtype=np.float32)
        self._std = np.asarray(std, dtype=np.float32)
        if self._mean.shape[0] != self.spec.size:
            raise ValueError(
                f"mean 维度 {self._mean.shape[0]} 与特征维度 {self.spec.size} 不一致"
            )
        self._frames = int(meta.get("frames") or 1)
        self._chunk = max(int(meta.get("chunk") or 1), 1)
        self._history = deque(maxlen=self._frames)
        self._pending.clear()

        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self._runner = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
        # 必须用注入的 logger：模块级 log 没有 handler，打了等于没打，
        # 加载成功/失败都看不见。
        self.log.info(
            "学习策略已加载：%s（providers=%s，特征 %d 维，按键头 %d 槽，分块 %d）",
            model_path.name,
            self._runner.get_providers(),
            self.spec.size,
            len(self._layout.key_slots),
            self._chunk,
        )

    def predict(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回 (x 轴 logits 分块，y 轴 logits 分块，按键概率分块)。

        模型输入是连续 frames 帧展平，所以这里维护一个滑动窗口；
        窗口未填满时用最早的一帧补齐，避免开头几帧维度不对。

        输出是 chunk 长度的分块：v1 只取 `[0]` 逐帧执行，等于付出分块训练
        成本却退化成最朴素的 BC。分块必须交给 `_ensemble` 做时序集成。
        """
        if self._runner is None:
            raise RuntimeError("模型未加载")
        normalized = (features.astype(np.float32) - self._mean) / self._std
        self._history.append(normalized)
        while len(self._history) < self._frames:
            self._history.appendleft(normalized)
        stacked = np.stack(self._history)[None, ...]
        input_meta = self._runner.get_inputs()[0]
        axis_x, axis_y, actions = self._runner.run(None, {input_meta.name: stacked})
        slots = len(self._layout.key_slots)
        return (
            np.asarray(axis_x, dtype=np.float32).reshape(-1, self._chunk, AXIS_CLASSES)[0],
            np.asarray(axis_y, dtype=np.float32).reshape(-1, self._chunk, AXIS_CLASSES)[0],
            np.asarray(actions, dtype=np.float32).reshape(-1, self._chunk, slots)[0],
        )

    def _ensemble(
        self,
        axis_x_chunk: np.ndarray,
        axis_y_chunk: np.ndarray,
        action_chunk: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """时序集成：把多次预测里指向同一帧的结果平均。

        单帧贪心执行会让分块训练白做，而且动作会逐帧抖动；平均多条
        重叠预测是 ACT 的标准做法，平滑和响应能同时拿到。
        """
        self._pending.append([axis_x_chunk, axis_y_chunk, action_chunk, 0])
        while len(self._pending) > MAX_PENDING_CHUNKS:
            self._pending.pop(0)

        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        for entry in self._pending:
            index = entry[3]
            if index < len(entry[0]):
                xs.append(entry[0][index])
                ys.append(entry[1][index])
                actions.append(entry[2][index])
            entry[3] += 1
        self._pending = [entry for entry in self._pending if entry[3] < len(entry[0])]
        if not xs:
            raise RuntimeError("分块队列为空")
        return (
            np.mean(xs, axis=0),
            np.mean(ys, axis=0),
            np.mean(actions, axis=0),
        )

    # ---------- Policy 协议 ----------

    def on_run_start(self) -> None:
        try:
            self.load()
        except Exception as error:
            self.log.error("学习策略加载失败，将完全回退确定性策略：%s", error)
            self._runner = None
            self._layout = None
        self._held.clear()
        self._pressed_this_tick.clear()
        self._last_tick_at = None
        self._pending.clear()
        self._history.clear()
        self._predictions = 0
        self._fallbacks = 0

    def on_run_end(self, reason: str) -> None:
        self.release()

    def on_enter_state(self, state: str, ctx: StepContext) -> None:
        if state not in self.settings.allow_states:
            self.release()

    def on_exit_state(self, state: str, ctx: StepContext) -> None:
        pass

    def tick(self, ctx: StepContext) -> Sequence[Action]:
        if not ctx.io.is_foreground():
            # 运行时会在失焦时释放物理按键；本地状态必须同步清空，
            # 否则回到前台后以为还按着，差量不会再按下。
            self._held.clear()
            return []

        self._sync_after_gap(ctx.frame.captured_at)

        if ctx.state not in self.settings.allow_states:
            self.release()
            return self._fallback(ctx)

        if self._runner is None or self._layout is None:
            return self._fallback(ctx)

        prediction = self._predict_frame(ctx)
        if prediction is None:
            self._fallbacks += 1
            return self._fallback(ctx)

        axis_x, axis_y, key_probs = prediction
        desired = self._decode(axis_x, axis_y, key_probs)

        if self._mimic:
            # 影子模式：跑推理、记分歧，但把控制权完全交给确定性策略。
            # 用分歧率判断数据够不够，比让模型线上乱打便宜得多。
            actions = self._fallback(ctx)
            self._record_shadow(desired, actions)
            return actions

        if desired is None:
            self._fallbacks += 1
            return self._fallback(ctx)

        self._apply(desired)
        self._predictions += 1
        return []

    def _predict_frame(self, ctx: StepContext):
        # 与录制端完全同一顺序：先标记本帧新按下的技能键，再推进时钟，
        # 最后取 normalized()。v1 这里从不 mark，冷却通道在推理时恒为 0，
        # 训练时却随时间变化，模型表现成"很笨"但不报错。
        now = ctx.frame.captured_at
        for key in self._newly_pressed():
            self.cooldowns.mark_key(key, now, self._ability_keys)
        self.cooldowns.advance(now)

        features = self.extractor.extract(
            ctx.obs,
            state=state_label(ctx.state),
            image=ctx.frame.image,
            cooldowns=self.cooldowns.normalized(),
            held_keys=self._held,
            now=now,
        )
        try:
            chunks = self.predict(features)
            return self._ensemble(*chunks)
        except Exception as error:
            self.log.warning("学习策略推理失败：%s", error)
            return None

    def _sync_after_gap(self, now: float) -> None:
        """暂停/恢复后同步本地按键状态。

        运行时暂停时会 release_all() 抬起物理按键，但主循环不再调用 tick，
        策略仍以为键按着；恢复后差量算出来是空集，角色从此站着不动。
        用帧间隔识别这种中断：正常帧间隔远小于该阈值。
        """
        gap_limit = 1.0 / max(1, self._target_fps) * 4.0
        if self._last_tick_at is not None and now - self._last_tick_at > gap_limit:
            self._held.clear()
        self._last_tick_at = float(now)

    def _newly_pressed(self) -> set[str]:
        """本帧相对上一帧新按下的键，用于冷却记账。"""
        return set(self._pressed_this_tick)

    def _decode(
        self,
        axis_x: np.ndarray,
        axis_y: np.ndarray,
        key_probs: np.ndarray,
    ) -> Optional[set[str]]:
        """两个移动轴各 argmax，按键按阈值多标签。

        轴分离后斜向天然成立（x=右, y=上 同时非零），也不会出现
        up+down 这种非法组合。置信度不足时返回 None，交给回退策略。

        类别编码必须来自 features 里的共享常量：训练端和推理端各写一份
        字面量时，方向曾经是相反的（模型想按左、实际按右），而且不报错。
        """
        x_confidence = float(axis_x.max())
        y_confidence = float(axis_y.max())
        if max(x_confidence, y_confidence) < self.settings.confidence_threshold:
            return None

        desired: set[str] = set()
        left, right, up, down = self._move_keys

        choice_x = int(np.argmax(axis_x))
        if choice_x == AXIS_POSITIVE:
            desired.add(right)
        elif choice_x == AXIS_NEGATIVE:
            desired.add(left)

        choice_y = int(np.argmax(axis_y))
        if choice_y == AXIS_POSITIVE:
            desired.add(down)
        elif choice_y == AXIS_NEGATIVE:
            desired.add(up)

        threshold = self.settings.hold_threshold
        for slot, key in enumerate(self._layout.key_slots):
            if float(key_probs[slot]) >= threshold:
                desired.add(key)
        # 按键头理论上学不到方向位（训练时已剔除），但元数据被手改过时
        # 这里必须拦住，否则会和多轴头打架。
        for key in (left, right, up, down):
            if key not in desired:
                continue
            allowed = (
                (key == right and choice_x == AXIS_POSITIVE)
                or (key == left and choice_x == AXIS_NEGATIVE)
                or (key == down and choice_y == AXIS_POSITIVE)
                or (key == up and choice_y == AXIS_NEGATIVE)
            )
            if not allowed:
                desired.discard(key)
        return desired

    def _apply(self, desired: set[str]) -> None:
        """只发差量，长按状态跨帧保持。"""
        pressed = desired - self._held
        released = self._held - desired
        for key in released:
            self._safe_up(key)
        for key in pressed:
            self._safe_down(key)
        self._held = set(desired)
        self._pressed_this_tick = set(pressed)

    def _safe_down(self, key: str) -> None:
        try:
            self.controller.key_down(key)
        except Exception as error:
            self.log.warning("按下 %s 失败：%s", key, error)

    def _safe_up(self, key: str) -> None:
        try:
            self.controller.key_up(key)
        except Exception as error:
            self.log.warning("抬起 %s 失败：%s", key, error)

    def enable_mimic(self) -> None:
        self._mimic = True

    def configure_shadow(self, path: Optional[Path], limit: int = 0) -> None:
        """设置影子明细输出文件与帧数上限。

        上限用于「只想跑一局看分歧」的场景：到点自动停止推理，
        避免在确定性策略跑图期间一直空转浪费算力。
        """
        self._shadow_path = Path(path) if path else None
        self._shadow_limit = max(0, int(limit))
        if self._shadow_path is not None:
            self._shadow_path.parent.mkdir(parents=True, exist_ok=True)
            self._shadow_path.write_text("", encoding="utf-8")

    def _record_shadow(
        self, desired: Optional[set[str]], actions: Sequence[Action]
    ) -> None:
        """影子模式：对比模型意图与确定性策略这一帧真正发出的动作。

        分歧率高说明模型没见过这类局面（数据不够），
        比直接上线跑一遍才发现要便宜得多。

        除了分轴看方向是否一致，还把每一帧的明细写进 JSONL：
        光看一个总分歧率无法定位"哪种局面不会"。
        """
        self._shadow_frames += 1
        reference = self._reference_keys(actions)

        if desired is None:
            self._shadow_low_conf += 1
            self._write_shadow_row(None, reference)
            return
        if not desired:
            self._shadow_idle += 1
        score = self._shadow_score(desired, reference)
        self._shadow_agreement += score
        self._write_shadow_row(desired, reference)

        if self._shadow_frames % 150 == 0:
            scored = max(1, self._shadow_frames - self._shadow_low_conf)
            disagree = self._shadow_frames - self._shadow_low_conf - int(
                self._shadow_agreement
            )
            self.log.info(
                "影子：%d 帧，低置信 %d（%.0f%%），无动作 %d，"
                "平均一致度 %.2f，累计不一致 %d 帧，最近想按 %s",
                self._shadow_frames,
                self._shadow_low_conf,
                100.0 * self._shadow_low_conf / self._shadow_frames,
                self._shadow_idle,
                self._shadow_agreement / scored,
                disagree,
                ",".join(sorted(desired)) or "-",
            )

        if self._shadow_frames >= self._shadow_limit > 0:
            self.log.info(
                "影子：达到 %d 帧上限，停止推理；汇总 %s",
                self._shadow_frames,
                self.stats(),
            )
            self._runner = None

    def _write_shadow_row(
        self, desired: Optional[set[str]], reference: set[str]
    ) -> None:
        """把一行影子明细写到 JSONL，供事后按局面分析。"""
        if self._shadow_path is None:
            return
        try:
            left, right, up, down = self._move_keys
            record = {
                "frame": self._shadow_frames,
                "model": sorted(desired) if desired is not None else None,
                "reference": sorted(reference),
                "agree": (
                    None if desired is None else round(self._shadow_score(desired, reference), 3)
                ),
                "model_dir": _axis_signature(desired, (left, right, up, down)),
                "ref_dir": _axis_signature(reference, (left, right, up, down)),
            }
            with open(self._shadow_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as error:  # noqa: BLE001
            self.log.debug("影子明细写入失败：%s", error)

    def _shadow_score(self, desired: set[str], reference: set[str]) -> float:
        """方向按「轴是否一致」打分，按键按 Jaccard 打分，再取平均。

        模型能出 x+y 斜向，确定性策略每帧只给一个 Move；直接比集合会把
        「方向大体一致」误算成分歧。分开算才不会被这层表达差异污染。
        """
        left, right, up, down = self._move_keys
        directions = {left, right, up, down}

        def axis(keys: set[str], positive: str, negative: str) -> int:
            if positive in keys:
                return 1
            if negative in keys:
                return -1
            return 0

        axis_x = (axis(desired, right, left), axis(reference, right, left))
        axis_y = (axis(desired, down, up), axis(reference, down, up))
        axis_scores = [1.0 if a == b else 0.0 for a, b in (axis_x, axis_y)]
        axis_dim = 2.0

        model_keys = desired - directions
        ref_keys = reference - directions
        union = model_keys | ref_keys
        key_score = len(model_keys & ref_keys) / len(union) if union else 1.0

        both_idle = not model_keys and not ref_keys
        key_weight = 0.0 if both_idle else 1.0
        total_weight = axis_dim + key_weight
        if total_weight <= 0:
            return 1.0
        total = sum(axis_scores) + (key_score if key_weight else 0.0)
        return total / total_weight

    def _reference_keys(self, actions: Sequence[Action]) -> set[str]:
        """把确定性策略的语义动作翻成本帧按键集合，仅用于影子对比。"""
        move = self.config.keys.move
        table = {
            Direction.LEFT.value: move.left,
            Direction.RIGHT.value: move.right,
            Direction.UP.value: move.up,
            Direction.DOWN.value: move.down,
        }
        keys: set[str] = set()
        for action in actions:
            if isinstance(action, Move):
                key = table.get(action.direction.value)
                if key:
                    keys.add(key)
            elif isinstance(action, Attack):
                keys.add(self.config.keys.attack)
            elif isinstance(action, Press):
                keys.add(action.key)
        return keys

    def release(self) -> None:
        for key in tuple(self._held):
            self._safe_up(key)
        self._held.clear()
        self._pressed_this_tick.clear()

    def _fallback(self, ctx: StepContext) -> Sequence[Action]:
        self.release()
        if self.fallback is None:
            return []
        return list(self.fallback.tick(ctx))

    def stats(self) -> dict:
        total = self._predictions + self._fallbacks
        return {
            "predictions": self._predictions,
            "fallbacks": self._fallbacks,
            "fallback_rate": round(self._fallbacks / total, 3) if total else 0.0,
            "mimic": self._mimic,
            "shadow_frames": self._shadow_frames,
            "shadow_low_conf": self._shadow_low_conf,
            "shadow_agreement": round(self._shadow_agreement, 3),
            "held": sorted(self._held),
        }


def _axis_signature(keys: Optional[set[str]], move_keys: Sequence[str]) -> str:
    """把按键集合压成 "x=右,y=不动" 这种可读签名，用于事后比较方向。"""
    if keys is None:
        return "低置信"
    left, right, up, down = move_keys
    x = "右" if right in keys else ("左" if left in keys else "无")
    y = "下" if down in keys else ("上" if up in keys else "无")
    return f"x={x},y={y}"


def union_ability_keys(config: DnfConfig) -> list[str]:
    from .action_space import union_ability_keys as _union

    return _union(config.characters.roles)


def cooldown_for(config: DnfConfig, key: str) -> float:
    cooldown = 0.0
    for role in config.characters.roles:
        for ability in role.abilities:
            if key in ability.keys:
                cooldown = max(cooldown, float(ability.cooldown))
    return cooldown
