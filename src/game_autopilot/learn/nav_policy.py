"""双流 GRU 导航策略的运行时推理（10Hz 闭环，receding horizon）。

与旧 `policy.py`（特征级、ONNX、动作分块）的本质区别：

- **输入是画面**，不是 566 维手工特征。所以不需要 YOLO、不需要小地图解析。
- **不做时序集成**。旧实现预测未来 chunk 再平均多条重叠预测，是因为它
  一次要执行很多步；这里是 receding horizon：每 100ms 重新观测、重新预测，
  只执行头 1~2 步就丢弃其余。平滑来自"频繁重看"，不来自平均预测。
- **隐藏状态每个房间重置**。第一版不让 GRU 隐状态跨房间继承：换房后
  场景分布变了，旧房间的记忆不一定有益。

生命周期（房间切换、按键安全释放、超时保护）由外部状态机负责，
这个类只管"给定当前画面，这一刻该按哪些键"。
"""

from __future__ import annotations

import json
import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..core.session import StepContext
from ..games.dnf.states import GameState
from .act_spec import NAV_KEYS, FrameResizer, MinimapCropper, ObservationSpec

log = logging.getLogger(__name__)

# 这些状态由上层宏流程处理，模型不该插手
INACTIVE_STATES = frozenset(
    {
        GameState.MENU.value,
        GameState.LOADING.value,
        GameState.CARD_FLIP.value,
        GameState.DEAD.value,
    }
)

# 每次推理后保持该动作多少个决策周期再重新观测。
# 模型只预测当前时刻 a_t（不是未来一段），所以"执行 N 步"= 保持 N 个 100ms
# 周期。默认 1 = 10Hz 闭环：每 100ms 重看一次画面，误差不累积。
DEFAULT_HOLD_PERIODS = 1


@dataclass
class NavPolicySettings:
    model_path: str = ""
    meta_path: str = ""
    # 一次决策保持多少个 100ms 周期。1 = 每周期重新推理。
    hold_periods: int = DEFAULT_HOLD_PERIODS
    threshold: float = 0.5
    # 所有键概率都低于此值 -> 输出"不动"。避免低置信度时乱走。
    deadzone: float = 0.0
    # true = 只推理不发键。首次实机用它核对，模型走错方向不会真的乱跑。
    dry_run: bool = False
    # 逐帧明细输出路径（dry_run 时同样写）
    shadow_log: str = ""
    allow_states: tuple[str, ...] = (
        GameState.PLAYING.value,
        GameState.COMBAT.value,
        GameState.TRANSITIONING.value,
    )
    # 失焦/暂停后按键状态与模型记忆都必须清掉
    reset_on_state_change: bool = True


class NavPolicy:
    """画面 + 小地图 -> 按键状态的闭环策略。

    动作以"本帧应按住哪些键"表达，执行时只发差量（新按的按下、松开的抬起），
    长按移动与组合键才表达得出来。跳跃这类键要走按下沿检查，避免一直按住时
    每帧重发 keydown。
    """

    def __init__(
        self,
        controller,
        settings: NavPolicySettings,
        spec: ObservationSpec = None,
        fallback=None,
        log_: Optional[logging.Logger] = None,
    ):
        self.controller = controller
        self.settings = settings
        self.spec = spec or ObservationSpec()
        self.fallback = fallback
        self.log = log_ or log

        self.resizer = FrameResizer(self.spec)
        self.minimap_cropper = MinimapCropper(self.spec)

        self._runner = None
        self._net = None
        self._device = None
        self._meta: dict = {}
        # 窗口长度由模型元数据决定（见 load()）。初值只是占位，
        # 未加载模型前不会用到。
        self._window = self.spec.history
        # 动作键也由模型元数据决定：早期模型是 5 维（含 jump/buff），
        # 现在是 4 维方向键。硬编码成任一版本，喂给另一版本的模型就会
        # 维度不匹配或静默错位（把 up 的输出当成 right 按下去）。
        self._action_keys: tuple[str, ...] = NAV_KEYS
        self._history: deque = deque(maxlen=self._window)
        self._map_history: deque = deque(maxlen=self._window)
        self._action_history: deque = deque(maxlen=self._window)

        self._held: set[str] = set()
        self._pending_actions: Optional[set[str]] = None
        self._next_decision_at: Optional[float] = None
        # 决策周期 = 录制时的采样周期（10Hz）。推理按这个节拍走，
        # 而不是每个渲染帧都推理。
        self._decision_period = 1.0 / max(self.spec.sample_hz, 1e-6)
        self._predictions = 0
        self._fallbacks = 0
        self._shadow_path: Optional[Path] = None
        self._shadow_frames = 0
        self._dry_run_logged = False

    # ---------- 模型 ----------

    def load(self) -> bool:
        """加载权重。失败返回 False，由调用方决定是否禁用策略。

        这里刻意不做"加载失败就静默用默认值"：模型路径配错时应该明确
        报出来，而不是安静地退化成随机动作。
        """
        if not self.settings.model_path:
            self.log.error("导航策略未配置模型路径")
            return False
        model_path = Path(self.settings.model_path)
        if not model_path.is_file():
            self.log.error("导航模型不存在：%s", model_path)
            return False

        meta_path = (
            Path(self.settings.meta_path)
            if self.settings.meta_path
            else model_path.with_suffix(".meta.json")
        )
        if not meta_path.is_file():
            self.log.error("缺少模型元数据：%s", meta_path)
            return False

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected = meta.get("observation") or {}
        for key in ("width", "height"):
            if key in expected and int(expected[key]) != getattr(self.spec, key):
                self.log.error(
                    "观测契约不一致：模型 %s=%s，代码 %s=%s；必须用同一版本重新录制/训练",
                    key,
                    expected[key],
                    key,
                    getattr(self.spec, key),
                )
                return False

        # 窗口长度以模型元数据为准，不用 spec.history。
        # 录制器存单帧，窗口长度是**训练时**选的（16 / 32 对照实验），
        # 不是录制契约的一部分。用 spec 的值会让"16 步训练的模型"
        # 被当成 4 步喂进去，而形状不会报错、预测却是垃圾。
        history = int(meta.get("history") or self.spec.history)
        if history < 1:
            self.log.error("模型元数据里的 history 非法：%s", history)
            return False
        self._window = history
        self._history = deque(maxlen=history)
        self._map_history = deque(maxlen=history)
        self._action_history = deque(maxlen=history)

        # 动作键取自模型元数据。老模型没有这个字段，退回 5 维录制契约。
        keys = meta.get("action_keys")
        if keys:
            self._action_keys = tuple(str(key) for key in keys)
        else:
            from .act_spec import ACTION_KEYS

            self._action_keys = tuple(ACTION_KEYS)
            self.log.warning(
                "模型元数据缺少 action_keys，按 5 维录制契约 %s 处理",
                list(self._action_keys),
            )

        try:
            import torch

            from .nav_model import NavPolicyNet

            self._device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            net = NavPolicyNet.build(
                frame_shape=self.spec.frame_shape,
                minimap_shape=self.spec.minimap_shape,
                action_dim=len(self._action_keys),
                game_features=int(meta.get("game_features", 512)),
                map_features=int(meta.get("map_features", 256)),
                fused_features=int(meta.get("fused_features", 512)),
                hidden_size=int(meta.get("hidden", 512)),
                num_layers=int(meta.get("layers", 2)),
                dropout=float(meta.get("dropout", 0.15)),
            )
            state = torch.load(model_path, map_location=self._device, weights_only=False)
            net.load_state_dict(state["state_dict"])
            net.eval()
            self._net = net.to(self._device)
            self._meta = meta
            self.log.info(
                "导航策略已加载：%s（%d 步窗口，动作 %s，device=%s）",
                model_path.name,
                self._window,
                list(self._action_keys),
                self._device,
            )
            return True
        except Exception as error:  # noqa: BLE001
            self.log.error("导航策略加载失败：%s", error)
            self._net = None
            return False

    # ---------- 生命周期 ----------

    def on_run_start(self) -> None:
        if not self.load():
            self.log.error("导航策略不可用，将完全回退")
        if self.settings.dry_run:
            self.log.warning(
                "导航策略：dry_run 模式（只推理不发键，逐帧明细 %s）",
                self.settings.shadow_log or "不写",
            )
        if self.settings.shadow_log:
            path = Path(self.settings.shadow_log)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("", encoding="utf-8")
                self._shadow_path = path
            except Exception as error:  # noqa: BLE001
                self.log.warning("无法创建逐帧明细文件 %s：%s", path, error)
                self._shadow_path = None
        self.reset()

    def on_run_end(self, reason: str) -> None:
        self.release()

    def on_enter_state(self, state: str, ctx: StepContext) -> None:
        # 换房间必须重置：GRU 记忆与画面历史都描述"当前这个房间"，
        # 带进下一个房间等于让模型看一段现实中不存在的连续序列。
        if self.settings.reset_on_state_change and state == GameState.LOADING.value:
            self.reset()
        if state not in self.settings.allow_states:
            self._release_for_mode()

    def on_exit_state(self, state: str, ctx: StepContext) -> None:
        pass

    def _release_for_mode(self) -> None:
        """只在真实接管时释放按键。

        dry_run 下按住的键属于确定性策略，这里抬掉会打断它的移动。
        """
        if self.settings.dry_run:
            self._held.clear()
            return
        self.release()

    def reset(self) -> None:
        """清空时序记忆与画面历史。房间切换、暂停恢复都调用这里。"""
        self._history.clear()
        self._map_history.clear()
        self._action_history.clear()
        self._pending_actions = None
        self._next_decision_at = None

    # ---------- 主循环 ----------

    def tick(self, ctx: StepContext) -> Sequence:
        """返回空动作列表：按键由本类直接驱动。

        与 Policy 协议的语义一致：拿到控制权就自己按键，不走语义动作，
        因为语义动作每帧只能表达一个方向，无法表达组合键。
        """
        if not ctx.io.is_foreground():
            # 失焦时运行时已 release_all，本地状态必须同步清空，
            # 否则回到前台以为还按着，差量算出来是空集，角色站着不动。
            self._held.clear()
            return []

        if ctx.state not in self.settings.allow_states:
            self._release_for_mode()
            return []

        if self._net is None:
            self._fallbacks += 1
            return self._fallback(ctx)

        # 决策节拍按**绝对时间**走，不用帧计数器。
        # 主循环是 30fps 而控制是 10Hz；用计数器会在掉帧时漂移，
        # 而时间戳是单调的，`captured_at` 一定存在。
        now = ctx.frame.captured_at
        step = self._decision_period * max(1, self.settings.hold_periods)
        due = (
            self._next_decision_at is None
            or now + 1e-9 >= self._next_decision_at
            or self._pending_actions is None
        )
        if due:
            desired = self._decide(ctx)
            if desired is None:
                self._fallbacks += 1
                # dry_run 下 fallback 已被路由层置空，这里的返回值会被丢弃，
                # 实际移动仍由确定性策略负责。不要在这里 release 按键：
                # 那些键是确定性策略按下的，抬掉会让角色一顿一顿。
                return self._fallback(ctx)
            # 记录这次决策为"上一步动作"，供下一次推理作为历史输入。
            # 必须在 _decide 之后追加：窗口里的 action 是"我上一步做了什么"，
            # 不是"我现在要做什么"——后者正是标签，喂进去等于泄露答案。
            self._action_history.append(
                np.asarray(
                    [1.0 if key in desired else 0.0 for key in self._action_keys],
                    dtype=np.float32,
                )
            )
            self._pending_actions = desired
            # 按绝对时间排下一次决策；落后太多时直接对齐到 now，
            # 避免卡顿后连补一串决策。
            nxt = (self._next_decision_at or now) + step
            self._next_decision_at = now if now - nxt > step else nxt
            self._predictions += 1
        else:
            desired = self._pending_actions

        # dry_run：只推理、只记录，绝不发键。
        # 首次实机核对必须走这条路——模型看错了只是日志里多一行，
        # 不会让角色真的跑向错误方向。
        if self.settings.dry_run:
            self._held.clear()
            return []

        self._apply(desired)
        return []

    def _decide(self, ctx: StepContext) -> Optional[set[str]]:
        import torch

        frame = self.resizer(ctx.frame.image)
        minimap = self.minimap_cropper(ctx.frame.image)

        self._history.append(frame)
        self._map_history.append(minimap)

        # 历史不足时用最早一帧补齐左侧，同时记下 mask：填充位置不能
        # 参与时序建模（MaskedGRU 会让它不推进隐状态）。
        keep = self._window
        frames = list(self._history)
        maps = list(self._map_history)
        actions = list(self._action_history)
        mask = [True] * len(frames)

        # 动作历史比画面历史短是正常的第一帧状态（还没有"上一步动作"）。
        # 这里先补齐到与画面等长，再做窗口补齐；直接 stack 空列表会抛
        # "need at least one array to stack"。
        zero_action = np.zeros(len(self._action_keys), dtype=np.float32)
        while len(actions) < len(frames):
            actions.insert(0, zero_action)
        while len(frames) < keep:
            frames.insert(0, frames[0])
            maps.insert(0, maps[0])
            actions.insert(0, zero_action)
            mask.insert(0, False)

        frame_tensor = torch.from_numpy(
            np.stack(frames)[None].astype(np.uint8)
        ).to(self._device)
        map_tensor = torch.from_numpy(
            np.stack(maps)[None].astype(np.uint8)
        ).to(self._device)
        action_tensor = torch.from_numpy(
            np.stack(actions)[None].astype(np.float32)
        ).to(self._device)
        mask_tensor = torch.from_numpy(
            np.asarray(mask, dtype=bool)[None]
        ).to(self._device)

        try:
            with torch.no_grad():
                logits, _ = self._net(
                    frame_tensor, map_tensor, action_tensor, mask=mask_tensor
                )
                probs = torch.sigmoid(logits[0, -1]).cpu().numpy()
        except Exception as error:  # noqa: BLE001
            self.log.warning("导航推理失败：%s", error)
            return None

        # 阈值必须用严格大于：sigmoid(0) == 0.5，若用 >=，
        # 一个还没学过的键（logit 恰为 0）会被判成"按下"。
        # 实测这会让左右上下四键同时按住，角色原地抽搐。
        desired = {
            key
            for key, value in zip(self._action_keys, probs)
            if float(value) > self.settings.threshold
        }
        # 置信度下限：所有键都没超过 deadzone 时输出"不动"。
        # 低置信度时宁可停一下，也不要朝可能是错的方向跑。
        if self.settings.deadzone > 0 and desired:
            if float(np.max(probs)) < self.settings.deadzone:
                desired = set()
        # 左右同按 / 上下同按在游戏里是非法状态：两个方向键互相抵消，
        # 角色会原地抖动。模型的四个键是独立 sigmoid，理论上能同时输出，
        # 所以这里必须抢断：保留概率更高的那个轴，另一个丢掉。
        desired = self._break_conflicts(desired, probs)
        self._write_shadow_row(ctx, probs, desired)
        return desired

    def _write_shadow_row(
        self, ctx: StepContext, probs: np.ndarray, desired: set[str]
    ) -> None:
        """逐帧写一行明细，供事后按局面核对。

        训练/评估看的是聚合指标，实机出问题时需要的是"这个时刻模型看到了什么、
        输出了什么"。没有这份明细就只能靠猜。
        """
        if self._shadow_path is None:
            return
        try:
            import json

            self._shadow_frames += 1
            record = {
                "frame": self._shadow_frames,
                "t": round(float(ctx.frame.captured_at), 3),
                "state": ctx.state,
                "probs": {
                    key: round(float(value), 3)
                    for key, value in zip(self._action_keys, probs)
                },
                "output": sorted(desired),
                "dry_run": self.settings.dry_run,
            }
            with open(self._shadow_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as error:  # noqa: BLE001
            self.log.debug("逐帧明细写入失败：%s", error)

    def _break_conflicts(
        self, desired: set[str], probs: np.ndarray
    ) -> set[str]:
        """同一轴上只保留概率更高的方向。"""
        index = {key: i for i, key in enumerate(self._action_keys)}
        for positive, negative in (("right", "left"), ("down", "up")):
            if positive not in desired or negative not in desired:
                continue
            if positive not in index or negative not in index:
                continue
            if probs[index[positive]] >= probs[index[negative]]:
                desired.discard(negative)
            else:
                desired.discard(positive)
        return desired

    def _apply(self, desired: set[str]) -> None:
        """只发差量：新按的按下，松开的抬起，其余保持。

        一直按住方向键是 DNF 的移动方式；每帧重发 keydown 会打断移动。
        """
        pressed = desired - self._held
        released = self._held - desired
        for key in released:
            self._safe_up(key)
        for key in pressed:
            self._safe_down(key)
        self._held = set(desired)

    def _safe_down(self, key: str) -> None:
        try:
            self.controller.key_down(key)
        except Exception as error:  # noqa: BLE001
            self.log.warning("按下 %s 失败：%s", key, error)

    def _safe_up(self, key: str) -> None:
        try:
            self.controller.key_up(key)
        except Exception as error:  # noqa: BLE001
            self.log.warning("抬起 %s 失败：%s", key, error)

    def release(self) -> None:
        for key in tuple(self._held):
            self._safe_up(key)
        self._held.clear()

    def _fallback(self, ctx: StepContext) -> Sequence:
        # dry_run 下不碰按键：这些键是确定性策略按下的，
        # 在这里抬起会让角色一顿一顿地走。
        if self.settings.dry_run:
            return []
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
            "held": sorted(self._held),
            "history_len": len(self._history),
        }


class NavRoutingPolicy:
    """按"有没有敌人"在导航模型与确定性策略之间路由。

    分工是固定的：
    - **导航**（找门、走位、斜向、跳跃）由视觉模型负责，几何逻辑不再参与；
    - **战斗**仍交给确定性策略。模型只学了移动，没有攻击/技能标签，
      让它接管战斗等于让它乱按。

    路由判据用观测里的敌人信号（`obs.has(ENEMY)`），而不是模型自己判断：
    模型没有"该不该打"这个概念，训练数据里也没有这个标签。
    """

    def __init__(self, nav: NavPolicy, fallback, log_: Optional[logging.Logger] = None):
        self.nav = nav
        self.fallback = fallback
        self.log = log_ or log
        self._nav_active = False
        self._dry_logged = False
        # 交给 fallback 时，nav 必须把按住的键抬起来，
        # 否则切回战斗后角色还在按着方向键跑。
        nav.fallback = None

    def on_run_start(self) -> None:
        self.nav.on_run_start()
        if hasattr(self.fallback, "on_run_start"):
            self.fallback.on_run_start()

    def on_run_end(self, reason: str) -> None:
        self.nav.on_run_end(reason)
        if hasattr(self.fallback, "on_run_end"):
            self.fallback.on_run_end(reason)

    def on_enter_state(self, state: str, ctx: StepContext) -> None:
        self.nav.on_enter_state(state, ctx)
        if hasattr(self.fallback, "on_enter_state"):
            self.fallback.on_enter_state(state, ctx)

    def on_exit_state(self, state: str, ctx: StepContext) -> None:
        self.nav.on_exit_state(state, ctx)
        if hasattr(self.fallback, "on_exit_state"):
            self.fallback.on_exit_state(state, ctx)

    def tick(self, ctx: StepContext) -> Sequence:
        from ..core.observation import EntityRole

        want_nav = (
            ctx.state in self.nav.settings.allow_states
            and not ctx.obs.has(EntityRole.ENEMY)
        )

        # dry_run 时必须让确定性策略继续驱动角色。
        # 否则模型只观察不发键、又拦住了 fallback，角色会完全停住——
        # 那样录到的画面全是静止的，观察也就失去意义。
        if self.nav.settings.dry_run and want_nav:
            if not self._dry_logged:
                self.log.info("dry_run：模型只观察并记录，实际移动仍由确定性策略执行")
                self._dry_logged = True
            self.nav.tick(ctx)          # 只推理 + 写明细，不发键
            return self.fallback.tick(ctx)

        if want_nav:
            if not self._nav_active:
                self.log.info("导航模型接管（本房间无敌）")
                self._nav_active = True
            return self.nav.tick(ctx)

        if self._nav_active:
            self.log.info("切回确定性策略（出现敌人或进入宏流程状态）")
            self._nav_active = False
            self.nav.release()
            # 模型留下的时序记忆跨战斗没有意义，清掉
            self.nav.reset()
        return self.fallback.tick(ctx)

    def stats(self) -> dict:
        return {"nav": self.nav.stats(), "nav_active": self._nav_active}
