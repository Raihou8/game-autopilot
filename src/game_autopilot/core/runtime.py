from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Optional

from .actions import Action
from .config import CoreConfig
from .execution import ActionExecutor
from .observation import Observation
from .ports import GameComponents
from .recovery.stuck import StuckRecovery
from .session import Services, StepContext, Timers
from .telemetry import Telemetry
from .types import Frame
from .workflow import WorkflowRunner


@dataclass
class RuntimeStats:
    frame_count: int = 0
    fps: float = 0.0
    capture_time: float = 0.0
    decision_time: float = 0.0
    action_time: float = 0.0


class GameRuntime:
    def __init__(
        self,
        core: CoreConfig,
        components: GameComponents,
        services: Services,
        executor: ActionExecutor,
        recovery: Optional[StuckRecovery],
        telemetry: Telemetry,
        log: logging.Logger,
    ):
        self.core = core
        self.components = components
        self.services = services
        self.executor = executor
        self.recovery = recovery
        self.telemetry = telemetry
        self.log = log

        self._workflows = WorkflowRunner(list(components.workflows))
        self._timers = Timers()
        self._state = components.state_machine.state
        self._state_entered = False
        self._running = False
        self._paused = False
        self._stop_reason = ""
        self._frame_index = 0
        self._errors = 0
        self._stats = RuntimeStats()
        self._frame_times: list[float] = []
        self._listener = None
        self._hotkey_debounce: dict[str, float] = {}

    # ---------- 生命周期 ----------

    def run(self) -> None:
        self._running = True
        self.log.info(
            "运行时启动（目标帧率=%d，捕获=%s，检测=%s）",
            self.core.runtime.target_fps,
            self.core.capture.backend,
            self.core.detection.backend,
        )
        self._start_hotkeys()
        self.components.policy.on_run_start()
        try:
            while self._running:
                loop_start = time.perf_counter()
                if not self._paused:
                    self.step()
                self._update_fps(loop_start)
                interval = 1.0 / self.core.runtime.target_fps
                remaining = interval - (time.perf_counter() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)
        finally:
            self._shutdown()

    def stop(self, reason: str = "用户请求") -> None:
        if self._running:
            self._stop_reason = reason
        self._running = False

    def pause(self) -> None:
        if self._paused:
            return
        self._paused = True
        self.executor.release_all()
        self.log.info("已暂停")

    def resume(self) -> None:
        if not self._paused:
            return
        self._paused = False
        self._timers.clear()
        self.log.info("已恢复")

    def is_running(self) -> bool:
        return self._running

    def is_paused(self) -> bool:
        return self._paused

    def get_stats(self) -> RuntimeStats:
        return self._stats

    # ---------- 单帧 ----------

    def step(self) -> None:
        self._frame_index += 1
        capture_start = time.perf_counter()
        try:
            rect = self.services.window.client_screen_rect()
            image = self.services.capture.capture_region(rect.as_region())
        except Exception as error:
            self._error("画面捕获失败", error)
            return
        self._stats.capture_time = time.perf_counter() - capture_start

        frame = Frame(image=image, index=self._frame_index, captured_at=time.monotonic())
        try:
            obs = self.components.perception.observe(frame)
        except Exception as error:
            self._error("感知失败", error)
            return

        ctx = StepContext(
            frame=frame,
            obs=obs,
            state=self._state.value,
            services=self.services,
            io=self.executor,
            timers=self._timers,
            log=self.log,
        )
        self.executor.bind(ctx)

        if not self.executor.is_foreground():
            self.executor.release_all()
            self.telemetry.blocked(ctx)
            self._errors = 0
            return

        if not self._state_entered:
            self._state_entered = True
            self.components.policy.on_enter_state(self._state.value, ctx)

        workflow = self._workflows.active(ctx)

        # 工作流运行时不跑卡住恢复，避免它在提示/商店模态窗口上按方向键；
        # 已经在恢复中的，直接取消并把 recovery_done 交给状态机，
        # 否则状态会停在 stuck_recovery，工作流结束后角色不动。
        if workflow is not None and self.recovery is not None:
            try:
                signals = self.recovery.cancel()
                if signals:
                    obs = obs.with_signals(**signals)
                    ctx = ctx.with_observation(obs)
                    self.executor.bind(ctx)
            except Exception as error:
                self._error("取消卡住恢复失败", error)

        if workflow is None and self.recovery is not None:
            try:
                signals = self.recovery.update(image, self._state.value)
                if signals:
                    obs = obs.with_signals(**signals)
                    ctx = ctx.with_observation(obs)
                    self.executor.bind(ctx)
            except Exception as error:
                self._error("卡住恢复失败", error)

        decision_start = time.perf_counter()
        previous = self._state
        new_state = self.components.state_machine.update(obs, ctx)
        if new_state != previous:
            self._state = new_state
            ctx.state = new_state.value
            self.log.info("状态：%s → %s", previous.value, new_state.value)
            self.components.policy.on_exit_state(previous.value, ctx)
            self.components.policy.on_enter_state(new_state.value, ctx)
        else:
            ctx.state = new_state.value

        if workflow is not None:
            self._workflows.step(workflow, ctx)
            self.telemetry.frame(ctx, workflow=workflow.id)
            if ctx.stop_requested:
                self.stop(ctx.stop_reason or "workflow")
            self._errors = 0
            return

        actions: list[Action] = list(self.components.policy.tick(ctx))
        self._stats.decision_time = time.perf_counter() - decision_start

        action_start = time.perf_counter()
        self.executor.execute(actions)
        self.executor.update()
        self._stats.action_time = time.perf_counter() - action_start

        self.telemetry.frame(ctx, actions=actions)
        if ctx.stop_requested:
            self.stop(ctx.stop_reason or "策略")
        self._errors = 0

    # ---------- 辅助 ----------

    def _error(self, message: str, error: Exception) -> None:
        self._errors += 1
        self.log.error("%s：%s", message, error, exc_info=True)
        limit = self.core.runtime.max_consecutive_errors
        if self._errors >= limit:
            self.stop(f"连续 {limit} 次异常")
            self.log.error("连续异常过多，停止运行")

    def _update_fps(self, loop_start: float) -> None:
        self._frame_times.append(loop_start)
        if len(self._frame_times) > 60:
            self._frame_times.pop(0)
        if len(self._frame_times) >= 2:
            elapsed = self._frame_times[-1] - self._frame_times[0]
            if elapsed > 0:
                self._stats.fps = (len(self._frame_times) - 1) / elapsed
        self._stats.frame_count = self._frame_index

    def _shutdown(self) -> None:
        self._running = False
        self._stop_hotkeys()
        try:
            self.components.policy.on_run_end(self._stop_reason or "已停止")
        except Exception as error:
            self.log.warning("策略退出清理失败：%s", error)
        self.executor.release_all()
        try:
            self.services.capture.close()
        except Exception:
            pass
        if self.services.detector is not None:
            try:
                self.services.detector.close()
            except Exception:
                pass
        self.telemetry.close()
        self.log.info("运行时已停止：%s", self._stop_reason or "已停止")

    # ---------- 热键 ----------

    def _start_hotkeys(self) -> None:
        try:
            from pynput import keyboard
        except Exception as error:
            self.log.warning("全局热键不可用：%s", error)
            return
        try:
            self._listener = keyboard.Listener(on_press=self._on_hotkey)
            self._listener.daemon = True
            self._listener.start()
        except Exception as error:
            self.log.warning("全局热键不可用：%s", error)
            self._listener = None

    def _stop_hotkeys(self) -> None:
        listener = self._listener
        self._listener = None
        if listener is not None:
            try:
                listener.stop()
            except Exception:
                pass

    def _on_hotkey(self, key) -> None:
        name = getattr(key, "name", None) or getattr(key, "char", None) or str(key)
        name = str(name).lower()
        now = time.monotonic()
        if now - self._hotkey_debounce.get(name, 0.0) < 0.35:
            return
        self._hotkey_debounce[name] = now
        hotkeys = self.core.controls.hotkeys
        if name == hotkeys.stop:
            self.log.info("收到停止热键")
            self.stop("停止热键")
        elif name == hotkeys.pause:
            self.resume() if self._paused else self.pause()
        elif name == hotkeys.start and not self._running:
            threading.Thread(target=self.run, daemon=True).start()
