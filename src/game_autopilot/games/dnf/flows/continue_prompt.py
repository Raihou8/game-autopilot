from __future__ import annotations

import unicodedata

from ....core.session import StepContext, WorkflowPolicy, WorkflowStatus
from ....core.vision.ocr import TextItem
from ..config import DnfConfig
from ..perception import UiFlag
from ..session import DnfSession
from .bag_cleaner import BagCleaner
from .fatigue import FatigueReader
from .mystery_shop import MysteryShop
from .pickup import PlayerStillness

PROMPT_KEYWORDS = ("是否继续", "再次挑战", "选择其它地下城", "返回城镇")


class ContinuePromptWorkflow:
    """推进结算后的「是否继续」提示。

    顺序与旧引擎一致：先用 OCR 确认提示，再跑一次性检查
    （背包 → 商店 → 疲劳），然后拾取并按继续键。
    模型误报提示时不发送任何按键。
    """

    id = "continue_prompt"
    display_name = "继续提示"
    policy = WorkflowPolicy(priority=80, timeout=90.0, max_attempts=1, cooldown=1.0)

    # 模型比文字快：提示框刚出现时 OCR 可能还没读到文字，允许重试。
    # 至少 5 次，避免提示文字晚渲染/首帧 OCR 漏读就直接放弃。
    MIN_CONFIRM_ATTEMPTS = 5
    CONFIRM_TIMEOUT = 3.0
    CONFIRM_MAX_ATTEMPTS = 10

    def __init__(
        self,
        config: DnfConfig,
        session: DnfSession,
        log,
        bag: BagCleaner,
        shop: MysteryShop,
        fatigue: FatigueReader,
    ):
        self._settings = config.dungeon.prompt
        self._fallback = config.dungeon.fallback
        self._fatigue_settings = config.dungeon.fatigue
        self._session = session
        self._log = log
        self._bag = bag
        self._shop = shop
        self._fatigue = fatigue

        self._armed = True
        self._phase = "idle"
        self._attempts = 0
        self._fallbacks = 0
        self._prompt_dets: list[TextItem] = []
        self._prompt_lost = False
        self._confirmed = False
        self._confirm_missed_at: float | None = None
        self._confirm_attempts = 0

        self._pickup_stillness = PlayerStillness(
            self._settings.pickup_still_frames, self._settings.pickup_still_radius
        )

    def reset(self) -> None:
        self._phase = "idle"
        self._attempts = 0
        self._fallbacks = 0
        self._prompt_dets = []
        self._prompt_lost = False
        self._confirmed = False
        self._reset_confirm()
        self._pickup_stillness.reset()
        self._bag.reset()
        self._shop.reset()

    def _reset_confirm(self) -> None:
        self._confirm_missed_at = None
        self._confirm_attempts = 0

    def is_active(self, ctx: StepContext) -> bool:
        if self._session.switch_requested:
            return False
        prompt_visible = UiFlag.CONTINUE_PROMPT.value in ctx.obs.ui
        if not prompt_visible:
            # 模型对 `menu` 的检测会闪烁；一旦 OCR 确认过提示，就把这一轮
            # 流程继续做完。商店/背包是模态窗口时模型本来就检不到菜单。
            helper_running = (
                self._phase == "bag" and self._bag.active
            ) or (
                self._phase == "shop" and self._shop.active
            )
            waiting_prompt = self._confirmed and self._phase in (
                "bag",
                "shop",
                "fatigue",
                "decide",
                "pickup",
                "advance",
            )
            if helper_running or waiting_prompt:
                self._prompt_lost = True
                return self._armed
            if self._phase != "idle":
                self._log.info("继续提示已消失")
            self._phase = "idle"
            self._attempts = 0
            self._fallbacks = 0
            self._prompt_dets = []
            self._prompt_lost = False
            self._confirmed = False
            self._reset_confirm()
            self._bag.reset()
            self._shop.reset()
            self._armed = True
            return False
        self._prompt_lost = False
        return self._armed

    def step(self, ctx: StepContext) -> WorkflowStatus:
        if self._phase == "idle":
            # 进入提示期间主循环不再执行移动动作；此时必须先把方向键松开，
            # 否则 F10 开新一局后 MovementController 仍以为键是按着的，
            # 不会再发 keydown，角色就会站着不动。
            ctx.io.stop()
            if self._session.wrong_dungeon:
                self._log.warning("检测到进错副本，按 F12 返回城镇重新选图")
                ctx.io.press("return_town")
                self._session.wrong_dungeon = False
                self._session.entry_required = False
                self._armed = False
                return WorkflowStatus.DONE
            return self._confirm(ctx)
        if self._phase == "bag":
            return self._run_step(ctx, self._bag.run(ctx), "背包", "shop")
        if self._phase == "shop":
            return self._run_step(ctx, self._shop.run(ctx), "商店", "fatigue")
        if self._phase == "fatigue":
            return self._read_fatigue(ctx)
        if self._phase == "decide":
            return self._decide(ctx)
        if self._phase == "pickup":
            return self._pickup(ctx)
        if self._phase == "advance":
            return self._advance(ctx)
        if self._phase == "retry":
            return self._retry(ctx)
        if self._phase == "fallback":
            return self._fallback_step(ctx)
        return WorkflowStatus.FAILED

    # ---------- 流程阶段 ----------

    def _confirm(self, ctx: StepContext) -> WorkflowStatus:
        ocr = ctx.services.ocr
        if ocr is None or not ocr.is_available():
            self._log.error(
                "模型报告了继续提示，但 OCR 不可用；为安全起见不发送任何按键"
            )
            self._armed = False
            return WorkflowStatus.FAILED

        try:
            dets = list(ocr.read(ctx.frame.image))
        except Exception as error:
            self._log.error("提示 OCR 失败：%s", error)
            self._armed = False
            return WorkflowStatus.FAILED

        hit = next((item for item in dets if self._matches_prompt(item.text)), None)
        if hit is None:
            now = ctx.frame.captured_at
            if self._confirm_missed_at is None:
                self._confirm_missed_at = now
                self._confirm_attempts = 1
                self._log.info("提示画面已出现，等待 OCR 确认")
                return WorkflowStatus.RUNNING
            self._confirm_attempts += 1
            elapsed = now - self._confirm_missed_at
            if (
                self._confirm_attempts < self.MIN_CONFIRM_ATTEMPTS
                or (
                    elapsed < self.CONFIRM_TIMEOUT
                    and self._confirm_attempts <= self.CONFIRM_MAX_ATTEMPTS
                )
            ):
                length = len(dets)
                self._log.debug(
                    "提示 OCR 暂未命中（第 %d 次，%d 条文本）",
                    self._confirm_attempts,
                    length,
                )
                return WorkflowStatus.RUNNING
            texts = [item.text.strip() for item in dets if item.text.strip()]
            self._log.warning(
                "提示 OCR 连续 %d 次未确认（%.1fs），忽略本次；识别文本：%s",
                self._confirm_attempts,
                elapsed,
                texts[:12],
            )
            self._armed = False
            self._reset_confirm()
            return WorkflowStatus.FAILED

        self._prompt_dets = dets
        self._confirmed = True
        self._reset_confirm()
        self._log.info("继续提示已确认：%s", hit.text)
        self._phase = "bag"
        return WorkflowStatus.RUNNING

    def _run_step(
        self, ctx: StepContext, status: WorkflowStatus, current: str, next_phase: str
    ) -> WorkflowStatus:
        if status == WorkflowStatus.RUNNING:
            return status
        if status == WorkflowStatus.FAILED:
            self._log.warning("%s步骤失败，继续处理提示", current)
        if self._prompt_lost:
            self._log.info("提示暂时不可见，先完成当前界面处理")
        self._phase = next_phase
        return WorkflowStatus.RUNNING

    def _read_fatigue(self, ctx: StepContext) -> WorkflowStatus:
        value = self._fatigue.read(
            self._prompt_dets,
            ctx.obs.screen,
            image=ctx.frame.image,
            ocr=ctx.services.ocr,
        )
        if value is not None and value <= int(self._fatigue_settings.reserve):
            self._session.fatigue_exhausted = True
            if self._session.can_switch:
                self._log.info(
                    "疲劳已耗尽（剩余=%d），准备换角色", value
                )
                self._session.request_switch("疲劳耗尽")
                self._armed = False
                return WorkflowStatus.DONE
            self._log.error(
                "疲劳已耗尽（剩余=%d，保留=%d），没有可轮换角色，停止",
                value,
                self._fatigue_settings.reserve,
            )
            self._armed = False
            ctx.request_stop("疲劳耗尽")
            return WorkflowStatus.DONE

        self._phase = "decide"
        return WorkflowStatus.RUNNING

    def _decide(self, ctx: StepContext) -> WorkflowStatus:
        if not self._prompt_present(ctx):
            self._log.warning("提示已消失，放弃本轮继续")
            self.reset()
            self._armed = True
            return WorkflowStatus.DONE

        # 当前提示出现时，这一轮其实已经刷完了，先把这一轮算进去再判断。
        completed = self._session.runs + 1
        if completed >= self._session.run_limit:
            limit = self._session.run_limit
            if self._session.can_switch:
                self._log.info("已达到 %d 次刷图上限，准备换角色", limit)
                self._session.request_switch("刷满次数")
                self._armed = False
                return WorkflowStatus.DONE
            self._log.info("已达到 %d 次刷图上限，停止程序", limit)
            self._armed = False
            ctx.request_stop("已刷满次数")
            return WorkflowStatus.DONE
        self._phase = "pickup"
        self._pickup_stillness.reset()
        if self._settings.pickup_still_timeout > 0:
            ctx.timers.wait("prompt_pickup_wait", self._settings.pickup_still_timeout)
        return WorkflowStatus.RUNNING

    def _prompt_present(self, ctx: StepContext) -> bool:
        """模型没检出 menu 时，用一次 OCR 再确认提示是否真的还在。"""
        if UiFlag.CONTINUE_PROMPT.value in ctx.obs.ui:
            return True
        ocr = ctx.services.ocr
        if ocr is None or not ocr.is_available():
            return False
        try:
            dets = list(ocr.read(ctx.frame.image))
        except Exception as error:
            self._log.warning("提示复核 OCR 失败：%s", error)
            return False
        hit = next((item for item in dets if self._matches_prompt(item.text)), None)
        if hit is None:
            return False
        self._prompt_dets = dets
        return True

    @staticmethod
    def _matches_prompt(text: str) -> bool:
        normalized = "".join(unicodedata.normalize("NFKC", text or "").split())
        return any(keyword in normalized for keyword in PROMPT_KEYWORDS)

    def _pickup(self, ctx: StepContext) -> WorkflowStatus:
        # 角色还在移动时按右 Ctrl，掉落聚集/拾取会被移动打断。
        # 先松开方向键并逐帧记录角色位置，连续若干帧位置不变才真正按键。
        ctx.io.stop()
        settled = self._pickup_stillness.update(ctx)
        if not settled:
            timeout = self._settings.pickup_still_timeout
            if timeout > 0 and ctx.timers.ready("prompt_pickup_wait"):
                self._log.warning(
                    "等待角色停稳超时（%.1fs，%s），仍然发送拾取键",
                    timeout,
                    "未检测到角色"
                    if self._pickup_stillness.last_center is None
                    else "角色位置仍在变化",
                )
            else:
                self._log.debug(
                    "等待角色停稳后再拾取（位置未变化 %d/%d 帧）",
                    self._pickup_stillness.still_frames,
                    self._settings.pickup_still_frames,
                )
                return WorkflowStatus.RUNNING
        else:
            center = self._pickup_stillness.last_center
            self._log.debug(
                "角色已停稳（x=%d, y=%d），发送拾取键", center[0], center[1]
            )
        if not ctx.io.press("pickup"):
            self._log.warning("拾取键未发送（输入被拦截）")
        ctx.timers.wait(
            "prompt_advance", self._settings.pickup_delay + self._settings.advance_delay
        )
        self._phase = "advance"
        return WorkflowStatus.RUNNING

    def _advance(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("prompt_advance"):
            return WorkflowStatus.RUNNING
        # 商店窗口可能晚于提示弹出；先复查再按 F10，否则 F10 会误触出公告弹窗。
        if self._shop_blocks(ctx, "prompt_advance"):
            return WorkflowStatus.RUNNING
        if not self._prompt_present(ctx):
            self._log.warning("提示已消失，放弃按继续键")
            self.reset()
            self._armed = True
            return WorkflowStatus.DONE
        ctx.io.press("continue")
        self._confirmed = False
        self._attempts = 1
        self._session.note_run_start()
        self._log.info(
            "已按继续键（第 %d/%d 轮）", self._session.runs, self._session.max_runs
        )
        ctx.timers.wait("prompt_retry", self._settings.retry_interval)
        self._phase = "retry"
        return WorkflowStatus.RUNNING

    def _shop_blocks(self, ctx: StepContext, timer_tag: str) -> bool:
        """继续键没推进提示时先复查商店：商店窗口可能晚于提示弹出并挡住按键。"""
        was_active = bool(getattr(self._shop, "active", False))
        if self._shop.run(ctx) == WorkflowStatus.RUNNING:
            return True
        if was_active:
            # 商店刚处理完，窗口关闭动画结束前先别按继续键。
            ctx.timers.wait(timer_tag, self._settings.retry_interval)
            return True
        return False

    def _retry(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("prompt_retry"):
            return WorkflowStatus.RUNNING
        if self._shop_blocks(ctx, "prompt_retry"):
            return WorkflowStatus.RUNNING
        if self._attempts < self._settings.max_retries:
            self._attempts += 1
            self._log.info("提示仍在，重按继续键（第 %d 次）", self._attempts)
            ctx.io.press("continue")
            ctx.timers.wait("prompt_retry", self._settings.retry_interval)
            return WorkflowStatus.RUNNING

        self._log.warning("继续键未能推进提示，按 F11 切换地下城")
        ctx.io.press("switch_dungeon")
        self._fallbacks = 1
        ctx.timers.wait("prompt_fallback", self._settings.retry_interval)
        self._phase = "fallback"
        return WorkflowStatus.RUNNING

    def _fallback_step(self, ctx: StepContext) -> WorkflowStatus:
        if not ctx.timers.ready("prompt_fallback"):
            return WorkflowStatus.RUNNING
        if self._shop_blocks(ctx, "prompt_fallback"):
            return WorkflowStatus.RUNNING
        if self._fallbacks < self._fallback.switch_max:
            self._fallbacks += 1
            self._log.info(
                "提示仍在，重试切换地下城（第 %d 次）", self._fallbacks
            )
            ctx.io.press("switch_dungeon")
            ctx.timers.wait("prompt_fallback", self._settings.retry_interval)
            return WorkflowStatus.RUNNING

        self._log.error(
            "切换地下城 %d 次后提示仍未推进，停止",
            self._fallback.switch_max,
        )
        self._armed = False
        return WorkflowStatus.FAILED
