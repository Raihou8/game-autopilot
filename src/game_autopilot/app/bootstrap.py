from __future__ import annotations

import logging
from dataclasses import dataclass

from ..core.capture.base import create_screen_source
from ..core.capture.window import GameWindow
from ..core.config import CoreConfig
from ..core.controls.base import InputConfig
from ..core.controls.keyboard_mouse import InputController
from ..core.controls.movement import MovementController
from ..core.execution import ActionExecutor
from ..core.ports import GameComponents, GameDeps
from ..core.recovery.stuck import StuckRecovery, StuckSettings
from ..core.runtime import GameRuntime
from ..core.session import Services
from ..core.telemetry import Telemetry
from ..core.vision.base import create_detector
from ..core.vision.ocr import OcrEngine
from .config_loader import LoadedConfig, create_plugin


@dataclass
class BuiltApp:
    runtime: GameRuntime
    executor: ActionExecutor
    components: GameComponents
    services: Services
    window: GameWindow


def build_app(loaded: LoadedConfig, log: logging.Logger, dry_run: bool = False) -> BuiltApp:
    core: CoreConfig = loaded.core

    window = GameWindow(core.window.title)
    if not window.find():
        raise RuntimeError(
            f"未找到游戏窗口：{core.window.title!r}；可用 --list-windows 查看窗口标题"
        )
    if not window.is_foreground():
        window.bring_to_front()
    info = window.refresh()
    log.info(
        "窗口 %r，客户区 %dx%d，位置 (%d,%d)",
        info.title,
        info.client_rect.width,
        info.client_rect.height,
        info.client_rect.left,
        info.client_rect.top,
    )

    capture = create_screen_source(
        backend=core.capture.backend,
        monitor_index=core.capture.monitor,
        target_fps=core.runtime.target_fps,
    )
    detector = create_detector(
        model_configs=core.detection.models,
        device=core.detection.device,
        backend=core.detection.backend,
        cpu_threads=core.detection.cpu_threads,
    )

    ocr = None
    ocr_settings = getattr(loaded.game, "ocr", None)
    if ocr_settings is not None and getattr(ocr_settings, "enabled", False):
        ocr = OcrEngine(
            use_gpu=bool(getattr(ocr_settings, "use_gpu", False)),
            det_model_dir=str(getattr(ocr_settings, "det_model_dir", "")),
            rec_model_dir=str(getattr(ocr_settings, "rec_model_dir", "")),
            cls_model_dir=str(getattr(ocr_settings, "cls_model_dir", "")),
        )

    controller = InputController(
        InputConfig(
            humanize=core.controls.humanize,
            random_delay_range=core.controls.random_delay_range,
            mouse_speed=core.controls.mouse_speed,
            smooth_mouse=core.controls.smooth_mouse,
        )
    )
    controller.guard = window.is_foreground
    if dry_run:
        controller.set_enabled(False)
        log.warning("已启用 dry-run：不会发送任何键鼠输入")

    movement = MovementController(controller)
    services = Services(window=window, capture=capture, detector=detector, ocr=ocr)
    deps = GameDeps(
        core=core,
        config=loaded.game,
        services=services,
        controller=controller,
        movement=movement,
        log=log,
    )
    plugin = create_plugin(loaded.plugin_id)
    components = plugin.create(deps)

    recovery = None
    stuck_settings = getattr(loaded.game, "stuck_recovery", None)
    if stuck_settings is not None:
        recovery = StuckRecovery(
            settings=StuckSettings(**stuck_settings.model_dump()),
            controller=controller,
            movement=movement,
        )

    queue = getattr(components.combat, "queue", None) if components.combat else None
    executor = ActionExecutor(
        controller=controller,
        movement=movement,
        combat=components.combat,
        ability_queue=queue,
        keymap=components.keymap,
        window=window,
        logger=log,
    )
    telemetry = Telemetry(core.debug.telemetry_path, core.debug.telemetry)
    runtime = GameRuntime(
        core=core,
        components=components,
        services=services,
        executor=executor,
        recovery=recovery,
        telemetry=telemetry,
        log=log,
    )
    if components.on_ready is not None:
        components.on_ready(executor)
    return BuiltApp(
        runtime=runtime,
        executor=executor,
        components=components,
        services=services,
        window=window,
    )
