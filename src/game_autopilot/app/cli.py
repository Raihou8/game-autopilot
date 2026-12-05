from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

from ..core.logging import setup_logging
from .config_loader import ConfigError, apply_overrides, load_config, project_root
from .hardware import select_profile


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autopilot",
        description="Vision-driven game autopilot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  autopilot --check-config
  autopilot --list-windows
  autopilot -w "地下城与勇士：创新世纪" -d cuda
  autopilot -c config/profiles/cpu.yaml --dry-run
""",
    )
    parser.add_argument("-c", "--config", help="explicit config file (overrides default+profile)")
    parser.add_argument("--profile", choices=["high", "cpu"], help="force a runtime profile")
    parser.add_argument("-w", "--window", help="game window title")
    parser.add_argument("-m", "--model", help="override the main model path")
    parser.add_argument("-d", "--device", choices=["cuda", "cpu"], help="override inference device")
    parser.add_argument("-f", "--fps", type=_positive_int, help="override target FPS")
    parser.add_argument(
        "--mode",
        choices=["abyss", "white_map"],
        help="override dungeon mode",
    )
    parser.add_argument(
        "--white-map-nav",
        choices=["rooms", "doors"],
        help="override white map navigation (rooms / doors)",
    )
    parser.add_argument("--no-debug", action="store_true", help="disable debug output")
    parser.add_argument("--telemetry", action="store_true", help="write per-frame JSONL telemetry")
    parser.add_argument("--check-config", action="store_true", help="validate config and exit")
    parser.add_argument("--list-windows", action="store_true", help="list visible windows and exit")
    parser.add_argument("--dry-run", action="store_true", help="run without sending any input")
    parser.add_argument("--no-enter", action="store_true", help="do not auto-enter the dungeon")
    return parser


def _enable_dpi_awareness() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _list_windows() -> int:
    from ..core.capture.window import GameWindow

    windows = GameWindow.list_all()
    print("\n可见窗口：")
    print("-" * 64)
    for index, (hwnd, title) in enumerate(windows, 1):
        print(f"{index:4d}. [{hwnd}] {title}")
    print("-" * 64)
    print(f"共 {len(windows)} 个窗口\n")
    return 0


def _print_summary(loaded) -> None:
    core = loaded.core
    print("=" * 64)
    print("配置校验通过")
    print(f"  插件       : {loaded.plugin_id}")
    print(f"  配置档     : {core.profile}")
    print(f"  窗口       : {core.window.title}")
    print(f"  目标帧率   : {core.runtime.target_fps}")
    print(f"  捕获       : {core.capture.backend}（显示器 {core.capture.monitor}）")
    print(
        f"  检测       : {core.detection.backend} / {core.detection.device} "
        f"/ {len(core.detection.models)} 个模型"
    )
    for name, model in core.detection.models.items():
        print(f"      - {name}: {model.path} 置信度={model.conf_threshold} IOU={model.iou_threshold}")
    print(f"  遥测       : {'开' if core.debug.telemetry else '关'}")

    game = loaded.game
    dungeon = getattr(game, "dungeon", None)
    if dungeon is not None:
        mode = getattr(dungeon, "mode", "?")
        mode = getattr(mode, "value", mode)
        print(f"  地下城     : 模式={mode} 最大次数={getattr(dungeon, 'max_runs', '?')}")
        print(f"  目标副本   : {getattr(dungeon, 'target', '')!r}")
    white_map = getattr(game, "white_map", None)
    if white_map is not None:
        print(f"  白图导航   : {white_map.navigation}")
    characters = getattr(getattr(game, "characters", None), "roles", None)
    if characters:
        print(f"  角色       : {', '.join(getattr(item, 'id', '?') for item in characters)}")
    ocr = getattr(game, "ocr", None)
    if ocr is not None:
        print(f"  OCR        : {'开' if getattr(ocr, 'enabled', False) else '关'}")
    learned = getattr(game, "learned", None)
    if learned is not None:
        if getattr(learned, "enabled", False):
            mode = "影子" if getattr(learned, "mimic", False) else "接管"
            model = getattr(learned, "model_path", "") or "未配置"
            print(f"  学习策略   : {mode}（{model}）")
        else:
            print("  学习策略   : 关")
    print("=" * 64)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    except Exception:
        pass
    args = build_parser().parse_args(argv)
    _enable_dpi_awareness()
    root = project_root()

    if args.list_windows:
        try:
            return _list_windows()
        except Exception as error:
            print(f"无法列出窗口：{error}")
            return 1

    try:
        if args.config:
            config_path = Path(args.config)
            loaded = load_config(explicit=config_path, root=root)
            print(f"配置文件：{config_path}")
        else:
            requested = args.device
            if args.profile:
                requested = "cpu" if args.profile == "cpu" else "cuda"
            choice = select_profile(root, requested)
            print(f"运行配置：{choice.name}（{choice.reason}）")
            loaded = load_config(profile=choice.config_path, root=root)
        loaded = apply_overrides(
            loaded,
            window=args.window,
            model=args.model,
            device=args.device,
            fps=args.fps,
            no_debug=args.no_debug,
            telemetry=True if args.telemetry else None,
        )
        if args.mode:
            dungeon = getattr(loaded.game, "dungeon", None)
            if dungeon is not None:
                dungeon.mode = type(dungeon.mode)(args.mode)
        if args.white_map_nav:
            white_map = getattr(loaded.game, "white_map", None)
            if white_map is not None:
                white_map.navigation = args.white_map_nav
        if args.no_enter or args.dry_run:
            dungeon = getattr(loaded.game, "dungeon", None)
            if dungeon is not None:
                dungeon.auto_enter = False
    except ConfigError as error:
        print(f"配置错误：{error}")
        return 2

    if args.check_config:
        _print_summary(loaded)
        return 0

    log = setup_logging(loaded.core.logging)
    try:
        from .bootstrap import build_app

        built = build_app(loaded, log, dry_run=args.dry_run)
    except Exception as error:
        log.error("启动失败：%s", error, exc_info=True)
        print(f"启动失败：{error}")
        return 1

    log.info("热键：%s 暂停/恢复，%s 停止", loaded.core.controls.hotkeys.pause, loaded.core.controls.hotkeys.stop)
    try:
        built.runtime.run()
    except KeyboardInterrupt:
        log.info("用户中断")
        built.runtime.stop("键盘中断")
    finally:
        built.executor.release_all()
    return 0


if __name__ == "__main__":
    sys.exit(main())
