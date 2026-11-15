from __future__ import annotations

import importlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from ..core.config import CoreConfig, ModelSettings

CORE_KEYS = (
    "profile",
    "window",
    "runtime",
    "capture",
    "detection",
    "controls",
    "debug",
    "logging",
)

PLUGIN_CONFIGS = {"dnf": ("game_autopilot.games.dnf.config", "DnfConfig")}
PLUGIN_CLASSES = {"dnf": ("game_autopilot.games.dnf.plugin", "DnfPlugin")}


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class LoadedConfig:
    core: CoreConfig
    game: Any
    plugin_id: str
    game_config_model: type[BaseModel]


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"配置文件不存在：{path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"配置根节点必须是映射：{path}")
    return data


def _import(module_name: str, attribute: str):
    module = importlib.import_module(module_name)
    return getattr(module, attribute)


def _game_dir(root: Path, plugin_id: str) -> Path:
    return root / "config" / "games" / plugin_id


def _game_default(root: Path, plugin_id: str, core_raw: dict) -> dict:
    path = _game_dir(root, plugin_id) / "default.yaml"
    if path.is_file():
        return _read_yaml(path)
    # 兼容旧布局：插件配置还写在 config/default.yaml 的顶层插件段里。
    legacy = core_raw.get(plugin_id)
    if isinstance(legacy, dict):
        return legacy
    raise ConfigError(f"找不到插件配置：{path}")


def load_config(
    explicit: Path | None = None,
    profile: Path | None = None,
    root: Path | None = None,
) -> LoadedConfig:
    root = root or project_root()
    core_raw = _read_yaml(root / "config" / "default.yaml")
    explicit_raw = _read_yaml(explicit) if explicit is not None else {}

    if "plugin" in explicit_raw:
        core_raw = deep_merge(core_raw, {"plugin": explicit_raw["plugin"]})
    plugin_id = str(core_raw.get("plugin", "dnf"))

    game_raw = _game_default(root, plugin_id, core_raw)

    if profile is not None:
        profile_name = profile.stem
        core_raw = deep_merge(core_raw, _read_yaml(profile))
    else:
        profile_name = str(
            explicit_raw.get("profile") or core_raw.get("profile") or ""
        )
    game_profile = _game_dir(root, plugin_id) / "profiles" / f"{profile_name}.yaml"
    if profile_name and game_profile.is_file():
        game_raw = deep_merge(game_raw, _read_yaml(game_profile))

    if explicit_raw:
        core_raw = deep_merge(
            core_raw, {key: explicit_raw[key] for key in CORE_KEYS if key in explicit_raw}
        )
        if plugin_id in explicit_raw:
            game_raw = deep_merge(game_raw, explicit_raw[plugin_id])

    core_data = {key: core_raw[key] for key in CORE_KEYS if key in core_raw}
    try:
        core = CoreConfig.model_validate(core_data)
    except ValidationError as error:
        raise ConfigError(f"通用配置无效：\n{error}") from error

    if plugin_id not in PLUGIN_CONFIGS:
        raise ConfigError(f"未知插件：{plugin_id}")
    config_module, config_class = PLUGIN_CONFIGS[plugin_id]
    model = _import(config_module, config_class)
    try:
        game = model.model_validate(game_raw)
    except ValidationError as error:
        raise ConfigError(f"{plugin_id} 配置无效：\n{error}") from error
    return LoadedConfig(core=core, game=game, plugin_id=plugin_id, game_config_model=model)


def apply_overrides(
    loaded: LoadedConfig,
    *,
    window: str | None = None,
    model: str | None = None,
    device: str | None = None,
    fps: int | None = None,
    no_debug: bool = False,
    telemetry: bool | None = None,
) -> LoadedConfig:
    core = loaded.core.model_copy(deep=True)
    if window:
        core.window.title = window
    if fps is not None:
        core.runtime.target_fps = fps
    if no_debug:
        core.debug.enabled = False
    if telemetry is not None:
        core.debug.telemetry = telemetry
    if device:
        core.detection.device = device
    if model:
        existing = core.detection.models.get("main")
        if existing is None:
            core.detection.models["main"] = ModelSettings(path=model)
        else:
            core.detection.models["main"] = existing.model_copy(update={"path": model})
    try:
        core = CoreConfig.model_validate(core.model_dump())
    except ValidationError as error:
        raise ConfigError(f"配置覆盖无效：\n{error}") from error
    return replace(loaded, core=core)


def create_plugin(plugin_id: str):
    if plugin_id not in PLUGIN_CLASSES:
        raise ConfigError(f"未知插件：{plugin_id}")
    module_name, class_name = PLUGIN_CLASSES[plugin_id]
    return _import(module_name, class_name)()
