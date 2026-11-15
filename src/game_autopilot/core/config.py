from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WindowSettings(_Strict):
    title: str = "Game Window"


class RuntimeSettings(_Strict):
    target_fps: int = Field(30, gt=0, le=240)
    max_consecutive_errors: int = Field(10, ge=1)


class CaptureSettings(_Strict):
    backend: Literal["mss", "dxgi"] = "mss"
    monitor: int = Field(1, ge=1)


class ModelSettings(_Strict):
    path: str
    conf_threshold: float = Field(0.5, ge=0.0, le=1.0)
    iou_threshold: float = Field(0.45, ge=0.0, le=1.0)
    classes: list[int] | None = None
    imgsz: int | None = Field(None, gt=0)
    max_det: int = Field(300, gt=0)
    class_names: list[str] | None = None


class DetectionSettings(_Strict):
    device: str = "cpu"
    backend: Literal["ultralytics", "onnxruntime"] = "ultralytics"
    cpu_threads: int = Field(0, ge=0)
    models: dict[str, ModelSettings] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_backend(self) -> "DetectionSettings":
        if self.backend != "onnxruntime":
            return self
        if self.device != "cpu":
            raise ValueError("detection.backend=onnxruntime 要求 detection.device=cpu")
        for name, model in self.models.items():
            suffix = Path(model.path).suffix.lower()
            if suffix and suffix != ".onnx":
                raise ValueError(
                    f"模型「{name}」使用 onnxruntime，但文件不是 .onnx：{model.path}"
                )
        return self


class HotkeySettings(_Strict):
    start: str = "f1"
    pause: str = "f2"
    stop: str = "f3"


class ControlSettings(_Strict):
    humanize: bool = True
    random_delay_range: tuple[float, float] = (0.02, 0.08)
    mouse_speed: float = Field(0.2, gt=0)
    smooth_mouse: bool = True
    hotkeys: HotkeySettings = Field(default_factory=HotkeySettings)

    @model_validator(mode="after")
    def _validate_delay(self) -> "ControlSettings":
        low, high = self.random_delay_range
        if not 0 <= low <= high:
            raise ValueError("controls.random_delay_range 必须满足 0 <= 下限 <= 上限")
        return self


class DebugSettings(_Strict):
    enabled: bool = False
    show_detections: bool = False
    show_fps: bool = False
    show_state: bool = False
    telemetry: bool = False
    telemetry_path: str = "logs/telemetry.jsonl"
    save_screenshots: bool = False
    screenshot_interval: int = Field(10, gt=0)
    screenshot_dir: str = "data/screenshots"


class LoggingSettings(_Strict):
    level: str = "INFO"
    dir: str = "logs"
    console: bool = True


class CoreConfig(_Strict):
    profile: str = "high"
    window: WindowSettings = Field(default_factory=WindowSettings)
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)
    capture: CaptureSettings = Field(default_factory=CaptureSettings)
    detection: DetectionSettings = Field(default_factory=DetectionSettings)
    controls: ControlSettings = Field(default_factory=ControlSettings)
    debug: DebugSettings = Field(default_factory=DebugSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
