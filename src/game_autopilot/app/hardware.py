from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

GIB = 1024**3
HIGH_SPEC_MEMORY = 4 * GIB


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    total_memory_bytes: int

    @property
    def total_memory_gib(self) -> float:
        return self.total_memory_bytes / GIB


@dataclass(frozen=True)
class HardwareInfo:
    cuda_available: bool
    gpus: tuple[GpuInfo, ...] = ()
    reason: str = ""

    @property
    def best_gpu(self) -> Optional[GpuInfo]:
        return max(self.gpus, key=lambda gpu: (gpu.total_memory_bytes, -gpu.index), default=None)

    @property
    def is_high_spec(self) -> bool:
        gpu = self.best_gpu
        return self.cuda_available and gpu is not None and gpu.total_memory_bytes >= HIGH_SPEC_MEMORY


@dataclass(frozen=True)
class ProfileChoice:
    name: str
    device: str
    config_path: Path
    reason: str


def detect_hardware(torch_module: Any = None) -> HardwareInfo:
    if torch_module is None:
        try:
            import torch
        except Exception:
            return HardwareInfo(False, reason="未安装 PyTorch")
        torch_module = torch

    cuda = getattr(torch_module, "cuda", None)
    if cuda is None:
        return HardwareInfo(False, reason="PyTorch 没有 CUDA 接口")
    try:
        if not bool(cuda.is_available()):
            return HardwareInfo(False, reason="CUDA 不可用")
        count = int(cuda.device_count())
    except Exception as error:
        return HardwareInfo(False, reason=f"CUDA 探测失败：{error}")

    gpus: list[GpuInfo] = []
    for index in range(max(count, 0)):
        try:
            props = cuda.get_device_properties(index)
            gpus.append(
                GpuInfo(
                    index=index,
                    name=str(getattr(props, "name", f"CUDA:{index}")),
                    total_memory_bytes=int(getattr(props, "total_memory")),
                )
            )
        except Exception:
            continue
    if not gpus:
        return HardwareInfo(True, reason="无法读取 CUDA 设备属性")
    hardware = HardwareInfo(True, tuple(gpus))
    best = hardware.best_gpu
    reason = (
        f"最佳显卡 {best.name} 显存 {best.total_memory_gib:.2f} GiB"
        if best
        else "未检测到可用 CUDA 显卡"
    )
    return HardwareInfo(True, tuple(gpus), reason)


def select_profile(root: Path, requested_device: Optional[str] = None) -> ProfileChoice:
    if requested_device == "cpu":
        name, device, reason = "cpu", "cpu", "使用手动 CPU 覆盖"
    elif requested_device == "cuda":
        name, device, reason = "high", "cuda", "使用手动 CUDA 覆盖"
    else:
        hardware = detect_hardware()
        if hardware.is_high_spec and hardware.best_gpu is not None:
            name = "high"
            gpu = hardware.best_gpu
            device = f"cuda:{gpu.index}" if gpu.index else "cuda"
            reason = hardware.reason
        else:
            name, device, reason = "cpu", "cpu", hardware.reason or "未检测到可用 CUDA 显卡"
    return ProfileChoice(
        name=name,
        device=device,
        config_path=root / "config" / "profiles" / f"{name}.yaml",
        reason=reason,
    )
