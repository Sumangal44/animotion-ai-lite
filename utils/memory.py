"""Memory monitoring, MPS/CPU device selection, and cache cleanup utilities."""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from typing import Optional, Tuple

# Enable CPU fallback for any PyTorch operators not yet implemented on Apple MPS
# (such as ReflectionPad2d on older PyTorch builds). Must be set before importing torch.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import psutil
import torch


@dataclass(frozen=True)
class MemorySnapshot:
    """Point-in-time host and MPS unified memory usage in megabytes."""

    process_rss_mb: float
    system_used_mb: float
    system_available_mb: float
    system_total_mb: float
    system_percent: float
    mps_allocated_mb: Optional[float] = None
    mps_driver_mb: Optional[float] = None


def _bytes_to_mb(num_bytes: int | float) -> float:
    return float(num_bytes) / (1024.0 * 1024.0)


def get_memory_snapshot() -> MemorySnapshot:
    """Collect current process RSS, unified system RAM, and MPS allocation stats."""
    proc = psutil.Process(os.getpid())
    rss_mb = _bytes_to_mb(proc.memory_info().rss)
    vm = psutil.virtual_memory()

    mps_alloc_mb: Optional[float] = None
    mps_driver_mb: Optional[float] = None
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        try:
            if hasattr(torch.mps, "current_allocated_memory"):
                mps_alloc_mb = _bytes_to_mb(torch.mps.current_allocated_memory())
            if hasattr(torch.mps, "driver_allocated_memory"):
                mps_driver_mb = _bytes_to_mb(torch.mps.driver_allocated_memory())
        except Exception:
            # MPS driver queries can fail before MPS context initialization or on fallback.
            pass

    return MemorySnapshot(
        process_rss_mb=rss_mb,
        system_used_mb=_bytes_to_mb(vm.used),
        system_available_mb=_bytes_to_mb(vm.available),
        system_total_mb=_bytes_to_mb(vm.total),
        system_percent=float(vm.percent),
        mps_allocated_mb=mps_alloc_mb,
        mps_driver_mb=mps_driver_mb,
    )


def format_memory_status(snapshot: MemorySnapshot) -> str:
    """Format a compact single-line telemetry string for UI and logs."""
    base = (
        f"Process RSS: {snapshot.process_rss_mb:.0f} MB | "
        f"Unified RAM: {snapshot.system_used_mb / 1024:.2f}/"
        f"{snapshot.system_total_mb / 1024:.2f} GB ({snapshot.system_percent:.0f}%)"
    )
    if snapshot.mps_allocated_mb is not None:
        mps_part = f" | MPS Tensor: {snapshot.mps_allocated_mb:.1f} MB"
        if snapshot.mps_driver_mb is not None:
            mps_part += f" (Driver: {snapshot.mps_driver_mb:.1f} MB)"
        return base + mps_part
    return base


def cleanup_memory(device: torch.device | str | None = None, synchronize: bool = False) -> None:
    """Force Python garbage collection and release cached Apple MPS buffers."""
    gc.collect()
    use_mps = False
    if device is not None:
        use_mps = str(device).startswith("mps")
    elif hasattr(torch, "mps") and torch.backends.mps.is_available():
        use_mps = True

    if use_mps and hasattr(torch, "mps") and torch.backends.mps.is_available():
        try:
            if synchronize and hasattr(torch.mps, "synchronize"):
                torch.mps.synchronize()
            if hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass


def select_device(prefer_mps: bool = True) -> Tuple[torch.device, str]:
    """Select Apple MPS when supported and verified, otherwise fall back to CPU."""
    if not prefer_mps:
        return torch.device("cpu"), "CPU selected explicitly by user."

    if not torch.backends.mps.is_built():
        return torch.device("cpu"), "PyTorch built without MPS support; using CPU fallback."

    if not torch.backends.mps.is_available():
        return torch.device("cpu"), "MPS device unavailable on this host; using CPU fallback."

    try:
        probe = torch.zeros((1, 3, 16, 16), dtype=torch.float32, device="mps")
        _ = (probe + 1.0).cpu()
        del probe
        cleanup_memory("mps", synchronize=True)
        return torch.device("mps"), "Apple Silicon MPS backend active (PYTORCH_ENABLE_MPS_FALLBACK=1)."
    except Exception as exc:
        return torch.device("cpu"), f"MPS probe failed ({exc}); using CPU fallback."
