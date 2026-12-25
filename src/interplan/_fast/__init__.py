"""Optional C++20 native extension loader and hardware-adaptive defaults for interPlanX."""
from __future__ import annotations

import os
from typing import Any, Optional

from interplan._fast.hardware_autotune import (
    CustomExecutionPlan,
    GpuSnapshot,
    is_torch_cuda_initialized,
    probe_gpu_snapshot,
    resolve_batch_size,
    resolve_custom_execution_plan,
    resolve_default_device,
)

_CPP_LOADED = False
_CPP_MOD: Optional[Any] = None


def get_fast_interplan_cpp() -> Optional[Any]:
    """Return the compiled ``interplan._fast_interplan_cpp`` module or ``None`` if disabled/unavailable."""
    global _CPP_LOADED, _CPP_MOD
    if os.environ.get("NUPLAN_FAST", "1") == "0" or os.environ.get("INTERPLAN_CPP", "1") == "0":
        return None
    if not _CPP_LOADED:
        _CPP_LOADED = True
        try:
            from interplan import _fast_interplan_cpp  # type: ignore[attr-defined]

            _CPP_MOD = _fast_interplan_cpp
        except Exception:
            _CPP_MOD = None
    return _CPP_MOD


__all__ = [
    "CustomExecutionPlan",
    "GpuSnapshot",
    "get_fast_interplan_cpp",
    "is_torch_cuda_initialized",
    "probe_gpu_snapshot",
    "resolve_batch_size",
    "resolve_custom_execution_plan",
    "resolve_default_device",
]
