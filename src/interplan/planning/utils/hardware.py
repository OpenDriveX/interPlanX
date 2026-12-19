"""Hardware-adaptive conservative worker configuration passthrough for interPlanX.

Re-exports ``nuplan._fast.hardware`` without duplicating hardware-detection or
ceiling logic, and provides a Hydra ``DictConfig`` helper for inspecting resolved
worker plans while guaranteeing manual overrides always take precedence.
"""

from __future__ import annotations

from typing import Any, Optional, Union

from nuplan._fast.config import is_fast_enabled
from nuplan._fast.hardware import (
    BLAS_SINGLE_THREAD_ENV,
    DEFAULT_CITY_GROUPED_RAM_PER_WORKER_GIB,
    DEFAULT_MAX_AUTO_WORKERS,
    DEFAULT_MAX_CITY_CHUNK_SIZE,
    DEFAULT_MIN_RAM_HEADROOM_GIB,
    DEFAULT_PROCESS_RAM_PER_WORKER_GIB,
    HardwareProfile,
    WorkerPlan,
    allocate_city_workers,
    apply_single_thread_blas_env,
    city_grouped_chunks,
    compute_conservative_workers,
    detect_hardware_profile,
    extract_city_key,
    group_by_city,
    recommend_dataloader_workers,
    recommend_worker_plan,
    select_mp_start_method,
)

__all__ = [
    "BLAS_SINGLE_THREAD_ENV",
    "DEFAULT_CITY_GROUPED_RAM_PER_WORKER_GIB",
    "DEFAULT_MAX_AUTO_WORKERS",
    "DEFAULT_MAX_CITY_CHUNK_SIZE",
    "DEFAULT_MIN_RAM_HEADROOM_GIB",
    "DEFAULT_PROCESS_RAM_PER_WORKER_GIB",
    "HardwareProfile",
    "WorkerPlan",
    "allocate_city_workers",
    "apply_single_thread_blas_env",
    "city_grouped_chunks",
    "compute_conservative_workers",
    "detect_hardware_profile",
    "extract_city_key",
    "group_by_city",
    "recommend_dataloader_workers",
    "recommend_worker_plan",
    "resolve_worker_plan_from_cfg",
    "select_mp_start_method",
]


_MISSING = object()


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if hasattr(obj, "get"):
        return obj.get(key, default)
    return getattr(obj, key, default)


def resolve_worker_plan_from_cfg(
    cfg: Any,
    *,
    profile: Optional[HardwareProfile] = None,
) -> WorkerPlan:
    """Resolve the effective ``WorkerPlan`` for an interPlan / nuPlan Hydra configuration.

    Inspects ``cfg.worker`` (whether ``Sequential``, ``SingleMachineParallelExecutor``,
    or ``RayDistributed``) and delegates all hardware-ceiling calculations to
    ``nuplan._fast.hardware.recommend_worker_plan`` with full manual override precedence.
    """
    worker_cfg = _cfg_get(cfg, "worker", None)
    target = str(_cfg_get(worker_cfg, "_target_", "") or "")

    if "worker_sequential" in target or target.endswith(".Sequential"):
        return recommend_worker_plan(
            max_workers=1,
            use_process_pool=False,
            workload="cpu",
            single_thread_blas=False,
            city_grouped=False,
            profile=profile,
        )

    if "worker_ray" in target or target.endswith(".RayDistributed"):
        return recommend_worker_plan(
            max_workers=_cfg_get(worker_cfg, "threads_per_node", None),
            use_process_pool=True,
            workload="cpu",
            single_thread_blas=_cfg_get(worker_cfg, "single_thread_blas", None),
            profile=profile,
        )

    raw_use_process_pool = _cfg_get(worker_cfg, "use_process_pool", _MISSING)
    if raw_use_process_pool is _MISSING:
        # Match Hydra instantiate() omitting the kwarg -> SingleMachineParallelExecutor(use_process_pool=False).
        resolved_use_process_pool: Union[bool, str] = False
    elif raw_use_process_pool is None:
        # Explicit ``use_process_pool: null`` (as in single_machine_thread_pool.yaml).
        resolved_use_process_pool = "auto" if is_fast_enabled() else False
    else:
        resolved_use_process_pool = raw_use_process_pool

    return recommend_worker_plan(
        max_workers=_cfg_get(worker_cfg, "max_workers", None),
        use_process_pool=resolved_use_process_pool,
        workload="cpu",
        city_grouped=_cfg_get(worker_cfg, "city_grouped", None),
        mp_start_method=_cfg_get(worker_cfg, "mp_start_method", "auto"),
        single_thread_blas=_cfg_get(worker_cfg, "single_thread_blas", None),
        profile=profile,
    )
