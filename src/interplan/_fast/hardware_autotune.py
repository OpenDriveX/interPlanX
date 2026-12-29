"""Hardware-adaptive optimal defaults for interPlanX CPU/GPU execution.

Detects physical CPU cores, affinity/cgroup quotas, available RAM, and (lazily,
only when PyTorch CUDA is relevant or explicitly queried) GPU count & free VRAM
using official Python stdlib and PyTorch APIs. Selects the fastest safe execution
backend, worker count, batch size, and default device while preserving full
manual override precedence and conservative resource headroom.
"""

from __future__ import annotations

import multiprocessing
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

from nuplan._fast.hardware import (
    compute_conservative_workers,
    detect_hardware_profile,
)
from nuplan.planning.utils.multithreading.worker_parallel import (
    SingleMachineParallelExecutor,
)
from nuplan.planning.utils.multithreading.worker_sequential import Sequential

_GIB = 1024**3


@dataclass(frozen=True)
class GpuSnapshot:
    """Snapshot of visible CUDA devices via official PyTorch APIs (zero init if torch unused)."""

    available: bool
    device_count: int
    min_free_vram_gib: float
    total_vram_gib: float
    cuda_initialized: bool


@dataclass(frozen=True)
class CustomExecutionPlan:
    """Resolved execution plan for arbitrary custom user planners on native C++20 sim+metrics."""

    backend: str  # "sequential" | "cow_zygote" | "fork_cow" | "forkserver" | "thread_pool" | "gpu_pipeline" | "multi_gpu_spawn" | "ray_worker_native"
    num_workers: int
    cpp_threads: int
    batch_size: int
    device: str  # "cpu" | "cuda"
    manual_override: bool = False


def is_torch_cuda_initialized() -> bool:
    """Return True if PyTorch is already imported and CUDA has been initialized (never imports torch)."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return False
    try:
        return bool(cuda.is_initialized())
    except Exception:
        return False


def _visible_cuda_env_empty() -> bool:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return False
    cleaned = raw.strip()
    return cleaned == "" or cleaned in ("-1", "NoDevFiles")


def probe_gpu_snapshot(*, allow_import_torch: bool = False) -> GpuSnapshot:
    """Query CUDA GPU availability and memory via official ``torch.cuda`` APIs."""
    if _visible_cuda_env_empty():
        return GpuSnapshot(False, 0, 0.0, 0.0, is_torch_cuda_initialized())
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        if not allow_import_torch:
            return GpuSnapshot(False, 0, 0.0, 0.0, False)
        try:
            import torch as torch_mod  # type: ignore[no-redef]
        except Exception:
            return GpuSnapshot(False, 0, 0.0, 0.0, False)

    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return GpuSnapshot(False, 0, 0.0, 0.0, False)
    try:
        is_init = bool(cuda.is_initialized())
        if not cuda.is_available():
            return GpuSnapshot(False, 0, 0.0, 0.0, is_init)
        count = int(cuda.device_count())
        if count <= 0:
            return GpuSnapshot(False, 0, 0.0, 0.0, is_init)
        if not is_init:
            # Never call torch.cuda.get_device_properties() when CUDA is uninitialized:
            # PyTorch's get_device_properties() triggers _lazy_init() and creates a live CUDA
            # context in the parent process, breaking subsequent multi_gpu_spawn & fork_cow.
            try:
                from nuplan._fast.external_eval import _probe_visible_gpus_without_cuda_init

                gpu_info = _probe_visible_gpus_without_cuda_init()
                frees = [float(fg) for _, fg in gpu_info if fg > 0.0]
            except Exception:
                frees = []
            min_free = min(frees) if frees else 0.0
            return GpuSnapshot(
                available=True,
                device_count=count,
                min_free_vram_gib=min_free,
                total_vram_gib=min_free,
                cuda_initialized=False,
            )
        totals = []
        frees = []
        for idx in range(count):
            props = cuda.get_device_properties(idx)
            tot_gib = float(props.total_memory) / _GIB
            totals.append(tot_gib)
            try:
                free_b, _tot_b = cuda.mem_get_info(idx)
                frees.append(float(free_b) / _GIB)
            except Exception:
                frees.append(tot_gib * 0.75)
        return GpuSnapshot(
            available=True,
            device_count=count,
            min_free_vram_gib=min(frees) if frees else 0.0,
            total_vram_gib=min(totals) if totals else 0.0,
            cuda_initialized=bool(cuda.is_initialized()),
        )
    except Exception:
        return GpuSnapshot(False, 0, 0.0, 0.0, is_torch_cuda_initialized())


def resolve_default_device(device: Optional[str] = None) -> str:
    """Select fastest available device ('cuda' if PyTorch GPU available, else 'cpu'); manual overrides win."""
    if device is not None:
        cleaned = str(device).strip().lower()
        if cleaned and cleaned != "auto":
            return str(device).strip()
    env_dev = os.environ.get("INTERPLAN_DEVICE", "").strip()
    if env_dev and env_dev.lower() != "auto":
        return env_dev
    snap = probe_gpu_snapshot(allow_import_torch=True)
    return "cuda" if snap.available else "cpu"


def resolve_batch_size(
    num_scenarios: int,
    *,
    device: str = "cpu",
    manual_batch_size: Optional[int] = None,
) -> int:
    """Choose a hardware-adaptive safe batch size respecting VRAM/RAM headroom and manual overrides."""
    n = max(1, int(num_scenarios))
    if manual_batch_size is not None:
        return max(1, min(n, int(manual_batch_size)))
    env_bs = os.environ.get("INTERPLAN_BATCH_SIZE", "").strip()
    if env_bs:
        try:
            return max(1, min(n, int(env_bs)))
        except ValueError:
            pass
    if str(device).startswith("cuda"):
        snap = probe_gpu_snapshot(allow_import_torch=False)
        if snap.available and snap.min_free_vram_gib > 0.0:
            # Conservative ~1.5-2 scenarios per GiB free VRAM, capped at 32 so model VRAM never OOMs
            vram_cap = max(1, min(32, int(snap.min_free_vram_gib * 1.5)))
            return min(n, vram_cap)
        return min(n, 8)
    profile = detect_hardware_profile()
    cpu_cap = max(1, min(32, int(profile.effective_physical_cpus * 0.5)))
    return min(n, cpu_cap)


def os_thread_count() -> int:
    """Return the current process OS thread count (including C++/jemalloc/OpenBLAS threads)."""
    if sys.platform == "linux":
        try:
            return len(os.listdir("/proc/self/task"))
        except OSError:
            pass
    import threading

    return threading.active_count()


def _mp_method_supported(method: str) -> bool:
    if sys.platform != "linux":
        return False
    try:
        return method in multiprocessing.get_all_start_methods()
    except Exception:
        return False


def is_fork_safe() -> bool:
    """Return True ONLY when POSIX fork() is 100% deadlock-free (single OS thread, no CUDA)."""
    return _mp_method_supported("fork") and os_thread_count() <= 1 and not is_torch_cuda_initialized()


def _is_main_module_forkserver_safe() -> bool:
    """Guard against recursive re-execution of unguarded top-level scripts or stdin."""
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        return False
    if getattr(main_mod, "__spec__", None) is not None:
        return True
    main_file = getattr(main_mod, "__file__", None)
    if not main_file or main_file in ("<stdin>", "<string>"):
        return False
    p = Path(main_file)
    if not p.is_file():
        return False
    try:
        return "__main__" in p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False


class _NullPickleSink:
    """Zero-allocation writable sink for verifying picklability without retaining serialized bytes."""

    __slots__ = ()

    def write(self, data: Any) -> int:
        return len(data)


def _planners_picklable_for_forkserver(runners: Any) -> bool:
    """Verify every distinct runner planner instance can be pickled cleanly for process workers."""
    if not runners:
        return False
    seen_ids = set()
    for r in runners:
        p = r.planner
        if id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        try:
            pickle.Pickler(_NullPickleSink(), protocol=pickle.HIGHEST_PROTOCOL).dump(p)  # type: ignore[arg-type]
        except Exception:
            return False
    return True


def _is_main_module_spawn_safe(runners: Any) -> bool:
    """Return False when multiprocessing.spawn would fail (e.g. ``<stdin>``) or recurse."""
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        return False
    if getattr(getattr(main_mod, "__spec__", None), "name", None) is not None:
        return True
    main_file = getattr(main_mod, "__file__", None)
    if main_file is None:
        # Under `python -c` / Jupyter / REPL, spawn skips init_main_from_path; safe iff no planner lives in __main__.
        return not any(type(r.planner).__module__ == "__main__" for r in runners)
    if not isinstance(main_file, str) or not main_file or main_file in ("<stdin>", "<string>"):
        return False
    p = Path(main_file)
    if not p.is_file():
        return False
    try:
        return "__main__" in p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False


def is_forkserver_safe(runners: Any) -> bool:
    """Return True if deadlock-free forkserver workers can execute these runners cleanly."""
    return (
        _mp_method_supported("forkserver")
        and _is_main_module_forkserver_safe()
        and _planners_picklable_for_forkserver(runners)
    )


def is_cow_zygote_safe(runners: Any) -> bool:
    """Return True if the strictly single-threaded C++20 CoW zygote can execute these runners."""
    if sys.platform != "linux" or not runners or not _mp_method_supported("fork"):
        return False
    if any(type(r.planner).__module__ == "__main__" for r in runners) and not _is_main_module_forkserver_safe():
        return False
    return _planners_picklable_for_forkserver(runners)


def _host_has_visible_gpu_hint() -> bool:
    if _visible_cuda_env_empty():
        return False
    return (
        probe_gpu_snapshot(allow_import_torch=False).available
        or os.path.exists("/dev/nvidia0")
        or os.path.exists("/dev/nvidiactl")
    )


def _device_val_uses_cuda(val: Any) -> bool:
    if val is None:
        return False
    dev_type = getattr(val, "type", None)
    if isinstance(dev_type, str):
        return dev_type.lower().startswith("cuda")
    s = str(val).strip().lower()
    if s.startswith("cuda"):
        return True
    return s == "auto" and _host_has_visible_gpu_hint()


def _device_val_has_explicit_nonzero_cuda_index(val: Any) -> bool:
    """Return True if ``val`` pins a non-zero CUDA ordinal (e.g. 'cuda:1' or torch.device('cuda', 1))."""
    if val is None:
        return False
    dev_type = getattr(val, "type", None)
    if isinstance(dev_type, str):
        if dev_type.lower() != "cuda":
            return False
        idx = getattr(val, "index", None)
        return idx is not None and int(idx) != 0
    if isinstance(val, str):
        cleaned = val.strip().lower()
        if cleaned.startswith("cuda:"):
            suffix = cleaned.split(":", 1)[1].strip()
            try:
                return int(suffix) != 0
            except ValueError:
                return True
    return False


def _planners_target_explicit_nonzero_cuda_ordinal(runners: Any) -> bool:
    """Return True if any runner's planner targets an explicit non-zero CUDA ordinal."""
    planners = [r.planner for r in runners]
    try:
        from nuplan._fast.external_eval import _planners_target_explicit_nonzero_cuda_ordinal as _np_check

        return bool(_np_check(planners))
    except Exception:
        pass
    seen: set[int] = set()
    for planner in planners:
        pid = id(planner)
        if pid in seen:
            continue
        seen.add(pid)
        for obj in (planner, getattr(planner, "_core", None), getattr(planner, "_model_loader", None)):
            if obj is None:
                continue
            for attr in ("_device_spec", "_device", "device"):
                if _device_val_has_explicit_nonzero_cuda_index(getattr(obj, attr, None)):
                    return True
    return False


def _planner_uses_cuda(planner: Any) -> bool:
    """Best-effort check whether a custom planner targets CUDA without triggering CUDA init."""
    ml_loader = getattr(planner, "_model_loader", None)
    if ml_loader is not None and hasattr(ml_loader, "_device_spec"):
        ds = getattr(ml_loader, "_device_spec", None)
        if ds is None or (isinstance(ds, str) and ds.strip().lower() in ("", "auto")):
            if _host_has_visible_gpu_hint():
                return True
    checks = (
        (planner, ("_device_spec", "_device", "device")),
        (getattr(planner, "_core", None), ("_device_spec", "device", "_device")),
        (ml_loader, ("_device_spec", "device", "_device")),
    )
    if any(
        obj is not None and _device_val_uses_cuda(getattr(obj, attr, None))
        for obj, attrs in checks
        for attr in attrs
    ):
        return True
    if "torch" in sys.modules:
        try:
            from nuplan._fast.external_eval import _planners_hold_live_cuda_tensors

            if _planners_hold_live_cuda_tensors([planner]):
                return True
        except Exception:
            pass
    return False


def _has_external_shm_gpu_server() -> bool:
    """Return True if an external SHM GPU inference server is active (workers stay pure CPU!)."""
    return bool(
        os.environ.get("INTERPLAN_GPU_SERVER_SOCK", "").strip()
        or os.environ.get("NUPLAN_GPU_SERVER_SOCK", "").strip()
    )


def _probe_multi_gpu_workers(
    worker: Any,
    num_cpus: Optional[int],
    num_scenarios: int,
) -> Tuple[int, list[str]]:
    """Probe visible quiet GPUs without initializing CUDA in parent and size pinned GPU workers."""
    if _visible_cuda_env_empty() or num_scenarios < 2:
        return 1, []
    try:
        from nuplan._fast.external_eval import (
            _probe_visible_gpus_without_cuda_init,
            _resolve_external_gpu_workers,
        )

        gpu_info = _probe_visible_gpus_without_cuda_init()
        if not gpu_info:
            return 1, []
        if isinstance(worker, SingleMachineParallelExecutor):
            return _resolve_external_gpu_workers(worker, num_cpus, num_scenarios, gpu_info)
        eligible = [(tok, fg) for tok, fg in gpu_info if fg >= 3.5]
        if not eligible:
            eligible = [max(gpu_info, key=lambda pair: pair[1])]
        n_w = max(1, min(len(eligible), num_scenarios))
        return n_w, [tok for tok, _ in eligible[:n_w]]
    except Exception:
        return 1, []


def _compute_conservative_cow_workers(num_scenarios: int, num_cpus: Optional[int]) -> int:
    """Conservative CoW worker count keeping >=15% CPU and >=20% RAM headroom (matches nuplan-devkitX)."""
    profile = detect_hardware_profile()
    eff_phys = max(1, int(profile.effective_physical_cpus))
    if num_cpus is not None and num_cpus > 1:
        eff_phys = max(1, eff_phys // int(num_cpus))
    cpu_cap = max(1, min(48, int(eff_phys * 0.85)))
    ram_avail = float(profile.available_ram_gib)
    if ram_avail > 0.0:
        usable_ram = max(0.5, ram_avail * 0.80 - 1.5)
        ram_cap = max(1, int(usable_ram / 0.25))
    else:
        ram_cap = cpu_cap
    return max(1, min(num_scenarios, cpu_cap, ram_cap))


def _resolve_worker_budget(worker: Any, num_scenarios: int, num_cpus: Optional[int]) -> Tuple[int, bool]:
    """Return ``(workers, is_manual)`` honoring worker manual overrides and env overrides."""
    env_w = os.environ.get("INTERPLAN_NATIVE_WORKERS", "").strip()
    if env_w:
        try:
            return max(1, min(num_scenarios, int(env_w))), True
        except ValueError:
            pass
    if isinstance(worker, Sequential) or num_scenarios <= 1:
        return 1, isinstance(worker, Sequential)
    if isinstance(worker, SingleMachineParallelExecutor):
        plan = worker.worker_plan
        cap = int(plan.max_workers)
        is_manual = bool(getattr(plan, "manual_max_workers", False))
        if not is_manual and num_cpus is not None and num_cpus > 1:
            cap = max(1, cap // int(num_cpus))
        return max(1, min(num_scenarios, cap)), is_manual
    n_w = getattr(worker, "number_of_threads", None)
    if isinstance(n_w, int) and n_w >= 1:
        cap = n_w
        if num_cpus is not None and num_cpus > 1:
            cap = max(1, cap // int(num_cpus))
        return max(1, min(num_scenarios, cap)), False
    auto_w = compute_conservative_workers(use_process_pool=True, city_grouped=True)
    return max(1, min(num_scenarios, auto_w)), False


def resolve_custom_execution_plan(
    runners: Any,
    *,
    worker: Any,
    num_gpus: Optional[float] = None,
    num_cpus: Optional[int] = None,
) -> CustomExecutionPlan:
    """Resolve the fastest safe hardware-adaptive execution plan for custom planners."""
    n_sc = len(runners)
    if n_sc <= 1 or isinstance(worker, Sequential):
        return CustomExecutionPlan(
            backend="sequential",
            num_workers=1,
            cpp_threads=min(4, max(1, compute_conservative_workers(use_process_pool=False, workload="io"))),
            batch_size=1,
            device="cuda" if (num_gpus and float(num_gpus) > 0.0) else "cpu",
            manual_override=isinstance(worker, Sequential),
        )

    workers, manual_w = _resolve_worker_budget(worker, n_sc, num_cpus)
    cpp_threads = max(1, min(32, workers))
    is_ray = type(worker).__name__.startswith("Ray")
    req_gpus = float(num_gpus) if num_gpus is not None else 0.0
    cuda_init = is_torch_cuda_initialized()
    shm_gpu_srv = _has_external_shm_gpu_server()
    seen_p_ids: set[int] = set()
    unique_planners = []
    for r in runners:
        pid = id(r.planner)
        if pid not in seen_p_ids:
            seen_p_ids.add(pid)
            unique_planners.append(r.planner)
    distinct_planners = len(seen_p_ids) == n_sc
    planner_cuda = (not shm_gpu_srv) and any(_planner_uses_cuda(p) for p in unique_planners)
    uses_gpu = (req_gpus > 0.0) or cuda_init or planner_cuda

    # Explicit user override via INTERPLAN_EXEC_MODE
    env_mode = os.environ.get("INTERPLAN_EXEC_MODE", "").strip().lower()
    if env_mode in (
        "sequential",
        "cow_zygote",
        "forkserver",
        "fork_cow",
        "thread_pool",
        "gpu_pipeline",
        "multi_gpu_spawn",
        "ray_worker_native",
    ):
        dev = "cuda" if (uses_gpu or env_mode == "multi_gpu_spawn") else "cpu"
        bs = resolve_batch_size(n_sc, device=dev)
        safe_cpu_fallback = "thread_pool" if distinct_planners else "sequential"
        if env_mode == "fork_cow" and not is_fork_safe():
            if uses_gpu:
                env_mode = "gpu_pipeline"
            elif is_cow_zygote_safe(runners):
                env_mode = "cow_zygote"
            elif is_forkserver_safe(runners):
                env_mode = "forkserver"
            else:
                env_mode = safe_cpu_fallback
        elif env_mode == "cow_zygote" and (uses_gpu or not is_cow_zygote_safe(runners)):
            env_mode = "gpu_pipeline" if uses_gpu else safe_cpu_fallback
        elif env_mode == "forkserver" and (uses_gpu or not is_forkserver_safe(runners)):
            env_mode = "gpu_pipeline" if uses_gpu else safe_cpu_fallback
        elif env_mode == "thread_pool" and not distinct_planners:
            env_mode = "sequential"
        elif env_mode == "multi_gpu_spawn":
            if (
                cuda_init
                or n_sc < 2
                or not _is_main_module_spawn_safe(runners)
                or _planners_target_explicit_nonzero_cuda_ordinal(runners)
                or not _planners_picklable_for_forkserver(runners)
            ):
                env_mode = "gpu_pipeline"
            else:
                mg_w, mg_gpus = _probe_multi_gpu_workers(worker, num_cpus, n_sc)
                if mg_w < 2 or not mg_gpus:
                    env_mode = "gpu_pipeline"
                else:
                    return CustomExecutionPlan(
                        backend="multi_gpu_spawn",
                        num_workers=mg_w,
                        cpp_threads=max(2, min(8, cpp_threads)),
                        batch_size=bs,
                        device="cuda",
                        manual_override=True,
                    )
        return CustomExecutionPlan(
            backend=env_mode,
            num_workers=1 if env_mode == "sequential" else workers,
            cpp_threads=cpp_threads,
            batch_size=bs,
            device=dev,
            manual_override=True,
        )

    # Ray worker with GPU allocation or multi-node distributed cluster:
    # let Ray place GPUs / distribute across nodes while running city-grouped C++20 sim+metrics inside Ray workers!
    if is_ray and (req_gpus > 0.0 or bool(getattr(worker, "_use_distributed", False))):
        return CustomExecutionPlan(
            backend="ray_worker_native",
            num_workers=workers,
            cpp_threads=1,
            batch_size=1,
            device="cuda" if req_gpus > 0.0 else "cpu",
            manual_override=manual_w,
        )

    # Direct GPU planner (without external SHM GPU server): NEVER fork a CUDA context!
    # When multiple quiet GPUs are available and CUDA is uninitialized in parent, spawn 1
    # pinned worker per GPU (running full C++20/GPU pipelining inside each worker); otherwise
    # run in-process C++20/GPU pipelined execution.
    if uses_gpu:
        bs = resolve_batch_size(n_sc, device="cuda")
        pipe_threads = max(2, min(16, cpp_threads))
        if (
            not cuda_init
            and n_sc >= 8
            and not (0.0 < req_gpus < 1.0)
            and isinstance(worker, SingleMachineParallelExecutor)
            and worker.use_process_pool
            and _is_main_module_spawn_safe(runners)
            and not _planners_target_explicit_nonzero_cuda_ordinal(runners)
            and _planners_picklable_for_forkserver(runners)
        ):
            mg_w, mg_gpus = _probe_multi_gpu_workers(worker, num_cpus, n_sc)
            if mg_w >= 2 and len(set(mg_gpus)) >= 2:
                return CustomExecutionPlan(
                    backend="multi_gpu_spawn",
                    num_workers=mg_w,
                    cpp_threads=max(2, min(8, pipe_threads)),
                    batch_size=bs,
                    device="cuda",
                    manual_override=manual_w,
                )
        return CustomExecutionPlan(
            backend="gpu_pipeline",
            num_workers=pipe_threads,
            cpp_threads=pipe_threads,
            batch_size=bs,
            device="cuda",
            manual_override=manual_w,
        )

    # Pure-CPU custom planner OR external SHM GPU server:
    # Prioritize 100% deadlock-free process parallelism with 1x shared CoW NativeMaps!
    want_proc_pool = True
    mp_start = "auto"
    if isinstance(worker, SingleMachineParallelExecutor):
        want_proc_pool = bool(worker.use_process_pool)
        mp_start = worker.worker_plan.mp_start_method or "auto"

    if want_proc_pool and n_sc >= 2:
        eff_w = max(1, min(workers, n_sc))
        cow_w = (
            max(eff_w, _compute_conservative_cow_workers(n_sc, num_cpus))
            if (not manual_w and isinstance(worker, SingleMachineParallelExecutor))
            else eff_w
        )
        # Direct fork() is ONLY permitted when OS thread count == 1 (zero jemalloc/OpenBLAS/Arrow threads).
        if mp_start in ("auto", "fork") and is_fork_safe():
            return CustomExecutionPlan(
                backend="fork_cow",
                num_workers=cow_w,
                cpp_threads=max(1, min(32, cow_w)),
                batch_size=1,
                device="cpu",
                manual_override=manual_w,
            )
        # Strictly 1-thread C++20 CoW Zygote: 1x 400MB CoW NativeMaps, 0% deadlock risk!
        if mp_start in ("auto", "fork", "forkserver") and is_cow_zygote_safe(runners):
            return CustomExecutionPlan(
                backend="cow_zygote",
                num_workers=cow_w,
                cpp_threads=max(1, min(32, cow_w)),
                batch_size=1,
                device="cpu",
                manual_override=manual_w,
            )
        # Fallback to stdlib forkserver if explicitly requested
        if mp_start == "forkserver" and is_forkserver_safe(runners):
            return CustomExecutionPlan(
                backend="forkserver",
                num_workers=eff_w,
                cpp_threads=max(1, min(32, eff_w)),
                batch_size=1,
                device="cpu",
                manual_override=manual_w,
            )

    # Thread pool when use_process_pool=False, unpicklable local planner, or non-Linux without forkserver
    distinct_planners = len({id(r.planner) for r in runners}) == n_sc
    if distinct_planners and n_sc >= 2:
        return CustomExecutionPlan(
            backend="thread_pool",
            num_workers=max(1, min(workers, n_sc)),
            cpp_threads=cpp_threads,
            batch_size=resolve_batch_size(n_sc, device="cpu"),
            device="cpu",
            manual_override=manual_w,
        )

    return CustomExecutionPlan(
        backend="sequential",
        num_workers=1,
        cpp_threads=cpp_threads,
        batch_size=1,
        device="cpu",
        manual_override=manual_w,
    )


__all__ = [
    "CustomExecutionPlan",
    "GpuSnapshot",
    "is_cow_zygote_safe",
    "is_fork_safe",
    "is_forkserver_safe",
    "is_torch_cuda_initialized",
    "os_thread_count",
    "probe_gpu_snapshot",
    "resolve_batch_size",
    "resolve_custom_execution_plan",
    "resolve_default_device",
]
