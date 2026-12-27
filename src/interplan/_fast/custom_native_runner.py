"""Universal C++20 native simulation + metrics runner for arbitrary custom AbstractPlanners.

Decouples interPlanX's C++20 NativeMap, NativeDb, AgentsModifier, TwoStageController
(LQRTracker + KinematicBicycleModel), IDMAgentManager, and 17-metric MetricsEngine
from IDMMobilPlanner so ANY external user planner (PaSFlow, PaSFlowVNext, MLPlanner,
SimplePlanner, PDM, DiffusionPlanner, PyTorch CPU/GPU models) achieves >100x non-planner
speedup with exact parity and zero changes to user model code.
"""

from __future__ import annotations

import concurrent.futures
import logging
import multiprocessing
import os
import pickle
import sys
import time
import traceback
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from nuplan.common.actor_state.state_representation import StateSE2, TimePoint
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.common.maps.maps_datatypes import TrafficLightStatusData, TrafficLightStatusType
from nuplan.planning.simulation.history.simulation_history_buffer import (
    SimulationHistoryBuffer,
)
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner,
    PlannerInitialization,
    PlannerInput,
)
from nuplan.planning.simulation.planner.planner_report import MLPlannerReport, PlannerReport
from nuplan.planning.simulation.runner.runner_report import RunnerReport
from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import (
    SimulationIteration,
)
from nuplan.planning.utils.multithreading.worker_pool import Task

from interplan._fast._forkserver_worker import _PY_EGO_TYPES_FAST as _PY_EGO_TYPES
from interplan._fast._forkserver_worker import (
    _PY_OBS_TYPES_FAST,
    _build_worker_history_buffer,
    _extract_traj_step_args,
    _get_worker_imports,
    _pack_planner_report_data,
    _reset_planner_runtime_buffers,
    is_native_map_enabled,
    run_session_loop,
)
from interplan._fast.hardware_autotune import (
    CustomExecutionPlan,
    resolve_custom_execution_plan,
)
from interplan._fast.native_runner import _extract_runner_batch_specs_internal
from interplan._fast.native_runner import is_verified_noop_log_callback as is_verified_noop_log_callback

logger = logging.getLogger(__name__)

_TL_ENUMS: Tuple[TrafficLightStatusType, ...] = (
    TrafficLightStatusType.GREEN,
    TrafficLightStatusType.YELLOW,
    TrafficLightStatusType.RED,
    TrafficLightStatusType.UNKNOWN,
)
_PY_OBS_TYPES = _PY_OBS_TYPES_FAST

_FORKSERVER_BLAS_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_FORKSERVER_CTX: Any = None
_FORK_CTX: Optional[Dict[str, Any]] = None


def _LazyNativeMapProxy(map_name: str, scenario: Any, gpkg_path: Optional[str] = None) -> Any:
    """Create a lazy NuPlanMap/NativeCityMap proxy backed by the shared worker implementation."""
    return _get_worker_imports()["LazyMapProxy"](
        str(getattr(scenario, "_map_root", "") or ""),
        str(getattr(scenario, "_map_version", "") or ""),
        map_name,
        gpkg_path=gpkg_path,
        scenario=scenario,
    )


def _LazyDetectionsTracks(cpp: Any, cap: Any, frame_kind: int, frame_idx: int) -> Any:
    return _get_worker_imports()["LazyDetectionsTracks"](cpp, cap, frame_kind, frame_idx)


def _unpack_planner_report_data(data: Any) -> PlannerReport:
    """Reconstruct PlannerReport or MLPlannerReport from serialized runtime payload."""
    if isinstance(data, dict):
        return MLPlannerReport(
            compute_trajectory_runtimes=list(data.get("compute", ())),
            feature_building_runtimes=list(data.get("feature_building", ())),
            inference_runtimes=list(data.get("inference", ())),
        )
    return PlannerReport(compute_trajectory_runtimes=list(data))


def _full_vp_key(vp: Any) -> Tuple[Any, ...]:
    """Full VehicleParameters equality key preserving all geometry & metadata fields."""
    return (
        float(vp.rear_axle_to_center),
        float(vp.length),
        float(vp.width),
        float(vp.height),
        float(getattr(vp, "wheel_base", 0.0)),
        float(getattr(vp, "front_length", 0.0)),
        float(getattr(vp, "rear_length", 0.0)),
        float(getattr(vp, "cog_position_from_rear_axle", 0.0)),
        str(getattr(vp, "vehicle_name", "")),
        str(getattr(vp, "vehicle_type", "")),
    )


def extract_custom_runner_batch_specs(
    runners: List[SimulationRunner],
    sim_cls: type,
    *,
    pickle_buffer_compat: bool,
    resolve_gpkg_fn: Any,
    extract_metrics_spec_fn: Any,
) -> Optional[
    Tuple[
        List[str],
        List[Tuple[str, str, int, float, float, float, int]],
        List[Dict[str, Any]],
        Optional[Path],
    ]
]:
    """Validate and extract C++20 batch specs for arbitrary custom AbstractPlanner runners."""
    return _extract_runner_batch_specs_internal(
        runners,
        sim_cls,
        pickle_buffer_compat=pickle_buffer_compat,
        extract_metrics=True,
        custom_mode=True,
        resolve_gpkg_fn=resolve_gpkg_fn,
        extract_metrics_spec_fn=extract_metrics_spec_fn,
    )


def _build_history_buffer_from_session(
    cpp: Any,
    cap: Any,
    info: Dict[str, Any],
    vp: VehicleParameters,
) -> Tuple[SimulationHistoryBuffer, Any]:
    """Build exact SimulationHistoryBuffer keeping ego/obs aligned and respecting buf_size >= 1."""
    return _build_worker_history_buffer(
        cpp, cap, info, vp, _get_worker_imports()["LazyDetectionsTracks"], SimulationHistoryBuffer
    )


def _build_tl_list(cpp: Any, cap: Any, iter_idx: int, ts_us: int) -> List[TrafficLightStatusData]:
    return cpp.session_get_traffic_lights_py(cap, iter_idx, ts_us, TrafficLightStatusData, _TL_ENUMS)


def _unpack_indexed_results(
    rows: Any,
    n: int,
    missing_msg: str,
) -> List[Tuple[bool, Optional[str], float, List[float], Optional[bytes]]]:
    ordered: List[Optional[Tuple[bool, Optional[str], float, List[float], Optional[bytes]]]] = [None] * n
    for idx, ok, err, elapsed_s, runtimes, blob in rows:
        ordered[idx] = (ok, err, elapsed_s, runtimes, blob)
    return [r if r is not None else (False, missing_msg, 0.0, [], None) for r in ordered]


_MAP_USAGE_NAMES = frozenset(
    {
        "map_api",
        "_map_api",
        "get_proximal_map_objects",
        "get_map_object",
        "get_all_map_objects",
        "get_one_map_object",
        "is_in_layer",
        "get_distance_to_nearest_map_object",
        "feature_builders",
        "_feature_builders",
        "get_features_from_simulation",
        "_model_loader",
    }
)


def _planner_may_use_map(runners: List[SimulationRunner]) -> bool:
    """Return True if any runner's planner is likely to query map_api or nuPlan feature builders."""
    override = os.environ.get("INTERPLAN_PRELOAD_NUPLAN_MAP", "").strip().lower()
    if override in ("0", "false", "no", "off"):
        return False
    if override in ("1", "true", "yes", "on"):
        return True
    seen_cls: set[type] = set()

    def _cls_uses_map(cls: type) -> bool:
        if cls in seen_cls:
            return False
        seen_cls.add(cls)
        for base in cls.__mro__:
            if base is AbstractPlanner or base is object:
                break
            for attr in base.__dict__.values():
                code = getattr(attr, "__code__", None)
                if code is not None and _MAP_USAGE_NAMES.intersection(code.co_names):
                    return True
        return False

    for r in runners:
        p = r.planner
        if (
            hasattr(p, "_model_loader")
            or hasattr(p, "_feature_builders")
            or hasattr(p, "feature_builders")
        ):
            return True
        if _cls_uses_map(type(p)):
            return True
        # Inspect 1-level-deep custom helper objects (e.g., self._helper.plan(init.map_api))
        pdict = getattr(p, "__dict__", None)
        if isinstance(pdict, dict):
            for val in pdict.values():
                vcls = type(val)
                vmod = getattr(vcls, "__module__", "")
                if vmod and vmod != "builtins" and not vmod.startswith(("numpy", "torch", "scipy")):
                    if _cls_uses_map(vcls):
                        return True
    return False


def _preload_nuplan_native_maps_if_enabled(gpkg_paths: List[str], cpp_threads: int) -> None:
    if not gpkg_paths or not is_native_map_enabled():
        return
    try:
        from nuplan._fast import _fast_sim_cpp as _np_cpp  # type: ignore[attr-defined]

        if hasattr(_np_cpp, "preload_native_city_maps_c"):
            _np_cpp.preload_native_city_maps_c(gpkg_paths, max(1, int(cpp_threads)), True)
    except Exception:
        pass


def _run_single_custom_session(
    cpp: Any,
    runner: SimulationRunner,
    gpkg_path: str,
    base_db_req: Tuple[str, str, int, float, float, float, int],
    spec: Dict[str, Any],
    exit_on_failure: bool,
    *,
    map_load_threads: int = 4,
) -> Tuple[bool, Optional[str], float, List[float], Optional[bytes]]:
    """Run one custom-planner simulation on C++20 NativeSimSession + C++20 MetricsEngine."""
    t_start = time.perf_counter()
    planner = runner.planner
    sim = runner.simulation
    vp = sim._ego_controller._motion_model._vehicle
    ctrl_cfg = spec["controller"]

    try:
        cap, info = cpp.create_sim_session(gpkg_path, base_db_req, spec, True, map_load_threads)
        runtimes, metric_blob = run_session_loop(
            cpp,
            cap,
            info,
            planner,
            vp,
            float(ctrl_cfg["lqr_dt"]),
            int(ctrl_cfg["tracking_horizon"]),
            _LazyNativeMapProxy(spec["map_name"], sim.scenario, gpkg_path=gpkg_path),
            spec["metrics"],
        )
        return True, None, time.perf_counter() - t_start, runtimes, metric_blob
    except Exception:
        _reset_planner_runtime_buffers(planner)
        if exit_on_failure:
            raise
        return False, traceback.format_exc(), time.perf_counter() - t_start, [], None


def _lpt_order_indices(specs: List[Dict[str, Any]]) -> List[int]:
    """Longest-processing-time-first ordering (high/medium density scenarios first) for minimal tail."""
    def _prio(i: int) -> Tuple[int, int]:
        s = specs[i]
        if s["has_density"]:
            dc = s["density_char"]
            p = 0 if dc == "h" else (1 if dc == "m" else 2)
        else:
            p = 3
        return (p, i)

    return sorted(range(len(specs)), key=_prio)


def _fork_worker_run_one(
    idx: int,
) -> Tuple[int, bool, Optional[str], float, List[float], Optional[bytes]]:
    """Child process entrypoint reading parent CoW state directly with zero runner/map pickling."""
    ctx = _FORK_CTX
    assert ctx is not None
    sp = ctx["specs"][idx]
    ok, err, elapsed_s, runtimes, blob = _run_single_custom_session(
        ctx["cpp"],
        ctx["runners"][idx],
        ctx["gpkg_paths"][sp["map_idx"]],
        ctx["base_db_reqs"][sp["base_db_idx"]],
        sp,
        ctx["exit_on_failure"],
    )
    return idx, ok, err, elapsed_s, runtimes, blob


def _run_gpu_pipeline_batch(
    cpp: Any,
    runners: List[SimulationRunner],
    gpkg_paths: List[str],
    base_db_reqs: List[Tuple[str, str, int, float, float, float, int]],
    specs: List[Dict[str, Any]],
    plan: CustomExecutionPlan,
    exit_on_failure: bool,
) -> List[Tuple[bool, Optional[str], float, List[float], Optional[bytes]]]:
    """Overlap GIL-free C++20 session init, stepping, & metrics on CPU threads with GPU inference.

    - Standard unbatched planners with distinct per-scenario instances (standard Hydra/nuPlan):
      interleaves a small ring of active sessions so GIL-free C++20 ``session_step_build_fast``,
      ``create_sim_session``, and ``session_compute_metrics_blob`` completely overlap with
      sequential single-thread GPU forward passes!
    - Single shared unbatched planner: prefetches ``create_sim_session`` and offloads
      ``session_compute_metrics_blob`` asynchronously while stepping one scenario at a time so
      per-scenario planner state is never clobbered.
    - Batched planners (``consume_batched_inputs=True`` + ``compute_planner_trajectories``):
      runs up to ``plan.batch_size`` scenarios in lockstep waves using fused parallel C++20
      ``session_batch_step_build_fast``, guarding against shared-planner cross-city state clobber.
    """
    n = len(runners)
    results: List[Optional[Tuple[bool, Optional[str], float, List[float], Optional[bytes]]]] = [None] * n
    unique_planner_ids = {id(r.planner) for r in runners}
    shared_planner = len(unique_planner_ids) == 1
    distinct_planners = len(unique_planner_ids) == n
    planner0 = runners[0].planner
    init_batch_fn = getattr(planner0, "initialize_batch", None)
    stateless_batched = bool(getattr(planner0, "stateless_batched_inference", False))
    # Only batch via planner0.compute_planner_trajectories when all runners share planner0!
    # Distinct planner instances run through the pipelined ring above so every instance's own state is preserved.
    supports_batched = (
        bool(getattr(planner0, "consume_batched_inputs", False))
        and callable(getattr(planner0, "compute_planner_trajectories", None))
        and shared_planner
    )
    if supports_batched:
        # Group by city (LPT within each city) so homogeneous-city waves never clobber shared map_api state!
        by_city: Dict[int, List[int]] = defaultdict(list)
        for idx in _lpt_order_indices(specs):
            by_city[specs[idx]["map_idx"]].append(idx)
        order = [
            idx
            for _, idxs in sorted(by_city.items(), key=lambda kv: -len(kv[1]))
            for idx in idxs
        ]
    else:
        order = _lpt_order_indices(specs)

    step_build = cpp.session_step_build_fast
    batch_step_build = cpp.session_batch_step_build_fast
    prefetch_depth = max(2, min(8, plan.cpp_threads))

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, plan.cpp_threads)) as cpp_pool:
        next_pos = 0
        init_futs: deque[Tuple[int, concurrent.futures.Future[Any]]] = deque()
        metric_futs: List[Tuple[concurrent.futures.Future[Any], int, float, List[float]]] = []

        def _fill_init_prefetch(target_depth: int) -> None:
            nonlocal next_pos
            while next_pos < n and len(init_futs) < target_depth:
                sc_idx = order[next_pos]
                next_pos += 1
                sp = specs[sc_idx]
                fut = cpp_pool.submit(
                    cpp.create_sim_session,
                    gpkg_paths[sp["map_idx"]],
                    base_db_reqs[sp["base_db_idx"]],
                    sp,
                    True,
                    1,
                )
                init_futs.append((sc_idx, fut))

        def _complete_session(cap: Any, sc_idx: int, t_start: float, planner: Any, sp: Dict[str, Any], runtimes: Any) -> None:
            if sp["metrics"].get("enabled", False):
                mf = cpp_pool.submit(cpp.session_compute_metrics_blob, cap, sp["metrics"])
                metric_futs.append((mf, sc_idx, t_start, runtimes))
            else:
                results[sc_idx] = (True, None, time.perf_counter() - t_start, runtimes, None)

        def _init_session_state(
            sc_idx: int, cap: Any, info: Dict[str, Any], t_start: float
        ) -> Tuple[Dict[str, Any], PlannerInitialization]:
            runner = runners[sc_idx]
            sim = runner.simulation
            vp = sim._ego_controller._motion_model._vehicle
            sp = specs[sc_idx]
            ctrl_cfg = sp["controller"]
            hbuf, ego0 = _build_history_buffer_from_session(cpp, cap, info, vp)
            mg = info["mission_goal"]
            mission_goal = StateSE2(mg[0], mg[1], mg[2]) if mg is not None else None
            map_proxy = _LazyNativeMapProxy(
                sp["map_name"], sim.scenario, gpkg_path=gpkg_paths[sp["map_idx"]]
            )
            p_init = PlannerInitialization(
                route_roadblock_ids=info["route_roadblock_ids"],
                mission_goal=mission_goal,  # type: ignore[arg-type]
                map_api=map_proxy,
            )
            cur_ts_us = int(ego0._time_point.time_us)
            st = {
                "sc_idx": sc_idx,
                "t_start": t_start,
                "planner": runner.planner,
                "cap": cap,
                "hbuf": hbuf,
                "vp": vp,
                "r2c": float(vp.rear_axle_to_center),
                "v_len": float(vp.length),
                "v_wid": float(vp.width),
                "v_hgt": float(vp.height),
                "lqr_dt": float(ctrl_cfg["lqr_dt"]),
                "track_h": int(ctrl_cfg["tracking_horizon"]),
                "sp": sp,
                "iter_idx": 0,
                "ts_us": cur_ts_us,
                "tl_data": _build_tl_list(cpp, cap, 0, cur_ts_us),
                "runtimes": [],
                "step_fut": None,
                "p_init": p_init,
            }
            return st, p_init

        def _advance_session_state(st: Dict[str, Any], next_iter: int, next_ts_us: int, next_ego_py: Any, next_tl: Any) -> None:
            st["hbuf"].append(next_ego_py, _LazyDetectionsTracks(cpp, st["cap"], 1, next_iter))
            st["iter_idx"] = next_iter
            st["ts_us"] = int(next_ts_us)
            st["tl_data"] = next_tl

        if not supports_batched and distinct_planners and n >= 2 and plan.cpp_threads >= 2:
            ring_depth = min(n, max(2, min(8, plan.cpp_threads)))
            ring: deque[Dict[str, Any]] = deque()

            def _admit_into_ring() -> None:
                _fill_init_prefetch(max(prefetch_depth, ring_depth))
                while len(ring) < ring_depth and init_futs:
                    sc_idx, init_fut = init_futs.popleft()
                    t_start = time.perf_counter()
                    planner = runners[sc_idx].planner
                    try:
                        cap, info = init_fut.result()
                        st, p_init = _init_session_state(sc_idx, cap, info, t_start)
                        planner.initialize(p_init)
                        ring.append(st)
                    except Exception:
                        _reset_planner_runtime_buffers(planner)
                        if exit_on_failure:
                            raise
                        results[sc_idx] = (False, traceback.format_exc(), time.perf_counter() - t_start, [], None)
                _fill_init_prefetch(max(prefetch_depth, ring_depth))

            def _apply_step_res(st: Dict[str, Any], step_res: Tuple[Any, ...]) -> bool:
                still_running, next_iter, next_ts_us, next_ego_py, next_tl = step_res
                if not still_running:
                    runtimes = _pack_planner_report_data(st["planner"].generate_planner_report())
                    _complete_session(st["cap"], st["sc_idx"], st["t_start"], st["planner"], st["sp"], runtimes)
                    _admit_into_ring()
                    return False
                _advance_session_state(st, next_iter, next_ts_us, next_ego_py, next_tl)
                return True

            _admit_into_ring()
            while ring:
                st = ring.popleft()
                sc_idx = st["sc_idx"]
                planner = st["planner"]
                try:
                    sfut = st["step_fut"]
                    if sfut is not None:
                        st["step_fut"] = None
                        if not _apply_step_res(st, sfut.result()):
                            continue
                    p_input = PlannerInput(
                        iteration=SimulationIteration(TimePoint(st["ts_us"]), st["iter_idx"]),
                        history=st["hbuf"],
                        traffic_light_data=st["tl_data"],
                    )
                    step_args = _extract_traj_step_args(
                        planner.compute_trajectory(p_input), st["ts_us"], st["lqr_dt"], st["track_h"]
                    )
                    step_call = (
                        st["cap"],
                        step_args,
                        st["vp"],
                        st["r2c"],
                        st["v_len"],
                        st["v_wid"],
                        st["v_hgt"],
                        _PY_EGO_TYPES,
                        TrafficLightStatusData,
                        _TL_ENUMS,
                    )
                    if len(ring) > 0:
                        st["step_fut"] = cpp_pool.submit(step_build, *step_call)
                        ring.append(st)
                    elif _apply_step_res(st, step_build(*step_call)):
                        ring.append(st)
                except Exception:
                    _reset_planner_runtime_buffers(planner)
                    if exit_on_failure:
                        raise
                    results[sc_idx] = (False, traceback.format_exc(), time.perf_counter() - st["t_start"], [], None)
                    _admit_into_ring()

        elif not supports_batched:
            _fill_init_prefetch(prefetch_depth)
            while init_futs:
                sc_idx, init_fut = init_futs.popleft()
                _fill_init_prefetch(prefetch_depth)
                t_start = time.perf_counter()
                runner = runners[sc_idx]
                planner = runner.planner
                sim = runner.simulation
                vp = sim._ego_controller._motion_model._vehicle
                sp = specs[sc_idx]
                ctrl_cfg = sp["controller"]
                try:
                    cap, info = init_fut.result()
                    runtimes, _ = run_session_loop(
                        cpp,
                        cap,
                        info,
                        planner,
                        vp,
                        float(ctrl_cfg["lqr_dt"]),
                        int(ctrl_cfg["tracking_horizon"]),
                        _LazyNativeMapProxy(sp["map_name"], sim.scenario, gpkg_path=gpkg_paths[sp["map_idx"]]),
                        sp["metrics"],
                        compute_metrics=False,
                    )
                    _complete_session(cap, sc_idx, t_start, planner, sp, runtimes)
                except Exception:
                    _reset_planner_runtime_buffers(planner)
                    if exit_on_failure:
                        raise
                    results[sc_idx] = (False, traceback.format_exc(), time.perf_counter() - t_start, [], None)
        else:
            # Batched wave execution for explicit consume_batched_inputs planners
            bs = max(1, min(n, plan.batch_size))
            active: Dict[int, Dict[str, Any]] = {}
            enforce_same_init_wave = shared_planner and not callable(init_batch_fn) and not stateless_batched
            held_ready: deque[Tuple[int, Any, Dict[str, Any], float]] = deque()

            def _init_sig(sp: Dict[str, Any], info: Dict[str, Any]) -> Tuple[Any, ...]:
                mg = info.get("mission_goal")
                mg_sig = (float(mg[0]), float(mg[1]), float(mg[2])) if mg is not None else None
                return (int(sp["map_idx"]), mg_sig, tuple(info.get("route_roadblock_ids", ())))

            def _refill_active(wave_changed: bool = False) -> None:
                _fill_init_prefetch(max(prefetch_depth, bs))
                wave_map_idx: Optional[int] = None
                wave_init_sig: Optional[Tuple[Any, ...]] = None
                if enforce_same_init_wave and active:
                    first_active = next(iter(active))
                    wave_map_idx = int(specs[first_active]["map_idx"])
                    wave_init_sig = active[first_active]["init_sig"]
                new_inits: List[Tuple[int, PlannerInitialization]] = []
                while len(active) < bs and (held_ready or init_futs):
                    if held_ready:
                        sc_idx, cap, info, t_start = held_ready[0]
                        peek_map_idx = int(specs[sc_idx]["map_idx"])
                        if enforce_same_init_wave and wave_map_idx is not None and peek_map_idx != wave_map_idx:
                            break
                        cand_sig = _init_sig(specs[sc_idx], info)
                        if enforce_same_init_wave and wave_init_sig is not None and cand_sig != wave_init_sig:
                            break
                        held_ready.popleft()
                    else:
                        peek_idx = init_futs[0][0]
                        peek_map_idx = int(specs[peek_idx]["map_idx"])
                        if enforce_same_init_wave and wave_map_idx is not None and peek_map_idx != wave_map_idx:
                            break
                        sc_idx, init_fut = init_futs.popleft()
                        t_start = time.perf_counter()
                        try:
                            cap, info = init_fut.result()
                        except Exception:
                            if exit_on_failure:
                                raise
                            results[sc_idx] = (
                                False,
                                traceback.format_exc(),
                                time.perf_counter() - t_start,
                                [],
                                None,
                            )
                            continue
                        cand_sig = _init_sig(specs[sc_idx], info)
                        if enforce_same_init_wave and wave_init_sig is not None and cand_sig != wave_init_sig:
                            # Different goal/route on a shared planner without initialize_batch: hold until wave drains!
                            held_ready.appendleft((sc_idx, cap, info, t_start))
                            break
                    if enforce_same_init_wave and wave_map_idx is None:
                        wave_map_idx = int(specs[sc_idx]["map_idx"])
                        wave_init_sig = cand_sig
                    try:
                        st, p_init = _init_session_state(sc_idx, cap, info, t_start)
                        st["init_sig"] = cand_sig
                        new_inits.append((sc_idx, p_init))
                        active[sc_idx] = st
                    except Exception:
                        if exit_on_failure:
                            raise
                        results[sc_idx] = (
                            False, traceback.format_exc(), time.perf_counter() - t_start, [], None,
                        )
                if callable(init_batch_fn):
                    # Always keep initialize_batch synchronized 1-to-1 with the exact active wave!
                    if (new_inits or wave_changed) and active:
                        init_batch_fn([active[k]["p_init"] for k in active])
                elif new_inits:
                    for sc_idx, pi in new_inits:
                        runners[sc_idx].planner.initialize(pi)
                _fill_init_prefetch(max(prefetch_depth, bs))

            _refill_active(wave_changed=False)
            while active:
                batch_ids = list(active.keys())
                batch_inputs: List[PlannerInput] = [
                    PlannerInput(
                        iteration=SimulationIteration(TimePoint(active[sc_idx]["ts_us"]), active[sc_idx]["iter_idx"]),
                        history=active[sc_idx]["hbuf"],
                        traffic_light_data=active[sc_idx]["tl_data"],
                    )
                    for sc_idx in batch_ids
                ]
                try:
                    t_b0 = time.perf_counter()
                    trajs = planner0.compute_planner_trajectories(batch_inputs)
                    dt_per = (time.perf_counter() - t_b0) / max(1, len(batch_ids))
                    if len(trajs) != len(batch_ids):
                        raise ValueError(
                            f"compute_planner_trajectories returned {len(trajs)} trajectories for {len(batch_ids)} inputs"
                        )
                except Exception:
                    if exit_on_failure:
                        raise
                    err_txt = traceback.format_exc()
                    for sc_idx in batch_ids:
                        st = active.pop(sc_idx)
                        results[sc_idx] = (False, err_txt, time.perf_counter() - st["t_start"], [], None)
                    _refill_active(wave_changed=True)
                    continue

                step_jobs: List[Tuple[int, Any]] = []
                finished_any = False
                for sc_idx, traj in zip(batch_ids, trajs):
                    st = active[sc_idx]
                    st["runtimes"].append(dt_per)
                    try:
                        step_args = _extract_traj_step_args(
                            traj, st["ts_us"], st["lqr_dt"], st["track_h"]
                        )
                        step_jobs.append((sc_idx, step_args))
                    except Exception:
                        active.pop(sc_idx, None)
                        finished_any = True
                        if exit_on_failure:
                            raise
                        results[sc_idx] = (
                            False,
                            traceback.format_exc(),
                            time.perf_counter() - st["t_start"],
                            [],
                            None,
                        )

                step_outs: List[Tuple[int, Any]] = []

                def _step_sequential(respect_exit: bool) -> None:
                    nonlocal finished_any
                    for sc_idx, step_args in step_jobs:
                        st = active[sc_idx]
                        try:
                            ro = step_build(
                                st["cap"], step_args, st["vp"], st["r2c"],
                                st["v_len"], st["v_wid"], st["v_hgt"],
                                _PY_EGO_TYPES, TrafficLightStatusData, _TL_ENUMS,
                            )
                            step_outs.append((sc_idx, ro))
                        except Exception:
                            active.pop(sc_idx, None)
                            finished_any = True
                            if respect_exit and exit_on_failure:
                                raise
                            results[sc_idx] = (
                                False, traceback.format_exc(), time.perf_counter() - st["t_start"], [], None,
                            )

                if len(step_jobs) >= 3 and plan.cpp_threads >= 2:
                    try:
                        batch_items = [
                            (
                                active[sc_idx]["cap"], step_args, active[sc_idx]["vp"],
                                active[sc_idx]["r2c"], active[sc_idx]["v_len"],
                                active[sc_idx]["v_wid"], active[sc_idx]["v_hgt"],
                            )
                            for sc_idx, step_args in step_jobs
                        ]
                        raw_outs = batch_step_build(
                            batch_items, plan.cpp_threads, _PY_EGO_TYPES, TrafficLightStatusData, _TL_ENUMS
                        )
                        step_outs = [(sc_idx, ro) for (sc_idx, _), ro in zip(step_jobs, raw_outs)]
                    except Exception:
                        if exit_on_failure:
                            raise
                        _step_sequential(respect_exit=False)
                else:
                    _step_sequential(respect_exit=True)

                for sc_idx, (still_running, next_iter, next_ts_us, next_ego_py, next_tl) in step_outs:
                    st = active[sc_idx]
                    if still_running:
                        _advance_session_state(st, next_iter, next_ts_us, next_ego_py, next_tl)
                    else:
                        finished_any = True
                        active.pop(sc_idx)
                        _complete_session(st["cap"], sc_idx, st["t_start"], st["planner"], st["sp"], list(st["runtimes"]))
                if finished_any:
                    _refill_active(wave_changed=True)

        # Finalize all async metric futures
        for mf, sc_idx, t_start, runtimes in metric_futs:
            try:
                blob = mf.result()
                results[sc_idx] = (True, None, time.perf_counter() - t_start, runtimes, blob)
            except Exception:
                if exit_on_failure:
                    raise
                results[sc_idx] = (
                    False,
                    traceback.format_exc(),
                    time.perf_counter() - t_start,
                    runtimes,
                    None,
                )

    return [
        r if r is not None else (False, "scenario did not produce a result", 0.0, [], None)
        for r in results
    ]


def _ray_native_city_chunk_task(
    chunk: Tuple[Any, ...],
) -> List[Tuple[int, bool, Optional[str], float, List[float], Optional[bytes]]]:
    """Ray worker task running a homogeneous single-city chunk on C++20 NativeSimSession + MetricsEngine."""
    from interplan._fast._forkserver_worker import run_forkserver_city_chunk

    return run_forkserver_city_chunk(chunk)


def _build_ray_city_chunks(
    runners: List[SimulationRunner],
    gpkg_paths: List[str],
    base_db_reqs: List[Tuple[str, str, int, float, float, float, int]],
    specs: List[Dict[str, Any]],
    num_workers: int,
    map_load_threads: int,
    exit_on_failure: bool,
) -> List[Any]:
    """Partition scenarios into LPT-balanced lightweight single-city Ray chunks (zero SimulationRunner pickling)."""
    base_payloads = _build_forkserver_city_chunks(
        runners, gpkg_paths, base_db_reqs, specs, num_workers, exit_on_failure
    )
    mlt = max(1, int(map_load_threads))
    return [(*p, mlt) for p in base_payloads]


def _get_forkserver_context() -> Any:
    """Return a single-threaded forkserver context preloaded ONLY with thread-free modules."""
    global _FORKSERVER_CTX
    if _FORKSERVER_CTX is not None:
        return _FORKSERVER_CTX
    saved_env: Dict[str, Optional[str]] = {}
    for k in _FORKSERVER_BLAS_VARS:
        saved_env[k] = os.environ.get(k)
        os.environ[k] = "1"
    try:
        ctx = multiprocessing.get_context("forkserver")
        ctx.set_forkserver_preload(["interplan._fast._forkserver_worker"])
        # Ensure the single-threaded forkserver process is started while BLAS=1 env vars are active!
        from multiprocessing import forkserver as _fs

        _fs.ensure_running()
        _FORKSERVER_CTX = ctx
        return ctx
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _build_forkserver_city_chunks(
    runners: List[SimulationRunner],
    gpkg_paths: List[str],
    base_db_reqs: List[Tuple[Any, ...]],
    specs: List[Dict[str, Any]],
    num_workers: int,
    exit_on_failure: bool,
) -> List[Any]:
    """Partition scenarios into homogeneous (city, map_meta, VehicleParameters) chunks with minimal pickling."""
    order = _lpt_order_indices(specs)
    by_group: Dict[Tuple[Any, ...], List[int]] = defaultdict(list)
    for idx in order:
        sp = specs[idx]
        vp = runners[idx].simulation._ego_controller._motion_model._vehicle
        gkey = (
            int(sp["map_idx"]),
            str(sp["map_root"]),
            str(sp["map_version"]),
            str(sp["map_name"]),
            _full_vp_key(vp),
        )
        by_group[gkey].append(idx)

    total = len(specs)
    n_groups = len(by_group)
    target_chunks = max(n_groups, min(total, max(1, num_workers)))

    group_items = sorted(by_group.items(), key=lambda kv: -len(kv[1]))
    alloc: Dict[Tuple[Any, ...], int] = {gk: 1 for gk, _ in group_items}
    rem = max(0, target_chunks - n_groups)
    while rem > 0:
        best_g = max(
            (gk for gk, idxs in group_items if alloc[gk] < len(idxs)),
            key=lambda gk: len(by_group[gk]) / alloc[gk],
            default=None,
        )
        if best_g is None:
            break
        alloc[best_g] += 1
        rem -= 1

    # Split each homogeneous group's LPT-ordered list via snake/round-robin into alloc[gk] balanced sub-chunks
    payloads: List[Any] = []
    for gk, idxs in group_items:
        m_idx = gk[0]
        k = alloc[gk]
        buckets: List[List[int]] = [[] for _ in range(k)]
        for pos, sc_idx in enumerate(idxs):
            round_id, lane = divmod(pos, k)
            b_idx = lane if (round_id & 1) == 0 else (k - 1 - lane)
            buckets[b_idx].append(sc_idx)

        gpkg_path = gpkg_paths[m_idx]
        for bucket in buckets:
            if not bucket:
                continue
            sp0 = specs[bucket[0]]
            vp = runners[bucket[0]].simulation._ego_controller._motion_model._vehicle
            uniq_p = {id(runners[i].planner) for i in bucket}
            shared_planner = runners[bucket[0]].planner if len(uniq_p) == 1 else None
            chunk_items = [
                (
                    i,
                    None if shared_planner is not None else runners[i].planner,
                    base_db_reqs[specs[i]["base_db_idx"]],
                    specs[i],
                )
                for i in bucket
            ]
            payloads.append(
                (
                    gpkg_path,
                    sp0["map_root"],
                    sp0["map_version"],
                    sp0["map_name"],
                    vp,
                    shared_planner,
                    chunk_items,
                    exit_on_failure,
                )
            )
    return payloads


def execute_native_custom_batch(
    runners: List[SimulationRunner],
    sim_cls: type,
    *,
    worker: Any,
    num_gpus: Optional[float],
    num_cpus: Optional[int],
    exit_on_failure: bool,
    verbose: bool,
    cpp: Any,
    resolve_gpkg_fn: Any,
    extract_metrics_spec_fn: Any,
    deliver_metrics_fn: Any,
) -> Optional[List[RunnerReport]]:
    """Execute a batch of custom-planner interPlanX runners on C++20 sim + C++20 metrics."""
    from nuplan._fast.config import is_exact_math_mode
    from nuplan.planning.utils.multithreading.worker_parallel import (
        SingleMachineParallelExecutor,
    )

    if is_exact_math_mode():
        return None

    pickle_compat = (
        isinstance(worker, SingleMachineParallelExecutor) and bool(worker.use_process_pool)
    ) or type(worker).__name__.startswith("Ray")

    extracted = extract_custom_runner_batch_specs(
        runners,
        sim_cls,
        pickle_buffer_compat=pickle_compat,
        resolve_gpkg_fn=resolve_gpkg_fn,
        extract_metrics_spec_fn=extract_metrics_spec_fn,
    )
    if extracted is None:
        return None

    gpkg_paths, base_db_reqs, specs, metric_dir = extracted
    plan = resolve_custom_execution_plan(
        runners, worker=worker, num_gpus=num_gpus, num_cpus=num_cpus
    )
    n = len(runners)
    t_all0 = time.perf_counter()

    # Preload all unique NativeMaps & BaseScenarioDbData ONCE in C++20 threads (for in-process / fork_cow backends)
    needs_nuplan_map = _planner_may_use_map(runners)
    load_ms = 0.0
    if plan.backend not in ("ray_worker_native", "forkserver", "cow_zygote"):
        load_ms = float(cpp.preload_native_resources(gpkg_paths, base_db_reqs, plan.cpp_threads))
        if needs_nuplan_map:
            _preload_nuplan_native_maps_if_enabled(gpkg_paths, plan.cpp_threads)

    raw_results: List[Tuple[bool, Optional[str], float, Any, Optional[bytes]]]

    effective_backend = plan.backend
    if effective_backend == "fork_cow":
        from interplan._fast.hardware_autotune import (
            is_cow_zygote_safe,
            is_fork_safe,
            is_forkserver_safe,
        )

        # Re-verify strict single-thread POSIX fork safety AFTER native preloading!
        if not is_fork_safe():
            if is_cow_zygote_safe(runners):
                effective_backend = "cow_zygote"
            elif is_forkserver_safe(runners):
                effective_backend = "forkserver"
            elif len({id(r.planner) for r in runners}) == n:
                effective_backend = "thread_pool"
            else:
                effective_backend = "sequential"
    if effective_backend == "cow_zygote":
        from interplan._fast._cow_zygote import get_cow_zygote_client

        order = _lpt_order_indices(specs)
        n_w = max(1, min(plan.num_workers, n))

        # Deduplicate pickled planners by exact bytes (or identical MLPlanner sharing the same model!)
        # and VehicleParameters by geometry tuple.
        uniq_p_ids = {id(r.planner) for r in runners}
        planner_table: List[bytes] = []
        planner_bytes_to_idx: Dict[bytes, int] = {}
        shared_planner_idx: Optional[int] = None
        if len(uniq_p_ids) == 1:
            pb0 = pickle.dumps(runners[0].planner, protocol=pickle.HIGHEST_PROTOCOL)
            planner_table.append(pb0)
            planner_bytes_to_idx[pb0] = 0
            shared_planner_idx = 0
        else:
            p0 = runners[0].planner
            if type(p0).__name__ == "MLPlanner" and type(p0).__module__ == "nuplan.planning.simulation.planner.ml_planner.ml_planner":
                ml0 = getattr(p0, "_model_loader", None)
                m0 = getattr(ml0, "_model", None) if ml0 is not None else None
                d0 = getattr(ml0, "_device_spec", None) if ml0 is not None else None
                p0_keys = set(p0.__dict__.keys())
                ml0_type = type(ml0)
                fh0 = getattr(p0, "_future_horizon", None)
                si0 = getattr(p0, "_step_interval", None)
                nod0 = getattr(p0, "_num_output_dim", None)
                init0 = getattr(p0, "_initialization", None)
                if (
                    m0 is not None
                    and init0 is None
                    and all(
                        type(r.planner) is type(p0)
                        and set(r.planner.__dict__.keys()) == p0_keys
                        and getattr(r.planner, "_future_horizon", None) == fh0
                        and getattr(r.planner, "_step_interval", None) == si0
                        and getattr(r.planner, "_num_output_dim", None) == nod0
                        and getattr(r.planner, "_initialization", None) is None
                        and type(getattr(r.planner, "_model_loader", None)) is ml0_type
                        and getattr(getattr(r.planner, "_model_loader", None), "_model", None) is m0
                        and getattr(getattr(r.planner, "_model_loader", None), "_device_spec", None) == d0
                        and not getattr(r.planner, "_compute_trajectory_runtimes", None)
                        and not getattr(r.planner, "_feature_building_runtimes", None)
                        and not getattr(r.planner, "_inference_runtimes", None)
                        for r in runners
                    )
                ):
                    pb0 = pickle.dumps(p0, protocol=pickle.HIGHEST_PROTOCOL)
                    planner_table.append(pb0)
                    planner_bytes_to_idx[pb0] = 0
                    shared_planner_idx = 0

        vp_table: List[Tuple[Any, float, float, float, float]] = []
        vp_key_to_idx: Dict[Tuple[Any, ...], int] = {}

        preload_mod_set = {
            type(r.planner).__module__
            for r in runners
            if type(r.planner).__module__ not in ("__main__", "builtins")
        }
        for r in runners:
            ml = getattr(r.planner, "_model_loader", None)
            mdl = getattr(ml, "_model", None) if ml is not None else None
            if mdl is not None:
                mmod = type(mdl).__module__
                if mmod not in ("__main__", "builtins"):
                    preload_mod_set.add(mmod)
        preload_modules = sorted(preload_mod_set)

        task_meta: List[Tuple[int, int, int, int, int, str, str, str, Dict[str, Any]]] = []
        city_queues: Dict[int, List[int]] = defaultdict(list)

        for sc_idx in order:
            sp = specs[sc_idx]
            if shared_planner_idx is not None:
                p_idx = shared_planner_idx
            else:
                pb = pickle.dumps(runners[sc_idx].planner, protocol=pickle.HIGHEST_PROTOCOL)
                p_idx_opt = planner_bytes_to_idx.get(pb)
                if p_idx_opt is None:
                    p_idx = len(planner_table)
                    planner_bytes_to_idx[pb] = p_idx
                    planner_table.append(pb)
                else:
                    p_idx = p_idx_opt

            vp_cur = runners[sc_idx].simulation._ego_controller._motion_model._vehicle
            vp_key = _full_vp_key(vp_cur)
            vp_idx_opt = vp_key_to_idx.get(vp_key)
            if vp_idx_opt is None:
                vp_idx = len(vp_table)
                vp_key_to_idx[vp_key] = vp_idx
                vp_table.append(
                    (
                        vp_cur,
                        float(vp_cur.rear_axle_to_center),
                        float(vp_cur.length),
                        float(vp_cur.width),
                        float(vp_cur.height),
                    )
                )
            else:
                vp_idx = vp_idx_opt

            tpos = len(task_meta)
            task_meta.append(
                (
                    sc_idx,
                    p_idx,
                    vp_idx,
                    sp["map_idx"],
                    sp["base_db_idx"],
                    sp["map_root"],
                    sp["map_version"],
                    sp["map_name"],
                    sp,
                )
            )
            city_queues[sp["map_idx"]].append(tpos)

        uses_main_cls = any(type(r.planner).__module__ == "__main__" for r in runners) or any(
            b"__main__" in pb for pb in planner_table
        )
        main_mod = sys.modules.get("__main__")
        _raw_main_file = str(getattr(main_mod, "__file__", "")) if (uses_main_cls and main_mod is not None) else ""
        planner_main_file = _raw_main_file if (_raw_main_file and os.path.isfile(_raw_main_file)) else None

        env_updates = {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("PASFLOW_", "NUPLAN_", "INTERPLAN_", "SIM_"))
        }
        affinity: Optional[List[int]] = None
        if hasattr(os, "sched_getaffinity"):
            try:
                affinity = sorted(os.sched_getaffinity(0))
            except OSError:
                affinity = None

        # Only preload torch in the zygote when the planner itself references torch (avoids a ~2.5s
        # cold torch import for non-PyTorch planners when nuplan-devkitX==0.2.1 eagerly imported torch).
        preload_torch = False
        if "torch" in sys.modules:
            torch_mod = sys.modules["torch"]
            for mname in preload_modules:
                pmod = sys.modules.get(mname)
                if pmod is None:
                    continue
                for val in vars(pmod).values():
                    if val is torch_mod:
                        preload_torch = True
                        break
                    pkg = getattr(val, "__package__", None)
                    if isinstance(pkg, str) and (pkg == "torch" or pkg.startswith("torch.")):
                        preload_torch = True
                        break
                    mod_s = getattr(val, "__module__", None)
                    if isinstance(mod_s, str) and (mod_s == "torch" or mod_s.startswith("torch.")):
                        preload_torch = True
                        break
                if preload_torch:
                    break
            if not preload_torch and any(b"torch" in pb for pb in planner_table):
                preload_torch = True

        req = {
            "gpkg_paths": gpkg_paths,
            "base_db_reqs": base_db_reqs,
            "cpp_threads": plan.cpp_threads,
            "vp_table": vp_table,
            "planner_table": planner_table,
            "shared_planner_idx": shared_planner_idx,
            "planner_main_file": planner_main_file,
            "task_meta": task_meta,
            "city_queues": dict(city_queues),
            "num_workers": n_w,
            "exit_on_failure": exit_on_failure,
            "sys_path": [p for p in sys.path if p],
            "env_updates": env_updates,
            "preload_torch": preload_torch,
            "preload_nuplan_map": needs_nuplan_map,
            "preload_modules": preload_modules,
            "affinity": affinity,
        }
        client = get_cow_zygote_client()
        cz_status, load_ms, rows = client.execute_batch(req)
        if cz_status == "thread_unsafe":
            logger.warning(
                "CoW zygote detected background OS thread during planner preload; falling back cleanly."
            )
            effective_backend = (
                "thread_pool" if len({id(r.planner) for r in runners}) == n else "sequential"
            )
            load_ms = float(cpp.preload_native_resources(gpkg_paths, base_db_reqs, plan.cpp_threads))
            if needs_nuplan_map:
                _preload_nuplan_native_maps_if_enabled(gpkg_paths, plan.cpp_threads)
        else:
            raw_results = _unpack_indexed_results(rows, n, "missing cow_zygote worker result")
            if exit_on_failure:
                for sp_chk, r_chk in zip(specs, raw_results):
                    if not r_chk[0]:
                        raise RuntimeError(
                            f"Native interPlanX custom simulation failed for {sp_chk['scenario_name']}: {r_chk[1]}"
                        )

    if effective_backend == "cow_zygote":
        pass
    elif effective_backend == "forkserver":
        from interplan._fast._forkserver_worker import run_forkserver_city_chunk

        payloads = _build_forkserver_city_chunks(
            runners, gpkg_paths, base_db_reqs, specs, plan.num_workers, exit_on_failure
        )
        n_w = max(1, min(plan.num_workers, len(payloads)))
        with _get_forkserver_context().Pool(processes=n_w) as pool:
            chunk_outs = list(pool.imap_unordered(run_forkserver_city_chunk, payloads, chunksize=1))
        raw_results = _unpack_indexed_results(
            [item for co in chunk_outs for item in co], n, "missing forkserver worker result"
        )

    elif effective_backend == "fork_cow":
        global _FORK_CTX
        order = _lpt_order_indices(specs)
        n_w = max(1, min(plan.num_workers, n))
        chunksize = max(1, min(4, n // max(1, n_w * 4)))
        _FORK_CTX = {
            "cpp": cpp,
            "gpkg_paths": gpkg_paths,
            "base_db_reqs": base_db_reqs,
            "specs": specs,
            "runners": runners,
            "exit_on_failure": exit_on_failure,
        }
        try:
            with multiprocessing.get_context("fork").Pool(processes=n_w) as pool:
                outs = list(pool.imap_unordered(_fork_worker_run_one, order, chunksize=chunksize))
        finally:
            _FORK_CTX = None
        raw_results = _unpack_indexed_results(outs, n, "missing worker result")

    elif effective_backend == "gpu_pipeline":
        raw_results = _run_gpu_pipeline_batch(
            cpp, runners, gpkg_paths, base_db_reqs, specs, plan, exit_on_failure
        )

    elif effective_backend == "thread_pool":
        order = _lpt_order_indices(specs)

        def _run_idx(sc_idx: int) -> Tuple[int, bool, Optional[str], float, List[float], Optional[bytes]]:
            sp = specs[sc_idx]
            return (
                sc_idx,
                *_run_single_custom_session(
                    cpp,
                    runners[sc_idx],
                    gpkg_paths[sp["map_idx"]],
                    base_db_reqs[sp["base_db_idx"]],
                    sp,
                    exit_on_failure,
                    map_load_threads=1,
                ),
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=plan.num_workers) as pool:
            raw_results = _unpack_indexed_results(pool.map(_run_idx, order), n, "missing thread result")

    elif effective_backend == "ray_worker_native":
        ray_load_th = max(1, min(4, int(num_cpus))) if num_cpus is not None else 1
        ray_chunks = _build_ray_city_chunks(
            runners, gpkg_paths, base_db_reqs, specs, plan.num_workers, ray_load_th, exit_on_failure
        )
        chunk_outs_ray = list(
            worker.map(
                Task(fn=_ray_native_city_chunk_task, num_gpus=num_gpus, num_cpus=num_cpus),
                ray_chunks,
                verbose=verbose,
            )
        )
        raw_results = _unpack_indexed_results(
            [item for co in chunk_outs_ray for item in co], n, "missing ray worker result"
        )

    else:  # "sequential"
        raw_results = []
        for i in range(n):
            sp = specs[i]
            raw_results.append(
                _run_single_custom_session(
                    cpp,
                    runners[i],
                    gpkg_paths[sp["map_idx"]],
                    base_db_reqs[sp["base_db_idx"]],
                    sp,
                    exit_on_failure,
                )
            )

    # Build authentic RunnerReports (with PlannerReport!) & deliver C++20 metrics
    reports: List[RunnerReport] = []
    meta_list: List[Tuple[str, str, str, str]] = []
    blob_list: List[Optional[bytes]] = []
    any_blobs = False

    for sp, (ok, err, elapsed_s, runtimes, blob) in zip(specs, raw_results):
        if not ok and exit_on_failure:
            raise RuntimeError(
                f"Native interPlanX custom simulation failed for {sp['scenario_name']}: {err}"
            )
        reports.append(
            RunnerReport(
                succeeded=bool(ok),
                error_message=None if ok else str(err),
                start_time=0.0,
                end_time=float(elapsed_s),
                planner_report=_unpack_planner_report_data(runtimes) if ok else None,
                scenario_name=sp["scenario_name"],
                planner_name=sp["planner_name"],
                log_name=sp["log_name"],
            )
        )
        meta_list.append((sp["log_name"], sp["scenario_name"], sp["scenario_type"], sp["planner_name"]))
        blob_list.append(blob if ok else None)
        if ok and blob is not None:
            any_blobs = True

    if metric_dir is not None and any_blobs:
        deliver_metrics_fn(
            cpp=cpp,
            metric_dir=metric_dir,
            specs=specs,
            meta_list=meta_list,
            blob_list=blob_list,
            num_threads=plan.cpp_threads,
        )

    if verbose:
        total_ms = (time.perf_counter() - t_all0) * 1000.0
        logger.info(
            "Native C++20 interPlanX custom-planner batch (%d scenarios, backend=%s, workers=%d, bs=%d): load=%.1fms total=%.1fms",
            n,
            plan.backend,
            plan.num_workers,
            plan.batch_size,
            load_ms,
            total_ms,
        )
    return reports
