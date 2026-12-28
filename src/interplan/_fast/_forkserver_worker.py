"""Deadlock-free forkserver worker entrypoint for interPlanX custom planners.

CRITICAL INVARIANT: Top-level imports in this module MUST NEVER import pandas,
pyarrow, geopandas, scipy, or torch (which spawn background OS threads such as
``jemalloc_bg_thd`` or OpenBLAS thread pools). Preloading ONLY this module in
Python's ``forkserver`` zygote keeps the zygote strictly single-threaded
(``os_threads == 1``), making worker ``fork()`` calls mathematically deadlock-free.
"""

from __future__ import annotations

import os
import time
import traceback
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import (
    StateSE2,
    StateVector2D,
    TimePoint,
)
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters

# Preload C++20 native extension in the single-threaded forkserver zygote (0 background threads!).
from interplan import _fast_interplan_cpp as _CPP  # type: ignore[attr-defined]

_OBJ_TYPES_TUP: Tuple[TrackedObjectType, ...] = (
    TrackedObjectType.VEHICLE,
    TrackedObjectType.PEDESTRIAN,
    TrackedObjectType.BICYCLE,
    TrackedObjectType.TRAFFIC_CONE,
    TrackedObjectType.BARRIER,
    TrackedObjectType.CZONE_SIGN,
    TrackedObjectType.GENERIC_OBJECT,
    TrackedObjectType.EGO,
)

_CAT_STRS_TUP: Tuple[str, ...] = (
    "vehicle",
    "pedestrian",
    "bicycle",
    "traffic_cone",
    "barrier",
    "czone_sign",
    "generic_object",
    "ego",
)

_PY_OBS_TYPES_FAST: Tuple[Any, ...] = (
    TrackedObjects,
    Agent,
    StaticObject,
    OrientedBox,
    StateSE2,
    StateVector2D,
    SceneObjectMetadata,
    _OBJ_TYPES_TUP,
    _CAT_STRS_TUP,
    TimePoint,
)

_PY_EGO_TYPES_FAST: Tuple[Any, ...] = (
    EgoState,
    CarFootprint,
    DynamicCarState,
    StateSE2,
    StateVector2D,
    TimePoint,
)

# Populated lazily INSIDE each forked child worker (AFTER fork!), never in the zygote!
_WORKER_IMPORTS: Optional[Dict[str, Any]] = None
_WORKER_MAP_CACHE: Dict[Tuple[str, str, str, Optional[str], bool], Any] = {}
_INTERP_TRAJ_CLS: Any = None

_MAP_PROXY_METHODS = (
    "get_available_map_objects",
    "get_available_raster_layers",
    "get_raster_map_layer",
    "get_raster_map",
    "is_in_layer",
    "get_all_map_objects",
    "get_one_map_object",
    "get_proximal_map_objects",
    "get_map_object",
    "get_distance_to_nearest_map_object",
    "get_distance_to_nearest_raster_layer",
    "get_distances_matrix_to_nearest_map_object",
    "initialize_all_layers",
)


def is_native_map_enabled() -> bool:
    """Return True when C++20 NativeCityMap backing is enabled across env flags."""
    return all(
        os.environ.get(k, "1") != "0"
        for k in ("NUPLAN_FAST", "NUPLAN_FAST_CPP", "NUPLAN_FAST_NATIVE_MAP", "INTERPLAN_CPP")
    )


def _get_worker_imports() -> Dict[str, Any]:
    """Lazily import nuPlan map/simulation types inside the child worker after fork()."""
    global _WORKER_IMPORTS
    if _WORKER_IMPORTS is None:
        import copy

        from nuplan.common.maps.maps_datatypes import (
            TrafficLightStatusData,
            TrafficLightStatusType,
        )
        from nuplan.common.maps.nuplan_map.nuplan_map import NuPlanMap
        from nuplan.planning.simulation.history.simulation_history_buffer import (
            SimulationHistoryBuffer,
        )
        from nuplan.planning.simulation.observation.observation_type import (
            DetectionsTracks,
        )
        from nuplan.planning.simulation.planner.abstract_planner import (
            PlannerInitialization,
            PlannerInput,
        )
        from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import (
            SimulationIteration,
        )

        tl_enums = (
            TrafficLightStatusType.GREEN,
            TrafficLightStatusType.YELLOW,
            TrafficLightStatusType.RED,
            TrafficLightStatusType.UNKNOWN,
        )

        class LazyNativeMapProxy(NuPlanMap):
            """Zero-cost NuPlanMap proxy exposing .map_name and lazily loading NativeCityMap/NuPlanMap."""

            def __init__(
                self,
                map_root: str,
                map_version: str,
                map_name: str,
                gpkg_path: Optional[str] = None,
                scenario: Any = None,
            ) -> None:
                self._map_root = map_root
                self._map_version = map_version
                self._map_name = str(map_name)
                self._native_gpkg_path = gpkg_path
                self._scenario = scenario
                self._real_map: Any = None

            def _ensure_real(self) -> Any:
                rm = self._real_map
                if rm is not None:
                    return rm
                sc = self._scenario
                use_native = (
                    bool(self._native_gpkg_path)
                    and is_native_map_enabled()
                    and (sc is None or getattr(sc, "_map_api", None) is None)
                )
                if sc is not None:
                    if use_native and self._native_gpkg_path:
                        try:
                            from nuplan._fast.native_map_api import get_native_backed_map_api

                            rm = get_native_backed_map_api(
                                self._native_gpkg_path,
                                str(getattr(sc, "_map_root", "") or self._map_root or ""),
                                str(getattr(sc, "_map_version", "") or self._map_version or ""),
                                self._map_name,
                            )
                        except Exception:
                            rm = None
                    if rm is None:
                        rm = sc.map_api
                else:
                    key = (
                        self._map_root,
                        self._map_version,
                        self._map_name,
                        self._native_gpkg_path,
                        use_native,
                    )
                    rm = _WORKER_MAP_CACHE.get(key)
                    if rm is None:
                        if use_native and self._native_gpkg_path:
                            try:
                                from nuplan._fast.native_map_api import get_native_backed_map_api

                                rm = get_native_backed_map_api(
                                    self._native_gpkg_path,
                                    self._map_root,
                                    self._map_version,
                                    self._map_name,
                                )
                            except Exception:
                                rm = None
                        if rm is None:
                            from nuplan.common.maps.nuplan_map.map_factory import get_maps_api

                            rm = get_maps_api(self._map_root, self._map_version, self._map_name)
                        _WORKER_MAP_CACHE[key] = rm
                self._real_map = rm
                return rm

            @property
            def map_name(self) -> str:
                return self._map_name

            def __getattr__(self, name: str) -> Any:
                return getattr(self._ensure_real(), name)

        for _m_name in _MAP_PROXY_METHODS:
            setattr(
                LazyNativeMapProxy,
                _m_name,
                (lambda _n: lambda self, *a, **kw: getattr(self._ensure_real(), _n)(*a, **kw))(_m_name),
            )

        def _materialize_interplan_detections_tracks(obs: DetectionsTracks) -> TrackedObjects:
            d = obs.__dict__
            to = d["_cpp"].session_materialize_obs(
                d["_cap"], d["_frame_kind"], d["_frame_idx"], _PY_OBS_TYPES_FAST
            )
            d["_cached_to"] = to
            d["_cap"] = None
            d["_cpp"] = None
            return to

        if hasattr(DetectionsTracks, "_from_lazy"):

            class LazyDetectionsTracks(DetectionsTracks):
                """Factory returning an authentic ``DetectionsTracks`` with lazy C++20 frame loading.

                Guarantees ``type(obs) is DetectionsTracks`` so external planners checking
                ``type(obs) == DetectionsTracks`` (e.g. ``ZhengYinan-AIR/Diffusion-Planner``)
                work unmodified while C++ feature builders still read ``_cpp``/``_cap`` directly.
                """

                def __new__(cls, cpp: Any, cap: Any, frame_kind: int, frame_idx: int) -> DetectionsTracks:  # type: ignore[misc]
                    return DetectionsTracks._from_lazy(
                        _materialize_interplan_detections_tracks,
                        {
                            "_cpp": cpp,
                            "_cap": cap,
                            "_frame_kind": frame_kind,
                            "_frame_idx": frame_idx,
                            "_cached_to": None,
                        },
                    )

        else:

            class LazyDetectionsTracks(DetectionsTracks):
                """Fallback DetectionsTracks subclass when paired with stock upstream nuplan-devkit."""

                __slots__ = ("_cpp", "_cap", "_frame_kind", "_frame_idx", "_cached_to")

                def __init__(self, cpp: Any, cap: Any, frame_kind: int, frame_idx: int) -> None:
                    object.__setattr__(self, "_cpp", cpp)
                    object.__setattr__(self, "_cap", cap)
                    object.__setattr__(self, "_frame_kind", frame_kind)
                    object.__setattr__(self, "_frame_idx", frame_idx)
                    object.__setattr__(self, "_cached_to", None)

                @property
                def tracked_objects(self) -> TrackedObjects:
                    to = self._cached_to
                    if to is None:
                        to = self._cpp.session_materialize_obs(
                            self._cap, self._frame_kind, self._frame_idx, _PY_OBS_TYPES_FAST
                        )
                        object.__setattr__(self, "_cached_to", to)
                        object.__setattr__(self, "_cap", None)
                        object.__setattr__(self, "_cpp", None)
                    return to

                def __deepcopy__(self, memo: Dict[int, Any]) -> DetectionsTracks:
                    res = DetectionsTracks(copy.deepcopy(self.tracked_objects, memo))
                    memo[id(self)] = res
                    return res

                def __reduce__(self) -> Tuple[type, Tuple[TrackedObjects]]:
                    return (DetectionsTracks, (self.tracked_objects,))

        _WORKER_IMPORTS = {
            "TrafficLightStatusData": TrafficLightStatusData,
            "tl_enums": tl_enums,
            "SimulationHistoryBuffer": SimulationHistoryBuffer,
            "PlannerInitialization": PlannerInitialization,
            "PlannerInput": PlannerInput,
            "SimulationIteration": SimulationIteration,
            "LazyMapProxy": LazyNativeMapProxy,
            "LazyDetectionsTracks": LazyDetectionsTracks,
        }
    return _WORKER_IMPORTS


def _pack_planner_report_data(p_rep: Any) -> Any:
    """Serialize PlannerReport or MLPlannerReport runtimes losslessly for IPC/return tuples."""
    if p_rep is None:
        return []
    comp = list(getattr(p_rep, "compute_trajectory_runtimes", ()))
    if hasattr(p_rep, "feature_building_runtimes") and hasattr(p_rep, "inference_runtimes"):
        return {
            "compute": comp,
            "feature_building": list(p_rep.feature_building_runtimes),
            "inference": list(p_rep.inference_runtimes),
        }
    return comp


def _reset_planner_runtime_buffers(planner: Any) -> None:
    """Clear accumulated planner runtime lists on failure so shared instances never leak dirty state."""
    for attr in ("_compute_trajectory_runtimes", "_feature_building_runtimes", "_inference_runtimes"):
        if hasattr(planner, attr):
            setattr(planner, attr, [])


def _extract_traj_step_args(
    trajectory: Any,
    cur_ts_us: Optional[int] = None,
    lqr_dt: Optional[float] = None,
    tracking_horizon: Optional[int] = None,
) -> Tuple[Any, ...]:
    if getattr(trajectory, "_fast_ego_enabled", False):
        times_us = trajectory._fast_times_us
        linear = trajectory._fast_linear
        headings = trajectory._fast_heading_raw
        if (
            isinstance(times_us, np.ndarray)
            and isinstance(linear, np.ndarray)
            and isinstance(headings, np.ndarray)
            and times_us.dtype == np.int64
            and linear.dtype == np.float64
            and linear.ndim == 2
            and linear.shape[1] == 8
            and headings.dtype == np.float64
            and times_us.shape[0] == linear.shape[0] == headings.shape[0]
            and times_us.shape[0] >= 2
        ):
            if not times_us.flags.c_contiguous:
                times_us = np.ascontiguousarray(times_us, dtype=np.int64)
            if not linear.flags.c_contiguous:
                linear = np.ascontiguousarray(linear, dtype=np.float64)
            if not headings.flags.c_contiguous:
                headings = np.ascontiguousarray(headings, dtype=np.float64)
            return (times_us, linear, headings)

    states = None
    # For non-InterpolatedTrajectory custom AbstractTrajectory subclasses that implement custom
    # non-linear interpolation in get_state_at_times(), query exact LQR tracking times directly!
    global _INTERP_TRAJ_CLS
    interp_cls = _INTERP_TRAJ_CLS
    if interp_cls is None:
        from nuplan.planning.simulation.trajectory.interpolated_trajectory import (
            InterpolatedTrajectory as interp_cls,
        )

        _INTERP_TRAJ_CLS = interp_cls

    if (
        cur_ts_us is not None
        and lqr_dt is not None
        and tracking_horizon is not None
        and not isinstance(trajectory, interp_cls)
        and callable(getattr(trajectory, "get_state_at_times", None))
    ):
        try:
            t_start = int(trajectory.start_time.time_us)
            t_end = int(trajectory.end_time.time_us)
            dt_us = max(1, int(float(lqr_dt) * 1_000_000.0))
            if t_end > t_start and (t_end - t_start) // dt_us <= 4096:
                grid_us = list(range(t_start, t_end + 1, dt_us))
                if grid_us[-1] < t_end:
                    grid_us.append(t_end)
                cur_q = int(cur_ts_us)
                if t_start < cur_q < t_end and (cur_q - t_start) % dt_us != 0:
                    grid_us.append(cur_q)
                    grid_us.sort()
                if len(grid_us) >= 2:
                    states = trajectory.get_state_at_times([TimePoint(q) for q in grid_us])
        except Exception:
            states = None

    if states is None:
        states = trajectory.get_sampled_trajectory()
    n = len(states)
    if n < 2:
        raise ValueError(f"Trajectory must contain at least 2 states, got {n}")
    times_us = np.empty(n, dtype=np.int64)
    ra_x = np.empty(n, dtype=np.float64)
    ra_y = np.empty(n, dtype=np.float64)
    headings = np.empty(n, dtype=np.float64)
    for i, st in enumerate(states):
        times_us[i] = int(st.time_us)
        ra = st.rear_axle
        ra_x[i] = float(ra.x)
        ra_y[i] = float(ra.y)
        headings[i] = float(ra.heading)
    return (times_us, ra_x, ra_y, headings)


def _build_worker_history_buffer(
    cpp: Any,
    cap: Any,
    info: Dict[str, Any],
    vp: VehicleParameters,
    *tail: Any,
) -> Tuple[Any, EgoState]:
    """Build exact SimulationHistoryBuffer keeping ego/obs aligned and respecting buf_size >= 1."""
    if len(tail) == 2:
        LazyObs, SimHistBuf = tail
        r2c = float(vp.rear_axle_to_center)
        v_len = float(vp.length)
        v_wid = float(vp.width)
        v_hgt = float(vp.height)
    elif len(tail) == 6:
        r2c, v_len, v_wid, v_hgt, LazyObs, SimHistBuf = tail
    else:
        raise TypeError(f"_build_worker_history_buffer() expected 6 or 10 arguments, got {4 + len(tail)}")

    buf_size = max(1, int(info["history_buffer_size"]))
    db_interval = float(info["database_interval"])
    n_pe = len(info["past_ego"])
    n_past_obs = int(info["n_past_obs"])

    # SimulationHistoryBuffer enforces len(ego_dq) == len(obs_dq) <= buf_size; reserve 1 slot for t=0.
    n_keep = min(n_pe, n_past_obs, max(0, buf_size - 1))
    pe_start = n_pe - n_keep
    po_start = n_past_obs - n_keep

    ego0, past_egos = cpp.session_init_ego_states(
        cap, vp, r2c, v_len, v_wid, v_hgt, _PY_EGO_TYPES_FAST, pe_start
    )
    ego_dq: deque[EgoState] = deque(past_egos[-n_keep:] if n_keep > 0 else (), maxlen=buf_size)
    ego_dq.append(ego0)

    obs_dq: deque[Any] = deque(maxlen=buf_size)
    if n_keep > 0:
        for fi in range(po_start, n_past_obs):
            obs_dq.append(LazyObs(cpp, cap, 0, fi))
    obs_dq.append(LazyObs(cpp, cap, 1, 0))
    return SimHistBuf(ego_dq, obs_dq, sample_interval=db_interval), ego0


def run_session_loop(
    cpp: Any,
    cap: Any,
    info: Dict[str, Any],
    planner: Any,
    vp: VehicleParameters,
    lqr_dt: float,
    track_h: int,
    map_proxy: Any,
    metrics_dict: Dict[str, Any],
    *,
    wi: Optional[Dict[str, Any]] = None,
    compute_metrics: bool = True,
) -> Tuple[Any, Optional[bytes]]:
    """Run one custom-planner simulation loop on an initialized C++20 NativeSimSession."""
    imports = wi if wi is not None else _get_worker_imports()
    cls_tl = imports["TrafficLightStatusData"]
    tl_enums = imports["tl_enums"]
    SimHistBuf = imports["SimulationHistoryBuffer"]
    PlannerInit = imports["PlannerInitialization"]
    PlannerIn = imports["PlannerInput"]
    SimIter = imports["SimulationIteration"]
    LazyObs = imports["LazyDetectionsTracks"]

    r2c = float(vp.rear_axle_to_center)
    v_len = float(vp.length)
    v_wid = float(vp.width)
    v_hgt = float(vp.height)
    step_build = cpp.session_step_build_fast

    history_buf, ego0 = _build_worker_history_buffer(cpp, cap, info, vp, LazyObs, SimHistBuf)
    mg = info["mission_goal"]
    mission_goal = StateSE2(mg[0], mg[1], mg[2]) if mg is not None else None
    planner.initialize(
        PlannerInit(
            route_roadblock_ids=info["route_roadblock_ids"],
            mission_goal=mission_goal,
            map_api=map_proxy,
        )
    )

    iter_idx = 0
    cur_ts_us = int(ego0._time_point.time_us)
    tl_data = cpp.session_get_traffic_lights_py(cap, 0, cur_ts_us, cls_tl, tl_enums)
    ego_dq = history_buf._ego_state_buffer
    obs_dq = history_buf._observations_buffer
    while True:
        p_input = PlannerIn(
            iteration=SimIter(TimePoint(cur_ts_us), iter_idx),
            history=history_buf,
            traffic_light_data=tl_data,
        )
        trajectory = planner.compute_trajectory(p_input)
        step_args = _extract_traj_step_args(trajectory, cur_ts_us, lqr_dt, track_h)
        still_running, next_iter, next_ts_us, next_ego_py, next_tl = step_build(
            cap, step_args, vp, r2c, v_len, v_wid, v_hgt, _PY_EGO_TYPES_FAST, cls_tl, tl_enums
        )
        if not still_running:
            break
        ego_dq.append(next_ego_py)
        obs_dq.append(LazyObs(cpp, cap, 1, next_iter))
        iter_idx = next_iter
        cur_ts_us = int(next_ts_us)
        tl_data = next_tl

    metric_blob: Optional[bytes] = None
    if compute_metrics and metrics_dict.get("enabled", False):
        metric_blob = cpp.session_compute_metrics_blob(cap, metrics_dict)

    return _pack_planner_report_data(planner.generate_planner_report()), metric_blob


def run_forkserver_city_chunk(
    payload: Tuple[Any, ...],
) -> List[Tuple[int, bool, Optional[str], float, List[float], Optional[bytes]]]:
    """Execute a homogeneous single-city chunk of custom-planner scenarios inside a forkserver/Ray worker."""
    if len(payload) == 9:
        gpkg_path, map_root, map_version, map_name, vp, shared_planner, items, exit_on_failure, map_load_threads = payload
    else:
        gpkg_path, map_root, map_version, map_name, vp, shared_planner, items, exit_on_failure = payload
        map_load_threads = 1
    map_load_threads = max(1, int(map_load_threads))
    wi = _get_worker_imports()
    cpp = _CPP

    uniq_reqs = list(dict.fromkeys(it[2] for it in items))
    cpp.preload_native_resources([gpkg_path], uniq_reqs, map_load_threads)

    map_proxy = wi["LazyMapProxy"](map_root, map_version, map_name, gpkg_path=gpkg_path)
    out: List[Tuple[int, bool, Optional[str], float, List[float], Optional[bytes]]] = []

    for orig_idx, item_planner, base_db_req, spec in items:
        t_start = time.perf_counter()
        planner = shared_planner if shared_planner is not None else item_planner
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
                map_proxy,
                spec["metrics"],
                wi=wi,
            )
            out.append((orig_idx, True, None, time.perf_counter() - t_start, runtimes, metric_blob))
        except Exception:
            _reset_planner_runtime_buffers(planner)
            if exit_on_failure:
                raise
            out.append((orig_idx, False, traceback.format_exc(), time.perf_counter() - t_start, [], None))
    return out
