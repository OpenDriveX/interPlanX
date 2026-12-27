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
)

_CAT_STRS_TUP: Tuple[str, ...] = (
    "vehicle",
    "pedestrian",
    "bicycle",
    "traffic_cone",
    "barrier",
    "czone_sign",
    "generic_object",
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

        class _WorkerLazyMapProxy(NuPlanMap):
            """Zero-cost NuPlanMap/AbstractMap proxy exposing .map_name and lazily loading C++20 NativeCityMap/NuPlanMap."""

            def __init__(
                self,
                map_root: str,
                map_version: str,
                map_name: str,
                gpkg_path: Optional[str] = None,
            ) -> None:
                self._map_root = map_root
                self._map_version = map_version
                self._map_name = map_name
                self._native_gpkg_path = gpkg_path
                self._real_map: Any = None

            def _ensure_real(self) -> Any:
                rm = self._real_map
                if rm is None:
                    use_native = (
                        bool(self._native_gpkg_path)
                        and os.environ.get("NUPLAN_FAST", "1") != "0"
                        and os.environ.get("NUPLAN_FAST_CPP", "1") != "0"
                        and os.environ.get("NUPLAN_FAST_NATIVE_MAP", "1") != "0"
                        and os.environ.get("INTERPLAN_CPP", "1") != "0"
                    )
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
                                from nuplan._fast.native_map_api import (
                                    get_native_backed_map_api,
                                )

                                rm = get_native_backed_map_api(
                                    self._native_gpkg_path,
                                    self._map_root,
                                    self._map_version,
                                    self._map_name,
                                )
                            except Exception:
                                rm = None
                        if rm is None:
                            from nuplan.common.maps.nuplan_map.map_factory import (
                                get_maps_api,
                            )

                            rm = get_maps_api(self._map_root, self._map_version, self._map_name)
                        _WORKER_MAP_CACHE[key] = rm
                    self._real_map = rm
                return rm

            @property
            def map_name(self) -> str:
                return self._map_name

            def get_available_map_objects(self) -> Any:
                return self._ensure_real().get_available_map_objects()

            def get_available_raster_layers(self) -> Any:
                return self._ensure_real().get_available_raster_layers()

            def get_raster_map_layer(self, layer: Any) -> Any:
                return self._ensure_real().get_raster_map_layer(layer)

            def get_raster_map(self, layers: Any) -> Any:
                return self._ensure_real().get_raster_map(layers)

            def is_in_layer(self, point: Any, layer: Any) -> bool:
                return self._ensure_real().is_in_layer(point, layer)

            def get_all_map_objects(self, point: Any, layer: Any) -> Any:
                return self._ensure_real().get_all_map_objects(point, layer)

            def get_one_map_object(self, point: Any, layer: Any) -> Any:
                return self._ensure_real().get_one_map_object(point, layer)

            def get_proximal_map_objects(self, point: Any, radius: float, layers: Any) -> Any:
                return self._ensure_real().get_proximal_map_objects(point, radius, layers)

            def get_map_object(self, object_id: str, layer: Any) -> Any:
                return self._ensure_real().get_map_object(object_id, layer)

            def get_distance_to_nearest_map_object(self, point: Any, layer: Any) -> Any:
                return self._ensure_real().get_distance_to_nearest_map_object(point, layer)

            def get_distance_to_nearest_raster_layer(self, point: Any, layer: Any) -> Any:
                return self._ensure_real().get_distance_to_nearest_raster_layer(point, layer)

            def get_distances_matrix_to_nearest_map_object(self, points: Any, layer: Any) -> Any:
                return self._ensure_real().get_distances_matrix_to_nearest_map_object(points, layer)

            def initialize_all_layers(self) -> None:
                self._ensure_real().initialize_all_layers()

            def __getattr__(self, name: str) -> Any:
                return getattr(self._ensure_real(), name)

        class _WorkerLazyDetectionsTracks(DetectionsTracks):
            """Authentic DetectionsTracks lazily materializing C++20 frame objects on first read."""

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
                return copy.deepcopy(DetectionsTracks(self.tracked_objects), memo)

            def __reduce__(self) -> Tuple[type, Tuple[TrackedObjects]]:
                return (DetectionsTracks, (self.tracked_objects,))

        _WORKER_IMPORTS = {
            "TrafficLightStatusData": TrafficLightStatusData,
            "tl_enums": tl_enums,
            "SimulationHistoryBuffer": SimulationHistoryBuffer,
            "PlannerInitialization": PlannerInitialization,
            "PlannerInput": PlannerInput,
            "SimulationIteration": SimulationIteration,
            "LazyMapProxy": _WorkerLazyMapProxy,
            "LazyDetectionsTracks": _WorkerLazyDetectionsTracks,
        }
    return _WORKER_IMPORTS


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
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import (
        InterpolatedTrajectory,
    )

    if (
        cur_ts_us is not None
        and lqr_dt is not None
        and tracking_horizon is not None
        and not isinstance(trajectory, InterpolatedTrajectory)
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
    r2c: float,
    v_len: float,
    v_wid: float,
    v_hgt: float,
    LazyObs: Any,
    SimHistBuf: Any,
) -> Tuple[Any, EgoState]:
    """Build exact SimulationHistoryBuffer keeping ego/obs aligned and respecting buf_size >= 1."""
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

    cls_tl = wi["TrafficLightStatusData"]
    tl_enums = wi["tl_enums"]
    SimHistBuf = wi["SimulationHistoryBuffer"]
    PlannerInit = wi["PlannerInitialization"]
    PlannerIn = wi["PlannerInput"]
    SimIter = wi["SimulationIteration"]
    LazyMap = wi["LazyMapProxy"]
    LazyObs = wi["LazyDetectionsTracks"]

    r2c = float(vp.rear_axle_to_center)
    v_len = float(vp.length)
    v_wid = float(vp.width)
    v_hgt = float(vp.height)
    get_tl_py = cpp.session_get_traffic_lights_py
    step_build = cpp.session_step_build_fast

    # Preload this worker's single city NativeMap & unique base DBs once with bounded threads!
    uniq_reqs = list(dict.fromkeys(it[2] for it in items))
    cpp.preload_native_resources([gpkg_path], uniq_reqs, map_load_threads)

    map_proxy = LazyMap(map_root, map_version, map_name, gpkg_path=gpkg_path)
    out: List[Tuple[int, bool, Optional[str], float, List[float], Optional[bytes]]] = []

    for orig_idx, item_planner, base_db_req, spec in items:
        t_start = time.perf_counter()
        planner = shared_planner if shared_planner is not None else item_planner
        metrics_dict = spec["metrics"]
        ctrl_cfg = spec["controller"]
        lqr_dt = float(ctrl_cfg["lqr_dt"])
        track_h = int(ctrl_cfg["tracking_horizon"])
        try:
            cap, info = cpp.create_sim_session(gpkg_path, base_db_req, spec, True, map_load_threads)
            history_buf, ego0 = _build_worker_history_buffer(
                cpp, cap, info, vp, r2c, v_len, v_wid, v_hgt, LazyObs, SimHistBuf
            )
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
            tl_data = get_tl_py(cap, 0, cur_ts_us, cls_tl, tl_enums)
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
                history_buf.append(next_ego_py, LazyObs(cpp, cap, 1, next_iter))
                iter_idx = next_iter
                cur_ts_us = int(next_ts_us)
                tl_data = next_tl

            metric_blob: Optional[bytes] = None
            if metrics_dict.get("enabled", False):
                metric_blob = cpp.session_compute_metrics_blob(cap, metrics_dict)

            p_rep = planner.generate_planner_report()
            if p_rep is not None and hasattr(p_rep, "feature_building_runtimes") and hasattr(p_rep, "inference_runtimes"):
                runtimes: Any = {
                    "compute": list(p_rep.compute_trajectory_runtimes),
                    "feature_building": list(p_rep.feature_building_runtimes),
                    "inference": list(p_rep.inference_runtimes),
                }
            else:
                runtimes = list(p_rep.compute_trajectory_runtimes) if p_rep is not None else []
            out.append((orig_idx, True, None, time.perf_counter() - t_start, runtimes, metric_blob))
        except Exception:
            for _attr in ("_compute_trajectory_runtimes", "_feature_building_runtimes", "_inference_runtimes"):
                if hasattr(planner, _attr):
                    setattr(planner, _attr, [])
            if exit_on_failure:
                raise
            out.append((orig_idx, False, traceback.format_exc(), time.perf_counter() - t_start, [], None))
    return out
