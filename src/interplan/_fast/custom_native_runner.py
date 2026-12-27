"""Universal C++20 native simulation + metrics runner for arbitrary custom AbstractPlanners.

Decouples interPlanX's C++20 NativeMap, NativeDb, AgentsModifier, TwoStageController
(LQRTracker + KinematicBicycleModel), IDMAgentManager, and 17-metric MetricsEngine
from IDMMobilPlanner so ANY external user planner (PaSFlow, PaSFlowVNext, MLPlanner,
SimplePlanner, PDM, DiffusionPlanner, PyTorch CPU/GPU models) achieves >100x non-planner
speedup with exact parity and zero changes to user model code.
"""

from __future__ import annotations

import concurrent.futures
import copy
import dis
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
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.maps_datatypes import (
    TrafficLightStatusData,
    TrafficLightStatusType,
)
from nuplan.common.maps.nuplan_map.nuplan_map import NuPlanMap
from nuplan.planning.simulation.callback.metric_callback import MetricCallback
from nuplan.planning.simulation.callback.multi_callback import MultiCallback
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import (
    KinematicBicycleModel,
)
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.controller.two_stage_controller import TwoStageController
from nuplan.planning.simulation.history.simulation_history_buffer import (
    SimulationHistoryBuffer,
)
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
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
from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import (
    StepSimulationTimeController,
)
from nuplan.planning.utils.multithreading.worker_pool import Task

from interplan._fast.hardware_autotune import (
    CustomExecutionPlan,
    resolve_custom_execution_plan,
)
from interplan.planning.scenario_builder.nuplan_db.modified_nuplan_scenario import (
    ModifiedNuPlanScenario,
)
from interplan.planning.simulation.observation.idm.idm_modified_agent_manager import (
    IDMAgentsBehavior,
)
from interplan.planning.simulation.observation.idm_modified_agents import IDMAgents

logger = logging.getLogger(__name__)

_TL_ENUMS: Tuple[TrafficLightStatusType, ...] = (
    TrafficLightStatusType.GREEN,
    TrafficLightStatusType.YELLOW,
    TrafficLightStatusType.RED,
    TrafficLightStatusType.UNKNOWN,
)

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

_PY_OBS_TYPES: Tuple[Any, ...] = (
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

_PY_EGO_TYPES: Tuple[Any, ...] = (
    EgoState,
    CarFootprint,
    DynamicCarState,
    StateSE2,
    StateVector2D,
    TimePoint,
)

_FORKSERVER_BLAS_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_FORKSERVER_CTX: Any = None

_OBJ_TYPE_BIT = {
    TrackedObjectType.VEHICLE: 1 << 0,
    TrackedObjectType.PEDESTRIAN: 1 << 1,
    TrackedObjectType.BICYCLE: 1 << 2,
    TrackedObjectType.TRAFFIC_CONE: 1 << 3,
    TrackedObjectType.BARRIER: 1 << 4,
    TrackedObjectType.CZONE_SIGN: 1 << 5,
    TrackedObjectType.GENERIC_OBJECT: 1 << 6,
}

_BEH_TO_INT = {
    "DEFAULT": 1,
    "ASSERTIVE": 2,
    "CAUTIOUS": 3,
    "MIXED": 4,
}

_CALLBACK_HOOK_NAMES = (
    "on_initialization_start",
    "on_initialization_end",
    "on_step_start",
    "on_step_end",
    "on_planner_start",
    "on_planner_end",
    "on_simulation_start",
    "on_simulation_end",
)

_NOOP_OPNAMES = frozenset({"RESUME", "RETURN_CONST", "LOAD_CONST", "RETURN_VALUE", "NOP"})

# Module-global read-only context populated immediately before POSIX fork() for zero-pickle CoW workers.
_FORK_CTX: Optional[Dict[str, Any]] = None


def is_verified_noop_log_callback(cb: Any) -> bool:
    """Return True strictly for NoOpSimulationLogCallback instances whose hooks have zero side effects."""
    cls = type(cb)
    if cls.__name__ != "NoOpSimulationLogCallback":
        return False
    inst_dict = getattr(cb, "__dict__", {})
    for hname in _CALLBACK_HOOK_NAMES:
        if hname in inst_dict:
            return False
        fn = getattr(cls, hname, None)
        if fn is None or not hasattr(fn, "__code__"):
            return False
        for instr in dis.get_instructions(fn.__code__):
            if instr.opname not in _NOOP_OPNAMES:
                return False
            if instr.opname in ("RETURN_CONST", "LOAD_CONST") and instr.argval is not None:
                return False
    return True


class _LazyNativeMapProxy(NuPlanMap):
    """Lightweight NuPlanMap/AbstractMap proxy exposing .map_name at zero cost and loading C++20 NativeCityMap/NuPlanMap lazily."""

    def __init__(
        self,
        map_name: str,
        scenario: ModifiedNuPlanScenario,
        gpkg_path: Optional[str] = None,
    ) -> None:
        self._map_name = str(map_name)
        self._scenario = scenario
        self._native_gpkg_path: Optional[str] = gpkg_path
        self._real_map: Optional[AbstractMap] = None

    def _ensure_real(self) -> AbstractMap:
        rm = self._real_map
        if rm is None:
            if (
                self._native_gpkg_path
                and getattr(self._scenario, "_map_api", None) is None
                and os.environ.get("NUPLAN_FAST", "1") != "0"
                and os.environ.get("NUPLAN_FAST_CPP", "1") != "0"
                and os.environ.get("NUPLAN_FAST_NATIVE_MAP", "1") != "0"
                and os.environ.get("INTERPLAN_CPP", "1") != "0"
            ):
                try:
                    from nuplan._fast.native_map_api import get_native_backed_map_api

                    map_root = str(getattr(self._scenario, "_map_root", "") or "")
                    map_version = str(getattr(self._scenario, "_map_version", "") or "")
                    rm = get_native_backed_map_api(
                        self._native_gpkg_path, map_root, map_version, self._map_name
                    )
                except Exception:
                    rm = None
            if rm is None:
                rm = self._scenario.map_api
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


class _LazyDetectionsTracks(DetectionsTracks):
    """Authentic DetectionsTracks subclass materializing C++ frame objects lazily on first read."""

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
                self._cap, self._frame_kind, self._frame_idx, _PY_OBS_TYPES
            )
            object.__setattr__(self, "_cached_to", to)
            # Release capsule reference once materialized
            object.__setattr__(self, "_cap", None)
            object.__setattr__(self, "_cpp", None)
        return to

    def __deepcopy__(self, memo: Dict[int, Any]) -> DetectionsTracks:
        return copy.deepcopy(DetectionsTracks(self.tracked_objects), memo)

    def __reduce__(self) -> Tuple[type, Tuple[TrackedObjects]]:
        return (DetectionsTracks, (self.tracked_objects,))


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


def _unpack_planner_report_data(data: Any) -> PlannerReport:
    """Reconstruct PlannerReport or MLPlannerReport from serialized runtime payload."""
    if isinstance(data, dict):
        return MLPlannerReport(
            compute_trajectory_runtimes=list(data.get("compute", ())),
            feature_building_runtimes=list(data.get("feature_building", ())),
            inference_runtimes=list(data.get("inference", ())),
        )
    return PlannerReport(compute_trajectory_runtimes=list(data))


def _reset_planner_runtime_buffers(planner: Any) -> None:
    """Clear accumulated planner runtime lists on failure so shared instances never leak dirty state."""
    for attr in ("_compute_trajectory_runtimes", "_feature_building_runtimes", "_inference_runtimes"):
        if hasattr(planner, attr):
            setattr(planner, attr, [])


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


def _ego_from_tuple(t: Tuple[Any, ...], vp: VehicleParameters, cpp: Any = None) -> EgoState:
    """Build an authentic EgoState from a C++20 SimEgoState 12-tuple (C-API fast path)."""
    if cpp is not None:
        return cpp.build_ego_state_fast(
            t,
            vp,
            float(vp.rear_axle_to_center),
            float(vp.length),
            float(vp.width),
            float(vp.height),
            _PY_EGO_TYPES,
        )
    return EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(t[1], t[2], t[3]),
        rear_axle_velocity_2d=StateVector2D(t[4], t[5]),
        rear_axle_acceleration_2d=StateVector2D(t[6], t[7]),
        tire_steering_angle=t[10],
        time_point=TimePoint(t[0]),
        vehicle_parameters=vp,
        is_in_auto_mode=True,
        angular_vel=t[8],
        angular_accel=t[9],
        tire_steering_rate=t[11],
    )


def _extract_traj_step_args(
    trajectory: Any,
    cur_ts_us: Optional[int] = None,
    lqr_dt: Optional[float] = None,
    tracking_horizon: Optional[int] = None,
) -> Tuple[Any, ...]:
    """Extract contiguous trajectory arrays for C++20 session_step_arrays (zero-copy fast path)."""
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

    from nuplan.planning.simulation.trajectory.interpolated_trajectory import (
        InterpolatedTrajectory,
    )

    states = None
    # Non-InterpolatedTrajectory subclasses may implement non-linear spline interpolation in
    # get_state_at_times(); sample exact LQR tracking times directly to preserve parity.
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


def _extract_custom_callbacks(
    callback: Any,
    extract_metrics_spec_fn: Any,
) -> Tuple[bool, Optional[Path], Dict[str, Any]]:
    """Validate callback stack for custom planners: MetricCallback + NoOpSimulationLogCallback only.

    Callbacks with external side effects (SimulationLogCallback, TimingCallback, custom callbacks)
    return ``(False, None, {})`` to trigger clean Layer-A fallback.
    """
    cbs: List[Any]
    if callback is None:
        cbs = []
    elif type(callback) is MultiCallback:
        cbs = list(callback.callbacks)
    elif type(callback) is MetricCallback or is_verified_noop_log_callback(callback):
        cbs = [callback]
    else:
        return False, None, {}

    metric_cbs: List[MetricCallback] = []
    for cb in cbs:
        if type(cb) is MetricCallback:
            metric_cbs.append(cb)
        elif is_verified_noop_log_callback(cb):
            continue
        else:
            return False, None, {}

    if len(metric_cbs) > 1:
        return False, None, {}
    if len(metric_cbs) == 0:
        return True, None, {"enabled": False}

    m_ok, m_dir, md = extract_metrics_spec_fn(metric_cbs[0])
    if not m_ok:
        return False, None, {}
    return True, m_dir, md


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
    if not runners:
        return None

    gpkg_index: Dict[str, int] = {}
    gpkg_paths: List[str] = []
    db_req_index: Dict[Tuple[str, str, int, float, float, float, int], int] = {}
    base_db_reqs: List[Tuple[str, str, int, float, float, float, int]] = []
    specs: List[Dict[str, Any]] = []
    shared_metric_dir: Optional[Path] = None
    metric_dir_set = False
    cb_cache: Dict[int, Tuple[bool, Optional[Path], Dict[str, Any]]] = {}

    for runner in runners:
        if type(runner) is not SimulationRunner:
            return None
        sim = runner.simulation
        if type(sim) is not sim_cls:
            return None
        sc = sim.scenario
        if type(sc) is not ModifiedNuPlanScenario:
            return None
        planner = runner.planner
        if not isinstance(planner, AbstractPlanner):
            return None
        if planner.observation_type() is not DetectionsTracks:
            return None
        ctrl = sim._ego_controller
        if type(ctrl) is not TwoStageController:
            return None
        tracker = ctrl._tracker
        mm = ctrl._motion_model
        if type(tracker) is not LQRTracker or type(mm) is not KinematicBicycleModel:
            return None
        obs = sim._observations
        if type(obs) is not IDMAgents:
            return None
        if obs._planned_trajectory_samples or obs._planned_trajectory_sample_interval:
            return None
        if type(sim._time_controller) is not StepSimulationTimeController:
            return None

        cb = sim._callback
        cb_key = id(cb)
        cached_cb = cb_cache.get(cb_key)
        if cached_cb is None:
            cached_cb = _extract_custom_callbacks(cb, extract_metrics_spec_fn)
            cb_cache[cb_key] = cached_cb
        m_ok, m_dir, metrics_dict = cached_cb
        if not m_ok:
            return None
        if not metric_dir_set:
            shared_metric_dir = m_dir
            metric_dir_set = True
        elif m_dir != shared_metric_dir:
            return None

        log_file = sc._log_file
        if not log_file or not Path(log_file).is_file():
            return None
        gpkg = resolve_gpkg_fn(sc._map_root, sc._map_version, sc._map_name)
        if gpkg is None:
            return None

        map_idx = gpkg_index.get(gpkg)
        if map_idx is None:
            map_idx = len(gpkg_paths)
            gpkg_index[gpkg] = map_idx
            gpkg_paths.append(gpkg)

        db_interval = float(sc.database_interval)
        if pickle_buffer_compat:
            buf_dur = float(sim._simulation_history_buffer_duration) + db_interval
            buf_size = int(buf_dur / db_interval) + 1
        else:
            buf_size = int(sim._history_buffer_size)

        ext_info = sc._scenario_extraction_info
        if ext_info is None:
            return None
        db_key = (
            log_file,
            str(sc._initial_lidar_token),
            int(sc._initial_lidar_timestamp),
            float(ext_info.scenario_duration),
            float(ext_info.extraction_offset),
            float(ext_info.subsample_ratio),
            int(buf_size),
            not bool(sc._augment_agents_flag),
        )
        base_db_idx = db_req_index.get(db_key)
        if base_db_idx is None:
            base_db_idx = len(base_db_reqs)
            db_req_index[db_key] = base_db_idx
            base_db_reqs.append(db_key)

        mod = sc.modification or {}
        mod_details = sc.mod_details or {}
        has_special = "special_scenario" in mod
        special_key = str(mod["special_scenario"]) if has_special else ""
        special_num = int(mod["special_scenario"]) if has_special else 0
        sp_map = (
            mod_details.get("special_scenario", {})
            if (has_special and isinstance(mod_details, dict))
            else {}
        )
        sp_dict = (
            sp_map.get(special_key) or sp_map.get(special_num) or {}
            if isinstance(sp_map, dict)
            else {}
        )

        rb_pts: List[Tuple[float, float]] = []
        if isinstance(mod_details, dict) and "roadblock_locations_to_spawn_agents" in mod_details:
            if has_special and isinstance(sp_dict, dict) and "roadblock_locations_to_spawn_agents" in sp_dict:
                raw_locs = sp_dict["roadblock_locations_to_spawn_agents"]
            else:
                raw_locs = mod_details["roadblock_locations_to_spawn_agents"]
            for loc in raw_locs:
                rb_pts.append((float(loc[0]), float(loc[1])))

        extra_agents: List[Tuple[float, float, float, bool, int]] = []
        if isinstance(mod_details, dict) and "extra_agents_to_spawn" in mod_details:
            for ag in mod_details["extra_agents_to_spawn"]:
                meta = ag[3] if len(ag) > 3 and isinstance(ag[3], dict) else {}
                snap = bool(meta.get("snap", False))
                beh = 1 if meta.get("behavior") == "default" else 3
                extra_agents.append((float(ag[0]), float(ag[1]), float(ag[2]), snap, beh))

        stopped_vehicles: List[Tuple[float, float, float]] = []
        stopped_buses: List[Tuple[float, float, float]] = []
        pedestrians: List[Tuple[float, float, float, float, int]] = []
        cones: List[Tuple[float, float, float]] = []
        if has_special and isinstance(sp_dict, dict):
            for v in sp_dict.get("stopped_vehicle", ()):
                stopped_vehicles.append((float(v[0]), float(v[1]), float(v[2])))
            for b in sp_dict.get("stopped_bus", ()):
                stopped_buses.append((float(b[0]), float(b[1]), float(b[2])))
            for p in sp_dict.get("pedestrian", ()):
                act = int(p[4]) if (len(p) > 4 and p[4]) else 0
                pedestrians.append((float(p[0]), float(p[1]), float(p[2]), float(p[3]), act))
            for c in sp_dict.get("cones", ()):
                cones.append((float(c[0]), float(c[1]), 0.0))

        ol_mask = 0
        for ot in obs._open_loop_detections_types:
            ol_mask |= _OBJ_TYPE_BIT.get(ot, 0)

        beh_val = obs.IDM_agents_behavior
        if isinstance(beh_val, IDMAgentsBehavior):
            beh_int = int(beh_val.value)
        else:
            beh_key = str(beh_val).upper()
            if beh_key not in _BEH_TO_INT:
                return None
            beh_int = _BEH_TO_INT[beh_key]

        vp = mm._vehicle
        q_lat_diag = tracker._q_lateral.diagonal()

        specs.append(
            {
                "map_idx": map_idx,
                "base_db_idx": base_db_idx,
                "map_root": str(sc._map_root),
                "map_version": str(sc._map_version),
                "map_name": str(sc._map_name),
                "scenario_name": str(sc.scenario_name),
                "scenario_type": str(sc.scenario_type),
                "log_name": str(sc.log_name),
                "planner_name": str(planner.name()),
                "token": str(sc.token),
                "augment_agents": bool(sc._augment_agents_flag),
                "has_amount_of_agents": "amount_of_agents" in mod,
                "amount_of_agents": float(mod.get("amount_of_agents", 1.0)),
                "has_density": "density" in mod,
                "density_char": str(mod.get("density", "l")),
                "has_goal": "goal" in mod,
                "goal_char": str(mod.get("goal", "s")),
                "has_goal_location": sc.goal_location is not None,
                "goal_x": float(sc.goal_location.x) if sc.goal_location is not None else 0.0,
                "goal_y": float(sc.goal_location.y) if sc.goal_location is not None else 0.0,
                "has_special_scenario": has_special,
                "special_scenario_num": special_num,
                "am_dmax": float(mod["decel_max"]) if "decel_max" in mod else 2.0,
                "am_acomf": float(mod["accel_max"]) if "accel_max" in mod else 1.0,
                "history_buffer_size": buf_size,
                "roadblock_spawn_pts": rb_pts,
                "extra_agents": extra_agents,
                "stopped_vehicles": stopped_vehicles,
                "stopped_buses": stopped_buses,
                "pedestrians": pedestrians,
                "cones": cones,
                "metrics": metrics_dict,
                "controller": {
                    "q_lon": float(tracker._q_longitudinal[0, 0]),
                    "r_lon": float(tracker._r_longitudinal[0, 0]),
                    "q_lat0": float(q_lat_diag[0]),
                    "q_lat1": float(q_lat_diag[1]),
                    "q_lat2": float(q_lat_diag[2]),
                    "r_lat": float(tracker._r_lateral[0, 0]),
                    "lqr_dt": float(tracker._discretization_time),
                    "tracking_horizon": int(tracker._tracking_horizon),
                    "jerk_penalty": float(tracker._jerk_penalty),
                    "curvature_rate_penalty": float(tracker._curvature_rate_penalty),
                    "init_curvature_penalty": 1e-10,
                    "stopping_kp": float(tracker._stopping_proportional_gain),
                    "stopping_velocity": float(tracker._stopping_velocity),
                    "max_steering_angle": float(mm._max_steering_angle),
                    "accel_time_constant": float(mm._accel_time_constant),
                    "steering_angle_time_constant": float(mm._steering_angle_time_constant),
                    "veh_width": float(vp.width),
                    "veh_length": float(vp.length),
                    "veh_height": float(vp.height),
                    "wheel_base": float(vp.wheel_base),
                    "rear_axle_to_center": float(vp.rear_axle_to_center),
                },
                "obs": {
                    "target_velocity": float(obs._target_velocity),
                    "min_gap_to_lead_agent": float(obs._min_gap_to_lead_agent),
                    "headway_time": float(obs._headway_time),
                    "accel_max": float(obs._accel_max),
                    "decel_max": float(obs._decel_max),
                    "minimum_path_length": float(obs._minimum_path_length),
                    "radius": float(obs._radius),
                    "idm_behavior": beh_int,
                    "open_loop_mask": ol_mask,
                },
            }
        )

    return gpkg_paths, base_db_reqs, specs, shared_metric_dir


def _build_history_buffer_from_session(
    cpp: Any,
    cap: Any,
    info: Dict[str, Any],
    vp: VehicleParameters,
) -> Tuple[SimulationHistoryBuffer, EgoState]:
    """Build exact SimulationHistoryBuffer keeping ego/obs aligned and respecting buf_size >= 1."""
    buf_size = max(1, int(info["history_buffer_size"]))
    db_interval = float(info["database_interval"])
    n_pe = len(info["past_ego"])
    n_past_obs = int(info["n_past_obs"])

    # SimulationHistoryBuffer requires len(ego_dq) == len(obs_dq) <= buf_size; reserve 1 slot for t=0.
    n_keep = min(n_pe, n_past_obs, max(0, buf_size - 1))
    pe_start = n_pe - n_keep
    po_start = n_past_obs - n_keep

    r2c = float(vp.rear_axle_to_center)
    v_len = float(vp.length)
    v_wid = float(vp.width)
    v_hgt = float(vp.height)
    ego0, past_egos = cpp.session_init_ego_states(
        cap, vp, r2c, v_len, v_wid, v_hgt, _PY_EGO_TYPES, pe_start
    )
    ego_dq: deque[EgoState] = deque(past_egos[-n_keep:] if n_keep > 0 else (), maxlen=buf_size)
    ego_dq.append(ego0)

    obs_dq: deque[Any] = deque(maxlen=buf_size)
    if n_keep > 0:
        for fi in range(po_start, n_past_obs):
            obs_dq.append(_LazyDetectionsTracks(cpp, cap, 0, fi))
    obs_dq.append(_LazyDetectionsTracks(cpp, cap, 1, 0))
    return SimulationHistoryBuffer(ego_dq, obs_dq, sample_interval=db_interval), ego0


def _build_tl_list(cpp: Any, cap: Any, iter_idx: int, ts_us: int) -> List[TrafficLightStatusData]:
    return cpp.session_get_traffic_lights_py(cap, iter_idx, ts_us, TrafficLightStatusData, _TL_ENUMS)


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
    if (
        not gpkg_paths
        or os.environ.get("NUPLAN_FAST", "1") == "0"
        or os.environ.get("NUPLAN_FAST_CPP", "1") == "0"
        or os.environ.get("NUPLAN_FAST_NATIVE_MAP", "1") == "0"
        or os.environ.get("INTERPLAN_CPP", "1") == "0"
    ):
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
    r2c = float(vp.rear_axle_to_center)
    v_len = float(vp.length)
    v_wid = float(vp.width)
    v_hgt = float(vp.height)
    metrics_dict = spec["metrics"]
    ctrl_cfg = spec["controller"]
    lqr_dt = float(ctrl_cfg["lqr_dt"])
    track_h = int(ctrl_cfg["tracking_horizon"])

    try:
        cap, info = cpp.create_sim_session(gpkg_path, base_db_req, spec, True, map_load_threads)
        history_buf, cur_ego_py = _build_history_buffer_from_session(cpp, cap, info, vp)

        mg = info["mission_goal"]
        mission_goal = StateSE2(mg[0], mg[1], mg[2]) if mg is not None else None
        map_proxy = _LazyNativeMapProxy(spec["map_name"], sim.scenario, gpkg_path=gpkg_path)
        p_init = PlannerInitialization(
            route_roadblock_ids=info["route_roadblock_ids"],
            mission_goal=mission_goal,  # type: ignore[arg-type]
            map_api=map_proxy,
        )
        planner.initialize(p_init)

        iter_idx = 0
        cur_ts_us = int(cur_ego_py._time_point.time_us)
        tl_data = _build_tl_list(cpp, cap, 0, cur_ts_us)
        step_build = cpp.session_step_build_fast

        while True:
            p_input = PlannerInput(
                iteration=SimulationIteration(TimePoint(cur_ts_us), iter_idx),
                history=history_buf,
                traffic_light_data=tl_data,
            )
            trajectory = planner.compute_trajectory(p_input)
            step_args = _extract_traj_step_args(trajectory, cur_ts_us, lqr_dt, track_h)
            still_running, next_iter, next_ts_us, next_ego_py, next_tl = step_build(
                cap,
                step_args,
                vp,
                r2c,
                v_len,
                v_wid,
                v_hgt,
                _PY_EGO_TYPES,
                TrafficLightStatusData,
                _TL_ENUMS,
            )
            if not still_running:
                break

            history_buf.append(next_ego_py, _LazyDetectionsTracks(cpp, cap, 1, next_iter))
            iter_idx = next_iter
            cur_ts_us = int(next_ts_us)
            tl_data = next_tl

        metric_blob: Optional[bytes] = None
        if metrics_dict.get("enabled", False):
            metric_blob = cpp.session_compute_metrics_blob(cap, metrics_dict)

        p_rep = planner.generate_planner_report()
        runtimes = _pack_planner_report_data(p_rep)
        elapsed_s = time.perf_counter() - t_start
        return True, None, elapsed_s, runtimes, metric_blob
    except Exception:
        # Clear accumulated runtimes on failure so shared planner instances don't leak into next scenario.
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

        if not supports_batched and distinct_planners and n >= 2 and plan.cpp_threads >= 2:
            # Pipelined ring: overlap GIL-free C++20 session steps with GPU inference across distinct planners!
            ring_depth = min(n, max(2, min(8, plan.cpp_threads)))
            ring: deque[Dict[str, Any]] = deque()

            def _admit_into_ring() -> None:
                _fill_init_prefetch(max(prefetch_depth, ring_depth))
                while len(ring) < ring_depth and init_futs:
                    sc_idx, init_fut = init_futs.popleft()
                    t_start = time.perf_counter()
                    runner = runners[sc_idx]
                    planner = runner.planner
                    sim = runner.simulation
                    vp = sim._ego_controller._motion_model._vehicle
                    sp = specs[sc_idx]
                    ctrl_cfg = sp["controller"]
                    try:
                        cap, info = init_fut.result()
                        hbuf, ego0 = _build_history_buffer_from_session(cpp, cap, info, vp)
                        mg = info["mission_goal"]
                        mission_goal = StateSE2(mg[0], mg[1], mg[2]) if mg is not None else None
                        map_proxy = _LazyNativeMapProxy(
                            sp["map_name"], sim.scenario, gpkg_path=gpkg_paths[sp["map_idx"]]
                        )
                        planner.initialize(
                            PlannerInitialization(
                                route_roadblock_ids=info["route_roadblock_ids"],
                                mission_goal=mission_goal,  # type: ignore[arg-type]
                                map_api=map_proxy,
                            )
                        )
                        cur_ts_us = int(ego0._time_point.time_us)
                        ring.append(
                            {
                                "sc_idx": sc_idx,
                                "t_start": t_start,
                                "planner": planner,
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
                                "step_fut": None,
                            }
                        )
                    except Exception:
                        _reset_planner_runtime_buffers(planner)
                        if exit_on_failure:
                            raise
                        results[sc_idx] = (
                            False,
                            traceback.format_exc(),
                            time.perf_counter() - t_start,
                            [],
                            None,
                        )
                _fill_init_prefetch(max(prefetch_depth, ring_depth))

            _admit_into_ring()
            while ring:
                st = ring.popleft()
                sc_idx = st["sc_idx"]
                planner = st["planner"]
                sp = st["sp"]
                try:
                    sfut = st["step_fut"]
                    if sfut is not None:
                        still_running, next_iter, next_ts_us, next_ego_py, next_tl = sfut.result()
                        st["step_fut"] = None
                        if not still_running:
                            p_rep = planner.generate_planner_report()
                            runtimes = _pack_planner_report_data(p_rep)
                            if sp["metrics"].get("enabled", False):
                                mf = cpp_pool.submit(
                                    cpp.session_compute_metrics_blob, st["cap"], sp["metrics"]
                                )
                                metric_futs.append((mf, sc_idx, st["t_start"], runtimes))
                            else:
                                results[sc_idx] = (
                                    True,
                                    None,
                                    time.perf_counter() - st["t_start"],
                                    runtimes,
                                    None,
                                )
                            _admit_into_ring()
                            continue
                        st["hbuf"].append(
                            next_ego_py, _LazyDetectionsTracks(cpp, st["cap"], 1, next_iter)
                        )
                        st["iter_idx"] = next_iter
                        st["ts_us"] = int(next_ts_us)
                        st["tl_data"] = next_tl

                    p_input = PlannerInput(
                        iteration=SimulationIteration(TimePoint(st["ts_us"]), st["iter_idx"]),
                        history=st["hbuf"],
                        traffic_light_data=st["tl_data"],
                    )
                    traj = planner.compute_trajectory(p_input)
                    step_args = _extract_traj_step_args(
                        traj, st["ts_us"], st["lqr_dt"], st["track_h"]
                    )
                    if len(ring) > 0:
                        st["step_fut"] = cpp_pool.submit(
                            step_build,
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
                        ring.append(st)
                    else:
                        # Last remaining active scenario: step inline with zero Future overhead
                        still_running, next_iter, next_ts_us, next_ego_py, next_tl = step_build(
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
                        if not still_running:
                            p_rep = planner.generate_planner_report()
                            runtimes = _pack_planner_report_data(p_rep)
                            if sp["metrics"].get("enabled", False):
                                mf = cpp_pool.submit(
                                    cpp.session_compute_metrics_blob, st["cap"], sp["metrics"]
                                )
                                metric_futs.append((mf, sc_idx, st["t_start"], runtimes))
                            else:
                                results[sc_idx] = (
                                    True,
                                    None,
                                    time.perf_counter() - st["t_start"],
                                    runtimes,
                                    None,
                                )
                            _admit_into_ring()
                        else:
                            st["hbuf"].append(
                                next_ego_py, _LazyDetectionsTracks(cpp, st["cap"], 1, next_iter)
                            )
                            st["iter_idx"] = next_iter
                            st["ts_us"] = int(next_ts_us)
                            st["tl_data"] = next_tl
                            ring.append(st)
                except Exception:
                    _reset_planner_runtime_buffers(planner)
                    if exit_on_failure:
                        raise
                    results[sc_idx] = (
                        False,
                        traceback.format_exc(),
                        time.perf_counter() - st["t_start"],
                        [],
                        None,
                    )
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
                r2c = float(vp.rear_axle_to_center)
                v_len = float(vp.length)
                v_wid = float(vp.width)
                v_hgt = float(vp.height)
                sp = specs[sc_idx]
                ctrl_cfg = sp["controller"]
                lqr_dt = float(ctrl_cfg["lqr_dt"])
                track_h = int(ctrl_cfg["tracking_horizon"])
                try:
                    cap, info = init_fut.result()
                    history_buf, cur_ego_py = _build_history_buffer_from_session(cpp, cap, info, vp)
                    mg = info["mission_goal"]
                    mission_goal = StateSE2(mg[0], mg[1], mg[2]) if mg is not None else None
                    map_proxy = _LazyNativeMapProxy(
                        sp["map_name"], sim.scenario, gpkg_path=gpkg_paths[sp["map_idx"]]
                    )
                    planner.initialize(
                        PlannerInitialization(
                            route_roadblock_ids=info["route_roadblock_ids"],
                            mission_goal=mission_goal,  # type: ignore[arg-type]
                            map_api=map_proxy,
                        )
                    )
                    iter_idx = 0
                    cur_ts_us = int(cur_ego_py._time_point.time_us)
                    tl_data = _build_tl_list(cpp, cap, 0, cur_ts_us)
                    while True:
                        p_input = PlannerInput(
                            iteration=SimulationIteration(TimePoint(cur_ts_us), iter_idx),
                            history=history_buf,
                            traffic_light_data=tl_data,
                        )
                        traj = planner.compute_trajectory(p_input)
                        step_args = _extract_traj_step_args(traj, cur_ts_us, lqr_dt, track_h)
                        still_running, next_iter, next_ts_us, next_ego_py, next_tl = step_build(
                            cap,
                            step_args,
                            vp,
                            r2c,
                            v_len,
                            v_wid,
                            v_hgt,
                            _PY_EGO_TYPES,
                            TrafficLightStatusData,
                            _TL_ENUMS,
                        )
                        if not still_running:
                            break
                        history_buf.append(next_ego_py, _LazyDetectionsTracks(cpp, cap, 1, next_iter))
                        iter_idx = next_iter
                        cur_ts_us = int(next_ts_us)
                        tl_data = next_tl

                    p_rep = planner.generate_planner_report()
                    runtimes = _pack_planner_report_data(p_rep)
                    if sp["metrics"].get("enabled", False):
                        mf = cpp_pool.submit(cpp.session_compute_metrics_blob, cap, sp["metrics"])
                        metric_futs.append((mf, sc_idx, t_start, runtimes))
                    else:
                        results[sc_idx] = (True, None, time.perf_counter() - t_start, runtimes, None)
                except Exception:
                    _reset_planner_runtime_buffers(planner)
                    if exit_on_failure:
                        raise
                    results[sc_idx] = (
                        False,
                        traceback.format_exc(),
                        time.perf_counter() - t_start,
                        [],
                        None,
                    )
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
                    runner = runners[sc_idx]
                    sim = runner.simulation
                    vp = sim._ego_controller._motion_model._vehicle
                    sp = specs[sc_idx]
                    ctrl_cfg = sp["controller"]
                    try:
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
                        new_inits.append((sc_idx, p_init))
                        active[sc_idx] = {
                            "t_start": t_start,
                            "cap": cap,
                            "hbuf": hbuf,
                            "vp": vp,
                            "r2c": float(vp.rear_axle_to_center),
                            "v_len": float(vp.length),
                            "v_wid": float(vp.width),
                            "v_hgt": float(vp.height),
                            "lqr_dt": float(ctrl_cfg["lqr_dt"]),
                            "track_h": int(ctrl_cfg["tracking_horizon"]),
                            "iter_idx": 0,
                            "ts_us": cur_ts_us,
                            "tl_data": _build_tl_list(cpp, cap, 0, cur_ts_us),
                            "runtimes": [],
                            "p_init": p_init,
                            "init_sig": cand_sig,
                        }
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
                if len(step_jobs) >= 3 and plan.cpp_threads >= 2:
                    try:
                        batch_items = [
                            (
                                active[sc_idx]["cap"],
                                step_args,
                                active[sc_idx]["vp"],
                                active[sc_idx]["r2c"],
                                active[sc_idx]["v_len"],
                                active[sc_idx]["v_wid"],
                                active[sc_idx]["v_hgt"],
                            )
                            for sc_idx, step_args in step_jobs
                        ]
                        raw_outs = batch_step_build(
                            batch_items,
                            plan.cpp_threads,
                            _PY_EGO_TYPES,
                            TrafficLightStatusData,
                            _TL_ENUMS,
                        )
                        step_outs = [(sc_idx, ro) for (sc_idx, _), ro in zip(step_jobs, raw_outs)]
                    except Exception:
                        if exit_on_failure:
                            raise
                        # Fall back to per-scenario stepping to isolate any malformed trajectory
                        for sc_idx, step_args in step_jobs:
                            st = active[sc_idx]
                            try:
                                ro = step_build(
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
                                step_outs.append((sc_idx, ro))
                            except Exception:
                                active.pop(sc_idx, None)
                                finished_any = True
                                results[sc_idx] = (
                                    False,
                                    traceback.format_exc(),
                                    time.perf_counter() - st["t_start"],
                                    [],
                                    None,
                                )
                else:
                    for sc_idx, step_args in step_jobs:
                        st = active[sc_idx]
                        try:
                            ro = step_build(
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
                            step_outs.append((sc_idx, ro))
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

                for sc_idx, (still_running, next_iter, next_ts_us, next_ego_py, next_tl) in step_outs:
                    st = active[sc_idx]
                    if still_running:
                        st["hbuf"].append(
                            next_ego_py, _LazyDetectionsTracks(cpp, st["cap"], 1, next_iter)
                        )
                        st["iter_idx"] = next_iter
                        st["ts_us"] = int(next_ts_us)
                        st["tl_data"] = next_tl
                    else:
                        finished_any = True
                        active.pop(sc_idx)
                        sp = specs[sc_idx]
                        runtimes = list(st["runtimes"])
                        if sp["metrics"].get("enabled", False):
                            mf = cpp_pool.submit(cpp.session_compute_metrics_blob, st["cap"], sp["metrics"])
                            metric_futs.append((mf, sc_idx, st["t_start"], runtimes))
                        else:
                            results[sc_idx] = (
                                True,
                                None,
                                time.perf_counter() - st["t_start"],
                                runtimes,
                                None,
                            )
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
            ordered_cz: List[Optional[Tuple[bool, Optional[str], float, List[float], Optional[bytes]]]] = [None] * n
            for idx, ok, err, elapsed_s, runtimes, blob in rows:
                ordered_cz[idx] = (ok, err, elapsed_s, runtimes, blob)
            if exit_on_failure:
                for sp_chk, r_chk in zip(specs, ordered_cz):
                    if r_chk is not None and not r_chk[0]:
                        raise RuntimeError(
                            f"Native interPlanX custom simulation failed for {sp_chk['scenario_name']}: {r_chk[1]}"
                        )
            raw_results = [
                r if r is not None else (False, "missing cow_zygote worker result", 0.0, [], None)
                for r in ordered_cz
            ]

    if effective_backend == "cow_zygote":
        pass
    elif effective_backend == "forkserver":
        from interplan._fast._forkserver_worker import run_forkserver_city_chunk

        payloads = _build_forkserver_city_chunks(
            runners, gpkg_paths, base_db_reqs, specs, plan.num_workers, exit_on_failure
        )
        n_w = max(1, min(plan.num_workers, len(payloads)))
        ctx = _get_forkserver_context()
        with ctx.Pool(processes=n_w) as pool:
            chunk_outs = list(pool.imap_unordered(run_forkserver_city_chunk, payloads, chunksize=1))

        ordered_fs: List[Optional[Tuple[bool, Optional[str], float, List[float], Optional[bytes]]]] = [None] * n
        for co in chunk_outs:
            for idx, ok, err, elapsed_s, runtimes, blob in co:
                ordered_fs[idx] = (ok, err, elapsed_s, runtimes, blob)
        raw_results = [
            r if r is not None else (False, "missing forkserver worker result", 0.0, [], None)
            for r in ordered_fs
        ]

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
            ctx = multiprocessing.get_context("fork")
            with ctx.Pool(processes=n_w) as pool:
                outs = list(pool.imap_unordered(_fork_worker_run_one, order, chunksize=chunksize))
        finally:
            _FORK_CTX = None

        ordered: List[Optional[Tuple[bool, Optional[str], float, List[float], Optional[bytes]]]] = [None] * n
        for idx, ok, err, elapsed_s, runtimes, blob in outs:
            ordered[idx] = (ok, err, elapsed_s, runtimes, blob)
        raw_results = [
            r if r is not None else (False, "missing worker result", 0.0, [], None)
            for r in ordered
        ]

    elif effective_backend == "gpu_pipeline":
        raw_results = _run_gpu_pipeline_batch(
            cpp, runners, gpkg_paths, base_db_reqs, specs, plan, exit_on_failure
        )

    elif effective_backend == "thread_pool":
        order = _lpt_order_indices(specs)
        ordered_t: List[Optional[Tuple[bool, Optional[str], float, List[float], Optional[bytes]]]] = [None] * n

        def _run_idx(sc_idx: int) -> Tuple[int, Tuple[bool, Optional[str], float, List[float], Optional[bytes]]]:
            sp = specs[sc_idx]
            return sc_idx, _run_single_custom_session(
                cpp,
                runners[sc_idx],
                gpkg_paths[sp["map_idx"]],
                base_db_reqs[sp["base_db_idx"]],
                sp,
                exit_on_failure,
                map_load_threads=1,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=plan.num_workers) as pool:
            for sc_idx, res_tup in pool.map(_run_idx, order):
                ordered_t[sc_idx] = res_tup
        raw_results = [
            r if r is not None else (False, "missing thread result", 0.0, [], None)
            for r in ordered_t
        ]

    elif effective_backend == "ray_worker_native":
        ray_load_th = max(1, min(4, int(num_cpus))) if num_cpus is not None else 1
        ray_chunks = _build_ray_city_chunks(
            runners,
            gpkg_paths,
            base_db_reqs,
            specs,
            plan.num_workers,
            ray_load_th,
            exit_on_failure,
        )
        chunk_outs_ray = list(
            worker.map(
                Task(fn=_ray_native_city_chunk_task, num_gpus=num_gpus, num_cpus=num_cpus),
                ray_chunks,
                verbose=verbose,
            )
        )
        ordered_ray: List[Optional[Tuple[bool, Optional[str], float, List[float], Optional[bytes]]]] = [None] * n
        for co in chunk_outs_ray:
            for idx, ok, err, elapsed_s, runtimes, blob in co:
                ordered_ray[idx] = (ok, err, elapsed_s, runtimes, blob)
        raw_results = [
            r if r is not None else (False, "missing ray worker result", 0.0, [], None)
            for r in ordered_ray
        ]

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
