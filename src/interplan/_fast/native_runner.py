"""Python-to-C++20 bridge extracting eligible SimulationRunners into native interPlanX batches."""
from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
from nuplan._fast.metrics import _get_pandas_pyarrow_str_type

try:
    from nuplan._fast.metric_handoff import (
        is_metric_file_handoff_active,
        submit_metric_file_tables,
    )

    HAS_NUPLAN_METRIC_HANDOFF = True
except ImportError:  # nuplan-devkitX <= 0.2.1 compatibility (e.g. PaSFlow/.venv)
    HAS_NUPLAN_METRIC_HANDOFF = False

    def is_metric_file_handoff_active(_metric_dir: Path) -> bool:  # type: ignore[misc]
        return False

    def submit_metric_file_tables(_metric_dir: Path, _tables: Dict[str, Any]) -> bool:  # type: ignore[misc]
        return False
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.utils.io_utils import save_object_as_pickle
from nuplan.common.utils.s3_utils import is_s3_path
from nuplan.planning.metrics.evaluation_metrics.common.drivable_area_compliance import (
    DrivableAreaComplianceStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.driving_direction_compliance import (
    DrivingDirectionComplianceStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_is_comfortable import (
    EgoIsComfortableStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_is_making_progress import (
    EgoIsMakingProgressStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_jerk import EgoJerkStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_lane_change import (
    EgoLaneChangeStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_lat_acceleration import (
    EgoLatAccelerationStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_lon_acceleration import (
    EgoLonAccelerationStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_lon_jerk import (
    EgoLonJerkStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_progress_along_expert_route import (
    EgoProgressAlongExpertRouteStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_yaw_acceleration import (
    EgoYawAccelerationStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_yaw_rate import (
    EgoYawRateStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.no_ego_at_fault_collisions import (
    EgoAtFaultCollisionStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.speed_limit_compliance import (
    SpeedLimitComplianceStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.time_to_collision_within_bound import (
    TimeToCollisionStatistics,
)
from nuplan.planning.metrics.metric_engine import JSON_FILE_EXTENSION
from nuplan.planning.simulation.callback.metric_callback import MetricCallback
from nuplan.planning.simulation.callback.multi_callback import MultiCallback
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import (
    KinematicBicycleModel,
)
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.controller.two_stage_controller import TwoStageController
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.runner.runner_report import RunnerReport
from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import (
    StepSimulationTimeController,
)
from nuplan.planning.utils.multithreading.worker_parallel import (
    SingleMachineParallelExecutor,
)
from nuplan.planning.utils.multithreading.worker_sequential import Sequential

from interplan._fast.custom_native_runner import (
    execute_native_custom_batch,
    is_verified_noop_log_callback,
)
from interplan.planning.metrics.evaluation_metrics.common.lane_changes_to_goal import (
    LaneChangesToGoalStatistics,
)
from interplan.planning.metrics.evaluation_metrics.scenario_dependent.ego_sorts_obstacle import (
    EgoSortsObstacleStatistics,
)
from interplan.planning.scenario_builder.nuplan_db.modified_nuplan_scenario import (
    ModifiedNuPlanScenario,
)
from interplan.planning.simulation.observation.idm.idm_modified_agent_manager import (
    IDMAgentsBehavior,
)
from interplan.planning.simulation.observation.idm_modified_agents import IDMAgents
from interplan.planning.simulation.planner.idm_mobil_planner import IDMMobilPlanner

logger = logging.getLogger(__name__)

_CPP_MOD: Any = None
_CPP_CHECKED: bool = False

_DIRECT_PARQUET_LOCK = threading.Lock()
_DIRECT_PARQUET_TARGETS: Dict[Path, List[Path]] = {}


def _norm_dir(p: Path) -> Path:
    try:
        return Path(os.path.abspath(str(p)))
    except OSError:
        return Path(p)


@contextlib.contextmanager
def direct_parquet_handoff_context(targets: Dict[Path, Path]) -> Iterator[None]:
    """Register direct-parquet metric output directories for nuplan-devkitX <= 0.2.1 runs."""
    normed = [(_norm_dir(src), _norm_dir(dst)) for src, dst in targets.items()]
    if not normed:
        yield
        return
    with _DIRECT_PARQUET_LOCK:
        for src, dst in normed:
            _DIRECT_PARQUET_TARGETS.setdefault(src, []).append(dst)
    try:
        yield
    finally:
        with _DIRECT_PARQUET_LOCK:
            for src, _dst in normed:
                stack = _DIRECT_PARQUET_TARGETS.get(src)
                if stack:
                    stack.pop()
                    if not stack:
                        _DIRECT_PARQUET_TARGETS.pop(src, None)


def _resolve_direct_parquet_output_dir(metric_dir: Optional[Path]) -> Optional[Path]:
    if metric_dir is None:
        return None
    key = _norm_dir(metric_dir)
    with _DIRECT_PARQUET_LOCK:
        stack = _DIRECT_PARQUET_TARGETS.get(key)
        return stack[-1] if stack else None


def get_interplan_cpp() -> Any:
    """Return the compiled C++20 extension module if available and enabled, else None."""
    global _CPP_MOD, _CPP_CHECKED
    if os.environ.get("INTERPLAN_CPP", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    if not _CPP_CHECKED:
        _CPP_CHECKED = True
        try:
            from interplan import _fast_interplan_cpp as mod

            _CPP_MOD = mod
        except ImportError:
            _CPP_MOD = None
    return _CPP_MOD


def is_interplan_cpp_enabled() -> bool:
    """Return True if the compiled C++20 native engine is available and not disabled via INTERPLAN_CPP=0."""
    return get_interplan_cpp() is not None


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


def resolve_local_gpkg_path(map_root: str, map_version: str, map_name: str) -> Optional[str]:
    """Locate local NuPlan GeoPackage (.gpkg) for (map_root, map_version, map_name), honoring map_version first."""
    if not map_root or not map_name:
        return None
    base = Path(map_root) / map_name
    if not base.is_dir():
        return None
    if map_version:
        exact_ver = base / str(map_version) / "map.gpkg"
        if exact_ver.is_file():
            return str(exact_ver)
        ver_file = base / f"{map_version}.gpkg"
        if ver_file.is_file():
            return str(ver_file)
    direct = base / "map.gpkg"
    if direct.is_file():
        return str(direct)
    try:
        for entry in sorted(base.iterdir()):
            if entry.is_dir():
                cand = entry / "map.gpkg"
                if cand.is_file():
                    return str(cand)
    except OSError:
        return None
    return None


def _extract_metrics_spec(callback: Any) -> Tuple[bool, Optional[Path], Dict[str, Any]]:
    """Validate simulation callback & dynamically extract all metric parameters.

    Returns ``(ok, metric_dir, metrics_dict)``. Returns ``(False, None, {})`` if any
    unsupported callback (e.g., SimulationLogCallback, TimingCallback, custom callback)
    or unknown metric class is present, triggering clean Layer-A fallback.
    """
    cbs: List[Any] = []
    if callback is None:
        cbs = []
    elif type(callback) is MultiCallback:
        cbs = list(callback.callbacks)
    elif type(callback) is MetricCallback or is_verified_noop_log_callback(callback):
        cbs = [callback]
    else:
        return False, None, {}

    metric_cb: Optional[MetricCallback] = None
    for cb in cbs:
        if type(cb) is MetricCallback:
            if metric_cb is not None:
                return False, None, {}
            metric_cb = cb
        elif is_verified_noop_log_callback(cb):
            continue
        else:
            return False, None, {}

    if metric_cb is None:
        return True, None, {"enabled": False}

    engine = metric_cb.metric_engine
    save_path = engine._main_save_path
    if is_s3_path(save_path):
        return False, None, {}

    md: Dict[str, Any] = {"enabled": True}
    sorts_list: List[Dict[str, Any]] = []
    metric_by_key: Dict[str, Any] = {}

    def _base(m: Any) -> Dict[str, Any]:
        return {
            "name": str(m.name),
            "category": str(m.category),
            "score_unit": str(m.metric_score_unit) if m.metric_score_unit is not None else None,
        }

    for m in engine.metrics:
        tm = type(m)
        if tm is EgoLaneChangeStatistics:
            if "ego_lane_change" in md:
                return False, None, {}
            d = _base(m)
            d["max_fail_rate"] = float(m._max_fail_rate)
            md["ego_lane_change"] = d
            metric_by_key["ego_lane_change"] = m
        elif tm is EgoJerkStatistics:
            if "ego_jerk" in md:
                return False, None, {}
            d = _base(m)
            v = float(m._max_abs_mag_jerk)
            d["min_bound"] = -v
            d["max_bound"] = v
            md["ego_jerk"] = d
            metric_by_key["ego_jerk"] = m
        elif tm is EgoLatAccelerationStatistics:
            if "ego_lat_accel" in md:
                return False, None, {}
            d = _base(m)
            v = float(m._max_abs_lat_accel)
            d["min_bound"] = -v
            d["max_bound"] = v
            md["ego_lat_accel"] = d
            metric_by_key["ego_lat_accel"] = m
        elif tm is EgoLonAccelerationStatistics:
            if "ego_lon_accel" in md:
                return False, None, {}
            d = _base(m)
            d["min_bound"] = float(m._min_lon_accel)
            d["max_bound"] = float(m._max_lon_accel)
            md["ego_lon_accel"] = d
            metric_by_key["ego_lon_accel"] = m
        elif tm is EgoLonJerkStatistics:
            if "ego_lon_jerk" in md:
                return False, None, {}
            d = _base(m)
            v = float(m._max_abs_lon_jerk)
            d["min_bound"] = -v
            d["max_bound"] = v
            md["ego_lon_jerk"] = d
            metric_by_key["ego_lon_jerk"] = m
        elif tm is EgoYawAccelerationStatistics:
            if "ego_yaw_accel" in md:
                return False, None, {}
            d = _base(m)
            v = float(m._max_abs_yaw_accel)
            d["min_bound"] = -v
            d["max_bound"] = v
            md["ego_yaw_accel"] = d
            metric_by_key["ego_yaw_accel"] = m
        elif tm is EgoYawRateStatistics:
            if "ego_yaw_rate" in md:
                return False, None, {}
            d = _base(m)
            v = float(m._max_abs_yaw_rate)
            d["min_bound"] = -v
            d["max_bound"] = v
            md["ego_yaw_rate"] = d
            metric_by_key["ego_yaw_rate"] = m
        elif tm is EgoProgressAlongExpertRouteStatistics:
            if "ego_progress" in md:
                return False, None, {}
            d = _base(m)
            d["score_progress_threshold"] = float(m._score_progress_threshold)
            md["ego_progress"] = d
            metric_by_key["ego_progress"] = m
        elif tm is LaneChangesToGoalStatistics:
            if "lane_changes_to_goal" in md:
                return False, None, {}
            md["lane_changes_to_goal"] = _base(m)
            metric_by_key["lane_changes_to_goal"] = m
        elif tm is DrivableAreaComplianceStatistics:
            if "drivable_area" in md:
                return False, None, {}
            d = _base(m)
            d["max_violation_threshold"] = float(m._max_violation_threshold)
            md["drivable_area"] = d
            metric_by_key["drivable_area"] = m
        elif tm is EgoAtFaultCollisionStatistics:
            if "collisions" in md:
                return False, None, {}
            d = _base(m)
            d["max_violation_threshold_vru"] = int(m._max_violation_threshold_vru)
            d["max_violation_threshold_vehicle"] = int(m._max_violation_threshold_vehicle)
            d["max_violation_threshold_object"] = int(m._max_violation_threshold_object)
            md["collisions"] = d
            metric_by_key["collisions"] = m
        elif tm is TimeToCollisionStatistics:
            if "ttc" in md:
                return False, None, {}
            d = _base(m)
            d["time_step_size"] = float(m._time_step_size)
            d["time_horizon"] = float(m._time_horizon)
            d["least_min_ttc"] = float(m._least_min_ttc)
            d["time_horizon_str"] = f"{m._time_horizon}"
            md["ttc"] = d
            metric_by_key["ttc"] = m
        elif tm is SpeedLimitComplianceStatistics:
            if "speed_limit" in md:
                return False, None, {}
            d = _base(m)
            d["max_violation_threshold"] = int(m._max_violation_threshold)
            d["max_overspeed_value_threshold"] = float(m._max_overspeed_value_threshold)
            md["speed_limit"] = d
            metric_by_key["speed_limit"] = m
        elif tm is EgoIsComfortableStatistics:
            if "ego_is_comfortable" in md:
                return False, None, {}
            md["ego_is_comfortable"] = _base(m)
            metric_by_key["ego_is_comfortable"] = m
        elif tm is EgoIsMakingProgressStatistics:
            if "making_progress" in md:
                return False, None, {}
            d = _base(m)
            d["min_progress_threshold"] = float(m._min_progress_threshold)
            md["making_progress"] = d
            metric_by_key["making_progress"] = m
        elif tm is DrivingDirectionComplianceStatistics:
            if "driving_direction" in md:
                return False, None, {}
            d = _base(m)
            d["compliance_threshold"] = float(m._driving_direction_compliance_threshold)
            d["violation_threshold"] = float(m._driving_direction_violation_threshold)
            d["time_horizon"] = float(m._time_horizon)
            d["time_horizon_str"] = f"{m._time_horizon}"
            md["driving_direction"] = d
            metric_by_key["driving_direction"] = m
        elif tm is EgoSortsObstacleStatistics:
            d = _base(m)
            d["obstacle_type"] = str(m.obstacle_type)
            sorts_list.append(d)
        else:
            return False, None, {}

    # Validate high-level metric dependency wiring matches the exact instances in engine.metrics
    if "ego_is_comfortable" in metric_by_key:
        comf_keys = (
            "ego_jerk",
            "ego_lat_accel",
            "ego_lon_accel",
            "ego_lon_jerk",
            "ego_yaw_accel",
            "ego_yaw_rate",
        )
        if not all(k in metric_by_key for k in comf_keys):
            return False, None, {}
        expected_ids = {id(metric_by_key[k]) for k in comf_keys}
        actual_deps = getattr(metric_by_key["ego_is_comfortable"], "_comfortability_metrics", None)
        if actual_deps is None or {id(x) for x in actual_deps} != expected_ids:
            return False, None, {}
    if "making_progress" in metric_by_key:
        if "ego_progress" not in metric_by_key:
            return False, None, {}
        if getattr(metric_by_key["making_progress"], "_ego_progress_along_expert_route_metric", None) is not metric_by_key["ego_progress"]:
            return False, None, {}
    if "collisions" in metric_by_key:
        if "ego_lane_change" not in metric_by_key:
            return False, None, {}
        if getattr(metric_by_key["collisions"], "_ego_lane_change_metric", None) is not metric_by_key["ego_lane_change"]:
            return False, None, {}
    if "ttc" in metric_by_key:
        if "ego_lane_change" not in metric_by_key or "collisions" not in metric_by_key:
            return False, None, {}
        if getattr(metric_by_key["ttc"], "_ego_lane_change_metric", None) is not metric_by_key["ego_lane_change"]:
            return False, None, {}
        if getattr(metric_by_key["ttc"], "_no_ego_at_fault_collisions_metric", None) is not metric_by_key["collisions"]:
            return False, None, {}
    for dep_key, attr_name in (
        ("driving_direction", "_lane_change_metric"),
        ("drivable_area", "_lane_change_metric"),
        ("speed_limit", "_lane_change_metric"),
    ):
        if dep_key in metric_by_key:
            dep_obj = getattr(metric_by_key[dep_key], attr_name, None)
            if dep_obj is not None and (
                "ego_lane_change" not in metric_by_key or dep_obj is not metric_by_key["ego_lane_change"]
            ):
                return False, None, {}
    if sorts_list:
        for m in engine.metrics:
            if type(m) is EgoSortsObstacleStatistics:
                prog_dep = getattr(m, "_ego_progress_along_expert_route_metric", None)
                if "ego_progress" not in metric_by_key or prog_dep is not metric_by_key["ego_progress"]:
                    return False, None, {}
        md["sorts_obstacles"] = sorts_list
    return True, Path(save_path), md


def extract_runner_batch_specs(
    runners: List[SimulationRunner],
    sim_cls: type,
    *,
    pickle_buffer_compat: bool = False,
    extract_metrics: bool = False,
) -> Optional[Tuple[List[str], List[Tuple[str, str, int, float, float, float]], List[Dict[str, Any]]]]:
    """Validate runner eligibility and extract compact C++20 batch inputs.

    Returns ``(gpkg_paths, base_db_reqs, scenario_specs)`` or ``None`` if any runner uses custom
    subclasses, unsupported planners/controllers/observations/callbacks/metrics, or remote files.
    """
    res = _extract_runner_batch_specs_internal(
        runners, sim_cls, pickle_buffer_compat=pickle_buffer_compat, extract_metrics=extract_metrics
    )
    if res is None:
        return None
    gpkg_paths, base_db_reqs, specs, _metric_dir = res
    return gpkg_paths, base_db_reqs, specs


def _extract_runner_batch_specs_internal(
    runners: List[SimulationRunner],
    sim_cls: type,
    *,
    pickle_buffer_compat: bool = False,
    extract_metrics: bool = False,
) -> Optional[
    Tuple[
        List[str],
        List[Tuple[str, str, int, float, float, float]],
        List[Dict[str, Any]],
        Optional[Path],
    ]
]:
    if not runners:
        return None

    gpkg_index: Dict[str, int] = {}
    gpkg_paths: List[str] = []
    db_req_index: Dict[Tuple[str, str, int, float, float, float], int] = {}
    base_db_reqs: List[Tuple[str, str, int, float, float, float]] = []
    specs: List[Dict[str, Any]] = []
    shared_metric_dir: Optional[Path] = None
    metric_dir_set = False
    # Cache parsed metrics dict by MetricEngine object id (all scenarios of same type share 1 MetricEngine!)
    engine_metrics_cache: Dict[int, Tuple[bool, Optional[Path], Dict[str, Any]]] = {}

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
        if type(planner) is not IDMMobilPlanner or type(planner._policy) is not IDMPolicy:
            return None
        if any(k in planner.__dict__ for k in ("compute_planner_trajectory", "initialize", "name")):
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

        metrics_dict: Dict[str, Any] = {"enabled": False}
        if extract_metrics:
            cb = sim._callback
            cb_key = id(cb)
            if type(cb) is MultiCallback and len(cb.callbacks) == 1 and type(cb.callbacks[0]) is MetricCallback:
                cb_key = id(cb.callbacks[0].metric_engine)
            elif type(cb) is MetricCallback:
                cb_key = id(cb.metric_engine)
            cached_m = engine_metrics_cache.get(cb_key)
            if cached_m is None:
                cached_m = _extract_metrics_spec(cb)
                engine_metrics_cache[cb_key] = cached_m
            m_ok, m_dir, metrics_dict = cached_m
            if not m_ok:
                return None
            if not metric_dir_set:
                shared_metric_dir = m_dir
                metric_dir_set = True
            elif m_dir != shared_metric_dir:
                return None

        log_file = sc._log_file
        if not log_file or not os.path.isfile(log_file):
            return None
        gpkg = resolve_local_gpkg_path(sc._map_root, sc._map_version, sc._map_name)
        if gpkg is None:
            return None

        map_idx = gpkg_index.get(gpkg)
        if map_idx is None:
            map_idx = len(gpkg_paths)
            gpkg_index[gpkg] = map_idx
            gpkg_paths.append(gpkg)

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
            0,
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
        sp_map = mod_details.get("special_scenario", {}) if (has_special and isinstance(mod_details, dict)) else {}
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

        db_interval = float(sc.database_interval)
        if pickle_buffer_compat:
            buf_dur = float(sim._simulation_history_buffer_duration) + db_interval
            buf_size = int(buf_dur / db_interval) + 1
        else:
            buf_size = int(sim._history_buffer_size)

        vp = mm._vehicle
        pol = planner._policy
        q_lat_diag = tracker._q_lateral.diagonal()

        specs.append(
            {
                "map_idx": map_idx,
                "base_db_idx": base_db_idx,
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
                "planner": {
                    "target_velocity": float(pol._target_velocity),
                    "min_gap_to_lead_agent": float(pol._min_gap_to_lead_agent),
                    "headway_time": float(pol._headway_time),
                    "accel_max": float(pol._accel_max),
                    "decel_max": float(pol._decel_max),
                    "planned_trajectory_samples": int(planner._planned_trajectory_samples),
                    "planned_trajectory_sample_interval": float(planner._planned_trajectory_sample_interval),
                    "occupancy_map_radius": float(planner._occupancy_map_radius),
                    "politeness_factor": float(planner.politeness_factor),
                    "changing_threshold": float(planner.changing_threshold),
                    "push_lane_change": bool(planner.push_lane_change),
                },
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


def _build_pyarrow_tables_from_groups(metric_groups: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Zero-copy convert C++-packed columnar metric groups into exact PyArrow Tables."""
    import pyarrow as pa

    str_pa_type = _get_pandas_pyarrow_str_type(pa)
    tables: Dict[str, Any] = {}

    for mname, g in metric_groups.items():
        n_rows: int = g["n_rows"]
        if n_rows == 0:
            continue
        names: List[str] = [
            "log_name",
            "scenario_name",
            "scenario_type",
            "planner_name",
            "metric_computator",
            "metric_statistics_name",
            "metric_score",
            "metric_score_unit",
            "metric_category",
        ]
        arrays: List[Any] = [
            pa.array(g["log_name"], type=str_pa_type),
            pa.array(g["scenario_name"], type=str_pa_type),
            pa.array(g["scenario_type"], type=str_pa_type),
            pa.array(g["planner_name"], type=str_pa_type),
            pa.array(g["metric_computator"], type=str_pa_type),
            pa.array(g["metric_statistics_name"], type=str_pa_type),
            (
                pa.array(
                    np.asarray(
                        [math.nan if v is None else v for v in g["metric_score"]],
                        dtype=np.float64,
                    ),
                    type=pa.float64(),
                    from_pandas=True,
                )
                if g["any_score"]
                else pa.nulls(n_rows, type=pa.null())
            ),
            (
                pa.array(g["metric_score_unit"], type=str_pa_type)
                if g["any_score_unit"]
                else pa.nulls(n_rows, type=pa.null())
            ),
            pa.array(g["metric_category"], type=str_pa_type),
        ]

        for sname, st_types, st_units, st_vals, vflags, col_miss in g["stat_cols"]:
            names.append(f"{sname}_stat_type")
            arrays.append(pa.array(st_types, type=str_pa_type))
            names.append(f"{sname}_stat_unit")
            arrays.append(pa.array(st_units, type=str_pa_type))
            names.append(f"{sname}_stat_value")
            if not col_miss:
                if vflags == 2:  # pure int
                    arrays.append(pa.array(np.asarray(st_vals, dtype=np.int64), type=pa.int64()))
                elif vflags == 4:  # pure bool
                    arrays.append(pa.array(np.asarray(st_vals, dtype=bool), type=pa.bool_()))
                else:  # float or mixed int+float
                    arrays.append(
                        pa.array(
                            np.asarray(st_vals, dtype=np.float64),
                            type=pa.float64(),
                            from_pandas=True,
                        )
                    )
            else:
                if vflags == 4:  # bool with missing nulls
                    arrays.append(pa.array(st_vals, type=pa.bool_()))
                else:  # numeric with missing -> float64 with nulls (matching pd.concat NaN promotion)
                    arrays.append(
                        pa.array(
                            np.asarray(
                                [math.nan if v is None else float(v) for v in st_vals],
                                dtype=np.float64,
                            ),
                            type=pa.float64(),
                            from_pandas=True,
                        )
                    )

        names.extend(
            (
                "time_series_unit",
                "time_series_timestamps",
                "time_series_values",
                "time_series_selected_frames",
            )
        )
        if not g["has_any_ts"]:
            null_col = pa.nulls(n_rows, type=pa.null())
            arrays.extend((null_col, null_col, null_col, null_col))
        else:
            off_pa = pa.array(np.frombuffer(g["ts_offsets"], dtype=np.int32), type=pa.int32())
            ts_pa = pa.array(np.frombuffer(g["ts_timestamps"], dtype=np.int64), type=pa.int64())
            val_np = np.frombuffer(g["ts_values"], dtype=np.float64)
            if mname == "speed_limit_compliance" and (val_np.size == 0 or not np.any(val_np)):
                val_pa = pa.array(np.zeros(val_np.size, dtype=np.int64), type=pa.int64())
            else:
                val_pa = pa.array(val_np, type=pa.float64())
            mask_bytes = g.get("ts_null_mask")
            mask_pa = (
                pa.array(np.frombuffer(mask_bytes, dtype=np.bool_), type=pa.bool_())
                if mask_bytes is not None
                else None
            )
            arrays.append(pa.array(g["ts_unit"], type=str_pa_type))
            arrays.append(pa.ListArray.from_arrays(off_pa, ts_pa, mask=mask_pa))
            arrays.append(pa.ListArray.from_arrays(off_pa, val_pa, mask=mask_pa))
            arrays.append(pa.nulls(n_rows, type=pa.null()))

        tables[mname] = pa.Table.from_arrays(arrays, names=names)

    return tables


def _resolve_native_thread_count(worker: Any, num_scenarios: int, num_cpus: Optional[int]) -> int:
    """Select hardware-adaptive, NUMA-safe C++20 thread count respecting manual overrides."""
    if num_scenarios <= 1 or isinstance(worker, Sequential):
        return 1
    env_t = os.environ.get("INTERPLAN_NATIVE_THREADS", "").strip()
    if env_t:
        try:
            return max(1, min(num_scenarios, int(env_t)))
        except ValueError:
            pass
    if isinstance(worker, SingleMachineParallelExecutor):
        plan = worker.worker_plan
        if bool(getattr(plan, "manual_max_workers", False)):
            return max(1, min(num_scenarios, int(plan.max_workers)))
        # Auto mode: honor nuplan hardware planner's NUMA-safe worker budget (e.g. 32w on 48-72c hosts)
        cap = int(plan.max_workers)
        if num_cpus is not None and num_cpus > 1:
            cap = max(1, cap // int(num_cpus))
        return max(1, min(num_scenarios, cap))
    n_w = getattr(worker, "number_of_threads", None)
    if isinstance(n_w, int) and n_w >= 1:
        return max(1, min(num_scenarios, n_w))
    return 1


def _write_pyarrow_tables_parallel(out_dir: Path, tables: Dict[str, Any], num_threads: int) -> None:
    """Write PyArrow metric tables to parquet files in parallel threads."""
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    items = list(tables.items())
    if not items:
        return
    if len(items) >= 2 and num_threads >= 2:
        n_wr = min(16, max(2, num_threads), len(items))
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_wr) as wr_pool:
            list(wr_pool.map(lambda kv: pq.write_table(kv[1], out_dir / f"{kv[0]}.parquet"), items))
    else:
        for mname, tbl in items:
            pq.write_table(tbl, out_dir / f"{mname}.parquet")


def _write_per_scenario_pickles(
    metric_dir: Path,
    specs: List[Dict[str, Any]],
    per_scen: List[Any],
    num_threads: int,
) -> None:
    metric_dir.mkdir(parents=True, exist_ok=True)
    write_items: List[Tuple[Path, List[Dict[str, Any]]]] = []
    for sp, recs in zip(specs, per_scen):
        if recs:
            fname = (
                f"{sp['scenario_type']}_{sp['scenario_name']}_{sp['planner_name']}"
                f"{JSON_FILE_EXTENSION}"
            )
            write_items.append((metric_dir / fname, recs))
    if len(write_items) >= 16 and num_threads >= 2:
        n_io = min(8, num_threads, len(write_items))
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_io) as pool:
            list(pool.map(lambda it: save_object_as_pickle(it[0], it[1]), write_items))
    else:
        for save_p, recs in write_items:
            save_object_as_pickle(save_p, recs)


def _deliver_native_metric_blobs(
    *,
    cpp: Any,
    metric_dir: Path,
    specs: List[Dict[str, Any]],
    meta_list: List[Tuple[str, str, str, str]],
    blob_list: List[Optional[bytes]],
    num_threads: int,
) -> None:
    """Pack C++20 binary metric blobs into zero-copy PyArrow handoff, direct parquet, or .pickle.temp."""
    handoff_active = is_metric_file_handoff_active(metric_dir)
    direct_out_dir = None if handoff_active else _resolve_direct_parquet_output_dir(metric_dir)
    want_columnar = handoff_active or (direct_out_dir is not None)

    packed = cpp.pack_metric_blobs_to_py(meta_list, blob_list, want_columnar)
    if want_columnar:
        groups = packed
        if groups:
            tables = _build_pyarrow_tables_from_groups(groups)
            if tables:
                if handoff_active:
                    submitted = submit_metric_file_tables(metric_dir, tables)
                    if not submitted:
                        _write_pyarrow_tables_parallel(metric_dir, tables, num_threads)
                else:
                    assert direct_out_dir is not None
                    _write_pyarrow_tables_parallel(direct_out_dir, tables, num_threads)
    else:
        per_scen = packed
        if per_scen is not None:
            _write_per_scenario_pickles(metric_dir, specs, per_scen, num_threads)


def summarize_native_reports(
    reports: List[RunnerReport],
    *,
    load_ms: Optional[float] = None,
    sim_metrics_ms: Optional[float] = None,
    num_threads: Optional[int] = None,
) -> Dict[str, Any]:
    """Summarize C++20 native simulation batch reports into flat numeric evaluation telemetry."""
    total = len(reports)
    succeeded = sum(1 for r in reports if bool(r.succeeded))
    failed = total - succeeded
    durations = [float(r.end_time - r.start_time) for r in reports]
    summary: Dict[str, Any] = {
        "native/num_scenarios": total,
        "native/succeeded": succeeded,
        "native/failed": failed,
        "native/success_rate": float(succeeded / total) if total > 0 else 0.0,
        "native/mean_scenario_s": float(sum(durations) / total) if total > 0 else 0.0,
        "native/max_scenario_s": max(durations) if durations else 0.0,
    }
    if load_ms is not None:
        summary["native/load_ms"] = float(load_ms)
    if sim_metrics_ms is not None:
        summary["native/sim_metrics_ms"] = float(sim_metrics_ms)
    if num_threads is not None:
        summary["native/num_threads"] = int(num_threads)
    return summary


def execute_native_interplan_batch(
    runners: List[SimulationRunner],
    sim_cls: type,
    *,
    worker: Any,
    num_gpus: Optional[float] = None,
    num_cpus: Optional[int] = None,
    exit_on_failure: bool = False,
    verbose: bool = False,
    trackio: bool = False,
    trackio_dir: Optional[Union[str, Path]] = None,
    trackio_project: str = "interplanx-eval",
    trackio_run_name: Optional[str] = None,
) -> Optional[List[RunnerReport]]:
    """Run an eligible batch of interPlanX simulations + metrics on the C++20 native engine.

    - Built-in ``IDMMobilPlanner`` batches (CPU) run 100% inside C++20 threads.
    - Arbitrary external custom ``AbstractPlanner`` batches (CPU, GPU PyTorch models,
      PaSFlow / SHM GPU server, batched or unbatched) run on the exact same C++20
      ``NativeSimSession`` + C++20 ``MetricsEngine`` with hardware-adaptive execution.
    """
    from nuplan._fast.config import is_exact_math_mode

    if is_exact_math_mode():
        return None
    cpp = get_interplan_cpp()
    if cpp is None:
        return None

    pickle_compat = (
        isinstance(worker, SingleMachineParallelExecutor) and bool(worker.use_process_pool)
    ) or type(worker).__name__.startswith("Ray")

    # Fast path 1: pure C++20 IDMMobilPlanner batch (zero Python loop)
    if num_gpus is None or float(num_gpus) <= 0.0:
        extracted = _extract_runner_batch_specs_internal(
            runners,
            sim_cls,
            pickle_buffer_compat=pickle_compat,
            extract_metrics=True,
        )
    else:
        extracted = None

    if extracted is None:
        # Fast path 2: universal C++20 NativeSimSession + C++20 MetricsEngine for ANY custom AbstractPlanner
        custom_reports = execute_native_custom_batch(
            runners,
            sim_cls,
            worker=worker,
            num_gpus=num_gpus,
            num_cpus=num_cpus,
            exit_on_failure=exit_on_failure,
            verbose=verbose,
            cpp=cpp,
            resolve_gpkg_fn=resolve_local_gpkg_path,
            extract_metrics_spec_fn=_extract_metrics_spec,
            deliver_metrics_fn=_deliver_native_metric_blobs,
        )
        if trackio and custom_reports is not None:
            from interplan.tracking import log_eval_summary_trackio

            log_eval_summary_trackio(
                summarize_native_reports(custom_reports),
                enabled=True,
                project=trackio_project,
                run_name=trackio_run_name,
                trackio_dir=trackio_dir,
                config={"runner": "native_custom_batch", "num_scenarios": len(custom_reports)},
            )
        return custom_reports

    gpkg_paths, base_db_reqs, specs, metric_dir = extracted
    num_threads = _resolve_native_thread_count(worker, len(specs), num_cpus)
    handoff_active = (metric_dir is not None) and is_metric_file_handoff_active(metric_dir)
    direct_out_dir = None if handoff_active else _resolve_direct_parquet_output_dir(metric_dir)
    want_columnar = handoff_active or (direct_out_dir is not None)

    raw = cpp.run_batch_sim_and_metrics(
        gpkg_paths,
        base_db_reqs,
        specs,
        num_threads,
        want_columnar,
    )

    from nuplan.planning.simulation.planner.planner_report import PlannerReport

    raw_reports = raw["reports"]
    reports: List[RunnerReport] = []
    for sp, (ok, err_str, elapsed_s, _n_iters) in zip(specs, raw_reports):
        if not ok and exit_on_failure:
            raise RuntimeError(
                f"Native interPlanX simulation failed for {sp['scenario_name']}: {err_str}"
            )
        reports.append(
            RunnerReport(
                succeeded=bool(ok),
                error_message=None if ok else str(err_str),
                start_time=0.0,
                end_time=float(elapsed_s),
                planner_report=PlannerReport(compute_trajectory_runtimes=[]) if ok else None,
                scenario_name=sp["scenario_name"],
                planner_name=sp["planner_name"],
                log_name=sp["log_name"],
            )
        )

    if metric_dir is not None:
        if want_columnar:
            groups = raw["metric_groups"]
            if groups:
                tables = _build_pyarrow_tables_from_groups(groups)
                if tables:
                    if handoff_active:
                        submitted = submit_metric_file_tables(metric_dir, tables)
                        if not submitted:
                            _write_pyarrow_tables_parallel(metric_dir, tables, num_threads)
                    else:
                        assert direct_out_dir is not None
                        _write_pyarrow_tables_parallel(direct_out_dir, tables, num_threads)
        else:
            per_scen = raw["per_scenario_records"]
            if per_scen is not None:
                _write_per_scenario_pickles(metric_dir, specs, per_scen, num_threads)

    if verbose:
        logger.info(
            "Native C++20 interPlanX batch (%d scenarios, %d threads): load=%.1fms sim+metrics=%.1fms",
            len(specs),
            num_threads,
            raw["load_ms"],
            raw["sim_metrics_ms"],
        )
    if trackio:
        from interplan.tracking import log_eval_summary_trackio

        log_eval_summary_trackio(
            summarize_native_reports(
                reports,
                load_ms=raw["load_ms"],
                sim_metrics_ms=raw["sim_metrics_ms"],
                num_threads=num_threads,
            ),
            enabled=True,
            project=trackio_project,
            run_name=trackio_run_name,
            trackio_dir=trackio_dir,
            config={"runner": "native_idm_batch", "num_scenarios": len(reports), "num_threads": num_threads},
        )
    return reports
