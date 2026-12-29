"""End-to-end & subsystem Pareto benchmark + accuracy audit for interPlanX.

Compares:
  1. Unmodified upstream baseline (``interPlan-baseline`` + ``nuplan-devkit``)
  2. ``interPlanX`` + ``nuplan-devkitX`` in ``algo_exact`` mode (default)
  3. ``interPlanX`` + ``nuplan-devkitX`` in ``math_exact`` mode
  4. Independent high-precision mathematical references (``python-flint`` 50-digit Arb / ``DOP853``) vs ``math_exact``

Usage::
    .venv/bin/python benchmarks/bench_interplan.py \
        --interplan-baseline /path/to/interPlan-baseline \
        --nuplan-baseline /path/to/nuplan-devkit
"""

from __future__ import annotations

import argparse
import collections
import collections.abc
import gc
import importlib.util
import json
import math
import os
import random

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]
import subprocess
import sys
import tempfile
import time
import tracemalloc
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _inject_upstream_shims(interplan_baseline: str, nuplan_baseline: str, nuplan_devkitx_src: str) -> None:
    """Inject minimal in-memory Python 3.13 / removed-package shims so unmodified upstream runs untouched."""
    sys.path.insert(0, interplan_baseline)
    sys.path.insert(0, nuplan_baseline)

    # Python 3.10+ removed collections.Generator (used by unmodified modified_nuplan_scenario.py:3)
    if not hasattr(collections, "Generator"):
        collections.Generator = collections.abc.Generator  # type: ignore[attr-defined]

    if "sympy" not in sys.modules:
        sym_mod = types.ModuleType("sympy")

        class _SymPoint2D:
            def __init__(self, x: float = 0.0, y: float = 0.0) -> None:
                self.x = x
                self.y = y

        sym_mod.Point2D = _SymPoint2D  # type: ignore[attr-defined]
        sys.modules["sympy"] = sym_mod

    if "pyquaternion" not in sys.modules:
        q_path = Path(nuplan_devkitx_src) / "nuplan" / "common" / "geometry" / "quaternion.py"
        spec = importlib.util.spec_from_file_location("pyquaternion", q_path)
        assert spec is not None and spec.loader is not None
        q_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(q_mod)
        sys.modules["pyquaternion"] = q_mod

    for mod_name in (
        "aiofiles",
        "aiofiles.os",
        "aioboto3",
        "boto3",
        "botocore",
        "botocore.config",
        "botocore.errorfactory",
        "botocore.exceptions",
        "cachetools",
        "nest_asyncio",
        "s3fs",
        "ujson",
        "urllib3",
        "urllib3.exceptions",
        "requests",
        "retry",
    ):
        if mod_name not in sys.modules:
            stub = types.ModuleType(mod_name)
            if mod_name in ("aiofiles", "botocore", "urllib3"):
                stub.__path__ = []  # type: ignore[attr-defined]
            elif mod_name == "retry":
                stub.retry = lambda *a, **kw: (lambda fn: fn)  # type: ignore[attr-defined]
            elif mod_name == "ujson":
                stub.loads = json.loads  # type: ignore[attr-defined]
                stub.dumps = json.dumps  # type: ignore[attr-defined]
            elif mod_name in ("aioboto3", "boto3", "botocore.config", "cachetools"):
                stub.__getattr__ = lambda _name: object  # type: ignore[attr-defined]
            elif mod_name in ("botocore.exceptions", "botocore.errorfactory", "urllib3.exceptions"):
                stub.__getattr__ = lambda _name: Exception  # type: ignore[attr-defined]
            sys.modules[mod_name] = stub
    sys.modules["aiofiles"].os = sys.modules["aiofiles.os"]  # type: ignore[attr-defined]
    sys.modules["botocore"].config = sys.modules["botocore.config"]  # type: ignore[attr-defined]
    sys.modules["botocore"].errorfactory = sys.modules["botocore.errorfactory"]  # type: ignore[attr-defined]
    sys.modules["botocore"].exceptions = sys.modules["botocore.exceptions"]  # type: ignore[attr-defined]
    sys.modules["urllib3"].exceptions = sys.modules["urllib3.exceptions"]  # type: ignore[attr-defined]


def _run_worker(
    mode: str,
    tmp_dir: str,
    interplan_baseline: Optional[str],
    nuplan_baseline: Optional[str],
    nuplan_devkitx_src: str,
) -> Dict[str, Any]:
    """Run the full interPlan benchmark workload in an isolated subprocess."""
    if interplan_baseline is not None and nuplan_baseline is not None:
        _inject_upstream_shims(interplan_baseline, nuplan_baseline, nuplan_devkitx_src)
    else:
        os.environ["NUPLAN_FAST"] = "1"
        os.environ["NUPLAN_FAST_CPP"] = "1"
        os.environ["NUPLAN_MATH_MODE"] = mode

    import sqlite3

    import geopandas as gpd
    import hydra
    import nuplan
    import pandas as pd
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.common.maps.maps_datatypes import StopLineType, TrafficLightStatusData, TrafficLightStatusType
    from nuplan.common.maps.nuplan_map.nuplan_map import NuPlanMap
    from nuplan.planning.metrics.evaluation_metrics.common.ego_progress_along_expert_route import (
        EgoProgressAlongExpertRouteStatistics,
    )
    from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame
    from nuplan.planning.simulation.history.simulation_history import SimulationHistory, SimulationHistorySample
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    from shapely.geometry import LineString, Polygon

    import interplan
    from interplan.planning.metrics.aggregator.interplan_weighted_average_metric_aggregator import (
        InterplanWeightedAverageMetricAggregator,
    )
    from interplan.planning.metrics.evaluation_metrics.common.lane_changes_to_goal import LaneChangesToGoalStatistics
    from interplan.planning.metrics.evaluation_metrics.scenario_dependent.ego_sorts_obstacle import (
        EgoSortsObstacleStatistics,
    )
    from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import (
        AgentBehavior,
        AgentsModifier,
        ModifiedAgent,
        ModifiedSceneObjectMetadata,
    )
    from interplan.planning.simulation.interplan_simulation import Simulation
    from interplan.planning.simulation.observation.idm.idm_modified_agent_manager import IDMAgentManager
    from interplan.planning.simulation.observation.idm.idm_modified_agents_builder import build_idm_agents
    from interplan.planning.simulation.planner.idm_mobil_planner import IDMMobilPlanner

    if interplan_baseline is None:
        from interplan.planning.utils.math_mode import enable_fast_yaml_loader

        enable_fast_yaml_loader()

    # Build deterministic connected synthetic NuPlanMap (8 roadblocks x 4 curved lanes + 7 intersections)
    n_roadblocks, n_lanes, rb_len, conn_len = 8, 4, 55.0, 18.0
    x_origin, y_origin, lane_w = 664000.0, 3997200.0, 3.7

    def y_curve(x: float, lane_i: int) -> float:
        return y_origin + (n_lanes - 1 - lane_i) * lane_w + 0.35 * math.sin((x - x_origin) * 0.012)

    lane_rows, bl_rows, bnd_rows, rb_rows = [], [], [], []
    lc_rows, lc_poly_rows, rbc_rows, inter_rows, stop_rows, cw_rows = [], [], [], [], [], []
    rb_ids, rbc_ids, lc_ids_by_conn = [], [], []
    cur_x = x_origin
    bl_counter, bnd_counter = 10000, 20000
    for rb_i in range(n_roadblocks):
        rb_fid = str(5000 + rb_i)
        rb_ids.append(rb_fid)
        x0, x1 = cur_x, cur_x + rb_len
        xs = np.linspace(x0, x1, 14)
        for li in range(n_lanes):
            lfid = str(1000 + rb_i * 10 + li)
            ys = np.array([y_curve(float(x), li) for x in xs])
            ls = LineString(np.column_stack([xs, ys]))
            poly = ls.buffer(lane_w / 2.0, cap_style=2)
            lbnd, rbnd = str(bnd_counter), str(bnd_counter + 1)
            bnd_counter += 2
            bnd_rows.append({"fid": lbnd, "boundary_fid": int(lbnd), "geometry": LineString(np.column_stack([xs, ys + lane_w / 2.0]))})
            bnd_rows.append({"fid": rbnd, "boundary_fid": int(rbnd), "geometry": LineString(np.column_stack([xs, ys - lane_w / 2.0]))})
            lane_rows.append(
                {
                    "fid": lfid,
                    "lane_fid": int(lfid),
                    "lane_group_fid": int(rb_fid),
                    "lane_index": li + 1,
                    "left_boundary_fid": int(lbnd),
                    "right_boundary_fid": int(rbnd),
                    "speed_limit_mps": 13.5,
                    "geometry": poly,
                }
            )
            bl_rows.append({"fid": str(bl_counter), "lane_fid": float(int(lfid)), "lane_connector_fid": np.nan, "geometry": ls})
            bl_counter += 1
        mid_ys = np.array([y_curve(float(x), (n_lanes - 1) / 2.0) for x in xs])
        rb_rows.append({"fid": rb_fid, "geometry": LineString(np.column_stack([xs, mid_ys])).buffer(n_lanes * lane_w / 2.0 + 0.5, cap_style=2)})
        if rb_i < n_roadblocks - 1:
            rbc_fid, inter_fid = str(6000 + rb_i), str(9000 + rb_i)
            rbc_ids.append(rbc_fid)
            cx0, cx1 = x1, x1 + conn_len
            cxs = np.linspace(cx0, cx1, 8)
            mid_cys = np.array([y_curve(float(x), (n_lanes - 1) / 2.0) for x in cxs])
            c_poly = LineString(np.column_stack([cxs, mid_cys])).buffer(n_lanes * lane_w / 2.0 + 0.5, cap_style=2)
            inter_rows.append({"fid": inter_fid, "geometry": c_poly})
            rbc_rows.append({"fid": rbc_fid, "from_lane_group_fid": int(rb_fid), "to_lane_group_fid": 5000 + rb_i + 1, "intersection_fid": int(inter_fid), "geometry": c_poly})
            stop_fid = str(8000 + rb_i)
            y_lo, y_hi = y_curve(cx0, n_lanes - 1) - lane_w / 2.0, y_curve(cx0, 0) + lane_w / 2.0
            stop_rows.append({"fid": stop_fid, "stop_polygon_type_fid": StopLineType.TRAFFIC_LIGHT.value, "geometry": Polygon([(cx0 - 1.5, y_lo), (cx0 + 0.5, y_lo), (cx0 + 0.5, y_hi), (cx0 - 1.5, y_hi)])})
            cw_rows.append({"fid": str(8500 + rb_i), "geometry": Polygon([(cx0 + 0.5, y_lo - 1.0), (cx0 + 3.5, y_lo - 1.0), (cx0 + 3.5, y_hi + 1.0), (cx0 + 0.5, y_hi + 1.0)])})
            lcs_here = []
            for li in range(n_lanes):
                lcfid = str(3000 + rb_i * 10 + li)
                lcs_here.append(lcfid)
                cys = np.array([y_curve(float(x), li) for x in cxs])
                cls = LineString(np.column_stack([cxs, cys]))
                lc_rows.append({"fid": lcfid, "lane_connector_fid": int(lcfid), "lane_group_connector_fid": int(rbc_fid), "exit_lane_fid": 1000 + rb_i * 10 + li, "entry_lane_fid": 1000 + (rb_i + 1) * 10 + li, "traffic_light_stop_line_fids": stop_fid, "speed_limit_mps": 13.5, "geometry": cls})
                lc_poly_rows.append({"fid": lcfid, "lane_connector_fid": int(lcfid), "geometry": cls.buffer(lane_w / 2.0, cap_style=2)})
                bl_rows.append({"fid": str(bl_counter), "lane_fid": np.nan, "lane_connector_fid": float(int(lcfid)), "geometry": cls})
                bl_counter += 1
            lc_ids_by_conn.append(lcs_here)
            cur_x = cx1
        else:
            cur_x = x1

    empty_gdf = gpd.GeoDataFrame({"fid": [], "geometry": []}, geometry="geometry")
    layers = {
        "lanes_polygons": gpd.GeoDataFrame(lane_rows, geometry="geometry").set_index("fid", drop=False),
        "baseline_paths": gpd.GeoDataFrame(bl_rows, geometry="geometry").set_index("fid", drop=False),
        "boundaries": gpd.GeoDataFrame(bnd_rows, geometry="geometry").set_index("fid", drop=False),
        "lane_groups_polygons": gpd.GeoDataFrame(rb_rows, geometry="geometry").set_index("fid", drop=False),
        "lane_connectors": gpd.GeoDataFrame(lc_rows, geometry="geometry").set_index("fid", drop=False),
        "gen_lane_connectors_scaled_width_polygons": gpd.GeoDataFrame(lc_poly_rows, geometry="geometry").set_index("fid", drop=False),
        "lane_group_connectors": gpd.GeoDataFrame(rbc_rows, geometry="geometry").set_index("fid", drop=False),
        "intersections": gpd.GeoDataFrame(inter_rows, geometry="geometry").set_index("fid", drop=False),
        "stop_polygons": gpd.GeoDataFrame(stop_rows, geometry="geometry").set_index("fid", drop=False),
        "crosswalks": gpd.GeoDataFrame(cw_rows, geometry="geometry").set_index("fid", drop=False),
        "walkways": empty_gdf.copy(),
        "carpark_areas": empty_gdf.copy(),
        "generic_drivable_areas": empty_gdf.copy(),
        "road_segments": empty_gdf.copy(),
    }

    class _FakeMapsDB:
        def load_vector_layer(self, _map_name: str, layer_name: str) -> gpd.GeoDataFrame:
            return layers[layer_name]

    nmap = NuPlanMap(_FakeMapsDB(), "synthetic_interplan_map")
    route_rb_ids = []
    for i in range(n_roadblocks):
        route_rb_ids.append(rb_ids[i])
        if i < len(rbc_ids):
            route_rb_ids.append(rbc_ids[i])

    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x_origin + rb_len + conn_len + 8.0

    def make_ego(x: float, y: float, h: float, vx: float, t_us: int) -> EgoState:
        return EgoState.build_from_center(
            center=StateSE2(x, y, h),
            center_velocity_2d=StateVector2D(vx, 0.0),
            center_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(t_us),
            vehicle_parameters=vp,
        )

    ego_states = [
        make_ego(
            x_start + k * 0.9,
            y_curve(x_start + k * 0.9, 1),
            math.atan2(y_curve(x_start + k * 0.9 + 0.5, 1) - y_curve(x_start + k * 0.9, 1), 0.5),
            9.0,
            t0_us + k * 100_000,
        )
        for k in range(150)
    ]

    rng = np.random.default_rng(42)
    init_agents: List[ModifiedAgent] = []
    for i in range(56):
        li = i % n_lanes
        ax = x_start - 10.0 + 18.0 + (i // n_lanes) * 14.0 + float(rng.uniform(-2.0, 2.0))
        ay = y_curve(ax, li)
        h = math.atan2(y_curve(ax + 0.5, li) - ay, 0.5)
        is_stopped = i == 1
        spd = 0.0 if is_stopped else float(rng.uniform(4.0, 11.0))
        beh = AgentBehavior.STOPPED if is_stopped else AgentBehavior.DEFAULT
        meta = ModifiedSceneObjectMetadata(t0_us, f"m_tok_{i}", i + 1, f"m_trk_{i}", "vehicle", beh)
        init_agents.append(
            ModifiedAgent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(ax, ay, h), 4.5, 2.0, 1.5),
                StateVector2D(spd * math.cos(h), spd * math.sin(h)),
                meta,
                behavior=beh,
            )
        )

    goal = StateSE2(x_origin + 510.0, y_curve(x_origin + 510.0, 2), 0.0)

    # Synthetic SQLite DB for AgentsModifier
    db_path = os.path.join(tmp_dir, f"bench_{mode}.db")
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB, width REAL, length REAL, height REAL);
        CREATE TABLE ego_pose (token BLOB PRIMARY KEY, timestamp INTEGER, x REAL, y REAL, z REAL,
            qw REAL, qx REAL, qy REAL, qz REAL, vx REAL, vy REAL, vz REAL,
            acceleration_x REAL, acceleration_y REAL, acceleration_z REAL,
            angular_rate_x REAL, angular_rate_y REAL, angular_rate_z REAL);
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB, filename TEXT, timestamp INTEGER);
        CREATE TABLE lidar_box (token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            next_token BLOB, prev_token BLOB, x REAL, y REAL, z REAL, size REAL, width REAL,
            length REAL, height REAL, vx REAL, vy REAL, vz REAL, yaw REAL, confidence REAL);
        CREATE INDEX idx_lb_lp ON lidar_box(lidar_pc_token);
        """
    )
    cat_veh = bytes([1] * 16)
    cur.execute("INSERT INTO category VALUES (?, ?)", (cat_veh, "vehicle"))
    for i, ag in enumerate(init_agents[:16]):
        cur.execute("INSERT INTO track VALUES (?, ?, ?, ?, ?)", ((i + 1).to_bytes(16, "big"), cat_veh, ag.box.width, ag.box.length, ag.box.height))
    lp_hexes = []
    for f, ego in enumerate(ego_states[:20]):
        lptok, eptok = (f + 1).to_bytes(16, "big"), (f + 10000).to_bytes(16, "big")
        lp_hexes.append(lptok.hex())
        h = ego.center.heading
        cur.execute(
            "INSERT INTO ego_pose VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0,0,0,0,0,0)",
            (eptok, ego.time_us, ego.center.x, ego.center.y, 0.0, math.cos(h / 2.0), 0.0, 0.0, math.sin(h / 2.0), ego.dynamic_car_state.rear_axle_velocity_2d.x, ego.dynamic_car_state.rear_axle_velocity_2d.y, 0.0),
        )
        cur.execute("INSERT INTO lidar_pc VALUES (?,NULL,NULL,?,NULL,NULL,'',?)", (lptok, eptok, ego.time_us))
        for i, ag in enumerate(init_agents[:16]):
            cur.execute(
                "INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (((f << 16) | (i + 1)).to_bytes(16, "big"), lptok, (i + 1).to_bytes(16, "big"), None, None, ag.center.x + ag.velocity.x * (f * 0.1), ag.center.y + ag.velocity.y * (f * 0.1), 0.0, 1.0, ag.box.width, ag.box.length, ag.box.height, ag.velocity.x, ag.velocity.y, 0.0, ag.center.heading, 1.0),
            )
    conn.commit()
    conn.close()

    class _Scenario:
        def __init__(self):
            self.map_api = nmap
            self.scenario_name = "bench_interplan_001"
            self.scenario_type = "overtake_parked_vehicle"
            self.log_name = "bench_log"
            self.database_interval = 0.1
            self.modified_expert_trajectory = [(e.center.x, e.center.y) for e in ego_states]
            self._objs = TrackedObjects(init_agents)

        @property
        def initial_ego_state(self):
            return ego_states[0]

        @property
        def initial_tracked_objects(self):
            return DetectionsTracks(self._objs)

        @property
        def ego_vehicle_parameters(self):
            return vp

        def get_mission_goal(self):
            return goal

        def get_route_roadblock_ids(self):
            return list(route_rb_ids)

        def get_number_of_iterations(self):
            return len(ego_states)

        def get_ego_state_at_iteration(self, iteration: int):
            return ego_states[min(iteration, len(ego_states) - 1)]

        def get_tracked_objects_at_iteration(self, iteration: int):
            return DetectionsTracks(self._objs)

        def get_traffic_light_status_at_iteration(self, iteration: int):
            return []

        def get_expert_ego_trajectory(self):
            return list(ego_states)

    scenario = _Scenario()

    # Pre-build aggregator parquet fixtures outside timed region
    agg_dir = Path(tmp_dir) / f"agg_{mode}"
    agg_dir.mkdir(parents=True, exist_ok=True)
    scen_types = [
        "standard_modified_nuplan_scenario",
        "low_traffic_density",
        "medium_traffic_density",
        "high_traffic_density",
        "overtake_parked_vehicle",
        "approaching_construction_zone",
        "jaywalking_pedestrian",
        "avoid_crashed_cars",
    ]
    n_scens = 80
    base_types = [scen_types[i % len(scen_types)] for i in range(n_scens)]
    agg_rng = np.random.default_rng(2025)
    metric_dfs = {}
    for mname in [
        "ego_progress_along_expert_route",
        "time_to_collision_within_bound",
        "lane_changes_to_goal",
        "speed_limit_compliance",
        "ego_is_comfortable",
        "no_ego_at_fault_collisions",
        "drivable_area_compliance",
        "ego_is_making_progress",
        "driving_direction_compliance",
        "ego_sorts_stopped_vehicle",
        "ego_sorts_construction_zone",
        "ego_sorts_jaywalking_pedestrian",
    ]:
        p = agg_dir / f"{mname}.parquet"
        vals = [float(v) for v in agg_rng.uniform(0.5, 1.0, size=n_scens)]
        pd.DataFrame(
            {
                "scenario": [f"sc_{i}" for i in range(n_scens)],
                "log_name": ["log0"] * n_scens,
                "scenario_type": base_types,
                "planner_name": ["idm_mobil"] * n_scens,
                "aggregator_type": ["weighted_average"] * n_scens,
                "metric_score": vals,
                "metric_score_unit": ["boolean"] * n_scens,
            }
        ).to_parquet(p)
        metric_dfs[mname] = MetricStatisticsDataFrame.load_parquet(p)

    # Pre-build simulation history for metrics
    history = SimulationHistory(nmap, goal)
    for k in range(150):
        it = SimulationIteration(ego_states[k].time_point, k)
        tr = InterpolatedTrajectory(ego_states[k : min(k + 5, 150)] if k + 1 < 150 else [ego_states[k - 1], ego_states[k]])
        history.add_sample(SimulationHistorySample(it, ego_states[k], tr, DetectionsTracks(TrackedObjects(init_agents[:20])), []))

    gc.collect()
    timings: Dict[str, float] = {}
    outputs: Dict[str, Any] = {
        "interplan_file": interplan.__file__,
        "nuplan_file": nuplan.__file__,
    }

    # 1a. PyYAML hot-path loader (20x loading 703-line interPlan_modifications.yaml via active OmegaConf loader)
    import omegaconf._utils as _oc_utils
    import yaml as _yaml

    mod_yaml_path = (
        Path(interplan.__file__).resolve().parent
        / "planning"
        / "script"
        / "config"
        / "common"
        / "scenario_filter"
        / "modifications"
        / "interPlan_modifications.yaml"
    )
    mod_yaml_text = mod_yaml_path.read_text()
    active_yaml_loader = _oc_utils.get_yaml_loader()
    t0 = time.perf_counter()
    yaml_keys_count = 0
    for _ in range(20):
        parsed = _yaml.load(mod_yaml_text, Loader=active_yaml_loader)
        yaml_keys_count = len(parsed.get("modification_details_dictionary", {}))
    timings["yaml_modifications_20x_ms"] = (time.perf_counter() - t0) * 1000.0
    outputs["yaml_mod_keys"] = yaml_keys_count

    # 1b. Full Hydra composition (1x default_interplan_benchmark + interplan10)
    searchpath = (
        "hydra.searchpath=["
        "pkg://interplan.planning.script.config.common,"
        "pkg://interplan.planning.script.config.simulation,"
        "pkg://interplan.planning.script.experiments,"
        "pkg://nuplan.planning.script.config.common,"
        "pkg://nuplan.planning.script.config.simulation,"
        "pkg://nuplan.planning.script.experiments"
        "]"
    )
    t0 = time.perf_counter()
    with hydra.initialize_config_module(
        version_base=None, config_module="nuplan.planning.script.config.simulation"
    ):
        cfg = hydra.compose(
            config_name="default_simulation",
            overrides=[
                searchpath,
                "+simulation=default_interplan_benchmark",
                "planner=idm_mobil_planner",
                "scenario_filter=interplan10",
                "experiment_name=bench_hydra",
            ],
        )
        n_hydra_tokens = len(cfg.scenario_filter.scenario_tokens)
    timings["hydra_compose_1x_ms"] = (time.perf_counter() - t0) * 1000.0
    outputs["hydra_tokens"] = n_hydra_tokens

    # 2. AgentsModifier high-density + stopped obstacle spawning
    t0 = time.perf_counter()
    modifier = AgentsModifier(
        modification={"decel_max": 2.0, "accel_max": 1.0, "density": "h", "special_scenario": "0"},
        map_api=nmap,
        log_file=db_path,
        token_list=lp_hexes,
        modification_details_dictionary={
            "roadblock_locations_to_spawn_agents": [
                [x_start + 80.0, y_curve(x_start + 80.0, 1)],
                [x_start + 160.0, y_curve(x_start + 160.0, 1)],
            ],
            "spawn_in_intersection": False,
            "special_scenario": {
                "0": {
                    "type": "overtake_parked_vehicle",
                    "stopped_vehicle": [[x_start + 35.0, y_curve(x_start + 35.0, 1), 0.0]],
                }
            },
        },
    )
    mod_tracked, mod_ego_speed = modifier.get_initial_tracked_objects_and_ego_speed()
    timings["agents_modifier_spawn_ms"] = (time.perf_counter() - t0) * 1000.0
    outputs["mod_spawn_count"] = len(mod_tracked.tracked_objects)
    outputs["mod_ego_speed"] = float(mod_ego_speed)

    # 3. build_idm_agents + IDMAgentManager (50 steps, MIXED behavior)
    random.seed(123)
    t0 = time.perf_counter()
    unique_agents, agent_occupancy = build_idm_agents(
        10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scenario, [TrackedObjectType.TRAFFIC_CONE, TrackedObjectType.BARRIER]
    )
    mgr = IDMAgentManager(unique_agents, agent_occupancy, nmap, "MIXED")
    for step in range(50):
        mgr.propagate_agents(
            ego_states[step],
            0.1,
            step,
            {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []},
            [],
            100.0,
        )
    timings["idm_modified_50steps_ms"] = (time.perf_counter() - t0) * 1000.0
    outputs["idm_agents_final"] = {
        tok: [float(ag.progress), float(ag.velocity), float(ag.to_se2().x), float(ag.to_se2().y)]
        for tok, ag in sorted(mgr.agents.items())
    }

    # 4. IDMMobilPlanner (40 closed-loop steps x 56 vehicles + red lights)
    red_tl = [TrafficLightStatusData(TrafficLightStatusType.RED, int(lc_ids_by_conn[2][1]), TimePoint(t0_us))]
    # Pre-construct moving observation frames outside planner timer so we time the planner fairly
    moved_obs_frames: List[DetectionsTracks] = []
    for step in range(40):
        ct = t0_us + step * 100_000
        moved = [
            Agent(
                a.tracked_object_type,
                OrientedBox(
                    StateSE2(a.center.x + a.velocity.x * step * 0.1, a.center.y + a.velocity.y * step * 0.1, a.center.heading),
                    a.box.length,
                    a.box.width,
                    a.box.height,
                ),
                a.velocity,
                SceneObjectMetadata(ct, f"{a.metadata.token}_{step}", a.metadata.track_id, a.track_token),
            )
            for a in init_agents
        ]
        moved_obs_frames.append(DetectionsTracks(TrackedObjects(moved)))

    t0 = time.perf_counter()
    planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 16, 0.5, 40.0, 0.5, 0.2, True)
    planner.initialize(PlannerInitialization(route_rb_ids, goal, nmap))
    ego_buf = [ego_states[0]]
    obs_buf = [DetectionsTracks(TrackedObjects(init_agents))]
    cur_ego = ego_states[0]
    planner_traj: List[List[float]] = []
    for step in range(40):
        ct = t0_us + step * 100_000
        ego_buf.append(cur_ego)
        obs_buf.append(moved_obs_frames[step])
        hb = SimulationHistoryBuffer.initialize_from_list(2, ego_buf[-2:], obs_buf[-2:], 0.1)
        traj = planner.compute_planner_trajectory(
            PlannerInput(SimulationIteration(TimePoint(ct), step), hb, red_tl if step < 10 else [])
        )
        cur_ego = traj.get_state_at_time(TimePoint(ct + 100_000))
        planner_traj.append([float(cur_ego.center.x), float(cur_ego.center.y), float(cur_ego.center.heading), float(cur_ego.dynamic_car_state.speed)])
    timings["idm_mobil_planner_40steps_ms"] = (time.perf_counter() - t0) * 1000.0
    outputs["planner_traj"] = planner_traj

    # 5. Simulation.goal_reached (150 steps)
    sim = object.__new__(Simulation)
    sim._scenario = scenario
    if interplan_baseline is None:
        sim._cached_expert_traj_ref = None
        sim._cached_expert_traj_sig = None
        sim._cached_expert_linestring = None
        sim._cached_expert_xy = None
        sim._cached_expert_exact_cap = None
        sim._cached_expert_algo_cap = None
        sim._cached_goal_progress = {}
    t0 = time.perf_counter()
    goal_flags = [bool(sim.goal_reached(ego_states[k])) for k in range(150)]
    timings["goal_reached_150steps_ms"] = (time.perf_counter() - t0) * 1000.0
    outputs["goal_flags"] = goal_flags

    # 6. Metrics (LaneChangesToGoal + EgoSortsObstacle) + InterplanWeightedAverageMetricAggregator (80 scenarios)
    t0 = time.perf_counter()
    lc_score = float(LaneChangesToGoalStatistics("lane_changes_to_goal", "Planning").compute(history, scenario)[0].metric_score)
    prog_m = EgoProgressAlongExpertRouteStatistics("ego_progress_along_expert_route", "Planning", 2.0)
    prog_m.compute(history, scenario)
    obs_score = float(EgoSortsObstacleStatistics("ego_sorts_stopped_vehicle", "Planning", "stopped_vehicle", prog_m).compute(history, scenario)[0].metric_score)
    agg = InterplanWeightedAverageMetricAggregator(
        name="bench_agg",
        metric_weights={
            "ego_progress_along_expert_route": 5.0,
            "time_to_collision_within_bound": 5.0,
            "lane_changes_to_goal": 4.0,
            "speed_limit_compliance": 4.0,
            "ego_is_comfortable": 2.0,
            "default": 1.0,
        },
        file_name="bench_agg_out",
        aggregator_save_path=agg_dir,
        multiple_metrics={
            "default": ["no_ego_at_fault_collisions", "drivable_area_compliance", "ego_is_making_progress", "driving_direction_compliance"],
            "overtake_parked_vehicle": ["no_ego_at_fault_collisions", "drivable_area_compliance", "ego_is_making_progress", "ego_sorts_stopped_vehicle"],
            "approaching_construction_zone": ["no_ego_at_fault_collisions", "drivable_area_compliance", "ego_is_making_progress", "ego_sorts_construction_zone"],
            "jaywalking_pedestrian": ["no_ego_at_fault_collisions", "drivable_area_compliance", "ego_is_making_progress", "driving_direction_compliance", "ego_sorts_jaywalking_pedestrian"],
            "avoid_crashed_cars": ["no_ego_at_fault_collisions", "drivable_area_compliance", "ego_is_making_progress", "ego_sorts_stopped_vehicle"],
        },
        scenario_type_weights={st: 1.0 for st in scen_types},
    )
    agg(metric_dfs)
    agg_df = agg.aggregated_metric_dataframe
    final_agg_score = float(agg_df.loc[agg_df["scenario"] == "final_score", "score"].iloc[0])
    timings["metrics_and_agg_ms"] = (time.perf_counter() - t0) * 1000.0
    outputs["scores"] = {
        "lane_changes_to_goal": lc_score,
        "ego_sorts_stopped_vehicle": obs_score,
        "final_agg_score": final_agg_score,
    }

    timings["sim_core_total_ms"] = (
        timings["agents_modifier_spawn_ms"]
        + timings["idm_modified_50steps_ms"]
        + timings["idm_mobil_planner_40steps_ms"]
        + timings["goal_reached_150steps_ms"]
        + timings["metrics_and_agg_ms"]
    )
    timings["total_with_hydra_ms"] = timings["sim_core_total_ms"] + timings["yaml_modifications_20x_ms"] + timings["hydra_compose_1x_ms"]

    # Measure tracemalloc peak memory cleanly on a quick post-timing pass (without distorting timings)
    gc.collect()
    tracemalloc.start()
    _u_ags, _occ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scenario, [TrackedObjectType.TRAFFIC_CONE])
    _mgr = IDMAgentManager(_u_ags, _occ, nmap, "MIXED")
    for _s in range(10):
        _mgr.propagate_agents(ego_states[_s], 0.1, _s, {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []}, [], 100.0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource is not None else 0
    return {
        "mode": mode,
        "timings_ms": timings,
        "memory": {
            "tracemalloc_sim_peak_mib": round(peak_bytes / (1024 * 1024), 2),
            "max_rss_mib": round(rss_kb / 1024.0, 2),
        },
        "outputs": outputs,
    }


def _audit_math_exact_vs_oracle() -> Dict[str, Any]:
    """Compare interPlanX math_exact kernels against independent DOP853 & 50-digit python-flint Arb."""
    import flint
    from nuplan._fast.config import math_mode
    from nuplan._fast.exact_math import exact_idm_solve, exact_polyline_project_point
    from scipy.integrate import solve_ivp

    flint.ctx.dps = 50
    rng = np.random.default_rng(777)

    # 1. IDM continuous ODE (50 randomized scenarios)
    idm_p_errs, idm_v_errs = [], []
    with math_mode("math_exact"):
        for _ in range(50):
            v0 = float(rng.uniform(0.5, 14.0))
            tv = float(rng.uniform(8.0, 16.0))
            mg = float(rng.uniform(0.5, 2.5))
            ht = float(rng.uniform(1.0, 2.0))
            amax = float(rng.uniform(0.8, 2.5))
            dmax = float(rng.uniform(1.5, 4.0))
            lead_p = float(rng.uniform(5.0, 40.0))
            lead_v = float(rng.uniform(0.0, 12.0))
            lead_lr = float(rng.uniform(0.0, 2.5))
            dt = float(rng.choice([0.1, 0.25, 0.5]))

            dp_got, nv_got = exact_idm_solve(0.0, v0, lead_p, lead_v, lead_lr, tv, mg, ht, amax, dmax, dt)

            def rhs(_t, y):
                p, v = y
                vp = max(v, 0.0)
                s_star = mg + vp * ht + (vp * (vp - lead_v)) / (2.0 * math.sqrt(amax * dmax))
                s_alpha = max(lead_p - p - lead_lr, mg)
                a = amax * (1.0 - (vp / tv) ** 4 - (s_star / s_alpha) ** 2)
                a = min(max(-dmax, a), amax)
                return [vp, a]

            sol = solve_ivp(rhs, (0.0, dt), [0.0, v0], method="DOP853", rtol=1e-13, atol=1e-15)
            idm_p_errs.append(abs(dp_got - float(sol.y[0, -1])))
            idm_v_errs.append(abs(nv_got - float(sol.y[1, -1])))

    # 2. Exact polyline projection (100 UTM query points vs 50-digit Arb)
    pts = np.array(
        [[664000.0 + k * 6.7, 3997200.0 + 1.4 * math.sin(k * 0.27)] for k in range(25)],
        dtype=np.float64,
    )
    arb_pts = [(flint.arb(float(p[0])), flint.arb(float(p[1]))) for p in pts]
    proj_errs = []
    for _ in range(100):
        qx = float(rng.uniform(663995.0, 664170.0))
        qy = float(rng.uniform(3997192.0, 3997208.0))
        got = exact_polyline_project_point(pts, qx, qy)
        aqx, aqy = flint.arb(qx), flint.arb(qy)
        cum = flint.arb(0)
        best_d2 = None
        best_s = flint.arb(0)
        for i in range(len(arb_pts) - 1):
            ax, ay = arb_pts[i]
            bx, by = arb_pts[i + 1]
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            sl = l2.sqrt()
            t = ((aqx - ax) * dx + (aqy - ay) * dy) / l2
            if t < 0:
                t = flint.arb(0)
            elif t > 1:
                t = flint.arb(1)
            px, py = ax + t * dx, ay + t * dy
            d2 = (aqx - px) ** 2 + (aqy - py) ** 2
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best_s = cum + t * sl
            cum += sl
        proj_errs.append(abs(got - float(best_s)))

    def _stats(arr: List[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "median": float(np.median(a)),
            "p99": float(np.percentile(a, 99, method="linear")),
            "max": float(np.max(a)),
        }

    return {
        "idm_ode_pos_err_m": _stats(idm_p_errs),
        "idm_ode_vel_err_mps": _stats(idm_v_errs),
        "utm_polyline_proj_err_m": _stats(proj_errs),
    }


def _compare_algo_vs_upstream(up: Dict[str, Any], al: Dict[str, Any]) -> Dict[str, Any]:
    uo, ao = up["outputs"], al["outputs"]

    # IDM agents error distribution
    u_ags, a_ags = uo["idm_agents_final"], ao["idm_agents_final"]
    common = sorted(set(u_ags.keys()) & set(a_ags.keys()))
    ag_pos_errs, ag_vel_errs, ag_prog_errs = [], [], []
    for k in common:
        up_, uv, ux, uy = u_ags[k]
        ap_, av, ax, ay = a_ags[k]
        ag_prog_errs.append(abs(up_ - ap_))
        ag_vel_errs.append(abs(uv - av))
        ag_pos_errs.append(math.hypot(ux - ax, uy - ay))

    # IDMMobilPlanner trajectory error distribution
    pl_pos_errs, pl_hdg_errs, pl_vel_errs = [], [], []
    for u_p, a_p in zip(uo["planner_traj"], ao["planner_traj"]):
        pl_pos_errs.append(math.hypot(u_p[0] - a_p[0], u_p[1] - a_p[1]))
        dh = abs(u_p[2] - a_p[2])
        dh = min(dh, abs(dh - 2.0 * math.pi))
        pl_hdg_errs.append(dh)
        pl_vel_errs.append(abs(u_p[3] - a_p[3]))

    goal_agree = sum(1 for a, b in zip(uo["goal_flags"], ao["goal_flags"]) if a == b) / max(len(uo["goal_flags"]), 1)

    def _stats(arr: List[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "median": float(np.median(a)),
            "p99": float(np.percentile(a, 99, method="linear")),
            "max": float(np.max(a)),
        }

    return {
        "hydra_tokens_match": uo["hydra_tokens"] == ao["hydra_tokens"],
        "spawn_count_match": uo["mod_spawn_count"] == ao["mod_spawn_count"],
        "spawn_ego_speed_err": abs(uo["mod_ego_speed"] - ao["mod_ego_speed"]),
        "idm_active_set_match": set(u_ags.keys()) == set(a_ags.keys()),
        "idm_agents_pos_err_m": _stats(ag_pos_errs),
        "idm_agents_prog_err_m": _stats(ag_prog_errs),
        "idm_agents_vel_err_mps": _stats(ag_vel_errs),
        "mobil_planner_pos_err_m": _stats(pl_pos_errs),
        "mobil_planner_hdg_err_rad": _stats(pl_hdg_errs),
        "mobil_planner_vel_err_mps": _stats(pl_vel_errs),
        "goal_reached_agreement_rate": goal_agree,
        "scores_upstream": uo["scores"],
        "scores_algo_exact": ao["scores"],
        "scores_max_diff": max(abs(uo["scores"][k] - ao["scores"][k]) for k in uo["scores"]),
    }


def _build_arg_parser(
    *,
    default_ip_base: Optional[str],
    default_np_base: Optional[str],
    default_np_src: str,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None)
    parser.add_argument("--tmp-dir", type=str, default=None)
    parser.add_argument(
        "--interplan-baseline",
        type=str,
        default=default_ip_base,
        help="Path to unmodified upstream interPlan checkout (or set INTERPLAN_BASELINE_ROOT).",
    )
    parser.add_argument(
        "--nuplan-baseline",
        type=str,
        default=default_np_base,
        help="Path to unmodified upstream nuplan-devkit checkout (or set NUPLAN_BASELINE_ROOT).",
    )
    parser.add_argument(
        "--nuplan-devkitx-src",
        type=str,
        default=default_np_src,
        help="Path to nuplan-devkitX src/ directory (or set NUPLAN_DEVKITX_SRC).",
    )
    parser.add_argument(
        "--trackio",
        action="store_true",
        default=False,
        help="Opt-in local-only Trackio evaluation summary logging (default: off).",
    )
    parser.add_argument(
        "--trackio-dir",
        type=str,
        default=None,
        help="Local directory for Trackio SQLite storage.",
    )
    parser.add_argument(
        "--trackio-project",
        type=str,
        default="interplanx-eval",
        help="Local Trackio project name (default: interplanx-eval).",
    )
    parser.add_argument(
        "--trackio-run-name",
        type=str,
        default=None,
        help="Optional local Trackio run name.",
    )
    return parser


def _log_report_to_trackio(
    report: Dict[str, Any],
    *,
    enabled: bool,
    trackio_dir: Optional[str] = None,
    trackio_project: str = "interplanx-eval",
    trackio_run_name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if not enabled:
        return None
    from interplan.tracking import log_eval_summary_trackio

    return log_eval_summary_trackio(
        report,
        enabled=True,
        project=trackio_project,
        run_name=trackio_run_name,
        trackio_dir=trackio_dir,
        config=config,
    )


def main(argv: Optional[List[str]] = None) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parent_root = repo_root.parent
    default_ip_base = os.environ.get("INTERPLAN_BASELINE_ROOT") or (
        str(parent_root / "interPlan-baseline") if (parent_root / "interPlan-baseline").is_dir() else None
    )
    default_np_base = os.environ.get("NUPLAN_BASELINE_ROOT") or (
        str(parent_root / "nuplan-devkit") if (parent_root / "nuplan-devkit").is_dir() else None
    )
    default_np_src = os.environ.get("NUPLAN_DEVKITX_SRC")
    if not default_np_src:
        sibling_src = parent_root / "nuplan-devkitX" / "src"
        if sibling_src.is_dir():
            default_np_src = str(sibling_src)
        else:
            import nuplan as _np_pkg

            default_np_src = str(Path(_np_pkg.__file__).resolve().parents[1])

    parser = _build_arg_parser(
        default_ip_base=default_ip_base,
        default_np_base=default_np_base,
        default_np_src=default_np_src,
    )
    args = parser.parse_args(argv)

    if args.worker is not None:
        assert args.tmp_dir is not None
        res = _run_worker(
            mode=args.worker,
            tmp_dir=args.tmp_dir,
            interplan_baseline=args.interplan_baseline if args.worker == "upstream" else None,
            nuplan_baseline=args.nuplan_baseline if args.worker == "upstream" else None,
            nuplan_devkitx_src=args.nuplan_devkitx_src,
        )
        print("__BENCH_JSON__" + json.dumps(res))
        return

    if not args.interplan_baseline or not Path(args.interplan_baseline).is_dir():
        raise SystemExit(
            "Upstream interPlan path not found. Pass --interplan-baseline or set INTERPLAN_BASELINE_ROOT."
        )
    if not args.nuplan_baseline or not Path(args.nuplan_baseline).is_dir():
        raise SystemExit(
            "Upstream nuplan-devkit path not found. Pass --nuplan-baseline or set NUPLAN_BASELINE_ROOT."
        )

    with tempfile.TemporaryDirectory(prefix="interplan_bench_") as tmp_dir:
        results: Dict[str, Any] = {}
        for mode in ("upstream", "algo_exact", "math_exact"):
            cmd = [
                sys.executable,
                __file__,
                "--worker",
                mode,
                "--tmp-dir",
                tmp_dir,
                "--interplan-baseline",
                args.interplan_baseline,
                "--nuplan-baseline",
                args.nuplan_baseline,
                "--nuplan-devkitx-src",
                args.nuplan_devkitx_src,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            line = [ln for ln in proc.stdout.splitlines() if ln.startswith("__BENCH_JSON__")][-1]
            results[mode] = json.loads(line[len("__BENCH_JSON__") :])

    up = results["upstream"]
    al = results["algo_exact"]
    me = results["math_exact"]
    speedups = {}
    for k in up["timings_ms"]:
        speedups[k] = {
            "upstream_ms": round(up["timings_ms"][k], 2),
            "algo_exact_ms": round(al["timings_ms"][k], 2),
            "math_exact_ms": round(me["timings_ms"][k], 2),
            "algo_speedup": round(up["timings_ms"][k] / max(al["timings_ms"][k], 1e-6), 2),
            "math_speedup": round(up["timings_ms"][k] / max(me["timings_ms"][k], 1e-6), 2),
        }

    report = {
        "speedups": speedups,
        "memory": {m: results[m]["memory"] for m in ("upstream", "algo_exact", "math_exact")},
        "algo_exact_vs_upstream": _compare_algo_vs_upstream(up, al),
        "math_exact_vs_oracle": _audit_math_exact_vs_oracle(),
        "provenance": {
            m: {
                "interplan_file": results[m]["outputs"]["interplan_file"],
                "nuplan_file": results[m]["outputs"]["nuplan_file"],
            }
            for m in ("upstream", "algo_exact", "math_exact")
        },
    }
    print(json.dumps(report, indent=2))
    if args.trackio:
        _log_report_to_trackio(
            report,
            enabled=True,
            trackio_dir=args.trackio_dir,
            trackio_project=args.trackio_project,
            trackio_run_name=args.trackio_run_name,
            config={
                "benchmark": "bench_interplan",
                "interplan_baseline": args.interplan_baseline,
                "nuplan_baseline": args.nuplan_baseline,
                "nuplan_devkitx_src": args.nuplan_devkitx_src,
            },
        )


if __name__ == "__main__":
    main()
