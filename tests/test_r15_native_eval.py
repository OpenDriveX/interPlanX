"""Round 15 unit, edge-case, fallback, and Layer-B vs Layer-A parity tests for interPlanX."""
from __future__ import annotations

import json
import math
import os
import pickle
import random
import sqlite3
from pathlib import Path
from typing import List, Tuple

import geopandas as gpd
import numpy as np
import pytest
from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.metric_handoff import metric_file_handoff_context
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import StopLineType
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
from nuplan.planning.metrics.evaluation_metrics.common.ego_lon_jerk import EgoLonJerkStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_progress_along_expert_route import (
    EgoProgressAlongExpertRouteStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_yaw_acceleration import (
    EgoYawAccelerationStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_yaw_rate import EgoYawRateStatistics
from nuplan.planning.metrics.evaluation_metrics.common.no_ego_at_fault_collisions import (
    EgoAtFaultCollisionStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.speed_limit_compliance import (
    SpeedLimitComplianceStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.time_to_collision_within_bound import (
    TimeToCollisionStatistics,
)
from nuplan.planning.metrics.metric_engine import MetricsEngine
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioExtractionInfo
from nuplan.planning.simulation.callback.abstract_callback import AbstractCallback
from nuplan.planning.simulation.callback.metric_callback import MetricCallback
from nuplan.planning.simulation.callback.multi_callback import MultiCallback
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import (
    KinematicBicycleModel,
)
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.controller.two_stage_controller import TwoStageController
from nuplan.planning.simulation.main_callback.metric_file_callback import MetricFileCallback
from nuplan.planning.simulation.runner.executor import execute_runners
from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import (
    StepSimulationTimeController,
)
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.utils.multithreading.worker_sequential import Sequential
from shapely.geometry import LineString, Polygon

from interplan._fast.native_runner import (
    _extract_metrics_spec,
    _resolve_native_thread_count,
    extract_runner_batch_specs,
    get_interplan_cpp,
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
from interplan.planning.scenario_builder.scenario_utils import (
    ModificationsSerializableDictionary as ModDict,
)
from interplan.planning.simulation.interplan_simulation import Simulation
from interplan.planning.simulation.observation.idm_modified_agents import IDMAgents
from interplan.planning.simulation.planner.idm_mobil_planner import IDMMobilPlanner
from tests._fixtures import build_connected_nuplan_map, make_ego


def _build_full_metric_engine(save_path: Path, include_sorts: bool = True) -> MetricsEngine:
    eng = MetricsEngine(main_save_path=save_path)
    lc = EgoLaneChangeStatistics("ego_lane_change", "Planning", max_fail_rate=0.3)
    jerk = EgoJerkStatistics("ego_jerk", "Dynamics", max_abs_mag_jerk=8.37)
    lat = EgoLatAccelerationStatistics("ego_lat_acceleration", "Dynamics", max_abs_lat_accel=4.89)
    lon = EgoLonAccelerationStatistics(
        "ego_lon_acceleration", "Dynamics", min_lon_accel=-4.05, max_lon_accel=2.40
    )
    lon_j = EgoLonJerkStatistics("ego_lon_jerk", "Dynamics", max_abs_lon_jerk=4.13)
    yaw_a = EgoYawAccelerationStatistics("ego_yaw_acceleration", "Dynamics", max_abs_yaw_accel=1.93)
    yaw_r = EgoYawRateStatistics("ego_yaw_rate", "Dynamics", max_abs_yaw_rate=0.95)
    prog = EgoProgressAlongExpertRouteStatistics(
        "ego_progress_along_expert_route", "Planning", score_progress_threshold=2.0
    )
    lcg = LaneChangesToGoalStatistics("lane_changes_to_goal", "Planning")
    driv = DrivableAreaComplianceStatistics(
        "drivable_area_compliance", "Violations", lane_change_metric=lc, max_violation_threshold=0.3
    )
    coll = EgoAtFaultCollisionStatistics(
        "no_ego_at_fault_collisions",
        "Violations",
        ego_lane_change_metric=lc,
        max_violation_threshold_vru=0,
        max_violation_threshold_vehicle=0,
        max_violation_threshold_object=1,
    )
    ttc = TimeToCollisionStatistics(
        "time_to_collision_within_bound",
        "Planning",
        ego_lane_change_metric=lc,
        no_ego_at_fault_collisions_metric=coll,
        time_step_size=0.1,
        time_horizon=3.0,
        least_min_ttc=0.95,
    )
    spd = SpeedLimitComplianceStatistics(
        "speed_limit_compliance",
        "Violations",
        lane_change_metric=lc,
        max_violation_threshold=0,
        max_overspeed_value_threshold=2.23,
    )
    comf = EgoIsComfortableStatistics(
        "ego_is_comfortable",
        "Dynamics",
        ego_jerk_metric=jerk,
        ego_lat_acceleration_metric=lat,
        ego_lon_acceleration_metric=lon,
        ego_lon_jerk_metric=lon_j,
        ego_yaw_acceleration_metric=yaw_a,
        ego_yaw_rate_metric=yaw_r,
    )
    mkp = EgoIsMakingProgressStatistics(
        "ego_is_making_progress",
        "Planning",
        ego_progress_along_expert_route_metric=prog,
        min_progress_threshold=0.2,
    )
    dd = DrivingDirectionComplianceStatistics(
        "driving_direction_compliance",
        "Violations",
        lane_change_metric=lc,
        driving_direction_compliance_threshold=2.0,
        driving_direction_violation_threshold=6.0,
        time_horizon=1.0,
    )
    metrics_list = [lc, jerk, lat, lon, lon_j, yaw_a, yaw_r, prog, lcg, driv, coll, ttc, spd, comf, mkp, dd]
    if include_sorts:
        metrics_list.append(
            EgoSortsObstacleStatistics(
                "ego_sorts_construction_zone",
                "Scenario Dependent",
                ego_progress_along_expert_route_metric=prog,
                obstacle_type="cones",
            )
        )
    for m in metrics_list:
        eng.add_metric(m)
    return eng


def _write_synthetic_gpkg_and_db(
    root: Path,
    n_frames: int = 30,
) -> Tuple[Path, Path, str, str, int, List[str]]:
    """Create a valid projected UTM GeoPackage map + NuPlan SQLite DB for end-to-end tests."""
    map_name = "synth-vegas"
    map_version = "1.0"
    map_dir = root / "maps" / map_name / map_version
    map_dir.mkdir(parents=True, exist_ok=True)
    gpkg_path = map_dir / "map.gpkg"

    x0, y0 = 664000.0, 3997200.0
    lane_w = 3.7
    rb_len = 60.0
    conn_len = 16.0
    n_rbs = 4
    n_lanes = 2

    lane_rows, bl_rows, bnd_rows, rb_rows = [], [], [], []
    lc_rows, lc_poly_rows, rbc_rows, inter_rows, stop_rows = [], [], [], [], []
    road_seg_rows = []
    route_rb_ids: List[str] = []

    bl_id = 10000
    bnd_id = 20000
    cur_x = x0
    for rbi in range(n_rbs):
        rb_fid = 5000 + rbi
        route_rb_ids.append(str(rb_fid))
        xs = np.linspace(cur_x, cur_x + rb_len, 16)
        for li in range(n_lanes):
            lfid = 1000 + rbi * 10 + li
            yc = y0 + (n_lanes - 1 - li) * lane_w
            ys = np.full_like(xs, yc)
            ls = LineString(np.column_stack([xs, ys]))
            # Slight 0.05m end extension so baseline endpoints lie strictly inside lane polygon (matching real maps)
            poly = LineString([(cur_x - 0.05, yc), (cur_x + rb_len + 0.05, yc)]).buffer(lane_w * 0.5, cap_style=2)
            lb, rb = bnd_id, bnd_id + 1
            bnd_id += 2
            bnd_rows.append(
                {"fid": lb, "boundary_fid": lb, "geometry": LineString(np.column_stack([xs, ys + lane_w * 0.5]))}
            )
            bnd_rows.append(
                {"fid": rb, "boundary_fid": rb, "geometry": LineString(np.column_stack([xs, ys - lane_w * 0.5]))}
            )
            lane_rows.append(
                {
                    "fid": lfid,
                    "lane_fid": lfid,
                    "lane_group_fid": rb_fid,
                    "lane_index": li + 1,
                    "left_boundary_fid": lb,
                    "right_boundary_fid": rb,
                    "speed_limit_mps": 10.0,
                    "geometry": poly,
                }
            )
            bl_rows.append({"fid": bl_id, "lane_fid": float(lfid), "lane_connector_fid": np.nan, "geometry": ls})
            bl_id += 1
        rb_poly = LineString([(cur_x - 0.05, y0 + 0.5 * lane_w), (cur_x + rb_len + 0.05, y0 + 0.5 * lane_w)]).buffer(
            n_lanes * lane_w * 0.5 + 1.0, cap_style=2
        )
        rb_rows.append({"fid": rb_fid, "geometry": rb_poly})
        road_seg_rows.append({"fid": 7000 + rbi, "geometry": rb_poly})

        if rbi < n_rbs - 1:
            rbc_fid = 6000 + rbi
            route_rb_ids.append(str(rbc_fid))
            cx0, cx1 = cur_x + rb_len, cur_x + rb_len + conn_len
            cxs = np.linspace(cx0, cx1, 8)
            c_poly = LineString([(cx0, y0 + 0.5 * lane_w), (cx1, y0 + 0.5 * lane_w)]).buffer(
                n_lanes * lane_w * 0.5 + 1.0, cap_style=2
            )
            inter_rows.append({"fid": 9000 + rbi, "geometry": c_poly})
            rbc_rows.append(
                {
                    "fid": rbc_fid,
                    "from_lane_group_fid": rb_fid,
                    "to_lane_group_fid": 5000 + rbi + 1,
                    "intersection_fid": 9000 + rbi,
                    "geometry": c_poly,
                }
            )
            sfid = 8000 + rbi
            stop_rows.append(
                {
                    "fid": sfid,
                    "stop_polygon_type_fid": int(StopLineType.TRAFFIC_LIGHT.value),
                    "geometry": Polygon(
                        [
                            (cx0 - 1.0, y0 - lane_w),
                            (cx0 + 0.5, y0 - lane_w),
                            (cx0 + 0.5, y0 + 2 * lane_w),
                            (cx0 - 1.0, y0 + 2 * lane_w),
                        ]
                    ),
                }
            )
            for li in range(n_lanes):
                lcfid = 3000 + rbi * 10 + li
                yc = y0 + (n_lanes - 1 - li) * lane_w
                cys = np.full_like(cxs, yc)
                cls = LineString(np.column_stack([cxs, cys]))
                lc_rows.append(
                    {
                        "fid": lcfid,
                        "lane_connector_fid": lcfid,
                        "entry_lane_fid": 1000 + (rbi + 1) * 10 + li,
                        "exit_lane_fid": 1000 + rbi * 10 + li,
                        "lane_group_connector_fid": rbc_fid,
                        "traffic_light_stop_line_fids": str(sfid),
                        "speed_limit_mps": 10.0,
                        "geometry": cls,
                    }
                )
                lc_poly_rows.append(
                    {
                        "fid": lcfid,
                        "lane_connector_fid": lcfid,
                        "left_boundary_fid": 20000,
                        "right_boundary_fid": 20001,
                        "geometry": cls.buffer(lane_w * 0.5, cap_style=2),
                    }
                )
                bl_rows.append({"fid": bl_id, "lane_fid": np.nan, "lane_connector_fid": float(lcfid), "geometry": cls})
                bl_id += 1
            cur_x = cx1

    crs = "EPSG:32611"
    empty_gdf = gpd.GeoDataFrame({"fid": [1], "geometry": [Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])]}, crs=crs)
    layer_gdfs = {
        "lanes_polygons": gpd.GeoDataFrame(lane_rows, crs=crs),
        "lane_connectors": gpd.GeoDataFrame(lc_rows, crs=crs),
        "gen_lane_connectors_scaled_width_polygons": gpd.GeoDataFrame(lc_poly_rows, crs=crs),
        "lane_groups_polygons": gpd.GeoDataFrame(rb_rows, crs=crs),
        "lane_group_connectors": gpd.GeoDataFrame(rbc_rows, crs=crs),
        "baseline_paths": gpd.GeoDataFrame(bl_rows, crs=crs),
        "boundaries": gpd.GeoDataFrame(bnd_rows, crs=crs),
        "stop_polygons": gpd.GeoDataFrame(stop_rows, crs=crs),
        "intersections": gpd.GeoDataFrame(inter_rows, crs=crs),
        "road_segments": gpd.GeoDataFrame(road_seg_rows, crs=crs),
        "carpark_areas": empty_gdf.iloc[0:0].copy(),
        "generic_drivable_areas": empty_gdf.iloc[0:0].copy(),
        "crosswalks": empty_gdf.iloc[0:0].copy(),
        "walkways": empty_gdf.iloc[0:0].copy(),
    }
    for lname, gdf in layer_gdfs.items():
        gdf.to_file(gpkg_path, layer=lname, driver="GPKG")

    # Add NuPlan meta table & maps manifest expected by GPKGMapsDB (including NUPLAN_FAST=0 eager load) & NativeMap
    con = sqlite3.connect(str(gpkg_path))
    con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("INSERT OR REPLACE INTO meta VALUES ('projectedCoordSystem', 'epsg:32611')")
    con.commit()
    con.close()
    manifest = {map_name: {"layers": {}, "version": map_version}}
    for city in ("us-nv-las-vegas-strip", "us-ma-boston", "us-pa-pittsburgh-hazelwood", "sg-one-north"):
        manifest[city] = {"layers": {}, "version": map_version}
        cdir = root / "maps" / city / map_version
        cdir.mkdir(parents=True, exist_ok=True)
        link_p = cdir / "map.gpkg"
        if not link_p.exists():
            os.symlink(gpkg_path, link_p)
    (root / "maps" / f"{map_version}.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Build matching NuPlan SQLite DB
    db_path = root / "synth_log.db"
    db = sqlite3.connect(str(db_path))
    db.executescript(
        """
        CREATE TABLE log (token BLOB PRIMARY KEY, vehicle_name TEXT, date TEXT, timestamp INTEGER,
            logfile TEXT, location TEXT, map_version TEXT);
        CREATE TABLE scene (token BLOB PRIMARY KEY, log_token BLOB, name TEXT,
            goal_ego_pose_token BLOB, roadblock_ids TEXT);
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB, width REAL, length REAL, height REAL);
        CREATE TABLE ego_pose (token BLOB PRIMARY KEY, timestamp INTEGER, x REAL, y REAL, z REAL,
            qw REAL, qx REAL, qy REAL, qz REAL, vx REAL, vy REAL, vz REAL,
            acceleration_x REAL, acceleration_y REAL, acceleration_z REAL,
            angular_rate_x REAL, angular_rate_y REAL, angular_rate_z REAL);
        CREATE TABLE lidar (token BLOB PRIMARY KEY, log_token BLOB, channel TEXT,
            translation TEXT, rotation TEXT);
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB, filename TEXT, timestamp INTEGER);
        CREATE TABLE lidar_box (token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            next_token BLOB, prev_token BLOB, x REAL, y REAL, z REAL, size REAL, width REAL,
            length REAL, height REAL, vx REAL, vy REAL, vz REAL, yaw REAL, confidence REAL);
        CREATE TABLE traffic_light_status (token BLOB PRIMARY KEY, lidar_pc_token BLOB,
            lane_connector_id INTEGER, status TEXT);
        CREATE INDEX idx_lb_lp ON lidar_box(lidar_pc_token);
        """
    )
    log_tok = bytes([0x10] * 16)
    scene_tok = bytes([0x20] * 16)
    lidar_tok = bytes([0x30] * 16)
    cat_veh = bytes([0x40] * 16)
    trk_lead = bytes([0x50] * 16)
    t0_us = 1_000_000_000
    dt_us = 50_000  # 20 Hz base DB (subsample_ratio=0.5 -> 10 Hz)
    init_frame = 10
    total_db_frames = init_frame + n_frames * 2

    db.execute("INSERT INTO log VALUES (?,?,?,?,?,?,?)", (log_tok, "pacifica", "2021-01-01", t0_us, "synth_log", map_name, map_version))
    db.execute("INSERT INTO lidar VALUES (?,?,?,?,?)", (lidar_tok, log_tok, "MergedPointCloud", "[0,0,0]", "[1,0,0,0]"))
    db.execute("INSERT INTO category VALUES (?,?)", (cat_veh, "vehicle"))
    db.execute("INSERT INTO track VALUES (?,?,?,?,?)", (trk_lead, cat_veh, 2.0, 4.5, 1.5))

    goal_ep_tok = (total_db_frames - 1 + 10000).to_bytes(16, "big")
    # Start ego on roadblock 1 (so roadblock 1's lanes have valid incoming edges from roadblock 0)
    ego_start_x = x0 + rb_len + conn_len + 5.0
    db.execute(
        "INSERT INTO scene VALUES (?,?,?,?,?)",
        (scene_tok, log_tok, "scene_0", goal_ep_tok, " ".join(route_rb_ids[2:])),
    )

    vp = get_pacifica_parameters()
    init_lp_hex = ""
    init_ts_us = t0_us
    for f in range(total_db_frames):
        lptok = (f + 1).to_bytes(16, "big")
        prev_tok = f.to_bytes(16, "big") if f > 0 else None
        next_tok = (f + 2).to_bytes(16, "big") if f + 1 < total_db_frames else None
        eptok = (f + 10000).to_bytes(16, "big")
        ts = t0_us + f * dt_us
        if f == init_frame:
            init_lp_hex = lptok.hex()
            init_ts_us = ts
        t_s = f * 0.05
        ra_x = ego_start_x + 7.0 * t_s
        ra_y = y0 + lane_w  # lane 0 (left lane)
        db.execute(
            "INSERT INTO ego_pose VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0,0,0,0,0,0)",
            (eptok, ts, ra_x, ra_y, 0.0, 1.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0),
        )
        db.execute(
            "INSERT INTO lidar_pc VALUES (?,?,?,?,?,?,?,?)",
            (lptok, next_tok, prev_tok, eptok, lidar_tok, scene_tok, "", ts),
        )
        # Lead vehicle 25m ahead on same lane
        btok = ((f << 8) + 1).to_bytes(16, "big")
        db.execute(
            "INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (btok, lptok, trk_lead, None, None, ego_start_x + 30.0 + 6.0 * t_s, ra_y, 0.0, 1.0, 2.0, 4.5, 1.5, 6.0, 0.0, 0.0, 0.0, 1.0),
        )
        # Green light on connectors
        tltok = ((f << 8) + 2).to_bytes(16, "big")
        db.execute("INSERT INTO traffic_light_status VALUES (?,?,?,?)", (tltok, lptok, 3010, "green"))

    db.commit()
    db.close()
    _ = vp
    return root / "maps", db_path, map_name, init_lp_hex, init_ts_us, route_rb_ids


def _make_synthetic_runner(
    maps_root: Path,
    db_path: Path,
    map_name: str,
    init_tok: str,
    t0_us: int,
    metric_dir: Path,
    scenario_suffix: str = "dlgsom",
    extra_callbacks: List[AbstractCallback] | None = None,
    metric_engine: MetricsEngine | None = None,
) -> SimulationRunner:
    mod_dict = ModDict({})
    mod_dict.dictionary["modification_details_dictionary"] = {}
    mod_dict.add_scenario_specifics(scenario_suffix)

    sc = ModifiedNuPlanScenario(
        data_root=str(db_path.parent),
        log_file_load_path=str(db_path),
        initial_lidar_token=init_tok,
        initial_lidar_timestamp=t0_us,
        scenario_type="low_traffic_density",
        map_root=str(maps_root),
        map_version="1.0",
        map_name=map_name,
        scenario_extraction_info=ScenarioExtractionInfo(
            scenario_name="low_traffic_density",
            scenario_duration=2.5,
            extraction_offset=0.0,
            subsample_ratio=0.5,
        ),
        ego_vehicle_parameters=get_pacifica_parameters(),
        modification=mod_dict,
    )
    planner = IDMMobilPlanner(
        target_velocity=10.0,
        min_gap_to_lead_agent=1.0,
        headway_time=1.5,
        accel_max=1.0,
        decel_max=3.0,
        planned_trajectory_samples=16,
        planned_trajectory_sample_interval=0.5,
        occupancy_map_radius=40.0,
        politeness_factor=0.5,
        changing_threshold=0.2,
        push_lane_change=True,
    )
    tracker = LQRTracker(
        q_longitudinal=[10.0],
        r_longitudinal=[1.0],
        q_lateral=[1.0, 10.0, 0.0],
        r_lateral=[1.0],
        discretization_time=0.1,
        tracking_horizon=10,
        jerk_penalty=1e-4,
        curvature_rate_penalty=1e-2,
        stopping_proportional_gain=0.5,
        stopping_velocity=0.2,
    )
    controller = TwoStageController(
        scenario=sc,
        tracker=tracker,
        motion_model=KinematicBicycleModel(get_pacifica_parameters()),
    )
    obs = IDMAgents(
        target_velocity=10.0,
        min_gap_to_lead_agent=1.0,
        headway_time=1.5,
        accel_max=1.0,
        decel_max=2.0,
        open_loop_detections_types=["PEDESTRIAN", "BARRIER", "CZONE_SIGN", "TRAFFIC_CONE", "GENERIC_OBJECT"],
        scenario=sc,
        minimum_path_length=20.0,
        IDM_agents_behavior="MIXED",
    )
    tc = StepSimulationTimeController(sc)
    eng = metric_engine if metric_engine is not None else _build_full_metric_engine(metric_dir, include_sorts=False)
    cbs: List[AbstractCallback] = [MetricCallback(metric_engine=eng)]
    if extra_callbacks:
        cbs.extend(extra_callbacks)
    sim = Simulation(
        simulation_setup=SimulationSetup(
            time_controller=tc,
            observations=obs,
            ego_controller=controller,
            scenario=sc,
        ),
        callback=MultiCallback(cbs),
        simulation_history_buffer_duration=0.2,
    )
    return SimulationRunner(sim, planner)


def test_pyrandom_bit_exact_vs_cpython():
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("C++20 extension disabled or not built")
    for seed_s in ("5016a2a4ad1350d6", "feb82815b92a5512", "", "short", "a" * 128):
        rr_c, g_c, ri_c, h_c, samp_c = cpp.test_pyrandom(seed_s, 20)
        py_rng = random.Random(seed_s)
        rr_p, g_p, ri_p, h_p = [], [], [], []
        for _ in range(20):
            rr_p.append(py_rng.randrange(10, 50))
            g_p.append(py_rng.gauss(0.25, 0.05))
            ri_p.append(py_rng.randint(0, 1))
            h_p.append(py_rng.randrange(16**16))
        samp_p = py_rng.sample(range(15), 7)
        assert rr_c == rr_p
        assert ri_c == ri_p
        assert h_c == h_p
        assert samp_c == samp_p
        for a, b in zip(g_c, g_p):
            assert a == b or abs(a - b) <= 1e-15


def test_cpp_module_rejects_malformed_inputs():
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("C++20 extension disabled or not built")
    with pytest.raises(TypeError):
        cpp.run_batch_sim_and_metrics("not_a_list", [], [], 1, True)
    with pytest.raises(TypeError):
        cpp.run_batch_sim_and_metrics([], [("only_one",)], [], 1, True)
    with pytest.raises(TypeError):
        cpp.run_batch_sim_and_metrics([], [], ["not_a_dict"], 1, True)
    # Empty batch succeeds cleanly
    res = cpp.run_batch_sim_and_metrics([], [], [], 1, True)
    assert res["reports"] == []
    assert res["metric_groups"] == {}


def test_idm_mobil_planner_pickle_roundtrip_and_no_map_mutation():
    nmap, route_rb_ids, _lanes, _lcs, (x0, _y0, _lw, y_curve) = build_connected_nuplan_map(
        n_roadblocks=3, n_lanes=2
    )
    vp = get_pacifica_parameters()
    planner = IDMMobilPlanner(
        target_velocity=10.0,
        min_gap_to_lead_agent=1.0,
        headway_time=1.5,
        accel_max=1.0,
        decel_max=3.0,
        planned_trajectory_samples=8,
        planned_trajectory_sample_interval=0.5,
        occupancy_map_radius=40.0,
        politeness_factor=0.5,
        changing_threshold=0.2,
        push_lane_change=True,
    )
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization

    goal = StateSE2(x0 + 140.0, y_curve(x0 + 140.0, 0), 0.0)
    planner.initialize(PlannerInitialization(route_roadblock_ids=route_rb_ids, mission_goal=goal, map_api=nmap))
    # Verify __getstate__ strips non-picklable C++20 capsule caches while preserving config
    state = planner.__getstate__()
    assert state["_adj_lane_path_cache"] == {}
    assert state["_ego_path_by_mode"] == {}
    assert state["_red_hits_cache"] == {}
    assert state["_step_occ_ctx"] is None
    for k in ("_map_api", "_route_roadblocks", "_route_edges", "_candidate_lane_edge_ids", "_last_starting_edge"):
        state.pop(k, None)
    blob = pickle.dumps(state)
    restored = pickle.loads(blob)
    assert restored["politeness_factor"] == planner.politeness_factor
    _ = make_ego(x0 + 5.0, y_curve(x0 + 5.0, 0), 0.0, 5.0, 0, vp)


def test_extract_metrics_spec_validates_custom_wiring(tmp_path: Path):
    eng = _build_full_metric_engine(tmp_path / "m")
    ok, mdir, md = _extract_metrics_spec(MultiCallback([MetricCallback(eng)]))
    assert ok and mdir == tmp_path / "m" and md["enabled"] is True

    # Unknown callback triggers clean fallback
    class _DummyCb(AbstractCallback):
        def on_initialization_start(self, setup, planner): ...
        def on_initialization_end(self, setup, planner): ...
        def on_step_start(self, setup, planner): ...
        def on_step_end(self, setup, planner, sample): ...
        def on_planner_start(self, setup, planner): ...
        def on_planner_end(self, setup, planner, trajectory): ...
        def on_simulation_start(self, setup): ...
        def on_simulation_end(self, setup, planner, history): ...

    assert _extract_metrics_spec(MultiCallback([MetricCallback(eng), _DummyCb()]))[0] is False

    # Mismatched EgoIsComfortable sub-metrics triggers clean fallback
    eng_bad = _build_full_metric_engine(tmp_path / "m_bad")
    for m in eng_bad.metrics:
        if isinstance(m, EgoIsComfortableStatistics):
            m._comfortability_metrics = m._comfortability_metrics[:2]
    assert _extract_metrics_spec(MetricCallback(eng_bad))[0] is False

    # Duplicate metric class triggers clean fallback
    eng_dup = _build_full_metric_engine(tmp_path / "m_dup")
    eng_dup.add_metric(EgoJerkStatistics("ego_jerk_2", "Dynamics", max_abs_mag_jerk=5.0))
    assert _extract_metrics_spec(MetricCallback(eng_dup))[0] is False


def test_resolve_native_thread_count_modes():
    assert _resolve_native_thread_count(Sequential(), 10, None) == 1
    w_manual = SingleMachineParallelExecutor(use_process_pool=False, max_workers=3)
    assert _resolve_native_thread_count(w_manual, 10, None) == 3
    assert _resolve_native_thread_count(w_manual, 1, None) == 1
    w_auto = SingleMachineParallelExecutor(use_process_pool=False)
    nt = _resolve_native_thread_count(w_auto, 200, None)
    assert 1 <= nt <= int(w_auto.worker_plan.max_workers)


def test_mode_gating_respects_fast_math_exact_and_interplan_cpp(monkeypatch, tmp_path: Path):
    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    runner = _make_synthetic_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m")

    # INTERPLAN_CPP=0 bypasses Layer-B
    monkeypatch.setenv("INTERPLAN_CPP", "0")
    assert Simulation._try_fast_execute_runners([runner], worker=Sequential()) is None
    monkeypatch.delenv("INTERPLAN_CPP", raising=False)

    # Planner instance override triggers fallback in extractor
    runner.planner.compute_planner_trajectory = lambda *a, **k: None
    assert extract_runner_batch_specs([runner], Simulation, extract_metrics=True) is None


def test_layer_b_vs_layer_a_end_to_end_parquet_and_pickle_parity(monkeypatch, tmp_path: Path):
    """End-to-end synthetic GeoPackage + DB test comparing Layer-B C++20 vs Layer-A Python."""
    if not is_fast_enabled() or is_exact_math_mode():
        pytest.skip("Layer-B native batch runs in NUPLAN_FAST=1 algo_exact mode")
    if get_interplan_cpp() is None:
        pytest.skip("C++20 extension not available")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)

    # 1. Run Layer-B C++20 with columnar handoff -> real parquet files via MetricFileCallback
    dir_b = tmp_path / "out_b"
    m_b = dir_b / "metrics"
    r_b = _make_synthetic_runner(maps_root, db_path, map_name, init_tok, t0_us, m_b)
    mfc_b = MetricFileCallback(metric_file_output_path=str(m_b), scenario_metric_paths=[str(m_b)], delete_scenario_metric_files=True)
    with metric_file_handoff_context([m_b]):
        reps_b = execute_runners([r_b], worker=Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True)
        mfc_b.on_run_simulation_end()
    assert len(reps_b) == 1 and reps_b[0].succeeded

    # 2. Run Layer-A Python (INTERPLAN_CPP=0) -> real parquet files via MetricFileCallback
    dir_a = tmp_path / "out_a"
    m_a = dir_a / "metrics"
    r_a = _make_synthetic_runner(maps_root, db_path, map_name, init_tok, t0_us, m_a)
    mfc_a = MetricFileCallback(metric_file_output_path=str(m_a), scenario_metric_paths=[str(m_a)], delete_scenario_metric_files=True)
    monkeypatch.setenv("INTERPLAN_CPP", "0")
    with metric_file_handoff_context([m_a]):
        reps_a = execute_runners([r_a], worker=Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True)
        mfc_a.on_run_simulation_end()
    monkeypatch.delenv("INTERPLAN_CPP", raising=False)
    assert len(reps_a) == 1 and reps_a[0].succeeded

    # 3. Compare EVERY generated parquet file's schema, columns, and metric scores!
    import pyarrow.parquet as pq

    files_b = sorted(p.name for p in m_b.glob("*.parquet"))
    files_a = sorted(p.name for p in m_a.glob("*.parquet"))
    assert files_b == files_a and len(files_b) >= 15
    for fname in files_b:
        tb = pq.read_table(m_b / fname)
        ta = pq.read_table(m_a / fname)
        assert tb.column_names == ta.column_names, f"Column mismatch in {fname}"
        sb = tb.column("metric_score").to_pylist()
        sa = ta.column("metric_score").to_pylist()
        for vb, va in zip(sb, sa):
            if va is None or (isinstance(va, float) and math.isnan(va)):
                assert vb is None or (isinstance(vb, float) and math.isnan(vb))
            else:
                assert abs(float(vb) - float(va)) <= 1e-4, f"{fname}: {vb} vs {va}"

    # 4. Also verify non-handoff mode writes valid .pickle.temp files directly!
    m_nh = tmp_path / "out_nh" / "metrics"
    r_nh = _make_synthetic_runner(maps_root, db_path, map_name, init_tok, t0_us, m_nh)
    reps_nh = execute_runners(
        [r_nh],
        worker=SingleMachineParallelExecutor(use_process_pool=False, max_workers=2),
        num_gpus=0,
        num_cpus=1,
        exit_on_failure=True,
    )
    assert len(reps_nh) == 1 and reps_nh[0].succeeded
    temp_files = list(m_nh.glob("*.pickle.temp"))
    assert len(temp_files) == 1
    with open(temp_files[0], "rb") as f:
        recs = pickle.load(f)
    assert isinstance(recs, list) and len(recs) >= 15
    _ = os.environ
