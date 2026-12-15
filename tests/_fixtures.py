"""Shared synthetic NuPlanMap, SQLite DB, and scenario fixtures for interPlanX tests & benchmarks."""

from __future__ import annotations

import math
import os
import sqlite3
from typing import Callable, List, Tuple

import geopandas as gpd
import numpy as np
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.maps_datatypes import StopLineType
from nuplan.common.maps.nuplan_map.nuplan_map import NuPlanMap
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from shapely.geometry import LineString, Polygon

from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import (
    AgentBehavior,
    ModifiedAgent,
    ModifiedSceneObjectMetadata,
)


def build_connected_nuplan_map(
    n_roadblocks: int = 8,
    n_lanes: int = 4,
    rb_len: float = 55.0,
    conn_len: float = 18.0,
) -> Tuple[NuPlanMap, List[str], List[List[str]], List[List[str]], Tuple[float, float, float, Callable[[float, int], float]]]:
    """Build a realistic connected multi-roadblock, multi-lane NuPlanMap."""
    x_origin = 664000.0
    y_origin = 3997200.0
    lane_w = 3.7

    lane_rows = []
    bl_rows = []
    bnd_rows = []
    rb_rows = []
    lc_rows = []
    lc_poly_rows = []
    rbc_rows = []
    inter_rows = []
    stop_rows = []
    cw_rows = []

    lane_ids_by_rb: List[List[str]] = []
    rb_ids: List[str] = []
    rbc_ids: List[str] = []
    lc_ids_by_conn: List[List[str]] = []

    def y_curve(x: float, lane_i: int) -> float:
        y_base = y_origin + (n_lanes - 1 - lane_i) * lane_w
        return y_base + 0.35 * math.sin((x - x_origin) * 0.012)

    cur_x = x_origin
    bl_counter = 10000
    bnd_counter = 20000

    for rb_i in range(n_roadblocks):
        rb_fid = str(5000 + rb_i)
        rb_ids.append(rb_fid)
        x0 = cur_x
        x1 = cur_x + rb_len
        xs = np.linspace(x0, x1, 14)
        lanes_here: List[str] = []
        for li in range(n_lanes):
            lfid = str(1000 + rb_i * 10 + li)
            lanes_here.append(lfid)
            ys = np.array([y_curve(float(x), li) for x in xs])
            ls = LineString(np.column_stack([xs, ys]))
            poly = ls.buffer(lane_w / 2.0, cap_style=2)
            lbnd = str(bnd_counter)
            bnd_counter += 1
            rbnd = str(bnd_counter)
            bnd_counter += 1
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
            bl_fid = str(bl_counter)
            bl_counter += 1
            bl_rows.append({"fid": bl_fid, "lane_fid": float(int(lfid)), "lane_connector_fid": np.nan, "geometry": ls})

        lane_ids_by_rb.append(lanes_here)
        mid_ys = np.array([y_curve(float(x), (n_lanes - 1) / 2.0) for x in xs])
        rb_poly = LineString(np.column_stack([xs, mid_ys])).buffer(n_lanes * lane_w / 2.0 + 0.5, cap_style=2)
        rb_rows.append({"fid": rb_fid, "geometry": rb_poly})

        if rb_i < n_roadblocks - 1:
            rbc_fid = str(6000 + rb_i)
            rbc_ids.append(rbc_fid)
            inter_fid = str(9000 + rb_i)
            cx0 = x1
            cx1 = x1 + conn_len
            cxs = np.linspace(cx0, cx1, 8)
            mid_cys = np.array([y_curve(float(x), (n_lanes - 1) / 2.0) for x in cxs])
            c_poly = LineString(np.column_stack([cxs, mid_cys])).buffer(n_lanes * lane_w / 2.0 + 0.5, cap_style=2)
            inter_rows.append({"fid": inter_fid, "geometry": c_poly})
            rbc_rows.append(
                {
                    "fid": rbc_fid,
                    "from_lane_group_fid": int(rb_fid),
                    "to_lane_group_fid": 5000 + rb_i + 1,
                    "intersection_fid": int(inter_fid),
                    "geometry": c_poly,
                }
            )
            stop_fid = str(8000 + rb_i)
            y_lo = y_curve(cx0, n_lanes - 1) - lane_w / 2.0
            y_hi = y_curve(cx0, 0) + lane_w / 2.0
            stop_poly = Polygon([(cx0 - 1.5, y_lo), (cx0 + 0.5, y_lo), (cx0 + 0.5, y_hi), (cx0 - 1.5, y_hi)])
            stop_rows.append({"fid": stop_fid, "stop_polygon_type_fid": StopLineType.TRAFFIC_LIGHT.value, "geometry": stop_poly})
            cw_rows.append(
                {
                    "fid": str(8500 + rb_i),
                    "geometry": Polygon([(cx0 + 0.5, y_lo - 1.0), (cx0 + 3.5, y_lo - 1.0), (cx0 + 3.5, y_hi + 1.0), (cx0 + 0.5, y_hi + 1.0)]),
                }
            )

            lcs_here: List[str] = []
            for li in range(n_lanes):
                lcfid = str(3000 + rb_i * 10 + li)
                lcs_here.append(lcfid)
                cys = np.array([y_curve(float(x), li) for x in cxs])
                cls = LineString(np.column_stack([cxs, cys]))
                lc_p = cls.buffer(lane_w / 2.0, cap_style=2)
                lc_rows.append(
                    {
                        "fid": lcfid,
                        "lane_connector_fid": int(lcfid),
                        "lane_group_connector_fid": int(rbc_fid),
                        "exit_lane_fid": 1000 + rb_i * 10 + li,
                        "entry_lane_fid": 1000 + (rb_i + 1) * 10 + li,
                        "traffic_light_stop_line_fids": stop_fid,
                        "speed_limit_mps": 13.5,
                        "geometry": cls,
                    }
                )
                lc_poly_rows.append({"fid": lcfid, "lane_connector_fid": int(lcfid), "geometry": lc_p})
                bl_fid = str(bl_counter)
                bl_counter += 1
                bl_rows.append({"fid": bl_fid, "lane_fid": np.nan, "lane_connector_fid": float(int(lcfid)), "geometry": cls})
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
    route_rb_ids: List[str] = []
    for i in range(n_roadblocks):
        route_rb_ids.append(rb_ids[i])
        if i < len(rbc_ids):
            route_rb_ids.append(rbc_ids[i])
    return nmap, route_rb_ids, lane_ids_by_rb, lc_ids_by_conn, (x_origin, y_origin, lane_w, y_curve)


def make_ego(x: float, y: float, h: float, vx: float, t_us: int, vp) -> EgoState:
    return EgoState.build_from_center(
        center=StateSE2(x, y, h),
        center_velocity_2d=StateVector2D(vx, 0.0),
        center_acceleration_2d=StateVector2D(0.0, 0.0),
        tire_steering_angle=0.0,
        time_point=TimePoint(t_us),
        vehicle_parameters=vp,
    )


def make_modified_agents(
    n_agents: int,
    x_start: float,
    y_curve: Callable[[float, int], float],
    n_lanes: int,
    t_us: int,
    seed: int = 42,
    include_stopped: bool = False,
) -> List[ModifiedAgent]:
    rng = np.random.default_rng(seed)
    agents: List[ModifiedAgent] = []
    for i in range(n_agents):
        li = i % n_lanes
        ax = x_start + 18.0 + (i // n_lanes) * 14.0 + float(rng.uniform(-2.0, 2.0))
        ay = y_curve(ax, li)
        ay_next = y_curve(ax + 0.5, li)
        heading = math.atan2(ay_next - ay, 0.5)
        is_stopped = include_stopped and (i == 1)
        speed = 0.0 if is_stopped else float(rng.uniform(4.0, 11.0))
        vx = speed * math.cos(heading)
        vy = speed * math.sin(heading)
        behavior = AgentBehavior.STOPPED if is_stopped else AgentBehavior.DEFAULT
        box = OrientedBox(StateSE2(ax, ay, heading), length=4.5, width=2.0, height=1.5)
        meta = ModifiedSceneObjectMetadata(
            timestamp_us=t_us,
            token=f"m_tok_{i}",
            track_id=i + 1,
            track_token=f"m_trk_{i}",
            category_name="vehicle",
            behavior=behavior,
        )
        agents.append(
            ModifiedAgent(
                tracked_object_type=TrackedObjectType.VEHICLE,
                oriented_box=box,
                velocity=StateVector2D(vx, vy),
                metadata=meta,
                behavior=behavior,
            )
        )
    return agents


def build_synthetic_db(db_path: str, ego_states: List[EgoState], init_agents: List[Agent]) -> List[str]:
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
    for i, ag in enumerate(init_agents):
        ttok = (i + 1).to_bytes(16, "big")
        cur.execute("INSERT INTO track VALUES (?, ?, ?, ?, ?)", (ttok, cat_veh, ag.box.width, ag.box.length, ag.box.height))
    lp_hexes: List[str] = []
    for f, ego in enumerate(ego_states[:20]):
        lptok = (f + 1).to_bytes(16, "big")
        eptok = (f + 10000).to_bytes(16, "big")
        lp_hexes.append(lptok.hex())
        h = ego.center.heading
        cur.execute(
            "INSERT INTO ego_pose VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0,0,0,0,0,0)",
            (
                eptok,
                ego.time_us,
                ego.center.x,
                ego.center.y,
                0.0,
                math.cos(h / 2.0),
                0.0,
                0.0,
                math.sin(h / 2.0),
                ego.dynamic_car_state.rear_axle_velocity_2d.x,
                ego.dynamic_car_state.rear_axle_velocity_2d.y,
                0.0,
            ),
        )
        cur.execute("INSERT INTO lidar_pc VALUES (?,NULL,NULL,?,NULL,NULL,'',?)", (lptok, eptok, ego.time_us))
        for i, ag in enumerate(init_agents):
            btok = ((f << 16) | (i + 1)).to_bytes(16, "big")
            ttok = (i + 1).to_bytes(16, "big")
            cur.execute(
                "INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    btok,
                    lptok,
                    ttok,
                    None,
                    None,
                    ag.center.x + ag.velocity.x * (f * 0.1),
                    ag.center.y + ag.velocity.y * (f * 0.1),
                    0.0,
                    1.0,
                    ag.box.width,
                    ag.box.length,
                    ag.box.height,
                    ag.velocity.x,
                    ag.velocity.y,
                    0.0,
                    ag.center.heading,
                    1.0,
                ),
            )
    conn.commit()
    conn.close()
    return lp_hexes


class SyntheticScenario:
    """Minimal NuPlanScenario-compatible wrapper for testing & benchmarking interPlan modules."""

    def __init__(
        self,
        nmap: NuPlanMap,
        route_rb_ids: List[str],
        ego_states: List[EgoState],
        tracked_objects: TrackedObjects,
        goal: StateSE2,
        scenario_type: str = "overtake_parked_vehicle",
    ):
        self.map_api = nmap
        self._route_rb_ids = route_rb_ids
        self._ego_states = ego_states
        self._tracked_objects = tracked_objects
        self._goal = goal
        self.scenario_name = "synthetic_interplan_001"
        self.scenario_type = scenario_type
        self.log_name = "synthetic_log"
        self.database_interval = 0.1
        self.modified_expert_trajectory = [(e.center.x, e.center.y) for e in ego_states]

    @property
    def initial_ego_state(self) -> EgoState:
        return self._ego_states[0]

    @property
    def initial_tracked_objects(self) -> DetectionsTracks:
        return DetectionsTracks(self._tracked_objects)

    @property
    def ego_vehicle_parameters(self):
        return self._ego_states[0].car_footprint.vehicle_parameters

    def get_mission_goal(self) -> StateSE2:
        return self._goal

    def get_route_roadblock_ids(self) -> List[str]:
        return list(self._route_rb_ids)

    def get_number_of_iterations(self) -> int:
        return len(self._ego_states)

    def get_ego_state_at_iteration(self, iteration: int) -> EgoState:
        return self._ego_states[min(iteration, len(self._ego_states) - 1)]

    def get_tracked_objects_at_iteration(self, iteration: int) -> DetectionsTracks:
        return DetectionsTracks(self._tracked_objects)

    def get_traffic_light_status_at_iteration(self, iteration: int):
        return []

    def get_expert_ego_trajectory(self):
        return list(self._ego_states)
