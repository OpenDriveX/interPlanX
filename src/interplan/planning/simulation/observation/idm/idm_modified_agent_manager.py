import math
import random
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import numpy.typing as npt
from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.exact_math import _angle_diff_exact, _dd_add, _dd_gt, _dd_mul, _dd_two_prod, _dd_two_sum
from nuplan._fast.geometry_cpp import get_fast_sim_cpp, get_fast_sim_cpp_geos
from nuplan._fast.occupancy import (
    fast_propagate_idm_agents_batch_algo,
    fast_propagate_idm_agents_batch_exact,
)
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.tracked_objects import TrackedObject, TrackedObjects
from nuplan.common.geometry.convert import absolute_to_relative_poses
from nuplan.common.geometry.transform import rotate_angle
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.abstract_map_objects import StopLine
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusType
from nuplan.common.maps.nuplan_map.lane import NuPlanLane
from nuplan.planning.metrics.utils.expert_comparisons import principal_value
from nuplan.planning.simulation.observation.idm.idm_agents_builder import get_starting_segment
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm.idm_states import IDMLeadAgentState
from nuplan.planning.simulation.observation.idm.utils import path_to_linestring
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.occupancy_map.abstract_occupancy_map import OccupancyMap
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
from shapely import lib as _shapely_lib
from shapely.geometry.base import CAP_STYLE
from shapely.ops import nearest_points

from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import (
    AgentBehavior,
    ModifiedAgent,
    ModifiedSceneObjectMetadata,
)
from interplan.planning.simulation.observation.idm.modified_idm_agent import IDMAgent
from interplan.planning.utils.agent_utils import get_agent_constant_velocity_geometry

_CONTAINS_XY = getattr(_shapely_lib, "contains_xy_scalar", None)

UniqueIDMAgents = Dict[str, IDMAgent]


class IDMAgentsBehavior(Enum):
    # Class to define behavior of the agents in the whole simulation
    DEFAULT = 1
    ASSERTIVE = 2
    CAUTIOUS = 3
    MIXED = 4


class IDMAgentManager:
    """IDM smart-agents manager with nuplan-devkitX dual-mode C++20 corridor acceleration."""

    def __init__(
        self,
        agents: UniqueIDMAgents,
        agent_occupancy: OccupancyMap,
        map_api: AbstractMap,
        IDM_agents_behavior: Union[str, IDMAgentsBehavior] = "DEFAULT",
    ):
        """
        Constructor for IDMAgentManager.
        :param agents: A dictionary pairing the agent's token to its IDM representation.
        :param agent_occupancy: An occupancy map describing the spatial relationship between agents.
        :param map_api: AbstractMap API
        """
        self.agents: UniqueIDMAgents = agents
        self.agent_occupancy = agent_occupancy
        self._map_api = map_api
        if isinstance(IDM_agents_behavior, IDMAgentsBehavior):
            self.IDM_agents_behavior = IDM_agents_behavior
        else:
            self.IDM_agents_behavior = IDMAgentsBehavior.__members__[IDM_agents_behavior.upper()]
        self._stop_lines_cache: Dict[str, List[StopLine]] = {}
        self._last_ego_lane: Optional[Any] = None
        self._lane_info_cache: Dict[str, Tuple[Any, str]] = {}
        self._seg_out_cache: Dict[str, Tuple[Tuple[Any, str, bool], ...]] = {}
        self._seg_curv_cache: Dict[str, float] = {}

    def _get_lane_poly_and_rb(self, lane: Any) -> Tuple[Any, str]:
        cached = self._lane_info_cache.get(lane.id)
        if cached is not None:
            return cached
        info = (lane.polygon, lane.get_roadblock_id())
        self._lane_info_cache[lane.id] = info
        return info

    def _resolve_ego_roadblock_fast(
        self,
        ego_state: EgoState,
        ecx: float,
        ecy: float,
        ech: float,
        exact_mode: bool,
    ) -> Optional[str]:
        """Resolve ego roadblock ID without allocating ego_state.agent."""
        last_el = self._last_ego_lane
        ec = ego_state._car_footprint._center
        if not exact_mode and last_el is not None and isinstance(last_el, NuPlanLane):
            if _CONTAINS_XY is not None:
                el_poly, el_rb = self._get_lane_poly_and_rb(last_el)
                if _CONTAINS_XY(el_poly, ecx, ecy):
                    return el_rb
            elif last_el.contains_point(ec):
                return self._get_lane_poly_and_rb(last_el)[1]

        map_api = self._map_api
        segments = map_api.get_all_map_objects(ec, SemanticMapLayer.LANE)
        if not segments:
            if not map_api.is_in_layer(ec, SemanticMapLayer.INTERSECTION):
                self._last_ego_lane = None
                return None
            segments = map_api.get_all_map_objects(ec, SemanticMapLayer.LANE_CONNECTOR)
            if not segments:
                self._last_ego_lane = None
                return None

        if len(segments) == 1:
            ego_lane = segments[0]
        else:
            best_seg = segments[0]
            best_diff = math.inf
            for seg in segments:
                bl = seg.baseline_path
                cap_fn = bl._ensure_exact_cpp_cap if exact_mode else bl._ensure_algo_cpp_cap
                ph: Optional[float] = None
                if cap_fn is not None:
                    cpp_c, cap_c = cap_fn()
                    if cpp_c is not None and cap_c is not None:
                        n_fn = getattr(
                            cpp_c,
                            "exact_polyline_index_nearest_pose_c"
                            if exact_mode
                            else "algo_polyline_index_nearest_pose_c",
                            None,
                        )
                        if n_fn is not None:
                            ph = n_fn(cap_c, ecx, ecy, float(bl._distance_for_heading_estimation))[2]
                if ph is None:
                    ph = float(bl.get_nearest_pose_from_position(ec).heading)
                diff = abs(_angle_diff_exact(ph, ech)) if exact_mode else abs(ph - ech)
                if diff < best_diff:
                    best_diff = diff
                    best_seg = seg
            ego_lane = best_seg
        self._last_ego_lane = ego_lane
        return self._get_lane_poly_and_rb(ego_lane)[1]

    def _can_skip_ego_expanded_early(
        self,
        agent: IDMAgent,
        ego_state: EgoState,
        ego_roadblock_id: Optional[str],
        exact_mode: bool,
        ecx: float,
        ecy: float,
    ) -> Tuple[bool, Optional[Tuple[Any, str, float, float, float]]]:
        """Pure-geometry early skip check (zero RNG side effects, zero ego_exp_geom alloc).

        Returns ``(skip, precomputed_agent_info)`` where ``skip=True`` proves
        ``_should_remove_ego_expanded`` would unconditionally return ``True`` for this agent
        regardless of whether its corridor intersects ``ego_expanded``.
        """
        if not agent._requires_state_update and agent._fast_state_exact == exact_mode:
            ax = agent._fast_pose_x
            ay = agent._fast_pose_y
            ah = agent._fast_pose_h
        elif not agent._is_stopped and agent._path is not None and getattr(agent._path, "_fast_enabled", False):
            p = agent._state.progress
            lo = agent._fast_path_start
            hi = agent._fast_path_end
            bp = lo if not (p > lo) else (hi if p > hi else p)
            ax, ay, ah = agent._path._fast_interp_pose(bp)
        else:
            agent_se2 = agent.to_se2()
            ax = float(agent_se2.x)
            ay = float(agent_se2.y)
            ah = float(agent_se2.heading)

        if _CONTAINS_XY is not None:
            agent_lane = None
            last = agent._fast_last_lane
            if not exact_mode and last is not None and last in agent._route:
                l_poly, l_rb = self._get_lane_poly_and_rb(last)
                if _CONTAINS_XY(l_poly, ax, ay):
                    agent_lane = last
                    agent_lane_poly, agent_lane_rb = l_poly, l_rb
            if agent_lane is None:
                for lane in agent._route:
                    l_poly, l_rb = self._get_lane_poly_and_rb(lane)
                    if _CONTAINS_XY(l_poly, ax, ay):
                        agent._fast_last_lane = lane
                        agent_lane = lane
                        agent_lane_poly, agent_lane_rb = l_poly, l_rb
                        break
                if agent_lane is None:
                    return False, None
            if _CONTAINS_XY(agent_lane_poly, ecx, ecy):
                return True, None
        else:
            try:
                agent_lane = agent._fast_get_current_lane(agent.to_se2().point)
            except StopIteration:
                return False, None
            if agent_lane.contains_point(ego_state.center.point):
                return True, None
            agent_lane_poly, agent_lane_rb = self._get_lane_poly_and_rb(agent_lane)

        if ego_roadblock_id == agent_lane_rb:
            rel_x = (ecx - ax) * math.cos(ah) + (ecy - ay) * math.sin(ah)
            if rel_x < 0.0:
                return True, None
            if self.IDM_agents_behavior == IDMAgentsBehavior.ASSERTIVE:
                return True, None
            return False, (agent_lane_poly, agent_lane_rb, ax, ay, ah)
        if self.IDM_agents_behavior == IDMAgentsBehavior.DEFAULT:
            return True, None
        return False, (agent_lane_poly, agent_lane_rb, ax, ay, ah)

    def _should_remove_ego_expanded(
        self,
        agent: IDMAgent,
        ego_state: EgoState,
        ego_roadblock_id: Optional[str],
        ego_exp_geom: Any,
        exact_mode: bool = False,
        ego_xy: Optional[Tuple[float, float]] = None,
        ego_exp_obb: Optional[Tuple[float, float, float, float, float]] = None,
        obb_hit_c: Any = None,
    ) -> bool:
        """Evaluate interPlan's exact ego_expanded interaction rule for a single intersecting agent."""
        if not agent._requires_state_update and agent._fast_state_exact == exact_mode:
            ax = agent._fast_pose_x
            ay = agent._fast_pose_y
            ah = agent._fast_pose_h
        elif not agent._is_stopped and agent._path is not None and getattr(agent._path, "_fast_enabled", False):
            p = agent._state.progress
            lo = agent._fast_path_start
            hi = agent._fast_path_end
            bp = lo if not (p > lo) else (hi if p > hi else p)
            ax, ay, ah = agent._path._fast_interp_pose(bp)
        else:
            agent_se2 = agent.to_se2()
            ax = float(agent_se2.x)
            ay = float(agent_se2.y)
            ah = float(agent_se2.heading)

        if ego_xy is not None:
            ex, ey = ego_xy
        else:
            ec = ego_state._car_footprint._center
            ex = float(ec.x)
            ey = float(ec.y)
        if _CONTAINS_XY is not None:
            agent_lane = None
            last = agent._fast_last_lane
            if not exact_mode and last is not None and last in agent._route:
                l_poly, l_rb = self._get_lane_poly_and_rb(last)
                if _CONTAINS_XY(l_poly, ax, ay):
                    agent_lane = last
                    agent_lane_poly, agent_lane_rb = l_poly, l_rb
            if agent_lane is None:
                for lane in agent._route:
                    l_poly, l_rb = self._get_lane_poly_and_rb(lane)
                    if _CONTAINS_XY(l_poly, ax, ay):
                        agent._fast_last_lane = lane
                        agent_lane = lane
                        agent_lane_poly, agent_lane_rb = l_poly, l_rb
                        break
                if agent_lane is None:
                    raise StopIteration
            if _CONTAINS_XY(agent_lane_poly, ex, ey):
                return True
        else:
            agent_se2 = agent.to_se2()
            agent_lane = agent._fast_get_current_lane(agent_se2.point)
            if agent_lane.contains_point(ego_state.center.point):
                return True
            _, agent_lane_rb = self._get_lane_poly_and_rb(agent_lane)

        if ego_roadblock_id == agent_lane_rb:
            # SE2 relative x of ego in agent frame: (ex - ax)*cos(ah) + (ey - ay)*sin(ah)
            rel_x = (ex - ax) * math.cos(ah) + (ey - ay) * math.sin(ah)
            if rel_x < 0.0:
                return True
            if self.IDM_agents_behavior == IDMAgentsBehavior.ASSERTIVE:
                return True
            if self.IDM_agents_behavior == IDMAgentsBehavior.MIXED and random.randint(0, 1):
                return True
            return False
        if self.IDM_agents_behavior == IDMAgentsBehavior.DEFAULT:
            return True
        if ego_exp_obb is not None and obb_hit_c is not None:
            return bool(
                obb_hit_c(
                    ego_exp_obb[0],
                    ego_exp_obb[1],
                    ego_exp_obb[2],
                    ego_exp_obb[3],
                    ego_exp_obb[4],
                    ax,
                    ay,
                    ah,
                    agent._fast_width,
                    agent._fast_length,
                )
            )
        if ego_exp_geom.intersects(agent.polygon):
            return True
        return False

    @staticmethod
    def _ensure_fast_path(agent: IDMAgent) -> Any:
        """Upgrade an InterpolatedPath built under NUPLAN_FAST=0 when fast mode is active."""
        path = agent._path
        if path is not None and not getattr(path, "_fast_enabled", False) and type(path) is InterpolatedPath:
            upgraded = InterpolatedPath(path._path)
            agent._path = upgraded
            agent._fast_path_start = float(upgraded.get_start_progress())
            agent._fast_path_end = float(upgraded.get_end_progress())
            agent._fast_path_version += 1
            agent._fast_proj_fp_key = None
            agent._fast_proj_fp_val = None
            agent._fast_proj_spec_key = None
            agent._fast_proj_spec_val = None
            agent._fast_path_xy_key = None
            agent._fast_path_xy_val = None
            agent._fast_path_buf_key = None
            agent._fast_path_buf_val = None
            if hasattr(agent, "_fast_path_bounds_ver"):
                agent._fast_path_bounds_ver = -1
            if hasattr(agent, "_fast_batch_cache"):
                agent._fast_batch_cache = None
            if hasattr(agent, "_fast_plan_blocked"):
                agent._fast_plan_blocked = None
            return upgraded
        return path

    @staticmethod
    def _resolve_ego_expanded_tie_algo(
        occ: STRTreeOccupancyMap,
        agent_token: str,
        agent: IDMAgent,
        ego_exp_geom: Any,
    ) -> Optional[Tuple[str, Any, float]]:
        """Replicate vanilla STRTreeOccupancyMap tie-breaking with ego_expanded placed after ego."""
        q_buf = agent._fast_get_path_to_go_buffer()
        fidx = occ._fast_index
        hit_map: Dict[str, Any] = {}
        inserted_exp = False
        if fidx is not None:
            qb = q_buf.bounds
            if len(qb) == 4:
                qx0, qy0, qx1, qy1 = qb
                bounds_arr = fidx.bounds
                ids = fidx.ids
                order_seq = fidx.order_seq
                ordered_hits: List[Tuple[int, int, str, Any]] = []
                ego_order: Optional[int] = None
                for slot, gid in enumerate(ids):
                    seq = int(order_seq[slot])
                    if gid == "ego":
                        ego_order = seq
                    if gid == agent_token or not (
                        bounds_arr[slot, 2] < qx0
                        or bounds_arr[slot, 0] > qx1
                        or bounds_arr[slot, 3] < qy0
                        or bounds_arr[slot, 1] > qy1
                    ):
                        geom = fidx.materialize_slot(slot)
                        if geom is not None and geom.intersects(q_buf):
                            ordered_hits.append((seq, 0, gid, geom))
                if ego_order is not None:
                    if ego_exp_geom.intersects(q_buf):
                        ordered_hits.append((ego_order, 1, "ego_expanded", ego_exp_geom))
                    inserted_exp = True
                ordered_hits.sort(key=lambda item: (item[0], item[1]))
                for _, _, gid, geom in ordered_hits:
                    hit_map[gid] = geom
            else:
                fidx.materialize_all()
                for gid, geom in occ._geom_map.items():
                    if geom.intersects(q_buf):
                        hit_map[gid] = geom
                    if gid == "ego":
                        if ego_exp_geom.intersects(q_buf):
                            hit_map["ego_expanded"] = ego_exp_geom
                        inserted_exp = True
        else:
            for gid, geom in occ._geom_map.items():
                if geom.intersects(q_buf):
                    hit_map[gid] = geom
                if gid == "ego":
                    if ego_exp_geom.intersects(q_buf):
                        hit_map["ego_expanded"] = ego_exp_geom
                    inserted_exp = True
        if not inserted_exp and ego_exp_geom.intersects(q_buf):
            hit_map["ego_expanded"] = ego_exp_geom
        if len(hit_map) <= 1 or agent_token not in hit_map:
            return None
        sub = STRTreeOccupancyMap(hit_map)
        strtree, index_by_id = sub._build_strtree(agent_token)
        query_self = sub.get(agent_token)
        nearest_idx = strtree.nearest(query_self)
        nearest_geom = strtree.geometries.take(nearest_idx)
        p1, p2 = nearest_points(query_self, nearest_geom)
        return index_by_id[id(nearest_geom)], nearest_geom, float(p1.distance(p2))

    def _propagate_single_corridor(
        self,
        agent_token: str,
        agent: IDMAgent,
        agent_behavior: AgentBehavior,
        ego_state: EgoState,
        ego_spd: float,
        ego_ra_h: float,
        tspan: float,
        occ: STRTreeOccupancyMap,
        cpp_mod: Any,
        exact_mode: bool,
        keep_ego_expanded: bool,
        ego_exp_geom: Any,
        pre_cap: Any = None,
    ) -> None:
        """Single-agent C++20 corridor query + IDM propagation + lazy projected-footprint upsert."""
        fidx = occ._fast_index
        cqn_exact = getattr(cpp_mod, "corridor_query_nearest_path_exact_c", None) if cpp_mod is not None else None
        if fidx is not None and cqn_exact is not None:
            fidx._sync_mode(2 if exact_mode else 1)
            self_slot = fidx.id_to_slot.get(agent_token)
            assert self_slot is not None, "Agent's baseline does not intersect the agent itself"
            path = agent._path
            q_hw_ag = agent._fast_half_w
            if pre_cap is None:
                pre_cap = getattr(path, "_fast_pre_segs_cap", None)
                if pre_cap is None or getattr(path, "_fast_pre_segs_hw", None) != q_hw_ag:
                    build_pre = getattr(cpp_mod, "build_precomputed_path_segments_c", None)
                    if build_pre is not None:
                        pre_cap = build_pre(path._xy_arr, q_hw_ag)
                        path._fast_pre_segs_cap = pre_cap
                        path._fast_pre_segs_hw = q_hw_ag
            p = agent._state.progress
            lo = agent._fast_path_start
            hi = agent._fast_path_end
            bp = lo if not (p > lo) else (hi if p > hi else p)
            nearest_res = cqn_exact(
                path._progress_arr,
                path._xy_arr,
                bp,
                q_hw_ag,
                len(fidx.ids),
                self_slot,
                fidx._cpp_state,
                fidx.get_exact_cache_cap(cpp_mod),
                pre_cap,
            )
        else:
            nearest_res = occ._fast_corridor_query_nearest_path(
                agent_token=agent_token,
                agent=agent,
                q_half_w=agent._fast_half_w,
                cpp_mod=cpp_mod,
            )

        if keep_ego_expanded:
            # Measure distance from this agent's current occupancy geometry to ego_expanded
            # without mutating occ or materializing any other agent's lazy slot.
            d_exp: Optional[float] = None
            skip_ego_exp = False
            exact_slot_dist = (
                getattr(cpp_mod, "exact_corridor_slot_dist_geom_c", None)
                if cpp_mod is not None
                else None
            )
            if fidx is not None:
                slot = fidx.id_to_slot.get(agent_token)
                if slot is not None:
                    # Sound O(1) AABB lower-bound pruning before C++/Shapely slot queries
                    # (handles kind=0/1/2 including algo_exact lazy corridors without materializing).
                    if nearest_res is not None and math.isfinite(nearest_res[2]):
                        nr = nearest_res[2]
                        ego_b = ego_exp_geom.bounds
                        if len(ego_b) == 4:
                            sb0 = float(fidx.bounds[slot, 0])
                            sb1 = float(fidx.bounds[slot, 1])
                            sb2 = float(fidx.bounds[slot, 2])
                            sb3 = float(fidx.bounds[slot, 3])
                            if (
                                math.isfinite(sb0)
                                and math.isfinite(sb1)
                                and math.isfinite(sb2)
                                and math.isfinite(sb3)
                            ):
                                dx = sb0 - ego_b[2]
                                if ego_b[0] - sb2 > dx:
                                    dx = ego_b[0] - sb2
                                if dx < 0.0:
                                    dx = 0.0
                                dy = sb1 - ego_b[3]
                                if ego_b[1] - sb3 > dy:
                                    dy = ego_b[1] - sb3
                                if dy < 0.0:
                                    dy = 0.0
                                aabb_tol = 1e-9 * max(1.0, abs(nr))
                                if math.hypot(dx, dy) > nr + aabb_tol:
                                    skip_ego_exp = True
                    if not skip_ego_exp and exact_slot_dist is not None:
                        nr = nearest_res[2] if nearest_res is not None else math.inf
                        best_ub = math.nextafter(nr, math.inf) if math.isfinite(nr) else math.inf
                        d_cpp = exact_slot_dist(
                            slot,
                            fidx._cpp_state,
                            fidx.get_exact_cache_cap(cpp_mod),
                            ego_exp_geom,
                            best_ub,
                        )
                        if d_cpp is not None:
                            d_exp = float(d_cpp)
            if not skip_ego_exp:
                if d_exp is None:
                    if fidx is not None:
                        slot = fidx.id_to_slot.get(agent_token)
                        a_geom = fidx.materialize_slot(slot) if slot is not None else occ.get(agent_token)
                    else:
                        a_geom = occ.get(agent_token)
                    d_exp = float(a_geom.distance(ego_exp_geom))
                if nearest_res is None or d_exp < nearest_res[2]:
                    nearest_res = ("ego_expanded", ego_exp_geom, d_exp)
                elif d_exp == nearest_res[2]:
                    if exact_mode:
                        if "ego_expanded" < nearest_res[0]:
                            nearest_res = ("ego_expanded", ego_exp_geom, d_exp)
                    elif nearest_res[0] != "ego":
                        # When nearest_res[0] == "ego", both "ego" and "ego_expanded" yield identical
                        # velocity/heading/distance ("ego" in nearest_id), so skip STRTree tie rebuild.
                        tie_res = self._resolve_ego_expanded_tie_algo(occ, agent_token, agent, ego_exp_geom)
                        if tie_res is not None:
                            nearest_res = tie_res

        if nearest_res is not None:
            nearest_id, _nearest_poly, relative_distance = nearest_res
            agent_heading = agent._fast_get_heading()
            if "ego" in nearest_id and agent_behavior != AgentBehavior.CAUTIOUS:
                longitudinal_velocity = ego_spd
                relative_heading = (
                    _angle_diff_exact(ego_ra_h, float(agent_heading))
                    if exact_mode
                    else principal_value(ego_ra_h - agent_heading)
                )
            elif "stop_line" in nearest_id:
                longitudinal_velocity = 0.0
                relative_heading = 0.0
            elif nearest_id in self.agents:
                nearest_agent = self.agents[nearest_id]
                longitudinal_velocity = nearest_agent.velocity
                relative_heading = (
                    _angle_diff_exact(float(nearest_agent._fast_get_heading()), float(agent_heading))
                    if exact_mode
                    else principal_value(nearest_agent._fast_get_heading() - agent_heading)
                )
            else:
                longitudinal_velocity = 0.0
                relative_heading = 0.0

            projected_velocity = float(longitudinal_velocity * math.cos(relative_heading) + 0.0)
            length_rear = 0.0
        else:
            projected_velocity = 0.0
            relative_distance = agent._fast_path_end - agent._state.progress
            length_rear = agent._fast_half_l

        agent._fast_propagate_scalar(relative_distance, projected_velocity, length_rear, tspan)
        pts_xy, half_w, box, poly_holder = agent._fast_get_projected_footprint_spec(cpp_mod)
        occ._fast_upsert_idm(agent_token, pts_xy, half_w, box, poly_holder, cpp_mod)

    def propagate_agents(
        self,
        ego_state: EgoState,
        tspan: float,
        iteration: int,
        traffic_light_status: Dict[TrafficLightStatusType, List[str]],
        open_loop_detections: List[TrackedObject],
        radius: float,
    ) -> None:
        """
        Propagate each active agent forward in time.

        :param ego_state: the ego's current state in the simulation.
        :param tspan: the interval of time to simulate.
        :param iteration: the simulation iteration.
        :param traffic_light_status: {traffic_light_status: lane_connector_ids} A dictionary containing traffic light information.
        :param open_loop_detections: A list of open loop detections the IDM agents should be responsive to.
        :param radius: [m] The radius around the ego state
        """
        fast_mode = is_fast_enabled()
        exact_mode = is_exact_math_mode() if fast_mode else False
        cpp_mod = get_fast_sim_cpp() if fast_mode else None
        use_cpp_corridor = (cpp_mod is not None or exact_mode) and isinstance(self.agent_occupancy, STRTreeOccupancyMap)

        ego_exp_geom: Any = None
        ego_exp_obb: Optional[Tuple[float, float, float, float, float]] = None
        ego_fp = ego_state._car_footprint if fast_mode else ego_state.car_footprint
        if use_cpp_corridor:
            occ: STRTreeOccupancyMap = self.agent_occupancy  # type: ignore[assignment]
            occ._fast_upsert_box("ego", ego_fp.oriented_box)
            # Keep ego_expanded outside occ during C++20 corridor batch queries to avoid
            # per-agent remove/reinsert cycles that would trigger materialize_all().
            if "ego_expanded" in occ._geom_map:
                occ.remove(["ego_expanded"])
            track_ids = (
                occ._fast_upsert_open_loop_boxes(open_loop_detections, cpp_mod)
                if open_loop_detections
                else []
            )
            dyn = ego_state._dynamic_car_state
            ego_vel = dyn._rear_axle_velocity_2d
            evx = float(ego_vel._x)
            evy = float(ego_vel._y)
            ego_spd = abs(evx) if evy == 0.0 else math.hypot(evx, evy)
            # EgoState.agent uses center_velocity_2d = rear_axle_velocity_2d + (0, r * angular_vel)
            if hasattr(dyn, "_rear_axle_to_center_dist"):
                cvx = evx
                cvy = evy + float(dyn._rear_axle_to_center_dist) * float(dyn.angular_velocity)
            else:
                cvel = dyn.center_velocity_2d
                cvx = float(cvel.x)
                cvy = float(cvel.y)
            # Compute tight conservative ego_expanded AABB directly from ego_fp + center_velocity_2d
            # (zero EgoState.agent allocation!) and materialize ego_exp_geom lazily on overlap.
            ec = ego_fp._center
            ecx = float(ec.x)
            ecy = float(ec.y)
            ech = float(ec.heading)
            ego_ra_h = ech
            ecos = math.cos(ech)
            esin = math.sin(ech)
            ego_w = float(ego_fp._width)
            ego_l = float(ego_fp._length)
            ego_hl = ego_l * 0.5
            ego_hw = ego_w * 0.5
            if cvy == 0.0 and cvx >= 0.0 and ego_w > 0.0 and ego_l > 0.0:
                s_max_e = ego_hl + 3.0 * cvx
                rect_l_e = s_max_e + ego_hl + ego_w
                if rect_l_e > 0.0 and math.isfinite(rect_l_e):
                    mid_e = 0.5 * (s_max_e - ego_hl)
                    ego_exp_obb = (ecx + mid_e * ecos, ecy + mid_e * esin, ech, ego_w, rect_l_e)
            ebx = ecx - ego_hl * ecos
            eby = ecy - ego_hl * esin
            efx0 = ecx + ego_hl * ecos
            efy0 = ecy + ego_hl * esin
            efx1 = efx0 + 3.0 * (ecos * cvx - esin * cvy)
            efy1 = efy0 + 3.0 * (esin * cvx + ecos * cvy)
            epad = ego_hw * 1.4142135623730951 + 1e-9
            exp_x0 = (ebx if ebx < efx0 else efx0)
            if efx1 < exp_x0:
                exp_x0 = efx1
            exp_x1 = (ebx if ebx > efx0 else efx0)
            if efx1 > exp_x1:
                exp_x1 = efx1
            exp_y0 = (eby if eby < efy0 else efy0)
            if efy1 < exp_y0:
                exp_y0 = efy1
            exp_y1 = (eby if eby > efy0 else efy0)
            if efy1 > exp_y1:
                exp_y1 = efy1
            exp_x0 -= epad
            exp_y0 -= epad
            exp_x1 += epad
            exp_y1 += epad
            ego_xy_tup: Optional[Tuple[float, float]] = (ecx, ecy)
        else:
            ego_exp_geom = get_agent_constant_velocity_geometry(ego_state.agent)
            self.agent_occupancy.set("ego", ego_fp.geometry)
            self.agent_occupancy.set("ego_expanded", ego_exp_geom)
            track_ids = []
            for track in open_loop_detections:
                track_ids.append(track.track_token)
                self.agent_occupancy.insert(track.track_token, track.box.geometry)
            ego_spd = 0.0
            ego_ra_h = 0.0
            cvx = cvy = ecx = ecy = ech = ecos = esin = ego_w = ego_l = ego_hl = ego_hw = 0.0
            exp_x0 = exp_y0 = exp_x1 = exp_y1 = 0.0
            ego_xy_tup = None

        self._filter_agents_out_of_range(ego_state, radius, fast_mode=fast_mode, exact_mode=exact_mode, ego_xy=ego_xy_tup)

        ego_lane_resolved = False
        ego_roadblock_id: Optional[str] = None

        if not use_cpp_corridor:
            ego_lane, _ = get_starting_segment(ego_state.agent, self._map_api)
            ego_roadblock_id = ego_lane.get_roadblock_id() if ego_lane else None
            ego_lane_resolved = True

        red_raw = traffic_light_status.get(TrafficLightStatusType.RED) if fast_mode else None
        green_raw = traffic_light_status.get(TrafficLightStatusType.GREEN) if fast_mode else None
        no_red_lights = red_raw is not None and not red_raw
        no_green_lights = green_raw is not None and not green_raw
        red_lc_set: Optional[Set[str]] = (set(red_raw) if red_raw else set()) if red_raw is not None else None
        green_lc_set: Optional[Set[str]] = (set(green_raw) if green_raw else set()) if green_raw is not None else None

        batch_fn = fast_propagate_idm_agents_batch_exact if exact_mode else fast_propagate_idm_agents_batch_algo
        batch_cpp_name = "idm_propagate_agents_batch_exact_c" if exact_mode else "idm_propagate_agents_batch_algo_c"
        use_cpp_batch = (
            use_cpp_corridor
            and getattr(occ, "_fast_index", None) is not None
            and hasattr(cpp_mod, batch_cpp_name)
        )
        batch_items: List[Tuple[Any, ...]] = []
        build_pre = getattr(cpp_mod, "build_precomputed_path_segments_c", None) if cpp_mod is not None else None
        corr_hit_c = getattr(cpp_mod, "corridor_path_intersects_geom_c", None) if cpp_mod is not None else None
        obb_hit_c = getattr(cpp_mod, "obb_exact_intersects_c", None) if cpp_mod is not None else None
        _IDMAgent = IDMAgent
        _IDMPolicy = IDMPolicy
        _CAUTIOUS = AgentBehavior.CAUTIOUS

        for agent_token, agent in self.agents.items():
            if fast_mode:
                if agent._start_iteration > iteration or agent._path is None:
                    continue
                if agent._is_stopped:
                    continue
                agent_behavior = agent._agent_behavior
                is_std_agent = type(agent) is _IDMAgent
                path = agent._path
                end_seg = agent._route[-1]
                pol = agent._policy
                if is_std_agent:
                    bc = agent._fast_batch_cache
                    path_fast = (bc is not None and bc[1] is path) or getattr(path, "_fast_enabled", False)
                else:
                    bc = None
                    path_fast = getattr(path, "_fast_enabled", False)
                if not path_fast:
                    path = self._ensure_fast_path(agent)
                    path_fast = getattr(path, "_fast_enabled", False)
                    bc = None
                if (
                    not path_fast
                    or (agent._fast_path_end - agent._state.progress)
                    < agent._minimum_path_length + pol._target_velocity * pol._headway_time
                ):
                    skip_plan = False
                    if is_std_agent:
                        blk = agent._fast_plan_blocked
                        if blk is not None and end_seg is blk[0]:
                            if not blk[1] or (no_green_lights and not blk[3]):
                                skip_plan = True
                            else:
                                skip_plan = agent._fast_can_skip_plan_route(green_lc_set, red_lc_set)
                    if not skip_plan:
                        prev_ver = agent._fast_path_version
                        if is_std_agent:
                            agent.plan_route(
                                traffic_light_status,
                                green_lc_set=green_lc_set,
                                red_lc_set=red_lc_set,
                                seg_out_cache=self._seg_out_cache,
                                seg_curv_cache=self._seg_curv_cache,
                            )
                        else:
                            agent.plan_route(traffic_light_status, green_lc_set=green_lc_set, red_lc_set=red_lc_set)
                        if agent._fast_path_version == prev_ver and is_std_agent:
                            agent._fast_record_plan_blocked(self._seg_out_cache)
                        else:
                            end_seg = agent._route[-1]
                            path = agent._path
                            bc = None
                            if not getattr(path, "_fast_enabled", False):
                                path = self._ensure_fast_path(agent)
                            path_fast = getattr(path, "_fast_enabled", False)
                stop_lines = (
                    []
                    if (use_cpp_corridor and path_fast) or no_red_lights
                    else self._get_relevant_stop_lines(agent, traffic_light_status, red_lc_set=red_lc_set)
                )
            else:
                if not (agent.is_active(iteration) and agent.has_valid_path()):
                    continue
                agent_behavior = (
                    agent.agent.metadata.behavior
                    if isinstance(agent.agent.metadata, ModifiedSceneObjectMetadata)
                    else AgentBehavior.DEFAULT
                )
                if agent_behavior == AgentBehavior.STOPPED:
                    continue
                agent.plan_route(traffic_light_status)
                stop_lines = self._get_relevant_stop_lines(agent, traffic_light_status, red_lc_set=red_lc_set)
                path = agent._path
                is_std_agent = False
                end_seg = agent._route[-1]
                bc = None
                path_fast = getattr(path, "_fast_enabled", False)

            if use_cpp_corridor and path_fast:
                if (
                    bc is not None
                    and bc[0] == agent._fast_path_version
                    and bc[1] is path
                    and bc[2] is end_seg
                    and len(bc) > 9
                    and bc[9] == exact_mode
                ):
                    p_bounds = bc[3]
                    pre_cap = bc[4]
                    cached_item = bc[5]
                    end_speed_limit = bc[6]
                    route_ids = bc[7]
                    can_batch_base = bc[8]
                else:
                    p_bounds = agent._fast_get_path_bounds()
                    q_hw_ag = agent._fast_half_w
                    pre_cap = getattr(path, "_fast_pre_segs_cap", None)
                    if pre_cap is None or getattr(path, "_fast_pre_segs_hw", None) != q_hw_ag:
                        if build_pre is not None:
                            pre_cap = build_pre(path._xy_arr, q_hw_ag)
                            path._fast_pre_segs_cap = pre_cap
                            path._fast_pre_segs_hw = q_hw_ag
                    lazy_tag = agent._fast_lazy_tag if is_std_agent else getattr(agent, "_fast_lazy_tag", None)
                    if lazy_tag is None:
                        lazy_tag = ("idm_agent", agent)
                        agent._fast_lazy_tag = lazy_tag
                    cached_item = (
                        agent_token,
                        agent,
                        path._progress_arr,
                        path._xy_arr,
                        (
                            getattr(path, "_h_raw_arr", path._h_unwrapped_arr)
                            if exact_mode
                            else path._h_unwrapped_arr
                        ),
                        pre_cap,
                        lazy_tag,
                    )
                    end_speed_limit = end_seg.speed_limit_mps
                    route_ids = tuple(seg.id for seg in agent._route)
                    can_batch_base = (
                        agent_behavior != _CAUTIOUS
                        and is_std_agent
                        and "propagate" not in agent.__dict__
                        and type(agent._policy) is _IDMPolicy
                        and "solve_forward_euler_idm_policy" not in agent._policy.__dict__
                    )
                    if is_std_agent and p_bounds is not None:
                        agent._fast_batch_cache = (
                            agent._fast_path_version,
                            path,
                            end_seg,
                            p_bounds,
                            pre_cap,
                            cached_item,
                            end_speed_limit,
                            route_ids,
                            can_batch_base,
                            exact_mode,
                        )
                if no_red_lights:
                    stop_lines = []
                elif red_lc_set is not None:
                    has_red_seg = False
                    for sid in route_ids:
                        if sid in red_lc_set:
                            has_red_seg = True
                            break
                    stop_lines = (
                        self._get_relevant_stop_lines(agent, traffic_light_status, red_lc_set=red_lc_set)
                        if has_red_seg
                        else []
                    )
                else:
                    stop_lines = self._get_relevant_stop_lines(agent, traffic_light_status, red_lc_set=red_lc_set)

                # Conservative AABB check against ego_expanded; 90%+ of agents never overlap it!
                overlaps_ego_exp_aabb = (
                    p_bounds is None
                    or not (
                        p_bounds[2] < exp_x0
                        or p_bounds[0] > exp_x1
                        or p_bounds[3] < exp_y0
                        or p_bounds[1] > exp_y1
                    )
                )

                keep_ego_exp = False
                if overlaps_ego_exp_aabb:
                    # Pure-geometry early skip (same lane / behind ego / ASSERTIVE same-rb / DEFAULT)
                    # has zero RNG side effects and avoids building ego_exp_geom or corridor checks!
                    if not ego_lane_resolved:
                        ego_roadblock_id = self._resolve_ego_roadblock_fast(
                            ego_state, ecx, ecy, ech, exact_mode
                        )
                        ego_lane_resolved = True
                    behavior_skip, pre_agent_info = self._can_skip_ego_expanded_early(
                        agent, ego_state, ego_roadblock_id, exact_mode, ecx, ecy
                    )
                    if not behavior_skip:
                        if ego_exp_geom is None:
                            if ego_exp_obb is not None:
                                cpp_geos = get_fast_sim_cpp_geos()
                                box_poly = getattr(cpp_geos, "geos_box_polygon", None) if cpp_geos is not None else None
                                if box_poly is not None:
                                    ego_exp_geom = box_poly(
                                        ego_exp_obb[0], ego_exp_obb[1], ego_exp_obb[2], ego_exp_obb[3], ego_exp_obb[4]
                                    )
                            if ego_exp_geom is None:
                                ego_exp_geom = get_agent_constant_velocity_geometry(ego_state.agent)
                        # Verify true corridor intersection with ego_expanded via C++20 analytical prefilter
                        # before constructing Shapely buffer or evaluating behavior/random.
                        hit_ego_exp: Optional[bool] = None
                        if corr_hit_c is not None:
                            p_cur = agent._state.progress
                            lo_p = agent._fast_path_start
                            hi_p = agent._fast_path_end
                            bp = lo_p if not (p_cur > lo_p) else (hi_p if p_cur > hi_p else p_cur)
                            rc = corr_hit_c(
                                path._progress_arr,
                                path._xy_arr,
                                bp,
                                hi_p,
                                agent._fast_half_w,
                                pre_cap,
                                ego_exp_geom,
                                1 if exact_mode else 0,
                                0,  # CAP_STYLE.flat
                            )
                            if rc == 0:
                                hit_ego_exp = False
                            elif rc == 1:
                                hit_ego_exp = True
                        if hit_ego_exp is None:
                            hit_ego_exp = bool(agent._fast_get_path_to_go_buffer().intersects(ego_exp_geom))
                        if hit_ego_exp:
                            if pre_agent_info is not None:
                                _apoly, agent_lane_rb, ax_p, ay_p, ah_p = pre_agent_info
                                if ego_roadblock_id == agent_lane_rb:
                                    # Same roadblock, not same lane, rel_x >= 0, not ASSERTIVE:
                                    if self.IDM_agents_behavior == IDMAgentsBehavior.MIXED and random.randint(0, 1):
                                        keep_ego_exp = False
                                    else:
                                        keep_ego_exp = True
                                else:
                                    # Different roadblock, not DEFAULT: remove iff ego_exp_geom intersects agent box
                                    if ego_exp_obb is not None and obb_hit_c is not None:
                                        keep_ego_exp = not bool(
                                            obb_hit_c(
                                                ego_exp_obb[0],
                                                ego_exp_obb[1],
                                                ego_exp_obb[2],
                                                ego_exp_obb[3],
                                                ego_exp_obb[4],
                                                ax_p,
                                                ay_p,
                                                ah_p,
                                                agent._fast_width,
                                                agent._fast_length,
                                            )
                                        )
                                    else:
                                        keep_ego_exp = not bool(ego_exp_geom.intersects(agent.polygon))
                            else:
                                keep_ego_exp = not self._should_remove_ego_expanded(
                                    agent,
                                    ego_state,
                                    ego_roadblock_id,
                                    ego_exp_geom,
                                    exact_mode=exact_mode,
                                    ego_xy=ego_xy_tup,
                                    ego_exp_obb=ego_exp_obb,
                                    obb_hit_c=obb_hit_c,
                                )

                can_fast_prop = (
                    not keep_ego_exp
                    and can_batch_base
                    and "propagate" not in agent.__dict__
                    and "solve_forward_euler_idm_policy" not in agent._policy.__dict__
                )
                if use_cpp_batch and can_fast_prop:
                    if end_speed_limit is not None and end_speed_limit > 0.0:
                        agent._policy._target_velocity = end_speed_limit
                    if not stop_lines:
                        batch_items.append(cached_item)
                        continue
                    if batch_items:
                        batch_fn(batch_items, self.agents, ego_spd, ego_ra_h, tspan, occ, cpp_mod)
                        batch_items.clear()
                    inactive_stop_line_tokens = self._insert_stop_lines_into_occupancy_map(stop_lines)
                    batch_fn([cached_item], self.agents, ego_spd, ego_ra_h, tspan, occ, cpp_mod)
                    if inactive_stop_line_tokens:
                        self.agent_occupancy.remove(inactive_stop_line_tokens)
                    continue

                if batch_items:
                    batch_fn(batch_items, self.agents, ego_spd, ego_ra_h, tspan, occ, cpp_mod)
                    batch_items.clear()

                inactive_stop_line_tokens = self._insert_stop_lines_into_occupancy_map(stop_lines)
                self._propagate_single_corridor(
                    agent_token=agent_token,
                    agent=agent,
                    agent_behavior=agent_behavior,
                    ego_state=ego_state,
                    ego_spd=ego_spd,
                    ego_ra_h=ego_ra_h,
                    tspan=tspan,
                    occ=occ,
                    cpp_mod=cpp_mod,
                    exact_mode=exact_mode,
                    keep_ego_expanded=keep_ego_exp,
                    ego_exp_geom=ego_exp_geom,
                    pre_cap=pre_cap,
                )
                if inactive_stop_line_tokens:
                    self.agent_occupancy.remove(inactive_stop_line_tokens)
                continue

            if batch_items:
                batch_fn(batch_items, self.agents, ego_spd, ego_ra_h, tspan, occ, cpp_mod)
                batch_items.clear()

            # Non-C++ / NUPLAN_FAST=0 exact fallback path
            if ego_exp_geom is None:
                ego_exp_geom = get_agent_constant_velocity_geometry(ego_state.agent)
            inactive_stop_line_tokens = self._insert_stop_lines_into_occupancy_map(stop_lines)

            agent_path = path_to_linestring(agent.get_path_to_go())
            corridor_buf = agent_path.buffer((agent.width / 2), cap_style=CAP_STYLE.flat)
            intersecting_agents = self.agent_occupancy.intersects(corridor_buf)
            assert intersecting_agents.contains(agent_token), "Agent's baseline does not intersect the agent itself"

            if use_cpp_corridor and ego_exp_geom.intersects(corridor_buf):
                intersecting_agents.set("ego_expanded", ego_exp_geom)

            if intersecting_agents.contains("ego_expanded"):
                if not ego_lane_resolved:
                    ego_lane, _ = get_starting_segment(ego_state.agent, self._map_api)
                    ego_roadblock_id = ego_lane.get_roadblock_id() if ego_lane else None
                    ego_lane_resolved = True
                agent_lane = next(
                    lane for lane in agent.get_route() if lane.contains_point(agent.to_se2().point)
                )
                if agent_lane.contains_point(ego_state.center.point):
                    intersecting_agents.remove(["ego_expanded"])
                elif ego_roadblock_id == agent_lane.get_roadblock_id():
                    if absolute_to_relative_poses([agent.to_se2(), ego_state.center])[1].x < 0:
                        intersecting_agents.remove(["ego_expanded"])
                    elif self.IDM_agents_behavior == IDMAgentsBehavior.ASSERTIVE:
                        intersecting_agents.remove(["ego_expanded"])
                    elif self.IDM_agents_behavior == IDMAgentsBehavior.MIXED and random.randint(0, 1):
                        intersecting_agents.remove(["ego_expanded"])
                elif self.IDM_agents_behavior == IDMAgentsBehavior.DEFAULT:
                    intersecting_agents.remove(["ego_expanded"])
                elif ego_exp_geom.intersects(agent.polygon):
                    intersecting_agents.remove(["ego_expanded"])

            if intersecting_agents.size > 1:
                nearest_id, nearest_agent_polygon, relative_distance = intersecting_agents.get_nearest_entry_to(
                    agent_token
                )
                agent_heading = agent.to_se2().heading

                if "ego" in nearest_id and not agent_behavior == AgentBehavior.CAUTIOUS:
                    ego_velocity = ego_state.dynamic_car_state.rear_axle_velocity_2d
                    longitudinal_velocity = np.hypot(ego_velocity.x, ego_velocity.y)
                    relative_heading = ego_state.rear_axle.heading - agent_heading
                elif "stop_line" in nearest_id:
                    longitudinal_velocity = 0.0
                    relative_heading = 0.0
                elif nearest_id in self.agents:
                    nearest_agent = self.agents[nearest_id]
                    longitudinal_velocity = nearest_agent.velocity
                    relative_heading = nearest_agent.to_se2().heading - agent_heading
                else:
                    longitudinal_velocity = 0.0
                    relative_heading = 0.0

                relative_heading = principal_value(relative_heading)
                projected_velocity = rotate_angle(StateSE2(longitudinal_velocity, 0, 0), relative_heading).x
                length_rear = 0
            else:
                projected_velocity = 0.0
                relative_distance = agent.get_progress_to_go()
                length_rear = agent.length / 2

            agent.propagate(
                IDMLeadAgentState(progress=relative_distance, velocity=projected_velocity, length_rear=length_rear),
                tspan,
            )
            self.agent_occupancy.set(agent_token, agent.projected_footprint)
            self.agent_occupancy.remove(inactive_stop_line_tokens)

        if batch_items:
            batch_fn(batch_items, self.agents, ego_spd, ego_ra_h, tspan, occ, cpp_mod)
            batch_items.clear()
        if track_ids:
            self.agent_occupancy.remove(track_ids)

    def get_active_agents(self, iteration: int, num_samples: int, sampling_time: float) -> DetectionsTracks:
        """
        Returns all agents as DetectionsTracks.
        :param iteration: the current simulation iteration.
        :param num_samples: number of elements to sample.
        :param sampling_time: [s] time interval of sequence to sample from.
        :return: agents as DetectionsTracks.
        """
        if is_fast_enabled():
            exact_mode = is_exact_math_mode()
            return DetectionsTracks(
                TrackedObjects(
                    [
                        agent._full_agent_state
                        if (
                            not agent._requires_state_update
                            and agent._full_agent_state is not None
                            and agent._fast_state_exact == exact_mode
                            and not (num_samples and sampling_time)
                            and (agent._path is None or not agent._full_agent_state._predictions)
                        )
                        else agent.get_agent_with_planned_trajectory(num_samples, sampling_time)
                        for agent in self.agents.values()
                        if agent._start_iteration <= iteration
                    ]
                )
            )
        return DetectionsTracks(
            TrackedObjects(
                [
                    agent.get_agent_with_planned_trajectory(num_samples, sampling_time)
                    for agent in self.agents.values()
                    if agent.is_active(iteration)
                ]
            )
        )

    def _filter_agents_out_of_range(
        self,
        ego_state: EgoState,
        radius: float = 100,
        fast_mode: Optional[bool] = None,
        exact_mode: Optional[bool] = None,
        ego_xy: Optional[Tuple[float, float]] = None,
    ) -> None:
        """
        Filter out agents that are out of range.
        :param ego_state: The ego state used as the center of the given radius
        :param radius: [m] The radius around the ego state
        """
        if not self.agents:
            return

        if fast_mode is None:
            fast_mode = is_fast_enabled()
        if fast_mode:
            if ego_xy is not None:
                ex, ey = ego_xy
            else:
                ec = ego_state._car_footprint._center
                ex = float(ec.x)
                ey = float(ec.y)
            if exact_mode is None:
                exact_mode = is_exact_math_mode()
            r_f = float(radius)
            r_tol = (
                1e-12 * max(r_f, abs(ex), abs(ey), 1.0)
                if exact_mode
                else 1e-12 * (r_f if r_f > 1.0 else 1.0)
            )
            finite_pos_r = r_f > 0.0 and math.isfinite(r_f)
            hypot = math.hypot
            remove_tokens: List[str] = []
            if finite_pos_r:
                r_lo = max(0.0, r_f - r_tol)
                r_hi = r_f + r_tol
                r_lo_sq = r_lo * r_lo
                r_hi_sq = r_hi * r_hi
                neg_r = -r_f
                for tok, agent in self.agents.items():
                    if not agent._requires_state_update and agent._fast_state_exact == exact_mode:
                        ax = agent._fast_pose_x
                        ay = agent._fast_pose_y
                    elif agent._is_stopped:
                        ax = agent._fast_pose_x
                        ay = agent._fast_pose_y
                    elif agent._path is not None and getattr(agent._path, "_fast_enabled", False):
                        p = agent._state.progress
                        lo = agent._fast_path_start
                        hi = agent._fast_path_end
                        bp = lo if not (p > lo) else (hi if p > hi else p)
                        ax, ay, _ah = agent._path._fast_interp_pose(bp)
                    else:
                        ac = agent.to_se2()
                        ax = float(ac.x)
                        ay = float(ac.y)
                    dx = ax - ex
                    if dx > r_f or dx < neg_r:
                        remove_tokens.append(tok)
                        continue
                    dy = ay - ey
                    if dy > r_f or dy < neg_r:
                        remove_tokens.append(tok)
                        continue
                    d2 = dx * dx + dy * dy
                    if d2 < r_lo_sq:
                        continue
                    if d2 > r_hi_sq:
                        remove_tokens.append(tok)
                        continue
                    d = hypot(dx, dy)
                    if exact_mode and abs(d - r_f) <= r_tol:
                        m = max(abs(ax), abs(ay), abs(ex), abs(ey), r_f)
                        exp = 0
                        if math.isfinite(m) and (m > 1e140 or (0.0 < m < 1e-140)):
                            _, exp = math.frexp(m)
                        ax_s = math.ldexp(ax, -exp) if exp else ax
                        ay_s = math.ldexp(ay, -exp) if exp else ay
                        ex_s = math.ldexp(ex, -exp) if exp else ex
                        ey_s = math.ldexp(ey, -exp) if exp else ey
                        r_s = math.ldexp(r_f, -exp) if exp else r_f
                        ddx = _dd_two_sum(ax_s, -ex_s)
                        ddy = _dd_two_sum(ay_s, -ey_s)
                        dx2 = _dd_mul(ddx[0], ddx[1], ddx[0], ddx[1])
                        dy2 = _dd_mul(ddy[0], ddy[1], ddy[0], ddy[1])
                        d2_dd = _dd_add(dx2[0], dx2[1], dy2[0], dy2[1])
                        r2_dd = _dd_two_prod(r_s, r_s)
                        if _dd_gt(d2_dd, r2_dd):
                            remove_tokens.append(tok)
                    elif d > r_f:
                        remove_tokens.append(tok)
            else:
                for tok, agent in self.agents.items():
                    if not agent._requires_state_update and agent._fast_state_exact == exact_mode:
                        ax = agent._fast_pose_x
                        ay = agent._fast_pose_y
                    elif agent._is_stopped:
                        ax = agent._fast_pose_x
                        ay = agent._fast_pose_y
                    elif agent._path is not None and getattr(agent._path, "_fast_enabled", False):
                        p = agent._state.progress
                        lo = agent._fast_path_start
                        hi = agent._fast_path_end
                        bp = lo if not (p > lo) else (hi if p > hi else p)
                        ax, ay, _ah = agent._path._fast_interp_pose(bp)
                    else:
                        ac = agent.to_se2()
                        ax = float(ac.x)
                        ay = float(ac.y)
                    dx = ax - ex
                    dy = ay - ey
                    d = hypot(dx, dy)
                    if exact_mode and abs(d - r_f) <= r_tol:
                        if r_f < 0.0:
                            is_out = True
                        elif math.isinf(r_f):
                            is_out = False
                        else:
                            is_out = d > r_f
                    else:
                        is_out = d > r_f
                    if is_out:
                        remove_tokens.append(tok)
            if remove_tokens:
                self.agent_occupancy.remove(remove_tokens)
                pop_agent = self.agents.pop
                for tok in remove_tokens:
                    pop_agent(tok)
            return

        agents_list = []
        for agent in self.agents.values():
            if not isinstance(agent, ModifiedAgent) or agent.agent.metadata.behavior == AgentBehavior.DEFAULT:
                agents_list.append(agent.to_se2().point.array)
            else:
                agents_list.append(ego_state.center.point.array)
        from scipy.spatial.distance import cdist

        agents: npt.NDArray[np.int32] = np.array(agents_list)
        distances = cdist(np.expand_dims(ego_state.center.point.array, axis=0), agents)
        remove_indices = np.argwhere(distances.flatten() > radius)
        remove_tokens = np.array(list(self.agents.keys()))[remove_indices.flatten()]

        self.agent_occupancy.remove(remove_tokens)
        for token in remove_tokens:
            self.agents.pop(token)

    def _get_relevant_stop_lines(
        self,
        agent: IDMAgent,
        traffic_light_status: Dict[TrafficLightStatusType, List[str]],
        red_lc_set: Optional[Set[str]] = None,
    ) -> List[StopLine]:
        """
        Retrieve the stop lines that are affecting the given agent.
        :param agent: The IDM agent of interest.
        :param traffic_light_status: {traffic_light_status: lane_connector_ids} A dictionary containing traffic light information.
        :return: A list of stop lines associated with the given traffic light status.
        """
        red_lookup = red_lc_set if red_lc_set is not None else set(traffic_light_status[TrafficLightStatusType.RED])
        if not red_lookup:
            return []
        stop_lines: List[StopLine] = []
        seen: Set[str] = set()
        for segment in agent._route:
            seg_id = segment.id
            if seg_id in red_lookup and seg_id not in seen:
                seen.add(seg_id)
                cached = self._stop_lines_cache.get(seg_id)
                if cached is None:
                    lc = self._map_api.get_map_object(seg_id, SemanticMapLayer.LANE_CONNECTOR)
                    cached = list(lc.stop_lines) if lc else []
                    self._stop_lines_cache[seg_id] = cached
                if cached:
                    stop_lines.extend(cached)
        return stop_lines

    def _insert_stop_lines_into_occupancy_map(self, stop_lines: List[StopLine]) -> List[str]:
        """
        Insert stop lines into the occupancy map.
        :param stop_lines: A list of stop lines to be inserted.
        :return: A list of token corresponding to the inserted stop lines.
        """
        stop_line_tokens: List[str] = []
        for stop_line in stop_lines:
            stop_line_token = f"stop_line_{stop_line.id}"
            if not self.agent_occupancy.contains(stop_line_token):
                self.agent_occupancy.set(stop_line_token, stop_line.polygon)
                stop_line_tokens.append(stop_line_token)

        return stop_line_tokens
