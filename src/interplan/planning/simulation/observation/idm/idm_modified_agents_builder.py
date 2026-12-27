import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.geometry_cpp import get_fast_sim_cpp, get_fast_sim_cpp_geos
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.geometry.compute import principal_value
from nuplan.common.maps.abstract_map import AbstractMap, SemanticMapLayer
from nuplan.common.maps.abstract_map_objects import LaneGraphEdgeMapObject
from nuplan.planning.metrics.utils.route_extractor import get_current_route_objects
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.simulation.observation.idm.idm_agent_manager import UniqueIDMAgents
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
from nuplan.planning.simulation.occupancy_map.abstract_occupancy_map import OccupancyMap
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import (
    STRTreeOccupancyMap,
    STRTreeOccupancyMapFactory,
)
from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
from tqdm import tqdm

from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import AgentBehavior, ModifiedAgent
from interplan.planning.simulation.observation.idm.modified_idm_agent import IDMAgent, IDMInitialState

logger = logging.getLogger(__name__)


def _box_aabb_tuple(box: OrientedBox) -> Tuple[float, float, float, float, float, float, float, float, float, OrientedBox]:
    c = box._center
    cx = float(c.x)
    cy = float(c.y)
    h = float(c.heading)
    w = float(box._width)
    length = float(box._length)
    ch = abs(math.cos(h))
    sh = abs(math.sin(h))
    hl = 0.5 * abs(length)
    hw = 0.5 * abs(w)
    ex = ch * hl + sh * hw + 1e-9
    ey = sh * hl + ch * hw + 1e-9
    return (cx, cy, h, w, length, cx - ex, cy - ey, cx + ex, cy + ey, box)


class _BoxTrackHolder:
    """Lightweight holder compatible with STRTreeOccupancyMap._fast_upsert_open_loop_boxes."""

    __slots__ = ("_metadata", "_box")

    def __init__(self, metadata: Any, box: OrientedBox) -> None:
        self._metadata = metadata
        self._box = box


def _clone_interpolated_path_template(tmpl: InterpolatedPath) -> InterpolatedPath:
    """Shallow-clone a read-only InterpolatedPath template (sharing immutable numpy arrays)."""
    clone = object.__new__(InterpolatedPath)
    clone._path_cache = tmpl._path_cache
    clone._fast_enabled = tmpl._fast_enabled
    clone._progress_list = tmpl._progress_list
    clone._x_list = tmpl._x_list
    clone._y_list = tmpl._y_list
    clone._unwrapped_heading_list = tmpl._unwrapped_heading_list
    clone._progress_arr = tmpl._progress_arr
    clone._xy_arr = tmpl._xy_arr
    clone._h_unwrapped_arr = tmpl._h_unwrapped_arr
    clone._h_raw_list = tmpl._h_raw_list
    clone._h_raw_arr = tmpl._h_raw_arr
    clone._start_progress = tmpl._start_progress
    clone._end_progress = tmpl._end_progress
    clone._function_interp_linear = None
    clone._angular_interpolator = None
    return clone


def _get_lane_cap_info(
    seg: LaneGraphEdgeMapObject,
    lane_cap_cache: Dict[str, Any],
    exact_mode: bool,
) -> Any:
    cached = lane_cap_cache.get(seg.id)
    if cached is not None:
        return cached
    bl = seg.baseline_path
    cap_info = None
    if exact_mode:
        if hasattr(bl, "_ensure_exact_cpp_cap"):
            cpp_e, cap_e = bl._ensure_exact_cpp_cap()
            if cpp_e is not None and cap_e is not None:
                ne_fn = getattr(cpp_e, "exact_polyline_index_nearest_pose_c", None)
                pe_fn = getattr(cpp_e, "exact_polyline_index_project_c", None)
                if ne_fn is not None and pe_fn is not None:
                    cap_info = (cap_e, ne_fn, pe_fn, float(bl._distance_for_heading_estimation))
    else:
        if hasattr(bl, "_ensure_algo_cpp_cap"):
            cpp_a, cap_a = bl._ensure_algo_cpp_cap()
            if cpp_a is not None and cap_a is not None:
                na_fn = getattr(cpp_a, "algo_polyline_index_nearest_pose_c", None)
                pa_fn = getattr(cpp_a, "algo_polyline_index_project_c", None)
                if na_fn is not None and pa_fn is not None:
                    cap_info = (cap_a, na_fn, pa_fn, float(bl._distance_for_heading_estimation))
    entry = (bl, cap_info)
    lane_cap_cache[seg.id] = entry
    return entry


def _get_starting_segment_fast(
    agent: Agent,
    map_api: AbstractMap,
    need_pose: bool = False,
    lane_cap_cache: Optional[Dict[str, Any]] = None,
    exact_mode: bool = False,
) -> Tuple[Optional[LaneGraphEdgeMapObject], Optional[float], Optional[StateSE2]]:
    """Fast single-query starting segment lookup returning optional snapped pose to avoid double projection."""
    center = agent._box._center
    segments: List[LaneGraphEdgeMapObject] = map_api.get_all_map_objects(center, SemanticMapLayer.LANE)
    if not segments:
        if not map_api.is_in_layer(center, SemanticMapLayer.INTERSECTION):
            return None, None, None
        segments = map_api.get_all_map_objects(center, SemanticMapLayer.LANE_CONNECTOR)
        if not segments:
            return None, None, None

    cx = float(center.x)
    cy = float(center.y)
    if len(segments) == 1:
        closest_segment = segments[0]
        if lane_cap_cache is not None:
            bl, cap_info = _get_lane_cap_info(closest_segment, lane_cap_cache, exact_mode)
            if cap_info is not None:
                cap, n_fn, p_fn, dist_hdg = cap_info
                progress = float(p_fn(cap, cx, cy))
                if need_pose:
                    px, py, ph = n_fn(cap, cx, cy, dist_hdg)
                    return closest_segment, progress, StateSE2(px, py, ph)
                return closest_segment, progress, None
        else:
            bl = closest_segment.baseline_path
        progress = bl.get_nearest_arc_length_from_position(center)
        nearest_pose = bl.get_nearest_pose_from_position(center.point) if need_pose else None
        return closest_segment, progress, nearest_pose

    agent_h = float(center.heading)
    best_seg = segments[0]
    best_pose_xyh: Optional[Tuple[float, float, float]] = None
    best_pose_obj: Optional[StateSE2] = None
    if lane_cap_cache is not None:
        bl0, cap_info0 = _get_lane_cap_info(best_seg, lane_cap_cache, exact_mode)
        if cap_info0 is not None:
            best_pose_xyh = cap_info0[1](cap_info0[0], cx, cy, cap_info0[3])
            best_diff = (
                abs(principal_value(best_pose_xyh[2] - agent_h))
                if exact_mode
                else abs(best_pose_xyh[2] - agent_h)
            )
        else:
            best_pose_obj = bl0.get_nearest_pose_from_position(center)
            best_diff = (
                abs(principal_value(best_pose_obj.heading - agent_h))
                if exact_mode
                else abs(best_pose_obj.heading - agent_h)
            )
        for seg in segments[1:]:
            bls, cap_s = _get_lane_cap_info(seg, lane_cap_cache, exact_mode)
            if cap_s is not None:
                px, py, ph = cap_s[1](cap_s[0], cx, cy, cap_s[3])
                diff = abs(principal_value(ph - agent_h)) if exact_mode else abs(ph - agent_h)
                if diff < best_diff:
                    best_diff = diff
                    best_seg = seg
                    best_pose_xyh = (px, py, ph)
                    best_pose_obj = None
            else:
                pose = bls.get_nearest_pose_from_position(center)
                diff = (
                    abs(principal_value(pose.heading - agent_h))
                    if exact_mode
                    else abs(pose.heading - agent_h)
                )
                if diff < best_diff:
                    best_diff = diff
                    best_seg = seg
                    best_pose_xyh = None
                    best_pose_obj = pose
        bl_b, cap_b = _get_lane_cap_info(best_seg, lane_cap_cache, exact_mode)
        progress = float(cap_b[2](cap_b[0], cx, cy)) if cap_b is not None else bl_b.get_nearest_arc_length_from_position(center)
        if best_pose_obj is None and best_pose_xyh is not None:
            best_pose_obj = StateSE2(best_pose_xyh[0], best_pose_xyh[1], best_pose_xyh[2])
        return best_seg, progress, best_pose_obj

    best_pose = best_seg.baseline_path.get_nearest_pose_from_position(center)
    best_diff = (
        abs(principal_value(best_pose.heading - agent_h))
        if exact_mode
        else abs(best_pose.heading - agent_h)
    )
    for seg in segments[1:]:
        pose = seg.baseline_path.get_nearest_pose_from_position(center)
        diff = (
            abs(principal_value(pose.heading - agent_h))
            if exact_mode
            else abs(pose.heading - agent_h)
        )
        if diff < best_diff:
            best_diff = diff
            best_seg = seg
            best_pose = pose

    progress = best_seg.baseline_path.get_nearest_arc_length_from_position(center)
    return best_seg, progress, best_pose


def get_starting_segment(
    agent: Agent, map_api: AbstractMap
) -> Tuple[Optional[LaneGraphEdgeMapObject], Optional[float]]:
    """
    Gets the map object that the agent is on and the progress along the segment.
    :param agent: The agent of interested.
    :param map_api: An AbstractMap instance.
    :return: GraphEdgeMapObject and progress along the segment. If no map object is found then None.
    """
    exact_mode = is_exact_math_mode()
    if is_fast_enabled():
        seg, prog, _ = _get_starting_segment_fast(agent, map_api, need_pose=False, exact_mode=exact_mode)
        return seg, prog
    if map_api.is_in_layer(agent.center, SemanticMapLayer.LANE):
        layer = SemanticMapLayer.LANE
    elif map_api.is_in_layer(agent.center, SemanticMapLayer.INTERSECTION):
        layer = SemanticMapLayer.LANE_CONNECTOR
    else:
        return None, None

    segments: List[LaneGraphEdgeMapObject] = map_api.get_all_map_objects(agent.center, layer)
    if not segments:
        return None, None

    # Get segment with the closest heading to the agent
    if exact_mode:
        heading_diff = [
            principal_value(
                segment.baseline_path.get_nearest_pose_from_position(agent.center).heading
                - agent.center.heading
            )
            for segment in segments
        ]
    else:
        heading_diff = [
            segment.baseline_path.get_nearest_pose_from_position(agent.center).heading
            - agent.center.heading
            for segment in segments
        ]
    closest_segment = segments[np.argmin(np.abs(heading_diff))]

    progress = closest_segment.baseline_path.get_nearest_arc_length_from_position(agent.center)
    return closest_segment, progress


def build_idm_agents_on_map_rails(
    target_velocity: float,
    min_gap_to_lead_agent: float,
    headway_time: float,
    accel_max: float,
    decel_max: float,
    minimum_path_length: float,
    scenario: AbstractScenario,
    open_loop_detections_types: List[TrackedObjectType],
) -> Tuple[UniqueIDMAgents, OccupancyMap]:
    """
    Build unique agents from a scenario. InterpolatedPaths are created for each agent according to their driven path

    :param target_velocity: Desired velocity in free traffic [m/s]
    :param min_gap_to_lead_agent: Minimum relative distance to lead vehicle [m]
    :param headway_time: Desired time headway. The minimum possible time to the vehicle in front [s]
    :param accel_max: maximum acceleration [m/s^2]
    :param decel_max: maximum deceleration (positive value) [m/s^2]
    :param minimum_path_length: [m] The minimum path length
    :param scenario: scenario
    :param open_loop_detections_types: The open-loop detection types to include.
    :return: a dictionary of IDM agent uniquely identified by a track_token
    """
    unique_agents: UniqueIDMAgents = {}

    detections = scenario.initial_tracked_objects
    map_api = scenario.map_api
    ego_agent = scenario.get_ego_state_at_iteration(0).agent

    open_loop_detections = detections.tracked_objects.get_tracked_objects_of_types(open_loop_detections_types)
    # An occupancy map used only for collision checking
    init_agent_occupancy = STRTreeOccupancyMapFactory.get_from_boxes(open_loop_detections)
    init_agent_occupancy.insert(ego_agent.token, ego_agent.box.geometry)

    # Initialize occupancy map
    occupancy_map = STRTreeOccupancyMap({})
    desc = "Converting detections to smart agents"

    agent: Agent
    for agent in tqdm(
        detections.tracked_objects.get_tracked_objects_of_type(TrackedObjectType.VEHICLE),
        desc=desc,
        leave=False,
        disable=is_fast_enabled(),
    ):
        # filter for only vehicles
        if agent.track_token not in unique_agents:

            route, progress = get_starting_segment(agent, map_api)

            # Ignore agents that a baseline path cannot be built for
            if route is None:
                continue

            # Snap agent to baseline path
            state_on_path = route.baseline_path.get_nearest_pose_from_position(agent.center.point)
            box_on_baseline = OrientedBox.from_new_pose(
                agent.box, StateSE2(state_on_path.x, state_on_path.y, state_on_path.heading)
            )

            # Check for collision
            if not init_agent_occupancy.intersects(box_on_baseline.geometry).is_empty():
                continue

            # Add to init_agent_occupancy for collision checking
            init_agent_occupancy.insert(agent.track_token, box_on_baseline.geometry)

            # Add to occupancy_map to pass on to IDMAgentManger
            occupancy_map.insert(agent.track_token, box_on_baseline.geometry)

            # Project velocity into local frame
            if np.isnan(agent.velocity.array).any():
                ego_state = scenario.get_ego_state_at_iteration(0)
                logger.debug(
                    f"Agents has nan velocity. Setting velocity to ego's velocity of "
                    f"{ego_state.dynamic_car_state.speed}"
                )
                velocity = StateVector2D(ego_state.dynamic_car_state.speed, 0.0)
            else:
                velocity = StateVector2D(np.hypot(agent.velocity.x, agent.velocity.y), 0)

            initial_state = IDMInitialState(
                metadata=agent.metadata,
                tracked_object_type=agent.tracked_object_type,
                box=box_on_baseline,
                velocity=velocity,
                path_progress=progress,
                predictions=agent.predictions,
            )
            if is_exact_math_mode():
                agent_target_vel = route.speed_limit_mps or target_velocity
            else:
                target_velocity = route.speed_limit_mps or target_velocity
                agent_target_vel = target_velocity
            unique_agents[agent.track_token] = IDMAgent(
                start_iteration=0,
                initial_state=initial_state,
                route=[route],
                policy=IDMPolicy(agent_target_vel, min_gap_to_lead_agent, headway_time, accel_max, decel_max),
                minimum_path_length=minimum_path_length,
            )

    return unique_agents, occupancy_map


def build_idm_agents(
    target_velocity: float,
    min_gap_to_lead_agent: float,
    headway_time: float,
    accel_max: float,
    decel_max: float,
    minimum_path_length: float,
    scenario: AbstractScenario,
    open_loop_detections_types: List[TrackedObjectType],
) -> Tuple[UniqueIDMAgents, OccupancyMap]:
    """
    Same as build_idm_agents_on_rails function but this time if they are modified stopped agents they won't snap
    Build unique agents from a scenario. InterpolatedPaths are created for each agent according to their driven path

    :param target_velocity: Desired velocity in free traffic [m/s]
    :param min_gap_to_lead_agent: Minimum relative distance to lead vehicle [m]
    :param headway_time: Desired time headway. The minimum possible time to the vehicle in front [s]
    :param accel_max: maximum acceleration [m/s^2]
    :param decel_max: maximum deceleration (positive value) [m/s^2]
    :param minimum_path_length: [m] The minimum path length
    :param scenario: scenario
    :param open_loop_detections_types: The open-loop detection types to include.
    :return: a dictionary of IDM agent uniquely identified by a track_token
    """
    unique_agents: UniqueIDMAgents = {}

    detections = scenario.initial_tracked_objects
    map_api = scenario.map_api
    ego_agent = scenario.get_ego_state_at_iteration(0).agent

    open_loop_detections = detections.tracked_objects.get_tracked_objects_of_types(open_loop_detections_types)
    fast_mode = is_fast_enabled()
    exact_mode = is_exact_math_mode() if fast_mode else False
    cpp_mod = get_fast_sim_cpp() if fast_mode else None
    obb_dist_c = getattr(cpp_mod, "obb_exact_distance_c", None) if cpp_mod is not None else None
    obb_hit_c = getattr(cpp_mod, "obb_exact_intersects_c", None) if cpp_mod is not None else None
    use_fast_obb_occ = fast_mode and obb_hit_c is not None and obb_dist_c is not None

    # Initialize occupancy map
    occupancy_map = STRTreeOccupancyMap({})
    non_stopped_obbs: List[Tuple[float, float, float, float, float, float, float, float, float, OrientedBox]] = []
    if use_fast_obb_occ:
        init_agent_occupancy = None
        for ol_obj in open_loop_detections:
            if isinstance(ol_obj, ModifiedAgent) and ol_obj.behavior == AgentBehavior.STOPPED:
                continue
            non_stopped_obbs.append(_box_aabb_tuple(ol_obj.box))
        non_stopped_obbs.append(_box_aabb_tuple(ego_agent.box))
        stopped_vehicles_tokens = frozenset()
    else:
        # An occupancy map used only for collision checking
        init_agent_occupancy = STRTreeOccupancyMapFactory.get_from_boxes(open_loop_detections)
        init_agent_occupancy.insert(ego_agent.token, ego_agent.box.geometry)
        stopped_vehicles_tokens = frozenset(
            ag.track_token
            for ag in detections.tracked_objects.get_agents()
            if isinstance(ag, ModifiedAgent) and ag.behavior == AgentBehavior.STOPPED
        )
    # desc = "Converting detections to smart agents"

    vehicles_iter = detections.tracked_objects.get_tracked_objects_of_type(TrackedObjectType.VEHICLE)
    if not fast_mode:
        vehicles_iter = tqdm(vehicles_iter, leave=False)

    lane_cap_cache: Optional[Dict[str, Any]] = {} if fast_mode else None
    lane_path_cache: Dict[str, Optional[InterpolatedPath]] = {}
    lane_speed_cache: Dict[str, Optional[float]] = {}
    accepted_box_holders: List[_BoxTrackHolder] = []

    allow_raw_amount_vehicles = (
        is_exact_math_mode()
        and isinstance(getattr(scenario, "modification", None), dict)
        and "amount_of_agents" in scenario.modification
    )
    agent: Agent
    for agent in vehicles_iter:
        # filter for only vehicles
        tok = agent._metadata.track_token if fast_mode else agent.track_token
        if tok not in unique_agents:
            if not isinstance(agent, ModifiedAgent) and not allow_raw_amount_vehicles:
                continue

            is_stopped = isinstance(agent, ModifiedAgent) and agent.behavior == AgentBehavior.STOPPED
            if fast_mode:
                route, progress, state_on_path = _get_starting_segment_fast(
                    agent, map_api, need_pose=not is_stopped, lane_cap_cache=lane_cap_cache, exact_mode=exact_mode
                )
            else:
                route, progress = get_starting_segment(agent, map_api)
                state_on_path = None

            # So that stopped agents don't get ignored
            if route is None and is_stopped:
                route = get_current_route_objects(map_api, ego_agent.center.point)[0]
                progress = 0

            # Ignore agents that a baseline path cannot be built for
            if route is None:
                continue

            # Snap agent to baseline path
            if not is_stopped:
                if state_on_path is None:
                    state_on_path = route.baseline_path.get_nearest_pose_from_position(agent.center.point)
                if fast_mode:
                    ab = agent._box
                    box_on_baseline = OrientedBox(
                        StateSE2(state_on_path.x, state_on_path.y, state_on_path.heading),
                        ab._length,
                        ab._width,
                        ab._height,
                    )
                else:
                    box_on_baseline = OrientedBox.from_new_pose(
                        agent.box, StateSE2(state_on_path.x, state_on_path.y, state_on_path.heading)
                    )
            else:
                box_on_baseline = agent._box if fast_mode else agent.box  # don't snap if agent is stopped

            # Check for collision (stopped agents are never skipped for collisions)
            if use_fast_obb_occ:
                if not is_stopped:
                    b_tup = _box_aabb_tuple(box_on_baseline)
                    bx, by, bh, bw, bl, x0, y0, x1, y1, _ = b_tup
                    collided = False
                    for ox, oy, oh, ow, ol, ox0, oy0, ox1, oy1, obox in non_stopped_obbs:
                        if x1 < ox0 or x0 > ox1 or y1 < oy0 or y0 > oy1:
                            continue
                        if exact_mode:
                            if obb_hit_c(bx, by, bh, bw, bl, ox, oy, oh, ow, ol):
                                collided = True
                                break
                        else:
                            d = obb_dist_c(bx, by, bh, bw, bl, ox, oy, oh, ow, ol)
                            if d <= 1e-9:
                                # Confirm exact grazing/overlap with Shapely for bit-exact parity
                                if box_on_baseline.geometry.intersects(obox.geometry):
                                    collided = True
                                    break
                    if collided:
                        continue
                    non_stopped_obbs.append(b_tup)
                accepted_box_holders.append(_BoxTrackHolder(agent._metadata, box_on_baseline))
            else:
                assert init_agent_occupancy is not None
                if not is_stopped:
                    collided_vehicles_tokens = init_agent_occupancy.intersects(box_on_baseline.geometry)
                    if not set(collided_vehicles_tokens._geom_map).issubset(stopped_vehicles_tokens):
                        continue
                # Add to init_agent_occupancy for collision checking
                if fast_mode:
                    init_agent_occupancy._fast_upsert_box(tok, box_on_baseline)
                    occupancy_map._fast_upsert_box(tok, box_on_baseline)
                else:
                    init_agent_occupancy.insert(tok, box_on_baseline.geometry)
                    occupancy_map.insert(tok, box_on_baseline.geometry)

            # Project velocity into local frame
            vel_obj = agent._velocity if fast_mode else agent.velocity
            vx = float(vel_obj._x) if fast_mode else float(vel_obj.x)
            vy = float(vel_obj._y) if fast_mode else float(vel_obj.y)
            if math.isnan(vx) or math.isnan(vy):
                ego_state = scenario.get_ego_state_at_iteration(0)
                logger.debug(
                    f"Agents has nan velocity. Setting velocity to ego's velocity of "
                    f"{ego_state.dynamic_car_state.speed}"
                )
                velocity = StateVector2D(ego_state.dynamic_car_state.speed, 0.0)
            else:
                velocity = StateVector2D(math.hypot(vx, vy), 0.0)

            initial_state = IDMInitialState(
                metadata=agent._metadata if fast_mode else agent.metadata,
                tracked_object_type=agent._tracked_object_type if fast_mode else agent.tracked_object_type,
                box=box_on_baseline,
                velocity=velocity,
                path_progress=progress,
                predictions=agent._predictions if fast_mode else agent.predictions,
            )
            if fast_mode:
                rid = route.id
                if rid in lane_speed_cache:
                    seg_sl = lane_speed_cache[rid]
                else:
                    seg_sl = route.speed_limit_mps
                    lane_speed_cache[rid] = seg_sl
                if exact_mode:
                    agent_target_vel = seg_sl or target_velocity
                else:
                    target_velocity = seg_sl or target_velocity
                    agent_target_vel = target_velocity
                if rid in lane_path_cache:
                    tmpl = lane_path_cache[rid]
                else:
                    dpath = route.baseline_path.discrete_path
                    tmpl = create_path_from_se2(dpath) if dpath else None
                    if tmpl is not None and not getattr(tmpl, "_fast_enabled", False):
                        tmpl = None
                    lane_path_cache[rid] = tmpl
                prebuilt = _clone_interpolated_path_template(tmpl) if tmpl is not None else None
            else:
                if is_exact_math_mode():
                    agent_target_vel = route.speed_limit_mps or target_velocity
                else:
                    target_velocity = route.speed_limit_mps or target_velocity
                    agent_target_vel = target_velocity
                prebuilt = None
            unique_agents[tok] = IDMAgent(
                start_iteration=0,
                initial_state=initial_state,
                route=[route],
                policy=IDMPolicy(agent_target_vel, min_gap_to_lead_agent, headway_time, accel_max, decel_max),
                minimum_path_length=minimum_path_length,
                _prebuilt_path=prebuilt,
            )

    if accepted_box_holders:
        occupancy_map._fast_upsert_open_loop_boxes(accepted_box_holders, get_fast_sim_cpp_geos())

    return unique_agents, occupancy_map
