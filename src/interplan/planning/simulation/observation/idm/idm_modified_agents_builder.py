import logging
import math
from typing import List, Optional, Tuple

import numpy as np
from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.abstract_map import AbstractMap, SemanticMapLayer
from nuplan.common.maps.abstract_map_objects import LaneGraphEdgeMapObject
from nuplan.planning.metrics.utils.route_extractor import get_current_route_objects
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.simulation.observation.idm.idm_agent_manager import UniqueIDMAgents
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.occupancy_map.abstract_occupancy_map import OccupancyMap
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import (
    STRTreeOccupancyMap,
    STRTreeOccupancyMapFactory,
)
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


def _get_starting_segment_fast(
    agent: Agent, map_api: AbstractMap, need_pose: bool = False
) -> Tuple[Optional[LaneGraphEdgeMapObject], Optional[float], Optional[StateSE2]]:
    """Fast single-query starting segment lookup returning optional snapped pose to avoid double projection."""
    center = agent.center
    segments: List[LaneGraphEdgeMapObject] = map_api.get_all_map_objects(center, SemanticMapLayer.LANE)
    if not segments:
        if not map_api.is_in_layer(center, SemanticMapLayer.INTERSECTION):
            return None, None, None
        segments = map_api.get_all_map_objects(center, SemanticMapLayer.LANE_CONNECTOR)
        if not segments:
            return None, None, None

    if len(segments) == 1:
        closest_segment = segments[0]
        bl = closest_segment.baseline_path
        progress = bl.get_nearest_arc_length_from_position(center)
        nearest_pose = bl.get_nearest_pose_from_position(center.point) if need_pose else None
        return closest_segment, progress, nearest_pose

    agent_h = center.heading
    best_seg = segments[0]
    best_pose = best_seg.baseline_path.get_nearest_pose_from_position(center)
    best_diff = abs(best_pose.heading - agent_h)
    for seg in segments[1:]:
        pose = seg.baseline_path.get_nearest_pose_from_position(center)
        diff = abs(pose.heading - agent_h)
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
    if is_fast_enabled():
        seg, prog, _ = _get_starting_segment_fast(agent, map_api, need_pose=False)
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
    heading_diff = [
        segment.baseline_path.get_nearest_pose_from_position(agent.center).heading - agent.center.heading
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
            target_velocity = route.speed_limit_mps or target_velocity
            unique_agents[agent.track_token] = IDMAgent(
                start_iteration=0,
                initial_state=initial_state,
                route=[route],
                policy=IDMPolicy(target_velocity, min_gap_to_lead_agent, headway_time, accel_max, decel_max),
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

    agent: Agent
    for agent in vehicles_iter:
        # filter for only vehicles
        tok = agent.track_token
        if tok not in unique_agents:
            if not isinstance(agent, ModifiedAgent):
                continue

            is_stopped = agent.behavior == AgentBehavior.STOPPED
            if fast_mode:
                route, progress, state_on_path = _get_starting_segment_fast(
                    agent, map_api, need_pose=not is_stopped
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
                box_on_baseline = OrientedBox.from_new_pose(
                    agent.box, StateSE2(state_on_path.x, state_on_path.y, state_on_path.heading)
                )
            else:
                box_on_baseline = agent.box  # don't snap if agent is stopped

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
                occupancy_map._fast_upsert_box(tok, box_on_baseline)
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
                metadata=agent.metadata,
                tracked_object_type=agent.tracked_object_type,
                box=box_on_baseline,
                velocity=velocity,
                path_progress=progress,
                predictions=agent.predictions,
            )
            target_velocity = route.speed_limit_mps or target_velocity
            unique_agents[tok] = IDMAgent(
                start_iteration=0,
                initial_state=initial_state,
                route=[route],
                policy=IDMPolicy(target_velocity, min_gap_to_lead_agent, headway_time, accel_max, decel_max),
                minimum_path_length=minimum_path_length,
            )

    return unique_agents, occupancy_map
