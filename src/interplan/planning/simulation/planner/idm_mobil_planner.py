import logging
import math
import threading
import warnings
from copy import copy
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import shapely
from nuplan._fast.config import is_exact_math_mode, is_fast_cpp_enabled, is_fast_enabled
from nuplan._fast.exact_math import (
    _angle_diff_exact,
    algo_polyline_index_project,
    build_algo_polyline_index,
    build_exact_polyline_index,
    exact_idm_solve,
    exact_polyline_index_project,
    exact_polyline_project_point,
    exact_within_radius,
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp, get_fast_sim_cpp_geos
from nuplan._fast.occupancy import fast_square_buffer_linestring, fast_union_pair
from nuplan._fast.trajectory import build_lazy_rollout_trajectory
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObject
from nuplan.common.actor_state.state_representation import (
    Point2D,
    ProgressStateSE2,
    StateSE2,
    StateVector2D,
    TimePoint,
)
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.waypoint import Waypoint
from nuplan.common.geometry.compute import principal_value
from nuplan.common.geometry.transform import transform
from nuplan.common.maps.abstract_map_objects import LaneGraphEdgeMapObject
from nuplan.common.maps.maps_datatypes import (
    SemanticMapLayer,
    TrafficLightStatusData,
    TrafficLightStatusType,
)
from nuplan.common.maps.nuplan_map.lane import NuPlanLane
from nuplan.common.maps.nuplan_map.roadblock_connector import NuPlanRoadBlockConnector
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm.idm_states import (
    IDMAgentState,
    IDMLeadAgentState,
)
from nuplan.planning.simulation.observation.idm.utils import (
    create_path_from_se2,
    path_to_linestring,
)
from nuplan.planning.simulation.occupancy_map.abstract_occupancy_map import OccupancyMap
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import (
    STRTreeOccupancyMap,
)
from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
from nuplan.planning.simulation.path.utils import (
    convert_se2_path_to_progress_path,
    trim_path,
)
from nuplan.planning.simulation.planner.abstract_idm_planner import AbstractIDMPlanner
from nuplan.planning.simulation.planner.abstract_planner import (
    PlannerInitialization,
    PlannerInput,
)
from nuplan.planning.simulation.planner.utils.breadth_first_search import (
    BreadthFirstSearch,
)
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import (
    InterpolatedTrajectory,
)
from nuplan.planning.simulation.trajectory.predicted_trajectory import (
    PredictedTrajectory,
)
from shapely.geometry import Point, Polygon
from shapely.geometry.base import CAP_STYLE
from shapely.ops import unary_union

from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import (
    AgentBehavior,
    ModifiedAgent,
    ModifiedSceneObjectMetadata,
)
from interplan.planning.utils.agent_utils import (
    get_agent_constant_velocity_geometry,
)

warnings.filterwarnings(
    "ignore", message="(.|\n)*invalid value encountered in line_locate_point"
)

UniqueObjects = Dict[str, SceneObject]

logger = logging.getLogger(__name__)

_SHAPELY_LIB = getattr(shapely, "lib", None)
_SHAPELY_LINE_LOCATE_SCALAR = (
    getattr(_SHAPELY_LIB, "line_locate_point_scalar", None) if _SHAPELY_LIB is not None else None
)
_SHAPELY_POINTS = getattr(_SHAPELY_LIB, "points", None) if _SHAPELY_LIB is not None else None
_PT_BUF_TLS = threading.local()


class IDMMobilPlanner(AbstractIDMPlanner):
    """
    The IDM planner is composed of two parts:
        1. Path planner that constructs a route to the same road block as the goal pose.
        2. IDM policy controller to control the longitudinal movement of the ego along the planned route.
    """

    # Inherited property, see superclass.
    requires_scenario: bool = False

    def __init__(
        self,
        target_velocity: float,
        min_gap_to_lead_agent: float,
        headway_time: float,
        accel_max: float,
        decel_max: float,
        planned_trajectory_samples: int,
        planned_trajectory_sample_interval: float,
        occupancy_map_radius: float,
        politeness_factor: float,
        changing_threshold: float,
        push_lane_change: bool,
    ):
        """
        Constructor for IDMPlanner
        :param target_velocity: [m/s] Desired velocity in free traffic.
        :param min_gap_to_lead_agent: [m] Minimum relative distance to lead vehicle.
        :param headway_time: [s] Desired time headway. The minimum possible time to the vehicle in front.
        :param accel_max: [m/s^2] maximum acceleration.
        :param decel_max: [m/s^2] maximum deceleration (positive value).
        :param planned_trajectory_samples: number of elements to sample for the planned trajectory.
        :param planned_trajectory_sample_interval: [s] time interval of sequence to sample from.
        :param occupancy_map_radius: [m] The range around the ego to add objects to be considered.
        """
        super(IDMMobilPlanner, self).__init__(
            target_velocity,
            min_gap_to_lead_agent,
            headway_time,
            accel_max,
            decel_max,
            planned_trajectory_samples,
            planned_trajectory_sample_interval,
            occupancy_map_radius,
        )

        self.politeness_factor = politeness_factor
        self.changing_threshold = changing_threshold
        self.push_lane_change = push_lane_change

        self._initialized = False
        self._adj_lane_path_cache: Dict[Tuple[str, bool, bool], Tuple[InterpolatedPath, float]] = {}
        self._ego_discrete_path: Optional[List[StateSE2]] = None
        self._ego_path_by_mode: Dict[Tuple[bool, bool], InterpolatedPath] = {}
        self._lane_meta_cache: Dict[
            str, Tuple[str, Set[str], int, Tuple[Optional[LaneGraphEdgeMapObject], Optional[LaneGraphEdgeMapObject]], int]
        ] = {}
        self._lc_cache: Dict[str, Any] = {}
        self._lc_info_cache: Dict[str, Optional[Tuple[Any, bool, bool, Tuple[str, ...]]]] = {}
        self._last_starting_edge: Optional[LaneGraphEdgeMapObject] = None
        self._route_edges: List[LaneGraphEdgeMapObject] = []
        self._route_roadblock_id_set: Set[str] = set()
        self._candidate_lane_edge_id_set: Set[str] = set()
        self._step_follower_cache: Optional[
            Tuple[int, Tuple[bool, bool], List[Tuple[str, Agent, float, float, float, float]], Dict[str, Polygon]]
        ] = None

    @staticmethod
    def _mode_key() -> Tuple[bool, bool]:
        fast = is_fast_enabled()
        return (fast, is_exact_math_mode() if fast else False)

    def _ensure_ego_path_for_current_mode(self) -> None:
        """Ensure self._ego_path matches the active (NUPLAN_FAST, NUPLAN_MATH_MODE) mode."""
        if self._ego_discrete_path is None:
            return
        mkey = self._mode_key()
        cached = self._ego_path_by_mode.get(mkey)
        if cached is None:
            cached = create_path_from_se2(self._ego_discrete_path)
            self._ego_path_by_mode[mkey] = cached
        self._ego_path = cached

    def initialize(self, initialization: PlannerInitialization) -> None:
        """Inherited, see superclass."""
        self._map_api = initialization.map_api
        self._goal = initialization.mission_goal
        self._adj_lane_path_cache.clear()
        self._ego_discrete_path = None
        self._ego_path_by_mode.clear()
        self._lane_meta_cache.clear()
        self._lc_cache.clear()
        self._lc_info_cache.clear()
        self._last_starting_edge = None
        self._step_follower_cache = None
        self._initialize_route_plan(initialization.route_roadblock_ids)
        self._initialized = False
        self.false_vehicle = False

    def compute_planner_trajectory(
        self, current_input: PlannerInput
    ) -> AbstractTrajectory:
        """Inherited, see superclass."""
        fast_mode = is_fast_enabled()
        exact_mode = is_exact_math_mode() if fast_mode else False

        self.update_observations(current_input, fast_mode=fast_mode)

        # Ego current state
        ego_state, observations = current_input.history.current_state

        if not self._initialized:
            self._initialize_ego_path(ego_state)
            self._initialized = True

        # Create occupancy map
        if fast_mode:
            occupancy_map, unique_observations = self._fast_construct_occupancy_map(
                ego_state, observations, exact_mode
            )
        else:
            occupancy_map, unique_observations = self._construct_occupancy_map(
                ego_state, observations
            )

        # Traffic light handling
        traffic_light_data = current_input.traffic_light_data
        self._annotate_occupancy_map(traffic_light_data, occupancy_map, fast_mode=fast_mode)

        return self._get_planned_trajectory(
            ego_state,
            occupancy_map,
            unique_observations,
            fast_mode=fast_mode,
            exact_mode=exact_mode,
        )

    def _fast_construct_occupancy_map(
        self,
        ego_state: EgoState,
        observation: Any,
        exact_mode: bool,
    ) -> Tuple[STRTreeOccupancyMap, UniqueObjects]:
        """Fast bit-exact radius filter + open-loop box upsert (sound AABB/hypot guard for math_exact)."""
        ec = ego_state.center
        ex = float(ec.x)
        ey = float(ec.y)
        rad = float(self._occupancy_map_radius)
        unique_observations: UniqueObjects = {}
        hypot = math.hypot
        tracked_objs = observation.tracked_objects.tracked_objects
        if exact_mode:
            if rad > 0.0:
                if math.isinf(rad):
                    for det in tracked_objs:
                        dc = det._box._center
                        if math.isfinite(ex) and math.isfinite(ey) and math.isfinite(dc.x) and math.isfinite(dc.y):
                            unique_observations[det._metadata.track_token] = det
                else:
                    r_scale = max(rad, abs(ex), abs(ey), 1.0)
                    r_tol = 1e-12 * r_scale
                    r_lo = rad - r_tol
                    r_hi = rad + r_tol
                    for det in tracked_objs:
                        dc = det._box._center
                        dx = ex - dc.x
                        dy = ey - dc.y
                        if dx > r_hi or dx < -r_hi or dy > r_hi or dy < -r_hi:
                            continue
                        d = hypot(dx, dy)
                        if d < r_lo:
                            unique_observations[det._metadata.track_token] = det
                        elif d <= r_hi and exact_within_radius(ex, ey, float(dc.x), float(dc.y), rad):
                            unique_observations[det._metadata.track_token] = det
        else:
            r_tol = 1e-12 * (rad if rad > 1.0 else 1.0)
            r_hi = rad + r_tol
            for det in tracked_objs:
                dc = det._box._center
                dx = ex - dc.x
                dy = ey - dc.y
                if dx > r_hi or dx < -r_hi or dy > r_hi or dy < -r_hi:
                    continue
                d = hypot(dx, dy)
                if abs(d - rad) <= r_tol:
                    d = float(np.linalg.norm(ego_state.center.array - det.center.array))
                if d < rad:
                    unique_observations[det._metadata.track_token] = det
        occ = STRTreeOccupancyMap({})
        kept = [det for det in unique_observations.values() if det._metadata.track_token is not None]
        if kept:
            occ._fast_upsert_open_loop_boxes(kept, get_fast_sim_cpp_geos())
        return occ, unique_observations

    def update_observations(self, current_input, fast_mode: Optional[bool] = None):
        """
        Takes the vehicles in the observation of current_input and change:
            * The metadata of the vehicles so that it has the current timestamp
            * The past trajectory attribute so to include the past waypoints

        This is done to be able to calculate acceleration of agents
        """

        ego_state, observations = current_input.history.current_state

        previous_ego_state = current_input.history.ego_states[-2]
        previous_observations = current_input.history.observations[-2]
        current_states = observations.tracked_objects.tracked_objects
        previous_states = previous_observations.tracked_objects.tracked_objects

        if fast_mode is None:
            fast_mode = is_fast_enabled()

        ego_tp = TimePoint(ego_state.time_us)
        prev_ego_tp = TimePoint(previous_ego_state.time_us)
        _VEH = TrackedObjectType.VEHICLE
        _PED = TrackedObjectType.PEDESTRIAN

        if fast_mode:
            prev_by_token: Dict[str, Any] = {}
            for past in previous_states:
                ptok = past._metadata.track_token
                if ptok not in prev_by_token:
                    prev_by_token[ptok] = past

            _new = object.__new__
            _obj_setattr = object.__setattr__
            _Meta = ModifiedSceneObjectMetadata
            _WP = Waypoint
            _PT = PredictedTrajectory
            _Agent = Agent
            _ModAgent = ModifiedAgent
            _DEF_BEH = AgentBehavior.DEFAULT
            _get_prev = prev_by_token.get

            for current_state in current_states:
                otype = current_state._tracked_object_type
                if otype is not _VEH and otype is not _PED:
                    continue
                previous_state = _get_prev(current_state._metadata.track_token)
                if previous_state is None:
                    previous_state = current_state

                t_cur = type(current_state)
                t_prev = type(previous_state)
                if (t_cur is _Agent or t_cur is _ModAgent or isinstance(current_state, _Agent)) and (
                    t_prev is _Agent or t_prev is _ModAgent or isinstance(previous_state, _Agent)
                ):
                    prev_md = previous_state._metadata
                    md = _new(_Meta)
                    _obj_setattr(
                        md,
                        "__dict__",
                        {
                            "timestamp_us": ego_tp,
                            "token": prev_md.token,
                            "track_id": prev_md.track_id,
                            "track_token": prev_md.track_token,
                            "category_name": prev_md.category_name,
                            "behavior": prev_md.behavior if type(prev_md) is _Meta else _DEF_BEH,
                        },
                    )
                    wp0 = _new(_WP)
                    wp0._time_point = prev_ego_tp
                    wp0._oriented_box = previous_state._box
                    wp0._velocity = previous_state._velocity
                    wp1 = _new(_WP)
                    wp1._time_point = current_state._initial_time_stamp
                    wp1._oriented_box = current_state._box
                    wp1._velocity = current_state._velocity
                    pt = _new(_PT)
                    pt.probability = 1
                    pt.waypoints = [wp0, wp1]
                    current_state._past_trajectory = pt
                    current_state._metadata = md
                    continue

                metadata = _Meta.from_scene_object_metadata(
                    previous_state.metadata, timestamp=ego_tp
                )
                past_trajectory = _PT(
                    1,
                    [
                        _WP(prev_ego_tp, previous_state.box, previous_state.velocity),
                        _WP(current_state._initial_time_stamp, current_state.box, current_state.velocity),
                    ],
                )
                current_state.past_trajectory = past_trajectory
                current_state._metadata = metadata
            return

        prev_by_token = {}
        for past in previous_states:
            prev_by_token.setdefault(past.track_token, past)
        dynamic_types = (_VEH, _PED)

        for current_state in current_states:
            if current_state.tracked_object_type not in dynamic_types:
                continue
            previous_state = prev_by_token.get(current_state.track_token)
            if previous_state is None:
                previous_state = current_state

            metadata = ModifiedSceneObjectMetadata.from_scene_object_metadata(
                previous_state.metadata, timestamp=ego_tp
            )
            past_trajectory = PredictedTrajectory(
                1,
                [
                    Waypoint(
                        prev_ego_tp,
                        previous_state.box,
                        previous_state.velocity,
                    ),
                    Waypoint(
                        current_state._initial_time_stamp,
                        current_state.box,
                        current_state.velocity,
                    ),
                ],
            )
            current_state.past_trajectory = past_trajectory
            current_state._metadata = metadata

    def _initialize_ego_path(self, ego_state: EgoState) -> None:
        """
        Initializes the ego path from the ground truth driven trajectory
        :param ego_state: The ego state at the start of the scenario.
        """
        route_plan, _ = self._breadth_first_search(ego_state)
        ego_speed = ego_state.dynamic_car_state.rear_axle_velocity_2d.magnitude()
        speed_limit = route_plan[0].speed_limit_mps or self._policy.target_velocity
        self._policy.target_velocity = (
            speed_limit if speed_limit > ego_speed else ego_speed
        )
        discrete_path = []
        for edge in route_plan:
            discrete_path.extend(edge.baseline_path.discrete_path)
        self._ego_discrete_path = discrete_path
        self._ego_path_by_mode.clear()
        self._ego_path = create_path_from_se2(discrete_path)
        self._ego_path_by_mode[self._mode_key()] = self._ego_path
        self._ego_path_linestring = path_to_linestring(discrete_path)
        self.objective_lane = route_plan[0]

    def _initialize_lane_change(
        self,
        desired_ego_state: EgoState,
        current_ego_state: EgoState,
        current_ego_idm_state: IDMAgentState,
        occupancy_map: OccupancyMap,
        unique_observations: UniqueObjects,
    ) -> None:
        """
        Initializes the ego path to perform a lane change
        :param ego_state: The ego state at the start of the scenario.
        """
        route_plan, _ = self._breadth_first_search(desired_ego_state)
        ego_speed = (
            current_ego_state.dynamic_car_state.rear_axle_velocity_2d.magnitude()
        )
        speed_limit = route_plan[0].speed_limit_mps or self._policy.target_velocity
        self._policy.target_velocity = (
            speed_limit if speed_limit > ego_speed else ego_speed
        )
        discrete_path = []

        # -------------------------------------------------------------
        # Adding points between current ego state and desired ego state
        # -------------------------------------------------------------
        current_p_state = ProgressStateSE2(
            current_ego_state.center.x,
            current_ego_state.center.y,
            current_ego_state.center.heading,
            0,
        )
        desired_p_state = ProgressStateSE2(
            desired_ego_state.center.x
            - 0.5 * np.sign(current_ego_state.center.x - desired_ego_state.center.x),
            desired_ego_state.center.y,
            desired_ego_state.center.heading,
            0,
        )

        #TODO: add parameter to config
        # seconds while ego will continue its path until its path change lanes
        threshold_to_change = 0.5
        start_manouver_progress = (
            current_ego_idm_state.progress
            + current_ego_state.dynamic_car_state.center_velocity_2d.x
            * threshold_to_change
        )
        start_manouver_progress = min(
            self._ego_path.get_end_progress(), start_manouver_progress
        )
        start_manouver_point = self._ego_path.get_state_at_progress(
            start_manouver_progress
        )
        SM_DPS_angle = principal_value(
            math.atan2(
                desired_p_state.y - start_manouver_point.y,
                desired_p_state.x - start_manouver_point.x,
            )
        )
        start_manouver_p_state = ProgressStateSE2(
            start_manouver_point.x,
            start_manouver_point.y,
            SM_DPS_angle,
            current_ego_state.dynamic_car_state.center_velocity_2d.x
            * threshold_to_change,
        )
        # Change desired_p_state progress
        desired_p_state.progress = (
            start_manouver_p_state.distance_to(desired_ego_state.center)
            + start_manouver_p_state.progress
        )
        # Add the points from this newly created path to the discrete path
        path_from_current_to_desired = InterpolatedPath(
            [current_p_state, start_manouver_p_state, desired_p_state]
        )

        # If there are stopped vehicles in lane change's path then don't do lane change
        intersecting_agents = occupancy_map.intersects(
            self._get_expanded_ego_path_in_AL(
                current_ego_state, current_ego_idm_state, path_from_current_to_desired
            )
        )
        if intersecting_agents.size > 0 and any(
            [
                unique_observations[agent_id].velocity.magnitude() < 1
                for agent_id in intersecting_agents.get_all_ids()
                if not agent_id[:9] == "red_light"
            ]
        ):
            return False

        for progress in np.arange(0.5, desired_p_state.progress, 0.5):
            discrete_path.append(
                path_from_current_to_desired.get_state_at_progress(progress)
            )

        # Cut initial edge to start from ego_vehicle position
        initial_edge = convert_se2_path_to_progress_path(
            route_plan[0].baseline_path.discrete_path
        )
        if is_fast_enabled():
            progress_along_initial_edge = route_plan[0].baseline_path.get_nearest_arc_length_from_position(
                Point2D(float(desired_ego_state.center.x), float(desired_ego_state.center.y))
            )
        else:
            initial_edge_linestring = path_to_linestring(initial_edge)
            progress_along_initial_edge = initial_edge_linestring.project(
                Point(*desired_ego_state.center.point.array)
            )
        initial_edge = [
            StateSE2(state.x, state.y, state.heading)
            for state in initial_edge
            if state.progress >= progress_along_initial_edge
        ]

        # Add initial edge to discrete path
        discrete_path.extend(initial_edge)

        for edge in route_plan[1:]:
            discrete_path.extend(edge.baseline_path.discrete_path)
        self._ego_discrete_path = discrete_path
        self._ego_path_by_mode.clear()
        self._ego_path = create_path_from_se2(discrete_path)
        self._ego_path_by_mode[self._mode_key()] = self._ego_path
        self._ego_path_linestring = path_to_linestring(discrete_path)

        return True

    def _get_starting_edge(
        self, ego_state: EgoState, fast_mode: Optional[bool] = None
    ) -> LaneGraphEdgeMapObject:
        """
        Get the starting edge based on ego state. If a lane graph object does not contain the ego state then
        the closest one is taken instead.
        :param ego_state: Current ego state.
        :return: The curent LaneGraphEdgeMapObject.
        """
        assert (
            self._route_roadblocks is not None
        ), "_route_roadblocks has not yet been initialized. Please call the initialize() function first!"
        assert (
            len(self._route_roadblocks) >= 2
        ), "_route_roadblocks should have at least 2 elements!"

        starting_edge = None
        closest_distance = math.inf
        ego_center = ego_state.center

        if fast_mode is None:
            fast_mode = is_fast_enabled()
        if fast_mode:
            last = self._last_starting_edge
            if last is not None and last.contains_point(ego_center):
                return last
            edges_to_scan = self._route_edges or [
                lane for roadblock in self._route_roadblocks for lane in roadblock.interior_edges
            ]
            # Fast pass: check point containment without constructing ego footprint polygon
            for edge in edges_to_scan:
                if edge.contains_point(ego_center):
                    self._last_starting_edge = edge
                    return edge
            ego_geom = ego_state.car_footprint.geometry
            for edge in edges_to_scan:
                distance = edge.polygon.distance(ego_geom)
                if distance < closest_distance:
                    starting_edge = edge
                    closest_distance = distance
            assert starting_edge, "Starting edge for IDM path planning could not be found!"
            self._last_starting_edge = starting_edge
            return starting_edge

        # Check for edges in route roadblocks
        for edge in [
            lane
            for roadblock in self._route_roadblocks
            for lane in roadblock.interior_edges
        ]:
            if edge.contains_point(ego_center):
                starting_edge = edge
                break

            # In case the ego does not start on a road block
            distance = edge.polygon.distance(ego_state.car_footprint.geometry)
            if distance < closest_distance:
                starting_edge = edge
                closest_distance = distance

        assert starting_edge, "Starting edge for IDM path planning could not be found!"
        return starting_edge

    def _breadth_first_search(
        self, ego_state: EgoState
    ) -> Tuple[List[LaneGraphEdgeMapObject], bool]:
        """
        Performs iterative breath first search to find a route to the target roadblock.
        :param ego_state: Current ego state.
        :return:
            - A route starting from the given start edge
            - A bool indicating if the route is successfully found. Successful means that there exists a path
              from the start edge to an edge contained in the end roadblock. If unsuccessful a longest route is given.
        """
        assert (
            self._route_roadblocks is not None
        ), "_route_roadblocks has not yet been initialized. Please call the initialize() function first!"
        assert (
            self._candidate_lane_edge_ids is not None
        ), "_candidate_lane_edge_ids has not yet been initialized. Please call the initialize() function first!"

        starting_edge = self._get_starting_edge(ego_state)
        graph_search = BreadthFirstSearch(starting_edge, self._candidate_lane_edge_ids)
        # Target depth needs to be offset by one if the starting edge belongs to the second roadblock in the list
        offset = (
            1 if starting_edge.get_roadblock_id() == self._route_roadblocks[1].id else 0
        )
        route_plan, path_found = graph_search.search(
            self._route_roadblocks[-1], len(self._route_roadblocks[offset:])
        )

        """ if not path_found:
            logger.warning(
                "IDMPlanner could not find valid path to the target roadblock. Using longest route found instead"
            ) """

        return route_plan, path_found

    def _project_ego_path(self, px: float, py: float, fast_mode: bool, exact_mode: bool) -> float:
        """Project (px, py) onto self._ego_path using cached C++20 Exact/AlgoPolylineIndex or zero-alloc GEOS."""
        ego_path = self._ego_path
        finite_pt = math.isfinite(px) and math.isfinite(py)
        if fast_mode and finite_pt and ego_path is not None and getattr(ego_path, "_fast_enabled", False):
            xy = ego_path._xy_arr  # type: ignore[attr-defined]
            xy_valid = getattr(ego_path, "_fast_xy_finite", None)
            if xy_valid is None:
                xy_valid = bool(xy.shape[0] >= 2 and np.isfinite(xy).all())
                ego_path._fast_xy_finite = xy_valid  # type: ignore[attr-defined]
            if xy_valid:
                if exact_mode:
                    if is_fast_cpp_enabled():
                        cap = getattr(ego_path, "_fast_exact_poly_cap", None)
                        if cap is None:
                            cap = build_exact_polyline_index(xy)
                            ego_path._fast_exact_poly_cap = cap  # type: ignore[attr-defined]
                        if cap is not None:
                            res = exact_polyline_index_project(cap, px, py)
                            if res is not None:
                                return res
                    return exact_polyline_project_point(xy, px, py)
                if is_fast_cpp_enabled():
                    cap = getattr(ego_path, "_fast_algo_poly_cap", None)
                    if cap is None:
                        cap = build_algo_polyline_index(xy)
                        ego_path._fast_algo_poly_cap = cap  # type: ignore[attr-defined]
                    if cap is not None:
                        res = algo_polyline_index_project(cap, px, py)
                        if res is not None:
                            return res
        if fast_mode and finite_pt and _SHAPELY_LINE_LOCATE_SCALAR is not None and _SHAPELY_POINTS is not None:
            buf = getattr(_PT_BUF_TLS, "buf", None)
            if buf is None:
                buf = np.empty(2, dtype=np.float64)
                _PT_BUF_TLS.buf = buf
            buf[0] = px
            buf[1] = py
            return float(_SHAPELY_LINE_LOCATE_SCALAR(self._ego_path_linestring, _SHAPELY_POINTS(buf, 0)))
        return float(self._ego_path_linestring.project(Point(px, py)))

    def _get_lane_meta(
        self, lane: LaneGraphEdgeMapObject
    ) -> Tuple[str, Set[str], int, Tuple[Optional[LaneGraphEdgeMapObject], Optional[LaneGraphEdgeMapObject]], int]:
        """Cache static lane metadata (parent id, sibling interior ids, adjacent edges, lane index)."""
        cached = self._lane_meta_cache.get(lane.id)
        if cached is not None:
            return cached
        parent = lane.parent
        parent_id = parent.id
        interior = parent.interior_edges
        interior_ids = {e.id for e in interior}
        adj = lane.adjacent_edges
        lane_idx = lane.index if isinstance(lane, NuPlanLane) else -1
        meta = (parent_id, interior_ids, len(interior), adj, lane_idx)
        self._lane_meta_cache[lane.id] = meta
        return meta

    def _get_planned_trajectory(
        self,
        ego_state: EgoState,
        occupancy_map: OccupancyMap,
        unique_observations: UniqueObjects,
        fast_mode: Optional[bool] = None,
        exact_mode: Optional[bool] = None,
    ) -> InterpolatedTrajectory:
        """
        Plan a trajectory w.r.t. the occupancy map.
        :param ego_state: EgoState at current iteration.
        :param occupancy_map: OccupancyMap containing all objects in the scene.
        :param unique_observations: A mapping between the object token and the object itself.
        :return: A trajectory representing the predicted ego's position in future.
        """
        assert (
            self._ego_path_linestring
        ), "_ego_path_linestring has not yet been initialized. Please call the initialize() function first!"

        if fast_mode is None:
            fast_mode = is_fast_enabled()
        if exact_mode is None:
            exact_mode = is_exact_math_mode() if fast_mode else False
        mkey = (fast_mode, exact_mode)
        if self._ego_discrete_path is not None:
            cached_ep = self._ego_path_by_mode.get(mkey)
            if cached_ep is None:
                cached_ep = create_path_from_se2(self._ego_discrete_path)
                self._ego_path_by_mode[mkey] = cached_ep
            self._ego_path = cached_ep
        self._step_follower_cache = None

        # Extract ego IDM state
        ec = ego_state.center
        ego_progress = self._project_ego_path(float(ec.x), float(ec.y), fast_mode, exact_mode)
        ego_idm_state = IDMAgentState(
            progress=ego_progress,
            velocity=ego_state.dynamic_car_state.center_velocity_2d.x,
        )
        vehicle_parameters = ego_state.car_footprint.vehicle_parameters

        # Initialize planned trajectory with current state
        current_time_point = ego_state.time_point
        projected_ego_state = self._idm_state_to_ego_state(
            ego_idm_state, current_time_point, vehicle_parameters
        )
        planned_trajectory: List[EgoState] = [projected_ego_state]
        lane_change_initialized = False

        current_lane = self._get_starting_edge(ego_state, fast_mode=fast_mode)

        if fast_mode:
            cur_parent_id, cur_interior_ids, cur_num_interior, adjacent_lanes, cur_lane_idx = self._get_lane_meta(
                current_lane
            )
            if self.objective_lane.id not in cur_interior_ids:
                self.objective_lane = current_lane
        else:
            cur_parent_id = ""
            cur_num_interior = 0
            cur_lane_idx = -1
            # When crossing from one lane to outgoing lane -> update objective lane
            if self.objective_lane.id not in [
                lane.id for lane in current_lane.parent.interior_edges
            ]:
                self.objective_lane = current_lane

        # False vehicle that incentivize the vehicle braking to make a lane change ------------
        if self.false_vehicle:
            false_vehicle_progress = min(
                ego_idm_state.progress + 10, self._ego_path.get_end_progress()
            )
            false_vehicle_state = self._ego_path.get_state_at_progress(
                false_vehicle_progress
            )
            false_vehicle_state = StateSE2(
                false_vehicle_state.x,
                false_vehicle_state.y,
                false_vehicle_state.heading,
            )  # Progress state isn't hashable
            if fast_mode:
                false_vehicle_in_lane_progress = current_lane.baseline_path.get_nearest_arc_length_from_position(
                    false_vehicle_state
                )
            else:
                false_vehicle_in_lane_progress = (
                    current_lane.baseline_path.linestring.line_locate_point(
                        Point(*false_vehicle_state)
                    )
                )
            meters_until_intersection = (
                current_lane.baseline_path.length - false_vehicle_in_lane_progress
            )
            false_vehicle_velocity = StateVector2D(
                (meters_until_intersection / current_lane.baseline_path.length)
                * self._policy.target_velocity,
                0,
            )
            ego_OB = ego_state.car_footprint
            false_vehicle_OB = OrientedBox(
                false_vehicle_state, ego_OB.length, ego_OB.width, ego_OB.height
            )
            if fast_mode and isinstance(occupancy_map, STRTreeOccupancyMap):
                occupancy_map._fast_upsert_box("false_vehicle", false_vehicle_OB)
            else:
                occupancy_map.insert("false_vehicle", false_vehicle_OB.geometry)
            unique_observations["false_vehicle"] = Agent(
                TrackedObjectType.VEHICLE,
                false_vehicle_OB,
                false_vehicle_velocity,
                ego_state.scene_object_metadata,
            )

        # ----------------------------------------------
        # LANE CHANGE
        # ----------------------------------------------

        # Project ego state to adjacent lanes
        if not fast_mode:
            adjacent_lanes = current_lane.adjacent_edges
        navigation_benefit_of_changing_lane = [-1, -1]

        is_cur_nuplan_lane = isinstance(current_lane, NuPlanLane)
        if is_cur_nuplan_lane and (
            cur_num_interior > 1 if fast_mode else len(current_lane.parent.interior_edges) > 1
        ):
            assert adjacent_lanes[0] or adjacent_lanes[1], "Did not find starting edge"

        is_lane_change_happening_cached: Optional[bool] = None
        incentive_criterion: Optional[List[float]] = None
        for right_bool, adjacent_lane in enumerate(
            adjacent_lanes
        ):  # Right bool: 0-> Left / 1-> Right
            if not adjacent_lane:
                continue

            # Conditions to consider lane change (invariant across left/right adjacent lanes)
            if is_lane_change_happening_cached is None or not fast_mode:
                position_in_baseline = (
                    self.objective_lane.baseline_path.get_nearest_pose_from_position(
                        ego_state.center
                    )
                )
                is_lane_change_happening = (
                    position_in_baseline.distance_to(ego_state.center) > 0.5
                    or principal_value(
                        abs(position_in_baseline.heading - ego_state.center.heading)
                    )
                    > 0.1
                )
                is_lane_change_happening_cached = is_lane_change_happening
            else:
                is_lane_change_happening = is_lane_change_happening_cached

            if fast_mode:
                dist_row = self._distances_to_lane_on_route[cur_parent_id]
                adj_idx = self._get_lane_meta(adjacent_lane)[4]
                navigation_benefit_of_changing_lane[right_bool] = (
                    dist_row[cur_lane_idx - 1] - dist_row[adj_idx - 1]
                )
            else:
                navigation_benefit_of_changing_lane[right_bool] = (
                    self._distances_to_lane_on_route[current_lane.parent.id][
                        current_lane.index - 1
                    ]
                    - self._distances_to_lane_on_route[current_lane.parent.id][
                        adjacent_lane.index - 1
                    ]
                )
            does_adjacent_lane_leads_to_route = (
                not navigation_benefit_of_changing_lane[right_bool] < 0
            )

            if (
                is_cur_nuplan_lane
                and not is_lane_change_happening
                and does_adjacent_lane_leads_to_route
            ):
                if incentive_criterion is None:
                    # Initializations -------------------------------------------------------------
                    incentive_criterion = [
                        -1000,
                        -1000,
                    ]  # [Left lane change, Right lane change]
                    # Calculate ac
                    leading_agent_cur = self._get_leading_object(
                        ego_idm_state, ego_state, occupancy_map, unique_observations
                    )
                    new_vel_ac = self._solve_idm_step_velocity(
                        ego_idm_state.velocity,
                        leading_agent_cur,
                        self._planned_trajectory_sample_interval,
                        exact_mode=exact_mode,
                        fast_mode=fast_mode,
                    )
                    ac = (
                        new_vel_ac - ego_idm_state.velocity
                    ) / self._planned_trajectory_sample_interval
                    ac_tilde = [None, None]
                    an = [None, None]
                    an_tilde = [None, None]
                    ego_state_in_adjacent = [
                        None,
                        None,
                    ]  # Ego state if ego would be in adjacent lane with the same progress
                    ego_idm_state_in_adjacent = [None, None]

                    # Calculate parameters in current ego lane: ao and ao_tilde -----------------------------------

                    # Reuse leading_agent_cur (identical inputs) rather than querying occupancy map twice
                    leading_agent = copy(leading_agent_cur)
                    # Get follower agent of ego vehicle
                    follower_idm_state, follower_state = self._get_follower_agent(
                        ego_state, occupancy_map, unique_observations, fast_mode=fast_mode, exact_mode=exact_mode
                    )

                    if follower_state:
                        # Since the progress of both follower and leader are based on distance with respect to ego vehicle
                        leading_agent.progress += follower_idm_state.progress
                        # Use IDM equation with follower as the target vehicle
                        new_follower_vel = self._solve_idm_step_velocity(
                            follower_state.velocity.magnitude(),
                            leading_agent,
                            self._planned_trajectory_sample_interval,
                            exact_mode=exact_mode,
                            fast_mode=fast_mode,
                        )

                        ao_tilde = (
                            new_follower_vel
                            - follower_idm_state.velocity
                        ) / self._planned_trajectory_sample_interval

                        ao = (
                            follower_idm_state.velocity
                            - follower_state.previous_state.velocity.magnitude()
                        ) / (
                            ego_state.time_us
                            - follower_state.previous_state.time_point.time_s
                        )
                        # Using ego state to retrieve time information since when the observations get updated, the timestamp info
                        # of the metadata doesn't get updated
                    else:
                        ao = 0
                        ao_tilde = 0

                # Ego States in adjacent
                ego_state_in_adjacent[
                    right_bool
                ]: StateSE2 = adjacent_lane.baseline_path.get_nearest_pose_from_position(
                    projected_ego_state.center
                )
                if fast_mode:
                    ego_progress_in_adjacent = adjacent_lane.baseline_path.get_nearest_arc_length_from_position(
                        ego_state_in_adjacent[right_bool]
                    )
                else:
                    ego_progress_in_adjacent = (
                        adjacent_lane.baseline_path.linestring.project(
                            Point(*ego_state_in_adjacent[right_bool].point.array)
                        )
                    )
                ego_idm_state_in_adjacent[right_bool] = IDMAgentState(
                    ego_progress_in_adjacent,
                    ego_state.dynamic_car_state.center_velocity_2d.x,
                )

                ego_state_in_adjacent[right_bool] = EgoState.build_from_center(
                    center=ego_state_in_adjacent[right_bool],
                    center_velocity_2d=StateVector2D(
                        ego_idm_state_in_adjacent[right_bool].velocity, 0
                    ),
                    center_acceleration_2d=ego_state.dynamic_car_state.center_acceleration_2d,
                    tire_steering_angle=0.0,
                    time_point=current_time_point,
                    vehicle_parameters=vehicle_parameters,
                )
                leading_adjacent_agent = self._get_leading_object_in_AL(
                    ego_idm_state_in_adjacent[right_bool],
                    ego_state_in_adjacent[right_bool],
                    occupancy_map,
                    unique_observations,
                    adjacent_lane,
                    fast_mode=fast_mode,
                    exact_mode=exact_mode,
                )

                # If ego agent is coliding if it changes now, then automatically incentive criterion = 0
                if leading_adjacent_agent.progress == 0:
                    incentive_criterion[right_bool] = 0
                    continue
                elif (
                    leading_adjacent_agent.progress < 1
                ):  # Calculate new IDM step if relative distance < 1 m
                    new_vel_adj = (
                        ego_idm_state.velocity
                        + self._planned_trajectory_sample_interval
                        * -self._policy._decel_max
                    )
                else:  # Normal IDM calculation
                    new_vel_adj = self._solve_idm_step_velocity(
                        ego_idm_state.velocity,
                        leading_adjacent_agent,
                        self._planned_trajectory_sample_interval,
                        exact_mode=exact_mode,
                        fast_mode=fast_mode,
                    )

                ac_tilde[right_bool] = (
                    new_vel_adj - ego_idm_state.velocity
                ) / self._planned_trajectory_sample_interval

                # Calculate incentive criterion before politeness
                incentive_criterion[right_bool] = ac_tilde[right_bool] - ac

                # Getting the follower vehicle in adjacent lane
                follower_idm_state, follower_state = self._get_follower_agent(
                    ego_state_in_adjacent[right_bool],
                    occupancy_map,
                    unique_observations,
                    fast_mode=fast_mode,
                    exact_mode=exact_mode,
                )
                if follower_idm_state:
                    # State of follower in left lane if ego vehicle change lanes
                    new_follower_vel = self._solve_idm_step_velocity(
                        follower_idm_state.velocity,
                        IDMLeadAgentState(
                            follower_idm_state.progress, ego_idm_state.velocity, 0
                        ),
                        self._planned_trajectory_sample_interval,
                        exact_mode=exact_mode,
                        fast_mode=fast_mode,
                    )

                    an_tilde[right_bool] = (
                        new_follower_vel - follower_idm_state.velocity
                    ) / self._planned_trajectory_sample_interval

                    # Acceleration of follower vehicle in adjacent lane without lane change
                    an[right_bool] = (
                        follower_idm_state.velocity
                        - follower_state.previous_state.velocity.magnitude()
                    ) / (
                        ego_state.time_us
                        - follower_state.previous_state.time_point.time_s
                    )
                    # Using ego state to retrieve time information since when the observations get updated, the timestamp info
                    # of the metadata doesn't get updated
                else:
                    an_tilde[right_bool] = 0
                    an[right_bool] = 0

                # Calculate complete Incentive Criterion
                incentive_criterion[right_bool] += self.politeness_factor * (
                    an_tilde[right_bool] - an[right_bool] + ao_tilde - ao
                )
            elif does_adjacent_lane_leads_to_route:
                self.false_vehicle = False

        if incentive_criterion is not None:
            max_incentive_criterion = max(
                enumerate(incentive_criterion), key=lambda x: x[1]
            )
            if max_incentive_criterion[1] >= self.changing_threshold:
                self.objective_lane = adjacent_lanes[max_incentive_criterion[0]]
                desired_ego_state_in_adjacent = self._get_ego_state_after_lane_change(
                    ego_state_in_adjacent[max_incentive_criterion[0]],
                    ego_idm_state_in_adjacent[max_incentive_criterion[0]],
                    adjacent_lanes[max_incentive_criterion[0]],
                )
                success = self._initialize_lane_change(
                    desired_ego_state_in_adjacent,
                    ego_state,
                    ego_idm_state,
                    occupancy_map,
                    unique_observations,
                )
                if success:
                    ego_idm_state.progress = 0
                    planned_trajectory = [ego_state]
                    lane_change_initialized = True
                    self.false_vehicle = False
            elif (
                navigation_benefit_of_changing_lane[max_incentive_criterion[0]] > 0
                and not is_lane_change_happening
                and self.push_lane_change
            ):
                # If you have to do a lane change but you can't: slow down the vehicle -------------
                self.false_vehicle = True

        # Fast C++20 rollout for the 16-sample IDM horizon (reusing nuplan-devkitX kernels!)
        if (
            fast_mode
            and not lane_change_initialized
            and self._planned_trajectory_samples >= 1
            and isinstance(occupancy_map, STRTreeOccupancyMap)
            and self._ego_path is not None
            and getattr(self._ego_path, "_fast_enabled", False)
            and type(self._policy) is IDMPolicy
            and "solve_forward_euler_idm_policy" not in self._policy.__dict__
        ):
            rollout_traj = self._fast_cpp_rollout(
                ego_state=ego_state,
                ego_idm_state=ego_idm_state,
                current_time_point=current_time_point,
                vehicle_parameters=vehicle_parameters,
                occupancy_map=occupancy_map,
                unique_observations=unique_observations,
                exact_mode=exact_mode,
            )
            if rollout_traj is not None:
                return rollout_traj

        # Propagate planned trajectory for set number of samples
        step_dt_us = (
            round(self._planned_trajectory_sample_interval * 1e6)
            if exact_mode
            else int(self._planned_trajectory_sample_interval * 1e6)
        )
        for _ in range(self._planned_trajectory_samples):
            # Propagate IDM state w.r.t. selected leading agent
            leading_agent = self._get_leading_object(
                ego_idm_state, ego_state, occupancy_map, unique_observations
            )
            self._propagate(
                ego_idm_state, leading_agent, self._planned_trajectory_sample_interval
            )

            # Convert IDM state back to EgoState
            current_time_point += TimePoint(step_dt_us)
            ego_state = self._idm_state_to_ego_state(
                ego_idm_state, current_time_point, vehicle_parameters
            )

            planned_trajectory.append(ego_state)

        return InterpolatedTrajectory(planned_trajectory)

    def _solve_idm_step_velocity(
        self,
        velocity: float,
        lead_agent: IDMLeadAgentState,
        dt: float,
        exact_mode: bool = False,
        fast_mode: Optional[bool] = None,
    ) -> float:
        """Dual-mode single-step IDM velocity evaluation (exact ODE in math_exact, Euler in algo_exact)."""
        pol = self._policy
        if fast_mode is None:
            fast_mode = is_fast_enabled()
        if fast_mode and type(pol) is IDMPolicy and "solve_forward_euler_idm_policy" not in pol.__dict__:
            if exact_mode:
                _dp, nv = exact_idm_solve(
                    0.0,
                    float(velocity),
                    float(lead_agent.progress),
                    float(lead_agent.velocity),
                    float(lead_agent.length_rear),
                    float(pol._target_velocity),
                    float(pol._min_gap_to_lead_agent),
                    float(pol._headway_time),
                    float(pol._accel_max),
                    float(pol._decel_max),
                    float(dt),
                )
                return float(nv)
            v = float(velocity)
            tv = float(pol._target_velocity)
            mg = float(pol._min_gap_to_lead_agent)
            ht = float(pol._headway_time)
            amax = float(pol._accel_max)
            dmax = float(pol._decel_max)
            s_star = mg + v * ht + (v * (v - lead_agent.velocity)) / (2.0 * math.sqrt(amax * dmax))
            s_alpha = max(lead_agent.progress - lead_agent.length_rear, mg)
            v_dot = amax * (1.0 - (v / tv) ** 4 - (s_star / s_alpha) ** 2)
            return float(v + dt * min(max(-dmax, v_dot), amax))
        return float(
            pol.solve_forward_euler_idm_policy(
                IDMAgentState(0, velocity), lead_agent, dt
            ).velocity
        )

    def _fast_cpp_rollout(
        self,
        ego_state: EgoState,
        ego_idm_state: IDMAgentState,
        current_time_point: TimePoint,
        vehicle_parameters: Any,
        occupancy_map: STRTreeOccupancyMap,
        unique_observations: UniqueObjects,
        exact_mode: bool,
    ) -> Optional[InterpolatedTrajectory]:
        """Execute the 16-step IDM rollout in C++20 via nuplan-devkitX."""
        n_samples = self._planned_trajectory_samples
        n_tot = n_samples + 1
        pol = self._policy
        ego_fp = ego_state.car_footprint
        ec0 = ego_fp._center
        ego_path = self._ego_path
        lo = ego_path._start_progress  # type: ignore[attr-defined]
        hi = ego_path._end_progress  # type: ignore[attr-defined]
        ego_progress = float(ego_idm_state.progress)
        dt_us = int(self._planned_trajectory_sample_interval * 1e6)

        if exact_mode:
            cpp_mod = get_fast_sim_cpp()
            rollout_exact = getattr(cpp_mod, "idm_planner_rollout_exact_c", None) if cpp_mod is not None else None
            if rollout_exact is None:
                return None
            fidx = occupancy_map._get_fast_index()
            fidx._sync_mode()
            times_us = np.empty(n_tot, dtype=np.int64)
            linear = np.empty((n_tot, 8), dtype=np.float64)
            headings = np.empty(n_tot, dtype=np.float64)
            centers = np.empty((n_tot, 2), dtype=np.float64)
            bp0 = lo if not (ego_progress > lo) else (hi if ego_progress > hi else ego_progress)
            nx0, ny0, nh0 = ego_path._fast_interp_pose(bp0)  # type: ignore[attr-defined]
            r = float(vehicle_parameters.rear_axle_to_center)
            linear[0, 0] = float(current_time_point.time_us)
            linear[0, 1] = nx0 - r * math.cos(nh0)
            linear[0, 2] = ny0 - r * math.sin(nh0)
            linear[0, 3] = float(ego_idm_state.velocity)
            linear[0, 4:] = 0.0
            headings[0] = nh0
            centers[0, 0] = nx0
            centers[0, 1] = ny0
            pre_cap = getattr(ego_path, "_fast_pre_segs_cap", None)
            q_hw_ego = 0.5 * float(ego_fp._width)
            if pre_cap is None or getattr(ego_path, "_fast_pre_segs_hw", None) != q_hw_ego:
                build_pre = getattr(cpp_mod, "build_precomputed_path_segments_c", None)
                if build_pre is not None:
                    pre_cap = build_pre(ego_path._xy_arr, q_hw_ego)  # type: ignore[attr-defined]
                    ego_path._fast_pre_segs_cap = pre_cap  # type: ignore[attr-defined]
                    ego_path._fast_pre_segs_hw = q_hw_ego  # type: ignore[attr-defined]
            times_list, needs_unwrap = rollout_exact(
                n_samples,
                float(self._planned_trajectory_sample_interval),
                int(current_time_point.time_us),
                ego_progress,
                float(ego_idm_state.velocity),
                float(ec0.x),
                float(ec0.y),
                float(ec0.heading),
                float(ego_fp._width),
                float(ego_fp._length),
                r,
                float(pol._target_velocity),
                float(pol._min_gap_to_lead_agent),
                float(pol._headway_time),
                float(pol._accel_max),
                float(pol._decel_max),
                float(self._planned_horizon),
                ego_path._progress_arr,  # type: ignore[attr-defined]
                ego_path._xy_arr,  # type: ignore[attr-defined]
                getattr(ego_path, "_h_raw_arr", ego_path._h_unwrapped_arr),  # type: ignore[attr-defined]
                lo,
                hi,
                len(fidx.ids),
                fidx._cpp_state,
                self._red_light_token,
                unique_observations,
                Agent,
                times_us,
                linear,
                headings,
                centers,
                pre_cap,
                self._ego_token,
                fidx.get_exact_cache_cap(cpp_mod),
            )
            return build_lazy_rollout_trajectory(
                InterpolatedTrajectory,
                None,
                times_us,
                times_list,
                linear,
                headings,
                centers,
                needs_unwrap,
                vehicle_parameters,
                current_time_point,
            )

        cpp_mod = get_fast_sim_cpp_geos()
        rollout_c = getattr(cpp_mod, "idm_planner_rollout_c", None) if cpp_mod is not None else None
        if rollout_c is None:
            return None
        fidx = occupancy_map._get_fast_index()
        fidx._sync_mode()
        times_us = np.empty(n_tot, dtype=np.int64)
        linear = np.empty((n_tot, 8), dtype=np.float64)
        headings = np.empty(n_tot, dtype=np.float64)
        centers = np.empty((n_tot, 2), dtype=np.float64)
        res = rollout_c(
            ego_path._progress_arr,  # type: ignore[attr-defined]
            ego_path._xy_arr,  # type: ignore[attr-defined]
            ego_path._h_unwrapped_arr,  # type: ignore[attr-defined]
            lo,
            hi,
            ego_progress,
            float(ego_idm_state.velocity),
            int(current_time_point.time_us),
            dt_us,
            float(self._planned_trajectory_sample_interval),
            float(self._planned_horizon),
            float(pol._target_velocity),
            float(pol._min_gap_to_lead_agent),
            float(pol._headway_time),
            float(pol._accel_max),
            float(pol._decel_max),
            float(ec0.x),
            float(ec0.y),
            float(ec0.heading),
            float(ego_fp._width),
            float(ego_fp._length),
            float(vehicle_parameters.rear_axle_to_center),
            n_samples,
            len(fidx.ids),
            self._ego_token,
            self._red_light_token,
            fidx._cpp_state,
            unique_observations,
            Agent,
            np.hypot,
            times_us,
            linear,
            headings,
            centers,
            0.005,
        )
        if len(res) == 3:
            times_list, needs_unwrap, lazy_delta = res
            fidx.lazy_count += lazy_delta
            return build_lazy_rollout_trajectory(
                InterpolatedTrajectory,
                None,
                times_us,
                times_list,
                linear,
                headings,
                centers,
                needs_unwrap,
                vehicle_parameters,
                current_time_point,
            )
        fidx.lazy_count += res[1]
        return None

    def _get_ego_state_after_lane_change(
        self,
        ego_state_in_adjacent: EgoState,
        ego_idm_state_in_adjacent: IDMAgentState,
        adjacent_lane: NuPlanLane,
    ):
        """
        TODO
        """
        distance_to_change_lane = max(
            ego_idm_state_in_adjacent.velocity * 1, 1
        )  # TODO add to config
        # Calculate desired ego state after lane change
        adjacent_lane_path = InterpolatedPath(
            convert_se2_path_to_progress_path(adjacent_lane.baseline_path.discrete_path)
        )
        desired_progress = ego_idm_state_in_adjacent.progress + distance_to_change_lane
        desired_progress = min(desired_progress, adjacent_lane_path.get_end_progress())
        desired_progress_state = adjacent_lane_path.get_state_at_progress(
            desired_progress
        )
        desired_ego_state_in_adjacent = EgoState.build_from_center(
            center=StateSE2(
                desired_progress_state.x,
                desired_progress_state.y,
                desired_progress_state.heading,
            ),
            center_velocity_2d=StateVector2D(ego_idm_state_in_adjacent.velocity, 0),
            center_acceleration_2d=ego_state_in_adjacent.dynamic_car_state.center_acceleration_2d,
            tire_steering_angle=0.0,
            time_point=ego_state_in_adjacent.time_point,
            vehicle_parameters=ego_state_in_adjacent.car_footprint.vehicle_parameters,
        )
        return desired_ego_state_in_adjacent

    def _get_ego_path_in_adjacent_lane(
        self,
        lane: LaneGraphEdgeMapObject,
        ego_idm_state: IDMAgentState,
        mkey: Optional[Tuple[bool, bool]] = None,
    ) -> InterpolatedPath:
        """
        Do a graph search to return an ego path beginning from adjacent lane (cached per lane.id and mode).
        :return: An interpolated path representing the ego's path.
        """
        if mkey is None:
            mkey = self._mode_key()
        cache_key = (lane.id, mkey[0], mkey[1])
        cached = self._adj_lane_path_cache.get(cache_key)
        if cached is not None:
            adj_path, incoming_len = cached
            ego_idm_state.progress += incoming_len
            return adj_path

        incoming = lane.incoming_edges[0]
        graph_search = BreadthFirstSearch(
            incoming, self._candidate_lane_edge_ids
        )
        # Target depth needs to be offset by one if the starting edge belongs to the second roadblock in the list
        offset = 1 if lane.get_roadblock_id() == self._route_roadblocks[1].id else 0
        route_plan, _ = graph_search.search(
            self._route_roadblocks[-1], len(self._route_roadblocks[offset:])
        )
        discrete_adjacent_ego_path = []
        for lane_in_route in route_plan:
            discrete_adjacent_ego_path.extend(lane_in_route.baseline_path.discrete_path)
        incoming_len = float(incoming.baseline_path.length)
        if mkey[0]:
            adj_path = create_path_from_se2(discrete_adjacent_ego_path)
        else:
            adj_path = InterpolatedPath(
                convert_se2_path_to_progress_path(discrete_adjacent_ego_path)
            )
        self._adj_lane_path_cache[cache_key] = (adj_path, incoming_len)
        # Adjacent ego path starts from previous lane so its length has to be added to ego idm state
        ego_idm_state.progress += incoming_len
        return adj_path

    def _get_expanded_ego_path_in_AL(
        self,
        ego_state: EgoState,
        ego_idm_state: IDMAgentState,
        adjacent_ego_path: InterpolatedPath,
    ) -> Polygon:
        """
        Returns the ego's expanded path in an adjacent lane as a Polygon.
        :return: A polygon representing the ego's path.
        """
        ego_footprint = ego_state.car_footprint
        if is_fast_enabled() and getattr(adjacent_ego_path, "_fast_enabled", False):
            lo = adjacent_ego_path._start_progress  # type: ignore[attr-defined]
            hi = adjacent_ego_path._end_progress  # type: ignore[attr-defined]
            p = ego_idm_state.progress
            start_p = lo if not (p > lo) else (hi if p > hi else p)
            ep_raw = p + abs(self._policy._target_velocity) * self._planned_horizon
            end_p = lo if not (ep_raw > lo) else (hi if ep_raw > hi else ep_raw)
            pts_xy = adjacent_ego_path._fast_trim_xy(start_p, end_p)  # type: ignore[attr-defined]
            expanded_path = fast_square_buffer_linestring(pts_xy, ego_footprint._width / 2)
            return fast_union_pair(expanded_path, ego_footprint.geometry)

        path_to_go = trim_path(
            adjacent_ego_path,
            max(
                adjacent_ego_path.get_start_progress(),
                min(ego_idm_state.progress, adjacent_ego_path.get_end_progress()),
            ),
            max(
                adjacent_ego_path.get_start_progress(),
                min(
                    ego_idm_state.progress
                    + abs(self._policy.target_velocity) * self._planned_horizon,
                    adjacent_ego_path.get_end_progress(),
                ),
            ),
        )
        expanded_path = path_to_linestring(path_to_go).buffer(
            (ego_footprint.width / 2), cap_style=CAP_STYLE.square
        )
        return unary_union([expanded_path, ego_state.car_footprint.geometry])

    def _get_leading_object_in_AL(
        self,
        ego_idm_state: IDMAgentState,
        ego_state: EgoState,
        occupancy_map: OccupancyMap,
        unique_observations: UniqueObjects,
        lane: LaneGraphEdgeMapObject,
        fast_mode: Optional[bool] = None,
        exact_mode: Optional[bool] = None,
    ) -> IDMLeadAgentState:
        """
        Get the most suitable leading object based on the occupancy map.
        :param ego_idm_state: The ego's IDM state at current iteration.
        :param ego_state: EgoState at current iteration.
        :param occupancy_map: OccupancyMap containing all objects in the scene.
        :param unique_observations: A mapping between the object token and the object itself.
        """
        ego_idm_state = copy(ego_idm_state)
        if fast_mode is None:
            fast_mode = is_fast_enabled()
        if exact_mode is None:
            exact_mode = is_exact_math_mode() if fast_mode else False

        adjacent_ego_path = self._get_ego_path_in_adjacent_lane(
            lane, ego_idm_state, mkey=(fast_mode, exact_mode)
        )
        if (
            fast_mode
            and isinstance(occupancy_map, STRTreeOccupancyMap)
            and getattr(adjacent_ego_path, "_fast_enabled", False)
        ):
            cpp_mod = get_fast_sim_cpp() if exact_mode else get_fast_sim_cpp_geos()
            if cpp_mod is not None or exact_mode:
                lo = adjacent_ego_path._start_progress  # type: ignore[attr-defined]
                hi = adjacent_ego_path._end_progress  # type: ignore[attr-defined]
                p = ego_idm_state.progress
                start_p = lo if not (p > lo) else (hi if p > hi else p)
                ep_raw = p + abs(self._policy._target_velocity) * self._planned_horizon
                end_p = lo if not (ep_raw > lo) else (hi if ep_raw > hi else ep_raw)
                ego_fp = ego_state.car_footprint
                nearest_res = occupancy_map._fast_planner_corridor_query_nearest_path(
                    ego_token=self._ego_token,
                    ego_path=adjacent_ego_path,
                    start_p=start_p,
                    end_p=end_p,
                    q_half_w=ego_fp._width / 2,
                    ego_box=ego_fp.oriented_box,
                    cpp_mod=cpp_mod,
                )
                if nearest_res is not None:
                    nearest_id, _nearest_poly, relative_distance = nearest_res
                    if self._red_light_token in nearest_id:
                        return self._get_red_light_leading_idm_state(relative_distance)
                    return self._get_leading_idm_agent(
                        ego_state, unique_observations[nearest_id], relative_distance
                    )
                return self._get_free_road_leading_idm_state_in_adjacent(
                    ego_state, ego_idm_state, adjacent_ego_path
                )

        expanded_ego_path_in_adjacent_lane = self._get_expanded_ego_path_in_AL(
            ego_state, ego_idm_state, adjacent_ego_path
        )
        intersecting_agents = occupancy_map.intersects(
            expanded_ego_path_in_adjacent_lane
        )
        # Check if there are agents intersecting the ego's baseline
        if intersecting_agents.size > 0:
            # Extract closest object
            intersecting_agents.insert(
                self._ego_token, ego_state.car_footprint.geometry
            )
            (
                nearest_id,
                nearest_agent_polygon,
                relative_distance,
            ) = intersecting_agents.get_nearest_entry_to(self._ego_token)

            # Red light at intersection
            if self._red_light_token in nearest_id:
                return self._get_red_light_leading_idm_state(relative_distance)

            # An agent is the leading agent
            return self._get_leading_idm_agent(
                ego_state, unique_observations[nearest_id], relative_distance
            )

        else:
            # No leading agent
            return self._get_free_road_leading_idm_state_in_adjacent(
                ego_state, ego_idm_state, adjacent_ego_path
            )

    def _get_free_road_leading_idm_state_in_adjacent(
        self,
        ego_state: EgoState,
        ego_idm_state: IDMAgentState,
        adjacent_ego_path: InterpolatedPath,
    ) -> IDMLeadAgentState:
        """
        Returns a lead IDM agent state when there is no leading agent.
        :return: A IDM lead agents state.
        """
        projected_velocity = 0.0
        relative_distance = (
            adjacent_ego_path.get_end_progress() - ego_idm_state.progress
        )
        length_rear = ego_state.car_footprint.length / 2
        return IDMLeadAgentState(
            progress=relative_distance,
            velocity=projected_velocity,
            length_rear=length_rear,
        )

    def _get_follower_agent(
        self,
        ego_state: EgoState,
        occupancy_map: OccupancyMap,
        unique_observations: UniqueObjects,
        fast_mode: Optional[bool] = None,
        exact_mode: Optional[bool] = None,
    ) -> Tuple[IDMLeadAgentState, Agent]:
        """
        Get the nearest following agent whose constant-velocity swept corridor intersects ego's footprint.
        """
        if fast_mode is None:
            fast_mode = is_fast_enabled()
        if fast_mode:
            if exact_mode is None:
                exact_mode = is_exact_math_mode()
            obs_key = id(unique_observations)
            mkey = (fast_mode, exact_mode)
            cached = self._step_follower_cache
            if cached is None or cached[0] != obs_key or cached[1] != mkey:
                entries: List[Tuple[str, Agent, float, float, float, float]] = []
                _Agent = Agent
                _ModAgent = ModifiedAgent
                _cos = math.cos
                _sin = math.sin
                _sqrt2 = 1.4142135623730951
                for obj_id, obs in unique_observations.items():
                    if obj_id == "false_vehicle":
                        continue
                    t_obs = type(obs)
                    if t_obs is _Agent or t_obs is _ModAgent or isinstance(obs, _Agent):
                        box = obs._box
                        center = box._center
                        cx = float(center.x)
                        cy = float(center.y)
                        h = float(center.heading)
                        hl = float(box._length) * 0.5
                        ch = _cos(h)
                        sh = _sin(h)
                        bx = cx - hl * ch
                        by = cy - hl * sh
                        fx0 = cx + hl * ch
                        fy0 = cy + hl * sh
                        vel = obs._velocity
                        vx = float(vel._x)
                        vy = float(vel._y)
                        fx1 = fx0 + 3.0 * (ch * vx - sh * vy)
                        fy1 = fy0 + 3.0 * (sh * vx + ch * vy)
                        pad = float(box._width) * 0.5 * _sqrt2 + 1e-9
                        x0 = (bx if bx < fx0 else fx0)
                        if fx1 < x0:
                            x0 = fx1
                        x1 = (bx if bx > fx0 else fx0)
                        if fx1 > x1:
                            x1 = fx1
                        y0 = (by if by < fy0 else fy0)
                        if fy1 < y0:
                            y0 = fy1
                        y1 = (by if by > fy0 else fy0)
                        if fy1 > y1:
                            y1 = fy1
                        entries.append((obs._metadata.track_token, obs, x0 - pad, y0 - pad, x1 + pad, y1 + pad))
                geom_cache: Dict[str, Polygon] = {}
                self._step_follower_cache = (obs_key, mkey, entries, geom_cache)
            else:
                entries, geom_cache = cached[2], cached[3]

            # Tight O(1) AABB of ego footprint without materializing Shapely Polygon unless overlapped
            ego_fp = ego_state.car_footprint
            ec = ego_fp._center
            ecx = float(ec.x)
            ecy = float(ec.y)
            eh = float(ec.heading)
            ech = abs(math.cos(eh))
            esh = abs(math.sin(eh))
            ehl = 0.5 * abs(float(ego_fp._length))
            ehw = 0.5 * abs(float(ego_fp._width))
            eex = ech * ehl + esh * ehw + 1e-9
            eey = esh * ehl + ech * ehw + 1e-9
            ex0 = ecx - eex
            ey0 = ecy - eey
            ex1 = ecx + eex
            ey1 = ecy + eey

            ego_geom: Optional[Polygon] = None
            nearest_id: Optional[str] = None
            nearest_dist = math.inf
            for tok, obs, x0, y0, x1, y1 in entries:
                if x1 < ex0 or x0 > ex1 or y1 < ey0 or y0 > ey1:
                    continue
                if ego_geom is None:
                    ego_geom = ego_fp.geometry
                cv_geom = geom_cache.get(tok)
                if cv_geom is None:
                    cv_geom = get_agent_constant_velocity_geometry(obs)
                    geom_cache[tok] = cv_geom
                if cv_geom.intersects(ego_geom):
                    dist = float(occupancy_map.get(tok).distance(ego_geom))
                    if dist < nearest_dist or (
                        exact_mode and dist == nearest_dist and (nearest_id is None or tok < nearest_id)
                    ):
                        nearest_dist = dist
                        nearest_id = tok
            if nearest_id is not None:
                return [
                    self._get_follower_idm_agent(
                        ego_state,
                        unique_observations[nearest_id],
                        nearest_dist,
                        fast_mode=fast_mode,
                        exact_mode=exact_mode,
                    ),
                    unique_observations[nearest_id],
                ]
            return None, None

        extended_occupancy_map = STRTreeOccupancyMap({})
        # Only take into account agents that are not false vehicle because false vehicle should never be behind of ego
        for obs in [
            obs
            for id, obs in unique_observations.items()
            if isinstance(obs, Agent) and id != "false_vehicle"
        ]:
            extended_occupancy_map.set(
                obs.track_token, get_agent_constant_velocity_geometry(obs)
            )

        intersecting_agents = extended_occupancy_map.intersects(
            ego_state.car_footprint.geometry
        )

        for agent_id in intersecting_agents.get_all_ids():
            intersecting_agents.set(agent_id, occupancy_map.get(agent_id))

        # Check if there are agents intersecting the ego's baseline
        if intersecting_agents.size > 0:
            # Extract closest object
            intersecting_agents.insert(
                self._ego_token, ego_state.car_footprint.geometry
            )
            (
                nearest_id,
                nearest_agent_polygon,
                relative_distance,
            ) = intersecting_agents.get_nearest_entry_to(self._ego_token)

            # An agent is the following agent
            return [
                self._get_follower_idm_agent(
                    ego_state, unique_observations[nearest_id], relative_distance
                ),
                unique_observations[nearest_id],
            ]

        else:
            # No Follower agent
            return None, None

    def _get_follower_idm_agent(
        self,
        ego_state: EgoState,
        agent: SceneObject,
        relative_distance: float,
        fast_mode: Optional[bool] = None,
        exact_mode: Optional[bool] = None,
    ) -> IDMLeadAgentState:
        """
        Returns a follower IDM agent state that represents another static and dynamic agent.
        :param agent: A scene object.
        :param relative_distance: [m] The relative distance from the scene object to the ego.
        :return: A IDM lead agents state
        """
        if isinstance(agent, Agent):
            if fast_mode is None:
                fast_mode = is_fast_enabled()
            if exact_mode is None:
                exact_mode = is_exact_math_mode() if fast_mode else False
            # Dynamic object
            longitudinal_velocity = agent.velocity.magnitude()
            # Wrap angle to [-pi, pi]
            if exact_mode:
                relative_heading = _angle_diff_exact(
                    float(agent.center.heading), float(ego_state.center.heading)
                )
            else:
                relative_heading = principal_value(
                    agent.center.heading - ego_state.center.heading
                )
            if fast_mode:
                projected_velocity = float(math.cos(relative_heading) * longitudinal_velocity + 0.0)
            else:
                projected_velocity = transform(
                    StateSE2(longitudinal_velocity, 0, 0),
                    StateSE2(0, 0, relative_heading).as_matrix(),
                ).x
        else:
            # Static object
            projected_velocity = 0.0

        return IDMAgentState(progress=relative_distance, velocity=projected_velocity)

    def _initialize_route_plan(self, route_roadblock_ids: List[str]) -> None:
        """
        Initializes the route plan with roadblocks.
        :param route_roadblock_ids: A list of roadblock ids that make up the ego's route
        """
        assert (
            self._map_api
        ), "_map_api has not yet been initialized. Please call the initialize() function first!"
        self._route_roadblocks = []
        for id_ in route_roadblock_ids:
            block = self._map_api.get_map_object(id_, SemanticMapLayer.ROADBLOCK)
            block = block or self._map_api.get_map_object(
                id_, SemanticMapLayer.ROADBLOCK_CONNECTOR
            )
            self._route_roadblocks.append(block)

        self._candidate_lane_edge_ids = []

        # Dictionary for each roadblock on route which contains an array with lenght of the number of lanes of the roadblock
        # and each value of the same position of the lane represent the number of lanes to change to get to a lane on route
        self._distances_to_lane_on_route = {}

        for block in self._route_roadblocks:
            if block:
                lanes_on_route = []
                if not isinstance(block, NuPlanRoadBlockConnector):
                    block.interior_edges.sort(key=lambda x: x.index)
                for edge in block.interior_edges:
                    self._candidate_lane_edge_ids.append(edge.id)
                    for out in edge.outgoing_edges:
                        if out.parent.id in route_roadblock_ids:
                            lanes_on_route.append(1)
                            break
                    else:
                        if (
                            block.id == self._route_roadblocks[-1].id and not self._goal
                        ) or (
                            block.id == self._route_roadblocks[-1].id
                            and edge.contains_point(self._goal)
                        ):
                            lanes_on_route.append(1)
                        else:
                            lanes_on_route.append(0)

                if isinstance(block, NuPlanRoadBlockConnector):
                    continue

                # [1 1 0 0 0] -> [0 0 1 2 3]  / [0 0 1 0 0] -> [2 1 0 1 2]
                if not all(v == 0 for v in lanes_on_route):
                    indices_of_lanes_on_route = np.where(lanes_on_route)
                    indices_of_lanes_on_route = indices_of_lanes_on_route[0]
                    min_IOLOR = min(list(indices_of_lanes_on_route))
                    max_IOLOR = max(list(indices_of_lanes_on_route))
                    for idx, edge in enumerate(
                        block.interior_edges
                    ):
                        if idx < min_IOLOR:
                            lanes_on_route[idx] = min_IOLOR - idx
                        elif idx > max_IOLOR:
                            lanes_on_route[idx] = idx - max_IOLOR
                        elif idx in indices_of_lanes_on_route:
                            lanes_on_route[idx] = 0

                self._distances_to_lane_on_route[block.id] = lanes_on_route

        assert not [
            edge
            for edge in self._route_roadblocks[-1].outgoing_edges
            if edge in self._route_roadblocks
        ]
        # Propagate route info
        for roadblock in reversed(self._route_roadblocks[:-1]):
            # TODO: doesn't consider lane connectors since mobil doesn't change in lane connectors anyways
            if roadblock.id in self._distances_to_lane_on_route and all(
                v == 0 for v in self._distances_to_lane_on_route[roadblock.id]
            ):
                distances_to_route = self._distances_to_lane_on_route[roadblock.id]
                for lane in roadblock.interior_edges:
                    distances_to_route[lane.index - 1] = min(
                        [
                            self._distances_to_lane_on_route[
                                out.outgoing_edges[0].get_roadblock_id()
                            ][out.outgoing_edges[0].index - 1]
                            if out.outgoing_edges[0].get_roadblock_id()
                            in self._distances_to_lane_on_route
                            else 0
                            for out in lane.outgoing_edges
                        ]
                    )

                self._distances_to_lane_on_route[roadblock.id] = distances_to_route

        assert (
            self._route_roadblocks
        ), "Cannot create route plan. No roadblocks were extracted from the given route_roadblock_ids!"
        self._route_edges = [
            lane
            for roadblock in self._route_roadblocks
            if roadblock
            for lane in roadblock.interior_edges
        ]
        self._route_roadblock_id_set = {rb.id for rb in self._route_roadblocks if rb}
        self._candidate_lane_edge_id_set = set(self._candidate_lane_edge_ids)

    def _get_cached_lane_connector(self, lc_id: str) -> Any:
        lc = self._lc_cache.get(lc_id)
        if lc is None:
            lc = self._map_api.get_map_object(lc_id, SemanticMapLayer.LANE_CONNECTOR)
            self._lc_cache[lc_id] = lc
        return lc

    def _get_cached_lane_connector_info(
        self, lc_id: str
    ) -> Optional[Tuple[Any, bool, bool, Tuple[str, ...]]]:
        """Cache static lane-connector polygon, route relevance, and parallel red-light tokens."""
        sentinel = object()
        cached = self._lc_info_cache.get(lc_id, sentinel)
        if cached is not sentinel:
            return cached  # type: ignore[return-value]
        lane_conn = self._get_cached_lane_connector(lc_id)
        if lane_conn is None:
            self._lc_info_cache[lc_id] = None
            return None
        route_rb_ids = self._route_roadblock_id_set
        parent_in_route = lane_conn.parent.id in route_rb_ids
        incoming_edge = lane_conn.incoming_edges[0]
        is_relevant = parent_in_route or (incoming_edge.parent.id in route_rb_ids)
        if not is_relevant:
            info = (None, False, False, ())
            self._lc_info_cache[lc_id] = info
            return info
        parallel_tokens = (
            ()
            if parent_in_route
            else tuple(f"red_light_{edge.id}" for edge in incoming_edge.outgoing_edges)
        )
        info = (lane_conn.polygon, True, parent_in_route, parallel_tokens)
        self._lc_info_cache[lc_id] = info
        return info

    def _annotate_occupancy_map(
        self,
        traffic_light_data: List[TrafficLightStatusData],
        occupancy_map: OccupancyMap,
        fast_mode: Optional[bool] = None,
    ) -> None:
        """
        Add red light lane connectors on the route plan to the occupancy map. Note: the function works inline, hence,
        the occupancy map will be modified in this function.
        :param traffic_light_data: A list of all available traffic status data.
        :param occupancy_map: The occupancy map to be annotated.
        """
        assert (
            self._map_api
        ), "_map_api has not yet been initialized. Please call the initialize() function first!"
        assert (
            self._candidate_lane_edge_ids is not None
        ), "_candidate_lane_edge_ids has not yet been initialized. Please call the initialize() function first!"
        if not traffic_light_data:
            return
        if fast_mode is None:
            fast_mode = is_fast_enabled()
        if fast_mode:
            inserted_non_route: List[Tuple[str, Tuple[str, ...]]] = []
            inserted_any = False
            for data in traffic_light_data:
                if data.status == TrafficLightStatusType.RED:
                    id_ = str(data.lane_connector_id)
                    info = self._get_cached_lane_connector_info(id_)
                    if info is not None and info[1]:
                        tok = f"{self._red_light_token}_{id_}"
                        occupancy_map.insert(tok, info[0])
                        inserted_any = True
                        if not info[2]:
                            inserted_non_route.append((tok, info[3]))
            if not inserted_any or not inserted_non_route:
                return
            occ_ids_set = set(occupancy_map.get_all_ids())
            to_remove = list(
                dict.fromkeys(
                    tok
                    for tok, par_toks in inserted_non_route
                    if any(pt not in occ_ids_set for pt in par_toks)
                )
            )
            if to_remove:
                occupancy_map.remove(to_remove)
            return

        route_rb_ids = self._route_roadblock_id_set
        inserted_red_ids: List[str] = []
        for data in traffic_light_data:
            if data.status == TrafficLightStatusType.RED:
                id_ = str(data.lane_connector_id)
                lane_conn = self._get_cached_lane_connector(id_)
                if lane_conn is not None and (
                    lane_conn.parent.id in route_rb_ids
                    or lane_conn.incoming_edges[0].parent.id in route_rb_ids
                ):
                    tok = f"{self._red_light_token}_{id_}"
                    occupancy_map.insert(tok, lane_conn.polygon)
                    inserted_red_ids.append(tok)

        if not inserted_red_ids:
            return
        occ_ids_set = set(occupancy_map.get_all_ids())
        to_remove = []
        for obj_id in occ_ids_set:
            parts = obj_id.split("_")
            if parts[0] == "red" and len(parts) >= 3:
                t_light_lane_c = self._get_cached_lane_connector(parts[2])
                if t_light_lane_c is None:
                    continue
                paralel_lanes_to_t_light = t_light_lane_c.incoming_edges[0].outgoing_edges
                if t_light_lane_c.parent.id not in route_rb_ids and sum(
                    1 for edge in paralel_lanes_to_t_light if f"red_light_{edge.id}" in occ_ids_set
                ) < len(paralel_lanes_to_t_light):
                    to_remove.append(f"red_light_{t_light_lane_c.id}")
        if to_remove:
            occupancy_map.remove(to_remove)
