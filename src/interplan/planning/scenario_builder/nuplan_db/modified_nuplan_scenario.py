from __future__ import annotations

import math
import os
import random
import weakref
from collections import OrderedDict
from collections.abc import Generator
from functools import cached_property
from random import gauss
from typing import Any, Dict, List, Optional, Tuple, Type

import numpy as np
from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.agent_state import AgentState
from nuplan.common.actor_state.ego_state import EgoState, StateSE2
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import Point2D, StateVector2D, TimePoint
from nuplan.common.actor_state.state_representation import StateSE2 as _StateSE2
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.common.geometry.compute import principal_value
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.abstract_map_objects import (
    LaneGraphEdgeMapObject,
    RoadBlockGraphEdgeMapObject,
)
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.maps.nuplan_map.lane import NuPlanLane
from nuplan.common.maps.nuplan_map.polyline_map_object import NuPlanPolylineMapObject
from nuplan.database.nuplan_db.nuplan_scenario_queries import (
    get_ego_state_for_lidarpc_token_from_db,
)
from nuplan.planning.metrics.utils.route_extractor import (
    get_current_route_objects,
    get_route,
    get_route_simplified,
)
from nuplan.planning.metrics.utils.state_extractors import extract_ego_center
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import (
    ScenarioExtractionInfo,
)
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from pandas import Series
from shapely import Point
from shapely.ops import split

from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import (
    AgentsModifier,
    ModifiedSceneObjectMetadata,
    _PolylineSeriesShim,
)
from interplan.planning.scenario_builder.scenario_utils import (
    ModificationsSerializableDictionary as ModDict,
)
from interplan.planning.simulation.planner.utils.breadth_first_search_lane_goal import (
    BreadthFirstSearch,
)

_SCENARIO_CACHE_MAX = 256
# WeakKeyDictionary keyed by map_api (values store ONLY immutable scalars/strings/enums with zero
# strong refs to map_api or mutable EgoState) -> prevents GC address reuse & prevents leaking maps.
_INIT_EGO_LANE_CACHE: "weakref.WeakKeyDictionary[Any, OrderedDict[Any, Tuple[Tuple[Any, ...], Optional[Tuple[SemanticMapLayer, str]]]]]" = weakref.WeakKeyDictionary()
_EXPERT_ROUTE_PLAN_CACHE: "weakref.WeakKeyDictionary[Any, OrderedDict[Any, Tuple[Tuple[str, ...], Tuple[Tuple[SemanticMapLayer, str], ...]]]]" = weakref.WeakKeyDictionary()


def _snapshot_ego_state(ego: EgoState) -> Tuple[Any, ...]:
    ra = ego.rear_axle
    dcs = ego.dynamic_car_state
    vel = dcs.rear_axle_velocity_2d
    acc = dcs.rear_axle_acceleration_2d
    evp = ego.car_footprint.vehicle_parameters
    vp_snap = (
        float(evp.width),
        float(evp.front_length),
        float(evp.rear_length),
        float(evp.cog_position_from_rear_axle),
        float(evp.wheel_base),
        str(evp.vehicle_name),
        str(evp.vehicle_type),
        None if evp.height is None else float(evp.height),
    )
    return (
        float(ra.x),
        float(ra.y),
        float(ra.heading),
        float(vel.x),
        float(vel.y),
        float(acc.x),
        float(acc.y),
        float(ego.tire_steering_angle),
        int(ego.time_point.time_us),
        bool(ego.is_in_auto_mode),
        float(dcs.angular_velocity),
        float(dcs.angular_acceleration),
        float(dcs.tire_steering_rate),
        vp_snap,
    )


def _restore_ego_state(snap: Tuple[Any, ...], vp: VehicleParameters) -> EgoState:
    restored_vp = VehicleParameters(*snap[13]) if len(snap) > 13 else vp
    return EgoState.build_from_rear_axle(
        rear_axle_pose=_StateSE2(snap[0], snap[1], snap[2]),
        rear_axle_velocity_2d=StateVector2D(snap[3], snap[4]),
        rear_axle_acceleration_2d=StateVector2D(snap[5], snap[6]),
        tire_steering_angle=snap[7],
        time_point=TimePoint(snap[8]),
        vehicle_parameters=restored_vp,
        is_in_auto_mode=snap[9],
        angular_vel=snap[10],
        angular_accel=snap[11],
        tire_steering_rate=snap[12],
    )


def _encode_edge_ref(edge: Any) -> Optional[Tuple[SemanticMapLayer, str]]:
    if edge is None:
        return None
    if isinstance(edge, NuPlanLane):
        return (SemanticMapLayer.LANE, str(edge.id))
    return (SemanticMapLayer.LANE_CONNECTOR, str(edge.id))


def _get_map_subcache(
    root_cache: "weakref.WeakKeyDictionary[Any, OrderedDict[Any, Any]]",
    map_api: Any,
) -> Optional[OrderedDict[Any, Any]]:
    try:
        sub = root_cache.get(map_api)
        if sub is None:
            sub = OrderedDict()
            root_cache[map_api] = sub
        return sub
    except TypeError:
        # map_api does not support weak references -> skip caching safely.
        return None


def _db_file_sig(log_file: str) -> Optional[Tuple[int, int, int]]:
    try:
        st = os.stat(log_file)
        return (st.st_ino, st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def _fast_clone_metadata(meta: Any) -> Any:
    """Fast copy of immutable SceneObjectMetadata / ModifiedSceneObjectMetadata avoiding copy.deepcopy."""
    t = type(meta)
    if t is ModifiedSceneObjectMetadata:
        return ModifiedSceneObjectMetadata(
            meta.timestamp_us,
            meta.token,
            meta.track_id,
            meta.track_token,
            meta.category_name,
            meta.behavior,
        )
    if t is SceneObjectMetadata:
        return SceneObjectMetadata(
            timestamp_us=meta.timestamp_us,
            token=meta.token,
            track_id=meta.track_id,
            track_token=meta.track_token,
            category_name=meta.category_name,
        )
    return None


class ModifiedNuPlanScenario(NuPlanScenario):
    def __init__(
        self,
        data_root: str,
        log_file_load_path: str,
        initial_lidar_token: str,
        initial_lidar_timestamp: int,
        scenario_type: str,
        map_root: str,
        map_version: str,
        map_name: str,
        scenario_extraction_info: Optional[ScenarioExtractionInfo],
        ego_vehicle_parameters: VehicleParameters,
        sensor_root: Optional[str] = None,
        modification: Optional[ModDict] = None,
        lazy_init: bool = False,
    ):
        super().__init__(
            data_root=data_root,
            log_file_load_path=log_file_load_path,
            initial_lidar_token=initial_lidar_token,
            initial_lidar_timestamp=initial_lidar_timestamp,
            scenario_type=scenario_type,
            map_root=map_root,
            map_version=map_version,
            map_name=map_name,
            scenario_extraction_info=scenario_extraction_info,
            ego_vehicle_parameters=ego_vehicle_parameters,
            sensor_root=sensor_root,
        )
        self._init_modification_fields(modification, lazy_init=lazy_init)

    @classmethod
    def _from_discovered(
        cls,
        data_root: str,
        log_file_load_path: str,
        resolved_log_file: str,
        log_name: str,
        initial_lidar_token: str,
        initial_lidar_timestamp: int,
        scenario_type: str,
        map_root: str,
        map_version: str,
        map_name: str,
        scenario_extraction_info: Optional[ScenarioExtractionInfo],
        ego_vehicle_parameters: VehicleParameters,
        sensor_root: Optional[str] = None,
        modification: Optional[ModDict] = None,
        lazy_init: bool = True,
    ) -> "ModifiedNuPlanScenario":
        """Fast internal constructor when log_file, log_name, and extraction_info are pre-validated."""
        base_fn = getattr(NuPlanScenario, "_from_discovered", None)
        if base_fn is not None:
            obj = base_fn.__func__(
                cls,
                data_root=data_root,
                log_file_load_path=log_file_load_path,
                resolved_log_file=resolved_log_file,
                log_name=log_name,
                initial_lidar_token=initial_lidar_token,
                initial_lidar_timestamp=initial_lidar_timestamp,
                scenario_type=scenario_type,
                map_root=map_root,
                map_version=map_version,
                map_name=map_name,
                scenario_extraction_info=scenario_extraction_info,
                ego_vehicle_parameters=ego_vehicle_parameters,
                sensor_root=sensor_root,
            )
            obj._init_modification_fields(modification, lazy_init=lazy_init)
            return obj
        return cls(
            data_root=data_root,
            log_file_load_path=log_file_load_path,
            initial_lidar_token=initial_lidar_token,
            initial_lidar_timestamp=initial_lidar_timestamp,
            scenario_type=scenario_type,
            map_root=map_root,
            map_version=map_version,
            map_name=map_name,
            scenario_extraction_info=scenario_extraction_info,
            ego_vehicle_parameters=ego_vehicle_parameters,
            sensor_root=sensor_root,
            modification=modification,
            lazy_init=lazy_init,
        )

    def _init_modification_fields(self, modification: Optional[ModDict], lazy_init: bool = False) -> None:
        if modification is None:
            modification = ModDict({})
        elif isinstance(modification, dict):
            modification = ModDict(modification)

        # Set modification details dictionary for this specific token, this may include information like
        # the coordinates of the multiple goals that can be selected for the scenario or the special config for
        # special scenarios
        mod_details_dict = modification.dictionary.get(
            "modification_details_dictionary"
        )
        self.mod_details = (
            mod_details_dict.get(self._initial_lidar_token) if mod_details_dict else None
        )

        self._map_modification_character_to_command = {
            "l": "left",
            "r": "right",
            "s": "straight",
        }

        # If it is special scenario modify the variable modification, since special scenarios may include their own config parameters
        special_scenario_number = modification.dictionary.get("special_scenario")
        special_scenario_config = (
            self.mod_details["special_scenario"][special_scenario_number].get("config")
            if special_scenario_number
            else None
        )
        if special_scenario_config:
            modification.reset_scenario_specifics()
            modification.add_scenario_specifics(
                special_scenario_config + f"s{special_scenario_number}"
            )

        # Add modification attribute in case the scenario is modified this contains how the scenario should be change
        # Eg. if it contains "goal":"left" then the new goal of the scenario should go to the left
        self.modification: Dict = modification.dictionary
        self._augment_agents_flag: bool = bool(modification.augment_agents())
        self._lazy_init: bool = bool(lazy_init)

        # Get goal location if necessary
        if "goal" in modification.dictionary:
            command = self._map_modification_character_to_command[
                modification.dictionary["goal"]
            ]
            if (
                self.mod_details
                and self.mod_details.get("goal")
                and self.mod_details["goal"].get(command)
            ):
                # lookup table contains a goal location for the current goal modification
                goal_coords = self.mod_details["goal"][command].split(",")
                self.goal_location = Point2D(x=float(goal_coords[0]), y=float(goal_coords[1]))
            else:
                self.goal_location = None
        else:
            self.goal_location = None

        self._fast_mod_ego_cache: Dict[int, EgoState] = {}
        self._cached_mission_goal_key: Optional[Any] = None
        self._cached_mission_goal_val: Optional[StateSE2] = None
        self._agents_modifier_ready: bool = False
        self._agents_modifier_val: Optional[AgentsModifier] = None
        self._modified_initial_ego_speed_val: Optional[float] = None
        self._post_init_random_state_val: Optional[Any] = None
        self._expert_route_ready: bool = False
        self._expert_route_roadblock_ids_val: Optional[List[str]] = None
        self._expert_route_lane_sequence_val: Optional[List[LaneGraphEdgeMapObject]] = None

        if not (lazy_init and is_fast_enabled()):
            self._ensure_agents_modifier()
            self._ensure_expert_route()

    def _ensure_agents_modifier(self) -> None:
        if self._agents_modifier_ready:
            return
        self._agents_modifier_ready = True
        fast_mode = is_fast_enabled()
        if not self._augment_agents_flag:
            self._agents_modifier_val = None
            self._modified_initial_ego_speed_val = None
            self._post_init_random_state_val = None
            return

        ego_state_0: Optional[EgoState] = None
        if fast_mode:
            db_sig = _db_file_sig(self._log_file)
            init_subcache = _get_map_subcache(_INIT_EGO_LANE_CACHE, self.map_api) if db_sig is not None else None
            vp = self.ego_vehicle_parameters
            init_key = (
                self._log_file,
                db_sig,
                self._lidarpc_tokens[0],
                vp.width,
                vp.length,
                vp.rear_axle_to_center,
                is_exact_math_mode(),
            )
            cached_init = init_subcache.get(init_key) if init_subcache is not None else None
            hit_ok = False
            if cached_init is not None:
                ego_snap, lane_ref = cached_init
                if lane_ref is None:
                    ego_lane = None
                    hit_ok = True
                else:
                    resolved_lane = self.map_api.get_map_object(lane_ref[1], lane_ref[0])
                    if resolved_lane is not None:
                        ego_lane = resolved_lane
                        hit_ok = True
                if hit_ok:
                    assert init_subcache is not None
                    init_subcache.move_to_end(init_key)
                    ego_state_0 = _restore_ego_state(ego_snap, vp)
            if not hit_ok:
                ego_state_0 = get_ego_state_for_lidarpc_token_from_db(
                    self._log_file, self._lidarpc_tokens[0]
                )
                ego_lane = next(
                    iter(get_route(self.map_api, extract_ego_center([ego_state_0]))[0]),
                    None,
                )
                if init_subcache is not None:
                    init_subcache[init_key] = (_snapshot_ego_state(ego_state_0), _encode_edge_ref(ego_lane))
                    if len(init_subcache) > _SCENARIO_CACHE_MAX:
                        init_subcache.popitem(last=False)
        else:
            ego_lane = next(iter(get_route(
                self.map_api, extract_ego_center([super().get_ego_state_at_iteration(0)])
            )[0]), None)

        self._agents_modifier_val = AgentsModifier(
            self.modification,
            self.map_api,
            self._log_file,
            self._lidarpc_tokens,
            self.mod_details,
            ego_lane=ego_lane,
            ego_state=ego_state_0,
        )
        (
            _,
            self._modified_initial_ego_speed_val,
        ) = self._get_initial_tracked_objects_and_ego_speed()
        self._post_init_random_state_val = random.getstate()

    def _ensure_expert_route(self) -> None:
        if self._expert_route_ready:
            return
        self._expert_route_ready = True
        (
            self._expert_route_roadblock_ids_val,
            self._expert_route_lane_sequence_val,
        ) = self._initialize_expert_route_plan()

    @property
    def agents_modifier(self) -> Optional[AgentsModifier]:
        if not self._agents_modifier_ready:
            self._ensure_agents_modifier()
        return self._agents_modifier_val

    @agents_modifier.setter
    def agents_modifier(self, value: Optional[AgentsModifier]) -> None:
        self._agents_modifier_val = value
        self._agents_modifier_ready = True

    @property
    def modified_initial_ego_speed(self) -> Optional[float]:
        if not self._agents_modifier_ready:
            self._ensure_agents_modifier()
        return self._modified_initial_ego_speed_val

    @modified_initial_ego_speed.setter
    def modified_initial_ego_speed(self, value: Optional[float]) -> None:
        self._modified_initial_ego_speed_val = value
        self._agents_modifier_ready = True

    @property
    def _post_init_random_state(self) -> Optional[Any]:
        if not self._agents_modifier_ready:
            self._ensure_agents_modifier()
        return self._post_init_random_state_val

    @_post_init_random_state.setter
    def _post_init_random_state(self, value: Optional[Any]) -> None:
        self._post_init_random_state_val = value
        self._agents_modifier_ready = True

    @property
    def expert_route_roadblock_ids(self) -> List[str]:
        if not self._expert_route_ready:
            self._ensure_expert_route()
        return self._expert_route_roadblock_ids_val  # type: ignore[return-value]

    @expert_route_roadblock_ids.setter
    def expert_route_roadblock_ids(self, value: List[str]) -> None:
        self._expert_route_roadblock_ids_val = value
        self._expert_route_ready = True

    @property
    def expert_route_lane_sequence(self) -> List[LaneGraphEdgeMapObject]:
        if not self._expert_route_ready:
            self._ensure_expert_route()
        return self._expert_route_lane_sequence_val  # type: ignore[return-value]

    @expert_route_lane_sequence.setter
    def expert_route_lane_sequence(self, value: List[LaneGraphEdgeMapObject]) -> None:
        self._expert_route_lane_sequence_val = value
        self._expert_route_ready = True

    def __reduce__(self) -> Tuple[Type[NuPlanScenario], Tuple[Any, ...]]:
        """
        Hints on how to reconstruct the object when pickling.
        :return: Object type and constructor arguments to be used.
        """
        if self._lazy_init and is_fast_enabled():
            return (
                self.__class__,
                (
                    self._data_root,
                    self._log_file_load_path,
                    self._initial_lidar_token,
                    self._initial_lidar_timestamp,
                    self._scenario_type,
                    self._map_root,
                    self._map_version,
                    self._map_name,
                    self._scenario_extraction_info,
                    self._ego_vehicle_parameters,
                    self._sensor_root,
                    self.modification,
                    True,
                ),
            )
        return (
            self.__class__,
            (
                self._data_root,
                self._log_file_load_path,
                self._initial_lidar_token,
                self._initial_lidar_timestamp,
                self._scenario_type,
                self._map_root,
                self._map_version,
                self._map_name,
                self._scenario_extraction_info,
                self._ego_vehicle_parameters,
                self._sensor_root,
                self.modification,
            ),
        )

    def get_tracked_objects_at_iteration(
        self,
        iteration: int,
        future_trajectory_sampling: Optional[TrajectorySampling] = None,
    ) -> DetectionsTracks:
        """Inherited, see superclass."""
        assert (
            0 <= iteration < self.get_number_of_iterations()
        ), f"Iteration is out of scenario: {iteration}!"

        if self.agents_modifier:
            return DetectionsTracks(
                self.agents_modifier.get_tracked_objects_at_iteration(iteration)
            )
        else:
            return super().get_tracked_objects_at_iteration(
                iteration, future_trajectory_sampling
            )

    def _get_initial_tracked_objects_and_ego_speed(self):
        # Get initial Iteration
        # Agent_modifier defines ego speed according to position among spawned agents
        (
            tracked_objects,
            modified_ego_speed,
        ) = self.agents_modifier.get_initial_tracked_objects_and_ego_speed()
        return DetectionsTracks(tracked_objects), modified_ego_speed

    def get_ego_state_at_iteration(self, iteration: int) -> EgoState:
        if "goal" not in self.modification:
            if iteration == 0 and is_exact_math_mode():
                return self.initial_ego_state
            return super().get_ego_state_at_iteration(iteration)

        if iteration == 0:
            return self.initial_ego_state

        fast_mode = is_fast_enabled()
        if fast_mode:
            cached = self._fast_mod_ego_cache.get(iteration)
            if cached is not None:
                return cached

        index = int(
            (
                len(self.modified_expert_trajectory)
                / self.get_number_of_iterations()
            )
            * iteration
        )
        ego_state = EgoState.build_from_center(
            self.modified_expert_trajectory[index],
            # remaining components are unused, thus we pad with the initial state
            self.initial_ego_state.dynamic_car_state.center_velocity_2d,
            self.initial_ego_state.dynamic_car_state.center_acceleration_2d,
            self.initial_ego_state.tire_steering_angle,
            self.initial_ego_state.time_point,
            self.initial_ego_state.car_footprint.vehicle_parameters,
        )
        if fast_mode:
            self._fast_mod_ego_cache[iteration] = ego_state
        return ego_state

    @cached_property
    def initial_ego_state(self) -> EgoState:
        """
        caches the initial ego state (instead of just providing it as a property)
        """
        initial_ego_state = get_ego_state_for_lidarpc_token_from_db(
            self._log_file, self._lidarpc_tokens[0]
        )
        # Set the new speed that ego should have if it spawn among new spawned agents
        if (
            self.modified_initial_ego_speed is not None
            if is_exact_math_mode()
            else self.modified_initial_ego_speed
        ):
            initial_ego_state.dynamic_car_state.rear_axle_velocity_2d.x = (
                self.modified_initial_ego_speed
            )
        return initial_ego_state

    @cached_property
    def modified_expert_trajectory(self) -> List[EgoState]:
        modified_expert_trajectory = []

        for edge in self.expert_route_lane_sequence:
            # Shorten the initial edge so that it starts from ego intial location
            if edge.id == self.expert_route_lane_sequence[0].id:
                ego_pose_along_line = edge.baseline_path.get_nearest_pose_from_position(
                    self.initial_ego_state.center
                )
                geometry_collection = split(
                    edge.baseline_path.linestring,
                    Point(*ego_pose_along_line).buffer(0.0001),
                )
                shortened_linestring = geometry_collection.geoms[-1]
                if is_fast_enabled():
                    edge = NuPlanPolylineMapObject(_PolylineSeriesShim(shortened_linestring, "7210"))
                else:
                    edge = NuPlanPolylineMapObject(
                        Series({"geometry": shortened_linestring, "fid": "7210"})
                    )
                modified_expert_trajectory.extend(edge.discrete_path)
                continue

            modified_expert_trajectory.extend(edge.baseline_path.discrete_path)
        return modified_expert_trajectory

    def get_route_roadblock_ids(self) -> List[str]:
        return self.expert_route_roadblock_ids

    def search_route_to_goal(
        self,
        starting_roadblock: RoadBlockGraphEdgeMapObject,
        goal_lane: LaneGraphEdgeMapObject,
        candidate_lane_edge_ids: List[str],
        lengh_of_search: int,
    ):
        # Search for route from multiple starting edges to account for lane change
        route_plan = None
        any_found = False
        _route_plan = None
        for start_edge in starting_roadblock.interior_edges:
            # Create graph search to find route
            graph_search = BreadthFirstSearch(start_edge, candidate_lane_edge_ids)
            # Search for the route
            _route_plan, path_found, lane_change = graph_search.search(
                goal_lane, lengh_of_search
            )

            if path_found and not lane_change:
                route_plan = _route_plan
                any_found = True
                break
            elif path_found:
                route_plan = _route_plan
                any_found = True
        else:
            if not route_plan:
                route_plan = _route_plan

        return route_plan, any_found

    def get_mission_goal(self) -> Optional[StateSE2]:
        if "goal" not in self.modification.keys():
            return super().get_expert_goal_state()
        if is_fast_enabled():
            seq = self.expert_route_lane_sequence
            goal_loc = self.goal_location
            gkey = (
                id(seq),
                seq[-1].id if seq else None,
                (float(goal_loc.x), float(goal_loc.y)) if goal_loc is not None else None,
                is_exact_math_mode(),
            )
            if self._cached_mission_goal_key == gkey and self._cached_mission_goal_val is not None:
                return self._cached_mission_goal_val
            if goal_loc is not None:
                val = seq[-1].baseline_path.get_nearest_pose_from_position(goal_loc)
            else:
                val = seq[-1].baseline_path.discrete_path[-1]
            self._cached_mission_goal_key = gkey
            self._cached_mission_goal_val = val
            return val
        elif self.goal_location:
            return self.expert_route_lane_sequence[
                -1
            ].baseline_path.get_nearest_pose_from_position(self.goal_location)
        else:
            return self.expert_route_lane_sequence[-1].baseline_path.discrete_path[-1]

    def _infer_route_plan_from_command(
        self, route_length: int, command: str
    ) -> List[str]:
        angles_for_command = {
            "left": np.pi / 2,
            "straight": 0,
            "right": -np.pi / 2,
        }
        starting_roadblock = get_starting_segment(
            agent=self.initial_ego_state, map_api=self.map_api
        )[0].parent

        # greedily build the route by taking the outgoing edge that best matches the command
        current_roadblock: RoadBlockGraphEdgeMapObject = starting_roadblock
        route_roadblocks: List[RoadBlockGraphEdgeMapObject] = [current_roadblock]
        angle_for_command = angles_for_command[command]

        while (
            len(route_roadblocks) < route_length
            and len(current_roadblock.outgoing_edges) > 0
        ):
            # compare angle of each potential next roadblock to the command
            current_angle = (
                current_roadblock.interior_edges[0]
                .baseline_path.discrete_path[-1]
                .heading
            )
            successor_roadblock_angles = [
                principal_value(
                    rb.interior_edges[0].baseline_path.discrete_path[-1].heading
                    - current_angle
                )
                for rb in current_roadblock.outgoing_edges
            ]
            idx = np.argmin(
                [
                    abs(angle_for_command - angle_of_lane)
                    for angle_of_lane in successor_roadblock_angles
                ]
            )

            # select roadblock which best matches the command
            current_roadblock = current_roadblock.outgoing_edges[idx]
            route_roadblocks.append(current_roadblock)

        # search lane-level route plan
        route_plan, path_found = self.search_route_to_goal(
            starting_roadblock=starting_roadblock,
            goal_lane=current_roadblock.interior_edges[-1],
            candidate_lane_edge_ids=[
                edge.id for roadblock in route_roadblocks for edge in roadblock.interior_edges
            ],
            lengh_of_search=len(route_roadblocks),
        )
        assert (
            path_found
        ), f"Could not find a path for the command {command} provided for scenario {self.token}"

        # Make route plan as long as an expert going at the speed limit would go
        time = 0
        for index, lane in enumerate(route_plan):
            time += lane.baseline_path.length / (lane.speed_limit_mps or 15)
            if time > self.duration_s.time_s:
                route_plan = (
                    route_plan[: index + 1]
                    if index + 1 < len(route_plan)
                    else route_plan
                )
                break

        return [r.id for r in route_roadblocks], route_plan

    def _infer_route_plan_from_goal_location(self, goal_location: Point2D) -> List[str]:
        def _infer_goal_lane(
            map_api: AbstractMap, goal_location: Point2D
        ) -> LaneGraphEdgeMapObject:
            # Find Roadblock that corresponds to the goal
            goal_lane = get_current_route_objects(self.map_api, goal_location)
            assert (
                len(goal_lane) <= 1
            ), f"In scenario with token {self.token} the selected goal {goal_location} cannot be assigned to a single lane"

            if not goal_lane:
                nearest_id, _ = map_api.get_distance_to_nearest_map_object(
                    goal_location, SemanticMapLayer.LANE
                )
                goal_lane = [map_api.get_map_object(nearest_id, SemanticMapLayer.LANE)]

            return goal_lane[0]

        # Assign ego to a starting roadblock
        starting_roadblock = get_starting_segment(
            agent=self.initial_ego_state, map_api=self.map_api
        )[0].parent

        # Infer the goal lane
        goal_lane = _infer_goal_lane(map_api=self.map_api, goal_location=goal_location)

        # Extract all nearby roadblocks and their lanes
        proximal_roadblocks = self.map_api.get_proximal_map_objects(
            point=self.initial_ego_state.center,
            radius=300,
            layers=[SemanticMapLayer.ROADBLOCK, SemanticMapLayer.ROADBLOCK_CONNECTOR],
        )
        proximal_roadblocks = (
            proximal_roadblocks[SemanticMapLayer.ROADBLOCK]
            + proximal_roadblocks[SemanticMapLayer.ROADBLOCK_CONNECTOR]
        )
        candidate_lane_edge_ids = [
            item.id
            for roadblock in proximal_roadblocks
            for item in roadblock.interior_edges
        ]
        assert (
            goal_lane.id in candidate_lane_edge_ids
        ), f"Goal ({goal_location}) provided for scenario {self.token} is too far away."

        route_plan, path_found = self.search_route_to_goal(
            starting_roadblock=starting_roadblock,
            goal_lane=goal_lane,
            candidate_lane_edge_ids=candidate_lane_edge_ids,
            lengh_of_search=len(proximal_roadblocks),
        )

        assert (
            path_found
        ), f"Could not find a path to the goal {goal_location} provided for scenario {self.token}"

        return list(dict.fromkeys([edge.parent.id for edge in route_plan])), route_plan

    def _initialize_expert_route_plan(self) -> List[LaneGraphEdgeMapObject]:
        cache_key = None
        route_subcache = None
        if is_fast_enabled():
            db_sig = _db_file_sig(self._log_file)
            if db_sig is not None:
                route_subcache = _get_map_subcache(_EXPERT_ROUTE_PLAN_CACHE, self.map_api)
            if route_subcache is not None:
                goal_cmd = self.modification.get("goal")
                goal_xy = (
                    (float(self.goal_location.x), float(self.goal_location.y))
                    if self.goal_location is not None
                    else None
                )
                toks = self._lidarpc_tokens
                vp = self.ego_vehicle_parameters
                cache_key = (
                    self._log_file,
                    db_sig,
                    self._initial_lidar_token,
                    toks[0] if toks else None,
                    toks[-1] if toks else None,
                    len(toks),
                    self.database_interval,
                    self.duration_s.time_us,
                    goal_cmd,
                    goal_xy,
                    vp.rear_axle_to_center,
                    vp.length,
                    vp.width,
                    is_exact_math_mode(),
                )
                cached = route_subcache.get(cache_key)
                if cached is not None:
                    resolved_plan: List[Any] = []
                    all_ok = True
                    for elayer, eid in cached[1]:
                        edge_obj = self.map_api.get_map_object(eid, elayer)
                        if edge_obj is None:
                            all_ok = False
                            break
                        resolved_plan.append(edge_obj)
                    if all_ok:
                        route_subcache.move_to_end(cache_key)
                        return list(cached[0]), resolved_plan

        if "goal" in self.modification:
            assert (
                self.modification["goal"]
                in self._map_modification_character_to_command.keys()
            ), f"The letter \"{self.modification['goal']}\" is not an option for goal. \
                Current options are: {self._map_modification_character_to_command.keys()}"
            command = self._map_modification_character_to_command[
                self.modification["goal"]
            ]
            if self.goal_location:
                rb_ids, route_plan = self._infer_route_plan_from_goal_location(
                    goal_location=self.goal_location
                )
            else:
                original_route_length = len(super().get_route_roadblock_ids())
                rb_ids, route_plan = self._infer_route_plan_from_command(
                    route_length=original_route_length, command=command
                )
        else:
            # return original roadblocks
            expert_route: list([NuPlanLane]) = get_route(
                self.map_api, extract_ego_center(self.get_expert_ego_trajectory())
            )
            route_plan = [element[0] for element in get_route_simplified(expert_route)]
            rb_ids = super().get_route_roadblock_ids()

        if route_subcache is not None and cache_key is not None:
            encoded_refs = tuple(ref for e in route_plan if (ref := _encode_edge_ref(e)) is not None)
            if len(encoded_refs) == len(route_plan):
                route_subcache[cache_key] = (tuple(rb_ids), encoded_refs)
                if len(route_subcache) > _SCENARIO_CACHE_MAX:
                    route_subcache.popitem(last=False)
        return rb_ids, route_plan

    @property
    def scenario_name(self) -> str:
        """Inherited, see superclass."""
        return (
            self.token
            + "-"
            + ModDict(self.modification).to_string()
        )

    @property
    def scenario_type(self) -> str:
        """Inherited, see superclass."""
        special_scenario_number = self.modification.get("special_scenario")
        special_scenario_type = (
            self.mod_details["special_scenario"][special_scenario_number].get("type")
            if special_scenario_number
            else None
        )
        traffic_density = self.modification.get("density")

        if special_scenario_type:
            return special_scenario_type
        elif traffic_density:
            return f"{ModDict.density_modification_character_to_command[traffic_density]}_traffic_density"
        else:
            return "standard_modified_nuplan_scenario"

    def get_past_tracked_objects(
        self,
        iteration: int,
        time_horizon: float,
        num_samples: Optional[int] = None,
        future_trajectory_sampling: Optional[TrajectorySampling] = None,
    ) -> Generator[DetectionsTracks, None, None]:
        """Inherited, see superclass."""

        initial_detections = self.get_tracked_objects_at_iteration(0)
        vehicles = initial_detections.tracked_objects.get_tracked_objects_of_type(
            TrackedObjectType.VEHICLE
        )
        vehicles = [
            (vehicle, *get_starting_segment(vehicle, self.map_api))
            for vehicle in vehicles
        ]
        fast_mode = is_fast_enabled()
        exact_mode = is_exact_math_mode()
        db_interval = self.database_interval
        if num_samples is None:
            num_samples = int(round(time_horizon / db_interval)) if db_interval > 0 else 0
        algo_cap_cache: Dict[int, Optional[Tuple[Any, Any, Any, float]]] = {}
        for sample_number in range(num_samples + 1):
            tracked_objects_list = []
            step_mult = (
                max(0.0, float(time_horizon) - sample_number * db_interval)
                if exact_mode
                else db_interval * (23 - sample_number)
            )
            for agent, lane, progress in vehicles:
                if lane:
                    # Update progress
                    along_speed = (
                        math.hypot(float(agent.velocity.x), float(agent.velocity.y))
                        if exact_mode
                        else agent.velocity.x
                    )
                    progress -= along_speed * step_mult + gauss(0, 0.1)
                    # In case progress < 0: get previous lane
                    if progress < 0:
                        candidate_lane = next(iter(lane.incoming_edges), None)
                        if candidate_lane is None:
                            progress = 0
                        else:
                            lane = candidate_lane
                            progress = lane.baseline_path.length + progress
                            if exact_mode and progress < 0.0:
                                progress = 0.0
                    # Get pose from progress
                    bl = lane.baseline_path
                    if fast_mode and not exact_mode:
                        bl_id = id(bl)
                        cap_info = algo_cap_cache.get(bl_id)
                        if cap_info is None and bl_id not in algo_cap_cache:
                            if hasattr(bl, "_ensure_algo_cpp_cap"):
                                cpp, cap = bl._ensure_algo_cpp_cap()
                                interp_fn = getattr(cpp, "algo_polyline_index_interpolate_xy_c", None) if cpp is not None else None
                                nearest_fn = getattr(cpp, "algo_polyline_index_nearest_pose_c", None) if cpp is not None else None
                                if cap is not None and interp_fn is not None and nearest_fn is not None:
                                    cap_info = (cap, interp_fn, nearest_fn, float(bl._distance_for_heading_estimation))
                            algo_cap_cache[bl_id] = cap_info
                        if cap_info is not None:
                            cap, interp_fn, nearest_fn, dist_hdg = cap_info
                            px, py = interp_fn(cap, float(progress))
                            gx, gy, hdg = nearest_fn(cap, px, py, dist_hdg)
                            pose = _StateSE2(gx, gy, hdg)
                        else:
                            position = bl.linestring.interpolate(progress)
                            pose = bl.get_nearest_pose_from_position(position)
                    else:
                        position = bl.linestring.interpolate(progress)
                        pose = bl.get_nearest_pose_from_position(position)
                else:
                    pose = agent.center
                # Create new agent from pose and add to list
                if fast_mode:
                    md_copy = _fast_clone_metadata(agent.metadata)
                    if md_copy is not None:
                        new_agent = AgentState(
                            tracked_object_type=agent.tracked_object_type,
                            oriented_box=OrientedBox.from_new_pose(agent.box, pose),
                            velocity=agent.velocity,
                            angular_velocity=agent.angular_velocity,
                            metadata=md_copy,
                        )
                    else:
                        new_agent = Agent.from_new_pose(agent, pose)
                else:
                    new_agent = Agent.from_new_pose(agent, pose)
                tracked_objects_list.append(new_agent)
            yield DetectionsTracks(TrackedObjects(tracked_objects_list))


def get_starting_segment(
    agent: Agent, map_api: AbstractMap
) -> Tuple[Optional[LaneGraphEdgeMapObject], Optional[float]]:
    """
    Taken from: nuplan-devkit/nuplan/planning/simulation/observation/idm/idm_agents_builder.py
    and modified
    Gets the map object that the agent is on and the progress along the segment.
    :param agent: The agent of interested.
    :param map_api: An AbstractMap instance.
    :return: GraphEdgeMapObject and progress along the segment. If no map object is found then None.
    """
    if map_api.is_in_layer(agent.center, SemanticMapLayer.LANE):
        layer = SemanticMapLayer.LANE
    elif map_api.is_in_layer(agent.center, SemanticMapLayer.INTERSECTION):
        layer = SemanticMapLayer.LANE_CONNECTOR
    else:
        return None, None

    segments: List[LaneGraphEdgeMapObject] = map_api.get_all_map_objects(
        agent.center, layer
    )
    if not segments:
        # If there is no lane in the center of the agents then try the corners
        for corner in agent.box.all_corners():
            segments: List[LaneGraphEdgeMapObject] = map_api.get_all_map_objects(
                corner, layer
            )
            if segments:
                break
        else:
            return None, None

    # Get segment with the closest heading to the agent
    if is_exact_math_mode():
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

    progress = closest_segment.baseline_path.get_nearest_arc_length_from_position(
        agent.center
    )
    return closest_segment, progress
