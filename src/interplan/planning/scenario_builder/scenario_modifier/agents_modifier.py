from __future__ import annotations

import logging
import math
import os
import random
import weakref
from collections import OrderedDict
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np
from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.sqlite import (
    fetch_raw_tracked_objects_store_from_db,
    get_allowed_categories_for_types,
    materialize_tracked_objects_from_store,
)
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.agent_state import AgentState
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects import (
    TrackedObjects,
    TrackedObjectType,
)
from nuplan.common.geometry.compute import principal_value
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.abstract_map_objects import LaneGraphEdgeMapObject
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.maps.nuplan_map.lane import NuPlanLane
from nuplan.common.maps.nuplan_map.polyline_map_object import NuPlanPolylineMapObject
from nuplan.database.nuplan_db.nuplan_scenario_queries import (
    get_ego_state_for_lidarpc_token_from_db,
)
from nuplan.planning.metrics.utils.route_extractor import get_current_route_objects
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import (
    extract_tracked_objects,
)
from nuplan.planning.simulation.observation.idm.idm_agents_builder import (
    get_starting_segment,
)
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import (
    STRTreeOccupancyMap,
)
from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
from nuplan.planning.simulation.path.utils import convert_se2_path_to_progress_path
from nuplan.planning.simulation.trajectory.predicted_trajectory import (
    PredictedTrajectory,
)
from pandas import Series
from shapely import MultiLineString, line_merge
from shapely.geometry import Point

from interplan.planning.utils.agent_utils import (
    get_agent_constant_velocity_flat_buffer,
    get_agent_constant_velocity_path,
)

logger = logging.getLogger(__name__)

_AM_FRAME0_CACHE_MAX = 64
_AM_FRAME0_STORE_CACHE: "OrderedDict[Tuple[str, Tuple[int, int, int], str], Any]" = OrderedDict()
_AM_LANE_POLY_CACHE_MAX = 512
# WeakKeyDictionary keyed by map_api; values store NuPlanPolylineMapObject (Shapely LineString + fid,
# zero strong ref to map_api) so GC reclaims maps cleanly with zero leaks.
_AM_MERGED_LANE_POLY_CACHE: "weakref.WeakKeyDictionary[Any, OrderedDict[Tuple[str, float, float, bool], NuPlanPolylineMapObject]]" = (
    weakref.WeakKeyDictionary()
)


def _am_db_sig(log_file: str) -> Optional[Tuple[int, int, int]]:
    try:
        st = os.stat(log_file)
        return (st.st_ino, st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def _get_merged_lane_poly_subcache(
    map_api: Any,
) -> Optional["OrderedDict[Tuple[str, float, float, bool], NuPlanPolylineMapObject]"]:
    try:
        sub = _AM_MERGED_LANE_POLY_CACHE.get(map_api)
        if sub is None:
            sub = OrderedDict()
            _AM_MERGED_LANE_POLY_CACHE[map_api] = sub
        return sub
    except TypeError:
        return None


class _PolylineSeriesShim:
    """Zero-pandas shim matching the ``['fid']`` / ``.geometry`` interface expected by ``NuPlanPolylineMapObject``."""

    __slots__ = ("geometry", "_fid")

    def __init__(self, geometry: Any, fid: str = "7202") -> None:
        self.geometry = geometry
        self._fid = fid

    def __getitem__(self, key: str) -> Any:
        if key == "fid":
            return self._fid
        if key == "geometry":
            return self.geometry
        raise KeyError(key)


class AgentBehavior(Enum):
    # Class to define behavior or the agents
    DEFAULT = 1
    STOPPED = 2
    CAUTIOUS = 3  # Regardless of the IDM config of the observation, this means that if ego and this agent's paths intersects,
    # this agent will do a hard break


class Type_of_Vehicle(Enum):
    DEFAULT = 1  # Any vehicle
    BUS = 2  # A long vehicle


class AgentsModifier:
    def __init__(
        self,
        modification: Dict,
        map_api: AbstractMap,
        log_file: str,
        token_list: str,
        modification_details_dictionary: Dict = {},
        ego_lane=None,
        ego_state: Optional[EgoState] = None,
    ) -> None:
        if not modification:
            logger.warning(
                "Modification parameter is empty. If no modification is desired \
                            please don't use the nuplan modifications scenario builder"
            )
            return

        # Use the initial lidar-pc token (i.e. the scenario token) as random seed to make sure each scenario is reproducible
        # and initializations such as distance of vehicles vary among scenarios
        random.seed(token_list[0])
        self.token_list = token_list
        self.log_file = log_file
        self.modification = modification
        self.mod_details = modification_details_dictionary
        self.map_api = map_api
        self.initial_tracked_objects = []
        self.ego_state: EgoState = (
            ego_state
            if ego_state is not None
            else get_ego_state_for_lidarpc_token_from_db(log_file, token_list[0])
        )
        self.modified_ego_speed = (
            self.ego_state.dynamic_car_state.speed
        )  # By default the default speed of ego in the scenario
        if ego_lane:
            self.ego_lane = ego_lane
        else:
            self.ego_lane, _ = get_starting_segment(self.ego_state, self.map_api)
        self.dmax = modification["decel_max"] if "decel_max" in modification else 2
        self.acomf = modification["accel_max"] if "accel_max" in modification else 1
        self.deleted_agents = []
        self._raw_store_bundle: Any = None
        self._raw_store_tried: bool = False
        self._raw_store_frame0: Any = None
        self._raw_store_frame0_tried: bool = False
        initial_tracked_objects_from_db = self.get_tracked_objects_from_db_at_iteration(0)
        self.max_track_id = (
            max(
                initial_tracked_objects_from_db, key=lambda x: x.metadata.track_id
            ).metadata.track_id
            if initial_tracked_objects_from_db
            else 1
        )
        self.pedestrians_list: List[
            InterpolatedPath, SceneObjectMetadata, Optional[int]
        ] = []
        self.cones = []
        self._ext_occ_map: Optional[STRTreeOccupancyMap] = None
        self._ext_occ_entries: Optional[List[Tuple[str, float, float, float, float, Any]]] = None
        self.example_agent = self.get_example_agent()
        self.special_scenario = (
            self.modification["special_scenario"]
            if "special_scenario" in self.modification
            else None
        )

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_raw_store_bundle"] = None
        state["_raw_store_tried"] = False
        state["_raw_store_frame0"] = None
        state["_raw_store_frame0_tried"] = False
        state["_ext_occ_entries"] = None
        return state

    def _ensure_raw_store_frame0(self) -> Any:
        bundle0 = getattr(self, "_raw_store_frame0", None)
        if bundle0 is None and not getattr(self, "_raw_store_frame0_tried", False):
            self._raw_store_frame0_tried = True
            if self.log_file and os.path.isfile(self.log_file) and self.token_list:
                tok0 = self.token_list[0]
                sig = _am_db_sig(self.log_file)
                cache_key = (self.log_file, sig, tok0) if sig is not None else None
                if cache_key is not None:
                    bundle0 = _AM_FRAME0_STORE_CACHE.get(cache_key)
                    if bundle0 is not None:
                        _AM_FRAME0_STORE_CACHE.move_to_end(cache_key)
                if bundle0 is None:
                    bundle0 = fetch_raw_tracked_objects_store_from_db(
                        self.log_file, [tok0]
                    )
                    if bundle0 is not None and cache_key is not None:
                        _AM_FRAME0_STORE_CACHE[cache_key] = bundle0
                        if len(_AM_FRAME0_STORE_CACHE) > _AM_FRAME0_CACHE_MAX:
                            _AM_FRAME0_STORE_CACHE.popitem(last=False)
                self._raw_store_frame0 = bundle0
        return bundle0

    def _ensure_raw_store(self) -> Any:
        bundle = getattr(self, "_raw_store_bundle", None)
        if bundle is None and not getattr(self, "_raw_store_tried", False):
            self._raw_store_tried = True
            if self.log_file and os.path.isfile(self.log_file):
                bundle = fetch_raw_tracked_objects_store_from_db(
                    self.log_file, list(self.token_list)
                )
                self._raw_store_bundle = bundle
        return bundle

    def _get_tracked_objects_from_db_at_iteration(
        self, iteration: int, allowed_cats: Optional[FrozenSet[str]] = None
    ) -> TrackedObjects:
        if is_fast_enabled():
            bundle = getattr(self, "_raw_store_bundle", None)
            if bundle is None:
                if iteration == 0:
                    bundle = self._ensure_raw_store_frame0()
                else:
                    bundle = self._ensure_raw_store()
            if bundle is not None:
                objs = materialize_tracked_objects_from_store(
                    bundle,
                    self.token_list[iteration],
                    allowed_cats=allowed_cats,
                    return_tuple=False,
                )
                if objs is not None:
                    return TrackedObjects(objs)
        return extract_tracked_objects(self.token_list[iteration], self.log_file, False)

    def get_tracked_objects_from_db_at_iteration(
        self, iteration: int
    ) -> TrackedObjects:
        return self._get_tracked_objects_from_db_at_iteration(iteration)

    def get_open_loop_objects_at_iteration(
        self, iteration: int, open_loop_types: List[TrackedObjectType]
    ) -> List[Any]:
        """Fast open-loop detection query avoiding full vehicle allocation when only cones/non-vehicles are needed."""
        if not is_fast_enabled():
            return self.get_tracked_objects_at_iteration(
                iteration
            ).get_tracked_objects_of_types(open_loop_types)
        if iteration == 0 and self.initial_tracked_objects:
            return self.initial_tracked_objects.get_tracked_objects_of_types(
                open_loop_types
            )
        if (
            iteration >= 1
            and TrackedObjectType.VEHICLE not in open_loop_types
            and type(self) is AgentsModifier
        ):
            # get_tracked_objects_at_iteration(it >= 1) strips all non-vehicles from DB and only
            # appends self.cones; avoid loading the 300-frame SQLite store when vehicles aren't requested.
            if iteration >= len(self.token_list):
                raise IndexError("iteration out of range")
            if not self.cones:
                return []
            cone_reps = sum(
                1 for t in open_loop_types if t == TrackedObjectType.TRAFFIC_CONE
            )
            if cone_reps == 0:
                return []
            cone_objs = [
                StaticObject(
                    TrackedObjectType.TRAFFIC_CONE,
                    OrientedBox(location, 0.5, 0.5, 0.5),
                    metadata,
                )
                for location, metadata in self.cones
            ]
            return cone_objs * cone_reps if cone_reps > 1 else cone_objs
        return self.get_tracked_objects_at_iteration(
            iteration
        ).get_tracked_objects_of_types(open_loop_types)

    def get_example_agent(self):
        """Get agent which will serve as a blueprint to spawn agents when there are no deleted agents"""

        return Agent(
            tracked_object_type=TrackedObjectType.VEHICLE,
            oriented_box=self.ego_state.car_footprint.oriented_box,
            velocity=self.ego_state.dynamic_car_state.rear_axle_velocity_2d,
            metadata=self.ego_state.agent.metadata,
        )

    def _agent_corridor_polygon(self, obj) -> Any:
        if isinstance(obj, Agent):
            if not isinstance(obj, ModifiedAgent):
                # Snap to baseline
                route, _ = get_starting_segment(obj, self.map_api)
                if not route:
                    return None
                state_on_path = route.baseline_path.get_nearest_pose_from_position(
                    obj.center.point
                )
                box_on_baseline = OrientedBox.from_new_pose(
                    obj.box,
                    StateSE2(
                        state_on_path.x, state_on_path.y, state_on_path.heading
                    ),
                )
                obj = ModifiedAgent.from_new_oriented_box(obj, box_on_baseline)
            return get_agent_constant_velocity_flat_buffer(obj, 2.0)
        return obj._box.geometry

    def get_extended_occupancy_map(self) -> STRTreeOccupancyMap:
        occ_map = STRTreeOccupancyMap({})
        for obj in self.tracked_objects:
            poly = self._agent_corridor_polygon(obj)
            if poly is not None:
                occ_map.insert(obj.track_token, poly)
        return occ_map

    def _get_or_build_extended_occupancy_map(self) -> STRTreeOccupancyMap:
        if self._ext_occ_map is None:
            self._ext_occ_map = self.get_extended_occupancy_map()
        return self._ext_occ_map

    @staticmethod
    def _agent_flat_buffer_obb_and_aabb(
        obj: Any,
    ) -> Optional[Tuple[Tuple[float, float, float, float, float], float, float, float, float]]:
        """Exact analytical OBB + AABB for forward-collinear 2s flat buffer (zero Shapely)."""
        if is_exact_math_mode() or not isinstance(obj, Agent):
            return None
        vel = obj._velocity
        vy = float(vel._y)
        vx = float(vel._x)
        if vy != 0.0 or vx < 0.0:
            return None
        box = obj._box
        w = float(box._width)
        length = float(box._length)
        if w <= 0.0 or length <= 0.0:
            return None
        center = box._center
        cx = float(center.x)
        cy = float(center.y)
        h = float(center.heading)
        hl = length * 0.5
        s_max = hl + 2.0 * vx
        rect_l = s_max + hl
        if not (rect_l > 0.0 and math.isfinite(rect_l)):
            return None
        ch = math.cos(h)
        sh = math.sin(h)
        mid = 0.5 * (s_max - hl)
        mcx = cx + mid * ch
        mcy = cy + mid * sh
        rhl = rect_l * 0.5
        rhw = w * 0.5
        ach = abs(ch)
        ash = abs(sh)
        ex = ach * rhl + ash * rhw + 1e-9
        ey = ash * rhl + ach * rhw + 1e-9
        return ((mcx, mcy, h, w, rect_l), mcx - ex, mcy - ey, mcx + ex, mcy + ey)

    def _get_or_build_ext_occ_entries(self) -> List[List[Any]]:
        entries = getattr(self, "_ext_occ_entries", None)
        if entries is None:
            entries = []
            for obj in self.tracked_objects:
                if isinstance(obj, Agent) and not isinstance(obj, ModifiedAgent):
                    route, _ = get_starting_segment(obj, self.map_api)
                    if not route:
                        continue
                    state_on_path = route.baseline_path.get_nearest_pose_from_position(
                        obj.center.point
                    )
                    box_on_baseline = OrientedBox.from_new_pose(
                        obj.box,
                        StateSE2(
                            state_on_path.x, state_on_path.y, state_on_path.heading
                        ),
                    )
                    obj = ModifiedAgent.from_new_oriented_box(obj, box_on_baseline)
                obb_info = self._agent_flat_buffer_obb_and_aabb(obj)
                if obb_info is not None:
                    obb, x0, y0, x1, y1 = obb_info
                    entries.append([obj.track_token, x0, y0, x1, y1, obb, None, obj])
                else:
                    poly = self._agent_corridor_polygon(obj)
                    if poly is not None:
                        b = poly.bounds
                        if len(b) == 4:
                            entries.append([obj.track_token, b[0], b[1], b[2], b[3], None, poly, obj])
            self._ext_occ_entries = entries
        return entries

    def _invalidate_ext_occ(self) -> None:
        self._ext_occ_map = None
        self._ext_occ_entries = None

    def delete_percentage_of_agents(self, percentage):
        pct = float(percentage)
        if not (0.0 <= pct <= 1.0):
            raise ValueError(f"percentage must be in [0.0, 1.0], got {percentage!r}")
        tracked_agents = self.tracked_objects.get_tracked_objects_of_type(
            TrackedObjectType.VEHICLE
        )

        amount_to_delete = int((1.0 - pct) * len(tracked_agents))
        self.deleted_agents = random.sample(tracked_agents, amount_to_delete)
        deleted_ids = {id(obj) for obj in self.deleted_agents}
        # Filter deleted agents
        self.tracked_objects = TrackedObjects(
            [
                obj
                for obj in self.tracked_objects.tracked_objects
                if id(obj) not in deleted_ids
            ]
        )
        self._invalidate_ext_occ()

    def delete_objects(
        self, delete_pedestrians: bool = False, delete_static_objects: bool = True
    ) -> TrackedObjects:
        kept = []
        for obj in self.tracked_objects.tracked_objects:
            obj_type = obj.tracked_object_type
            if obj_type == TrackedObjectType.VEHICLE:
                kept.append(obj)
            elif obj_type == TrackedObjectType.PEDESTRIAN:
                if not delete_pedestrians:
                    kept.append(obj)
            elif not delete_static_objects:
                kept.append(obj)
        self.tracked_objects = TrackedObjects(kept)
        self._invalidate_ext_occ()

    def spawn_agents(self, density) -> tuple[TrackedObjects, float]:
        """
        Spawn agents in pseudo random locations

        """
        locations_speed_to_spawn = []  # Pairs of location / speed to spawn agents
        if density == "h":
            max_distance_between_agents = int(100 / 3)
        elif density == "m":
            max_distance_between_agents = int(100 / 2)
        elif density == "l":
            max_distance_between_agents = int(100)
        else:
            raise AssertionError("Not a valid value for density")

        lanes_to_spawn = [lane for lane in self.ego_lane.parent.interior_edges]

        # Extend the lanes to spawn agents not only to ego but also to the lanes pointed at in the lookup table
        if (
            self.mod_details
            and "roadblock_locations_to_spawn_agents" in self.mod_details
        ):
            if (
                self.special_scenario
                and "roadblock_locations_to_spawn_agents"
                in self.mod_details["special_scenario"][self.special_scenario]
            ):
                locations = self.mod_details["special_scenario"][self.special_scenario][
                    "roadblock_locations_to_spawn_agents"
                ]
            else:
                locations = self.mod_details["roadblock_locations_to_spawn_agents"]
            for location in locations:
                location = Point(*location)
                roadblock = self.map_api.get_one_map_object(
                    location, SemanticMapLayer.ROADBLOCK
                ) or self.map_api.get_one_map_object(
                    location, SemanticMapLayer.ROADBLOCK_CONNECTOR
                )
                lanes_to_spawn.extend(roadblock.interior_edges)

        fast_mode = is_fast_enabled()
        exact_mode = is_exact_math_mode() if fast_mode else False
        ego_c = self.ego_state.center
        ego_cx = float(ego_c.x)
        ego_cy = float(ego_c.y)
        ego_pt = Point(ego_cx, ego_cy) if not fast_mode else None
        ego_outgoing_len = len(self.ego_lane.parent.outgoing_edges)
        poly_subcache = _get_merged_lane_poly_subcache(self.map_api) if fast_mode else None
        for lane in lanes_to_spawn:
            poly_cap = None
            poly_proj_fn = None
            poly_interp_fn = None
            poly_near_fn = None
            poly_dist_hdg = 0.0
            if fast_mode:
                poly_key = (lane.id, ego_cx, ego_cy, exact_mode)
                polyline = poly_subcache.get(poly_key) if poly_subcache is not None else None
                if polyline is not None:
                    assert poly_subcache is not None
                    poly_subcache.move_to_end(poly_key)
                else:
                    list_of_lanes = self.extend_current_lane(
                        lane
                    )  # List of succesive lanes with current lane in center
                    merged_ls = line_merge(
                        MultiLineString(
                            [l_seg.baseline_path._polyline for l_seg in list_of_lanes]
                        )
                    )
                    polyline = NuPlanPolylineMapObject(_PolylineSeriesShim(merged_ls, "7202"))
                    if poly_subcache is not None:
                        poly_subcache[poly_key] = polyline
                        if len(poly_subcache) > _AM_LANE_POLY_CACHE_MAX:
                            poly_subcache.popitem(last=False)
                if exact_mode:
                    if hasattr(polyline, "_ensure_exact_cpp_cap"):
                        cpp_p, cap_p = polyline._ensure_exact_cpp_cap()
                        if cpp_p is not None and cap_p is not None:
                            poly_proj_fn = getattr(cpp_p, "exact_polyline_index_project_c", None)
                            poly_interp_fn = getattr(cpp_p, "exact_polyline_index_interpolate_xy_c", None)
                            poly_near_fn = getattr(cpp_p, "exact_polyline_index_nearest_pose_c", None)
                            if poly_proj_fn is not None and poly_interp_fn is not None and poly_near_fn is not None:
                                poly_cap = cap_p
                                poly_dist_hdg = float(polyline._distance_for_heading_estimation)
                else:
                    if hasattr(polyline, "_ensure_algo_cpp_cap"):
                        cpp_p, cap_p = polyline._ensure_algo_cpp_cap()
                        if cpp_p is not None and cap_p is not None:
                            poly_proj_fn = getattr(cpp_p, "algo_polyline_index_project_c", None)
                            poly_interp_fn = getattr(cpp_p, "algo_polyline_index_interpolate_xy_c", None)
                            poly_near_fn = getattr(cpp_p, "algo_polyline_index_nearest_pose_c", None)
                            if poly_proj_fn is not None and poly_interp_fn is not None and poly_near_fn is not None:
                                poly_cap = cap_p
                                poly_dist_hdg = float(polyline._distance_for_heading_estimation)
            else:
                list_of_lanes = self.extend_current_lane(
                    lane
                )  # List of succesive lanes with current lane in center
                merged_ls = line_merge(
                    MultiLineString(
                        [l_seg.baseline_path._polyline for l_seg in list_of_lanes]
                    )
                )
                polyline = NuPlanPolylineMapObject(
                    Series(
                        {
                            "geometry": merged_ls,
                            "fid": "7202",  # A number that is required for the init but it doesn't do anything
                        }
                    )
                )
            if poly_cap is not None:
                ego_progress = float(poly_proj_fn(poly_cap, ego_cx, ego_cy))
            else:
                if ego_pt is None:
                    ego_pt = Point(ego_cx, ego_cy)
                ego_progress = polyline._polyline.project(ego_pt)

            position = 0
            poly_len = polyline.length
            progress_along_line = poly_len
            lane_speed_limit = lane.speed_limit_mps
            is_ego_lane = lane.id == self.ego_lane.id
            while progress_along_line > 0:
                # Get a new random distance to leading car
                distance_to_leading_car = random.randrange(
                    10, max_distance_between_agents
                )

                progress_along_line -= distance_to_leading_car
                if progress_along_line < 0:
                    continue

                if is_ego_lane and abs(progress_along_line - ego_progress) < 10:
                    distance_to_leading_car += progress_along_line - ego_progress
                    progress_along_line = ego_progress

                # Decide speed
                if position == 0:
                    # If it is the first car and the next roadblock is an intersection then speed enough to reduce it
                    if ego_outgoing_len == 1:
                        speed = lane_speed_limit or 10
                    else:
                        speed = math.sqrt(
                            (2 / 3)
                            * abs(poly_len - progress_along_line)
                            * self.acomf
                        )
                else:
                    reaction_time = max(random.gauss(0.25, 0.05), 0.1)
                    alfa = 3 / (2 * self.dmax)
                    speed_of_leading_car = speed
                    speed = (
                        -reaction_time
                        + math.sqrt(
                            reaction_time**2
                            + 4
                            * alfa
                            * (
                                alfa * (speed_of_leading_car**2)
                                + distance_to_leading_car
                            )
                        )
                    ) / (2 * alfa)
                    speed = min(distance_to_leading_car / 2, speed)
                speed = speed + random.gauss(0, 1)
                if lane_speed_limit:
                    speed = min(speed, lane_speed_limit)
                speed = max(speed, 0)

                # Create list of location, speed pairs to spawn agents
                if progress_along_line - ego_progress == 0:
                    self.modified_ego_speed = speed
                else:
                    if poly_cap is not None:
                        ix, iy = poly_interp_fn(poly_cap, float(progress_along_line))
                        nx, ny, nh = poly_near_fn(poly_cap, ix, iy, poly_dist_hdg)
                        state_at_progress = StateSE2(nx, ny, nh)
                    else:
                        position_at_progress = polyline._polyline.line_interpolate_point(
                            progress_along_line
                        )
                        state_at_progress = polyline.get_nearest_pose_from_position(
                            position_at_progress
                        )
                    locations_speed_to_spawn.append([state_at_progress, speed])

                position += 1

        for location, speed in locations_speed_to_spawn:
            self.add_agent_in_location(location, speed)

        # Add extra agents in lookup table to list to spawn
        if self.mod_details and "extra_agents_to_spawn" in self.mod_details:
            for agent in self.mod_details["extra_agents_to_spawn"]:
                if (
                    len(agent) > 3 and "snap" in agent[3] and agent[3]["snap"]
                ):  # Snap to route
                    lane = get_current_route_objects(
                        self.map_api, StateSE2(*agent[0:2], 0)
                    )[0]
                    assert lane, "Trying to spawn an agent outside a road"
                    location = lane.baseline_path.get_nearest_pose_from_position(
                        StateSE2(*agent[0:2], 0)
                    )
                else:
                    location = StateSE2(*agent[0:2], 0)
                agent_behavior = (
                    AgentBehavior.DEFAULT
                    if len(agent) > 3 and agent[3]["behavior"] == "default"
                    else AgentBehavior.CAUTIOUS
                )
                self.add_agent_in_location(location, agent[2], behavior=agent_behavior)

    def extend_current_lane(self, lane) -> List[NuPlanLane]:
        """Returns a list of succesive lanes which expand 50 meters front and backward from ego position projection in the lane"""
        if is_fast_enabled():
            ec = self.ego_state.center
            bl = lane.baseline_path
            ego_progress = None
            if is_exact_math_mode():
                if hasattr(bl, "_ensure_exact_cpp_cap"):
                    cpp_b, cap_b = bl._ensure_exact_cpp_cap()
                    pfn = getattr(cpp_b, "exact_polyline_index_project_c", None) if cpp_b is not None else None
                    if pfn is not None and cap_b is not None:
                        ego_progress = float(pfn(cap_b, float(ec.x), float(ec.y)))
            else:
                if hasattr(bl, "_ensure_algo_cpp_cap"):
                    cpp_b, cap_b = bl._ensure_algo_cpp_cap()
                    pfn = getattr(cpp_b, "algo_polyline_index_project_c", None) if cpp_b is not None else None
                    if pfn is not None and cap_b is not None:
                        ego_progress = float(pfn(cap_b, float(ec.x), float(ec.y)))
            if ego_progress is None:
                ego_progress = float(bl.get_nearest_arc_length_from_position(ec))
        else:
            ego_progress = lane.baseline_path.linestring.project(
                Point(*self.ego_state.center.point.array)
            )
        return (
            self._extend_current_lane(lane, forward=False, ego_progress=ego_progress)
            + self._extend_current_lane(lane, ego_progress=ego_progress)[1:]
        )

    def _extend_current_lane(
        self,
        lane: LaneGraphEdgeMapObject,
        distance=50,
        forward: bool = True,
        ego_progress: Optional[float] = None,
    ) -> List:
        """Returns a list of succesive lanes which expand 50 meters front or backward from ego position projection in the lane"""
        if ego_progress is None:
            ego_progress = lane.baseline_path.linestring.project(
                Point(*self.ego_state.center.point.array)
            )
        length_extended = (
            lane.baseline_path.length - ego_progress if forward else ego_progress
        )
        extended_lanes: List[LaneGraphEdgeMapObject] = [lane]

        while length_extended < distance:
            candidate_edges = (
                extended_lanes[-1].outgoing_edges
                if forward
                else extended_lanes[0].incoming_edges
            )
            selected_candidate_edges = []

            # Intersection handling / it extend until traffic light intersection
            for edge in candidate_edges:
                if edge.has_traffic_lights():
                    break
                else:
                    selected_candidate_edges.append(edge)
            if not selected_candidate_edges:
                break

            # Select edge with the lowest curvature (prefer going straight)
            if len(selected_candidate_edges) == 1:
                new_segment = selected_candidate_edges[0]
            else:
                best_seg = selected_candidate_edges[0]
                best_c = abs(best_seg.baseline_path.get_curvature_at_arc_length(0.0))
                for edge in selected_candidate_edges[1:]:
                    c_val = abs(edge.baseline_path.get_curvature_at_arc_length(0.0))
                    if c_val < best_c:
                        best_c = c_val
                        best_seg = edge
                new_segment = best_seg

            length_extended += new_segment.baseline_path.length
            extended_lanes.insert(len(extended_lanes) if forward else 0, new_segment)

        return extended_lanes

    def add_agent_in_location(
        self,
        location: StateSE2,
        speed: float = None,
        behavior: AgentBehavior = AgentBehavior.DEFAULT,
        type: Type_of_Vehicle = Type_of_Vehicle.DEFAULT,
    ) -> None:
        fast_mode = is_fast_enabled()
        if is_exact_math_mode():
            spd = (
                float(self.ego_state.dynamic_car_state.rear_axle_velocity_2d.magnitude())
                if speed is None
                else float(speed)
            )
            vel = StateVector2D(spd * math.cos(location.heading), spd * math.sin(location.heading))
        else:
            vel = (
                self.ego_state.dynamic_car_state.rear_axle_velocity_2d
                if (speed is None or speed)
                else StateVector2D(speed, 0)
            )
        # Prefer to spawn agents who where previously deleted
        if fast_mode:
            if self.deleted_agents:
                src = self.deleted_agents.pop(0)
                if type == type.BUS:
                    obox = OrientedBox(
                        location, 7.455735206604004, 2.0785977840423584, 1.951879620552063
                    )
                else:
                    sb = src._box
                    obox = OrientedBox(location, sb._length, sb._width, sb._height)
                sm = src._metadata
                md = ModifiedSceneObjectMetadata(
                    sm.timestamp_us, sm.token, sm.track_id, sm.track_token, sm.category_name, behavior
                )
                agent = ModifiedAgent(
                    src._tracked_object_type,
                    obox,
                    vel,
                    md,
                    src._angular_velocity,
                    None,
                    None,
                    behavior=behavior,
                )
            else:
                src = self.example_agent
                if type == type.BUS:
                    obox = OrientedBox(
                        location, 7.455735206604004, 2.0785977840423584, 1.951879620552063
                    )
                else:
                    sb = src._box
                    obox = OrientedBox(location, sb._length, sb._width, sb._height)
                self.max_track_id += 1
                md = ModifiedSceneObjectMetadata(
                    timestamp_us=self.ego_state.scene_object_metadata.timestamp_us,
                    token=f"{random.randrange(16**16):=16x}",
                    track_id=self.max_track_id,
                    track_token=f"{random.randrange(16**16):=16x}",
                    category_name="vehicle",
                    behavior=behavior,
                )
                agent = ModifiedAgent(
                    src._tracked_object_type,
                    obox,
                    vel,
                    md,
                    src._angular_velocity,
                    None,
                    None,
                    behavior=behavior,
                )
        else:
            if self.deleted_agents:
                if type == type.BUS:
                    oriented_box = OrientedBox(
                        location, 7.455735206604004, 2.0785977840423584, 1.951879620552063
                    )
                    agent = ModifiedAgent.from_new_oriented_box(
                        self.deleted_agents[0], oriented_box
                    )
                else:
                    agent = ModifiedAgent.from_new_pose(self.deleted_agents[0], location)
                self.deleted_agents.pop(0)
            else:
                if type == type.BUS:
                    oriented_box = OrientedBox(
                        location, 7.455735206604004, 2.0785977840423584, 1.951879620552063
                    )
                    agent = ModifiedAgent.from_new_oriented_box(
                        self.example_agent, oriented_box
                    )
                else:
                    agent = ModifiedAgent.from_new_pose(self.example_agent, location)
                # It's almost improbable that random returns a token which an agent already has
                agent._metadata = SceneObjectMetadata(
                    timestamp_us=self.ego_state.scene_object_metadata.timestamp_us,
                    token=f"{random.randrange(16**16):=16x}",
                    track_id=self.max_track_id + 1,
                    track_token=f"{random.randrange(16**16):=16x}",
                    category_name="vehicle",
                )
                self.max_track_id += 1

            agent._velocity = vel
            agent.behavior = behavior
        agent: ModifiedAgent

        # Check for agents that intersects THIS agent's path
        if fast_mode:
            entries = self._get_or_build_ext_occ_entries()
            obb_info = self._agent_flat_buffer_obb_and_aabb(agent)
            agent_corridor = None
            if obb_info is not None:
                c_obb, cx0, cy0, cx1, cy1 = obb_info
                has_bounds = True
            else:
                c_obb = None
                agent_corridor = get_agent_constant_velocity_flat_buffer(agent, 2.0)
                cb = agent_corridor.bounds
                has_bounds = len(cb) == 4
                if has_bounds:
                    cx0, cy0, cx1, cy1 = cb
                else:
                    cx0 = cy0 = cx1 = cy1 = 0.0
            cpp_mod = get_fast_sim_cpp() if c_obb is not None else None
            obb_hit_c = getattr(cpp_mod, "obb_exact_intersects_c", None) if cpp_mod is not None else None
            intersecting_ids: Set[str] = set()
            if has_bounds and entries:
                for entry in entries:
                    if entry[3] < cx0 or entry[1] > cx1 or entry[4] < cy0 or entry[2] > cy1:
                        continue
                    e_obb = entry[5]
                    if c_obb is not None and e_obb is not None and obb_hit_c is not None:
                        if obb_hit_c(
                            c_obb[0], c_obb[1], c_obb[2], c_obb[3], c_obb[4],
                            e_obb[0], e_obb[1], e_obb[2], e_obb[3], e_obb[4],
                        ):
                            intersecting_ids.add(entry[0])
                        continue
                    if agent_corridor is None:
                        agent_corridor = get_agent_constant_velocity_flat_buffer(agent, 2.0)
                    poly = entry[6]
                    if poly is None:
                        poly = self._agent_corridor_polygon(entry[7])
                        entry[6] = poly
                    if poly is not None and poly.intersects(agent_corridor):
                        intersecting_ids.add(entry[0])
            if intersecting_ids:
                roadblock = self.map_api.get_one_map_object(location.point, SemanticMapLayer.ROADBLOCK) or \
                    self.map_api.get_all_map_objects(location.point, SemanticMapLayer.ROADBLOCK_CONNECTOR)[0]
                roadblock_id = roadblock.id
                if behavior != AgentBehavior.STOPPED and roadblock_id != self.ego_lane.get_roadblock_id():
                    return
                elif behavior == AgentBehavior.STOPPED:
                    removed_tokens: Set[str] = set()
                    kept_objs = []
                    for tracked_obj in self.tracked_objects.tracked_objects:
                        if tracked_obj.track_token in intersecting_ids and not (
                            isinstance(tracked_obj, ModifiedAgent)
                            and tracked_obj.behavior == AgentBehavior.STOPPED
                        ):
                            removed_tokens.add(tracked_obj.track_token)
                        else:
                            kept_objs.append(tracked_obj)
                    self.tracked_objects = TrackedObjects(kept_objs)
                    if removed_tokens:
                        entries[:] = [e for e in entries if e[0] not in removed_tokens]
                        if self._ext_occ_map is not None:
                            self._ext_occ_map.remove(list(removed_tokens))
            self.tracked_objects.tracked_objects.append(agent)
            if has_bounds:
                entries.append([agent._metadata.track_token, cx0, cy0, cx1, cy1, c_obb, agent_corridor, agent])
            if self._ext_occ_map is not None:
                if agent_corridor is None:
                    agent_corridor = get_agent_constant_velocity_flat_buffer(agent, 2.0)
                self._ext_occ_map.set(agent._metadata.track_token, agent_corridor)
            return

        agent_corridor = get_agent_constant_velocity_flat_buffer(agent, 2.0)
        ext_occ = self._get_or_build_extended_occupancy_map()
        intersecting_agents = ext_occ.intersects(agent_corridor)

        if intersecting_agents.size > 0:
            roadblock = self.map_api.get_one_map_object(location.point, SemanticMapLayer.ROADBLOCK) or \
                self.map_api.get_all_map_objects(location.point, SemanticMapLayer.ROADBLOCK_CONNECTOR)[0]
            roadblock_id = roadblock.id
            if behavior != AgentBehavior.STOPPED and roadblock_id != self.ego_lane.get_roadblock_id():
                return
            elif behavior == AgentBehavior.STOPPED:
                # If we are spawning a stopped vehicle over a already (not stopped) spawned vehicle,
                # the other vehicle gets deleted
                intersecting_ids = set(intersecting_agents.get_all_ids())
                removed_tokens_list: List[str] = []
                kept_objs = []
                for tracked_obj in self.tracked_objects.tracked_objects:
                    if tracked_obj.track_token in intersecting_ids and not (
                        isinstance(tracked_obj, ModifiedAgent)
                        and tracked_obj.behavior == AgentBehavior.STOPPED
                    ):
                        removed_tokens_list.append(tracked_obj.track_token)
                    else:
                        kept_objs.append(tracked_obj)
                self.tracked_objects = TrackedObjects(kept_objs)
                if removed_tokens_list:
                    ext_occ.remove(removed_tokens_list)

        self.tracked_objects.tracked_objects.append(agent)
        ext_occ.set(agent.track_token, agent_corridor)

    def spawn_agents_for_special_scenarios(self):
        if (
            "stopped_vehicle"
            in self.mod_details["special_scenario"][self.special_scenario]
        ):
            for vehicle in self.mod_details["special_scenario"][self.special_scenario][
                "stopped_vehicle"
            ]:
                location_to_spawn = StateSE2(*vehicle)
                self.add_agent_in_location(location_to_spawn, 0, AgentBehavior.STOPPED)
        if "stopped_bus" in self.mod_details["special_scenario"][self.special_scenario]:
            for vehicle in self.mod_details["special_scenario"][self.special_scenario][
                "stopped_bus"
            ]:
                location_to_spawn = StateSE2(*vehicle)
                self.add_agent_in_location(
                    location_to_spawn, 0, AgentBehavior.STOPPED, type=Type_of_Vehicle.BUS
                )
        if (
            "pedestrian" in self.mod_details["special_scenario"][self.special_scenario]
            and not self.pedestrians_list
        ):
            for pedestrian in self.mod_details["special_scenario"][
                self.special_scenario
            ]["pedestrian"]:
                start_point = Point2D(*pedestrian[0:2])
                end_point = Point2D(*pedestrian[2:-1])
                heading = principal_value(math.atan2(
                end_point.y - start_point.y, end_point.x - start_point.x,
                ))
                self.pedestrians_list.append(  # [Path, Metadata, Iteration to become active]
                    [
                        InterpolatedPath(
                            convert_se2_path_to_progress_path(
                                [
                                    StateSE2(*start_point, heading),
                                    StateSE2(*end_point, heading),
                                ]
                            )
                        ),
                        SceneObjectMetadata(
                            timestamp_us=1624917811949521,
                            token=f"{random.randrange(16**16):=16x}",
                            track_id=random.randint(100, 1000),
                            track_token=f"{random.randrange(16**16):=16x}",
                            category_name="pedestrian",
                        ),
                        pedestrian[4],
                    ]
                )
        if (
            "cones" in self.mod_details["special_scenario"][self.special_scenario]
            and not self.cones
        ):
            for cone in self.mod_details["special_scenario"][self.special_scenario][
                "cones"
            ]:
                self.cones.append(
                    [
                        StateSE2(*cone[:2], np.random.uniform(low=-np.pi, high=np.pi)),
                        SceneObjectMetadata(
                            timestamp_us=1624917811949521,
                            token=f"{random.randrange(16**16):=16x}",
                            track_id=random.randint(100, 1000),
                            track_token=f"{random.randrange(16**16):=16x}",
                            category_name="traffic_cone",
                        ),
                    ]
                )
        self.add_cones()

    def get_tracked_objects_at_iteration(self, iteration: int) -> TrackedObjects:
        if is_fast_enabled():
            if iteration == 0 and self.initial_tracked_objects:
                return self.initial_tracked_objects
            vehicle_cats = get_allowed_categories_for_types((TrackedObjectType.VEHICLE,))
            self.tracked_objects = self._get_tracked_objects_from_db_at_iteration(
                iteration, allowed_cats=vehicle_cats
            )
            self._invalidate_ext_occ()
            if any(
                obj.tracked_object_type != TrackedObjectType.VEHICLE
                for obj in self.tracked_objects.tracked_objects
            ):
                self.delete_objects(delete_pedestrians=True)
        else:
            self.tracked_objects = self.get_tracked_objects_from_db_at_iteration(iteration)
            self._invalidate_ext_occ()
            # Delete Pedestrians and static objects
            self.delete_objects(delete_pedestrians=True)
        if iteration == 0:

            if self.initial_tracked_objects:
                return self.initial_tracked_objects

            # Filter agents by percentage
            if "amount_of_agents" in self.modification.keys():
                self.delete_percentage_of_agents(self.modification["amount_of_agents"])
            # Spawn agents according to density
            elif "density" in self.modification.keys():
                self.delete_percentage_of_agents(0)
                self.spawn_agents(density=self.modification["density"])

            if "special_scenario" in self.modification.keys():
                if "density" not in self.modification.keys():
                    self.delete_percentage_of_agents(0)
                self.spawn_agents_for_special_scenarios()

            self.initial_tracked_objects = self.tracked_objects
            return self.tracked_objects
        else:
            # Add cones in case it is a special scenario
            self.add_cones()

            return TrackedObjects(self.tracked_objects.tracked_objects)

    def get_initial_tracked_objects_and_ego_speed(self):
        """
        Calculates the first iteration and by doing that an ego speed is set acording to ego
        position among the new spawned agents
        """
        tracked_objects = self.get_tracked_objects_at_iteration(0)
        return tracked_objects, self.modified_ego_speed

    def get_pedestrians_at_iteration(self, iteration, ego_state: EgoState) -> List[Agent]:
        """
        Get pedestrians depending on the iteration and ego state
        """
        path: InterpolatedPath
        pedestrians = []
        fast_mode = is_fast_enabled()
        if fast_mode and not self.pedestrians_list:
            return pedestrians
        ego_current_lane = None
        ego_current_progress = 0.0
        if not fast_mode:
            ego_current_lane, ego_current_progress = get_starting_segment(
                ego_state, self.map_api
            )
        for index, (path, metadata, iteration_to_activate) in enumerate(
            self.pedestrians_list
        ):
            if not iteration_to_activate:
                if ego_current_lane is None:
                    ego_current_lane, ego_current_progress = get_starting_segment(
                        ego_state, self.map_api
                    )
                # Pedestrian initial progress along ego lane
                pedestrian_initial_location = path.get_state_at_progress(0)
                pedestrian_progress = ego_current_lane.baseline_path.linestring.project(
                    Point(*pedestrian_initial_location.serialize())
                )
                # If pedestrian is not close to ego lane, add the distance from the last point of
                # ego lane to the pedestrian
                if (
                    abs(pedestrian_progress - ego_current_lane.baseline_path.length)
                    < 0.1
                ):
                    pedestrian_progress += pedestrian_initial_location.distance_to(
                        ego_current_lane.baseline_path.discrete_path[-1]
                    )

                # If ego is distance_to_activate_pedestrian meters along the route where it will meet with pedestrian,
                # pedestrian becomes active
                distance_to_activate_pedestrian = 50
                if abs(pedestrian_progress - ego_current_progress) <= distance_to_activate_pedestrian:
                    iteration_to_activate = iteration
                    self.pedestrians_list[index][2] = iteration
                else:
                    continue

            # Get the progress, which will increase is constantly since iteration_to_activate
            progress = path.get_end_progress() * (
                min(
                    max(0, iteration - iteration_to_activate)
                    / min(iteration_to_activate + 150, len(self.token_list)),
                    1,
                )  # 15 seconds to cross the street
            )
            pedestrian_location = StateSE2(
                *path.get_state_at_progress(progress).serialize()
            )
            pedestrians.append(
                Agent(
                    tracked_object_type=TrackedObjectType.PEDESTRIAN,
                    oriented_box=OrientedBox(
                        pedestrian_location,
                        0.9000033778444835,
                        0.7913900336773054,
                        1.789137980584556,
                    ),
                    velocity=StateVector2D(0, 0),
                    metadata=metadata,
                )
            )

        return pedestrians

    def add_cones(self):
        for location, metadata in self.cones:
            self.tracked_objects.tracked_objects.append(
                StaticObject(
                    TrackedObjectType.TRAFFIC_CONE,
                    OrientedBox(location, 0.5, 0.5, 0.5),
                    metadata,
                )
            )
        if self.cones:
            self._invalidate_ext_occ()


class ModifiedAgent(Agent):
    def __init__(
        self,
        tracked_object_type: TrackedObjectType,
        oriented_box: OrientedBox,
        velocity: StateVector2D,
        metadata: SceneObjectMetadata,
        angular_velocity: float | None = None,
        predictions: List[PredictedTrajectory] | None = None,
        past_trajectory: PredictedTrajectory | None = None,
        behavior=AgentBehavior.DEFAULT,
    ):
        if not (type(metadata) is ModifiedSceneObjectMetadata and metadata.behavior == behavior):
            metadata = ModifiedSceneObjectMetadata.from_scene_object_metadata(
                metadata, behavior=behavior
            )  # Add behavior to metadata
        super().__init__(
            tracked_object_type,
            oriented_box,
            velocity,
            metadata,
            angular_velocity,
            predictions,
            past_trajectory,
        )

    @property
    def behavior(self):
        return self.metadata.behavior

    @behavior.setter
    def behavior(self, behavior: AgentBehavior):
        self._metadata = ModifiedSceneObjectMetadata.from_scene_object_metadata(
            self.metadata, behavior=behavior
        )

    def get_path_to_go(self, seconds=3):
        """
        Get trajectory of the agent by doing a constant velocity projection.
        The path will start from location of the back side of the car in the current position and will end in the location
        of the front part of the vehicle in the last position droven by the car.

        """
        return get_agent_constant_velocity_path(self, seconds)

    @classmethod
    def from_new_pose(cls, agent: AgentState, pose: StateSE2) -> AgentState:
        return cls(
            tracked_object_type=agent.tracked_object_type,
            oriented_box=OrientedBox.from_new_pose(agent.box, pose),
            velocity=agent.velocity,
            metadata=agent.metadata,
            angular_velocity=agent.angular_velocity,
            predictions=None,
            past_trajectory=None,
        )

    @classmethod
    def from_new_oriented_box(cls, agent: AgentState, box: OrientedBox) -> AgentState:
        return cls.from_agent_state(
            AgentState(
                agent.tracked_object_type,
                box,
                agent.velocity,
                agent.metadata,
                agent.angular_velocity,
            )
        )


class ModifiedSceneObjectMetadata(SceneObjectMetadata):
    def __init__(
        self,
        timestamp_us: int,
        token: str,
        track_id: Optional[int],
        track_token: Optional[str],
        category_name,
        behavior=AgentBehavior.DEFAULT,
    ):
        super().__init__(timestamp_us, token, track_id, track_token, category_name)
        self.behavior = behavior

    @classmethod
    def from_scene_object_metadata(
        cls,
        SOM: SceneObjectMetadata,
        timestamp=None,
        token=None,
        track_id=None,
        track_token=None,
        category_name=None,
        behavior=None,
    ):
        timestamp_us = timestamp or SOM.timestamp_us
        token = token or SOM.token
        track_id = track_id or SOM.track_id
        track_token = track_token or SOM.track_token
        category_name = category_name or SOM.category_name
        behavior = behavior or (
            SOM.behavior if isinstance(SOM, cls) else AgentBehavior.DEFAULT
        )

        return cls(timestamp_us, token, track_id, track_token, category_name, behavior)
