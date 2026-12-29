from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan.common.actor_state.agent import Agent, PredictedTrajectory
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2, TimePoint
from nuplan.common.actor_state.waypoint import Waypoint
from nuplan.common.maps.abstract_map_objects import LaneGraphEdgeMapObject
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
from nuplan.planning.simulation.observation.idm.idm_agent import (
    IDMAgent as NuPlanIDMAgent,
)
from nuplan.planning.simulation.observation.idm.idm_agent import (
    IDMInitialState,
)
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm.idm_states import IDMAgentState
from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath

from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import (
    AgentBehavior,
    ModifiedSceneObjectMetadata,
)

__all__ = ["IDMAgent", "IDMInitialState"]


class IDMAgent(NuPlanIDMAgent):
    """interPlan IDM smart-agent inheriting nuplan-devkitX's dual-mode C++20 fast hooks."""

    def __init__(
        self,
        start_iteration: int,
        initial_state: IDMInitialState,
        route: List[LaneGraphEdgeMapObject],
        policy: IDMPolicy,
        minimum_path_length: float,
        max_route_len: int = 5,
        _prebuilt_path: Optional[InterpolatedPath] = None,
    ):
        if _prebuilt_path is not None:
            self._start_iteration = start_iteration
            self._initial_state = initial_state
            self._state = IDMAgentState(initial_state.path_progress, initial_state.velocity.x)
            self._route = deque(route, maxlen=max_route_len)
            self._path = _prebuilt_path
            self._policy = policy
            self._minimum_path_length = minimum_path_length
            box = initial_state.box
            bw = float(box._width)
            bl = float(box._length)
            bh = float(box._height)
            self._size = (bw, bl, bh)
            self._fast_width = bw
            self._fast_length = bl
            self._fast_height = bh
            self._fast_half_w = bw * 0.5
            self._fast_half_l = bl * 0.5
            self._fast_initial_ts = TimePoint(initial_state.metadata.timestamp_us)
            self._fast_static_tuple = (
                self._fast_initial_ts,
                initial_state.metadata,
                initial_state.tracked_object_type,
            )
            self._fast_path_start = float(
                getattr(_prebuilt_path, "_start_progress", _prebuilt_path.get_start_progress())
            )
            self._fast_path_end = float(
                getattr(_prebuilt_path, "_end_progress", _prebuilt_path.get_end_progress())
            )
            self._requires_state_update = True
            self._fast_state_exact = None
            self._full_agent_state = None
            bc = box._center
            self._fast_pose_x = float(bc.x)
            self._fast_pose_y = float(bc.y)
            self._fast_pose_h = float(bc.heading)
            self._fast_path_version = 0
            self._fast_end_seg_out = None
            self._fast_proj_fp_key = None
            self._fast_proj_fp_val = None
            self._fast_proj_spec_key = None
            self._fast_proj_spec_val = None
            self._fast_path_xy_key = None
            self._fast_path_xy_val = None
            self._fast_path_buf_key = None
            self._fast_path_buf_val = None
        else:
            super().__init__(
                start_iteration=start_iteration,
                initial_state=initial_state,
                route=route,
                policy=policy,
                minimum_path_length=minimum_path_length,
                max_route_len=max_route_len,
            )
        meta = initial_state.metadata
        self._agent_behavior: AgentBehavior = (
            meta.behavior if isinstance(meta, ModifiedSceneObjectMetadata) else AgentBehavior.DEFAULT
        )
        self._is_stopped: bool = self._agent_behavior == AgentBehavior.STOPPED
        self._fast_path_bounds_ver: int = -1
        self._fast_path_bounds_val: Optional[Tuple[float, float, float, float]] = None
        self._fast_last_lane: Optional[LaneGraphEdgeMapObject] = route[0] if route else None
        self._fast_lazy_tag: Tuple[str, "IDMAgent"] = ("idm_agent", self)
        self._fast_batch_cache: Optional[Tuple[Any, ...]] = None
        self._fast_plan_blocked: Optional[Tuple[object, bool, Tuple[str, ...], Tuple[str, ...]]] = None

    def _fast_can_skip_plan_route(
        self,
        green_lc_set: Optional[set],
        red_lc_set: Optional[set],
    ) -> bool:
        """Return True iff plan_route is guaranteed to be a no-op under current traffic lights."""
        blk = self._fast_plan_blocked
        if blk is None or self._route[-1] is not blk[0]:
            return False
        if not blk[1]:
            return True
        tl_ids = blk[2]
        if tl_ids:
            if green_lc_set is None:
                return False
            if green_lc_set:
                for eid in tl_ids:
                    if eid in green_lc_set:
                        return False
        non_tl_ids = blk[3]
        if non_tl_ids:
            if red_lc_set is None or not red_lc_set:
                return False
            for eid in non_tl_ids:
                if eid not in red_lc_set:
                    return False
        return True

    def _fast_record_plan_blocked(
        self,
        seg_out_cache: Optional[Dict[str, Tuple[Tuple[Any, str, bool], ...]]] = None,
    ) -> None:
        """Record outgoing-edge metadata after a no-op plan_route so subsequent steps skip it in O(1)."""
        end_seg = self._route[-1]
        if seg_out_cache is not None:
            out_meta = seg_out_cache.get(end_seg.id)
            if out_meta is None:
                out_meta = tuple((e, e.id, e.has_traffic_lights()) for e in end_seg.outgoing_edges)
                seg_out_cache[end_seg.id] = out_meta
        else:
            cached_out = getattr(self, "_fast_end_seg_out", None)
            if cached_out is not None and cached_out[0] is end_seg:
                out_meta = cached_out[1]
            else:
                out_meta = tuple((e, e.id, e.has_traffic_lights()) for e in end_seg.outgoing_edges)
                self._fast_end_seg_out = (end_seg, out_meta)
        if not out_meta:
            self._fast_plan_blocked = (end_seg, False, (), ())
            return
        tl_ids = tuple(eid for _, eid, has_tl in out_meta if has_tl)
        non_tl_ids = tuple(eid for _, eid, has_tl in out_meta if not has_tl)
        self._fast_plan_blocked = (end_seg, True, tl_ids, non_tl_ids)

    def plan_route(
        self,
        traffic_light_status: Dict[TrafficLightStatusType, List[str]],
        green_lc_set: Optional[Set[str]] = None,
        red_lc_set: Optional[Set[str]] = None,
        seg_out_cache: Optional[Dict[str, Tuple[Tuple[Any, str, bool], ...]]] = None,
        seg_curv_cache: Optional[Dict[str, float]] = None,
    ) -> None:
        """Fast plan_route sharing map outgoing-edge & curvature caches across all agents."""
        if not is_fast_enabled():
            super().plan_route(traffic_light_status, green_lc_set=green_lc_set, red_lc_set=red_lc_set)
            return
        if (
            self._path is not None
            and getattr(self._path, "_fast_enabled", False)
            and (self._fast_path_end - self._state.progress)
            >= self._minimum_path_length + self._policy._target_velocity * self._policy._headway_time
        ):
            return
        green_lookup: Any = green_lc_set
        red_lookup: Any = red_lc_set
        while (
            (self._fast_path_end - self._state.progress)
            if (self._path is not None and getattr(self._path, "_fast_enabled", False))
            else self.get_progress_to_go()
        ) < self._minimum_path_length + self._policy._target_velocity * self._policy._headway_time:
            end_seg = self._route[-1]
            if seg_out_cache is not None:
                out_meta = seg_out_cache.get(end_seg.id)
                if out_meta is None:
                    out_meta = tuple((e, e.id, e.has_traffic_lights()) for e in end_seg.outgoing_edges)
                    seg_out_cache[end_seg.id] = out_meta
            else:
                cached_out = getattr(self, "_fast_end_seg_out", None)
                if cached_out is not None and cached_out[0] is end_seg:
                    out_meta = cached_out[1]
                else:
                    out_meta = tuple((e, e.id, e.has_traffic_lights()) for e in end_seg.outgoing_edges)
                    self._fast_end_seg_out = (end_seg, out_meta)
            if not out_meta:
                break
            selected_outgoing_edges = []
            for edge, edge_id, has_tl in out_meta:
                if has_tl:
                    if green_lookup is None:
                        green_lookup = traffic_light_status[TrafficLightStatusType.GREEN]
                    if edge_id in green_lookup:
                        selected_outgoing_edges.append(edge)
                else:
                    if red_lookup is None:
                        red_lookup = traffic_light_status[TrafficLightStatusType.RED]
                    if edge_id not in red_lookup:
                        selected_outgoing_edges.append(edge)
            if not selected_outgoing_edges:
                break
            if len(selected_outgoing_edges) == 1:
                new_segment = selected_outgoing_edges[0]
            else:
                best_seg = selected_outgoing_edges[0]
                if seg_curv_cache is not None:
                    best_c = seg_curv_cache.get(best_seg.id)
                    if best_c is None:
                        best_c = abs(best_seg.baseline_path.get_curvature_at_arc_length(0.0))
                        seg_curv_cache[best_seg.id] = best_c
                    for cand in selected_outgoing_edges[1:]:
                        c_val = seg_curv_cache.get(cand.id)
                        if c_val is None:
                            c_val = abs(cand.baseline_path.get_curvature_at_arc_length(0.0))
                            seg_curv_cache[cand.id] = c_val
                        if c_val < best_c:
                            best_c = c_val
                            best_seg = cand
                else:
                    best_c = abs(best_seg.baseline_path.get_curvature_at_arc_length(0.0))
                    for cand in selected_outgoing_edges[1:]:
                        c_val = abs(cand.baseline_path.get_curvature_at_arc_length(0.0))
                        if c_val < best_c:
                            best_c = c_val
                            best_seg = cand
                new_segment = best_seg

            self._route.append(new_segment)
            self._path = create_path_from_se2(self.get_path_to_go() + new_segment.baseline_path.discrete_path)
            self._state.progress = 0
            self._fast_path_start = float(self._path.get_start_progress())
            self._fast_path_end = float(self._path.get_end_progress())
            self._fast_path_version += 1
            self._fast_proj_fp_key = None
            self._fast_proj_fp_val = None
            self._fast_proj_spec_key = None
            self._fast_proj_spec_val = None
            self._fast_path_xy_key = None
            self._fast_path_xy_val = None
            self._fast_path_buf_key = None
            self._fast_path_buf_val = None

    def _fast_get_path_bounds(self) -> Optional[Tuple[float, float, float, float]]:
        """Cached path XY bounding box inflated by half-width for O(1) ego_expanded AABB rejection."""
        if self._fast_path_bounds_ver == self._fast_path_version and self._fast_path_bounds_val is not None:
            return self._fast_path_bounds_val
        path = self._path
        if path is None or not getattr(path, "_fast_enabled", False):
            return None
        xy = path._xy_arr
        if xy is None or len(xy) == 0:
            return None
        hw = self._fast_half_w + 1e-6
        xs = xy[:, 0]
        ys = xy[:, 1]
        bounds = (float(xs.min()) - hw, float(ys.min()) - hw, float(xs.max()) + hw, float(ys.max()) + hw)
        self._fast_path_bounds_ver = self._fast_path_version
        self._fast_path_bounds_val = bounds
        return bounds

    def _fast_get_current_lane(self, point) -> LaneGraphEdgeMapObject:
        """Return route lane containing ``point`` with O(1) last-lane hit fast path."""
        last = self._fast_last_lane
        if last is not None and last in self._route and last.contains_point(point):
            return last
        for lane in self._route:
            if lane.contains_point(point):
                self._fast_last_lane = lane
                return lane
        raise StopIteration

    def _get_bounded_progress(self) -> float:
        """Return progress clamped to path bounds, or raw progress when _path is None."""
        if self._path is None:
            return float(self._state.progress)
        return super()._get_bounded_progress()

    def _get_agent_at_progress(
        self, progress: float, num_samples: Optional[int] = None, sampling_time: Optional[float] = None
    ) -> Agent:
        """Return agent box at progress, preserving unsnapped pose for STOPPED modified agents."""
        if not self._is_stopped:
            return super()._get_agent_at_progress(progress, num_samples, sampling_time)

        exact_mode = is_exact_math_mode()
        fast_mode = is_fast_enabled()
        has_pred = bool(num_samples and sampling_time)
        pred_key = (int(num_samples), float(sampling_time)) if has_pred else None
        if (
            not self._requires_state_update
            and self._full_agent_state is not None
            and self._fast_state_exact == exact_mode
            and (
                (not has_pred and (self._path is None or not self._full_agent_state._predictions))
                or (
                    has_pred
                    and bool(self._full_agent_state._predictions)
                    and getattr(self, "_fast_state_pred_key", None) == pred_key
                )
            )
            and (fast_mode or self._full_agent_state._velocity._array is not None)
        ):
            return self._full_agent_state

        if self._path is not None:
            init_pose = self._initial_state.box.center
            box = OrientedBox.from_new_pose(
                self._initial_state.box, StateSE2(init_pose.x, init_pose.y, init_pose.heading)
            )
            future_trajectory = None
            if has_pred:
                progress_samples = [
                    self._clamp_progress(progress + self.velocity * sampling_time * (step + 1))
                    for step in range(num_samples)
                ]
                future_poses = self._path.get_state_at_progresses(progress_samples)
                time_stamps = [TimePoint(int(1e6 * sampling_time * (step + 1))) for step in range(num_samples)]
                init_way_point = [Waypoint(TimePoint(0), box, self._velocity_to_global_frame(init_pose.heading))]
                waypoints = [
                    Waypoint(
                        time,
                        OrientedBox.from_new_pose(self._initial_state.box, pose),
                        self._velocity_to_global_frame(pose.heading),
                    )
                    for time, pose in zip(time_stamps, future_poses)
                ]
                future_trajectory = PredictedTrajectory(1.0, init_way_point + waypoints)

            self._full_agent_state = Agent(
                metadata=self._initial_state.metadata,
                oriented_box=box,
                velocity=self._velocity_to_global_frame(init_pose.heading),
                tracked_object_type=self._initial_state.tracked_object_type,
                predictions=[future_trajectory] if future_trajectory is not None else [],
            )
            self._fast_pose_x = float(init_pose.x)
            self._fast_pose_y = float(init_pose.y)
            self._fast_pose_h = float(init_pose.heading)
        else:
            self._full_agent_state = Agent(
                metadata=self._initial_state.metadata,
                oriented_box=self._initial_state.box,
                velocity=self._initial_state.velocity,
                tracked_object_type=self._initial_state.tracked_object_type,
                predictions=self._initial_state.predictions,
            )
            init_pose = self._initial_state.box.center
            self._fast_pose_x = float(init_pose.x)
            self._fast_pose_y = float(init_pose.y)
            self._fast_pose_h = float(init_pose.heading)
        self._requires_state_update = False
        self._fast_state_exact = exact_mode
        self._fast_state_pred_key = pred_key
        return self._full_agent_state
