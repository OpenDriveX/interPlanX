from typing import List, Optional, Tuple

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan.common.actor_state.agent import Agent, PredictedTrajectory
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2, TimePoint
from nuplan.common.actor_state.waypoint import Waypoint
from nuplan.common.maps.abstract_map_objects import LaneGraphEdgeMapObject
from nuplan.planning.simulation.observation.idm.idm_agent import (
    IDMAgent as NuPlanIDMAgent,
)
from nuplan.planning.simulation.observation.idm.idm_agent import (
    IDMInitialState,
)
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy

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
    ):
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
        if (
            not self._requires_state_update
            and self._full_agent_state is not None
            and self._fast_state_exact == exact_mode
            and not (num_samples and sampling_time)
            and (fast_mode or self._full_agent_state._velocity._array is not None)
        ):
            return self._full_agent_state

        if self._path is not None:
            init_pose = self._initial_state.box.center
            box = OrientedBox.from_new_pose(
                self._initial_state.box, StateSE2(init_pose.x, init_pose.y, init_pose.heading)
            )
            future_trajectory = None
            if num_samples and sampling_time:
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
        return self._full_agent_state
