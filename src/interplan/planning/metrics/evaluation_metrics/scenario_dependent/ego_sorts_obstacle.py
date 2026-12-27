import math
from typing import List, Optional

import numpy as np
from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.exact_math import (
    algo_polyline_index_project,
    build_algo_polyline_index,
    build_exact_polyline_index,
    exact_polyline_index_project,
    exact_polyline_project_point,
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.metrics.evaluation_metrics.base.metric_base import MetricBase
from nuplan.planning.metrics.evaluation_metrics.common.ego_progress_along_expert_route import (
    EgoProgressAlongExpertRouteStatistics,
)
from nuplan.planning.metrics.metric_result import MetricStatistics, MetricStatisticsType, Statistic, TimeSeries
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.simulation.history.simulation_history import SimulationHistory
from nuplan.planning.simulation.observation.idm.utils import path_to_linestring
from shapely import LineString, Point

from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import AgentBehavior, ModifiedAgent


class EgoSortsObstacleStatistics(MetricBase):
    """
    Check if ego trajectory is making progress along expert route more than a minimum required progress.
    """

    def __init__(
        self,
        name: str,
        category: str,
        obstacle_type: str,
        ego_progress_along_expert_route_metric: EgoProgressAlongExpertRouteStatistics,
        metric_score_unit: Optional[str] = None,
    ) -> None:
        """
        Initializes the EgoSortsObstacleStatistics class
        :param name: Metric name
        :param category: Metric category
        :param ego_progress_along_expert_route_metric: Ego progress along expert route metric
        :param metric_score_unit: Metric final score unit.
        """
        super().__init__(name=name, category=category, metric_score_unit=metric_score_unit)

        self.obstacle_type = obstacle_type
        # Initialize lower level metrics
        self._ego_progress_along_expert_route_metric = ego_progress_along_expert_route_metric

    def compute_score(
        self,
        scenario: AbstractScenario,
        metric_statistics: List[Statistic],
        time_series: Optional[TimeSeries] = None,
    ) -> float:
        """Inherited, see superclass."""
        return float(metric_statistics[0].value)

    def compute(self, history: SimulationHistory, scenario: AbstractScenario) -> List[MetricStatistics]:
        """
        Returns the ego_is_making_progress metric
        :param history: History from a simulation engine
        :param scenario: Scenario running this metric
        :return: the estimated metric.
        """
        # Get Ego Expert trajectory
        expert_states = scenario.get_expert_ego_trajectory()
        fast_mode = is_fast_enabled()
        exact_mode = is_exact_math_mode() if fast_mode else False
        exact_cap = None
        algo_cap = None
        if exact_mode:
            expert_xy = np.ascontiguousarray(
                [(float(state._car_footprint._center.x), float(state._car_footprint._center.y)) for state in expert_states],
                dtype=np.float64,
            )
            if expert_xy.ndim == 2 and expert_xy.shape[0] >= 2:
                exact_cap = build_exact_polyline_index(expert_xy)
            cpp = get_fast_sim_cpp() if exact_cap is not None else None
            len_fn = getattr(cpp, "exact_polyline_index_length_c", None) if cpp is not None else None
            if len_fn is not None:
                expert_len = float(len_fn(exact_cap))
            else:
                expert_len = math.fsum(
                    math.hypot(float(expert_xy[i + 1, 0] - expert_xy[i, 0]), float(expert_xy[i + 1, 1] - expert_xy[i, 1]))
                    for i in range(len(expert_xy) - 1)
                )
            ego_expert_linestring = None
        elif fast_mode:
            expert_xy = np.ascontiguousarray(
                [(float(state._car_footprint._center.x), float(state._car_footprint._center.y)) for state in expert_states],
                dtype=np.float64,
            )
            if expert_xy.ndim == 2 and expert_xy.shape[0] >= 2:
                algo_cap = build_algo_polyline_index(expert_xy)
            if algo_cap is not None:
                diffs = np.diff(expert_xy, axis=0)
                expert_len = float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())
                ego_expert_linestring = None
            else:
                ego_expert_linestring = LineString([(state.center.x, state.center.y) for state in expert_states])
                expert_len = ego_expert_linestring.length
        else:
            expert_xy = None
            ego_expert_linestring = path_to_linestring([state.waypoint for state in expert_states])
            expert_len = ego_expert_linestring.length

        # Get Obstacles
        obstacles = []
        if self.obstacle_type == "stopped_vehicle":
            vehicles = \
            scenario.initial_tracked_objects.tracked_objects.get_tracked_objects_of_type(TrackedObjectType.VEHICLE)
            obstacles = [vehicle for vehicle in vehicles if isinstance(vehicle, ModifiedAgent)
                        and vehicle.behavior == AgentBehavior.STOPPED]
        elif self.obstacle_type == "cone":
            obstacles = \
            scenario.initial_tracked_objects.tracked_objects.get_tracked_objects_of_type(TrackedObjectType.TRAFFIC_CONE)
        elif self.obstacle_type == "pedestrian":
            pedestrians_end_locations = [pedestrian[0]._path[-1] for pedestrian in scenario.agents_modifier.pedestrians_list]
            obstacles = [OrientedBox(location, 0.1, 0.1, 0.1) for location in pedestrians_end_locations]

        if not obstacles or expert_len <= 0.0:
            max_obstacle_progress = 0.0
        elif exact_mode:
            def _proj_obs(ox: float, oy: float) -> float:
                if exact_cap is not None:
                    res = exact_polyline_index_project(exact_cap, ox, oy)
                    if res is not None:
                        return res
                return exact_polyline_project_point(expert_xy, ox, oy)

            max_obstacle_progress = (
                max(_proj_obs(float(obstacle.center.x), float(obstacle.center.y)) for obstacle in obstacles)
                / expert_len
            )
        elif algo_cap is not None:
            max_obstacle_progress = (
                max(
                    float(algo_polyline_index_project(algo_cap, float(obstacle.center.x), float(obstacle.center.y)))
                    for obstacle in obstacles
                )
                / expert_len
            )
        else:
            max_obstacle_progress = (
                max(ego_expert_linestring.project(Point(obstacle.center.x, obstacle.center.y)) for obstacle in obstacles)
                / expert_len
            )

        # Load ego_progress_along_expert_route ratio
        ego_sorts_construction_zone = (
            self._ego_progress_along_expert_route_metric.results[0].statistics[-1].value >= max_obstacle_progress
        )
        statistics = [
            Statistic(
                name='ego_sorts_construction_zone',
                unit='boolean',
                value=ego_sorts_construction_zone,
                type=MetricStatisticsType.BOOLEAN,
            )
        ]

        results = self._construct_metric_results(
            metric_statistics=statistics, time_series=None, scenario=scenario, metric_score_unit=self.metric_score_unit
        )

        return results  # type: ignore
