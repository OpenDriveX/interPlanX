from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Type

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan.common.actor_state.tracked_objects import TrackedObject, TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
from nuplan.common.utils.helpers import get_unique_incremental_track_id
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.simulation.history.simulation_history_buffer import (
    SimulationHistoryBuffer,
)
from nuplan.planning.simulation.observation.abstract_observation import (
    AbstractObservation,
)
from nuplan.planning.simulation.observation.observation_type import (
    DetectionsTracks,
    Observation,
)
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import (
    SimulationIteration,
)

from interplan.planning.simulation.observation.idm.idm_modified_agent_manager import (
    IDMAgentManager,
)
from interplan.planning.simulation.observation.idm.idm_modified_agents_builder import (
    build_idm_agents,
)


class IDMAgents(AbstractObservation):
    """
    Simulate agents based on IDM policy.
    """

    def __init__(
        self,
        target_velocity: float,
        min_gap_to_lead_agent: float,
        headway_time: float,
        accel_max: float,
        decel_max: float,
        open_loop_detections_types: List[str],
        scenario: AbstractScenario,
        minimum_path_length: float = 20,
        planned_trajectory_samples: Optional[int] = None,
        planned_trajectory_sample_interval: Optional[float] = None,
        radius: float = 100,
        IDM_agents_behavior: str = "ASSERTIVE",
    ):
        """
        Constructor for IDMAgents

        :param target_velocity: [m/s] Desired velocity in free traffic
        :param min_gap_to_lead_agent: [m] Minimum relative distance to lead vehicle
        :param headway_time: [s] Desired time headway. The minimum possible time to the vehicle in front
        :param accel_max: [m/s^2] maximum acceleration
        :param decel_max: [m/s^2] maximum deceleration (positive value)
        :param scenario: scenario
        :param open_loop_detections_types: The open-loop detection types to include.
        :param minimum_path_length: [m] The minimum path length to maintain.
        :param planned_trajectory_samples: number of elements to sample for the planned trajectory.
        :param planned_trajectory_sample_interval: [s] time interval of sequence to sample from.
        :param radius: [m] Only agents within this radius around the ego will be simulated.
        """
        self.current_iteration = 0

        self._target_velocity = target_velocity
        self._min_gap_to_lead_agent = min_gap_to_lead_agent
        self._headway_time = headway_time
        self._accel_max = accel_max
        self._decel_max = decel_max
        self._scenario = scenario
        self._open_loop_detections_types: List[TrackedObjectType] = []
        self._minimum_path_length = minimum_path_length
        self._planned_trajectory_samples = planned_trajectory_samples
        self._planned_trajectory_sample_interval = planned_trajectory_sample_interval
        self._radius = radius

        # Prepare IDM agent manager
        self._idm_agent_manager: Optional[IDMAgentManager] = None
        self._initialize_open_loop_detection_types(open_loop_detections_types)

        self.IDM_agents_behavior = IDM_agents_behavior

        self._ego_state: Optional[Any] = None if is_fast_enabled() else scenario.initial_ego_state
        self._cached_open_loop: Optional[
            Tuple[int, Any, Tuple[int, int], bool, List[TrackedObject]]
        ] = None

    @property
    def ego_state(self) -> Any:
        if self._ego_state is None:
            self._ego_state = self._scenario.initial_ego_state
        return self._ego_state

    @ego_state.setter
    def ego_state(self, value: Any) -> None:
        self._ego_state = value

    def __getstate__(self) -> Dict[str, Any]:
        """Exclude transient one-shot open-loop cache when pickling."""
        state = self.__dict__.copy()
        state["_cached_open_loop"] = None
        return state

    def reset(self) -> None:
        """Inherited, see superclass."""
        self.current_iteration = 0
        self._idm_agent_manager = None
        self._cached_open_loop = None

    def _initialize_open_loop_detection_types(
        self, open_loop_detections: List[str]
    ) -> None:
        """
        Initializes open-loop detections with the enum types from TrackedObjectType
        :param open_loop_detections: A list of open-loop detections types as strings
        :return: A list of open-loop detections types as strings as the corresponding TrackedObjectType
        """
        for _type in open_loop_detections:
            try:
                self._open_loop_detections_types.append(TrackedObjectType[_type])
            except KeyError:
                raise ValueError(
                    f"The given detection type {_type} does not exist or is not supported!"
                )

    def _get_idm_agent_manager(self) -> IDMAgentManager:
        """
        Create idm agent manager in case it does not already exists
        :return: IDMAgentManager
        """
        if not self._idm_agent_manager:
            agents, agent_occupancy = build_idm_agents(
                self._target_velocity,
                self._min_gap_to_lead_agent,
                self._headway_time,
                self._accel_max,
                self._decel_max,
                self._minimum_path_length,
                self._scenario,
                self._open_loop_detections_types,
            )
            self._idm_agent_manager = IDMAgentManager(
                agents,
                agent_occupancy,
                self._scenario.map_api,
                self.IDM_agents_behavior,
            )

        return self._idm_agent_manager

    def observation_type(self) -> Type[Observation]:
        """Inherited, see superclass."""
        return DetectionsTracks  # type: ignore

    def initialize(self) -> None:
        """Inherited, see superclass."""
        self._cached_open_loop = None

    @staticmethod
    def _track_id_state() -> Tuple[int, int]:
        return (
            getattr(get_unique_incremental_track_id, "id", 0),
            get_unique_incremental_track_id.cache_info().currsize,
        )

    def get_observation(self) -> DetectionsTracks:
        """Inherited, see superclass."""
        detections = self._get_idm_agent_manager().get_active_agents(
            self.current_iteration,
            self._planned_trajectory_samples,
            self._planned_trajectory_sample_interval,
        )
        if self._open_loop_detections_types:
            open_loop_detections: Optional[List[TrackedObject]] = None
            cached = self._cached_open_loop
            if cached is not None:
                self._cached_open_loop = None
                if (
                    is_fast_enabled()
                    and cached[0] == self.current_iteration
                    and cached[1] is self.ego_state
                    and cached[2] == self._track_id_state()
                    and cached[3] == is_exact_math_mode()
                ):
                    open_loop_detections = cached[4]
            if open_loop_detections is None:
                open_loop_detections = self._get_open_loop_track_objects(
                    self.current_iteration
                )
            if open_loop_detections:
                detections = DetectionsTracks(
                    TrackedObjects(detections.tracked_objects.tracked_objects + open_loop_detections)
                )
        return detections

    def update_observation(
        self,
        iteration: SimulationIteration,
        next_iteration: SimulationIteration,
        history: SimulationHistoryBuffer,
    ) -> None:
        """Inherited, see superclass."""
        self.current_iteration = next_iteration.index
        self._cached_open_loop = None
        tspan = next_iteration.time_s - iteration.time_s
        traffic_light_data = self._scenario.get_traffic_light_status_at_iteration(
            self.current_iteration
        )

        # Extract traffic light data into Dict[traffic_light_status, lane_connector_ids]
        traffic_light_status: Dict[TrafficLightStatusType, List[str]] = defaultdict(
            list
        )
        for data in traffic_light_data:
            traffic_light_status[data.status].append(str(data.lane_connector_id))

        ego_st, _ = history.current_state
        self._ego_state = ego_st
        open_loop_detections = self._get_open_loop_track_objects(self.current_iteration)
        self._get_idm_agent_manager().propagate_agents(
            ego_st,
            tspan,
            self.current_iteration,
            traffic_light_status,
            open_loop_detections,
            self._radius,
        )
        if is_fast_enabled() and self._open_loop_detections_types:
            # One-shot cache consumed by the immediately following get_observation() call;
            # populated only after propagate_agents() succeeds and keyed by strong ego_state ref + mode.
            self._cached_open_loop = (
                self.current_iteration,
                ego_st,
                self._track_id_state(),
                is_exact_math_mode(),
                open_loop_detections,
            )

    def _get_open_loop_track_objects(self, iteration: int) -> List[TrackedObject]:
        """
        Get open-loop tracked objects from scenario.
        :param iteration: The simulation iteration.
        :return: A list of TrackedObjects.
        """
        if is_fast_enabled():
            if self._scenario.agents_modifier:
                ol_detections = (
                    self._scenario.agents_modifier.get_open_loop_objects_at_iteration(
                        iteration, self._open_loop_detections_types
                    )
                )
                pedestrians = self._scenario.agents_modifier.get_pedestrians_at_iteration(
                    self.current_iteration, self.ego_state
                )
                if pedestrians:
                    ol_detections.extend(pedestrians)
                return ol_detections
            fast_of_types = getattr(
                self._scenario, "_fast_get_tracked_objects_of_types_at_iteration", None
            )
            if fast_of_types is not None:
                req_types = list(self._open_loop_detections_types)
                if TrackedObjectType.PEDESTRIAN not in req_types:
                    req_types.append(TrackedObjectType.PEDESTRIAN)
                return fast_of_types(iteration, req_types)

        detections = self._scenario.get_tracked_objects_at_iteration(iteration)
        ol_detections = detections.tracked_objects.get_tracked_objects_of_types(self._open_loop_detections_types)  # type: ignore

        # Add pedestrians to detections (avoid duplicating when PEDESTRIAN is already in open_loop_detections_types)
        if self._scenario.agents_modifier:
            pedestrians = self._scenario.agents_modifier.get_pedestrians_at_iteration(
                self.current_iteration, self.ego_state)
        elif TrackedObjectType.PEDESTRIAN not in self._open_loop_detections_types:
            pedestrians = detections.tracked_objects.get_tracked_objects_of_type(TrackedObjectType.PEDESTRIAN)
        else:
            pedestrians = []
        if pedestrians:
            ol_detections.extend(pedestrians)

        return ol_detections
