"""Genuine randomized property-based tests covering all 60 CPU-testable bugs in interPlanX.

Every test uses the zero-dependency micro-framework in ``tests._prop_testing`` and invokes
actual production Python/C++20 code paths with randomized inputs, asserting real behavioral
invariants (differential parity, arbitrary-precision oracle comparison, roundtrips, NaN/Inf
safety, cache isolation, weakref reclamation, concurrency, and process isolation).
"""

from __future__ import annotations

import collections.abc
import contextlib
import gc
import math
import os
import pickle
import random
import sqlite3
import sys
import typing
import weakref
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple
from unittest.mock import MagicMock

import hydra
import numpy as np
import pandas as pd
import pytest
from nuplan._fast.config import math_mode
from nuplan._fast.hardware import HardwareProfile
from nuplan._fast.idm import fast_idm_construct_occupancy_map
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import (
    Point2D,
    StateSE2,
    StateVector2D,
    TimePoint,
)
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters, get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import (
    SemanticMapLayer,
    TrafficLightStatusData,
    TrafficLightStatusType,
)
from nuplan.common.utils.helpers import get_unique_incremental_track_id
from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioExtractionInfo
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm.idm_states import IDMAgentState
from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner,
    PlannerInitialization,
    PlannerInput,
)
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import (
    SimulationIteration,
)
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from omegaconf import OmegaConf
from shapely.geometry import LineString, Point, Polygon

from interplan.planning.metrics.aggregator.interplan_weighted_average_metric_aggregator import (
    InterplanWeightedAverageMetricAggregator,
)
from interplan.planning.scenario_builder.nuplan_db import modified_nuplan_scenario as mns_mod
from interplan.planning.scenario_builder.nuplan_db.modified_nuplan_scenario import (
    _EXPERT_ROUTE_PLAN_CACHE,
    _INIT_EGO_LANE_CACHE,
    ModifiedNuPlanScenario,
    _get_map_subcache,
)
from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import (
    AgentBehavior,
    AgentsModifier,
    ModifiedAgent,
    ModifiedSceneObjectMetadata,
)
from interplan.planning.scenario_builder.scenario_utils import (
    ModificationsSerializableDictionary as ModDict,
)
from interplan.planning.simulation.interplan_simulation import Simulation
from interplan.planning.simulation.observation.idm.idm_modified_agent_manager import (
    IDMAgentManager,
)
from interplan.planning.simulation.observation.idm.idm_modified_agents_builder import (
    build_idm_agents,
)
from interplan.planning.simulation.observation.idm.modified_idm_agent import (
    IDMAgent,
    IDMInitialState,
)
from interplan.planning.simulation.observation.idm_modified_agents import IDMAgents
from interplan.planning.simulation.planner.idm_mobil_planner import IDMMobilPlanner
from interplan.planning.utils.agent_utils import (
    get_agent_constant_velocity_flat_buffer,
    get_agent_constant_velocity_geometry,
    get_agent_constant_velocity_path,
)
from interplan.planning.utils.hardware import resolve_worker_plan_from_cfg
from interplan.planning.utils.math_mode import (
    MATH_MODE_ALGO_EXACT,
    MATH_MODE_MATH_EXACT,
    apply_math_mode_from_cfg,
    get_math_mode,
    resolve_math_mode_from_cfg,
)
from tests._fixtures import (
    SyntheticScenario,
    build_connected_nuplan_map,
    build_synthetic_db,
    make_ego,
    make_modified_agents,
)
from tests._prop_testing import (
    assume,
    booleans,
    floats,
    forall,
    integers,
    lists,
    sampled_from,
    text,
)
from tests.test_perf_optimizations import _build_westbound_pi_wrap_map
from tests.test_r15_native_eval import _write_synthetic_gpkg_and_db


@contextlib.contextmanager
def _temp_env(**updates: Optional[str]) -> Iterator[None]:
    """Temporarily apply env var updates (None means unset) and restore exact prior state."""
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.fixture(scope="module")
def shared_world():
    return build_connected_nuplan_map(n_roadblocks=6, n_lanes=3, rb_len=55.0, conn_len=16.0)


@pytest.fixture(scope="module")
def westbound_world():
    return _build_westbound_pi_wrap_map()


@pytest.fixture(scope="module")
def synth_gpkg_db(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("interplan_prop_gpkg_db")
    maps_root, db_path, map_name, init_tok, init_ts, route_rbs = _write_synthetic_gpkg_and_db(
        root, n_frames=16
    )
    return root, maps_root, db_path, map_name, init_tok, init_ts, route_rbs


def _make_full_synthetic_db(
    db_path: Path,
    ego_states: List[EgoState],
    init_agents: List[Agent],
    route_rb_ids: List[str],
) -> List[str]:
    tokens = build_synthetic_db(str(db_path), ego_states, init_agents)
    conn = sqlite3.connect(str(db_path))
    try:
        lidar_tok = bytes([0xAA] * 16)
        scene_tok = bytes([0xBB] * 16)
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS lidar (token BLOB PRIMARY KEY, channel TEXT);
            CREATE TABLE IF NOT EXISTS scene (token BLOB PRIMARY KEY, roadblock_ids TEXT);
            """
        )
        conn.execute("INSERT OR REPLACE INTO lidar VALUES (?, 'MergedPointCloud')", (lidar_tok,))
        conn.execute("INSERT OR REPLACE INTO scene VALUES (?, ?)", (scene_tok, " ".join(route_rb_ids)))
        conn.execute("UPDATE lidar_pc SET lidar_token = ?, scene_token = ?", (lidar_tok, scene_tok))
        conn.commit()
    finally:
        conn.close()
    return tokens


# Picklable custom planners used across CowZygote / GPU pipeline / custom runner tests (BUG-44..59)
class _PropConstVelPlanner(AbstractPlanner):
    def __init__(self, speed: float = 5.0, fail: bool = False, tag: str = "ok") -> None:
        self._speed = float(speed)
        self._fail = bool(fail)
        self._tag = str(tag)
        self._seen_map_name: Optional[str] = None

    def name(self) -> str:
        return f"PropConstVelPlanner_{self._tag}"

    def observation_type(self) -> type:
        return DetectionsTracks

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._seen_map_name = initialization.map_api.map_name

    def compute_planner_trajectory(self, current_input: PlannerInput) -> InterpolatedTrajectory:
        if self._fail:
            raise RuntimeError(f"intentional_prop_planner_failure_{self._tag}")
        ego = current_input.history.ego_states[-1]
        vp = ego.car_footprint.vehicle_parameters
        t0 = ego.time_us
        c = ego.center
        ch = math.cos(c.heading)
        sh = math.sin(c.heading)
        states = [ego]
        for k in range(1, 5):
            dt = 0.2 * k
            states.append(
                EgoState.build_from_center(
                    center=StateSE2(c.x + self._speed * dt * ch, c.y + self._speed * dt * sh, c.heading),
                    center_velocity_2d=StateVector2D(self._speed, 0.0),
                    center_acceleration_2d=StateVector2D(0.0, 0.0),
                    tire_steering_angle=0.0,
                    time_point=TimePoint(t0 + int(dt * 1_000_000)),
                    vehicle_parameters=vp,
                )
            )
        return InterpolatedTrajectory(states)


class _PropEnvProbePlanner(_PropConstVelPlanner):
    """Planner asserting exact tracked/untracked env var state inside CoW zygote workers."""

    def __init__(self, expected_present: dict[str, str], expected_absent: List[str]) -> None:
        super().__init__(speed=4.0, fail=False, tag="env_probe")
        self._expected_present = dict(expected_present)
        self._expected_absent = list(expected_absent)

    def compute_planner_trajectory(self, current_input: PlannerInput) -> InterpolatedTrajectory:
        for k, v in self._expected_present.items():
            actual = os.environ.get(k)
            if actual != v:
                raise AssertionError(f"Env {k}: expected {v!r}, got {actual!r}")
        for k in self._expected_absent:
            if k in os.environ:
                raise AssertionError(f"Stale env {k} unexpectedly present: {os.environ[k]!r}")
        return super().compute_planner_trajectory(current_input)


class _PropBatchedPlanner(AbstractPlanner):
    """Batched planner without initialize_batch to verify cross-city wave & error isolation."""

    consume_batched_inputs = True

    def __init__(self, bad_scenario_name: Optional[str] = None, raise_mode: str = "short_traj") -> None:
        self._bad_name = bad_scenario_name
        self._raise_mode = raise_mode
        self._wave_cities: List[set[str]] = []
        self._active_city: Optional[str] = None
        self._init_cities: List[str] = []

    def name(self) -> str:
        return "PropBatchedPlanner"

    def observation_type(self) -> type:
        return DetectionsTracks

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._active_city = initialization.map_api.map_name
        self._init_cities.append(self._active_city)

    def compute_planner_trajectory(self, current_input: PlannerInput) -> InterpolatedTrajectory:
        ego = current_input.history.ego_states[-1]
        vp = ego.car_footprint.vehicle_parameters
        c = ego.center
        st1 = EgoState.build_from_center(
            center=StateSE2(c.x + 1.0, c.y, c.heading),
            center_velocity_2d=StateVector2D(5.0, 0.0),
            center_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(ego.time_us + 200_000),
            vehicle_parameters=vp,
        )
        return InterpolatedTrajectory([ego, st1])

    def compute_planner_trajectories(self, current_inputs: List[PlannerInput]) -> List[AbstractTrajectory]:
        self._wave_cities.append({self._active_city or ""})
        out: List[AbstractTrajectory] = []
        for idx, inp in enumerate(current_inputs):
            ego = inp.history.ego_states[-1]
            if self._bad_name is not None and idx == 0 and inp.iteration.index == 0 and self._raise_mode == "short_traj":
                # Return malformed 1-state trajectory object to test single-scenario isolation
                class _ShortTraj(AbstractTrajectory):
                    def __init__(self, s: EgoState) -> None:
                        self._s = s

                    @property
                    def start_time(self) -> TimePoint:
                        return self._s.time_point

                    @property
                    def end_time(self) -> TimePoint:
                        return self._s.time_point

                    def get_state_at_time(self, time_point: TimePoint) -> EgoState:
                        return self._s

                    def get_state_at_times(self, time_points: List[TimePoint]) -> List[EgoState]:
                        return [self._s for _ in time_points]

                    def get_sampled_trajectory(self) -> List[EgoState]:
                        return [self._s]

                out.append(_ShortTraj(ego))
            else:
                out.append(self.compute_planner_trajectory(inp))
        return out


class _PropNestedMainPlanner(_PropConstVelPlanner):
    """Non-__main__ planner holding a nested __main__ helper object (BUG-54)."""

    def __init__(self, helper: Any, tag: str = "nested_main") -> None:
        super().__init__(speed=5.0, fail=False, tag=tag)
        self._helper = helper

    def compute_planner_trajectory(self, current_input: PlannerInput) -> InterpolatedTrajectory:
        self._speed = float(self._helper.speed)
        return super().compute_planner_trajectory(current_input)


class _PropMapProxyGpkgProbePlanner(_PropConstVelPlanner):
    """Planner asserting _cow_zygote map_proxies passes the exact expected gpkg_path (BUG-60)."""

    def __init__(self, expected_gpkg: str, tag: str = "gpkg_probe") -> None:
        super().__init__(speed=5.0, fail=False, tag=tag)
        self._expected_gpkg = str(expected_gpkg)

    def initialize(self, initialization: PlannerInitialization) -> None:
        actual_gpkg = getattr(initialization.map_api, "_native_gpkg_path", None)
        if actual_gpkg != self._expected_gpkg:
            raise AssertionError(
                f"map_proxies gpkg_path alias detected: expected {self._expected_gpkg!r}, got {actual_gpkg!r}"
            )
        super().initialize(initialization)


# =============================================================================
# [INTERPLANX-BUG-01] Python 3.10+ collections.abc.Generator import & annotations
# =============================================================================


@forall(
    trials=25,
    method_name=sampled_from(
        [
            "get_past_tracked_objects",
            "get_tracked_objects_at_iteration",
            "get_ego_state_at_iteration",
            "get_mission_goal",
            "get_route_roadblock_ids",
            "_ensure_agents_modifier",
            "_ensure_expert_route",
        ]
    ),
    num_samples=integers(1, 5),
)
def test_prop_bug01_modified_nuplan_scenario_generator_annotations_and_runtime(
    shared_world, method_name: str, num_samples: int
) -> None:
    """[INTERPLANX-BUG-01] Importing modified_nuplan_scenario and evaluating type hints + generator runtime succeeds."""
    assert mns_mod.Generator is collections.abc.Generator
    fn = getattr(ModifiedNuPlanScenario, method_name)
    hints = typing.get_type_hints(fn, globalns=vars(mns_mod))
    assert isinstance(hints, dict)
    if method_name == "get_past_tracked_objects":
        ret = hints["return"]
        assert typing.get_origin(ret) is collections.abc.Generator

    # Behavioral check: calling get_past_tracked_objects returns a genuine collections.abc.Generator
    nmap, _rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = shared_world
    ags = make_modified_agents(2, x0, y_curve, n_lanes=2, t_us=0, seed=num_samples)

    class _StubScen(ModifiedNuPlanScenario):
        @property
        def map_api(self):
            return nmap

        @property
        def database_interval(self) -> float:
            return 0.1

    scen = object.__new__(_StubScen)
    scen.get_tracked_objects_at_iteration = lambda _it: DetectionsTracks(TrackedObjects(ags))  # type: ignore[method-assign]
    gen = ModifiedNuPlanScenario.get_past_tracked_objects(
        scen, iteration=0, time_horizon=num_samples * 0.1, num_samples=num_samples
    )
    assert isinstance(gen, collections.abc.Generator)
    frames = list(gen)
    assert len(frames) == num_samples + 1
    assert all(isinstance(f, DetectionsTracks) for f in frames)


# =============================================================================
# [INTERPLANX-BUG-02] AgentsModifier.extend_current_lane valid return annotation
# =============================================================================


@forall(
    trials=25,
    method_name=sampled_from(
        [
            "extend_current_lane",
            "_extend_current_lane",
            "get_tracked_objects_from_db_at_iteration",
            "get_open_loop_objects_at_iteration",
            "delete_objects",
            "__getstate__",
        ]
    ),
    rb_idx=integers(1, 4),
    lane_idx=integers(0, 2),
)
def test_prop_bug02_agents_modifier_type_hints_and_extend_lane(
    shared_world, method_name: str, rb_idx: int, lane_idx: int
) -> None:
    """[INTERPLANX-BUG-02] All AgentsModifier type hints resolve cleanly (no list(NuPlanLane) TypeError)."""
    from nuplan.common.maps.nuplan_map.lane import NuPlanLane

    from interplan.planning.scenario_builder.scenario_modifier import agents_modifier as am_mod

    fn = getattr(AgentsModifier, method_name)
    hints = typing.get_type_hints(fn, globalns=vars(am_mod))
    assert isinstance(hints, dict)
    if method_name == "extend_current_lane":
        assert typing.get_origin(hints["return"]) is list
        assert typing.get_args(hints["return"]) == (NuPlanLane,)

    # Behavioral execution of extend_current_lane on randomized lanes
    nmap, _rbs, lanes_by_rb, _lcs, (x0, _y0, _lw, y_curve) = shared_world
    vp = get_pacifica_parameters()
    lane = nmap.get_map_object(lanes_by_rb[rb_idx][lane_idx], SemanticMapLayer.LANE)
    pt = lane.baseline_path.discrete_path[len(lane.baseline_path.discrete_path) // 2]
    am = object.__new__(AgentsModifier)
    am.ego_state = make_ego(pt.x, pt.y, pt.heading, 8.0, 0, vp)
    extended = am.extend_current_lane(lane)
    assert isinstance(extended, list)
    assert len(extended) >= 1
    assert any(seg.id == lane.id for seg in extended)


# =============================================================================
# [INTERPLANX-BUG-03] No pkg_resources / pytorch_lightning; Hydra pkg:// compose
# =============================================================================


@forall(
    trials=6,
    mode_choice=sampled_from([None, "algo_exact", "math_exact"]),
    seed_val=integers(1, 10000),
    exp_suffix=text(min_size=1, max_size=8, alphabet="abcdef0123456789"),
)
def test_prop_bug03_run_simulation_clean_import_and_hydra_compose(
    mode_choice: Optional[str], seed_val: int, exp_suffix: str
) -> None:
    """[INTERPLANX-BUG-03] run_simulation never imports pkg_resources/pytorch_lightning and composes Hydra pkg:// configs."""
    import interplan.planning.script.run_simulation as rs_mod

    assert "pkg_resources" not in sys.modules
    assert "pytorch_lightning" not in sys.modules
    assert callable(rs_mod.run_simulation) and callable(rs_mod.main)

    searchpath = (
        "hydra.searchpath=["
        "pkg://interplan.planning.script.config.common,"
        "pkg://interplan.planning.script.config.simulation,"
        "pkg://interplan.planning.script.experiments,"
        "pkg://nuplan.planning.script.config.common,"
        "pkg://nuplan.planning.script.config.simulation,"
        "pkg://nuplan.planning.script.experiments"
        "]"
    )
    overrides = [
        searchpath,
        "+simulation=default_interplan_benchmark",
        "planner=idm_mobil_planner",
        "scenario_filter=interplan10",
        f"seed={seed_val}",
        f"experiment_name=prop_{exp_suffix}",
    ]
    if mode_choice is not None:
        overrides.append(f"math_mode={mode_choice}")

    with hydra.initialize_config_module(
        version_base=None, config_module="nuplan.planning.script.config.simulation"
    ):
        cfg = hydra.compose(config_name="default_simulation", overrides=overrides)
        assert int(cfg.seed) == seed_val
        assert cfg.experiment_name == f"prop_{exp_suffix}"
        assert resolve_math_mode_from_cfg(cfg) == mode_choice


# =============================================================================
# [INTERPLANX-BUG-04] Simulation.goal_reached empty/1pt/mutated/reset/cross-mode
# =============================================================================


@forall(
    trials=30,
    n_pts=sampled_from([0, 1, 2, 3, 5, 12, 25]),
    repr_kind=sampled_from(["StateSE2", "Point2D", "tuple"]),
    ox=floats(1e5, 5e6, allow_subnormal=False, allow_neg_zero=False),
    oy=floats(1e5, 5e6, allow_subnormal=False, allow_neg_zero=False),
    mutation=sampled_from(["none", "append", "replace_end", "reverse", "replace_list"]),
    fast_flag=sampled_from(["0", "1"]),
    cpp_flag=sampled_from(["0", "1"]),
    mode_name=sampled_from(["algo_exact", "math_exact"]),
    ego_delta=floats(-0.5, 0.5, allow_subnormal=False),
)
def test_prop_bug04_goal_reached_empty_mutation_reset_cross_mode(
    n_pts: int,
    repr_kind: str,
    ox: float,
    oy: float,
    mutation: str,
    fast_flag: str,
    cpp_flag: str,
    mode_name: str,
    ego_delta: float,
) -> None:
    """[INTERPLANX-BUG-04] Simulation.goal_reached handles empty/1-pt/mutated trajectories, reset, and mode keys."""
    vp = get_pacifica_parameters()

    def _wrap_pt(x: float, y: float) -> Any:
        if repr_kind == "StateSE2":
            return StateSE2(x, y, 0.0)
        if repr_kind == "Point2D":
            return Point2D(x, y)
        return (x, y)

    pts_xy = [(ox + 2.0 * k, oy + 0.05 * k) for k in range(n_pts)]
    traj = [_wrap_pt(x, y) for x, y in pts_xy]
    goal_xy = pts_xy[max(0, n_pts - 2)] if n_pts >= 2 else (ox, oy)
    goal = StateSE2(goal_xy[0], goal_xy[1], 0.0)

    sim = object.__new__(Simulation)
    scen = MagicMock()
    scen.modified_expert_trajectory = traj
    scen.get_mission_goal.return_value = goal
    sim._scenario = scen
    sim._setup = MagicMock()
    sim._history = None
    sim._history_buffer = None
    sim._is_simulation_running = True
    sim._cached_expert_traj_ref = None
    sim._cached_expert_traj_sig = None
    sim._cached_expert_linestring = None
    sim._cached_expert_xy = None
    sim._cached_expert_exact_cap = None
    sim._cached_expert_algo_cap = None
    sim._cached_exact_proj_fn = None
    sim._cached_algo_proj_fn = None
    sim._cached_goal_progress = {}
    sim._last_tl_iter = None
    sim._last_tl_data = None

    ego_probe = make_ego(goal_xy[0] - 0.1 + ego_delta, goal_xy[1], 0.0, 5.0, 0, vp)

    with _temp_env(NUPLAN_FAST=fast_flag, NUPLAN_FAST_CPP=cpp_flag, NUPLAN_MATH_MODE=mode_name):
        if n_pts == 0:
            if fast_flag == "1":
                assert sim.goal_reached(ego_probe) is False
            return
        if n_pts == 1:
            if fast_flag == "1":
                res = sim.goal_reached(ego_probe)
                assert isinstance(res, bool)
            return

        r1 = sim.goal_reached(ego_probe)
        ls_ref = LineString(pts_xy)
        expected1 = bool(ls_ref.project(Point(ego_probe.center.x, ego_probe.center.y)) > ls_ref.project(Point(*goal_xy)) - 0.1)
        if abs(ego_delta) > 1e-4:
            assert r1 is expected1

        # Cross-mode cache isolation: toggle mode and cpp and verify distinct cache keys
        if fast_flag == "1":
            other_mode = "algo_exact" if mode_name == "math_exact" else "math_exact"
            with _temp_env(NUPLAN_MATH_MODE=other_mode):
                _ = sim.goal_reached(ego_probe)
            assert len({k[:2] for k in sim._cached_goal_progress}) == 2

            # In-place mutation or replacement invalidates cache
            if mutation == "append":
                new_pt = (pts_xy[-1][0] + 10.0, pts_xy[-1][1])
                pts_xy.append(new_pt)
                traj.append(_wrap_pt(*new_pt))
            elif mutation == "replace_end":
                new_pt = (pts_xy[-1][0] + 12.0, pts_xy[-1][1] + 1.0)
                pts_xy[-1] = new_pt
                traj[-1] = _wrap_pt(*new_pt)
            elif mutation == "reverse":
                pts_xy.reverse()
                traj.reverse()
            elif mutation == "replace_list":
                pts_xy = [(ox + 3.0 * k, oy - 0.1 * k) for k in range(n_pts + 1)]
                scen.modified_expert_trajectory = [_wrap_pt(x, y) for x, y in pts_xy]

            ls_mut = LineString(pts_xy)
            ego_far = make_ego(pts_xy[-1][0] + 5.0, pts_xy[-1][1], 0.0, 5.0, 100_000, vp)
            r_mut = sim.goal_reached(ego_far)
            exp_mut = bool(ls_mut.project(Point(ego_far.center.x, ego_far.center.y)) > ls_mut.project(Point(*goal_xy)) - 0.1)
            assert r_mut is exp_mut

            # reset() must purge all caches
            sim.reset()
            assert sim._cached_expert_xy is None
            assert sim._cached_expert_exact_cap is None
            assert sim._cached_expert_algo_cap is None
            assert len(sim._cached_goal_progress) == 0


# =============================================================================
# [INTERPLANX-BUG-05] Sub-ULP UTM radius boundary under math_exact
# =============================================================================


@forall(
    trials=30,
    ex=floats(1e5, 5e6, allow_subnormal=False, allow_neg_zero=False),
    ey=floats(1e5, 5e6, allow_subnormal=False, allow_neg_zero=False),
    radius=floats(1.0, 500.0, allow_subnormal=False, allow_neg_zero=False),
    sub_dy=floats(1e-8, 1e-5, allow_subnormal=False, allow_neg_zero=False),
    angle=floats(-math.pi, math.pi, allow_subnormal=False),
    radial_eps=floats(-1e-5, 1e-5, allow_subnormal=False),
)
def test_prop_bug05_filter_agents_out_of_range_math_exact_utm_boundary(
    ex: float, ey: float, radius: float, sub_dy: float, angle: float, radial_eps: float
) -> None:
    """[INTERPLANX-BUG-05] _filter_agents_out_of_range retains agent iff exact real (ax-ex)^2 + (ay-ey)^2 <= r^2."""
    getcontext().prec = 80
    vp = get_pacifica_parameters()
    ego = make_ego(ex, ey, 0.0, 5.0, 0, vp)

    probes = {
        "exact_r": (ex + radius, ey),
        "sub_ulp_out": (ex + radius, ey + sub_dy),
        "sub_ulp_in": (math.nextafter(ex + radius, ex), ey),
        "angled": (ex + (radius + radial_eps) * math.cos(angle), ey + (radius + radial_eps) * math.sin(angle)),
    }

    agents = {}
    occ = STRTreeOccupancyMap({})
    for tok, (ax, ay) in probes.items():
        box = OrientedBox(StateSE2(ax, ay, 0.0), 4.5, 2.0, 1.5)
        md = ModifiedSceneObjectMetadata(0, tok, 1, tok, "vehicle", AgentBehavior.STOPPED)
        init_st = IDMInitialState(md, TrackedObjectType.VEHICLE, box, StateVector2D(0.0, 0.0), 0.0, [])
        stub_path = create_path_from_se2([StateSE2(ax, ay, 0.0), StateSE2(ax + 2.5, ay, 0.0), StateSE2(ax + 5.0, ay, 0.0)])
        ag = IDMAgent(0, init_st, [], IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 20.0, _prebuilt_path=stub_path)
        ag._fast_pose_x = float(ax)
        ag._fast_pose_y = float(ay)
        ag._fast_pose_h = 0.0
        ag._requires_state_update = False
        ag._fast_state_exact = True
        agents[tok] = ag
        occ.insert(tok, box.geometry)

    mgr = IDMAgentManager(agents, occ, MagicMock(), "DEFAULT")
    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE="math_exact"):
        mgr._filter_agents_out_of_range(ego, radius)

    d_ex = Decimal.from_float(ex)
    d_ey = Decimal.from_float(ey)
    d_r2 = Decimal.from_float(radius) ** 2
    expected_kept = set()
    for tok, (ax, ay) in probes.items():
        d2 = (Decimal.from_float(ax) - d_ex) ** 2 + (Decimal.from_float(ay) - d_ey) ** 2
        if d2 <= d_r2:
            expected_kept.add(tok)

    assert set(mgr.agents.keys()) == expected_kept
    assert set(mgr.agent_occupancy.get_all_ids()) == expected_kept


# =============================================================================
# [INTERPLANX-BUG-06] Pathless STOPPED IDMAgent updates _fast_pose_x/y/h
# =============================================================================


@forall(
    trials=30,
    ax=floats(1e5, 5e6, allow_subnormal=False, allow_neg_zero=False),
    ay=floats(1e5, 5e6, allow_subnormal=False, allow_neg_zero=False),
    heading=floats(-math.pi, math.pi, allow_subnormal=False),
    has_path=booleans(),
    radius=floats(10.0, 150.0, allow_subnormal=False, allow_neg_zero=False),
    is_near=booleans(),
)
def test_prop_bug06_pathless_stopped_agent_syncs_fast_pose(
    ax: float, ay: float, heading: float, has_path: bool, radius: float, is_near: bool
) -> None:
    """[INTERPLANX-BUG-06] STOPPED IDMAgent (with or without _path) syncs _fast_pose_x/y/h so range filter is exact."""
    vp = get_pacifica_parameters()
    box = OrientedBox(StateSE2(ax, ay, heading), 4.5, 2.0, 1.5)
    md = ModifiedSceneObjectMetadata(0, "s_tok", 1, "s_trk", "vehicle", AgentBehavior.STOPPED)
    init_st = IDMInitialState(md, TrackedObjectType.VEHICLE, box, StateVector2D(0.0, 0.0), 0.0, [])
    ch_p, sh_p = math.cos(heading), math.sin(heading)
    prebuilt = create_path_from_se2(
        [
            StateSE2(ax, ay, heading),
            StateSE2(ax + 2.5 * ch_p, ay + 2.5 * sh_p, heading),
            StateSE2(ax + 5.0 * ch_p, ay + 5.0 * sh_p, heading),
        ]
    )
    ag = IDMAgent(0, init_st, [], IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 20.0, _prebuilt_path=prebuilt)
    if not has_path:
        ag._path = None
    # Simulate stale origin pose prior to _get_agent_at_progress
    ag._fast_pose_x = 0.0
    ag._fast_pose_y = 0.0
    ag._fast_pose_h = 0.0
    ag._requires_state_update = True

    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE="algo_exact"):
        mat = ag._get_agent_at_progress(0.0)
        assert mat is not None
        assert ag._fast_pose_x == ax
        assert ag._fast_pose_y == ay
        assert ag._fast_pose_h == heading

        offset = radius * 0.5 if is_near else radius + 20.0
        ego = make_ego(ax + offset, ay, 0.0, 5.0, 0, vp)
        occ = STRTreeOccupancyMap({"s_trk": box.geometry})
        mgr = IDMAgentManager({"s_trk": ag}, occ, MagicMock(), "DEFAULT")
        mgr._filter_agents_out_of_range(ego, radius)
        assert ("s_trk" in mgr.agents) is is_near


# =============================================================================
# [INTERPLANX-BUG-07] get_active_agents never returns None in TrackedObjects
# =============================================================================


@forall(
    trials=30,
    behavior=sampled_from([AgentBehavior.DEFAULT, AgentBehavior.STOPPED]),
    mode_name=sampled_from(["algo_exact", "math_exact"]),
    req_update=booleans(),
    full_state_none=booleans(),
    cached_exact=sampled_from([None, True, False]),
    num_samples=sampled_from([0, 3]),
)
def test_prop_bug07_get_active_agents_never_returns_none(
    shared_world,
    behavior: AgentBehavior,
    mode_name: str,
    req_update: bool,
    full_state_none: bool,
    cached_exact: Optional[bool],
    num_samples: int,
) -> None:
    """[INTERPLANX-BUG-07] get_active_agents materializes valid Agents even when _full_agent_state is None."""
    nmap, _rbs, lanes_by_rb, _lcs, (_x0, _y0, _lw, _yc) = shared_world
    lane = nmap.get_map_object(lanes_by_rb[0][0], SemanticMapLayer.LANE)
    p0 = lane.baseline_path.discrete_path[2]
    box = OrientedBox(StateSE2(p0.x, p0.y, p0.heading), 4.5, 2.0, 1.5)
    md = ModifiedSceneObjectMetadata(0, "tok_07", 7, "trk_07", "vehicle", behavior)
    init_st = IDMInitialState(md, TrackedObjectType.VEHICLE, box, StateVector2D(5.0, 0.0), 1.0, [])
    ag = IDMAgent(0, init_st, [lane], IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 20.0)

    if not full_state_none:
        _ = ag.agent
    else:
        ag._full_agent_state = None
    ag._requires_state_update = req_update
    ag._fast_state_exact = cached_exact

    occ = STRTreeOccupancyMap({"trk_07": box.geometry})
    mgr = IDMAgentManager({"trk_07": ag}, occ, nmap, "DEFAULT")
    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE=mode_name):
        det = mgr.get_active_agents(0, num_samples, 0.2 if num_samples else 0.0)
        objs = det.tracked_objects.tracked_objects
        assert len(objs) == 1
        assert objs[0] is not None
        assert isinstance(objs[0], Agent)
        assert objs[0].box is not None
        assert objs[0].track_token == "trk_07"


# =============================================================================
# [INTERPLANX-BUG-08] Flat-cap corridor overhang must NOT cause spurious braking
# =============================================================================


@forall(
    trials=24,
    heading=floats(-math.pi, math.pi, allow_subnormal=False),
    width=floats(1.2, 3.4, allow_subnormal=False),
    rear_or_front=sampled_from(["rear", "past_end"]),
    frac_overhang=floats(0.08, 0.45, allow_subnormal=False),
    mode_name=sampled_from(["algo_exact", "math_exact"]),
)
def test_prop_bug08_flat_cap_corridor_no_end_overhang(
    heading: float,
    width: float,
    rear_or_front: str,
    frac_overhang: float,
    mode_name: str,
) -> None:
    """[INTERPLANX-BUG-08] Obstacles strictly in the +-half_w end-cap overhang outside [start, end] must not trigger braking."""
    vp = get_pacifica_parameters()
    ox, oy = 664100.0, 3997250.0
    ch, sh = math.cos(heading), math.sin(heading)
    path_len = 30.0
    pts = [StateSE2(ox + s * ch, oy + s * sh, heading) for s in np.linspace(0.0, path_len, 16)]

    # Place agent mid-path so rear overhang is strictly behind start_progress (progress = 6.0)
    # and front overhang is strictly past path_len!
    ag_prog = 6.0 if rear_or_front == "rear" else 15.0
    ax, ay = ox + ag_prog * ch, oy + ag_prog * sh
    box = OrientedBox(StateSE2(ax, ay, heading), length=4.0, width=width, height=1.5)
    md = ModifiedSceneObjectMetadata(0, "a08", 1, "a08", "vehicle", AgentBehavior.DEFAULT)

    class _DummyLane:
        id = "dummy_lane_08"
        speed_limit_mps = 12.0
        outgoing_edges: List[Any] = []
        polygon = LineString([(ox - 5 * ch, oy - 5 * sh), (ox + (path_len + 5) * ch, oy + (path_len + 5) * sh)]).buffer(3.0)
        baseline_path = MagicMock(discrete_path=pts)

        def get_roadblock_id(self) -> str:
            return "rb_08"

        def contains_point(self, pt: Any) -> bool:
            return True

    lane = _DummyLane()
    overhang_dist = frac_overhang * width
    if rear_or_front == "rear":
        # Tiny obstacle centered strictly behind ag_prog (behind start of path_to_go) within half_w!
        obs_s = ag_prog - overhang_dist
    else:
        # Tiny obstacle centered strictly past end of path within half_w!
        obs_s = path_len + overhang_dist
    obs_x, obs_y = ox + obs_s * ch, oy + obs_s * sh
    # Keep obstacle very thin along tangent so it stays strictly outside [ag_prog, path_len]
    thin = min(0.02, 0.25 * overhang_dist)
    obs_box = OrientedBox(StateSE2(obs_x, obs_y, heading), length=thin, width=0.2, height=1.0)
    obs_obj = StaticObject(
        TrackedObjectType.TRAFFIC_CONE,
        obs_box,
        SceneObjectMetadata(0, "cone_08", 99, "cone_08", "traffic_cone"),
    )
    # Keep ego far away so only the overhang obstacle could interfere
    ego = make_ego(ox + 500.0, oy + 500.0, 0.0, 0.0, 0, vp)

    def _step(fast_flag: str, with_obs: bool) -> Tuple[float, float]:
        with _temp_env(NUPLAN_FAST=fast_flag, NUPLAN_MATH_MODE=mode_name):
            p = create_path_from_se2(pts)
            init_st = IDMInitialState(md, TrackedObjectType.VEHICLE, box, StateVector2D(6.0, 0.0), ag_prog, [])
            ag = IDMAgent(0, init_st, [lane], IDMPolicy(12.0, 1.0, 1.5, 1.0, 2.0), 5.0)
            ag._path = p
            ag._fast_path_start = float(p.get_start_progress())
            ag._fast_path_end = float(p.get_end_progress())
            occ = STRTreeOccupancyMap({"a08": box.geometry})
            fake_map = MagicMock()
            fake_map.is_in_layer.return_value = False
            mgr = IDMAgentManager({"a08": ag}, occ, fake_map, "DEFAULT")
            mgr.propagate_agents(
                ego,
                0.1,
                0,
                {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []},
                [obs_obj] if with_obs else [],
                1000.0,
            )
            return float(ag.progress), float(ag.velocity)

    p_free, v_free = _step("1", with_obs=False)
    p_fast, v_fast = _step("1", with_obs=True)

    # Under flat-cap semantics, obstacles strictly outside [ag_prog, path_len] (even within +-half_w)
    # MUST NOT intersect the corridor -> identical to free road in BOTH algo_exact and math_exact!
    assert abs(p_fast - p_free) < 1e-12
    assert abs(v_fast - v_free) < 1e-12
    if mode_name == "algo_exact":
        p_ref, v_ref = _step("0", with_obs=True)
        assert abs(v_fast - v_ref) < 1e-6
        assert abs(p_fast - p_ref) < 1e-6


# =============================================================================
# [INTERPLANX-BUG-09] ego_expanded exact 0.0-distance tie-breaking
# =============================================================================


@forall(
    trials=24,
    tie_group=sampled_from(["before_ego", "after_ego", "mixed"]),
    extra_peers=lists(
        sampled_from(["a_stop_line", "b_blocker", "f_blocker", "stop_line_1", "z_blocker"]),
        min_size=0,
        max_size=3,
        unique=True,
    ),
    peer_y_side=sampled_from(["below_ego_exp", "above_ego_exp"]),
    ego_speed=floats(5.0, 12.0, allow_subnormal=False),
    mode_name=sampled_from(["algo_exact", "math_exact"]),
)
def test_prop_bug09_ego_expanded_zero_distance_tie_breaking(
    shared_world,
    tie_group: str,
    extra_peers: List[str],
    peer_y_side: str,
    ego_speed: float,
    mode_name: str,
) -> None:
    """[INTERPLANX-BUG-09] Exact 0.0-distance tie with ego_expanded follows lex order in math_exact and STRTree order in algo_exact."""
    nmap, _rbs, lanes_by_rb, _lcs, (_x0, _y0, _lw, _yc) = shared_world
    vp = get_pacifica_parameters()
    lane0 = nmap.get_map_object(lanes_by_rb[0][0], SemanticMapLayer.LANE)
    lane1 = nmap.get_map_object(lanes_by_rb[0][1], SemanticMapLayer.LANE)
    pt0 = lane0.baseline_path.discrete_path[4]
    pt0_prog = float(lane0.baseline_path.get_nearest_arc_length_from_position(pt0.point))

    # Build peer_tokens covering both lex-before and lex-after 'ego_expanded' cases
    if tie_group == "before_ego":
        peer_tokens = ["a_stop_line"] + [p for p in extra_peers if p != "a_stop_line"]
    elif tie_group == "after_ego":
        after = [p for p in extra_peers if p > "ego_expanded"]
        peer_tokens = after if after else ["z_blocker"]
    else:
        peer_tokens = ["a_stop_line", "z_blocker"] + [p for p in extra_peers if p not in ("a_stop_line", "z_blocker")]

    # Place self_ag on lane0 and ego in adjacent lane1 (|dy| = 3.6m > 1.85m half-width),
    # strictly ahead of self_ag (rel_x > 0), angled so ego_expanded (NOT ego.box) overlaps self_ag.
    ag_box = OrientedBox(StateSE2(pt0.x, pt0.y, pt0.heading), 14.0, 2.0, 1.5)
    ego_close = make_ego(pt0.x + 1.0, pt0.y - 3.6, pt0.heading + 0.55, ego_speed, 0, vp)
    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE="algo_exact"):
        ego_exp_close = get_agent_constant_velocity_geometry(ego_close.agent)

    assert not lane0.contains_point(ego_close.center.point)
    assert lane1.contains_point(ego_close.center.point)
    rel_x = (ego_close.center.x - pt0.x) * math.cos(pt0.heading) + (ego_close.center.y - pt0.y) * math.sin(pt0.heading)
    assert rel_x > 0.0
    assert ag_box.geometry.distance(ego_close.car_footprint.oriented_box.geometry) > 0.1
    assert ag_box.geometry.intersects(ego_exp_close)

    # GEOS STRtree orders single-leaf ties by Y-center: place peers either below or above ego_exp's Y-center
    # while ALWAYS overlapping ag_box (and corridor) at exact distance 0.0!
    if peer_y_side == "below_ego_exp":
        pbox_cy, pbox_w = pt0.y, 1.5
    else:
        # Spans y in [pt0.y + 0.5, pt0.y + 20.5]: overlaps ag_box ([pt0.y - 1, pt0.y + 1]) with Y-center > ego_exp!
        pbox_cy, pbox_w = pt0.y + 10.5, 20.0
    pbox_ref = OrientedBox(StateSE2(pt0.x + 1.0, pbox_cy, pt0.heading), 2.0, pbox_w, 1.0)
    assert ag_box.geometry.intersects(pbox_ref.geometry)

    md = ModifiedSceneObjectMetadata(0, "self_ag", 1, "self_ag", "vehicle", AgentBehavior.DEFAULT)

    def _run(fast_flag: str, peers: List[str], mgr_beh: str = "CAUTIOUS") -> float:
        with _temp_env(NUPLAN_FAST=fast_flag, NUPLAN_MATH_MODE=mode_name):
            # Policy/velocity chosen so d=0.0 yields strictly distinct unclipped v_dot for v_lead=0 vs v_lead>4 m/s
            init_st = IDMInitialState(md, TrackedObjectType.VEHICLE, ag_box, StateVector2D(3.0, 0.0), pt0_prog, [])
            ag = IDMAgent(0, init_st, [lane0], IDMPolicy(10.0, 2.0, 1.0, 1.0, 10.0), 15.0)
            occ = STRTreeOccupancyMap({})
            occ.insert("self_ag", ag_box.geometry)
            ol_objs = []
            for idx, ptok in enumerate(peers):
                # Overlap directly with self_ag so distance == 0.0!
                pbox = OrientedBox(StateSE2(pt0.x + 1.0, pbox_cy, pt0.heading), 2.0, pbox_w, 1.0)
                ol_objs.append(
                    StaticObject(
                        TrackedObjectType.TRAFFIC_CONE,
                        pbox,
                        SceneObjectMetadata(0, ptok, 100 + idx, ptok, "traffic_cone"),
                    )
                )
            mgr = IDMAgentManager({"self_ag": ag}, occ, nmap, mgr_beh)
            mgr.propagate_agents(
                ego_close,
                0.1,
                0,
                {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []},
                ol_objs,
                100.0,
            )
            return float(ag.velocity)

    # Prove keep_ego_expanded=True is genuinely executed and yields a clearly distinct velocity from a 0 m/s blocker
    v_ego_exp_only = _run("1", [], mgr_beh="CAUTIOUS")
    v_static_only = _run("1", ["z_blocker"], mgr_beh="ASSERTIVE")
    assert v_ego_exp_only - v_static_only > 0.2

    if mode_name == "algo_exact":
        v_fast = _run("1", peer_tokens)
        v_ref = _run("0", peer_tokens)
        assert abs(v_fast - v_ref) < 1e-6
        if peer_y_side == "above_ego_exp":
            # In STRTree, ego_expanded precedes the higher-Y peer box so ego_expanded MUST win over static peer!
            assert abs(v_fast - v_ego_exp_only) < 1e-6
        else:
            # Lower-Y peer box precedes ego_expanded in STRTree so static peer wins!
            assert abs(v_fast - v_static_only) < 1e-6
    else:
        # In math_exact, verify insertion-order invariance AND exact lexicographical tie winner
        v_fwd = _run("1", peer_tokens)
        v_rev = _run("1", list(reversed(peer_tokens)))
        assert v_fwd == v_rev and math.isfinite(v_fwd)
        ego_should_win = all("ego_expanded" < tok for tok in peer_tokens)
        expected_v = v_ego_exp_only if ego_should_win else v_static_only
        assert abs(v_fwd - expected_v) < 1e-9


# =============================================================================
# [INTERPLANX-BUG-10] Cross-mode F0/F1 & algo/math transitions in IDMAgentManager
# =============================================================================


@forall(
    trials=18,
    mode_seq=lists(
        sampled_from([("0", "algo_exact"), ("1", "algo_exact"), ("1", "math_exact")]),
        min_size=4,
        max_size=5,
    ),
    beh_name=sampled_from(["DEFAULT", "CAUTIOUS", "ASSERTIVE", "MIXED"]),
)
def test_prop_bug10_idm_manager_cross_mode_transitions(
    shared_world, mode_seq: List[Tuple[str, str]], beh_name: str
) -> None:
    """[INTERPLANX-BUG-10] Switching NUPLAN_FAST and math_mode mid-rollout upgrades cached paths and matches pure-mode reference."""
    assume(len(set(mode_seq)) >= 2)
    nmap, rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = shared_world
    vp = get_pacifica_parameters()
    t0_us = 1_000_000
    # Place turning ego in adjacent lane 1 ahead of lane 0 agents so ego_expanded interacts across F0 <-> F1 transitions
    ego_states = [
        EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(x0 + 24.0 + 0.8 * k, y_curve(x0 + 24.0 + 0.8 * k, 1), 0.0),
            rear_axle_velocity_2d=StateVector2D(8.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.1,
            time_point=TimePoint(t0_us + k * 100_000),
            vehicle_parameters=vp,
            angular_vel=0.65,
        )
        for k in range(len(mode_seq) + 2)
    ]
    goal = StateSE2(x0 + 250.0, y_curve(x0 + 250.0, 0), 0.0)
    agents_list = make_modified_agents(4, x0, y_curve, n_lanes=2, t_us=t0_us, seed=11, include_stopped=True)
    scen = SyntheticScenario(nmap, rbs, ego_states, TrackedObjects(agents_list), goal)

    # minimum_path_length=60.0 > rb_len=55.0 forces plan_route() extension under NUPLAN_FAST=0 (_fast_enabled=False paths!)
    min_path_len = 60.0
    tl_empty = {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []}

    with _temp_env(NUPLAN_FAST=mode_seq[0][0], NUPLAN_MATH_MODE=mode_seq[0][1]):
        u_ags, occ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, min_path_len, scen, [TrackedObjectType.TRAFFIC_CONE])
    mgr = IDMAgentManager(u_ags, occ, nmap, beh_name)

    def _clone_pure_manager(src_mgr: IDMAgentManager, ff: str, mm: str) -> IDMAgentManager:
        with _temp_env(NUPLAN_FAST=ff, NUPLAN_MATH_MODE=mm):
            cloned_ags: dict[str, IDMAgent] = {}
            cloned_occ = STRTreeOccupancyMap({})
            for tok, src_ag in src_mgr.agents.items():
                pol = src_ag._policy
                new_pol = IDMPolicy(
                    pol._target_velocity,
                    pol._min_gap_to_lead_agent,
                    pol._headway_time,
                    pol._accel_max,
                    pol._decel_max,
                )
                c_ag = IDMAgent(
                    start_iteration=src_ag._start_iteration,
                    initial_state=src_ag._initial_state,
                    route=list(src_ag._route),
                    policy=new_pol,
                    minimum_path_length=src_ag._minimum_path_length,
                )
                c_ag._state = IDMAgentState(src_ag._state.progress, src_ag._state.velocity)
                c_ag._requires_state_update = True
                c_ag._full_agent_state = None
                cloned_ags[tok] = c_ag
            # Clone occupancy geometries excluding dynamic 'ego_expanded'
            src_fidx = getattr(src_mgr.agent_occupancy, "_fast_index", None)
            if src_fidx is not None:
                src_fidx.materialize_all()
            for gid, geom in list(src_mgr.agent_occupancy._geom_map.items()):
                if gid != "ego_expanded":
                    cloned_occ.insert(gid, geom)
            return IDMAgentManager(cloned_ags, cloned_occ, nmap, beh_name)

    def _det_by_token(det) -> dict[str, Any]:
        out = {}
        for obj in det.tracked_objects.tracked_objects:
            assert obj is not None
            out[obj.track_token] = obj
        return out

    # If the entire sequence stays in algo_exact (pure F0 <-> F1 toggling), also check full cumulative F0 parity!
    pure_f0_mgr: Optional[IDMAgentManager] = None
    if all(mm == "algo_exact" for _, mm in mode_seq):
        with _temp_env(NUPLAN_FAST="0", NUPLAN_MATH_MODE="algo_exact"):
            u_f0, occ_f0 = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, min_path_len, scen, [TrackedObjectType.TRAFFIC_CONE])
            pure_f0_mgr = IDMAgentManager(u_f0, occ_f0, nmap, beh_name)

    for step, (ff, mm) in enumerate(mode_seq):
        # Construct a fresh pure-mode reference manager from the exact pre-step state
        ref_mgr = _clone_pure_manager(mgr, ff, mm)
        with _temp_env(NUPLAN_FAST=ff, NUPLAN_MATH_MODE=mm):
            # 1) Pre-step get_active_agents catches stale _full_agent_state across algo_exact <-> math_exact transitions
            pre_det = _det_by_token(mgr.get_active_agents(step, 0, 0.0))
            pre_ref = _det_by_token(ref_mgr.get_active_agents(step, 0, 0.0))
            assert set(pre_det.keys()) == set(pre_ref.keys())
            tol = 1e-12 if (ff == "1" and mm == "math_exact") else 1e-6
            for k in pre_ref:
                c_a, c_r = pre_det[k].center, pre_ref[k].center
                assert abs(c_a.x - c_r.x) < tol and abs(c_a.y - c_r.y) < tol and abs(c_a.heading - c_r.heading) < tol

            # 2) Propagate both transitioned and pure-mode managers with identical RNG seed
            random.seed(900 + step)
            mgr.propagate_agents(ego_states[step], 0.1, step, tl_empty, [], 100.0)
            random.seed(900 + step)
            ref_mgr.propagate_agents(ego_states[step], 0.1, step, tl_empty, [], 100.0)

            det = _det_by_token(mgr.get_active_agents(step, 0, 0.0))
            ref_det = _det_by_token(ref_mgr.get_active_agents(step, 0, 0.0))
            assert set(mgr.agents.keys()) == set(ref_mgr.agents.keys())
            assert set(det.keys()) == set(ref_det.keys())
            for k in ref_mgr.agents:
                ag, rag = mgr.agents[k], ref_mgr.agents[k]
                assert math.isfinite(ag.velocity) and math.isfinite(ag.progress)
                assert abs(ag.progress - rag.progress) < tol
                assert abs(ag.velocity - rag.velocity) < tol
            for k in ref_det:
                c_a, c_r = det[k].center, ref_det[k].center
                assert abs(c_a.x - c_r.x) < tol and abs(c_a.y - c_r.y) < tol and abs(c_a.heading - c_r.heading) < tol
                assert abs(det[k].velocity.x - ref_det[k].velocity.x) < tol
                assert abs(det[k].velocity.y - ref_det[k].velocity.y) < tol

            if ff == "1":
                assert "ego_expanded" not in mgr.agent_occupancy._geom_map
                for ag in mgr.agents.values():
                    if not ag._is_stopped and ag._path is not None:
                        assert getattr(ag._path, "_fast_enabled", False) is True
                    if ag._full_agent_state is not None and not ag._requires_state_update:
                        assert ag._fast_state_exact == (mm == "math_exact")

        if pure_f0_mgr is not None:
            with _temp_env(NUPLAN_FAST="0", NUPLAN_MATH_MODE="algo_exact"):
                random.seed(900 + step)
                pure_f0_mgr.propagate_agents(ego_states[step], 0.1, step, tl_empty, [], 100.0)
                f0_det = _det_by_token(pure_f0_mgr.get_active_agents(step, 0, 0.0))
            assert set(mgr.agents.keys()) == set(pure_f0_mgr.agents.keys())
            for k in pure_f0_mgr.agents:
                assert abs(mgr.agents[k].progress - pure_f0_mgr.agents[k].progress) < 1e-5
                assert abs(mgr.agents[k].velocity - pure_f0_mgr.agents[k].velocity) < 1e-5
                c_a, c_0 = det[k].center, f0_det[k].center
                assert math.hypot(c_a.x - c_0.x, c_a.y - c_0.y) < 1e-5


# =============================================================================
# [INTERPLANX-BUG-11] IDMMobilPlanner cross-mode cache isolation
# =============================================================================


@forall(
    trials=12,
    mode_seq=lists(
        sampled_from([("0", "algo_exact"), ("1", "algo_exact"), ("1", "math_exact")]),
        min_size=3,
        max_size=4,
    ),
    ego_speed=floats(5.0, 10.0, allow_subnormal=False),
)
def test_prop_bug11_idm_mobil_planner_cross_mode_cache_isolation(
    shared_world, mode_seq: List[Tuple[str, str]], ego_speed: float
) -> None:
    """[INTERPLANX-BUG-11] Shared IDMMobilPlanner across arbitrary (NUPLAN_FAST, math_mode) transitions matches fresh planner."""
    nmap, rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = shared_world
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x0 + 55.0 + 16.0 + 10.0
    ego0 = make_ego(x_start, y_curve(x_start, 0), 0.0, ego_speed, t0_us, vp)
    ego1 = make_ego(x_start + ego_speed * 0.1, y_curve(x_start + ego_speed * 0.1, 0), 0.0, ego_speed, t0_us + 100_000, vp)
    goal = StateSE2(x0 + 300.0, y_curve(x0 + 300.0, 1), 0.0)
    obs = DetectionsTracks(TrackedObjects(make_modified_agents(3, x_start, y_curve, 2, t0_us, seed=5)))
    hb = SimulationHistoryBuffer.initialize_from_list(2, [ego0, ego1], [obs, obs], 0.1)
    p_in = PlannerInput(SimulationIteration(TimePoint(t0_us + 100_000), 1), hb, [])

    with _temp_env(NUPLAN_FAST=mode_seq[0][0], NUPLAN_MATH_MODE=mode_seq[0][1]):
        shared_planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 8, 0.5, 40.0, 0.5, 0.2, True)
        shared_planner.initialize(PlannerInitialization(rbs, goal, nmap))

    last_traj = None
    for ff, mm in mode_seq:
        with _temp_env(NUPLAN_FAST=ff, NUPLAN_MATH_MODE=mm):
            last_traj = shared_planner.compute_planner_trajectory(p_in)

    final_ff, final_mm = mode_seq[-1]
    with _temp_env(NUPLAN_FAST=final_ff, NUPLAN_MATH_MODE=final_mm):
        fresh_planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 8, 0.5, 40.0, 0.5, 0.2, True)
        fresh_planner.initialize(PlannerInitialization(rbs, goal, nmap))
        fresh_traj = fresh_planner.compute_planner_trajectory(p_in)

    assert last_traj is not None
    s_shared = last_traj.get_sampled_trajectory()
    s_fresh = fresh_traj.get_sampled_trajectory()
    assert len(s_shared) == len(s_fresh)
    for a, b in zip(s_shared, s_fresh):
        assert a.center.x == b.center.x
        assert a.center.y == b.center.y
        assert a.center.heading == b.center.heading
        assert a.dynamic_car_state.speed == b.dynamic_car_state.speed


# =============================================================================
# [INTERPLANX-BUG-12] Duplicate track_token selects FIRST occurrence
# =============================================================================


@forall(
    trials=30,
    n_dups=integers(2, 5),
    dup_speeds=lists(floats(0.5, 15.0, allow_subnormal=False), min_size=5, max_size=5),
    n_unique=integers(0, 4),
    fast_flag=sampled_from(["0", "1"]),
)
def test_prop_bug12_duplicate_track_token_selects_first_occurrence(
    n_dups: int, dup_speeds: List[float], n_unique: int, fast_flag: str
) -> None:
    """[INTERPLANX-BUG-12] Duplicate track_tokens in previous observations select the FIRST occurrence."""
    vp = get_pacifica_parameters()
    t0, t1 = 1_000_000, 1_100_000
    ego0 = make_ego(100.0, 200.0, 0.0, 5.0, t0, vp)
    ego1 = make_ego(100.5, 200.0, 0.0, 5.0, t1, vp)

    def _mk_obs_pair():
        prev_objs: List[Any] = []
        for k in range(n_dups):
            sp = dup_speeds[k]
            prev_objs.append(
                Agent(
                    TrackedObjectType.VEHICLE,
                    OrientedBox(StateSE2(110.0 + k * 5.0, 200.0, 0.0), 4.5, 2.0, 1.5),
                    StateVector2D(sp, 0.0),
                    SceneObjectMetadata(t0, f"dup_tok_{k}", 10 + k, "dup_trk", "vehicle"),
                )
            )
        for u in range(n_unique):
            prev_objs.append(
                Agent(
                    TrackedObjectType.PEDESTRIAN if u % 2 else TrackedObjectType.VEHICLE,
                    OrientedBox(StateSE2(130.0 + u * 3.0, 205.0, 0.0), 1.0, 1.0, 1.7),
                    StateVector2D(1.5 + u, 0.0),
                    SceneObjectMetadata(t0, f"u_tok_{u}", 50 + u, f"u_trk_{u}", "vehicle"),
                )
            )
        cur_dup = Agent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(111.0, 200.0, 0.0), 4.5, 2.0, 1.5),
            StateVector2D(9.0, 0.0),
            SceneObjectMetadata(t1, "cur_dup", 99, "dup_trk", "vehicle"),
        )
        cur_cone = StaticObject(
            TrackedObjectType.TRAFFIC_CONE,
            OrientedBox(StateSE2(120.0, 200.0, 0.0), 0.5, 0.5, 0.5),
            SceneObjectMetadata(t1, "cone_0", 200, "cone_trk", "traffic_cone"),
        )
        prev_dt = DetectionsTracks(TrackedObjects(prev_objs))
        cur_dt = DetectionsTracks(TrackedObjects([cur_dup, cur_cone]))
        hb = SimulationHistoryBuffer.initialize_from_list(2, [ego0, ego1], [prev_dt, cur_dt], 0.1)
        return PlannerInput(SimulationIteration(TimePoint(t1), 1), hb, []), cur_dup, prev_dt

    planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 8, 0.5, 40.0, 0.5, 0.2, True)
    p_in, cur_dup, prev_dt = _mk_obs_pair()
    with _temp_env(NUPLAN_FAST=fast_flag):
        planner.update_observations(p_in, fast_mode=(fast_flag == "1"))
        # First occurrence had speed dup_speeds[0] and box center x=110.0
        assert cur_dup.previous_state.velocity.magnitude() == pytest.approx(dup_speeds[0], abs=1e-12)
        assert cur_dup.previous_state.oriented_box.center.x == pytest.approx(110.0, abs=1e-12)

        # Also verify lazy _get_follower_prev_vel_and_time_s selects the FIRST occurrence
        planner._step_prev_obs = prev_dt
        planner._step_prev_ego_time_s = ego0.time_point.time_s
        planner._step_prev_by_token = None
        v_lazy, t_lazy = planner._get_follower_prev_vel_and_time_s(cur_dup)
        assert v_lazy == pytest.approx(dup_speeds[0], abs=1e-12)
        assert t_lazy == ego0.time_point.time_s


# =============================================================================
# [INTERPLANX-BUG-13] IDMAgents._cached_open_loop one-shot, GC, mode, exc, pickle
# =============================================================================


@forall(
    trials=25,
    trigger=sampled_from(["second_call", "replace_ego_gc", "mode_switch", "track_id_change", "exception", "pickle"]),
    init_mode=sampled_from(["algo_exact", "math_exact"]),
    proto=integers(2, pickle.HIGHEST_PROTOCOL),
)
def test_prop_bug13_idm_agents_cached_open_loop_invariants(
    trigger: str, init_mode: str, proto: int
) -> None:
    """[INTERPLANX-BUG-13] _cached_open_loop is strictly one-shot, strong-ref, mode/track-id isolated, exception-safe, and stripped on pickle."""
    vp = get_pacifica_parameters()
    t0, t1 = 1_000_000, 1_100_000
    ego0 = make_ego(10.0, 20.0, 0.0, 5.0, t0, vp)
    ego1 = make_ego(10.5, 20.0, 0.0, 5.0, t1, vp)

    call_count = [0]
    raise_in_prop = [trigger == "exception"]

    class _FakeMgr:
        def propagate_agents(self, *args: Any, **kwargs: Any) -> None:
            if raise_in_prop[0]:
                raise RuntimeError("boom_in_propagate")

        def get_active_agents(self, *args: Any, **kwargs: Any) -> DetectionsTracks:
            return DetectionsTracks(TrackedObjects([]))

    class _FakeScen:
        initial_ego_state = ego0
        agents_modifier = None

        def get_traffic_light_status_at_iteration(self, _it: int) -> List[Any]:
            return []

        def get_tracked_objects_at_iteration(self, _it: int) -> DetectionsTracks:
            call_count[0] += 1
            cone = StaticObject(
                TrackedObjectType.TRAFFIC_CONE,
                OrientedBox(StateSE2(float(call_count[0]), 0.0, 0.0), 0.5, 0.5, 0.5),
                SceneObjectMetadata(t1, f"c_{call_count[0]}", call_count[0], f"c_{call_count[0]}", "traffic_cone"),
            )
            return DetectionsTracks(TrackedObjects([cone]))

    obs = IDMAgents(
        target_velocity=10.0,
        min_gap_to_lead_agent=1.0,
        headway_time=1.5,
        accel_max=1.0,
        decel_max=2.0,
        open_loop_detections_types=["TRAFFIC_CONE"],
        scenario=_FakeScen(),  # type: ignore[arg-type]
        IDM_agents_behavior="DEFAULT",
    )
    obs._idm_agent_manager = _FakeMgr()  # type: ignore[assignment]
    hb = SimulationHistoryBuffer.initialize_from_list(
        2, [ego0, ego1], [DetectionsTracks(TrackedObjects([])), DetectionsTracks(TrackedObjects([]))], 0.1
    )

    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE=init_mode):
        if trigger == "exception":
            with pytest.raises(RuntimeError, match="boom_in_propagate"):
                obs.update_observation(SimulationIteration(TimePoint(t0), 0), SimulationIteration(TimePoint(t1), 1), hb)
            assert obs._cached_open_loop is None
            return

        obs.update_observation(SimulationIteration(TimePoint(t0), 0), SimulationIteration(TimePoint(t1), 1), hb)
        assert obs._cached_open_loop is not None
        assert call_count[0] == 1

        if trigger == "pickle":
            state = obs.__getstate__()
            assert state["_cached_open_loop"] is None
            # Verify pickling doesn't retain cached open loop (strip unpicklable local fake classes)
            state["_scenario"] = None
            state["_idm_agent_manager"] = None
            raw = pickle.dumps(state, protocol=proto)
            restored = pickle.loads(raw)
            assert restored["_cached_open_loop"] is None
            return

        if trigger == "second_call":
            _ = obs.get_observation()
            assert call_count[0] == 1  # Hit on first call!
            assert obs._cached_open_loop is None
            _ = obs.get_observation()
            assert call_count[0] == 2  # Miss on second call (one-shot)!
        elif trigger == "replace_ego_gc":
            # Replace ego_state with new object and force GC -> strong ref in cache prevents id() collision
            obs.ego_state = make_ego(10.5, 20.0, 0.0, 5.0, t1, vp)
            gc.collect()
            _ = obs.get_observation()
            assert call_count[0] == 2
        elif trigger == "mode_switch":
            other = "algo_exact" if init_mode == "math_exact" else "math_exact"
            with math_mode(other):
                _ = obs.get_observation()
            assert call_count[0] == 2
        elif trigger == "track_id_change":
            _ = get_unique_incremental_track_id(f"prop_unique_tid_{random.random()}")
            _ = obs.get_observation()
            assert call_count[0] == 2


# =============================================================================
# [INTERPLANX-BUG-14] AgentsModifier.__getstate__ strips C++20 PyCapsule stores
# =============================================================================


@forall(
    trials=18,
    proto=integers(2, pickle.HIGHEST_PROTOCOL),
    stage=sampled_from(["frame0", "full_store", "both"]),
)
def test_prop_bug14_agents_modifier_pickle_strips_pycapsules(
    tmp_path: Path, shared_world, proto: int, stage: str
) -> None:
    """[INTERPLANX-BUG-14] AgentsModifier.__getstate__ strips C++20 SQLite PyCapsule stores for clean pickle roundtrip."""
    nmap, _rbs, lanes_by_rb, _lcs, (x0, _y0, _lw, y_curve) = shared_world
    vp = get_pacifica_parameters()
    ego_states = [make_ego(x0 + 5.0 + 0.5 * k, y_curve(x0 + 5.0 + 0.5 * k, 0), 0.0, 5.0, k * 100_000, vp) for k in range(6)]
    ags = make_modified_agents(3, x0, y_curve, 2, 0, seed=7)
    db_path = tmp_path / f"am_pickle_{proto}_{stage}.db"
    toks = build_synthetic_db(str(db_path), ego_states, ags)
    lane0 = nmap.get_map_object(lanes_by_rb[0][0], SemanticMapLayer.LANE)

    with _temp_env(NUPLAN_FAST="1"):
        am = AgentsModifier(
            modification={"density": "l"},
            map_api=nmap,
            log_file=str(db_path),
            token_list=toks,
            ego_lane=lane0,
            ego_state=ego_states[0],
        )
        if stage in ("frame0", "both"):
            objs0 = am.get_tracked_objects_from_db_at_iteration(0)
            assert len(objs0) == len(ags)
        if stage in ("full_store", "both"):
            objs1 = am.get_tracked_objects_from_db_at_iteration(1)
            assert len(objs1) == len(ags)

        state = am.__getstate__()
        assert state["_raw_store_bundle"] is None
        assert state["_raw_store_tried"] is False
        assert state["_raw_store_frame0"] is None
        assert state["_raw_store_frame0_tried"] is False

        # Detach unpicklable local FakeMapsDB on NuPlanMap to test real pickle.dumps/loads of AgentsModifier
        am.map_api = None  # type: ignore[assignment]
        am.ego_lane = None
        blob = pickle.dumps(am, protocol=proto)
        am2: AgentsModifier = pickle.loads(blob)
        assert am2._raw_store_bundle is None and am2._raw_store_frame0 is None
        reloaded0 = am2.get_tracked_objects_from_db_at_iteration(0)
        reloaded1 = am2.get_tracked_objects_from_db_at_iteration(1)
        assert len(reloaded0) == len(ags) and len(reloaded1) == len(ags)


# =============================================================================
# [INTERPLANX-BUG-15] apply_math_mode_from_cfg propagates outer context to env
# =============================================================================


@forall(
    trials=30,
    outer_ctx=sampled_from([None, MATH_MODE_ALGO_EXACT, MATH_MODE_MATH_EXACT]),
    pre_env=sampled_from([None, MATH_MODE_ALGO_EXACT, MATH_MODE_MATH_EXACT]),
    cfg_kind=sampled_from(["none", "omitted", "algo_exact", "math_exact", "invalid_str", "invalid_int"]),
    raise_inside=booleans(),
    use_omegaconf=booleans(),
)
def test_prop_bug15_apply_math_mode_from_cfg_propagates_and_restores(
    outer_ctx: Optional[str],
    pre_env: Optional[str],
    cfg_kind: str,
    raise_inside: bool,
    use_omegaconf: bool,
) -> None:
    """[INTERPLANX-BUG-15] apply_math_mode_from_cfg propagates outer math_mode to NUPLAN_MATH_MODE and restores on exit/error."""
    if cfg_kind == "omitted":
        raw_cfg: Any = OmegaConf.create({}) if use_omegaconf else {}
    elif cfg_kind == "none":
        raw_cfg = OmegaConf.create({"math_mode": None}) if use_omegaconf else {"math_mode": None}
    elif cfg_kind == "invalid_str":
        raw_cfg = OmegaConf.create({"math_mode": "bogus_mode"}) if use_omegaconf else {"math_mode": "bogus_mode"}
    elif cfg_kind == "invalid_int":
        raw_cfg = OmegaConf.create({"math_mode": 42}) if use_omegaconf else {"math_mode": 42}
    else:
        raw_cfg = OmegaConf.create({"math_mode": cfg_kind}) if use_omegaconf else {"math_mode": cfg_kind}

    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE=pre_env):
        outer_cm = math_mode(outer_ctx) if outer_ctx is not None else contextlib.nullcontext()
        with outer_cm:
            if cfg_kind == "invalid_str":
                with pytest.raises(ValueError):
                    with apply_math_mode_from_cfg(raw_cfg):
                        pass
                assert os.environ.get("NUPLAN_MATH_MODE") == pre_env
                return
            if cfg_kind == "invalid_int":
                with pytest.raises(TypeError):
                    with apply_math_mode_from_cfg(raw_cfg):
                        pass
                assert os.environ.get("NUPLAN_MATH_MODE") == pre_env
                return

            expected = (
                cfg_kind
                if cfg_kind in (MATH_MODE_ALGO_EXACT, MATH_MODE_MATH_EXACT)
                else (outer_ctx if outer_ctx is not None else (pre_env or MATH_MODE_ALGO_EXACT))
            )

            if raise_inside:
                with pytest.raises(RuntimeError, match="inner_err"):
                    with apply_math_mode_from_cfg(raw_cfg) as active:
                        assert active == expected
                        assert os.environ["NUPLAN_MATH_MODE"] == expected
                        assert get_math_mode() == expected
                        raise RuntimeError("inner_err")
            else:
                with apply_math_mode_from_cfg(raw_cfg) as active:
                    assert active == expected
                    assert os.environ["NUPLAN_MATH_MODE"] == expected
                    assert get_math_mode() == expected

            # Exact prior env state MUST be restored!
            assert os.environ.get("NUPLAN_MATH_MODE") == pre_env


# =============================================================================
# [INTERPLANX-BUG-16] Lazy get_exact_cache_cap() instead of raw _exact_cache_cap
# =============================================================================


@forall(
    trials=20,
    mode_name=sampled_from(["algo_exact", "math_exact"]),
    obs_dx=floats(10.0, 28.0, allow_subnormal=False),
    obs_speed=floats(0.0, 8.0, allow_subnormal=False),
)
def test_prop_bug16_lazy_exact_cache_cap_initialization(
    shared_world, mode_name: str, obs_dx: float, obs_speed: float
) -> None:
    """[INTERPLANX-BUG-16] Fresh STRTreeOccupancyMap with _exact_cache_cap=None works in both IDMAgentManager and IDMMobilPlanner."""
    nmap, rbs, lanes_by_rb, _lcs, (x0, _y0, _lw, y_curve) = shared_world
    vp = get_pacifica_parameters()
    lane1 = nmap.get_map_object(lanes_by_rb[1][0], SemanticMapLayer.LANE)
    t0_us = 1_000_000
    x_ego = x0 + 55.0 + 16.0 + 8.0
    ego = make_ego(x_ego, y_curve(x_ego, 0), 0.0, 8.0, t0_us, vp)
    goal = StateSE2(x0 + 320.0, y_curve(x0 + 320.0, 0), 0.0)

    lead_box = OrientedBox(StateSE2(x_ego + obs_dx, y_curve(x_ego + obs_dx, 0), 0.0), 4.5, 2.0, 1.5)
    lead_ag = ModifiedAgent(
        TrackedObjectType.VEHICLE,
        lead_box,
        StateVector2D(obs_speed, 0.0),
        ModifiedSceneObjectMetadata(t0_us, "lead16", 1, "lead16", "vehicle", AgentBehavior.DEFAULT),
        behavior=AgentBehavior.DEFAULT,
    )

    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE=mode_name):
        # (a) IDMAgentManager._propagate_single_corridor on fresh STRTreeOccupancyMap (_exact_cache_cap is None)
        self_box = OrientedBox(StateSE2(x_ego, y_curve(x_ego, 0), 0.0), 4.5, 2.0, 1.5)
        self_md = ModifiedSceneObjectMetadata(t0_us, "self16", 2, "self16", "vehicle", AgentBehavior.CAUTIOUS)
        self_ag = IDMAgent(
            0,
            IDMInitialState(self_md, TrackedObjectType.VEHICLE, self_box, StateVector2D(7.0, 0.0), 8.0, []),
            [lane1],
            IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0),
            15.0,
        )
        occ_mgr = STRTreeOccupancyMap({"self16": self_box.geometry, "lead16": lead_box.geometry})
        fidx_m = occ_mgr._get_fast_index()
        fidx_m._exact_cache_cap = None
        mgr = IDMAgentManager({"self16": self_ag}, occ_mgr, nmap, "CAUTIOUS")
        mgr.propagate_agents(
            ego, 0.1, 0, {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []}, [], 100.0
        )
        assert math.isfinite(self_ag.velocity) and math.isfinite(self_ag.progress)

        # (b) IDMMobilPlanner._fast_cpp_rollout (false_vehicle=True forces rollout_exact_c / rollout_c!)
        planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 6, 0.5, 40.0, 0.5, 0.2, True)
        planner.initialize(PlannerInitialization(rbs, goal, nmap))
        planner._initialize_ego_path(ego)
        planner._initialized = True
        planner.false_vehicle = True
        occ_p = STRTreeOccupancyMap({})
        occ_p.insert("lead16", lead_box.geometry)
        fidx_p = occ_p._get_fast_index()
        fidx_p._exact_cache_cap = None
        traj = planner._get_planned_trajectory(
            ego, occ_p, {"lead16": lead_ag}, fast_mode=True, exact_mode=(mode_name == "math_exact")
        )
        assert len(traj.get_sampled_trajectory()) == 7


# =============================================================================
# [INTERPLANX-BUG-17] Weakref scenario caches: zero map_api leak & __slots__ safe
# =============================================================================


@forall(
    trials=10,
    n_maps=integers(1, 3),
    test_slots=booleans(),
)
def test_prop_bug17_scenario_caches_weakref_reclaim_and_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_maps: int, test_slots: bool
) -> None:
    """[INTERPLANX-BUG-17] _INIT_EGO_LANE_CACHE and _EXPERT_ROUTE_PLAN_CACHE never leak map_api or crash on __slots__."""
    assert isinstance(_INIT_EGO_LANE_CACHE, weakref.WeakKeyDictionary)
    assert isinstance(_EXPERT_ROUTE_PLAN_CACHE, weakref.WeakKeyDictionary)

    if test_slots:
        class _SlotsMap:
            __slots__ = ("tag",)

            def __init__(self) -> None:
                self.tag = "no_weakref"

        assert _get_map_subcache(_INIT_EGO_LANE_CACHE, _SlotsMap()) is None
        assert _get_map_subcache(_EXPERT_ROUTE_PLAN_CACHE, _SlotsMap()) is None

    vp = get_pacifica_parameters()
    _INIT_EGO_LANE_CACHE.clear()
    _EXPERT_ROUTE_PLAN_CACHE.clear()

    weak_refs: List[weakref.ReferenceType[Any]] = []
    with _temp_env(NUPLAN_FAST="1"):
        for mi in range(n_maps):
            nmap, rbs, _, _, (x0, _y0, _lw, y_curve) = build_connected_nuplan_map(
                n_roadblocks=3, n_lanes=2, rb_len=40.0, conn_len=14.0
            )
            ego_states = [make_ego(x0 + 5.0 + k * 1.5, y_curve(x0 + 5.0 + k * 1.5, 0), 0.0, 10.0, k * 100_000, vp) for k in range(10)]
            ags = make_modified_agents(2, x0, y_curve, 2, 0, seed=mi + 1)
            db_p = tmp_path / f"bug17_{n_maps}_{mi}.db"
            toks = _make_full_synthetic_db(db_p, ego_states, ags, rbs)

            holder = [nmap]
            monkeypatch.setattr(
                "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario.get_maps_api",
                lambda *a, _h=holder, **kw: _h[0],
            )
            sc = ModifiedNuPlanScenario(
                data_root=str(tmp_path),
                log_file_load_path=str(db_p),
                initial_lidar_token=toks[0],
                initial_lidar_timestamp=0,
                scenario_type="test",
                map_root=str(tmp_path),
                map_version="v1",
                map_name="synth",
                scenario_extraction_info=ScenarioExtractionInfo("s", 0.8, 0.0, 1.0),
                ego_vehicle_parameters=vp,
                modification=ModDict({"density": "l"}),
            )
            assert nmap in _INIT_EGO_LANE_CACHE
            assert nmap in _EXPERT_ROUTE_PLAN_CACHE
            weak_refs.append(weakref.ref(nmap))
            monkeypatch.undo()
            del sc
            holder.clear()
            del nmap

    gc.collect()
    for wr in weak_refs:
        assert wr() is None
    assert len(_INIT_EGO_LANE_CACHE) == 0
    assert len(_EXPERT_ROUTE_PLAN_CACHE) == 0


# =============================================================================
# [INTERPLANX-BUG-18] Mutable EgoState isolation & VehicleParameters key
# =============================================================================


@forall(
    trials=15,
    steer_mut=floats(-0.8, 0.8, allow_subnormal=False),
    w2=floats(1.8, 2.8, allow_subnormal=False),
    l2=floats(4.0, 6.5, allow_subnormal=False),
    r2c2=floats(1.0, 2.0, allow_subnormal=False),
)
def test_prop_bug18_init_ego_lane_cache_isolation_and_vp_key(
    tmp_path: Path,
    shared_world,
    monkeypatch: pytest.MonkeyPatch,
    steer_mut: float,
    w2: float,
    l2: float,
    r2c2: float,
) -> None:
    """[INTERPLANX-BUG-18] _INIT_EGO_LANE_CACHE returns fresh isolated EgoState and keys on VehicleParameters geometry."""
    nmap, rbs, _, _, (x0, _y0, _lw, y_curve) = shared_world
    vp1 = get_pacifica_parameters()
    assume(abs(w2 - vp1.width) > 0.05 or abs(l2 - vp1.length) > 0.05 or abs(r2c2 - vp1.rear_axle_to_center) > 0.05)
    vp2 = VehicleParameters(
        width=w2,
        front_length=l2 * 0.5 + r2c2,
        rear_length=l2 * 0.5 - r2c2,
        wheel_base=vp1.wheel_base,
        cog_position_from_rear_axle=r2c2,
        height=vp1.height,
        vehicle_name="custom_vp2",
        vehicle_type="sedan",
    )
    ego_states = [make_ego(x0 + 5.0 + k * 1.5, y_curve(x0 + 5.0 + k * 1.5, 0), 0.0, 10.0, k * 100_000, vp1) for k in range(10)]
    ags = make_modified_agents(2, x0, y_curve, 2, 0, seed=18)
    db_p = tmp_path / "bug18.db"
    if not db_p.exists():
        _make_full_synthetic_db(db_p, ego_states, ags, rbs)
    tok0 = (1).to_bytes(16, "big").hex()

    monkeypatch.setattr(
        "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario.get_maps_api",
        lambda *a, **kw: nmap,
    )
    _INIT_EGO_LANE_CACHE.clear()

    def _mk(vp_arg: VehicleParameters) -> ModifiedNuPlanScenario:
        return ModifiedNuPlanScenario(
            data_root=str(tmp_path),
            log_file_load_path=str(db_p),
            initial_lidar_token=tok0,
            initial_lidar_timestamp=0,
            scenario_type="test",
            map_root=str(tmp_path),
            map_version="v1",
            map_name="synth",
            scenario_extraction_info=ScenarioExtractionInfo("s", 0.8, 0.0, 1.0),
            ego_vehicle_parameters=vp_arg,
            modification=ModDict({"density": "l"}),
        )

    with _temp_env(NUPLAN_FAST="1"):
        s1 = _mk(vp1)
        s2 = _mk(vp1)
        assert s1.agents_modifier is not None and s2.agents_modifier is not None
        assert s1.agents_modifier.ego_state is not s2.agents_modifier.ego_state
        orig_steer = s2.agents_modifier.ego_state._tire_steering_angle
        s1.agents_modifier.ego_state._tire_steering_angle = steer_mut + 99.0
        s3 = _mk(vp1)
        assert s3.agents_modifier is not None
        assert s3.agents_modifier.ego_state._tire_steering_angle == orig_steer

        s_vp2_miss = _mk(vp2)
        s_vp2_hit = _mk(vp2)
        assert s_vp2_miss.agents_modifier is not None and s_vp2_hit.agents_modifier is not None
        assert s_vp2_miss.agents_modifier.ego_state is not s_vp2_hit.agents_modifier.ego_state
        # Cache hit MUST match cache miss AND NUPLAN_FAST=0 bit-identically in VehicleParameters and center!
        with _temp_env(NUPLAN_FAST="0"):
            s_vp2_f0 = _mk(vp2)
        assert s_vp2_f0.agents_modifier is not None
        for a, b in [
            (s_vp2_miss.agents_modifier.ego_state, s_vp2_f0.agents_modifier.ego_state),
            (s_vp2_hit.agents_modifier.ego_state, s_vp2_f0.agents_modifier.ego_state),
        ]:
            assert a.car_footprint.vehicle_parameters.width == pytest.approx(b.car_footprint.vehicle_parameters.width)
            assert a.car_footprint.vehicle_parameters.length == pytest.approx(b.car_footprint.vehicle_parameters.length)
            assert a.center.x == pytest.approx(b.center.x, abs=1e-12)
            assert a.center.y == pytest.approx(b.center.y, abs=1e-12)
        assert len(_INIT_EGO_LANE_CACHE[nmap]) == 2


# =============================================================================
# [INTERPLANX-BUG-19] extraction_offset/subsample_ratio in _EXPERT_ROUTE_PLAN_CACHE
# =============================================================================


@forall(
    trials=15,
    offset_a=sampled_from([0.0, 0.2]),
    offset_b=sampled_from([0.5, 0.8]),
    sub_a=sampled_from([1.0, 0.5]),
    sub_b=sampled_from([0.5, 0.25]),
)
def test_prop_bug19_expert_route_cache_token_window_isolation(
    tmp_path: Path,
    shared_world,
    monkeypatch: pytest.MonkeyPatch,
    offset_a: float,
    offset_b: float,
    sub_a: float,
    sub_b: float,
) -> None:
    """[INTERPLANX-BUG-19] Distinct extraction_offset and subsample_ratio windows never collide in _EXPERT_ROUTE_PLAN_CACHE."""
    nmap, rbs, _, _, (x0, _y0, _lw, y_curve) = shared_world
    vp = get_pacifica_parameters()
    # Ego spans from rb 0 across conn 0 into rb 1 over 20 frames (0.0 .. 1.9 s)
    ego_states = [
        make_ego(x0 + 35.0 + k * 2.5, y_curve(x0 + 35.0 + k * 2.5, 0), 0.0, 25.0, k * 100_000, vp)
        for k in range(20)
    ]
    ags = make_modified_agents(2, x0, y_curve, 2, 0, seed=19)
    db_p = tmp_path / "bug19.db"
    if not db_p.exists():
        _make_full_synthetic_db(db_p, ego_states, ags, rbs)
    tok0 = (1).to_bytes(16, "big").hex()

    monkeypatch.setattr(
        "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario.get_maps_api",
        lambda *a, **kw: nmap,
    )
    _EXPERT_ROUTE_PLAN_CACHE.clear()

    def _build(fast_flag: str, offset: float, sub: float) -> Tuple[List[str], List[str], Tuple[Any, ...]]:
        with _temp_env(NUPLAN_FAST=fast_flag):
            sc = ModifiedNuPlanScenario(
                data_root=str(tmp_path),
                log_file_load_path=str(db_p),
                initial_lidar_token=tok0,
                initial_lidar_timestamp=0,
                scenario_type="test",
                map_root=str(tmp_path),
                map_version="v1",
                map_name="synth",
                scenario_extraction_info=ScenarioExtractionInfo("s", 1.0, offset, sub),
                ego_vehicle_parameters=vp,
                modification=ModDict({}),
            )
            return (
                list(sc.expert_route_roadblock_ids),
                [e.id for e in sc.expert_route_lane_sequence],
                (sc._lidarpc_tokens[0], sc._lidarpc_tokens[-1], len(sc._lidarpc_tokens), sc.database_interval),
            )

    rb_a_ref, seq_a_ref, win_a = _build("0", offset_a, sub_a)
    rb_b_ref, seq_b_ref, win_b = _build("0", offset_b, sub_b)
    assume(win_a != win_b)

    rb_a_fast, seq_a_fast, _ = _build("1", offset_a, sub_a)
    rb_b_fast, seq_b_fast, _ = _build("1", offset_b, sub_b)

    assert rb_a_fast == rb_a_ref and seq_a_fast == seq_a_ref
    assert rb_b_fast == rb_b_ref and seq_b_fast == seq_b_ref
    assert len(_EXPERT_ROUTE_PLAN_CACHE[nmap]) >= 2


# =============================================================================
# [INTERPLANX-BUG-20] _resolve_ego_expanded_tie_algo preserves order_seq after swap-pop
# =============================================================================


@forall(
    trials=30,
    n_extra=integers(4, 14),
    remove_mask=lists(booleans(), min_size=14, max_size=14),
    ego_pos=integers(0, 3),
)
def test_prop_bug20_resolve_ego_expanded_tie_preserves_order_seq(
    n_extra: int, remove_mask: List[bool], ego_pos: int
) -> None:
    """[INTERPLANX-BUG-20] After arbitrary occ.remove() swap-pops, _resolve_ego_expanded_tie_algo matches vanilla STRTree."""
    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE="algo_exact"):
        q_box = Polygon([(0, 0), (4, 0), (4, 2), (0, 2)])
        ego_box = Polygon([(10, 0), (12, 0), (12, 2), (10, 2)])
        # Symmetrically centered at (2.0, 1.0) so GEOS STRtree stable-sort relies strictly on insertion order!
        ego_exp = Polygon([(0.5, 0.2), (3.5, 0.2), (3.5, 1.8), (0.5, 1.8)])

        occ = STRTreeOccupancyMap({})
        logical_order: List[Tuple[str, Polygon]] = []

        # Insert entries including ego, agent_self, removable decoys, and 0.0-distance tie peers
        # All tie peers share exact centroid (2.0, 1.0) so swap-pop reordering changes GEOS STRtree tie winner!
        all_entries: List[Tuple[str, Polygon, bool]] = []
        for i in range(n_extra):
            if i == ego_pos % max(1, n_extra):
                all_entries.append(("ego", ego_box, False))
            if i == 0:
                all_entries.append(("agent_self", q_box, False))
            # Half are overlapping tie peers at distance 0.0 centered at (2.0, 1.0); half are removable decoys
            is_tie = (i % 2 == 1)
            half_dx = 0.8 + 0.02 * i
            half_dy = 0.7 + 0.01 * i
            poly = (
                Polygon(
                    [
                        (2.0 - half_dx, 1.0 - half_dy),
                        (2.0 + half_dx, 1.0 - half_dy),
                        (2.0 + half_dx, 1.0 + half_dy),
                        (2.0 - half_dx, 1.0 + half_dy),
                    ]
                )
                if is_tie
                else Polygon([(50.0 + i * 5.0, 0.0), (52.0 + i * 5.0, 0.0), (52.0 + i * 5.0, 2.0), (50.0 + i * 5.0, 2.0)])
            )
            can_remove = not is_tie and remove_mask[i]
            all_entries.append((f"peer_{i:02d}", poly, can_remove))

        if not any(g == "ego" for g, _, _ in all_entries):
            all_entries.append(("ego", ego_box, False))

        # Insert an early removable decoy at slot 0 (before ego and all tie peers) AND a trailing tie peer at the end
        # sharing centroid (2.0, 1.0), so FastOccupancyIndex.remove() swap-pop moves tail_tie_forced to slot 0!
        early_decoy = Polygon([(200.0, 0.0), (202.0, 0.0), (202.0, 2.0), (200.0, 2.0)])
        tail_tie = Polygon([(1.1, 0.25), (2.9, 0.25), (2.9, 1.75), (1.1, 1.75)])
        all_entries.insert(0, ("early_decoy_forced", early_decoy, True))
        all_entries.append(("tail_tie_forced", tail_tie, False))

        to_remove: List[str] = []
        for gid, poly, rem in all_entries:
            occ.insert(gid, poly)
            if rem:
                to_remove.append(gid)
            else:
                logical_order.append((gid, poly))

        # Materialize FastOccupancyIndex BEFORE occ.remove() so FastOccupancyIndex.remove() swap-pop actually runs!
        fidx = occ._get_fast_index()
        assert fidx is not None
        occ.remove(to_remove)
        assert occ._fast_index is fidx
        logical_ids_from_seq = [gid for _, gid in sorted(zip(fidx.order_seq, fidx.ids))]
        # Verify swap-pop actually caused fidx.ids slot order to diverge from logical order_seq
        assert list(fidx.ids) != logical_ids_from_seq

        # Build ground-truth vanilla STRTreeOccupancyMap in original logical insertion order with ego_expanded right after ego
        ref_map: dict[str, Polygon] = {}
        for gid, poly in logical_order:
            if poly.intersects(q_box):
                ref_map[gid] = poly
            if gid == "ego" and ego_exp.intersects(q_box):
                ref_map["ego_expanded"] = ego_exp

        dummy_agent = MagicMock()
        dummy_agent._fast_get_path_to_go_buffer.return_value = q_box
        res_fast = IDMAgentManager._resolve_ego_expanded_tie_algo(occ, "agent_self", dummy_agent, ego_exp)

        ref_occ = STRTreeOccupancyMap(ref_map)
        ref_id, _, ref_dist = ref_occ.get_nearest_entry_to("agent_self")
        assert res_fast is not None
        assert res_fast[0] == ref_id
        assert res_fast[2] == pytest.approx(ref_dist, abs=1e-12)


# =============================================================================
# [INTERPLANX-BUG-21] IDMMobilPlanner._project_ego_path non-finite & degenerate
# =============================================================================


@forall(
    trials=30,
    px=floats(-1e6, 1e6, allow_nan=True, allow_infinity=True),
    py=floats(-1e6, 1e6, allow_nan=True, allow_infinity=True),
    poly_kind=sampled_from(["normal", "empty", "single", "nan_vertex", "inf_vertex"]),
    mode_name=sampled_from(["algo_exact", "math_exact"]),
)
def test_prop_bug21_project_ego_path_nonfinite_and_degenerate(
    px: float, py: float, poly_kind: str, mode_name: str
) -> None:
    """[INTERPLANX-BUG-21] _project_ego_path matches Shapely LineString.project for all NaN/Inf/empty/1-pt polylines."""
    planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 8, 0.5, 40.0, 0.5, 0.2, True)
    ox, oy = 664000.0, 3997200.0
    base_pts = [(ox + k * 5.0, oy + 0.2 * k) for k in range(6)]

    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE=mode_name):
        if poly_kind == "normal":
            xy = np.asarray(base_pts, dtype=np.float64)
            ls = LineString(base_pts)
        elif poly_kind == "empty":
            xy = np.empty((0, 2), dtype=np.float64)
            ls = LineString([])
        elif poly_kind == "single":
            xy = np.asarray([(ox, oy)], dtype=np.float64)
            ls = LineString([(ox, oy), (ox, oy)])
        elif poly_kind == "nan_vertex":
            pts = list(base_pts)
            pts[2] = (float("nan"), oy)
            xy = np.asarray(pts, dtype=np.float64)
            ls = LineString(pts)
        else:
            pts = list(base_pts)
            pts[2] = (float("inf"), oy)
            xy = np.asarray(pts, dtype=np.float64)
            ls = LineString(pts)

        fake_path = MagicMock()
        fake_path._fast_enabled = True
        fake_path._xy_arr = xy
        fake_path._fast_xy_finite = None
        fake_path._fast_exact_poly_cap = None
        fake_path._fast_algo_poly_cap = None
        planner._ego_path = fake_path
        planner._ego_path_linestring = ls

        ref_exc: Optional[type[BaseException]] = None
        ref_val: Optional[float] = None
        try:
            ref_val = float(ls.project(Point(px, py)))
        except Exception as e:
            ref_exc = type(e)

        exact_mode = mode_name == "math_exact"
        if ref_exc is not None:
            with pytest.raises(ref_exc):
                planner._project_ego_path(px, py, fast_mode=True, exact_mode=exact_mode)
        else:
            got = planner._project_ego_path(px, py, fast_mode=True, exact_mode=exact_mode)
            assert ref_val is not None
            if math.isnan(ref_val):
                assert math.isnan(got)
            else:
                assert got == pytest.approx(ref_val, rel=1e-9, abs=1e-7)


# =============================================================================
# [INTERPLANX-BUG-22] resolve_worker_plan_from_cfg omitted vs explicit None
# =============================================================================


@forall(
    trials=30,
    use_omegaconf=booleans(),
    upp_spec=sampled_from(["omitted", None, True, False, "auto"]),
    fast_flag=sampled_from(["0", "1"]),
    phys_cpus=integers(2, 64),
    avail_ram=floats(4.0, 128.0, allow_subnormal=False, allow_neg_zero=False),
    max_workers=sampled_from([None, 1, 4, 8]),
)
def test_prop_bug22_resolve_worker_plan_omitted_vs_none(
    use_omegaconf: bool,
    upp_spec: Any,
    fast_flag: str,
    phys_cpus: int,
    avail_ram: float,
    max_workers: Optional[int],
) -> None:
    """[INTERPLANX-BUG-22] Omitted use_process_pool resolves to False, while explicit None resolves to auto under NUPLAN_FAST=1."""
    gib = 1024**3
    profile = HardwareProfile(
        logical_cpus=phys_cpus * 2,
        physical_cpus=phys_cpus,
        cgroup_cpu_quota=None,
        effective_physical_cpus=phys_cpus,
        host_total_ram_bytes=int(avail_ram * 1.25 * gib),
        host_available_ram_bytes=int(avail_ram * gib),
        cgroup_memory_limit_bytes=None,
        available_ram_bytes=int(avail_ram * gib),
        affinity_cpus=None,
    )
    w_dict: dict[str, Any] = {
        "_target_": "nuplan.planning.utils.multithreading.worker_parallel.SingleMachineParallelExecutor",
    }
    if max_workers is not None:
        w_dict["max_workers"] = max_workers
    if upp_spec != "omitted":
        w_dict["use_process_pool"] = upp_spec

    cfg: Any = OmegaConf.create({"worker": w_dict}) if use_omegaconf else {"worker": w_dict}

    with _temp_env(NUPLAN_FAST=fast_flag):
        plan = resolve_worker_plan_from_cfg(cfg, profile=profile)
        if upp_spec == "omitted":
            assert plan.use_process_pool is False
        elif upp_spec is None:
            if fast_flag == "0":
                assert plan.use_process_pool is False
            else:
                # Matches recommend_worker_plan(use_process_pool="auto", ...)
                from interplan.planning.utils.hardware import recommend_worker_plan

                ref = recommend_worker_plan(
                    max_workers=max_workers,
                    use_process_pool="auto",
                    workload="cpu",
                    profile=profile,
                )
                assert plan.use_process_pool == ref.use_process_pool
                assert plan.max_workers == ref.max_workers
        elif isinstance(upp_spec, bool):
            assert plan.use_process_pool is upp_spec
        if max_workers is not None:
            assert plan.max_workers == max_workers


# =============================================================================
# [INTERPLANX-BUG-23] agent_utils reversing/lateral agents & 0-ULP path parity
# =============================================================================


@forall(
    trials=30,
    cx=floats(1e5, 5e6, allow_subnormal=False, allow_neg_zero=False),
    cy=floats(1e5, 5e6, allow_subnormal=False, allow_neg_zero=False),
    heading=floats(-math.pi, math.pi, allow_subnormal=False),
    vx=floats(-15.0, 25.0, allow_subnormal=False, special=(-8.0, -0.5, 0.0, 5.0)),
    vy=floats(-4.0, 4.0, allow_subnormal=False, special=(0.0, -2.5, 2.5)),
    seconds=sampled_from([0.5, 1.0, 2.0, 3.0, 4.0]),
    length=floats(2.5, 8.0, allow_subnormal=False, allow_neg_zero=False),
    width=floats(1.5, 3.0, allow_subnormal=False, allow_neg_zero=False),
)
def test_prop_bug23_agent_utils_reversing_lateral_and_zero_ulp(
    cx: float,
    cy: float,
    heading: float,
    vx: float,
    vy: float,
    seconds: float,
    length: float,
    width: float,
) -> None:
    """[INTERPLANX-BUG-23] Constant-velocity path is 0-ULP bit-exact vs F0 and reversing/lateral buffers match F0."""
    box = OrientedBox(StateSE2(cx, cy, heading), length=length, width=width, height=1.5)
    ag = Agent(
        TrackedObjectType.VEHICLE,
        box,
        StateVector2D(vx, vy),
        SceneObjectMetadata(0, "a23", 1, "a23", "vehicle"),
    )

    with _temp_env(NUPLAN_FAST="0", NUPLAN_MATH_MODE="algo_exact"):
        path_f0 = get_agent_constant_velocity_path(ag, seconds)
        flat_f0 = get_agent_constant_velocity_flat_buffer(ag, seconds)
        geom_f0 = get_agent_constant_velocity_geometry(ag, seconds)

    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE="algo_exact"):
        path_f1 = get_agent_constant_velocity_path(ag, seconds)
        flat_f1 = get_agent_constant_velocity_flat_buffer(ag, seconds)
        geom_f1 = get_agent_constant_velocity_geometry(ag, seconds)

    assert len(path_f1) == len(path_f0)
    for p0, p1 in zip(path_f0, path_f1):
        assert p1.x == p0.x and p1.y == p0.y and p1.heading == p0.heading and p1.progress == p0.progress

    assert flat_f0.symmetric_difference(flat_f1).area < 1e-6
    assert geom_f0.symmetric_difference(geom_f1).area < 1e-6


# =============================================================================
# [INTERPLANX-BUG-24] _fast_construct_occupancy_map UTM boundary & inf radius
# =============================================================================


@forall(
    trials=25,
    ex=floats(5e5, 8e5, allow_subnormal=False, allow_neg_zero=False),
    ey=floats(3.5e6, 4.5e6, allow_subnormal=False, allow_neg_zero=False),
    radius=sampled_from([0.0, 10.0, 40.0, float("inf")]),
    angle=floats(-math.pi, math.pi, allow_subnormal=False),
    exact_mode=booleans(),
)
def test_prop_bug24_fast_construct_occupancy_map_boundary_and_inf(
    ex: float, ey: float, radius: float, angle: float, exact_mode: bool
) -> None:
    """[INTERPLANX-BUG-24] _fast_construct_occupancy_map matches fast_idm_construct_occupancy_map at UTM boundaries and inf."""
    vp = get_pacifica_parameters()
    ego = make_ego(ex, ey, 0.0, 5.0, 0, vp)

    deltas = (-1e-3, -1e-6, -1e-9, -1e-12, 0.0, 1e-12, 1e-9, 1e-6, 1e-3)
    objs: List[Agent] = []
    for i, d in enumerate(deltas):
        if math.isinf(radius):
            ax, ay = ex + 100.0 * (i + 1), ey + 50.0 * i
        else:
            dist = max(0.0, radius + d)
            ax = ex + dist * math.cos(angle)
            ay = ey + dist * math.sin(angle)
        objs.append(
            Agent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(ax, ay, 0.0), 4.5, 2.0, 1.5),
                StateVector2D(3.0, 0.0),
                SceneObjectMetadata(0, f"tok24_{i}", i + 1, f"trk24_{i}", "vehicle"),
            )
        )
    obs = DetectionsTracks(TrackedObjects(objs))
    planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 8, 0.5, radius, 0.5, 0.2, True)

    mode_name = "math_exact" if exact_mode else "algo_exact"
    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE=mode_name):
        occ_fast, uo_fast = planner._fast_construct_occupancy_map(ego, obs, exact_mode=exact_mode)
        occ_ref, uo_ref = fast_idm_construct_occupancy_map(ego, obs, radius)
        assert list(uo_fast.keys()) == list(uo_ref.keys())
        assert set(occ_fast.get_all_ids()) == set(occ_ref.get_all_ids())


# =============================================================================
# [INTERPLANX-BUG-25] _fast_can_skip_plan_route unblocks on GREEN / RED clear
# =============================================================================


@forall(
    trials=25,
    n_tl=integers(0, 3),
    n_nontl=integers(0, 3),
    unblock_kind=sampled_from(["none", "tl_green", "nontl_unred"]),
)
def test_prop_bug25_fast_can_skip_plan_route_unblocks_on_light_change(
    n_tl: int, n_nontl: int, unblock_kind: str
) -> None:
    """[INTERPLANX-BUG-25] _fast_can_skip_plan_route returns True iff plan_route is guaranteed a no-op and unblocks immediately."""
    assume(n_tl + n_nontl >= 0)

    def _make_seg(seg_id: str, x0: float, x1: float, has_tl: bool, outgoing: List[Any]) -> Any:
        pts = [StateSE2(x, 0.0, 0.0) for x in np.linspace(x0, x1, 6)]
        bl = MagicMock()
        bl.discrete_path = pts
        bl.get_curvature_at_arc_length.return_value = 0.0
        seg = MagicMock()
        seg.id = seg_id
        seg.baseline_path = bl
        seg.outgoing_edges = outgoing
        seg.has_traffic_lights.return_value = has_tl
        seg.speed_limit_mps = 10.0
        return seg

    out_edges = []
    tl_ids: List[str] = []
    nontl_ids: List[str] = []
    for i in range(n_tl):
        sid = f"tl_{i}"
        tl_ids.append(sid)
        out_edges.append(_make_seg(sid, 10.0, 40.0, True, []))
    for i in range(n_nontl):
        sid = f"nontl_{i}"
        nontl_ids.append(sid)
        out_edges.append(_make_seg(sid, 10.0, 40.0, False, []))

    start_seg = _make_seg("start_0", 0.0, 10.0, False, out_edges)
    box = OrientedBox(StateSE2(2.0, 0.0, 0.0), 4.5, 2.0, 1.5)
    md = ModifiedSceneObjectMetadata(0, "a25", 1, "a25", "vehicle", AgentBehavior.DEFAULT)

    def _mk_agent(fast_flag: str) -> IDMAgent:
        with _temp_env(NUPLAN_FAST=fast_flag):
            init_st = IDMInitialState(md, TrackedObjectType.VEHICLE, box, StateVector2D(5.0, 0.0), 2.0, [])
            return IDMAgent(0, init_st, [start_seg], IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 20.0)

    ag_f1 = _mk_agent("1")
    ag_f0 = _mk_agent("0")

    # Step 1: all TL edges RED (not in GREEN), all non-TL edges in RED -> completely blocked!
    tl_blocked = {
        TrafficLightStatusType.GREEN: [],
        TrafficLightStatusType.RED: list(tl_ids) + list(nontl_ids),
    }
    with _temp_env(NUPLAN_FAST="1"):
        prev_v = ag_f1._fast_path_version
        ag_f1.plan_route(tl_blocked, green_lc_set=set(), red_lc_set=set(tl_blocked[TrafficLightStatusType.RED]))
        assert ag_f1._fast_path_version == prev_v
        ag_f1._fast_record_plan_blocked()
        assert ag_f1._fast_can_skip_plan_route(set(), set(tl_blocked[TrafficLightStatusType.RED])) is True

    # Step 2: transition traffic light state
    green_next: List[str] = []
    red_next: List[str] = list(tl_ids) + list(nontl_ids)
    if unblock_kind == "tl_green" and tl_ids:
        green_next = [tl_ids[-1]]
        red_next.remove(tl_ids[-1])
    elif unblock_kind == "nontl_unred" and nontl_ids:
        red_next.remove(nontl_ids[-1])

    tl_next = {TrafficLightStatusType.GREEN: green_next, TrafficLightStatusType.RED: red_next}
    with _temp_env(NUPLAN_FAST="0"):
        len_before = len(ag_f0._route)
        ag_f0.plan_route(tl_next)
        f0_extended = len(ag_f0._route) > len_before

    with _temp_env(NUPLAN_FAST="1"):
        can_skip = ag_f1._fast_can_skip_plan_route(set(green_next), set(red_next))
        if f0_extended:
            assert can_skip is False
            ag_f1.plan_route(tl_next, green_lc_set=set(green_next), red_lc_set=set(red_next))
            assert [s.id for s in ag_f1._route] == [s.id for s in ag_f0._route]
        else:
            assert can_skip is True


# =============================================================================
# [INTERPLANX-BUG-26] Turning ego uses center_velocity_2d (incl r * ang_vel)
# =============================================================================


@forall(
    trials=20,
    vx=floats(4.0, 11.0, allow_subnormal=False),
    ang_vel=floats(-1.4, 1.4, allow_subnormal=False, special=(-1.2, -0.8, 0.8, 1.2)),
    dx=floats(-7.0, -3.0, allow_subnormal=False, special=(-4.0, -5.5)),
    beh_name=sampled_from(["CAUTIOUS", "MIXED"]),
)
def test_prop_bug26_turning_ego_center_velocity_parity(
    shared_world, vx: float, ang_vel: float, dx: float, beh_name: str
) -> None:
    """[INTERPLANX-BUG-26] Turning ego computes ego_expanded AABB/OBB using center_velocity_2d (r * angular_velocity)."""
    assume(abs(ang_vel) >= 0.4)
    nmap, rbs, lanes_by_rb, _lcs, (x0, _y0, _lw, y_curve) = shared_world
    vp = get_pacifica_parameters()
    t0_us = 1_000_000
    x_e = x0 + 18.0

    def _mk_ego(av: float) -> EgoState:
        return EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(x_e, y_curve(x_e, 1), 0.0),
            rear_axle_velocity_2d=StateVector2D(vx, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.15 if av != 0.0 else 0.0,
            time_point=TimePoint(t0_us),
            vehicle_parameters=vp,
            angular_vel=av,
        )

    ego = _mk_ego(ang_vel)
    ego_straight = _mk_ego(0.0)
    # Place adjacent-lane agents on BOTH lane 0 (left, +y) and lane 2 (right, -y) BEHIND ego (dx < 0 -> rel_x > 0)
    # so ego's lateral center_velocity_2d sweep enters the turning side's corridor and triggers braking!
    adj_agents = []
    for li in (0, 2):
        ax = x_e + dx
        ay = y_curve(ax, li)
        adj_agents.append(
            ModifiedAgent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(ax, ay, 0.0), 4.5, 2.0, 1.5),
                StateVector2D(8.0, 0.0),
                ModifiedSceneObjectMetadata(t0_us, f"adj_{li}", li + 1, f"adj_{li}", "vehicle", AgentBehavior.DEFAULT),
                behavior=AgentBehavior.DEFAULT,
            )
        )
    goal = StateSE2(x0 + 250.0, y_curve(x0 + 250.0, 1), 0.0)
    tl_empty = {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []}

    # Choose a deterministic seed where MIXED keeps ego_expanded (first two randint(0, 1) draws are 0)
    keep_seed = next(
        s for s in range(1, 200) if random.Random(s).randint(0, 1) == 0 and random.Random(s).randint(0, 1) == 0
    )

    def _run(fast_flag: str, ego_obj: EgoState) -> dict[str, Tuple[float, float]]:
        scen = SyntheticScenario(nmap, rbs, [ego_obj, ego_obj], TrackedObjects(adj_agents), goal)
        with _temp_env(NUPLAN_FAST=fast_flag, NUPLAN_MATH_MODE="algo_exact"):
            random.seed(keep_seed)
            u_ags, occ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen, [TrackedObjectType.TRAFFIC_CONE])
            mgr = IDMAgentManager(u_ags, occ, nmap, beh_name)
            mgr.propagate_agents(ego_obj, 0.1, 0, tl_empty, [], 100.0)
            return {k: (float(a.progress), float(a.velocity)) for k, a in sorted(mgr.agents.items())}

    ref = _run("0", ego)
    fast = _run("1", ego)
    straight = _run("1", ego_straight)
    assert set(fast.keys()) == set(ref.keys())
    for k in ref:
        assert abs(fast[k][0] - ref[k][0]) < 1e-6
        assert abs(fast[k][1] - ref[k][1]) < 1e-6

    # Positive ang_vel sweeps +y into lane 0 ('adj_0'); negative ang_vel sweeps -y into lane 2 ('adj_2')
    turn_key = "adj_0" if ang_vel > 0.0 else "adj_2"
    assert fast[turn_key][1] < straight[turn_key][1] - 1e-3, (
        f"Turning ego (ang_vel={ang_vel:.3f}) failed to trigger braking on {turn_key}: "
        f"fast={fast[turn_key][1]}, straight={straight[turn_key][1]}, ref={ref[turn_key][1]}"
    )


# =============================================================================
# [INTERPLANX-BUG-27] build_idm_agents fast OBB prefilter excludes STOPPED open-loop
# =============================================================================


@forall(
    trials=25,
    stopped_mask=lists(booleans(), min_size=4, max_size=4),
    ol_case=sampled_from(["stopped_bicycle", "offset_vehicle_on_stopped_vehicle"]),
    ol_overlap_dx=floats(0.0, 2.0, allow_subnormal=False),
    mode_name=sampled_from(["algo_exact", "math_exact"]),
)
def test_prop_bug27_build_idm_agents_excludes_stopped_from_obb_prefilter(
    shared_world, stopped_mask: List[bool], ol_case: str, ol_overlap_dx: float, mode_name: str
) -> None:
    """[INTERPLANX-BUG-27] Fast OBB collision prefilter excludes STOPPED ModifiedAgents in open-loop detections."""
    nmap, rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = shared_world
    vp = get_pacifica_parameters()
    t0_us = 1_000_000
    ego = make_ego(x0 + 5.0, y_curve(x0 + 5.0, 0), 0.0, 6.0, t0_us, vp)
    goal = StateSE2(x0 + 250.0, y_curve(x0 + 250.0, 0), 0.0)

    objs: List[Any] = []
    # Background agents on lanes 1 and 2 (clear of the lane 0 overlap probe)
    for i, is_stop in enumerate(stopped_mask):
        li = 1 + (i % 2)
        ax = x0 + 18.0 + (i // 2) * 14.0
        ay = y_curve(ax, li)
        beh = AgentBehavior.STOPPED if is_stop else AgentBehavior.DEFAULT
        objs.append(
            ModifiedAgent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(ax, ay, 0.0), 4.5, 2.0, 1.5),
                StateVector2D(0.0 if is_stop else 5.0, 0.0),
                ModifiedSceneObjectMetadata(t0_us, f"m27_{i}", i + 1, f"t27_{i}", "vehicle", beh),
                behavior=beh,
            )
        )

    x_probe = x0 + 28.0
    y_probe = y_curve(x_probe, 0)
    x_blk = x0 + 44.0
    y_blk = y_curve(x_blk, 0)
    if ol_case == "stopped_bicycle":
        # STOPPED ModifiedAgent of open-loop type BICYCLE overlaps a non-stopped VEHICLE on lane 0
        ol_types = [TrackedObjectType.BICYCLE, TrackedObjectType.TRAFFIC_CONE]
        objs.append(
            ModifiedAgent(
                TrackedObjectType.BICYCLE,
                OrientedBox(StateSE2(x_probe, y_probe, 0.0), 2.0, 1.0, 1.5),
                StateVector2D(0.0, 0.0),
                ModifiedSceneObjectMetadata(t0_us, "stop_bike_27", 90, "stop_bike_27", "bicycle", AgentBehavior.STOPPED),
                behavior=AgentBehavior.STOPPED,
            )
        )
        objs.append(
            ModifiedAgent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(x_probe + ol_overlap_dx, y_curve(x_probe + ol_overlap_dx, 0), 0.0), 4.5, 2.0, 1.5),
                StateVector2D(4.0, 0.0),
                ModifiedSceneObjectMetadata(t0_us, "ov_27", 99, "ov_t27", "vehicle", AgentBehavior.DEFAULT),
                behavior=AgentBehavior.DEFAULT,
            )
        )
        # Non-stopped open-loop TRAFFIC_CONE overlapping a non-stopped VEHICLE -> MUST still be discarded!
        objs.append(
            StaticObject(
                TrackedObjectType.TRAFFIC_CONE,
                OrientedBox(StateSE2(x_blk, y_blk, 0.0), 1.0, 1.0, 1.0),
                SceneObjectMetadata(t0_us, "cone_blk_27", 91, "cone_blk_27", "traffic_cone"),
            )
        )
        objs.append(
            ModifiedAgent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(x_blk, y_blk, 0.0), 4.5, 2.0, 1.5),
                StateVector2D(4.0, 0.0),
                ModifiedSceneObjectMetadata(t0_us, "blocked_27", 92, "blocked_27", "vehicle", AgentBehavior.DEFAULT),
                behavior=AgentBehavior.DEFAULT,
            )
        )
    else:
        # open_loop_detections includes VEHICLE: laterally offset non-stopped VEHICLE (+1.6m inside lane 0, width 1.4m)
        # so baseline snapping moves it OFF its own unsnapped box ([+0.9, +2.3]) and ONTO the STOPPED VEHICLE ([-1.0, +1.0])!
        ol_types = [TrackedObjectType.VEHICLE, TrackedObjectType.TRAFFIC_CONE]
        objs.append(
            ModifiedAgent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(x_probe, y_probe, 0.0), 4.5, 2.0, 1.5),
                StateVector2D(0.0, 0.0),
                ModifiedSceneObjectMetadata(t0_us, "stop_veh_27", 90, "stop_veh_27", "vehicle", AgentBehavior.STOPPED),
                behavior=AgentBehavior.STOPPED,
            )
        )
        objs.append(
            ModifiedAgent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(x_probe + ol_overlap_dx, y_curve(x_probe + ol_overlap_dx, 0) + 1.6, 0.0), 4.5, 1.4, 1.5),
                StateVector2D(4.0, 0.0),
                ModifiedSceneObjectMetadata(t0_us, "ov_27", 99, "ov_t27", "vehicle", AgentBehavior.DEFAULT),
                behavior=AgentBehavior.DEFAULT,
            )
        )
        # Non-stopped VEHICLE sitting directly on baseline self-collides with its unsnapped open-loop box -> MUST be discarded!
        objs.append(
            ModifiedAgent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(x_blk, y_blk, 0.0), 4.5, 2.0, 1.5),
                StateVector2D(4.0, 0.0),
                ModifiedSceneObjectMetadata(t0_us, "blocked_27", 92, "blocked_27", "vehicle", AgentBehavior.DEFAULT),
                behavior=AgentBehavior.DEFAULT,
            )
        )

    scen = SyntheticScenario(nmap, rbs, [ego, ego], TrackedObjects(objs), goal)

    with _temp_env(NUPLAN_FAST="0", NUPLAN_MATH_MODE="algo_exact"):
        ref_ags, _ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen, ol_types)
    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE=mode_name):
        fast_ags, _ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen, ol_types)

    # Non-stopped VEHICLE overlapping only a STOPPED open-loop agent MUST be retained in BOTH F0 and F1!
    assert "ov_t27" in ref_ags and "ov_t27" in fast_ags
    # Non-stopped VEHICLE colliding with a non-stopped open-loop object MUST be discarded in BOTH F0 and F1!
    assert "blocked_27" not in ref_ags and "blocked_27" not in fast_ags
    assert list(fast_ags.keys()) == list(ref_ags.keys())
    for k in ref_ags:
        r0, f0 = ref_ags[k].to_se2(), fast_ags[k].to_se2()
        assert math.hypot(r0.x - f0.x, r0.y - f0.y) < 1e-6


# =============================================================================
# [INTERPLANX-BUG-28] Sparse metrics introducing new scenarios in aggregator
# =============================================================================


@forall(
    trials=15,
    n_metrics=integers(2, 5),
    presence_bits=lists(booleans(), min_size=15, max_size=15),
    scores_pool=lists(floats(0.0, 1.0, allow_subnormal=False, allow_neg_zero=False), min_size=15, max_size=15),
    n_planners=integers(1, 2),
)
def test_prop_bug28_sparse_metrics_new_scenarios_aggregator_parity(
    tmp_path: Path,
    n_metrics: int,
    presence_bits: List[bool],
    scores_pool: List[float],
    n_planners: int,
) -> None:
    """[INTERPLANX-BUG-28] Sparse metrics introducing scenarios absent from earlier metrics match NUPLAN_FAST=0 bit-identically."""
    sc_names = ["sc_0", "sc_1", "sc_2"]
    sc_types = ["overtake_parked_vehicle", "low_traffic_density", "low_traffic_density"]
    planners = [f"p{i}" for i in range(n_planners)]

    mdfs: dict[str, MetricStatisticsDataFrame] = {}
    for mi in range(n_metrics):
        rows = []
        for pi, pname in enumerate(planners):
            for si, (sname, stype) in enumerate(zip(sc_names, sc_types)):
                # Force metric 0 to omit sc_2 so later metrics always introduce a new scenario!
                if mi == 0 and si == 2:
                    continue
                if mi == 1 and si == 2:
                    keep = True
                elif mi == 0 and si == 0:
                    keep = True
                else:
                    keep = presence_bits[(mi * 3 + si) % len(presence_bits)]
                if not keep:
                    continue
                sc_val = scores_pool[(mi * 3 + si + pi) % len(scores_pool)]
                rows.append(
                    {
                        "scenario_name": sname,
                        "log_name": f"log_{si}",
                        "scenario_type": stype,
                        "planner_name": pname,
                        "aggregator_type": "weighted_average",
                        "metric_score": sc_val,
                        "metric_score_unit": "float",
                    }
                )
        if not rows:
            continue
        p = tmp_path / f"b28_m{mi}_{n_metrics}_{n_planners}.parquet"
        pd.DataFrame(rows).to_parquet(p)
        mdfs[f"m{mi}"] = MetricStatisticsDataFrame.load_parquet(p)

    assume(len(mdfs) >= 2)
    weights = {k: float(i + 1) for i, k in enumerate(mdfs)}
    weights["default"] = 1.0

    def _run(fast_flag: str, tag: str):
        with _temp_env(NUPLAN_FAST=fast_flag):
            agg = InterplanWeightedAverageMetricAggregator(
                name="prop_agg",
                metric_weights=weights,
                file_name=f"agg28_{tag}",
                aggregator_save_path=tmp_path,
                multiple_metrics={"default": []},
                scenario_type_weights={"overtake_parked_vehicle": 2.0, "low_traffic_density": 1.0},
            )
            agg(mdfs)
            return agg.final_metric_score, agg.aggregated_metric_dataframe, pd.read_parquet(tmp_path / f"agg28_{tag}.parquet")

    fs_ref, df_ref, pq_ref = _run("0", "ref")
    fs_fast, df_fast, pq_fast = _run("1", "fast")
    assert fs_fast == pytest.approx(fs_ref, rel=0.0, abs=1e-15)
    assert df_ref is not None and df_fast is not None
    pd.testing.assert_frame_equal(df_fast, df_ref, check_exact=False, rtol=0.0, atol=1e-15)
    pd.testing.assert_frame_equal(pq_fast, pq_ref, check_exact=False, rtol=0.0, atol=1e-15)


# =============================================================================
# [INTERPLANX-BUG-29] false_vehicle stale occ ctx & reversing/lateral follower
# =============================================================================


@forall(
    trials=18,
    set_fv=booleans(),
    f_vx=floats(-8.0, 12.0, allow_subnormal=False, special=(-5.0, 0.0, 8.0)),
    f_vy=floats(-3.0, 3.0, allow_subnormal=False, special=(0.0, -2.0, 2.0)),
    mode_name=sampled_from(["algo_exact", "math_exact"]),
)
def test_prop_bug29_false_vehicle_and_reversing_lateral_follower(
    shared_world, set_fv: bool, f_vx: float, f_vy: float, mode_name: str
) -> None:
    """[INTERPLANX-BUG-29] false_vehicle=True invalidates _step_occ_ctx and reversing/lateral followers match F0."""
    nmap, rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = shared_world
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_e = x0 + 55.0 + 16.0 + 18.0
    ego0 = make_ego(x_e - 0.8, y_curve(x_e - 0.8, 0), 0.0, 8.0, t0_us, vp)
    ego1 = make_ego(x_e, y_curve(x_e, 0), 0.0, 8.0, t0_us + 100_000, vp)
    goal = StateSE2(x0 + 300.0, y_curve(x0 + 300.0, 1), 0.0)

    def _mk_obs(t_us: int, dv: float) -> DetectionsTracks:
        # Follower behind ego on same lane + adjacent lane with possibly reversing/lateral velocity
        f0 = ModifiedAgent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(x_e - 10.0, y_curve(x_e - 10.0, 0), 0.0), 4.5, 2.0, 1.5),
            StateVector2D(f_vx + dv, f_vy),
            ModifiedSceneObjectMetadata(t_us, "f0_tok", 1, "f0_trk", "vehicle", AgentBehavior.DEFAULT),
            behavior=AgentBehavior.DEFAULT,
        )
        f1 = ModifiedAgent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(x_e - 8.0, y_curve(x_e - 8.0, 1), 0.0), 4.5, 2.0, 1.5),
            StateVector2D(f_vx + dv, -f_vy),
            ModifiedSceneObjectMetadata(t_us, "f1_tok", 2, "f1_trk", "vehicle", AgentBehavior.DEFAULT),
            behavior=AgentBehavior.DEFAULT,
        )
        return DetectionsTracks(TrackedObjects([f0, f1]))

    def _run(fast_flag: str) -> Tuple[float, float, float]:
        with _temp_env(NUPLAN_FAST=fast_flag, NUPLAN_MATH_MODE=mode_name):
            planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 8, 0.5, 40.0, 0.5, 0.2, True)
            planner.initialize(PlannerInitialization(rbs, goal, nmap))
            planner.false_vehicle = set_fv
            hb = SimulationHistoryBuffer.initialize_from_list(
                2, [ego0, ego1], [_mk_obs(t0_us, 0.0), _mk_obs(t0_us + 100_000, 0.5)], 0.1
            )
            traj = planner.compute_planner_trajectory(
                PlannerInput(SimulationIteration(TimePoint(t0_us + 100_000), 1), hb, [])
            )
            st = traj.get_state_at_time(TimePoint(t0_us + 600_000))
            return float(st.center.x), float(st.center.y), float(st.dynamic_car_state.speed)

    fast_res = _run("1")
    assert all(math.isfinite(v) for v in fast_res)
    if mode_name == "algo_exact":
        ref_res = _run("0")
        assert math.hypot(fast_res[0] - ref_res[0], fast_res[1] - ref_res[1]) < 1e-6
        assert abs(fast_res[2] - ref_res[2]) < 1e-6


# =============================================================================
# [INTERPLANX-BUG-30] Westward +/-pi heading wrap & exact_mode in _fast_batch_cache
# =============================================================================


@forall(
    trials=12,
    ag_speed=floats(5.0, 10.5, allow_subnormal=False),
    x_off=floats(18.0, 45.0, allow_subnormal=False),
    n_steps=integers(3, 6),
)
def test_prop_bug30_westward_pi_wrap_idm_manager_and_batch_cache_key(
    westbound_world, ag_speed: float, x_off: float, n_steps: int
) -> None:
    """[INTERPLANX-BUG-30] IDMAgentManager uses unwrapped headings in algo_exact and invalidates _fast_batch_cache on mode flip."""
    nmap, route_rbs, x_origin, y_curve = westbound_world
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000

    def _hdg(x: float, li: int) -> float:
        return math.atan2(y_curve(x - 0.5, li) - y_curve(x, li), -0.5)

    x_start = x_origin - 8.0
    ego_states = [
        make_ego(x_start - k * 0.7, y_curve(x_start - k * 0.7, 0), _hdg(x_start - k * 0.7, 0), 7.0, t0_us + k * 100_000, vp)
        for k in range(n_steps + 2)
    ]
    goal = StateSE2(x_origin - 180.0, y_curve(x_origin - 180.0, 0), _hdg(x_origin - 180.0, 0))

    def _mk_ags() -> List[ModifiedAgent]:
        ax = x_start - x_off
        ay = y_curve(ax, 1)
        ah = _hdg(ax, 1)
        return [
            ModifiedAgent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(ax, ay, ah), 4.5, 2.0, 1.5),
                StateVector2D(ag_speed * math.cos(ah), ag_speed * math.sin(ah)),
                ModifiedSceneObjectMetadata(t0_us, "w30", 1, "w30", "vehicle", AgentBehavior.DEFAULT),
                behavior=AgentBehavior.DEFAULT,
            )
        ]

    tl_empty = {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []}

    def _run(fast_flag: str, prime_exact: bool) -> Tuple[float, float, float, float]:
        with _temp_env(NUPLAN_FAST=fast_flag):
            scen = SyntheticScenario(nmap, route_rbs, ego_states, TrackedObjects(_mk_ags()), goal)
            u_ags, occ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen, [TrackedObjectType.TRAFFIC_CONE])
            mgr = IDMAgentManager(u_ags, occ, nmap, "DEFAULT")
            if prime_exact:
                with math_mode("math_exact"):
                    mgr.propagate_agents(ego_states[0], 0.0, 0, tl_empty, [], 100.0)
                    # Verify cache recorded exact_mode=True
                    ag0 = mgr.agents["w30"]
                    assert ag0._fast_batch_cache is not None and ag0._fast_batch_cache[9] is True
            with math_mode("algo_exact"):
                for step in range(n_steps):
                    mgr.propagate_agents(ego_states[step], 0.1, step, tl_empty, [], 100.0)
                if fast_flag == "1":
                    ag0 = mgr.agents["w30"]
                    assert ag0._fast_batch_cache is not None and ag0._fast_batch_cache[9] is False
            ag = mgr.agents["w30"]
            se2 = ag.to_se2()
            return float(se2.x), float(se2.y), float(se2.heading), float(ag.velocity)

    rx, ry, rh, rv = _run("0", prime_exact=False)
    fx, fy, fh, fv = _run("1", prime_exact=True)
    assert math.hypot(rx - fx, ry - fy) < 1e-5
    dh = math.atan2(math.sin(rh - fh), math.cos(rh - fh))
    assert abs(dh) < 1e-5
    assert abs(rv - fv) < 1e-5


# =============================================================================
# [INTERPLANX-BUG-31] IDMMobilPlanner westward +/-pi heading wrap in algo_exact
# =============================================================================


@forall(
    trials=12,
    v0=floats(5.0, 10.5, allow_subnormal=False),
    x_off=floats(8.0, 28.0, allow_subnormal=False),
    n_steps=integers(3, 6),
)
def test_prop_bug31_westward_pi_wrap_idm_mobil_planner(
    westbound_world, v0: float, x_off: float, n_steps: int
) -> None:
    """[INTERPLANX-BUG-31] IDMMobilPlanner in algo_exact uses unwrapped headings and linestring (not exact index) across +/-pi."""
    nmap, route_rbs, x_origin, y_curve = westbound_world
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000

    def _hdg(x: float, li: int) -> float:
        return math.atan2(y_curve(x - 0.5, li) - y_curve(x, li), -0.5)

    x_start = x_origin - x_off
    ego0 = make_ego(x_start, y_curve(x_start, 0), _hdg(x_start, 0), v0, t0_us, vp)
    goal = StateSE2(x_origin - 180.0, y_curve(x_origin - 180.0, 0), _hdg(x_origin - 180.0, 0))
    empty_obs = DetectionsTracks(TrackedObjects([]))

    def _run(fast_flag: str) -> List[Tuple[float, float, float, float]]:
        with _temp_env(NUPLAN_FAST=fast_flag, NUPLAN_MATH_MODE="algo_exact"):
            planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 10, 0.5, 40.0, 0.5, 0.2, True)
            planner.initialize(PlannerInitialization(route_rbs, goal, nmap))
            cur = ego0
            ego_buf, obs_buf = [ego0], [empty_obs]
            out = []
            for step in range(n_steps):
                ct = t0_us + step * 100_000
                ego_buf.append(cur)
                obs_buf.append(empty_obs)
                hb = SimulationHistoryBuffer.initialize_from_list(2, ego_buf[-2:], obs_buf[-2:], 0.1)
                traj = planner.compute_planner_trajectory(PlannerInput(SimulationIteration(TimePoint(ct), step), hb, []))
                cur = traj.get_state_at_time(TimePoint(ct + 100_000))
                out.append((float(cur.center.x), float(cur.center.y), float(cur.center.heading), float(cur.dynamic_car_state.speed)))
            return out

    ref = _run("0")
    fast = _run("1")
    for r, f in zip(ref, fast):
        assert math.hypot(r[0] - f[0], r[1] - f[1]) < 1e-6
        dh = math.atan2(math.sin(r[2] - f[2]), math.cos(r[2] - f[2]))
        assert abs(dh) < 1e-6
        assert abs(r[3] - f[3]) < 1e-6


# =============================================================================
# [INTERPLANX-BUG-32] Red-light PyCapsule 3-tuple entries stop ego in algo_exact
# =============================================================================


@forall(
    trials=10,
    dist_before=floats(16.0, 30.0, allow_subnormal=False),
    init_speed=floats(7.0, 10.5, allow_subnormal=False),
)
def test_prop_bug32_algo_exact_red_light_pycapsule_stops_ego(
    shared_world, dist_before: float, init_speed: float
) -> None:
    """[INTERPLANX-BUG-32] Red-light PyCapsule 3-tuple entries in algo_exact brake ego identically to NUPLAN_FAST=0."""
    nmap, rbs, _lanes, lcs_by_conn, (x0, _y0, _lw, y_curve) = shared_world
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x0 + 55.0 + 16.0 + 55.0 - dist_before
    ego0 = make_ego(x_start, y_curve(x_start, 0), 0.0, init_speed, t0_us, vp)
    goal = StateSE2(x0 + 350.0, y_curve(x0 + 350.0, 0), 0.0)
    red_tl = [
        TrafficLightStatusData(TrafficLightStatusType.RED, int(lc_id), TimePoint(t0_us))
        for lc_id in lcs_by_conn[1]
    ]
    empty_obs = DetectionsTracks(TrackedObjects([]))

    def _run(fast_flag: str):
        with _temp_env(NUPLAN_FAST=fast_flag, NUPLAN_MATH_MODE="algo_exact"):
            planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 12, 0.5, 40.0, 0.5, 0.2, True)
            planner.initialize(PlannerInitialization(rbs, goal, nmap))
            cur = ego0
            ego_buf, obs_buf = [ego0], [empty_obs]
            poses = []
            for step in range(18):
                ct = t0_us + step * 100_000
                ego_buf.append(cur)
                obs_buf.append(empty_obs)
                hb = SimulationHistoryBuffer.initialize_from_list(2, ego_buf[-2:], obs_buf[-2:], 0.1)
                traj = planner.compute_planner_trajectory(PlannerInput(SimulationIteration(TimePoint(ct), step), hb, red_tl))
                cur = traj.get_state_at_time(TimePoint(ct + 100_000))
                poses.append((float(cur.center.x), float(cur.center.y), float(cur.dynamic_car_state.speed)))
            return poses, len(planner._red_hits_cache)

    ref_p, _ = _run("0")
    fast_p, n_hits = _run("1")
    assert n_hits >= 1
    assert fast_p[-1][2] < init_speed - 1.0
    for r, f in zip(ref_p, fast_p):
        assert math.hypot(r[0] - f[0], r[1] - f[1]) < 1e-6
        assert abs(r[2] - f[2]) < 1e-6


# =============================================================================
# [INTERPLANX-BUG-33] lane_change_initialized=True bypasses fused C++ rollout
# =============================================================================


@forall(
    trials=10,
    blk_dx=floats(14.0, 22.0, allow_subnormal=False),
    init_speed=floats(7.5, 10.5, allow_subnormal=False),
)
def test_prop_bug33_mobil_lane_change_initialized_parity(
    shared_world, blk_dx: float, init_speed: float
) -> None:
    """[INTERPLANX-BUG-33] When MOBIL triggers lane_change_initialized=True, F1 matches F0 progress=0 lane-change start."""
    nmap, rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = shared_world
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x0 + 55.0 + 16.0 + 10.0
    ego0 = make_ego(x_start, y_curve(x_start, 0), 0.0, init_speed, t0_us, vp)
    goal = StateSE2(x0 + 320.0, y_curve(x0 + 320.0, 1), 0.0)
    blocker = ModifiedAgent(
        TrackedObjectType.VEHICLE,
        OrientedBox(StateSE2(x_start + blk_dx, y_curve(x_start + blk_dx, 0), 0.0), 4.5, 2.0, 1.5),
        StateVector2D(0.0, 0.0),
        ModifiedSceneObjectMetadata(t0_us, "blk33", 99, "blk33", "vehicle", AgentBehavior.STOPPED),
        behavior=AgentBehavior.STOPPED,
    )
    obs = DetectionsTracks(TrackedObjects([blocker]))

    def _run(fast_flag: str, mode_name: str):
        with _temp_env(NUPLAN_FAST=fast_flag, NUPLAN_MATH_MODE=mode_name):
            planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 12, 0.5, 40.0, 0.5, 0.2, True)
            planner.initialize(PlannerInitialization(rbs, goal, nmap))
            orig = planner._initialize_lane_change
            lc_cnt = [0]

            def _spy(*a: Any, **kw: Any):
                ok = orig(*a, **kw)
                if ok:
                    lc_cnt[0] += 1
                return ok

            planner._initialize_lane_change = _spy  # type: ignore[method-assign]
            cur = ego0
            ego_buf, obs_buf = [ego0], [obs]
            poses = []
            for step in range(8):
                ct = t0_us + step * 100_000
                ego_buf.append(cur)
                obs_buf.append(obs)
                hb = SimulationHistoryBuffer.initialize_from_list(2, ego_buf[-2:], obs_buf[-2:], 0.1)
                traj = planner.compute_planner_trajectory(PlannerInput(SimulationIteration(TimePoint(ct), step), hb, []))
                cur = traj.get_state_at_time(TimePoint(ct + 100_000))
                poses.append((float(cur.center.x), float(cur.center.y), float(cur.dynamic_car_state.speed)))
            return poses, lc_cnt[0]

    ref_p, ref_lc = _run("0", "algo_exact")
    fast_p, fast_lc = _run("1", "algo_exact")
    assert ref_lc >= 1 and fast_lc == ref_lc
    for r, f in zip(ref_p, fast_p):
        assert math.hypot(r[0] - f[0], r[1] - f[1]) < 1e-6
        assert abs(r[2] - f[2]) < 1e-6


# =============================================================================
# [INTERPLANX-BUG-34] Dual-mode leading-object kernel & _step_occ_ctx exact_mode key
# =============================================================================


@forall(
    trials=20,
    obs_dx=floats(10.0, 32.0, allow_subnormal=False),
    obs_v=floats(0.0, 9.0, allow_subnormal=False),
    first_exact=booleans(),
)
def test_prop_bug34_fast_leading_object_raw_mode_dispatch_and_ctx_key(
    shared_world, obs_dx: float, obs_v: float, first_exact: bool
) -> None:
    """[INTERPLANX-BUG-34] _fast_leading_object_raw keys _step_occ_ctx on (occ, exact_mode) and dispatches exact vs GEOS cleanly."""
    nmap, rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = shared_world
    vp = get_pacifica_parameters()
    t0_us = 1_000_000
    x_e = x0 + 10.0
    ego = make_ego(x_e, y_curve(x_e, 0), 0.0, 8.0, t0_us, vp)
    goal = StateSE2(x0 + 250.0, y_curve(x0 + 250.0, 0), 0.0)
    lead = ModifiedAgent(
        TrackedObjectType.VEHICLE,
        OrientedBox(StateSE2(x_e + obs_dx, y_curve(x_e + obs_dx, 0), 0.0), 4.5, 2.0, 1.5),
        StateVector2D(obs_v, 0.0),
        ModifiedSceneObjectMetadata(t0_us, "ld34", 1, "ld34", "vehicle", AgentBehavior.DEFAULT),
        behavior=AgentBehavior.DEFAULT,
    )
    occ = STRTreeOccupancyMap({"ld34": lead.box.geometry})
    u_obs = {"ld34": lead}

    with _temp_env(NUPLAN_FAST="1"):
        planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 10, 0.5, 40.0, 0.5, 0.2, True)
        planner.initialize(PlannerInitialization(rbs, goal, nmap))
        planner._initialize_ego_path(ego)
        ep = planner._ego_path
        prog = planner._project_ego_path(ego.center.x, ego.center.y, True, False)

        # Call first in first_exact, then flip to not first_exact on the SAME occupancy_map
        res_a = planner._fast_leading_object_raw(
            ep, prog, ego.center.x, ego.center.y, ego.center.heading, vp.width, vp.length, occ, u_obs, first_exact
        )
        assert planner._step_occ_ctx is not None and planner._step_occ_ctx[1] == first_exact

        res_b = planner._fast_leading_object_raw(
            ep, prog, ego.center.x, ego.center.y, ego.center.heading, vp.width, vp.length, occ, u_obs, not first_exact
        )
        assert planner._step_occ_ctx is not None and planner._step_occ_ctx[1] == (not first_exact)
        assert res_a is not None and res_b is not None

        algo_res = res_b if first_exact else res_a
        with _temp_env(NUPLAN_FAST="0", NUPLAN_MATH_MODE="algo_exact"):
            ref_lead = planner._get_leading_object(IDMAgentState(prog, 8.0), ego, occ, u_obs)
        assert algo_res.progress == pytest.approx(ref_lead.progress, abs=1e-6)
        assert algo_res.velocity == pytest.approx(ref_lead.velocity, abs=1e-6)


# =============================================================================
# [INTERPLANX-BUG-35] _get_ego_path_in_adjacent_lane preserves terminal waypoint
# =============================================================================


@forall(
    trials=25,
    init_prog=floats(0.0, 25.0, allow_subnormal=False),
    init_vel=floats(1.0, 12.0, allow_subnormal=False),
    rb_idx=integers(1, 3),
    lane_idx=integers(0, 2),
)
def test_prop_bug35_get_ego_path_in_adjacent_lane_preserves_terminal_waypoint(
    shared_world, init_prog: float, init_vel: float, rb_idx: int, lane_idx: int
) -> None:
    """[INTERPLANX-BUG-35] _get_ego_path_in_adjacent_lane matches F0 end_progress and mutated progress exactly."""
    nmap, rbs, lanes_by_rb, _lcs, (x0, _y0, _lw, y_curve) = shared_world
    goal = StateSE2(x0 + 350.0, y_curve(x0 + 350.0, lane_idx), 0.0)
    adj_lane = nmap.get_map_object(lanes_by_rb[rb_idx][lane_idx], SemanticMapLayer.LANE)

    def _eval(fast_flag: str) -> Tuple[float, float]:
        with _temp_env(NUPLAN_FAST=fast_flag, NUPLAN_MATH_MODE="algo_exact"):
            planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 10, 0.5, 40.0, 0.5, 0.2, True)
            planner.initialize(PlannerInitialization(rbs, goal, nmap))
            st = IDMAgentState(progress=init_prog, velocity=init_vel)
            ap = planner._get_ego_path_in_adjacent_lane(adj_lane, st)
            return float(ap.get_end_progress()), float(st.progress)

    ref_end, ref_prog = _eval("0")
    fast_end, fast_prog = _eval("1")
    assert fast_end == pytest.approx(ref_end, rel=0.0, abs=1e-12)
    assert fast_prog == pytest.approx(ref_prog, rel=0.0, abs=1e-12)


