"""Domain regression tests for simulation goal tracking, IDM caches, and SQLite loading."""

from __future__ import annotations

import math
import os
import random
from unittest.mock import MagicMock

import flint
import numpy as np
import pytest
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusType
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from omegaconf import OmegaConf
from shapely.geometry import Polygon

from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import (
    AgentBehavior,
    ModifiedAgent,
    ModifiedSceneObjectMetadata,
)
from interplan.planning.simulation.interplan_simulation import Simulation
from interplan.planning.simulation.observation.idm.idm_modified_agent_manager import IDMAgentManager
from interplan.planning.simulation.observation.idm.idm_modified_agents_builder import build_idm_agents
from interplan.planning.simulation.observation.idm.modified_idm_agent import IDMAgent, IDMInitialState
from interplan.planning.simulation.planner.idm_mobil_planner import IDMMobilPlanner
from interplan.planning.utils.math_mode import (
    MATH_MODE_MATH_EXACT,
    apply_math_mode_from_cfg,
    math_mode,
)
from tests._fixtures import SyntheticScenario, build_connected_nuplan_map, make_ego, make_modified_agents


@pytest.fixture(scope="module")
def reg_world():
    return build_connected_nuplan_map(n_roadblocks=6, n_lanes=4, rb_len=55.0, conn_len=18.0)


# ---------------------------------------------------------------------------
# Simulation.goal_reached() with List[StateSE2], Point2D, and reset()
# ---------------------------------------------------------------------------
def test_goal_reached_statese2_and_reset(monkeypatch):
    vp = get_pacifica_parameters()
    sim = object.__new__(Simulation)
    sim._history = MagicMock()
    sim._setup = MagicMock()
    sim._history_buffer = None
    sim._is_simulation_running = True
    sim._cached_expert_traj_ref = None
    sim._cached_expert_traj_sig = None
    sim._cached_expert_linestring = None
    sim._cached_expert_xy = None
    sim._cached_goal_progress = {}

    scen = MagicMock()
    traj_se2 = [StateSE2(664000.0 + k * 5.0, 3997200.0 + 0.02 * k, 0.004) for k in range(40)]
    scen.modified_expert_trajectory = traj_se2
    scen.get_mission_goal.return_value = StateSE2(664150.0, 3997200.6, 0.004)
    sim._scenario = scen

    ego_before = make_ego(664120.0, 3997200.48, 0.004, 8.0, 0, vp)
    ego_after = make_ego(664155.0, 3997200.62, 0.004, 8.0, 100_000, vp)

    for fast_flag, mode in [("0", "algo_exact"), ("1", "algo_exact"), ("1", "math_exact")]:
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        with math_mode(mode):
            assert sim.goal_reached(ego_before) is False
            assert sim.goal_reached(ego_after) is True

    # Point2D list also works cleanly and invalidates cache on replacement or in-place mutation
    scen.modified_expert_trajectory = [Point2D(664000.0 + k * 5.0, 3997200.0) for k in range(30)]
    scen.get_mission_goal.return_value = StateSE2(664100.0, 3997200.0, 0.0)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("math_exact"):
        assert sim.goal_reached(ego_before) is True

    # In-place mutation of trajectory list invalidates cache
    scen.modified_expert_trajectory.append(Point2D(664300.0, 3997200.0))
    scen.get_mission_goal.return_value = StateSE2(664250.0, 3997200.0, 0.0)
    with math_mode("math_exact"):
        assert sim.goal_reached(ego_before) is False

    # Empty expert trajectory must return False consistently across NUPLAN_FAST=0, algo_exact, and math_exact
    scen.modified_expert_trajectory = []
    for fast_flag, mode in [("0", "algo_exact"), ("1", "algo_exact"), ("1", "math_exact")]:
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        with math_mode(mode):
            assert sim.goal_reached(ego_before) is False
            assert sim.goal_reached(ego_after) is False

    # reset() clears all trajectory and goal-progress caches
    sim.reset()
    assert sim._cached_expert_traj_ref is None
    assert sim._cached_expert_traj_sig is None
    assert sim._cached_expert_linestring is None
    assert sim._cached_expert_xy is None
    assert sim._cached_goal_progress == {}


# ---------------------------------------------------------------------------
# _filter_agents_out_of_range() DD boundary under math_exact
# ---------------------------------------------------------------------------
def test_filter_agents_out_of_range_math_exact_utm_boundary(reg_world, monkeypatch):
    flint.ctx.dps = 60
    nmap, _rbs, lanes_by_rb, _lcs, (x0, y0, _lw, _y_curve) = reg_world
    lane = nmap.get_map_object(lanes_by_rb[1][1], SemanticMapLayer.LANE)
    vp = get_pacifica_parameters()

    ex, ey = x0 + 123.456789, y0 + 45.678912
    radius = 100.0
    ego = make_ego(ex, ey, 0.0, 5.0, 0, vp)

    def _make_static_agent(tok: str, ax: float, ay: float) -> IDMAgent:
        box = OrientedBox(StateSE2(ax, ay, 0.0), 4.5, 2.0, 1.5)
        meta = ModifiedSceneObjectMetadata(0, tok, 1, tok, "vehicle", AgentBehavior.STOPPED)
        init = IDMInitialState(meta, TrackedObjectType.VEHICLE, box, StateVector2D(0.0, 0.0), 0.0, None)
        ag = IDMAgent(0, init, [lane], IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 20.0)
        ag._fast_pose_x = ax
        ag._fast_pose_y = ay
        ag._requires_state_update = False
        ag._fast_state_exact = True
        return ag

    # 1. Exact radius, sub-ULP inside/outside via orthogonal tiny dy (where float64 hypot rounds to 100.0, DD is exact!)
    exact_agents = {
        "inside": _make_static_agent("inside", ex + radius - 1e-8, ey),
        "exact_on": _make_static_agent("exact_on", ex + radius, ey),
        "outside_subulp": _make_static_agent("outside_subulp", ex + radius, ey + 1e-6),
        "outside_clear": _make_static_agent("outside_clear", ex + radius + 1e-8, ey),
    }
    occ = STRTreeOccupancyMap({k: ag.polygon for k, ag in exact_agents.items()})
    mgr = IDMAgentManager(exact_agents, occ, nmap, "DEFAULT")
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("math_exact"):
        mgr._filter_agents_out_of_range(ego, radius=radius)
    assert set(mgr.agents.keys()) == {"inside", "exact_on"}

    # 2. 200 random UTM boundary points in radius +/- 4e-6 m vs 60-digit Arb
    rng = np.random.default_rng(2026)
    bnd_agents = {}
    expected_kept = set()
    aex, aey, ar = flint.arb(ex), flint.arb(ey), flint.arb(radius)
    ar2 = ar * ar
    for i in range(200):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        dr = float(rng.uniform(-4e-6, 4e-6))
        ax = ex + (radius + dr) * math.cos(ang)
        ay = ey + (radius + dr) * math.sin(ang)
        tok = f"bnd_{i}"
        bnd_agents[tok] = _make_static_agent(tok, ax, ay)
        d2 = (flint.arb(ax) - aex) ** 2 + (flint.arb(ay) - aey) ** 2
        if not (d2 > ar2):
            expected_kept.add(tok)

    occ2 = STRTreeOccupancyMap({k: ag.polygon for k, ag in bnd_agents.items()})
    mgr2 = IDMAgentManager(bnd_agents, occ2, nmap, "DEFAULT")
    with math_mode("math_exact"):
        mgr2._filter_agents_out_of_range(ego, radius=radius)
    assert set(mgr2.agents.keys()) == expected_kept


# ---------------------------------------------------------------------------
# IDMAgentManager F0 <-> F1 alternating mode switches keep ego_expanded
# ---------------------------------------------------------------------------
def test_idm_manager_cross_mode_f0_f1_keeps_ego_expanded(reg_world, monkeypatch):
    nmap, rbs, _lanes_by_rb, lcs_by_conn, (x0, _y0, _lw, y_curve) = reg_world
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x0 + 55.0 + 18.0 + 10.0

    # Ego in lane 1 merging/angled across lane 2 so ego_expanded intersects agent in lane 2
    ego0 = make_ego(x_start + 15.0, y_curve(x_start + 15.0, 1) - 1.2, -0.35, 10.0, t0_us, vp)
    ego1 = make_ego(x_start + 15.9, y_curve(x_start + 15.9, 1) - 1.5, -0.35, 10.0, t0_us + 100_000, vp)
    ego2 = make_ego(x_start + 16.8, y_curve(x_start + 16.8, 1) - 1.8, -0.35, 10.0, t0_us + 200_000, vp)
    goal = StateSE2(x0 + 350.0, y_curve(x0 + 350.0, 2), 0.0)

    # Agent behind ego in adjacent lane 2 (same roadblock) with CAUTIOUS behavior so ego_expanded is kept
    ag_x = x_start + 5.0
    ag_y = y_curve(ag_x, 2)
    ag_box = OrientedBox(StateSE2(ag_x, ag_y, 0.0), 4.5, 2.0, 1.5)
    ag_meta = ModifiedSceneObjectMetadata(t0_us, "t0", 1, "m_cautious_0", "vehicle", AgentBehavior.DEFAULT)
    ag_obj = ModifiedAgent(
        TrackedObjectType.VEHICLE, ag_box, StateVector2D(10.0, 0.0), ag_meta, behavior=AgentBehavior.DEFAULT
    )

    all_lcs = [lc for group in lcs_by_conn for lc in group]
    tl_green = {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: all_lcs}

    # Pure NUPLAN_FAST=0 reference over 3 steps
    monkeypatch.setenv("NUPLAN_FAST", "0")
    scen_ref = SyntheticScenario(nmap, rbs, [ego0, ego1, ego2], TrackedObjects([ag_obj]), goal)
    u_ref, occ_ref = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen_ref, [])
    mgr_ref = IDMAgentManager(u_ref, occ_ref, nmap, "CAUTIOUS")
    for k, ego in enumerate([ego0, ego1, ego2]):
        mgr_ref.propagate_agents(ego, 0.1, k, tl_green, [], 100.0)
    ref_v = mgr_ref.agents["m_cautious_0"].velocity
    ref_p = mgr_ref.agents["m_cautious_0"].progress

    # Case A: Built in NUPLAN_FAST=0, step 0 in F0, step 1-2 switched to F1(algo_exact)
    monkeypatch.setenv("NUPLAN_FAST", "0")
    scen_a = SyntheticScenario(nmap, rbs, [ego0, ego1, ego2], TrackedObjects([ag_obj]), goal)
    u_a, occ_a = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen_a, [])
    mgr_a = IDMAgentManager(u_a, occ_a, nmap, "CAUTIOUS")
    mgr_a.propagate_agents(ego0, 0.1, 0, tl_green, [], 100.0)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("algo_exact"):
        mgr_a.propagate_agents(ego1, 0.1, 1, tl_green, [], 100.0)
        mgr_a.propagate_agents(ego2, 0.1, 2, tl_green, [], 100.0)
    assert abs(mgr_a.agents["m_cautious_0"].velocity - ref_v) < 1e-6
    assert abs(mgr_a.agents["m_cautious_0"].progress - ref_p) < 1e-6

    # Case B: F1 -> F0 (forcing plan_route under F0 so path._fast_enabled=False) -> F1(algo_exact)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("algo_exact"):
        scen_b = SyntheticScenario(nmap, rbs, [ego0, ego1, ego2], TrackedObjects([ag_obj]), goal)
        u_b, occ_b = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen_b, [])
        mgr_b = IDMAgentManager(u_b, occ_b, nmap, "CAUTIOUS")
        mgr_b.propagate_agents(ego0, 0.1, 0, tl_green, [], 100.0)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    ag_b = mgr_b.agents["m_cautious_0"]
    ag_b._minimum_path_length = 120.0  # force plan_route extension under NUPLAN_FAST=0
    mgr_b.propagate_agents(ego1, 0.1, 1, tl_green, [], 100.0)
    assert ag_b._path._fast_enabled is False

    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("algo_exact"):
        mgr_b.propagate_agents(ego2, 0.1, 2, tl_green, [], 100.0)
    assert ag_b._path._fast_enabled is True
    assert abs(ag_b.velocity - ref_v) < 1e-6


# ---------------------------------------------------------------------------
# ego_expanded vs stop_line zero-distance tie-breaking
# ---------------------------------------------------------------------------
def test_ego_expanded_zero_distance_tie_breaking(reg_world, monkeypatch):
    nmap, _rbs, lanes_by_rb, _lcs, (x0, _y0, _lw, y_curve) = reg_world
    vp = get_pacifica_parameters()
    lane = nmap.get_map_object(lanes_by_rb[1][1], SemanticMapLayer.LANE)
    pt0 = lane.baseline_path.discrete_path[2]

    # Place agent on lane 1 (v0=2.0 so ego_expanded v=12 accelerates while stop_line v=0 brakes!)
    ag_box = OrientedBox(StateSE2(pt0.x, pt0.y, pt0.heading), 4.5, 2.0, 1.5)
    meta = ModifiedSceneObjectMetadata(0, "t", 1, "ag_0", "vehicle", AgentBehavior.DEFAULT)
    init = IDMInitialState(meta, TrackedObjectType.VEHICLE, ag_box, StateVector2D(2.0, 0.0), 10.0, None)
    ego = make_ego(pt0.x + 20.0, pt0.y + 4.0, pt0.heading, 12.0, 0, vp)
    overlap_poly = Polygon([
        (pt0.x - 1.0, pt0.y - 1.0),
        (pt0.x + 5.0, pt0.y - 1.0),
        (pt0.x + 5.0, pt0.y + 1.0),
        (pt0.x - 1.0, pt0.y + 1.0),
    ])

    # math_exact: "ego_expanded" < "stop_line_999" lexicographically -> ego_expanded MUST win (higher velocity than stop_line v=0)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("math_exact"):
        ag_exact = IDMAgent(0, init, [lane], IDMPolicy(12.0, 2.0, 0.5, 2.0, 5.0), 20.0)
        occ = STRTreeOccupancyMap({
            "ag_0": ag_exact.projected_footprint,
            "ego": ego.car_footprint.geometry,
            "stop_line_999": overlap_poly,
        })
        mgr = IDMAgentManager({"ag_0": ag_exact}, occ, nmap, "CAUTIOUS")
        from nuplan._fast.geometry_cpp import get_fast_sim_cpp

        mgr._propagate_single_corridor(
            agent_token="ag_0",
            agent=ag_exact,
            agent_behavior=AgentBehavior.DEFAULT,
            ego_state=ego,
            ego_spd=12.0,
            ego_ra_h=float(ego.rear_axle.heading),
            tspan=0.2,
            occ=occ,
            cpp_mod=get_fast_sim_cpp(),
            exact_mode=True,
            keep_ego_expanded=True,
            ego_exp_geom=overlap_poly,
        )

        # Compare against a reference where ONLY ego_expanded is present (v=12) vs ONLY stop_line (v=0)
        from nuplan._fast.exact_math import _angle_diff_exact

        ag_only_exp = IDMAgent(0, init, [lane], IDMPolicy(12.0, 2.0, 0.5, 2.0, 5.0), 20.0)
        rel_h = _angle_diff_exact(float(ego.rear_axle.heading), float(ag_only_exp._fast_get_heading()))
        ag_only_exp._fast_propagate_scalar(0.0, 12.0 * math.cos(rel_h), 0.0, 0.2)
        ag_only_stop = IDMAgent(0, init, [lane], IDMPolicy(12.0, 2.0, 0.5, 2.0, 5.0), 20.0)
        ag_only_stop._fast_propagate_scalar(0.0, 0.0, 0.0, 0.2)
        assert abs(ag_exact.velocity - ag_only_exp.velocity) < 1e-12
        assert abs(ag_exact.velocity - ag_only_stop.velocity) > 0.5

    # algo_exact: must match vanilla STRTreeOccupancyMap tie-breaking identically (0.0 diff)
    monkeypatch.setenv("NUPLAN_FAST", "0")
    ag_van = IDMAgent(0, init, [lane], IDMPolicy(12.0, 1.0, 1.5, 1.0, 2.0), 20.0)
    occ_van = STRTreeOccupancyMap({
        "ag_0": ag_van.projected_footprint,
        "ego": ego.car_footprint.geometry,
        "ego_expanded": overlap_poly,
        "stop_line_999": overlap_poly,
    })
    van_id, _, van_d = occ_van.get_nearest_entry_to("ag_0")

    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("algo_exact"):
        ag_algo = IDMAgent(0, init, [lane], IDMPolicy(12.0, 1.0, 1.5, 1.0, 2.0), 20.0)
        occ_algo = STRTreeOccupancyMap({
            "ag_0": ag_algo.projected_footprint,
            "ego": ego.car_footprint.geometry,
            "stop_line_999": overlap_poly,
        })
        tie_res = IDMAgentManager._resolve_ego_expanded_tie_algo(occ_algo, "ag_0", ag_algo, overlap_poly)
        assert tie_res is not None
        assert tie_res[0] == van_id
        assert tie_res[2] == pytest.approx(van_d, abs=1e-15)


# ---------------------------------------------------------------------------
# IDMMobilPlanner cross-mode cache isolation (F0 <-> algo <-> math)
# ---------------------------------------------------------------------------
def test_idm_mobil_planner_cross_mode_cache_isolation(reg_world, monkeypatch):
    nmap, rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = reg_world
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x0 + 55.0 + 18.0 + 10.0
    ego0 = make_ego(x_start, y_curve(x_start, 1), 0.0, 8.0, t0_us, vp)
    ego1 = make_ego(x_start + 0.8, y_curve(x_start + 0.8, 1), 0.0, 8.0, t0_us + 100_000, vp)
    goal = StateSE2(x0 + 350.0, y_curve(x0 + 350.0, 2), 0.0)
    agents = make_modified_agents(12, x_start - 5.0, y_curve, 4, t0_us, seed=5)
    obs = DetectionsTracks(TrackedObjects(agents))
    hb = SimulationHistoryBuffer.initialize_from_list(2, [ego0, ego1], [obs, obs], 0.1)
    pin = PlannerInput(SimulationIteration(TimePoint(t0_us + 100_000), 1), hb, [])

    def _fresh_pose(fast_flag: str, mode: str):
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        with math_mode(mode):
            p = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 8, 0.5, 40.0, 0.5, 0.2, True)
            p.initialize(PlannerInitialization(rbs, goal, nmap))
            tr = p.compute_planner_trajectory(pin)
            s = tr.get_state_at_time(TimePoint(t0_us + 100_000 + 500_000))
            return (s.center.x, s.center.y, s.center.heading, s.dynamic_car_state.speed)

    ref_f0 = _fresh_pose("0", "algo_exact")
    ref_algo = _fresh_pose("1", "algo_exact")
    ref_math = _fresh_pose("1", "math_exact")

    # Shared planner transitioning F0 -> math_exact -> algo_exact -> F0
    monkeypatch.setenv("NUPLAN_FAST", "0")
    shared = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 8, 0.5, 40.0, 0.5, 0.2, True)
    shared.initialize(PlannerInitialization(rbs, goal, nmap))
    tr_f0 = shared.compute_planner_trajectory(pin)
    s_f0 = tr_f0.get_state_at_time(TimePoint(t0_us + 600_000))
    assert math.hypot(s_f0.center.x - ref_f0[0], s_f0.center.y - ref_f0[1]) == 0.0

    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("math_exact"):
        tr_m = shared.compute_planner_trajectory(pin)
        s_m = tr_m.get_state_at_time(TimePoint(t0_us + 600_000))
        assert shared._ego_path._fast_enabled is True
        assert math.hypot(s_m.center.x - ref_math[0], s_m.center.y - ref_math[1]) == 0.0

    with math_mode("algo_exact"):
        tr_a = shared.compute_planner_trajectory(pin)
        s_a = tr_a.get_state_at_time(TimePoint(t0_us + 600_000))
        assert math.hypot(s_a.center.x - ref_algo[0], s_a.center.y - ref_algo[1]) == 0.0

    monkeypatch.setenv("NUPLAN_FAST", "0")
    tr_f0_back = shared.compute_planner_trajectory(pin)
    s_f0_back = tr_f0_back.get_state_at_time(TimePoint(t0_us + 600_000))
    assert math.hypot(s_f0_back.center.x - ref_f0[0], s_f0_back.center.y - ref_f0[1]) == 0.0


# ---------------------------------------------------------------------------
# Math-mode env synchronization, pathless stopped agents, and observation deduplication
# ---------------------------------------------------------------------------
def test_apply_math_mode_from_cfg_null_syncs_outer_context_env(monkeypatch):
    monkeypatch.delenv("NUPLAN_MATH_MODE", raising=False)
    cfg = OmegaConf.create({"math_mode": None})
    with math_mode("math_exact"):
        assert "NUPLAN_MATH_MODE" not in os.environ
        with apply_math_mode_from_cfg(cfg) as active:
            assert active == MATH_MODE_MATH_EXACT
            assert os.environ["NUPLAN_MATH_MODE"] == MATH_MODE_MATH_EXACT
        assert "NUPLAN_MATH_MODE" not in os.environ


def test_stopped_agent_without_path_updates_fast_pose(reg_world, monkeypatch):
    nmap, _rbs, lanes_by_rb, _lcs, (x0, y0, _lw, _y_curve) = reg_world
    lane = nmap.get_map_object(lanes_by_rb[1][1], SemanticMapLayer.LANE)
    vp = get_pacifica_parameters()
    ax, ay = x0 + 25.0, y0 + 10.0
    ego = make_ego(ax + 5.0, ay, 0.0, 5.0, 0, vp)
    box = OrientedBox(StateSE2(ax, ay, 0.3), 4.5, 2.0, 1.5)
    meta = ModifiedSceneObjectMetadata(0, "t", 1, "stopped_no_path", "vehicle", AgentBehavior.STOPPED)
    init = IDMInitialState(meta, TrackedObjectType.VEHICLE, box, StateVector2D(0.0, 0.0), 0.0, None)
    ag = IDMAgent(0, init, [lane], IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 20.0)
    ag._path = None
    ag._fast_pose_x = 0.0
    ag._fast_pose_y = 0.0
    ag._requires_state_update = True

    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("algo_exact"):
        _ = ag._get_agent_at_progress(0.0)
        assert ag._fast_pose_x == pytest.approx(ax, abs=0.0)
        assert ag._fast_pose_y == pytest.approx(ay, abs=0.0)
        assert ag._fast_pose_h == pytest.approx(0.3, abs=0.0)
        occ = STRTreeOccupancyMap({"stopped_no_path": ag.polygon})
        mgr = IDMAgentManager({"stopped_no_path": ag}, occ, nmap, "DEFAULT")
        mgr._filter_agents_out_of_range(ego, radius=50.0)
        assert "stopped_no_path" in mgr.agents


def test_update_observations_duplicate_token_first_occurrence(reg_world):
    vp = get_pacifica_parameters()
    ego0 = make_ego(0.0, 0.0, 0.0, 5.0, 0, vp)
    ego1 = make_ego(0.5, 0.0, 0.0, 5.0, 100_000, vp)
    a_first = Agent(
        TrackedObjectType.VEHICLE,
        OrientedBox(StateSE2(10.0, 0.0, 0.0), 4.5, 2.0, 1.5),
        StateVector2D(3.0, 0.0),
        SceneObjectMetadata(0, "tok_first", 1, "dup_tk"),
    )
    a_second = Agent(
        TrackedObjectType.VEHICLE,
        OrientedBox(StateSE2(99.0, 0.0, 0.0), 4.5, 2.0, 1.5),
        StateVector2D(9.0, 0.0),
        SceneObjectMetadata(0, "tok_second", 2, "dup_tk"),
    )
    a_cur = Agent(
        TrackedObjectType.VEHICLE,
        OrientedBox(StateSE2(10.3, 0.0, 0.0), 4.5, 2.0, 1.5),
        StateVector2D(3.0, 0.0),
        SceneObjectMetadata(100_000, "tok_cur", 1, "dup_tk"),
    )
    hb = SimulationHistoryBuffer.initialize_from_list(
        2,
        [ego0, ego1],
        [DetectionsTracks(TrackedObjects([a_first, a_second])), DetectionsTracks(TrackedObjects([a_cur]))],
        0.1,
    )
    planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 8, 0.5, 40.0, 0.5, 0.2, True)
    planner.update_observations(PlannerInput(SimulationIteration(TimePoint(100_000), 1), hb, []))
    assert a_cur.past_trajectory is not None
    # First waypoint must correspond to a_first (x=10.0), matching upstream forward-scan semantics
    assert a_cur.past_trajectory.waypoints[0].center.x == pytest.approx(10.0, abs=0.0)
    assert random.random() >= 0.0


# ---------------------------------------------------------------------------
# Polyline-indexed goal_reached() and AgentsModifier C++20 SQLite store
# ---------------------------------------------------------------------------
def test_goal_reached_polyline_index_parity_and_cpp_fallback(monkeypatch):
    vp = get_pacifica_parameters()
    x0, y0 = 550000.0, 4180000.0
    traj = [StateSE2(x0 + 0.5 * i, y0 + 0.02 * math.sin(0.1 * i), 0.0) for i in range(401)]
    goal = StateSE2(x0 + 180.0, y0, 0.0)
    sc = MagicMock()
    sc.modified_expert_trajectory = traj
    sc.get_mission_goal.return_value = goal
    sc.database_interval = 0.1
    sc.map_api = MagicMock()

    setup = MagicMock()
    setup.scenario = sc
    sim = Simulation(setup, simulation_history_buffer_duration=0.2)

    probes = [
        make_ego(x0 + dx, y0 + dy, 0.0, 5.0, i * 100_000, vp)
        for i, (dx, dy) in enumerate([
            (0.0, 0.0),
            (100.0, 1.5),
            (179.85, 0.0),
            (179.92, 0.0),
            (180.0, 0.0),
            (195.0, -2.0),
        ])
    ]

    monkeypatch.setenv("NUPLAN_FAST", "0")
    ref_f0 = [sim.goal_reached(e) for e in probes]

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    with math_mode("algo_exact"):
        res_algo_cpp = [sim.goal_reached(e) for e in probes]
        assert sim._cached_expert_algo_cap is not None
    with math_mode("math_exact"):
        res_math_cpp = [sim.goal_reached(e) for e in probes]
        assert sim._cached_expert_exact_cap is not None

    monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
    with math_mode("algo_exact"):
        res_algo_py = [sim.goal_reached(e) for e in probes]
    with math_mode("math_exact"):
        res_math_py = [sim.goal_reached(e) for e in probes]

    # Verify _cached_goal_progress isolates (exact_mode, cpp_enabled) keys cleanly
    assert (False, True, goal.x, goal.y) in sim._cached_goal_progress
    assert (True, True, goal.x, goal.y) in sim._cached_goal_progress
    assert (False, False, goal.x, goal.y) in sim._cached_goal_progress
    assert (True, False, goal.x, goal.y) in sim._cached_goal_progress

    assert res_algo_cpp == ref_f0
    assert res_algo_py == ref_f0
    assert res_math_cpp == res_math_py
    assert res_math_cpp == ref_f0

    sim.reset()
    assert sim._cached_expert_exact_cap is None
    assert sim._cached_expert_algo_cap is None
    assert not sim._cached_goal_progress


def test_agents_modifier_sqlite_store_parity_and_pickle(tmp_path, monkeypatch):
    import pickle
    import sqlite3

    from nuplan.common.utils.helpers import get_unique_incremental_track_id

    from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import AgentsModifier

    db_path = tmp_path / "mini_interplan.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB);
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER);
        CREATE TABLE lidar_box (
            token BLOB PRIMARY KEY,
            lidar_pc_token BLOB,
            track_token BLOB,
            x REAL, y REAL, z REAL, yaw REAL,
            width REAL, length REAL, height REAL,
            vx REAL, vy REAL
        );
        """
    )
    cat_veh = bytes.fromhex("00" * 15 + "01")
    cat_ped = bytes.fromhex("00" * 15 + "02")
    cat_cone = bytes.fromhex("00" * 15 + "03")
    conn.executemany(
        "INSERT INTO category VALUES (?, ?)",
        [(cat_veh, "vehicle"), (cat_ped, "pedestrian"), (cat_cone, "traffic_cone")],
    )
    t_veh1 = bytes.fromhex("11" * 16)
    t_ped1 = bytes.fromhex("22" * 16)
    t_veh2 = bytes.fromhex("33" * 16)
    t_cone1 = bytes.fromhex("44" * 16)
    conn.executemany(
        "INSERT INTO track VALUES (?, ?)",
        [(t_veh1, cat_veh), (t_ped1, cat_ped), (t_veh2, cat_veh), (t_cone1, cat_cone)],
    )
    lp0 = bytes.fromhex("aa" * 16)
    lp1 = bytes.fromhex("bb" * 16)
    conn.executemany("INSERT INTO lidar_pc VALUES (?, ?)", [(lp0, 1000), (lp1, 2000)])
    conn.executemany(
        "INSERT INTO lidar_box VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (bytes.fromhex("01" * 16), lp0, t_veh1, 10.0, 2.0, 0.0, 0.1, 2.0, 4.5, 1.5, 3.0, 0.0),
            (bytes.fromhex("02" * 16), lp0, t_ped1, 12.0, 3.0, 0.0, 0.2, 0.8, 0.8, 1.7, 1.0, 0.0),
            (bytes.fromhex("03" * 16), lp1, t_ped1, 12.5, 3.0, 0.0, 0.2, 0.8, 0.8, 1.7, 1.0, 0.0),
            (bytes.fromhex("04" * 16), lp1, t_veh2, 20.0, 2.0, 0.0, 0.1, 2.0, 4.5, 1.5, 4.0, 0.0),
            (bytes.fromhex("05" * 16), lp1, t_cone1, 25.0, 2.5, 0.0, 0.0, 0.5, 0.5, 0.5, 0.0, 0.0),
        ],
    )
    conn.commit()
    conn.close()

    def _make_modifier():
        mod = object.__new__(AgentsModifier)
        mod.log_file = str(db_path)
        mod.token_list = [lp0.hex(), lp1.hex()]
        mod.modification = {}
        mod.initial_tracked_objects = []
        mod.cones = [
            (
                StateSE2(30.0, 1.0, 0.0),
                SceneObjectMetadata(1000, "cone_tok", 999, "cone_tk", "traffic_cone"),
            )
        ]
        mod._ext_occ_map = None
        mod._raw_store_bundle = None
        mod._raw_store_tried = False
        return mod

    ol_types = [TrackedObjectType.TRAFFIC_CONE, TrackedObjectType.BARRIER]

    # Reference NUPLAN_FAST=0
    get_unique_incremental_track_id.cache_clear()
    monkeypatch.setenv("NUPLAN_FAST", "0")
    mod_ref = _make_modifier()
    f0_all_ref = mod_ref.get_tracked_objects_from_db_at_iteration(0)
    f0_at_ref = mod_ref.get_tracked_objects_at_iteration(0)
    f1_ol_ref = mod_ref.get_open_loop_objects_at_iteration(1, ol_types)
    f1_at_ref = mod_ref.get_tracked_objects_at_iteration(1)
    tids_ref_raw = {
        k: get_unique_incremental_track_id(k) for k in [t_veh1.hex(), t_ped1.hex(), t_veh2.hex(), t_cone1.hex()]
    }
    base_ref = min(tids_ref_raw.values())
    tids_ref = {k: v - base_ref for k, v in tids_ref_raw.items()}

    # Fast NUPLAN_FAST=1 (C++20 bulk store)
    get_unique_incremental_track_id.cache_clear()
    monkeypatch.setenv("NUPLAN_FAST", "1")
    mod_fast = _make_modifier()
    f0_all_fast = mod_fast.get_tracked_objects_from_db_at_iteration(0)
    f0_at_fast = mod_fast.get_tracked_objects_at_iteration(0)
    f1_ol_fast = mod_fast.get_open_loop_objects_at_iteration(1, ol_types)
    f1_at_fast = mod_fast.get_tracked_objects_at_iteration(1)
    tids_fast_raw = {
        k: get_unique_incremental_track_id(k) for k in [t_veh1.hex(), t_ped1.hex(), t_veh2.hex(), t_cone1.hex()]
    }
    base_fast = min(tids_fast_raw.values())
    tids_fast = {k: v - base_fast for k, v in tids_fast_raw.items()}

    assert tids_fast == tids_ref
    assert [o.track_token for o in f0_all_fast] == [o.track_token for o in f0_all_ref]
    assert [o.track_token for o in f0_at_fast] == [o.track_token for o in f0_at_ref]
    assert [o.track_token for o in f1_ol_fast] == [o.track_token for o in f1_ol_ref]
    assert [o.track_token for o in f1_at_fast] == [o.track_token for o in f1_at_ref]

    # Pickle round-trip must strip transient C++ PyCapsule cleanly
    assert mod_fast._raw_store_bundle is not None
    restored = pickle.loads(pickle.dumps(mod_fast))
    assert restored._raw_store_bundle is None
    assert [o.track_token for o in restored.get_tracked_objects_at_iteration(1)] == [
        o.track_token for o in f1_at_ref
    ]


# ---------------------------------------------------------------------------
# IDMAgentManager.get_active_agents() cache-hit guard when _full_agent_state is None
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("behavior", [AgentBehavior.DEFAULT, AgentBehavior.STOPPED])
@pytest.mark.parametrize("mode", ["algo_exact", "math_exact"])
def test_get_active_agents_guards_uninitialized_full_agent_state(reg_world, monkeypatch, mode, behavior):
    nmap, _rbs, lanes_by_rb, _lcs, (x0, y0, _lw, _y_curve) = reg_world
    lane = nmap.get_map_object(lanes_by_rb[1][1], SemanticMapLayer.LANE)
    pt0 = lane.baseline_path.discrete_path[2]

    box = OrientedBox(StateSE2(pt0.x, pt0.y, pt0.heading), 4.5, 2.0, 1.5)
    meta = ModifiedSceneObjectMetadata(0, "tok_uninit", 1, "lazy_uninit", "vehicle", behavior)
    init = IDMInitialState(meta, TrackedObjectType.VEHICLE, box, StateVector2D(5.0, 0.0), 5.0, None)

    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode(mode):
        ag = IDMAgent(0, init, [lane], IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 20.0)
        occ = STRTreeOccupancyMap({"lazy_uninit": ag.polygon})
        mgr = IDMAgentManager({"lazy_uninit": ag}, occ, nmap, "DEFAULT")

        # Simulate the lazy fast-pose state where _requires_state_update is False and
        # _fast_state_exact matches the active mode, while _full_agent_state has not
        # yet been materialized (None).
        ag._requires_state_update = False
        ag._full_agent_state = None
        ag._fast_state_exact = mode == "math_exact"

        det = mgr.get_active_agents(iteration=0, num_samples=0, sampling_time=0.0)
        objs = det.tracked_objects.tracked_objects
        assert len(objs) == 1
        obs_agent = objs[0]
        assert obs_agent is not None
        assert obs_agent.track_token == "lazy_uninit"
        assert obs_agent.box is not None
        assert ag._full_agent_state is not None

        # Subsequent call with materialized cache reuses _full_agent_state directly.
        det_cached = mgr.get_active_agents(iteration=0, num_samples=0, sampling_time=0.0)
        cached_objs = det_cached.tracked_objects.tracked_objects
        assert len(cached_objs) == 1
        assert cached_objs[0] is ag._full_agent_state


# ---------------------------------------------------------------------------
# OPT-3: lazy pedestrian segment lookup, one-shot open-loop cache, and
# IDMMobilPlanner fast update_observations parity
# ---------------------------------------------------------------------------
def test_agents_modifier_lazy_pedestrian_segment_lookup(reg_world, monkeypatch):
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
    from nuplan.planning.simulation.path.utils import convert_se2_path_to_progress_path

    import interplan.planning.scenario_builder.scenario_modifier.agents_modifier as am_mod
    from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import AgentsModifier

    nmap, _rbs, lanes_by_rb, _lcs, _ = reg_world
    lane = nmap.get_map_object(lanes_by_rb[1][1], SemanticMapLayer.LANE)
    pt0 = lane.baseline_path.discrete_path[2]
    pt1 = lane.baseline_path.discrete_path[4]
    ego = EgoState.build_from_center(
        StateSE2(pt0.x, pt0.y, pt0.heading),
        StateVector2D(5.0, 0.0),
        StateVector2D(0.0, 0.0),
        0.0,
        TimePoint(1_000_000),
        get_pacifica_parameters(),
    )

    orig_gss = am_mod.get_starting_segment
    calls = 0

    def _counting_gss(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_gss(*args, **kwargs)

    monkeypatch.setattr(am_mod, "get_starting_segment", _counting_gss)
    monkeypatch.setenv("NUPLAN_FAST", "1")

    mod = object.__new__(AgentsModifier)
    mod.map_api = nmap
    mod.token_list = [f"t{i}" for i in range(200)]
    mod.pedestrians_list = []

    # 1. Empty pedestrians_list must return [] without calling get_starting_segment.
    assert mod.get_pedestrians_at_iteration(1, ego) == []
    assert calls == 0

    # 2. Unactivated pedestrian calls get_starting_segment once, activates, then subsequent steps skip it.
    ped_path = InterpolatedPath(
        convert_se2_path_to_progress_path(
            [StateSE2(pt1.x, pt1.y - 2.0, 1.57), StateSE2(pt1.x, pt1.y + 2.0, 1.57)]
        )
    )
    ped_meta = SceneObjectMetadata(0, "ped_tok", 501, "ped_tk", "pedestrian")
    mod.pedestrians_list = [[ped_path, ped_meta, 0]]
    peds_act = mod.get_pedestrians_at_iteration(5, ego)
    assert calls == 1 and len(peds_act) == 1 and mod.pedestrians_list[0][2] == 5

    # Already activated -> zero extra get_starting_segment calls!
    peds_next = mod.get_pedestrians_at_iteration(10, ego)
    assert calls == 1 and len(peds_next) == 1

    # Compare exact coordinates against NUPLAN_FAST=0
    monkeypatch.setenv("NUPLAN_FAST", "0")
    mod_ref = object.__new__(AgentsModifier)
    mod_ref.map_api = nmap
    mod_ref.token_list = mod.token_list
    mod_ref.pedestrians_list = [[ped_path, ped_meta, 0]]
    ref_act = mod_ref.get_pedestrians_at_iteration(5, ego)
    ref_next = mod_ref.get_pedestrians_at_iteration(10, ego)
    assert peds_act[0].center == ref_act[0].center
    assert peds_next[0].center == ref_next[0].center


def test_idm_modified_agents_one_shot_open_loop_cache(monkeypatch):
    from types import SimpleNamespace

    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.state_representation import TimePoint
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    from interplan.planning.simulation.observation.idm_modified_agents import IDMAgents

    ol_calls = 0

    def _make_agent(tok: str) -> Agent:
        return Agent(
            TrackedObjectType.PEDESTRIAN,
            OrientedBox(StateSE2(1.0, 2.0, 0.0), 0.8, 0.8, 1.7),
            StateVector2D(0.0, 0.0),
            SceneObjectMetadata(100, tok, 7, tok, "pedestrian"),
        )

    class _DummyMgr:
        def propagate_agents(self, *args, **kwargs):
            return None

        def get_active_agents(self, *args, **kwargs):
            return DetectionsTracks(TrackedObjects([]))

    ego_obj = SimpleNamespace(time_us=100)
    sc = SimpleNamespace(
        initial_ego_state=ego_obj,
        agents_modifier=None,
        get_traffic_light_status_at_iteration=lambda it: [],
    )
    obs = IDMAgents(10.0, 1.0, 1.5, 1.0, 2.0, ["PEDESTRIAN"], sc)  # type: ignore[arg-type]
    obs._idm_agent_manager = _DummyMgr()  # type: ignore[assignment]

    def _fake_ol(iteration: int):
        nonlocal ol_calls
        ol_calls += 1
        return [_make_agent(f"p_{iteration}_{ol_calls}")]

    monkeypatch.setattr(obs, "_get_open_loop_track_objects", _fake_ol)
    monkeypatch.setenv("NUPLAN_FAST", "1")

    hist = SimpleNamespace(current_state=(ego_obj, None))
    obs.update_observation(
        SimulationIteration(TimePoint(0), 0),
        SimulationIteration(TimePoint(100_000), 1),
        hist,  # type: ignore[arg-type]
    )
    assert ol_calls == 1
    det1 = obs.get_observation()
    # Consumed one-shot cache without extra _get_open_loop_track_objects call
    assert ol_calls == 1
    assert [o.track_token for o in det1.tracked_objects.tracked_objects] == ["p_1_1"]
    # Second get_observation call recomputes freshly (no stale mutated-object reuse)
    det2 = obs.get_observation()
    assert ol_calls == 2
    assert [o.track_token for o in det2.tracked_objects.tracked_objects] == ["p_1_2"]


def test_idm_mobil_planner_update_observations_fast_parity(monkeypatch):
    from types import SimpleNamespace

    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import TimePoint
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks

    from interplan.planning.simulation.planner.idm_mobil_planner import IDMMobilPlanner

    vp = get_pacifica_parameters()
    e0 = EgoState.build_from_center(StateSE2(0.0, 0.0, 0.0), StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(1_000_000), vp)
    e1 = EgoState.build_from_center(StateSE2(0.5, 0.0, 0.0), StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(1_100_000), vp)

    def _run_update(fast_val: str):
        monkeypatch.setenv("NUPLAN_FAST", fast_val)
        a_prev = Agent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(10.0, 0.0, 0.0), 4.5, 2.0, 1.5),
            StateVector2D(4.0, 0.0),
            ModifiedSceneObjectMetadata(1_000_000, "t0", 1, "tk1", "vehicle", AgentBehavior.CAUTIOUS),
        )
        a_cur = Agent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(10.5, 0.0, 0.0), 4.5, 2.0, 1.5),
            StateVector2D(4.5, 0.0),
            SceneObjectMetadata(1_100_000, "t1", 1, "tk1", "vehicle"),
        )
        a_new = Agent(
            TrackedObjectType.PEDESTRIAN,
            OrientedBox(StateSE2(20.0, 1.0, 0.0), 0.8, 0.8, 1.7),
            StateVector2D(1.0, 0.0),
            SceneObjectMetadata(1_100_000, "p1", 2, "tk2", "pedestrian"),
        )
        obs0 = DetectionsTracks(TrackedObjects([a_prev]))
        obs1 = DetectionsTracks(TrackedObjects([a_cur, a_new]))
        hist = SimpleNamespace(
            current_state=(e1, obs1),
            ego_states=[e0, e1],
            observations=[obs0, obs1],
        )
        planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 2.0, 10, 0.2, 50.0, 0.5, 0.2, True)
        planner.update_observations(SimpleNamespace(history=hist))
        return a_cur, a_new

    cur_ref, new_ref = _run_update("0")
    cur_fast, new_fast = _run_update("1")
    for got, ref in ((cur_fast, cur_ref), (new_fast, new_ref)):
        assert type(got.metadata) is ModifiedSceneObjectMetadata
        assert got.metadata == ref.metadata
        assert got.metadata.behavior == ref.metadata.behavior
        assert got.past_trajectory == ref.past_trajectory
        assert got.previous_state == ref.previous_state


@pytest.mark.parametrize("mode", ["algo_exact", "math_exact"])
def test_idm_modified_manager_flat_cap_corridor_no_end_overhang(reg_world, monkeypatch, mode):
    """Blocker 2 regression: IDMAgentManager corridor intersection uses CAP_STYLE.flat (no +-hw end overhang)."""
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from shapely.geometry import box as shp_box

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++20 extension unavailable")

    nmap, _rbs, lanes_by_rb, _lcs, _geom = reg_world
    lane = nmap.get_map_object(lanes_by_rb[1][1], SemanticMapLayer.LANE)
    pts = lane.baseline_path.discrete_path
    p0 = pts[0]
    box = OrientedBox(StateSE2(p0.x, p0.y, p0.heading), 4.5, 2.0, 1.5)
    meta = ModifiedSceneObjectMetadata(0, "t", 1, "ag_flat", "vehicle", AgentBehavior.DEFAULT)
    init = IDMInitialState(meta, TrackedObjectType.VEHICLE, box, StateVector2D(6.0, 0.0), 0.0, None)

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    with math_mode(mode):
        ag = IDMAgent(0, init, [lane], IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 20.0)
        path = ag._path
        hw = ag._fast_half_w
        pre = cpp.build_precomputed_path_segments_c(path._xy_arr, hw)
        # Place ego_expanded strictly behind start point in [-hw, 0) along lane tangent
        ux, uy = math.cos(p0.heading), math.sin(p0.heading)
        rear_cx = p0.x - 0.5 * hw * ux
        rear_cy = p0.y - 0.5 * hw * uy
        rear_box = shp_box(rear_cx - 0.1, rear_cy - 0.1, rear_cx + 0.1, rear_cy + 0.1)
        assert not ag._fast_get_path_to_go_buffer().intersects(rear_box)
        rc = cpp.corridor_path_intersects_geom_c(
            path._progress_arr,
            path._xy_arr,
            ag._fast_path_start,
            ag._fast_path_end,
            hw,
            pre,
            rear_box,
            1 if mode == "math_exact" else 0,
            0,
        )
        assert rc == 0


def test_algo_exact_slot_dist_prunes_far_ego_expanded_without_materializing(reg_world, monkeypatch):
    """Minor 2 regression: algo_exact prunes far ego_expanded via C++ slot distance without Shapely fallback."""
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from shapely.geometry import box as shp_box

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++20 extension unavailable")

    nmap, _rbs, lanes_by_rb, _lcs, _geom = reg_world
    vp = get_pacifica_parameters()
    lane = nmap.get_map_object(lanes_by_rb[1][1], SemanticMapLayer.LANE)
    pt0 = lane.baseline_path.discrete_path[2]
    ag_box = OrientedBox(StateSE2(pt0.x, pt0.y, pt0.heading), 4.5, 2.0, 1.5)
    meta = ModifiedSceneObjectMetadata(0, "t", 1, "ag_prune", "vehicle", AgentBehavior.DEFAULT)
    init = IDMInitialState(meta, TrackedObjectType.VEHICLE, ag_box, StateVector2D(5.0, 0.0), 10.0, None)
    ego = make_ego(pt0.x + 12.0, pt0.y, pt0.heading, 6.0, 0, vp)
    far_ego_exp = shp_box(pt0.x + 60.0, pt0.y - 1.0, pt0.x + 65.0, pt0.y + 1.0)

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    with math_mode("algo_exact"):
        ag = IDMAgent(0, init, [lane], IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 20.0)
        occ = STRTreeOccupancyMap({
            "ag_prune": ag.projected_footprint,
            "ego": ego.car_footprint.geometry,
        })
        mgr = IDMAgentManager({"ag_prune": ag}, occ, nmap, "DEFAULT")
        fidx = occ._get_fast_index()
        mat_calls = []
        orig_mat = type(fidx).materialize_slot

        def spy_mat(self_idx, slot: int):
            mat_calls.append(slot)
            return orig_mat(self_idx, slot)

        monkeypatch.setattr(type(fidx), "materialize_slot", spy_mat)
        mgr._propagate_single_corridor(
            agent_token="ag_prune",
            agent=ag,
            agent_behavior=AgentBehavior.DEFAULT,
            ego_state=ego,
            ego_spd=6.0,
            ego_ra_h=float(ego.rear_axle.heading),
            tspan=0.1,
            occ=occ,
            cpp_mod=cpp,
            exact_mode=False,
            keep_ego_expanded=True,
            ego_exp_geom=far_ego_exp,
        )
        # Pruning branch MUST fire so materialize_slot is NOT called for far ego_expanded
        assert len(mat_calls) == 0

        # Also exercise the exact C++ OBB slot-distance pruning branch (d_cpp >= prune_ub)
        # when AABB distance is 0 (overlapping AABBs) for a 45-degree rotated OBB slot.
        rot_box = OrientedBox(StateSE2(pt0.x, pt0.y, math.pi / 4.0), 10.0, 1.0, 1.5)
        ag2_meta = ModifiedSceneObjectMetadata(0, "t2", 2, "ag_rot", "vehicle", AgentBehavior.DEFAULT)
        ag2_init = IDMInitialState(ag2_meta, TrackedObjectType.VEHICLE, rot_box, StateVector2D(5.0, 0.0), 10.0, None)
        ag2 = IDMAgent(0, ag2_init, [lane], IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 20.0)
        # Put ego 0.5m from rot_box along corridor, and ego_exp in the empty corner of rot_box's AABB (~2.5m away)
        ego_close = make_ego(pt0.x + 5.0, pt0.y, pt0.heading, 6.0, 0, vp)
        corner_ego_exp = shp_box(pt0.x - 3.6, pt0.y + 2.8, pt0.x - 2.8, pt0.y + 3.6)
        occ2 = STRTreeOccupancyMap({"ego": ego_close.car_footprint.geometry})
        occ2._fast_upsert_box("ag_rot", rot_box)
        mgr2 = IDMAgentManager({"ag_rot": ag2}, occ2, nmap, "DEFAULT")
        mat_calls.clear()
        mgr2._propagate_single_corridor(
            agent_token="ag_rot",
            agent=ag2,
            agent_behavior=AgentBehavior.DEFAULT,
            ego_state=ego_close,
            ego_spd=6.0,
            ego_ra_h=float(ego_close.rear_axle.heading),
            tspan=0.1,
            occ=occ2,
            cpp_mod=cpp,
            exact_mode=False,
            keep_ego_expanded=True,
            ego_exp_geom=corner_ego_exp,
        )
        assert len(mat_calls) == 0


def test_open_loop_cache_strong_ref_mode_isolation_exception_and_pickle(monkeypatch):
    """Minor 3 regression: _cached_open_loop avoids id() reuse, isolates math_mode, survives errors, and pickles."""
    import gc
    import pickle
    from types import SimpleNamespace

    from interplan.planning.simulation.observation.idm_modified_agents import IDMAgents

    vp = get_pacifica_parameters()
    calls: list[int] = []

    class _StubMgr:
        def __init__(self) -> None:
            self.fail_next = False

        def propagate_agents(self, *_args, **_kwargs) -> None:
            if self.fail_next:
                raise RuntimeError("boom")

        def get_active_agents(self, *_args, **_kwargs) -> DetectionsTracks:
            return DetectionsTracks(TrackedObjects([]))

    class _StubScenario:
        initial_ego_state = make_ego(0.0, 0.0, 0.0, 5.0, 0, vp)
        agents_modifier = None

        def get_traffic_light_status_at_iteration(self, _it: int):
            return []

    monkeypatch.setenv("NUPLAN_FAST", "1")
    obs = IDMAgents(
        target_velocity=10.0,
        min_gap_to_lead_agent=1.0,
        headway_time=1.5,
        accel_max=1.0,
        decel_max=2.0,
        open_loop_detections_types=["PEDESTRIAN"],
        scenario=_StubScenario(),  # type: ignore[arg-type]
        minimum_path_length=20.0,
        IDM_agents_behavior="DEFAULT",
    )
    mgr = _StubMgr()
    obs._idm_agent_manager = mgr  # type: ignore[assignment]
    obs._get_open_loop_track_objects = lambda it: (calls.append(it) or [])  # type: ignore[method-assign]

    it0 = SimulationIteration(TimePoint(0), 0)
    it1 = SimulationIteration(TimePoint(100_000), 1)
    ego_a = make_ego(1.0, 0.0, 0.0, 5.0, 100_000, vp)
    hist_a = SimpleNamespace(current_state=(ego_a, DetectionsTracks(TrackedObjects([]))))

    # 1. Normal hit on matching ego_state & mode
    with math_mode("algo_exact"):
        obs.update_observation(it0, it1, hist_a)  # type: ignore[arg-type]
        assert len(calls) == 1
        assert obs._cached_open_loop is not None
        assert obs._cached_open_loop[1] is ego_a
        _ = obs.get_observation()
        assert len(calls) == 1  # cache hit!
        assert obs._cached_open_loop is None

    # 2. Replacing ego_state with a new object (even after GC) MUST miss cache
    with math_mode("algo_exact"):
        obs.update_observation(it0, it1, hist_a)  # type: ignore[arg-type]
        assert len(calls) == 2
        obs.ego_state = make_ego(2.0, 0.0, 0.0, 5.0, 100_000, vp)
        gc.collect()
        _ = obs.get_observation()
        assert len(calls) == 3  # cache miss!

    # 3. Switching math_mode between update_observation and get_observation MUST miss cache
    with math_mode("algo_exact"):
        obs.update_observation(it0, it1, hist_a)  # type: ignore[arg-type]
        assert len(calls) == 4
    with math_mode("math_exact"):
        _ = obs.get_observation()
        assert len(calls) == 5  # cache miss across mode switch!

    # 4. Exception in propagate_agents MUST leave _cached_open_loop == None
    mgr.fail_next = True
    with math_mode("algo_exact"):
        with pytest.raises(RuntimeError, match="boom"):
            obs.update_observation(it0, it1, hist_a)  # type: ignore[arg-type]
        assert obs._cached_open_loop is None

    # 5. __getstate__ clears transient _cached_open_loop cleanly
    mgr.fail_next = False
    with math_mode("algo_exact"):
        obs.update_observation(it0, it1, hist_a)  # type: ignore[arg-type]
        assert obs._cached_open_loop is not None
        state = obs.__getstate__()
        assert state["_cached_open_loop"] is None
        obs._scenario = None  # type: ignore[assignment]
        obs._idm_agent_manager = None
        obs._get_open_loop_track_objects = None  # type: ignore[assignment]
        restored = pickle.loads(pickle.dumps(obs))
        assert restored._cached_open_loop is None



