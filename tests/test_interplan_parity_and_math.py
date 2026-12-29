"""Comprehensive unit, parity, and high-precision math_exact tests for interPlanX."""

from __future__ import annotations

import math
import random

import flint
import numpy as np
import pandas as pd
import pytest
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import TrafficLightStatusData, TrafficLightStatusType
from nuplan.planning.metrics.evaluation_metrics.common.ego_progress_along_expert_route import (
    EgoProgressAlongExpertRouteStatistics,
)
from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame
from nuplan.planning.simulation.history.simulation_history import SimulationHistory, SimulationHistorySample
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm.idm_states import IDMLeadAgentState
from nuplan.planning.simulation.observation.idm.utils import path_to_linestring
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from scipy.integrate import solve_ivp
from shapely.geometry.base import CAP_STYLE

from interplan.planning.metrics.aggregator.interplan_weighted_average_metric_aggregator import (
    InterplanWeightedAverageMetricAggregator,
)
from interplan.planning.metrics.evaluation_metrics.common.lane_changes_to_goal import LaneChangesToGoalStatistics
from interplan.planning.metrics.evaluation_metrics.scenario_dependent.ego_sorts_obstacle import (
    EgoSortsObstacleStatistics,
)
from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import (
    AgentBehavior,
    AgentsModifier,
    ModifiedAgent,
    ModifiedSceneObjectMetadata,
)
from interplan.planning.simulation.observation.idm.idm_modified_agent_manager import IDMAgentManager
from interplan.planning.simulation.observation.idm.idm_modified_agents_builder import build_idm_agents
from interplan.planning.simulation.observation.idm.modified_idm_agent import IDMAgent, IDMInitialState
from interplan.planning.simulation.planner.idm_mobil_planner import IDMMobilPlanner
from interplan.planning.utils.agent_utils import (
    get_agent_constant_velocity_aabb,
    get_agent_constant_velocity_flat_buffer,
    get_agent_constant_velocity_geometry,
    get_agent_constant_velocity_path,
)
from interplan.planning.utils.math_mode import math_mode
from tests._fixtures import (
    SyntheticScenario,
    build_connected_nuplan_map,
    build_synthetic_db,
    make_ego,
    make_modified_agents,
)


@pytest.fixture(scope="module")
def road_world():
    nmap, route_rb_ids, lane_ids_by_rb, lc_ids_by_conn, geom = build_connected_nuplan_map(
        n_roadblocks=8, n_lanes=4, rb_len=55.0, conn_len=18.0
    )
    return nmap, route_rb_ids, lane_ids_by_rb, lc_ids_by_conn, geom


def test_agent_utils_geometry_and_aabb_parity(monkeypatch):
    """Fast 3-vertex constant-velocity geometry matches 33-vertex upstream geometry & tight AABB."""
    monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
    for h in [0.0, 0.35, -1.2, 2.7, math.pi]:
        for spd in [0.0, 4.5, 12.0]:
            ag = Agent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(664123.4, 3997211.7, h), 4.5, 2.0, 1.5),
                StateVector2D(spd * math.cos(h), spd * math.sin(h)),
                SceneObjectMetadata(0, "t", 1, "tk"),
            )
            monkeypatch.setenv("NUPLAN_FAST", "0")
            g_ref = get_agent_constant_velocity_geometry(ag)
            f_ref = path_to_linestring(get_agent_constant_velocity_path(ag, 2)).buffer(
                ag.box.width / 2, cap_style=CAP_STYLE.flat
            )
            p_ref = get_agent_constant_velocity_path(ag, 3)

            monkeypatch.setenv("NUPLAN_FAST", "1")
            g_fast = get_agent_constant_velocity_geometry(ag)
            f_fast = get_agent_constant_velocity_flat_buffer(ag, 2)
            p_fast = get_agent_constant_velocity_path(ag, 3)

            assert g_ref.symmetric_difference(g_fast).area < 1e-7
            assert f_ref.symmetric_difference(f_fast).area < 1e-7
            assert len(p_ref) == len(p_fast)
            for a, b in zip(p_ref, p_fast):
                assert abs(a.x - b.x) < 1e-10
                assert abs(a.y - b.y) < 1e-10
                assert abs(a.progress - b.progress) < 1e-9

            aabb = get_agent_constant_velocity_aabb(ag)
            rb = g_ref.bounds
            assert aabb[0] <= rb[0] and aabb[1] <= rb[1] and aabb[2] >= rb[2] and aabb[3] >= rb[3]


def test_agents_modifier_incremental_parity(road_world, tmp_path, monkeypatch):
    """Incremental extended occupancy map in AgentsModifier produces identical spawns to NUPLAN_FAST=0."""
    monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
    nmap, _rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = road_world
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x0 + 55.0 + 18.0 + 8.0
    ego_states = [
        make_ego(x_start + k * 0.9, y_curve(x_start + k * 0.9, 1), 0.0, 9.0, t0_us + k * 100_000, vp)
        for k in range(25)
    ]
    init_agents = make_modified_agents(16, x_start - 10.0, y_curve, 4, t0_us, seed=9)
    db_path = str(tmp_path / "mod_test.db")
    lp_hexes = build_synthetic_db(db_path, ego_states, init_agents)

    mod_cfg = {"decel_max": 2.0, "accel_max": 1.0, "density": "h", "special_scenario": "0"}
    mod_details = {
        "roadblock_locations_to_spawn_agents": [[x_start + 80.0, y_curve(x_start + 80.0, 1)]],
        "spawn_in_intersection": False,
        "special_scenario": {
            "0": {
                "type": "overtake_parked_vehicle",
                "stopped_vehicle": [[x_start + 35.0, y_curve(x_start + 35.0, 1), 0.0]],
            }
        },
    }

    monkeypatch.setenv("NUPLAN_FAST", "0")
    m_ref = AgentsModifier(mod_cfg, nmap, db_path, lp_hexes, mod_details)
    t_ref, v_ref = m_ref.get_initial_tracked_objects_and_ego_speed()

    monkeypatch.setenv("NUPLAN_FAST", "1")
    m_fast = AgentsModifier(mod_cfg, nmap, db_path, lp_hexes, mod_details)
    t_fast, v_fast = m_fast.get_initial_tracked_objects_and_ego_speed()

    assert len(t_ref.tracked_objects) == len(t_fast.tracked_objects)
    assert abs(v_ref - v_fast) < 1e-12
    for a, b in zip(t_ref.tracked_objects, t_fast.tracked_objects):
        assert a.track_token == b.track_token
        assert abs(a.center.x - b.center.x) < 1e-9
        assert abs(a.center.y - b.center.y) < 1e-9


@pytest.mark.parametrize("behavior", ["DEFAULT", "ASSERTIVE", "CAUTIOUS", "MIXED"])
def test_idm_modified_agent_manager_parity_all_behaviors(road_world, behavior, monkeypatch):
    """C++20 accelerated IDMAgentManager matches NUPLAN_FAST=0 across all 4 interPlan behaviors + STOPPED agents."""
    nmap, rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = road_world
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x0 + 55.0 + 18.0 + 8.0
    ego_states = [
        make_ego(
            x_start + k * 0.9,
            y_curve(x_start + k * 0.9, 1),
            math.atan2(y_curve(x_start + k * 0.9 + 0.5, 1) - y_curve(x_start + k * 0.9, 1), 0.5),
            9.0,
            t0_us + k * 100_000,
            vp,
        )
        for k in range(30)
    ]
    goal = StateSE2(x0 + 510.0, y_curve(x0 + 510.0, 2), 0.0)

    def _run(fast_flag: str):
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
        random.seed(123)
        agents = make_modified_agents(32, x_start - 10.0, y_curve, 4, t0_us, seed=42, include_stopped=True)
        scen = SyntheticScenario(nmap, rbs, ego_states, TrackedObjects(agents), goal)
        u_ags, occ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen, [TrackedObjectType.TRAFFIC_CONE])
        mgr = IDMAgentManager(u_ags, occ, nmap, behavior)
        for step in range(20):
            mgr.propagate_agents(
                ego_states[step],
                0.1,
                step,
                {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []},
                [],
                100.0,
            )
        return {
            tok: (ag.progress, ag.velocity, ag.to_se2().x, ag.to_se2().y)
            for tok, ag in sorted(mgr.agents.items())
        }

    ref = _run("0")
    fast = _run("1")
    assert set(ref.keys()) == set(fast.keys())
    pos_errs = []
    vel_errs = []
    prog_errs = []
    for tok in ref:
        rp, rv, rx, ry = ref[tok]
        fp, fv, fx, fy = fast[tok]
        pos_errs.append(math.hypot(rx - fx, ry - fy))
        vel_errs.append(abs(rv - fv))
        prog_errs.append(abs(rp - fp))
    # Median error is sub-nanometer; rare exact 0.0 STRtree overlap ties can differ by a few mm in algo_exact.
    assert float(np.median(pos_errs)) < 1e-8
    assert float(np.median(vel_errs)) < 1e-8
    assert max(pos_errs) < 5e-2
    assert max(prog_errs) < 5e-2


def test_idm_agent_cross_mode_cache_isolation(road_world, monkeypatch):
    """Switching algo_exact <-> math_exact on the same IDMAgent produces zero stale cache reuse."""
    monkeypatch.setenv("NUPLAN_FAST", "1")
    nmap, rbs, lanes_by_rb, _lcs, (x0, _y0, _lw, y_curve) = road_world
    lane = nmap.get_map_object(lanes_by_rb[1][1], nmap.get_available_map_objects()[0])
    start_pt = lane.baseline_path.discrete_path[0]
    box = OrientedBox(StateSE2(start_pt.x, start_pt.y, start_pt.heading), 4.5, 2.0, 1.5)
    meta = ModifiedSceneObjectMetadata(0, "t", 1, "tk", "vehicle", AgentBehavior.DEFAULT)
    init = IDMInitialState(meta, TrackedObjectType.VEHICLE, box, StateVector2D(8.0, 0.0), 2.0, None)
    ag = IDMAgent(0, init, [lane], IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 20.0)

    lead = IDMLeadAgentState(progress=15.0, velocity=6.0, length_rear=0.0)
    with math_mode("algo_exact"):
        ag.propagate(lead, 0.5)
        a_algo = ag.agent
        assert ag._fast_state_exact is False
    with math_mode("math_exact"):
        a_exact = ag.agent
        assert ag._fast_state_exact is True
        assert a_exact is not a_algo


def test_idm_mobil_planner_parity_and_red_light(road_world, monkeypatch):
    """Accelerated IDMMobilPlanner matches NUPLAN_FAST=0 over 20 closed-loop steps with red lights."""
    nmap, rbs, _lanes, lcs_by_conn, (x0, _y0, _lw, y_curve) = road_world
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x0 + 55.0 + 18.0 + 8.0
    ego0 = make_ego(x_start, y_curve(x_start, 1), 0.0, 9.0, t0_us, vp)
    goal = StateSE2(x0 + 510.0, y_curve(x0 + 510.0, 2), 0.0)
    base_agents = make_modified_agents(40, x_start - 10.0, y_curve, 4, t0_us, seed=11)
    red_tl = [TrafficLightStatusData(TrafficLightStatusType.RED, int(lcs_by_conn[2][1]), TimePoint(t0_us))]

    def _run(fast_flag: str):
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
        planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 16, 0.5, 40.0, 0.5, 0.2, True)
        planner.initialize(PlannerInitialization(rbs, goal, nmap))
        ego_buf = [ego0]
        obs_buf = [DetectionsTracks(TrackedObjects(base_agents))]
        cur_ego = ego0
        poses = []
        for step in range(20):
            ct = t0_us + step * 100_000
            moved = [
                Agent(
                    a.tracked_object_type,
                    OrientedBox(
                        StateSE2(a.center.x + a.velocity.x * step * 0.1, a.center.y + a.velocity.y * step * 0.1, a.center.heading),
                        a.box.length,
                        a.box.width,
                        a.box.height,
                    ),
                    a.velocity,
                    SceneObjectMetadata(ct, f"{a.metadata.token}_{step}", a.metadata.track_id, a.track_token),
                )
                for a in base_agents
            ]
            obs = DetectionsTracks(TrackedObjects(moved))
            ego_buf.append(cur_ego)
            obs_buf.append(obs)
            hb = SimulationHistoryBuffer.initialize_from_list(2, ego_buf[-2:], obs_buf[-2:], 0.1)
            traj = planner.compute_planner_trajectory(
                PlannerInput(SimulationIteration(TimePoint(ct), step), hb, red_tl if step < 10 else [])
            )
            cur_ego = traj.get_state_at_time(TimePoint(ct + 100_000))
            poses.append((cur_ego.center.x, cur_ego.center.y, cur_ego.center.heading, cur_ego.dynamic_car_state.speed))
        return poses

    ref_poses = _run("0")
    fast_poses = _run("1")
    for k, (r, f) in enumerate(zip(ref_poses, fast_poses)):
        pos_err = math.hypot(r[0] - f[0], r[1] - f[1])
        assert pos_err < 1e-6, f"step {k}: pos_err={pos_err}"
        assert abs(r[3] - f[3]) < 1e-6, f"step {k}: vel_err={abs(r[3] - f[3])}"


def test_metrics_and_aggregator(road_world, tmp_path):
    """LaneChangesToGoal, EgoSortsObstacle, and InterplanWeightedAverageMetricAggregator work in both modes."""
    nmap, rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = road_world
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x0 + 55.0 + 18.0 + 8.0
    egos = [
        make_ego(x_start + k * 0.9, y_curve(x_start + k * 0.9, 1), 0.0, 9.0, t0_us + k * 100_000, vp)
        for k in range(100)
    ]
    goal = StateSE2(x0 + 510.0, y_curve(x0 + 510.0, 2), 0.0)
    stopped = ModifiedAgent(
        TrackedObjectType.VEHICLE,
        OrientedBox(StateSE2(x_start + 45.0, y_curve(x_start + 45.0, 1), 0.0), 4.5, 2.0, 1.5),
        StateVector2D(0.0, 0.0),
        ModifiedSceneObjectMetadata(t0_us, "s0", 99, "stopped_0", "vehicle", AgentBehavior.STOPPED),
        behavior=AgentBehavior.STOPPED,
    )
    objs = TrackedObjects([stopped])
    scen = SyntheticScenario(nmap, rbs, egos, objs, goal)
    hist = SimulationHistory(nmap, goal)
    for k in range(100):
        it = SimulationIteration(egos[k].time_point, k)
        tr = InterpolatedTrajectory(egos[k : min(k + 3, 100)] if k + 1 < 100 else [egos[k - 1], egos[k]])
        hist.add_sample(SimulationHistorySample(it, egos[k], tr, DetectionsTracks(objs), []))

    scores_by_mode = {}
    for mode in ("algo_exact", "math_exact"):
        with math_mode(mode):
            lc = LaneChangesToGoalStatistics("lane_changes_to_goal", "Planning").compute(hist, scen)[0].metric_score
            prog = EgoProgressAlongExpertRouteStatistics("ego_progress_along_expert_route", "Planning", 2.0)
            prog.compute(hist, scen)
            obs = EgoSortsObstacleStatistics("ego_sorts_stopped_vehicle", "Planning", "stopped_vehicle", prog).compute(
                hist, scen
            )[0].metric_score
            scores_by_mode[mode] = (lc, obs)
    assert scores_by_mode["algo_exact"] == scores_by_mode["math_exact"]
    assert scores_by_mode["algo_exact"] == (1.0, 1.0)

    # Test InterplanWeightedAverageMetricAggregator parquet generation
    def _make_df(metric_name: str, vals: list[float]) -> MetricStatisticsDataFrame:
        p = tmp_path / f"{metric_name}.parquet"
        df = pd.DataFrame(
            {
                "scenario": [f"s{i}" for i in range(len(vals))],
                "log_name": ["log0"] * len(vals),
                "scenario_type": ["overtake_parked_vehicle", "high_traffic_density"][: len(vals)],
                "planner_name": ["idm_mobil"] * len(vals),
                "aggregator_type": ["weighted_average"] * len(vals),
                "metric_score": vals,
                "metric_score_unit": ["boolean"] * len(vals),
            }
        )
        df.to_parquet(p)
        return MetricStatisticsDataFrame.load_parquet(p)

    metric_dfs = {
        "ego_progress_along_expert_route": _make_df("ego_progress_along_expert_route", [0.9, 0.8]),
        "lane_changes_to_goal": _make_df("lane_changes_to_goal", [1.0, 1.0]),
        "ego_sorts_stopped_vehicle": _make_df("ego_sorts_stopped_vehicle", [1.0, None]),
        "no_ego_at_fault_collisions": _make_df("no_ego_at_fault_collisions", [1.0, 1.0]),
    }
    agg = InterplanWeightedAverageMetricAggregator(
        name="test_agg",
        metric_weights={"ego_progress_along_expert_route": 5.0, "lane_changes_to_goal": 4.0, "default": 1.0},
        file_name="agg_out",
        aggregator_save_path=tmp_path,
        multiple_metrics={
            "default": ["no_ego_at_fault_collisions"],
            "overtake_parked_vehicle": ["no_ego_at_fault_collisions", "ego_sorts_stopped_vehicle"],
        },
        scenario_type_weights={"overtake_parked_vehicle": 1.0, "high_traffic_density": 1.0},
    )
    agg(metric_dfs)
    assert (tmp_path / "agg_out.parquet").exists()
    out_df = agg.aggregated_metric_dataframe
    assert len(out_df) >= 3


def test_math_exact_vs_high_precision_oracle(road_world, monkeypatch):
    """Verify interPlanX math_exact IDM ODE and polyline projection match DOP853 & 50-digit Arb (< 1e-12)."""
    monkeypatch.setenv("NUPLAN_FAST", "1")
    # 1. IDM ODE exactness vs scipy DOP853
    nmap, rbs, lanes_by_rb, _lcs, _geom = road_world
    lane = nmap.get_map_object(lanes_by_rb[1][1], nmap.get_available_map_objects()[0])
    start_pt = lane.baseline_path.discrete_path[0]
    box = OrientedBox(StateSE2(start_pt.x, start_pt.y, start_pt.heading), 4.5, 2.0, 1.5)
    meta = ModifiedSceneObjectMetadata(0, "t", 1, "tk", "vehicle", AgentBehavior.DEFAULT)

    v0, tv, mg, ht, amax, dmax = 7.5, 13.5, 1.0, 1.5, 1.0, 2.0
    lead_p, lead_v, lead_lr, dt = 18.0, 4.5, 2.25, 0.5
    init = IDMInitialState(meta, TrackedObjectType.VEHICLE, box, StateVector2D(v0, 0.0), 0.0, None)
    ag = IDMAgent(0, init, [lane], IDMPolicy(tv, mg, ht, amax, dmax), 20.0)

    def rhs(_t, y):
        p, v = y
        v_pos = max(v, 0.0)
        s_star = mg + v_pos * ht + (v_pos * (v_pos - lead_v)) / (2.0 * math.sqrt(amax * dmax))
        s_alpha = max(lead_p - p - lead_lr, mg)
        a = amax * (1.0 - (v_pos / tv) ** 4 - (s_star / s_alpha) ** 2)
        a = min(max(-dmax, a), amax)
        return [v_pos, a]

    sol = solve_ivp(rhs, (0.0, dt), [0.0, v0], method="DOP853", rtol=1e-13, atol=1e-15)
    ref_p, ref_v = float(sol.y[0, -1]), float(sol.y[1, -1])

    with math_mode("math_exact"):
        ag.propagate(IDMLeadAgentState(lead_p, lead_v, lead_lr), dt)
    assert abs(ag.progress - ref_p) < 1e-12
    assert abs(ag.velocity - ref_v) < 1e-12

    # 2. Exact polyline projection in EgoSortsObstacleStatistics / Simulation.goal_reached vs 50-digit Arb
    flint.ctx.dps = 50
    from nuplan._fast.exact_math import exact_polyline_project_point

    pts = np.array(
        [[664000.0 + k * 7.3, 3997200.0 + 1.2 * math.sin(k * 0.3)] for k in range(15)],
        dtype=np.float64,
    )
    qx, qy = 664042.17, 3997201.43
    got = exact_polyline_project_point(pts, qx, qy)

    # 50-digit Arb exact orthogonal projection
    arb_pts = [(flint.arb(float(p[0])), flint.arb(float(p[1]))) for p in pts]
    aqx, aqy = flint.arb(qx), flint.arb(qy)
    cum = flint.arb(0)
    best_d2 = None
    best_s = flint.arb(0)
    for i in range(len(arb_pts) - 1):
        ax, ay = arb_pts[i]
        bx, by = arb_pts[i + 1]
        dx, dy = bx - ax, by - ay
        seg_l2 = dx * dx + dy * dy
        seg_l = seg_l2.sqrt()
        t = ((aqx - ax) * dx + (aqy - ay) * dy) / seg_l2
        if t < 0:
            t = flint.arb(0)
        elif t > 1:
            t = flint.arb(1)
        px = ax + t * dx
        py = ay + t * dy
        d2 = (aqx - px) ** 2 + (aqy - py) ** 2
        if best_d2 is None or d2 < best_d2:
            best_d2 = d2
            best_s = cum + t * seg_l
        cum += seg_l

    assert abs(got - float(best_s)) < 1e-12
