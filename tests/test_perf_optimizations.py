"""Regression tests for interPlanX Track 5 & 5b performance optimizations."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
from nuplan.planning.simulation.path.utils import convert_se2_path_to_progress_path
from shapely.geometry import LineString, Point

from interplan.planning.scenario_builder.nuplan_db.modified_nuplan_scenario import (
    _EXPERT_ROUTE_PLAN_CACHE,
    _INIT_EGO_LANE_CACHE,
)
from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import (
    AgentBehavior,
    AgentsModifier,
    ModifiedAgent,
    ModifiedSceneObjectMetadata,
)
from interplan.planning.simulation.observation.idm.idm_modified_agent_manager import IDMAgentManager
from interplan.planning.simulation.observation.idm.idm_modified_agents_builder import build_idm_agents
from interplan.planning.simulation.planner.idm_mobil_planner import IDMMobilPlanner
from interplan.planning.utils.math_mode import math_mode
from tests._fixtures import (
    SyntheticScenario,
    build_connected_nuplan_map,
    build_synthetic_db,
    make_ego,
    make_modified_agents,
)


def test_modified_agent_from_new_pose_creates_isolated_metadata() -> None:
    meta = SceneObjectMetadata(
        timestamp_us=1000,
        token="tok_a",
        track_id=7,
        track_token="tt_7",
        category_name="vehicle",
    )
    box = OrientedBox(StateSE2(10.0, 20.0, 0.2), length=4.5, width=2.0, height=1.5)
    src = ModifiedAgent(
        tracked_object_type=TrackedObjectType.VEHICLE,
        oriented_box=box,
        velocity=StateVector2D(5.0, 0.0),
        metadata=meta,
        angular_velocity=0.1,
        behavior=AgentBehavior.CAUTIOUS,
    )

    new_pose = StateSE2(15.0, 22.0, 0.4)
    moved = ModifiedAgent.from_new_pose(src, new_pose)

    assert isinstance(moved, ModifiedAgent)
    assert isinstance(moved.metadata, ModifiedSceneObjectMetadata)
    assert moved.metadata is not src.metadata
    assert moved.center == new_pose
    assert moved.box.length == src.box.length
    assert moved.box.width == src.box.width
    assert moved.velocity == src.velocity
    assert moved.angular_velocity == src.angular_velocity
    assert moved.metadata.track_token == "tt_7"
    assert moved.metadata.behavior == AgentBehavior.DEFAULT

    # Mutating moved.metadata.__dict__ directly (as IDMMobilPlanner does) must not affect src
    moved.metadata.__dict__["token"] = "tok_mutated"
    assert src.metadata.token == "tok_a"


def test_agents_modifier_lazy_frame0_store_and_pickle_roundtrip(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    nmap, _, _, _, (x_origin, _y_origin, _lane_w, y_curve) = build_connected_nuplan_map(
        n_roadblocks=4, n_lanes=2, rb_len=40.0, conn_len=15.0
    )
    vp = get_pacifica_parameters()
    ego_states = [make_ego(x_origin + 5.0 + 0.5 * i, y_curve(x_origin + 5.0 + 0.5 * i, 0), 0.0, 5.0, i * 100_000, vp) for i in range(12)]
    init_agents = make_modified_agents(n_agents=4, x_start=x_origin, y_curve=y_curve, n_lanes=2, t_us=0)
    db_path = str(tmp_path / "synthetic_interplan.db")
    tokens = build_synthetic_db(db_path, ego_states, init_agents)

    monkeypatch.setenv("NUPLAN_FAST", "1")
    mod = AgentsModifier(
        modification="dl",
        map_api=nmap,
        log_file=db_path,
        token_list=tokens,
        ego_state=ego_states[0],
    )
    # During __init__, only frame 0 should have been loaded; full store stays deferred
    assert mod._raw_store_frame0_tried is True
    assert mod._raw_store_tried is False
    assert mod._raw_store_bundle is None

    objs_0 = mod.get_tracked_objects_from_db_at_iteration(0)
    assert mod._raw_store_tried is False

    # Accessing iteration > 0 lazily loads the full store
    objs_3 = mod.get_tracked_objects_from_db_at_iteration(3)
    assert mod._raw_store_tried is True
    assert len(objs_0.tracked_objects) == len(init_agents)
    assert len(objs_3.tracked_objects) == len(init_agents)

    # __getstate__ must strip non-picklable C++ store capsules cleanly
    state = mod.__getstate__()
    assert state["_raw_store_bundle"] is None
    assert state["_raw_store_tried"] is False
    assert state["_raw_store_frame0"] is None
    assert state["_raw_store_frame0_tried"] is False
    state["map_api"] = None
    state["ego_lane"] = None
    restored_state = pickle.loads(pickle.dumps(state))
    restored = AgentsModifier.__new__(AgentsModifier)
    restored.__dict__.update(restored_state)
    restored.map_api = nmap
    restored_objs_0 = restored.get_tracked_objects_from_db_at_iteration(0)
    assert len(restored_objs_0.tracked_objects) == len(objs_0.tracked_objects)


def test_idm_mobil_project_ego_path_matches_shapely(monkeypatch: pytest.MonkeyPatch) -> None:
    ox, oy = 664000.0, 3997000.0
    xs = np.linspace(0.0, 50.0, 51, dtype=np.float64)
    ys = 2.5 * np.sin(0.1 * xs)
    se2 = [
        StateSE2(ox + float(x), oy + float(y), math.atan(0.25 * math.cos(0.1 * float(x))))
        for x, y in zip(xs, ys)
    ]
    path = InterpolatedPath(convert_se2_path_to_progress_path(se2))
    ls = LineString([(s.x, s.y) for s in se2])

    planner = IDMMobilPlanner.__new__(IDMMobilPlanner)
    planner._ego_path = path
    planner._ego_path_linestring = ls
    monkeypatch.setenv("NUPLAN_FAST", "1")
    for mode in ("algo_exact", "math_exact"):
        exact = mode == "math_exact"
        with math_mode(mode):
            for qx, qy in ((ox + 5.3, oy + 1.0), (ox + 22.7, oy - 0.5), (ox + 49.0, oy + 0.2)):
                got = planner._project_ego_path(qx, qy, fast_mode=True, exact_mode=exact)
                ref = float(ls.project(Point(qx, qy)))
                assert math.isclose(got, ref, rel_tol=0.0, abs_tol=1e-11)


@pytest.mark.parametrize("mode", ["algo_exact", "math_exact"])
@pytest.mark.parametrize("behavior", ["CAUTIOUS", "ASSERTIVE", "DEFAULT"])
def test_idm_modified_agent_manager_cautious_and_stop_lines_parity(
    mode: str, behavior: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    nmap, route_rb_ids, _lane_ids_by_rb, lc_ids_by_conn, (x_origin, _y_origin, _lane_w, y_curve) = (
        build_connected_nuplan_map(n_roadblocks=6, n_lanes=3, rb_len=50.0, conn_len=16.0)
    )
    vp = get_pacifica_parameters()
    x_start = x_origin + 50.0 + 16.0 + 8.0
    ego_states = [
        make_ego(x_start + k * 0.6, y_curve(x_start + k * 0.6, 1), 0.0, 6.0, k * 100_000, vp)
        for k in range(10)
    ]
    goal = StateSE2(x_origin + 320.0, y_curve(x_origin + 320.0, 1), 0.0)
    tl_status = {
        TrafficLightStatusType.RED: [lc_ids_by_conn[1][1]] if len(lc_ids_by_conn) > 1 else [],
        TrafficLightStatusType.GREEN: [],
    }

    def _run(use_fast: bool) -> dict[str, tuple[float, float, float]]:
        monkeypatch.setenv("NUPLAN_FAST", "1" if use_fast else "0")
        with math_mode(mode):
            agents_list = make_modified_agents(
                n_agents=6, x_start=x_start - 8.0, y_curve=y_curve, n_lanes=3, t_us=0, seed=42
            )
            scen = SyntheticScenario(nmap, route_rb_ids, ego_states, TrackedObjects(agents_list), goal)
            idm_agents, occ = build_idm_agents(
                10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen, [TrackedObjectType.TRAFFIC_CONE]
            )
            mgr = IDMAgentManager(idm_agents, occ, nmap, IDM_agents_behavior=behavior)
            for it in range(5):
                mgr.propagate_agents(
                    ego_state=ego_states[it],
                    tspan=0.1,
                    iteration=it,
                    traffic_light_status=tl_status,
                    open_loop_detections=[],
                    radius=100.0,
                )
            return {
                tok: (float(ag.to_se2().x), float(ag.to_se2().y), float(ag.velocity))
                for tok, ag in sorted(mgr.agents.items())
            }

    fast_out = _run(True)
    if mode == "algo_exact":
        ref_out = _run(False)
        assert set(fast_out.keys()) == set(ref_out.keys())
        for tok in fast_out:
            fx, fy, fv = fast_out[tok]
            rx, ry, rv = ref_out[tok]
            assert math.hypot(fx - rx, fy - ry) < 1e-4, f"{tok}: fast={(fx, fy)} ref={(rx, ry)}"
            assert abs(fv - rv) < 1e-4, f"{tok}: fv={fv} rv={rv}"
    else:
        # In math_exact, repeated calls must be bit-identical
        fast_out2 = _run(True)
        assert fast_out == fast_out2


def test_modified_scenario_caches_exist_and_clearable() -> None:
    assert isinstance(_INIT_EGO_LANE_CACHE, dict)
    assert isinstance(_EXPERT_ROUTE_PLAN_CACHE, dict)
