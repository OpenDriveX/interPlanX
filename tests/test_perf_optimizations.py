"""Regression tests for interPlanX Track 5 & 5b performance optimizations."""

from __future__ import annotations

import gc
import math
import pickle
import sqlite3
import weakref

import numpy as np
import pytest
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioExtractionInfo
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
from nuplan.planning.simulation.path.utils import convert_se2_path_to_progress_path
from shapely.geometry import LineString, Point
from shapely.geometry import box as shapely_box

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
from interplan.planning.scenario_builder.scenario_utils import ModificationsSerializableDictionary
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


def test_modified_scenario_caches_weakref_no_leak_and_no_nonweakref_crash(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(_INIT_EGO_LANE_CACHE, weakref.WeakKeyDictionary)
    assert isinstance(_EXPERT_ROUTE_PLAN_CACHE, weakref.WeakKeyDictionary)

    # Non-weakrefable map_api must cleanly skip caching without TypeError
    class _NoWeakrefMap:
        __slots__ = ("val",)

        def __init__(self) -> None:
            self.val = 1

    assert _get_map_subcache(_INIT_EGO_LANE_CACHE, _NoWeakrefMap()) is None

    # Major-1 + Minor-1: verify map_api is NOT leaked in caches and EgoState is isolated across hits
    vp = get_pacifica_parameters()
    nmap, route_rb_ids, _, _, (x_origin, _y_origin, _lane_w, y_curve) = build_connected_nuplan_map(
        n_roadblocks=6, n_lanes=2, rb_len=40.0, conn_len=15.0
    )
    ego_states = [
        make_ego(
            x_origin + 5.0 + 1.5 * i,
            y_curve(x_origin + 5.0 + 1.5 * i, 0),
            0.0,
            15.0,
            i * 100_000,
            vp,
        )
        for i in range(20)
    ]
    init_agents = make_modified_agents(n_agents=4, x_start=x_origin, y_curve=y_curve, n_lanes=2, t_us=0)
    db_path = str(tmp_path / "weakref_cache.db")
    tokens = build_synthetic_db(db_path, ego_states, init_agents)
    # Add lidar & scene tables required by NuPlanScenario._lidarpc_tokens and get_route_roadblock_ids
    conn = sqlite3.connect(db_path)
    try:
        lidar_tok = bytes([0xAA] * 16)
        scene_tok = bytes([0xBB] * 16)
        conn.executescript(
            """
            CREATE TABLE lidar (token BLOB PRIMARY KEY, channel TEXT);
            CREATE TABLE scene (token BLOB PRIMARY KEY, roadblock_ids TEXT);
            """
        )
        conn.execute("INSERT INTO lidar VALUES (?, 'MergedPointCloud')", (lidar_tok,))
        conn.execute("INSERT INTO scene VALUES (?, ?)", (scene_tok, " ".join(route_rb_ids)))
        conn.execute("UPDATE lidar_pc SET lidar_token = ?, scene_token = ?", (lidar_tok, scene_tok))
        conn.commit()
    finally:
        conn.close()

    map_holder = [nmap]
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setattr(
        "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario.get_maps_api",
        lambda *a, **kw: map_holder[0],
    )

    _INIT_EGO_LANE_CACHE.clear()
    _EXPERT_ROUTE_PLAN_CACHE.clear()

    def _build_scen(offset: float = 0.0, subsample: float = 1.0, mod_str: str = "dl") -> ModifiedNuPlanScenario:
        return ModifiedNuPlanScenario(
            data_root=str(tmp_path),
            log_file_load_path=db_path,
            initial_lidar_token=tokens[0],
            initial_lidar_timestamp=0,
            scenario_type="test_type",
            map_root=str(tmp_path),
            map_version="v1",
            map_name="synthetic",
            scenario_extraction_info=ScenarioExtractionInfo(
                scenario_name="s",
                scenario_duration=1.5,
                extraction_offset=offset,
                subsample_ratio=subsample,
            ),
            ego_vehicle_parameters=vp,
            modification=ModificationsSerializableDictionary({"density": "l"} if mod_str == "dl" else {}),
        )

    s1 = _build_scen(offset=0.0, subsample=1.0, mod_str="dl")
    s2 = _build_scen(offset=0.0, subsample=1.0, mod_str="dl")
    assert nmap in _INIT_EGO_LANE_CACHE
    assert nmap in _EXPERT_ROUTE_PLAN_CACHE

    # Minor-1: mutating s1's ego_state must not affect s2 or future cache hits
    assert s1.agents_modifier is not None and s2.agents_modifier is not None
    assert s1.agents_modifier.ego_state is not s2.agents_modifier.ego_state
    orig_sa = s2.agents_modifier.ego_state._tire_steering_angle
    s1.agents_modifier.ego_state._tire_steering_angle = 123.456
    s3 = _build_scen(offset=0.0, subsample=1.0, mod_str="dl")
    assert s3.agents_modifier is not None
    assert s3.agents_modifier.ego_state._tire_steering_angle == orig_sa

    # Major-2: different extraction_offset and subsample_ratio must produce distinct route cache entries
    s_off = _build_scen(offset=0.5, subsample=1.0, mod_str="dl")
    s_sub = _build_scen(offset=0.0, subsample=0.5, mod_str="dl")
    assert s_off._lidarpc_tokens[0] != s1._lidarpc_tokens[0]
    assert len(s_sub._lidarpc_tokens) < len(s1._lidarpc_tokens)
    assert len(_EXPERT_ROUTE_PLAN_CACHE[nmap]) == 3

    # Verify Major-1: caches hold ZERO strong refs to map_api, so GC reclaims nmap and purges both caches
    ref_map = weakref.ref(nmap)
    monkeypatch.undo()
    del s1, s2, s3, s_off, s_sub
    map_holder.clear()
    del nmap
    gc.collect()
    assert ref_map() is None
    assert len(_INIT_EGO_LANE_CACHE) == 0
    assert len(_EXPERT_ROUTE_PLAN_CACHE) == 0


def test_resolve_ego_expanded_tie_algo_preserves_order_seq_after_swap_pop() -> None:
    """Major-3: swap-pop in FastOccupancyIndex.remove() must not alter STRTreeOccupancyMap tie-break order."""
    # Construct occupancy map with insertion order: ego -> victim -> self -> tie_peer
    ego_geom = shapely_box(0.0, -1.0, 4.0, 1.0)
    ego_exp_geom = shapely_box(4.0, -1.0, 12.0, 1.0)
    victim_geom = shapely_box(50.0, 50.0, 54.0, 52.0)
    self_geom = shapely_box(6.0, -1.0, 10.0, 1.0)
    # tie_peer ALSO overlaps self_geom (distance 0.0, exact tie with ego_expanded!)
    tie_peer_geom = shapely_box(6.5, -1.0, 10.5, 1.0)

    occ = STRTreeOccupancyMap(
        {
            "ego": ego_geom,
            "victim": victim_geom,
            "agent_self": self_geom,
            "tie_peer": tie_peer_geom,
        }
    )
    # Remove 'victim' -> swap-pops 'tie_peer' into slot 1 (BEFORE 'agent_self' in fidx.ids),
    # while original insertion order has 'ego' (order 0) -> 'ego_expanded' BEFORE 'tie_peer' (order 3).
    occ._get_fast_index()
    occ.remove(["victim"])
    assert occ._fast_index is not None
    assert occ._fast_index.ids.index("tie_peer") < occ._fast_index.ids.index("agent_self")

    class _StubAgent:
        @staticmethod
        def _fast_get_path_to_go_buffer():
            return shapely_box(5.0, -2.0, 15.0, 2.0)

    agent = _StubAgent()

    # Reference vanilla order: ego, ego_expanded, agent_self, tie_peer
    ref_occ = STRTreeOccupancyMap(
        {
            "ego": ego_geom,
            "ego_expanded": ego_exp_geom,
            "agent_self": self_geom,
            "tie_peer": tie_peer_geom,
        }
    )
    ref_tree, ref_idx = ref_occ._build_strtree("agent_self")
    ref_nearest_geom = ref_tree.geometries.take(ref_tree.nearest(self_geom))
    ref_id = ref_idx[id(ref_nearest_geom)]

    got = IDMAgentManager._resolve_ego_expanded_tie_algo(occ, "agent_self", agent, ego_exp_geom)
    assert got is not None
    assert got[0] == ref_id == "ego_expanded"


def test_idm_mobil_project_ego_path_nonfinite_and_degenerate_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Minor-3: NaN/Inf points and degenerate 1-point paths fall back cleanly to Shapely parity."""
    se2 = [StateSE2(10.0 + i * 2.0, 0.0, 0.0) for i in range(5)]
    path = InterpolatedPath(convert_se2_path_to_progress_path(se2))
    ls = LineString([(s.x, s.y) for s in se2])

    planner = IDMMobilPlanner.__new__(IDMMobilPlanner)
    planner._ego_path = path
    planner._ego_path_linestring = ls
    monkeypatch.setenv("NUPLAN_FAST", "1")

    for mode in ("algo_exact", "math_exact"):
        exact = mode == "math_exact"
        with math_mode(mode):
            for qx, qy in ((float("nan"), 0.0), (0.0, float("nan")), (float("inf"), 0.0), (float("-inf"), 0.0)):
                try:
                    ref = float(ls.project(Point(qx, qy)))
                except Exception as ref_exc:
                    with pytest.raises(type(ref_exc)):
                        planner._project_ego_path(qx, qy, fast_mode=True, exact_mode=exact)
                else:
                    got = planner._project_ego_path(qx, qy, fast_mode=True, exact_mode=exact)
                    if math.isnan(ref):
                        assert math.isnan(got)
                    else:
                        assert got == ref

            # Degenerate 1-point, 0-point, and non-finite _xy_arr fall back to GEOS parity
            for bad_xy, bad_ls in (
                (np.array([[10.0, 0.0]], dtype=np.float64), ls),
                (np.empty((0, 2), dtype=np.float64), LineString()),
                (np.array([[0.0, 0.0], [float("nan"), 0.0], [10.0, 0.0]], dtype=np.float64), LineString([(0.0, 0.0), (float("nan"), 0.0), (10.0, 0.0)])),
                (np.array([[0.0, 0.0], [float("inf"), 0.0], [10.0, 0.0]], dtype=np.float64), LineString([(0.0, 0.0), (float("inf"), 0.0), (10.0, 0.0)])),
            ):
                bad_path = InterpolatedPath.__new__(InterpolatedPath)
                bad_path._fast_enabled = True
                bad_path._xy_arr = bad_xy
                planner._ego_path = bad_path
                planner._ego_path_linestring = bad_ls
                try:
                    ref_bad = float(bad_ls.project(Point(12.0, 0.0)))
                except Exception as ref_exc:
                    with pytest.raises(type(ref_exc)):
                        planner._project_ego_path(12.0, 0.0, fast_mode=True, exact_mode=exact)
                else:
                    got_bad = planner._project_ego_path(12.0, 0.0, fast_mode=True, exact_mode=exact)
                    if math.isnan(ref_bad):
                        assert math.isnan(got_bad)
                    else:
                        assert math.isclose(got_bad, ref_bad, abs_tol=1e-12)
            planner._ego_path = path
            planner._ego_path_linestring = ls


def test_agent_utils_constant_velocity_path_zero_ulp_and_obb_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast constant-velocity path is 0-ULP bit-exact vs NUPLAN_FAST=0, and OBB fast paths match GEOS buffer."""
    from nuplan.common.actor_state.agent import Agent

    from interplan.planning.utils.agent_utils import (
        get_agent_constant_velocity_flat_buffer,
        get_agent_constant_velocity_geometry,
        get_agent_constant_velocity_path,
    )

    for h in (0.0, 0.35, -1.2, 2.7, math.pi):
        for vx, vy in ((0.0, 0.0), (4.5, 0.0), (12.0, 0.0), (-3.0, 0.0), (5.0, 1.2)):
            ag = Agent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(664123.4, 3997211.7, h), 4.5, 2.0, 1.5),
                StateVector2D(vx, vy),
                SceneObjectMetadata(0, "t", 1, "tk"),
            )
            monkeypatch.setenv("NUPLAN_FAST", "0")
            p_ref = get_agent_constant_velocity_path(ag, 3.0)
            g_ref = get_agent_constant_velocity_geometry(ag, 3.0)
            f_ref = get_agent_constant_velocity_flat_buffer(ag, 2.0)

            monkeypatch.setenv("NUPLAN_FAST", "1")
            with math_mode("algo_exact"):
                p_fast = get_agent_constant_velocity_path(ag, 3.0)
                g_fast = get_agent_constant_velocity_geometry(ag, 3.0)
                f_fast = get_agent_constant_velocity_flat_buffer(ag, 2.0)

            assert len(p_ref) == len(p_fast)
            for a, b in zip(p_ref, p_fast):
                assert a.x == b.x
                assert a.y == b.y
                assert a.heading == b.heading
                assert a.progress == b.progress
            assert g_ref.symmetric_difference(g_fast).area < 1e-7
            assert f_ref.symmetric_difference(f_fast).area < 1e-7


def test_idm_agent_plan_route_blocked_cache_unblocks_on_green(monkeypatch: pytest.MonkeyPatch) -> None:
    """No-op plan_route skip cache must immediately unblock and extend when an outgoing light turns green."""
    nmap, route_rb_ids, _lanes_by_rb, lc_ids_by_conn, (x_origin, _y_origin, _lane_w, y_curve) = (
        build_connected_nuplan_map(n_roadblocks=4, n_lanes=2, rb_len=25.0, conn_len=14.0)
    )
    vp = get_pacifica_parameters()
    x_start = x_origin + 15.0
    ego_states = [make_ego(x_start + k * 0.5, y_curve(x_start + k * 0.5, 0), 0.0, 5.0, k * 100_000, vp) for k in range(10)]
    goal = StateSE2(x_origin + 120.0, y_curve(x_origin + 120.0, 0), 0.0)
    ag_x = x_origin + 18.0
    ag = ModifiedAgent(
        TrackedObjectType.VEHICLE,
        OrientedBox(StateSE2(ag_x, y_curve(ag_x, 1), 0.0), 4.5, 2.0, 1.5),
        StateVector2D(6.0, 0.0),
        ModifiedSceneObjectMetadata(0, "t0", 1, "trk_green", "vehicle", AgentBehavior.DEFAULT),
        behavior=AgentBehavior.DEFAULT,
    )
    scen = SyntheticScenario(nmap, route_rb_ids, ego_states, TrackedObjects([ag]), goal)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("algo_exact"):
        u_ags, occ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen, [TrackedObjectType.TRAFFIC_CONE])
        mgr = IDMAgentManager(u_ags, occ, nmap, "DEFAULT")
        idm_ag = mgr.agents["trk_green"]
        assert len(idm_ag._route) == 1

        # Step 0 & 1: no green lights -> route cannot extend, blocked cache engages
        for step in (0, 1):
            mgr.propagate_agents(
                ego_states[step], 0.1, step, {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []}, [], 100.0
            )
        assert len(idm_ag._route) == 1
        assert idm_ag._fast_plan_blocked is not None

        # Step 2: outgoing lane connector turns GREEN -> blocked cache must unblock and extend route!
        mgr.propagate_agents(
            ego_states[2],
            0.1,
            2,
            {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: [lc_ids_by_conn[0][1]]},
            [],
            100.0,
        )
        assert len(idm_ag._route) >= 2


def test_build_idm_agents_fast_obb_collision_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast OBB collision prefilter in build_idm_agents matches NUPLAN_FAST=0 on overlapping & stopped vehicles."""
    nmap, route_rb_ids, _lanes, _lcs, (x_origin, _y_origin, _lane_w, y_curve) = build_connected_nuplan_map(
        n_roadblocks=6, n_lanes=3, rb_len=50.0, conn_len=16.0
    )
    vp = get_pacifica_parameters()
    x_start = x_origin + 50.0 + 16.0 + 8.0
    ego_states = [make_ego(x_start, y_curve(x_start, 1), 0.0, 8.0, 0, vp)]
    goal = StateSE2(x_origin + 300.0, y_curve(x_origin + 300.0, 1), 0.0)
    # Create normal, overlapping-with-ego, overlapping-with-each-other, and stopped vehicles
    agents = [
        ModifiedAgent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(x_start + 1.0, y_curve(x_start + 1.0, 1), 0.0), 4.5, 2.0, 1.5),
            StateVector2D(5.0, 0.0),
            ModifiedSceneObjectMetadata(0, "t0", 1, "overlap_ego", "vehicle", AgentBehavior.DEFAULT),
            behavior=AgentBehavior.DEFAULT,
        ),
        ModifiedAgent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(x_start + 20.0, y_curve(x_start + 20.0, 0), 0.0), 4.5, 2.0, 1.5),
            StateVector2D(6.0, 0.0),
            ModifiedSceneObjectMetadata(0, "t1", 2, "veh_a", "vehicle", AgentBehavior.DEFAULT),
            behavior=AgentBehavior.DEFAULT,
        ),
        ModifiedAgent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(x_start + 21.5, y_curve(x_start + 21.5, 0), 0.0), 4.5, 2.0, 1.5),
            StateVector2D(6.0, 0.0),
            ModifiedSceneObjectMetadata(0, "t2", 3, "veh_a_collide", "vehicle", AgentBehavior.DEFAULT),
            behavior=AgentBehavior.DEFAULT,
        ),
        ModifiedAgent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(x_start + 21.0, y_curve(x_start + 21.0, 0), 0.0), 4.5, 2.0, 1.5),
            StateVector2D(0.0, 0.0),
            ModifiedSceneObjectMetadata(0, "t3", 4, "stopped_overlap", "vehicle", AgentBehavior.STOPPED),
            behavior=AgentBehavior.STOPPED,
        ),
        ModifiedAgent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(x_start + 35.0, y_curve(x_start + 35.0, 2), 0.0), 4.5, 2.0, 1.5),
            StateVector2D(7.0, 0.0),
            ModifiedSceneObjectMetadata(0, "t4", 5, "veh_b", "vehicle", AgentBehavior.DEFAULT),
            behavior=AgentBehavior.DEFAULT,
        ),
    ]
    scen = SyntheticScenario(nmap, route_rb_ids, ego_states, TrackedObjects(agents), goal)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    u_ref, _ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen, [TrackedObjectType.TRAFFIC_CONE])
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("algo_exact"):
        u_fast, _ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen, [TrackedObjectType.TRAFFIC_CONE])

    assert list(u_ref.keys()) == list(u_fast.keys()) == ["veh_a", "stopped_overlap", "veh_b"]

    # Also verify parity when open_loop_detections_types includes VEHICLE with a stopped ModifiedAgent
    monkeypatch.setenv("NUPLAN_FAST", "0")
    u_ref_ol, _ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen, [TrackedObjectType.VEHICLE])
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("algo_exact"):
        u_fast_ol, _ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen, [TrackedObjectType.VEHICLE])
    assert list(u_ref_ol.keys()) == list(u_fast_ol.keys())


def test_idm_agent_manager_turning_ego_angular_vel_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turning ego (non-zero angular_vel -> center_velocity_2d.y != 0) matches NUPLAN_FAST=0 ego_expanded."""
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import TimePoint

    nmap, route_rb_ids, _lanes, _lcs, (x_origin, _y_origin, _lane_w, y_curve) = build_connected_nuplan_map(
        n_roadblocks=6, n_lanes=3, rb_len=50.0, conn_len=16.0
    )
    vp = get_pacifica_parameters()
    x_start = x_origin + 50.0 + 16.0 + 10.0
    # Turning ego in lane 1 with rear_axle_vel=(8.0, 0.0) and angular_vel=0.5 -> angled center_velocity_2d into lane 0
    ego_turning = EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(x_start, y_curve(x_start, 1), 0.0),
        rear_axle_velocity_2d=StateVector2D(8.0, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
        tire_steering_angle=0.1,
        time_point=TimePoint(0),
        vehicle_parameters=vp,
        angular_vel=0.5,
    )
    assert ego_turning.dynamic_car_state.center_velocity_2d.y > 0.5
    goal = StateSE2(x_origin + 300.0, y_curve(x_origin + 300.0, 1), 0.0)

    def _run(fast_flag: str) -> tuple[float, float]:
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
        # Agent behind ego in adjacent lane 0; angled ego_expanded sweeps into lane 0 ahead of this agent
        ag_x = x_start - 2.0
        ag = ModifiedAgent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(ag_x, y_curve(ag_x, 0), 0.0), 4.5, 2.0, 1.5),
            StateVector2D(9.0, 0.0),
            ModifiedSceneObjectMetadata(0, "t0", 1, "adj_turn_ag", "vehicle", AgentBehavior.DEFAULT),
            behavior=AgentBehavior.DEFAULT,
        )
        scen = SyntheticScenario(nmap, route_rb_ids, [ego_turning], TrackedObjects([ag]), goal)
        u_ags, occ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen, [TrackedObjectType.TRAFFIC_CONE])
        mgr = IDMAgentManager(u_ags, occ, nmap, "CAUTIOUS")
        mgr.propagate_agents(
            ego_turning,
            0.1,
            0,
            {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []},
            [],
            100.0,
        )
        out_ag = mgr.agents["adj_turn_ag"]
        return float(out_ag.progress), float(out_ag.velocity)

    ref_p, ref_v = _run("0")
    fast_p, fast_v = _run("1")
    # Verify agent actually reacted to the angled ego_expanded (braked below free-flow acceleration)
    assert ref_v < 9.0
    assert abs(ref_p - fast_p) < 1e-9
    assert abs(ref_v - fast_v) < 1e-9


def test_interplan_aggregator_fast_parquet_bit_exact(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast block-direct aggregator + pyarrow Parquet write is bit-identical to NUPLAN_FAST=0."""
    import pandas as pd
    from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame

    from interplan.planning.metrics.aggregator.interplan_weighted_average_metric_aggregator import (
        InterplanWeightedAverageMetricAggregator,
    )

    rng = np.random.default_rng(99)
    scen_types = ["overtake_parked_vehicle", "high_traffic_density", "standard_modified_nuplan_scenario"]
    n = 30
    metric_dfs = {}
    for mname in ("ego_progress_along_expert_route", "lane_changes_to_goal", "no_ego_at_fault_collisions", "ego_sorts_stopped_vehicle"):
        p = tmp_path / f"{mname}.parquet"
        vals = [None if (mname == "ego_sorts_stopped_vehicle" and i % 3 != 0) else float(v) for i, v in enumerate(rng.uniform(0.2, 1.0, size=n))]
        pd.DataFrame({
            "scenario": [f"sc_{i}" for i in range(n)],
            "log_name": ["log0"] * n,
            "scenario_type": [scen_types[i % 3] for i in range(n)],
            "planner_name": ["idm_mobil"] * n,
            "aggregator_type": ["weighted_average"] * n,
            "metric_score": vals,
            "metric_score_unit": ["boolean"] * n,
        }).to_parquet(p)
        metric_dfs[mname] = MetricStatisticsDataFrame.load_parquet(p)

    def _run(fast_flag: str, fname: str):
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        agg = InterplanWeightedAverageMetricAggregator(
            name="agg",
            metric_weights={"ego_progress_along_expert_route": 5.0, "lane_changes_to_goal": 4.0, "default": 1.0},
            file_name=fname,
            aggregator_save_path=tmp_path,
            multiple_metrics={
                "default": ["no_ego_at_fault_collisions"],
                "overtake_parked_vehicle": ["no_ego_at_fault_collisions", "ego_sorts_stopped_vehicle"],
            },
            scenario_type_weights={st: 1.0 for st in scen_types},
        )
        agg(metric_dfs)
        return agg.aggregated_metric_dataframe, pd.read_parquet(tmp_path / f"{fname}.parquet")

    df_ref, pq_ref = _run("0", "ref_out")
    df_fast, pq_fast = _run("1", "fast_out")
    assert df_ref.equals(df_fast)
    assert pq_ref.equals(pq_fast)


def test_idm_mobil_fast_construct_occupancy_map_boundary_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sound AABB/hypot guard in _fast_construct_occupancy_map matches exact_within_radius at boundary."""
    from nuplan._fast.idm import fast_idm_construct_occupancy_map
    from nuplan.common.actor_state.agent import Agent
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks

    vp = get_pacifica_parameters()
    ex, ey = 664100.0, 3997200.0
    ego = make_ego(ex, ey, 0.0, 5.0, 0, vp)
    rad = 40.0
    offsets = [
        (0.0, 0.0),
        (39.999999999999, 0.0),
        (40.0, 0.0),
        (40.000000000001, 0.0),
        (28.2842712474619, 28.2842712474619),  # ~40.0 diagonal
        (55.0, 0.0),
    ]
    objs = [
        Agent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(ex + dx, ey + dy, 0.0), 4.5, 2.0, 1.5),
            StateVector2D(0.0, 0.0),
            SceneObjectMetadata(0, f"t{i}", i, f"tk_{i}"),
        )
        for i, (dx, dy) in enumerate(offsets)
    ]
    obs = DetectionsTracks(TrackedObjects(objs))
    planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 16, 0.5, rad, 0.5, 0.2, True)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    for mode in ("algo_exact", "math_exact"):
        with math_mode(mode):
            _, ref_u = fast_idm_construct_occupancy_map(ego, obs, rad)
            _, got_u = planner._fast_construct_occupancy_map(ego, obs, exact_mode=(mode == "math_exact"))
            assert list(got_u.keys()) == list(ref_u.keys())


def test_idm_mobil_planner_false_vehicle_and_reversing_follower_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """IDMMobilPlanner handles false_vehicle=True, lazy follower prev_state, and reversing/lateral followers."""
    from typing import Tuple

    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.state_representation import TimePoint
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    nmap, rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = build_connected_nuplan_map(
        n_roadblocks=6, n_lanes=4, rb_len=55.0, conn_len=18.0
    )
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x0 + 55.0 + 18.0 + 12.0
    ego0 = make_ego(x_start, y_curve(x_start, 1), 0.0, 8.0, t0_us, vp)
    ego1 = make_ego(x_start + 0.8, y_curve(x_start + 0.8, 1), 0.0, 8.0, t0_us + 100_000, vp)
    goal = StateSE2(x0 + 350.0, y_curve(x0 + 350.0, 2), 0.0)

    # Follower directly behind ego (accelerating) + lateral follower in adjacent lane + reversing agent
    f_prev = [
        Agent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(x_start - 8.0, y_curve(x_start - 8.0, 1), 0.0), 4.5, 2.0, 1.5),
            StateVector2D(7.0, 0.0),
            SceneObjectMetadata(t0_us, "f0", 1, "tk_f0"),
        ),
        Agent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(x_start - 6.0, y_curve(x_start - 6.0, 2), 0.0), 4.5, 2.0, 1.5),
            StateVector2D(6.0, 0.25),  # non-collinear (vy != 0)
            SceneObjectMetadata(t0_us, "f1", 2, "tk_f1"),
        ),
        Agent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(x_start + 15.0, y_curve(x_start + 15.0, 1), 0.0), 4.5, 2.0, 1.5),
            StateVector2D(-2.0, 0.0),  # reversing (vx < 0)
            SceneObjectMetadata(t0_us, "f2", 3, "tk_f2"),
        ),
    ]
    f_cur = [
        Agent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(x_start - 7.2, y_curve(x_start - 7.2, 1), 0.0), 4.5, 2.0, 1.5),
            StateVector2D(8.5, 0.0),
            SceneObjectMetadata(t0_us + 100_000, "f0_1", 1, "tk_f0"),
        ),
        Agent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(x_start - 5.4, y_curve(x_start - 5.4, 2), 0.0), 4.5, 2.0, 1.5),
            StateVector2D(6.5, 0.25),
            SceneObjectMetadata(t0_us + 100_000, "f1_1", 2, "tk_f1"),
        ),
        Agent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(x_start + 14.8, y_curve(x_start + 14.8, 1), 0.0), 4.5, 2.0, 1.5),
            StateVector2D(-2.0, 0.0),
            SceneObjectMetadata(t0_us + 100_000, "f2_1", 3, "tk_f2"),
        ),
    ]

    def _run(fast_flag: str, mode: str, set_false_vehicle: bool) -> Tuple[float, float, float]:
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        obs0 = DetectionsTracks(TrackedObjects([Agent(a.tracked_object_type, a.box, a.velocity, a.metadata) for a in f_prev]))
        obs1 = DetectionsTracks(TrackedObjects([Agent(a.tracked_object_type, a.box, a.velocity, a.metadata) for a in f_cur]))
        hb = SimulationHistoryBuffer.initialize_from_list(2, [ego0, ego1], [obs0, obs1], 0.1)
        pin = PlannerInput(SimulationIteration(TimePoint(t0_us + 100_000), 1), hb, [])
        with math_mode(mode):
            p = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 8, 0.5, 40.0, 0.5, 0.2, True)
            p.initialize(PlannerInitialization(rbs, goal, nmap))
            p.false_vehicle = set_false_vehicle
            tr = p.compute_planner_trajectory(pin)
            s = tr.get_state_at_time(TimePoint(t0_us + 600_000))
            return float(s.center.x), float(s.center.y), float(s.dynamic_car_state.speed)

    for fv in (False, True):
        ref = _run("0", "algo_exact", fv)
        got_algo = _run("1", "algo_exact", fv)
        assert math.hypot(got_algo[0] - ref[0], got_algo[1] - ref[1]) < 1e-6
        assert abs(got_algo[2] - ref[2]) < 1e-6
        got_math = _run("1", "math_exact", fv)
        assert math.isfinite(got_math[0]) and math.isfinite(got_math[1]) and math.isfinite(got_math[2])


def test_agents_modifier_obb_collision_and_stopped_overwrite_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Zero-Shapely OBB collision check in AgentsModifier.add_agent_in_location matches NUPLAN_FAST=0."""
    monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
    import random
    from typing import List, Tuple

    nmap, _rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = build_connected_nuplan_map(
        n_roadblocks=6, n_lanes=4, rb_len=55.0, conn_len=18.0
    )
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x0 + 55.0 + 18.0 + 10.0
    ego_states = [make_ego(x_start + k * 0.8, y_curve(x_start + k * 0.8, 1), 0.0, 8.0, t0_us + k * 100_000, vp) for k in range(5)]
    init_agents = make_modified_agents(12, x_start - 5.0, y_curve, 4, t0_us, seed=7)
    db_path = str(tmp_path / "am_obb.db")
    lp_hexes = build_synthetic_db(db_path, ego_states, init_agents)
    mod_details = {
        "roadblock_locations_to_spawn_agents": [[x_start + 80.0, y_curve(x_start + 80.0, 1)]],
        "spawn_in_intersection": False,
        "special_scenario": {
            "0": {
                "type": "overtake_parked_vehicle",
                "stopped_vehicle": [[x_start + 25.0, y_curve(x_start + 25.0, 1), 0.0]],
            }
        },
    }

    def _run(fast_flag: str) -> Tuple[int, float, List[Tuple[float, float, float, int]]]:
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        random.seed(99)
        m = AgentsModifier(
            {"decel_max": 2.0, "accel_max": 1.0, "density": "h", "special_scenario": "0"},
            nmap,
            db_path,
            lp_hexes,
            mod_details,
        )
        objs, ego_v = m.get_initial_tracked_objects_and_ego_speed()
        poses = [
            (float(o.center.x), float(o.center.y), float(o.center.heading), int(o.behavior.value))
            for o in objs.tracked_objects
        ]
        return len(poses), float(ego_v), poses

    n_ref, v_ref, p_ref = _run("0")
    n_fast, v_fast, p_fast = _run("1")
    assert n_fast == n_ref
    assert v_fast == pytest.approx(v_ref, abs=1e-12)
    for (x1, y1, h1, b1), (x2, y2, h2, b2) in zip(p_ref, p_fast):
        assert b1 == b2
        assert math.hypot(x1 - x2, y1 - y2) < 1e-9
        assert abs(h1 - h2) < 1e-9


def test_aggregator_lazy_dataframe_and_sparse_metrics_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Lazy aggregated_metric_dataframe, final_metric_score, and sparse new-scenario metrics match FAST=0."""
    import pandas as pd
    from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame

    from interplan.planning.metrics.aggregator.interplan_weighted_average_metric_aggregator import (
        InterplanWeightedAverageMetricAggregator,
    )

    m1_path = tmp_path / "m1.parquet"
    m2_path = tmp_path / "m2.parquet"
    # Metric 2 introduces an extra scenario (sc_2) not present in metric 1
    pd.DataFrame(
        {
            "scenario_name": ["sc_0", "sc_1"],
            "log_name": ["log0", "log0"],
            "scenario_type": ["overtake_parked_vehicle", "low_traffic_density"],
            "planner_name": ["p0", "p0"],
            "aggregator_type": ["weighted_average", "weighted_average"],
            "metric_score": [0.8, 0.6],
            "metric_score_unit": ["float", "float"],
        }
    ).to_parquet(m1_path)
    pd.DataFrame(
        {
            "scenario_name": ["sc_0", "sc_1", "sc_2"],
            "log_name": ["log0", "log0", "log1"],
            "scenario_type": ["overtake_parked_vehicle", "low_traffic_density", "low_traffic_density"],
            "planner_name": ["p0", "p0", "p0"],
            "aggregator_type": ["weighted_average", "weighted_average", "weighted_average"],
            "metric_score": [1.0, 0.5, 0.9],
            "metric_score_unit": ["float", "float", "float"],
        }
    ).to_parquet(m2_path)
    mdfs = {
        "m1": MetricStatisticsDataFrame.load_parquet(m1_path),
        "m2": MetricStatisticsDataFrame.load_parquet(m2_path),
    }

    def _run(fast_flag: str, fname: str):
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        agg = InterplanWeightedAverageMetricAggregator(
            name="test_agg",
            metric_weights={"m1": 2.0, "m2": 1.0, "default": 1.0},
            file_name=fname,
            aggregator_save_path=tmp_path,
            multiple_metrics={"default": []},
            scenario_type_weights={"overtake_parked_vehicle": 2.0, "low_traffic_density": 1.0},
        )
        agg(mdfs)
        fscore = agg.final_metric_score
        df = agg.aggregated_metric_dataframe
        pq = pd.read_parquet(tmp_path / f"{fname}.parquet")
        return fscore, df, pq

    fs_ref, df_ref, pq_ref = _run("0", "sparse_ref")
    fs_fast, df_fast, pq_fast = _run("1", "sparse_fast")
    assert fs_fast == pytest.approx(fs_ref, abs=0.0)
    assert df_ref.equals(df_fast)
    assert pq_ref.equals(pq_fast)


def test_modified_scenario_builder_prunes_mod_details_per_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NuPlanModifiedScenarioBuilder converts OmegaConf once and prunes modification_details_dictionary per token."""
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from interplan.planning.scenario_builder.nuplan_db.modified_nuplan_scenario_builder import (
        NuPlanModifiedScenarioBuilder,
    )

    cfg_mods = OmegaConf.create(
        {
            "decel_max": 2.0,
            "accel_max": 1.0,
            "scenario_specifics": [["dh"], ["s0"]],
            "modification_details_dictionary": {
                "tok_a": {"spawn_in_intersection": False},
                "tok_b": {"special_scenario": {"0": {"type": "overtake_parked_vehicle"}}},
                "tok_unused": {"spawn_in_intersection": True},
            },
        }
    )
    scen_filter = SimpleNamespace(
        log_names=None,
        modifications=cfg_mods,
        scenario_tokens=["tok_a", "tok_b"],
        expand_scenarios=False,
        scenario_types=None,
        map_names=None,
        remove_invalid_goals=False,
        include_cameras=False,
    )
    builder = object.__new__(NuPlanModifiedScenarioBuilder)
    builder._data_root = "/tmp"
    builder._db_files = ["/tmp/fake_log.db"]
    builder._map_root = "/tmp"
    builder._map_version = "1.0"
    builder._scenario_mapping = None
    builder._vehicle_parameters = get_pacifica_parameters()
    builder._sensor_root = "/tmp"
    builder._include_cameras = False
    builder._verbose = False

    captured = {}

    def _fake_worker_map(_worker, _fn, params):
        captured["params"] = params
        return [{}]

    monkeypatch.setattr(
        "interplan.planning.scenario_builder.nuplan_db.modified_nuplan_scenario_builder.worker_map",
        _fake_worker_map,
    )
    monkeypatch.setenv("NUPLAN_FAST", "1")
    builder._create_scenarios(scen_filter, worker=None)

    mods_by_tok = captured["params"][0].modifications
    assert set(mods_by_tok.keys()) == {"tok_a", "tok_b"}
    d_a = mods_by_tok["tok_a"][0].dictionary
    d_b = mods_by_tok["tok_b"][0].dictionary
    assert type(d_a["modification_details_dictionary"]) is dict
    assert list(d_a["modification_details_dictionary"].keys()) == ["tok_a"]
    assert list(d_b["modification_details_dictionary"].keys()) == ["tok_b"]
    assert d_a["density"] == "h"
    assert d_b["special_scenario"] == "0"


def _build_westbound_pi_wrap_map():
    """Build a 3-roadblock westbound NuPlanMap whose lane headings repeatedly cross +/-pi."""
    import geopandas as gpd
    from nuplan.common.maps.maps_datatypes import StopLineType
    from nuplan.common.maps.nuplan_map.nuplan_map import NuPlanMap
    from shapely.geometry import Polygon

    x_origin = 664500.0
    y_origin = 3997200.0
    lane_w = 3.7
    rb_len = 60.0
    conn_len = 16.0
    n_rbs = 3
    n_lanes = 2

    def y_curve(x: float, lane_i: int) -> float:
        # Heading oscillates across +/-pi while driving west (decreasing x)
        return y_origin + lane_i * lane_w + 0.55 * math.sin((x_origin - x) * 0.08)

    lane_rows, bl_rows, bnd_rows, rb_rows = [], [], [], []
    lc_rows, lc_poly_rows, rbc_rows, inter_rows, stop_rows = [], [], [], [], []
    rb_ids, rbc_ids = [], []
    cur_x = x_origin
    bl_c, bnd_c = 10000, 20000
    for rb_i in range(n_rbs):
        rb_fid = str(5000 + rb_i)
        rb_ids.append(rb_fid)
        x0, x1 = cur_x, cur_x - rb_len
        xs = np.linspace(x0, x1, 25)
        for li in range(n_lanes):
            lfid = str(1000 + rb_i * 10 + li)
            ys = np.array([y_curve(float(x), li) for x in xs])
            ls = LineString(np.column_stack([xs, ys]))
            poly = ls.buffer(lane_w / 2.0, cap_style=2)
            lbnd, rbnd = str(bnd_c), str(bnd_c + 1)
            bnd_c += 2
            bnd_rows.append({"fid": lbnd, "boundary_fid": int(lbnd), "geometry": LineString(np.column_stack([xs, ys - lane_w / 2.0]))})
            bnd_rows.append({"fid": rbnd, "boundary_fid": int(rbnd), "geometry": LineString(np.column_stack([xs, ys + lane_w / 2.0]))})
            lane_rows.append(
                {
                    "fid": lfid,
                    "lane_fid": int(lfid),
                    "lane_group_fid": int(rb_fid),
                    "lane_index": li + 1,
                    "left_boundary_fid": int(lbnd),
                    "right_boundary_fid": int(rbnd),
                    "speed_limit_mps": 13.5,
                    "geometry": poly,
                }
            )
            bl_rows.append({"fid": str(bl_c), "lane_fid": float(int(lfid)), "lane_connector_fid": np.nan, "geometry": ls})
            bl_c += 1
        mid_ys = np.array([y_curve(float(x), 0.5) for x in xs])
        rb_rows.append({"fid": rb_fid, "geometry": LineString(np.column_stack([xs, mid_ys])).buffer(n_lanes * lane_w / 2.0 + 0.5, cap_style=2)})
        if rb_i < n_rbs - 1:
            rbc_fid = str(6000 + rb_i)
            rbc_ids.append(rbc_fid)
            inter_fid = str(9000 + rb_i)
            cx0, cx1 = x1, x1 - conn_len
            cxs = np.linspace(cx0, cx1, 10)
            mid_cys = np.array([y_curve(float(x), 0.5) for x in cxs])
            c_poly = LineString(np.column_stack([cxs, mid_cys])).buffer(n_lanes * lane_w / 2.0 + 0.5, cap_style=2)
            inter_rows.append({"fid": inter_fid, "geometry": c_poly})
            rbc_rows.append({"fid": rbc_fid, "from_lane_group_fid": int(rb_fid), "to_lane_group_fid": 5000 + rb_i + 1, "intersection_fid": int(inter_fid), "geometry": c_poly})
            stop_fid = str(8000 + rb_i)
            y_lo = y_curve(cx0, 0) - lane_w / 2.0
            y_hi = y_curve(cx0, n_lanes - 1) + lane_w / 2.0
            stop_rows.append({"fid": stop_fid, "stop_polygon_type_fid": StopLineType.TRAFFIC_LIGHT.value, "geometry": Polygon([(cx0 - 0.5, y_lo), (cx0 + 1.5, y_lo), (cx0 + 1.5, y_hi), (cx0 - 0.5, y_hi)])})
            for li in range(n_lanes):
                lcfid = str(3000 + rb_i * 10 + li)
                cys = np.array([y_curve(float(x), li) for x in cxs])
                cls = LineString(np.column_stack([cxs, cys]))
                lc_rows.append(
                    {
                        "fid": lcfid,
                        "lane_connector_fid": int(lcfid),
                        "lane_group_connector_fid": int(rbc_fid),
                        "exit_lane_fid": 1000 + rb_i * 10 + li,
                        "entry_lane_fid": 1000 + (rb_i + 1) * 10 + li,
                        "traffic_light_stop_line_fids": stop_fid,
                        "speed_limit_mps": 13.5,
                        "geometry": cls,
                    }
                )
                lc_poly_rows.append({"fid": lcfid, "lane_connector_fid": int(lcfid), "geometry": cls.buffer(lane_w / 2.0, cap_style=2)})
                bl_rows.append({"fid": str(bl_c), "lane_fid": np.nan, "lane_connector_fid": float(int(lcfid)), "geometry": cls})
                bl_c += 1
            cur_x = cx1
        else:
            cur_x = x1

    empty_gdf = gpd.GeoDataFrame({"fid": [], "geometry": []}, geometry="geometry")
    layers = {
        "lanes_polygons": gpd.GeoDataFrame(lane_rows, geometry="geometry").set_index("fid", drop=False),
        "baseline_paths": gpd.GeoDataFrame(bl_rows, geometry="geometry").set_index("fid", drop=False),
        "boundaries": gpd.GeoDataFrame(bnd_rows, geometry="geometry").set_index("fid", drop=False),
        "lane_groups_polygons": gpd.GeoDataFrame(rb_rows, geometry="geometry").set_index("fid", drop=False),
        "lane_connectors": gpd.GeoDataFrame(lc_rows, geometry="geometry").set_index("fid", drop=False),
        "gen_lane_connectors_scaled_width_polygons": gpd.GeoDataFrame(lc_poly_rows, geometry="geometry").set_index("fid", drop=False),
        "lane_group_connectors": gpd.GeoDataFrame(rbc_rows, geometry="geometry").set_index("fid", drop=False),
        "intersections": gpd.GeoDataFrame(inter_rows, geometry="geometry").set_index("fid", drop=False),
        "stop_polygons": gpd.GeoDataFrame(stop_rows, geometry="geometry").set_index("fid", drop=False),
        "crosswalks": empty_gdf.copy(),
        "walkways": empty_gdf.copy(),
        "carpark_areas": empty_gdf.copy(),
        "generic_drivable_areas": empty_gdf.copy(),
        "road_segments": empty_gdf.copy(),
    }

    class _FakeMapsDB:
        def load_vector_layer(self, _map_name: str, layer_name: str) -> gpd.GeoDataFrame:
            return layers[layer_name]

    nmap = NuPlanMap(_FakeMapsDB(), "westbound_pi_wrap_map")
    route_rbs: list[str] = []
    for i in range(n_rbs):
        route_rbs.append(rb_ids[i])
        if i < len(rbc_ids):
            route_rbs.append(rbc_ids[i])
    return nmap, route_rbs, x_origin, y_curve


def test_westward_pi_wrap_parity_planner_and_idm_agents(monkeypatch: pytest.MonkeyPatch) -> None:
    """Westward +/-pi heading wrap in algo_exact matches NUPLAN_FAST=0 for both planner and IDM agents."""
    from nuplan.common.actor_state.state_representation import TimePoint
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    nmap, route_rbs, x_origin, y_curve = _build_westbound_pi_wrap_map()
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000

    def _heading_at(x: float, li: int) -> float:
        return math.atan2(y_curve(x - 0.5, li) - y_curve(x, li), -0.5)

    x_start = x_origin - 10.0
    ego0 = make_ego(x_start, y_curve(x_start, 0), _heading_at(x_start, 0), 8.0, t0_us, vp)
    goal = StateSE2(x_origin - 180.0, y_curve(x_origin - 180.0, 0), _heading_at(x_origin - 180.0, 0))

    def _make_west_agents() -> list[ModifiedAgent]:
        ags = []
        for idx, (dx, li, spd) in enumerate([(25.0, 0, 7.0), (42.0, 1, 8.5), (65.0, 0, 6.5)]):
            ax = x_start - dx
            ay = y_curve(ax, li)
            ah = _heading_at(ax, li)
            ags.append(
                ModifiedAgent(
                    tracked_object_type=TrackedObjectType.VEHICLE,
                    oriented_box=OrientedBox(StateSE2(ax, ay, ah), length=4.5, width=2.0, height=1.5),
                    velocity=StateVector2D(spd * math.cos(ah), spd * math.sin(ah)),
                    metadata=ModifiedSceneObjectMetadata(
                        t0_us, f"w_tok_{idx}", idx + 1, f"w_trk_{idx}", "vehicle", AgentBehavior.DEFAULT
                    ),
                    behavior=AgentBehavior.DEFAULT,
                )
            )
        return ags

    # (a1) IDMMobilPlanner westward +/-pi heading wrap parity in algo_exact
    def _run_planner(fast_flag: str) -> list[tuple[float, float, float, float]]:
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
        planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 16, 0.5, 40.0, 0.5, 0.2, True)
        planner.initialize(PlannerInitialization(route_rbs, goal, nmap))
        cur_ego = ego0
        obs0 = DetectionsTracks(TrackedObjects(_make_west_agents()))
        ego_buf, obs_buf = [ego0], [obs0]
        out = []
        for step in range(12):
            ct = t0_us + step * 100_000
            ego_buf.append(cur_ego)
            obs_buf.append(obs0)
            hb = SimulationHistoryBuffer.initialize_from_list(2, ego_buf[-2:], obs_buf[-2:], 0.1)
            traj = planner.compute_planner_trajectory(PlannerInput(SimulationIteration(TimePoint(ct), step), hb, []))
            cur_ego = traj.get_state_at_time(TimePoint(ct + 100_000))
            out.append((cur_ego.center.x, cur_ego.center.y, cur_ego.center.heading, cur_ego.dynamic_car_state.speed))
        return out

    ref_p = _run_planner("0")
    fast_p = _run_planner("1")
    for k, (r, f) in enumerate(zip(ref_p, fast_p)):
        assert math.hypot(r[0] - f[0], r[1] - f[1]) < 1e-6, f"planner step {k}: ref={r} fast={f}"
        dh = math.atan2(math.sin(r[2] - f[2]), math.cos(r[2] - f[2]))
        assert abs(dh) < 1e-6, f"planner step {k} heading wrap err={dh} (ref={r[2]}, fast={f[2]})"
        assert abs(r[3] - f[3]) < 1e-6, f"planner step {k} vel err"

    # (a2) IDMAgentManager westward +/-pi heading wrap parity + exact_mode cache invalidation
    ego_states = [
        make_ego(x_start - k * 0.8, y_curve(x_start - k * 0.8, 0), _heading_at(x_start - k * 0.8, 0), 8.0, t0_us + k * 100_000, vp)
        for k in range(12)
    ]

    def _run_agents(fast_flag: str, warm_exact_first: bool = False) -> dict[str, tuple[float, float, float, float]]:
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        scen = SyntheticScenario(nmap, route_rbs, ego_states, TrackedObjects(_make_west_agents()), goal)
        u_ags, occ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, scen, [TrackedObjectType.TRAFFIC_CONE])
        mgr = IDMAgentManager(u_ags, occ, nmap, "DEFAULT")
        if warm_exact_first:
            # Prime _fast_batch_cache under math_exact first, then verify switching to algo_exact invalidates it
            with math_mode("math_exact"):
                mgr.propagate_agents(ego_states[0], 0.0, 0, {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []}, [], 100.0)
        with math_mode("algo_exact"):
            for it in range(10):
                mgr.propagate_agents(
                    ego_states[it], 0.1, it, {TrafficLightStatusType.RED: [], TrafficLightStatusType.GREEN: []}, [], 100.0
                )
        return {
            tok: (float(ag.to_se2().x), float(ag.to_se2().y), float(ag.to_se2().heading), float(ag.velocity))
            for tok, ag in sorted(mgr.agents.items())
        }

    ref_a = _run_agents("0")
    fast_a = _run_agents("1", warm_exact_first=True)
    assert set(ref_a.keys()) == set(fast_a.keys())
    for tok in ref_a:
        rx, ry, rh, rv = ref_a[tok]
        fx, fy, fh, fv = fast_a[tok]
        assert math.hypot(rx - fx, ry - fy) < 1e-5, f"{tok}: ref={(rx, ry)} fast={(fx, fy)}"
        dh = math.atan2(math.sin(rh - fh), math.cos(rh - fh))
        assert abs(dh) < 1e-5, f"{tok}: heading wrap err={dh} (ref={rh}, fast={fh})"
        assert abs(rv - fv) < 1e-5, f"{tok}: vel err"


def test_idm_mobil_planner_algo_exact_red_light_stopping_with_pycapsule(monkeypatch: pytest.MonkeyPatch) -> None:
    """IDMMobilPlanner in algo_exact must stop for red-light PyCapsule entries identically to NUPLAN_FAST=0."""
    from nuplan.common.actor_state.state_representation import TimePoint
    from nuplan.common.maps.maps_datatypes import TrafficLightStatusData
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    nmap, rbs, _lanes, lcs_by_conn, (x0, _y0, _lw, y_curve) = build_connected_nuplan_map(
        n_roadblocks=4, n_lanes=2, rb_len=50.0, conn_len=16.0
    )
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x0 + 22.0
    ego0 = make_ego(x_start, y_curve(x_start, 0), 0.0, 9.0, t0_us, vp)
    goal = StateSE2(x0 + 200.0, y_curve(x0 + 200.0, 0), 0.0)
    red_tl = [TrafficLightStatusData(TrafficLightStatusType.RED, int(lcs_by_conn[0][0]), TimePoint(t0_us))]

    def _run(fast_flag: str):
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
        planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 16, 0.5, 40.0, 0.5, 0.2, True)
        planner.initialize(PlannerInitialization(rbs, goal, nmap))
        cur_ego = ego0
        empty_obs = DetectionsTracks(TrackedObjects([]))
        ego_buf, obs_buf = [ego0], [empty_obs]
        poses = []
        for step in range(40):
            ct = t0_us + step * 100_000
            ego_buf.append(cur_ego)
            obs_buf.append(empty_obs)
            hb = SimulationHistoryBuffer.initialize_from_list(2, ego_buf[-2:], obs_buf[-2:], 0.1)
            traj = planner.compute_planner_trajectory(
                PlannerInput(SimulationIteration(TimePoint(ct), step), hb, red_tl)
            )
            cur_ego = traj.get_state_at_time(TimePoint(ct + 100_000))
            poses.append((cur_ego.center.x, cur_ego.center.y, cur_ego.dynamic_car_state.speed))
        return poses, len(planner._red_hits_cache)

    ref_poses, _ = _run("0")
    fast_poses, n_cached_hits = _run("1")
    assert n_cached_hits >= 1, "Expected PyCapsule red-light hits cache to be populated"
    assert fast_poses[-1][2] < 2.0, f"Ego failed to brake for red light: final speed={fast_poses[-1][2]}"
    for k, (r, f) in enumerate(zip(ref_poses, fast_poses)):
        assert math.hypot(r[0] - f[0], r[1] - f[1]) < 1e-6, f"step {k}: ref={r} fast={f}"
        assert abs(r[2] - f[2]) < 1e-6, f"step {k}: ref_v={r[2]} fast_v={f[2]}"


def test_idm_mobil_planner_lane_change_initialized_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """When MOBIL triggers lane_change_initialized=True, ego_idm_state.progress=0 is respected vs NUPLAN_FAST=0."""
    from nuplan.common.actor_state.state_representation import TimePoint
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    nmap, rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = build_connected_nuplan_map(
        n_roadblocks=6, n_lanes=2, rb_len=55.0, conn_len=16.0
    )
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x0 + 55.0 + 16.0 + 10.0
    ego0 = make_ego(x_start, y_curve(x_start, 0), 0.0, 9.0, t0_us, vp)
    goal = StateSE2(x0 + 350.0, y_curve(x0 + 350.0, 1), 0.0)
    # Stopped obstacle directly ahead in lane 0 to induce an immediate MOBIL lane change to lane 1
    blocker = ModifiedAgent(
        tracked_object_type=TrackedObjectType.VEHICLE,
        oriented_box=OrientedBox(StateSE2(x_start + 18.0, y_curve(x_start + 18.0, 0), 0.0), 4.5, 2.0, 1.5),
        velocity=StateVector2D(0.0, 0.0),
        metadata=ModifiedSceneObjectMetadata(t0_us, "blk_tok", 99, "blk_trk", "vehicle", AgentBehavior.STOPPED),
        behavior=AgentBehavior.STOPPED,
    )

    def _run(fast_flag: str, mode: str = "algo_exact"):
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        monkeypatch.setenv("NUPLAN_MATH_MODE", mode)
        planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 16, 0.5, 40.0, 0.5, 0.2, True)
        planner.initialize(PlannerInitialization(rbs, goal, nmap))
        orig_init_lc = planner._initialize_lane_change
        lc_triggered = [0]

        def _spy_init_lc(*args, **kwargs):
            ok = orig_init_lc(*args, **kwargs)
            if ok:
                lc_triggered[0] += 1
            return ok

        planner._initialize_lane_change = _spy_init_lc  # type: ignore[method-assign]
        cur_ego = ego0
        obs = DetectionsTracks(TrackedObjects([blocker]))
        ego_buf, obs_buf = [ego0], [obs]
        poses = []
        for step in range(15):
            ct = t0_us + step * 100_000
            ego_buf.append(cur_ego)
            obs_buf.append(obs)
            hb = SimulationHistoryBuffer.initialize_from_list(2, ego_buf[-2:], obs_buf[-2:], 0.1)
            traj = planner.compute_planner_trajectory(PlannerInput(SimulationIteration(TimePoint(ct), step), hb, []))
            cur_ego = traj.get_state_at_time(TimePoint(ct + 100_000))
            poses.append((cur_ego.center.x, cur_ego.center.y, cur_ego.center.heading, cur_ego.dynamic_car_state.speed))
        return poses, lc_triggered[0]

    ref_poses, ref_lc = _run("0", "algo_exact")
    fast_poses, fast_lc = _run("1", "algo_exact")
    assert ref_lc >= 1, "Expected test setup to trigger MOBIL lane change"
    assert fast_lc == ref_lc
    for k, (r, f) in enumerate(zip(ref_poses, fast_poses)):
        assert math.hypot(r[0] - f[0], r[1] - f[1]) < 1e-6, f"step {k}: ref={r} fast={f}"
        assert abs(r[3] - f[3]) < 1e-6, f"step {k}: ref_v={r[3]} fast_v={f[3]}"

    # Also verify math_exact triggers lane change deterministically without error
    exact_poses_1, exact_lc_1 = _run("1", "math_exact")
    exact_poses_2, exact_lc_2 = _run("1", "math_exact")
    assert exact_lc_1 >= 1 and exact_lc_1 == exact_lc_2
    assert exact_poses_1 == exact_poses_2


def test_get_ego_path_in_adjacent_lane_preserves_terminal_waypoint_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_get_ego_path_in_adjacent_lane must match NUPLAN_FAST=0 end_progress without dropping final waypoint."""
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.planning.simulation.observation.idm.idm_states import IDMAgentState
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization

    nmap, rbs, lanes_by_rb, _lcs, (x0, _y0, _lw, y_curve) = build_connected_nuplan_map(
        n_roadblocks=4, n_lanes=2, rb_len=50.0, conn_len=16.0
    )
    goal = StateSE2(x0 + 200.0, y_curve(x0 + 200.0, 1), 0.0)
    adj_lane = nmap.get_map_object(lanes_by_rb[1][1], SemanticMapLayer.LANE)

    def _end_prog(fast_flag: str) -> tuple[float, float]:
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")
        planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 16, 0.5, 40.0, 0.5, 0.2, True)
        planner.initialize(PlannerInitialization(rbs, goal, nmap))
        st = IDMAgentState(progress=2.5, velocity=5.0)
        ap = planner._get_ego_path_in_adjacent_lane(adj_lane, st)
        return float(ap.get_end_progress()), float(st.progress)

    ref_end, ref_prog = _end_prog("0")
    fast_end, fast_prog = _end_prog("1")
    assert fast_end == pytest.approx(ref_end, rel=0.0, abs=1e-12)
    assert fast_prog == pytest.approx(ref_prog, rel=0.0, abs=1e-12)
