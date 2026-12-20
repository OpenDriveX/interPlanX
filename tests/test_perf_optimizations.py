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
