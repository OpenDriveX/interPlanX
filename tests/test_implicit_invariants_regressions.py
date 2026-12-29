"""Regression tests for audited implicit-invariant violations across interPlanX C++20 & Python layers."""

from __future__ import annotations

import copy
import math
import os
import pickle
import sqlite3
import struct
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.common.maps.nuplan_map.nuplan_map import NuPlanMap
from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame
from nuplan.planning.simulation.observation.idm.idm_agent import IDMInitialState
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
from nuplan.planning.simulation.planner.planner_report import MLPlannerReport
from omegaconf import OmegaConf
from shapely.geometry import Polygon


@contextmanager
def _temp_env(**kwargs: str):
    old = {k: os.environ.get(k) for k in kwargs}
    try:
        for k, v in kwargs.items():
            os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _make_agent(
    tok: str,
    x: float,
    y: float,
    h: float,
    vx: float,
    vy: float,
    obj_type: TrackedObjectType = TrackedObjectType.VEHICLE,
    length: float = 5.0,
    width: float = 2.0,
) -> Agent:
    return Agent(
        tracked_object_type=obj_type,
        oriented_box=OrientedBox(StateSE2(x, y, h), length, width, 1.5),
        velocity=StateVector2D(vx, vy),
        metadata=SceneObjectMetadata(
            timestamp_us=1000000,
            token=f"t_{tok}",
            track_id=1,
            track_token=tok,
            category_name="vehicle" if obj_type == TrackedObjectType.VEHICLE else "pedestrian",
        ),
    )


def test_agg1_per_type_weights_order_invariant_and_partial_none_nan(tmp_path: Path) -> None:
    """[AGG-1] Per-type scenario weights, partial None counts, NaN filtering, and unknown types."""
    from interplan.planning.metrics.aggregator.interplan_weighted_average_metric_aggregator import (
        InterplanWeightedAverageMetricAggregator,
    )

    def _run_order(order_ab: bool, fast_flag: str) -> tuple[float, pd.DataFrame]:
        rows = (
            [
                ("sc_a", "log0", "type_A", "p0", 1.0),
                ("sc_b", "log0", "type_B", "p0", 0.0),
            ]
            if order_ab
            else [
                ("sc_b", "log0", "type_B", "p0", 0.0),
                ("sc_a", "log0", "type_A", "p0", 1.0),
            ]
        )
        p = tmp_path / f"agg1_{order_ab}_{fast_flag}.parquet"
        pd.DataFrame(
            {
                "scenario_name": [r[0] for r in rows],
                "log_name": [r[1] for r in rows],
                "scenario_type": [r[2] for r in rows],
                "planner_name": [r[3] for r in rows],
                "aggregator_type": ["weighted_average"] * len(rows),
                "metric_score": [r[4] for r in rows],
                "metric_score_unit": ["float"] * len(rows),
            }
        ).to_parquet(p)
        mdfs = {"m1": MetricStatisticsDataFrame.load_parquet(p)}
        with _temp_env(NUPLAN_FAST=fast_flag):
            agg = InterplanWeightedAverageMetricAggregator(
                name="agg1",
                metric_weights={"m1": 1.0, "default": 1.0},
                file_name=f"out_{order_ab}_{fast_flag}",
                aggregator_save_path=tmp_path,
                multiple_metrics={"default": []},
                scenario_type_weights={"type_A": 10, "type_B": 1},
            )
            agg(mdfs)
            return float(agg.final_metric_score), agg.aggregated_metric_dataframe  # type: ignore[arg-type]

    for ff in ("0", "1"):
        fs_ab, _ = _run_order(True, ff)
        fs_ba, _ = _run_order(False, ff)
        assert fs_ab == pytest.approx(10.0 / 11.0, abs=1e-12)
        assert fs_ba == pytest.approx(10.0 / 11.0, abs=1e-12)

    # Partial None in a 5-scenario type + NaN in a missing type + unknown type fallback
    agg = InterplanWeightedAverageMetricAggregator(
        name="agg1_edge",
        metric_weights={"m1": 1.0, "default": 1.0},
        file_name="out_edge",
        aggregator_save_path=tmp_path,
        multiple_metrics={"default": []},
        scenario_type_weights={"type_known": 3},
    )
    sc_cols = {}
    for i in range(5):
        sc_cols[f"s{i}"] = {
            "log_name": "l0",
            "planner_name": "p0",
            "aggregator_type": "weighted_average",
            "scenario_type": "type_known",
            "num_scenarios": None,
            "m1": 1.0 if i == 0 else None,
            "score": 0.8 if i < 2 else float("nan"),
        }
    sc_cols["s_unk"] = {
        "log_name": "l0",
        "planner_name": "p0",
        "aggregator_type": "weighted_average",
        "scenario_type": "type_unknown",
        "num_scenarios": None,
        "m1": None,
        "score": 0.4,
    }
    type_cols = agg._group_scenario_type_metric(sc_cols)
    fin = agg._group_final_score_metric(type_cols)["final_score"]
    # m1 only had 1 valid scenario (value 1.0), so final m1 average must be 1.0 (not 1.0/5 = 0.2)
    assert fin["m1"] == pytest.approx(1.0, abs=1e-12)
    # type_known had 2 valid scores (0.8 each, weight 3) and type_unknown had 1 valid score (0.4, default weight 1)
    assert fin["score"] == pytest.approx((0.8 * 2 * 3 + 0.4 * 1 * 1) / (2 * 3 + 1 * 1), abs=1e-12)


def test_mod1_cpp_validation_and_deserialize_guards() -> None:
    """[MOD-1] Strict buffer dtype/shape checks, deserialize bounds checks, and OOB indices."""
    import interplan._fast_interplan_cpp as cpp

    meta = [("log0", "sc0", "low_traffic_density", "p0")]
    # Malformed serialized bytes must raise ValueError cleanly (no crash/OOM)
    with pytest.raises(ValueError):
        cpp.pack_metric_blobs_to_py(meta, [b"\x01\x02"])
    with pytest.raises(ValueError):
        cpp.pack_metric_blobs_to_py(meta, [struct.pack("<I", 0xFFFFFFFF)])
    # Invalid stat_type enum (99)
    bad_enum = (
        struct.pack("<I", 1)  # 1 metric
        + struct.pack("<I", 1) + b"m"  # name
        + struct.pack("<I", 1) + b"c"  # category
        + struct.pack("<I", 0)  # unit
        + struct.pack("<d", 1.0)  # score
        + struct.pack("<I", 1)  # 1 stat
        + struct.pack("<I", 1) + b"s"  # stat name
        + struct.pack("<I", 0)  # stat unit
        + struct.pack("<B", 99)  # invalid enum
        + struct.pack("<d", 0.0)
        + struct.pack("<B", 0)  # no ts
    )
    with pytest.raises(ValueError):
        cpp.pack_metric_blobs_to_py(meta, [bad_enum])
    # Valid empty ScenarioMetricsOutput: ok=1, n_iters=0, elapsed_s=0.0, error="", n_recs=0
    valid_empty = struct.pack("<BidII", 1, 0, 0.0, 0, 0)
    # Trailing garbage byte after valid empty output must still be rejected
    with pytest.raises(ValueError):
        cpp.pack_metric_blobs_to_py(meta, [valid_empty + b"\x00"])
    # Valid empty output succeeds cleanly
    assert cpp.pack_metric_blobs_to_py(meta, [valid_empty]) == {}

    # Out-of-bounds map_idx / base_db_idx in trace_sim
    with pytest.raises((ValueError, TypeError)):
        cpp.trace_sim([], [], {"map_idx": 999, "base_db_idx": 0})

    # Non-positive / NaN subsample_ratio rejected in preload_native_resources
    with pytest.raises(ValueError):
        cpp.preload_native_resources([], [("/nonexistent.db", "0000000000000000", 0, 20.0, 0.0, -1.0, False)], 1)
    with pytest.raises(ValueError):
        cpp.preload_native_resources([], [("/nonexistent.db", "0000000000000000", 0, 20.0, 0.0, float("nan"), False)], 1)


def test_nm4_map_version_resolution(tmp_path: Path) -> None:
    """[NM-4] resolve_local_gpkg_path honors map_version before falling back to arbitrary dirs."""
    from interplan._fast.native_runner import resolve_local_gpkg_path

    city = "test-city"
    p_old = tmp_path / city / "1.0" / "map.gpkg"
    p_new = tmp_path / city / "9.12.1817" / "map.gpkg"
    p_old.parent.mkdir(parents=True)
    p_new.parent.mkdir(parents=True)
    p_old.write_bytes(b"old")
    p_new.write_bytes(b"new")

    assert resolve_local_gpkg_path(str(tmp_path), "9.12.1817", city) == str(p_new)
    assert resolve_local_gpkg_path(str(tmp_path), "1.0", city) == str(p_old)
    assert resolve_local_gpkg_path(str(tmp_path), "nuplan-maps-v1.0", city) == str(p_old)


def test_nm5_ewkb_z_srid_flags_in_native_map(tmp_path: Path) -> None:
    """[NM-5] C++ GPKG/WKB parser handles EWKB Z (0x80000000) and SRID (0x20000000) flags cleanly."""
    import interplan._fast_interplan_cpp as cpp

    gpkg = tmp_path / "ewkb_test.gpkg"
    conn = sqlite3.connect(str(gpkg))
    # Minimal GPKG schema for native_map.cpp
    conn.execute("CREATE TABLE lanes_polygons (fid INTEGER, lane_fid TEXT, lane_group_fid TEXT, geom BLOB)")
    conn.execute("CREATE TABLE lane_groups_polygons (fid INTEGER, geom BLOB)")
    conn.execute("CREATE TABLE lane_connectors (fid INTEGER, exit_lane_fid TEXT, entry_lane_fid TEXT, lane_group_connector_fid TEXT, speed_limit_mps REAL, geom BLOB)")
    conn.execute("CREATE TABLE lane_group_connectors (fid INTEGER, from_lane_group_fid TEXT, to_lane_group_fid TEXT, geom BLOB)")
    conn.execute("CREATE TABLE baseline_paths (fid INTEGER, lane_fid TEXT, lane_connector_fid TEXT, geom BLOB)")
    conn.execute("CREATE TABLE boundaries (fid INTEGER, geom BLOB)")
    conn.execute("CREATE TABLE lanes (fid INTEGER, lane_index INTEGER, left_boundary_fid TEXT, right_boundary_fid TEXT, speed_limit_mps REAL, left_lane_fid TEXT, right_lane_fid TEXT)")
    conn.execute("CREATE TABLE stop_polygons (fid INTEGER, stop_polygon_type_fid INTEGER, geom BLOB)")
    conn.execute("CREATE TABLE intersections (fid INTEGER, geom BLOB)")
    conn.execute("CREATE TABLE crosswalks (fid INTEGER, geom BLOB)")
    conn.execute("CREATE TABLE walkways (fid INTEGER, geom BLOB)")
    conn.execute("CREATE TABLE carpark_areas (fid INTEGER, geom BLOB)")
    conn.execute("CREATE TABLE generic_drivable_areas (fid INTEGER, geom BLOB)")

    # Build a GPKG header (8 bytes, little-endian, no envelope) + EWKB Polygon with Z + SRID=4326
    gpkg_hdr = b"GP\x00\x01" + struct.pack("<i", 4326)
    ewkb_type = 3 | 0x80000000 | 0x20000000  # Polygon + Z + SRID
    ring_pts = [(0.0, 0.0, 1.0), (10.0, 0.0, 1.0), (10.0, 4.0, 1.0), (0.0, 4.0, 1.0), (0.0, 0.0, 1.0)]
    wkb_poly = (
        struct.pack("<BII", 1, ewkb_type, 4326)
        + struct.pack("<II", 1, len(ring_pts))
        + b"".join(struct.pack("<ddd", x, y, z) for x, y, z in ring_pts)
    )
    # EWKB LineString with Z + SRID=4326
    ewkb_ls_type = 2 | 0x80000000 | 0x20000000
    ls_pts = [(0.0, 2.0, 1.0), (10.0, 2.0, 1.0)]
    wkb_ls = (
        struct.pack("<BII", 1, ewkb_ls_type, 4326)
        + struct.pack("<I", len(ls_pts))
        + b"".join(struct.pack("<ddd", x, y, z) for x, y, z in ls_pts)
    )
    conn.execute("INSERT INTO lane_groups_polygons VALUES (1, ?)", (gpkg_hdr + wkb_poly,))
    conn.execute("INSERT INTO lanes_polygons VALUES (1, '10', '1', ?)", (gpkg_hdr + wkb_poly,))
    conn.execute("INSERT INTO lanes VALUES (10, 1, '1', '2', 10.0, NULL, NULL)")
    conn.execute("INSERT INTO baseline_paths VALUES (1, '10', NULL, ?)", (gpkg_hdr + wkb_ls,))
    conn.execute("INSERT INTO boundaries VALUES (1, ?)", (gpkg_hdr + wkb_ls,))
    conn.execute("INSERT INTO boundaries VALUES (2, ?)", (gpkg_hdr + wkb_ls,))
    conn.commit()
    conn.close()

    load_ms = cpp.preload_native_resources([str(gpkg)], [], 1)
    assert isinstance(load_ms, float) and load_ms >= 0.0


def test_bmb1_scenario_dependent_selected_metrics_and_no_cfg_mutation(tmp_path: Path) -> None:
    """[BMB-1a/b] selected_metrics works for scenario-dependent high-level metrics without mutating cfg."""
    from interplan.planning.script.builders.benchmark_metric_builder import build_metrics_engines

    cfg = OmegaConf.create(
        {
            "output_dir": str(tmp_path),
            "metric_dir": "metrics",
            "selected_simulation_metrics": [
                "ego_progress_along_expert_route",
                "ego_sorts_construction_zone",
            ],
            "simulation_metric": {
                "low_level": {
                    "ego_progress_along_expert_route": {
                        "_target_": "nuplan.planning.metrics.evaluation_metrics.common.ego_progress_along_expert_route.EgoProgressAlongExpertRouteStatistics",
                        "name": "ego_progress_along_expert_route",
                        "category": "Dynamics",
                        "score_progress_threshold": 2.0,
                    }
                },
                "high_level": {},
                "approaching_construction_zone": {
                    "ego_sorts_construction_zone": {
                        "_target_": "interplan.planning.metrics.evaluation_metrics.scenario_dependent.ego_sorts_obstacle.EgoSortsObstacleStatistics",
                        "name": "ego_sorts_construction_zone",
                        "category": "Dynamics",
                        "obstacle_type": "cone",
                        "required_metrics": {
                            "ego_progress_along_expert_route_metric": "ego_progress_along_expert_route"
                        },
                    }
                },
            },
        }
    )
    sc1 = SimpleNamespace(scenario_type="approaching_construction_zone")
    for fast_flag in ("0", "1"):
        with _temp_env(NUPLAN_FAST=fast_flag):
            engines = build_metrics_engines(cfg, [sc1])
            assert "approaching_construction_zone" in engines
            names = [m.name for m in engines["approaching_construction_zone"].metrics]
            assert "ego_sorts_construction_zone" in names
            # Verify cfg was NOT mutated (required_metrics still intact)
            assert "required_metrics" in cfg.simulation_metric.approaching_construction_zone.ego_sorts_construction_zone


def test_mp1_preprocess_scenario_filter_preserves_matching_list() -> None:
    """[MP-1] preprocess_scenario_filter does not clobber valid matching scenario_specifics list."""
    from interplan.planning.utils.modifications_preprocessing import preprocess_scenario_filter

    cfg = SimpleNamespace(
        scenario_filter=SimpleNamespace(
            scenario_tokens=["5016a2a4ad1350d6"],
            modifications=SimpleNamespace(scenario_specifics=[["dmgl"]]),
        )
    )
    preprocess_scenario_filter(cfg)
    assert cfg.scenario_filter.scenario_tokens == ["5016a2a4ad1350d6"]
    assert cfg.scenario_filter.modifications.scenario_specifics == [["dmgl"]]


def test_me1_ego_sorts_obstacle_empty_and_unknown_type() -> None:
    """[ME-1] EgoSortsObstacleStatistics handles empty obstacle lists and unknown obstacle_type cleanly."""
    from interplan.planning.metrics.evaluation_metrics.scenario_dependent.ego_sorts_obstacle import (
        EgoSortsObstacleStatistics,
    )

    vp = VehicleParameters(
        vehicle_name="test",
        vehicle_type="test",
        width=2.0,
        front_length=4.0,
        rear_length=1.0,
        cog_position_from_rear_axle=1.5,
        wheel_base=3.0,
        height=1.5,
    )
    e0 = EgoState.build_from_center(
        StateSE2(0.0, 0.0, 0.0), StateVector2D(0.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(0), vp
    )
    e1 = EgoState.build_from_center(
        StateSE2(10.0, 0.0, 0.0), StateVector2D(0.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(100000), vp
    )
    prog_metric = SimpleNamespace(
        results=[SimpleNamespace(statistics=[SimpleNamespace(value=0.5)])]
    )
    sc = SimpleNamespace(
        get_expert_ego_trajectory=lambda: [e0, e1],
        initial_tracked_objects=DetectionsTracks(TrackedObjects([])),
        agents_modifier=SimpleNamespace(pedestrians_list=[]),
        scenario_name="sc",
        log_name="log",
        scenario_type="approaching_construction_zone",
    )
    for obs_type in ("cone", "stopped_vehicle", "pedestrian", "cones"):
        metric = EgoSortsObstacleStatistics(
            name="test_sorts",
            category="Dynamics",
            obstacle_type=obs_type,
            ego_progress_along_expert_route_metric=prog_metric,  # type: ignore[arg-type]
        )
        res = metric.compute(history=SimpleNamespace(), scenario=sc)  # type: ignore[arg-type]
        assert len(res) == 1
        assert res[0].statistics[0].value is True


def test_lctg1_unreachable_goal_and_queue_id_dedup() -> None:
    """[LCTG-1] compute_score handles None lane changes and BFS deduplicates queue by lane ID."""
    from interplan.planning.metrics.evaluation_metrics.common.lane_changes_to_goal import (
        LaneChangesToGoalStatistics,
    )

    m = LaneChangesToGoalStatistics(name="lane_changes_to_goal", category="Planning")
    m.initial_number_of_lane_changes_to_goal = 2
    m.number_of_lane_changes_to_goal = None
    assert m.compute_score(scenario=None, metric_statistics=[]) == 0.0  # type: ignore[arg-type]

    # Diamond adjacency graph: verify queue deduplication avoids infinite loop / duplicate expansion
    n0 = SimpleNamespace(id="L0", parent=None)
    n1 = SimpleNamespace(id="L1", parent=None)
    n2 = SimpleNamespace(id="L2", parent=None)
    rb = SimpleNamespace(interior_edges=[n0, n1, n2])
    n0.parent = n1.parent = n2.parent = rb

    adj_calls = []

    def fake_adj(lane):
        adj_calls.append(lane.id)
        if lane.id == "L0":
            return (n1, n1)  # duplicate neighbor
        if lane.id == "L1":
            return (n0, n2)
        return (n1, None)

    m.get_adjacent_lanes = fake_adj  # type: ignore[method-assign]
    assert m.get_number_of_lane_changes_to_goal(n2, n0) == 2
    assert adj_calls.count("L1") == 1


def test_bfs1_lane_goal_preserves_found_target_edge() -> None:
    """[BFS-1] BreadthFirstSearch (lane goal) does not overwrite end_edge after path_found=True."""
    from nuplan.common.maps.nuplan_map.lane import NuPlanLane

    from interplan.planning.simulation.planner.utils.breadth_first_search_lane_goal import (
        BreadthFirstSearch,
    )

    class _FakeLane(NuPlanLane):
        def __init__(self, lid: str, rb_id: str, idx: int) -> None:
            self._lid = lid
            self._rb_id = rb_id
            self._idx = idx
            self._out: List[Any] = []
            self._parent = SimpleNamespace(id=rb_id)

        @property
        def id(self) -> str:
            return self._lid

        @property
        def index(self) -> int:
            return self._idx

        @property
        def parent(self):
            return self._parent

        @property
        def outgoing_edges(self):
            return self._out

        def get_roadblock_id(self) -> str:
            return self._rb_id

    l_start = _FakeLane("l0", "rb0", 1)
    l_alt = _FakeLane("l_alt", "rb1", 1)
    l_target = _FakeLane("l_target", "rb1", 2)
    l_extra = _FakeLane("l_extra", "rb2", 1)
    l_start._out = [l_alt]
    l_alt._out = [l_extra]

    bfs = BreadthFirstSearch(l_start, ["l0", "l_alt", "l_target", "l_extra"])
    path, found, lc = bfs.search(l_target, target_depth=3)
    assert found is True
    assert lc is True
    assert [e.id for e in path] == ["l0", "l_target"]


def test_p4_filter_agents_huge_utm_coords_no_overflow() -> None:
    """[P-4] Exact radius boundary check scales by max(|ax|, |ay|, |ex|, |ey|, r) without OverflowError."""
    from interplan.planning.simulation.observation.idm.idm_modified_agent_manager import IDMAgentManager

    vp = VehicleParameters(
        vehicle_name="test",
        vehicle_type="test",
        width=2.0,
        front_length=4.0,
        rear_length=1.0,
        cog_position_from_rear_axle=1.5,
        wheel_base=3.0,
        height=1.5,
    )
    ego = EgoState.build_from_center(
        StateSE2(1e200, 0.0, 0.0), StateVector2D(0.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(0), vp
    )
    fake_agent = SimpleNamespace(
        _requires_state_update=False,
        _fast_state_exact=True,
        _is_stopped=True,
        _fast_pose_x=1e200,
        _fast_pose_y=100.0,
        _path=None,
    )
    occ = STRTreeOccupancyMap({"a1": Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])})
    mgr = IDMAgentManager({"a1": fake_agent}, occ, MagicMock(), "DEFAULT")  # type: ignore[arg-type]
    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE="math_exact"):
        mgr._filter_agents_out_of_range(ego, radius=100.0, fast_mode=True, exact_mode=True)
    assert "a1" in mgr.agents


def test_new4_1_idm_agent_predictions_cache_invalidation() -> None:
    """[NEW-4.1] Calling get_agent_with_planned_trajectory(0, 0.0) after (5, 0.5) drops stale predictions."""
    from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import (
        AgentBehavior,
        ModifiedSceneObjectMetadata,
    )
    from interplan.planning.simulation.observation.idm.modified_idm_agent import IDMAgent

    path = create_path_from_se2([StateSE2(float(i), 0.0, 0.0) for i in range(30)])
    route = [SimpleNamespace(id="lane_0", baseline_path=SimpleNamespace(discrete_path=[StateSE2(float(i), 0.0, 0.0) for i in range(30)]))]
    for beh in (AgentBehavior.DEFAULT, AgentBehavior.STOPPED):
        meta = ModifiedSceneObjectMetadata(1000, "t", 1, "tok", "vehicle", behavior=beh)
        init = IDMInitialState(
            metadata=meta,
            tracked_object_type=TrackedObjectType.VEHICLE,
            box=OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.5, 2.0, 1.5),
            velocity=StateVector2D(5.0, 0.0),
            path_progress=0.0,
            predictions=[],
        )
        ag = IDMAgent(0, init, route, IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 20.0, _prebuilt_path=path)  # type: ignore[arg-type]
        with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE="algo_exact"):
            st_pred = ag.get_agent_with_planned_trajectory(5, 0.5)
            assert len(st_pred.predictions) == 1
            assert len(st_pred.predictions[0].valid_waypoints) == 6
            st_no_pred = ag.get_agent_with_planned_trajectory(0, 0.0)
            assert len(st_no_pred.predictions) == 0
        with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE="math_exact"):
            st_pred2 = ag.get_agent_with_planned_trajectory(3, 0.5)
            assert len(st_pred2.predictions) == 1
            assert len(st_pred2.predictions[0].valid_waypoints) == 4
            st_no_pred2 = ag.get_agent_with_planned_trajectory(0, 0.0)
            assert len(st_no_pred2.predictions) == 0


def test_new4_2_4_3_idm_agents_behavior_default_and_ranges_per_type() -> None:
    """[NEW-4.2/4.3] Valid default IDM_agents_behavior, TrackedObjects._ranges_per_type intact, strict behavior check."""
    from interplan.planning.simulation.observation.idm.idm_modified_agent_manager import (
        IDMAgentsBehavior,
    )
    from interplan.planning.simulation.observation.idm_modified_agents import IDMAgents

    v1 = _make_agent("v1", 0.0, 0.0, 0.0, 1.0, 0.0, TrackedObjectType.VEHICLE)
    p1 = _make_agent("p1", 1.0, 0.0, 0.0, 0.0, 0.0, TrackedObjectType.PEDESTRIAN)
    p2 = _make_agent("p2", 2.0, 0.0, 0.0, 0.0, 0.0, TrackedObjectType.PEDESTRIAN)
    c1 = StaticObject(
        TrackedObjectType.TRAFFIC_CONE,
        OrientedBox(StateSE2(3.0, 0.0, 0.0), 0.5, 0.5, 0.5),
        SceneObjectMetadata(1000, "tc1", 2, "c1", "traffic_cone"),
    )

    sc = SimpleNamespace(initial_ego_state=None, agents_modifier=None)
    obs = IDMAgents(
        target_velocity=10.0,
        min_gap_to_lead_agent=1.0,
        headway_time=1.5,
        accel_max=1.0,
        decel_max=2.0,
        open_loop_detections_types=["TRAFFIC_CONE"],
        scenario=sc,  # type: ignore[arg-type]
    )
    assert obs.IDM_agents_behavior == "ASSERTIVE"
    assert IDMAgentsBehavior[obs.IDM_agents_behavior.upper()] is IDMAgentsBehavior.ASSERTIVE

    obs._idm_agent_manager = SimpleNamespace(
        get_active_agents=lambda it, ns, st: DetectionsTracks(TrackedObjects([v1, p1]))
    )
    obs._get_open_loop_track_objects = lambda it: [c1, p2]  # type: ignore[method-assign]
    det = obs.get_observation()
    peds = det.tracked_objects.get_tracked_objects_of_type(TrackedObjectType.PEDESTRIAN)
    assert sorted(p.track_token for p in peds) == ["p1", "p2"]


def test_new1_p5_constant_velocity_math_exact_global_frame() -> None:
    """[NEW-1/P-5] In math_exact, global agent velocity is not double-rotated by +heading."""
    from interplan.planning.utils.agent_utils import (
        get_agent_constant_velocity_flat_buffer,
        get_agent_constant_velocity_geometry,
        get_agent_constant_velocity_path,
        get_agent_constant_velocity_vertices,
    )

    north_agent = _make_agent("n", 0.0, 0.0, math.pi / 2.0, 0.0, 10.0, length=5.0, width=2.0)
    west_agent = _make_agent("w", 0.0, 0.0, math.pi, -10.0, 0.0, length=5.0, width=2.0)

    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE="math_exact"):
        v_n = get_agent_constant_velocity_vertices(north_agent, 3.0)
        assert v_n[-1, 0] == pytest.approx(0.0, abs=1e-9)
        assert v_n[-1, 1] == pytest.approx(32.5, abs=1e-9)

        v_w = get_agent_constant_velocity_vertices(west_agent, 3.0)
        assert v_w[-1, 0] == pytest.approx(-32.5, abs=1e-9)
        assert v_w[-1, 1] == pytest.approx(0.0, abs=1e-9)

        p_n = get_agent_constant_velocity_path(north_agent, 3.0)
        assert p_n[-1].y == pytest.approx(32.5, abs=1e-9)

        g_n = get_agent_constant_velocity_geometry(north_agent, 3.0)
        assert g_n.bounds[3] > 32.0 and g_n.bounds[0] > -2.5

        f_n = get_agent_constant_velocity_flat_buffer(north_agent, 2.0)
        assert f_n.bounds[3] > 22.0 and f_n.bounds[0] > -2.5


def test_new3_idm_mobil_planner_invariants() -> None:
    """[NEW-3.3/3.4 & IMP-1.1] timestamp_us stays int, bicycle follower safe, underscore red-light IDs work."""
    from nuplan.common.maps.maps_datatypes import TrafficLightStatusData, TrafficLightStatusType

    from interplan.planning.simulation.planner.idm_mobil_planner import IDMMobilPlanner

    vp = VehicleParameters(
        vehicle_name="test",
        vehicle_type="test",
        width=2.0,
        front_length=4.0,
        rear_length=1.0,
        cog_position_from_rear_axle=1.5,
        wheel_base=3.0,
        height=1.5,
    )
    ego0 = EgoState.build_from_center(
        StateSE2(0.0, 0.0, 0.0), StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(100_000), vp
    )
    ego1 = EgoState.build_from_center(
        StateSE2(0.5, 0.0, 0.0), StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(200_000), vp
    )
    planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 2.0, 16, 0.5, 30.0, 0.1, 0.1, True)
    for ff in (False, True):
        v_prev = _make_agent("v1", 0.0, 0.0, 0.0, 5.0, 0.0)
        v_cur = _make_agent("v1", 0.5, 0.0, 0.0, 5.0, 0.0)
        obs0 = DetectionsTracks(TrackedObjects([v_prev]))
        obs1 = DetectionsTracks(TrackedObjects([v_cur]))
        cur_in = SimpleNamespace(
            history=SimpleNamespace(
                current_state=(ego1, obs1),
                ego_states=[ego0, ego1],
                observations=[obs0, obs1],
            )
        )
        planner.update_observations(cur_in, fast_mode=ff)
        assert isinstance(v_cur.metadata.timestamp_us, int)
        assert v_cur.metadata.timestamp_us == 200_000

    # NEW-3.3: bicycle follower without past_trajectory does not raise AttributeError
    bike = _make_agent("b1", -5.0, 0.0, 0.0, 3.0, 0.0, TrackedObjectType.BICYCLE)
    planner._step_prev_obs = None
    planner._step_prev_ego_time_s = 0.1
    pv, pt = planner._get_follower_prev_vel_and_time_s(bike)
    assert pv == pytest.approx(3.0)
    assert pt == pytest.approx(0.1)

    # NEW-3.4: slow-mode red-light annotation handles underscore IDs like "lc_42"
    inc = SimpleNamespace(parent=SimpleNamespace(id="rb_route"), outgoing_edges=[])
    lc_42 = SimpleNamespace(
        id="lc_42",
        parent=SimpleNamespace(id="rb_other"),
        incoming_edges=[inc],
        polygon=Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
    )
    lc_43 = SimpleNamespace(id="lc_43")
    inc.outgoing_edges = [lc_42, lc_43]
    planner._map_api = SimpleNamespace(get_map_object=lambda lid, _layer: lc_42 if lid == "lc_42" else None)
    planner._candidate_lane_edge_ids = ["l1"]
    planner._route_roadblock_id_set = {"rb_route"}
    planner._lc_cache = {}
    occ = STRTreeOccupancyMap({})
    planner._annotate_occupancy_map(
        [TrafficLightStatusData(TrafficLightStatusType.RED, "lc_42", TimePoint(0))],
        occ,
        fast_mode=False,
    )
    # lc_42 is non-route and parallel lc_43 is NOT red -> must be removed in slow mode too!
    assert "red_light_lc_42" not in occ.get_all_ids()


def test_mns2_new5_1_am1_am2_scenario_and_modifier_invariants() -> None:
    """[MNS-2, NEW-5.1, AM-1, AM-2, SE-8] Float goal_location, search_route_to_goal, acomf, density, speed."""
    from interplan.planning.scenario_builder.nuplan_db.modified_nuplan_scenario import (
        ModifiedNuPlanScenario,
    )
    from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import (
        AgentBehavior,
        AgentsModifier,
    )

    # MNS-2: goal_location parsed as floats; _init_modification_fields(None) safe
    sc = object.__new__(ModifiedNuPlanScenario)
    sc._initial_lidar_token = "tok0"
    with _temp_env(NUPLAN_FAST="1"):
        sc._init_modification_fields(None, lazy_init=True)
    assert sc.goal_location is None
    with _temp_env(NUPLAN_FAST="1"):
        sc._init_modification_fields(
            {
                "goal": "l",
                "modification_details_dictionary": {"tok0": {"goal": {"left": "664444.96, 3998088.68"}}},
            },
            lazy_init=True,
        )
    assert isinstance(sc.goal_location.x, float) and isinstance(sc.goal_location.y, float)
    assert sc.goal_location.x + 1.0 == pytest.approx(664445.96)

    # NEW-5.1: search_route_to_goal preserves earlier path_found=True when later edge fails
    e0, e1 = SimpleNamespace(id="e0"), SimpleNamespace(id="e1")
    rb = SimpleNamespace(interior_edges=[e0, e1])
    responses = iter([(["e0", "g"], True, True), (["e1"], False, False)])
    with patch(
        "interplan.planning.scenario_builder.nuplan_db.modified_nuplan_scenario.BreadthFirstSearch"
    ) as mock_bfs:
        mock_bfs.return_value.search.side_effect = lambda *_a, **_k: next(responses)
        plan, found = sc.search_route_to_goal(rb, SimpleNamespace(id="g"), ["e0", "e1", "g"], 3)
    assert found is True
    assert plan == ["e0", "g"]

    # AM-1 & AM-2 & SE-8
    am = object.__new__(AgentsModifier)
    am.tracked_objects = TrackedObjects([])
    am._ext_occ_map = None
    am._ext_occ_entries = None
    with pytest.raises(ValueError):
        am.delete_percentage_of_agents(5)
    with pytest.raises(AssertionError):
        am.spawn_agents("invalid_density")

    vp = VehicleParameters(
        vehicle_name="test",
        vehicle_type="test",
        width=2.0,
        front_length=4.0,
        rear_length=1.0,
        cog_position_from_rear_axle=1.5,
        wheel_base=3.0,
        height=1.5,
    )
    ego = EgoState.build_from_center(
        StateSE2(0.0, 0.0, 0.0), StateVector2D(4.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(0), vp
    )
    ex_agent = _make_agent("ex", 0.0, 0.0, 0.0, 0.0, 0.0)
    with (
        patch.object(AgentsModifier, "get_tracked_objects_from_db_at_iteration", return_value=[]),
        patch.object(AgentsModifier, "get_example_agent", return_value=ex_agent),
    ):
        am1 = AgentsModifier({"accel_max": 3.5}, MagicMock(), "f.db", ["tok0"], {}, ego_lane=MagicMock(), ego_state=ego)
        assert am1.acomf == 3.5
        am2 = AgentsModifier({"decel_max": 2.5}, MagicMock(), "f.db", ["tok0"], {}, ego_lane=MagicMock(), ego_state=ego)
        assert am2.acomf == 1

    # math_exact honors explicit speed in global frame
    am1.tracked_objects = TrackedObjects([])
    am1._ext_occ_entries = []
    am1.deleted_agents = []
    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE="math_exact"):
        am1.add_agent_in_location(StateSE2(10.0, 20.0, math.pi / 2.0), speed=7.5, behavior=AgentBehavior.DEFAULT)
    spawned = am1.tracked_objects.tracked_objects[0]
    assert spawned.velocity.x == pytest.approx(0.0, abs=1e-9)
    assert spawned.velocity.y == pytest.approx(7.5, abs=1e-9)


def test_cnr_cz1_hardware_autotune_and_lazy_proxies() -> None:
    """[CNR-2, CNR-3, CZ-1, NEW-6.1] CUDA detection via _device_spec, all-planner checks, NuPlanMap proxy, deepcopy/pickle."""
    from interplan._fast.custom_native_runner import (
        _full_vp_key,
        _LazyDetectionsTracks,
        _LazyNativeMapProxy,
        _pack_planner_report_data,
        _unpack_planner_report_data,
    )
    from interplan._fast.hardware_autotune import (
        _planner_uses_cuda,
        resolve_custom_execution_plan,
    )

    class _FakeMLPlanner:
        def __init__(self, dev_spec: str) -> None:
            self._model_loader = SimpleNamespace(_device_spec=dev_spec)

    assert _planner_uses_cuda(_FakeMLPlanner("cuda:0")) is True
    assert _planner_uses_cuda(_FakeMLPlanner("cpu")) is False

    # Shared unpicklable planner must route to sequential (NEVER thread_pool!)
    class _UnpicklablePlanner:
        def __reduce__(self):
            raise TypeError("cannot pickle")

    shared_p = _UnpicklablePlanner()
    runners = [SimpleNamespace(planner=shared_p), SimpleNamespace(planner=shared_p)]
    with patch("interplan._fast.hardware_autotune.is_fork_safe", return_value=False):
        plan = resolve_custom_execution_plan(runners, worker=None, num_gpus=0, num_cpus=4)
    assert plan.backend == "sequential"

    # Second distinct runner using CUDA is detected (not just runners[0]!)
    p_cpu = _FakeMLPlanner("cpu")
    p_gpu = _FakeMLPlanner("cuda:0")
    mixed_runners = [SimpleNamespace(planner=p_cpu), SimpleNamespace(planner=p_gpu)]
    with patch("interplan._fast.hardware_autotune.is_fork_safe", return_value=True):
        plan_gpu = resolve_custom_execution_plan(mixed_runners, worker=None, num_gpus=1, num_cpus=4)
    assert plan_gpu.backend == "gpu_pipeline"

    # CNR-3: _full_vp_key differentiates wheel_base / vehicle_name
    vp1 = VehicleParameters(
        width=2.0,
        front_length=4.0,
        rear_length=1.0,
        cog_position_from_rear_axle=1.5,
        wheel_base=2.8,
        vehicle_name="v1",
        vehicle_type="sedan",
        height=1.5,
    )
    vp2 = VehicleParameters(
        width=2.0,
        front_length=4.0,
        rear_length=1.0,
        cog_position_from_rear_axle=1.5,
        wheel_base=3.2,
        vehicle_name="v2",
        vehicle_type="bus",
        height=1.5,
    )
    assert _full_vp_key(vp1) != _full_vp_key(vp2)

    # CZ-1: _LazyNativeMapProxy is a NuPlanMap subclass
    proxy = _LazyNativeMapProxy("city", MagicMock(), "/tmp/none.gpkg")
    assert isinstance(proxy, NuPlanMap)

    # CZ-1: _LazyDetectionsTracks returns exact DetectionsTracks identity (required by external
    # planners such as ZhengYinan-AIR/Diffusion-Planner checking `type(obs) == DetectionsTracks`),
    # stays lazy before first .tracked_objects read, and supports deepcopy/pickle & mutation detach.
    calls = []
    fake_cpp = SimpleNamespace(
        session_materialize_obs=lambda _cap, _fk, _fi, _types: (
            calls.append((_fk, _fi))
            or TrackedObjects([_make_agent("a0", 1.0, 2.0, 0.0, 3.0, 0.0)])
        )
    )
    cap_obj = object()
    ldt = _LazyDetectionsTracks(fake_cpp, cap_obj, 1, 0)
    assert type(ldt) is DetectionsTracks
    assert type(ldt) == DetectionsTracks  # noqa: E721
    assert isinstance(ldt, DetectionsTracks)
    assert ldt._cpp is fake_cpp
    assert ldt._cap is cap_obj
    assert calls == []
    ldt_dc = copy.deepcopy(ldt)
    assert type(ldt_dc) is DetectionsTracks
    assert len(ldt_dc.tracked_objects.tracked_objects) == 1
    assert len(calls) == 1
    assert ldt._cpp is None and ldt._cap is None
    ldt_pk = pickle.loads(pickle.dumps(ldt))
    assert type(ldt_pk) is DetectionsTracks
    assert len(ldt_pk.tracked_objects.tracked_objects) == 1
    # Reassignment before materialization detaches native _cpp/_cap without materializing
    ldt_mut = _LazyDetectionsTracks(fake_cpp, cap_obj, 1, 1)
    empty_to = TrackedObjects([])
    ldt_mut.tracked_objects = empty_to
    assert ldt_mut._cpp is None and ldt_mut._cap is None
    assert ldt_mut.tracked_objects is empty_to
    assert len(calls) == 1

    # CZ-1: MLPlannerReport lossless pack/unpack
    ml_rep = MLPlannerReport(
        compute_trajectory_runtimes=[0.01, 0.02],
        feature_building_runtimes=[0.003, 0.004],
        inference_runtimes=[0.005, 0.006],
    )
    packed = _pack_planner_report_data(ml_rep)
    unpacked = _unpack_planner_report_data(packed)
    assert isinstance(unpacked, MLPlannerReport)
    assert unpacked.feature_building_runtimes == [0.003, 0.004]
    assert unpacked.inference_runtimes == [0.005, 0.006]


def test_sim1_math_exact_pickle_idempotent_and_db1_native_disabled() -> None:
    """[SIM-1, DB-1] math_exact keeps Simulation pickle idempotent and disables native C++ batch runners."""
    from interplan._fast.custom_native_runner import execute_native_custom_batch
    from interplan._fast.native_runner import execute_native_interplan_batch
    from interplan.planning.simulation.interplan_simulation import Simulation

    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE="math_exact"):
        assert execute_native_interplan_batch([], Simulation, worker=None) is None
        assert (
            execute_native_custom_batch(
                [],
                Simulation,
                worker=None,
                num_gpus=None,
                num_cpus=None,
                exit_on_failure=False,
                verbose=False,
                cpp=None,
                resolve_gpkg_fn=lambda *_: None,
                extract_metrics_spec_fn=lambda *_: None,
                deliver_metrics_fn=lambda *_: None,
            )
            is None
        )

        setup = SimpleNamespace(
            time_controller=SimpleNamespace(),
            observations=SimpleNamespace(),
            ego_controller=SimpleNamespace(),
            scenario=SimpleNamespace(database_interval=0.1, map_api=None, get_mission_goal=lambda: None),
        )
        sim = Simulation(setup, callback=None, simulation_history_buffer_duration=2.0)  # type: ignore[arg-type]
        cls, args = sim.__reduce__()
        assert cls is Simulation
        assert args[2] == pytest.approx(2.0)
        sim2 = cls(*args)
        assert sim2._history_buffer_size == sim._history_buffer_size
        assert sim2._simulation_history_buffer_duration == pytest.approx(sim._simulation_history_buffer_duration)


def test_scenario_utils_amount_of_agents_and_special_to_string() -> None:
    """[SE-8, NEW-5.2] add_scenario_specifics('a5') stores fraction 0.5 and to_string() preserves combined mods."""
    from interplan.planning.scenario_builder.scenario_modifier.agents_modifier import AgentsModifier
    from interplan.planning.scenario_builder.scenario_utils import ModificationsSerializableDictionary

    m_a5 = ModificationsSerializableDictionary({})
    m_a5.add_scenario_specifics("a5")
    assert m_a5.dictionary["amount_of_agents"] == pytest.approx(0.5)
    assert m_a5.to_string() == "a5"

    am = object.__new__(AgentsModifier)
    am.tracked_objects = TrackedObjects([_make_agent(f"v{i}", float(i * 5), 0.0, 0.0, 0.0, 0.0) for i in range(4)])
    am._ext_occ_map = None
    am._ext_occ_entries = None
    am.delete_percentage_of_agents(m_a5.dictionary["amount_of_agents"])
    assert len(am.tracked_objects.tracked_objects) == 2

    m_s1 = ModificationsSerializableDictionary({})
    m_s1.add_scenario_specifics("s1")
    assert m_s1.to_string() == "s1"

    # special_scenario intentionally canonicalizes to "s<N>" because ModifiedNuPlanScenario expands
    # special_scenario_config into self.modification while preserving "<token>-s<N>" scenario_name.
    m_dls1 = ModificationsSerializableDictionary({})
    m_dls1.add_scenario_specifics("dls1")
    assert m_dls1.to_string() == "s1"


def test_open_loop_pedestrian_dedup_and_amount_of_agents_builder() -> None:
    """[I-E, SE-8] Open-loop pedestrians are not duplicated; math_exact amount_of_agents retains raw Agent vehicles."""
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

    from interplan.planning.simulation.observation.idm.idm_modified_agents_builder import build_idm_agents
    from interplan.planning.simulation.observation.idm_modified_agents import IDMAgents

    ego = EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(0.0, 0.0, 0.0),
        vehicle_parameters=get_pacifica_parameters(),
        rear_axle_velocity_2d=StateVector2D(0.0, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
        tire_steering_angle=0.0,
        time_point=TimePoint(0),
    )
    ped = Agent(
        tracked_object_type=TrackedObjectType.PEDESTRIAN,
        oriented_box=OrientedBox(StateSE2(5.0, 2.0, 0.0), 0.8, 0.8, 1.7),
        velocity=StateVector2D(1.0, 0.0),
        metadata=SceneObjectMetadata(0, "p1", 0, "p1"),
    )
    bar = Agent(
        tracked_object_type=TrackedObjectType.BARRIER,
        oriented_box=OrientedBox(StateSE2(10.0, 2.0, 0.0), 1.0, 1.0, 1.0),
        velocity=StateVector2D(0.0, 0.0),
        metadata=SceneObjectMetadata(0, "b1", 0, "b1"),
    )
    dummy_sc = SimpleNamespace(
        agents_modifier=None,
        get_tracked_objects_at_iteration=lambda _i: DetectionsTracks(TrackedObjects([bar, ped])),
        _fast_get_tracked_objects_of_types_at_iteration=lambda _i, types: [
            o for t in types for o in [bar, ped] if o.tracked_object_type == t
        ],
    )
    obs = object.__new__(IDMAgents)
    obs._scenario = dummy_sc
    obs._open_loop_detections_types = [TrackedObjectType.BARRIER, TrackedObjectType.PEDESTRIAN]
    obs.current_iteration = 0
    obs.ego_state = ego
    for fast_v in ("0", "1"):
        with _temp_env(NUPLAN_FAST=fast_v):
            got = obs._get_open_loop_track_objects(0)
            assert len(got) == 2

    # SE-8: raw Agent vehicles retained when modification has amount_of_agents under math_exact
    raw_veh = _make_agent("raw_v1", 20.0, 0.0, 0.0, 5.0, 0.0)
    fake_lane = SimpleNamespace(
        id="lane_1",
        speed_limit_mps=10.0,
        baseline_path=SimpleNamespace(
            discrete_path=[StateSE2(0.0, 0.0, 0.0), StateSE2(20.0, 0.0, 0.0), StateSE2(40.0, 0.0, 0.0)],
            get_nearest_pose_from_position=lambda _pt: StateSE2(20.0, 0.0, 0.0),
        ),
    )
    sc_amt = SimpleNamespace(
        modification={"amount_of_agents": 0.5},
        map_api=MagicMock(),
        initial_ego_state=ego,
        initial_tracked_objects=DetectionsTracks(TrackedObjects([raw_veh])),
        get_ego_state_at_iteration=lambda _i: ego,
    )
    with (
        patch(
            "interplan.planning.simulation.observation.idm.idm_modified_agents_builder._get_starting_segment_fast",
            return_value=(fake_lane, 20.0, StateSE2(20.0, 0.0, 0.0)),
        ),
        _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE="math_exact"),
    ):
        agents_exact, _ = build_idm_agents(
            target_velocity=10.0,
            min_gap_to_lead_agent=1.0,
            headway_time=1.5,
            accel_max=1.0,
            decel_max=2.0,
            minimum_path_length=20.0,
            scenario=sc_amt,
            open_loop_detections_types=[],
        )
        assert "raw_v1" in agents_exact
    with (
        patch(
            "interplan.planning.simulation.observation.idm.idm_modified_agents_builder._get_starting_segment_fast",
            return_value=(fake_lane, 20.0, StateSE2(20.0, 0.0, 0.0)),
        ),
        _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE="algo_exact"),
    ):
        agents_algo, _ = build_idm_agents(
            target_velocity=10.0,
            min_gap_to_lead_agent=1.0,
            headway_time=1.5,
            accel_max=1.0,
            decel_max=2.0,
            minimum_path_length=20.0,
            scenario=sc_amt,
            open_loop_detections_types=[],
        )
        assert "raw_v1" not in agents_algo
