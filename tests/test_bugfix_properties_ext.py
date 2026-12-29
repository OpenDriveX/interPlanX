"""Extended randomized property-based tests covering INTERPLANX-BUG-36 through INTERPLANX-BUG-60.

Companion module to tests/test_bugfix_properties.py (split cleanly below 4,500 lines/file),
importing composable strategies from tests._prop_testing.
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import os
import pickle
import random
import sqlite3
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, List, Optional, Tuple
from unittest.mock import MagicMock

import numpy as np
import pytest
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import (
    Point2D,
    StateSE2,
    StateVector2D,
    TimePoint,
)
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import (
    SemanticMapLayer,
    TrafficLightStatusData,
    TrafficLightStatusType,
)
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioExtractionInfo
from nuplan.planning.simulation.callback.abstract_callback import AbstractCallback
from nuplan.planning.simulation.controller.perfect_tracking import PerfectTrackingController
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.main_callback.metric_file_callback import MetricFileCallback
from nuplan.planning.simulation.observation.abstract_observation import AbstractObservation
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import (
    PlannerInitialization,
    PlannerInput,
)
from nuplan.planning.simulation.runner.runner_report import RunnerReport
from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import (
    SimulationIteration,
)
from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import (
    StepSimulationTimeController,
)
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from shapely.geometry import LineString, Polygon

from interplan._fast._cow_zygote import (
    CowZygoteClient,
    _sync_child_env,
    _wait_single_thread,
)
from interplan._fast._forkserver_worker import (
    _WORKER_MAP_CACHE,
    _build_worker_history_buffer,
    _get_worker_imports,
)
from interplan._fast.custom_native_runner import (
    _PY_EGO_TYPES,
    _PY_OBS_TYPES,
    _TL_ENUMS,
    _build_history_buffer_from_session,
    _extract_traj_step_args,
    _run_gpu_pipeline_batch,
    execute_native_custom_batch,
    is_verified_noop_log_callback,
)
from interplan._fast.hardware_autotune import (
    CustomExecutionPlan,
    resolve_custom_execution_plan,
)
from interplan._fast.native_runner import (
    _deliver_native_metric_blobs,
    _extract_metrics_spec,
    _resolve_direct_parquet_output_dir,
    _resolve_native_thread_count,
    direct_parquet_handoff_context,
    get_interplan_cpp,
    resolve_local_gpkg_path,
)
from interplan.planning.metrics.evaluation_metrics.common.lane_changes_to_goal import (
    LaneChangesToGoalStatistics,
)
from interplan.planning.scenario_builder.nuplan_db.modified_nuplan_scenario import (
    ModifiedNuPlanScenario,
)
from interplan.planning.scenario_builder.scenario_utils import (
    ModificationsSerializableDictionary as ModDict,
)
from interplan.planning.simulation.interplan_simulation import (
    Simulation,
    _install_legacy_nuplan_executor_hook,
)
from interplan.planning.simulation.observation.idm.idm_modified_agents_builder import (
    build_idm_agents,
)
from interplan.planning.simulation.planner.idm_mobil_planner import IDMMobilPlanner
from interplan.tracking import (
    _TRACKIO_DIR_MODULES,
    log_eval_summary_trackio,
)
from tests._fixtures import (
    build_connected_nuplan_map,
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
from tests.test_bugfix_properties import (
    _make_full_synthetic_db,
    _PropBatchedPlanner,
    _PropConstVelPlanner,
    _PropEnvProbePlanner,
    _PropMapProxyGpkgProbePlanner,
    _PropNestedMainPlanner,
    _temp_env,
    shared_world,
    synth_gpkg_db,
)
from tests.test_r15_native_eval import _make_synthetic_runner

__all__ = ['shared_world', 'synth_gpkg_db']

# =============================================================================
# [INTERPLANX-BUG-36] Deterministic tie-breaking in lane_changes_to_goal
# =============================================================================


@forall(
    trials=30,
    cand_ids=lists(sampled_from(["lc_10", "lc_02", "lc_99", "lc_01", "lc_50"]), min_size=2, max_size=5, unique=True),
    sde_vals=lists(floats(0.0, 0.5, allow_subnormal=False, special=(0.0, 0.05, 0.2)), min_size=5, max_size=5),
    side=sampled_from(["left", "right"]),
)
def test_prop_bug36_lane_changes_to_goal_deterministic_tie_breaking(
    cand_ids: List[str], sde_vals: List[float], side: str
) -> None:
    """[INTERPLANX-BUG-36] get_adjacent_lanes breaks ties deterministically by (fde, sde, str(lane.id)) independent of order."""
    metric = LaneChangesToGoalStatistics("lane_changes_to_goal", "Planning")

    def _make_lane(lid: str, s_pt: StateSE2, e_pt: StateSE2):
        obj = MagicMock()
        obj.id = lid
        bnd = MagicMock()
        bnd.discrete_path = [s_pt, e_pt]
        obj.left_boundary = bnd
        obj.right_boundary = bnd
        obj.adjacent_edges = (None, None)
        obj.incoming_edges = []
        obj.outgoing_edges = []
        return obj

    # Current lane boundaries at (0,0) -> (10,0); all candidates have exact tied fde == 0.0 at (10,0)!
    cur = _make_lane("cur", StateSE2(0.0, 0.0, 0.0), StateSE2(10.0, 0.0, 0.0))

    cands_info = [(lid, sde_vals[i]) for i, lid in enumerate(cand_ids)]
    expected_winner = min(cands_info, key=lambda x: (0.0, x[1], str(x[0])))[0]

    # Run across multiple permutations & duplicates to prove zero order/hash-seed dependence
    for perm_seed in (1, 2, 3):
        rng = random.Random(perm_seed)
        shuffled = list(cands_info)
        rng.shuffle(shuffled)
        # Include a duplicate candidate to verify stable ID deduplication
        shuffled.append(shuffled[0])

        cand_objs = [_make_lane(lid, StateSE2(0.0, sde, 0.0), StateSE2(10.0, 0.0, 0.0)) for lid, sde in shuffled]
        pred = MagicMock()
        pred.adjacent_edges = (None, None)
        pred.outgoing_edges = cand_objs
        cur.incoming_edges = [pred]
        left, right = metric.get_adjacent_lanes(cur)
        chosen = left if side == "left" else right
        assert chosen is not None
        assert chosen.id == expected_winner


# =============================================================================
# [INTERPLANX-BUG-37] _initialize_route_plan must NOT mutate block.interior_edges
# =============================================================================


@forall(
    trials=15,
    shuffle_seed=integers(0, 10000),
    concurrent=booleans(),
)
def test_prop_bug37_initialize_route_plan_does_not_mutate_shared_map(
    shuffle_seed: int, concurrent: bool
) -> None:
    """[INTERPLANX-BUG-37] IDMMobilPlanner._initialize_route_plan never mutates shared roadblock.interior_edges in place."""
    nmap, rbs, _lanes, _lcs, (x0, _y0, _lw, y_curve) = build_connected_nuplan_map(
        n_roadblocks=3, n_lanes=4, rb_len=45.0, conn_len=15.0
    )
    rng = random.Random(shuffle_seed)
    orig_orders: dict[str, List[str]] = {}
    for rb_id in rbs:
        blk = nmap.get_map_object(rb_id, SemanticMapLayer.ROADBLOCK)
        if blk is None:
            continue
        edges = list(blk.interior_edges)
        rng.shuffle(edges)
        # Force non-sorted order if shuffle happened to be sorted
        if [e.index for e in edges] == sorted(e.index for e in edges) and len(edges) >= 2:
            edges[0], edges[-1] = edges[-1], edges[0]
        # Mutate underlying cached list to simulate unsorted map roadblock
        blk.interior_edges[:] = edges
        orig_orders[rb_id] = [e.id for e in blk.interior_edges]

    goal = StateSE2(x0 + 140.0, y_curve(x0 + 140.0, 0), 0.0)

    def _init_one() -> None:
        planner = IDMMobilPlanner(10.0, 1.0, 1.5, 1.0, 3.0, 8, 0.5, 40.0, 0.5, 0.2, True)
        planner.initialize(PlannerInitialization(rbs, goal, nmap))

    if concurrent:
        threads = [threading.Thread(target=_init_one) for _ in range(3)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    else:
        _init_one()

    for rb_id, expected in orig_orders.items():
        blk = nmap.get_map_object(rb_id, SemanticMapLayer.ROADBLOCK)
        assert [e.id for e in blk.interior_edges] == expected


# =============================================================================
# [INTERPLANX-BUG-38] Global Python random state isolation across batches
# =============================================================================


@forall(
    trials=10,
    batch_size=integers(2, 4),
    order_seed=integers(1, 5000),
)
def test_prop_bug38_batch_random_state_isolation_vs_isolated_scenario(
    tmp_path: Path,
    shared_world,
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
    order_seed: int,
) -> None:
    """[INTERPLANX-BUG-38] Running a scenario inside a multi-scenario batch yields the exact same post-init RNG stream as isolation."""
    nmap, rbs, _, _, (x0, _y0, _lw, y_curve) = shared_world
    vp = get_pacifica_parameters()
    # Use NuPlan's standard 20 Hz (50_000 us) lidar_pc cadence so past ego & observation buffers align in Simulation.initialize()
    ego_states = [make_ego(x0 + 5.0 + k * 0.75, y_curve(x0 + 5.0 + k * 0.75, 0), 0.0, 10.0, k * 50_000, vp) for k in range(30)]
    ags = make_modified_agents(3, x0, y_curve, 2, 0, seed=38)
    db_p = tmp_path / "bug38.db"
    if not db_p.exists():
        _make_full_synthetic_db(db_p, ego_states, ags, rbs)
    # Start at frame 10+ so SimulationHistoryBuffer.initialize_from_scenario has past ego/observation frames
    tok_ts_pairs = [((f + 1).to_bytes(16, "big").hex(), f * 50_000) for f in range(10, 10 + batch_size)]

    monkeypatch.setattr(
        "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario.get_maps_api",
        lambda *a, **kw: nmap,
    )

    def _mk_scen(tok: str, ts_us: int) -> ModifiedNuPlanScenario:
        return ModifiedNuPlanScenario(
            data_root=str(tmp_path),
            log_file_load_path=str(db_p),
            initial_lidar_token=tok,
            initial_lidar_timestamp=ts_us,
            scenario_type="test",
            map_root=str(tmp_path),
            map_version="v1",
            map_name="synth",
            scenario_extraction_info=ScenarioExtractionInfo("s", 0.3, 0.0, 0.5),
            ego_vehicle_parameters=vp,
            modification=ModDict({"density": "l"}),
        )

    class _RngProbeObservation(AbstractObservation):
        """Observation capturing global random draws inside Simulation.initialize()."""

        def __init__(self) -> None:
            self.init_draws: List[int] = []

        def observation_type(self) -> type:
            return DetectionsTracks

        def reset(self) -> None:
            self.init_draws = []

        def initialize(self) -> None:
            self.init_draws = [random.randint(0, 1000) for _ in range(10)]

        def get_observation(self) -> DetectionsTracks:
            return DetectionsTracks(TrackedObjects([]))

        def update_observation(self, iteration, next_iteration, history) -> None:
            pass

    def _draw_via_real_sim_init(sc: ModifiedNuPlanScenario) -> Tuple[List[int], List[int]]:
        assert getattr(sc, "_post_init_random_state", None) is not None
        probe_obs = _RngProbeObservation()
        setup = SimulationSetup(
            time_controller=StepSimulationTimeController(sc),
            observations=probe_obs,
            ego_controller=PerfectTrackingController(sc),
            scenario=sc,
        )
        sim = Simulation(simulation_setup=setup, simulation_history_buffer_duration=0.2)
        sim.initialize()
        post_draws = [random.randint(0, 1000) for _ in range(10)]
        return list(probe_obs.init_draws), post_draws

    with _temp_env(NUPLAN_FAST="1"):
        # Isolated reference draws via real Simulation.initialize() for each token
        isolated_draws = {}
        for tok, ts_us in tok_ts_pairs:
            sc_iso = _mk_scen(tok, ts_us)
            isolated_draws[tok] = _draw_via_real_sim_init(sc_iso)

        # Multi-scenario batch constructed in randomized order before executing any Simulation.initialize()
        rng = random.Random(order_seed)
        batch_pairs = list(tok_ts_pairs)
        rng.shuffle(batch_pairs)
        batch_scens = [_mk_scen(tok, ts_us) for tok, ts_us in batch_pairs]

        # Scramble global random state right before each Simulation.initialize() to prove
        # Simulation.initialize() (not the test harness!) restores _post_init_random_state.
        scramble_seed = order_seed + 999
        scrambled_probe = random.Random(scramble_seed)
        scrambled_expected = [scrambled_probe.randint(0, 1000) for _ in range(10)]
        for (tok, _ts_us), sc_b in zip(batch_pairs, batch_scens):
            random.seed(scramble_seed)
            obs_draws, post_draws = _draw_via_real_sim_init(sc_b)
            assert (obs_draws, post_draws) == isolated_draws[tok]
            assert obs_draws != scrambled_expected


# =============================================================================
# [INTERPLANX-BUG-39] IDMMobilPlanner.__getstate__ strips PyCapsule caches
# =============================================================================


@forall(
    trials=15,
    n_steps=integers(0, 3),
    mode_name=sampled_from(["algo_exact", "math_exact"]),
    proto=integers(2, pickle.HIGHEST_PROTOCOL),
)
def test_prop_bug39_idm_mobil_planner_pickle_strips_pycapsules(
    shared_world, n_steps: int, mode_name: str, proto: int
) -> None:
    """[INTERPLANX-BUG-39] IDMMobilPlanner.__getstate__ strips all C++20 PyCapsule caches so pickling never fails."""
    nmap, rbs, _lanes, lcs_by_conn, (x0, _y0, _lw, y_curve) = shared_world
    vp = get_pacifica_parameters()
    t0_us = 1_620_000_000_000_000
    x_start = x0 + 55.0 + 16.0 + 10.0
    ego0 = make_ego(x_start, y_curve(x_start, 0), 0.0, 8.0, t0_us, vp)
    goal = StateSE2(x0 + 300.0, y_curve(x0 + 300.0, 1), 0.0)
    obs = DetectionsTracks(TrackedObjects(make_modified_agents(2, x_start, y_curve, 2, t0_us, seed=39)))
    red_tl = [
        TrafficLightStatusData(TrafficLightStatusType.RED, int(lc_id), TimePoint(t0_us))
        for lc_id in lcs_by_conn[1]
    ]

    with _temp_env(NUPLAN_FAST="1", NUPLAN_MATH_MODE=mode_name):
        planner = IDMMobilPlanner(11.5, 1.2, 1.6, 1.1, 2.8, 8, 0.5, 42.0, 0.4, 0.25, True)
        planner.initialize(PlannerInitialization(rbs, goal, nmap))
        cur = ego0
        ego_buf, obs_buf = [ego0], [obs]
        for step in range(n_steps):
            ct = t0_us + step * 100_000
            ego_buf.append(cur)
            obs_buf.append(obs)
            hb = SimulationHistoryBuffer.initialize_from_list(2, ego_buf[-2:], obs_buf[-2:], 0.1)
            traj = planner.compute_planner_trajectory(PlannerInput(SimulationIteration(TimePoint(ct), step), hb, red_tl))
            cur = traj.get_state_at_time(TimePoint(ct + 100_000))

        state = planner.__getstate__()
        assert state["_adj_lane_path_cache"] == {}
        assert state["_ego_path_by_mode"] == {}
        assert state["_lane_meta_cache"] == {}
        assert state["_red_hits_cache"] == {}
        assert state["_step_occ_ctx"] is None

        # Strip unpicklable FakeMapsDB references to test genuine pickle roundtrip of IDMMobilPlanner
        planner._map_api = None
        planner._route_roadblocks = None
        planner._route_edges = []
        planner.objective_lane = None
        planner._last_starting_edge = None
        planner._ego_path = None
        planner._ego_path_linestring = None
        restored: IDMMobilPlanner = pickle.loads(pickle.dumps(planner, protocol=proto))
        assert restored.politeness_factor == pytest.approx(0.4)
        assert restored.changing_threshold == pytest.approx(0.25)
        assert restored.push_lane_change is True
        assert restored._adj_lane_path_cache == {}
        assert restored._red_hits_cache == {}


# =============================================================================
# [INTERPLANX-BUG-40] 16-byte BLOB prefix collisions in csrc/native_db.cpp
# =============================================================================


@forall(
    trials=15,
    n_frames=integers(3, 8),
    prefix_mode=sampled_from(["zero8", "shared_rand8", "short4", "full_rand16"]),
    seed_val=integers(1, 50000),
)
def test_prop_bug40_native_db_blob16_prefix_no_tl_collision(
    tmp_path: Path, synth_gpkg_db, n_frames: int, prefix_mode: str, seed_val: int
) -> None:
    """[INTERPLANX-BUG-40] Distinct 16-byte lidar_pc BLOBs sharing an 8-byte prefix map traffic lights strictly per-frame."""
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("_fast_interplan_cpp unavailable")

    _root, maps_root, _base_db, map_name, _tok, _ts, route_rbs = synth_gpkg_db
    gpkg = resolve_local_gpkg_path(str(maps_root), "1.0", map_name)
    assert gpkg is not None

    rng = random.Random(seed_val)
    db_path = tmp_path / f"bug40_{prefix_mode}_{n_frames}_{seed_val}.db"
    db = sqlite3.connect(str(db_path))
    db.executescript(
        """
        CREATE TABLE log (token BLOB PRIMARY KEY, vehicle_name TEXT, date TEXT, timestamp INTEGER,
            logfile TEXT, location TEXT, map_version TEXT);
        CREATE TABLE scene (token BLOB PRIMARY KEY, log_token BLOB, name TEXT,
            goal_ego_pose_token BLOB, roadblock_ids TEXT);
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB, width REAL, length REAL, height REAL);
        CREATE TABLE ego_pose (token BLOB PRIMARY KEY, timestamp INTEGER, x REAL, y REAL, z REAL,
            qw REAL, qx REAL, qy REAL, qz REAL, vx REAL, vy REAL, vz REAL,
            acceleration_x REAL, acceleration_y REAL, acceleration_z REAL,
            angular_rate_x REAL, angular_rate_y REAL, angular_rate_z REAL);
        CREATE TABLE lidar (token BLOB PRIMARY KEY, log_token BLOB, channel TEXT,
            translation TEXT, rotation TEXT);
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB, filename TEXT, timestamp INTEGER);
        CREATE TABLE lidar_box (token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            next_token BLOB, prev_token BLOB, x REAL, y REAL, z REAL, size REAL, width REAL,
            length REAL, height REAL, vx REAL, vy REAL, vz REAL, yaw REAL, confidence REAL);
        CREATE TABLE traffic_light_status (token BLOB PRIMARY KEY, lidar_pc_token BLOB,
            lane_connector_id INTEGER, status TEXT);
        """
    )
    log_tok = bytes([0x10] * 16)
    scene_tok = bytes([0x20] * 16)
    lidar_tok = bytes([0x30] * 16)
    t0_us = 1_000_000_000
    dt_us = 100_000  # 10 Hz with subsample_ratio=1.0
    shared8 = bytes(rng.randrange(256) for _ in range(8))

    db.execute("INSERT INTO log VALUES (?,?,?,?,?,?,?)", (log_tok, "pacifica", "2021-01-01", t0_us, "l40", map_name, "1.0"))
    db.execute("INSERT INTO lidar VALUES (?,?,?,?,?)", (lidar_tok, log_tok, "MergedPointCloud", "[0,0,0]", "[1,0,0,0]"))
    goal_ep = (10000 + n_frames - 1).to_bytes(16, "big")
    db.execute("INSERT INTO scene VALUES (?,?,?,?,?)", (scene_tok, log_tok, "s40", goal_ep, " ".join(route_rbs[2:])))

    statuses_str = ("green", "yellow", "red", "unknown")
    expected_tl_per_frame: List[List[Tuple[int, int]]] = []
    init_tok_hex = ""
    x_start = 664000.0 + 60.0 + 16.0 + 5.0
    y_lane0 = 3997200.0 + 3.7

    for f in range(n_frames):
        if prefix_mode == "zero8":
            lptok = (f + 1).to_bytes(16, "big")  # First 8 bytes are all 0x00!
        elif prefix_mode == "shared_rand8":
            lptok = shared8 + (f + 1).to_bytes(8, "big")
        elif prefix_mode == "short4":
            lptok = (f + 1).to_bytes(4, "big")
        else:
            lptok = bytes(rng.randrange(256) for _ in range(16))
        if f == 0:
            init_tok_hex = lptok.hex()
        eptok = (10000 + f).to_bytes(16, "big")
        ts = t0_us + f * dt_us
        db.execute(
            "INSERT INTO ego_pose VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0,0,0,0,0,0)",
            (eptok, ts, x_start + 5.0 * f * 0.1, y_lane0, 0.0, 1.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0),
        )
        db.execute("INSERT INTO lidar_pc VALUES (?,NULL,NULL,?,?,?,'',?)", (lptok, eptok, lidar_tok, scene_tok, ts))
        # Assign a unique (lc_id, status_code) strictly to frame f!
        lc_id = 3010 + f
        st_code = f % 4
        tltok = (20000 + f).to_bytes(16, "big")
        db.execute("INSERT INTO traffic_light_status VALUES (?,?,?,?)", (tltok, lptok, lc_id, statuses_str[st_code]))
        expected_tl_per_frame.append([(lc_id, st_code)])
    db.commit()
    db.close()

    base_db_req = (str(db_path), init_tok_hex, t0_us, float(n_frames - 1) * 0.1 + 0.01, 0.0, 1.0, 0)
    spec = {
        "map_idx": 0,
        "base_db_idx": 0,
        "scenario_name": "bug40",
        "scenario_type": "test",
        "log_name": "l40",
        "planner_name": "p",
        "token": init_tok_hex,
        "augment_agents": False,
        "history_buffer_size": 2,
        "metrics": {"enabled": False},
        "controller": {"lqr_dt": 0.1, "tracking_horizon": 10},
        "obs": {"open_loop_mask": 0},
    }
    cap, _info = cpp.create_sim_session(gpkg, base_db_req, spec, True, 1)
    for f in range(n_frames):
        got = cpp.session_get_traffic_lights(cap, f)
        assert got == expected_tl_per_frame[f], f"frame {f} ({prefix_mode}): got={got} expected={expected_tl_per_frame[f]}"


# =============================================================================
# Curved GeoPackage + DB fixture for C++ geometry & frame-0 pose parity (BUG-41, BUG-42)
# =============================================================================


@pytest.fixture(scope="module")
def curved_gpkg_db(tmp_path_factory: pytest.TempPathFactory):
    """Build a synthetic curved-lane GeoPackage + SQLite DB (bending strongly near lane end)."""
    import json

    import geopandas as gpd
    from nuplan.common.maps.maps_datatypes import StopLineType
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api

    root = tmp_path_factory.mktemp("interplan_prop_curved")
    map_name = "synth-curved"
    map_version = "1.0"
    map_dir = root / "maps" / map_name / map_version
    map_dir.mkdir(parents=True, exist_ok=True)
    gpkg_path = map_dir / "map.gpkg"

    x0, y0 = 664000.0, 3997200.0
    lane_w = 3.7
    rb_len = 50.0
    conn_len = 14.0
    n_rbs = 3

    def y_curved(x: float) -> float:
        # Smooth quadratic + sine bend so chord headings vary continuously right up to lane end!
        u = x - x0
        return y0 + 0.0025 * (u**2) + 0.8 * math.sin(u * 0.14)

    lane_rows, bl_rows, bnd_rows, rb_rows = [], [], [], []
    lc_rows, lc_poly_rows, rbc_rows, inter_rows, stop_rows, road_seg_rows = [], [], [], [], [], []
    route_rb_ids: List[str] = []
    bl_id = 10000
    bnd_id = 20000
    cur_x = x0

    for rbi in range(n_rbs):
        rb_fid = 5000 + rbi
        route_rb_ids.append(str(rb_fid))
        xs = np.linspace(cur_x, cur_x + rb_len, 22)
        ys = np.array([y_curved(float(x)) for x in xs])
        ls = LineString(np.column_stack([xs, ys]))
        poly = ls.buffer(lane_w * 0.5, cap_style=2)
        lfid = 1000 + rbi * 10
        lb, rb = bnd_id, bnd_id + 1
        bnd_id += 2
        bnd_rows.append({"fid": lb, "boundary_fid": lb, "geometry": LineString(np.column_stack([xs, ys + lane_w * 0.5]))})
        bnd_rows.append({"fid": rb, "boundary_fid": rb, "geometry": LineString(np.column_stack([xs, ys - lane_w * 0.5]))})
        lane_rows.append(
            {
                "fid": lfid,
                "lane_fid": lfid,
                "lane_group_fid": rb_fid,
                "lane_index": 1,
                "left_boundary_fid": lb,
                "right_boundary_fid": rb,
                "speed_limit_mps": 10.0,
                "geometry": poly,
            }
        )
        bl_rows.append({"fid": bl_id, "lane_fid": float(lfid), "lane_connector_fid": np.nan, "geometry": ls})
        bl_id += 1
        rb_poly = ls.buffer(lane_w + 1.0, cap_style=2)
        rb_rows.append({"fid": rb_fid, "geometry": rb_poly})
        road_seg_rows.append({"fid": 7000 + rbi, "geometry": rb_poly})

        if rbi < n_rbs - 1:
            rbc_fid = 6000 + rbi
            route_rb_ids.append(str(rbc_fid))
            cxs = np.linspace(cur_x + rb_len, cur_x + rb_len + conn_len, 8)
            cys = np.array([y_curved(float(x)) for x in cxs])
            cls = LineString(np.column_stack([cxs, cys]))
            c_poly = cls.buffer(lane_w + 1.0, cap_style=2)
            inter_rows.append({"fid": 9000 + rbi, "geometry": c_poly})
            rbc_rows.append(
                {
                    "fid": rbc_fid,
                    "from_lane_group_fid": rb_fid,
                    "to_lane_group_fid": 5000 + rbi + 1,
                    "intersection_fid": 9000 + rbi,
                    "geometry": c_poly,
                }
            )
            sfid = 8000 + rbi
            stop_rows.append(
                {
                    "fid": sfid,
                    "stop_polygon_type_fid": int(StopLineType.TRAFFIC_LIGHT.value),
                    "geometry": cls.buffer(0.5, cap_style=2),
                }
            )
            lcfid = 3000 + rbi * 10
            lc_rows.append(
                {
                    "fid": lcfid,
                    "lane_connector_fid": lcfid,
                    "entry_lane_fid": 1000 + (rbi + 1) * 10,
                    "exit_lane_fid": lfid,
                    "lane_group_connector_fid": rbc_fid,
                    "traffic_light_stop_line_fids": str(sfid),
                    "speed_limit_mps": 10.0,
                    "geometry": cls,
                }
            )
            lc_poly_rows.append(
                {
                    "fid": lcfid,
                    "lane_connector_fid": lcfid,
                    "left_boundary_fid": 20000,
                    "right_boundary_fid": 20001,
                    "geometry": cls.buffer(lane_w * 0.5, cap_style=2),
                }
            )
            bl_rows.append({"fid": bl_id, "lane_fid": np.nan, "lane_connector_fid": float(lcfid), "geometry": cls})
            bl_id += 1
            cur_x += rb_len + conn_len

    crs = "EPSG:32611"
    empty_gdf = gpd.GeoDataFrame({"fid": [1], "geometry": [Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])]}, crs=crs)
    for lname, gdf in {
        "lanes_polygons": gpd.GeoDataFrame(lane_rows, crs=crs),
        "lane_connectors": gpd.GeoDataFrame(lc_rows, crs=crs),
        "gen_lane_connectors_scaled_width_polygons": gpd.GeoDataFrame(lc_poly_rows, crs=crs),
        "lane_groups_polygons": gpd.GeoDataFrame(rb_rows, crs=crs),
        "lane_group_connectors": gpd.GeoDataFrame(rbc_rows, crs=crs),
        "baseline_paths": gpd.GeoDataFrame(bl_rows, crs=crs),
        "boundaries": gpd.GeoDataFrame(bnd_rows, crs=crs),
        "stop_polygons": gpd.GeoDataFrame(stop_rows, crs=crs),
        "intersections": gpd.GeoDataFrame(inter_rows, crs=crs),
        "road_segments": gpd.GeoDataFrame(road_seg_rows, crs=crs),
        "carpark_areas": empty_gdf.iloc[0:0].copy(),
        "generic_drivable_areas": empty_gdf.iloc[0:0].copy(),
        "crosswalks": empty_gdf.iloc[0:0].copy(),
        "walkways": empty_gdf.iloc[0:0].copy(),
    }.items():
        gdf.to_file(gpkg_path, layer=lname, driver="GPKG")

    con = sqlite3.connect(str(gpkg_path))
    con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("INSERT OR REPLACE INTO meta VALUES ('projectedCoordSystem', 'epsg:32611')")
    con.commit()
    con.close()
    manifest = {map_name: {"layers": {}, "version": map_version}}
    for city in ("us-nv-las-vegas-strip", "us-ma-boston", "us-pa-pittsburgh-hazelwood", "sg-one-north"):
        manifest[city] = {"layers": {}, "version": map_version}
        cdir = root / "maps" / city / map_version
        cdir.mkdir(parents=True, exist_ok=True)
        link_p = cdir / "map.gpkg"
        if not link_p.exists():
            os.symlink(gpkg_path, link_p)
    (root / "maps" / f"{map_version}.json").write_text(json.dumps(manifest), encoding="utf-8")

    # DB with ego near start of rb 0 and 1 moving vehicle on curved rb 0
    db_path = root / "curved.db"
    db = sqlite3.connect(str(db_path))
    db.executescript(
        """
        CREATE TABLE log (token BLOB PRIMARY KEY, vehicle_name TEXT, date TEXT, timestamp INTEGER,
            logfile TEXT, location TEXT, map_version TEXT);
        CREATE TABLE scene (token BLOB PRIMARY KEY, log_token BLOB, name TEXT,
            goal_ego_pose_token BLOB, roadblock_ids TEXT);
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB, width REAL, length REAL, height REAL);
        CREATE TABLE ego_pose (token BLOB PRIMARY KEY, timestamp INTEGER, x REAL, y REAL, z REAL,
            qw REAL, qx REAL, qy REAL, qz REAL, vx REAL, vy REAL, vz REAL,
            acceleration_x REAL, acceleration_y REAL, acceleration_z REAL,
            angular_rate_x REAL, angular_rate_y REAL, angular_rate_z REAL);
        CREATE TABLE lidar (token BLOB PRIMARY KEY, log_token BLOB, channel TEXT,
            translation TEXT, rotation TEXT);
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB, filename TEXT, timestamp INTEGER);
        CREATE TABLE lidar_box (token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            next_token BLOB, prev_token BLOB, x REAL, y REAL, z REAL, size REAL, width REAL,
            length REAL, height REAL, vx REAL, vy REAL, vz REAL, yaw REAL, confidence REAL);
        CREATE TABLE traffic_light_status (token BLOB PRIMARY KEY, lidar_pc_token BLOB,
            lane_connector_id INTEGER, status TEXT);
        """
    )
    log_tok = bytes([0x11] * 16)
    scene_tok = bytes([0x22] * 16)
    lidar_tok = bytes([0x33] * 16)
    cat_veh = bytes([0x44] * 16)
    trk_v = bytes([0x55] * 16)
    t0_us = 1_000_000_000
    db.execute("INSERT INTO log VALUES (?,?,?,?,?,?,?)", (log_tok, "pacifica", "2021-01-01", t0_us, "curved", map_name, map_version))
    db.execute("INSERT INTO lidar VALUES (?,?,?,?,?)", (lidar_tok, log_tok, "MergedPointCloud", "[0,0,0]", "[1,0,0,0]"))
    db.execute("INSERT INTO category VALUES (?,?)", (cat_veh, "vehicle"))
    db.execute("INSERT INTO track VALUES (?,?,?,?,?)", (trk_v, cat_veh, 2.0, 4.5, 1.5))
    db.execute("INSERT INTO scene VALUES (?,?,?,?,?)", (scene_tok, log_tok, "s_curv", (10005).to_bytes(16, "big"), " ".join(route_rb_ids)))

    init_hex = ""
    for f in range(6):
        lptok = (f + 1).to_bytes(16, "big")
        if f == 0:
            init_hex = lptok.hex()
        eptok = (10000 + f).to_bytes(16, "big")
        ts = t0_us + f * 100_000
        ex = x0 + 4.0 + 0.6 * f
        ey = y_curved(ex)
        eh = math.atan2(y_curved(ex + 0.5) - ey, 0.5)
        db.execute(
            "INSERT INTO ego_pose VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0,0,0,0,0,0)",
            (eptok, ts, ex, ey, 0.0, math.cos(eh / 2), 0.0, 0.0, math.sin(eh / 2), 6.0, 0.0, 0.0),
        )
        db.execute("INSERT INTO lidar_pc VALUES (?,NULL,NULL,?,?,?,'',?)", (lptok, eptok, lidar_tok, scene_tok, ts))
        ax = x0 + 25.0 + 0.5 * f
        ay = y_curved(ax)
        ah = math.atan2(y_curved(ax + 0.5) - ay, 0.5)
        btok = (30000 + f).to_bytes(16, "big")
        db.execute(
            "INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (btok, lptok, trk_v, None, None, ax, ay, 0.0, 1.0, 2.0, 4.5, 1.5, 5.0 * math.cos(ah), 5.0 * math.sin(ah), 0.0, ah, 1.0),
        )
    db.commit()
    db.close()

    with _temp_env(NUPLAN_FAST="0"):
        nmap = get_maps_api(str(root / "maps"), map_version, map_name)
    return root / "maps", gpkg_path, db_path, map_name, init_hex, t0_us, route_rb_ids, nmap, y_curved


# =============================================================================
# [INTERPLANX-BUG-41] Polyline2D::nearest_pose end-of-polyline heading parity
# =============================================================================


@forall(
    trials=25,
    s_kind=sampled_from(["end_interval", "exact_end", "exact_start", "interior"]),
    end_frac=floats(0.01, 0.49, allow_subnormal=False),
    lat_off=floats(-0.8, 0.8, allow_subnormal=False),
)
def test_prop_bug41_cpp_polyline_nearest_pose_end_of_polyline_heading(
    curved_gpkg_db, s_kind: str, end_frac: float, lat_off: float
) -> None:
    """[INTERPLANX-BUG-41] C++ Polyline2D::nearest_pose matches Shapely NuPlanPolylineMapObject near lane end (L-0.5, L)."""
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("_fast_interplan_cpp unavailable")

    _maps_root, gpkg_path, db_path, _map_name, init_hex, t0_us, _rbs, nmap, _y_curved = curved_gpkg_db
    # Lane 1020 is the final roadblock's curved lane
    goal_lane = nmap.get_map_object("1020", SemanticMapLayer.LANE)
    bl = goal_lane.baseline_path
    total_len = float(bl.length)

    if s_kind == "end_interval":
        s_q = total_len - end_frac
    elif s_kind == "exact_end":
        s_q = total_len
    elif s_kind == "exact_start":
        s_q = 0.0
    else:
        s_q = total_len * end_frac

    pt_on_line = bl.linestring.interpolate(s_q)
    # Offset laterally within lane polygon so goal_lane lookup resolves to lane 1020
    gx = float(pt_on_line.x)
    gy = float(pt_on_line.y) + lat_off * 0.4
    assume(goal_lane.contains_point(Point2D(gx, gy)))

    with _temp_env(NUPLAN_FAST="0"):
        ref_pose = bl.get_nearest_pose_from_position(Point2D(gx, gy))

    base_db_req = (str(db_path), init_hex, t0_us, 0.5, 0.0, 1.0, 0)
    spec = {
        "map_idx": 0,
        "base_db_idx": 0,
        "scenario_name": "bug41",
        "scenario_type": "test",
        "log_name": "curved",
        "planner_name": "p",
        "token": init_hex,
        "augment_agents": False,
        "has_goal": True,
        "goal_char": "s",
        "has_goal_location": True,
        "goal_x": gx,
        "goal_y": gy,
        "history_buffer_size": 2,
        "metrics": {"enabled": False},
        "controller": {"lqr_dt": 0.1, "tracking_horizon": 10},
        "obs": {"open_loop_mask": 0},
    }
    _cap, info = cpp.create_sim_session(str(gpkg_path), base_db_req, spec, True, 1)
    mg = info["mission_goal"]
    assert mg is not None
    assert math.hypot(mg[0] - ref_pose.x, mg[1] - ref_pose.y) < 1e-6
    dh = math.atan2(math.sin(mg[2] - ref_pose.heading), math.cos(mg[2] - ref_pose.heading))
    assert abs(dh) < 1e-6, f"s_kind={s_kind} s_q={s_q}/{total_len}: cpp_h={mg[2]} ref_h={ref_pose.heading}"


# =============================================================================
# [INTERPLANX-BUG-42] NativeSimSession frame-0 non-stopped vs STOPPED cur_box pose
# =============================================================================


@forall(
    trials=15,
    moving_x_off=floats(14.0, 42.0, allow_subnormal=False),
    stopped_x_off=floats(18.0, 38.0, allow_subnormal=False),
    stopped_yaw_off=floats(-0.4, 0.4, allow_subnormal=False),
)
def test_prop_bug42_native_session_frame0_nonstopped_vs_stopped_pose(
    curved_gpkg_db, moving_x_off: float, stopped_x_off: float, stopped_yaw_off: float
) -> None:
    """[INTERPLANX-BUG-42] NativeSimSession frame-0 cur_box matches IDMAgent interpolated pose for moving agents and unsnapped box for STOPPED."""
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("_fast_interplan_cpp unavailable")
    assume(abs(moving_x_off - stopped_x_off) > 7.0)

    maps_root, gpkg_path, db_path, map_name, init_hex, t0_us, _rbs, nmap, y_curved = curved_gpkg_db
    x0 = 664000.0
    mx = x0 + moving_x_off
    my = y_curved(mx)
    sx = x0 + stopped_x_off
    sy = y_curved(sx) + 0.35
    syaw = math.atan2(y_curved(sx + 0.5) - y_curved(sx), 0.5) + stopped_yaw_off

    base_db_req = (str(db_path), init_hex, t0_us, 0.5, 0.0, 1.0, 0)
    spec = {
        "map_idx": 0,
        "base_db_idx": 0,
        "scenario_name": "bug42",
        "scenario_type": "test",
        "log_name": "curved",
        "planner_name": "p",
        "token": init_hex,
        "augment_agents": True,
        "has_special_scenario": True,
        "special_scenario_num": 1,
        "extra_agents": [(mx, my, 5.0, True, 1)],
        "stopped_vehicles": [(sx, sy, syaw)],
        "history_buffer_size": 2,
        "metrics": {"enabled": False},
        "controller": {"lqr_dt": 0.1, "tracking_horizon": 10},
        "obs": {
            "target_velocity": 10.0,
            "min_gap_to_lead_agent": 1.0,
            "headway_time": 1.5,
            "accel_max": 1.0,
            "decel_max": 2.0,
            "minimum_path_length": 20.0,
            "radius": 100.0,
            "idm_behavior": 1,
            "open_loop_mask": 0,
        },
    }
    cap, _info = cpp.create_sim_session(str(gpkg_path), base_db_req, spec, True, 1)
    to = cpp.session_materialize_obs(cap, 1, 0, _PY_OBS_TYPES)
    objs = to.tracked_objects
    assert len(objs) >= 1

    # Find the stopped vehicle and moving vehicle, and compare BOTH against Python ModifiedNuPlanScenario + build_idm_agents!
    stopped_matches = [o for o in objs if math.hypot(o.center.x - sx, o.center.y - sy) < 1e-4]
    assert len(stopped_matches) == 1
    dh_s = math.atan2(math.sin(stopped_matches[0].center.heading - syaw), math.cos(stopped_matches[0].center.heading - syaw))
    assert abs(dh_s) < 1e-6

    vp = get_pacifica_parameters()
    mod_dict = ModDict(
        {
            "special_scenario": "1",
            "modification_details_dictionary": {
                init_hex: {
                    "extra_agents_to_spawn": [[mx, my, 5.0, {"snap": True, "behavior": "default"}]],
                    "special_scenario": {
                        "1": {
                            "config": "",
                            "stopped_vehicle": [[sx, sy, syaw]],
                        }
                    },
                }
            },
        }
    )
    with _temp_env(NUPLAN_FAST="0"):
        sc_py = ModifiedNuPlanScenario(
            data_root=str(db_path.parent),
            log_file_load_path=str(db_path),
            initial_lidar_token=init_hex,
            initial_lidar_timestamp=t0_us,
            scenario_type="test",
            map_root=str(maps_root),
            map_version="1.0",
            map_name=map_name,
            scenario_extraction_info=ScenarioExtractionInfo("s", 0.5, 0.0, 1.0),
            ego_vehicle_parameters=vp,
            modification=mod_dict,
        )
        py_ags, _ = build_idm_agents(10.0, 1.0, 1.5, 1.0, 2.0, 20.0, sc_py, [])
    py_list = [a.agent for a in py_ags.values()]
    assert len(objs) == len(py_list)
    # Match each C++ frame-0 agent pose to Python IDMAgent.agent pose (verifying non-stopped interp_pose AND stopped unsnapped box!)
    for pa in py_list:
        nearest = min(objs, key=lambda ca: math.hypot(ca.center.x - pa.center.x, ca.center.y - pa.center.y))
        assert math.hypot(nearest.center.x - pa.center.x, nearest.center.y - pa.center.y) < 1e-5
        dh = math.atan2(math.sin(nearest.center.heading - pa.center.heading), math.cos(nearest.center.heading - pa.center.heading))
        assert abs(dh) < 1e-5


# =============================================================================
# [INTERPLANX-BUG-43] C-API builders guard tp_dictoffset != 0 for __slots__ classes
# =============================================================================


@forall(
    trials=25,
    x=floats(-1e5, 1e6, allow_subnormal=False),
    y=floats(-1e5, 1e6, allow_subnormal=False),
    h=floats(-math.pi, math.pi, allow_subnormal=False),
    vx=floats(-5.0, 25.0, allow_subnormal=False),
    vy=floats(-3.0, 3.0, allow_subnormal=False),
    steer=floats(-0.5, 0.5, allow_subnormal=False),
    bad_kind=sampled_from(["none", "short_tuple", "not_tuple", "bad_types"]),
)
def test_prop_bug43_c_api_builders_slots_fallback_and_malformed_inputs(
    synth_gpkg_db,
    x: float,
    y: float,
    h: float,
    vx: float,
    vy: float,
    steer: float,
    bad_kind: str,
) -> None:
    """[INTERPLANX-BUG-43] C-API object builders fall back cleanly for __slots__-only classes and reject malformed inputs."""
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("_fast_interplan_cpp unavailable")

    vp = get_pacifica_parameters()
    r2c, vl, vw, vh = float(vp.rear_axle_to_center), float(vp.length), float(vp.width), float(vp.height)
    ego_tup = (1_000_000, x, y, h, vx, vy, 0.1, -0.2, 0.05, 0.01, steer, 0.02)

    if bad_kind == "short_tuple":
        with pytest.raises((TypeError, ValueError)):
            cpp.build_ego_state_fast((1, 2, 3), vp, r2c, vl, vw, vh, _PY_EGO_TYPES)
        return
    if bad_kind == "not_tuple":
        with pytest.raises((TypeError, ValueError)):
            cpp.build_ego_state_fast("bad_not_tuple", vp, r2c, vl, vw, vh, _PY_EGO_TYPES)
        return
    if bad_kind == "bad_types":
        with pytest.raises((TypeError, ValueError)):
            cpp.build_ego_state_fast(ego_tup, vp, r2c, vl, vw, vh, ("bad",))
        return

    # Dict-backed fast path vs __slots__-only fallback class (tp_dictoffset == 0)
    class _SlottedEgo:
        __slots__ = ("ra", "vel", "steer", "ts")

        def __init__(self, ra: Any, vel: Any, st: float, ts: Any) -> None:
            self.ra = ra
            self.vel = vel
            self.steer = st
            self.ts = ts

        @classmethod
        def build_from_rear_axle(cls, rear_axle_pose: Any, rear_axle_velocity_2d: Any, _acc: Any, tire_steering_angle: float, time_point: Any, *args: Any, **kwargs: Any) -> "_SlottedEgo":
            return cls(rear_axle_pose, rear_axle_velocity_2d, tire_steering_angle, time_point)

    class _SlottedTL:
        __slots__ = ("lane_connector_id", "status", "timestamp")

        def __init__(self, status: Any, lane_connector_id: int, timestamp: Any) -> None:
            self.status = status
            self.lane_connector_id = lane_connector_id
            self.timestamp = timestamp

    class _SlottedTO:
        __slots__ = ("tracked_objects",)

        def __init__(self, objs: List[Any]) -> None:
            self.tracked_objects = objs

    e_dict = cpp.build_ego_state_fast(ego_tup, vp, r2c, vl, vw, vh, _PY_EGO_TYPES)
    slotted_ego_types = (_SlottedEgo, *_PY_EGO_TYPES[1:])
    e_slot = cpp.build_ego_state_fast(ego_tup, vp, r2c, vl, vw, vh, slotted_ego_types)
    assert isinstance(e_slot, _SlottedEgo)
    assert not hasattr(e_slot, "__dict__")
    assert e_slot.ra.x == pytest.approx(e_dict.rear_axle.x, abs=1e-12)
    assert e_slot.ra.y == pytest.approx(e_dict.rear_axle.y, abs=1e-12)
    assert e_slot.steer == pytest.approx(e_dict.tire_steering_angle, abs=1e-12)

    # Also test session_materialize_obs and session_get_traffic_lights_py with __slots__-only classes!
    _root, maps_root, db_path, map_name, init_tok, init_ts, _rbs = synth_gpkg_db
    gpkg = resolve_local_gpkg_path(str(maps_root), "1.0", map_name)
    assert gpkg is not None
    spec = {
        "map_idx": 0,
        "base_db_idx": 0,
        "scenario_name": "b43",
        "scenario_type": "test",
        "log_name": "synth_log",
        "planner_name": "p",
        "token": init_tok,
        "augment_agents": False,
        "history_buffer_size": 2,
        "metrics": {"enabled": False},
        "controller": {"lqr_dt": 0.1, "tracking_horizon": 10},
        "obs": {"open_loop_mask": 0},
    }
    cap, _ = cpp.create_sim_session(gpkg, (str(db_path), init_tok, init_ts, 0.5, 0.0, 0.5, 0), spec, True, 1)
    to_dict = cpp.session_materialize_obs(cap, 1, 0, _PY_OBS_TYPES)
    to_slot = cpp.session_materialize_obs(cap, 1, 0, (_SlottedTO, *_PY_OBS_TYPES[1:]))
    assert isinstance(to_slot, _SlottedTO)
    assert len(to_slot.tracked_objects) == len(to_dict.tracked_objects)

    tl_dict = cpp.session_get_traffic_lights_py(cap, 0, init_ts, TrafficLightStatusData, _TL_ENUMS)
    tl_slot = cpp.session_get_traffic_lights_py(cap, 0, init_ts, _SlottedTL, _TL_ENUMS)
    assert len(tl_slot) == len(tl_dict)
    for a, b in zip(tl_dict, tl_slot):
        assert isinstance(b, _SlottedTL)
        assert b.lane_connector_id == a.lane_connector_id and b.status == a.status


# =============================================================================
# [INTERPLANX-BUG-44] Nonlinear AbstractTrajectory & <2 states & non-contig views
# =============================================================================


@forall(
    trials=30,
    accel=floats(-2.0, 3.0, allow_subnormal=False),
    curv=floats(-0.15, 0.15, allow_subnormal=False),
    lqr_dt=sampled_from([0.05, 0.1]),
    cur_off_us=integers(0, 75_000),
    short_n=sampled_from([0, 1, 2]),
    use_noncontig=booleans(),
)
def test_prop_bug44_extract_traj_step_args_nonlinear_short_and_noncontig(
    accel: float, curv: float, lqr_dt: float, cur_off_us: int, short_n: int, use_noncontig: bool
) -> None:
    """[INTERPLANX-BUG-44] _extract_traj_step_args samples nonlinear get_state_at_times(), rejects <2 states, and copies non-contiguous arrays."""
    vp = get_pacifica_parameters()
    t0_us = 1_000_000

    # (a) Reject < 2 states with ValueError
    if short_n < 2:
        class _ShortTraj(AbstractTrajectory):
            def __init__(self, n: int) -> None:
                self._states = [make_ego(0.0, 0.0, 0.0, 5.0, t0_us, vp)] * n

            @property
            def start_time(self) -> TimePoint:
                return TimePoint(t0_us)

            @property
            def end_time(self) -> TimePoint:
                return TimePoint(t0_us)

            def get_state_at_time(self, time_point: TimePoint) -> EgoState:
                return self._states[0]

            def get_state_at_times(self, time_points: List[TimePoint]) -> List[EgoState]:
                return self._states

            def get_sampled_trajectory(self) -> List[EgoState]:
                return self._states

        with pytest.raises(ValueError, match="at least 2 states"):
            _extract_traj_step_args(_ShortTraj(short_n), t0_us, lqr_dt, 10)
        return

    # (b) Non-contiguous fast trajectory arrays must be made C-contiguous without corruption
    if use_noncontig:
        class _NonContigFastTraj:
            _fast_ego_enabled = True

            def __init__(self) -> None:
                base_t = np.arange(10, dtype=np.int64) * 100_000 + t0_us
                base_l = np.arange(80, dtype=np.float64).reshape(10, 8)
                base_h = np.linspace(-1.0, 1.0, 10, dtype=np.float64)
                self._fast_times_us = base_t[::2]
                self._fast_linear = base_l[::2, :]
                self._fast_heading_raw = base_h[::2]

        t_arr, lin_arr, h_arr = _extract_traj_step_args(_NonContigFastTraj(), t0_us, lqr_dt, 10)
        assert t_arr.flags.c_contiguous and lin_arr.flags.c_contiguous and h_arr.flags.c_contiguous
        assert t_arr.shape == (5,) and lin_arr.shape == (5, 8) and h_arr.shape == (5,)
        return

    # (c) Nonlinear AbstractTrajectory with coarse 2-pt get_sampled_trajectory() vs curved get_state_at_times()
    class _NonlinearTraj(AbstractTrajectory):
        @property
        def start_time(self) -> TimePoint:
            return TimePoint(t0_us)

        @property
        def end_time(self) -> TimePoint:
            return TimePoint(t0_us + 1_000_000)

        def _eval(self, t_us: int) -> EgoState:
            dt = (t_us - t0_us) * 1e-6
            x = 5.0 * dt + 0.5 * accel * dt * dt
            y = curv * (dt**3) * 10.0
            return EgoState.build_from_rear_axle(
                StateSE2(x, y, curv * dt),
                StateVector2D(5.0 + accel * dt, 0.0),
                StateVector2D(accel, 0.0),
                0.0,
                TimePoint(t_us),
                vp,
            )

        def get_state_at_time(self, time_point: TimePoint) -> EgoState:
            return self._eval(time_point.time_us)

        def get_state_at_times(self, time_points: List[TimePoint]) -> List[EgoState]:
            return [self._eval(tp.time_us) for tp in time_points]

        def get_sampled_trajectory(self) -> List[EgoState]:
            # Intentionally coarse 2-point endpoints only!
            return [self._eval(t0_us), self._eval(t0_us + 1_000_000)]

    cur_ts = t0_us + cur_off_us
    t_arr, rx, ry, rh = _extract_traj_step_args(_NonlinearTraj(), cur_ts, lqr_dt, 10)
    # Must sample dense lqr_dt grid (NOT just 2 endpoints!) and include cur_ts!
    assert len(t_arr) > 2
    assert cur_ts in set(t_arr.tolist())
    assert np.all(np.diff(t_arr) > 0)
    # Verify exact nonlinear values at intermediate times
    for ti, xi, yi in zip(t_arr.tolist(), rx.tolist(), ry.tolist()):
        dt = (ti - t0_us) * 1e-6
        assert xi == pytest.approx(5.0 * dt + 0.5 * accel * dt * dt, abs=1e-12)
        assert yi == pytest.approx(curv * (dt**3) * 10.0, abs=1e-12)


# =============================================================================
# [INTERPLANX-BUG-45] History buffer length mismatch & buf_size==1 (-0 slice)
# =============================================================================


@forall(
    trials=30,
    buf_size=sampled_from([0, 1, 2, 3, 5, 10, 25]),
    n_pe=integers(0, 15),
    n_past_obs=integers(0, 15),
    use_worker_fn=booleans(),
)
def test_prop_bug45_history_buffer_slicing_and_buf_size_one(
    buf_size: int, n_pe: int, n_past_obs: int, use_worker_fn: bool
) -> None:
    """[INTERPLANX-BUG-45] _build_history_buffer_from_session handles mismatched past_ego/past_obs and buf_size==1 without -0 slice bug."""
    vp = get_pacifica_parameters()
    t0_us = 2_000_000
    all_past = [make_ego(float(i), 0.0, 0.0, 5.0, t0_us - (n_pe - i) * 100_000, vp) for i in range(n_pe)]
    ego0 = make_ego(100.0, 0.0, 0.0, 5.0, t0_us, vp)

    class _FakeCpp:
        def session_init_ego_states(self, _cap, _vp, _r2c, _vl, _vw, _vh, _types, pe_start: int):
            return ego0, all_past[pe_start:]

    info = {
        "history_buffer_size": buf_size,
        "database_interval": 0.1,
        "past_ego": [None] * n_pe,
        "n_past_obs": n_past_obs,
    }
    eff_buf = max(1, buf_size)
    expected_len = 1 + min(n_pe, n_past_obs, max(0, eff_buf - 1))

    if use_worker_fn:
        wi = _get_worker_imports()
        hbuf, out_ego0 = _build_worker_history_buffer(
            _FakeCpp(),
            None,
            info,
            vp,
            float(vp.rear_axle_to_center),
            float(vp.length),
            float(vp.width),
            float(vp.height),
            wi["LazyDetectionsTracks"],
            wi["SimulationHistoryBuffer"],
        )
    else:
        hbuf, out_ego0 = _build_history_buffer_from_session(_FakeCpp(), None, info, vp)

    assert out_ego0 is ego0
    assert len(hbuf.ego_states) == expected_len
    assert len(hbuf.observations) == expected_len
    assert len(hbuf.ego_states) <= eff_buf
    assert hbuf.ego_states[-1] is ego0
    # Verify exact trailing past ego alignment
    if expected_len > 1:
        assert hbuf.ego_states[:-1] == all_past[n_pe - (expected_len - 1) :]


# =============================================================================
# [INTERPLANX-BUG-46] CowZygote tracked env sync & unset across batches
# =============================================================================


@forall(
    trials=15,
    prefix=sampled_from(["NUPLAN_", "INTERPLAN_", "SIM_"]),
    key_suffix=text(min_size=2, max_size=8, alphabet="ABCDEF0123456789"),
    v1=text(min_size=1, max_size=10, alphabet="abcdef0123456789"),
    v2=text(min_size=1, max_size=10, alphabet="abcdef0123456789"),
)
def test_prop_bug46_sync_child_env_deletes_unset_tracked_vars(
    prefix: str, key_suffix: str, v1: str, v2: str
) -> None:
    """[INTERPLANX-BUG-46] _sync_child_env sets, updates, and deletes tracked prefix env vars while preserving untracked keys."""
    tracked_k = f"{prefix}PROP_TEST_{key_suffix}"
    untracked_k = f"UNTRACKED_PROP_{key_suffix}"
    with _temp_env(**{tracked_k: None, untracked_k: "keep_me"}):
        snap_base = {k: v for k, v in os.environ.items() if k.startswith(("NUPLAN_", "INTERPLAN_", "SIM_"))}
        # Batch 1: set tracked_k = v1
        _sync_child_env({**snap_base, tracked_k: v1})
        assert os.environ.get(tracked_k) == v1
        assert os.environ.get(untracked_k) == "keep_me"
        # Batch 2: modify tracked_k = v2
        _sync_child_env({**snap_base, tracked_k: v2})
        assert os.environ.get(tracked_k) == v2
        # Batch 3: unset tracked_k -> MUST be removed from os.environ!
        _sync_child_env(snap_base)
        assert tracked_k not in os.environ
        assert os.environ.get(untracked_k) == "keep_me"


def test_prop_bug46_cow_zygote_live_worker_env_unset_across_batches(
    tmp_path: Path, synth_gpkg_db
) -> None:
    """[INTERPLANX-BUG-46] Persistent CowZygoteClient child workers observe set -> modify -> unset of tracked env vars."""
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("_fast_interplan_cpp unavailable")

    _root, maps_root, db_path, map_name, init_tok, init_ts, _rbs = synth_gpkg_db
    gpkg = resolve_local_gpkg_path(str(maps_root), "1.0", map_name)
    assert gpkg is not None
    vp = get_pacifica_parameters()
    base_db_req = (str(db_path), init_tok, init_ts, 0.2, 0.0, 0.5, 2)
    spec = {
        "map_idx": 0,
        "base_db_idx": 0,
        "map_root": str(maps_root),
        "map_version": "1.0",
        "map_name": map_name,
        "scenario_name": "b46",
        "scenario_type": "test",
        "log_name": "synth_log",
        "planner_name": "p",
        "token": init_tok,
        "augment_agents": False,
        "history_buffer_size": 2,
        "metrics": {"enabled": False},
        "controller": {"lqr_dt": 0.1, "tracking_horizon": 10},
        "obs": {"open_loop_mask": 0},
    }

    client = CowZygoteClient()
    try:
        for batch_env, exp_pres, exp_abs in [
            ({"SIM_PROP_B46": "val_one"}, {"SIM_PROP_B46": "val_one"}, []),
            ({"SIM_PROP_B46": "val_two"}, {"SIM_PROP_B46": "val_two"}, []),
            ({}, {}, ["SIM_PROP_B46"]),
        ]:
            planner = _PropEnvProbePlanner(exp_pres, exp_abs)
            req = {
                "gpkg_paths": [gpkg],
                "base_db_reqs": [base_db_req],
                "cpp_threads": 1,
                "vp_table": [(vp, float(vp.rear_axle_to_center), float(vp.length), float(vp.width), float(vp.height))],
                "planner_table": [pickle.dumps(planner, protocol=pickle.HIGHEST_PROTOCOL)],
                "shared_planner_idx": 0,
                "planner_main_file": None,
                "task_meta": [(0, 0, 0, 0, 0, str(maps_root), "1.0", map_name, spec)],
                "city_queues": {0: [0]},
                "num_workers": 1,
                "exit_on_failure": True,
                "sys_path": [p for p in sys.path if p],
                "env_updates": batch_env,
                "preload_torch": False,
                "preload_nuplan_map": False,
                "preload_modules": [],
                "affinity": None,
            }
            status, _ms, rows = client.execute_batch(req)
            assert status == "ok" and len(rows) == 1
            assert rows[0][1] is True, f"Worker failed env probe: {rows[0][2]}"
    finally:
        client.close()


# =============================================================================
# [INTERPLANX-BUG-47] cow_zygote exit_on_failure=True raises even with ok siblings
# =============================================================================


@forall(
    trials=6,
    n_sc=integers(2, 3),
    fail_idx=integers(0, 2),
    exit_on_failure=booleans(),
)
def test_prop_bug47_cow_zygote_exit_on_failure_with_mixed_siblings(
    tmp_path: Path, synth_gpkg_db, n_sc: int, fail_idx: int, exit_on_failure: bool
) -> None:
    """[INTERPLANX-BUG-47] cow_zygote raises RuntimeError when exit_on_failure=True even if sibling scenarios succeed."""
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("_fast_interplan_cpp unavailable")

    fail_pos = fail_idx % n_sc
    _root, maps_root, db_path, map_name, init_tok, init_ts, _rbs = synth_gpkg_db
    base_runner = _make_synthetic_runner(
        maps_root=maps_root,
        db_path=db_path,
        map_name=map_name,
        init_tok=init_tok,
        t0_us=init_ts,
        metric_dir=tmp_path / f"m47_{n_sc}_{fail_pos}_{int(exit_on_failure)}",
    )
    runners = [
        SimulationRunner(base_runner.simulation, _PropConstVelPlanner(fail=(i == fail_pos), tag=f"s{i}"))
        for i in range(n_sc)
    ]
    worker = SingleMachineParallelExecutor(use_process_pool=True, max_workers=2)

    with _temp_env(INTERPLAN_EXEC_MODE="cow_zygote", NUPLAN_FAST="1", NUPLAN_MATH_MODE="algo_exact"):
        if exit_on_failure:
            with pytest.raises(RuntimeError, match=f"intentional_prop_planner_failure_s{fail_pos}"):
                execute_native_custom_batch(
                    runners,
                    Simulation,
                    worker=worker,
                    num_gpus=None,
                    num_cpus=None,
                    exit_on_failure=True,
                    verbose=False,
                    cpp=cpp,
                    resolve_gpkg_fn=resolve_local_gpkg_path,
                    extract_metrics_spec_fn=_extract_metrics_spec,
                    deliver_metrics_fn=_deliver_native_metric_blobs,
                )
        else:
            reports = execute_native_custom_batch(
                runners,
                Simulation,
                worker=worker,
                num_gpus=None,
                num_cpus=None,
                exit_on_failure=False,
                verbose=False,
                cpp=cpp,
                resolve_gpkg_fn=resolve_local_gpkg_path,
                extract_metrics_spec_fn=_extract_metrics_spec,
                deliver_metrics_fn=_deliver_native_metric_blobs,
            )
            assert reports is not None and len(reports) == n_sc
            for i, rep in enumerate(reports):
                if i == fail_pos:
                    assert rep.succeeded is False
                    assert rep.error_message and f"intentional_prop_planner_failure_s{fail_pos}" in rep.error_message
                else:
                    assert rep.succeeded is True


# =============================================================================
# [INTERPLANX-BUG-48] GPU pipeline cross-city waves, error isolation, runtime cleanup
# =============================================================================


@forall(
    trials=8,
    bad_first_city=booleans(),
    test_unbatched_cleanup=booleans(),
)
def test_prop_bug48_gpu_pipeline_cross_city_isolation_and_runtime_cleanup(
    tmp_path: Path, synth_gpkg_db, bad_first_city: bool, test_unbatched_cleanup: bool
) -> None:
    """[INTERPLANX-BUG-48] _run_gpu_pipeline_batch isolates city waves, isolates malformed trajectories, and clears runtimes on error."""
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("_fast_interplan_cpp unavailable")

    _root, maps_root, db_path, map_name, init_tok, init_ts, _rbs = synth_gpkg_db
    # Build runners across 2 distinct city names (synth-vegas + us-ma-boston)
    r_c0 = _make_synthetic_runner(
        maps_root=maps_root, db_path=db_path, map_name=map_name, init_tok=init_tok, t0_us=init_ts, metric_dir=tmp_path / "m48_a"
    )
    r_c1 = _make_synthetic_runner(
        maps_root=maps_root, db_path=db_path, map_name="us-ma-boston", init_tok=init_tok, t0_us=init_ts, metric_dir=tmp_path / "m48_b"
    )
    gpkg0 = resolve_local_gpkg_path(str(maps_root), "1.0", map_name)
    gpkg1 = resolve_local_gpkg_path(str(maps_root), "1.0", "us-ma-boston")
    assert gpkg0 is not None and gpkg1 is not None

    base_req = (str(db_path), init_tok, init_ts, 0.3, 0.0, 0.5, 2)

    def _spec_for(map_idx: int, mname: str, sname: str) -> dict[str, Any]:
        return {
            "map_idx": map_idx,
            "base_db_idx": 0,
            "map_root": str(maps_root),
            "map_version": "1.0",
            "map_name": mname,
            "scenario_name": sname,
            "scenario_type": "test",
            "log_name": "synth_log",
            "planner_name": "p48",
            "token": init_tok,
            "augment_agents": False,
            "has_density": False,
            "density_char": "l",
            "history_buffer_size": 2,
            "metrics": {"enabled": False},
            "controller": {"lqr_dt": 0.1, "tracking_horizon": 10},
            "obs": {"open_loop_mask": 0},
        }

    plan = CustomExecutionPlan(backend="gpu_pipeline", num_workers=2, cpp_threads=2, batch_size=4, device="cpu")
    cpp.preload_native_resources([gpkg0, gpkg1], [base_req], 2)

    if test_unbatched_cleanup:
        # Shared unbatched planner fails on scenario 0 -> _compute_trajectory_runtimes MUST be cleared before scenario 1!
        class _FailFirstPlanner(_PropConstVelPlanner):
            def __init__(self) -> None:
                super().__init__(speed=5.0, fail=False, tag="shared48")
                self._call_sc = 0
                self._step_in_sc = 0
                self._sc1_completed = 0

            def initialize(self, initialization: PlannerInitialization) -> None:
                super().initialize(initialization)
                self._call_sc += 1
                self._step_in_sc = 0

            def compute_planner_trajectory(self, current_input: PlannerInput) -> InterpolatedTrajectory:
                self._step_in_sc += 1
                if self._call_sc == 1 and self._step_in_sc == 2:
                    raise RuntimeError("fail_step2_in_sc1")
                traj = super().compute_planner_trajectory(current_input)
                if self._call_sc == 1:
                    self._sc1_completed += 1
                return traj

        shared_p = _FailFirstPlanner()
        runners = [SimulationRunner(r_c0.simulation, shared_p), SimulationRunner(r_c0.simulation, shared_p)]
        specs = [_spec_for(0, map_name, "s0"), _spec_for(0, map_name, "s1")]
        res = _run_gpu_pipeline_batch(cpp, runners, [gpkg0], [base_req], specs, plan, exit_on_failure=False)
        assert res[0][0] is False
        assert res[1][0] is True
        # Scenario 0 recorded exactly 1 runtime before failing on step 2; Scenario 1 MUST NOT inherit that leaked entry!
        assert shared_p._sc1_completed == 1
        assert shared_p._step_in_sc >= 1
        assert len(res[1][3]) == shared_p._step_in_sc
        return

    # Batched planner without initialize_batch across 2 cities + 1 malformed trajectory isolated!
    batched_p = _PropBatchedPlanner(bad_scenario_name="bad" if bad_first_city else None, raise_mode="short_traj")
    runners = [
        SimulationRunner(r_c0.simulation, batched_p),
        SimulationRunner(r_c0.simulation, batched_p),
        SimulationRunner(r_c1.simulation, batched_p),
    ]
    specs = [
        _spec_for(0, map_name, "c0_a"),
        _spec_for(0, map_name, "c0_b"),
        _spec_for(1, "us-ma-boston", "c1_a"),
    ]
    res = _run_gpu_pipeline_batch(cpp, runners, [gpkg0, gpkg1], [base_req], specs, plan, exit_on_failure=False)
    assert len(res) == 3
    # Every city wave must stay homogeneous (never interleaving city 0 and city 1 before draining!)
    first_c1 = batched_p._init_cities.index("us-ma-boston")
    assert all(c == map_name for c in batched_p._init_cities[:first_c1])
    assert all(c == "us-ma-boston" for c in batched_p._init_cities[first_c1:])
    if bad_first_city:
        # Scenario 0 returns malformed 1-state trajectory, while sibling Scenario 1 MUST succeed!
        assert res[0][0] is False
        assert res[1][0] is True
    else:
        assert all(r[0] is True for r in res)


# =============================================================================
# [INTERPLANX-BUG-49] Never select fork_cow when multithreaded or CUDA initialized
# =============================================================================


@forall(
    trials=30,
    n_threads=sampled_from([1, 2, 4, 16]),
    cuda_init=booleans(),
    mp_start=sampled_from(["auto", "fork", "forkserver", "spawn"]),
    env_mode=sampled_from(["", "fork_cow"]),
    n_sc=sampled_from([2, 8]),
)
def test_prop_bug49_never_fork_cow_when_multithreaded_or_cuda_init(
    monkeypatch: pytest.MonkeyPatch,
    n_threads: int,
    cuda_init: bool,
    mp_start: str,
    env_mode: str,
    n_sc: int,
) -> None:
    """[INTERPLANX-BUG-49] resolve_custom_execution_plan NEVER picks fork_cow if os_thread_count > 1 or CUDA is initialized."""
    monkeypatch.setattr("interplan._fast.hardware_autotune.os_thread_count", lambda: n_threads)
    monkeypatch.setattr("interplan._fast.hardware_autotune.is_torch_cuda_initialized", lambda: cuda_init)

    fake_runners = [MagicMock(planner=_PropConstVelPlanner(tag=f"p{i}")) for i in range(n_sc)]
    worker = SingleMachineParallelExecutor(use_process_pool=True, max_workers=4, mp_start_method=mp_start)

    with _temp_env(INTERPLAN_EXEC_MODE=env_mode, INTERPLAN_GPU_SERVER_SOCK=None, NUPLAN_GPU_SERVER_SOCK=None):
        plan = resolve_custom_execution_plan(fake_runners, worker=worker)
        if n_threads > 1 or cuda_init:
            assert plan.backend != "fork_cow", f"Unsafe fork_cow chosen for threads={n_threads}, cuda={cuda_init}"
        if cuda_init:
            assert plan.backend == "gpu_pipeline"


def test_prop_bug49_zygote_refuses_fork_if_preload_spawns_thread(tmp_path: Path) -> None:
    """[INTERPLANX-BUG-49] _zygote_server_loop refuses os.fork() and returns 'thread_unsafe' if preload leaves >1 OS thread."""
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")

    bad_mod = tmp_path / "spawn_bg_thread_mod.py"
    bad_mod.write_text(
        "import threading, time\n"
        "_t = threading.Thread(target=lambda: time.sleep(5.0), daemon=True)\n"
        "_t.start()\n",
        encoding="utf-8",
    )
    vp = get_pacifica_parameters()
    client = CowZygoteClient()
    try:
        req = {
            "gpkg_paths": [],
            "base_db_reqs": [],
            "cpp_threads": 1,
            "vp_table": [(vp, 1.461, 5.176, 2.297, 1.777)],
            "planner_table": [pickle.dumps(_PropConstVelPlanner(), protocol=pickle.HIGHEST_PROTOCOL)],
            "shared_planner_idx": 0,
            "planner_main_file": None,
            "task_meta": [],
            "city_queues": {},
            "num_workers": 1,
            "exit_on_failure": True,
            "sys_path": [str(tmp_path)] + [p for p in sys.path if p],
            "env_updates": {},
            "preload_torch": False,
            "preload_nuplan_map": False,
            "preload_modules": ["spawn_bg_thread_mod"],
            "affinity": None,
        }
        status, _ms, rows = client.execute_batch(req)
        assert status == "thread_unsafe" and rows == []
    finally:
        client.close()


# =============================================================================
# [INTERPLANX-BUG-50] Name-spoofed NoOpSimulationLogCallback safety check
# =============================================================================


@forall(
    trials=30,
    spoof_kind=sampled_from(
        ["legit", "wrong_name", "attr_write", "fn_call", "non_none_ret", "inst_dict_override", "missing_hook"]
    ),
    hook_idx=integers(0, 7),
)
def test_prop_bug50_verified_noop_log_callback_bytecode_and_dict_check(
    spoof_kind: str, hook_idx: int
) -> None:
    """[INTERPLANX-BUG-50] is_verified_noop_log_callback accepts ONLY genuine side-effect-free NoOpSimulationLogCallback."""
    hooks = (
        "on_initialization_start",
        "on_initialization_end",
        "on_step_start",
        "on_step_end",
        "on_planner_start",
        "on_planner_end",
        "on_simulation_start",
        "on_simulation_end",
    )
    target_hook = hooks[hook_idx]

    class NoOpSimulationLogCallback(AbstractCallback):
        def on_initialization_start(self, setup: Any, planner: Any) -> None:
            pass

        def on_initialization_end(self, setup: Any, planner: Any) -> None:
            pass

        def on_step_start(self, setup: Any, planner: Any) -> None:
            pass

        def on_step_end(self, setup: Any, planner: Any, sample: Any) -> None:
            pass

        def on_planner_start(self, setup: Any, planner: Any) -> None:
            pass

        def on_planner_end(self, setup: Any, planner: Any, trajectory: Any) -> None:
            pass

        def on_simulation_start(self, setup: Any) -> None:
            pass

        def on_simulation_end(self, setup: Any, planner: Any, history: Any) -> None:
            pass

    if spoof_kind == "legit":
        cb = NoOpSimulationLogCallback()
        assert is_verified_noop_log_callback(cb) is True
        ok, m_dir, md = _extract_metrics_spec(cb)
        assert ok is True and m_dir is None and md == {"enabled": False}
        return

    if spoof_kind == "wrong_name":
        class OtherNameCallback(NoOpSimulationLogCallback):
            pass

        cb = OtherNameCallback()
    elif spoof_kind == "attr_write":
        def _write(self, *a: Any, **kw: Any) -> None:
            self.side_effect = 1

        cls = type("NoOpSimulationLogCallback", (NoOpSimulationLogCallback,), {target_hook: _write})
        cb = cls()
    elif spoof_kind == "fn_call":
        def _call(self, *a: Any, **kw: Any) -> None:
            len(())

        cls = type("NoOpSimulationLogCallback", (NoOpSimulationLogCallback,), {target_hook: _call})
        cb = cls()
    elif spoof_kind == "non_none_ret":
        def _ret(self, *a: Any, **kw: Any) -> Any:
            return 123

        cls = type("NoOpSimulationLogCallback", (NoOpSimulationLogCallback,), {target_hook: _ret})
        cb = cls()
    elif spoof_kind == "inst_dict_override":
        cb = NoOpSimulationLogCallback()
        setattr(cb, target_hook, lambda *a, **kw: None)
    else:  # missing_hook
        ns = {h: (lambda self, *a, **kw: None) for h in hooks if h != target_hook}
        cls = type("NoOpSimulationLogCallback", (object,), ns)
        cb = cls()

    assert is_verified_noop_log_callback(cb) is False
    ok, _m_dir, _md = _extract_metrics_spec(cb)
    assert ok is False


# =============================================================================
# [INTERPLANX-BUG-51] nuplan-devkitX <= 0.2.1 compat & direct_parquet_handoff_context
# =============================================================================


@forall(
    trials=15,
    n_depth=integers(1, 3),
    raise_inner=booleans(),
    worker_threads=integers(1, 8),
    fast_flag=sampled_from(["0", "1"]),
    mode_name=sampled_from(["algo_exact", "math_exact"]),
    fast_returns_none=booleans(),
)
def test_prop_bug51_nuplan_021_compat_direct_parquet_handoff_and_missing_attr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    n_depth: int,
    raise_inner: bool,
    worker_threads: int,
    fast_flag: str,
    mode_name: str,
    fast_returns_none: bool,
) -> None:
    """[INTERPLANX-BUG-51] Exercises metric_handoff ImportError fallback, _install_legacy_nuplan_executor_hook, direct parquet handoff, and legacy WorkerPlan."""
    src_dir = tmp_path / f"src_{n_depth}_{int(raise_inner)}_{fast_flag}_{mode_name}"
    dst_dirs = [tmp_path / f"dst_{n_depth}_{i}_{int(raise_inner)}" for i in range(n_depth)]

    # (a) Nested context stacking & clean restore on normal or exception exit
    assert _resolve_direct_parquet_output_dir(src_dir) is None
    with contextlib.ExitStack() as stack:
        for dd in dst_dirs:
            stack.enter_context(direct_parquet_handoff_context({src_dir: dd}))
            assert _resolve_direct_parquet_output_dir(src_dir) == dd.resolve()
        if raise_inner:
            try:
                with direct_parquet_handoff_context({src_dir: tmp_path / "err_dst"}):
                    assert _resolve_direct_parquet_output_dir(src_dir) == (tmp_path / "err_dst").resolve()
                    raise ValueError("inner_handoff_exc")
            except ValueError:
                pass
            assert _resolve_direct_parquet_output_dir(src_dir) == dst_dirs[-1].resolve()
    assert _resolve_direct_parquet_output_dir(src_dir) is None

    # (b) WorkerPlan without manual_max_workers attribute (nuplan <= 0.2.1) must not raise AttributeError
    class _LegacyPlan:
        def __init__(self, mw: int) -> None:
            self.max_workers = mw

    class _LegacyExec(SingleMachineParallelExecutor):
        def __init__(self, mw: int) -> None:
            self._worker_plan = _LegacyPlan(mw)

        @property
        def worker_plan(self):
            return self._worker_plan

    t_cnt = _resolve_native_thread_count(_LegacyExec(worker_threads), num_scenarios=10, num_cpus=None)
    assert 1 <= t_cnt <= worker_threads

    # (c) _deliver_native_metric_blobs writes direct .parquet files (zero .pickle.temp) when metric_handoff unavailable
    out_pq_dir = tmp_path / f"pq_out_{n_depth}_{worker_threads}"
    metric_src = tmp_path / f"metric_src_{n_depth}_{worker_threads}"
    with monkeypatch.context() as mp:
        mp.setattr("interplan._fast.native_runner.is_metric_file_handoff_active", lambda _p: False)

        class _StubCpp:
            def pack_metric_blobs_to_py(self, meta_list, blob_list, want_columnar: bool):
                assert want_columnar is True
                return {
                    "dummy_metric": {
                        "n_rows": 1,
                        "log_name": ["l0"],
                        "scenario_name": ["s0"],
                        "scenario_type": ["t0"],
                        "planner_name": ["p0"],
                        "metric_computator": ["c0"],
                        "metric_statistics_name": ["dummy_metric"],
                        "metric_score": [0.75],
                        "any_score": True,
                        "metric_score_unit": ["float"],
                        "any_score_unit": True,
                        "metric_category": ["Planning"],
                        "stat_cols": [],
                        "has_any_ts": False,
                    }
                }

        with direct_parquet_handoff_context({metric_src: out_pq_dir}):
            _deliver_native_metric_blobs(
                cpp=_StubCpp(),
                metric_dir=metric_src,
                specs=[{"scenario_type": "t0", "scenario_name": "s0", "planner_name": "p0"}],
                meta_list=[("l0", "s0", "t0", "p0")],
                blob_list=[b"x"],
                num_threads=1,
            )
    assert (out_pq_dir / "dummy_metric.parquet").is_file()
    assert not list(metric_src.glob("*.pickle.temp")) if metric_src.exists() else True

    # (d) Simulated nuplan._fast.metric_handoff ImportError fallback in native_runner.py
    import interplan._fast.native_runner as nr_mod

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "nuplan._fast.metric_handoff", None)
        spec = importlib.util.spec_from_file_location("_test_bug51_legacy_native_runner", nr_mod.__file__)
        assert spec is not None and spec.loader is not None
        legacy_nr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy_nr)
        assert legacy_nr.HAS_NUPLAN_METRIC_HANDOFF is False
        assert legacy_nr.is_metric_file_handoff_active(src_dir) is False
        assert legacy_nr.submit_metric_file_tables(src_dir, {}) is False

    # (e) Exercise _install_legacy_nuplan_executor_hook() in interplan_simulation.py:520-660
    from nuplan.planning.script import utils as _utils_mod
    from nuplan.planning.simulation.runner import executor as _exec_mod

    orig_exec_calls: List[int] = []
    fast_exec_calls: List[int] = []
    seen_handoff_local: List[Optional[Path]] = []
    seen_handoff_s3: List[Optional[Path]] = []

    def _legacy_execute_runners(
        runners: Any,
        worker: Any,
        num_gpus: Any,
        num_cpus: Any,
        exit_on_failure: bool = False,
        verbose: bool = False,
    ) -> Any:
        orig_exec_calls.append(len(runners))
        return ["orig_exec_result"]

    def _legacy_run_runners(runners: Any, common_builder: Any, profiler_name: str, cfg: Any) -> Any:
        seen_handoff_local.append(_resolve_direct_parquet_output_dir(local_sc_dir))
        seen_handoff_s3.append(_resolve_direct_parquet_output_dir(Path("s3://bucket/ignored")))
        return "orig_run_result"

    class _FakeFastSim:
        @classmethod
        def _try_fast_execute_runners(cls, runners, **kwargs):
            fast_exec_calls.append(len(runners))
            if fast_returns_none:
                return None
            return [
                RunnerReport(
                    succeeded=True,
                    error_message=None,
                    start_time=0.0,
                    end_time=0.1,
                    planner_report=None,
                    scenario_name="s51",
                    planner_name="p51",
                    log_name="l51",
                )
            ]

    local_sc_dir = tmp_path / f"legacy_sc_{n_depth}_{worker_threads}"
    local_out_dir = tmp_path / f"legacy_out_{n_depth}_{worker_threads}"
    local_sc_dir.mkdir(parents=True, exist_ok=True)
    local_out_dir.mkdir(parents=True, exist_ok=True)

    with monkeypatch.context() as mp:
        mp.setattr(_exec_mod, "execute_runners", _legacy_execute_runners)
        mp.setattr(_utils_mod, "execute_runners", _legacy_execute_runners)
        mp.setattr(_utils_mod, "run_runners", _legacy_run_runners)
        mp.setattr("interplan._fast.native_runner.HAS_NUPLAN_METRIC_HANDOFF", False)

        # Install hook (and verify second call is cleanly idempotent)
        _install_legacy_nuplan_executor_hook()
        hooked_exec = _exec_mod.execute_runners
        hooked_run = _utils_mod.run_runners
        assert getattr(hooked_exec, "_interplan_fast_hook_installed", False) is True
        assert _utils_mod.execute_runners is hooked_exec
        assert getattr(hooked_run, "_interplan_handoff_hook_installed", False) is True
        _install_legacy_nuplan_executor_hook()
        assert _exec_mod.execute_runners is hooked_exec
        assert _utils_mod.run_runners is hooked_run

        fake_runner = SimulationRunner(_FakeFastSim(), _PropConstVelPlanner(tag="b51"))  # type: ignore[arg-type]
        dummy_worker = MagicMock()

        with _temp_env(NUPLAN_FAST=fast_flag, NUPLAN_MATH_MODE=mode_name):
            exec_res = _exec_mod.execute_runners([fake_runner], dummy_worker, None, None)
            if fast_flag == "1":
                assert len(fast_exec_calls) == 1
                if fast_returns_none:
                    assert exec_res == ["orig_exec_result"]
                    assert len(orig_exec_calls) == 1
                else:
                    assert isinstance(exec_res, list) and len(exec_res) == 1 and exec_res[0].succeeded is True
                    assert len(orig_exec_calls) == 0
            else:
                assert len(fast_exec_calls) == 0
                assert exec_res == ["orig_exec_result"]
                assert len(orig_exec_calls) == 1

            mcb = MetricFileCallback(
                metric_file_output_path=str(local_out_dir),
                scenario_metric_paths=[str(local_sc_dir), "s3://bucket/ignored"],
                delete_scenario_metric_files=True,
            )
            common_builder = types.SimpleNamespace(
                multi_main_callback=types.SimpleNamespace(main_callbacks=[mcb])
            )
            run_res = _utils_mod.run_runners([fake_runner], common_builder, "prof", {})
            assert run_res == "orig_run_result"

        expected_dir = local_out_dir.resolve() if (fast_flag == "1" and mode_name == "algo_exact") else None
        assert seen_handoff_local == [expected_dir]
        assert seen_handoff_s3 == [None]
        assert _resolve_direct_parquet_output_dir(local_sc_dir) is None


# =============================================================================
# [INTERPLANX-BUG-52] Trackio 0.47.1 submodule dir sync, NaN filter, remote block, restore
# =============================================================================


@forall(
    trials=25,
    enabled=booleans(),
    remote_mode=sampled_from(["none", "kw_space", "kw_bucket", "kw_server", "env_space", "env_webhook"]),
    bad_val=floats(-1e4, 1e4, allow_nan=True, allow_infinity=True),
    good_val=floats(-100.0, 100.0, allow_subnormal=False),
    init_fails=booleans(),
    missing_trackio=booleans(),
)
def test_prop_bug52_trackio_dir_sync_nan_filter_remote_reject_and_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    remote_mode: str,
    bad_val: float,
    good_val: float,
    init_fails: bool,
    missing_trackio: bool,
) -> None:
    """[INTERPLANX-BUG-52] log_eval_summary_trackio enforces enabled=False no-op, local-only, 10-submodule TRACKIO_DIR sync, NaN filter, and finally restore."""
    trial_root = tmp_path / f"b52_{random.randrange(1 << 40)}"
    stale_dir = trial_root / "stale_trackio"
    target_dir = trial_root / "target_trackio"
    prior_env_dir = str(trial_root / "prior_env_trackio")

    # Build fake Trackio 0.47.1 submodule tree pointing at stale_dir
    recorded: dict[str, Any] = {"init_calls": 0, "log_calls": [], "finish_calls": 0, "dirs_at_init": {}}
    fake_mods: dict[str, Any] = {}
    for mname in _TRACKIO_DIR_MODULES:
        m = types.ModuleType(mname)
        m.TRACKIO_DIR = stale_dir  # type: ignore[attr-defined]
        m.MEDIA_DIR = stale_dir / "media"  # type: ignore[attr-defined]
        m.ARTIFACTS_DIR = stale_dir / "artifacts"  # type: ignore[attr-defined]
        fake_mods[mname] = m

    def _fake_init(**kw: Any) -> None:
        recorded["init_calls"] += 1
        for mn, mm in fake_mods.items():
            recorded["dirs_at_init"][mn] = (mm.TRACKIO_DIR, mm.MEDIA_DIR, mm.ARTIFACTS_DIR)
        if init_fails:
            raise RuntimeError("fake_trackio_init_boom")

    def _fake_log(payload: dict[str, Any], step: int = 0) -> None:
        recorded["log_calls"].append((dict(payload), step))

    def _fake_finish() -> None:
        recorded["finish_calls"] += 1

    fake_mods["trackio"].init = _fake_init  # type: ignore[attr-defined]
    fake_mods["trackio"].log = _fake_log  # type: ignore[attr-defined]
    fake_mods["trackio"].finish = _fake_finish  # type: ignore[attr-defined]

    saved_sys_mods = {k: sys.modules.get(k) for k in _TRACKIO_DIR_MODULES}
    try:
        for k in _TRACKIO_DIR_MODULES:
            if missing_trackio:
                sys.modules[k] = None  # type: ignore[assignment]
            else:
                sys.modules[k] = fake_mods[k]

        env_setup: dict[str, Optional[str]] = {
            "TRACKIO_DIR": prior_env_dir,
            "TRACKIO_SPACE_ID": None,
            "TRACKIO_BUCKET_ID": None,
            "TRACKIO_DATASET_ID": None,
            "TRACKIO_SERVER_URL": None,
            "TRACKIO_REGISTRY_BUCKET_ID": None,
            "TRACKIO_WEBHOOK_URL": None,
        }
        kw_remote: dict[str, Any] = {}
        if remote_mode == "kw_space":
            kw_remote["space_id"] = "org/space"
        elif remote_mode == "kw_bucket":
            kw_remote["bucket_id"] = "bkt"
        elif remote_mode == "kw_server":
            kw_remote["server_url"] = "https://example.invalid"
        elif remote_mode == "env_space":
            env_setup["TRACKIO_SPACE_ID"] = "org/space"
        elif remote_mode == "env_webhook":
            env_setup["TRACKIO_WEBHOOK_URL"] = "https://example.invalid/hook"

        metrics = {
            "nested": {"good": good_val, "maybe_bad": bad_val, "flag": True, "skip_str": "abc", "skip_none": None},
        }
        cfg = {"_private": "secret", "public_k": 42}

        with _temp_env(**env_setup):
            if not enabled:
                res = log_eval_summary_trackio(metrics, enabled=False, trackio_dir=target_dir, config=cfg, **kw_remote)
                assert res is None
                assert recorded["init_calls"] == 0
                assert not target_dir.exists()
                return

            if remote_mode != "none":
                with pytest.raises(ValueError, match="forbidden"):
                    log_eval_summary_trackio(metrics, enabled=True, trackio_dir=target_dir, config=cfg, **kw_remote)
                assert recorded["init_calls"] == 0
                assert os.environ.get("TRACKIO_DIR") == prior_env_dir
                return

            if missing_trackio:
                with pytest.raises(ImportError, match="trackio>=0.47.1"):
                    log_eval_summary_trackio(metrics, enabled=True, trackio_dir=target_dir, config=cfg)
                assert os.environ.get("TRACKIO_DIR") == prior_env_dir
                return

            if init_fails:
                with pytest.raises(RuntimeError, match="fake_trackio_init_boom"):
                    log_eval_summary_trackio(metrics, enabled=True, trackio_dir=target_dir, config=cfg)
            else:
                payload = log_eval_summary_trackio(metrics, enabled=True, trackio_dir=target_dir, config=cfg)
                assert payload is not None
                assert "nested/good" in payload and "nested/flag" in payload
                assert "nested/skip_str" not in payload and "nested/skip_none" not in payload
                if math.isfinite(bad_val):
                    assert "nested/maybe_bad" in payload
                else:
                    assert "nested/maybe_bad" not in payload
                assert len(recorded["log_calls"]) == 1 and recorded["log_calls"][0][1] == 0
                assert recorded["finish_calls"] == 1

            # During init, ALL 10 submodules MUST have been synced to target_dir!
            for mn, (td, md, ad) in recorded["dirs_at_init"].items():
                assert td == target_dir.resolve(), f"{mn} TRACKIO_DIR stale: {td}"
                assert md == target_dir.resolve() / "media"
                assert ad == target_dir.resolve() / "artifacts"

            # After exit (success OR error), env & ALL 10 submodule constants MUST be restored!
            assert os.environ.get("TRACKIO_DIR") == prior_env_dir
            for mn, mm in fake_mods.items():
                assert mm.TRACKIO_DIR == stale_dir, f"{mn} TRACKIO_DIR leaked after exit"
    finally:
        for k, orig in saved_sys_mods.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig


# =============================================================================
# [INTERPLANX-BUG-53] Real child/__main__ error surfaced (no BrokenPipeError mask)
# =============================================================================


@forall(
    trials=8,
    exc_kind=sampled_from(["ValueError", "RuntimeError", "ImportError", "SyntaxError"]),
    marker=text(min_size=6, max_size=12, alphabet="abcdefghijklmnopqrstuvwxyz0123456789"),
)
def test_prop_bug53_cow_zygote_surfaces_real_error_never_broken_pipe(
    tmp_path: Path, exc_kind: str, marker: str
) -> None:
    """[INTERPLANX-BUG-53] CowZygoteClient surfaces real planner_main_file startup exceptions instead of BrokenPipeError."""
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")

    bad_main = tmp_path / f"bad_main_{exc_kind}_{marker}.py"
    if exc_kind == "SyntaxError":
        bad_main.write_text(f"def broken_{marker}(:\n    pass\n", encoding="utf-8")
    elif exc_kind == "ImportError":
        bad_main.write_text(f"import nonexistent_pkg_{marker}\n", encoding="utf-8")
    else:
        bad_main.write_text(f"raise {exc_kind}('real_err_{marker}')\n", encoding="utf-8")

    vp = get_pacifica_parameters()
    client = CowZygoteClient()
    try:
        req = {
            "gpkg_paths": [],
            "base_db_reqs": [],
            "cpp_threads": 1,
            "vp_table": [(vp, 1.461, 5.176, 2.297, 1.777)],
            "planner_table": [pickle.dumps(_PropConstVelPlanner(), protocol=pickle.HIGHEST_PROTOCOL)],
            "shared_planner_idx": 0,
            "planner_main_file": str(bad_main),
            "task_meta": [(0, 0, 0, 0, 0, "", "", "", {"controller": {"lqr_dt": 0.1, "tracking_horizon": 10}, "metrics": {"enabled": False}})],
            "city_queues": {0: [0]},
            "num_workers": 1,
            "exit_on_failure": True,
            "sys_path": [p for p in sys.path if p],
            "env_updates": {},
            "preload_torch": False,
            "preload_nuplan_map": False,
            "preload_modules": [],
            "affinity": None,
        }
        with pytest.raises(RuntimeError) as exc_info:
            client.execute_batch(req)
        msg = str(exc_info.value)
        assert marker in msg
        assert "BrokenPipeError" not in msg
    finally:
        client.close()


# =============================================================================
# [INTERPLANX-BUG-54] Non-file planner_main_file, nested __main__ refs, script switch/edit
# =============================================================================


@forall(
    trials=6,
    pseudo_path=sampled_from(["<stdin>", "<string>", "/nonexistent/prop_fake_main.py"]),
    sym_suffix=text(min_size=3, max_size=8, alphabet="abcdef0123456789"),
)
def test_prop_bug54_cow_zygote_nonfile_main_script_switch_and_edit_reload(
    tmp_path: Path, synth_gpkg_db, monkeypatch: pytest.MonkeyPatch, pseudo_path: str, sym_suffix: str
) -> None:
    """[INTERPLANX-BUG-54] Exercises execute_native_custom_batch nested __main__ detection & isfile filter, plus zygote script switch/reload."""
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("_fast_interplan_cpp unavailable")

    _root, maps_root, db_path, map_name, init_tok, init_ts, _rbs = synth_gpkg_db
    base_runner = _make_synthetic_runner(
        maps_root=maps_root,
        db_path=db_path,
        map_name=map_name,
        init_tok=init_tok,
        t0_us=init_ts,
        metric_dir=tmp_path / f"m54_{sym_suffix}",
    )

    helper_cls_name = f"NestedMainHelper_{sym_suffix}"
    script_nested = tmp_path / f"sc_nested_{sym_suffix}.py"
    script_nested.write_text(
        f"class {helper_cls_name}:\n"
        f"    def __init__(self, speed: float = 5.5) -> None:\n"
        f"        self.speed = float(speed)\n",
        encoding="utf-8",
    )

    sym_a = f"SYM_A_{sym_suffix}"
    sym_b = f"SYM_B_{sym_suffix}"
    script_a = tmp_path / f"sc_a_{sym_suffix}.py"
    script_b = tmp_path / f"sc_b_{sym_suffix}.py"
    script_a.write_text(f"{sym_a} = 1\n", encoding="utf-8")
    script_b.write_text(
        f"import sys\n"
        f"if {sym_a!r} in sys.modules['__main__'].__dict__:\n"
        f"    raise AssertionError('stale_symbol_leaked')\n"
        f"{sym_b} = 2\n",
        encoding="utf-8",
    )

    vp = get_pacifica_parameters()
    base_req = {
        "gpkg_paths": [],
        "base_db_reqs": [],
        "cpp_threads": 1,
        "vp_table": [(vp, 1.461, 5.176, 2.297, 1.777)],
        "planner_table": [pickle.dumps(_PropConstVelPlanner(), protocol=pickle.HIGHEST_PROTOCOL)],
        "shared_planner_idx": 0,
        "task_meta": [],
        "city_queues": {},
        "num_workers": 1,
        "exit_on_failure": True,
        "sys_path": [p for p in sys.path if p],
        "env_updates": {},
        "preload_torch": False,
        "preload_nuplan_map": False,
        "preload_modules": [],
        "affinity": None,
    }

    client = CowZygoteClient()
    captured_reqs: List[dict[str, Any]] = []
    orig_exec_batch = client.execute_batch

    def _spy_exec_batch(req: dict[str, Any]):
        captured_reqs.append(dict(req))
        return orig_exec_batch(req)

    worker = SingleMachineParallelExecutor(use_process_pool=True, max_workers=2)
    main_mod = sys.modules["__main__"]
    had_main_file = hasattr(main_mod, "__file__")
    orig_main_file = getattr(main_mod, "__file__", None)

    try:
        # 1. Exercise execute_native_custom_batch() nested __main__ reference detection (b"__main__" in pb):
        #    _PropNestedMainPlanner itself is NOT in __main__, only its nested self._helper is!
        #    Use 2 runners so resolve_custom_execution_plan selects cow_zygote (n_sc == 1 uses sequential).
        ns_exec: dict[str, Any] = {}
        exec(compile(script_nested.read_text(encoding="utf-8"), str(script_nested), "exec"), ns_exec)
        helper_cls = ns_exec[helper_cls_name]
        helper_cls.__module__ = "__main__"
        setattr(main_mod, helper_cls_name, helper_cls)
        main_mod.__file__ = str(script_nested)

        nested_planner = _PropNestedMainPlanner(helper=helper_cls(5.5), tag=f"n54_{sym_suffix}")
        assert type(nested_planner).__module__ != "__main__"
        assert b"__main__" in pickle.dumps(nested_planner, protocol=pickle.HIGHEST_PROTOCOL)

        with monkeypatch.context() as mp:
            mp.setattr(client, "execute_batch", _spy_exec_batch)
            mp.setattr("interplan._fast._cow_zygote.get_cow_zygote_client", lambda: client)
            with _temp_env(INTERPLAN_EXEC_MODE="cow_zygote", NUPLAN_FAST="1", NUPLAN_MATH_MODE="algo_exact"):
                reports_nested = execute_native_custom_batch(
                    [
                        SimulationRunner(base_runner.simulation, nested_planner),
                        SimulationRunner(base_runner.simulation, nested_planner),
                    ],
                    Simulation,
                    worker=worker,
                    num_gpus=None,
                    num_cpus=None,
                    exit_on_failure=True,
                    verbose=False,
                    cpp=cpp,
                    resolve_gpkg_fn=resolve_local_gpkg_path,
                    extract_metrics_spec_fn=_extract_metrics_spec,
                    deliver_metrics_fn=_deliver_native_metric_blobs,
                )
        assert reports_nested is not None and len(reports_nested) == 2 and all(r.succeeded for r in reports_nested)
        assert len(captured_reqs) == 1
        assert captured_reqs[-1]["planner_main_file"] == str(script_nested)

        # 2. Exercise execute_native_custom_batch() os.path.isfile(_raw_main_file) filtering on pseudo/non-file paths!
        main_mod.__file__ = pseudo_path
        pseudo_planner = _PropConstVelPlanner(tag="__main__")
        assert b"__main__" in pickle.dumps(pseudo_planner, protocol=pickle.HIGHEST_PROTOCOL)
        with monkeypatch.context() as mp:
            mp.setattr(client, "execute_batch", _spy_exec_batch)
            mp.setattr("interplan._fast._cow_zygote.get_cow_zygote_client", lambda: client)
            with _temp_env(INTERPLAN_EXEC_MODE="cow_zygote", NUPLAN_FAST="1", NUPLAN_MATH_MODE="algo_exact"):
                reports_pseudo = execute_native_custom_batch(
                    [
                        SimulationRunner(base_runner.simulation, pseudo_planner),
                        SimulationRunner(base_runner.simulation, pseudo_planner),
                    ],
                    Simulation,
                    worker=worker,
                    num_gpus=None,
                    num_cpus=None,
                    exit_on_failure=True,
                    verbose=False,
                    cpp=cpp,
                    resolve_gpkg_fn=resolve_local_gpkg_path,
                    extract_metrics_spec_fn=_extract_metrics_spec,
                    deliver_metrics_fn=_deliver_native_metric_blobs,
                )
        assert reports_pseudo is not None and len(reports_pseudo) == 2 and all(r.succeeded for r in reports_pseudo)
        assert len(captured_reqs) == 2
        assert captured_reqs[-1]["planner_main_file"] is None

        # 3. Direct CowZygoteClient checks: pseudo_path ignored, script switch evicts stale symbols, on-disk edit reloads
        r0 = client.execute_batch({**base_req, "planner_main_file": pseudo_path})
        assert r0[0] == "ok" and r0[2] == []
        r1 = client.execute_batch({**base_req, "planner_main_file": str(script_a)})
        assert r1[0] == "ok"
        r2 = client.execute_batch({**base_req, "planner_main_file": str(script_b)})
        assert r2[0] == "ok"
        script_b.write_text(
            f"raise ValueError('reloaded_edit_{sym_suffix}')\n",
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match=f"reloaded_edit_{sym_suffix}"):
            client.execute_batch({**base_req, "planner_main_file": str(script_b)})
    finally:
        if hasattr(main_mod, helper_cls_name):
            delattr(main_mod, helper_cls_name)
        if had_main_file:
            main_mod.__file__ = orig_main_file
        elif hasattr(main_mod, "__file__"):
            delattr(main_mod, "__file__")
        client.close()


# =============================================================================
# [INTERPLANX-BUG-55] Forked child detaches inherited CowZygoteClient cleanly
# =============================================================================


@forall(
    trials=6,
    child_action=sampled_from(["close_only", "prewarm_and_close", "batch_and_close"]),
)
def test_prop_bug55_forked_child_detaches_without_killing_parent_zygote(child_action: str) -> None:
    """[INTERPLANX-BUG-55] Forked child detaches inherited CowZygoteClient without terminating parent's live zygote."""
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")

    # Run inside a fresh single-threaded subprocess so os.fork() is 100% warning-free and deadlock-free!
    script = (
        "import os, pickle, sys\n"
        "from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters\n"
        "from interplan._fast._cow_zygote import CowZygoteClient\n"
        "vp = get_pacifica_parameters()\n"
        "pw_req = {'sys_path': [p for p in sys.path if p], 'env_updates': {}, 'preload_torch': False, "
        "'preload_modules': [], 'gpkg_paths': [], 'preload_nuplan_map': False, 'cpp_threads': 1, 'affinity': None}\n"
        "batch_req = {'gpkg_paths': [], 'base_db_reqs': [], 'cpp_threads': 1, "
        "'vp_table': [(vp, 1.461, 5.176, 2.297, 1.777)], "
        "'planner_table': [], "
        "'shared_planner_idx': None, 'planner_main_file': None, 'task_meta': [], 'city_queues': {}, "
        "'num_workers': 1, 'exit_on_failure': True, 'sys_path': [p for p in sys.path if p], "
        "'env_updates': {}, 'preload_torch': False, 'preload_nuplan_map': False, 'preload_modules': [], 'affinity': None}\n"
        "client = CowZygoteClient()\n"
        "try:\n"
        "    client.prewarm(pw_req)\n"
        "    parent_zpid = client._proc.pid\n"
        "    pid = os.fork()\n"
        "    if pid == 0:\n"
        "        ok = False\n"
        "        try:\n"
        f"            act = {child_action!r}\n"
        "            if act == 'close_only':\n"
        "                client.close()\n"
        "                ok = (client._owner_pid == os.getpid() and client._proc is None)\n"
        "            elif act == 'prewarm_and_close':\n"
        "                client.prewarm(pw_req)\n"
        "                ok = (client._owner_pid == os.getpid() and client._proc is not None and client._proc.pid != parent_zpid)\n"
        "                client.close()\n"
        "            else:\n"
        "                st, _ms, rows = client.execute_batch(batch_req)\n"
        "                ok = (st == 'ok' and rows == [] and client._owner_pid == os.getpid() and client._proc is not None and client._proc.pid != parent_zpid)\n"
        "                client.close()\n"
        "        except Exception:\n"
        "            ok = False\n"
        "        os._exit(0 if ok else 3)\n"
        "    _, wstatus = os.waitpid(pid, 0)\n"
        "    assert os.WIFEXITED(wstatus) and os.WEXITSTATUS(wstatus) == 0\n"
        "    assert client._proc is not None and client._proc.poll() is None and client._proc.pid == parent_zpid\n"
        "    st, _ms, rows = client.execute_batch(batch_req)\n"
        "    assert st == 'ok' and rows == []\n"
        "finally:\n"
        "    client.close()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"


# =============================================================================
# [INTERPLANX-BUG-56] k consecutive prewarm() calls drain without framing desync
# =============================================================================


@forall(
    trials=8,
    k1=sampled_from([0, 1, 2, 3, 5]),
    k2=sampled_from([0, 1, 2, 4]),
)
def test_prop_bug56_multiple_queued_prewarms_drain_cleanly(k1: int, k2: int) -> None:
    """[INTERPLANX-BUG-56] k consecutive prewarm() calls drain exact k 'prewarm_ok' frames with zero desync."""
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")

    vp = get_pacifica_parameters()
    pw_req = {
        "sys_path": [p for p in sys.path if p],
        "env_updates": {},
        "preload_torch": False,
        "preload_modules": [],
        "gpkg_paths": [],
        "preload_nuplan_map": False,
        "cpp_threads": 1,
        "affinity": None,
    }
    batch_req = {
        "gpkg_paths": [],
        "base_db_reqs": [],
        "cpp_threads": 1,
        "vp_table": [(vp, 1.461, 5.176, 2.297, 1.777)],
        "planner_table": [pickle.dumps(_PropConstVelPlanner(), protocol=pickle.HIGHEST_PROTOCOL)],
        "shared_planner_idx": 0,
        "planner_main_file": None,
        "task_meta": [],
        "city_queues": {},
        "num_workers": 1,
        "exit_on_failure": True,
        "sys_path": [p for p in sys.path if p],
        "env_updates": {},
        "preload_torch": False,
        "preload_nuplan_map": False,
        "preload_modules": [],
        "affinity": None,
    }

    client = CowZygoteClient()
    try:
        for k in (k1, k2):
            for _ in range(k):
                client.prewarm(pw_req)
            assert client._pending_prewarms == k
            assert client._prewarm_pending is (k > 0)
            st, _ms, rows = client.execute_batch(batch_req)
            assert st == "ok" and rows == []
            assert client._pending_prewarms == 0
    finally:
        client.close()


# =============================================================================
# [INTERPLANX-BUG-57] Closing CowZygoteClient mid-prewarm: no traceback/hang/zombie
# =============================================================================


@forall(
    trials=6,
    delay_ms=sampled_from([0, 5, 15, 35, 60]),
)
def test_prop_bug57_close_during_prewarm_clean_fast_no_zombie(delay_ms: int) -> None:
    """[INTERPLANX-BUG-57] Closing CowZygoteClient mid-prewarm exits quickly with zero BrokenPipeError stderr and no zombie."""
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")

    script = (
        "import os, sys, time\n"
        "from interplan._fast._cow_zygote import CowZygoteClient\n"
        "c = CowZygoteClient()\n"
        "c.prewarm({'sys_path': [p for p in sys.path if p], 'env_updates': {}, 'preload_torch': False, "
        "'preload_modules': ['nuplan.common.maps.nuplan_map.nuplan_map'], 'gpkg_paths': [], "
        "'preload_nuplan_map': False, 'cpp_threads': 1, 'affinity': None})\n"
        "zpid = c._proc.pid\n"
        f"time.sleep({delay_ms / 1000.0:.4f})\n"
        "c.close()\n"
        "assert c._proc is None\n"
        "try:\n"
        "    os.waitpid(zpid, os.WNOHANG)\n"
        "    raise AssertionError('zygote was left unreaped as zombie!')\n"
        "except ChildProcessError:\n"
        "    pass\n"
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert "BrokenPipeError" not in proc.stderr and "Traceback" not in proc.stderr, proc.stderr
    assert elapsed < 3.0


# =============================================================================
# [INTERPLANX-BUG-58] Transient Linux thread-reaping race via _wait_single_thread
# =============================================================================


@forall(
    trials=20,
    transient_polls=integers(0, 6),
    converges=booleans(),
)
def test_prop_bug58_wait_single_thread_tolerates_reaping_delay(
    monkeypatch: pytest.MonkeyPatch, transient_polls: int, converges: bool
) -> None:
    """[INTERPLANX-BUG-58] _wait_single_thread waits out brief /proc/self/task reaping delays while catching persistent threads."""
    calls = [0]
    now = [0.0]

    def _fake_os_threads() -> int:
        calls[0] += 1
        if converges and calls[0] > transient_polls:
            return 1
        return 2

    def _fake_monotonic() -> float:
        return now[0]

    def _fake_sleep(dt: float) -> None:
        now[0] += dt

    monkeypatch.setattr("interplan._fast._cow_zygote._os_thread_count", _fake_os_threads)
    monkeypatch.setattr("interplan._fast._cow_zygote.time.monotonic", _fake_monotonic)
    monkeypatch.setattr("interplan._fast._cow_zygote.time.sleep", _fake_sleep)
    got = _wait_single_thread(timeout_s=0.02)
    if converges:
        assert got == 1
    else:
        assert got == 2


def test_prop_bug58_rapid_overlapped_preload_batches_no_spurious_multithreaded(synth_gpkg_db) -> None:
    """[INTERPLANX-BUG-58] Rapid back-to-back CoW zygote batches with overlapped C++20 preload threads never spuriously fail."""
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")

    _root, maps_root, db_path, map_name, init_tok, init_ts, _rbs = synth_gpkg_db
    gpkg = resolve_local_gpkg_path(str(maps_root), "1.0", map_name)
    assert gpkg is not None
    vp = get_pacifica_parameters()
    base_db_req = (str(db_path), init_tok, init_ts, 0.2, 0.0, 0.5, 2)

    client = CowZygoteClient()
    try:
        for i in range(6):
            req = {
                "gpkg_paths": [gpkg],
                "base_db_reqs": [base_db_req],
                "cpp_threads": 2,
                "vp_table": [(vp, 1.461, 5.176, 2.297, 1.777)],
                "planner_table": [pickle.dumps(_PropConstVelPlanner(tag=f"b{i}"), protocol=pickle.HIGHEST_PROTOCOL)],
                "shared_planner_idx": 0,
                "planner_main_file": None,
                "task_meta": [],
                "city_queues": {},
                "num_workers": 1,
                "exit_on_failure": True,
                "sys_path": [p for p in sys.path if p],
                "env_updates": {},
                "preload_torch": False,
                "preload_nuplan_map": True,
                "preload_modules": [],
                "affinity": None,
            }
            st, _ms, rows = client.execute_batch(req)
            assert st == "ok" and rows == []
    finally:
        client.close()


# =============================================================================
# [INTERPLANX-BUG-59] Zygote pre-preload env sync & idle-zygote memory release
# =============================================================================


@forall(
    trials=6,
    env_val_1=text(min_size=3, max_size=8, alphabet="abcdef0123456789"),
    env_val_2=text(min_size=3, max_size=8, alphabet="abcdef0123456789"),
    native_flag=sampled_from(["0", "1"]),
)
def test_prop_bug59_zygote_pre_preload_env_sync_and_idle_memory_release(
    tmp_path: Path, env_val_1: str, env_val_2: str, native_flag: str
) -> None:
    """[INTERPLANX-BUG-59] _zygote_server_loop syncs env before preload/fork AND drops batch references in finally."""
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")

    # Script executed INSIDE zygote before fork: asserts env synced AND registers a weakref to verify GC release!
    probe_1 = tmp_path / f"z59_1_{env_val_1}.py"
    probe_1.write_text(
        "import os\n"
        f"assert os.environ.get('INTERPLAN_Z59_TAG') == {env_val_1!r}, os.environ.get('INTERPLAN_Z59_TAG')\n"
        f"assert os.environ.get('NUPLAN_FAST_NATIVE_MAP') == {native_flag!r}\n",
        encoding="utf-8",
    )
    probe_2 = tmp_path / f"z59_2_{env_val_2}.py"
    probe_2.write_text(
        "import gc, os\n"
        f"assert os.environ.get('INTERPLAN_Z59_TAG') == {env_val_2!r}, os.environ.get('INTERPLAN_Z59_TAG')\n"
        "assert 'INTERPLAN_Z59_STALE' not in os.environ\n"
        "gc.collect()\n"
        "# Verify previous batch's _PropConstVelPlanner is NOT pinned alive in idle zygote!\n"
        "for obj in gc.get_objects():\n"
        "    if type(obj).__name__ == '_PropConstVelPlanner' and getattr(obj, '_tag', None) == 'pin_check_batch1':\n"
        "        raise AssertionError('idle zygote leaked previous batch preloaded_shared_planner!')\n",
        encoding="utf-8",
    )

    vp = get_pacifica_parameters()
    base = {
        "gpkg_paths": [],
        "base_db_reqs": [],
        "cpp_threads": 1,
        "vp_table": [(vp, 1.461, 5.176, 2.297, 1.777)],
        "shared_planner_idx": 0,
        "task_meta": [],
        "city_queues": {},
        "num_workers": 1,
        "exit_on_failure": True,
        "sys_path": [p for p in sys.path if p],
        "preload_torch": False,
        "preload_nuplan_map": False,
        "preload_modules": [],
        "affinity": None,
    }
    client = CowZygoteClient()
    try:
        r1 = client.execute_batch(
            {
                **base,
                "planner_table": [pickle.dumps(_PropConstVelPlanner(tag="pin_check_batch1"), protocol=pickle.HIGHEST_PROTOCOL)],
                "planner_main_file": str(probe_1),
                "env_updates": {
                    "INTERPLAN_Z59_TAG": env_val_1,
                    "INTERPLAN_Z59_STALE": "must_be_deleted",
                    "NUPLAN_FAST_NATIVE_MAP": native_flag,
                },
            }
        )
        assert r1[0] == "ok"
        r2 = client.execute_batch(
            {
                **base,
                "planner_table": [pickle.dumps(_PropConstVelPlanner(tag="batch2"), protocol=pickle.HIGHEST_PROTOCOL)],
                "planner_main_file": str(probe_2),
                "env_updates": {
                    "INTERPLAN_Z59_TAG": env_val_2,
                    "NUPLAN_FAST_NATIVE_MAP": "0" if native_flag == "1" else "1",
                },
            }
        )
        assert r2[0] == "ok"
    finally:
        client.close()


# =============================================================================
# [INTERPLANX-BUG-60] _WORKER_MAP_CACHE keys on (..., gpkg_path, use_native)
# =============================================================================


@forall(
    trials=8,
    seq=lists(
        sampled_from([("1", "1", 0), ("1", "0", 0), ("0", "1", 0), ("1", "1", 1), ("1", "0", 1)]),
        min_size=4,
        max_size=5,
    ),
    reverse_cow_order=booleans(),
)
def test_prop_bug60_worker_map_cache_respects_native_override_and_gpkg_path(
    synth_gpkg_db, monkeypatch: pytest.MonkeyPatch, seq: List[Tuple[str, str, int]], reverse_cow_order: bool
) -> None:
    """[INTERPLANX-BUG-60] _WORKER_MAP_CACHE isolates native/non-native & gpkg_path without aliasing, and _cow_zygote map_proxies uses a 4-tuple key."""
    _root, maps_root, db_path, map_name, init_tok, init_ts, _rbs = synth_gpkg_db
    gpkg_a = resolve_local_gpkg_path(str(maps_root), "1.0", map_name)
    gpkg_b = resolve_local_gpkg_path(str(maps_root), "1.0", "us-ma-boston")
    assert gpkg_a is not None and gpkg_b is not None and gpkg_a != gpkg_b
    gpkgs = (gpkg_a, gpkg_b)

    class _NativeMapSentinel:
        def __init__(self, gpkg_path: str, map_root: str, map_version: str, mname: str) -> None:
            self.gpkg_path = gpkg_path
            self.map_root = map_root
            self.map_version = map_version
            self.map_name = mname

    native_created: dict[str, _NativeMapSentinel] = {}

    def _fake_get_native_backed_map_api(gpkg_path: str, map_root: str, map_version: str, mname: str) -> _NativeMapSentinel:
        sent = _NativeMapSentinel(gpkg_path, map_root, map_version, mname)
        native_created[gpkg_path] = sent
        return sent

    # Ensure every trial tests transitions across native gpkg_a, native gpkg_b, and non-native NuPlanMap on the SAME map_name!
    full_seq = [("1", "1", 0), ("1", "1", 1), ("1", "0", 0), ("0", "1", 1)] + list(seq)

    proxy_cls = _get_worker_imports()["LazyMapProxy"]
    _WORKER_MAP_CACHE.clear()
    try:
        with monkeypatch.context() as mp:
            if "nuplan._fast.native_map_api" in sys.modules:
                mp.setattr("nuplan._fast.native_map_api.get_native_backed_map_api", _fake_get_native_backed_map_api)
            else:
                try:
                    import nuplan._fast.native_map_api  # noqa: F401

                    mp.setattr("nuplan._fast.native_map_api.get_native_backed_map_api", _fake_get_native_backed_map_api)
                except ImportError:
                    fake_mod = types.ModuleType("nuplan._fast.native_map_api")
                    fake_mod.get_native_backed_map_api = _fake_get_native_backed_map_api  # type: ignore[attr-defined]
                    mp.setitem(sys.modules, "nuplan._fast.native_map_api", fake_mod)

            seen_keys: set[Tuple[Any, ...]] = set()
            seen_reals: dict[Tuple[str, bool], Any] = {}
            for fast_flag, native_flag, g_idx in full_seq:
                gpath = gpkgs[g_idx]
                with _temp_env(
                    NUPLAN_FAST=fast_flag, NUPLAN_FAST_NATIVE_MAP=native_flag, NUPLAN_FAST_CPP="1", INTERPLAN_CPP="1"
                ):
                    proxy = proxy_cls(str(maps_root), "1.0", map_name, gpkg_path=gpath)
                    real = proxy._ensure_real()
                    use_native = (fast_flag != "0") and (native_flag != "0")
                    expected_key = (str(maps_root), "1.0", map_name, gpath, use_native)
                    seen_keys.add(expected_key)
                    assert expected_key in _WORKER_MAP_CACHE
                    if use_native:
                        assert isinstance(real, _NativeMapSentinel), (
                            f"Expected _NativeMapSentinel when use_native=True, got {type(real)}"
                        )
                        assert real.gpkg_path == gpath
                    else:
                        assert not isinstance(real, _NativeMapSentinel)
                        assert type(real).__name__ == "NuPlanMap", (
                            f"Expected NuPlanMap when use_native=False, got {type(real)}"
                        )
                    seen_reals[(gpath, use_native)] = real

            # Prove non-aliasing across gpkg_a vs gpkg_b AND use_native=True vs False!
            assert seen_reals[(gpkg_a, True)] is not seen_reals[(gpkg_b, True)]
            assert seen_reals[(gpkg_a, True)].gpkg_path == gpkg_a
            assert seen_reals[(gpkg_b, True)].gpkg_path == gpkg_b
            assert seen_reals[(gpkg_a, True)] is not seen_reals[(gpkg_a, False)]
            assert seen_keys.issubset(set(_WORKER_MAP_CACHE.keys()))
    finally:
        _WORKER_MAP_CACHE.clear()

    # Part (b): Verify _cow_zygote.py map_proxies 4-tuple key (map_root, map_version, map_name, gpkg_path)
    # on a single worker processing 2 tasks with identical (map_root, map_version, map_name) but distinct gpkg_path!
    if sys.platform == "linux" and get_interplan_cpp() is not None:
        vp = get_pacifica_parameters()
        ordered_gpkgs = [gpkg_b, gpkg_a] if reverse_cow_order else [gpkg_a, gpkg_b]
        base_db_req = (str(db_path), init_tok, init_ts, 0.3, 0.0, 0.5, 2)
        sp_common = {
            "base_db_idx": 0,
            "map_root": str(maps_root),
            "map_version": "1.0",
            "map_name": map_name,
            "scenario_type": "test",
            "log_name": "synth_log",
            "planner_name": "p60",
            "token": init_tok,
            "augment_agents": False,
            "has_density": False,
            "density_char": "l",
            "history_buffer_size": 2,
            "metrics": {"enabled": False},
            "controller": {"lqr_dt": 0.1, "tracking_horizon": 10},
            "obs": {"open_loop_mask": 0},
        }
        p_bytes = [
            pickle.dumps(_PropMapProxyGpkgProbePlanner(ordered_gpkgs[0], tag="t0"), protocol=pickle.HIGHEST_PROTOCOL),
            pickle.dumps(_PropMapProxyGpkgProbePlanner(ordered_gpkgs[1], tag="t1"), protocol=pickle.HIGHEST_PROTOCOL),
        ]
        # Both tasks have the EXACT SAME (map_root, map_version, map_name), differing ONLY in map_idx -> gpkg_path!
        task_meta = [
            (0, 0, 0, 0, 0, str(maps_root), "1.0", map_name, {**sp_common, "map_idx": 0, "scenario_name": "s60_0"}),
            (1, 1, 0, 1, 0, str(maps_root), "1.0", map_name, {**sp_common, "map_idx": 1, "scenario_name": "s60_1"}),
        ]
        req = {
            "gpkg_paths": ordered_gpkgs,
            "base_db_reqs": [base_db_req],
            "cpp_threads": 1,
            "vp_table": [(vp, float(vp.rear_axle_to_center), float(vp.length), float(vp.width), float(vp.height))],
            "planner_table": p_bytes,
            "shared_planner_idx": None,
            "planner_main_file": None,
            "task_meta": task_meta,
            "city_queues": {0: [0], 1: [1]},
            "num_workers": 1,
            "exit_on_failure": True,
            "sys_path": [p for p in sys.path if p],
            "env_updates": {"NUPLAN_FAST": "1", "NUPLAN_FAST_NATIVE_MAP": "1"},
            "preload_torch": False,
            "preload_nuplan_map": False,
            "preload_modules": ["tests.test_bugfix_properties"],
            "affinity": None,
        }
        client = CowZygoteClient()
        try:
            status, _load_ms, rows = client.execute_batch(req)
            assert status == "ok"
            by_idx = {r[0]: r for r in rows}
            assert len(by_idx) == 2
            assert by_idx[0][1] is True, f"Task 0 failed: {by_idx[0][2]}"
            assert by_idx[1][1] is True, f"Task 1 failed: {by_idx[1][2]}"
        finally:
            client.close()
