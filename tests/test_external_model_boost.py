"""Tests for interPlanX external-model acceleration: C-API ego rear_axle + TrackedObjects ranges,
CoW zygote read-only asset deduplication, multi_gpu_spawn routing & execution, and custom env prefixes.
"""

from __future__ import annotations

import math
import os
import pickle
import struct
from pathlib import Path
from typing import List, Type

import numpy as np
import pytest
from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner,
    PlannerInitialization,
    PlannerInput,
)
from nuplan.planning.simulation.runner.executor import execute_runners
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.utils.multithreading.worker_sequential import Sequential

from interplan._fast._cow_zygote import (
    _COW_ASSET_TAG,
    _loads_with_shared_assets,
    _sync_child_env,
    get_synced_env_prefixes,
    shutdown_cow_zygote_client,
)
from interplan._fast._forkserver_worker import _PY_EGO_TYPES_FAST, _PY_OBS_TYPES_FAST
from interplan._fast.custom_native_runner import (
    _collect_shared_cow_assets,
    _dumps_with_shared_assets,
    _run_gpu_spawn_city_chunk,
    extract_custom_runner_batch_specs,
)
from interplan._fast.hardware_autotune import resolve_custom_execution_plan
from interplan._fast.native_runner import (
    _extract_metrics_spec,
    get_interplan_cpp,
    resolve_local_gpkg_path,
)
from interplan.planning.simulation.interplan_simulation import Simulation
from tests.test_custom_native_eval import _make_custom_runner
from tests.test_r15_native_eval import _write_synthetic_gpkg_and_db


def _f64_bits(v: float) -> bytes:
    if math.isnan(v):
        return b"NaN"
    return struct.pack("!d", float(v))


class _SharedWeightsMLPPlanner(AbstractPlanner):
    """Picklable standalone NumPy MLP planner with per-instance bias & shared read-only weights."""

    def __init__(
        self,
        shared_w1: np.ndarray,
        shared_w2: np.ndarray,
        speed_offset: float = 0.0,
        *,
        batched: bool = False,
        stateless_batched: bool = False,
        device_label: str = "cpu",
    ) -> None:
        self._w1 = shared_w1
        self._w2 = shared_w2
        self._speed_offset = float(speed_offset)
        self.consume_batched_inputs = batched
        self.stateless_batched_inference = stateless_batched
        self._device = device_label
        self._vp = get_pacifica_parameters()
        self._steps_seen = 0

    def name(self) -> str:
        return "SharedWeightsMLPPlanner"

    def observation_type(self) -> Type[Observation]:
        return DetectionsTracks

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._steps_seen = 0

    def _feat(self, inp: PlannerInput) -> tuple[EgoState, np.ndarray]:
        ego = inp.history.ego_states[-1]
        ra = ego.rear_axle
        vel = ego.dynamic_car_state.rear_axle_velocity_2d
        obs = inp.history.current_state[1]
        n_veh = float(len(obs.tracked_objects.get_tracked_objects_of_type(TrackedObjectType.VEHICLE)))
        x = np.zeros(self._w1.shape[0], dtype=np.float64)
        x[0] = ra.x * 1e-4
        x[1] = ra.y * 1e-4
        x[2] = ra.heading
        x[3] = vel.x * 0.1
        x[4] = n_veh * 0.05
        return ego, x

    def _build_traj(self, ego: EgoState, delta_v: float) -> InterpolatedTrajectory:
        spd = float(np.clip(6.0 + self._speed_offset + delta_v, 1.0, 12.0))
        ra = ego.rear_axle
        t0 = int(ego.time_point.time_us)
        steps = np.arange(1, 17, dtype=np.float64) * 0.5
        ft = np.array([t0 + int(i * 500_000) for i in range(1, 17)], dtype=np.int64)
        ch = math.cos(ra.heading)
        sh = math.sin(ra.heading)
        fxyh = np.column_stack(
            [ra.x + spd * ch * steps, ra.y + spd * sh * steps, np.full(16, ra.heading, dtype=np.float64)]
        )
        fv = np.column_stack([np.full(16, spd, dtype=np.float64), np.zeros(16, dtype=np.float64)])
        fa = np.zeros((16, 2), dtype=np.float64)
        return InterpolatedTrajectory.from_ego_arrays(ego, ft, fxyh, fv, fa)

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        self._steps_seen += 1
        ego, x = self._feat(current_input)
        h = np.tanh(x[None, :] @ self._w1)
        out = float((h @ self._w2)[0, 0])
        return self._build_traj(ego, out)

    def compute_planner_trajectories(self, current_inputs: List[PlannerInput]) -> List[AbstractTrajectory]:
        self._steps_seen += 1
        egos: List[EgoState] = []
        X = np.empty((len(current_inputs), self._w1.shape[0]), dtype=np.float64)
        for i, inp in enumerate(current_inputs):
            e, x = self._feat(inp)
            egos.append(e)
            X[i] = x
        H = np.tanh(X @ self._w1)
        outs = H @ self._w2
        return [self._build_traj(egos[i], float(outs[i, 0])) for i in range(len(current_inputs))]


# ---------------------------------------------------------------------------
# 1. C-API EgoState rear_axle pre-population & TrackedObjects._ranges_per_type
# ---------------------------------------------------------------------------
def test_interplan_c_api_ego_rear_axle_and_obs_ranges_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("interPlanX C++20 extension unavailable")

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_MODE", "algo_exact")

    vp = get_pacifica_parameters()
    r2c = float(vp.rear_axle_to_center)
    length, width, height = float(vp.length), float(vp.width), float(vp.height)

    # Verify rear_axle is pre-populated in CarFootprint.__dict__ with 0-ULP parity vs Python
    for pose in [
        (12345.678, -9876.543, 0.7891234),
        (0.0, 0.0, 0.0),
        (10.0, -20.0, -math.pi),
        (5.0, 5.0, float("nan")),
    ]:
        ego_tup = (1_000_000, pose[0], pose[1], pose[2], 7.5, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0)
        e_c = cpp.build_ego_state_fast(ego_tup, vp, r2c, length, width, height, _PY_EGO_TYPES_FAST)
        assert "rear_axle" in e_c.car_footprint.__dict__
        assert "_exact_rear_axle" in e_c.car_footprint.__dict__

        e_py = EgoState.build_from_rear_axle(
            StateSE2(pose[0], pose[1], pose[2]),
            StateVector2D(7.5, 0.0),
            StateVector2D(0.2, 0.0),
            0.0,
            TimePoint(1_000_000),
            vp,
        )
        assert _f64_bits(e_c.center.x) == _f64_bits(e_py.center.x)
        assert _f64_bits(e_c.center.y) == _f64_bits(e_py.center.y)
        assert _f64_bits(e_c.rear_axle.x) == _f64_bits(e_py.rear_axle.x)
        assert _f64_bits(e_c.rear_axle.y) == _f64_bits(e_py.rear_axle.y)
        assert _f64_bits(e_c.rear_axle.heading) == _f64_bits(e_py.rear_axle.heading)

    # Verify session_materialize_obs pre-populates _ranges_per_type for 8-tuple AND preserves 7-tuple compat
    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    w1 = np.zeros((16, 16), dtype=np.float64)
    w2 = np.zeros((16, 1), dtype=np.float64)
    runner = _make_custom_runner(
        maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m", _SharedWeightsMLPPlanner(w1, w2)
    )
    extracted = extract_custom_runner_batch_specs(
        [runner],
        Simulation,
        pickle_buffer_compat=False,
        resolve_gpkg_fn=resolve_local_gpkg_path,
        extract_metrics_spec_fn=_extract_metrics_spec,
    )
    assert extracted is not None
    gpkg_paths, base_db_reqs, specs, _ = extracted
    cap, _info = cpp.create_sim_session(gpkg_paths[0], base_db_reqs[0], specs[0], True, 1)

    tos8 = cpp.session_materialize_obs(cap, 1, 0, _PY_OBS_TYPES_FAST)
    assert "_ranges_per_type" in tos8.__dict__
    ref_tos = TrackedObjects(list(tos8.tracked_objects))
    assert tos8._ranges_per_type == ref_tos._ranges_per_type
    for ot in TrackedObjectType:
        assert len(tos8.get_tracked_objects_of_type(ot)) == len(ref_tos.get_tracked_objects_of_type(ot))

    # Legacy 7-element obj_types tuple must still work seamlessly via lazy Python cached_property
    legacy_obs_types = (
        *_PY_OBS_TYPES_FAST[:7],
        _PY_OBS_TYPES_FAST[7][:7],
        _PY_OBS_TYPES_FAST[8][:7],
        _PY_OBS_TYPES_FAST[9],
    )
    tos7 = cpp.session_materialize_obs(cap, 1, 0, legacy_obs_types)
    assert tos7._ranges_per_type == ref_tos._ranges_per_type


# ---------------------------------------------------------------------------
# 2. CoW Zygote shared read-only asset deduplication & isolation
# ---------------------------------------------------------------------------
def test_cow_zygote_shared_readonly_asset_dedup_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not is_fast_enabled() or is_exact_math_mode() or get_interplan_cpp() is None:
        pytest.skip("Requires NUPLAN_FAST=1 algo_exact and compiled C++20 extension")

    rng = np.random.default_rng(7)
    # 2 MiB read-only weight matrix shared across 4 distinct planners
    shared_w1 = rng.normal(0.0, 0.01, size=(64, 4096)).astype(np.float64)
    shared_w1.setflags(write=False)
    shared_w2 = rng.normal(0.0, 0.01, size=(4096, 1)).astype(np.float64)
    shared_w2.setflags(write=False)

    # Writable array MUST NOT be deduplicated
    mutable_arr = np.ones((128, 128), dtype=np.float64)
    assert mutable_arr.flags.writeable is True

    planners = [
        _SharedWeightsMLPPlanner(shared_w1, shared_w2, speed_offset=0.25 * i)
        for i in range(4)
    ]
    for p in planners:
        p._mutable_scratch = mutable_arr  # type: ignore[attr-defined]

    asset_slots, shared_bytes = _collect_shared_cow_assets(planners)
    assert id(shared_w1) in asset_slots
    assert id(mutable_arr) not in asset_slots
    assert len(shared_bytes) >= 1

    # Each planner shell pickle must be tiny (< 256 KiB even with mutable_arr, vs >2 MiB raw)
    raw_full = pickle.dumps(planners[0], protocol=pickle.HIGHEST_PROTOCOL)
    raw_shell = _dumps_with_shared_assets(planners[0], asset_slots, _COW_ASSET_TAG)
    assert len(raw_shell) < len(raw_full) - 1_500_000

    # Roundtrip unpickling restores identical shared object reference
    preloaded = [pickle.loads(b) for b in shared_bytes]
    p0_rt = _loads_with_shared_assets(raw_shell, preloaded)
    p1_rt = _loads_with_shared_assets(
        _dumps_with_shared_assets(planners[1], asset_slots, _COW_ASSET_TAG), preloaded
    )
    assert p0_rt._w1 is p1_rt._w1
    assert p0_rt._speed_offset != p1_rt._speed_offset

    # End-to-end live cow_zygote execution with shared read-only assets matches Sequential
    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    seq_runners = [
        _make_custom_runner(
            maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_seq",
            _SharedWeightsMLPPlanner(shared_w1, shared_w2, speed_offset=0.25 * i),
        )
        for i in range(4)
    ]
    cow_runners = [
        _make_custom_runner(
            maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_cow",
            _SharedWeightsMLPPlanner(shared_w1, shared_w2, speed_offset=0.25 * i),
        )
        for i in range(4)
    ]
    for i in range(4):
        seq_runners[i].simulation.scenario._log_name = f"dedup_{i}"
        cow_runners[i].simulation.scenario._log_name = f"dedup_{i}"

    try:
        reps_seq = execute_runners(seq_runners, worker=Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True)
        monkeypatch.setenv("INTERPLAN_EXEC_MODE", "cow_zygote")
        w_proc = SingleMachineParallelExecutor(use_process_pool=True, max_workers=2)
        reps_cow = execute_runners(cow_runners, worker=w_proc, num_gpus=0, num_cpus=1, exit_on_failure=True)
        assert all(r.succeeded for r in reps_seq)
        assert all(r.succeeded for r in reps_cow)
        assert [r.log_name for r in reps_cow] == [r.log_name for r in reps_seq]

        # Compare actual serialized metric scores between Sequential and CoW Zygote with shared assets
        seq_scores = {}
        for pf in sorted((tmp_path / "m_seq").glob("*.pickle.temp")):
            for rec in pickle.loads(pf.read_bytes()):
                seq_scores[(rec["log_name"], rec["metric_statistics_name"])] = rec["metric_score"]
        cow_scores = {}
        for pf in sorted((tmp_path / "m_cow").glob("*.pickle.temp")):
            for rec in pickle.loads(pf.read_bytes()):
                cow_scores[(rec["log_name"], rec["metric_statistics_name"])] = rec["metric_score"]
        assert seq_scores and set(seq_scores.keys()) == set(cow_scores.keys())
        for k, sv in seq_scores.items():
            cv = cow_scores[k]
            if sv is None:
                assert cv is None
            elif math.isnan(float(sv)):
                assert cv is not None and math.isnan(float(cv))
            else:
                assert cv is not None and math.isclose(float(cv), float(sv), rel_tol=1e-9, abs_tol=1e-9)
    finally:
        monkeypatch.delenv("INTERPLAN_EXEC_MODE", raising=False)
        shutdown_cow_zygote_client()


# ---------------------------------------------------------------------------
# 3. Custom INTERPLAN_SYNCED_ENV_PREFIXES syncing & cleanup
# ---------------------------------------------------------------------------
def test_custom_synced_env_prefixes_sync_and_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERPLAN_SYNCED_ENV_PREFIXES", "MYMODEL_,CUSTOM_SRV_")
    prefs = get_synced_env_prefixes()
    assert "NUPLAN_" in prefs and "INTERPLAN_" in prefs and "SIM_" in prefs
    assert "MYMODEL_" in prefs and "CUSTOM_SRV_" in prefs

    monkeypatch.setenv("UNRELATED_KEEP_KEY", "stay")
    snap = {k: v for k, v in os.environ.items() if k.startswith(prefs)}
    _sync_child_env({**snap, "MYMODEL_SOCK": "/tmp/a.sock"})
    assert os.environ.get("MYMODEL_SOCK") == "/tmp/a.sock"
    assert os.environ.get("UNRELATED_KEEP_KEY") == "stay"

    _sync_child_env(snap)
    assert "MYMODEL_SOCK" not in os.environ
    assert os.environ.get("UNRELATED_KEEP_KEY") == "stay"


# ---------------------------------------------------------------------------
# 4. multi_gpu_spawn plan selection, guards, and worker chunk execution
# ---------------------------------------------------------------------------
def test_multi_gpu_spawn_routing_guards_and_chunk_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not is_fast_enabled() or is_exact_math_mode() or get_interplan_cpp() is None:
        pytest.skip("Requires NUPLAN_FAST=1 algo_exact and compiled C++20 extension")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    w1 = np.zeros((16, 16), dtype=np.float64)
    w2 = np.zeros((16, 1), dtype=np.float64)

    runners_8 = [
        _make_custom_runner(
            maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_mg",
            _SharedWeightsMLPPlanner(w1, w2, device_label="cuda:0"),
        )
        for _ in range(8)
    ]
    w_proc = SingleMachineParallelExecutor(use_process_pool=True, max_workers=4)

    monkeypatch.setattr("interplan._fast.hardware_autotune.is_torch_cuda_initialized", lambda: False)
    monkeypatch.delenv("INTERPLAN_GPU_SERVER_SOCK", raising=False)
    monkeypatch.delenv("NUPLAN_GPU_SERVER_SOCK", raising=False)
    monkeypatch.delenv("INTERPLAN_EXEC_MODE", raising=False)
    monkeypatch.setattr(
        "nuplan._fast.external_eval._probe_visible_gpus_without_cuda_init",
        lambda: [("0", 20.0), ("2", 20.0)],
    )

    # Auto-selects multi_gpu_spawn on >= 8 scenarios with >= 2 quiet GPUs
    p_mg = resolve_custom_execution_plan(runners_8, worker=w_proc, num_gpus=1.0)
    assert p_mg.backend == "multi_gpu_spawn" and p_mg.num_workers >= 2 and p_mg.device == "cuda"

    # Fractional single-GPU request (0 < num_gpus < 1) stays on gpu_pipeline
    p_frac = resolve_custom_execution_plan(runners_8, worker=w_proc, num_gpus=0.5)
    assert p_frac.backend == "gpu_pipeline"

    # Small batch (< 8 scenarios) stays on gpu_pipeline to avoid spawn startup cost
    p_small = resolve_custom_execution_plan(runners_8[:4], worker=w_proc, num_gpus=1.0)
    assert p_small.backend == "gpu_pipeline"

    # Explicit INTERPLAN_EXEC_MODE=multi_gpu_spawn enables it even for 4 scenarios
    monkeypatch.setenv("INTERPLAN_EXEC_MODE", "multi_gpu_spawn")
    p_force = resolve_custom_execution_plan(runners_8[:4], worker=w_proc, num_gpus=1.0)
    assert p_force.backend == "multi_gpu_spawn" and p_force.manual_override is True

    # Already-initialized CUDA in parent MUST stay on gpu_pipeline (never spawn over live CUDA)
    monkeypatch.setattr("interplan._fast.hardware_autotune.is_torch_cuda_initialized", lambda: True)
    p_live = resolve_custom_execution_plan(runners_8, worker=w_proc, num_gpus=1.0)
    assert p_live.backend == "gpu_pipeline"
    monkeypatch.delenv("INTERPLAN_EXEC_MODE", raising=False)

    # Single GPU stays on gpu_pipeline
    monkeypatch.setattr("interplan._fast.hardware_autotune.is_torch_cuda_initialized", lambda: False)
    monkeypatch.setattr(
        "nuplan._fast.external_eval._probe_visible_gpus_without_cuda_init",
        lambda: [("0", 20.0)],
    )
    p_one = resolve_custom_execution_plan(runners_8, worker=w_proc, num_gpus=1.0)
    assert p_one.backend == "gpu_pipeline"

    # NUPLAN_GPU_SERVER_SOCK also routes to CPU workers (external SHM server)
    monkeypatch.setenv("NUPLAN_GPU_SERVER_SOCK", "/dev/shm/srv.sock")
    p_srv = resolve_custom_execution_plan(runners_8, worker=w_proc, num_gpus=0.0)
    assert p_srv.backend not in ("gpu_pipeline", "multi_gpu_spawn") and p_srv.device == "cpu"
    monkeypatch.delenv("NUPLAN_GPU_SERVER_SOCK", raising=False)

    # Directly verify _run_gpu_spawn_city_chunk produces exact results (zero real GPU touched!)
    p_batched = _SharedWeightsMLPPlanner(w1, w2, batched=True, stateless_batched=True, device_label="cpu")
    cpu_runners = [
        _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_ch", p_batched)
        for _ in range(4)
    ]
    extracted = extract_custom_runner_batch_specs(
        cpu_runners,
        Simulation,
        pickle_buffer_compat=True,
        resolve_gpkg_fn=resolve_local_gpkg_path,
        extract_metrics_spec_fn=_extract_metrics_spec,
    )
    assert extracted is not None
    gpkg_paths, base_db_reqs, specs, _ = extracted
    vp = get_pacifica_parameters()
    chunk_items = [(i, None, base_db_reqs[specs[i]["base_db_idx"]], specs[i]) for i in range(4)]
    payload = (gpkg_paths[0], str(maps_root), "1.0", map_name, vp, p_batched, chunk_items, True, 4, 2, False)
    rows = _run_gpu_spawn_city_chunk(payload)
    assert len(rows) == 4
    assert [r[0] for r in rows] == [0, 1, 2, 3]
    assert all(r[1] is True and r[5] is not None for r in rows)

    # Full end-to-end multi_gpu_spawn pool execution via execute_runners using CUDA_VISIBLE_DEVICES="-1"
    # so zero real GPUs are touched while exercising ProcessPoolExecutor(spawn) + FIRST_COMPLETED!
    monkeypatch.setattr(
        "nuplan._fast.external_eval._probe_visible_gpus_without_cuda_init",
        lambda: [("-1", 20.0), ("-1", 20.0)],
    )
    monkeypatch.setenv("INTERPLAN_EXEC_MODE", "multi_gpu_spawn")
    w_mg = SingleMachineParallelExecutor(use_process_pool=True, max_workers=2)
    mg_runners = [
        _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_mg_run", p_batched)
        for _ in range(4)
    ]
    for i, r in enumerate(mg_runners):
        r.simulation.scenario._log_name = f"mg_{i}"
    reps_mg = execute_runners(mg_runners, worker=w_mg, num_gpus=1.0, num_cpus=1, exit_on_failure=True)
    assert len(reps_mg) == 4 and all(r.succeeded for r in reps_mg)
    monkeypatch.delenv("INTERPLAN_EXEC_MODE", raising=False)
