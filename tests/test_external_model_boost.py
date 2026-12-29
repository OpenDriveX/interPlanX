"""Tests for interPlanX external-model acceleration: C-API ego rear_axle + TrackedObjects ranges,
CoW zygote read-only asset deduplication, multi_gpu_spawn routing & execution, and custom env prefixes.
"""

from __future__ import annotations

import math
import os
import pickle
import struct
from pathlib import Path
from typing import Any, List, Type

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
@pytest.mark.parametrize("mode", ["algo_exact", "math_exact"])
def test_interplan_c_api_ego_rear_axle_and_obs_ranges_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("interPlanX C++20 extension unavailable")

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_MATH_MODE", mode)

    vp = get_pacifica_parameters()
    r2c = float(vp.rear_axle_to_center)
    length, width, height = float(vp.length), float(vp.width), float(vp.height)

    # Verify rear_axle is pre-populated in CarFootprint.__dict__ with 0-ULP parity vs Python
    # and never aliases _exact_rear_axle mutably.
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
        assert e_c.car_footprint.__dict__["rear_axle"] is not e_c.car_footprint.__dict__["_exact_rear_axle"]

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

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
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
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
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


# ---------------------------------------------------------------------------
# 5. Regression tests: multi_gpu_spawn non-batched map fallback + shared planner reuse,
#    CoW asset dedup safety (dtype=object, subclasses, __slots__, nested nn.Module identity)
# ---------------------------------------------------------------------------
class _MapFallbackNonBatchedPlanner(_SharedWeightsMLPPlanner):
    """Shared non-batched planner exercising map_api including NuPlanMap fallback."""

    def initialize(self, initialization: PlannerInitialization) -> None:
        from nuplan.common.actor_state.state_representation import Point2D
        from nuplan.common.maps.maps_datatypes import SemanticMapLayer

        super().initialize(initialization)
        _ = initialization.map_api.get_proximal_map_objects(Point2D(0.0, 0.0), 20.0, [SemanticMapLayer.LANE])


class _FileNotFoundPlanner(_SharedWeightsMLPPlanner):
    """Planner raising FileNotFoundError (subclass of OSError) to test exit_on_failure propagation."""

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        raise FileNotFoundError("missing_checkpoint.pt")


class _FakeTorchParam:
    def __init__(
        self,
        requires_grad: bool = False,
        is_cuda: bool = False,
        grad: Any = None,
        device: str = "cpu",
    ) -> None:
        self.requires_grad = requires_grad
        self.is_cuda = is_cuda
        self.grad = grad
        self.device = device


class _FakeTorchModule:
    def __init__(
        self,
        *,
        training: bool = False,
        params: List[_FakeTorchParam] | None = None,
        buffers: List[_FakeTorchParam] | None = None,
        children: List[_FakeTorchModule] | None = None,
    ) -> None:
        self.training = training
        self._params = list(params or [])
        self._buffers = list(buffers or [])
        self._children = list(children or [])
        for i, ch in enumerate(self._children):
            setattr(self, f"sub_{i}", ch)

    def parameters(self) -> List[_FakeTorchParam]:
        out = list(self._params)
        for ch in self._children:
            out.extend(ch.parameters())
        return out

    def buffers(self) -> List[_FakeTorchParam]:
        out = list(self._buffers)
        for ch in self._children:
            out.extend(ch.buffers())
        return out

    def modules(self) -> List[_FakeTorchModule]:
        out = [self]
        for ch in self._children:
            out.extend(ch.modules())
        return out


class _NestedModulePlanner:
    def __init__(self, parent_mod: Any, sub_mod: Any, tag: int) -> None:
        self.parent = parent_mod
        self.sub = sub_mod
        self.tag = tag


class _SlottedWeightPlanner:
    __slots__ = ("w", "tag")

    def __init__(self, w: np.ndarray, tag: int) -> None:
        self.w = w
        self.tag = tag


def test_cow_asset_dedup_safety_slots_and_nested_module_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    # 1. Read-only dtype=object array MUST NOT be deduplicated (elements are mutable Python dicts)
    obj_arr = np.empty(10_000, dtype=object)
    for i in range(10_000):
        obj_arr[i] = {"k": i}
    obj_arr.setflags(write=False)

    class _Holder:
        def __init__(self, a: Any, tag: int) -> None:
            self.a = a
            self.tag = tag

    slots_obj, _ = _collect_shared_cow_assets([_Holder(obj_arr, 1), _Holder(obj_arr, 2)])
    assert id(obj_arr) not in slots_obj

    # 2. np.ndarray subclass MUST NOT be deduplicated
    class _SubArr(np.ndarray):
        pass

    sub_arr = np.ones((256, 256), dtype=np.float32).view(_SubArr)
    sub_arr.setflags(write=False)
    slots_sub, _ = _collect_shared_cow_assets([_Holder(sub_arr, 1), _Holder(sub_arr, 2)])
    assert id(sub_arr) not in slots_sub

    # 3. __slots__ planner read-only float32 array MUST be deduplicated
    big_w = np.ones((256, 256), dtype=np.float32)
    big_w.setflags(write=False)
    slots_sl, bytes_sl = _collect_shared_cow_assets([_SlottedWeightPlanner(big_w, 1), _SlottedWeightPlanner(big_w, 2)])
    assert id(big_w) in slots_sl and len(bytes_sl) == 1

    # 4. torch.nn.Module: accept standard model.eval() (even with default requires_grad=True),
    # reject training=True / non-CPU / attached grad / parameterless modules, preserve nested identity
    fake_torch = types.ModuleType("torch")
    fake_torch.nn = types.SimpleNamespace(Module=_FakeTorchModule)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    sub_train = _FakeTorchModule(training=True, params=[_FakeTorchParam(False, False)])
    parent_bad = _FakeTorchModule(training=False, children=[sub_train])
    slots_bad, _ = _collect_shared_cow_assets([_Holder(parent_bad, 1), _Holder(parent_bad, 2)])
    assert id(parent_bad) not in slots_bad

    # Standard model.eval() with default requires_grad=True MUST be deduplicated
    eval_req_grad = _FakeTorchModule(training=False, params=[_FakeTorchParam(True, False)])
    slots_rg, bytes_rg = _collect_shared_cow_assets([_Holder(eval_req_grad, 1), _Holder(eval_req_grad, 2)])
    assert id(eval_req_grad) in slots_rg and len(bytes_rg) == 1

    # Module with active .grad tensor, non-CPU device, or zero params/buffers MUST NOT be deduplicated
    mod_with_grad = _FakeTorchModule(training=False, params=[_FakeTorchParam(True, False, grad=1.0)])
    mod_meta = _FakeTorchModule(training=False, params=[_FakeTorchParam(False, False, device="meta")])
    mod_empty = _FakeTorchModule(training=False, params=[], buffers=[])
    for bad_mod in (mod_with_grad, mod_meta, mod_empty):
        slots_m, _ = _collect_shared_cow_assets([_Holder(bad_mod, 1), _Holder(bad_mod, 2)])
        assert id(bad_mod) not in slots_m

    sub_ok = _FakeTorchModule(training=False, params=[_FakeTorchParam(True, False)])
    parent_ok = _FakeTorchModule(training=False, children=[sub_ok])
    p0 = _NestedModulePlanner(parent_ok, sub_ok, 0)
    p1 = _NestedModulePlanner(parent_ok, sub_ok, 1)
    slots_nested, bytes_nested = _collect_shared_cow_assets([p0, p1])
    assert id(sub_ok) in slots_nested and id(parent_ok) in slots_nested
    assert slots_nested[id(sub_ok)] < slots_nested[id(parent_ok)]

    preloaded: List[Any] = []
    for ab in bytes_nested:
        preloaded.append(_loads_with_shared_assets(ab, preloaded))
    rt0 = _loads_with_shared_assets(_dumps_with_shared_assets(p0, slots_nested, _COW_ASSET_TAG), preloaded)
    rt1 = _loads_with_shared_assets(_dumps_with_shared_assets(p1, slots_nested, _COW_ASSET_TAG), preloaded)
    assert rt0.parent.sub_0 is rt0.sub
    assert rt0.parent is rt1.parent
    assert rt0.sub is rt1.sub


def test_batched_wave_mid_wave_failure_isolation_and_no_double_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not is_fast_enabled() or is_exact_math_mode() or get_interplan_cpp() is None:
        pytest.skip("Requires NUPLAN_FAST=1 algo_exact and compiled C++20 extension")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    w1 = np.zeros((16, 16), dtype=np.float64)
    w2 = np.zeros((16, 1), dtype=np.float64)

    class _MidWaveFaultPlanner(_SharedWeightsMLPPlanner):
        """Batched planner injecting failures in initialize_batch, compute_planner_trajectories, or C++ step."""

        def __init__(self, fault_mode: str, bad_indices: set[int]) -> None:
            super().__init__(w1, w2, batched=True, stateless_batched=False, device_label="cpu")
            self._fault_mode = fault_mode
            self._bad_indices = set(bad_indices)
            self._active_tags: List[int] = []
            self._seen_init_ids: dict[int, int] = {}
            self._next_tag = 0
            self.step_counts: dict[int, int] = {}

        def _tag_for_init(self, pi: PlannerInitialization) -> int:
            key = id(pi)
            if key not in self._seen_init_ids:
                self._seen_init_ids[key] = self._next_tag
                self._next_tag += 1
            return self._seen_init_ids[key]

        def initialize_batch(self, initializations: List[PlannerInitialization]) -> None:
            tags = [self._tag_for_init(pi) for pi in initializations]
            if self._fault_mode == "init" and any(t in self._bad_indices for t in tags):
                raise RuntimeError(f"Injected initialize_batch fault for {tags}")
            self._active_tags = tags

        def compute_planner_trajectories(self, current_inputs: List[PlannerInput]) -> List[AbstractTrajectory]:
            assert len(current_inputs) == len(self._active_tags)
            for tag in self._active_tags:
                self.step_counts[tag] = self.step_counts.get(tag, 0) + 1
            if self._fault_mode == "compute":
                for tag, inp in zip(self._active_tags, current_inputs):
                    if tag in self._bad_indices and inp.iteration.index == 2:
                        raise RuntimeError(f"Injected mid-wave compute fault for tag={tag}")
            trajs = super().compute_planner_trajectories(current_inputs)
            if self._fault_mode == "cpp_step":
                out: List[AbstractTrajectory] = []
                for tag, inp, tr in zip(self._active_tags, current_inputs, trajs):
                    if tag in self._bad_indices and inp.iteration.index == 2:
                        # Construct a valid Python InterpolatedTrajectory whose timestamps lie far in the
                        # past so C++ session.step() fails while sibling sessions in batch_step_build succeed!
                        ego = inp.history.ego_states[-1]
                        bad_ts = np.array([100_000, 200_000], dtype=np.int64)
                        bad_xyh = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
                        bad_v = np.zeros((2, 2), dtype=np.float64)
                        bad_a = np.zeros((2, 2), dtype=np.float64)
                        out.append(InterpolatedTrajectory.from_ego_arrays(ego, bad_ts, bad_xyh, bad_v, bad_a))
                    else:
                        out.append(tr)
                return out
            return trajs

    # Reference baseline scores from clean Sequential execution (using zero-copy handoff so all 4 log_names are kept)
    from nuplan._fast.metric_handoff import consume_pending_metric_handoff, metric_file_handoff_context

    def _collect_handoff_scores(mdir: Path) -> dict[tuple[str, str], Any]:
        tables_lists, _ = consume_pending_metric_handoff(mdir)
        out_s: dict[tuple[str, str], Any] = {}
        for mname, tbls in tables_lists.items():
            for tbl in tbls:
                for ln, sc in zip(tbl.column("log_name").to_pylist(), tbl.column("metric_score").to_pylist()):
                    out_s[(str(ln), str(mname))] = sc
        return out_s

    ref_dir = tmp_path / "m_mw_ref"
    ref_planner = _SharedWeightsMLPPlanner(w1, w2, batched=False, device_label="cpu")
    ref_runners = [
        _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, ref_dir, ref_planner)
        for _ in range(4)
    ]
    for i, r in enumerate(ref_runners):
        r.simulation.scenario._log_name = f"mw_{i}"
    with metric_file_handoff_context([ref_dir]):
        reps_ref = execute_runners(ref_runners, worker=Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True)
        assert all(r.succeeded for r in reps_ref)
        ref_scores = _collect_handoff_scores(ref_dir)

    monkeypatch.setenv("INTERPLAN_EXEC_MODE", "gpu_pipeline")
    monkeypatch.setenv("INTERPLAN_BATCH_SIZE", "4")
    w_thr = SingleMachineParallelExecutor(use_process_pool=False, max_workers=4)

    for mode, bad_set in [("init", {1}), ("compute", {2}), ("cpp_step", {1})]:
        mdir = tmp_path / f"m_mw_{mode}"
        p_fault = _MidWaveFaultPlanner(mode, bad_set)
        runners = [
            _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, mdir, p_fault)
            for _ in range(4)
        ]
        for i, r in enumerate(runners):
            r.simulation.scenario._log_name = f"mw_{i}"
        with metric_file_handoff_context([mdir]):
            reps = execute_runners(runners, worker=w_thr, num_gpus=0, num_cpus=1, exit_on_failure=False)
            assert [r.succeeded for r in reps] == [i not in bad_set for i in range(4)], (mode, [r.succeeded for r in reps])
            got_scores = _collect_handoff_scores(mdir)
        # Verify surviving scenarios match exact Sequential metrics (proving ZERO double-stepping!)
        for i in range(4):
            if i in bad_set:
                continue
            lname = f"mw_{i}"
            scen_keys = [k for k in ref_scores if k[0] == lname]
            assert scen_keys
            for k in scen_keys:
                rv, gv = ref_scores[k], got_scores[k]
                if rv is None:
                    assert gv is None
                elif math.isnan(float(rv)):
                    assert gv is not None and math.isnan(float(gv))
                else:
                    assert gv is not None and math.isclose(float(gv), float(rv), rel_tol=1e-9, abs_tol=1e-9), (mode, k, gv, rv)

    # All-failing first wave (bs=2, bad={0, 1}) must still admit and complete wave 2 ({2, 3})!
    monkeypatch.setenv("INTERPLAN_BATCH_SIZE", "2")
    p_allbad = _MidWaveFaultPlanner("init", {0, 1})
    runners_w2 = [
        _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_mw_w2", p_allbad)
        for _ in range(4)
    ]
    for i, r in enumerate(runners_w2):
        r.simulation.scenario._log_name = f"mw2_{i}"
    reps_w2 = execute_runners(runners_w2, worker=w_thr, num_gpus=0, num_cpus=1, exit_on_failure=False)
    assert [r.succeeded for r in reps_w2] == [False, False, True, True]

    # exit_on_failure=True must propagate ValueError on C++ step error in batch_step_build
    monkeypatch.setenv("INTERPLAN_BATCH_SIZE", "4")
    p_exit = _MidWaveFaultPlanner("cpp_step", {1})
    runners_exit = [
        _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_mw_exit", p_exit)
        for _ in range(4)
    ]
    for i, r in enumerate(runners_exit):
        r.simulation.scenario._log_name = f"mwe_{i}"
    with pytest.raises(ValueError):
        execute_runners(runners_exit, worker=w_thr, num_gpus=0, num_cpus=1, exit_on_failure=True)
    monkeypatch.delenv("INTERPLAN_EXEC_MODE", raising=False)
    monkeypatch.delenv("INTERPLAN_BATCH_SIZE", raising=False)


def test_multi_gpu_spawn_non_batched_map_fallback_and_oserror_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not is_fast_enabled() or is_exact_math_mode() or get_interplan_cpp() is None:
        pytest.skip("Requires NUPLAN_FAST=1 algo_exact and compiled C++20 extension")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    w1 = np.zeros((16, 16), dtype=np.float64)
    w2 = np.zeros((16, 1), dtype=np.float64)
    p_map = _MapFallbackNonBatchedPlanner(w1, w2, batched=False, device_label="cpu")

    # Shared non-batched planner accessing map_api MUST succeed under multi_gpu_spawn even when
    # NUPLAN_FAST_NATIVE_MAP=0 forces fallback to stock NuPlanMap(map_root, map_version, map_name)!
    monkeypatch.setenv("NUPLAN_FAST_NATIVE_MAP", "0")
    monkeypatch.setenv("INTERPLAN_EXEC_MODE", "multi_gpu_spawn")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("interplan._fast.hardware_autotune.is_torch_cuda_initialized", lambda: False)
    monkeypatch.setattr(
        "nuplan._fast.external_eval._probe_visible_gpus_without_cuda_init",
        lambda: [("-1", 20.0), ("-1", 20.0)],
    )
    w_mg = SingleMachineParallelExecutor(use_process_pool=True, max_workers=2)

    seq_runners = [
        _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_nb_seq", p_map)
        for _ in range(4)
    ]
    mg_runners = [
        _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_nb_mg", p_map)
        for _ in range(4)
    ]
    for i in range(4):
        seq_runners[i].simulation.scenario._log_name = f"nb_{i}"
        mg_runners[i].simulation.scenario._log_name = f"nb_{i}"

    reps_seq = execute_runners(seq_runners, worker=Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True)
    reps_mg = execute_runners(mg_runners, worker=w_mg, num_gpus=1.0, num_cpus=1, exit_on_failure=True)
    assert all(r.succeeded for r in reps_seq)
    assert all(r.succeeded for r in reps_mg)

    # Compare serialized metric scores between Sequential and multi_gpu_spawn
    seq_scores = {
        (rec["log_name"], rec["metric_statistics_name"]): rec["metric_score"]
        for pf in sorted((tmp_path / "m_nb_seq").glob("*.pickle.temp"))
        for rec in pickle.loads(pf.read_bytes())
    }
    mg_scores = {
        (rec["log_name"], rec["metric_statistics_name"]): rec["metric_score"]
        for pf in sorted((tmp_path / "m_nb_mg").glob("*.pickle.temp"))
        for rec in pickle.loads(pf.read_bytes())
    }
    assert seq_scores and set(seq_scores.keys()) == set(mg_scores.keys())
    for k, sv in seq_scores.items():
        mv = mg_scores[k]
        if sv is None:
            assert mv is None
        elif math.isnan(float(sv)):
            assert mv is not None and math.isnan(float(mv))
        else:
            assert mv is not None and math.isclose(float(mv), float(sv), rel_tol=1e-9, abs_tol=1e-9)

    # User planner raising FileNotFoundError (OSError subclass) inside worker with exit_on_failure=True
    # MUST propagate directly instead of being swallowed into a gpu_pipeline fallback retry!
    monkeypatch.delenv("NUPLAN_FAST_NATIVE_MAP", raising=False)
    p_fnf = _FileNotFoundPlanner(w1, w2, batched=False, device_label="cpu")
    fnf_runners = [
        _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_fnf", p_fnf)
        for _ in range(4)
    ]
    with pytest.raises(FileNotFoundError, match="missing_checkpoint.pt"):
        execute_runners(fnf_runners, worker=w_mg, num_gpus=1.0, num_cpus=1, exit_on_failure=True)
    monkeypatch.delenv("INTERPLAN_EXEC_MODE", raising=False)


def test_probe_gpu_snapshot_does_not_initialize_cuda_in_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from interplan._fast.hardware_autotune import probe_gpu_snapshot

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def _forbid_get_props(_idx: int) -> Any:
        raise AssertionError("probe_gpu_snapshot must never call get_device_properties() before CUDA init")

    fake_cuda = types.SimpleNamespace(
        is_initialized=lambda: False,
        is_available=lambda: True,
        device_count=lambda: 2,
        get_device_properties=_forbid_get_props,
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(
        "nuplan._fast.external_eval._probe_visible_gpus_without_cuda_init",
        lambda: [("0", 20.0), ("1", 18.0)],
    )
    snap = probe_gpu_snapshot(allow_import_torch=False)
    assert snap.available is True
    assert snap.device_count == 2
    assert snap.cuda_initialized is False
    assert math.isclose(snap.min_free_vram_gib, 18.0)


class _WrappedBackboneModule(_FakeTorchModule):
    """Per-scenario wrapper nn.Module owning a shared inner backbone module via _modules."""

    def __init__(self, backbone: _FakeTorchModule, tag: int) -> None:
        super().__init__(training=False, children=[backbone])
        self._modules = {"backbone": backbone}
        self.tag = tag


class _WrappedBackbonePlanner:
    def __init__(self, backbone: _FakeTorchModule, tag: int) -> None:
        self.model = _WrappedBackboneModule(backbone, tag)
        self.tag = tag


class _ExplicitDeviceSpecPlanner(_SharedWeightsMLPPlanner):
    def __init__(self, w1: np.ndarray, w2: np.ndarray, device_spec: Any) -> None:
        super().__init__(w1, w2, device_label="cpu")
        self._device = None
        self._device_spec = device_spec


class _FakeMLNoneDevicePlanner(_SharedWeightsMLPPlanner):
    def __init__(self, w1: np.ndarray, w2: np.ndarray, device_spec: Any = None) -> None:
        super().__init__(w1, w2, device_label="cpu")
        self._device = None
        self._model_loader = type("_Loader", (), {"_device_spec": device_spec})()


def test_gpu_routing_ml_none_cuda1_wrapped_cow_and_same_init_lockstep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    if not is_fast_enabled() or is_exact_math_mode() or get_interplan_cpp() is None:
        pytest.skip("Requires NUPLAN_FAST=1 algo_exact and compiled C++20 extension")

    # 1. Wrapped shared backbone inside per-scenario nn.Module wrapper MUST deduplicate to 1 slot,
    #    while a directly shared multi-layer nn.Module MUST remain 1 maximal root slot (not fragmented).
    fake_torch = types.ModuleType("torch")
    fake_torch.nn = types.SimpleNamespace(Module=_FakeTorchModule)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    leaf_layer = _FakeTorchModule(training=False, params=[_FakeTorchParam(True, False)])
    shared_backbone = _FakeTorchModule(training=False, children=[leaf_layer])
    shared_backbone._modules = {"fc": leaf_layer}

    wrapped_planners = [_WrappedBackbonePlanner(shared_backbone, i) for i in range(4)]
    slots_w, bytes_w = _collect_shared_cow_assets(wrapped_planners)
    assert id(shared_backbone) in slots_w
    assert len(bytes_w) == 1
    assert id(leaf_layer) not in slots_w  # maximal root only

    class _DirectHolder:
        def __init__(self, m: Any, tag: int) -> None:
            self.model = m
            self.tag = tag

    slots_dir, bytes_dir = _collect_shared_cow_assets(
        [_DirectHolder(shared_backbone, 0), _DirectHolder(shared_backbone, 1)]
    )
    assert id(shared_backbone) in slots_dir and len(bytes_dir) == 1
    assert id(leaf_layer) not in slots_dir

    # Round-trip identity check for wrapped planners
    preloaded_w = [_loads_with_shared_assets(ab, []) for ab in bytes_w]
    rt_w0 = _loads_with_shared_assets(_dumps_with_shared_assets(wrapped_planners[0], slots_w, _COW_ASSET_TAG), preloaded_w)
    rt_w1 = _loads_with_shared_assets(_dumps_with_shared_assets(wrapped_planners[1], slots_w, _COW_ASSET_TAG), preloaded_w)
    assert rt_w0.model is not rt_w1.model
    assert rt_w0.model._modules["backbone"] is rt_w1.model._modules["backbone"]
    assert rt_w0.tag == 0 and rt_w1.tag == 1

    # 2. MLPlanner(device=None) and planner._device_spec='cuda' detect GPU; explicit cuda:1 falls back to gpu_pipeline
    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    w1 = np.zeros((16, 16), dtype=np.float64)
    w2 = np.zeros((16, 1), dtype=np.float64)

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("INTERPLAN_EXEC_MODE", raising=False)
    monkeypatch.setattr("interplan._fast.hardware_autotune.is_torch_cuda_initialized", lambda: False)
    monkeypatch.setattr("interplan._fast.hardware_autotune._host_has_visible_gpu_hint", lambda: True)
    monkeypatch.setattr(
        "nuplan._fast.external_eval._probe_visible_gpus_without_cuda_init",
        lambda: [("GPU-A", 20.0), ("GPU-B", 20.0)],
    )
    w_proc = SingleMachineParallelExecutor(use_process_pool=True, max_workers=2)

    p_ml_none = _FakeMLNoneDevicePlanner(w1, w2, device_spec=None)
    ml_runners = [
        _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_mln", p_ml_none)
        for _ in range(8)
    ]
    plan_ml_none = resolve_custom_execution_plan(ml_runners, worker=w_proc, num_gpus=None, num_cpus=1)
    assert plan_ml_none.device == "cuda"
    assert plan_ml_none.backend in ("multi_gpu_spawn", "gpu_pipeline")

    p_dspec = _ExplicitDeviceSpecPlanner(w1, w2, device_spec="cuda")
    ds_runners = [
        _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_ds", p_dspec)
        for _ in range(8)
    ]
    plan_ds = resolve_custom_execution_plan(ds_runners, worker=w_proc, num_gpus=None, num_cpus=1)
    assert plan_ds.backend == "multi_gpu_spawn" and plan_ds.device == "cuda"

    p_c1 = _SharedWeightsMLPPlanner(w1, w2, device_label="cuda:1")
    c1_runners = [
        _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_c1", p_c1)
        for _ in range(8)
    ]
    plan_c1_auto = resolve_custom_execution_plan(c1_runners, worker=w_proc, num_gpus=1.0, num_cpus=1)
    assert plan_c1_auto.backend == "gpu_pipeline" and plan_c1_auto.device == "cuda"
    monkeypatch.setenv("INTERPLAN_EXEC_MODE", "multi_gpu_spawn")
    plan_c1_forced = resolve_custom_execution_plan(c1_runners, worker=w_proc, num_gpus=1.0, num_cpus=1)
    assert plan_c1_forced.backend == "gpu_pipeline" and plan_c1_forced.device == "cuda"
    monkeypatch.delenv("INTERPLAN_EXEC_MODE", raising=False)

    # 3. Same-init batched planner (no initialize_batch, not stateless) calls initialize() ONCE per wave
    class _CountingSameInitBatched(_SharedWeightsMLPPlanner):
        def __init__(self) -> None:
            super().__init__(w1, w2, batched=True, stateless_batched=False, device_label="cpu")
            self.init_calls = 0

        def initialize(self, initialization: PlannerInitialization) -> None:
            self.init_calls += 1
            super().initialize(initialization)

    monkeypatch.setenv("INTERPLAN_EXEC_MODE", "gpu_pipeline")
    monkeypatch.setenv("INTERPLAN_BATCH_SIZE", "2")
    p_cnt = _CountingSameInitBatched()
    cnt_runners = [
        _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_cnt", p_cnt)
        for _ in range(4)
    ]
    for i, r in enumerate(cnt_runners):
        r.simulation.scenario._log_name = f"cnt_{i}"
    w_thr = SingleMachineParallelExecutor(use_process_pool=False, max_workers=2)
    reps_cnt = execute_runners(cnt_runners, worker=w_thr, num_gpus=0, num_cpus=1, exit_on_failure=True)
    assert len(reps_cnt) == 4 and all(r.succeeded for r in reps_cnt)
    assert p_cnt.init_calls == 2
    monkeypatch.delenv("INTERPLAN_EXEC_MODE", raising=False)
    monkeypatch.delenv("INTERPLAN_BATCH_SIZE", raising=False)
