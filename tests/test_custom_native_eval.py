"""Comprehensive unit, parity, backend, hardware-autotune, and edge-case tests for custom planners on C++20."""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import pytest
from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.metric_handoff import metric_file_handoff_context
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.abstract_map import SemanticMapLayer
from nuplan.common.maps.maps_datatypes import TrafficLightStatusData
from nuplan.planning.simulation.callback.abstract_callback import AbstractCallback
from nuplan.planning.simulation.callback.metric_callback import MetricCallback
from nuplan.planning.simulation.callback.multi_callback import MultiCallback
from nuplan.planning.simulation.main_callback.metric_file_callback import MetricFileCallback
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner,
    PlannerInitialization,
    PlannerInput,
)
from nuplan.planning.simulation.runner.executor import execute_runners
from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.utils.multithreading.worker_sequential import Sequential

from interplan._fast._cow_zygote import shutdown_cow_zygote_client
from interplan._fast.custom_native_runner import (
    _PY_EGO_TYPES,
    _PY_OBS_TYPES,
    _TL_ENUMS,
    extract_custom_runner_batch_specs,
    is_verified_noop_log_callback,
)
from interplan._fast.hardware_autotune import (
    is_fork_safe,
    os_thread_count,
    resolve_batch_size,
    resolve_custom_execution_plan,
    resolve_default_device,
)
from interplan._fast.native_runner import (
    _extract_metrics_spec,
    direct_parquet_handoff_context,
    get_interplan_cpp,
    resolve_local_gpkg_path,
)
from interplan.planning.simulation.interplan_simulation import Simulation
from tests.test_r15_native_eval import (
    _build_full_metric_engine,
    _make_synthetic_runner,
    _write_synthetic_gpkg_and_db,
)


class NoOpSimulationLogCallback(AbstractCallback):
    """Lightweight no-op log callback verifying custom callback eligibility."""

    def __init__(self, worker_pool: Any = None) -> None:
        self._worker_pool = worker_pool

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


class _NonFastTrajectory(AbstractTrajectory):
    """Custom non-fast AbstractTrajectory exercising the general 4-arg array path."""

    def __init__(self, states: List[EgoState]) -> None:
        self._states = states
        self._interp = InterpolatedTrajectory(states) if len(states) >= 2 else None

    @property
    def start_time(self) -> TimePoint:
        return self._states[0].time_point

    @property
    def end_time(self) -> TimePoint:
        return self._states[-1].time_point

    def get_state_at_time(self, time_point: TimePoint) -> EgoState:
        assert self._interp is not None
        return self._interp.get_state_at_time(time_point)

    def get_state_at_times(self, time_points: List[TimePoint]) -> List[EgoState]:
        assert self._interp is not None
        return self._interp.get_state_at_times(time_points)

    def get_sampled_trajectory(self) -> List[EgoState]:
        return self._states


class _PicklableCustomPlanner(AbstractPlanner):
    """Top-level picklable custom planner for CoW zygote / forkserver / batched / parity tests."""

    def __init__(
        self,
        *,
        use_fast_traj: bool = True,
        query_map: bool = False,
        batched: bool = False,
        fail_on_step: Optional[int] = None,
        return_short_traj: bool = False,
        record_inputs: bool = False,
    ) -> None:
        self._vp = get_pacifica_parameters()
        self._use_fast_traj = use_fast_traj
        self._query_map = query_map
        self.consume_batched_inputs = batched
        self._fail_on_step = fail_on_step
        self._return_short_traj = return_short_traj
        self._record_inputs = record_inputs
        self._dt_s = np.arange(1, 17, dtype=np.float64) * 0.5
        self._dt_us = (self._dt_s * 1_000_000.0).astype(np.int64)
        self._map_api: Any = None
        self.recorded_init: Optional[dict[str, Any]] = None
        self.recorded_steps: List[dict[str, Any]] = []
        self.map_query_count = 0

    def name(self) -> str:
        return "picklable_custom_planner"

    def observation_type(self) -> type[DetectionsTracks]:
        return DetectionsTracks

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._map_api = initialization.map_api
        if self._record_inputs:
            mg = initialization.mission_goal
            self.recorded_init = {
                "route_roadblock_ids": list(initialization.route_roadblock_ids),
                "mission_goal": (float(mg.x), float(mg.y), float(mg.heading)) if mg is not None else None,
                "map_name": str(initialization.map_api.map_name),
            }
            self.recorded_steps = []

    def _make_traj(self, ego: EgoState) -> AbstractTrajectory:
        if self._return_short_traj:
            return _NonFastTrajectory([ego])
        ra = ego.rear_axle
        vx = float(ego.dynamic_car_state.rear_axle_velocity_2d.x)
        v = max(2.0, min(8.0, vx if abs(vx) > 0.1 else 4.0))
        c, s = math.cos(ra.heading), math.sin(ra.heading)
        t0 = int(ego.time_point.time_us)
        if self._use_fast_traj:
            poses = np.empty((16, 3), dtype=np.float64)
            poses[:, 0] = ra.x + c * v * self._dt_s
            poses[:, 1] = ra.y + s * v * self._dt_s
            poses[:, 2] = ra.heading
            vel = np.zeros((16, 2), dtype=np.float64)
            vel[:, 0] = v
            acc = np.zeros((16, 2), dtype=np.float64)
            return InterpolatedTrajectory.from_ego_arrays(ego, t0 + self._dt_us, poses, vel, acc)

        states = [ego]
        for dt_s, dt_us in zip(self._dt_s, self._dt_us):
            states.append(
                EgoState.build_from_rear_axle(
                    rear_axle_pose=StateSE2(ra.x + c * v * float(dt_s), ra.y + s * v * float(dt_s), ra.heading),
                    rear_axle_velocity_2d=StateVector2D(v, 0.0),
                    rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
                    tire_steering_angle=0.0,
                    time_point=TimePoint(t0 + int(dt_us)),
                    vehicle_parameters=self._vp,
                )
            )
        return _NonFastTrajectory(states)

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        if self._fail_on_step is not None and current_input.iteration.index == self._fail_on_step:
            raise RuntimeError(f"Intentional test failure at step {self._fail_on_step}")
        ego = current_input.history.ego_states[-1]
        obs = current_input.history.observations[-1].tracked_objects.tracked_objects
        if self._query_map and current_input.iteration.index == 0:
            prox = self._map_api.get_proximal_map_objects(
                ego.rear_axle.point, 25.0, [SemanticMapLayer.LANE]
            )
            self.map_query_count += len(prox.get(SemanticMapLayer.LANE, []))
        if self._record_inputs and current_input.iteration.index < 5:
            tls = sorted(
                (int(t.lane_connector_id), int(t.status.value), int(t.timestamp))
                for t in (current_input.traffic_light_data or ())
            )
            self.recorded_steps.append(
                {
                    "iter": int(current_input.iteration.index),
                    "time_us": int(current_input.iteration.time_us),
                    "ego_hist_len": len(current_input.history.ego_states),
                    "ego_xyh": (
                        float(ego.rear_axle.x),
                        float(ego.rear_axle.y),
                        float(ego.rear_axle.heading),
                    ),
                    "ego_vxy": (
                        float(ego.dynamic_car_state.rear_axle_velocity_2d.x),
                        float(ego.dynamic_car_state.rear_axle_velocity_2d.y),
                    ),
                    "obs_count": len(obs),
                    "obs_types": [int(o.tracked_object_type.value) for o in obs],
                    "obs_tokens": [str(o.track_token) for o in obs],
                    "tls": tls,
                }
            )
        return self._make_traj(ego)

    def compute_planner_trajectories(
        self, current_inputs: List[PlannerInput]
    ) -> List[AbstractTrajectory]:
        return [self.compute_planner_trajectory(ci) for ci in current_inputs]


def _make_custom_runner(
    maps_root: Path,
    db_path: Path,
    map_name: str,
    init_tok: str,
    t0_us: int,
    metric_dir: Path,
    planner: AbstractPlanner,
    *,
    with_noop_cb: bool = False,
) -> SimulationRunner:
    base = _make_synthetic_runner(maps_root, db_path, map_name, init_tok, t0_us, metric_dir)
    if with_noop_cb:
        sim = base.simulation
        cbs = list(sim._callback.callbacks) if isinstance(sim._callback, MultiCallback) else [sim._callback]
        sim._callback = MultiCallback(cbs + [NoOpSimulationLogCallback()])
    return SimulationRunner(simulation=base.simulation, planner=planner)


def test_c_api_fast_object_builders_match_python_constructors(tmp_path: Path):
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("C++20 extension not available")

    vp = get_pacifica_parameters()
    ego_tup = (1_500_000, 12.5, -3.25, 0.42, 6.1, -0.2, 0.3, -0.1, 0.05, -0.02, 0.08, 0.01)
    ego_c = cpp.build_ego_state_fast(
        ego_tup,
        vp,
        float(vp.rear_axle_to_center),
        float(vp.length),
        float(vp.width),
        float(vp.height),
        _PY_EGO_TYPES,
    )
    ego_py = EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(ego_tup[1], ego_tup[2], ego_tup[3]),
        rear_axle_velocity_2d=StateVector2D(ego_tup[4], ego_tup[5]),
        rear_axle_acceleration_2d=StateVector2D(ego_tup[6], ego_tup[7]),
        tire_steering_angle=ego_tup[10],
        time_point=TimePoint(ego_tup[0]),
        vehicle_parameters=vp,
        is_in_auto_mode=True,
        angular_vel=ego_tup[8],
        angular_accel=ego_tup[9],
        tire_steering_rate=ego_tup[11],
    )
    assert type(ego_c) is EgoState
    assert ego_c.time_us == ego_py.time_us
    assert ego_c.rear_axle.x == pytest.approx(ego_py.rear_axle.x, abs=1e-15)
    assert ego_c.rear_axle.y == pytest.approx(ego_py.rear_axle.y, abs=1e-15)
    assert ego_c.rear_axle.heading == pytest.approx(ego_py.rear_axle.heading, abs=1e-15)
    assert ego_c.center.x == pytest.approx(ego_py.center.x, abs=1e-14)
    assert ego_c.center.y == pytest.approx(ego_py.center.y, abs=1e-14)
    assert ego_c.dynamic_car_state.rear_axle_velocity_2d.x == ego_py.dynamic_car_state.rear_axle_velocity_2d.x
    assert ego_c.dynamic_car_state.angular_velocity == ego_py.dynamic_car_state.angular_velocity
    assert ego_c.tire_steering_angle == ego_py.tire_steering_angle
    assert ego_c.is_in_auto_mode is True

    # Verify 10-tuple fast obs builder matches 9-tuple Vectorcall builder identically & sorts by type
    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    runner = _make_custom_runner(
        maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m", _PicklableCustomPlanner()
    )
    extracted = extract_custom_runner_batch_specs(
        [runner],
        Simulation,
        pickle_buffer_compat=False,
        resolve_gpkg_fn=resolve_local_gpkg_path,
        extract_metrics_spec_fn=_extract_metrics_spec,
    )
    assert extracted is not None
    gpkgs, reqs, specs, _ = extracted
    cap, _info = cpp.create_sim_session(gpkgs[0], reqs[0], specs[0], True)

    to_fast = cpp.session_materialize_obs(cap, 1, 0, _PY_OBS_TYPES)
    to_slow = cpp.session_materialize_obs(cap, 1, 0, _PY_OBS_TYPES[:9])
    assert len(to_fast.tracked_objects) == len(to_slow.tracked_objects)
    # Verify non-decreasing tracked_object_type.value order
    types_fast = [o.tracked_object_type.value for o in to_fast.tracked_objects]
    assert types_fast == sorted(types_fast)
    for of, os_ in zip(to_fast.tracked_objects, to_slow.tracked_objects):
        assert type(of) is type(os_)
        assert of.tracked_object_type == os_.tracked_object_type
        assert of.track_token == os_.track_token
        assert of.metadata.timestamp_us == os_.metadata.timestamp_us
        assert of.metadata.category_name == os_.metadata.category_name
        assert of.center.x == pytest.approx(os_.center.x, abs=1e-15)
        assert of.center.y == pytest.approx(os_.center.y, abs=1e-15)
        assert of.velocity.x == pytest.approx(os_.velocity.x, abs=1e-15)
    # Verify per-agent _predictions lists are distinct (not aliased)
    agents = to_fast.get_agents()
    if len(agents) >= 2:
        assert agents[0]._predictions is not agents[1]._predictions

    # Verify fast traffic light C builder matches Python TrafficLightStatusData
    tls_fast = cpp.session_get_traffic_lights_py(cap, 0, t0_us, TrafficLightStatusData, _TL_ENUMS)
    tls_raw = cpp.session_get_traffic_lights(cap, 0)
    assert len(tls_fast) == len(tls_raw)
    for tl_obj, (fid, st) in zip(tls_fast, tls_raw):
        assert type(tl_obj) is TrafficLightStatusData
        assert tl_obj.lane_connector_id == fid
        assert tl_obj.status == _TL_ENUMS[st]
        assert tl_obj.timestamp == t0_us


def test_custom_planner_planner_input_and_metrics_bit_parity_vs_layer_a(monkeypatch, tmp_path: Path):
    if not is_fast_enabled() or is_exact_math_mode() or get_interplan_cpp() is None:
        pytest.skip("Requires NUPLAN_FAST=1 algo_exact and compiled C++20 extension")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)

    # Layer-B C++20 custom planner (with NoOpSimulationLogCallback!)
    p_b = _PicklableCustomPlanner(use_fast_traj=True, record_inputs=True)
    m_b = tmp_path / "out_b" / "metrics"
    r_b = _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, m_b, p_b, with_noop_cb=True)
    mfc_b = MetricFileCallback(str(m_b), [str(m_b)], delete_scenario_metric_files=True)
    with metric_file_handoff_context([m_b]):
        reps_b = execute_runners([r_b], worker=Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True)
        mfc_b.on_run_simulation_end()
    assert len(reps_b) == 1 and reps_b[0].succeeded
    assert reps_b[0].planner_report is not None and len(reps_b[0].planner_report.compute_trajectory_runtimes) > 0

    # Layer-A Python custom planner
    p_a = _PicklableCustomPlanner(use_fast_traj=True, record_inputs=True)
    m_a = tmp_path / "out_a" / "metrics"
    r_a = _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, m_a, p_a, with_noop_cb=True)
    mfc_a = MetricFileCallback(str(m_a), [str(m_a)], delete_scenario_metric_files=True)
    monkeypatch.setenv("INTERPLAN_CPP", "0")
    with metric_file_handoff_context([m_a]):
        reps_a = execute_runners([r_a], worker=Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True)
        mfc_a.on_run_simulation_end()
    monkeypatch.delenv("INTERPLAN_CPP", raising=False)
    assert len(reps_a) == 1 and reps_a[0].succeeded

    # 1. Exact PlannerInitialization parity
    assert p_b.recorded_init is not None and p_a.recorded_init is not None
    assert p_b.recorded_init["route_roadblock_ids"] == p_a.recorded_init["route_roadblock_ids"]
    assert p_b.recorded_init["map_name"] == p_a.recorded_init["map_name"]
    assert p_b.recorded_init["mission_goal"] == pytest.approx(p_a.recorded_init["mission_goal"], abs=1e-9)

    # 2. Exact PlannerInput parity across steps
    assert len(p_b.recorded_steps) == len(p_a.recorded_steps) and len(p_b.recorded_steps) > 0
    for sb, sa in zip(p_b.recorded_steps, p_a.recorded_steps):
        assert sb["iter"] == sa["iter"]
        assert sb["time_us"] == sa["time_us"]
        assert sb["ego_hist_len"] == sa["ego_hist_len"]
        assert sb["ego_xyh"] == pytest.approx(sa["ego_xyh"], abs=1e-7)
        assert sb["ego_vxy"] == pytest.approx(sa["ego_vxy"], abs=1e-7)
        assert sb["obs_count"] == sa["obs_count"]
        assert sb["obs_types"] == sa["obs_types"]
        assert sb["obs_tokens"] == sa["obs_tokens"]
        assert sb["tls"] == sa["tls"]

    # 3. Exact Parquet schema & metric score parity across ALL metrics
    import pyarrow.parquet as pq

    files_b = sorted(p.name for p in m_b.glob("*.parquet"))
    files_a = sorted(p.name for p in m_a.glob("*.parquet"))
    assert files_b == files_a and len(files_b) >= 15
    for fname in files_b:
        tb = pq.read_table(m_b / fname)
        ta = pq.read_table(m_a / fname)
        assert tb.column_names == ta.column_names, f"Column mismatch in {fname}"
        for vb, va in zip(tb.column("metric_score").to_pylist(), ta.column("metric_score").to_pylist()):
            if va is None or (isinstance(va, float) and math.isnan(va)):
                assert vb is None or (isinstance(vb, float) and math.isnan(vb))
            else:
                assert abs(float(vb) - float(va)) <= 1e-4, f"{fname}: {vb} vs {va}"


def test_custom_planner_non_fast_trajectory_and_lazy_map_proxy(monkeypatch, tmp_path: Path):
    if not is_fast_enabled() or is_exact_math_mode() or get_interplan_cpp() is None:
        pytest.skip("Requires NUPLAN_FAST=1 algo_exact and compiled C++20 extension")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    p_b = _PicklableCustomPlanner(use_fast_traj=False, query_map=True)
    m_b = tmp_path / "m_b"
    r_b = _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, m_b, p_b)
    reps_b = execute_runners([r_b], worker=Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True)
    assert reps_b[0].succeeded and p_b.map_query_count > 0

    p_a = _PicklableCustomPlanner(use_fast_traj=False, query_map=True)
    m_a = tmp_path / "m_a"
    r_a = _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, m_a, p_a)
    monkeypatch.setenv("INTERPLAN_CPP", "0")
    reps_a = execute_runners([r_a], worker=Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True)
    monkeypatch.delenv("INTERPLAN_CPP", raising=False)
    assert reps_a[0].succeeded and p_a.map_query_count == p_b.map_query_count

    # Compare .pickle.temp metric records directly
    rec_b = pickle.loads(next(m_b.glob("*.pickle.temp")).read_bytes())
    rec_a = pickle.loads(next(m_a.glob("*.pickle.temp")).read_bytes())
    scores_b = {r["metric_statistics_name"]: r["metric_score"] for r in rec_b}
    scores_a = {r["metric_statistics_name"]: r["metric_score"] for r in rec_a}
    assert set(scores_b) == set(scores_a)
    for k in scores_a:
        va, vb = scores_a[k], scores_b[k]
        if va is None or (isinstance(va, float) and math.isnan(va)):
            assert vb is None or (isinstance(vb, float) and math.isnan(vb))
        else:
            assert abs(float(vb) - float(va)) <= 1e-4, f"{k}: {vb} vs {va}"


def test_noop_simulation_log_callback_validation(tmp_path: Path):
    eng = _build_full_metric_engine(tmp_path / "m")
    noop = NoOpSimulationLogCallback()
    assert is_verified_noop_log_callback(noop) is True
    ok, mdir, md = _extract_metrics_spec(MultiCallback([MetricCallback(eng), noop]))
    assert ok and mdir == tmp_path / "m" and md["enabled"] is True

    # A callback with the same name but actual side-effect bytecode MUST be rejected
    class FakeNoOp(NoOpSimulationLogCallback):
        def on_step_end(self, setup: Any, planner: Any, sample: Any) -> None:
            self._x = 1

    FakeNoOp.__name__ = "NoOpSimulationLogCallback"
    assert is_verified_noop_log_callback(FakeNoOp()) is False
    assert _extract_metrics_spec(MultiCallback([MetricCallback(eng), FakeNoOp()]))[0] is False


def test_custom_planner_all_backends_parity_including_cow_zygote_and_batched(monkeypatch, tmp_path: Path):
    if not is_fast_enabled() or is_exact_math_mode() or get_interplan_cpp() is None:
        pytest.skip("Requires NUPLAN_FAST=1 algo_exact and compiled C++20 extension")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    import pyarrow.parquet as pq

    backend_scores: dict[str, dict[str, List[Any]]] = {}
    modes = [
        ("sequential", False),
        ("thread_pool", False),
        ("gpu_pipeline", False),
        ("gpu_pipeline_batched", True),
        ("cow_zygote", False),
    ]
    try:
        for mode_label, batched in modes:
            exec_mode = "gpu_pipeline" if mode_label == "gpu_pipeline_batched" else mode_label
            monkeypatch.setenv("INTERPLAN_EXEC_MODE", exec_mode)
            if batched:
                monkeypatch.setenv("INTERPLAN_BATCH_SIZE", "4")
            else:
                monkeypatch.delenv("INTERPLAN_BATCH_SIZE", raising=False)

            m_dir = tmp_path / f"m_{mode_label}"
            shared_p = _PicklableCustomPlanner(batched=batched)
            runners = [
                _make_custom_runner(
                    maps_root,
                    db_path,
                    map_name,
                    init_tok,
                    t0_us,
                    m_dir,
                    shared_p if batched else _PicklableCustomPlanner(),
                    with_noop_cb=True,
                )
                for _ in range(4)
            ]
            # Give distinct log names so execute_runners' (scenario_name, planner_name, log_name) dict is unique
            for idx, r in enumerate(runners):
                r.simulation.scenario._log_name = f"synth_log_{idx}"

            worker = SingleMachineParallelExecutor(use_process_pool=True, max_workers=2)
            mfc = MetricFileCallback(str(m_dir), [str(m_dir)], delete_scenario_metric_files=True)
            with metric_file_handoff_context([m_dir]):
                reps = execute_runners(runners, worker=worker, num_gpus=0, num_cpus=1, exit_on_failure=True)
                mfc.on_run_simulation_end()
            assert len(reps) == 4 and all(r.succeeded for r in reps), f"Failed in {mode_label}: {reps}"

            scores_map: dict[str, List[Any]] = {}
            for pq_file in sorted(m_dir.glob("*.parquet")):
                tbl = pq.read_table(pq_file)
                df_rows = sorted(
                    zip(tbl.column("log_name").to_pylist(), tbl.column("metric_score").to_pylist())
                )
                scores_map[pq_file.name] = [s for _, s in df_rows]
            backend_scores[mode_label] = scores_map
    finally:
        monkeypatch.delenv("INTERPLAN_EXEC_MODE", raising=False)
        monkeypatch.delenv("INTERPLAN_BATCH_SIZE", raising=False)
        shutdown_cow_zygote_client()

    ref = backend_scores["sequential"]
    for label, cur in backend_scores.items():
        assert set(cur) == set(ref), f"Metric file mismatch for {label}"
        for fname in ref:
            assert len(cur[fname]) == len(ref[fname]) == 4
            for vr, vc in zip(ref[fname], cur[fname]):
                if vr is None or (isinstance(vr, float) and math.isnan(vr)):
                    assert vc is None or (isinstance(vc, float) and math.isnan(vc))
                else:
                    assert abs(float(vc) - float(vr)) <= 1e-12, f"{label} {fname}: {vc} vs {vr}"


def test_custom_planner_error_paths_and_exit_on_failure(monkeypatch, tmp_path: Path):
    if not is_fast_enabled() or is_exact_math_mode() or get_interplan_cpp() is None:
        pytest.skip("Requires NUPLAN_FAST=1 algo_exact and compiled C++20 extension")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    monkeypatch.setenv("INTERPLAN_EXEC_MODE", "sequential")

    # 1. Planner exception with exit_on_failure=False captures traceback and runs sibling scenario cleanly
    m_dir = tmp_path / "m_err"
    r_bad = _make_custom_runner(
        maps_root, db_path, map_name, init_tok, t0_us, m_dir, _PicklableCustomPlanner(fail_on_step=1)
    )
    r_bad.simulation.scenario._log_name = "bad_log"
    r_good = _make_custom_runner(
        maps_root, db_path, map_name, init_tok, t0_us, m_dir, _PicklableCustomPlanner()
    )
    r_good.simulation.scenario._log_name = "good_log"

    reps = execute_runners([r_bad, r_good], worker=Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=False)
    by_log = {r.log_name: r for r in reps}
    assert by_log["bad_log"].succeeded is False
    assert "Intentional test failure" in (by_log["bad_log"].error_message or "")
    assert by_log["good_log"].succeeded is True

    # 2. Short trajectory (< 2 states) with exit_on_failure=True raises
    r_short = _make_custom_runner(
        maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_short",
        _PicklableCustomPlanner(return_short_traj=True),
    )
    with pytest.raises((ValueError, RuntimeError)):
        execute_runners([r_short], worker=Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True)


def test_direct_parquet_handoff_context_for_nuplan_021_compat(tmp_path: Path):
    if not is_fast_enabled() or is_exact_math_mode() or get_interplan_cpp() is None:
        pytest.skip("Requires NUPLAN_FAST=1 algo_exact and compiled C++20 extension")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    m_dir = tmp_path / "m_src"
    out_dir = tmp_path / "m_parquets"
    r = _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, m_dir, _PicklableCustomPlanner())
    with direct_parquet_handoff_context({m_dir: out_dir}):
        reps = execute_runners([r], worker=Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True)
    assert reps[0].succeeded
    parquets = list(out_dir.glob("*.parquet"))
    assert len(parquets) >= 15
    assert list(m_dir.glob("*.pickle.temp")) == []


def test_hardware_autotune_defaults_overrides_and_fork_safety(monkeypatch, tmp_path: Path):
    # Device selection & manual override
    assert resolve_default_device("cpu") == "cpu"
    assert resolve_default_device("cuda:0") == "cuda:0"
    monkeypatch.setenv("INTERPLAN_DEVICE", "cpu")
    assert resolve_default_device("auto") == "cpu"
    monkeypatch.delenv("INTERPLAN_DEVICE", raising=False)

    # Batch size & boundary clamping
    assert resolve_batch_size(1, device="cpu") == 1
    assert resolve_batch_size(100, device="cpu", manual_batch_size=7) == 7
    assert resolve_batch_size(3, device="cpu", manual_batch_size=16) == 3
    monkeypatch.setenv("INTERPLAN_BATCH_SIZE", "9")
    assert resolve_batch_size(50, device="cpu") == 9
    monkeypatch.delenv("INTERPLAN_BATCH_SIZE", raising=False)

    # Build lightweight runners for execution-plan resolution tests
    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    runners = [
        _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m", _PicklableCustomPlanner())
        for _ in range(4)
    ]

    # Sequential worker -> sequential backend
    p_seq = resolve_custom_execution_plan(runners, worker=Sequential())
    assert p_seq.backend == "sequential" and p_seq.num_workers == 1

    # Multithreaded parent (os_thread_count > 1) MUST NEVER choose unsafe fork_cow!
    monkeypatch.setattr("interplan._fast.hardware_autotune.os_thread_count", lambda: 4)
    assert is_fork_safe() is False
    w_proc = SingleMachineParallelExecutor(use_process_pool=True, max_workers=4, mp_start_method="fork")
    p_safe = resolve_custom_execution_plan(runners, worker=w_proc)
    assert p_safe.backend != "fork_cow"
    assert p_safe.backend in ("cow_zygote", "forkserver", "thread_pool")

    # Even explicit INTERPLAN_EXEC_MODE=fork_cow MUST NOT fork when multithreaded!
    monkeypatch.setenv("INTERPLAN_EXEC_MODE", "fork_cow")
    p_forced = resolve_custom_execution_plan(runners, worker=w_proc)
    assert p_forced.backend != "fork_cow"
    monkeypatch.delenv("INTERPLAN_EXEC_MODE", raising=False)

    # GPU allocation selects gpu_pipeline (unless external SHM GPU server is active!)
    p_gpu = resolve_custom_execution_plan(runners, worker=w_proc, num_gpus=0.5)
    assert p_gpu.backend == "gpu_pipeline" and p_gpu.device == "cuda"

    # External SHM GPU server keeps workers on CPU cow_zygote
    monkeypatch.setenv("INTERPLAN_GPU_SERVER_SOCK", "/dev/shm/fake.sock")
    p_shm = resolve_custom_execution_plan(runners, worker=w_proc, num_gpus=0.0)
    assert p_shm.backend != "gpu_pipeline" and p_shm.device == "cpu"
    monkeypatch.delenv("INTERPLAN_GPU_SERVER_SOCK", raising=False)

    # Ray worker with num_gpus > 0 selects ray_worker_native
    class RayDistributedMock:
        number_of_threads = 8

    p_ray = resolve_custom_execution_plan(runners, worker=RayDistributedMock(), num_gpus=0.25)
    assert p_ray.backend == "ray_worker_native" and p_ray.device == "cuda"

    # Multi-node Ray worker (_use_distributed=True) selects ray_worker_native even with num_gpus == 0
    class RayDistributedMultiNodeMock:
        number_of_threads = 16
        _use_distributed = True

    p_ray_mn = resolve_custom_execution_plan(runners, worker=RayDistributedMultiNodeMock(), num_gpus=0.0)
    assert p_ray_mn.backend == "ray_worker_native" and p_ray_mn.device == "cpu"

    # Manual INTERPLAN_NATIVE_WORKERS override
    monkeypatch.setenv("INTERPLAN_NATIVE_WORKERS", "2")
    p_mw = resolve_custom_execution_plan(runners, worker=w_proc)
    assert p_mw.num_workers == 2 and p_mw.manual_override is True
    monkeypatch.delenv("INTERPLAN_NATIVE_WORKERS", raising=False)
    assert os_thread_count() >= 1


def test_mode_gating_custom_planner_respects_fast_math_exact_and_cpp_env(monkeypatch, tmp_path: Path):
    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    r = _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m", _PicklableCustomPlanner())

    monkeypatch.setenv("INTERPLAN_CPP", "0")
    assert Simulation._try_fast_execute_runners([r], worker=Sequential()) is None
    monkeypatch.delenv("INTERPLAN_CPP", raising=False)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    assert Simulation._try_fast_execute_runners([r], worker=Sequential()) is None
    monkeypatch.delenv("NUPLAN_FAST", raising=False)

    monkeypatch.setenv("NUPLAN_MATH_MODE", "math_exact")
    assert Simulation._try_fast_execute_runners([r], worker=Sequential()) is None
    monkeypatch.delenv("NUPLAN_MATH_MODE", raising=False)


class _NonLinearCustomTrajectory(AbstractTrajectory):
    """Non-InterpolatedTrajectory whose get_state_at_times() applies a nonlinear lateral curve."""

    def __init__(self, states: List[EgoState], vp: Any) -> None:
        self._states = states
        self._vp = vp

    @property
    def start_time(self) -> TimePoint:
        return self._states[0].time_point

    @property
    def end_time(self) -> TimePoint:
        return self._states[-1].time_point

    def get_state_at_time(self, time_point: TimePoint) -> EgoState:
        return self.get_state_at_times([time_point])[0]

    def get_state_at_times(self, time_points: List[TimePoint]) -> List[EgoState]:
        t0 = self._states[0].time_point.time_us
        ra0 = self._states[0].rear_axle
        c, s = math.cos(ra0.heading), math.sin(ra0.heading)
        out: List[EgoState] = []
        for tp in time_points:
            dt = max(0.0, float(tp.time_us - t0) * 1e-6)
            # Quadratic forward acceleration + smooth sinusoidal lateral offset (nonlinear!)
            lon = 3.0 * dt + 0.4 * dt * dt
            lat = 0.25 * math.sin(0.8 * dt)
            x = ra0.x + c * lon - s * lat
            y = ra0.y + s * lon + c * lat
            hdg = ra0.heading + 0.05 * math.sin(0.8 * dt)
            out.append(
                EgoState.build_from_rear_axle(
                    rear_axle_pose=StateSE2(x, y, hdg),
                    rear_axle_velocity_2d=StateVector2D(3.0 + 0.8 * dt, 0.0),
                    rear_axle_acceleration_2d=StateVector2D(0.8, 0.0),
                    tire_steering_angle=0.0,
                    time_point=tp,
                    vehicle_parameters=self._vp,
                )
            )
        return out

    def get_sampled_trajectory(self) -> List[EgoState]:
        # Intentionally coarse 2-point endpoints so linear interpolation would diverge sharply
        return [self._states[0], self._states[-1]]


class _NonLinearTrajPlanner(_PicklableCustomPlanner):
    def _make_traj(self, ego: EgoState) -> AbstractTrajectory:
        ra = ego.rear_axle
        t0 = int(ego.time_point.time_us)
        c, s = math.cos(ra.heading), math.sin(ra.heading)
        end_state = EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(ra.x + c * 40.0, ra.y + s * 40.0, ra.heading),
            rear_axle_velocity_2d=StateVector2D(5.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(t0 + 8_000_000),
            vehicle_parameters=self._vp,
        )
        return _NonLinearCustomTrajectory([ego, end_state], self._vp)


class _EnvCheckPlanner(_PicklableCustomPlanner):
    """Checks an env var inside cow_zygote worker and raises if expected value mismatches."""

    def __init__(self, expected_val: Optional[str]) -> None:
        super().__init__()
        self._expected_val = expected_val

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        import os

        if current_input.iteration.index == 0:
            actual = os.environ.get("INTERPLAN_GPU_SERVER_SOCK")
            if actual != self._expected_val:
                raise AssertionError(
                    f"Worker env mismatch: expected {self._expected_val!r}, got {actual!r}"
                )
        return super().compute_planner_trajectory(current_input)


def test_fused_c_api_and_slots_fallback_parity(tmp_path: Path):
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("C++20 extension not available")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    runner = _make_custom_runner(
        maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m", _PicklableCustomPlanner()
    )
    extracted = extract_custom_runner_batch_specs(
        [runner],
        Simulation,
        pickle_buffer_compat=False,
        resolve_gpkg_fn=resolve_local_gpkg_path,
        extract_metrics_spec_fn=_extract_metrics_spec,
    )
    assert extracted is not None
    gpkgs, reqs, specs, _ = extracted
    vp = get_pacifica_parameters()
    r2c, vl, vw, vh = float(vp.rear_axle_to_center), float(vp.length), float(vp.width), float(vp.height)

    cap_a, info_a = cpp.create_sim_session(gpkgs[0], reqs[0], specs[0], True, 1)
    cap_b, info_b = cpp.create_sim_session(gpkgs[0], reqs[0], specs[0], True, 1)

    # 1. session_init_ego_states matches build_ego_state_fast on all past + initial ego tuples
    ego0_f, past_egos_f = cpp.session_init_ego_states(cap_a, vp, r2c, vl, vw, vh, _PY_EGO_TYPES, 0)
    egos_fused = [*past_egos_f, ego0_f]
    egos_ref = [
        cpp.build_ego_state_fast(t, vp, r2c, vl, vw, vh, _PY_EGO_TYPES)
        for t in (*info_a["past_ego"], info_a["ego0"])
    ]
    assert len(egos_fused) == len(egos_ref) and len(egos_fused) >= 1
    for ef, er in zip(egos_fused, egos_ref):
        assert ef.time_us == er.time_us
        assert ef.rear_axle.x == pytest.approx(er.rear_axle.x, abs=1e-15)
        assert ef.rear_axle.y == pytest.approx(er.rear_axle.y, abs=1e-15)
        assert ef.rear_axle.heading == pytest.approx(er.rear_axle.heading, abs=1e-15)

    # 2. session_step_build_fast matches session_step_arrays + build_ego_state_fast + TL builder
    ego0 = egos_fused[-1]
    t0 = int(ego0.time_point.time_us)
    dt_s = np.arange(0, 17, dtype=np.float64) * 0.5
    ts = t0 + (dt_s * 1_000_000.0).astype(np.int64)
    ra = ego0.rear_axle
    xs = ra.x + math.cos(ra.heading) * 4.0 * dt_s
    ys = ra.y + math.sin(ra.heading) * 4.0 * dt_s
    hs = np.full(17, ra.heading, dtype=np.float64)
    step_args = (ts, xs, ys, hs)

    st_f, it_f, ts_f, ego_f, tl_f = cpp.session_step_build_fast(
        cap_a, step_args, vp, r2c, vl, vw, vh, _PY_EGO_TYPES, TrafficLightStatusData, _TL_ENUMS
    )
    st_r, it_r, ego_tup_r = cpp.session_step_arrays(cap_b, *step_args)
    assert st_f == st_r is True and it_f == it_r == 1
    ego_r = cpp.build_ego_state_fast(ego_tup_r, vp, r2c, vl, vw, vh, _PY_EGO_TYPES)
    assert ts_f == ego_r.time_us == ego_f.time_us
    assert ego_f.rear_axle.x == pytest.approx(ego_r.rear_axle.x, abs=1e-15)
    assert ego_f.rear_axle.y == pytest.approx(ego_r.rear_axle.y, abs=1e-15)
    assert len(tl_f) == len(cpp.session_get_traffic_lights_py(cap_b, it_r, ts_f, TrafficLightStatusData, _TL_ENUMS))

    # 3. session_batch_step_build_fast matches session_step_build_fast
    cap_c, _ = cpp.create_sim_session(gpkgs[0], reqs[0], specs[0], True, 1)
    batch_out = cpp.session_batch_step_build_fast(
        [(cap_c, step_args, vp, r2c, vl, vw, vh)],
        2,
        _PY_EGO_TYPES,
        TrafficLightStatusData,
        _TL_ENUMS,
    )
    assert len(batch_out) == 1
    st_bc, it_bc, ts_bc, ego_bc, _tl_bc = batch_out[0]
    assert st_bc == st_f and it_bc == it_f and ts_bc == ts_f
    assert ego_bc.rear_axle.x == pytest.approx(ego_f.rear_axle.x, abs=1e-15)

    # 4. __slots__-only (tp_dictoffset == 0) fallback guard on build_ego_state_fast & TL builder
    class _SlottedEgoState:
        __slots__ = ("rear_axle_pose", "args")

        @classmethod
        def build_from_rear_axle(cls, rear_axle_pose: Any, *args: Any, **kwargs: Any) -> "_SlottedEgoState":
            obj = cls()
            obj.rear_axle_pose = rear_axle_pose
            obj.args = (args, kwargs)
            return obj

    slotted_ego_types = (_SlottedEgoState,) + _PY_EGO_TYPES[1:]
    ego_sl = cpp.build_ego_state_fast(
        info_b["ego0"], vp, r2c, vl, vw, vh, slotted_ego_types
    )
    assert isinstance(ego_sl, _SlottedEgoState)
    assert ego_sl.rear_axle_pose.x == pytest.approx(info_b["ego0"][1], abs=1e-15)

    class _SlottedTL:
        __slots__ = ("lane_connector_id", "status", "timestamp")

        def __init__(self, lane_connector_id: int, status: Any, timestamp: int) -> None:
            self.lane_connector_id = lane_connector_id
            self.status = status
            self.timestamp = timestamp

    tls_sl = cpp.session_get_traffic_lights_py(cap_a, 0, t0, _SlottedTL, _TL_ENUMS)
    assert all(isinstance(x, _SlottedTL) for x in tls_sl)


def test_custom_nonlinear_abstract_trajectory_matches_layer_a(monkeypatch, tmp_path: Path):
    if not is_fast_enabled() or is_exact_math_mode() or get_interplan_cpp() is None:
        pytest.skip("Requires NUPLAN_FAST=1 algo_exact and compiled C++20 extension")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    p_b = _NonLinearTrajPlanner(record_inputs=True)
    r_b = _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_b", p_b)
    reps_b = execute_runners([r_b], worker=Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True)
    assert reps_b[0].succeeded

    p_a = _NonLinearTrajPlanner(record_inputs=True)
    r_a = _make_custom_runner(maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_a", p_a)
    monkeypatch.setenv("INTERPLAN_CPP", "0")
    reps_a = execute_runners([r_a], worker=Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True)
    monkeypatch.delenv("INTERPLAN_CPP", raising=False)
    assert reps_a[0].succeeded

    assert len(p_b.recorded_steps) == len(p_a.recorded_steps) and len(p_b.recorded_steps) >= 3
    for sb, sa in zip(p_b.recorded_steps, p_a.recorded_steps):
        assert sb["ego_xyh"] == pytest.approx(sa["ego_xyh"], abs=1e-6)
        assert sb["ego_vxy"] == pytest.approx(sa["ego_vxy"], abs=1e-6)


def test_independent_past_ego_and_past_obs_history_slicing(tmp_path: Path):
    from interplan._fast.custom_native_runner import _build_history_buffer_from_session

    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("C++20 extension not available")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    runner = _make_custom_runner(
        maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m", _PicklableCustomPlanner()
    )
    extracted = extract_custom_runner_batch_specs(
        [runner],
        Simulation,
        pickle_buffer_compat=False,
        resolve_gpkg_fn=resolve_local_gpkg_path,
        extract_metrics_spec_fn=_extract_metrics_spec,
    )
    assert extracted is not None
    gpkgs, reqs, specs, _ = extracted
    cap, info = cpp.create_sim_session(gpkgs[0], reqs[0], specs[0], True, 1)
    vp = get_pacifica_parameters()

    # 1. Mismatched past_ego vs past_obs lengths must align cleanly without ValueError
    fake_info = dict(info)
    fake_info["history_buffer_size"] = 10
    fake_info["past_ego"] = info["past_ego"][:1]
    fake_info["n_past_obs"] = 6
    hbuf, _ego0 = _build_history_buffer_from_session(cpp, cap, fake_info, vp)
    assert len(hbuf.ego_states) == len(hbuf.observations) == 2

    # 2. buf_size == 1 boundary must keep only (ego0, obs0) without negative-zero slice bug
    fake_info_1 = dict(info)
    fake_info_1["history_buffer_size"] = 1
    hbuf1, ego0_1 = _build_history_buffer_from_session(cpp, cap, fake_info_1, vp)
    assert len(hbuf1.ego_states) == len(hbuf1.observations) == 1
    assert hbuf1.ego_states[0].time_us == ego0_1.time_us


def test_gpu_pipeline_ring_and_batched_cross_city_guard_and_error_isolation(monkeypatch, tmp_path: Path):
    if not is_fast_enabled() or is_exact_math_mode() or get_interplan_cpp() is None:
        pytest.skip("Requires NUPLAN_FAST=1 algo_exact and compiled C++20 extension")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    monkeypatch.setenv("INTERPLAN_EXEC_MODE", "gpu_pipeline")
    monkeypatch.setenv("INTERPLAN_NATIVE_THREADS", "4")
    monkeypatch.setenv("INTERPLAN_BATCH_SIZE", "4")

    # 1. Distinct unbatched planners exercise pipelined multi-session ring
    runners_ring = [
        _make_custom_runner(
            maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_ring", _PicklableCustomPlanner()
        )
        for _ in range(4)
    ]
    for i, r in enumerate(runners_ring):
        r.simulation.scenario._log_name = f"ring_{i}"
    reps_ring = execute_runners(runners_ring, worker=Sequential(), num_gpus=0, num_cpus=4, exit_on_failure=True)
    assert len(reps_ring) == 4 and all(r.succeeded for r in reps_ring)

    # 2. Batched planner with exit_on_failure=False isolates short-trajectory step failure cleanly
    runners_err = [
        _make_custom_runner(
            maps_root,
            db_path,
            map_name,
            init_tok,
            t0_us,
            tmp_path / "m_berr",
            _PicklableCustomPlanner(batched=True, return_short_traj=(i == 0)),
        )
        for i in range(4)
    ]
    for i, r in enumerate(runners_err):
        r.simulation.scenario._log_name = f"berr_{i}"
    reps_err = execute_runners(runners_err, worker=Sequential(), num_gpus=0, num_cpus=4, exit_on_failure=False)
    by_log = {r.log_name: r for r in reps_err}
    assert by_log["berr_0"].succeeded is False
    assert all(by_log[f"berr_{i}"].succeeded for i in range(1, 4))


def test_ray_city_grouped_chunks_direct_execution(tmp_path: Path):
    from interplan._fast.custom_native_runner import (
        _build_ray_city_chunks,
        _ray_native_city_chunk_task,
    )

    if get_interplan_cpp() is None:
        pytest.skip("C++20 extension not available")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    runners = [
        _make_custom_runner(
            maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_ray", _PicklableCustomPlanner()
        )
        for _ in range(4)
    ]
    for i, r in enumerate(runners):
        r.simulation.scenario._log_name = f"ray_{i}"
    extracted = extract_custom_runner_batch_specs(
        runners,
        Simulation,
        pickle_buffer_compat=True,
        resolve_gpkg_fn=resolve_local_gpkg_path,
        extract_metrics_spec_fn=_extract_metrics_spec,
    )
    assert extracted is not None
    gpkgs, reqs, specs, _ = extracted
    chunks = _build_ray_city_chunks(runners, gpkgs, reqs, specs, num_workers=2, map_load_threads=1, exit_on_failure=True)
    assert len(chunks) == 2
    seen_indices: set[int] = set()
    for ch in chunks:
        rows = _ray_native_city_chunk_task(ch)
        for orig_idx, ok, err, elapsed_s, runtimes, blob in rows:
            assert ok is True and err is None
            assert elapsed_s >= 0.0 and len(runtimes) > 0
            assert blob is not None and len(blob) > 0
            seen_indices.add(orig_idx)
    assert seen_indices == {0, 1, 2, 3}


def test_cow_zygote_env_sync_unset_and_error_propagation(monkeypatch, tmp_path: Path):
    if not is_fast_enabled() or is_exact_math_mode() or get_interplan_cpp() is None:
        pytest.skip("Requires NUPLAN_FAST=1 algo_exact and compiled C++20 extension")

    maps_root, db_path, map_name, init_tok, t0_us, _rbs = _write_synthetic_gpkg_and_db(tmp_path)
    monkeypatch.setenv("INTERPLAN_EXEC_MODE", "cow_zygote")
    worker = SingleMachineParallelExecutor(use_process_pool=True, max_workers=2)
    try:
        # 1. Propagate new tracked env var to zygote children
        monkeypatch.setenv("INTERPLAN_GPU_SERVER_SOCK", "/dev/shm/test_sock_1")
        r1 = [
            _make_custom_runner(
                maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_e1",
                _EnvCheckPlanner("/dev/shm/test_sock_1"),
            )
            for _ in range(2)
        ]
        for i, r in enumerate(r1):
            r.simulation.scenario._log_name = f"e1_{i}"
        reps1 = execute_runners(r1, worker=worker, num_gpus=0, num_cpus=1, exit_on_failure=True)
        assert all(r.succeeded for r in reps1)

        # 2. Propagate DELETION of tracked env var in subsequent batch on same zygote!
        monkeypatch.delenv("INTERPLAN_GPU_SERVER_SOCK", raising=False)
        r2 = [
            _make_custom_runner(
                maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_e2",
                _EnvCheckPlanner(None),
            )
            for _ in range(2)
        ]
        for i, r in enumerate(r2):
            r.simulation.scenario._log_name = f"e2_{i}"
        reps2 = execute_runners(r2, worker=worker, num_gpus=0, num_cpus=1, exit_on_failure=True)
        assert all(r.succeeded for r in reps2)

        # 3. exit_on_failure=True MUST raise even when a sibling scenario succeeded!
        r3 = [
            _make_custom_runner(
                maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_e3",
                _PicklableCustomPlanner(fail_on_step=(1 if i == 1 else None)),
            )
            for i in range(2)
        ]
        for i, r in enumerate(r3):
            r.simulation.scenario._log_name = f"e3_{i}"
        with pytest.raises(RuntimeError, match="Intentional test failure"):
            execute_runners(r3, worker=worker, num_gpus=0, num_cpus=1, exit_on_failure=True)

        # 4. exit_on_failure=False returns both failed and succeeded reports
        r4 = [
            _make_custom_runner(
                maps_root, db_path, map_name, init_tok, t0_us, tmp_path / "m_e4",
                _PicklableCustomPlanner(fail_on_step=(1 if i == 0 else None)),
            )
            for i in range(2)
        ]
        for i, r in enumerate(r4):
            r.simulation.scenario._log_name = f"e4_{i}"
        reps4 = execute_runners(r4, worker=worker, num_gpus=0, num_cpus=1, exit_on_failure=False)
        by_log4 = {r.log_name: r for r in reps4}
        assert by_log4["e4_0"].succeeded is False
        assert "Intentional test failure" in (by_log4["e4_0"].error_message or "")
        assert by_log4["e4_1"].succeeded is True
    finally:
        monkeypatch.delenv("INTERPLAN_EXEC_MODE", raising=False)
        monkeypatch.delenv("INTERPLAN_GPU_SERVER_SOCK", raising=False)
        shutdown_cow_zygote_client()
