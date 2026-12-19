"""Tests for interPlanX hardware-adaptive conservative worker inheritance and overrides."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Tuple

import hydra
import numpy as np
import pytest
from nuplan._fast import hardware as nuplan_hw
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.script.builders.worker_pool_builder import build_worker
from nuplan.planning.simulation.runner.abstract_runner import AbstractRunner
from nuplan.planning.simulation.runner.executor import execute_runners
from nuplan.planning.simulation.runner.runner_report import RunnerReport
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.utils.multithreading.worker_pool import Task
from nuplan.planning.utils.multithreading.worker_sequential import Sequential
from omegaconf import OmegaConf

from interplan.planning.simulation.interplan_simulation import Simulation
from interplan.planning.utils import hardware as interplan_hw
from interplan.planning.utils.hardware import (
    BLAS_SINGLE_THREAD_ENV,
    DEFAULT_CITY_GROUPED_RAM_PER_WORKER_GIB,
    DEFAULT_MAX_AUTO_WORKERS,
    DEFAULT_MAX_CITY_CHUNK_SIZE,
    DEFAULT_MIN_RAM_HEADROOM_GIB,
    DEFAULT_PROCESS_RAM_PER_WORKER_GIB,
    HardwareProfile,
    allocate_city_workers,
    apply_single_thread_blas_env,
    city_grouped_chunks,
    compute_conservative_workers,
    detect_hardware_profile,
    extract_city_key,
    group_by_city,
    recommend_dataloader_workers,
    recommend_worker_plan,
    resolve_worker_plan_from_cfg,
    select_mp_start_method,
)
from interplan.planning.utils.math_mode import math_mode
from tests._fixtures import make_ego

_GIB = 1024**3

_INTERPLAN_SEARCHPATH = (
    "hydra.searchpath=["
    "pkg://interplan.planning.script.config.common,"
    "pkg://interplan.planning.script.config.simulation,"
    "pkg://interplan.planning.script.experiments,"
    "pkg://nuplan.planning.script.config.common,"
    "pkg://nuplan.planning.script.config.simulation,"
    "pkg://nuplan.planning.script.experiments"
    "]"
)


def _make_profile(
    *,
    logical_cpus: int,
    physical_cpus: int,
    available_ram_gib: float,
    host_total_ram_gib: float | None = None,
    cgroup_cpu_quota: float | None = None,
    cgroup_memory_limit_gib: float | None = None,
) -> HardwareProfile:
    eff = min(float(physical_cpus), cgroup_cpu_quota) if cgroup_cpu_quota is not None else float(physical_cpus)
    total_gib = host_total_ram_gib if host_total_ram_gib is not None else max(available_ram_gib, 1.0)
    return HardwareProfile(
        logical_cpus=logical_cpus,
        physical_cpus=physical_cpus,
        cgroup_cpu_quota=cgroup_cpu_quota,
        effective_physical_cpus=eff,
        host_total_ram_bytes=int(total_gib * _GIB),
        host_available_ram_bytes=int(available_ram_gib * _GIB),
        cgroup_memory_limit_bytes=int(cgroup_memory_limit_gib * _GIB) if cgroup_memory_limit_gib is not None else None,
        available_ram_bytes=int(available_ram_gib * _GIB),
    )


def _eval_interplan_goal_progress(args: Tuple[str, int]) -> Tuple[bool, float]:
    """Picklable interPlan Simulation.goal_reached evaluation for cross-backend parity."""
    mode, idx = args
    vp = get_pacifica_parameters()
    sim = object.__new__(Simulation)

    class _MinimalScenario:
        def __init__(self, offset: int) -> None:
            self.modified_expert_trajectory = [
                StateSE2(664000.0 + k * 4.5, 3997200.0 + 0.12 * math.sin(0.1 * k + offset), 0.0) for k in range(36)
            ]
            self._goal = StateSE2(664120.0 + 0.5 * (offset % 5), 3997200.1, 0.0)

        def get_mission_goal(self) -> StateSE2:
            return self._goal

    sim._scenario = _MinimalScenario(idx)  # type: ignore[assignment]
    sim._cached_expert_traj_ref = None
    sim._cached_expert_traj_sig = None
    sim._cached_expert_linestring = None
    sim._cached_expert_xy = None
    sim._cached_goal_progress = {}

    ego_x = 664112.0 + 1.5 * idx
    ego = make_ego(ego_x, 3997200.15, 0.0, 8.0, idx * 100_000, vp)
    with math_mode(mode):
        reached = bool(sim.goal_reached(ego))
        if sim._cached_goal_progress:
            prog = float(next(iter(sim._cached_goal_progress.values())))
        else:
            from shapely.geometry import LineString, Point

            expert_ls = LineString(sim._scenario.modified_expert_trajectory)
            prog = float(expert_ls.line_locate_point(Point(*sim._scenario.get_mission_goal())))
    return reached, prog


@dataclass
class _InterplanDummyScenario:
    scenario_name: str
    log_name: str
    _map_name: str


class _InterplanDummyPlanner:
    def name(self) -> str:
        return "idm_mobil_planner"


class _InterplanDummyRunner(AbstractRunner):
    def __init__(self, idx: int, city: str, mode: str) -> None:
        self._idx = idx
        self._mode = mode
        self._scenario = _InterplanDummyScenario(scenario_name=f"ip_{idx}", log_name=f"log_{city}", _map_name=city)
        self._planner = _InterplanDummyPlanner()

    @property
    def scenario(self) -> Any:
        return self._scenario

    @property
    def planner(self) -> Any:
        return self._planner

    def run(self) -> RunnerReport:
        reached, prog = _eval_interplan_goal_progress((self._mode, self._idx))
        return RunnerReport(
            succeeded=True,
            error_message=None,
            start_time=0.0,
            end_time=1.0,
            planner_report=None,
            scenario_name=f"{self._scenario.scenario_name}|{int(reached)}|{prog:.17g}",
            planner_name=self._planner.name(),
            log_name=self._scenario.log_name,
        )


def test_interplan_reexports_nuplan_hardware_without_duplication() -> None:
    """interplan.planning.utils.hardware must directly re-export nuplan._fast.hardware."""
    assert BLAS_SINGLE_THREAD_ENV is nuplan_hw.BLAS_SINGLE_THREAD_ENV
    assert DEFAULT_CITY_GROUPED_RAM_PER_WORKER_GIB == nuplan_hw.DEFAULT_CITY_GROUPED_RAM_PER_WORKER_GIB == 1.0
    assert DEFAULT_MAX_AUTO_WORKERS == nuplan_hw.DEFAULT_MAX_AUTO_WORKERS == 32
    assert DEFAULT_MAX_CITY_CHUNK_SIZE == nuplan_hw.DEFAULT_MAX_CITY_CHUNK_SIZE
    assert DEFAULT_MIN_RAM_HEADROOM_GIB == nuplan_hw.DEFAULT_MIN_RAM_HEADROOM_GIB == 2.0
    assert DEFAULT_PROCESS_RAM_PER_WORKER_GIB == nuplan_hw.DEFAULT_PROCESS_RAM_PER_WORKER_GIB == 1.5
    assert HardwareProfile is nuplan_hw.HardwareProfile
    assert allocate_city_workers is nuplan_hw.allocate_city_workers
    assert apply_single_thread_blas_env is nuplan_hw.apply_single_thread_blas_env
    assert city_grouped_chunks is nuplan_hw.city_grouped_chunks
    assert compute_conservative_workers is nuplan_hw.compute_conservative_workers
    assert detect_hardware_profile is nuplan_hw.detect_hardware_profile
    assert extract_city_key is nuplan_hw.extract_city_key
    assert group_by_city is nuplan_hw.group_by_city
    assert recommend_dataloader_workers is nuplan_hw.recommend_dataloader_workers
    assert recommend_worker_plan is nuplan_hw.recommend_worker_plan
    assert select_mp_start_method is nuplan_hw.select_mp_start_method
    assert "resolve_worker_plan_from_cfg" in interplan_hw.__all__


def test_interplan_hydra_benchmark_worker_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """default_interplan_benchmark inherits hardware-adaptive worker defaults and honors manual overrides."""
    laptop = _make_profile(logical_cpus=8, physical_cpus=4, available_ram_gib=8.0, host_total_ram_gib=8.0)
    server = _make_profile(logical_cpus=128, physical_cpus=64, available_ram_gib=480.0, host_total_ram_gib=512.0)
    cgroup_box = _make_profile(
        logical_cpus=64,
        physical_cpus=32,
        available_ram_gib=4.0,
        host_total_ram_gib=256.0,
        cgroup_cpu_quota=4.0,
        cgroup_memory_limit_gib=4.0,
    )
    monkeypatch.delenv("NUPLAN_MAX_WORKERS", raising=False)
    monkeypatch.setattr("nuplan._fast.hardware.detect_hardware_profile", lambda: laptop)

    with hydra.initialize_config_module(
        version_base=None, config_module="nuplan.planning.script.config.simulation"
    ):
        # 1. Default Ray worker config inherits conservative ceiling on laptop/server/cgroup
        cfg_ray = hydra.compose(
            config_name="default_simulation",
            overrides=[
                _INTERPLAN_SEARCHPATH,
                "+simulation=default_interplan_benchmark",
                "planner=idm_mobil_planner",
                "scenario_filter=interplan10",
                "experiment_name=test_hw_ray",
            ],
        )
        assert cfg_ray.worker.threads_per_node is None
        assert cfg_ray.scenario_builder.max_workers is None
        assert resolve_worker_plan_from_cfg(cfg_ray, profile=laptop).max_workers == 3
        assert resolve_worker_plan_from_cfg(cfg_ray, profile=server).max_workers == 32
        assert resolve_worker_plan_from_cfg(cfg_ray, profile=cgroup_box).max_workers == 1

        # 2. Manual Ray threads_per_node override always wins (including > DEFAULT_MAX_AUTO_WORKERS)
        cfg_ray_manual = hydra.compose(
            config_name="default_simulation",
            overrides=[
                _INTERPLAN_SEARCHPATH,
                "+simulation=default_interplan_benchmark",
                "planner=idm_mobil_planner",
                "scenario_filter=interplan10",
                "worker.threads_per_node=48",
                "scenario_builder.max_workers=6",
                "experiment_name=test_hw_ray_manual",
            ],
        )
        assert cfg_ray_manual.scenario_builder.max_workers == 6
        assert resolve_worker_plan_from_cfg(cfg_ray_manual, profile=laptop).max_workers == 48

        # 2b. Default single_machine_thread_pool honors NUPLAN_FAST=1 (adaptive process pool) vs NUPLAN_FAST=0 (upstream thread pool)
        cfg_default_sm = hydra.compose(
            config_name="default_simulation",
            overrides=[
                _INTERPLAN_SEARCHPATH,
                "+simulation=default_interplan_benchmark",
                "planner=idm_mobil_planner",
                "scenario_filter=interplan10",
                "worker=single_machine_thread_pool",
                "worker.mp_start_method=spawn",
                "experiment_name=test_hw_sm_default",
            ],
        )
        monkeypatch.setenv("NUPLAN_FAST", "1")
        plan_sm_fast = resolve_worker_plan_from_cfg(cfg_default_sm, profile=laptop)
        assert plan_sm_fast.max_workers == 3
        assert plan_sm_fast.use_process_pool is True
        assert plan_sm_fast.city_grouped is True

        monkeypatch.setenv("NUPLAN_FAST", "0")
        plan_sm_upstream = resolve_worker_plan_from_cfg(cfg_default_sm, profile=laptop)
        assert plan_sm_upstream.max_workers == 3
        assert plan_sm_upstream.use_process_pool is False
        assert plan_sm_upstream.city_grouped is False
        monkeypatch.setenv("NUPLAN_FAST", "1")

        # 3. SingleMachineParallelExecutor auto backend + auto workers builds cleanly via build_worker
        cfg_auto = hydra.compose(
            config_name="default_simulation",
            overrides=[
                _INTERPLAN_SEARCHPATH,
                "+simulation=default_interplan_benchmark",
                "planner=idm_mobil_planner",
                "scenario_filter=interplan10",
                "worker=single_machine_thread_pool",
                "worker.use_process_pool=auto",
                "worker.max_workers=auto",
                "worker.mp_start_method=spawn",
                "scenario_builder.max_workers=auto",
                "experiment_name=test_hw_auto",
            ],
        )
        assert cfg_auto.scenario_builder.max_workers == "auto"
        plan_auto = resolve_worker_plan_from_cfg(cfg_auto, profile=laptop)
        assert plan_auto.max_workers == 3
        assert plan_auto.use_process_pool is True
        worker_auto = build_worker(cfg_auto)
        try:
            assert isinstance(worker_auto, SingleMachineParallelExecutor)
            assert worker_auto.number_of_threads == 3
            assert worker_auto.use_process_pool is True
            assert worker_auto.city_grouped is True
        finally:
            worker_auto.shutdown()

        # 4. Manual SingleMachineParallelExecutor overrides always win
        cfg_manual = hydra.compose(
            config_name="default_simulation",
            overrides=[
                _INTERPLAN_SEARCHPATH,
                "+simulation=default_interplan_benchmark",
                "planner=idm_mobil_planner",
                "scenario_filter=interplan10",
                "worker=single_machine_thread_pool",
                "worker.use_process_pool=true",
                "worker.max_workers=2",
                "worker.city_grouped=false",
                "worker.mp_start_method=spawn",
                "experiment_name=test_hw_manual",
            ],
        )
        worker_manual = build_worker(cfg_manual)
        try:
            assert isinstance(worker_manual, SingleMachineParallelExecutor)
            assert worker_manual.number_of_threads == 2
            assert worker_manual.use_process_pool is True
            assert worker_manual.city_grouped is False
        finally:
            worker_manual.shutdown()

        # 5. Sequential worker resolves cleanly to 1 worker / no process pool
        cfg_seq = hydra.compose(
            config_name="default_simulation",
            overrides=[
                _INTERPLAN_SEARCHPATH,
                "+simulation=default_interplan_benchmark",
                "planner=idm_mobil_planner",
                "scenario_filter=interplan10",
                "worker=sequential",
                "experiment_name=test_hw_seq",
            ],
        )
        plan_seq = resolve_worker_plan_from_cfg(cfg_seq, profile=server)
        assert plan_seq.max_workers == 1
        assert plan_seq.use_process_pool is False


@pytest.mark.parametrize("mode", ["algo_exact", "math_exact"])
def test_interplan_zero_diff_numerical_parity_across_workers(mode: str) -> None:
    """interPlan Simulation.goal_reached produces 0.0 diff across Sequential, ThreadPool, and city-grouped ProcessPool."""
    cities = ["us-nv-las-vegas-strip", "us-ma-boston", "us-pa-pittsburgh-hazelwood", "sg-one-north"]
    items = [(mode, i) for i in range(12)]

    seq = Sequential()
    tpool = SingleMachineParallelExecutor(use_process_pool=False, max_workers=2)
    ppool = SingleMachineParallelExecutor(
        use_process_pool=True, max_workers=2, mp_start_method="spawn", city_grouped=True
    )
    try:
        ref = seq.map(Task(fn=_eval_interplan_goal_progress), items)
        thr = tpool.map(Task(fn=_eval_interplan_goal_progress), items)
        prc = ppool.map(Task(fn=_eval_interplan_goal_progress), items)

        for r, t, p in zip(ref, thr, prc):
            assert t[0] == r[0]
            assert p[0] == r[0]
            np.testing.assert_array_equal(np.array([t[1]], dtype=np.float64), np.array([r[1]], dtype=np.float64))
            np.testing.assert_array_equal(np.array([p[1]], dtype=np.float64), np.array([r[1]], dtype=np.float64))

        runners = [_InterplanDummyRunner(i, cities[i % 4], mode) for i in range(12)]
        seq_reports = execute_runners(runners, seq, num_gpus=0, num_cpus=1, exit_on_failure=True)
        cg_reports = execute_runners(runners, ppool, num_gpus=0, num_cpus=1, exit_on_failure=True)
        assert [r.scenario_name for r in cg_reports] == [r.scenario_name for r in seq_reports]
        assert [r.log_name for r in cg_reports] == [r.log_name for r in seq_reports]
    finally:
        tpool.shutdown()
        ppool.shutdown()


def test_interplan_six_tier_matrix_and_null_use_process_pool_dual_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify interPlanX inherits calibrated 6-tier ceilings, cap=32 bypass, and NUPLAN_FAST=0/1 defaults."""
    monkeypatch.delenv("NUPLAN_MAX_WORKERS", raising=False)
    null_cfg = {
        "worker": {
            "_target_": "nuplan.planning.utils.multithreading.worker_parallel.SingleMachineParallelExecutor",
            "use_process_pool": None,
        }
    }
    tiers = [
        (16, 8, 12.0, 16.0, 6),
        (32, 16, 26.0, 32.0, 12),
        (32, 16, 56.0, 64.0, 12),
        (72, 36, 220.0, 256.0, 27),
        (144, 72, 450.0, 512.0, 32),
        (256, 128, 900.0, 1024.0, 32),
    ]
    monkeypatch.setenv("NUPLAN_FAST", "1")
    for logical, physical, avail_gib, total_gib, expected in tiers:
        prof = _make_profile(
            logical_cpus=logical,
            physical_cpus=physical,
            available_ram_gib=avail_gib,
            host_total_ram_gib=total_gib,
        )
        plan_fast = resolve_worker_plan_from_cfg(null_cfg, profile=prof)
        assert plan_fast.max_workers == expected
        assert plan_fast.use_process_pool is True
        assert plan_fast.city_grouped is True

    # Under NUPLAN_FAST=0, explicit use_process_pool=None defaults strictly to upstream ThreadPoolExecutor (False)
    monkeypatch.setenv("NUPLAN_FAST", "0")
    prof_16c = _make_profile(logical_cpus=32, physical_cpus=16, available_ram_gib=26.0, host_total_ram_gib=32.0)
    plan_upstream = resolve_worker_plan_from_cfg(null_cfg, profile=prof_16c)
    assert plan_upstream.max_workers == 12
    assert plan_upstream.use_process_pool is False
    assert plan_upstream.city_grouped is False

    # Explicit manual use_process_pool=False always wins even under NUPLAN_FAST=1
    monkeypatch.setenv("NUPLAN_FAST", "1")
    explicit_false_cfg = {
        "worker": {
            "_target_": "nuplan.planning.utils.multithreading.worker_parallel.SingleMachineParallelExecutor",
            "use_process_pool": False,
        }
    }
    plan_explicit_false = resolve_worker_plan_from_cfg(explicit_false_cfg, profile=prof_16c)
    assert plan_explicit_false.use_process_pool is False
    assert plan_explicit_false.city_grouped is False

    # Skewed city split inherited cleanly through interplan.planning.utils.hardware
    skewed_items = (
        [{"map_name": "us-nv-las-vegas-strip"}] * 186
        + [{"map_name": "us-pa-pittsburgh-hazelwood"}] * 44
        + [{"map_name": "sg-one-north"}] * 29
        + [{"map_name": "us-ma-boston"}] * 13
    )
    for w in (4, 8):
        chunks = city_grouped_chunks(skewed_items, max_workers=w)
        assert all(1 <= len(ch) <= DEFAULT_MAX_CITY_CHUNK_SIZE for ch in chunks)
        assert all(len({extract_city_key(item) for _, item in ch}) == 1 for ch in chunks)


@pytest.mark.parametrize("nuplan_fast", ["1", "0"])
def test_resolve_worker_plan_use_process_pool_matches_single_machine_executor(
    monkeypatch: pytest.MonkeyPatch,
    nuplan_fast: str,
) -> None:
    """resolve_worker_plan_from_cfg matches build_worker/SingleMachineParallelExecutor for omitted/None/True/False/'auto'."""
    monkeypatch.delenv("NUPLAN_MAX_WORKERS", raising=False)
    monkeypatch.setenv("NUPLAN_FAST", nuplan_fast)
    laptop = _make_profile(logical_cpus=8, physical_cpus=4, available_ram_gib=8.0, host_total_ram_gib=8.0)
    monkeypatch.setattr("nuplan._fast.hardware.detect_hardware_profile", lambda: laptop)

    is_fast = nuplan_fast == "1"
    cases: list[tuple[str, dict[str, Any], bool]] = [
        ("omitted", {}, False),
        ("explicit_none", {"use_process_pool": None}, is_fast),
        ("explicit_true", {"use_process_pool": True}, True),
        ("explicit_false", {"use_process_pool": False}, False),
        ("explicit_auto", {"use_process_pool": "auto"}, True),
    ]

    for label, extra, expected_proc in cases:
        raw_cfg = {
            "worker": {
                "_target_": "nuplan.planning.utils.multithreading.worker_parallel.SingleMachineParallelExecutor",
                "mp_start_method": "spawn",
                **extra,
            }
        }
        dc_cfg = OmegaConf.create(raw_cfg)
        plan_dict = resolve_worker_plan_from_cfg(raw_cfg, profile=laptop)
        plan_dc = resolve_worker_plan_from_cfg(dc_cfg, profile=laptop)
        worker = build_worker(dc_cfg)
        try:
            assert isinstance(worker, SingleMachineParallelExecutor)
            assert plan_dict.use_process_pool is expected_proc, (nuplan_fast, label)
            assert plan_dc.use_process_pool is expected_proc, (nuplan_fast, label)
            assert worker.use_process_pool is expected_proc, (nuplan_fast, label)
            assert plan_dict.city_grouped is worker.city_grouped, (nuplan_fast, label)
            assert plan_dc.city_grouped is worker.city_grouped, (nuplan_fast, label)
            assert plan_dict.max_workers == worker.number_of_threads == 3, (nuplan_fast, label)
            assert plan_dc.max_workers == worker.number_of_threads == 3, (nuplan_fast, label)
        finally:
            worker.shutdown()
