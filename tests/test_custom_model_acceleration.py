"""Unit, parity, error-handling, and dependency hygiene tests for interPlanX Wave C custom-model acceleration."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any, List

import numpy as np
import pytest
import tomllib
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner,
    PlannerInitialization,
    PlannerInput,
)
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from interplan._fast._cow_zygote import CowZygoteClient
from interplan._fast.custom_native_runner import (
    _PY_OBS_TYPES,
    _planner_may_use_map,
    extract_custom_runner_batch_specs,
)
from interplan._fast.native_runner import (
    _extract_metrics_spec,
    get_interplan_cpp,
    resolve_local_gpkg_path,
)
from interplan.planning.simulation.interplan_simulation import Simulation
from tests.test_r15_native_eval import _make_synthetic_runner, _write_synthetic_gpkg_and_db


class _MapFreeCustomPlanner(AbstractPlanner):
    def initialize(self, initialization: PlannerInitialization) -> None:
        self._route = initialization.route_roadblock_ids

    def name(self) -> str:
        return "MapFreeCustomPlanner"

    def observation_type(self) -> type:
        return DetectionsTracks

    def compute_planner_trajectory(self, current_input: PlannerInput) -> InterpolatedTrajectory:
        ego = current_input.history.ego_states[-1]
        return InterpolatedTrajectory([ego, ego])


class _MapUsingCustomPlanner(AbstractPlanner):
    def initialize(self, initialization: PlannerInitialization) -> None:
        self._map_api = initialization.map_api

    def name(self) -> str:
        return "MapUsingCustomPlanner"

    def observation_type(self) -> type:
        return DetectionsTracks

    def compute_planner_trajectory(self, current_input: PlannerInput) -> InterpolatedTrajectory:
        ego = current_input.history.ego_states[-1]
        return InterpolatedTrajectory([ego, ego])


class _FakeMLPlannerWrapper(_MapFreeCustomPlanner):
    def __init__(self) -> None:
        self._model_loader = object()


class _FakeRunner:
    def __init__(self, planner: Any) -> None:
        self.planner = planner


def test_session_export_obs_frames_raw_and_single_boxes_parity(tmp_path: Path) -> None:
    cpp = get_interplan_cpp()
    if cpp is None:
        pytest.skip("_fast_interplan_cpp unavailable")

    maps_root, db_path, map_name, init_tok, init_ts, _route_ids = _write_synthetic_gpkg_and_db(
        tmp_path, n_frames=20
    )
    base_runner = _make_synthetic_runner(
        maps_root=maps_root,
        db_path=db_path,
        map_name=map_name,
        init_tok=init_tok,
        t0_us=init_ts,
        metric_dir=tmp_path / "metrics",
    )
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner

    runner = SimulationRunner(base_runner.simulation, _MapFreeCustomPlanner())
    extracted = extract_custom_runner_batch_specs(
        [runner],
        Simulation,
        pickle_buffer_compat=False,
        resolve_gpkg_fn=resolve_local_gpkg_path,
        extract_metrics_spec_fn=_extract_metrics_spec,
    )
    assert extracted is not None
    gpkg_paths, base_db_reqs, specs, _ = extracted
    cap, info = cpp.create_sim_session(gpkg_paths[0], base_db_reqs[0], specs[0], True, 1)

    n_past = int(info["n_past_obs"])
    frame_specs: List[tuple[int, int]] = [(0, fi) for fi in range(n_past)] + [(1, 0)]
    total_m, b_off, b_ot, b_tlo, b_thi, b_box = cpp.session_export_obs_frames_raw(cap, frame_specs)

    offsets = np.frombuffer(b_off, dtype=np.int32)
    otypes = np.frombuffer(b_ot, dtype=np.uint8)
    tlo = np.frombuffer(b_tlo, dtype=np.uint64)
    thi = np.frombuffer(b_thi, dtype=np.uint64)
    boxes = (
        np.frombuffer(b_box, dtype=np.float64).reshape(int(total_m), 7)
        if total_m > 0
        else np.empty((0, 7), dtype=np.float64)
    )
    assert len(offsets) == len(frame_specs) + 1
    assert int(offsets[-1]) == int(total_m)

    type_to_code = {
        TrackedObjectType.VEHICLE: 0,
        TrackedObjectType.PEDESTRIAN: 1,
        TrackedObjectType.BICYCLE: 2,
        TrackedObjectType.TRAFFIC_CONE: 3,
        TrackedObjectType.BARRIER: 4,
        TrackedObjectType.CZONE_SIGN: 5,
        TrackedObjectType.GENERIC_OBJECT: 6,
    }

    # Verify exact parity vs session_materialize_obs on EVERY frame and EVERY object!
    tok_to_pair: dict[str, tuple[int, int]] = {}
    for fi, (fk, fidx) in enumerate(frame_specs):
        to = cpp.session_materialize_obs(cap, fk, fidx, _PY_OBS_TYPES)
        objs = to.tracked_objects
        s0, s1 = int(offsets[fi]), int(offsets[fi + 1])
        assert (s1 - s0) == len(objs)

        n_single, b_single = cpp.session_export_single_obs_boxes_raw(cap, fk, fidx)
        assert int(n_single) == len(objs)
        s_boxes = (
            np.frombuffer(b_single, dtype=np.float64).reshape(int(n_single), 5)
            if n_single > 0
            else np.empty((0, 5), dtype=np.float64)
        )

        for k, ob in enumerate(objs):
            pos = s0 + k
            assert int(otypes[pos]) == type_to_code[ob.tracked_object_type]
            pair = (int(thi[pos]), int(tlo[pos]))
            prev = tok_to_pair.get(ob.track_token)
            if prev is None:
                tok_to_pair[ob.track_token] = pair
            else:
                assert prev == pair
            np.testing.assert_allclose(
                boxes[pos],
                [
                    ob.center.x,
                    ob.center.y,
                    ob.center.heading,
                    ob.velocity.x,
                    ob.velocity.y,
                    ob.box.width,
                    ob.box.length,
                ],
                atol=1e-12,
            )
            np.testing.assert_allclose(
                s_boxes[k],
                [ob.center.x, ob.center.y, ob.center.heading, ob.box.width, ob.box.length],
                atol=1e-12,
            )

    # Verify read-only np.frombuffer arrays pass directly into nuplan's C++20 extract_agents_features_raw_c!
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp_raw

    np_cpp = get_fast_sim_cpp_raw()
    if np_cpp is not None and len(frame_specs) >= 3:
        n_f = len(frame_specs)
        ego_f64 = np.zeros((n_f, 7), dtype=np.float64)
        ego_f64[:, 0] = 664010.0 + np.arange(n_f) * 1.0
        ego_f64[:, 1] = 3997200.0
        ts_us = np.arange(n_f, dtype=np.int64) * 100_000 + 1_000_000
        ego_out, ag_list = np_cpp.extract_agents_features_raw_c(
            ego_f64, ts_us, offsets, otypes, tlo, thi, boxes, [0], False, False
        )
        assert ego_out.shape == (n_f, 3)
        assert ag_list[0].shape[0] == n_f and ag_list[0].shape[2] == 8


def test_cow_zygote_reports_real_error_instead_of_broken_pipe(tmp_path: Path) -> None:
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")

    bad_main = tmp_path / "failing_main.py"
    bad_main.write_text("raise ValueError('intentional_main_import_failure_xyz')\n", encoding="utf-8")

    client = CowZygoteClient()
    try:
        vp = get_pacifica_parameters()
        req = {
            "gpkg_paths": [],
            "base_db_reqs": [],
            "cpp_threads": 1,
            "vp_table": [(vp, 1.461, 5.176, 2.297, 1.777)],
            "planner_table": [pickle.dumps(_MapFreeCustomPlanner(), protocol=pickle.HIGHEST_PROTOCOL)],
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
        assert "intentional_main_import_failure_xyz" in msg
        assert "BrokenPipeError" not in msg
    finally:
        client.close()


class _MapHelper:
    def lookup(self, initialization: PlannerInitialization) -> Any:
        return initialization.map_api.get_proximal_map_objects(initialization.mission_goal.point, 10.0, [])


class _HelperDelegatingPlanner(_MapFreeCustomPlanner):
    def __init__(self) -> None:
        self._helper = _MapHelper()


def test_planner_may_use_map_heuristic_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INTERPLAN_PRELOAD_NUPLAN_MAP", raising=False)
    assert _planner_may_use_map([_FakeRunner(_MapFreeCustomPlanner())]) is False  # type: ignore[list-item]
    assert _planner_may_use_map([_FakeRunner(_MapUsingCustomPlanner())]) is True  # type: ignore[list-item]
    assert _planner_may_use_map([_FakeRunner(_FakeMLPlannerWrapper())]) is True  # type: ignore[list-item]
    assert _planner_may_use_map([_FakeRunner(_HelperDelegatingPlanner())]) is True  # type: ignore[list-item]

    monkeypatch.setenv("INTERPLAN_PRELOAD_NUPLAN_MAP", "1")
    assert _planner_may_use_map([_FakeRunner(_MapFreeCustomPlanner())]) is True  # type: ignore[list-item]

    monkeypatch.setenv("INTERPLAN_PRELOAD_NUPLAN_MAP", "0")
    assert _planner_may_use_map([_FakeRunner(_MapUsingCustomPlanner())]) is False  # type: ignore[list-item]


def test_cow_zygote_nonfile_main_and_script_switch_cleanup(tmp_path: Path) -> None:
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")

    script_a = tmp_path / "script_a.py"
    script_a.write_text("STALE_SYM_A = 123\n", encoding="utf-8")
    script_b = tmp_path / "script_b.py"
    script_b.write_text(
        "import sys\n"
        "if 'STALE_SYM_A' in sys.modules['__main__'].__dict__:\n"
        "    raise AssertionError('stale __main__ symbol leaked across script switch')\n"
        "FRESH_SYM_B = 456\n",
        encoding="utf-8",
    )

    client = CowZygoteClient()
    try:
        vp = get_pacifica_parameters()
        base_req = {
            "gpkg_paths": [],
            "base_db_reqs": [],
            "cpp_threads": 1,
            "vp_table": [(vp, 1.461, 5.176, 2.297, 1.777)],
            "planner_table": [pickle.dumps(_MapFreeCustomPlanner(), protocol=pickle.HIGHEST_PROTOCOL)],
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
        # 1. Non-file planner_main_file ("<stdin>") must be safely ignored (no FileNotFoundError)
        r0 = client.execute_batch({**base_req, "planner_main_file": "<stdin>"})
        assert r0[0] == "ok" and r0[2] == []
        # 2. Load script_a then switch to script_b -> script_b asserts STALE_SYM_A was cleaned
        r1 = client.execute_batch({**base_req, "planner_main_file": str(script_a)})
        assert r1[0] == "ok" and r1[2] == []
        r2 = client.execute_batch({**base_req, "planner_main_file": str(script_b)})
        assert r2[0] == "ok" and r2[2] == []
    finally:
        client.close()


def test_native_map_disable_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from interplan._fast._forkserver_worker import _get_worker_imports

    maps_root, _db_path, map_name, _init_tok, _init_ts, _route_ids = _write_synthetic_gpkg_and_db(
        tmp_path, n_frames=5
    )
    gpkg_path = resolve_local_gpkg_path(str(maps_root), "1.0", map_name)
    assert gpkg_path is not None

    monkeypatch.setenv("NUPLAN_FAST_NATIVE_MAP", "0")
    proxy_cls = _get_worker_imports()["LazyMapProxy"]
    proxy = proxy_cls(str(maps_root), "1.0", map_name, gpkg_path)
    real = proxy._ensure_real()
    assert type(real).__name__ == "NuPlanMap"


def test_interplan_no_pytorch_or_hf_dependencies() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_name = str(pyproject.get("project", {}).get("name", "")).lower()
    core_deps = [d.lower() for d in pyproject.get("project", {}).get("dependencies", [])]
    lock_data = tomllib.loads((repo_root / "uv.lock").read_text(encoding="utf-8"))
    ip_pkgs = [p for p in lock_data.get("package", []) if str(p.get("name", "")).lower() == pkg_name]
    assert len(ip_pkgs) == 1
    lock_core_deps = {str(d.get("name", "")).lower() for d in ip_pkgs[0].get("dependencies", [])}
    forbidden = ("torch", "torchvision", "transformers", "timm", "accelerate", "diffusers", "huggingface-hub")
    for pkg in forbidden:
        assert not any(
            d == pkg or d.startswith(f"{pkg}>") or d.startswith(f"{pkg}=") or d.startswith(f"{pkg}<") or d.startswith(f"{pkg}[")
            for d in core_deps
        ), f"Unexpected core dependency {pkg} in pyproject.toml"
        assert pkg not in lock_core_deps, f"Unexpected core dependency {pkg} in uv.lock"


def test_r2_cow_zygote_prewarm_and_overlapped_map_preload(tmp_path: Path) -> None:
    """Verify non-blocking CoW zygote prewarm + overlapped C++20 map load + pre-fork shared_planner CoW."""
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")

    maps_root, db_path, map_name, init_tok, init_ts, _route_ids = _write_synthetic_gpkg_and_db(
        tmp_path, n_frames=10
    )
    gpkg_path = resolve_local_gpkg_path(str(maps_root), "1.0", map_name)
    assert gpkg_path is not None

    client = CowZygoteClient()
    try:
        client.prewarm(
            {
                "sys_path": [p for p in sys.path if p],
                "env_updates": {},
                "preload_torch": False,
                "preload_modules": ["interplan._fast.hardware_autotune"],
                "gpkg_paths": [gpkg_path],
                "preload_nuplan_map": True,
                "cpp_threads": 2,
                "affinity": None,
            }
        )
        assert client._prewarm_pending is True
        vp = get_pacifica_parameters()
        req = {
            "gpkg_paths": [gpkg_path],
            "base_db_reqs": [],
            "cpp_threads": 2,
            "vp_table": [(vp, 1.461, 5.176, 2.297, 1.777)],
            "planner_table": [pickle.dumps(_MapFreeCustomPlanner(), protocol=pickle.HIGHEST_PROTOCOL)],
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
            "preload_modules": ["interplan._fast.hardware_autotune"],
            "affinity": None,
        }
        status, load_ms, rows = client.execute_batch(req)
        assert status == "ok" and rows == [] and load_ms >= 0.0
        assert client._prewarm_pending is False
    finally:
        client.close()


def test_r2_cow_worker_scaling_honors_manual_overrides_and_fork_safety(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify conservative CoW worker scaling never overrides manual caps or violates fork safety."""
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
    from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor

    from interplan._fast.hardware_autotune import (
        _compute_conservative_cow_workers,
        resolve_custom_execution_plan,
    )

    maps_root, db_path, map_name, init_tok, init_ts, _route_ids = _write_synthetic_gpkg_and_db(
        tmp_path, n_frames=10
    )
    base_runner = _make_synthetic_runner(
        maps_root=maps_root,
        db_path=db_path,
        map_name=map_name,
        init_tok=init_tok,
        t0_us=init_ts,
        metric_dir=tmp_path / "m_cow",
    )
    runners = [SimulationRunner(base_runner.simulation, _MapFreeCustomPlanner()) for _ in range(64)]

    # Multithreaded parent -> cow_zygote, never fork_cow!
    monkeypatch.setattr("interplan._fast.hardware_autotune.os_thread_count", lambda: 4)
    w_manual = SingleMachineParallelExecutor(use_process_pool=True, max_workers=6)
    p_manual = resolve_custom_execution_plan(runners, worker=w_manual)
    assert p_manual.backend == "cow_zygote"
    assert p_manual.num_workers == 6 and p_manual.manual_override is True

    w_auto = SingleMachineParallelExecutor(use_process_pool=True)
    p_auto = resolve_custom_execution_plan(runners, worker=w_auto)
    assert p_auto.backend == "cow_zygote"
    expected = max(min(w_auto.worker_plan.max_workers, len(runners)), _compute_conservative_cow_workers(len(runners), None))
    assert p_auto.num_workers == expected
    assert 1 <= p_auto.num_workers <= 48


def test_r3_cow_zygote_close_during_prewarm_fork_isolation_and_multi_prewarm(tmp_path: Path) -> None:
    """Verify quiet close during active prewarm (0 stderr tracebacks), post-fork child isolation, and queued prewarms."""
    if sys.platform != "linux":
        pytest.skip("CoW zygote is Linux-only")
    import os
    import subprocess
    import time

    # 1. Close during active prewarm in a subprocess must NOT emit BrokenPipeError tracebacks to stderr
    script = (
        "import sys, time\n"
        "from interplan._fast._cow_zygote import CowZygoteClient\n"
        "c = CowZygoteClient()\n"
        "c.prewarm({'sys_path': [p for p in sys.path if p], 'env_updates': {}, 'preload_torch': False, "
        "'preload_modules': ['nuplan.common.maps.nuplan_map.nuplan_map'], 'gpkg_paths': [], "
        "'preload_nuplan_map': False, 'cpp_threads': 1, 'affinity': None})\n"
        "time.sleep(0.03)\n"
        "c.close()\n"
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
    assert proc.returncode == 0
    assert "BrokenPipeError" not in proc.stderr and "Traceback" not in proc.stderr, proc.stderr
    assert elapsed < 3.0

    # 2. Forked child calling prewarm() / close() must detach cleanly without signaling parent's live zygote
    client = CowZygoteClient()
    try:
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
        client.prewarm(pw_req)
        # Queue a second prewarm before draining
        client.prewarm({**pw_req, "preload_modules": ["interplan._fast.hardware_autotune"]})
        assert client._pending_prewarms == 2
        parent_zpid = client._proc.pid  # type: ignore[union-attr]

        pid = os.fork()
        if pid == 0:
            # Child must reset ownership and start its own zygote (never touching parent_zpid!)
            client.prewarm(pw_req)
            ok_child = (
                client._owner_pid == os.getpid()
                and client._proc is not None
                and client._proc.pid != parent_zpid
                and client._pending_prewarms == 1
            )
            client.close()
            os._exit(0 if ok_child else 2)
        _, wstatus = os.waitpid(pid, 0)
        assert os.WIFEXITED(wstatus) and os.WEXITSTATUS(wstatus) == 0
        # Parent's zygote must still be alive and execute_batch must drain both queued prewarms cleanly!
        assert client._proc is not None and client._proc.poll() is None and client._proc.pid == parent_zpid
        vp = get_pacifica_parameters()
        req = {
            "gpkg_paths": [],
            "base_db_reqs": [],
            "cpp_threads": 1,
            "vp_table": [(vp, 1.461, 5.176, 2.297, 1.777)],
            "planner_table": [pickle.dumps(_MapFreeCustomPlanner(), protocol=pickle.HIGHEST_PROTOCOL)],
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
        status, _load_ms, rows = client.execute_batch(req)
        assert status == "ok" and rows == [] and client._pending_prewarms == 0
    finally:
        client.close()
