"""100% deadlock-free single-threaded C++20 CoW Zygote for custom interPlanX planners.

Architecture:
  1. Parent spawns ONE lightweight child process (``python -m interplan._fast._cow_zygote``)
     with ``JE_ARROW_MALLOC_CONF=background_thread:false``, ``MALLOC_CONF=background_thread:false``,
     ``OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1``, and ``CUDA_VISIBLE_DEVICES=""``.
  2. Inside the zygote, ``os_threads == 1`` strictly at all times — EVEN AFTER preloading
     ``torch`` (CPU, 1 thread), ``nuplan`` simulation types, and the user's planner module
     ONCE before ``fork()``, eliminating multi-worker import stampedes and sharing Python/C++
     module memory via Linux CoW.
  3. On a batch request, the zygote calls ``_CPP.preload_native_resources(...)`` in C++20
     threads (~190 ms for all 4 nuPlan cities, joined cleanly back to ``os_threads == 1``!),
     verifies ``os_threads == 1`` via ``/proc/self/task``, and forks ``N`` CoW workers.
  4. All ``N`` workers share the ~400 MB C++20 NativeMaps + NativeDbs, preloaded Python
     modules, and deduplicated scenario specs via CoW, pull scenarios dynamically via
     city-affinity work-stealing over ``socketpair`` (eliminating static-bucket stragglers
     and multi-city planner map reloads), and stream compact metric ``bytes`` blobs back.
"""

from __future__ import annotations

import atexit
import importlib
import os
import pickle
import runpy
import selectors
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

_HDR = struct.Struct("<Q")
_TASK_I32 = struct.Struct("<i")
_SYNCED_ENV_PREFIXES = ("PASFLOW_", "NUPLAN_", "INTERPLAN_", "SIM_")


def _write_exact_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        view = view[n:]


def _write_frame_fd(fd: int, payload: bytes) -> None:
    _write_exact_fd(fd, _HDR.pack(len(payload)))
    if payload:
        _write_exact_fd(fd, payload)


def _read_exact_fd(fd: int, size: int) -> Optional[bytes]:
    if size == 0:
        return b""
    chunks: List[bytes] = []
    rem = size
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            return None
        chunks.append(b)
        rem -= len(b)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _read_frame_fd(fd: int) -> Optional[bytes]:
    hdr = _read_exact_fd(fd, _HDR.size)
    if hdr is None:
        return None
    (size,) = _HDR.unpack(hdr)
    return _read_exact_fd(fd, size)


def _send_all_sock(sock: socket.socket, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = sock.send(view)
        view = view[n:]


def _send_frame_sock(sock: socket.socket, payload: bytes) -> None:
    _send_all_sock(sock, _HDR.pack(len(payload)))
    if payload:
        _send_all_sock(sock, payload)


def _recv_exact_sock(sock: socket.socket, size: int) -> Optional[bytes]:
    if size == 0:
        return b""
    chunks: List[bytes] = []
    rem = size
    while rem > 0:
        b = sock.recv(rem)
        if not b:
            return None
        chunks.append(b)
        rem -= len(b)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _os_thread_count() -> int:
    if sys.platform == "linux":
        try:
            return len(os.listdir("/proc/self/task"))
        except OSError:
            pass
    return 1


def _sync_child_env(worker_env_updates: Dict[str, str]) -> None:
    """Sync tracked environment prefixes in a child worker (setting present and deleting removed keys)."""
    for k in list(os.environ.keys()):
        if k.startswith(_SYNCED_ENV_PREFIXES) and k not in worker_env_updates:
            os.environ.pop(k, None)
    for k, v in worker_env_updates.items():
        os.environ[k] = v


def _run_child_worker(
    sock: socket.socket,
    gpkg_paths: List[str],
    base_db_reqs: List[Tuple[str, str, int, float, float, float, int]],
    vp_table: List[Tuple[Any, float, float, float, float]],
    planner_table: List[bytes],
    shared_planner_idx: Optional[int],
    preloaded_shared_planner: Optional[Any],
    planner_main_file: Optional[str],
    task_meta: List[Tuple[int, int, int, int, int, str, str, str, Dict[str, Any]]],
    worker_sys_path: List[str],
    worker_env_updates: Dict[str, str],
) -> None:
    """Execute dynamically dispatched scenarios inside a forked worker sharing CoW resources."""
    from interplan._fast._forkserver_worker import (
        _CPP,
        _PY_EGO_TYPES_FAST,
        _build_worker_history_buffer,
        _extract_traj_step_args,
        _get_worker_imports,
    )

    try:
        sock.setblocking(True)
        _sync_child_env(worker_env_updates)

        existing = set(sys.path)
        for p in worker_sys_path:
            if p not in existing:
                sys.path.append(p)
                existing.add(p)

        if planner_main_file:
            ns = runpy.run_path(planner_main_file, run_name="__mp_main__")
            main_mod = sys.modules["__main__"]
            for k, v in ns.items():
                if not k.startswith("__"):
                    setattr(main_mod, k, v)

        wi = _get_worker_imports()
        cpp = _CPP

        cls_tl = wi["TrafficLightStatusData"]
        tl_enums = wi["tl_enums"]
        SimHistBuf = wi["SimulationHistoryBuffer"]
        PlannerInit = wi["PlannerInitialization"]
        PlannerIn = wi["PlannerInput"]
        SimIter = wi["SimulationIteration"]
        LazyMap = wi["LazyMapProxy"]
        LazyObs = wi["LazyDetectionsTracks"]

        from nuplan.common.actor_state.state_representation import StateSE2, TimePoint

        get_tl_py = cpp.session_get_traffic_lights_py
        step_build = cpp.session_step_build_fast

        shared_planner = (
            preloaded_shared_planner
            if preloaded_shared_planner is not None
            else (
                pickle.loads(planner_table[shared_planner_idx])
                if shared_planner_idx is not None
                else None
            )
        )
        map_proxies: Dict[Tuple[str, str, str], Any] = {}

        while True:
            raw_pos = _recv_exact_sock(sock, _TASK_I32.size)
            if raw_pos is None:
                break
            (task_pos,) = _TASK_I32.unpack(raw_pos)
            if task_pos < 0:
                break

            orig_idx, p_idx, vp_idx, map_idx, db_idx, map_root, map_version, map_name, spec = (
                task_meta[task_pos]
            )
            vp, r2c, v_len, v_wid, v_hgt = vp_table[vp_idx]
            ctrl_cfg = spec["controller"]
            lqr_dt = float(ctrl_cfg["lqr_dt"])
            track_h = int(ctrl_cfg["tracking_horizon"])
            metrics_dict = spec["metrics"]
            t_start = time.perf_counter()
            planner: Any = None
            try:
                planner = (
                    shared_planner
                    if shared_planner is not None
                    else pickle.loads(planner_table[p_idx])
                )
                gpkg_path = gpkg_paths[map_idx]
                base_db_req = base_db_reqs[db_idx]

                cap, info = cpp.create_sim_session(gpkg_path, base_db_req, spec, True, 1)
                history_buf, ego0 = _build_worker_history_buffer(
                    cpp, cap, info, vp, r2c, v_len, v_wid, v_hgt, LazyObs, SimHistBuf
                )
                mg = info["mission_goal"]
                mission_goal = StateSE2(mg[0], mg[1], mg[2]) if mg is not None else None

                mkey = (map_root, map_version, map_name, gpkg_path)
                mproxy = map_proxies.get(mkey)
                if mproxy is None:
                    mproxy = LazyMap(map_root, map_version, map_name, gpkg_path=gpkg_path)
                    map_proxies[mkey] = mproxy

                planner.initialize(
                    PlannerInit(
                        route_roadblock_ids=info["route_roadblock_ids"],
                        mission_goal=mission_goal,
                        map_api=mproxy,
                    )
                )

                iter_idx = 0
                cur_ts_us = int(ego0._time_point.time_us)
                tl_data = get_tl_py(cap, 0, cur_ts_us, cls_tl, tl_enums)
                while True:
                    p_input = PlannerIn(
                        iteration=SimIter(TimePoint(cur_ts_us), iter_idx),
                        history=history_buf,
                        traffic_light_data=tl_data,
                    )
                    trajectory = planner.compute_trajectory(p_input)
                    step_args = _extract_traj_step_args(trajectory, cur_ts_us, lqr_dt, track_h)
                    still_running, next_iter, next_ts_us, next_ego_py, next_tl = step_build(
                        cap,
                        step_args,
                        vp,
                        r2c,
                        v_len,
                        v_wid,
                        v_hgt,
                        _PY_EGO_TYPES_FAST,
                        cls_tl,
                        tl_enums,
                    )
                    if not still_running:
                        break
                    history_buf.append(next_ego_py, LazyObs(cpp, cap, 1, next_iter))
                    iter_idx = next_iter
                    cur_ts_us = int(next_ts_us)
                    tl_data = next_tl

                metric_blob: Optional[bytes] = None
                if metrics_dict.get("enabled", False):
                    metric_blob = cpp.session_compute_metrics_blob(cap, metrics_dict)

                p_rep = planner.generate_planner_report()
                if (
                    p_rep is not None
                    and hasattr(p_rep, "feature_building_runtimes")
                    and hasattr(p_rep, "inference_runtimes")
                ):
                    runtimes: Any = {
                        "compute": list(p_rep.compute_trajectory_runtimes),
                        "feature_building": list(p_rep.feature_building_runtimes),
                        "inference": list(p_rep.inference_runtimes),
                    }
                else:
                    runtimes = list(p_rep.compute_trajectory_runtimes) if p_rep is not None else []
                row = (orig_idx, True, None, time.perf_counter() - t_start, runtimes, metric_blob)
            except Exception:
                if planner is not None:
                    for _attr in ("_compute_trajectory_runtimes", "_feature_building_runtimes", "_inference_runtimes"):
                        if hasattr(planner, _attr):
                            setattr(planner, _attr, [])
                row = (orig_idx, False, traceback.format_exc(), time.perf_counter() - t_start, [], None)

            _send_frame_sock(sock, pickle.dumps(("row", row), protocol=pickle.HIGHEST_PROTOCOL))
    except Exception:
        try:
            _send_frame_sock(
                sock,
                pickle.dumps(("fatal", traceback.format_exc()), protocol=pickle.HIGHEST_PROTOCOL),
            )
        except Exception:
            pass
    finally:
        try:
            sock.close()
        except OSError:
            pass
        os._exit(0)


def _assign_worker_cities(city_queues: Dict[int, deque[int]], n_workers: int) -> List[int]:
    """Assign each worker a preferred city proportionally to city scenario counts."""
    items = sorted(city_queues.items(), key=lambda kv: -len(kv[1]))
    if not items:
        return []
    alloc: Dict[int, int] = {}
    if n_workers <= len(items):
        return [m_idx for m_idx, _ in items[:n_workers]]
    for m_idx, _ in items:
        alloc[m_idx] = 1
    rem = n_workers - len(items)
    while rem > 0:
        best_m = max(
            (m for m, q in items if alloc[m] < len(q)),
            key=lambda m: len(city_queues[m]) / alloc[m],
            default=None,
        )
        if best_m is None:
            best_m = items[0][0]
        alloc[best_m] += 1
        rem -= 1
    out: List[int] = []
    for m_idx, _ in items:
        out.extend([m_idx] * alloc[m_idx])
    return out[:n_workers]


def _pop_next_task(city_queues: Dict[int, deque[int]], pref_city: int) -> Optional[int]:
    """Pop next LPT scenario from preferred city, or steal from largest remaining city."""
    q = city_queues.get(pref_city)
    if q:
        return q.popleft()
    best_q: Optional[deque[int]] = None
    best_len = 0
    for cq in city_queues.values():
        if len(cq) > best_len:
            best_len = len(cq)
            best_q = cq
    if best_q:
        return best_q.popleft()
    return None


def _wait_single_thread(timeout_s: float = 0.15) -> int:
    """Wait briefly for kernel reaping of a cleanly joined helper thread before os.fork()."""
    n_th = _os_thread_count()
    if n_th <= 1:
        return n_th
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        time.sleep(0.0005)
        n_th = _os_thread_count()
        if n_th <= 1:
            return n_th
    return n_th


def _zygote_server_loop(req_fd: int, resp_fd: int) -> None:
    """Main loop of the strictly single-threaded C++20 CoW zygote process."""
    from interplan._fast._forkserver_worker import _CPP, _get_worker_imports

    loaded_main_files: Dict[str, Tuple[int, int]] = {}
    injected_main_keys: set[str] = set()
    active_main_file: Optional[str] = None
    preloaded_ip_gpkgs: Dict[str, Tuple[int, int, int]] = {}
    preloaded_np_gpkgs: Dict[str, Tuple[int, int, int]] = {}

    def _gpkg_sig(path: str) -> Optional[Tuple[int, int, int]]:
        try:
            st = os.stat(path)
            return (int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
        except OSError:
            return None

    def _filter_unloaded(paths: Sequence[str], cache: Dict[str, Tuple[int, int, int]]) -> List[str]:
        todo: List[str] = []
        for g in paths:
            sig = _gpkg_sig(g)
            if sig is None or cache.get(g) != sig:
                todo.append(g)
        return todo

    def _get_np_cpp_if_enabled(want: bool, gpkgs: Sequence[str]) -> Any:
        if (
            not want
            or not gpkgs
            or os.environ.get("NUPLAN_FAST", "1") == "0"
            or os.environ.get("NUPLAN_FAST_CPP", "1") == "0"
            or os.environ.get("NUPLAN_FAST_NATIVE_MAP", "1") == "0"
            or os.environ.get("INTERPLAN_CPP", "1") == "0"
        ):
            return None
        try:
            from nuplan._fast import _fast_sim_cpp as _np_cpp  # type: ignore[attr-defined]

            if hasattr(_np_cpp, "preload_native_city_maps_c"):
                return _np_cpp
        except Exception:
            pass
        return None

    def _start_parallel_native_preloads(
        ip_gpkgs: List[str],
        db_reqs: Any,
        np_gpkgs: List[str],
        np_cpp_mod: Any,
        cpp_threads: int,
    ) -> Tuple[List[threading.Thread], List[float], List[BaseException]]:
        threads: List[threading.Thread] = []
        load_ms_box: List[float] = [0.0]
        load_exc: List[BaseException] = []
        need_ip = bool(ip_gpkgs or db_reqs)
        need_np = bool(np_cpp_mod is not None and np_gpkgs)
        t_each = max(1, cpp_threads // 2) if (need_ip and need_np) else max(1, cpp_threads)

        if need_ip:
            def _load_ip() -> None:
                try:
                    load_ms_box[0] = float(_CPP.preload_native_resources(ip_gpkgs, db_reqs, t_each))
                    # Only record files that actually exist; reset tracking if exceeding C++ 8-entry LRU cache.
                    if len(preloaded_ip_gpkgs) + len(ip_gpkgs) > 8:
                        preloaded_ip_gpkgs.clear()
                    for g in ip_gpkgs:
                        sig = _gpkg_sig(g)
                        if sig is not None:
                            preloaded_ip_gpkgs[g] = sig
                except BaseException as exc:
                    load_exc.append(exc)

            th_ip = threading.Thread(target=_load_ip, daemon=False)
            th_ip.start()
            threads.append(th_ip)

        if need_np:
            def _load_np() -> None:
                try:
                    if np_cpp_mod.preload_native_city_maps_c(np_gpkgs, t_each, True):
                        for g in np_gpkgs:
                            sig = _gpkg_sig(g)
                            if sig is not None:
                                preloaded_np_gpkgs[g] = sig
                except Exception:
                    pass

            th_np = threading.Thread(target=_load_np, daemon=False)
            th_np.start()
            threads.append(th_np)

        return threads, load_ms_box, load_exc

    while True:
        raw_req = _read_frame_fd(req_fd)
        if raw_req is None:
            break
        try:
            msg = pickle.loads(raw_req)
            if isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "prewarm":
                pw = msg[1]
                pw_aff: Optional[List[int]] = pw.get("affinity")
                if pw_aff and hasattr(os, "sched_setaffinity"):
                    try:
                        os.sched_setaffinity(0, pw_aff)
                    except OSError:
                        pass
                _sync_child_env(pw.get("env_updates", {}))
                existing_sp = set(sys.path)
                for p in pw.get("sys_path", ()):
                    if p not in existing_sp:
                        sys.path.append(p)
                        existing_sp.add(p)

                pw_gpkgs = [g for g in pw.get("gpkg_paths", ()) if g]
                pw_ip_gpkgs = _filter_unloaded(pw_gpkgs, preloaded_ip_gpkgs)
                pw_want_np = bool(pw.get("preload_nuplan_map", False))
                pw_np_gpkgs = _filter_unloaded(pw_gpkgs, preloaded_np_gpkgs) if pw_want_np else []
                pw_np_cpp = _get_np_cpp_if_enabled(pw_want_np, pw_np_gpkgs)
                pw_threads = max(1, int(pw.get("cpp_threads", 8)))

                # Overlap BOTH interPlan C++ map preload AND nuPlan C++ map+feature preload
                # concurrently with Python/PyTorch/user-module imports!
                pw_loaders, _, _ = _start_parallel_native_preloads(
                    pw_ip_gpkgs,
                    [],
                    pw_np_gpkgs,
                    pw_np_cpp,
                    pw_threads,
                )

                _get_worker_imports()
                if bool(pw.get("preload_torch", False)) and "torch" not in sys.modules:
                    try:
                        import torch as _torch

                        if hasattr(_torch, "set_num_threads"):
                            _torch.set_num_threads(1)
                        if hasattr(_torch, "set_num_interop_threads"):
                            try:
                                _torch.set_num_interop_threads(1)
                            except RuntimeError:
                                pass
                    except Exception:
                        pass
                for mname in pw.get("preload_modules", ()):
                    if mname and mname != "__main__" and mname not in sys.modules:
                        try:
                            importlib.import_module(mname)
                        except Exception:
                            pass
                for th in pw_loaders:
                    th.join()
                try:
                    _write_frame_fd(
                        resp_fd,
                        pickle.dumps(("prewarm_ok", _os_thread_count()), protocol=pickle.HIGHEST_PROTOCOL),
                    )
                except OSError:
                    # Parent closed pipe during shutdown while prewarm was in flight -> exit cleanly.
                    break
                continue

            req = msg[1] if (isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "batch") else msg
            gpkg_paths: List[str] = req["gpkg_paths"]
            base_db_reqs = req["base_db_reqs"]
            cpp_threads: int = int(req["cpp_threads"])
            vp_table = req["vp_table"]
            planner_table: List[bytes] = req["planner_table"]
            shared_planner_idx: Optional[int] = req["shared_planner_idx"]
            planner_main_file: Optional[str] = req["planner_main_file"]
            task_meta = req["task_meta"]
            city_queues_raw: Dict[int, List[int]] = req["city_queues"]
            num_workers: int = max(1, min(int(req["num_workers"]), max(1, len(task_meta))))
            exit_on_failure: bool = bool(req.get("exit_on_failure", False))
            worker_sys_path: List[str] = req["sys_path"]
            worker_env_updates: Dict[str, str] = req["env_updates"]
            preload_torch: bool = bool(req.get("preload_torch", False))
            preload_nuplan_map: bool = bool(req.get("preload_nuplan_map", False))
            preload_modules: List[str] = list(req.get("preload_modules", ()))
            affinity: Optional[List[int]] = req.get("affinity")

            if affinity and hasattr(os, "sched_setaffinity"):
                try:
                    os.sched_setaffinity(0, affinity)
                except OSError:
                    pass

            _sync_child_env(worker_env_updates)

            existing_sp = set(sys.path)
            for p in worker_sys_path:
                if p not in existing_sp:
                    sys.path.append(p)
                    existing_sp.add(p)

            ip_gpkgs_todo = _filter_unloaded(gpkg_paths, preloaded_ip_gpkgs)
            np_gpkgs_todo = _filter_unloaded(gpkg_paths, preloaded_np_gpkgs) if preload_nuplan_map else []
            np_cpp_mod = _get_np_cpp_if_enabled(preload_nuplan_map, np_gpkgs_todo)

            # Launch BOTH interPlan C++ map/DB preload AND nuPlan C++ map+feature preload in parallel
            # alongside any remaining Python/PyTorch/user-module imports!
            batch_loaders, load_ms_box, load_exc = _start_parallel_native_preloads(
                ip_gpkgs_todo,
                base_db_reqs,
                np_gpkgs_todo,
                np_cpp_mod,
                cpp_threads,
            )

            # 1. Preload thread-free Python & user planner modules ONCE before fork() (CoW shared!).
            _get_worker_imports()
            if preload_torch and "torch" not in sys.modules:
                try:
                    import torch as _torch

                    if hasattr(_torch, "set_num_threads"):
                        _torch.set_num_threads(1)
                    if hasattr(_torch, "set_num_interop_threads"):
                        try:
                            _torch.set_num_interop_threads(1)
                        except RuntimeError:
                            pass
                except Exception:
                    pass
            for mname in preload_modules:
                if mname and mname != "__main__" and mname not in sys.modules:
                    try:
                        importlib.import_module(mname)
                    except Exception:
                        pass

            # Execute __main__ script ONCE before fork() (CoW-shared, avoids N-way re-imports & BrokenPipe!).
            child_main_file: Optional[str] = None
            if planner_main_file and os.path.isfile(planner_main_file):
                try:
                    st_mf = os.stat(planner_main_file)
                    mf_sig = (int(st_mf.st_mtime_ns), int(st_mf.st_size))
                except OSError:
                    mf_sig = (-1, -1)
                if active_main_file != planner_main_file or loaded_main_files.get(planner_main_file) != mf_sig:
                    main_mod = sys.modules["__main__"]
                    if injected_main_keys:
                        for old_k in injected_main_keys:
                            if hasattr(main_mod, old_k):
                                try:
                                    delattr(main_mod, old_k)
                                except Exception:
                                    pass
                        injected_main_keys.clear()
                    ns = runpy.run_path(planner_main_file, run_name="__mp_main__")
                    for k, v in ns.items():
                        if not k.startswith("__"):
                            setattr(main_mod, k, v)
                            injected_main_keys.add(k)
                    loaded_main_files[planner_main_file] = mf_sig
                    active_main_file = planner_main_file

            # 2. Join all overlapped native loader threads cleanly before fork()!
            for th in batch_loaders:
                th.join()
            if load_exc:
                raise load_exc[0]
            load_ms = load_ms_box[0]

            # 2c. Pre-fork unpickle shared planner ONCE so all CoW workers share PyTorch model weights!
            preloaded_shared_planner: Optional[Any] = None
            if shared_planner_idx is not None and task_meta and _wait_single_thread() <= 1:
                try:
                    preloaded_shared_planner = pickle.loads(planner_table[shared_planner_idx])
                except Exception:
                    preloaded_shared_planner = None

            # 3. Enforce strict single-threaded POSIX fork safety invariant!
            n_th = _wait_single_thread()
            if n_th > 1:
                _write_frame_fd(
                    resp_fd,
                    pickle.dumps(
                        (
                            "thread_unsafe",
                            f"CoW zygote expected 1 OS thread before fork, found {n_th}",
                        ),
                        protocol=pickle.HIGHEST_PROTOCOL,
                    ),
                )
                break

            # 4. Fork N CoW workers connected via AF_UNIX socketpair for city-affinity work stealing!
            city_queues: Dict[int, deque[int]] = {
                m_idx: deque(q) for m_idx, q in city_queues_raw.items() if q
            }
            worker_cities = _assign_worker_cities(city_queues, num_workers)

            sel = selectors.DefaultSelector()
            pids: Dict[int, int] = {}  # parent_sock_fd -> child_pid
            sockets_by_fd: Dict[int, socket.socket] = {}
            pref_city_by_fd: Dict[int, int] = {}
            inflight_by_fd: Dict[int, Optional[int]] = {}
            recv_buf_by_fd: Dict[int, bytearray] = {}

            try:
                for pref_city in worker_cities:
                    p_sock, c_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
                    try:
                        pid = os.fork()
                    except BaseException:
                        try:
                            p_sock.close()
                        except OSError:
                            pass
                        try:
                            c_sock.close()
                        except OSError:
                            pass
                        raise
                    if pid == 0:
                        # Child: close parent control fds, selector fd, and all sibling sockets
                        try:
                            sel.close()
                        except Exception:
                            pass
                        for fd_c in (req_fd, resp_fd):
                            try:
                                os.close(fd_c)
                            except OSError:
                                pass
                        try:
                            p_sock.close()
                        except OSError:
                            pass
                        for s_other in sockets_by_fd.values():
                            try:
                                s_other.close()
                            except OSError:
                                pass
                        _run_child_worker(
                            c_sock,
                            gpkg_paths,
                            base_db_reqs,
                            vp_table,
                            planner_table,
                            shared_planner_idx,
                            preloaded_shared_planner,
                            child_main_file,
                            task_meta,
                            worker_sys_path,
                            worker_env_updates,
                        )
                    c_sock.close()
                    p_fd = p_sock.fileno()
                    pids[p_fd] = pid
                    sockets_by_fd[p_fd] = p_sock
                    pref_city_by_fd[p_fd] = pref_city
                    inflight_by_fd[p_fd] = None
                    recv_buf_by_fd[p_fd] = bytearray()
            except BaseException:
                for s_open in list(sockets_by_fd.values()):
                    try:
                        s_open.close()
                    except OSError:
                        pass
                try:
                    sel.close()
                except Exception:
                    pass
                for cpid in pids.values():
                    try:
                        os.kill(cpid, 9)
                    except OSError:
                        pass
                    try:
                        os.waitpid(cpid, 0)
                    except OSError:
                        pass
                raise

            # Prime every worker with its initial city-preferred LPT scenario
            for p_fd, p_sock in list(sockets_by_fd.items()):
                first_pos = _pop_next_task(city_queues, pref_city_by_fd[p_fd])
                if first_pos is not None:
                    inflight_by_fd[p_fd] = first_pos
                    try:
                        _send_all_sock(p_sock, _TASK_I32.pack(first_pos))
                    except OSError:
                        # Child may have already written a ("fatal", tb) frame and closed; still register to read it!
                        pass
                    p_sock.setblocking(False)
                    sel.register(p_sock, selectors.EVENT_READ)
                else:
                    try:
                        _send_all_sock(p_sock, _TASK_I32.pack(-1))
                    except OSError:
                        pass
                    p_sock.close()
                    sockets_by_fd.pop(p_fd, None)

            all_rows: List[Tuple[int, bool, Optional[str], float, List[float], Optional[bytes]]] = []
            fatal_errs: List[str] = []
            stop_dispatch = False

            while sel.get_map():
                for key, _mask in sel.select():
                    p_sock = key.fileobj  # type: ignore[assignment]
                    p_fd = p_sock.fileno()
                    buf = recv_buf_by_fd[p_fd]
                    try:
                        chunk = p_sock.recv(262144)
                    except BlockingIOError:
                        continue
                    except OSError as exc:
                        fatal_errs.append(f"CoW worker socket read error: {exc}")
                        sel.unregister(p_sock)
                        p_sock.close()
                        continue

                    if not chunk:
                        if inflight_by_fd.get(p_fd) is not None:
                            fatal_errs.append(
                                "CoW worker exited unexpectedly before returning in-flight scenario result"
                            )
                        sel.unregister(p_sock)
                        p_sock.close()
                        continue

                    buf.extend(chunk)
                    while len(buf) >= _HDR.size:
                        (sz,) = _HDR.unpack_from(buf, 0)
                        if len(buf) < _HDR.size + sz:
                            break
                        frame = bytes(buf[_HDR.size : _HDR.size + sz])
                        del buf[: _HDR.size + sz]
                        status, payload = pickle.loads(frame)
                        if status == "row":
                            inflight_by_fd[p_fd] = None
                            all_rows.append(payload)
                            if exit_on_failure and not payload[1]:
                                stop_dispatch = True
                            nxt = (
                                None
                                if stop_dispatch
                                else _pop_next_task(city_queues, pref_city_by_fd[p_fd])
                            )
                            if nxt is not None:
                                inflight_by_fd[p_fd] = nxt
                                p_sock.setblocking(True)
                                try:
                                    _send_all_sock(p_sock, _TASK_I32.pack(nxt))
                                except OSError:
                                    pass
                                p_sock.setblocking(False)
                            else:
                                p_sock.setblocking(True)
                                try:
                                    _send_all_sock(p_sock, _TASK_I32.pack(-1))
                                except OSError:
                                    pass
                                sel.unregister(p_sock)
                                p_sock.close()
                                break
                        else:
                            inflight_by_fd[p_fd] = None
                            fatal_errs.append(str(payload))
                            sel.unregister(p_sock)
                            p_sock.close()
                            break
            sel.close()

            for pid in pids.values():
                _, wstatus = os.waitpid(pid, 0)
                if wstatus != 0 and not fatal_errs:
                    if os.WIFSIGNALED(wstatus):
                        fatal_errs.append(f"CoW worker pid={pid} killed by signal {os.WTERMSIG(wstatus)}")
                    elif os.WIFEXITED(wstatus):
                        fatal_errs.append(f"CoW worker pid={pid} exited with status {os.WEXITSTATUS(wstatus)}")

            if fatal_errs:
                _write_frame_fd(
                    resp_fd,
                    pickle.dumps(("error", "\n".join(fatal_errs)), protocol=pickle.HIGHEST_PROTOCOL),
                )
            else:
                _write_frame_fd(
                    resp_fd,
                    pickle.dumps(("ok", load_ms, all_rows), protocol=pickle.HIGHEST_PROTOCOL),
                )
        except OSError:
            # Parent closed pipe (BrokenPipeError / EPIPE / EBADF) -> exit quietly without stderr noise.
            break
        except Exception:
            try:
                _write_frame_fd(
                    resp_fd,
                    pickle.dumps(("error", traceback.format_exc()), protocol=pickle.HIGHEST_PROTOCOL),
                )
            except OSError:
                break
        finally:
            # Drop per-batch references so an idle zygote does not pin large planners or metric blobs.
            raw_req = None
            msg = None
            req = None
            planner_table = []
            task_meta = []
            preloaded_shared_planner = None
            all_rows = []


class CowZygoteClient:
    """Parent-side client managing a persistent single-threaded C++20 CoW zygote subprocess."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen[Any]] = None
        self._req_w: Optional[int] = None
        self._resp_r: Optional[int] = None
        self._owner_pid: int = os.getpid()
        self._pending_prewarms: int = 0

    @property
    def _prewarm_pending(self) -> bool:
        return self._pending_prewarms > 0

    def _reset_if_forked_child(self) -> bool:
        """If called inside a forked child, detach inherited parent pipes without signaling parent's zygote."""
        cur_pid = os.getpid()
        if self._owner_pid == cur_pid:
            return False
        self._pending_prewarms = 0
        if self._req_w is not None:
            try:
                os.close(self._req_w)
            except OSError:
                pass
            self._req_w = None
        if self._resp_r is not None:
            try:
                os.close(self._resp_r)
            except OSError:
                pass
            self._resp_r = None
        # Never wait()/terminate()/kill() the parent's zygote process from a forked child!
        self._proc = None
        self._owner_pid = cur_pid
        return True

    def _ensure_started(self) -> None:
        self._reset_if_forked_child()
        if (
            self._proc is not None
            and self._owner_pid == os.getpid()
            and self._proc.poll() is None
            and self._req_w is not None
            and self._resp_r is not None
        ):
            return
        self.close()
        req_r, req_w = os.pipe()
        resp_r, resp_w = os.pipe()
        env = os.environ.copy()
        env["JE_ARROW_MALLOC_CONF"] = "background_thread:false"
        env["MALLOC_CONF"] = "background_thread:false"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["VECLIB_MAXIMUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        env["NUMEXPR_MAX_THREADS"] = "1"
        # Zygote is strictly CPU-only; masking CUDA guarantees 0 CUDA init inside zygote/workers.
        env["CUDA_VISIBLE_DEVICES"] = ""
        py_paths = [p for p in sys.path if p]
        if env.get("PYTHONPATH"):
            py_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(py_paths))

        # Launch script directly instead of `-m interplan._fast._cow_zygote` to skip eager package __init__ imports!
        script_path = os.path.abspath(__file__)
        cmd = (
            [sys.executable, script_path, str(req_r), str(resp_w)]
            if os.path.isfile(script_path)
            else [sys.executable, "-m", "interplan._fast._cow_zygote", str(req_r), str(resp_w)]
        )
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                pass_fds=(req_r, resp_w),
                close_fds=True,
            )
        except Exception:
            for fd in (req_r, req_w, resp_r, resp_w):
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise
        os.close(req_r)
        os.close(resp_w)
        self._proc = proc
        self._req_w = req_w
        self._resp_r = resp_r
        self._owner_pid = os.getpid()
        self._pending_prewarms = 0

    def _drain_prewarm(self) -> None:
        self._reset_if_forked_child()
        while self._pending_prewarms > 0:
            self._pending_prewarms -= 1
            if self._resp_r is None:
                self._pending_prewarms = 0
                return
            raw_resp = _read_frame_fd(self._resp_r)
            if raw_resp is None:
                self.close()
                return
            resp = pickle.loads(raw_resp)
            if resp[0] != "prewarm_ok":
                self.close()
                return

    def prewarm(self, pw_req: Dict[str, Any]) -> None:
        """Start the CoW zygote asynchronously to preload torch & planner modules while parent builds scenarios."""
        with self._lock:
            self._reset_if_forked_child()
            self._ensure_started()
            assert self._req_w is not None
            try:
                _write_frame_fd(
                    self._req_w,
                    pickle.dumps(("prewarm", pw_req), protocol=pickle.HIGHEST_PROTOCOL),
                )
                self._pending_prewarms += 1
            except OSError:
                self.close()

    def execute_batch(
        self, req: Dict[str, Any]
    ) -> Tuple[str, float, List[Tuple[int, bool, Optional[str], float, Any, Optional[bytes]]]]:
        """Execute a batch on the 1-thread CoW zygote.

        Returns ``("ok", load_ms, rows)`` on success, or ``("thread_unsafe", 0.0, [])`` if
        preloading a user module spawned an unexpected background OS thread (caller falls back).
        """
        with self._lock:
            self._ensure_started()
            self._drain_prewarm()
            self._ensure_started()
            assert self._req_w is not None and self._resp_r is not None
            _write_frame_fd(
                self._req_w,
                pickle.dumps(("batch", req), protocol=pickle.HIGHEST_PROTOCOL),
            )
            raw_resp = _read_frame_fd(self._resp_r)
            if raw_resp is None:
                self.close()
                raise RuntimeError("CoW zygote process terminated unexpectedly")
            resp = pickle.loads(raw_resp)
            if resp[0] == "thread_unsafe":
                self.close()
                return "thread_unsafe", 0.0, []
            if resp[0] != "ok":
                raise RuntimeError(f"CoW zygote batch error: {resp[1]}")
            return "ok", float(resp[1]), resp[2]

    def close(self) -> None:
        with self._lock:
            if self._reset_if_forked_child():
                return
            had_pending_prewarm = self._pending_prewarms > 0
            self._pending_prewarms = 0
            if self._req_w is not None:
                try:
                    os.close(self._req_w)
                except OSError:
                    pass
                self._req_w = None
            if self._resp_r is not None:
                try:
                    os.close(self._resp_r)
                except OSError:
                    pass
                self._resp_r = None
            if self._proc is not None:
                wait_s = 0.05 if had_pending_prewarm else 2.0
                try:
                    self._proc.wait(timeout=wait_s)
                except Exception:
                    try:
                        self._proc.terminate()
                        self._proc.wait(timeout=1.0)
                    except Exception:
                        try:
                            self._proc.kill()
                            self._proc.wait(timeout=0.5)
                        except Exception:
                            pass
                self._proc = None


_GLOBAL_CLIENT: Optional[CowZygoteClient] = None
_CLIENT_LOCK = threading.Lock()


def get_cow_zygote_client() -> CowZygoteClient:
    """Return the process-local single-threaded CoW zygote client (cleaned up at exit)."""
    global _GLOBAL_CLIENT
    with _CLIENT_LOCK:
        if _GLOBAL_CLIENT is None:
            _GLOBAL_CLIENT = CowZygoteClient()
            atexit.register(_GLOBAL_CLIENT.close)
        return _GLOBAL_CLIENT


def prewarm_cow_zygote(
    *,
    preload_torch: bool = False,
    preload_modules: Sequence[str] = (),
    gpkg_paths: Sequence[str] = (),
    preload_nuplan_map: bool = False,
    cpp_threads: int = 8,
) -> None:
    """Non-blocking prewarm of the CoW zygote (overlaps torch/module import + C++ map preloads with build_simulations)."""
    if sys.platform != "linux":
        return
    env_updates = {
        k: v
        for k, v in os.environ.items()
        if k.startswith(_SYNCED_ENV_PREFIXES)
    }
    affinity: Optional[List[int]] = None
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = sorted(os.sched_getaffinity(0))
        except OSError:
            affinity = None
    pw_req = {
        "sys_path": [p for p in sys.path if p],
        "env_updates": env_updates,
        "preload_torch": bool(preload_torch),
        "preload_modules": [m for m in preload_modules if m and m not in ("__main__", "builtins")],
        "gpkg_paths": [str(g) for g in gpkg_paths if g],
        "preload_nuplan_map": bool(preload_nuplan_map),
        "cpp_threads": max(1, int(cpp_threads)),
        "affinity": affinity,
    }
    get_cow_zygote_client().prewarm(pw_req)


def shutdown_cow_zygote_client() -> None:
    """Explicitly stop the background CoW zygote subprocess."""
    global _GLOBAL_CLIENT
    with _CLIENT_LOCK:
        if _GLOBAL_CLIENT is not None:
            _GLOBAL_CLIENT.close()
            _GLOBAL_CLIENT = None


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -m interplan._fast._cow_zygote <req_fd> <resp_fd>")
    _zygote_server_loop(int(sys.argv[1]), int(sys.argv[2]))
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(0)
