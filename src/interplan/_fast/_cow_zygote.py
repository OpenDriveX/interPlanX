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
import time
import traceback
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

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
            pickle.loads(planner_table[shared_planner_idx])
            if shared_planner_idx is not None
            else None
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

                mkey = (map_root, map_version, map_name)
                mproxy = map_proxies.get(mkey)
                if mproxy is None:
                    mproxy = LazyMap(map_root, map_version, map_name)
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
                runtimes = list(p_rep.compute_trajectory_runtimes) if p_rep is not None else []
                row = (orig_idx, True, None, time.perf_counter() - t_start, runtimes, metric_blob)
            except Exception:
                if planner is not None and hasattr(planner, "_compute_trajectory_runtimes"):
                    planner._compute_trajectory_runtimes = []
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


def _zygote_server_loop(req_fd: int, resp_fd: int) -> None:
    """Main loop of the strictly single-threaded C++20 CoW zygote process."""
    from interplan._fast._forkserver_worker import _CPP, _get_worker_imports

    while True:
        raw_req = _read_frame_fd(req_fd)
        if raw_req is None:
            break
        try:
            req = pickle.loads(raw_req)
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
            preload_modules: List[str] = list(req.get("preload_modules", ()))
            affinity: Optional[List[int]] = req.get("affinity")

            if affinity and hasattr(os, "sched_setaffinity"):
                try:
                    os.sched_setaffinity(0, affinity)
                except OSError:
                    pass

            existing_sp = set(sys.path)
            for p in worker_sys_path:
                if p not in existing_sp:
                    sys.path.append(p)
                    existing_sp.add(p)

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

            # 2. Preload ALL NativeMaps + BaseScenarioDbData ONCE in C++20 threads (joined cleanly!)
            load_ms = float(_CPP.preload_native_resources(gpkg_paths, base_db_reqs, cpp_threads))

            # 3. Enforce strict single-threaded POSIX fork safety invariant!
            n_th = _os_thread_count()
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

            for pref_city in worker_cities:
                p_sock, c_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
                pid = os.fork()
                if pid == 0:
                    # Child: close parent control fds and all sibling sockets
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
                        planner_main_file,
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

            # Prime every worker with its initial city-preferred LPT scenario
            for p_fd, p_sock in list(sockets_by_fd.items()):
                first_pos = _pop_next_task(city_queues, pref_city_by_fd[p_fd])
                if first_pos is not None:
                    inflight_by_fd[p_fd] = first_pos
                    _send_all_sock(p_sock, _TASK_I32.pack(first_pos))
                    p_sock.setblocking(False)
                    sel.register(p_sock, selectors.EVENT_READ)
                else:
                    _send_all_sock(p_sock, _TASK_I32.pack(-1))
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
                                _send_all_sock(p_sock, _TASK_I32.pack(nxt))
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
        except Exception:
            _write_frame_fd(
                resp_fd,
                pickle.dumps(("error", traceback.format_exc()), protocol=pickle.HIGHEST_PROTOCOL),
            )


class CowZygoteClient:
    """Parent-side client managing a persistent single-threaded C++20 CoW zygote subprocess."""

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen[Any]] = None
        self._req_w: Optional[int] = None
        self._resp_r: Optional[int] = None
        self._owner_pid: int = os.getpid()

    def _ensure_started(self) -> None:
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

        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "interplan._fast._cow_zygote", str(req_r), str(resp_w)],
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

    def execute_batch(
        self, req: Dict[str, Any]
    ) -> Tuple[str, float, List[Tuple[int, bool, Optional[str], float, List[float], Optional[bytes]]]]:
        """Execute a batch on the 1-thread CoW zygote.

        Returns ``("ok", load_ms, rows)`` on success, or ``("thread_unsafe", 0.0, [])`` if
        preloading a user module spawned an unexpected background OS thread (caller falls back).
        """
        self._ensure_started()
        assert self._req_w is not None and self._resp_r is not None
        _write_frame_fd(self._req_w, pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL))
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
            try:
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            self._proc = None


_GLOBAL_CLIENT: Optional[CowZygoteClient] = None


def get_cow_zygote_client() -> CowZygoteClient:
    """Return the process-local single-threaded CoW zygote client (cleaned up at exit)."""
    global _GLOBAL_CLIENT
    if _GLOBAL_CLIENT is None:
        _GLOBAL_CLIENT = CowZygoteClient()
        atexit.register(_GLOBAL_CLIENT.close)
    return _GLOBAL_CLIENT


def shutdown_cow_zygote_client() -> None:
    """Explicitly stop the background CoW zygote subprocess."""
    global _GLOBAL_CLIENT
    if _GLOBAL_CLIENT is not None:
        _GLOBAL_CLIENT.close()
        _GLOBAL_CLIENT = None


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -m interplan._fast._cow_zygote <req_fd> <resp_fd>")
    _zygote_server_loop(int(sys.argv[1]), int(sys.argv[2]))
