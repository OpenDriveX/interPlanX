from __future__ import annotations

import logging
import random
from typing import Any, Optional, Tuple, Type

import numpy as np
from nuplan._fast.config import is_exact_math_mode, is_fast_cpp_enabled, is_fast_enabled
from nuplan._fast.exact_math import (
    algo_polyline_index_project,
    build_algo_polyline_index,
    build_exact_polyline_index,
    exact_polyline_index_project,
    exact_polyline_project_point,
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.simulation.callback.abstract_callback import AbstractCallback
from nuplan.planning.simulation.callback.multi_callback import MultiCallback
from nuplan.planning.simulation.history.simulation_history import (
    SimulationHistory,
    SimulationHistorySample,
)
from nuplan.planning.simulation.history.simulation_history_buffer import (
    SimulationHistoryBuffer,
)
from nuplan.planning.simulation.planner.abstract_planner import (
    PlannerInitialization,
    PlannerInput,
)
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from shapely import LineString, Point

logger = logging.getLogger(__name__)


def _extract_xy(point: Any) -> Tuple[float, float]:
    """Extract 2D (x, y) coordinates from StateSE2, Point2D, Shapely Point, or 2-sequence."""
    if hasattr(point, "x"):
        return (float(point.x), float(point.y))
    return (float(point[0]), float(point[1]))


class Simulation:
    """
    This class queries data for initialization of a planner, and propagates simulation a step forward based on the
        planned trajectory of a planner.
    """

    @classmethod
    def _try_fast_execute_runners(
        cls,
        runners: Any,
        *,
        worker: Any,
        num_gpus: Optional[float] = None,
        num_cpus: Optional[int] = None,
        exit_on_failure: bool = False,
        verbose: bool = False,
    ) -> Any:
        """Execute an eligible batch of interPlanX runners in native C++20 threads.

        Returns ``None`` in ``NUPLAN_FAST=0``, ``math_exact`` mode, when ``INTERPLAN_CPP=0``,
        or when any runner uses unsupported planners, callbacks, or custom metrics so
        ``execute_runners`` falls back transparently to Layer-A execution.
        """
        if not is_fast_enabled() or is_exact_math_mode():
            return None
        from interplan._fast.native_runner import (
            execute_native_interplan_batch,
            is_interplan_cpp_enabled,
        )

        if not is_interplan_cpp_enabled():
            return None
        return execute_native_interplan_batch(
            runners,
            cls,
            worker=worker,
            num_gpus=num_gpus,
            num_cpus=num_cpus,
            exit_on_failure=exit_on_failure,
            verbose=verbose,
        )

    def __init__(
        self,
        simulation_setup: SimulationSetup,
        callback: Optional[AbstractCallback] = None,
        simulation_history_buffer_duration: float = 2,
    ):
        """
        Create Simulation.
        :param simulation_setup: Configuration that describes the simulation.
        :param callback: A callback to be executed for this simulation setup
        :param simulation_history_buffer_duration: [s] Duration to pre-load scenario into the buffer.
        """
        if (
            simulation_history_buffer_duration
            < simulation_setup.scenario.database_interval
        ):
            raise ValueError(
                f"simulation_history_buffer_duration {simulation_history_buffer_duration} has to be larger than the scenario database_interval {simulation_setup.scenario.database_interval}"
            )

        # Store all engines
        self._setup = simulation_setup

        # Proxy
        self._time_controller = simulation_setup.time_controller
        self._ego_controller = simulation_setup.ego_controller
        self._observations = simulation_setup.observations
        self._scenario = simulation_setup.scenario
        self._callback = MultiCallback([]) if callback is None else callback

        # History where the steps of a simulation are stored (deferred in fast mode so
        # build_simulations does not eagerly load maps/routes before worker execution).
        self._history: Optional[SimulationHistory] = (
            None
            if is_fast_enabled()
            else SimulationHistory(
                self._scenario.map_api, self._scenario.get_mission_goal()
            )
        )

        # Rolling window of past states
        # We add self._scenario.database_interval to the buffer duration here to ensure that the minimum
        # simulation_history_buffer_duration is satisfied
        self._raw_simulation_history_buffer_duration = simulation_history_buffer_duration
        self._simulation_history_buffer_duration = (
            simulation_history_buffer_duration + self._scenario.database_interval
        )

        # The + 1 here is to account for duration. For example, 20 steps at 0.1s starting at 0s will have a duration
        # of 1.9s. At 21 steps the duration will achieve the target 2s duration.
        self._history_buffer_size = (
            int(
                self._simulation_history_buffer_duration
                / self._scenario.database_interval
            )
            + 1
        )
        self._history_buffer: Optional[SimulationHistoryBuffer] = None

        # Flag that keeps track whether simulation is still running
        self._is_simulation_running = True
        self._cached_expert_traj_ref: Any = None
        self._cached_expert_traj_sig: Optional[Tuple[int, Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = None
        self._cached_expert_linestring: Optional[LineString] = None
        self._cached_expert_xy: Optional[np.ndarray] = None
        self._cached_expert_exact_cap: Any = None
        self._cached_expert_algo_cap: Any = None
        self._cached_exact_proj_fn: Any = None
        self._cached_algo_proj_fn: Any = None
        self._cached_goal_progress: dict = {}
        self._last_tl_iter: Optional[int] = None
        self._last_tl_data: Optional[list] = None

    def _ensure_history(self) -> SimulationHistory:
        hist = self._history
        if hist is None:
            hist = SimulationHistory(
                self._scenario.map_api, self._scenario.get_mission_goal()
            )
            self._history = hist
        return hist

    def __reduce__(self) -> Tuple[Type[Simulation], Tuple[Any, ...]]:
        """
        Hints on how to reconstruct the object when pickling.
        :return: Object type and constructor arguments to be used.
        """
        buf_dur = (
            self._raw_simulation_history_buffer_duration
            if is_exact_math_mode()
            else self._simulation_history_buffer_duration
        )
        return self.__class__, (
            self._setup,
            self._callback,
            buf_dur,
        )

    def is_simulation_running(self) -> bool:
        """
        Check whether a simulation reached the end
        :return True if simulation hasn't reached the end, otherwise false.
        """
        return not self._time_controller.reached_end() and self._is_simulation_running

    def reset(self) -> None:
        """
        Reset all internal states of simulation.
        """
        # Clear created log
        if self._history is not None:
            self._history.reset()

        # Reset all simulation internal members
        self._setup.reset()

        # Clear history buffer
        self._history_buffer = None

        # Restart simulation
        self._is_simulation_running = True
        self._cached_expert_traj_ref = None
        self._cached_expert_traj_sig = None
        self._cached_expert_linestring = None
        self._cached_expert_xy = None
        self._cached_expert_exact_cap = None
        self._cached_expert_algo_cap = None
        self._cached_goal_progress.clear()
        self._last_tl_iter = None
        self._last_tl_data = None

    def initialize(self) -> PlannerInitialization:
        """
        Initialize the simulation
         - Initialize Planner with goals and maps
        :return data needed for planner initialization.
        """
        self.reset()

        # Restore per-scenario post-AgentsModifier RNG state so multi-scenario worker
        # batches produce the exact same RNG stream as isolated single-scenario runs.
        post_init_rng = getattr(self._scenario, "_post_init_random_state", None)
        if post_init_rng is not None:
            random.setstate(post_init_rng)

        self._ensure_history()

        # Initialize history from scenario
        self._history_buffer = SimulationHistoryBuffer.initialize_from_scenario(
            self._history_buffer_size,
            self._scenario,
            self._observations.observation_type(),
        )

        # Initialize observations
        self._observations.initialize()

        # Add the current state into the history buffer
        self._history_buffer.append(
            self._ego_controller.get_state(), self._observations.get_observation()
        )

        # Return the planner initialization structure for this simulation
        return PlannerInitialization(
            route_roadblock_ids=self._scenario.get_route_roadblock_ids(),
            mission_goal=self._scenario.get_mission_goal(),
            map_api=self._scenario.map_api,
        )

    def get_planner_input(self) -> PlannerInput:
        """
        Construct inputs to the planner for the current iteration step
        :return Inputs to the planner.
        """
        if self._history_buffer is None:
            raise RuntimeError("Simulation was not initialized!")

        if not self.is_simulation_running():
            raise RuntimeError(
                "Simulation is not running, stepping can not be performed!"
            )

        # Extract current state
        iteration = self._time_controller.get_iteration()

        # Extract traffic light status data
        traffic_light_data = list(
            self._scenario.get_traffic_light_status_at_iteration(iteration.index)
        )
        if is_fast_enabled():
            self._last_tl_iter = iteration.index
            self._last_tl_data = traffic_light_data
        logger.debug(f"Executing {iteration.index}!")
        return PlannerInput(
            iteration=iteration,
            history=self._history_buffer,
            traffic_light_data=traffic_light_data,
        )

    def propagate(self, trajectory: AbstractTrajectory) -> None:
        """
        Propagate the simulation based on planner's trajectory and the inputs to the planner
        This function also decides whether simulation should still continue. This flag can be queried through
        reached_end() function
        :param trajectory: computed trajectory from planner.
        """
        if self._history_buffer is None:
            raise RuntimeError("Simulation was not initialized!")

        if not self.is_simulation_running():
            raise RuntimeError(
                "Simulation is not running, simulation can not be propagated!"
            )

        # Measurements
        iteration = self._time_controller.get_iteration()
        ego_state, observation = self._history_buffer.current_state
        if (
            is_fast_enabled()
            and self._last_tl_iter == iteration.index
            and self._last_tl_data is not None
        ):
            traffic_light_status = self._last_tl_data
            self._last_tl_iter = None
            self._last_tl_data = None
        else:
            traffic_light_status = list(
                self._scenario.get_traffic_light_status_at_iteration(iteration.index)
            )

        # Add new sample to history
        logger.debug(f"Adding to history: {iteration.index}")
        self._ensure_history().add_sample(
            SimulationHistorySample(
                iteration, ego_state, trajectory, observation, traffic_light_status
            )
        )

        # Propagate state to next iteration
        next_iteration = self._time_controller.next_iteration()

        # Propagate state
        if next_iteration and not self.goal_reached(ego_state):
            self._ego_controller.update_state(
                iteration, next_iteration, ego_state, trajectory
            )
            self._observations.update_observation(
                iteration, next_iteration, self._history_buffer
            )
        else:
            self._is_simulation_running = False

        # Append new state into history buffer
        self._history_buffer.append(
            self._ego_controller.get_state(), self._observations.get_observation()
        )

    @property
    def scenario(self) -> AbstractScenario:
        """
        :return: used scenario in this simulation.
        """
        return self._scenario

    @property
    def setup(self) -> SimulationSetup:
        """
        :return: Setup for this simulation.
        """
        return self._setup

    @property
    def callback(self) -> AbstractCallback:
        """
        :return: Callback for this simulation.
        """
        return self._callback

    @property
    def history(self) -> SimulationHistory:
        """
        :return History from the simulation.
        """
        return self._ensure_history()

    @property
    def history_buffer(self) -> SimulationHistoryBuffer:
        """
        :return SimulationHistoryBuffer from the simulation.
        """
        if self._history_buffer is None:
            raise RuntimeError(
                "_history_buffer is None. Please initialize the buffer by calling Simulation.initialize()"
            )
        return self._history_buffer

    def _project_expert_xy(
        self,
        px: float,
        py: float,
        exact_mode: bool,
        cap: Any,
        expert_xy: np.ndarray,
    ) -> float:
        if exact_mode:
            if cap is not None:
                res = exact_polyline_index_project(cap, px, py)
                if res is not None:
                    return res
            return exact_polyline_project_point(expert_xy, px, py)
        if cap is not None:
            res = algo_polyline_index_project(cap, px, py)
            if res is not None:
                return res
        ls = self._cached_expert_linestring
        if ls is None:
            ls = LineString(expert_xy)
            self._cached_expert_linestring = ls
        return float(ls.project(Point(px, py)))

    def goal_reached(self, ego_state: EgoState) -> bool:
        if not is_fast_enabled():
            expert_trajectory = LineString(self._scenario.modified_expert_trajectory)
            return bool(
                expert_trajectory.line_locate_point(Point(*ego_state.center))
                > expert_trajectory.line_locate_point(Point(*self._scenario.get_mission_goal())) - 0.1
            )

        raw_traj = self._scenario.modified_expert_trajectory
        n_pts = len(raw_traj)
        if n_pts == 0:
            return False
        # O(1) cache signature: modified_expert_trajectory is immutable per scenario in standard
        # ModifiedNuPlanScenario runs; sampling (len, first, mid, last) avoids O(N) per-step checks
        # while catching replacements, reversals, and length changes (reset() clears all caches).
        p0 = raw_traj[0]
        pm = raw_traj[n_pts >> 1]
        pe = raw_traj[-1]
        if type(p0) is tuple:
            traj_sig = (n_pts, p0, pm, pe)
        else:
            traj_sig = (
                n_pts,
                (float(p0.x), float(p0.y)) if hasattr(p0, "x") else (float(p0[0]), float(p0[1])),
                (float(pm.x), float(pm.y)) if hasattr(pm, "x") else (float(pm[0]), float(pm[1])),
                (float(pe.x), float(pe.y)) if hasattr(pe, "x") else (float(pe[0]), float(pe[1])),
            )
        expert_xy = getattr(self, "_cached_expert_xy", None)
        if not hasattr(self, "_cached_expert_xy"):
            self._cached_expert_traj_ref = None
            self._cached_expert_traj_sig = None
            self._cached_expert_linestring = None
            self._cached_expert_xy = None
            self._cached_expert_exact_cap = None
            self._cached_expert_algo_cap = None
            self._cached_exact_proj_fn = None
            self._cached_algo_proj_fn = None
            self._cached_goal_progress = {}
        if (
            expert_xy is None
            or self._cached_expert_traj_ref is not raw_traj
            or self._cached_expert_traj_sig != traj_sig
        ):
            coords_xy = [_extract_xy(p) for p in raw_traj]
            self._cached_expert_traj_ref = raw_traj
            self._cached_expert_traj_sig = traj_sig
            self._cached_expert_linestring = None
            self._cached_expert_exact_cap = None
            self._cached_expert_algo_cap = None
            self._cached_exact_proj_fn = None
            self._cached_algo_proj_fn = None
            expert_xy = (
                np.ascontiguousarray(coords_xy, dtype=np.float64)
                if coords_xy
                else np.empty((0, 2), dtype=np.float64)
            )
            self._cached_expert_xy = expert_xy
            self._cached_goal_progress.clear()

        exact_mode = is_exact_math_mode()
        cpp_enabled = is_fast_cpp_enabled()
        cap = None
        proj_fn = None
        if cpp_enabled:
            if exact_mode:
                cap = self._cached_expert_exact_cap
                proj_fn = getattr(self, "_cached_exact_proj_fn", None)
                if cap is None and expert_xy.shape[0] >= 2:
                    cap = build_exact_polyline_index(expert_xy)
                    self._cached_expert_exact_cap = cap
                    cpp = get_fast_sim_cpp() if cap is not None else None
                    proj_fn = getattr(cpp, "exact_polyline_index_project_c", None) if cpp is not None else None
                    self._cached_exact_proj_fn = proj_fn
            else:
                cap = self._cached_expert_algo_cap
                proj_fn = getattr(self, "_cached_algo_proj_fn", None)
                if cap is None and expert_xy.shape[0] >= 2:
                    cap = build_algo_polyline_index(expert_xy)
                    self._cached_expert_algo_cap = cap
                    cpp = get_fast_sim_cpp() if cap is not None else None
                    proj_fn = getattr(cpp, "algo_polyline_index_project_c", None) if cpp is not None else None
                    self._cached_algo_proj_fn = proj_fn

        goal = self._scenario.get_mission_goal()
        if hasattr(goal, "x"):
            gx = float(goal.x)
            gy = float(goal.y)
        else:
            gx = float(goal[0])
            gy = float(goal[1])
        goal_key = (exact_mode, cpp_enabled, gx, gy)
        goal_prog = self._cached_goal_progress.get(goal_key)
        if goal_prog is None:
            if cap is not None and proj_fn is not None:
                goal_prog = float(proj_fn(cap, gx, gy))
            else:
                goal_prog = self._project_expert_xy(gx, gy, exact_mode, cap, expert_xy)
            self._cached_goal_progress[goal_key] = goal_prog

        ec = ego_state._car_footprint._center
        ex = float(ec.x)
        ey = float(ec.y)
        if cap is not None and proj_fn is not None:
            return float(proj_fn(cap, ex, ey)) > goal_prog - 0.1
        if cap is not None:
            ego_prog = (
                exact_polyline_index_project(cap, ex, ey)
                if exact_mode
                else algo_polyline_index_project(cap, ex, ey)
            )
            if ego_prog is None:
                ego_prog = self._project_expert_xy(ex, ey, exact_mode, None, expert_xy)
        else:
            ego_prog = self._project_expert_xy(ex, ey, exact_mode, None, expert_xy)
        return ego_prog > goal_prog - 0.1


def _install_legacy_nuplan_executor_hook() -> None:
    """Enable native C++20 execution & direct parquet handoff on nuplan-devkitX <= 0.2.1.

    On nuplan-devkitX >= 0.3 (which already dispatches ``_try_fast_execute_runners`` and
    provides ``nuplan._fast.metric_handoff``), this function is a complete no-op.
    """
    try:
        import functools
        import inspect
        import sys
        from pathlib import Path as _Path

        from nuplan.common.utils.s3_utils import is_s3_path as _is_s3_path
        from nuplan.planning.simulation.main_callback.metric_file_callback import (
            MetricFileCallback as _MetricFileCallback,
        )
        from nuplan.planning.simulation.runner import executor as _exec_mod
        from nuplan.planning.simulation.runner.simulations_runner import (
            SimulationRunner as _SimulationRunner,
        )

        orig_exec = getattr(_exec_mod, "execute_runners", None)
        if callable(orig_exec) and not getattr(orig_exec, "_interplan_fast_hook_installed", False):
            already_supported = False
            try:
                already_supported = "_try_fast_execute_runners" in inspect.getsource(orig_exec)
            except (OSError, TypeError):
                already_supported = False

            if not already_supported:
                @functools.wraps(orig_exec)
                def _interplan_execute_runners(
                    runners: Any,
                    worker: Any,
                    num_gpus: Any,
                    num_cpus: Any,
                    exit_on_failure: bool = False,
                    verbose: bool = False,
                ) -> Any:
                    assert len(runners) > 0, "No scenarios found to simulate!"
                    if is_fast_enabled() and isinstance(runners[0], _SimulationRunner):
                        sim_cls = type(runners[0].simulation)
                        fast_exec = getattr(sim_cls, "_try_fast_execute_runners", None)
                        if callable(fast_exec) and all(
                            isinstance(r, _SimulationRunner) and type(r.simulation) is sim_cls
                            for r in runners
                        ):
                            logger.info(
                                "Starting %d simulations using %s!",
                                len(runners),
                                worker.__class__.__name__,
                            )
                            reports = fast_exec(
                                runners,
                                worker=worker,
                                num_gpus=num_gpus,
                                num_cpus=num_cpus,
                                exit_on_failure=exit_on_failure,
                                verbose=verbose,
                            )
                            if reports is not None:
                                n_ok = sum(1 for r in reports if r.succeeded)
                                n_fail = len(reports) - n_ok
                                logger.info("Number of successful simulations: %d", n_ok)
                                logger.info("Number of failed simulations: %d", n_fail)
                                if n_fail > 0:
                                    failed = "".join(
                                        f"[{r.log_name}, {r.scenario_name}] \n"
                                        for r in reports
                                        if not r.succeeded
                                    )
                                    logger.info("Failed simulations [log, token]:\n%s", failed)
                                return reports
                    return orig_exec(
                        runners,
                        worker,
                        num_gpus,
                        num_cpus,
                        exit_on_failure=exit_on_failure,
                        verbose=verbose,
                    )

                _interplan_execute_runners._interplan_fast_hook_installed = True  # type: ignore[attr-defined]
                _exec_mod.execute_runners = _interplan_execute_runners  # type: ignore[assignment]
                utils_mod = sys.modules.get("nuplan.planning.script.utils")
                if utils_mod is not None and getattr(utils_mod, "execute_runners", None) is orig_exec:
                    utils_mod.execute_runners = _interplan_execute_runners  # type: ignore[attr-defined]

        # Direct-parquet handoff shim only when nuplan._fast.metric_handoff does not exist (<= 0.2.1)
        from interplan._fast.native_runner import (
            HAS_NUPLAN_METRIC_HANDOFF,
            direct_parquet_handoff_context,
        )

        if not HAS_NUPLAN_METRIC_HANDOFF:
            from nuplan.planning.script import utils as _utils_mod

            if getattr(_utils_mod, "execute_runners", None) is orig_exec and hasattr(
                _exec_mod.execute_runners, "_interplan_fast_hook_installed"
            ):
                _utils_mod.execute_runners = _exec_mod.execute_runners  # type: ignore[assignment]

            orig_run_runners = getattr(_utils_mod, "run_runners", None)
            if callable(orig_run_runners) and not getattr(
                orig_run_runners, "_interplan_handoff_hook_installed", False
            ):
                @functools.wraps(orig_run_runners)
                def _interplan_run_runners(
                    runners: Any,
                    common_builder: Any,
                    profiler_name: str,
                    cfg: Any,
                ) -> Any:
                    targets: dict[_Path, _Path] = {}
                    if is_fast_enabled() and not is_exact_math_mode():
                        mmc = getattr(common_builder, "multi_main_callback", None)
                        main_cbs = getattr(mmc, "main_callbacks", None) or getattr(
                            mmc, "_main_callbacks", ()
                        )
                        for mcb in main_cbs:
                            if isinstance(mcb, _MetricFileCallback) and getattr(
                                mcb, "_delete_scenario_metric_files", False
                            ):
                                out_p = getattr(mcb, "_metric_file_output_path", None)
                                sc_paths = getattr(mcb, "_scenario_metric_paths", ())
                                if out_p is not None and not _is_s3_path(out_p):
                                    for sp in sc_paths:
                                        if not _is_s3_path(sp):
                                            targets[_Path(sp)] = _Path(out_p)
                    with direct_parquet_handoff_context(targets):
                        return orig_run_runners(
                            runners=runners,
                            common_builder=common_builder,
                            profiler_name=profiler_name,
                            cfg=cfg,
                        )

                _interplan_run_runners._interplan_handoff_hook_installed = True  # type: ignore[attr-defined]
                _utils_mod.run_runners = _interplan_run_runners  # type: ignore[assignment]
    except Exception:
        logger.debug("Skipping legacy nuplan executor compatibility hook", exc_info=True)


_install_legacy_nuplan_executor_hook()
