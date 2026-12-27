import logging
import os
import sys
from typing import List, Optional

from hydra.utils import instantiate
from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.hydra_fast import compile_instantiate_plan, fast_has_key, locate_cached
from nuplan.common.utils.distributed_scenario_filter import (
    DistributedMode,
    DistributedScenarioFilter,
)
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import (
    NuPlanScenarioBuilder,
)
from nuplan.planning.script.builders.observation_builder import build_observations
from nuplan.planning.script.builders.planner_builder import _is_ml_planner_config, build_planners
from nuplan.planning.script.builders.utils.utils_type import is_target_type, is_TorchModuleWrapper_config
from nuplan.planning.simulation.callback.abstract_callback import AbstractCallback
from nuplan.planning.simulation.callback.metric_callback import MetricCallback
from nuplan.planning.simulation.callback.multi_callback import MultiCallback
from nuplan.planning.simulation.controller.abstract_controller import (
    AbstractEgoController,
)
from nuplan.planning.simulation.observation.abstract_observation import (
    AbstractObservation,
)
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.simulation_time_controller.abstract_simulation_time_controller import (
    AbstractSimulationTimeController,
)
from nuplan.planning.utils.multithreading.worker_pool import WorkerPool
from omegaconf import DictConfig

from interplan.planning.script.builders.benchmark_metric_builder import build_metrics_engines
from interplan.planning.simulation.interplan_simulation import Simulation
from interplan.planning.utils.math_mode import apply_math_mode_from_cfg, enable_fast_yaml_loader

logger = logging.getLogger(__name__)
enable_fast_yaml_loader()


def build_simulations(
    cfg: DictConfig,
    worker: WorkerPool,
    callbacks: List[AbstractCallback],
    callbacks_worker: Optional[WorkerPool] = None,
    pre_built_planners: Optional[List[AbstractPlanner]] = None,
) -> List[SimulationRunner]:
    """
    Build simulations.
    :param cfg: DictConfig. Configuration that is used to run the experiment.
    :param callbacks: Callbacks for simulation.
    :param worker: Worker for job execution.
    :param callbacks_worker: worker pool to use for callbacks from sim
    :param pre_built_planners: List of pre-built planners to run in simulation.
    :return A dict of simulation engines with challenge names.
    """
    with apply_math_mode_from_cfg(cfg):
        return _build_simulations_impl(
            cfg=cfg,
            worker=worker,
            callbacks=callbacks,
            callbacks_worker=callbacks_worker,
            pre_built_planners=pre_built_planners,
        )


def _build_simulations_impl(
    cfg: DictConfig,
    worker: WorkerPool,
    callbacks: List[AbstractCallback],
    callbacks_worker: Optional[WorkerPool] = None,
    pre_built_planners: Optional[List[AbstractPlanner]] = None,
) -> List[SimulationRunner]:
    logger.info("Building simulations...")

    # Create Simulation object container
    simulations = list()

    # Retrieve scenarios
    logger.info("Extracting scenarios...")

    # Only allow simulation with NuPlanScenarioBuilder except when the NUPLAN_SIMULATION_ALLOW_ANY_BUILDER environment variable is set to a non-zero value.
    if not int(
        os.environ.get("NUPLAN_SIMULATION_ALLOW_ANY_BUILDER", "0")
    ) and not is_target_type(cfg.scenario_builder, NuPlanScenarioBuilder):
        raise ValueError(
            f"Simulation framework only runs with NuPlanScenarioBuilder. Got {cfg.scenario_builder}"
        )

    observation_modification_character_to_command = {
            "c": "CAUTIOUS",
            "m": "MIXED",
            "a": "ASSERTIVE",
        }

    scenario_filter = DistributedScenarioFilter(
        cfg=cfg,
        worker=worker,
        node_rank=int(os.environ.get("NODE_RANK", 0)),
        num_nodes=int(os.environ.get("NUM_NODES", 1)),
        synchronization_path=cfg.output_dir,
        timeout_seconds=cfg.distributed_timeout_seconds,
        distributed_mode=DistributedMode[cfg.distributed_mode],
    )
    scenarios = scenario_filter.get_scenarios()

    # Non-blocking prewarm of the 1-thread C++20 CoW zygote right after scenario discovery
    # so Python + torch + BOTH interPlan/nuPlan C++20 city-map preloads overlap concurrently
    # with metric engine & simulation runner construction!
    if (
        len(scenarios) >= 2
        and is_fast_enabled()
        and not is_exact_math_mode()
        and sys.platform == "linux"
        and os.environ.get("INTERPLAN_CPP", "1") != "0"
        and os.environ.get("INTERPLAN_EXEC_MODE", "").strip().lower()
        not in ("sequential", "thread_pool", "forkserver", "gpu_pipeline", "ray_worker_native")
        and type(worker).__name__ not in ("Sequential", "RayDistributed", "RayDistributedWithTempDir")
        and not type(worker).__name__.startswith("Ray")
    ):
        try:
            from interplan._fast._cow_zygote import prewarm_cow_zygote
            from interplan._fast.custom_native_runner import _planner_may_use_map
            from interplan._fast.hardware_autotune import (
                _planner_uses_cuda,
                is_fork_safe,
                is_torch_cuda_initialized,
            )
            from interplan._fast.native_runner import resolve_local_gpkg_path

            want_proc = getattr(worker, "use_process_pool", True)
            wplan = getattr(worker, "worker_plan", None)
            mp_start = (getattr(wplan, "mp_start_method", None) or "auto") if wplan is not None else "auto"
            if (
                want_proc
                and mp_start in ("auto", "fork", "forkserver")
                and not is_fork_safe()
                and not is_torch_cuda_initialized()
            ):
                should_prewarm = False
                preload_mods: List[str] = []
                preload_torch = False
                want_nuplan_map = False
                if pre_built_planners:
                    if not any(_planner_uses_cuda(p) for p in pre_built_planners):
                        non_builtin = [
                            p
                            for p in pre_built_planners
                            if type(p).__name__ not in ("IDMMobilPlanner", "SimplePlanner")
                        ]
                        if non_builtin:
                            should_prewarm = True
                            for p in non_builtin:
                                pm = type(p).__module__
                                if pm and pm not in ("__main__", "builtins"):
                                    preload_mods.append(pm)
                                ml = getattr(p, "_model_loader", None)
                                mdl = getattr(ml, "_model", None) if ml is not None else None
                                if mdl is not None:
                                    preload_torch = True
                                    mm = type(mdl).__module__
                                    if mm and mm not in ("__main__", "builtins"):
                                        preload_mods.append(mm)
                            if not preload_torch and "torch" in sys.modules:
                                preload_torch = any(getattr(p, "_model_loader", None) is not None for p in non_builtin)

                            class _PlannerHolder:
                                __slots__ = ("planner",)

                                def __init__(self, pl: AbstractPlanner) -> None:
                                    self.planner = pl

                            want_nuplan_map = _planner_may_use_map(
                                [_PlannerHolder(p) for p in non_builtin]  # type: ignore[list-item]
                            )
                elif "planner" in cfg.keys():
                    cfg_wants_cuda = False
                    for p_cfg in cfg.planner.values():
                        dev_cfg = (
                            p_cfg.get("device", None)
                            or p_cfg.get("_device_spec", None)
                            if hasattr(p_cfg, "get")
                            else None
                        )
                        if isinstance(dev_cfg, str) and dev_cfg.strip().lower().startswith("cuda"):
                            cfg_wants_cuda = True
                            break
                        if _is_ml_planner_config(p_cfg):
                            should_prewarm = True
                            preload_torch = True
                            want_nuplan_map = True
                    if cfg_wants_cuda:
                        should_prewarm = False
                if should_prewarm:
                    seen_gkey: set = set()
                    unique_gpkgs: List[str] = []
                    for sc in scenarios:
                        mr = getattr(sc, "_map_root", None)
                        mv = getattr(sc, "_map_version", None)
                        mn = getattr(sc, "_map_name", None)
                        if mr and mv and mn:
                            gk = (mr, mv, mn)
                            if gk not in seen_gkey:
                                seen_gkey.add(gk)
                                gp = resolve_local_gpkg_path(mr, mv, mn)
                                if gp:
                                    unique_gpkgs.append(gp)
                    n_cpu = os.cpu_count() or 8
                    prewarm_cow_zygote(
                        preload_torch=preload_torch,
                        preload_modules=sorted(set(preload_mods)),
                        gpkg_paths=unique_gpkgs,
                        preload_nuplan_map=bool(want_nuplan_map and unique_gpkgs),
                        cpp_threads=min(16, max(4, n_cpu // 2)),
                    )
        except Exception:
            pass

    metric_engines_map = {}
    if cfg.run_metric:
        logger.info("Building metric engines...")
        metric_engines_map = build_metrics_engines(cfg=cfg, scenarios=scenarios)
        logger.info("Building metric engines...DONE")
    else:
        logger.info("Metric engine is disable")

    logger.info("Building simulations from %d scenarios...", len(scenarios))

    fast_mode = is_fast_enabled()
    ego_ctrl_plan = compile_instantiate_plan(cfg.ego_controller) if fast_mode else None
    sim_time_plan = compile_instantiate_plan(cfg.simulation_time_controller) if fast_mode else None
    planner_plans = None
    if fast_mode and pre_built_planners is None and "planner" in cfg.keys():
        compiled_p = []
        all_ok = True
        for p_cfg in cfg.planner.values():
            if _is_ml_planner_config(p_cfg):
                all_ok = False
                break
            p_plan = compile_instantiate_plan(p_cfg)
            if p_plan is None:
                all_ok = False
                break
            p_cls = locate_cached(p_cfg._target_)
            compiled_p.append((p_plan, bool(getattr(p_cls, "requires_scenario", False))))
        if all_ok and compiled_p:
            planner_plans = compiled_p

    obs_plan = None
    obs_has_behavior_key = False
    current_obs_behavior = None
    obs_behavior_mutated = False
    exact_mode = is_exact_math_mode()
    orig_cfg_has_beh = "IDM_agents_behavior" in cfg.observation if hasattr(cfg.observation, "__contains__") else False
    orig_cfg_beh = cfg.observation["IDM_agents_behavior"] if orig_cfg_has_beh else None
    if fast_mode and not is_TorchModuleWrapper_config(cfg.observation):
        obs_has_behavior_key = fast_has_key(cfg.observation, "IDM_agents_behavior")
        if obs_has_behavior_key:
            current_obs_behavior = cfg.observation["IDM_agents_behavior"]
        obs_plan = compile_instantiate_plan(cfg.observation)
    orig_obs_has_behavior_key = obs_has_behavior_key
    orig_obs_behavior = current_obs_behavior

    has_sim_log_cb = "simulation_log_callback" in cfg.callback
    sim_log_cb_plan = (
        compile_instantiate_plan(cfg.callback["simulation_log_callback"])
        if (fast_mode and has_sim_log_cb)
        else None
    )
    sim_buf_dur = cfg.simulation_history_buffer_duration

    # Build a metric metadata file
    for scenario in scenarios:
        # Build planners
        if pre_built_planners is None:
            if planner_plans is not None:
                planners = [
                    p_plan(scenario=scenario) if req_scen else p_plan()
                    for p_plan, req_scen in planner_plans
                ]
            else:
                if "planner" not in cfg.keys():
                    raise KeyError(
                        'Planner not specified in config. Please specify a planner using "planner" field.'
                    )
                planners = build_planners(cfg.planner, scenario)
        else:
            planners = pre_built_planners

        for planner in planners:
            # Ego Controller
            ego_controller: AbstractEgoController = (
                ego_ctrl_plan(scenario=scenario)
                if ego_ctrl_plan is not None
                else instantiate(cfg.ego_controller, scenario=scenario)
            )

            # Simulation Manager
            simulation_time_controller: AbstractSimulationTimeController = (
                sim_time_plan(scenario=scenario)
                if sim_time_plan is not None
                else instantiate(cfg.simulation_time_controller, scenario=scenario)
            )
            if exact_mode:
                # math_exact: isolate per-scenario observation behavior (no cross-scenario leak)
                if obs_plan is not None:
                    current_obs_behavior = orig_obs_behavior
                    obs_has_behavior_key = orig_obs_has_behavior_key
                elif orig_cfg_has_beh:
                    cfg.observation["IDM_agents_behavior"] = orig_cfg_beh

            if "observation" in scenario.modification:
                new_beh = observation_modification_character_to_command.get(
                    scenario.modification["observation"], "Not_Valid_Observation"
                )
                if new_beh == "Not_Valid_Observation":
                    if obs_plan is None and not exact_mode:
                        cfg.observation["IDM_agents_behavior"] = new_beh
                    raise ValueError(
                        f"The option \"{scenario.modification['observation']}\" is not a valid option for Observation"
                    )
                if obs_plan is not None:
                    current_obs_behavior = new_beh
                    obs_has_behavior_key = True
                    if not exact_mode:
                        obs_behavior_mutated = True
                else:
                    cfg.observation["IDM_agents_behavior"] = new_beh

            # Perception
            if obs_plan is not None:
                if obs_has_behavior_key:
                    observations: AbstractObservation = obs_plan(
                        scenario=scenario, IDM_agents_behavior=current_obs_behavior
                    )
                else:
                    observations = obs_plan(scenario=scenario)
            else:
                observations = build_observations(cfg.observation, scenario=scenario)

            # Metric Engine
            metric_engine = metric_engines_map.get(scenario.scenario_type, None)
            if metric_engine is not None:
                stateful_callbacks = [
                    MetricCallback(
                        metric_engine=metric_engine, worker_pool=callbacks_worker
                    )
                ]
            else:
                stateful_callbacks = []

            if has_sim_log_cb:
                stateful_callbacks.append(
                    sim_log_cb_plan(worker_pool=callbacks_worker)
                    if sim_log_cb_plan is not None
                    else instantiate(
                        cfg.callback["simulation_log_callback"],
                        worker_pool=callbacks_worker,
                    )
                )

            # Construct simulation and manager
            simulation_setup = SimulationSetup(
                time_controller=simulation_time_controller,
                observations=observations,
                ego_controller=ego_controller,
                scenario=scenario,
            )

            simulation = Simulation(
                simulation_setup=simulation_setup,
                callback=MultiCallback(callbacks + stateful_callbacks),
                simulation_history_buffer_duration=sim_buf_dur,
            )
            simulations.append(SimulationRunner(simulation, planner))

    if exact_mode and obs_plan is None and orig_cfg_has_beh:
        cfg.observation["IDM_agents_behavior"] = orig_cfg_beh
    elif obs_behavior_mutated:
        cfg.observation["IDM_agents_behavior"] = current_obs_behavior

    logger.info("Building simulations...DONE!")
    return simulations
