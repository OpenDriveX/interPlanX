import logging
import pathlib
from typing import Any, Callable, Dict, List, Optional, Tuple

from hydra.utils import instantiate
from nuplan._fast.config import is_fast_enabled
from nuplan._fast.hydra_fast import compile_instantiate_plan
from nuplan.planning.metrics.abstract_metric import AbstractMetricBuilder
from nuplan.planning.metrics.metric_engine import MetricsEngine
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)


def build_high_level_metric(cfg: DictConfig, base_metrics: Dict[str, AbstractMetricBuilder]) -> AbstractMetricBuilder:
    """
    Build a high level metric.
    :param cfg: High level metric config.
    :param base_metrics: A dict of base metrics.
    :return A high level metric.
    """
    # Copy before popping so shared DictConfig entries are never mutated across scenario types
    cfg = cfg.copy()
    OmegaConf.set_struct(cfg, False)
    required_metrics: Dict[str, str] = cfg.pop('required_metrics', {})
    OmegaConf.set_struct(cfg, True)

    metric_params = {}
    for metric_param, metric_name in required_metrics.items():
        metric_params[metric_param] = base_metrics[metric_name]

    return instantiate(cfg, **metric_params)


def build_metrics_engines(cfg: DictConfig, scenarios: List[AbstractScenario]) -> Dict[str, MetricsEngine]:
    """
    Build a metric engine for each different scenario type.
    :param cfg: Config.
    :param scenarios: list of scenarios for which metrics should be build.
    :return Dict of scenario types to metric engines.
    """
    main_save_path = pathlib.Path(cfg.output_dir) / cfg.metric_dir

    # Metrics selected by user
    selected_metrics = cfg.selected_simulation_metrics
    if isinstance(selected_metrics, str):
        selected_metrics = [selected_metrics]

    simulation_metrics = cfg.simulation_metric
    low_level_metrics: DictConfig = simulation_metrics.get('low_level', {})
    high_level_metrics: DictConfig = simulation_metrics.get('high_level', {})

    fast_mode = is_fast_enabled()
    low_plan_cache: Dict[int, Optional[Callable[..., Any]]] = {}
    high_plan_cache: Dict[int, Tuple[Optional[Callable[..., Any]], Dict[str, str]]] = {}

    metric_engines = {}
    for scenario in scenarios:
        # If we already have the engine for the specific scenario type, we can skip it
        if scenario.scenario_type in metric_engines:
            continue
        # Metrics
        metric_engine = MetricsEngine(main_save_path=main_save_path)

        scenario_type = scenario.scenario_type
        scenario_metrics: DictConfig = simulation_metrics.get(scenario_type, {})
        if fast_mode:
            metrics_in_scope: Dict[str, Any] = {k: low_level_metrics[k] for k in low_level_metrics.keys()}
            high_level_metric_in_scope: Dict[str, Any] = {k: high_level_metrics[k] for k in high_level_metrics.keys()}
            for key in scenario_metrics.keys():
                value = scenario_metrics[key]
                if value.get("required_metrics", None):
                    high_level_metric_in_scope[key] = value
                else:
                    metrics_in_scope[key] = value
        else:
            metrics_in_scope = low_level_metrics.copy()
            high_level_metric_in_scope = high_level_metrics.copy()

            # Add scenario metrics to high/low level metrics
            OmegaConf.set_struct(metrics_in_scope, False)
            OmegaConf.set_struct(high_level_metric_in_scope, False)
            for key, value in scenario_metrics.items():
                if value.get("required_metrics", None):
                    high_level_metric_in_scope.update({key: value})
                else:
                    metrics_in_scope.update({key: value})
            OmegaConf.set_struct(metrics_in_scope, True)
            OmegaConf.set_struct(high_level_metric_in_scope, True)

        # We either pick the selected metrics if any is specified, or all metrics
        if selected_metrics is not None:
            metrics_in_scope = {
                metric_name: metrics_in_scope[metric_name]
                for metric_name in selected_metrics
                if metric_name in metrics_in_scope
            }
            high_level_metric_in_scope = {
                metric_name: high_level_metric_in_scope[metric_name]
                for metric_name in selected_metrics
                if metric_name in high_level_metric_in_scope
            }
        if fast_mode:
            base_metrics: Dict[str, AbstractMetricBuilder] = {}
            for metric_name, metric_config in metrics_in_scope.items():
                cid = id(metric_config)
                if cid not in low_plan_cache:
                    low_plan_cache[cid] = compile_instantiate_plan(metric_config)
                plan = low_plan_cache[cid]
                base_metrics[metric_name] = plan() if plan is not None else instantiate(metric_config)
        else:
            base_metrics = {
                metric_name: instantiate(metric_config) for metric_name, metric_config in metrics_in_scope.items()
            }

        for metric in base_metrics.values():
            metric_engine.add_metric(metric)

        # Add high level metrics
        for metric_name, metric in high_level_metric_in_scope.items():
            if fast_mode:
                cid = id(metric)
                cached_hl = high_plan_cache.get(cid)
                if cached_hl is None:
                    req_raw = metric.get('required_metrics', None) if isinstance(metric, (dict, DictConfig)) else None
                    req_dict: Dict[str, str] = (
                        {str(k): str(req_raw[k]) for k in req_raw.keys()} if req_raw is not None else {}
                    )
                    hl_plan = compile_instantiate_plan(metric, exclude_keys=("required_metrics",))
                    cached_hl = (hl_plan, req_dict)
                    high_plan_cache[cid] = cached_hl
                hl_plan, req_dict = cached_hl
                if hl_plan is not None:
                    metric_params = {mp: base_metrics[mn] for mp, mn in req_dict.items()}
                    high_level_metric = hl_plan(**metric_params)
                else:
                    high_level_metric = build_high_level_metric(cfg=metric.copy(), base_metrics=base_metrics)
            else:
                high_level_metric = build_high_level_metric(cfg=metric.copy(), base_metrics=base_metrics)
            metric_engine.add_metric(high_level_metric)

            # Add the high-level metric to the base metrics, so that other high-level metrics can reuse it
            base_metrics[metric_name] = high_level_metric

        metric_engines[scenario_type] = metric_engine

    return metric_engines
