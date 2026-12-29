import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import hydra
from nuplan.common.utils.s3_utils import is_s3_path
from nuplan.common.utils.seed import seed_everything
from nuplan.planning.script import utils as _nuplan_script_utils
from nuplan.planning.script.builders.simulation_callback_builder import (
    build_callbacks_worker,
    build_simulation_callbacks,
)
from nuplan.planning.script.run_simulation import clean_up_s3_artifacts
from nuplan.planning.script.utils import set_default_path, set_up_common_builder
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from omegaconf import DictConfig, OmegaConf

from interplan.planning.script.builders.benchmark_simulation_builder import build_simulations
from interplan.planning.utils.math_mode import (
    apply_math_mode_from_cfg,
    enable_fast_yaml_loader,
)
from interplan.planning.utils.modifications_preprocessing import (
    preprocess_scenario_filter,
)

enable_fast_yaml_loader()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# If set, use the env. variable to overwrite the default dataset and experiment paths
set_default_path()

os.environ["NUPLAN_SIMULATION_ALLOW_ANY_BUILDER"] = "1"


@hydra.main(
    config_path="pkg://nuplan.planning.script.config.simulation",
    config_name="default_simulation",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    """
    Execute all available challenges simultaneously on the same scenario. Calls run_simulation to allow planner to
    be specified via config or directly passed as argument.
    :param cfg: Configuration that is used to run the experiment.
        Already contains the changes merged from the experiment's config to default config.
    """
    assert (
        cfg.simulation_log_main_path is None
    ), "Simulation_log_main_path must not be set when running simulation."

    # Proprocess token Names
    preprocess_scenario_filter(cfg)

    # Execute simulation with preconfigured planner(s).
    run_simulation(cfg=cfg)

    if is_s3_path(Path(cfg.output_dir)):
        clean_up_s3_artifacts()

def run_simulation(cfg: DictConfig, planners: Optional[Union[AbstractPlanner, List[AbstractPlanner]]] = None) -> None:
    """
    Execute all available challenges simultaneously on the same scenario. Helper function for main to allow planner to
    be specified via config or directly passed as argument.
    :param cfg: Configuration that is used to run the experiment.
        Already contains the changes merged from the experiment's config to default config.
    :param planners: Pre-built planner(s) to run in simulation. Can either be a single planner or list of planners.
    """
    with apply_math_mode_from_cfg(cfg):
        # Fix random seed
        seed_everything(cfg.seed, workers=True)

        profiler_name = 'building_simulation'
        common_builder = set_up_common_builder(cfg=cfg, profiler_name=profiler_name)

        # Build simulation callbacks
        callbacks_worker_pool = build_callbacks_worker(cfg)
        callbacks = build_simulation_callbacks(cfg=cfg, output_dir=common_builder.output_dir, worker=callbacks_worker_pool)

        # Remove planner from config to make sure run_simulation does not receive multiple planner specifications.
        if planners and 'planner' in cfg.keys():
            logger.info('Using pre-instantiated planner. Ignoring planner in config')
            OmegaConf.set_struct(cfg, False)
            cfg.pop('planner')
            OmegaConf.set_struct(cfg, True)

        # Construct simulations
        if isinstance(planners, AbstractPlanner):
            planners = [planners]

        runners = build_simulations(
            cfg=cfg,
            callbacks=callbacks,
            worker=common_builder.worker,
            pre_built_planners=planners,
            callbacks_worker=callbacks_worker_pool,
        )

        if common_builder.profiler:
            # Stop simulation construction profiling
            common_builder.profiler.save_profiler(profiler_name)

        logger.info('Running simulation...')
        t_sim0 = time.perf_counter()
        _nuplan_script_utils.run_runners(
            runners=runners, common_builder=common_builder, cfg=cfg, profiler_name='running_simulation'
        )
        sim_wall_s = time.perf_counter() - t_sim0
        logger.info('Finished running simulation!')
        if bool(cfg.get("trackio", False)):
            _log_simulation_summary_to_trackio(
                cfg=cfg,
                output_dir=common_builder.output_dir,
                num_runners=len(runners),
                wall_s=sim_wall_s,
            )


def _collect_aggregator_summary(output_dir: Union[str, Path]) -> Dict[str, Any]:
    """Read aggregated metric parquet summaries under ``output_dir/aggregator_metric`` if present."""
    summary: Dict[str, Any] = {}
    agg_dir = Path(output_dir) / "aggregator_metric"
    if not agg_dir.is_dir():
        return summary
    try:
        import pandas as pd
    except ImportError:
        return summary
    for pq_path in sorted(agg_dir.glob("*.parquet")):
        try:
            df = pd.read_parquet(pq_path)
        except Exception:
            continue
        if df.empty:
            continue
        stem = pq_path.stem
        if "scenario" in df.columns and "score" in df.columns:
            final_rows = df.loc[df["scenario"] == "final_score", "score"]
            if not final_rows.empty:
                summary[f"aggregator/{stem}/final_score"] = float(final_rows.iloc[0])
        elif "metric_score" in df.columns:
            vals = df["metric_score"].dropna()
            if not vals.empty:
                summary[f"aggregator/{stem}/mean_score"] = float(vals.mean())
    return summary


def _log_simulation_summary_to_trackio(
    *,
    cfg: DictConfig,
    output_dir: Union[str, Path],
    num_runners: int,
    wall_s: float,
) -> Optional[Dict[str, Any]]:
    """Opt-in exit hook logging interPlanX simulation summary metrics to local Trackio."""
    if not bool(cfg.get("trackio", False)):
        return None
    from interplan.tracking import log_eval_summary_trackio

    metrics: Dict[str, Any] = {
        "eval/num_runners": int(num_runners),
        "eval/wall_s": round(float(wall_s), 6),
    }
    metrics.update(_collect_aggregator_summary(output_dir))
    return log_eval_summary_trackio(
        metrics,
        enabled=True,
        project=str(cfg.get("trackio_project", None) or "interplanx-eval"),
        run_name=cfg.get("trackio_run_name", None) or cfg.get("experiment_name", None),
        trackio_dir=cfg.get("trackio_dir", None),
        fallback_dir=Path(output_dir) / "trackio",
        config={
            "experiment_name": cfg.get("experiment_name", None),
            "seed": cfg.get("seed", None),
            "output_dir": str(output_dir),
            "num_runners": int(num_runners),
        },
    )

if __name__ == "__main__":
    main()
