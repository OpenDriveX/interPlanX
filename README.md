<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.png">
    <img alt="interPlanX" src="docs/assets/logo-light.png" width="420">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/interPlanX/"><img src="https://img.shields.io/pypi/v/interPlanX" alt="PyPI" /></a>
  <img src="https://img.shields.io/badge/python-3.12+-important" alt="Python version" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="Apache-2.0 License" /></a>
  <a href="https://arxiv.org/abs/2404.07569"><img src="https://img.shields.io/badge/arXiv-2404.07569-b31b1b.svg" alt="interPlan Paper" /></a>
</p>

<p align="center">
  <img alt="interPlanX full closed-loop speed comparison" src="docs/assets/benchmark.png" width="680"><br>
  <sub>Full benchmark_scenarios (335) &amp; interplan10 (80), IDM+MOBIL, 48-core CPU · 100% discrete parity · <a href="benchmarks/README.md">Full methodology, tuned baselines, external models &amp; parity &rarr; benchmarks/README.md</a></sub>
</p>

## interPlanX: Fast, Exact Benchmark for Interactive Closed-Loop Planning

`interPlanX` is a drop-in fork of [`mh0797/interPlan`](https://github.com/mh0797/interPlan) built on `nuplan-devkitX` with a native C++ simulation engine for closed-loop evaluation on modified long-tail nuPlan scenarios.

- **Fast**: [up to 142.8x faster end-to-end](benchmarks/README.md) closed-loop evaluation
- **Interactive long-tail scenarios**: covers lane changes across traffic densities, jaywalkers, construction zones, parked vehicles, and accident sites
- **Drop-in compatible**: keeps `import interplan`, Hydra configs, `interplan-sim`, and existing nuPlan and tuPlan planners unchanged
- **Dual numerical modes**: reproduces upstream discrete metric decisions (`100%` agreement) in `algo_exact`, or switches to continuous-time solvers in `math_exact`

See [scripts/](scripts/) for baseline launch scripts or [benchmarks/README.md](benchmarks/README.md) for per-split timing and parity numbers.

## Execution modes

`interPlanX` inherits dual-mode execution from `nuplan-devkitX` with automatic worker propagation and isolated per-mode caches:

- `algo_exact`: matches upstream algorithms and discrete outcomes across every scenario.
- `math_exact`: replaces discrete approximations with continuous-time IDM ODE integration and exact polyline arc-length projection.

Switch modes via Hydra (`math_mode=math_exact`), environment variable (`NUPLAN_MATH_MODE=math_exact`), or Python context manager:

```python
from interplan.planning.utils.math_mode import math_mode

with math_mode("math_exact"):
    ...
```

## Installation

```bash
# With uv
uv pip install interPlanX

# Or pip
pip install interPlanX

# With optional ML extras
pip install "interPlanX[ml]"
```

Configure the nuPlan dataset paths (`NUPLAN_DATA_ROOT`, `NUPLAN_MAPS_ROOT`, and `NUPLAN_EXP_ROOT`) before running simulations.

## Usage

Run closed-loop evaluation via `interplan-sim` (or `python -m interplan.planning.script.run_simulation`). Use `scenario_filter=interplan10` for the 80-scenario paper split, or `scenario_filter=benchmark_scenarios` for the 335-scenario benchmark split:

```bash
interplan-sim \
  +simulation=default_interplan_benchmark \
  planner=idm_mobil_planner \
  scenario_filter=interplan10 \
  experiment_name=interplan_idm_mobil \
  'hydra.searchpath=[pkg://interplan.planning.script.config.common,pkg://interplan.planning.script.config.simulation,pkg://interplan.planning.script.experiments,pkg://nuplan.planning.script.config.common,pkg://nuplan.planning.script.config.simulation,pkg://nuplan.planning.script.experiments]'
```

Append `math_mode=math_exact` for continuous-time reference evaluation. Baseline launch scripts live in [scripts/](scripts/), and full validation timings and parity details are in [benchmarks/README.md](benchmarks/README.md).

## Acknowledgments

- [interPlan](https://github.com/mh0797/interPlan)
- [nuplan-devkitX](https://github.com/OpenDriveX/nuplan-devkitX)
- [nuplan-devkit](https://github.com/motional/nuplan-devkit)

## License

Upstream [`mh0797/interPlan`](https://github.com/mh0797/interPlan) and this fork are licensed under the [Apache License, Version 2.0](LICENSE); the nuPlan dataset retains its original license.

```bibtex
@inproceedings{Hallgarten2024interPlan,
  author    = {Marcel Hallgarten and Julian Zapata and Martin Stoll and Katrin Renz and Andreas Zell},
  title     = {Can Vehicle Motion Planning Generalize to Realistic Long-tail Scenarios?},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  note      = {arXiv:2404.07569},
  year      = {2024},
}
```
