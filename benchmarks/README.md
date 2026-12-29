# Benchmarks

Full-split closed-loop speed and numerical parity comparison between unmodified upstream [`mh0797/interPlan`](https://github.com/mh0797/interPlan) (running on unmodified `nuplan-devkit`) and `interPlanX` (running on `nuplan-devkitX`) across both official peer splits (`benchmark_scenarios` 335 and `interplan10` 80).

## 1. Environment & Methodology

- **CPU hardware**: 48 pinned physical cores (balanced across NUMA 0/1) on dual Intel Xeon Platinum 8352V (72c/144t) with RAM-backed local storage; host background load `< 1.1%` on selected cores.
- **GPU hardware**: single 100% exclusive NVIDIA GeForce RTX 4090 (24 GiB), verified by a continuous GPU process watchdog (`foreign_poll_hits == 0`, `CLEAN_PASS`).
- **Software & commits**: Python 3.13, PyTorch 2.16.0+cu132; `interPlanX` (`5b5fbc1`) + `nuplan-devkitX` (`cfc0ce0`) vs. unmodified `mh0797/interPlan` + `motional/nuplan-devkit`.
- **Protocol**: `benchmark_scenarios` (335 scenarios, unbalanced micro-average) and `interplan10` (80 scenarios, 8 classes × 10 balanced) are always reported separately and never mixed. CPU results for `interPlanX` are medians of 3 repetitions; Upstream Default uses unmodified Hydra defaults (`worker=ray_distributed`), and Upstream Tuned adds `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and matched worker count.

## 2. Full-Split Closed-Loop Speed & Parity (Built-in `IDM+MOBIL`, 48-Core CPU)

### Primary Out-of-the-Box & Tuned Comparison

| Official Split | Scenarios | Upstream Default Outer / Inner | Upstream Tuned Outer / Inner | `interPlanX` (`auto`) Outer / Inner | Speedup vs. Default (Outer / Inner) | Speedup vs. Tuned (Outer / Inner) | Score (Default / Tuned / X) | Discrete Agreement (vs. Default) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`benchmark_scenarios`** | 335 | 422.19 s / 399.07 s | 374.46 s / 366.07 s | **2.96 s** / **1.84 s** | **142.78×** / **217.00×** | **126.63×** / **199.06×** | 0.445099 / 0.443111 / 0.444632 | **335 / 335 (100%)** |
| **`interplan10`** | 80 | 173.86 s / 154.58 s | 152.10 s / 143.19 s | **2.81 s** / **1.89 s** | **61.92×** / **81.70×** | **54.17×** / **75.68×** | 0.314075 / 0.314435 / 0.312192 | **80 / 80 (100%)** |

### Stage Breakdown (Scenario Build vs. Simulation + Metrics)

| Official Split | Upstream Default (Build / Sim+Metrics) | Upstream Tuned (Build / Sim+Metrics) | `interPlanX` (Build / Sim+Metrics) | Build Speedup (vs. Tuned) | Sim+Metrics Speedup (vs. Tuned) |
|---|---:|---:|---:|---:|---:|
| **`benchmark_scenarios`** (335) | 88.82 s / 297.77 s | 85.70 s / 270.65 s | **0.21 s** / **0.85 s** | **402.4×** | **319.5×** |
| **`interplan10`** (80) | 59.35 s / 82.73 s | 58.21 s / 75.45 s | **0.16 s** / **0.90 s** | **368.4×** | **83.7×** |

### Parity Note on Upstream Tie-Breaking

On `benchmark_scenarios`, `interPlanX` matches upstream Default to `Δ = -0.000467` (`335/335` 100% discrete agreement, `p99_abs_diff = 0.0`). Residual continuous differences (`±0.05214 = 4/20 × 0.2607` on rare 0.0-distance tie scenarios) originate from unmodified upstream `LaneChangesToGoalStatistics` iterating over `list(set(candidates))` in Python hash-randomized order—causing upstream Default vs. upstream Tuned itself to differ by `0.05214` and up to `0.709` on stochastic cone yaw. `interPlanX` resolves lane-connector ties deterministically by `(fde, sde, id)`. Comparing `INTERPLAN_CPP=1` vs. `INTERPLAN_CPP=0` on `interplan10` matches `79/80` bit-exact (the remaining scenario differs by `-0.000140` from upstream's unseeded `np.random.uniform` construction-cone yaw).

## 3. External & Public Open-Source Neural Models (Exclusive RTX 4090, 12 Workers)

Both upstream and `interPlanX` run identical unmodified PyTorch model code and weights with authentic `DetectionsTracks` observations (zero compatibility shims).

| Workload | Split (Scenarios) | Upstream Tuned Inner / Outer (Build) | `interPlanX` Inner / Outer (Build) | E2E Speedup (Inner / Outer) | Build Speedup | Score (Up / X) | Parity |
|---|---|---:|---:|---:|---:|---:|---|
| Custom PyTorch Neural Planner | `benchmark_scenarios` (335) | 559.24 s / 566.50 s (37.94 s) | **30.63 s** / **33.22 s** (**0.31 s**) | **18.26×** / **17.05×** | **123.57×** | 0.046670 / 0.046203 | `332 / 335 <= 1e-6` (3 `set()` ties) |
| Custom PyTorch Neural Planner | `interplan10` (80) | 126.85 s / 132.88 s (15.60 s) | **18.86 s** / **21.47 s** (**0.12 s**) | **6.73×** / **6.19×** | **132.22×** | 0.081074 / 0.075860 | `72 / 80 <= 1e-6` (8 `set()` ties) |
| [`ZhengYinan-AIR/Diffusion-Planner`](https://github.com/ZhengYinan-AIR/Diffusion-Planner) | `benchmark_scenarios` (335) | 2,679.82 s / 2,687.76 s (37.39 s) | **2,154.55 s** / **2,157.13 s** (**0.31 s**) | **1.24×** / **1.25×** | **121.40×** | 0.532833 / 0.525144 | Model diffusion sampling dominates |
| [`ZhengYinan-AIR/Diffusion-Planner`](https://github.com/ZhengYinan-AIR/Diffusion-Planner) | `interplan10` (80) | 627.39 s / 634.22 s (15.75 s) | **530.36 s** / **532.94 s** (**0.12 s**) | **1.18×** / **1.19×** | **134.57×** | 0.248258 / 0.246429 | Model diffusion sampling dominates |

- **Non-model engine breakdown (`Diffusion-Planner`, controlled 8-scenario sequential run on exclusive RTX 4090)**:
  - Upstream Tuned: `607.85 s` inner = `477.07 s` model GPU + `130.78 s` non-model simulator/metrics.
  - `interPlanX` (`auto`): `359.79 s` inner = `353.97 s` model GPU + **`5.82 s`** non-model simulator/metrics (**`1.69×`** E2E, **`22.49×`** non-model engine).

## 4. Dual-Mode (`math_exact`)

| Official Split | `algo_exact` Outer Wall / Score | `math_exact` Outer Wall / Score |
|---|---:|---:|
| **`benchmark_scenarios`** (335) | 2.96 s / 0.444632 | 10.55 s / 0.527341 |
| **`interplan10`** (80) | 2.81 s / 0.312192 | 5.68 s / 0.191997 |

`math_exact` replaces upstream discrete IDM/kinematic approximations, polyline projection, and swept TTC quantization with continuous-time solvers; report `math_exact` scores separately from upstream baselines.

## 5. Reproducing Locally

```bash
# Local speed and dual-mode parity benchmark
python benchmarks/bench_interplan.py

# Full benchmark_scenarios (335) evaluation
interplan-sim \
  +simulation=default_interplan_benchmark \
  planner=idm_mobil_planner \
  scenario_filter=benchmark_scenarios \
  experiment_name=interplan_335 \
  'hydra.searchpath=[pkg://interplan.planning.script.config.common,pkg://interplan.planning.script.config.simulation,pkg://interplan.planning.script.experiments,pkg://nuplan.planning.script.config.common,pkg://nuplan.planning.script.config.simulation,pkg://nuplan.planning.script.experiments]'
```
