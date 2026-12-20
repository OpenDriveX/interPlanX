# Benchmarks

Full-scale closed-loop validation speed and accuracy comparison between unmodified upstream [`mh0797/interPlan`](https://github.com/mh0797/interPlan) (running on unmodified `nuplan-devkit`) and `interPlanX` (running on `nuplan-devkitX`) across `algo_exact` and `math_exact`.

## Full-Split Speed & Parity: Hardware-Adaptive Auto Defaults vs. Upstream Default

Comparison between unmodified upstream `interPlan` under its 100% default Hydra configuration (`worker=ray_distributed`, `threads_per_node=null` seeing all 144 host logical CPUs, no thread/affinity overrides) and `interPlanX` (`algo_exact`) under its default hardware-adaptive `SingleMachineParallelExecutor` (48 physical cores pinned, auto-resolved `32` forked city-grouped workers, `OMP_NUM_THREADS=1`, zero manual overrides) on dual Intel Xeon Platinum 8352V (72c/144t) servers with RAM-backed local storage.

| Benchmark Split | Scenarios | Upstream Default Outer Wall | `interPlanX` Outer / Inner Wall | Speedup (Outer / Inner) | Upstream Score | `interPlanX` Score |
|---|---:|---:|---:|---:|---:|---:|
| **`interplan10`** | 80 | 128.87 s | **9.51 s** / **8.51 s** | **13.55×** / **15.15×** | 0.3131 | 0.3131 |
| **`benchmark_scenarios`** | 335 | 348.96 s | **17.49 s** / **16.26 s** | **19.95×** / **21.46×** | 0.4445 | 0.4428 |
| **Union (`interplan10 ∪ benchmark335`)** | 338 | 354.13 s | **16.91 s** / **15.71 s** | **20.95×** / **22.54×** | 0.4408 | 0.4405 |

- Against the archived 96-worker upstream Union baseline (`427.41 s`), the 32-worker auto configuration reaches **27.21×** on inner wall time (`15.71 s`).
- Small score differences (`<= 1.7e-3`) on `benchmark_scenarios` come solely from upstream `lane_changes_to_goal` (`list(set(candidates))` tie ordering on `NuPlanLaneConnector`), which is kept unmodified to preserve upstream metric definitions.

## Dual-Mode Breakdown & 96-Worker Historical Comparison

### Setup

- Hardware: dual Intel Xeon Platinum 8352V (144 logical CPUs), 96 persistent city-grouped workers (`OMP_NUM_THREADS=1`, `PYTHONHASHSEED=1`)
- Dataset: full **interPlan** union of 338 unique scenarios (`interplan10`: 80 scenarios; `benchmark_scenarios`: 335 scenarios), lazy map loading
- Protocol: median of 3 repetitions under identical scenario manifests and worker harnesses

## End-to-End Speed (338 Scenarios, 96 Workers)

| Metric | Upstream | `algo_exact` (default) | `math_exact` |
|---|---:|---:|---:|
| Cold-to-done wall time | 397.69 s | 17.32 s [17.05..18.64] (**22.96×**) | 16.19 s [16.08..16.60] (**24.56×**) |
| Warm work wall time | 382.16 s | 9.87 s [9.39..10.76] (**38.73×**) | 9.02 s [8.46..9.08] (**42.37×**) |
| Total simulation + metric CPU | 19,517.9 s | 315.5 s (**61.86×**) | 262.5 s (**74.36×**) |
| Simulation / metric CPU | 18,952.6 / 565.2 s | 259.3 / 56.2 s (**10.05×** metric) | 211.1 / 51.4 s (**11.00×** metric) |
| Per-scenario median | 42.294 s | 0.739 s (**57.23×**) | 0.606 s (**69.76×**) |
| Official metric aggregator | 0.289 s | 0.052 s (**5.56×**) | 0.048 s (**5.98×**) |

## Accuracy and Parity

| Benchmark Split | Scenarios | Upstream Score | `algo_exact` Score | Score Diff (`algo - up`) | `math_exact` Score | Discrete Agreement (`algo`) |
|---|---:|---:|---:|---:|---:|---:|
| `benchmark_scenarios` | 335 | 0.444248 | 0.444957 | `+7.09e-04` | 0.540782 | 335 / 335 (100.00%) |
| `interplan10` | 80 | 0.311831 | 0.314801 | `+2.97e-03` | 0.208459 | 80 / 80 (100.00%) |
| Union (`interplan10 ∪ benchmark335`) | 338 | 0.440305 | 0.441008 | `+7.03e-04` | 0.535982 | 338 / 338 (100.00%) |

- Final ego pose error (`algo_exact` vs. upstream across all 338 scenarios): median `1.33e-06 m`, p95 `2.31e-05 m`, p99 `1.07e-04 m`, max `1.72e-04 m`.
- Repeat determinism across 3 runs: `0.0` maximum score drift in both `algo_exact` and `math_exact`.
- `math_exact` replaces upstream discrete IDM/kinematic approximations, polyline projection, and swept TTC quantization with continuous-time solvers, so its aggregate score differs from upstream and should be reported separately when publishing results.

## Latest End-to-End Optimization Pass (338 Scenarios, 96 Workers)

Same-harness 3-repeat median `[min..max]` comparison against prior baseline (`interPlanX@50457a5107` + `nuplan-devkitX@16bc6c33c3`) on the same dual Intel Xeon Platinum 8352V (144 logical CPUs) host with 96 persistent city-grouped `fork` workers (`OMP_NUM_THREADS=1`, `PYTHONHASHSEED=1`, deterministic per-scenario seeding). Cold-to-done wall time includes package import, Hydra composition, sequential scenario discovery, worker startup, warm simulation + metrics, `MetricFileCallback`, and `MetricAggregatorCallback`.

| Metric | Prior Baseline (`algo_exact`) | Current (`algo_exact`) | Prior Baseline (`math_exact`) | Current (`math_exact`) |
|---|---:|---:|---:|---:|
| Cold-to-done wall time | 39.06 s [38.75..39.18] | **13.12 s** [12.96..14.18] (**2.98×**) | 36.06 s [35.44..36.33] | **14.30 s** [13.63..14.35] (**2.52×**) |
| Scenario discovery wall time | 18.73 s [18.63..19.00] | **3.79 s** [3.74..4.01] (**4.94×**) | 17.46 s [17.28..17.78] | **4.02 s** [3.88..4.20] (**4.34×**) |
| Worker spawn ready time | 8.24 s [7.91..8.37] | **1.87 s** [1.75..2.32] (**4.40×**) | 8.25 s [8.24..8.49] | **2.50 s** [1.85..2.64] (**3.29×**) |
| Warm work wall time | 7.81 s [7.53..7.81] | **4.67 s** [4.32..4.97] (**1.67×**) | 6.05 s [6.03..6.29] | **4.84 s** [4.72..4.87] (**1.25×**) |
| `MetricFileCallback` wall time | 2.10 s [2.08..2.12] | **0.88 s** [0.76..0.96] (**2.38×**) | 1.95 s [1.78..1.97] | **0.83 s** [0.69..0.89] (**2.34×**) |
| Total simulation + metric CPU | 357.3 s | **217.0 s** (**1.65×**) | 298.5 s | **235.7 s** (**1.27×**) |
| Simulation / metric CPU | 289.8 / 68.3 s | **194.8 / 22.2 s** (**1.49× / 3.07×**) | 232.6 / 64.9 s | **215.2 / 20.6 s** (**1.08× / 3.16×**) |
| Per-scenario median / max | 0.811 / 4.085 s | **0.543 / 1.966 s** (**1.49× / 2.08×**) | 0.652 / 2.952 s | **0.606 / 1.788 s** (**1.08× / 1.65×**) |

### Parity Against Prior Baseline (All 338 Scenarios)

- **`algo_exact`**: aggregate union score `0.437911` (`benchmark_scenarios`: `0.441833`, `interplan10`: `0.308993`, `diff = -2.89e-14`), final pose med / p99 / max err `0.00e+00` / `6.99e-09` / `2.54e-08 m`, max non-`lane_changes_to_goal` metric diff `5.59e-11`, discrete agreement `338 / 338 (100.00%)`.
- **`math_exact`**: aggregate union score `0.534262` (`benchmark_scenarios`: `0.539047`, `interplan10`: `0.204319`, `diff = 0.00e+00`), final pose max err `0.00e+00 m`, max non-`lane_changes_to_goal` metric diff `0.00e+00`, boolean discrete agreement `338 / 338 (100.00%)`.
- **Repeat determinism (`PYTHONHASHSEED=1`, 3 runs)**: `0.00e+00` max pose and non-`lane_changes_to_goal` per-metric drift across all 338 scenarios in both `algo_exact` and `math_exact` (`agg_drift <= 5.55e-17` under `PYTHONHASHSEED=1`). Upstream `lane_changes_to_goal` (`list(set(candidates))` over `NuPlanLaneConnector`, which hashes by object address on 0.0-distance ties) is kept unmodified to preserve upstream metric definitions.

## Reproducing Locally

Run local speed and dual-mode parity benchmarks with [bench_interplan.py](bench_interplan.py):

```bash
python benchmarks/bench_interplan.py
```
