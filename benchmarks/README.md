# Benchmarks

Full-scale closed-loop validation speed and accuracy comparison between unmodified upstream [`mh0797/interPlan`](https://github.com/mh0797/interPlan) (running on unmodified `nuplan-devkit`) and `interPlanX` (running on `nuplan-devkitX`) across `algo_exact` and `math_exact`.

## Setup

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

## Reproducing Locally

Run local speed and dual-mode parity benchmarks with [bench_interplan.py](bench_interplan.py):

```bash
python benchmarks/bench_interplan.py
```
