# Changelog

## [0.3.0](https://github.com/OpenDriveX/interPlanX/compare/v0.2.1...v0.3.0) (2026-12-29)


### Features

* **eval,tracking:** add C++20 closed-loop sim & metrics engine, CoW zygote/multi-GPU custom-model acceleration, and opt-in local Trackio summaries ([cc5a594](https://github.com/OpenDriveX/interPlanX/commit/cc5a594c1f85b3f36b889aeb72df78476ab8e307))


### Bug Fixes

* **sim,external:** resolve C++20 SpatialGrid/LQR/corridor invariants, MOBIL terminal waypoint & red-light parity, and strict DetectionsTracks external-model checks ([cc5a594](https://github.com/OpenDriveX/interPlanX/commit/cc5a594c1f85b3f36b889aeb72df78476ab8e307))


### Performance Improvements

* **sim,external:** accelerate IDM/MOBIL, modifier, aggregator, and custom-model evaluation up to 342x end-to-end on full 335-scenario benchmark ([cc5a594](https://github.com/OpenDriveX/interPlanX/commit/cc5a594c1f85b3f36b889aeb72df78476ab8e307))


### Documentation

* **benchmarks:** refresh transparent speed card and exclusive-hardware 335-scenario community benchmark report ([cc5a594](https://github.com/OpenDriveX/interPlanX/commit/cc5a594c1f85b3f36b889aeb72df78476ab8e307))


### Build System & Dependencies

* **ci,deps:** enable 4-platform cibuildwheel native wheel publishing and upgrade nuplan-devkitX&gt;=0.3.0 ([cc5a594](https://github.com/OpenDriveX/interPlanX/commit/cc5a594c1f85b3f36b889aeb72df78476ab8e307))

## [0.2.1](https://github.com/OpenDriveX/interPlanX/compare/v0.2.0...v0.2.1) (2026-12-20)


### Features

* **typing:** add PEP 561 py.typed marker, cross-platform PR CI, and SHA-pinned Actions ([#2](https://github.com/OpenDriveX/interPlanX/issues/2)) ([6d1484a](https://github.com/OpenDriveX/interPlanX/commit/6d1484a682063c9a125deed72068c86dfc869e60))
