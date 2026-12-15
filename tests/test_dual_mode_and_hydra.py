"""Tests for packaging, Hydra config passthrough, CSafeLoader, and dual-mode cache isolation."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

import hydra
import omegaconf._utils as oc_utils
import pytest
import yaml
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from omegaconf import OmegaConf

import interplan
from interplan.planning.script import run_simulation as interplan_run_sim
from interplan.planning.simulation.interplan_simulation import Simulation
from interplan.planning.utils.math_mode import (
    MATH_MODE_ALGO_EXACT,
    MATH_MODE_MATH_EXACT,
    apply_math_mode_from_cfg,
    get_math_mode,
    is_algo_exact_mode,
    is_math_exact_mode,
    math_mode,
    resolve_math_mode_from_cfg,
)
from tests._fixtures import make_ego


def test_drop_in_import_from_installed_wheel():
    """Top-level `import interplan` resolves cleanly without checkout-root shadowing."""
    assert hasattr(interplan, "__file__")
    p = Path(interplan.__file__).resolve()
    assert p.name == "__init__.py"
    assert "site-packages" in str(p) or "src/interplan" in str(p)


def test_omegaconf_uses_csafeloader():
    """Importing interplan simulation entry points installs PyYAML CSafeLoader on OmegaConf."""
    assert interplan_run_sim is not None
    loader_cls = oc_utils.get_yaml_loader()
    if hasattr(yaml, "CSafeLoader"):
        assert issubclass(loader_cls, yaml.CSafeLoader)


def test_hydra_compose_default_benchmark_and_math_mode_override():
    """Hydra composes default_interplan_benchmark and forwards math_mode overrides."""
    searchpath = (
        "hydra.searchpath=["
        "pkg://interplan.planning.script.config.common,"
        "pkg://interplan.planning.script.config.simulation,"
        "pkg://interplan.planning.script.experiments,"
        "pkg://nuplan.planning.script.config.common,"
        "pkg://nuplan.planning.script.config.simulation,"
        "pkg://nuplan.planning.script.experiments"
        "]"
    )
    with hydra.initialize_config_module(
        version_base=None, config_module="nuplan.planning.script.config.simulation"
    ):
        cfg_default = hydra.compose(
            config_name="default_simulation",
            overrides=[
                searchpath,
                "+simulation=default_interplan_benchmark",
                "planner=idm_mobil_planner",
                "scenario_filter=interplan10",
                "experiment_name=test_default",
            ],
        )
        assert cfg_default.math_mode is None
        assert resolve_math_mode_from_cfg(cfg_default) is None
        assert len(cfg_default.scenario_filter.scenario_tokens) == 80

        cfg_exact = hydra.compose(
            config_name="default_simulation",
            overrides=[
                searchpath,
                "+simulation=default_interplan_benchmark",
                "math_mode=math_exact",
                "planner=idm_mobil_planner",
                "scenario_filter=interplan10",
                "experiment_name=test_exact",
            ],
        )
        assert cfg_exact.math_mode == "math_exact"
        assert resolve_math_mode_from_cfg(cfg_exact) == MATH_MODE_MATH_EXACT


def test_apply_math_mode_from_cfg_propagates_env_and_restores(monkeypatch):
    """apply_math_mode_from_cfg sets NUPLAN_MATH_MODE env var for worker pools and restores on exit."""
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.delenv("NUPLAN_MATH_MODE", raising=False)
    assert get_math_mode() == MATH_MODE_ALGO_EXACT
    assert is_algo_exact_mode()
    assert not is_math_exact_mode()

    cfg = OmegaConf.create({"math_mode": "math_exact"})
    with apply_math_mode_from_cfg(cfg) as active:
        assert active == MATH_MODE_MATH_EXACT
        assert os.environ["NUPLAN_MATH_MODE"] == MATH_MODE_MATH_EXACT
        assert get_math_mode() == MATH_MODE_MATH_EXACT
        assert is_math_exact_mode()

    assert "NUPLAN_MATH_MODE" not in os.environ
    assert get_math_mode() == MATH_MODE_ALGO_EXACT

    # Invalid mode raises cleanly
    with pytest.raises(ValueError):
        resolve_math_mode_from_cfg(OmegaConf.create({"math_mode": "invalid_mode"}))


def test_simulation_goal_reached_cross_mode_cache_isolation(monkeypatch):
    """Simulation.goal_reached isolates goal-progress caches cleanly across algo_exact and math_exact."""
    monkeypatch.setenv("NUPLAN_FAST", "1")
    vp = get_pacifica_parameters()
    sim = object.__new__(Simulation)
    scen = MagicMock()
    scen.modified_expert_trajectory = [StateSE2(664000.0 + k * 5.0, 3997200.0 + 0.01 * k, 0.0) for k in range(40)]
    scen.get_mission_goal.return_value = StateSE2(664150.0, 3997200.3, 0.0)
    sim._scenario = scen
    sim._cached_expert_traj_ref = None
    sim._cached_expert_traj_sig = None
    sim._cached_expert_linestring = None
    sim._cached_expert_xy = None
    sim._cached_goal_progress = {}

    ego_before = make_ego(664120.0, 3997200.24, 0.0, 8.0, 0, vp)
    ego_after = make_ego(664155.0, 3997200.31, 0.0, 8.0, 100_000, vp)

    with math_mode("algo_exact"):
        assert sim.goal_reached(ego_before) is False
        assert sim.goal_reached(ego_after) is True
        algo_keys = [k for k in sim._cached_goal_progress if k[0] is False]
        exact_keys = [k for k in sim._cached_goal_progress if k[0] is True]
        assert len(algo_keys) == 1
        assert len(exact_keys) == 0

    with math_mode("math_exact"):
        assert sim.goal_reached(ego_before) is False
        assert sim.goal_reached(ego_after) is True
        exact_keys = [k for k in sim._cached_goal_progress if k[0] is True]
        assert len(exact_keys) == 1

    # Verify both mode caches remain distinct and populated
    assert {k[0] for k in sim._cached_goal_progress} == {False, True}
    val_algo = sim._cached_goal_progress[algo_keys[0]]
    val_exact = sim._cached_goal_progress[exact_keys[0]]
    assert abs(val_algo - val_exact) < 1e-8


def test_no_pytorch_lightning_or_removed_nuplan_deps() -> None:
    """Verify interPlanX and installed nuplan-devkitX are free of pytorch-lightning and removed deps."""
    import ast
    import importlib.metadata as md

    from nuplan._fast.geometry_cpp import get_fast_sim_cpp

    banned = {"pytorch_lightning", "sqlalchemy", "joblib", "cachetools", "typer", "rich"}
    root = Path(interplan.__file__).resolve().parent
    offenders: list[str] = []
    for py_file in sorted(root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in banned:
                        offenders.append(f"{py_file.relative_to(root)}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in banned:
                    offenders.append(f"{py_file.relative_to(root)}:{node.lineno}:{node.module}")
    assert offenders == [], f"Unexpected banned imports in interplan: {offenders}"

    reqs = [r.lower() for r in (md.requires("interPlanX") or [])]
    assert not any("pytorch-lightning" in r for r in reqs), f"pytorch-lightning still in interPlanX metadata: {reqs}"

    cpp = get_fast_sim_cpp()
    assert cpp is not None
    ver = tuple(int(p) for p in cpp.sqlite_bridge_version().split(".")[:3])
    assert ver >= (3, 55, 0)
