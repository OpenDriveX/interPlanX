"""Wave 5 tests for opt-in local-only Trackio evaluation summary telemetry in interPlanX."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import tomllib
from nuplan.planning.simulation.runner.abstract_runner import RunnerReport
from omegaconf import OmegaConf

from interplan._fast.native_runner import summarize_native_reports
from interplan.planning.script.run_simulation import (
    _collect_aggregator_summary,
    _log_simulation_summary_to_trackio,
)
from interplan.tracking import (
    _TRACKIO_DIR_MODULES,
    flatten_numeric_metrics,
    log_eval_summary_trackio,
    sync_trackio_dir,
    validate_local_only_trackio,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_SCRIPT = REPO_ROOT / "benchmarks" / "bench_interplan.py"


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("bench_interplan_w5_mod", BENCH_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _install_fake_trackio(monkeypatch: pytest.MonkeyPatch, stale_dir: Path):
    """Install a lightweight fake trackio 0.47.1 module hierarchy for offline/no-extra unit tests."""
    calls: dict[str, list] = {"init": [], "log": [], "finish": [], "env_on_init": []}

    root_mod = types.ModuleType("trackio")
    root_mod.TRACKIO_DIR = stale_dir  # type: ignore[attr-defined]

    submods: dict[str, types.ModuleType] = {"trackio": root_mod}
    for name in _TRACKIO_DIR_MODULES[1:]:
        m = types.ModuleType(name)
        m.TRACKIO_DIR = stale_dir  # type: ignore[attr-defined]
        m.MEDIA_DIR = stale_dir / "media"  # type: ignore[attr-defined]
        m.ARTIFACTS_DIR = stale_dir / "artifacts"  # type: ignore[attr-defined]
        if name == "trackio.utils":
            m._get_trackio_dir = lambda: Path(os.environ.get("TRACKIO_DIR", str(stale_dir)))  # type: ignore[attr-defined]
        submods[name] = m

    def _init(**kwargs):
        calls["init"].append(dict(kwargs))
        calls["env_on_init"].append(
            {
                "TRACKIO_DIR": os.environ.get("TRACKIO_DIR"),
                "TRACKIO_LOGBOOK_AUTONOTE": os.environ.get("TRACKIO_LOGBOOK_AUTONOTE"),
                "mod_dirs": {k: getattr(v, "TRACKIO_DIR", None) for k, v in submods.items()},
            }
        )
        return types.SimpleNamespace(name=kwargs.get("name") or "fake_run")

    def _log(payload, step=None):
        calls["log"].append((dict(payload), step))

    def _finish():
        calls["finish"].append(True)

    root_mod.init = _init  # type: ignore[attr-defined]
    root_mod.log = _log  # type: ignore[attr-defined]
    root_mod.finish = _finish  # type: ignore[attr-defined]

    for name, mod in submods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return submods, calls


def test_default_off_zero_trackio_import_and_cli_defaults(tmp_path: Path) -> None:
    """Default OFF performs zero trackio imports, zero file I/O, and preserves CLI defaults."""
    # 1. Static AST check: no top-level trackio or torch imports in tracking / eval entrypoints
    for py_path in (
        REPO_ROOT / "src" / "interplan" / "tracking.py",
        REPO_ROOT / "src" / "interplan" / "planning" / "script" / "run_simulation.py",
        REPO_ROOT / "src" / "interplan" / "_fast" / "native_runner.py",
        BENCH_SCRIPT,
    ):
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in ("trackio", "torch"), py_path
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in ("trackio", "torch"), py_path

    # 2. Clean subprocess: importing tracking + calling enabled=False imports zero trackio/torch
    script = """
import sys
from interplan.tracking import log_eval_summary_trackio
res = log_eval_summary_trackio({"scores/final": 0.95}, enabled=False)
assert res is None
assert "trackio" not in sys.modules
assert "torch" not in sys.modules
print("ZERO_IMPORT_OK")
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, env=env)
    assert "ZERO_IMPORT_OK" in proc.stdout

    # 3. bench_interplan CLI defaults to --trackio OFF
    bench_mod = _load_bench_module()
    parser = bench_mod._build_arg_parser(default_ip_base=None, default_np_base=None, default_np_src="/tmp")
    ns = parser.parse_args([])
    assert ns.trackio is False
    assert ns.trackio_dir is None
    assert ns.trackio_project == "interplanx-eval"
    assert ns.trackio_run_name is None

    ns_on = parser.parse_args(
        ["--trackio", "--trackio-dir", str(tmp_path / "tr"), "--trackio-project", "ip-proj", "--trackio-run-name", "r1"]
    )
    assert ns_on.trackio is True
    assert ns_on.trackio_dir == str(tmp_path / "tr")
    assert ns_on.trackio_project == "ip-proj"
    assert ns_on.trackio_run_name == "r1"

    # 4. run_simulation exit hook no-ops when cfg.trackio is omitted/False
    assert (
        _log_simulation_summary_to_trackio(
            cfg=OmegaConf.create({"experiment_name": "noop"}),
            output_dir=tmp_path,
            num_runners=2,
            wall_s=1.23,
        )
        is None
    )
    assert bench_mod._log_report_to_trackio({"speedups": {"a": 1.0}}, enabled=False) is None


def test_hardening_sync_restore_batching_and_remote_ban(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 5+ submodule TRACKIO_DIR sync & restore, single batched log(step=0), and remote upload ban."""
    stale_dir = (tmp_path / "stale_dir").resolve()
    target_dir = (tmp_path / "target_dir").resolve()
    monkeypatch.setenv("TRACKIO_DIR", str(stale_dir))
    monkeypatch.delenv("TRACKIO_LOGBOOK_AUTONOTE", raising=False)
    for var in ("TRACKIO_SPACE_ID", "TRACKIO_BUCKET_ID", "TRACKIO_DATASET_ID", "TRACKIO_SERVER_URL", "TRACKIO_WEBHOOK_URL"):
        monkeypatch.delenv(var, raising=False)

    submods, calls = _install_fake_trackio(monkeypatch, stale_dir)

    # 1. Remote kwargs and env vars strictly raise ValueError
    for bad_kw in (
        {"space_id": "org/space"},
        {"bucket_id": "org/bucket"},
        {"dataset_id": "org/ds"},
        {"server_url": "https://remote.invalid"},
        {"webhook_url": "https://hooks.invalid/x"},
    ):
        with pytest.raises(ValueError, match="Remote Trackio"):
            log_eval_summary_trackio({"score": 1.0}, enabled=True, trackio_dir=target_dir, **bad_kw)
    monkeypatch.setenv("TRACKIO_SPACE_ID", "env/space")
    with pytest.raises(ValueError, match="Remote Trackio"):
        validate_local_only_trackio()
    monkeypatch.delenv("TRACKIO_SPACE_ID")
    assert calls["init"] == []

    # 2. Enabled ON syncs all cached modules, logs ONE batched call at step=0, finishes, and restores state
    agg_dir = tmp_path / "sim_out" / "aggregator_metric"
    agg_dir.mkdir(parents=True)
    pd.DataFrame({"scenario": ["sc0", "final_score"], "score": [0.8, 0.91]}).to_parquet(
        agg_dir / "weighted_avg.parquet"
    )
    agg_summary = _collect_aggregator_summary(tmp_path / "sim_out")
    assert agg_summary["aggregator/weighted_avg/final_score"] == pytest.approx(0.91)

    reports = [
        RunnerReport(True, None, 0.0, 0.4, None, "sc0", "idm", "log0"),
        RunnerReport(False, "err", 0.0, 0.6, None, "sc1", "idm", "log0"),
    ]
    native_summary = summarize_native_reports(reports, load_ms=12.5, sim_metrics_ms=34.5, num_threads=4)
    assert native_summary["native/num_scenarios"] == 2
    assert native_summary["native/success_rate"] == pytest.approx(0.5)

    nested_report = {
        "speedups": {"sim_core_total_ms": {"algo_speedup": 12.3, "math_speedup": 9.8}},
        "algo_exact_vs_upstream": {"hydra_tokens_match": True, "scores_max_diff": 0.0},
        "ignored_nan": float("nan"),
        "ignored_str": "hello",
        **native_summary,
    }
    logged = log_eval_summary_trackio(
        nested_report,
        enabled=True,
        project="interplan-w5",
        run_name="smoke-1",
        trackio_dir=target_dir,
        config={"mode": "algo_exact", "_private": "drop"},
    )
    assert logged is not None
    assert "ignored_nan" not in logged and "ignored_str" not in logged
    assert logged["speedups/sim_core_total_ms/algo_speedup"] == pytest.approx(12.3)
    assert logged["algo_exact_vs_upstream/hydra_tokens_match"] == 1

    assert len(calls["init"]) == 1
    init_kw = calls["init"][0]
    assert init_kw["auto_log_gpu"] is False
    assert init_kw["auto_log_cpu"] is False
    assert init_kw["embed"] is False
    assert init_kw["space_id"] is None
    assert init_kw["bucket_id"] is None
    assert init_kw["server_url"] is None
    assert init_kw["webhook_url"] is None
    assert "_private" not in (init_kw["config"] or {})

    env_snap = calls["env_on_init"][0]
    assert env_snap["TRACKIO_DIR"] == str(target_dir)
    assert env_snap["TRACKIO_LOGBOOK_AUTONOTE"] == "0"
    for mod_name, seen_path in env_snap["mod_dirs"].items():
        assert seen_path == target_dir, f"{mod_name} was not synced"

    # Strictly ONE batched log call at step=0 + ONE finish()
    assert len(calls["log"]) == 1
    assert calls["log"][0][1] == 0
    assert calls["log"][0][0] == logged
    assert calls["finish"] == [True]

    # Env & cached module dirs restored cleanly in finally:
    assert os.environ.get("TRACKIO_DIR") == str(stale_dir)
    assert "TRACKIO_LOGBOOK_AUTONOTE" not in os.environ
    for mod_name, mod in submods.items():
        assert getattr(mod, "TRACKIO_DIR") == stale_dir, f"{mod_name} not restored"


def test_degraded_missing_trackio_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing trackio leaves default OFF unaffected and raises actionable ImportError when enabled."""
    prev_dir = str((tmp_path / "prev").resolve())
    monkeypatch.setenv("TRACKIO_DIR", prev_dir)
    for mod_name in list(sys.modules):
        if mod_name == "trackio" or mod_name.startswith("trackio."):
            monkeypatch.setitem(sys.modules, mod_name, None)
    monkeypatch.setitem(sys.modules, "trackio", None)

    # Default OFF succeeds cleanly
    assert log_eval_summary_trackio({"score": 1.0}, enabled=False) is None

    # Enabled ON raises clear actionable ImportError and restores TRACKIO_DIR
    with pytest.raises(ImportError, match=r"interPlanX\[trackio\]"):
        log_eval_summary_trackio({"score": 1.0}, enabled=True, trackio_dir=tmp_path / "missing_tr")
    assert os.environ.get("TRACKIO_DIR") == prev_dir


def test_real_trackio_sqlite_end_to_end_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With real trackio>=0.47.1 installed, writes hardened local SQLite DB in tmp_path and restores TRACKIO_DIR."""
    trackio = pytest.importorskip("trackio")
    import importlib

    stale_dir = (tmp_path / "stale_a").resolve()
    target_dir = (tmp_path / "isolated_b").resolve()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRACKIO_DIR", str(stale_dir))
    sync_trackio_dir(stale_dir)

    cached_mods = [
        importlib.import_module(m)
        for m in ("trackio", "trackio.utils", "trackio.sqlite_storage", "trackio.bucket_storage", "trackio.registry_bucket")
    ]
    for m in cached_mods:
        assert m.TRACKIO_DIR == stale_dir

    orig_log = trackio.log
    orig_finish = trackio.finish
    log_calls: list[tuple[dict, int | None]] = []
    finish_count = 0

    def _spy_log(payload, step=None):
        log_calls.append((dict(payload), step))
        return orig_log(payload, step=step)

    def _spy_finish():
        nonlocal finish_count
        finish_count += 1
        return orig_finish()

    with patch.object(trackio, "log", side_effect=_spy_log), patch.object(trackio, "finish", side_effect=_spy_finish):
        payload = log_eval_summary_trackio(
            {"scores": {"final_agg_score": 0.875}, "speedups": {"sim_core_total_ms": 14.2}},
            enabled=True,
            project="interplan-real-w5",
            run_name="eval-0",
            trackio_dir=target_dir,
            config={"mode": "algo_exact"},
        )

    assert payload == {"scores/final_agg_score": 0.875, "speedups/sim_core_total_ms": 14.2}
    assert len(log_calls) == 1 and log_calls[0][1] == 0
    assert finish_count == 1
    # State restored cleanly back to stale_dir
    assert os.environ.get("TRACKIO_DIR") == str(stale_dir)
    for m in cached_mods:
        assert m.TRACKIO_DIR == stale_dir

    # SQLite DB created strictly in target_dir (never in stale_dir)
    assert list(stale_dir.glob("*.db")) == []
    dbs = list(target_dir.glob("*.db"))
    assert len(dbs) == 1
    conn = sqlite3.connect(str(dbs[0]))
    try:
        rows = conn.execute("SELECT metrics FROM metrics").fetchall()
    finally:
        conn.close()
    assert len(rows) >= 1
    stored = json.loads(rows[-1][0])
    assert stored["scores/final_agg_score"] == pytest.approx(0.875)
    assert stored["speedups/sim_core_total_ms"] == pytest.approx(14.2)


def test_opt_in_trackio_extra_and_zero_hf_pytorch_redline() -> None:
    """Verify trackio is strictly an opt-in extra and zero HF/PyTorch training libs were added."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    core_deps = [d.lower() for d in pyproject["project"]["dependencies"]]
    extras = pyproject["project"]["optional-dependencies"]

    assert not any(d.startswith("trackio") for d in core_deps)
    assert extras["trackio"] == ["trackio>=0.47.1"]

    forbidden_core = ("torch", "transformers", "trl", "peft", "accelerate", "timm", "kernels")
    for dep in core_deps:
        pkg = dep.split(">")[0].split("<")[0].split("=")[0].split("[")[0].strip()
        assert pkg not in forbidden_core, f"Forbidden core dep in interPlanX: {dep}"

    lock_data = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    forbidden_lock = {"transformers", "trl", "peft", "accelerate", "timm", "kernels"}
    locked_names = {p["name"] for p in lock_data["package"]}
    assert locked_names.isdisjoint(forbidden_lock), f"Forbidden HF libs in interPlanX/uv.lock: {locked_names & forbidden_lock}"
    assert "trackio" in locked_names

    for pkg in lock_data["package"]:
        src = pkg.get("source", {})
        if "registry" in src:
            assert src["registry"] == "https://pypi.org/simple"

    assert flatten_numeric_metrics({"a": {"b": 1, "c": True, "d": None}}) == {"a/b": 1, "a/c": 1}
