"""Opt-in local-only Trackio 0.47.1 evaluation summary telemetry for interPlanX.

Strictly stdlib-only at import time: zero ``trackio``, ``torch``, or heavy runtime imports
when evaluation telemetry is disabled (the default).
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_TRACKIO_DIR_MODULES = (
    "trackio",
    "trackio.utils",
    "trackio.sqlite_storage",
    "trackio.bucket_storage",
    "trackio.registry_bucket",
    "trackio.media.media",
    "trackio.media.utils",
    "trackio.ui.main",
    "trackio.run",
    "trackio.table",
)

_ENV_KEYS = (
    "TRACKIO_DIR",
    "TRACKIO_LOGBOOK_AUTONOTE",
    "TRACKIO_STORAGE_MODE",
)

_REMOTE_ENV_VARS = (
    "TRACKIO_SPACE_ID",
    "TRACKIO_BUCKET_ID",
    "TRACKIO_DATASET_ID",
    "TRACKIO_SERVER_URL",
    "TRACKIO_REGISTRY_BUCKET_ID",
    "TRACKIO_WEBHOOK_URL",
)


def _sanitize_name(value: str | None, default: str) -> str:
    if not value:
        return default
    cleaned = re.sub(r"[^0-9a-zA-Z._-]+", "_", str(value)).strip("._-")
    return cleaned or default


def _sanitize_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    if not config:
        return {}
    clean: dict[str, Any] = {}
    for k, v in config.items():
        ks = str(k)
        if ks.startswith("_"):
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            clean[ks] = v
        elif isinstance(v, Path):
            clean[ks] = str(v)
        elif isinstance(v, (list, tuple)):
            clean[ks] = [str(x) if isinstance(x, Path) else x for x in v]
    return clean


def _to_finite_scalar(value: Any) -> float | int | None:
    if value is None:
        return None
    if hasattr(value, "item") and callable(value.item):
        try:
            value = value.item()
        except Exception:
            return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return None


def flatten_numeric_metrics(
    metrics: Mapping[str, Any],
    *,
    prefix: str = "",
) -> dict[str, float | int]:
    """Recursively flatten nested evaluation summary dicts into finite numeric scalars."""
    flat: dict[str, float | int] = {}
    for key, val in metrics.items():
        full_key = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(val, Mapping):
            flat.update(flatten_numeric_metrics(val, prefix=full_key))
            continue
        scalar = _to_finite_scalar(val)
        if scalar is not None:
            flat[full_key] = scalar
    return flat


def _set_trackio_module_dirs(target_dir: Path) -> None:
    """Update cached TRACKIO_DIR / MEDIA_DIR / ARTIFACTS_DIR across all loaded trackio modules."""
    media_dir = target_dir / "media"
    artifacts_dir = target_dir / "artifacts"
    seen: set[str] = set()
    for mod_name in _TRACKIO_DIR_MODULES:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            seen.add(mod_name)
            if hasattr(mod, "TRACKIO_DIR"):
                setattr(mod, "TRACKIO_DIR", target_dir)
            if hasattr(mod, "MEDIA_DIR"):
                setattr(mod, "MEDIA_DIR", media_dir)
            if hasattr(mod, "ARTIFACTS_DIR"):
                setattr(mod, "ARTIFACTS_DIR", artifacts_dir)
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod_name in seen or (mod_name != "trackio" and not mod_name.startswith("trackio.")):
            continue
        if hasattr(mod, "TRACKIO_DIR"):
            setattr(mod, "TRACKIO_DIR", target_dir)
        if hasattr(mod, "MEDIA_DIR"):
            setattr(mod, "MEDIA_DIR", media_dir)
        if hasattr(mod, "ARTIFACTS_DIR"):
            setattr(mod, "ARTIFACTS_DIR", artifacts_dir)


def _snapshot_trackio_state() -> dict[str, Any]:
    prev_env = {key: os.environ.get(key) for key in _ENV_KEYS}
    prev_mods: dict[str, dict[str, Any]] = {}
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or (mod_name != "trackio" and not mod_name.startswith("trackio.")):
            continue
        attrs: dict[str, Any] = {}
        for attr in ("TRACKIO_DIR", "MEDIA_DIR", "ARTIFACTS_DIR"):
            if hasattr(mod, attr):
                attrs[attr] = getattr(mod, attr)
        if attrs:
            prev_mods[mod_name] = attrs
    return {"env": prev_env, "mods": prev_mods}


def _restore_trackio_state(state: Mapping[str, Any]) -> None:
    prev_env: Mapping[str, str | None] = state.get("env", {})
    for key, prev_val in prev_env.items():
        if prev_val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev_val

    prev_mods: Mapping[str, Mapping[str, Any]] = state.get("mods", {})
    restore_dir: Path | None = None
    if "trackio.utils" in prev_mods and "TRACKIO_DIR" in prev_mods["trackio.utils"]:
        restore_dir = Path(prev_mods["trackio.utils"]["TRACKIO_DIR"])
    elif prev_env.get("TRACKIO_DIR"):
        restore_dir = Path(str(prev_env["TRACKIO_DIR"])).expanduser().resolve()
    else:
        utils_mod = sys.modules.get("trackio.utils")
        get_dir = getattr(utils_mod, "_get_trackio_dir", None) if utils_mod is not None else None
        if callable(get_dir):
            with contextlib.suppress(Exception):
                restore_dir = Path(get_dir())

    if restore_dir is not None:
        _set_trackio_module_dirs(restore_dir)

    for mod_name, attrs in prev_mods.items():
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for attr, val in attrs.items():
            if hasattr(mod, attr):
                setattr(mod, attr, val)


def validate_local_only_trackio(
    *,
    space_id: str | None = None,
    bucket_id: str | None = None,
    dataset_id: str | None = None,
    server_url: str | None = None,
    webhook_url: str | None = None,
) -> None:
    """Strictly reject remote Trackio uploads (Spaces, Buckets, remote servers/webhooks)."""
    remote_args = {
        "space_id": space_id,
        "bucket_id": bucket_id,
        "dataset_id": dataset_id,
        "server_url": server_url,
        "webhook_url": webhook_url,
    }
    bad_args = [k for k, v in remote_args.items() if v is not None and str(v).strip() != ""]
    if bad_args:
        raise ValueError(
            f"Remote Trackio uploads ({', '.join(bad_args)}) are forbidden in interPlanX; "
            "use local-only --trackio-dir storage."
        )
    bad_env = [var for var in _REMOTE_ENV_VARS if os.environ.get(var, "").strip() != ""]
    if bad_env:
        raise ValueError(
            f"Remote Trackio environment variable(s) ({', '.join(bad_env)}) are forbidden in interPlanX; "
            "unset them and use local-only --trackio-dir storage."
        )


def sync_trackio_dir(target_dir: str | os.PathLike[str]) -> Path:
    """Point Trackio env vars and all cached 0.47.1 module constants strictly at ``target_dir``."""
    resolved = Path(target_dir).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(resolved, 0o700)
    os.environ["TRACKIO_DIR"] = str(resolved)
    os.environ["TRACKIO_LOGBOOK_AUTONOTE"] = "0"
    os.environ.setdefault("TRACKIO_STORAGE_MODE", "sqlite")
    _set_trackio_module_dirs(resolved)
    return resolved


def add_trackio_cli_args(
    parser: argparse.ArgumentParser,
    *,
    default_project: str = "interplanx-eval",
) -> None:
    """Register opt-in ``--trackio`` CLI arguments (default OFF)."""
    parser.add_argument(
        "--trackio",
        action="store_true",
        default=False,
        help="Opt-in local-only Trackio evaluation summary logging (default: off).",
    )
    parser.add_argument(
        "--trackio-dir",
        type=str,
        default=None,
        help="Local directory for Trackio SQLite storage.",
    )
    parser.add_argument(
        "--trackio-project",
        type=str,
        default=default_project,
        help=f"Local Trackio project name (default: {default_project}).",
    )
    parser.add_argument(
        "--trackio-run-name",
        type=str,
        default=None,
        help="Optional local Trackio run name.",
    )


def log_eval_summary_trackio(
    metrics: Mapping[str, Any],
    *,
    enabled: bool = False,
    project: str = "interplanx-eval",
    run_name: str | None = None,
    trackio_dir: str | os.PathLike[str] | None = None,
    fallback_dir: str | os.PathLike[str] | None = None,
    config: Mapping[str, Any] | None = None,
    space_id: str | None = None,
    bucket_id: str | None = None,
    dataset_id: str | None = None,
    server_url: str | None = None,
    webhook_url: str | None = None,
) -> dict[str, float | int] | None:
    """Log one batched evaluation summary to hardened local-only Trackio and restore env state.

    When ``enabled=False`` (default), performs zero ``trackio`` imports and zero I/O.
    """
    if not enabled:
        return None

    validate_local_only_trackio(
        space_id=space_id,
        bucket_id=bucket_id,
        dataset_id=dataset_id,
        server_url=server_url,
        webhook_url=webhook_url,
    )

    state = _snapshot_trackio_state()
    try:
        if trackio_dir is not None and str(trackio_dir).strip():
            resolved_dir = Path(trackio_dir).expanduser().resolve()
        elif os.environ.get("TRACKIO_DIR", "").strip():
            resolved_dir = Path(os.environ["TRACKIO_DIR"]).expanduser().resolve()
        elif fallback_dir is not None and str(fallback_dir).strip():
            resolved_dir = Path(fallback_dir).expanduser().resolve()
        else:
            resolved_dir = (Path.cwd() / "trackio").resolve()

        sync_trackio_dir(resolved_dir)
        try:
            import trackio
        except ImportError as exc:
            raise ImportError(
                "Opt-in --trackio evaluation telemetry requires 'trackio>=0.47.1'. "
                "Install it with: pip install 'interPlanX[trackio]' (or uv sync --extra trackio)."
            ) from exc

        sync_trackio_dir(resolved_dir)

        payload = flatten_numeric_metrics(metrics)
        clean_project = _sanitize_name(project, "interplanx-eval")
        clean_run = _sanitize_name(run_name, "eval") if run_name else None
        clean_config = _sanitize_config(config)

        trackio.init(
            project=clean_project,
            name=clean_run,
            config=clean_config or None,
            resume="allow",
            space_id=None,
            bucket_id=None,
            dataset_id=None,
            server_url=None,
            webhook_url=None,
            embed=False,
            auto_log_gpu=False,
            auto_log_cpu=False,
        )
        try:
            if payload:
                trackio.log(payload, step=0)
        finally:
            trackio.finish()
        return payload
    finally:
        _restore_trackio_state(state)
