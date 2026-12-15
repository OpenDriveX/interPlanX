"""Dual-mode (`algo_exact` / `math_exact`) configuration passthrough for interPlanX.

Integrates cleanly with ``nuplan-devkitX``'s ``NUPLAN_MATH_MODE`` runtime switch,
Python context manager, and Hydra CLI/YAML configuration (``math_mode=algo_exact``
or ``math_mode=math_exact``) while propagating the chosen mode into environment
variables for worker pools and ensuring zero cross-mode cache leakage.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any, Iterator, Optional

from nuplan._fast.config import (
    MATH_MODE_ALGO_EXACT,
    MATH_MODE_MATH_EXACT,
    get_math_mode,
    is_algo_exact_mode,
    is_exact_math_mode,
    is_fast_enabled,
    is_math_exact_mode,
    math_mode,
    normalize_math_mode,
)
from nuplan._fast.yaml_loader import enable_fast_yaml_loader

__all__ = [
    "MATH_MODE_ALGO_EXACT",
    "MATH_MODE_MATH_EXACT",
    "apply_math_mode_from_cfg",
    "enable_fast_yaml_loader",
    "get_math_mode",
    "is_algo_exact_mode",
    "is_exact_math_mode",
    "is_fast_enabled",
    "is_math_exact_mode",
    "math_mode",
    "normalize_math_mode",
    "resolve_math_mode_from_cfg",
]


def resolve_math_mode_from_cfg(cfg: Any) -> Optional[str]:
    """Extract and validate optional ``math_mode`` from a Hydra DictConfig or mapping.

    Returns ``None`` when ``math_mode`` is omitted or ``null`` so the caller preserves
    any active ``NUPLAN_MATH_MODE`` environment variable or outer ``math_mode(...)`` context.
    """
    raw: Any = None
    if cfg is not None:
        if hasattr(cfg, "get"):
            raw = cfg.get("math_mode", None)
        else:
            raw = getattr(cfg, "math_mode", None)
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise TypeError(f"Expected string or None for cfg.math_mode, got {type(raw).__name__}: {raw!r}")
    return normalize_math_mode(raw)


@contextlib.contextmanager
def apply_math_mode_from_cfg(cfg: Any) -> Iterator[str]:
    """Apply ``cfg.math_mode`` (when set) to both in-process context and ``NUPLAN_MATH_MODE`` env var.

    Syncing ``os.environ["NUPLAN_MATH_MODE"]`` ensures multiprocessing/Ray worker pools spawned
    under ``run_simulation`` or ``build_simulations`` inherit the exact Hydra-configured mode.
    """
    resolved = resolve_math_mode_from_cfg(cfg)
    active_target = resolved if resolved is not None else get_math_mode()
    prev_env = os.environ.get("NUPLAN_MATH_MODE")
    os.environ["NUPLAN_MATH_MODE"] = active_target
    try:
        if resolved is None:
            yield active_target
        else:
            with math_mode(resolved) as active:
                yield active
    finally:
        if prev_env is None:
            os.environ.pop("NUPLAN_MATH_MODE", None)
        else:
            os.environ["NUPLAN_MATH_MODE"] = prev_env
