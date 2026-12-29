"""Build configuration for optional interPlanX C++20 acceleration extension.

Compiles ``interplan._fast_interplan_cpp`` using pure CPython C-API + C++20 standard library
(zero external build dependencies beyond setuptools and a C++20 compiler). Falls back cleanly
to pure Python if ``INTERPLAN_BUILD_NO_CPP=1`` is set or no C++20 compiler is available.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

_ROOT = Path(__file__).resolve().parent


def _build_extensions() -> list[Extension]:
    if os.environ.get("INTERPLAN_BUILD_NO_CPP", "0") == "1":
        return []
    csrc_dir = _ROOT / "csrc"
    sources = [
        "csrc/native_map.cpp",
        "csrc/native_db.cpp",
        "csrc/module.cpp",
    ]
    # Add sim_engine.cpp and metrics_engine.cpp once present
    for extra in ("csrc/sim_engine.cpp", "csrc/metrics_engine.cpp"):
        if (_ROOT / extra).is_file():
            sources.append(extra)
    if not all((_ROOT / s).is_file() for s in sources):
        return []

    if sys.platform == "win32":
        compile_args = ["/std:c++20", "/O2", "/fp:precise"]
        link_args: list[str] = []
    else:
        compile_args = [
            "-std=c++20",
            "-O3",
            "-ffp-contract=off",
            "-pthread",
            "-fvisibility=hidden",
            f"-ffile-prefix-map={_ROOT}=.",
            f"-fdebug-prefix-map={_ROOT}=.",
            f"-fmacro-prefix-map={_ROOT}=.",
        ]
        link_args = ["-pthread"]
        if sys.platform.startswith("linux"):
            link_args.append("-ldl")
        elif sys.platform == "darwin":
            deploy = os.environ.get("MACOSX_DEPLOYMENT_TARGET", "").strip()
            if not deploy:
                compile_args.append("-mmacosx-version-min=13.3")
                link_args.append("-mmacosx-version-min=13.3")

    depends = sorted(str(p.relative_to(_ROOT)) for p in csrc_dir.glob("*.hpp"))

    return [
        Extension(
            name="interplan._fast_interplan_cpp",
            sources=sources,
            depends=depends,
            include_dirs=[str(csrc_dir)],
            language="c++",
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    ]


class OptionalBuildExt(build_ext):
    """Build C++20 extension when compiler is available; degrade gracefully otherwise."""

    def run(self) -> None:
        try:
            super().run()
        except Exception as exc:
            if os.environ.get("INTERPLAN_REQUIRE_CPP", "0") == "1":
                raise
            print(f"[interPlanX] WARNING: optional C++20 build skipped ({exc}); using pure-Python fallback.")

    def build_extension(self, ext: Extension) -> None:
        try:
            super().build_extension(ext)
        except Exception as exc:
            if os.environ.get("INTERPLAN_REQUIRE_CPP", "0") == "1":
                raise
            print(f"[interPlanX] WARNING: optional C++20 extension {ext.name} failed ({exc}); using pure-Python fallback.")


setup(
    ext_modules=_build_extensions(),
    cmdclass={"build_ext": OptionalBuildExt},
)
