"""Builds the C search core together with the package."""
import os
import platform

from setuptools import Extension, setup

arch = [] if platform.machine() == "arm64" and platform.system() == "Darwin" else ["-march=native"]
setup(ext_modules=[Extension(
    "chess_engine._core",
    sources=["src/chess_engine/core/core.c"],
    depends=[f"src/chess_engine/core/{name}" for name in ("board.h", "nnue.h", "search.h", "hce_tables.h")],
    extra_compile_args=["-O3", "-std=gnu11", "-Wall", "-Wno-unused-function", *os.environ.get("ENGINE_CFLAGS", "").split(), *arch],
    libraries=[] if platform.system() == "Darwin" else ["m", "pthread"],
)])
