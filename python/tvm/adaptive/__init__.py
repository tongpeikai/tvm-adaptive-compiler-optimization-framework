"""Adaptive, resource-bounded optimization utilities for TVM.

The package is deliberately opt-in: :func:`compile` is the only entry point
that changes compilation behaviour; importing TVM or calling ``tvm.build`` is
unchanged.
"""

from .framework import (
    AdaptiveCompiler,
    AdaptiveConfig,
    ArtifactCache,
    Attribution,
    ComplexityAnalyzer,
    CostModel,
    MemoryPlanner,
    RegressionGuard,
    compile,
)

__all__ = [
    "AdaptiveCompiler",
    "AdaptiveConfig",
    "ArtifactCache",
    "Attribution",
    "ComplexityAnalyzer",
    "CostModel",
    "MemoryPlanner",
    "RegressionGuard",
    "compile",
]
