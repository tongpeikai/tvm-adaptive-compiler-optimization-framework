"""Adaptive, resource-bounded optimization utilities for TVM.

The package is deliberately opt-in: :func:`compile` is the only entry point
that changes compilation behaviour; importing TVM or calling ``tvm.build`` is
unchanged.
"""
from .framework import (AdaptiveConfig, AdaptiveCompiler, ArtifactCache,
                        ComplexityAnalyzer, CostModel, MemoryPlanner,
                        RegressionGuard, Attribution, compile)

__all__ = ["AdaptiveConfig", "AdaptiveCompiler", "ArtifactCache",
           "ComplexityAnalyzer", "CostModel", "MemoryPlanner",
           "RegressionGuard", "Attribution", "compile"]
