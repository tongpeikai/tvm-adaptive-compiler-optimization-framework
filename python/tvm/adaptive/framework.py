"""
Licensed to the Apache Software Foundation (ASF) under one
or more contributor license agreements.  See the NOTICE file
distributed with this work for additional information
regarding copyright ownership.  The ASF licenses this file
to you under the Apache License, Version 2.0 (the
"License"); you may not use this file except in compliance
with the License.  You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing,
software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.  See the License for the
specific language governing permissions and limitations
under the License.
"""
# Seven-part adaptive compiler framework integrated with TVM's Python API.

import csv
import hashlib
import json
import platform
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

from .memory import LifetimePlanner, conservative_intervals
from .scheduler import choose_passes

try:
    import tvm
    import tvm_tirx
except ImportError:  # permits documentation and config inspection without TVM
    tvm = tvm_tirx = None
    tir = None


@dataclass
class AdaptiveConfig:
    enabled: bool = True
    analyzer: bool = True
    scheduler: bool = True
    cost_model: bool = True
    memory_planner: bool = True
    cache: bool = True
    regression_guard: bool = True
    attribution: bool = True
    cache_dir: str = ".tvm_adaptive_cache"
    cache_capacity: int = 16
    memory_budget_bytes: int = 4 * 1024**3
    regression_rtol: float = 1e-5
    regression_atol: float = 1e-6


def _walk(node, name):
    n = 0

    def f(x):
        nonlocal n
        if type(x).__name__ == name:
            n += 1

    try:
        node.post_order_visit(f)
    except AttributeError:
        # S-TIR's current Python wrapper exposes a script printer rather than
        # the legacy post_order_visit helper.  Count only syntax emitted from
        # the actual IR object, never source text supplied by the caller.
        text = str(node)
        tokens = {
            "For": "for ",
            "Block": "sblock(",
            "BufferLoad": "reads(",
            "BufferStore": "writes(",
        }
        n = text.count(tokens.get(name, "\0"))
    return n


class ComplexityAnalyzer:
    """Extract structural metrics directly from TIR nodes."""

    def analyze(self, mod):
        funcs = list(mod.functions.items())
        loops = blocks = buffers = 0
        shape, flops, bytes_ = [], 0, 0
        for _, fn in funcs:
            body = getattr(fn, "body", fn)
            loops += _walk(body, "For")
            blocks += _walk(body, "Block")
            buffers += _walk(body, "BufferLoad") + _walk(body, "BufferStore")
            for p in getattr(fn, "params", []):
                if hasattr(p, "shape"):
                    shape.extend(str(x) for x in p.shape)
            # TIR expressions do not expose a universal FLOP opcode. Count
            # arithmetic nodes and memory accesses conservatively.
            flops += sum(_walk(body, x) for x in ("Add", "Sub", "Mul", "Div"))
            bytes_ += buffers * 4
        return {
            "functions": len(funcs),
            "loops": loops,
            "blocks": blocks,
            "buffers": buffers,
            "shape": shape,
            "flops": flops,
            "memory_bytes": bytes_,
            "arithmetic_intensity": (flops / bytes_ if bytes_ else 0.0),
        }


class CostModel:
    def score(self, metrics, target="llvm"):
        peak = 32.0 if "llvm" in str(target) else 16.0
        flops = metrics.get("flops", 0)
        memory_bytes = metrics.get("memory_bytes", 0)
        return {
            "compute_cost": flops / peak,
            "memory_cost": memory_bytes / (64 * 1024**3),
            "score": flops / peak + memory_bytes / (64 * 1024**3),
            "target": str(target),
            "cache_line_bytes": 64,
        }


class MemoryPlanner:
    def plan(self, metrics, budget):
        peak = metrics.get("memory_bytes", 0)
        result = LifetimePlanner().plan_intervals(conservative_intervals(metrics), budget)
        return {
            "peak_bytes": max(peak, result["peak_bytes"]),
            "budget_bytes": budget,
            "within_budget": result["within_budget"] and peak <= budget,
            "reuse_policy": "conservative",
            "dynamic_shape_fallback": any(not str(x).isdigit() for x in metrics.get("shape", [])),
            "reuse_count": result["reuse_count"],
            "assignments": result["assignments"],
        }


class ArtifactCache:
    def __init__(self, root, capacity=16):
        if capacity < 1:
            raise ValueError("cache_capacity must be positive")
        self.root, self.capacity = Path(root), capacity
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = OrderedDict()
        for p in sorted(self.root.glob("*.so"), key=lambda x: x.stat().st_mtime):
            self.index[p.stem] = p.stat().st_mtime
        self._trim()

    def key(self, mod, target, config, params=None):
        hasher = getattr(getattr(tvm, "ir", None), "structural_hash", None)
        text = hasher(mod, map_free_vars=True) if hasher else repr(mod)
        payload = {
            "ir": str(text),
            "target": str(target),
            "config": asdict(config),
            "params": repr(params),
            "python": platform.python_version(),
            "tvm": getattr(tvm, "__version__", "unknown"),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    def _trim(self):
        while len(self.index) > self.capacity:
            old, _ = self.index.popitem(last=False)
            try:
                (self.root / (old + ".so")).unlink()
            except FileNotFoundError:
                pass

    def get(self, key):
        p = self.root / (key + ".so")
        if p.exists():
            self.index.pop(key, None)
            self.index[key] = time.time()
            return p
        return None

    def put(self, key, artifact):
        p = self.root / (key + ".so")
        artifact.export_library(str(p))
        self.index[key] = time.time()
        self._trim()
        return p


class Attribution:
    def __init__(self):
        self.events = []

    def add(self, component, elapsed, **fields):
        self.events.append({"component": component, "seconds": elapsed, **fields})

    def write(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.events, indent=2))

    def write_csv(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        keys = sorted({k for row in self.events for k in row})
        with Path(path).open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=keys)
            out.writeheader()
            out.writerows(self.events)


class RegressionGuard:
    def check(self, reference, actual, rtol=1e-5, atol=1e-6):
        import numpy as np

        a, b = np.asarray(reference), np.asarray(actual)
        return {
            "correct": bool(
                a.shape == b.shape
                and a.dtype == b.dtype
                and np.allclose(a, b, rtol=rtol, atol=atol)
            ),
            "shape_match": a.shape == b.shape,
            "dtype_match": a.dtype == b.dtype,
        }

    def compare_runtime(self, reference, optimized, inputs, rtol=1e-5, atol=1e-6):
        """Run two TVM modules on identical NDArrays and fail closed on mismatch."""
        ref_out, opt_out = reference(*inputs), optimized(*inputs)
        return self.check(ref_out.numpy(), opt_out.numpy(), rtol, atol)

    def require(self, result):
        if not result["correct"]:
            raise AssertionError("optimization regression guard failed: shape/dtype/value mismatch")
        return result


def _rss_bytes():
    try:
        import resource

        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value * (1024 if platform.system() == "Linux" else 1))
    except (ImportError, AttributeError):
        return None


class AdaptiveCompiler:
    def __init__(self, config=None):
        self.config = config or AdaptiveConfig()
        self.attribution = Attribution()

    @staticmethod
    def _should_schedule(config, cost):
        return config.scheduler and (not config.cost_model or cost.get("score", 0) < 1e-10)

    def _build(self, mod, target, params):
        if hasattr(tvm, "build"):
            return tvm.build(mod, target=target, params=params)
        if tvm_tirx is not None and hasattr(tvm_tirx, "tirx"):
            if params is None:
                return tvm_tirx.tirx.compile(mod, target=target)
            return tvm_tirx.tirx.compile(mod, target=target, params=params)
        raise RuntimeError("current TVM build entry point is unavailable")

    def compile(self, mod, target="llvm", params=None):
        if tvm is None:
            raise RuntimeError(
                "TVM is not importable; build this worktree before adaptive compilation"
            )
        cfg = self.config
        if not cfg.enabled:
            t0 = time.perf_counter()
            result = self._build(mod, target, params)
            self.attribution.add(
                "tvm.build",
                time.perf_counter() - t0,
                adaptive=False,
                cache_hit=False,
                peak_rss_bytes=_rss_bytes(),
            )
            return result
        analysis = ComplexityAnalyzer().analyze(mod) if cfg.analyzer else {}
        cost = CostModel().score(analysis, target) if cfg.cost_model else {}
        plan = MemoryPlanner().plan(analysis, cfg.memory_budget_bytes) if cfg.memory_planner else {}
        if plan and not plan["within_budget"]:
            raise MemoryError("adaptive memory budget exceeded")
        # The scheduler is a real TVM pass pipeline.  It is intentionally
        # conservative: only semantics-preserving canonical passes are used,
        # and the deterministic score controls whether the optional pipeline
        # is enabled.  Necessary lowering remains owned by tvm.build.
        scheduled = mod
        passes = []
        # The cost model changes the selected pass set.  Low-cost kernels use
        # canonicalization; high-cost kernels conservatively skip optional
        # passes to bound compile overhead.  Disabling the model preserves the
        # deterministic default selection.
        transform = getattr(getattr(tvm, "tir", None), "transform", None)
        if transform is None:
            transform = getattr(getattr(tvm, "s_tir", None), "transform", None)
        available = (
            [name for name in ("Simplify", "RemoveNoOp") if getattr(transform, name, None)]
            if transform
            else []
        )
        if self._should_schedule(cfg, cost):
            for name in choose_passes(cfg, cost, available):
                passes.append(getattr(transform, name)())
        if passes:
            sequential = getattr(getattr(tvm, "transform", None), "Sequential", None)
            if sequential is None:
                sequential = tvm_tirx.transform.Sequential
            scheduled = sequential(passes)(mod)
        cache = ArtifactCache(cfg.cache_dir, cfg.cache_capacity) if cfg.cache else None
        key = cache.key(scheduled, target, cfg, params) if cache else None
        if cache:
            cached = cache.get(key)
            if cached:
                try:
                    loaded = tvm_tirx.runtime.load_module(str(cached))
                    self.attribution.add("artifact_cache", 0, hit=True, key=key)
                    return loaded
                except Exception as err:  # stale/corrupt artifact: rebuild safely
                    try:
                        cached.unlink()
                    except FileNotFoundError:
                        pass
                    cache.index.pop(key, None)
                    self.attribution.add(
                        "artifact_cache",
                        0,
                        hit=False,
                        invalidated=True,
                        reason=type(err).__name__,
                        key=key,
                    )
        t0 = time.perf_counter()
        result = self._build(scheduled, target, params)
        elapsed = time.perf_counter() - t0
        self.attribution.add(
            "tvm.build",
            elapsed,
            analysis=analysis,
            cost=cost,
            memory=plan,
            passes=[type(p).__name__ for p in passes],
            cache_hit=False,
            scheduler_decision="apply_optional"
            if self._should_schedule(cfg, cost)
            else "safe_fallback",
            peak_rss_bytes=_rss_bytes(),
        )
        if cache:
            try:
                cache.put(key, result)
            except Exception as err:
                self.attribution.add("artifact_cache", 0, hit=False, store_error=type(err).__name__)
        return result


def compile(mod, target="llvm", params=None, config=None):
    return AdaptiveCompiler(config).compile(mod, target, params)
