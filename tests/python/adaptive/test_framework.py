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

import pytest

tvm = pytest.importorskip("tvm")
import tvm_tirx  # noqa: E402
from tvm import te  # noqa: E402
from tvm.adaptive import (  # noqa: E402
    AdaptiveConfig,
    ArtifactCache,
    ComplexityAnalyzer,
    CostModel,
    MemoryPlanner,
    RegressionGuard,
)
from tvm.adaptive.cache import CacheIndex  # noqa: E402
from tvm.adaptive.memory import LifetimePlanner, TensorInterval  # noqa: E402
from tvm.adaptive.scheduler import choose_passes, topological_passes  # noqa: E402


def test_analyzer_and_cost_model_use_real_tir():
    n = 8
    a = te.placeholder((n,), name="a")
    b = te.compute((n,), lambda i: a[i] + 1, name="b")
    mod = tvm_tirx.IRModule({"main": te.create_function([a, b])})
    metrics = ComplexityAnalyzer().analyze(mod)
    assert metrics["functions"] == 1 and metrics["loops"] >= 1
    assert CostModel().score(metrics, "llvm")["target"] == "llvm"
    assert MemoryPlanner().plan(metrics, 1 << 20)["within_budget"]


def test_budget_is_a_real_gate():
    n = 8
    a = te.placeholder((n,), name="a")
    b = te.compute((n,), lambda i: a[i] + 1, name="b")
    mod = tvm_tirx.IRModule({"main": te.create_function([a, b])})
    from tvm.adaptive import AdaptiveCompiler

    with pytest.raises(MemoryError):
        AdaptiveCompiler(AdaptiveConfig(memory_budget_bytes=0)).compile(mod)


def test_disabled_mode_is_explicit():
    assert AdaptiveConfig(enabled=False).enabled is False


def test_cost_model_changes_scheduler_decision():
    from tvm.adaptive import AdaptiveCompiler

    cfg = AdaptiveConfig(scheduler=True, cost_model=True)
    assert AdaptiveCompiler._should_schedule(cfg, {"score": 1e-11})
    assert not AdaptiveCompiler._should_schedule(cfg, {"score": 1e-9})
    assert AdaptiveCompiler._should_schedule(
        AdaptiveConfig(scheduler=True, cost_model=False), {"score": 99}
    )


def test_real_compile_records_cost_controlled_pass_selection(tmp_path):
    n = 8
    a = te.placeholder((n,), dtype="float32", name="a")
    b = te.compute((n,), lambda i: a[i] + 1, name="b")
    mod = tvm_tirx.IRModule({"main": te.create_function([a, b])})
    from tvm.adaptive import AdaptiveCompiler

    modeled_compiler = AdaptiveCompiler(AdaptiveConfig(cache=False, cost_model=True))
    unmodeled_compiler = AdaptiveCompiler(AdaptiveConfig(cache=False, cost_model=False))
    modeled_compiler.compile(mod, target="c")
    unmodeled_compiler.compile(mod, target="c")
    modeled_event = modeled_compiler.attribution.events[-1]
    unmodeled_event = unmodeled_compiler.attribution.events[-1]
    modeled_passes = modeled_event["passes"]
    unmodeled_passes = unmodeled_event["passes"]
    assert modeled_event["cost"]["score"] > 0
    assert (
        modeled_passes != unmodeled_passes
        or modeled_event["scheduler_decision"] != unmodeled_event["scheduler_decision"]
    )


def test_cache_key_and_lru_boundary(tmp_path):
    cache = ArtifactCache(tmp_path, capacity=2)
    key_a = cache.key("ir-a", "c", AdaptiveConfig(), {"p": 1})
    key_b = cache.key("ir-a", "c", AdaptiveConfig(), {"p": 2})
    assert key_a != key_b
    (tmp_path / (key_a + ".so")).write_bytes(b"a")
    (tmp_path / (key_b + ".so")).write_bytes(b"b")
    cache.index[key_a] = 1
    cache.index[key_b] = 2
    cache.get(key_a)
    key_c = cache.key("ir-c", "c", AdaptiveConfig(), None)
    (tmp_path / (key_c + ".so")).write_bytes(b"c")
    cache.index[key_c] = 1
    cache._trim()
    assert (tmp_path / (key_a + ".so")).exists() and len(list(tmp_path.glob("*.so"))) <= 2


def test_regression_guard_rejects_shape_dtype_and_values():
    guard = RegressionGuard()
    assert guard.require(guard.check([1, 2], [1, 2]))["correct"]
    assert not guard.check([1, 2], [1, 3])["correct"]
    assert not guard.check([1, 2], [[1, 2]])["shape_match"]


def test_c_target_compile_jit_and_numerical_guard(tmp_path):
    n = 8
    a = te.placeholder((n,), dtype="float32", name="a")
    b = te.compute((n,), lambda i: a[i] * 1.25 + 2, name="b")
    mod = tvm_tirx.IRModule({"main": te.create_function([a, b])})
    from tvm.adaptive import AdaptiveCompiler

    executable = AdaptiveCompiler(AdaptiveConfig(cache=False, cache_dir=str(tmp_path))).compile(
        mod, target="c"
    )
    runtime = executable.jit()
    np = __import__("numpy")
    raw = np.empty(n + 16, dtype="float32")
    raw_y = np.empty(n + 16, dtype="float32")
    offset = (-raw.ctypes.data) % 64 // 4
    offset_y = (-raw_y.ctypes.data) % 64 // 4
    x = raw[offset : offset + n]
    y = raw_y[offset_y : offset_y + n]
    x[:] = __import__("numpy").arange(n, dtype="float32")
    runtime.get_function("main")(x, y)
    assert __import__("numpy").allclose(y, x * 1.25 + 2)


def test_pass_dependencies_are_topological_and_deterministic():
    assert topological_passes(["RemoveNoOp"], ["Simplify", "RemoveNoOp"]) == [
        "Simplify",
        "RemoveNoOp",
    ]
    assert choose_passes(AdaptiveConfig(), {"score": 1e-12}, ["Simplify", "RemoveNoOp"]) == [
        "Simplify",
        "RemoveNoOp",
    ]


def test_pass_dependency_failure_is_safe():
    with pytest.raises(RuntimeError):
        topological_passes(["RemoveNoOp"], ["RemoveNoOp"])


def test_lifetime_planner_reuses_non_overlapping_buffers():
    plan = LifetimePlanner().plan_intervals(
        [
            TensorInterval("a", 0, 1, 64),
            TensorInterval("b", 2, 3, 64),
            TensorInterval("c", 1, 4, 128),
        ],
        256,
    )
    assert plan["within_budget"] and plan["reuse_count"] >= 1
    assert plan["peak_bytes"] <= 192


def test_lifetime_planner_rejects_budget():
    plan = LifetimePlanner().plan_intervals([TensorInterval("a", 0, 2, 128)], 64)
    assert not plan["within_budget"] and plan["peak_bytes"] == 128


def test_cache_index_rejects_zero_capacity(tmp_path):
    with pytest.raises(ValueError):
        CacheIndex(tmp_path, 0)


def test_cache_index_removes_empty_artifacts(tmp_path):
    index = CacheIndex(tmp_path, 2)
    (tmp_path / "bad.so").write_bytes(b"")
    assert index.get("bad") is None and "bad" not in index.entries


def test_cache_index_lru_eviction(tmp_path):
    index = CacheIndex(tmp_path, 2)
    for key in ("a", "b"):
        (tmp_path / f"{key}.so").write_bytes(b"x")
        index.touch(key)
    index.get("a")
    (tmp_path / "c.so").write_bytes(b"x")
    index.touch("c")
    assert (tmp_path / "a.so").exists() and not (tmp_path / "b.so").exists()


def test_regression_guard_rejects_nan():
    import numpy as np

    assert not RegressionGuard().check(np.array([1.0]), np.array([np.nan]))["correct"]
