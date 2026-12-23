# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Deterministic multi-workload C-target benchmark for the adaptive compiler."""

import csv
import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

import tvm_tirx
from tvm import te
from tvm.adaptive import AdaptiveCompiler, AdaptiveConfig, RegressionGuard


def aligned(shape, dtype="float32", alignment=64):
    size = int(np.prod(shape))
    raw = np.empty(size + alignment // np.dtype(dtype).itemsize, dtype=dtype)
    offset = (-raw.ctypes.data) % alignment // np.dtype(dtype).itemsize
    return raw[offset : offset + size].reshape(shape)


def percentile(values, q):
    return float(np.percentile(np.asarray(values), q))


def workloads():
    n = 64
    a = te.placeholder((n,), dtype="float32", name="ew_a")
    yield (
        "elementwise",
        tvm_tirx.IRModule(
            {
                "main": te.create_function(
                    [a, te.compute((n,), lambda i: a[i] * 1.25 + 2.0, name="ew_b")]
                )
            }
        ),
        ((n,), (n,)),
        lambda x: x * 1.25 + 2.0,
    )
    r = te.reduce_axis((0, n), name="rk")
    ra = te.placeholder((n,), dtype="float32", name="red_a")
    yield (
        "reduction",
        tvm_tirx.IRModule(
            {
                "main": te.create_function(
                    [ra, te.compute((), lambda: te.sum(ra[r], axis=r), name="red_b")]
                )
            }
        ),
        ((n,), ()),
        lambda x: np.asarray(np.sum(x), dtype="float32").reshape(()),
    )
    m = 8
    k = te.reduce_axis((0, m), name="mk")
    ma = te.placeholder((m, m), dtype="float32", name="mm_a")
    mb = te.placeholder((m, m), dtype="float32", name="mm_b")
    mc = te.compute((m, m), lambda i, j: te.sum(ma[i, k] * mb[k, j], axis=k), name="mm_c")
    yield (
        "matmul",
        tvm_tirx.IRModule({"main": te.create_function([ma, mb, mc])}),
        ((m, m), (m, m), (m, m)),
        lambda x, y: x @ y,
    )
    # A deliberately non-trivial graph keeps multiple intermediate tensors
    # live, exercising lifetime analysis and reuse rather than a single output.
    ca = te.placeholder((n,), dtype="float32", name="chain_a")
    c1 = te.compute((n,), lambda i: ca[i] + 1.0, name="chain_1")
    c2 = te.compute((n,), lambda i: c1[i] * 2.0, name="chain_2")
    c3 = te.compute((n,), lambda i: c2[i] - 3.0, name="chain_3")
    yield (
        "intermediate_chain",
        tvm_tirx.IRModule({"main": te.create_function([ca, c3])}),
        ((n,), (n,)),
        lambda x: (x + 1.0) * 2.0 - 3.0,
    )


def run_case(name, mod, shapes, expected, cache_dir):
    rows = []
    for adaptive in (False, True):
        cfg = AdaptiveConfig(enabled=adaptive, cache_dir=cache_dir, cache_capacity=8)
        compiler = AdaptiveCompiler(cfg)
        compile_times = []
        executable = None
        for _ in range(5):
            start = time.perf_counter()
            executable = compiler.compile(mod, target="c")
            compile_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        runtime = executable.jit() if callable(getattr(executable, "jit", None)) else executable
        jit_s = time.perf_counter() - start
        fn = runtime.get_function("main")
        inputs = [aligned(shape) for shape in shapes[:-1]]
        output = aligned(shapes[-1])
        inputs.extend([output])
        for i, tensor in enumerate(inputs[:-1]):
            tensor[:] = (np.arange(tensor.size, dtype="float32") + i).reshape(tensor.shape)
        run_times = []
        for _ in range(5):
            output[...] = 0
            start = time.perf_counter()
            fn(*inputs)
            run_times.append(time.perf_counter() - start)
        guard = RegressionGuard().require(RegressionGuard().check(expected(*inputs[:-1]), output))
        event = compiler.attribution.events[0]
        rows.append(
            {
                "workload": name,
                "target": "c",
                "adaptive": adaptive,
                "compile_p50_s": statistics.median(compile_times),
                "compile_p95_s": percentile(compile_times, 95),
                "jit_s": jit_s,
                "run_p50_ms": statistics.median(run_times) * 1000,
                "run_p95_ms": percentile(run_times, 95) * 1000,
                "peak_bytes": event.get("memory", {}).get("peak_bytes", 0),
                "peak_rss_bytes": event.get("peak_rss_bytes"),
                "cache_hit": any(e.get("hit", False) for e in compiler.attribution.events),
                "correct": guard["correct"],
            }
        )
    return rows


def run():
    out = Path("results")
    out.mkdir(exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(dir=out) as cache_dir:
        for name, mod, shapes, expected in workloads():
            rows.extend(run_case(name, mod, shapes, expected, cache_dir))
        # Independent one-component ablations on the elementwise workload.
        name, mod, shapes, expected = next(workloads())
        for component in (
            "analyzer",
            "scheduler",
            "cost_model",
            "memory_planner",
            "cache",
            "regression_guard",
            "attribution",
        ):
            flags = {component: False}
            if component != "cache":
                flags["cache"] = False
            compiler = AdaptiveCompiler(AdaptiveConfig(**flags))
            start = time.perf_counter()
            executable = compiler.compile(mod, target="c")
            compile_s = time.perf_counter() - start
            runtime = executable.jit()
            fn = runtime.get_function("main")
            x = aligned((64,))
            y = aligned((64,))
            x[:] = np.arange(64, dtype="float32")
            start = time.perf_counter()
            fn(x, y)
            run_ms = (time.perf_counter() - start) * 1000
            guard = RegressionGuard().require(RegressionGuard().check(x * 1.25 + 2.0, y))
            rows.append(
                {
                    "workload": name,
                    "target": "c",
                    "ablation": component,
                    "compile_s": compile_s,
                    "run_ms": run_ms,
                    "peak_rss_bytes": compiler.attribution.events[0].get("peak_rss_bytes"),
                    "correct": guard["correct"],
                }
            )
    (out / "adaptive_cpu.json").write_text(json.dumps(rows, indent=2))
    with (out / "adaptive_cpu.csv").open("w", newline="") as f:
        fields = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run()
