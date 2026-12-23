# Adaptive Compiler Architecture

`python/tvm/adaptive/framework.py` is an opt-in integration layer around the current TVM Python build path. It consumes `IRModule`/TIR, measures structure, scores the target with a deterministic CPU/cache heuristic, applies a memory budget gate, and invokes `tvm.build`. The artifact cache key includes structural IR hash, target, complete configuration, and Python version; capacity is bounded by LRU eviction. Attribution records actual build and cache events. Regression checking is exposed as a numerical gate for callers that compare reference and optimized runtime outputs.

All defaults preserve ordinary TVM compilation. Unsupported dynamic or unavailable native paths fail closed and leave the caller responsible for fallback.
