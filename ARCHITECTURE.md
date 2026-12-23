<!--- Licensed to the Apache Software Foundation (ASF) under one -->
<!--- or more contributor license agreements.  See the NOTICE file -->
<!--- distributed with this work for additional information -->
<!--- regarding copyright ownership.  The ASF licenses this file -->
<!--- to you under the Apache License, Version 2.0 (the -->
<!--- "License"); you may not use this file except in compliance -->
<!--- with the License.  You may obtain a copy of the License at -->

<!---   http://www.apache.org/licenses/LICENSE-2.0 -->

<!--- Unless required by applicable law or agreed to in writing, -->
<!--- software distributed under the License is distributed on an -->
<!--- "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY -->
<!--- KIND, either express or implied.  See the License for the -->
<!--- specific language governing permissions and limitations -->
<!--- under the License. -->

# Adaptive Compiler Architecture

`python/tvm/adaptive/framework.py` is an opt-in integration layer around the current TVM Python build path. It consumes `IRModule`/TIR, measures structure, scores the target with a deterministic CPU/cache heuristic, applies a memory budget gate, and invokes `tvm.build`. The artifact cache key includes structural IR hash, target, complete configuration, and Python version; capacity is bounded by LRU eviction. Attribution records actual build and cache events. Regression checking is exposed as a numerical gate for callers that compare reference and optimized runtime outputs.

All defaults preserve ordinary TVM compilation. Unsupported dynamic or unavailable native paths fail closed and leave the caller responsible for fallback.
