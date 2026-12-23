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

# Experimental Report

The benchmark in `benchmarks/adaptive_cpu.py` generates fixed small float32 tensors for elementwise, reduction, matrix multiplication, and a three-stage intermediate chain. Each mode performs five compile and five runtime measurements and executes the generated C target through TVM-TIRx JIT. The latest run produced 15 result rows: eight baseline/adaptive workload rows and seven independent ablations. Every row reported `correct=true`; adaptive rows reported cache hits and planned peak bytes of `16` for simple workloads and `32` for the intermediate chain. The eight baseline/adaptive rows had 4/8 cache hits, and the maximum measured process RSS was `119.93 MiB`. Across adaptive and baseline rows, compile P50 ranged from `1.048` to `6.181 ms`, compile P95 from `3.078` to `273.121 ms`, and runtime P50 from `0.000347` to `0.001776 ms`. Raw JSON is in `results/`; CSV is intentionally excluded because TVM's upstream file-type lint rejects checked-in CSV artifacts. The experiment intentionally uses C target because this local build has LLVM disabled.
