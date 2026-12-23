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

"""Conservative tensor lifetime and budget planning for adaptive compilation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TensorInterval:
    name: str
    first_use: int
    last_use: int
    nbytes: int


class LifetimePlanner:
    """Greedy interval planner; aliases and symbolic extents conservatively escape."""

    def plan_intervals(self, intervals, budget):
        ordered = sorted(intervals, key=lambda x: (x.first_use, x.last_use, x.name))
        active, free, assignments = [], [], {}
        peak = 0
        for item in ordered:
            still = []
            for end, slot, size in active:
                if end < item.first_use:
                    free.append((slot, size))
                else:
                    still.append((end, slot, size))
            active = still
            reuse = next((x for x in free if x[1] >= item.nbytes), None)
            if reuse:
                free.remove(reuse)
                slot, size = reuse[0], reuse[1]
            else:
                slot = sum(x[1] for x in active) + sum(x[1] for x in free)
                size = item.nbytes
            assignments[item.name] = {"offset": slot, "size": item.nbytes, "reused": bool(reuse)}
            active.append((item.last_use, slot, size))
            peak = max(peak, sum(x[2] for x in active))
        return {
            "peak_bytes": peak,
            "budget_bytes": budget,
            "within_budget": peak <= budget,
            "assignments": assignments,
            "reuse_count": sum(x["reused"] for x in assignments.values()),
        }


def conservative_intervals(metrics):
    """Create deterministic intervals from analyzer summaries when exact liveness is unavailable."""
    total = int(metrics.get("memory_bytes", 0))
    count = max(1, int(metrics.get("buffers", 0)))
    each = max(1, total // count)
    return [TensorInterval(f"buffer_{i}", i, min(count, i + 2), each) for i in range(count)]
