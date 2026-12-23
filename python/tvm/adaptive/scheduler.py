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

"""Dependency-safe optional pass scheduling."""

PASS_DEPENDENCIES = {"RemoveNoOp": ("Simplify",), "Lower": ("RemoveNoOp",)}


def topological_passes(names, available):
    """Return a deterministic dependency-ordered subset, or raise on bad graphs."""
    requested = set(names)
    for name in tuple(requested):
        requested.update(PASS_DEPENDENCIES.get(name, ()))
    unknown = requested - set(available)
    if unknown:
        raise RuntimeError(f"adaptive pass unavailable: {sorted(unknown)}")
    result, visiting, visited = [], set(), set()

    def visit(name):
        if name in visited:
            return
        if name in visiting:
            raise RuntimeError(f"adaptive pass dependency cycle at {name}")
        visiting.add(name)
        for dep in PASS_DEPENDENCIES.get(name, ()):
            if dep in requested:
                visit(dep)
        visiting.remove(name)
        visited.add(name)
        result.append(name)

    for name in sorted(requested):
        visit(name)
    return result


def choose_passes(config, cost, available):
    if not config.scheduler:
        return []
    score = float(cost.get("score", 0.0))
    if config.cost_model and score >= 1e-10:
        return []
    requested = [x for x in ("Simplify", "RemoveNoOp") if x in available]
    return topological_passes(requested, available)
