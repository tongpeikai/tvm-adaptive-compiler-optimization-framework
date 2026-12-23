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
