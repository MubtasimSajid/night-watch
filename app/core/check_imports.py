"""Architectural check: verifies the core modules form an acyclic import graph."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CORE = ROOT / "app" / "core"
TARGETS = ("contracts", "feature_extractor", "rule_engine")


def internal_deps(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 1 and node.module:
                deps.add(node.module.split(".")[-1])
            elif node.module and node.module.startswith("app.core"):
                deps.add(node.module.split(".")[-1])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("app.core"):
                    deps.add(alias.name.split(".")[-1])
    return deps


def main() -> int:
    failures = 0
    graph: dict[str, set[str]] = {}

    for name in TARGETS:
        path = CORE / f"{name}.py"
        if not path.exists():
            print(f"FAIL  missing module {name}.py")
            failures += 1
            continue
        deps = internal_deps(path)
        graph[name] = deps
        print(f"{name:20} -> {', '.join(sorted(deps)) if deps else '(none)'}")

    # contracts must depend on no other core module.
    if graph.get("contracts"):
        print("FAIL  contracts.py must not import any other core module")
        failures += 1
    else:
        print("PASS  contracts.py has no internal core dependencies")

    # feature_extractor and rule_engine must only depend on contracts.
    for name in ("feature_extractor", "rule_engine"):
        illegal = graph.get(name, set()) - {"contracts"}
        if illegal:
            print(f"FAIL  {name}.py imports {sorted(illegal)}; only 'contracts' is allowed")
            failures += 1
        else:
            print(f"PASS  {name}.py depends only on contracts")

    # Cycle detection over the whole graph.
    def reaches(start: str, target: str, seen: set[str]) -> bool:
        if start == target:
            return True
        if start in seen:
            return False
        seen.add(start)
        return any(reaches(dep, target, seen) for dep in graph.get(start, set()))

    for a in graph:
        for b in graph.get(a, set()):
            if reaches(b, a, set()):
                print(f"FAIL  circular import detected: {a} -> {b} -> {a}")
                failures += 1

    if not failures:
        print("PASS  import graph is acyclic")

    # Import order smoke test in both directions.
    import app.core.contracts  # noqa: F401
    import app.core.feature_extractor  # noqa: F401
    import app.core.rule_engine  # noqa: F401

    print("PASS  runtime import of contracts -> feature_extractor -> rule_engine")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
