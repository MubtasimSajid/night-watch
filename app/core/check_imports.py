"""Architectural check: verifies the core modules form an acyclic import graph.

Layering (each layer may only import from the layers below it):

    keywords            no internal core dependencies
      ^
    contracts           keywords
      ^
    ast_nodes           contracts, keywords
      ^
    operators           no internal core dependencies
    feature_extractor   contracts, keywords
    rule_engine         contracts, ast_nodes, operators

`contracts.py` is the shared type home. `keywords.py` is the keyword
catalog. Neither may import any other core module beyond what is listed
above, and no module may import itself transitively.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CORE = ROOT / "app" / "core"
TARGETS = (
    "keywords",
    "contracts",
    "ast_nodes",
    "operators",
    "feature_extractor",
    "compiler",
    "rule_engine",
)

#: The internal core modules each target is ALLOWED to import.
ALLOWED: dict[str, set[str]] = {
    "keywords": set(),
    "contracts": {"keywords"},
    "ast_nodes": {"contracts", "keywords"},
    "operators": set(),
    "feature_extractor": {"contracts", "keywords"},
    "compiler": {"contracts", "ast_nodes", "keywords", "operators"},
    "rule_engine": {"contracts", "ast_nodes", "operators"},
}


def internal_deps(path: Path) -> set[str]:
    """Return the internal core modules that `path` imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 1:
                if node.module:
                    # `from .contracts import X`
                    deps.add(node.module.split(".")[-1])
                else:
                    # `from . import keywords as _keywords`
                    for alias in node.names:
                        deps.add(alias.name.split(".")[-1])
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

    # Each module may only import the modules the layering allows.
    for name, allowed in ALLOWED.items():
        if name not in graph:
            continue
        illegal = graph[name] - allowed
        if illegal:
            print(
                f"FAIL  {name}.py imports {sorted(illegal)}; "
                f"only {sorted(allowed) or '(none)'} is allowed"
            )
            failures += 1
        else:
            print(f"PASS  {name}.py imports only allowed modules")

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
    import app.core.ast_nodes  # noqa: F401
    import app.core.ast_nodes as _ast_nodes  # noqa: F401
    import app.core.compiler  # noqa: F401
    import app.core.contracts  # noqa: F401
    import app.core.feature_extractor  # noqa: F401
    import app.core.keywords  # noqa: F401
    import app.core.operators  # noqa: F401
    import app.core.rule_engine  # noqa: F401

    print("PASS  runtime import of every core module")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
