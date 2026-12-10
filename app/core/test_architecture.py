"""Architectural test: the core import graph must stay acyclic and layered.

Runs the checks in `check_imports.py` under pytest so a layering violation
fails the suite rather than only a manual script.

Run: python -m pytest app/core/test_architecture.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core import check_imports  # noqa: E402


def test_import_graph_is_acyclic_and_layered():
    """Every core module imports only what the layering allows.

    The layering is:

        keywords            no internal core dependencies
          ^
        contracts           keywords
          ^
        ast_nodes           contracts, keywords
          ^
        operators           no internal core dependencies
        feature_extractor   contracts, keywords
        rule_engine         contracts, ast_nodes, operators
    """
    assert check_imports.main() == 0


def test_every_core_module_exists():
    for name in check_imports.TARGETS:
        assert (check_imports.CORE / f"{name}.py").exists(), f"missing {name}.py"


def test_contracts_depends_only_on_keywords():
    deps = check_imports.internal_deps(check_imports.CORE / "contracts.py")
    assert deps <= {"keywords"}


def test_keywords_and_operators_depend_on_nothing_internal():
    for name in ("keywords", "operators"):
        deps = check_imports.internal_deps(check_imports.CORE / f"{name}.py")
        assert deps == set(), f"{name}.py must not import other core modules"
