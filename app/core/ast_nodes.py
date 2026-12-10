"""
Night Watch — Typed Rule AST.

The typed mirror of the JSON condition shapes in *Night Watch Rule Language*
§1.1:

    compiled rule { id: string,
                    when: condition,
                    then: { decision: decision, reason: reason,
                            freeze: boolean },
                    stop: boolean }

    condition     { "fact": keyword, "op": operator, "value": value }
                | { "all": [ condition, ... ] }
                | { "any": [ condition, ... ] }
                | { "not": condition }

Every node supports two equivalent representations:

* **Typed objects** — the dataclasses below. Cheap to construct, hash and
  compare; this is what the rule engine walks.
* **Plain dicts** — via ``to_dict()`` on every node, and ``from_dict()`` on
  the root types. This is the wire/interchange form and is exactly what the
  Rule Language §1.1 grammar describes.

Nesting depth
-------------
Rule Language §1.1: "at most 5 levels of nesting". ``MAX_NESTING_DEPTH`` is
the compile-time limit; `depth()` measures a subtree and
`validate_nesting()` raises when a tree exceeds it.

Truth of an empty group (Rule Language §1.3)
--------------------------------------------
* An empty ``all`` is TRUE ("every child is true" — vacuously).
* An empty ``any`` is FALSE ("at least one child is true" — none).

Dependency direction: `ast_nodes` imports only from `contracts` and
`keywords`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .contracts import Decision
from .keywords import DECISIONS, REASON_CODES

__all__ = [
    "MAX_NESTING_DEPTH",
    "Operator",
    "ConditionNode",
    "FactCondition",
    "AllCondition",
    "AnyCondition",
    "NotCondition",
    "OutcomeAction",
    "CompiledRule",
    "AstValidationError",
    "depth",
    "validate_nesting",
    "condition_from_dict",
    "rule_from_dict",
]


class AstValidationError(ValueError):
    """Raised when a rule AST is structurally invalid.

    `compiler.py` raises this (wrapped as `CompilationError`) before a
    ruleset ever reaches the rule engine, so this exception signals a
    programming error rather than an expected runtime condition.
    """


#: Maximum nesting depth of a condition tree (Rule Language §1.1).
MAX_NESTING_DEPTH = 5

#: The operators of Rule Language §1.4.
Operator = str


# ---------------------------------------------------------------------------
# Condition nodes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FactCondition:
    """A leaf comparison: ``{"fact": f, "op": o, "value": v}``.

    The fact is a keyword of the §2 table. A keyword the table does not
    define reads a MISSING fact (Rule Language §1.6 item 5), which every
    operator except ``is_missing`` evaluates to False.
    """

    fact: str
    op: Operator
    value: Any = None

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the Rule Language §1.1 leaf shape."""
        return {"fact": self.fact, "op": self.op, "value": self.value}

    def collect_facts(self) -> set[str]:
        """Return the fact keyword this leaf reads."""
        return {self.fact}


@dataclass(frozen=True, slots=True)
class AllCondition:
    """A conjunction: ``{"all": [c1, c2, ...]}``.

    True when EVERY child is true. An empty ``all`` is True.
    """

    conditions: tuple["ConditionNode", ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the Rule Language §1.1 ``all`` shape."""
        return {"all": [child.to_dict() for child in self.conditions]}

    def collect_facts(self) -> set[str]:
        """Return every fact keyword read anywhere in this subtree."""
        found: set[str] = set()
        for child in self.conditions:
            found |= child.collect_facts()
        return found


@dataclass(frozen=True, slots=True)
class AnyCondition:
    """A disjunction: ``{"any": [c1, c2, ...]}``.

    True when AT LEAST ONE child is true. An empty ``any`` is False.
    """

    conditions: tuple["ConditionNode", ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the Rule Language §1.1 ``any`` shape."""
        return {"any": [child.to_dict() for child in self.conditions]}

    def collect_facts(self) -> set[str]:
        """Return every fact keyword read anywhere in this subtree."""
        found: set[str] = set()
        for child in self.conditions:
            found |= child.collect_facts()
        return found


@dataclass(frozen=True, slots=True)
class NotCondition:
    """A negation: ``{"not": c}``.

    True when the child is false. It negates the child's BOOLEAN result, so
    a child that evaluates to False because its fact was missing becomes
    True here (Rule Language §1.4, "WANTED: Missing facts and type
    mismatches").
    """

    condition: "ConditionNode"

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the Rule Language §1.1 ``not`` shape."""
        return {"not": self.condition.to_dict()}

    def collect_facts(self) -> set[str]:
        """Return every fact keyword read anywhere in this subtree."""
        return self.condition.collect_facts()


#: Union of the four condition node types.
ConditionNode = FactCondition | AllCondition | AnyCondition | NotCondition


# ---------------------------------------------------------------------------
# Outcome and rule
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OutcomeAction:
    """What a rule does when it matches: ``then``.

    ``decision`` is one of ``APPROVE`` / ``HOLD`` / ``DECLINE``.
    ``reason`` is a fraud reason code or ``NONE``.
    ``freeze`` is only ever set on a DECLINE rule; not saying it means False
    (Rule Language §1.2).
    """

    decision: Decision
    reason: str
    freeze: bool = False

    def __post_init__(self) -> None:
        if self.decision not in (
            Decision.APPROVE,
            Decision.HOLD,
            Decision.DECLINE,
        ):
            raise AstValidationError(f"Invalid decision: {self.decision!r}")
        if self.reason not in REASON_CODES:
            raise AstValidationError(f"Invalid reason code: {self.reason!r}")
        if self.freeze and self.decision is not Decision.DECLINE:
            raise AstValidationError("Only a DECLINE rule may freeze the account")

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the Rule Language §1.1 ``then`` shape."""
        return {
            "decision": self.decision.value,
            "reason": self.reason,
            "freeze": self.freeze,
        }


@dataclass(frozen=True, slots=True)
class CompiledRule:
    """One compiled rule.

    ``id`` is the stable rule identifier. It is the secondary sort key:
    rules are evaluated by ``(priority ASC, id ASC)`` where ``id`` comparison
    is plain ASCII code-point ordering, NOT a natural/numeric ordering.
    """

    id: str
    when: ConditionNode
    then: OutcomeAction
    stop: bool = False
    priority: int = 0
    enabled: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            raise AstValidationError("CompiledRule.id must be a non-empty string")
        if not isinstance(self.priority, int) or isinstance(self.priority, bool):
            raise AstValidationError("CompiledRule.priority must be an int")

    @property
    def decision(self) -> Decision:
        """The decision this rule produces when it matches."""
        return self.then.decision

    @property
    def reason(self) -> str:
        """The reason code this rule produces when it matches."""
        return self.then.reason

    @property
    def freeze(self) -> bool:
        """Whether this rule freezes the account when it matches."""
        return self.then.freeze

    @property
    def sort_key(self) -> tuple[int, str]:
        """Evaluation order key: priority ascending, then id ascending."""
        return (self.priority, self.id)

    def collect_facts(self) -> set[str]:
        """Return every fact keyword this rule reads."""
        return self.when.collect_facts()

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the Rule Language §1.1 compiled-rule shape."""
        return {
            "id": self.id,
            "when": self.when.to_dict(),
            "then": self.then.to_dict(),
            "stop": self.stop,
            "priority": self.priority,
            "enabled": self.enabled,
            "description": self.description,
        }


# ---------------------------------------------------------------------------
# Depth
# ---------------------------------------------------------------------------


def depth(node: ConditionNode) -> int:
    """Return the nesting depth of a condition tree.

    A leaf has depth 1. An ``all``/``any`` has one more than its deepest
    child; a ``not`` has one more than its child.
    """
    if isinstance(node, FactCondition):
        return 1
    if isinstance(node, (AllCondition, AnyCondition)):
        if not node.conditions:
            return 1
        return 1 + max(depth(child) for child in node.conditions)
    if isinstance(node, NotCondition):
        return 1 + depth(node.condition)
    raise AstValidationError(f"Unknown condition node: {node!r}")


def validate_nesting(node: ConditionNode, limit: int = MAX_NESTING_DEPTH) -> int:
    """Validate that a condition tree nests no deeper than `limit`.

    Args:
        node: The root of the tree.
        limit: The maximum permitted depth.

    Returns:
        The measured depth.

    Raises:
        AstValidationError: If the tree is deeper than `limit`.
    """
    measured = depth(node)
    if measured > limit:
        raise AstValidationError(
            f"Condition nests {measured} levels deep; the maximum is {limit}"
        )
    return measured


# ---------------------------------------------------------------------------
# Dict conversion
# ---------------------------------------------------------------------------


def condition_from_dict(raw: Mapping[str, Any]) -> ConditionNode:
    """Build a typed condition node from its Rule Language §1.1 dict shape.

    Args:
        raw: A mapping with exactly one of the keys ``fact``/``all``/
            ``any``/``not``.

    Returns:
        The typed condition node.

    Raises:
        AstValidationError: If the mapping does not describe exactly one
            recognised node shape.
    """
    if "fact" in raw:
        unknown = set(raw) - {"fact", "op", "value"}
        if unknown:
            raise AstValidationError(f"Unexpected keys on a leaf: {sorted(unknown)}")
        if "op" not in raw:
            raise AstValidationError("A leaf condition requires 'op'")
        return FactCondition(fact=raw["fact"], op=raw["op"], value=raw.get("value"))

    if "all" in raw:
        unknown = set(raw) - {"all"}
        if unknown:
            raise AstValidationError(f"Unexpected keys on an 'all': {sorted(unknown)}")
        return AllCondition(
            tuple(condition_from_dict(child) for child in raw["all"])
        )

    if "any" in raw:
        unknown = set(raw) - {"any"}
        if unknown:
            raise AstValidationError(f"Unexpected keys on an 'any': {sorted(unknown)}")
        return AnyCondition(
            tuple(condition_from_dict(child) for child in raw["any"])
        )

    if "not" in raw:
        unknown = set(raw) - {"not"}
        if unknown:
            raise AstValidationError(f"Unexpected keys on a 'not': {sorted(unknown)}")
        return NotCondition(condition_from_dict(raw["not"]))

    raise AstValidationError(
        f"Condition must have one of 'fact', 'all', 'any', 'not'; got {sorted(raw)}"
    )


def rule_from_dict(raw: Mapping[str, Any]) -> CompiledRule:
    """Build a typed compiled rule from its dict shape.

    Args:
        raw: A mapping with ``id``, ``when``, ``then`` and optionally
            ``stop``, ``priority``, ``enabled`` and ``description``.

    Returns:
        The typed compiled rule.

    Raises:
        AstValidationError: If the mapping is missing a required key or
            carries an invalid decision or reason code.
    """
    for key in ("id", "when", "then"):
        if key not in raw:
            raise AstValidationError(f"A compiled rule requires {key!r}")

    then = raw["then"]
    decision = then.get("decision")
    if decision not in DECISIONS:
        raise AstValidationError(f"Invalid decision: {decision!r}")
    reason = then.get("reason")
    if reason not in REASON_CODES:
        raise AstValidationError(f"Invalid reason code: {reason!r}")

    return CompiledRule(
        id=raw["id"],
        when=condition_from_dict(raw["when"]),
        then=OutcomeAction(
            decision=Decision(decision),
            reason=reason,
            freeze=bool(then.get("freeze", False)),
        ),
        stop=bool(raw.get("stop", False)),
        priority=raw.get("priority", 0),
        enabled=bool(raw.get("enabled", True)),
        description=raw.get("description", ""),
    )
