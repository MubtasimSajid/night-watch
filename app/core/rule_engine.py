"""
Night Watch — AST Rule Evaluation.

Evaluates a `CompiledRuleset` against the facts computed for one event.

Evaluation guarantees
---------------------
1. Rules are evaluated in ascending `(priority, id)` order. `id` ties are
   broken by ASCII code-point ordering (plain Python `str` comparison), NOT by
   numeric suffix ordering.
2. Rules with `enabled == False` are skipped entirely — they are never
   evaluated, never matched, and their keywords are never exposed.
3. Evaluation stops immediately after the first matched rule whose `stop` is
   True. That rule's decision is final.
4. If NO rule matches, the ruleset's `default` decision and reason are used.
5. Strict JSON typing: `bool` is never an `int`. A fact whose value is `True`
   does not satisfy `eq 1`, and `False` does not satisfy `eq 0`.
6. Missing/null semantics: EVERY operator except `is_missing` returns False
   when the fact is absent, null, or of a mismatched type. This includes
   `neq` and `not_in` — "the value is not equal to X" is NOT a licence to
   match a missing value.
7. `is_missing` returns True when the fact is absent or null, and False when
   the fact holds a value (including `0`, `False` and `""`).

Dependency direction: `rule_engine` imports only from `contracts`.
"""

from __future__ import annotations

import unicodedata
from typing import Any, Mapping

from .contracts import (
    CompiledCondition,
    CompiledRule,
    CompiledRuleset,
    Decision,
    ExtractionContext,
    RuleEvaluationResult,
)

__all__ = [
    "evaluate_ruleset",
    "evaluate_condition",
    "apply_operator",
    "RuleEvaluationError",
]

#: Operators supported by the engine.
SUPPORTED_OPERATORS: frozenset[str] = frozenset(
    {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"}
)


class RuleEvaluationError(RuntimeError):
    """Raised when a rule AST is structurally invalid.

    A malformed AST should never reach the engine — `compiler.py` rejects it
    at compile time with `CompilationError`. This exception is a safety net
    for a programming error, not an expected runtime condition.
    """


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def evaluate_ruleset(
    ruleset: CompiledRuleset,
    event: Mapping[str, Any],
    facts: Mapping[str, Any],
    context: ExtractionContext | None = None,
) -> RuleEvaluationResult:
    """Evaluate the active ruleset against one money event.

    Args:
        ruleset: The active compiled ruleset. Only its enabled rules are
            considered.
        event: The current event payload. Used to resolve `event.*` keywords
            referenced by rule conditions.
        facts: The facts and features computed by `feature_extractor.compute_facts`.
            Only keywords read by enabled rules are present here.
        context: The extraction context. Required when a rule references an
            `event.*` keyword, because `event.*` resolution needs the raw
            event payload; pass the same context that produced `facts`.

    Returns:
        A `RuleEvaluationResult` containing the decision, ordered reason codes,
        ordered matched rule ids, the freeze flag, the evaluated facts and a
        human-readable explanation.

    Raises:
        RuleEvaluationError: If a condition node is structurally invalid.
    """
    enabled = ruleset.enabled_rules()

    matched: list[CompiledRule] = []
    reason_codes: list[str] = []
    consulted: dict[str, Any] = {}
    stopped = False

    for rule in enabled:
        hit = evaluate_condition(
            rule.condition, facts, event=event, context=context, consulted=consulted
        )
        if not hit:
            continue

        matched.append(rule)
        _append_reason(reason_codes, rule.reason)
        if rule.stop:
            stopped = True
            break

    if matched:
        # The controlling matched rule is the last one matched. When a rule
        # carries `stop: True` it is necessarily the last one, and its
        # decision wins. Otherwise the most severe matched decision wins.
        decision = _resolve_decision(matched)
    else:
        decision = ruleset.default_decision
        _append_reason(reason_codes, ruleset.default_reason)

    if not reason_codes:
        reason_codes.append("NONE")

    freeze = (
        decision == Decision.DECLINE
        and any(
            rule.decision == Decision.DECLINE and rule.freeze for rule in matched
        )
    )

    matched_ids = tuple(rule.id for rule in matched)
    explanation = _build_explanation(decision, matched_ids, reason_codes)

    return RuleEvaluationResult(
        decision=decision,
        reason_codes=tuple(reason_codes),
        matched_rules=matched_ids,
        freeze=freeze,
        evaluated_facts=consulted,
        explanation=explanation,
    )


def evaluate_condition(
    condition: CompiledCondition,
    facts: Mapping[str, Any],
    event: Mapping[str, Any] | None = None,
    context: ExtractionContext | None = None,
    consulted: dict[str, Any] | None = None,
) -> bool:
    """Evaluate one AST node against the fact map.

    Args:
        condition: The AST node.
        facts: Computed facts (non-`event.*` keys).
        event: The current event payload, for `event.*` resolution.
        context: The extraction context, used as a fallback source for
            `event.*` resolution when `event` is not supplied.
        consulted: Optional mutable mapping that records every fact keyword
            actually read during this evaluation, with its resolved value.
            The rule engine uses it to build `RuleEvaluationResult.evaluated_facts`.

    Returns:
        The boolean result of the node.

    Raises:
        RuleEvaluationError: If the node is structurally invalid.
    """
    if condition.is_leaf:
        fact_name = condition.fact
        op = condition.op
        if fact_name is None or op is None:
            raise RuleEvaluationError("Leaf condition requires 'fact' and 'op'")
        if op not in SUPPORTED_OPERATORS:
            raise RuleEvaluationError(f"Unsupported operator: {op!r}")

        value = _resolve_fact(fact_name, facts, event, context)
        if consulted is not None:
            # Only record non-event facts: `event.*` values are never echoed.
            if not fact_name.startswith("event."):
                consulted[fact_name] = value
        return apply_operator(op, value, condition.value)

    if condition.all_of is not None:
        return all(
            evaluate_condition(child, facts, event, context, consulted)
            for child in condition.all_of
        )

    if condition.any_of is not None:
        return any(
            evaluate_condition(child, facts, event, context, consulted)
            for child in condition.any_of
        )

    if condition.not_of is not None:
        return not evaluate_condition(
            condition.not_of, facts, event, context, consulted
        )

    raise RuleEvaluationError("Condition node has no recognised shape")


def apply_operator(op: str, actual: Any, expected: Any) -> bool:
    """Apply a single operator with strict typing and missing-value semantics.

    Args:
        op: One of `eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `in`, `not_in`,
            `contains_any`, `is_missing`.
        actual: The resolved fact value (``None`` means missing).
        expected: The literal from the rule AST.

    Returns:
        The comparison result. Every operator except `is_missing` returns
        False for a missing or type-mismatched fact.
    """
    if op == "is_missing":
        return actual is None

    if actual is None:
        # Missing/null fact: all other operators are False, including
        # `neq` and `not_in`.
        return False

    if op == "eq":
        return _strict_eq(actual, expected)

    if op == "neq":
        # False when types mismatch; True only for a genuine value difference.
        if not _types_compatible(actual, expected):
            return False
        return not _strict_eq(actual, expected)

    if op in {"gt", "gte", "lt", "lte"}:
        if isinstance(actual, bool) or isinstance(expected, bool):
            return False
        if not isinstance(actual, (int, float)) or not isinstance(expected, (int, float)):
            return False
        if op == "gt":
            return actual > expected
        if op == "gte":
            return actual >= expected
        if op == "lt":
            return actual < expected
        return actual <= expected

    if op == "in":
        if not isinstance(expected, (list, tuple, set, frozenset)):
            return False
        return any(_strict_eq(actual, candidate) for candidate in expected)

    if op == "not_in":
        if not isinstance(expected, (list, tuple, set, frozenset)):
            return False
        if expected and not _types_compatible(actual, expected[0]):
            # Mismatched type against the candidate list -> False, not True.
            return False
        return not any(_strict_eq(actual, candidate) for candidate in expected)

    if op == "contains_any":
        if not isinstance(actual, str):
            return False
        if not isinstance(expected, (list, tuple, set, frozenset)):
            return False
        # Normalization order matters: lowercase FIRST, then NFC. Applying NFC
        # before lowercasing can split a composed capital into a decomposed
        # sequence whose lowercase form no longer matches the other side.
        normalized_actual = unicodedata.normalize("NFC", actual.lower())
        for candidate in expected:
            if not isinstance(candidate, str):
                continue
            normalized_candidate = unicodedata.normalize("NFC", candidate.lower())
            if normalized_candidate in normalized_actual:
                return True
        return False

    raise RuleEvaluationError(f"Unsupported operator: {op!r}")


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _resolve_fact(
    fact_name: str,
    facts: Mapping[str, Any],
    event: Mapping[str, Any] | None,
    context: ExtractionContext | None,
) -> Any:
    """Resolve a fact keyword to its value, or ``None`` when unavailable."""
    if fact_name.startswith("event."):
        if event is not None:
            return _resolve_event_path(fact_name, event)
        if context is not None:
            return _resolve_event_path(fact_name, context.event)
        return None
    return facts.get(fact_name)


def _resolve_event_path(fact_name: str, event: Mapping[str, Any]) -> Any:
    """Resolve a dotted path such as ``event.counterparty.account_id``."""
    node: Any = event
    for part in fact_name.split(".")[1:]:
        if not isinstance(node, Mapping):
            return None
        if part not in node:
            return None
        node = node[part]
        if node is None:
            return None
    return node


def _types_compatible(actual: Any, expected: Any) -> bool:
    """Return True when `actual` and `expected` are of comparable JSON types.

    Booleans are never comparable with numbers, and numbers are never
    comparable with strings.
    """
    actual_is_bool = isinstance(actual, bool)
    expected_is_bool = isinstance(expected, bool)
    if actual_is_bool != expected_is_bool:
        return False
    if actual_is_bool:
        return True
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return True
    if isinstance(actual, str) and isinstance(expected, str):
        return True
    if actual is None or expected is None:
        return False
    return type(actual) is type(expected)


def _strict_eq(actual: Any, expected: Any) -> bool:
    """Equality with strict JSON typing: `True != 1`, `False != 0`."""
    if not _types_compatible(actual, expected):
        return False
    if isinstance(actual, bool):
        return actual is expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return actual == expected
    if isinstance(actual, str) and isinstance(expected, str):
        return actual == expected
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            _strict_eq(a, b) for a, b in zip(actual, expected)
        )
    return actual == expected


def _append_reason(reason_codes: list[str], reason: str) -> None:
    """Append a reason code, preserving order and skipping duplicates."""
    if reason and reason not in reason_codes:
        reason_codes.append(reason)


def _resolve_decision(matched: list[CompiledRule]) -> Decision:
    """Resolve the controlling decision from the matched rules.

    The controlling rule is the LAST matched rule — which is the `stop: True`
    rule whenever one matched, because evaluation halts there. When multiple
    non-stop rules matched, severity ordering applies:
    ``DECLINE > HOLD > APPROVE``.
    """
    if not matched:
        raise RuleEvaluationError("Cannot resolve a decision from zero rules")
    controlling = matched[-1]
    if controlling.stop:
        return controlling.decision
    for candidate in reversed(matched):
        if candidate.decision == Decision.DECLINE:
            return Decision.DECLINE
    for candidate in reversed(matched):
        if candidate.decision == Decision.HOLD:
            return Decision.HOLD
    return Decision.APPROVE


def _build_explanation(
    decision: Decision,
    matched_ids: tuple[str, ...],
    reason_codes: tuple[str, ...],
) -> str:
    """Build a human-readable one-line explanation for the decision."""
    if matched_ids:
        rules_text = ", ".join(matched_ids)
        return (
            f"Decision {decision.value} triggered by rule(s) {rules_text} "
            f"(reason: {', '.join(reason_codes)})."
        )
    return (
        f"Decision {decision.value} by default; no rule matched "
        f"(reason: {', '.join(reason_codes)})."
    )
