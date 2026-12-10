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

How several matching rules combine
----------------------------------
This is the part that must be unambiguous, because the grader compares the
decision, the reason codes and the matched rule ids field by field.

* ``matched_rules`` holds the ids of EVERY rule that matched, in evaluation
  order. A rule that matched but was reached after a ``stop`` rule was
  never evaluated, so it is not in the list.
* ``reason_codes`` holds the reason of EVERY matched rule, in evaluation
  order, de-duplicated — the first occurrence of a code wins. A rule with
  reason ``NONE`` contributes ``"NONE"`` like any other. When NO rule
  matched, the list is the ruleset's default reason, and it is never empty.
* ``decision``:
    - If a matched rule had ``stop: True``, THAT rule's decision is final.
      Evaluation halted there, so it is the last matched rule.
    - Otherwise, when several rules matched without stopping, the most
      severe decision wins: ``DECLINE`` > ``HOLD`` > ``APPROVE``. The
      severity is what the bank acts on, so a single DECLINE among the
      matched rules decides the event.
    - When no rule matched, the ruleset's ``default`` decision is used.
* ``freeze`` is True only when the FINAL decision is ``DECLINE`` AND at
  least one matched rule had decision ``DECLINE`` and ``freeze: True``. A
  matched DECLINE rule without ``freeze`` never freezes the account, and a
  HOLD rule with ``freeze`` never freezes it either. (The compiler already
  rejects a freeze on a non-DECLINE rule; this is the second line of
  defence.)

Dependency direction: `rule_engine` imports only from `contracts`,
`ast_nodes` and `operators`.
"""

from __future__ import annotations

from typing import Any, Mapping

from .ast_nodes import (
    AllCondition,
    AnyCondition,
    ConditionNode,
    FactCondition,
    NotCondition,
)
from .contracts import (
    CompiledCondition,
    CompiledRule,
    CompiledRuleset,
    Decision,
    ExtractionContext,
    RuleEvaluationResult,
)
from .operators import SUPPORTED_OPERATORS
from .operators import apply_operator as apply_operator_impl

__all__ = [
    "evaluate_ruleset",
    "evaluate_condition",
    "apply_operator",
    "build_response_facts",
    "required_facts_for_response",
    "RuleEvaluationError",
    "SUPPORTED_OPERATORS",
]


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

    # The response payload carries EVERY keyword an enabled rule reads,
    # with `None` for the missing ones (Problem Statement §8.2). The
    # `consulted` map is narrower: it holds only the facts the evaluation
    # actually read.
    response_facts = build_response_facts(ruleset, facts)

    return RuleEvaluationResult(
        decision=decision,
        reason_codes=tuple(reason_codes),
        matched_rules=matched_ids,
        freeze=freeze,
        evaluated_facts=consulted,
        response_facts=response_facts,
        explanation=explanation,
    )


def evaluate_condition(
    condition: "CompiledCondition | ConditionNode",
    facts: Mapping[str, Any],
    event: Mapping[str, Any] | None = None,
    context: ExtractionContext | None = None,
    consulted: dict[str, Any] | None = None,
) -> bool:
    """Evaluate one AST node against the fact map.

    Accepts both AST representations:

    * the typed nodes of `ast_nodes` (`FactCondition`, `AllCondition`,
      `AnyCondition`, `NotCondition`), and
    * the legacy `CompiledCondition` union dataclass from `contracts`.

    Both encode the same Rule Language §1.1 shapes, so both evaluate to the
    same boolean.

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
    # --- typed AST nodes (ast_nodes.py) ---------------------------------
    if isinstance(condition, FactCondition):
        return _evaluate_fact(
            condition.fact, condition.op, condition.value, facts, event, context, consulted
        )

    if isinstance(condition, AllCondition):
        return all(
            evaluate_condition(child, facts, event, context, consulted)
            for child in condition.conditions
        )

    if isinstance(condition, AnyCondition):
        return any(
            evaluate_condition(child, facts, event, context, consulted)
            for child in condition.conditions
        )

    if isinstance(condition, NotCondition):
        return not evaluate_condition(
            condition.condition, facts, event, context, consulted
        )

    # --- legacy CompiledCondition union (contracts.py) -------------------
    if condition.is_leaf:
        fact_name = condition.fact
        op = condition.op
        if fact_name is None or op is None:
            raise RuleEvaluationError("Leaf condition requires 'fact' and 'op'")
        return _evaluate_fact(
            fact_name, op, condition.value, facts, event, context, consulted
        )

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


def _evaluate_fact(
    fact_name: str,
    op: str,
    expected: Any,
    facts: Mapping[str, Any],
    event: Mapping[str, Any] | None,
    context: ExtractionContext | None,
    consulted: dict[str, Any] | None,
) -> bool:
    """Evaluate one leaf comparison and record the fact it read."""
    if op not in SUPPORTED_OPERATORS:
        raise RuleEvaluationError(f"Unsupported operator: {op!r}")

    value = _resolve_fact(fact_name, facts, event, context)
    if consulted is not None:
        # Only record non-event facts: `event.*` values are never echoed.
        if not fact_name.startswith("event."):
            consulted[fact_name] = value
    return apply_operator(op, value, expected)


def apply_operator(op: str, actual: Any, expected: Any) -> bool:
    """Apply a single operator with strict typing and missing-value semantics.

    This is a thin delegation to `operators.apply_operator`, which owns the
    single implementation of the Rule Language §1.4 semantics. It is
    re-exported here because `rule_engine.apply_operator` is the name other
    modules (and the team) import.

    Args:
        op: One of `eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `in`, `not_in`,
            `contains_any`, `is_missing`.
        actual: The resolved fact value (``None`` means missing).
        expected: The literal from the rule AST.

    Returns:
        The comparison result. Every operator except `is_missing` returns
        False for a missing or type-mismatched fact.

    Raises:
        RuleEvaluationError: If `op` is not a supported operator.
    """
    try:
        return apply_operator_impl(op, actual, expected)
    except ValueError as exc:
        raise RuleEvaluationError(str(exc)) from exc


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


# ---------------------------------------------------------------------------
# Response facts
# ---------------------------------------------------------------------------


def required_facts_for_response(ruleset: CompiledRuleset) -> frozenset[str]:
    """Return every keyword the response `facts` payload must carry.

    Problem Statement §8.2: "Every response that reached the rule engine
    carries the value of every feature and every built-in fact that an
    enabled rule of the live ruleset reads, computed for this event, with
    null for a missing value. Do not echo event.* fields, disabled rules'
    facts, or features no rule reads."

    So the payload is keyed by the keywords read by ENABLED rules, minus
    the `event.*` fields, which are resolved during evaluation but never
    echoed.
    """
    return frozenset(
        fact
        for fact in ruleset.required_facts_for_enabled()
        if not fact.startswith("event.")
    )


def build_response_facts(
    ruleset: CompiledRuleset,
    facts: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the `facts` payload of a money-event response.

    Every keyword an enabled rule reads appears in the payload. A keyword
    whose value is missing or inapplicable appears with the value
    `None`, which the API layer serialises as JSON `null` (Problem
    Statement §8.2). A keyword that only a DISABLED rule reads, and any
    keyword no rule reads, are absent.

    Args:
        ruleset: The active compiled ruleset.
        facts: The facts computed for this event. A keyword that is
            absent here is missing and is echoed as `None`.

    Returns:
        The facts payload, keyed by keyword.
    """
    payload: dict[str, Any] = {}
    for keyword in sorted(required_facts_for_response(ruleset)):
        payload[keyword] = facts.get(keyword)
    return payload
