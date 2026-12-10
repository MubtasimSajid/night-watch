"""
Night Watch — Deterministic Operator Evaluator.

Implements the ten operators of *Night Watch Rule Language* §1.4 with the
strict typing and missing-value semantics the document demands.

The three rules that shape everything else
------------------------------------------
1. **Every condition is exactly true or false.** There is no third value and
   nothing ever raises an error (Rule Language §1.3). A missing fact, a null
   fact, an unknown keyword or a type mismatch NEVER raises — it produces
   False.

2. **Missing beats everything, except ``is_missing``.** For every operator
   except ``is_missing``, the leaf is False if the fact is missing, null, or
   of a type the operator or value does not accept. This includes ``neq`` and
   ``not_in``. A surrounding ``not`` turns that False into True, which is
   intended (Rule Language §1.4, "WANTED: Missing facts and type
   mismatches").

3. **Types are strict.** JSON has strings, numbers and booleans, and booleans
   are NOT numbers. In Python that means ``isinstance(True, int)`` is True, so
   booleans are handled separately from numbers throughout this module. Every
   number in a ruleset and every numeric fact is a whole number and may
   exceed 32 bits.

Operator semantics (Rule Language §1.4)
--------------------------------------
============ =================== ==========================================
Operator     value               True when
============ =================== ==========================================
eq, neq      same JSON type      Equal / not equal to the fact. Strings are
              as the fact         compared exactly: case-sensitive, no
                                  trimming.
gt, gte,     integer             Numeric comparison. The fact must be a
lt, lte                         number (and not a boolean).
in, not_in   array               The fact equals one / none of the elements.
                                  An empty array: ``in`` is False, ``not_in``
                                  is True.
contains_any  array of strings   After Unicode NFC normalization and
                                  lower-casing of BOTH sides, the fact
                                  contains at least one element as a
                                  substring. An empty array is False.
is_missing   ignored             The fact is missing or null.
============ =================== ==========================================

Two deliberate asymmetries
--------------------------
* ``neq`` requires a TYPE MATCH. A string fact is not comparable with the
  number ``1``, so ``neq`` is False — "not equal" is not a licence to match a
  value the operator cannot compare.
* ``not_in`` uses MEMBERSHIP semantics. An element of a different type never
  equals the fact (§1.4), so a string fact against ``[1, 2]`` is genuinely
  "not one of these" and ``not_in`` is True. This is what makes ``not_in``
  usable for "the rail is not one of these".

Dependency direction: `operators` imports nothing from Night Watch.
"""

from __future__ import annotations

import unicodedata
from typing import Any, Sequence

__all__ = [
    "SUPPORTED_OPERATORS",
    "apply_operator",
    "is_bool",
    "is_number",
    "strict_eq",
    "normalize_text",
]


#: The operators of Rule Language §1.4.
SUPPORTED_OPERATORS: frozenset[str] = frozenset(
    {
        "eq",
        "neq",
        "gt",
        "gte",
        "lt",
        "lte",
        "in",
        "not_in",
        "contains_any",
        "is_missing",
    }
)


# ---------------------------------------------------------------------------
# Type helpers
# ---------------------------------------------------------------------------


def is_bool(value: Any) -> bool:
    """True when `value` is a JSON boolean.

    Python's ``bool`` is a subclass of ``int``, so this must be checked
    BEFORE any numeric test.
    """
    return isinstance(value, bool)


def is_number(value: Any) -> bool:
    """True when `value` is a JSON number — and NOT a boolean.

    ``is_number(True)`` is False: booleans are not numbers.
    """
    return isinstance(value, (int, float)) and not is_bool(value)


def _types_compatible(actual: Any, expected: Any) -> bool:
    """True when both values share a comparable JSON type.

    Booleans are never comparable with numbers, and numbers are never
    comparable with strings.
    """
    actual_is_bool = is_bool(actual)
    expected_is_bool = is_bool(expected)
    if actual_is_bool != expected_is_bool:
        return False
    if actual_is_bool:
        return True
    if is_number(actual) and is_number(expected):
        return True
    if isinstance(actual, str) and isinstance(expected, str):
        return True
    if actual is None or expected is None:
        return False
    return type(actual) is type(expected)


def strict_eq(actual: Any, expected: Any) -> bool:
    """Equality with strict JSON typing.

    ``True`` never equals ``1``; ``False`` never equals ``0``. Strings are
    compared exactly — case-sensitive, no trimming.
    """
    if not _types_compatible(actual, expected):
        return False
    if is_bool(actual):
        return actual is expected
    if is_number(actual) and is_number(expected):
        return actual == expected
    if isinstance(actual, str) and isinstance(expected, str):
        return actual == expected
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            strict_eq(a, b) for a, b in zip(actual, expected)
        )
    return actual == expected


def normalize_text(value: str) -> str:
    """Normalize a string for substring comparison.

    Unicode NFC normalization first, then lower-casing. The order matters:
    lower-casing BEFORE NFC can split a composed capital into a decomposed
    sequence whose lower-case form no longer matches the other side.
    """
    return unicodedata.normalize("NFC", value.lower())


def _as_sequence(value: Any) -> Sequence[Any] | None:
    """Return `value` as a sequence, or None when it is not one.

    A string is NOT a sequence of candidates: ``in`` against ``"abc"`` is a
    type mismatch, not a substring test.
    """
    if isinstance(value, (list, tuple)):
        return value
    if isinstance(value, (set, frozenset)):
        return list(value)
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def apply_operator(op: str, actual: Any, expected: Any) -> bool:
    """Apply one operator to a fact value.

    Args:
        op: One of ``eq``, ``neq``, ``gt``, ``gte``, ``lt``, ``lte``, ``in``,
            ``not_in``, ``contains_any``, ``is_missing``.
        actual: The resolved fact value. ``None`` means MISSING.
        expected: The literal from the rule AST.

    Returns:
        The comparison result. Every operator except ``is_missing`` returns
        False for a missing, null or type-mismatched fact.

    Raises:
        ValueError: If `op` is not a supported operator. This is a
            programming error: `compiler.py` rejects unknown operators at
            compile time, so an unknown operator never reaches the engine.
    """
    if op not in SUPPORTED_OPERATORS:
        raise ValueError(f"Unsupported operator: {op!r}")

    # --- is_missing is the only operator that cares about absence --------
    if op == "is_missing":
        # True when the fact is absent or null; False when it holds a value,
        # including 0, False and "".
        return actual is None

    # --- everything else is False for a missing/null fact ----------------
    if actual is None:
        return False

    if op == "eq":
        return strict_eq(actual, expected)

    if op == "neq":
        # Requires a type match: "not equal" is not a licence to match a
        # value the operator cannot compare.
        if not _types_compatible(actual, expected):
            return False
        return not strict_eq(actual, expected)

    if op in {"gt", "gte", "lt", "lte"}:
        # Both sides must be numbers, and neither may be a boolean.
        if not is_number(actual) or not is_number(expected):
            return False
        if op == "gt":
            return actual > expected
        if op == "gte":
            return actual >= expected
        if op == "lt":
            return actual < expected
        return actual <= expected

    if op == "in":
        candidates = _as_sequence(expected)
        if candidates is None:
            return False
        return any(strict_eq(actual, candidate) for candidate in candidates)

    if op == "not_in":
        candidates = _as_sequence(expected)
        if candidates is None:
            return False
        # Membership semantics: an element of a different type never equals
        # the fact, so a fact that matches no element is "not in" the list.
        return not any(strict_eq(actual, candidate) for candidate in candidates)

    if op == "contains_any":
        # The fact must be a string and the value a list of strings.
        if not isinstance(actual, str):
            return False
        candidates = _as_sequence(expected)
        if candidates is None:
            return False
        normalized_actual = normalize_text(actual)
        for candidate in candidates:
            if not isinstance(candidate, str):
                # A non-string element can never be a substring.
                continue
            if normalize_text(candidate) in normalized_actual:
                return True
        return False

    # Unreachable: the operator set was validated above.
    raise ValueError(f"Unsupported operator: {op!r}")  # pragma: no cover
