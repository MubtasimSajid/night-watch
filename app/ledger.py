"""
Night Watch — ledger and bank mechanics (Person 1: Infra, Networking & Ledger).

This module owns the *money* half of the 7-step decision pipeline
(spec.md §4) and the analyst-verdict mechanics (spec.md §5).

Design rules
------------
1. **The ledger is per-session.** One :class:`Ledger` instance lives inside
   each :class:`~app.session_manager.SessionState`. Nothing here is a global
   singleton, so session isolation (spec.md §1) holds by construction.
2. **Balances are integers.** The wire contract (spec.md §4) speaks in whole
   Taka. Person 2's ``ExtractionContext`` wants a ``float``; the conversion
   happens at that boundary only, never in the stored state.
3. **The ledger never decides.** It owns balances, freezes, holds and hour
   buckets. Step 4 of the pipeline (the rule engine) lives in
   :mod:`app.session_manager`, which owns the session history and the active
   ruleset that the engine needs.
4. **Nothing here raises for a legitimate business outcome.** A decline, a
   hold-capacity exhaustion and a missing account are all *results*, not
   errors. Programming errors still raise.

The step-to-owner split (why the pipeline is not one function):

===========  ==========================================================
Step         Owner
===========  ==========================================================
1 money-in   :meth:`Ledger.credit_money_in`
2 frozen     :meth:`Ledger.is_frozen`
3 funds      :meth:`Ledger.has_funds`
4 rule eng.  ``app.session_manager`` (needs history + ruleset)
5 hold cap.  :meth:`Ledger.reserve_hold_slot`
6 freeze     :meth:`Ledger.apply_freeze`
7 commit     :meth:`Ledger.commit` (balances) + session (history)
===========  ==========================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

__all__ = [
    "AccountState",
    "HoldRecord",
    "Ledger",
    "LedgerError",
    "DHAKA_TZ",
    "dhaka_hour",
    "DEFAULT_HOLD_CAPACITY_PER_HOUR",
]

#: Bangladesh Standard Time — a fixed UTC+6 offset with no DST.
DHAKA_TZ = timezone(timedelta(hours=6))

#: Fallback when ``config.hold_capacity_per_hour`` is absent.
DEFAULT_HOLD_CAPACITY_PER_HOUR = 3


class LedgerError(RuntimeError):
    """Raised when the ledger is asked to do something impossible.

    Reserved for programming errors (a malformed account id, a non-positive
    amount). Business outcomes — declines, exhausted hold capacity, an
    unknown account — are returned as values, never raised.
    """


def dhaka_hour(ts: datetime) -> int:
    """Return the Dhaka-local clock hour (``0..23``) of ``ts``.

    Uses ``astimezone`` rather than adding a fixed offset: an event timestamp
    may already be expressed in Dhaka time, in which case adding six hours
    would shift the hold-capacity bucket into the wrong hour.
    """
    if ts.tzinfo is None:
        raise LedgerError("dhaka_hour() requires a timezone-aware datetime")
    return ts.astimezone(DHAKA_TZ).hour


@dataclass(slots=True)
class AccountState:
    """Ledger state for one account.

    ``balance`` is an ``int`` (whole Taka). ``frozen`` is sticky: it is only
    cleared by an explicit administrative action, never by the pipeline.
    """

    account_id: str
    customer_id: str | None = None
    balance: int = 0
    frozen: bool = False


@dataclass(slots=True)
class HoldRecord:
    """One open hold created by a ``HOLD`` decision.

    Keyed in :attr:`Ledger.open_holds` by the ``seq`` of the event that
    created it, so an ``ANALYST_VERDICT`` can find it by ``ref_seq``.
    """

    seq: int
    account_id: str
    """The sender whose balance was reserved."""
    amount: int
    rail: str | None = None
    counterparty_account_id: str | None = None
    ts: datetime | None = None
    closed: bool = False
    verdict: str | None = None
    """``"FRAUD"`` or ``"LEGIT"`` once an analyst has ruled on the hold."""


@dataclass
class Ledger:
    """Per-session money state: accounts, holds, hour buckets, fraud payees.

    Args:
        accounts: The session's accounts, keyed by ``account_id``.
        hold_capacity_per_hour: Maximum number of holds per Dhaka clock hour
            before new holds are downgraded to approvals (spec.md §4 step 5).
    """

    accounts: dict[str, AccountState] = field(default_factory=dict)
    hold_capacity_per_hour: int = DEFAULT_HOLD_CAPACITY_PER_HOUR

    open_holds: dict[int, HoldRecord] = field(default_factory=dict)
    """Holds that have not yet been resolved, keyed by the holding event's ``seq``."""

    holds_used_per_hour: dict[int, int] = field(default_factory=dict)
    """Number of holds granted per Dhaka clock hour (``0..23``)."""

    confirmed_fraud_payees: set[str] = field(default_factory=set)
    """Counterparty account ids an analyst has confirmed as fraudulent."""

    # -- accessors ---------------------------------------------------------

    def account(self, account_id: str) -> AccountState | None:
        """Return the account state for ``account_id``, or ``None``."""
        return self.accounts.get(account_id)

    def holds_used_in_hour(self, bucket: int) -> int:
        """Number of holds already granted in the Dhaka hour ``bucket``."""
        return self.holds_used_per_hour.get(bucket, 0)

    def hold_for(self, seq: int) -> HoldRecord | None:
        """Return the open hold created at ``seq``, or ``None``."""
        hold = self.open_holds.get(seq)
        if hold is None or hold.closed:
            return None
        return hold

    # -- Step 1: money-in --------------------------------------------------

    def credit_money_in(self, account: AccountState, amount: int) -> int:
        """Credit ``amount`` to ``account`` and return the new balance.

        Money-in is credited **even when the account is frozen**
        (spec.md §4 step 1): a frozen account cannot spend, but it can still
        receive salary and remittances.
        """
        if amount <= 0:
            raise LedgerError(f"money-in amount must be positive, got {amount!r}")
        account.balance += amount
        return account.balance

    # -- Step 2: freeze check ----------------------------------------------

    def is_frozen(self, account: AccountState) -> bool:
        """True when the account is frozen."""
        return bool(account.frozen)

    # -- Step 3: funds check ------------------------------------------------

    def has_funds(self, account: AccountState, amount: int) -> bool:
        """True when the account can cover ``amount``."""
        return account.balance >= amount

    # -- Step 5: hold capacity ----------------------------------------------

    def reserve_hold_slot(self, ts: datetime) -> tuple[bool, int]:
        """Reserve one hold slot in the Dhaka hour of ``ts``.

        Returns:
            ``(granted, bucket)``. When ``granted`` is ``False`` the bucket is
            exhausted and the caller must downgrade the decision to
            ``APPROVE`` with the reason code ``HOLD_CAPACITY_EXCEEDED``
            (spec.md §4 step 5). When ``granted`` is ``True`` the counter for
            ``bucket`` has already been incremented.
        """
        bucket = dhaka_hour(ts)
        used = self.holds_used_per_hour.get(bucket, 0)
        if used >= self.hold_capacity_per_hour:
            return False, bucket
        self.holds_used_per_hour[bucket] = used + 1
        return True, bucket

    # -- Step 6: freeze action ---------------------------------------------

    def apply_freeze(self, account: AccountState) -> list[dict[str, Any]]:
        """Freeze ``account`` and return the side-effect the caller must apply.

        The freeze is **permanent** for the lifetime of the session: nothing
        in the pipeline clears it, and money-in events do not (spec.md §4
        step 1).
        """
        account.frozen = True
        return [{"type": "FREEZE", "account_id": account.account_id}]

    # -- Step 7: commit ------------------------------------------------------

    def commit(
        self,
        *,
        event: Mapping[str, Any],
        account: AccountState,
        decision: str,
        amount: int,
        seq: int,
        ts: datetime,
    ) -> int:
        """Apply the decision to the ledger and return ``balance_after``.

        * ``APPROVE`` — debit ``amount`` from the sender. If the event is a
          ``TRANSFER`` on the ``INTERNAL`` rail, credit the counterparty too.
        * ``HOLD`` — debit (reserve) ``amount`` from the sender and open a
          hold record at ``seq``.
        * ``DECLINE`` — no balance change.
        """
        event_type = event.get("type")
        rail = event.get("rail")

        if decision == "APPROVE":
            account.balance -= amount
            if event_type == "TRANSFER" and rail == "INTERNAL":
                self._credit_counterparty(event, amount)

        elif decision == "HOLD":
            account.balance -= amount
            counterparty = event.get("counterparty")
            counterparty_account_id = (
                counterparty.get("account_id")
                if isinstance(counterparty, Mapping)
                else None
            )
            self.open_holds[seq] = HoldRecord(
                seq=seq,
                account_id=account.account_id,
                amount=amount,
                rail=rail,
                counterparty_account_id=counterparty_account_id,
                ts=ts,
            )

        # DECLINE: no balance change.

        return account.balance

    def _credit_counterparty(self, event: Mapping[str, Any], amount: int) -> None:
        """Credit the counterparty of an ``INTERNAL`` transfer.

        The validation layer already guarantees that an ``INTERNAL`` transfer's
        ``counterparty.account_id`` is one of ``config.accounts``, but the
        membership check is repeated here so the ledger can never credit an
        account that does not exist.
        """
        counterparty = event.get("counterparty")
        if not isinstance(counterparty, Mapping):
            return
        counterparty_account_id = counterparty.get("account_id")
        if not isinstance(counterparty_account_id, str):
            return
        target = self.accounts.get(counterparty_account_id)
        if target is None:
            return
        target.balance += amount

    # -- Analyst verdict (spec.md §5) ---------------------------------------

    def mark_fraud_payee(self, counterparty_account_id: str | None) -> None:
        """Record ``counterparty_account_id`` as a confirmed fraudulent payee.

        Called for a ``FRAUD`` verdict on a referenced ``TRANSFER`` regardless
        of what that transfer was originally decided (approved, held or
        declined) — spec.md §5.
        """
        if counterparty_account_id:
            self.confirmed_fraud_payees.add(counterparty_account_id)

    def resolve_hold(self, hold: HoldRecord, verdict: str) -> None:
        """Settle an open hold according to an analyst verdict.

        * ``FRAUD`` — refund ``hold.amount`` to the sender; the money never
          reached the payee.
        * ``LEGIT`` — keep the sender debited and, on the ``INTERNAL`` rail,
          credit the counterparty.

        Either way the hold is closed and stamped with the verdict.
        """
        if hold.closed:
            return

        sender = self.accounts.get(hold.account_id)
        if sender is not None:
            if verdict == "FRAUD":
                sender.balance += hold.amount
            else:  # LEGIT
                if hold.rail == "INTERNAL" and hold.counterparty_account_id:
                    target = self.accounts.get(hold.counterparty_account_id)
                    if target is not None:
                        target.balance += hold.amount

        hold.closed = True
        hold.verdict = verdict
