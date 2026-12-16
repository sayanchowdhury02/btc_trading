"""Trade ingestion and book state for the centralized BTC price system.

Input rows look like:

    transaction_id  user_id  side  price  quantity
    t1              u1       ask   101    3
    t2              u2       bid   101    2
    t3              u1       ask   104    1
    t4              u2       bid   104    1

Each row is an *executed* trade, not a resting order. The book therefore does
no matching: it just tracks the most recent price on each side of the market
and derives a mid-price from the two.

    t1 -> ask=101, bid=None  -> no mid yet
    t2 -> ask=101, bid=101   -> mid = 101
    t3 -> ask=104, bid=101   -> mid = 102.5
    t4 -> ask=104, bid=104   -> mid = 104
"""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Deque, Iterable, Iterator, Mapping, Optional

__all__ = [
    "Side",
    "Trade",
    "TradeError",
    "DuplicateTradeError",
    "PriceSnapshot",
    "TradeBook",
    "parse_trade",
    "parse_table",
]

# Prices are quantised to this many decimal places. A mid-price of two odd
# integers lands on .5, so 8dp (satoshi-ish resolution) is plenty of room.
PRICE_QUANTUM = Decimal("0.00000001")


class TradeError(ValueError):
    """A trade row could not be parsed or violates an invariant."""


class DuplicateTradeError(TradeError):
    """A transaction_id was submitted more than once."""


class Side(str, Enum):
    """Which side of the book the trade landed on.

    Because rows are already-executed trades, this is the aggressor side:
    ASK means someone sold into the market, BID means someone bought.
    """

    BID = "bid"
    ASK = "ask"

    @classmethod
    def parse(cls, raw: str) -> "Side":
        key = str(raw).strip().strip(".").lower()
        aliases = {
            "bid": cls.BID,
            "b": cls.BID,
            "buy": cls.BID,
            "ask": cls.ASK,
            "a": cls.ASK,
            "sell": cls.ASK,
            "offer": cls.ASK,
        }
        try:
            return aliases[key]
        except KeyError:
            raise TradeError(f"unknown side {raw!r}; expected bid or ask") from None


def _to_decimal(raw, field_name: str) -> Decimal:
    """Parse a numeric field, tolerating the trailing dots in the source table."""
    text = str(raw).strip().rstrip(".")
    if not text:
        raise TradeError(f"{field_name} is empty")
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise TradeError(f"{field_name} {raw!r} is not a number") from None
    if not value.is_finite():
        raise TradeError(f"{field_name} must be finite, got {raw!r}")
    return value


@dataclass(frozen=True, slots=True)
class Trade:
    """A single executed trade."""

    transaction_id: str
    user_id: str
    side: Side
    price: Decimal
    quantity: Decimal
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if not self.transaction_id:
            raise TradeError("transaction_id is required")
        if not self.user_id:
            raise TradeError("user_id is required")
        if self.price <= 0:
            raise TradeError(f"price must be positive, got {self.price}")
        if self.quantity <= 0:
            raise TradeError(f"quantity must be positive, got {self.quantity}")

    @property
    def notional(self) -> Decimal:
        return self.price * self.quantity

    def as_dict(self) -> dict:
        return {
            "transaction_id": self.transaction_id,
            "user_id": self.user_id,
            "side": self.side.value,
            "price": str(self.price),
            "quantity": str(self.quantity),
            "timestamp": self.timestamp,
        }


def parse_trade(row: Mapping | Iterable, *, timestamp: Optional[float] = None) -> Trade:
    """Build a Trade from a mapping or a positional 5-field sequence."""
    if isinstance(row, Mapping):
        try:
            txid = row["transaction_id"]
            uid = row["user_id"]
            side = row["side"]
            price = row["price"]
            qty = row["quantity"]
        except KeyError as exc:
            raise TradeError(f"missing field {exc.args[0]!r}") from None
    else:
        fields = list(row)
        if len(fields) != 5:
            raise TradeError(
                f"expected 5 fields (transaction_id, user_id, side, price, quantity), got {len(fields)}"
            )
        txid, uid, side, price, qty = fields

    return Trade(
        transaction_id=str(txid).strip().rstrip("."),
        user_id=str(uid).strip().rstrip("."),
        side=Side.parse(side),
        price=_to_decimal(price, "price"),
        quantity=_to_decimal(qty, "quantity"),
        timestamp=time.time() if timestamp is None else timestamp,
    )


def parse_table(text: str) -> Iterator[Trade]:
    """Parse a whitespace-separated table, skipping blanks, comments and headers."""
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "transaction_id" in stripped.lower():
            continue  # header row
        fields = re.split(r"[\s,|]+", stripped)
        try:
            yield parse_trade(fields)
        except TradeError as exc:
            raise TradeError(f"line {lineno}: {exc}") from None


@dataclass(frozen=True, slots=True)
class PriceSnapshot:
    """The centralized price plus the state it was derived from."""

    price: Optional[Decimal]  # mid-price; None until both sides have printed
    best_bid: Optional[Decimal]
    best_ask: Optional[Decimal]
    last_trade_price: Optional[Decimal]
    spread: Optional[Decimal]
    trade_count: int
    total_volume: Decimal
    updated_at: float
    last_transaction_id: Optional[str] = None

    def as_dict(self) -> dict:
        def num(value: Optional[Decimal]) -> Optional[str]:
            return None if value is None else str(value)

        return {
            "price": num(self.price),
            "best_bid": num(self.best_bid),
            "best_ask": num(self.best_ask),
            "last_trade_price": num(self.last_trade_price),
            "spread": num(self.spread),
            "trade_count": self.trade_count,
            "total_volume": str(self.total_volume),
            "updated_at": self.updated_at,
            "last_transaction_id": self.last_transaction_id,
        }


class TradeBook:
    """Tracks the latest bid and ask prints and derives the mid-price.

    Not thread-safe on its own; PriceEngine serialises access to it.
    """

    def __init__(self, *, history: int = 1000) -> None:
        self._best_bid: Optional[Decimal] = None
        self._best_ask: Optional[Decimal] = None
        self._last_trade: Optional[Trade] = None
        self._total_volume = Decimal(0)
        self._trade_count = 0
        self._seen_ids: set[str] = set()
        self._recent: Deque[Trade] = deque(maxlen=history)

    # ------------------------------------------------------------------ state

    @property
    def best_bid(self) -> Optional[Decimal]:
        return self._best_bid

    @property
    def best_ask(self) -> Optional[Decimal]:
        return self._best_ask

    @property
    def spread(self) -> Optional[Decimal]:
        if self._best_bid is None or self._best_ask is None:
            return None
        return self._best_ask - self._best_bid

    @property
    def mid_price(self) -> Optional[Decimal]:
        """(best_bid + best_ask) / 2, or None until both sides have traded."""
        if self._best_bid is None or self._best_ask is None:
            return None
        mid = (self._best_bid + self._best_ask) / Decimal(2)
        return mid.quantize(PRICE_QUANTUM).normalize()

    @property
    def last_trade(self) -> Optional[Trade]:
        return self._last_trade

    @property
    def recent_trades(self) -> tuple[Trade, ...]:
        return tuple(self._recent)

    def vwap(self, window: Optional[int] = None) -> Optional[Decimal]:
        """Volume-weighted average price over the last `window` trades.

        Exposed for convenience/monitoring; the published price is the mid.
        """
        trades = list(self._recent)
        if window is not None:
            trades = trades[-window:]
        if not trades:
            return None
        volume = sum((t.quantity for t in trades), Decimal(0))
        if volume == 0:
            return None
        notional = sum((t.notional for t in trades), Decimal(0))
        return (notional / volume).quantize(PRICE_QUANTUM).normalize()

    # ---------------------------------------------------------------- ingest

    def record(self, trade: Trade) -> bool:
        """Apply a trade. Returns True if the published mid-price changed.

        Raises DuplicateTradeError if the transaction_id was already applied,
        which makes replays and at-least-once delivery safe.
        """
        if trade.transaction_id in self._seen_ids:
            raise DuplicateTradeError(
                f"transaction_id {trade.transaction_id!r} already recorded"
            )

        previous_mid = self.mid_price

        self._seen_ids.add(trade.transaction_id)
        self._recent.append(trade)
        self._last_trade = trade
        self._trade_count += 1
        self._total_volume += trade.quantity

        if trade.side is Side.BID:
            self._best_bid = trade.price
        else:
            self._best_ask = trade.price

        return self.mid_price != previous_mid

    def snapshot(self) -> PriceSnapshot:
        last = self._last_trade
        return PriceSnapshot(
            price=self.mid_price,
            best_bid=self._best_bid,
            best_ask=self._best_ask,
            last_trade_price=None if last is None else last.price,
            spread=self.spread,
            trade_count=self._trade_count,
            total_volume=self._total_volume,
            updated_at=time.time() if last is None else last.timestamp,
            last_transaction_id=None if last is None else last.transaction_id,
        )


# The worked example from the spec, kept here so both the demo feeder and the
# tests replay exactly the same tape.
EXAMPLE_TAPE = """
t1  u1  ask  101  3
t2  u2  bid  101  2
t3  u1  ask  104  1
t4  u2  bid  104  1
"""


if __name__ == "__main__":
    book = TradeBook()
    print(f"{'txn':<5} {'user':<5} {'side':<5} {'px':>6} {'qty':>4} | {'bid':>6} {'ask':>6} {'MID':>8}")
    print("-" * 60)
    for trade in parse_table(EXAMPLE_TAPE):
        book.record(trade)
        snap = book.snapshot()
        print(
            f"{trade.transaction_id:<5} {trade.user_id:<5} {trade.side.value:<5} "
            f"{trade.price:>6} {trade.quantity:>4} | "
            f"{snap.best_bid if snap.best_bid is not None else '-':>6} "
            f"{snap.best_ask if snap.best_ask is not None else '-':>6} "
            f"{snap.price if snap.price is not None else '-':>8}"
        )




class Base
{
    virtual func()
    {
        cout<<"Base";
    }
}
class Derived
{
    func()
    {
        cout<<"derived";
    }
}

int main()
{
    Base *A=new Derived();
    A->func();// if not virtual prints Base 
    but virtual func makes it print derived  decided at run time 
}

class A
{
    add(A obj)
    {

    }
}

int main()
{
    A (5,6);
    
 
}

