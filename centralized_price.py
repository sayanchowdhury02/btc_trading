"""Centralized BTC price service.

Trades are pushed in from Python (``engine.record_trade(...)``); the engine
recomputes the mid-price and every change is broadcast to WebSocket
subscribers.

    trade producer ──> PriceEngine.record_trade() ──> TradeBook (mid-price)
                                                          │
                                                          ├─> subscriber queue ──> ws client
                                                          └─> subscriber queue ──> ws client

Run the demo:

    python centralized_price.py                 # server + replays the example tape
    python centralized_price.py --no-demo       # server only, waits for producers

Then, from anywhere:

    websocat ws://localhost:8765
    # or:  python centralized_price.py --client

Wire protocol (JSON, one object per message):

    {"type": "snapshot", "data": {...}}   sent once on connect
    {"type": "tick",     "data": {...}}   sent on every price change
    {"type": "heartbeat","ts": 1699...}   sent every HEARTBEAT_SECONDS when idle

``data`` carries price, best_bid, best_ask, last_trade_price, spread,
trade_count, total_volume, updated_at, last_transaction_id. Decimals are sent
as strings so no precision is lost in JSON.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import signal
import time
from decimal import Decimal
from typing import Awaitable, Callable, Iterable, Optional

from trades import (
    EXAMPLE_TAPE,
    DuplicateTradeError,
    PriceSnapshot,
    Trade,
    TradeBook,
    TradeError,
    parse_table,
    parse_trade,
)

try:
    import websockets
    from websockets.asyncio.server import ServerConnection, serve
except ImportError:  # pragma: no cover
    raise SystemExit(
        "This service needs the 'websockets' package:\n    pip install websockets"
    )

LOG = logging.getLogger("centralized_price")

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8765
# Per-client outbound buffer. A client that can't keep up loses the oldest
# ticks rather than stalling the engine — price data is only useful fresh.
CLIENT_QUEUE_SIZE = 256
HEARTBEAT_SECONDS = 30.0


class PriceEngine:
    """Owns the book, serialises writes, and fans price updates out to subscribers."""

    def __init__(self, book: Optional[TradeBook] = None) -> None:
        self._book = book or TradeBook()
        self._lock = asyncio.Lock()
        self._subscribers: set[asyncio.Queue] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def bind_loop(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        """Remember the serving loop so other threads can feed trades in."""
        self._loop = loop or asyncio.get_running_loop()

    # ---------------------------------------------------------------- ingest

    async def record_trade(self, trade: Trade) -> PriceSnapshot:
        """Apply a trade and broadcast if the price moved."""
        async with self._lock:
            changed = self._book.record(trade)
            snapshot = self._book.snapshot()

        LOG.info(
            "%s %s %s %s x %s -> bid=%s ask=%s mid=%s%s",
            trade.transaction_id,
            trade.user_id,
            trade.side.value,
            trade.price,
            trade.quantity,
            snapshot.best_bid,
            snapshot.best_ask,
            snapshot.price,
            "" if changed else "  (unchanged)",
        )

        if changed and snapshot.price is not None:
            self._publish({"type": "tick", "data": snapshot.as_dict()})
        return snapshot

    async def record_row(self, row) -> PriceSnapshot:
        """Convenience: parse a raw row (mapping or 5-field sequence) and record it."""
        return await self.record_trade(parse_trade(row))

    def record_trade_threadsafe(self, trade: Trade) -> "asyncio.Future[PriceSnapshot]":
        """Feed a trade in from a non-asyncio thread. Returns a concurrent Future."""
        if self._loop is None:
            raise RuntimeError("engine loop not bound; call bind_loop() first")
        return asyncio.run_coroutine_threadsafe(self.record_trade(trade), self._loop)

    # ------------------------------------------------------------------ read

    async def snapshot(self) -> PriceSnapshot:
        async with self._lock:
            return self._book.snapshot()

    @property
    def price(self) -> Optional[Decimal]:
        return self._book.mid_price

    # ------------------------------------------------------------- pub / sub

    @contextlib.contextmanager
    def subscribe(self):
        """Yield a queue that receives every published message."""
        queue: asyncio.Queue = asyncio.Queue(maxsize=CLIENT_QUEUE_SIZE)
        self._subscribers.add(queue)
        try:
            yield queue
        finally:
            self._subscribers.discard(queue)

    def _publish(self, message: dict) -> None:
        if not self._subscribers:
            return
        payload = json.dumps(message)
        for queue in self._subscribers:
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                # Drop the oldest tick to make room for the newest.
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    queue.put_nowait(payload)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)


# --------------------------------------------------------------------- server


async def _client_handler(connection: "ServerConnection", engine: PriceEngine) -> None:
    peer = getattr(connection, "remote_address", None)
    LOG.info("client connected: %s", peer)

    with engine.subscribe() as queue:
        snapshot = await engine.snapshot()
        await connection.send(json.dumps({"type": "snapshot", "data": snapshot.as_dict()}))

        # Race the next queued tick against the connection closing, so a
        # disconnect tears the handler down immediately instead of leaving it
        # parked on the queue until the next heartbeat.
        closed = asyncio.create_task(connection.wait_closed())
        pending_tick = asyncio.create_task(queue.get())
        try:
            while True:
                done, _ = await asyncio.wait(
                    {pending_tick, closed},
                    timeout=HEARTBEAT_SECONDS,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if closed in done:
                    break
                if pending_tick in done:
                    payload = pending_tick.result()
                    pending_tick = asyncio.create_task(queue.get())
                else:
                    payload = json.dumps({"type": "heartbeat", "ts": time.time()})
                await connection.send(payload)
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            for task in (pending_tick, closed):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            LOG.info("client disconnected: %s", peer)


async def start_server(
    engine: PriceEngine,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
):
    """Start the broadcast server. Returns the websockets Server object."""
    engine.bind_loop()

    async def handler(connection: "ServerConnection") -> None:
        await _client_handler(connection, engine)

    server = await serve(handler, host, port, ping_interval=20, ping_timeout=20)
    LOG.info("price feed listening on ws://%s:%d", host, port)
    return server


# ----------------------------------------------------------------- demo tools


async def replay_tape(
    engine: PriceEngine,
    tape: str = EXAMPLE_TAPE,
    *,
    interval: float = 1.0,
    loop_forever: bool = False,
    drift: bool = False,
) -> None:
    """Feed the example trades into the engine, one every `interval` seconds."""
    round_no = 0
    while True:
        round_no += 1
        for trade in parse_table(tape):
            await asyncio.sleep(interval)
            if round_no > 1:
                # Re-playing needs fresh ids; optionally walk the price up.
                bump = Decimal(round_no - 1) * (Decimal(3) if drift else Decimal(0))
                trade = Trade(
                    transaction_id=f"{trade.transaction_id}-r{round_no}",
                    user_id=trade.user_id,
                    side=trade.side,
                    price=trade.price + bump,
                    quantity=trade.quantity,
                )
            try:
                await engine.record_trade(trade)
            except (DuplicateTradeError, TradeError) as exc:
                LOG.warning("rejected trade: %s", exc)
        if not loop_forever:
            return


async def run_demo_client(url: str) -> None:
    """Minimal consumer: prints every message the server sends."""
    async with websockets.connect(url) as ws:
        print(f"connected to {url}")
        async for raw in ws:
            message = json.loads(raw)
            if message["type"] == "heartbeat":
                continue
            data = message["data"]
            print(
                f"[{message['type']:>8}] price={data['price']} "
                f"bid={data['best_bid']} ask={data['best_ask']} "
                f"last={data['last_trade_price']} txn={data['last_transaction_id']}"
            )


async def _serve_forever(args: argparse.Namespace) -> None:
    engine = PriceEngine()
    server = await start_server(engine, args.host, args.port)

    feeder: Optional[asyncio.Task] = None
    if not args.no_demo:
        feeder = asyncio.create_task(
            replay_tape(
                engine,
                interval=args.interval,
                loop_forever=args.loop,
                drift=args.drift,
            )
        )

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)

    try:
        await stop.wait()
    finally:
        if feeder is not None:
            feeder.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await feeder
        server.close()
        await server.wait_closed()
        LOG.info("shut down")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-demo", action="store_true", help="don't replay the example tape")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between demo trades")
    parser.add_argument("--loop", action="store_true", help="replay the tape forever")
    parser.add_argument("--drift", action="store_true", help="walk the price up on each replay")
    parser.add_argument("--client", action="store_true", help="run a demo consumer instead of the server")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    host = "localhost" if args.host == "0.0.0.0" else args.host
    coro = run_demo_client(f"ws://{host}:{args.port}") if args.client else _serve_forever(args)

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(coro)


if __name__ == "__main__":
    main()
