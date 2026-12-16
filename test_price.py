"""End-to-end check: engine math + live WebSocket broadcast."""

import asyncio
import json
from decimal import Decimal

import websockets

from centralized_price import PriceEngine, start_server
from trades import EXAMPLE_TAPE, DuplicateTradeError, Side, TradeBook, parse_table, parse_trade

PORT = 8799


def test_book_math():
    book = TradeBook()
    seq = []
    for trade in parse_table(EXAMPLE_TAPE):
        book.record(trade)
        seq.append(book.mid_price)
    assert seq == [None, Decimal("101"), Decimal("102.5"), Decimal("104")], seq
    assert book.snapshot().total_volume == Decimal(7)
    print("book math            OK  mid sequence:", seq)


def test_vwap_value():
    book = TradeBook()
    for trade in parse_table(EXAMPLE_TAPE):
        book.record(trade)
    notional = 101 * 3 + 101 * 2 + 104 * 1 + 104 * 1
    expected = (Decimal(notional) / Decimal(7)).quantize(Decimal("0.00000001")).normalize()
    assert book.vwap() == expected, (book.vwap(), expected)
    print("vwap                 OK ", book.vwap())


def test_dedupe():
    book = TradeBook()
    t = parse_trade(["t1", "u1", "ask", "101", "3"])
    book.record(t)
    try:
        book.record(t)
    except DuplicateTradeError:
        print("duplicate rejection  OK ")
    else:
        raise AssertionError("duplicate transaction_id was not rejected")


def test_validation():
    for bad in (
        ["t1", "u1", "sideways", "101", "3"],
        ["t1", "u1", "ask", "-5", "3"],
        ["t1", "u1", "ask", "101", "0"],
        ["", "u1", "ask", "101", "3"],
    ):
        try:
            parse_trade(bad)
        except Exception:
            continue
        raise AssertionError(f"bad row accepted: {bad}")
    print("input validation     OK ")


def test_trailing_dots():
    t = parse_trade(["t2", "u2", "bid.", "104.", "1"])
    assert t.side is Side.BID and t.price == Decimal(104) and t.quantity == Decimal(1)
    print("messy-input parsing  OK ")


async def test_websocket_broadcast():
    engine = PriceEngine()
    server = await start_server(engine, "127.0.0.1", PORT)
    received = []

    async with websockets.connect(f"ws://127.0.0.1:{PORT}") as ws:
        first = json.loads(await ws.recv())
        assert first["type"] == "snapshot" and first["data"]["price"] is None, first

        async def collect():
            async for raw in ws:
                msg = json.loads(raw)
                if msg["type"] == "tick":
                    received.append(msg["data"]["price"])
                if len(received) == 3:
                    return

        collector = asyncio.create_task(collect())
        for trade in parse_table(EXAMPLE_TAPE):
            await engine.record_trade(trade)
        await asyncio.wait_for(collector, timeout=5)

    server.close()
    await server.wait_closed()

    assert received == ["101", "102.5", "104"], received
    print("websocket broadcast  OK  ticks:", received)


async def test_two_clients_and_no_dup_ticks():
    engine = PriceEngine()
    server = await start_server(engine, "127.0.0.1", PORT + 1)
    url = f"ws://127.0.0.1:{PORT + 1}"

    async with websockets.connect(url) as a, websockets.connect(url) as b:
        await a.recv()
        await b.recv()

        async def drain(ws, out, n):
            while len(out) < n:
                msg = json.loads(await ws.recv())
                if msg["type"] == "tick":
                    out.append(msg["data"]["price"])

        got_a, got_b = [], []
        tasks = [asyncio.create_task(drain(a, got_a, 3)), asyncio.create_task(drain(b, got_b, 3))]

        for trade in parse_table(EXAMPLE_TAPE):
            await engine.record_trade(trade)
        # A repeat of the same bid shouldn't move the mid -> no extra tick.
        await engine.record_row(["t5", "u3", "bid", "104", "2"])

        await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)

    server.close()
    await server.wait_closed()

    assert got_a == got_b == ["101", "102.5", "104"], (got_a, got_b)
    assert engine.subscriber_count == 0, "subscribers leaked after disconnect"
    print("fan-out + no-op tick OK  both clients:", got_a)


if __name__ == "__main__":
    test_book_math()
    test_vwap_value()
    test_dedupe()
    test_validation()
    test_trailing_dots()
    asyncio.run(test_websocket_broadcast())
    asyncio.run(test_two_clients_and_no_dup_ticks())
    print("\nall checks passed")
