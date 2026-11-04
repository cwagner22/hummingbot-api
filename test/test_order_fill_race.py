"""Concurrent fills of ONE order must add up (lost-update race).

A Hyperliquid order that fills in several pieces in the same millisecond
produces several OrderFilled events; the recorder handles each in its own
session. With a read-modify-write the last commit won and the row kept ONE
piece (TP 0.1888 of 0.451 stuck PARTIALLY_FILLED; ETH close 3.0736 of 23.6406).

Needs a real Postgres (row locking is the point). Set TEST_DATABASE_URL to a
scratch database, e.g. postgresql+asyncpg://user:pw@host:5432/race_test.
Skipped otherwise.
"""
import asyncio
import os
import uuid
from decimal import Decimal

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from database.models import Order
from database.repositories.order_repository import OrderRepository

DB_URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="TEST_DATABASE_URL not set (needs Postgres)")

PIECES_ETH = ["2.9846", "1.7177", "8.1287", "3.1312", "3.0736", "4.2268", "0.378"]   # sums to 23.6406
PIECES_BTC = ["0.1888", "0.2622"]                                                     # sums to 0.451


def _run(coro):
    return asyncio.run(coro)


async def _setup(amount: str):
    engine = create_async_engine(DB_URL)
    async with engine.begin() as conn:
        await conn.run_sync(lambda c: Order.__table__.create(c, checkfirst=True))
    sm = async_sessionmaker(engine, expire_on_commit=False)
    cid = "0x" + uuid.uuid4().hex
    async with sm() as s:
        s.add(Order(client_order_id=cid, account_name="a", connector_name="hyperliquid_perpetual",
                    trading_pair="BTC-USD", trade_type="SELL", order_type="LIMIT",
                    amount=Decimal(amount), price=Decimal("79180"), status="OPEN"))
        await s.commit()
    return engine, sm, cid


async def _fill(sm, cid, piece, px="79180", fee="1.5"):
    async with sm() as s:
        await OrderRepository(s).update_order_fill(
            cid, Decimal(piece), Decimal(px), fee_paid=Decimal(fee), fee_currency="USD")
        await s.commit()


async def _read(sm, cid):
    async with sm() as s:
        return await OrderRepository(s).get_order_by_client_id(cid)


@pytest.mark.parametrize("amount,pieces", [("0.451", PIECES_BTC), ("23.6406", PIECES_ETH)])
def test_concurrent_pieces_sum_to_the_order(amount, pieces):
    async def go():
        engine, sm, cid = await _setup(amount)
        try:
            await asyncio.gather(*[_fill(sm, cid, p) for p in pieces])
            o = await _read(sm, cid)
            assert Decimal(str(o.filled_amount)) == Decimal(amount)
            assert o.status == "FILLED"
            assert Decimal(str(o.fee_paid)) == Decimal("1.5") * len(pieces)
        finally:
            await engine.dispose()
    _run(go())


def test_partial_stays_partial_and_filled_never_downgrades():
    async def go():
        engine, sm, cid = await _setup("0.451")
        try:
            await _fill(sm, cid, "0.1888")
            assert (await _read(sm, cid)).status == "PARTIALLY_FILLED"
            # completion event arrives before the last piece
            async with sm() as s:
                o = await OrderRepository(s).get_order_by_client_id(cid)
                o.status = "FILLED"
                await s.commit()
            await _fill(sm, cid, "0.1")          # still short of the amount
            assert (await _read(sm, cid)).status == "FILLED"
        finally:
            await engine.dispose()
    _run(go())


def test_average_price_is_size_weighted():
    async def go():
        engine, sm, cid = await _setup("2")
        try:
            await _fill(sm, cid, "1", px="100")
            await _fill(sm, cid, "1", px="200")
            o = await _read(sm, cid)
            assert float(o.average_fill_price) == pytest.approx(150.0)
        finally:
            await engine.dispose()
    _run(go())
