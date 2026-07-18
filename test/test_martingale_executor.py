"""
Unit tests for MartingaleDCAExecutor overrides.

These run INSIDE the hummingbot-api container (the only place the hummingbot
package is importable):

    docker exec hummingbot-api python3 -m pytest \
        /opt/conda/envs/hummingbot-api/lib/python3.12/site-packages/hummingbot/strategy_v2/executors/dca_executor/test_martingale_executor.py -v

A copy also lives at hummingbot-api/test/test_martingale_executor.py for the repo.

We avoid spinning up a real StrategyV2Base/connector. Instead we build a
MartingaleDCAExecutor via __new__ (bypassing __init__) and stub the few
attributes each method touches, then assert behaviour.
"""

from decimal import Decimal
from types import SimpleNamespace

import pytest

from hummingbot.core.data_type.common import OrderType, PositionAction, TradeType
from hummingbot.strategy_v2.models.base import RunnableStatus
from hummingbot.strategy_v2.models.executors import CloseType
from hummingbot.strategy_v2.executors.dca_executor.martingale_executor import MartingaleDCAExecutor


def _make_executor(side: TradeType, take_profit=Decimal("0.025"), avg_entry=Decimal("200")):
    """Build a bare executor with just the attributes the methods under test read."""
    ex = MartingaleDCAExecutor.__new__(MartingaleDCAExecutor)
    ex.config = SimpleNamespace(
        side=side,
        take_profit=take_profit,
        connector_name="hyperliquid_perpetual",
        trading_pair="XYZ:SPCX-USD",
    )
    # current_position_average_price is a property on the real class; shadow it
    # by stashing the value and monkeypatching the property lookup via type.
    ex._avg_entry = avg_entry
    return ex


# ── TP price / side / order-type per exchange side ─────────────────────────────

def test_long_tp_is_above_entry_and_alo():
    ex = _make_executor(TradeType.BUY)
    # patch the property
    type(ex).current_position_average_price = property(lambda s: s._avg_entry)
    try:
        price, side, otype = ex._tp_price_and_side()
        assert side == TradeType.SELL
        assert otype == OrderType.LIMIT_MAKER          # LONG close sells above -> ALO ok
        assert price == pytest.approx(Decimal("200") * Decimal("1.025"))
    finally:
        del type(ex).current_position_average_price


def test_short_tp_is_below_entry_and_gtc_limit():
    ex = _make_executor(TradeType.SELL)
    type(ex).current_position_average_price = property(lambda s: s._avg_entry)
    try:
        price, side, otype = ex._tp_price_and_side()
        assert side == TradeType.BUY
        assert otype == OrderType.LIMIT               # SHORT close buys below -> ALO rejected, GTC
        assert price == pytest.approx(Decimal("200") * Decimal("0.975"))
    finally:
        del type(ex).current_position_average_price


# ── control_take_profit: use standing order, don't market-close ────────────────

class _FakeOrder:
    def __init__(self, is_open):
        self.is_open = is_open


class _FakeTracked:
    def __init__(self, order_id, is_open):
        self.order_id = order_id
        self.order = _FakeOrder(is_open)


def test_control_tp_with_live_standing_order_transitions_to_shutting_down():
    ex = _make_executor(TradeType.SELL)
    ex._status = RunnableStatus.RUNNING
    ex.close_type = None
    ex.close_timestamp = None
    ex._close_orders = [_FakeTracked("tp1", is_open=True)]
    # net pnl above TP
    type(ex).net_pnl_pct = property(lambda s: Decimal("0.03"))
    cancel_calls = []
    ex.cancel_open_orders = lambda: cancel_calls.append(True)
    ex._strategy = SimpleNamespace(current_timestamp=123.0)
    market_close_called = []
    ex.place_close_order_and_cancel_open_orders = lambda *a, **k: market_close_called.append(True)
    try:
        ex.control_take_profit()
        assert ex.close_type == CloseType.TAKE_PROFIT
        assert ex._status == RunnableStatus.SHUTTING_DOWN
        assert cancel_calls == [True]            # cancelled remaining open SOs
        assert market_close_called == []         # did NOT market-close
    finally:
        del type(ex).net_pnl_pct


def test_control_tp_without_standing_order_falls_back_to_market_close():
    ex = _make_executor(TradeType.SELL)
    ex._status = RunnableStatus.RUNNING
    ex.close_type = None
    ex._close_orders = []                         # no resting TP
    type(ex).net_pnl_pct = property(lambda s: Decimal("0.03"))
    market_close_called = []
    ex.place_close_order_and_cancel_open_orders = lambda *a, **k: market_close_called.append(True)
    try:
        ex.control_take_profit()
        assert ex.close_type == CloseType.TAKE_PROFIT
        assert market_close_called == [True]      # fell back to stock market close
    finally:
        del type(ex).net_pnl_pct


def test_control_tp_below_threshold_does_nothing():
    ex = _make_executor(TradeType.SELL)
    ex._status = RunnableStatus.RUNNING
    ex.close_type = None
    ex._close_orders = []
    type(ex).net_pnl_pct = property(lambda s: Decimal("0.01"))   # below 2.5% TP
    market_close_called = []
    ex.place_close_order_and_cancel_open_orders = lambda *a, **k: market_close_called.append(True)
    try:
        ex.control_take_profit()
        assert ex.close_type is None
        assert market_close_called == []
    finally:
        del type(ex).net_pnl_pct


# ── _refresh_standing_tp_order: cancels old TP before placing new ──────────────

def test_refresh_cancels_old_tp_then_places_one_new():
    ex = _make_executor(TradeType.SELL, avg_entry=Decimal("210"))
    ex._status = RunnableStatus.RUNNING
    type(ex).current_position_average_price = property(lambda s: s._avg_entry)
    type(ex).open_filled_amount = property(lambda s: Decimal("1.0"))
    type(ex).close_filled_amount = property(lambda s: Decimal("0"))

    cancelled = []
    placed = []
    ex._strategy = SimpleNamespace(
        cancel=lambda connector_name, trading_pair, order_id: cancelled.append(order_id)
    )
    ex._close_orders = [_FakeTracked("old_tp", is_open=True)]
    ex.connectors = {
        "hyperliquid_perpetual": SimpleNamespace(
            trading_rules={"XYZ:SPCX-USD": SimpleNamespace(min_order_size=Decimal("0.001"))}
        )
    }

    def fake_place(**kwargs):
        placed.append(kwargs)
        return "new_tp"
    ex.place_order = fake_place

    try:
        ex._refresh_standing_tp_order()
        assert cancelled == ["old_tp"]                       # old TP cancelled
        assert len(placed) == 1                              # exactly one new TP
        assert placed[0]["side"] == TradeType.BUY            # SHORT close = buy
        assert placed[0]["order_type"] == OrderType.LIMIT    # GTC for SHORT
        assert placed[0]["position_action"] == PositionAction.CLOSE
        assert [o.order_id for o in ex._close_orders] == ["new_tp"]
    finally:
        del type(ex).current_position_average_price
        del type(ex).open_filled_amount
        del type(ex).close_filled_amount


def test_refresh_noop_when_no_position():
    ex = _make_executor(TradeType.SELL, avg_entry=Decimal("0"))
    type(ex).open_filled_amount = property(lambda s: Decimal("0"))
    placed = []
    ex.place_order = lambda **k: placed.append(k)
    try:
        ex._refresh_standing_tp_order()
        assert placed == []        # nothing placed without an open position
    finally:
        del type(ex).open_filled_amount
