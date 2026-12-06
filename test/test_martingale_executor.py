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
from hummingbot.strategy_v2.executors.dca_executor.dca_executor import DCAExecutor
from hummingbot.strategy_v2.executors.dca_executor.data_types import DCAMode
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
        assert otype == OrderType.LIMIT               # GTC LIMIT for both sides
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


class _FakeEntry:
    """An entry (base/safety) TrackedOrder: InFlightOrder amount + fill state."""
    def __init__(self, amount, filled=False, executed=None):
        self.order = SimpleNamespace(amount=amount, is_filled=filled)
        self.executed_amount_base = executed if executed is not None else (amount if filled else Decimal("0"))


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
    ex._open_orders = [_FakeEntry(Decimal("1.0"), filled=True)]
    ex.connectors = {
        "hyperliquid_perpetual": SimpleNamespace(
            trading_rules={"XYZ:SPCX-USD": SimpleNamespace(min_order_size=Decimal("0.001"))},
            account_positions={},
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


# ── _refresh_standing_tp_order: TP SIZE across the three source-disagreement cases ──

def _tp_size(tracked, exchange, entries):
    """Run a refresh for a LONG and return the size of the TP it places."""
    ex = _make_executor(TradeType.BUY, avg_entry=Decimal("0.0971"))
    type(ex).current_position_average_price = property(lambda s: s._avg_entry)
    type(ex).open_filled_amount = property(lambda s: tracked)
    type(ex).close_filled_amount = property(lambda s: Decimal("0"))
    ex._strategy = SimpleNamespace(cancel=lambda **k: None)
    ex._close_orders = []
    ex._open_orders = entries
    ex.connectors = {
        "hyperliquid_perpetual": SimpleNamespace(
            trading_rules={"XYZ:SPCX-USD": SimpleNamespace(min_order_size=Decimal("1"))},
            account_positions={"XYZ:SPCX-USD": SimpleNamespace(amount=exchange)},
        )
    }
    placed = []
    ex.place_order = lambda **k: placed.append(k) or "tp"
    try:
        ex._refresh_standing_tp_order()
    finally:
        del type(ex).current_position_average_price
        del type(ex).open_filled_amount
        del type(ex).close_filled_amount
    assert len(placed) == 1
    return placed[0]["amount"]


def test_tp_size_ignores_stale_position_from_previous_cycle():
    # SKY 2026-10-04: new cycle's base order filled 1,193, but the connector
    # still held the closed cycle's 3,239. TP must be 1,193, not 3,239.
    entries = [_FakeEntry(Decimal("1193"), filled=True)] + [_FakeEntry(Decimal("1300")) for _ in range(6)]
    assert _tp_size(Decimal("1193"), Decimal("3239"), entries) == Decimal("1193")


def test_tp_size_covers_fill_the_tracker_dropped():
    # DATA INTEGRITY case: safety order 1 FILLED on the venue but its fill event
    # was dropped (executed 0). The exchange position (2,493) is the truth.
    entries = [
        _FakeEntry(Decimal("1193"), filled=True),
        _FakeEntry(Decimal("1300"), filled=True, executed=Decimal("0")),
        _FakeEntry(Decimal("1400")),
    ]
    assert _tp_size(Decimal("1193"), Decimal("2493"), entries) == Decimal("2493")


def test_tp_size_covers_exchange_lagging_fast_fills():
    # Two fills inside one 5s poll: exchange still shows only the base (1,193),
    # the executor already counted both (2,493). TP must use the larger.
    entries = [_FakeEntry(Decimal("1193"), filled=True), _FakeEntry(Decimal("1300"), filled=True)]
    assert _tp_size(Decimal("2493"), Decimal("1193"), entries) == Decimal("2493")


# ── TP re-price must not race HL's order registration (LINK 2026-10-22) ────────
#
# A burst of partial SO fills used to cancel+replace the TP once per fill, so a
# cancel landed on a TP HL had not registered yet ("order not found"), the old TP
# stayed resting and the correct-size one never survived. The fix: never cancel
# an order younger than TP_SETTLE_SECONDS (coalesce the burst into one re-price)
# and verify the TP is really resting at the right size afterwards.

import asyncio
from hummingbot.strategy_v2.executors.dca_executor.dca_executor import DCAExecutor


class _Clock:
    def __init__(self):
        self.t = 0.0


class _Harness:
    """Executor + fake venue that records order age at cancel time."""

    def __init__(self, monkeypatch, filled=Decimal("0")):
        self.clock = _Clock()
        self.placed = []          # (ts, id, amount)
        self.cancels = []         # (ts, id, age_at_cancel)
        self.birth = {}
        self.filled = filled
        ex = _make_executor(TradeType.BUY, avg_entry=Decimal("12.2"))
        ex._status = RunnableStatus.RUNNING
        ex._strategy = SimpleNamespace(cancel=self._cancel, current_timestamp=0.0)
        ex._close_orders = []
        ex._open_orders = []
        ex.connectors = {"hyperliquid_perpetual": SimpleNamespace(
            trading_rules={"XYZ:SPCX-USD": SimpleNamespace(min_order_size=Decimal("0.1"))},
            account_positions={})}
        ex.place_order = self._place
        monkeypatch.setattr(MartingaleDCAExecutor, "current_position_average_price",
                            property(lambda s: s._avg_entry), raising=False)
        monkeypatch.setattr(MartingaleDCAExecutor, "open_filled_amount",
                            property(lambda s: self.filled), raising=False)
        monkeypatch.setattr(MartingaleDCAExecutor, "close_filled_amount",
                            property(lambda s: Decimal("0")), raising=False)

        async def _noop(self_):
            return None
        monkeypatch.setattr(DCAExecutor, "control_task", _noop)
        self.ex = ex
        self.n = 0

    def now(self, t):
        self.clock.t = t
        self.ex._strategy.current_timestamp = t

    def _place(self, **kw):
        self.n += 1
        oid = f"tp{self.n}"
        self.placed.append((self.clock.t, oid, kw["amount"]))
        self.birth[oid] = self.clock.t
        order = SimpleNamespace(amount=kw["amount"], executed_amount_base=Decimal("0"), is_open=True)
        self._last_order = order
        self.ex._pending_order = order
        return oid

    def _cancel(self, connector_name, trading_pair, order_id):
        self.cancels.append((self.clock.t, order_id, self.clock.t - self.birth[order_id]))

    def fill(self, amount):
        """One partial entry fill landing now, then the fill handler runs."""
        self.filled += amount
        self.ex._open_orders = [SimpleNamespace(
            order=SimpleNamespace(amount=self.filled, is_filled=True),
            executed_amount_base=self.filled)]
        self.ex._request_tp_refresh()
        # attach the in-flight order object to the newly tracked TP
        if self.ex._close_orders and getattr(self.ex._close_orders[-1], "order", None) is None:
            self.ex._close_orders[-1].order = self.ex._pending_order

    def tick(self):
        asyncio.run(self.ex.control_task())
        if self.ex._close_orders and getattr(self.ex._close_orders[-1], "order", None) is None:
            self.ex._close_orders[-1].order = self.ex._pending_order


def test_burst_of_fills_never_cancels_an_unregistered_tp(monkeypatch):
    h = _Harness(monkeypatch)
    # LINK 15:09:09-10 — 22 partial fills of ~1.6 inside ~1 second
    h.now(0.0)
    h.fill(Decimal("23.4"))
    for i in range(1, 15):
        h.now(i * 0.07)
        h.fill(Decimal("1.6"))
    assert all(age >= 2.0 for _, _, age in h.cancels), h.cancels   # no cancel of a young TP
    h.now(2.5)
    h.tick()
    assert all(age >= 2.0 for _, _, age in h.cancels), h.cancels
    # final resting TP covers the whole position
    assert h.placed[-1][2] == Decimal("23.4") + Decimal("1.6") * 14
    assert len(h.placed) == 2        # first fill immediate, burst coalesced into one re-price


def test_first_fill_places_tp_immediately(monkeypatch):
    h = _Harness(monkeypatch)
    h.now(10.0)
    h.fill(Decimal("8.26"))
    assert len(h.placed) == 1 and h.placed[0][2] == Decimal("8.26")


def test_verify_replaces_tp_that_is_not_resting_at_full_size(monkeypatch):
    # LINK end state: position 45.0, only a 31.4 TP resting
    h = _Harness(monkeypatch, filled=Decimal("45.0"))
    h.ex._open_orders = [SimpleNamespace(order=SimpleNamespace(amount=Decimal("45.0"), is_filled=True),
                                         executed_amount_base=Decimal("45.0"))]
    h.now(100.0)
    h.ex._tp_last_placed_ts = 90.0
    old = SimpleNamespace(order_id="old", order=SimpleNamespace(
        amount=Decimal("31.4"), executed_amount_base=Decimal("0"), is_open=True))
    h.birth["old"] = 0.0
    h.ex._close_orders = [old]
    h.tick()
    assert [c[1] for c in h.cancels] == ["old"]
    assert h.placed[-1][2] == Decimal("45.0")


def test_verify_leaves_a_fully_covered_position_alone(monkeypatch):
    h = _Harness(monkeypatch, filled=Decimal("45.0"))
    h.now(100.0)
    h.ex._tp_last_placed_ts = 90.0
    h.ex._close_orders = [SimpleNamespace(order_id="ok", order=SimpleNamespace(
        amount=Decimal("45.0"), executed_amount_base=Decimal("0"), is_open=True))]
    h.tick()
    assert h.placed == [] and h.cancels == []


def test_verify_does_not_replace_tp_when_position_just_closed(monkeypatch):
    # TP filled: tracked remaining is 0 even if the exchange read is stale-large
    h = _Harness(monkeypatch, filled=Decimal("45.0"))
    monkeypatch.setattr(MartingaleDCAExecutor, "close_filled_amount",
                        property(lambda s: Decimal("45.0")), raising=False)
    h.now(100.0)
    h.ex._tp_last_placed_ts = 90.0
    h.ex._close_orders = [SimpleNamespace(order_id="filled", order=SimpleNamespace(
        amount=Decimal("45.0"), executed_amount_base=Decimal("45.0"), is_open=False))]
    h.tick()
    assert h.placed == []


def test_verify_retries_are_bounded(monkeypatch):
    h = _Harness(monkeypatch, filled=Decimal("45.0"))
    h.ex._open_orders = [SimpleNamespace(order=SimpleNamespace(amount=Decimal("45.0"), is_filled=True),
                                         executed_amount_base=Decimal("45.0"))]
    h.ex._tp_last_placed_ts = 0.0
    h.ex._close_orders = []
    for i in range(1, 12):           # TP never shows up as resting
        h.now(i * 10.0)
        h.tick()
        h.ex._close_orders = []      # venue never accepts it
    assert len(h.placed) == 3        # MAX retries, then stops hammering


# ── spot connectors: no account_positions, the tracked fills are the only size source ──

def _spot_executor(side, tracked, avg=Decimal("0.0395")):
    ex = _make_executor(side, avg_entry=avg)
    ex.config.connector_name = "bybit"
    ex.config.trading_pair = "ZIG-USDT"
    type(ex).current_position_average_price = property(lambda s: s._avg_entry)
    type(ex).open_filled_amount = property(lambda s: tracked)
    type(ex).close_filled_amount = property(lambda s: Decimal("0"))
    ex._strategy = SimpleNamespace(cancel=lambda **k: None)
    ex._close_orders = []
    ex._open_orders = [_FakeEntry(tracked, filled=True)]
    # a spot connector object has trading_rules but NO account_positions attribute
    ex.connectors = {"bybit": SimpleNamespace(trading_rules={"ZIG-USDT": SimpleNamespace(min_order_size=Decimal("0.01"))})}
    return ex


def _clear_props(ex):
    for a in ("current_position_average_price", "open_filled_amount", "close_filled_amount"):
        if a in type(ex).__dict__:
            delattr(type(ex), a)


def test_spot_reverse_tp_is_a_buy_below_entry_sized_from_tracked_fills():
    ex = _spot_executor(TradeType.SELL, Decimal("19445.35"))
    placed = []
    ex.place_order = lambda **k: placed.append(k) or "tp"
    try:
        ex._refresh_standing_tp_order()           # must not raise AttributeError on connector.account_positions
    finally:
        _clear_props(ex)
    assert len(placed) == 1
    assert placed[0]["side"] == TradeType.BUY
    assert placed[0]["order_type"] == OrderType.LIMIT
    assert placed[0]["amount"] == Decimal("19445.35")
    assert placed[0]["price"] == pytest.approx(Decimal("0.0395") * Decimal("0.975"))


def test_spot_tp_below_min_order_size_places_nothing():
    ex = _spot_executor(TradeType.SELL, Decimal("0.005"))
    placed = []
    ex.place_order = lambda **k: placed.append(k) or "tp"
    try:
        ex._refresh_standing_tp_order()
    finally:
        _clear_props(ex)
    assert placed == []


# ── spot: a fully filled standing TP ends the cycle even when the market bounces back ──

def _tp_exec(connector="bybit", open_filled="7320.6", close_filled="7320.6", with_close_order=True, pnl="-0.001"):
    ex = _make_executor(TradeType.SELL)
    ex.config.connector_name = connector
    ex._status = RunnableStatus.RUNNING
    ex.close_type = None
    ex.close_timestamp = None
    ex._close_orders = [_FakeTracked("tp1", is_open=False)] if with_close_order else []
    ex._strategy = SimpleNamespace(current_timestamp=123.0)
    ex.is_perpetual_connector = lambda name: "perpetual" in name
    type(ex).open_filled_amount = property(lambda s: Decimal(open_filled))
    type(ex).close_filled_amount = property(lambda s: Decimal(close_filled))
    type(ex).net_pnl_pct = property(lambda s: Decimal(pnl))      # price bounced back: the stock trigger is false
    calls = {"cancel": 0, "market": 0}
    ex.cancel_open_orders = lambda: calls.__setitem__("cancel", calls["cancel"] + 1)
    ex.place_close_order_and_cancel_open_orders = lambda *a, **k: calls.__setitem__("market", calls["market"] + 1)
    return ex, calls


def _drop(ex):
    for a in ("open_filled_amount", "close_filled_amount", "net_pnl_pct"):
        if a in type(ex).__dict__:
            delattr(type(ex), a)


def test_spot_tp_fully_filled_ends_the_cycle_without_a_market_close():
    ex, calls = _tp_exec()
    try:
        ex.control_take_profit()
    finally:
        _drop(ex)
    assert ex.close_type == CloseType.TAKE_PROFIT
    assert ex._status == RunnableStatus.SHUTTING_DOWN
    assert calls == {"cancel": 1, "market": 0}              # leftover safety orders cancelled, nothing sent at market


def test_spot_tp_partially_filled_keeps_running():
    ex, calls = _tp_exec(close_filled="3000")
    try:
        ex.control_take_profit()
    finally:
        _drop(ex)
    assert ex._status == RunnableStatus.RUNNING and ex.close_type is None and calls["cancel"] == 0


def test_spot_nothing_opened_yet_keeps_running():
    ex, calls = _tp_exec(open_filled="0", close_filled="0", with_close_order=False)
    try:
        ex.control_take_profit()
    finally:
        _drop(ex)
    assert ex._status == RunnableStatus.RUNNING and calls["cancel"] == 0


def test_perp_behaviour_is_unchanged_by_the_spot_rule():
    ex, calls = _tp_exec(connector="hyperliquid_perpetual")        # same fills, perpetual connector
    try:
        ex.control_take_profit()
    finally:
        _drop(ex)
    assert ex._status == RunnableStatus.RUNNING and ex.close_type is None and calls["cancel"] == 0


# ── virtual base order: booked, never sent; coins stay in the wallet ───────────

class _Fill:
    def __init__(self, amount, price):
        self.executed_amount_base = Decimal(str(amount))
        self.average_executed_price = Decimal(str(price))
        self.is_done = True


# Older tests above assign and then `del` current_position_average_price on MartingaleDCAExecutor itself, which was
# fine while it was only inherited; the virtual-base property now lives on the class, so capture it before they run.
_VB_AVG = MartingaleDCAExecutor.__dict__["current_position_average_price"]


class _VB(MartingaleDCAExecutor):
    """Subclass so the property overrides never leak into other tests. The stock fill sums are pinned here because
    older tests above patch properties on MartingaleDCAExecutor itself."""
    open_filled_amount = DCAExecutor.open_filled_amount
    close_filled_amount = DCAExecutor.close_filled_amount
    current_position_average_price = _VB_AVG


def _vb(fills=(), px="0.0399", tp="0.025", tag="virtual_base", side=TradeType.SELL):
    ex = _VB.__new__(_VB)
    # base: 100 coins booked at 0.04 (= $4); two safety orders at 0.0408 and 0.0416
    ex.config = SimpleNamespace(
        side=side, take_profit=Decimal(tp), level_id=tag, connector_name="bybit", trading_pair="ZIG-USDT",
        prices=[Decimal("0.04"), Decimal("0.0408"), Decimal("0.0416")],
        amounts_quote=[Decimal("4.0"), Decimal("2.04"), Decimal("3.12")], activation_bounds=None, time_limit=None,
        mode=DCAMode.MAKER)
    ex.n_levels = 3
    ex._open_orders = [_Fill(a, p) for a, p in fills]
    ex._close_orders = []
    ex._status = RunnableStatus.RUNNING
    ex.get_price = lambda *a, **k: Decimal(px)
    return ex


def test_vb_average_blends_the_booked_base_with_real_fills():
    ex = _vb(fills=[(50, "0.0408")])
    assert ex.open_filled_amount == Decimal("50")                       # real coins only
    assert ex.current_position_average_price == pytest.approx((Decimal("4.0") + Decimal("2.04")) / Decimal("150"))
    assert ex.open_filled_amount_quote == pytest.approx(Decimal("6.04"))   # booked base + real notional


def test_vb_off_when_tag_missing_or_side_is_buy():
    for ex in (_vb(fills=[(50, "0.0408")], tag=None), _vb(fills=[(50, "0.0408")], side=TradeType.BUY)):
        assert ex._virtual_base is False
        assert ex.current_position_average_price == Decimal("0.0408")      # stock behaviour


def test_vb_no_real_fill_means_no_average_and_tp_only_at_the_booked_tp_price():
    ex = _vb(px="0.0395")
    assert ex.current_position_average_price == Decimal("0")
    assert ex._virtual_base_tp_reached() is False                          # 0.0395 > 0.04 x 0.975 = 0.039
    ex = _vb(px="0.0390")
    assert ex._virtual_base_tp_reached() is True
    ex = _vb(fills=[(50, "0.0408")], px="0.0300")
    assert ex._virtual_base_tp_reached() is False                          # a real fill exists: the standing TP rules


def test_vb_paper_tp_closes_the_cycle_at_the_tp_level_not_the_market_price():
    ex = _vb(px="0.0385")                                                   # market ran past the TP price
    ex.close_type = None
    ex.close_timestamp = None
    cancelled = []
    ex.cancel_open_orders = lambda: cancelled.append(True)
    ex._strategy = SimpleNamespace(current_timestamp=5.0)
    ex.control_take_profit()
    assert ex.close_type == CloseType.TAKE_PROFIT and ex._status == RunnableStatus.SHUTTING_DOWN
    assert cancelled == [True]
    assert ex.close_price == Decimal("0.039")                              # frozen at 0.04 x 0.975
    ex.get_price = lambda *a, **k: Decimal("0.05")                         # the market moves on afterwards
    assert ex.trade_pnl_quote == pytest.approx(Decimal("0.1"))             # (0.04 - 0.039) x 100 coins: 2.5% of $4


def test_vb_pnl_is_real_leg_plus_booked_base():
    ex = _vb(fills=[(50, "0.0408")], px="0.0393")
    want = (Decimal("0.04") - Decimal("0.0393")) * 100 + (Decimal("0.0408") - Decimal("0.0393")) * 50
    assert ex.trade_pnl_quote == pytest.approx(want)
    type(ex).net_pnl_quote = property(lambda s: s.trade_pnl_quote)
    try:
        assert ex.get_net_pnl_pct() == pytest.approx(want / Decimal("6.04"))
    finally:
        del type(ex).net_pnl_quote


def test_vb_levels_start_at_the_first_safety_order_and_never_place_level_zero():
    ex = _vb()
    placed = []
    ex.create_dca_order = lambda level: placed.append(level)
    ex.control_open_order_process()
    assert placed == [1]                                                    # not 0
    ex._open_orders = [_Fill(0, "0.0408")]
    placed.clear()
    ex.control_open_order_process()
    assert placed == [2]
    ex._open_orders = [_Fill(0, "0.0408"), _Fill(0, "0.0416")]
    placed.clear()
    ex.control_open_order_process()
    assert placed == []                                                     # ladder complete


def test_vb_all_orders_executed_counts_one_level_less():
    ex = _vb(fills=[(50, "0.0408"), (75, "0.0416")])
    assert ex.all_open_orders_executed is True
    assert _vb(fills=[(50, "0.0408")]).all_open_orders_executed is False


def test_vb_standing_tp_buys_back_only_the_real_coins_at_the_blended_price():
    ex = _vb(fills=[(50, "0.0408")])
    ex.connectors = {"bybit": SimpleNamespace(trading_rules={"ZIG-USDT": SimpleNamespace(min_order_size=Decimal("0.01"))})}
    ex._strategy = SimpleNamespace(cancel=lambda **k: None)
    ex._open_orders = [_FakeEntry(Decimal("50"), filled=True)] 
    ex._open_orders[0].average_executed_price = Decimal("0.0408")
    placed = []
    ex.place_order = lambda **k: placed.append(k) or "tp"
    ex._refresh_standing_tp_order()
    assert len(placed) == 1 and placed[0]["side"] == TradeType.BUY
    assert placed[0]["amount"] == Decimal("50")                             # never the booked base's 100 coins
    blended = (Decimal("4.0") + Decimal("2.04")) / Decimal("150")
    assert placed[0]["price"] == pytest.approx(blended * Decimal("0.975"))


def test_vb_stock_behaviour_untouched_without_the_tag():
    ex = _vb(fills=[(50, "0.0408")], tag=None)
    assert ex.open_filled_amount_quote == pytest.approx(Decimal("50") * Decimal("0.0408"))
    assert ex._virtual_base_tp_reached() is False


def _budget_run(ex, wallet_coins):
    """Run validate_sufficient_balance with a wallet holding `wallet_coins`: the adjuster zeroes any candidate the
    remaining coins cannot cover, like the real budget checker."""
    seen, closed = [], []
    def adjust(connector, cands):
        left, out = Decimal(str(wallet_coins)), []
        for c in cands:
            seen.append(c.amount)
            ok = c.amount <= left
            left -= c.amount if ok else 0
            out.append(SimpleNamespace(amount=c.amount if ok else Decimal("0")))
        return out
    ex.adjust_order_candidates = adjust
    ex.is_perpetual_connector = lambda name: False
    pass  # open_order_type is a property: MAKER mode -> LIMIT
    ex.close_execution_by = lambda ct: closed.append(ct)
    asyncio.run(ex.validate_sufficient_balance())
    return seen, closed


def test_vb_budget_check_skips_the_booked_base():
    ex = _vb()
    seen, closed = _budget_run(ex, wallet_coins=125)          # 50 + 75 coins for the two safety orders, none for the base
    assert len(seen) == 2 and abs(seen[0] - 50) < 1e-9 and abs(seen[1] - 75) < 1e-9
    assert closed == []


def test_vb_budget_check_still_refuses_when_safety_orders_are_not_covered():
    ex = _vb()
    _, closed = _budget_run(ex, wallet_coins=100)
    assert closed == [CloseType.INSUFFICIENT_BALANCE]


# ── base_usdt: the take-profit limit buys the whole profit ─────────────────────

class _CloseFill:
    def __init__(self, amount, price, oid="tp"):
        self.order_id = oid
        self.executed_amount_base = Decimal(str(amount))
        self.average_executed_price = Decimal(str(price))
        self.order = None
        self.is_done = True
        self.cum_fees_quote = Decimal("0")


def _usdt(fills=(), fee="0", min_value="0", px="0.0399"):
    ex = _vb(fills=fills, px=px, tag="virtual_base_usdt")
    for f in ex._open_orders:
        f.cum_fees_quote = Decimal(fee)
    ex.connectors = {"bybit": SimpleNamespace(trading_rules={"ZIG-USDT": SimpleNamespace(
        min_order_size=Decimal("0.01"), min_notional_size=Decimal(min_value), min_order_value=Decimal("0"),
        min_base_amount_increment=Decimal("0.01"))})}
    ex._strategy = SimpleNamespace(cancel=lambda **k: None, current_timestamp=1000.0)
    placed = []
    ex.place_order = lambda **k: placed.append(k) or f"tp{len(placed)}"
    return ex, placed


def test_usdt_no_fill_tp_rests_from_the_start_for_the_base_profit():
    ex, placed = _usdt()
    ex._refresh_standing_tp_order()
    tp = Decimal("0.04") * Decimal("0.975")
    assert len(placed) == 1 and placed[0]["side"] == TradeType.BUY and placed[0]["order_type"] == OrderType.LIMIT
    assert placed[0]["price"] == pytest.approx(tp)
    # the base's $4 buys 4/0.039 coins at the TP; 100 of them stay as USDT (the next base): the rest is the profit
    assert placed[0]["amount"] == pytest.approx(Decimal("4") / tp - Decimal("100"))
    assert ex._virtual_base_tp_reached() is False             # the cycle does not end on a price touch any more


def test_usdt_after_a_safety_fill_tp_buys_sold_coins_plus_all_profit():
    ex, placed = _usdt(fills=[(50, "0.0408")], fee="0.002")
    ex._refresh_standing_tp_order()
    blended = (Decimal("4.0") + Decimal("2.04")) / Decimal("150")
    tp = blended * Decimal("0.975")
    want = (Decimal("4.0") + Decimal("2.04") - Decimal("0.002")) / tp - Decimal("100")
    assert placed[-1]["price"] == pytest.approx(tp)
    assert placed[-1]["amount"] == pytest.approx(want)
    assert placed[-1]["amount"] > Decimal("50")               # more than the coins sold: the profit is in it
    usdt_left = Decimal("4.0") + Decimal("2.04") - Decimal("0.002") - placed[-1]["amount"] * tp
    assert usdt_left == pytest.approx(Decimal("100") * tp)    # exactly the base at the take-profit price


def test_usdt_cycle_ends_only_when_the_tp_has_filled():
    ex, placed = _usdt()
    ex._refresh_standing_tp_order()
    assert ex._spot_standing_tp_filled() is False
    amt = placed[0]["amount"]
    ex._close_orders = [_CloseFill(amt / 2, placed[0]["price"])]
    assert ex._spot_standing_tp_filled() is False             # half filled: still running
    ex._close_orders = [_CloseFill(amt, placed[0]["price"])]
    assert ex._spot_standing_tp_filled() is True


def test_usdt_under_the_exchange_minimum_falls_back_to_the_booked_close():
    ex, placed = _usdt(min_value="5", px="0.0389")            # the base's profit here is ~$0.10
    ex._refresh_standing_tp_order()
    assert placed == [] and ex._vb_tp_unplaceable is True
    assert ex._virtual_base_tp_reached() is True              # price at the TP: booked close, profit stays in the base


def test_usdt_shutdown_terminates_on_the_filled_tp_not_on_open_equals_close():
    ex, placed = _usdt()
    ex._refresh_standing_tp_order()
    closed = []
    ex.close_execution_by = lambda ct: closed.append(ct)
    ex.close_type = CloseType.TAKE_PROFIT
    ex._close_orders = [_CloseFill(placed[0]["amount"], placed[0]["price"])]
    asyncio.run(ex.control_shutdown_process())
    assert closed == [CloseType.TAKE_PROFIT]


def test_usdt_partial_tp_then_safety_fill_keeps_the_partial_and_the_base_usdt():
    ex, placed = _usdt()
    ex._refresh_standing_tp_order()
    tp1, amt1 = placed[0]["price"], placed[0]["amount"]
    part = amt1 / 2
    ex._close_orders = [_CloseFill(part, tp1, oid="tp1")]                     # half the TP filled
    ex._open_orders = [_FakeEntry(Decimal("50"), filled=True)]                # then a safety order sold 50
    ex._open_orders[0].average_executed_price = Decimal("0.0408")
    ex._open_orders[0].cum_fees_quote = Decimal("0")
    ex._refresh_standing_tp_order()
    tp2, amt2 = placed[-1]["price"], placed[-1]["amount"]
    usdt_left = Decimal("4.0") + Decimal("2.04") - part * tp1 - amt2 * tp2
    assert usdt_left == pytest.approx(Decimal("100") * tp2)                  # still exactly the base
    ex._close_orders = [_CloseFill(amt2, tp2, oid="tp2")]
    assert ex._spot_standing_tp_filled() is True


def test_usdt_market_price_past_tp_does_not_end_the_cycle_or_cancel_safety_orders():
    ex, placed = _usdt(fills=[(50, "0.0408")], px="0.0370")   # price read far below the take-profit
    ex._refresh_standing_tp_order()
    ex.config.take_profit = Decimal("0.025")
    cancelled = []
    ex.cancel_open_orders = lambda: cancelled.append(1)
    ex._status = RunnableStatus.RUNNING
    ex.control_take_profit()
    assert cancelled == [] and ex._status == RunnableStatus.RUNNING


# ── spot: wait for the old take-profit's cancel before placing the new one ─────
# ZIG 2026-12-06: cancel and re-place went out back to back; Bybit still held the old order's funds and refused
# the new one 9 times during a fast run of sells, and the executor stopped at max_retries.

def _spot_harness(monkeypatch):
    h = _Harness(monkeypatch)
    h.ex.config.connector_name = "bybit"
    h.ex.config.trading_pair = "ZIG-USDT"
    h.ex.connectors = {"bybit": SimpleNamespace(
        trading_rules={"ZIG-USDT": SimpleNamespace(min_order_size=Decimal("0.1"))})}
    return h


def test_spot_new_tp_waits_until_the_old_one_is_cancelled(monkeypatch):
    h = _spot_harness(monkeypatch)
    h.now(0.0)
    h.fill(Decimal("100"))
    assert len(h.placed) == 1
    old = h.ex._close_orders[0].order
    h.now(5.0)
    h.fill(Decimal("50"))                      # a sale: the take-profit must grow to 150
    assert [c[1] for c in h.cancels] == ["tp1"]
    assert len(h.placed) == 1                  # not placed while the old one still holds the funds
    h.now(6.0); h.tick()
    assert len(h.placed) == 1 and len(h.cancels) == 1   # still open: wait, no second cancel
    old.is_open = False                        # exchange confirms the cancel
    old.is_done = True
    h.now(7.0); h.tick()
    assert len(h.placed) == 2 and h.placed[-1][2] == Decimal("150")
    assert len(h.cancels) == 1                 # the confirmed-cancelled order is not cancelled again


def test_spot_places_anyway_when_the_cancel_is_never_confirmed(monkeypatch):
    h = _spot_harness(monkeypatch)
    h.now(0.0)
    h.fill(Decimal("100"))
    h.now(5.0)
    h.fill(Decimal("50"))
    for t in range(6, 20):
        h.now(float(t)); h.tick()
    assert len(h.placed) == 1
    h.now(21.0); h.tick()
    assert len(h.placed) == 2 and h.placed[-1][2] == Decimal("150")


def test_perp_still_cancels_and_places_in_one_step(monkeypatch):
    h = _Harness(monkeypatch)
    h.now(0.0)
    h.fill(Decimal("100"))
    h.now(5.0)
    h.fill(Decimal("50"))
    assert [c[1] for c in h.cancels] == ["tp1"] and len(h.placed) == 2


def test_persist_survives_an_order_whose_to_json_raises():
    class _Bad:
        def to_json(self):
            raise IndexError("list index out of range")
    bad = SimpleNamespace(order_id="f1", order=_Bad())
    good = SimpleNamespace(order_id="f2", order=SimpleNamespace(to_json=lambda: {"x": 1}))
    assert MartingaleDCAExecutor._tracked_order_to_dict(bad) == {"order_id": "f1", "order_json": None}
    assert MartingaleDCAExecutor._tracked_order_to_dict(good) == {"order_id": "f2", "order_json": {"x": 1}}
