"""
Tests for MartingaleDCAExecutor persistence/restore across a hummingbot-api restart.

Same harness style as test_martingale_executor.py: build a bare executor via
__new__ (bypassing __init__) and stub only the attributes each method reads,
no real StrategyV2Base/connector. Run the same way:

    docker run --rm --entrypoint bash <image> -c '... pytest test_executor_persistence.py'

(see the hummingbot-api-operations skill, "5b. Import check inside the
container" for the exact throwaway-container recipe).

Covers:
  - get_persistable_state() / restore_from_persisted_state() round-trip fidelity
    (order ids, fill accounting, virtual-base fields, TP bookkeeping, status).
  - The actual restart simulation: build an executor, fill it partway, snapshot
    it, rebuild a FRESH instance from that snapshot + venue-resolved orders (the
    same InFlightOrder objects ExecutorService._resolve_restored_order would
    hand back), and assert the resumed executor places NO duplicate base/SO
    orders and does NOT blindly replace an already-correct standing TP.
  - The self-heal path: a safety order that filled while the API was down
    (so the restored TP is undersized relative to the real fill) gets re-priced
    exactly once control_task's verify branch runs, matching the burst-race
    fix's own re-price mechanism rather than inventing a new one.
"""

from decimal import Decimal
from types import SimpleNamespace

import pytest

from hummingbot.core.data_type.common import OrderType, PositionAction, TradeType
from hummingbot.core.data_type.in_flight_order import InFlightOrder, OrderState
from hummingbot.strategy_v2.executors.dca_executor.martingale_executor import MartingaleDCAExecutor
from hummingbot.strategy_v2.models.base import RunnableStatus
from hummingbot.strategy_v2.models.executors import CloseType, TrackedOrder


def _in_flight(order_id, amount, executed, price=Decimal("100"), side=TradeType.BUY,
               state=OrderState.OPEN, order_type=OrderType.LIMIT):
    order = InFlightOrder(
        client_order_id=order_id,
        trading_pair="XYZ-USDT",
        order_type=order_type,
        trade_type=side,
        amount=amount,
        creation_timestamp=1000.0,
        price=price,
        exchange_order_id=f"ex-{order_id}",
        initial_state=state,
    )
    order.executed_amount_base = executed
    order.last_update_timestamp = 1000.0
    return order


def _tracked(order_id, order):
    t = TrackedOrder(order_id=order_id)
    t.order = order
    return t


def _make_bare_executor():
    ex = MartingaleDCAExecutor.__new__(MartingaleDCAExecutor)
    ex.config = SimpleNamespace(
        side=TradeType.BUY,
        take_profit=Decimal("0.02"),
        connector_name="hyperliquid_perpetual",
        trading_pair="XYZ-USDT",
        level_id=None,
        prices=[Decimal("100"), Decimal("95")],
        amounts_quote=[Decimal("1000"), Decimal("1000")],
    )
    ex.n_levels = 2
    ex._strategy = SimpleNamespace(current_timestamp=1000.0)
    ex._open_orders = []
    ex._close_orders = []
    ex._failed_orders = []
    ex._held_position_orders = []
    ex._current_retries = 0
    ex._trailing_stop_trigger_pct = None
    ex._total_executed_amount_backup = Decimal("0")
    ex.close_type = None
    ex.close_timestamp = None
    ex._status = RunnableStatus.RUNNING
    ex._tp_last_placed_ts = None
    ex._tp_refresh_due = None
    ex._tp_verify_retries = 0
    ex._vb_tp_target = None
    ex._vb_tp_unplaceable = False
    ex._vb_tp_started = False
    ex._vb_prior_coins = Decimal("0")
    ex._vb_prior_quote = Decimal("0")
    ex._vb_close_price = None
    return ex


# ── get_persistable_state / restore_from_persisted_state round-trip ───────────

def test_persistable_state_round_trips_order_ids_and_fill_accounting():
    ex = _make_bare_executor()
    base_order = _in_flight("base1", Decimal("10"), Decimal("10"), state=OrderState.FILLED, order_type=OrderType.MARKET)
    so_order = _in_flight("so1", Decimal("10"), Decimal("4"), state=OrderState.PARTIALLY_FILLED)
    tp_order = _in_flight("tp1", Decimal("14"), Decimal("0"), side=TradeType.SELL)
    ex._open_orders = [_tracked("base1", base_order), _tracked("so1", so_order)]
    ex._close_orders = [_tracked("tp1", tp_order)]
    ex._current_retries = 2
    ex._total_executed_amount_backup = Decimal("14")
    ex._tp_last_placed_ts = 1234.5
    ex._vb_tp_target = Decimal("3.3")
    ex._vb_prior_coins = Decimal("0.1")

    state = ex.get_persistable_state()

    # JSON-safe: every value must survive a real json round trip (ExecutorService
    # stores this via json.dumps, not the live dict).
    import json
    reloaded = json.loads(json.dumps(state))

    assert reloaded["status"] == "RUNNING"
    assert [o["order_id"] for o in reloaded["open_orders"]] == ["base1", "so1"]
    assert [o["order_id"] for o in reloaded["close_orders"]] == ["tp1"]
    assert reloaded["open_orders"][1]["order_json"]["executed_amount_base"] == "4"
    assert reloaded["total_executed_amount_backup"] == "14"
    assert reloaded["current_retries"] == 2
    assert reloaded["vb_tp_target"] == "3.3"
    assert reloaded["vb_prior_coins"] == "0.1"

    # Restore into a brand-new instance using the SAME InFlightOrder objects a
    # connector-tracker lookup would have handed back (i.e. not even going
    # through the order_json fallback) — the common, "still resting" path.
    fresh = _make_bare_executor()
    resolved = {"base1": base_order, "so1": so_order, "tp1": tp_order}
    fresh.restore_from_persisted_state(reloaded, resolved)

    assert [o.order_id for o in fresh._open_orders] == ["base1", "so1"]
    assert fresh._open_orders[1].order is so_order
    assert [o.order_id for o in fresh._close_orders] == ["tp1"]
    assert fresh._current_retries == 2
    assert fresh._total_executed_amount_backup == Decimal("14")
    assert fresh._vb_tp_target == Decimal("3.3")
    assert fresh._vb_prior_coins == Decimal("0.1")
    assert fresh._status == RunnableStatus.RUNNING
    # Never trusts the persisted timestamp as "recent" — always backdated past
    # TP_SETTLE_SECONDS + TP_VERIFY_SECONDS so the first control_task tick verifies.
    assert fresh._tp_last_placed_ts <= 1000.0 - (fresh.TP_SETTLE_SECONDS + fresh.TP_VERIFY_SECONDS)


def test_restore_handles_order_json_fallback_for_a_terminal_order():
    """An order_id with no connector-tracker hit falls back to its own last
    persisted InFlightOrder snapshot — but ONLY because ExecutorService's
    _resolve_restored_order already required that snapshot be terminal before
    ever handing it to restore_from_persisted_state (this test exercises the
    executor side of that contract: it must not care where the InFlightOrder
    came from, only that one was supplied)."""
    ex = _make_bare_executor()
    done_order = _in_flight("so2", Decimal("5"), Decimal("5"), state=OrderState.FILLED)
    state = {
        "schema_version": 1,
        "status": "RUNNING",
        "close_type": None,
        "close_timestamp": None,
        "current_retries": 0,
        "trailing_stop_trigger_pct": None,
        "total_executed_amount_backup": "5",
        "held_position_orders": [],
        "open_orders": [{"order_id": "so2", "order_json": done_order.to_json()}],
        "close_orders": [],
        "failed_orders": [],
        "tp_verify_retries": 0,
        "vb_tp_target": None, "vb_tp_unplaceable": False, "vb_tp_started": False,
        "vb_prior_coins": "0", "vb_prior_quote": "0", "vb_close_price": None,
    }
    rebuilt_snapshot = InFlightOrder.from_json(done_order.to_json())
    ex.restore_from_persisted_state(state, {"so2": rebuilt_snapshot})
    assert ex._open_orders[0].executed_amount_base == Decimal("5")
    assert ex._open_orders[0].is_done


# ── restart simulation: no duplicate orders, no blind TP replacement ───────────

def test_restored_executor_places_no_duplicate_entry_orders():
    """n_levels == len(restored open_orders): control_open_order_process must
    see the ladder as already fully placed and create nothing new."""
    ex = _make_bare_executor()
    ex.n_levels = 2
    base_order = _in_flight("base1", Decimal("10"), Decimal("10"), state=OrderState.FILLED, order_type=OrderType.MARKET)
    so_order = _in_flight("so1", Decimal("10"), Decimal("10"), state=OrderState.FILLED)
    ex._open_orders = [_tracked("base1", base_order), _tracked("so1", so_order)]

    created = []
    ex.create_dca_order = lambda level: created.append(level)
    ex.get_price = lambda *a, **k: Decimal("98")
    ex._is_within_activation_bounds = lambda *a, **k: True
    type(ex).is_expired = property(lambda s: False)
    try:
        ex.control_open_order_process()
    finally:
        del type(ex).is_expired

    assert created == []  # no new order for an already-complete ladder


def test_restored_standing_tp_not_replaced_when_already_correctly_sized():
    """Resuming a correctly-sized, still-resting TP must be a no-op: no cancel,
    no new order. This is the concrete 'continue without duplicating orders'
    check for the standing take-profit."""
    ex = _make_bare_executor()
    base_order = _in_flight("base1", Decimal("10"), Decimal("10"), state=OrderState.FILLED, order_type=OrderType.MARKET)
    tp_order = _in_flight("tp1", Decimal("10"), Decimal("0"), side=TradeType.SELL, state=OrderState.OPEN)
    ex._open_orders = [_tracked("base1", base_order)]
    ex._close_orders = [_tracked("tp1", tp_order)]
    ex.connectors = {
        "hyperliquid_perpetual": SimpleNamespace(
            trading_rules={"XYZ-USDT": SimpleNamespace(min_order_size=Decimal("0.001"))}
        )
    }
    # Backdated by restore_from_persisted_state semantics -> verify branch runs now.
    ex._tp_last_placed_ts = ex._strategy.current_timestamp - (ex.TP_SETTLE_SECONDS + ex.TP_VERIFY_SECONDS + 1)
    ex._tp_refresh_due = None
    ex._tp_verify_retries = 0

    refreshed = []
    ex._refresh_standing_tp_order = lambda: refreshed.append(True)

    ex._service_standing_tp()

    assert refreshed == []  # resting == needed (10 - 0): already correct, no replace


def test_restored_standing_tp_self_heals_when_undersized_after_restart():
    """A safety-order fill that landed WHILE the API was down (so the restored
    TrackedOrder's fill accounting is behind the venue truth) must still get
    picked up: the resting TP is short, so the existing verify/re-price path
    (not a new mechanism) must fire exactly once."""
    ex = _make_bare_executor()
    # open_filled_amount will read 15 (base 10 + so 5) once SO landed...
    base_order = _in_flight("base1", Decimal("10"), Decimal("10"), state=OrderState.FILLED, order_type=OrderType.MARKET)
    so_order = _in_flight("so1", Decimal("10"), Decimal("5"), state=OrderState.PARTIALLY_FILLED)
    ex._open_orders = [_tracked("base1", base_order), _tracked("so1", so_order)]
    # ...but the TP that was resting before the restart only covers the base (10).
    tp_order = _in_flight("tp1", Decimal("10"), Decimal("0"), side=TradeType.SELL, state=OrderState.OPEN)
    ex._close_orders = [_tracked("tp1", tp_order)]
    ex.connectors = {
        "hyperliquid_perpetual": SimpleNamespace(
            trading_rules={"XYZ-USDT": SimpleNamespace(min_order_size=Decimal("0.001"))}
        )
    }
    ex._tp_last_placed_ts = ex._strategy.current_timestamp - (ex.TP_SETTLE_SECONDS + ex.TP_VERIFY_SECONDS + 1)
    ex._tp_refresh_due = None
    ex._tp_verify_retries = 0

    refreshed = []
    ex._refresh_standing_tp_order = lambda: refreshed.append(True)

    ex._service_standing_tp()

    assert refreshed == [True]  # needed=15, resting=10 -> re-price triggered, once
    assert ex._tp_verify_retries == 1
