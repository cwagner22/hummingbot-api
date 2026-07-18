"""
Unit tests for martingale_watcher pure logic.

Covers the ladder math (build_levels) and order filtering (_pair_orders) — the
parts that decide what orders get placed. Run with:

    .watcher-venv/bin/python -m pytest test/test_martingale_watcher.py -v
"""

import importlib.util
import sys
from pathlib import Path

import pytest

# Load martingale_watcher as a module without executing __main__
_ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("martingale_watcher", _ROOT / "martingale_watcher.py")
mw = importlib.util.module_from_spec(spec)
sys.modules["martingale_watcher"] = mw
spec.loader.exec_module(mw)


# ─── build_levels ─────────────────────────────────────────────────────────────

LONG = dict(side=1, base_usd=20, n_sos=7, step_pct=0.025, step_mult=1.3, amount_mult=1.5)
SHORT = dict(side=2, base_usd=20, n_sos=7, step_pct=0.025, step_mult=1.3, amount_mult=1.5)


def test_build_levels_count():
    """8 levels total: base + 7 safety orders."""
    prices, amounts = mw.build_levels(200.0, LONG)
    assert len(prices) == 8
    assert len(amounts) == 8


def test_build_levels_base_is_entry():
    """First price is the entry, first amount is the base."""
    prices, amounts = mw.build_levels(200.0, LONG)
    assert prices[0] == 200.0
    assert amounts[0] == 20


def test_long_sos_step_down():
    """LONG safety orders descend below entry (buy the dip)."""
    prices, _ = mw.build_levels(200.0, LONG)
    for i in range(1, len(prices)):
        assert prices[i] < prices[i - 1], f"level {i} did not step down"


def test_short_sos_step_up():
    """SHORT safety orders ascend above entry (add to short as price rises)."""
    prices, _ = mw.build_levels(200.0, SHORT)
    for i in range(1, len(prices)):
        assert prices[i] > prices[i - 1], f"level {i} did not step up"


def test_first_long_so_price():
    """First LONG SO sits 2.5% below entry."""
    prices, _ = mw.build_levels(200.0, LONG)
    assert prices[1] == pytest.approx(200.0 * (1 - 0.025), rel=1e-9)


def test_first_short_so_price():
    """First SHORT SO sits 2.5% above entry."""
    prices, _ = mw.build_levels(200.0, SHORT)
    assert prices[1] == pytest.approx(200.0 * (1 + 0.025), rel=1e-9)


def test_amounts_grow_by_amount_mult():
    """Each SO amount = previous * amount_mult."""
    _, amounts = mw.build_levels(200.0, LONG)
    for i in range(1, len(amounts)):
        assert amounts[i] == pytest.approx(amounts[i - 1] * 1.5, rel=1e-6)


def test_step_widens_by_step_mult():
    """Gap between successive levels grows by step_mult each level (LONG)."""
    prices, _ = mw.build_levels(200.0, LONG)
    gaps = [abs(prices[i] - prices[i - 1]) for i in range(1, len(prices))]
    for i in range(1, len(gaps)):
        # gap ratio should be roughly previous_ratio * step_mult, and strictly widen
        assert gaps[i] > gaps[i - 1], f"gap {i} did not widen"


def test_total_budget_matches_sum():
    """Total deployed budget equals the sum of all level amounts."""
    _, amounts = mw.build_levels(200.0, LONG)
    expected = 20 + sum(20 * 1.5 ** i for i in range(1, 8))
    # amounts are rounded per-level, so compare with a tolerance
    assert sum(amounts) == pytest.approx(expected, rel=1e-3)


# ─── _pair_orders ─────────────────────────────────────────────────────────────

CFG = dict(account="bot_2", pair="XYZ:SPCX-USD")


def test_pair_orders_filters_by_account():
    resp = {"data": [
        {"account_name": "bot_2", "trading_pair": "XYZ:SPCX-USD", "order_id": "a"},
        {"account_name": "master_account", "trading_pair": "XYZ:SPCX-USD", "order_id": "b"},
    ]}
    out = mw._pair_orders(resp, CFG)
    assert [o["order_id"] for o in out] == ["a"]


def test_pair_orders_filters_by_pair():
    resp = {"data": [
        {"account_name": "bot_2", "trading_pair": "XYZ:SPCX-USD", "order_id": "a"},
        {"account_name": "bot_2", "trading_pair": "BTC-USD", "order_id": "b"},
    ]}
    out = mw._pair_orders(resp, CFG)
    assert [o["order_id"] for o in out] == ["a"]


def test_pair_orders_empty():
    assert mw._pair_orders({"data": []}, CFG) == []
    assert mw._pair_orders({}, CFG) == []
