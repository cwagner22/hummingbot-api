"""Bybit executions mapped to the Hyperliquid fill shape (pure mapping, no network)."""
import pytest

from routers.trading import bybit_fills_as_venue_shape as shape


def _e(i, t, side, qty, px, closed=0, sym="BTCUSDT", oid="o1", link="", fee="0.5", typ="Trade"):
    return {"execId": f"e{i}", "orderId": oid, "orderLinkId": link, "symbol": sym, "side": side, "execQty": str(qty),
            "execPrice": str(px), "execTime": str(t), "closedSize": str(closed), "execFee": fee, "execType": typ,
            "isMaker": False, "seq": i}


def test_long_round_trip_gets_dir_start_position_and_pnl_against_the_average_entry():
    out = shape([_e(3, 3000, "Sell", 0.2, 120, closed=0.2, oid="o3"), _e(1, 1000, "Buy", 0.1, 100, oid="o1"),
                 _e(2, 2000, "Buy", 0.1, 110, oid="o2")])
    assert [f["dir"] for f in out] == ["Open Long", "Open Long", "Close Long"]
    assert [float(f["startPosition"]) for f in out] == [0.0, 0.1, 0.2]
    assert out[0]["closedPnl"] is None and out[1]["closedPnl"] is None
    assert float(out[2]["closedPnl"]) == pytest.approx((120 - 105) * 0.2)
    assert out[2]["side"] == "A" and out[0]["side"] == "B" and out[2]["fee"] == 0.5 and out[2]["coin"] == "BTC"


def test_short_round_trip_pnl_has_the_right_sign():
    out = shape([_e(1, 1000, "Sell", 0.5, 200), _e(2, 2000, "Buy", 0.5, 180, closed=0.5)])
    assert [f["dir"] for f in out] == ["Open Short", "Close Short"]
    assert float(out[1]["closedPnl"]) == pytest.approx((200 - 180) * 0.5)


def test_start_position_has_no_float_residue_or_negative_zero():
    out = shape([_e(1, 1000, "Buy", 0.015, 100), _e(2, 2000, "Buy", 0.072, 100), _e(3, 3000, "Sell", 0.086, 101, closed=0.086)])
    assert [f["startPosition"] for f in out] == ["0.0", "0.015", "0.087"]


def test_window_starting_mid_position_infers_the_position_and_leaves_pnl_unknown():
    out = shape([_e(1, 1000, "Sell", 0.24, 70000, closed=0.24)])
    assert out[0]["dir"] == "Close Long" and float(out[0]["startPosition"]) == pytest.approx(0.24)
    assert out[0]["closedPnl"] is None


def test_flip_is_marked_and_the_new_side_starts_at_the_flip_price():
    out = shape([_e(1, 1000, "Sell", 0.1, 100), _e(2, 2000, "Buy", 0.3, 90, closed=0.1), _e(3, 3000, "Sell", 0.2, 95, closed=0.2)])
    assert out[1]["dir"] == "Short > Long"
    assert float(out[1]["closedPnl"]) == pytest.approx((100 - 90) * 0.1)
    assert float(out[2]["closedPnl"]) == pytest.approx((95 - 90) * 0.2)


def test_funding_and_other_non_trade_rows_are_dropped_and_blank_link_ids_are_none():
    out = shape([_e(1, 1000, "Buy", 0.1, 100, link="0xabc"), _e(2, 1500, "Buy", 0.0, 100, typ="Funding"), _e(3, 2000, "Sell", 0.1, 101, closed=0.1)])
    assert len(out) == 2 and out[0]["cloid"] == "0xabc" and out[1]["cloid"] is None


@pytest.mark.parametrize("sym,coin", [("BTCUSDT", "BTC"), ("ETHUSDC", "ETH"), ("SOLPERP", "SOL"), ("USDT", "USDT")])
def test_coin_is_the_base_asset(sym, coin):
    assert shape([_e(1, 1000, "Buy", 1, 1, sym=sym)])[0]["coin"] == coin
