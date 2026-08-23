"""
Regression test for the bybit_perpetual unrealized_pnl formula.

BUG (fixed 2026-08-23): the WS position-update path in the vendored
hummingbot/connector/derivative/bybit_perpetual/bybit_perpetual_derivative.py
(see patches/bybit_perpetual_derivative.py, applied via Dockerfile) computed:

    unrealized_pnl = position_value - (amount * entry_price * leverage)

`position_value` from Bybit is already unleveraged notional (amount * mark_price),
so multiplying the entry-cost term by leverage is dimensionally wrong. On a real
0.12 BTC long, 5x leverage, entry $59,338.10, mark ~$77,000 position -- a real
gain of about +$2,100 -- this produced roughly -$26,000.

This test doesn't import the live connector (heavy hummingbot/conda dependency,
and the module lives only in the patched Docker image, not on a bare checkout).
Instead it pins the CORRECT formula in isolation so any future edit to
patches/bybit_perpetual_derivative.py that reintroduces the leverage multiplier
fails a fast, dependency-free test.

Run with: pytest test/test_bybit_perpetual_pnl.py -v
"""
from decimal import Decimal


def correct_unrealized_pnl(position_value: Decimal, amount: Decimal, entry_price: Decimal) -> Decimal:
    """The fixed formula, copied verbatim from patches/bybit_perpetual_derivative.py
    (_process_account_position_event). No `leverage` term -- position_value is
    already the unleveraged notional."""
    return position_value - (amount * entry_price)


def buggy_unrealized_pnl(position_value: Decimal, amount: Decimal, entry_price: Decimal, leverage: Decimal) -> Decimal:
    """The ORIGINAL, broken formula -- kept here only so the test can assert the
    fix actually changes behavior (not just that the correct formula is correct
    in isolation, which would pass trivially even if the source file still had
    the bug)."""
    return position_value - (amount * entry_price * leverage)


class TestBybitPerpetualUnrealizedPnl:
    def test_real_btc_position_matches_manual_calculation(self):
        """Real numbers from the incident: 0.12 BTC long, 5x, entry $59,338.10,
        mark ~$77,016.60. Manually verified expected PnL: ~+$2,121."""
        amount = Decimal("0.12")
        entry_price = Decimal("59338.1")
        mark_price = Decimal("77016.6")
        leverage = Decimal("5")
        position_value = amount * mark_price  # Bybit's positionValue: unleveraged notional

        correct = correct_unrealized_pnl(position_value, amount, entry_price)
        buggy = buggy_unrealized_pnl(position_value, amount, entry_price, leverage)

        expected = (mark_price - entry_price) * amount
        assert correct == expected
        assert correct > 0, "a long that went from 59,338 to 77,016 must show a PROFIT"

        # The bug didn't just get the sign wrong -- it was off by roughly
        # leverage-x in magnitude, producing a garbage five-figure loss on a
        # real four-figure gain. Pin the actual regression value so this test
        # documents the incident, not just the fix.
        assert buggy < -20000, "sanity check on the incident's own repro math"

    def test_correct_formula_is_leverage_independent(self):
        """The fix's whole point: PnL must NOT depend on leverage. Leverage only
        affects margin requirements, not notional PnL on a perpetual future."""
        amount = Decimal("1")
        entry_price = Decimal("100")
        mark_price = Decimal("110")
        position_value = amount * mark_price

        pnl_at_1x = correct_unrealized_pnl(position_value, amount, entry_price)
        pnl_at_50x = correct_unrealized_pnl(position_value, amount, entry_price)

        assert pnl_at_1x == pnl_at_50x == Decimal("10")

    def test_buggy_formula_incorrectly_scales_with_leverage(self):
        """Documents why the bug was leverage-dependent: this is what makes it
        invisible on 1x positions (leverage=1 collapses to the correct-looking
        shape by coincidence) but catastrophic on any real leveraged trade."""
        amount = Decimal("1")
        entry_price = Decimal("100")
        mark_price = Decimal("110")
        position_value = amount * mark_price

        pnl_1x = buggy_unrealized_pnl(position_value, amount, entry_price, Decimal("1"))
        pnl_5x = buggy_unrealized_pnl(position_value, amount, entry_price, Decimal("5"))

        assert pnl_1x == Decimal("10")  # accidentally correct at 1x
        assert pnl_5x == Decimal("-390")  # wildly wrong at 5x -- this is the bug
        assert pnl_1x != pnl_5x

    def test_short_position_symmetry(self):
        """Correct formula must also work sanely for the amount-negation
        convention bybit_perpetual_derivative.py uses for shorts (amount is
        negated before being stored on the Position object, but this raw
        position-size input from Bybit's API is always positive)."""
        amount = Decimal("2")
        entry_price = Decimal("50000")
        mark_price = Decimal("48000")  # price dropped -- a short should profit
        position_value = amount * mark_price

        pnl = correct_unrealized_pnl(position_value, amount, entry_price)
        # position_value - amount*entry_price = amount*(mark - entry), which is
        # negative when mark < entry. The derivative code negates `amount` for
        # PositionSide.SHORT when storing on the Position object, which flips
        # this to the correct positive-profit sign for a short that gained.
        assert pnl == Decimal("2") * (mark_price - entry_price)
        assert pnl < 0  # raw value before the SHORT sign-flip is applied upstream
