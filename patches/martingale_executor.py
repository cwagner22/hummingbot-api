"""
MartingaleDCAExecutor — a thin subclass of the stock DCAExecutor.

DEPLOYMENT NOTE
---------------
This file lives in patches/ and is COPY'd into the Docker image at build time
(see Dockerfile). The image installs stock hummingbot from PyPI (environment.yml),
then overwrites just this file:

    COPY patches/martingale_executor.py \
         /opt/conda/.../hummingbot/strategy_v2/executors/dca_executor/martingale_executor.py

The hummingbot fork at /home/openclaw/projects/hummingbot is NOT used by the
image — patches/ is the canonical source for this file. Edit here, rebuild image.


Why this exists
---------------
The stock DCAExecutor only closes a position at market once `net_pnl_pct`
crosses `take_profit` (see control_take_profit). For a repeating martingale
bot on Hyperliquid we want:

  1. A *standing* maker TP limit order resting on the book as soon as the
     position opens (and re-priced whenever a safety order moves the average
     entry), so the exit fills as a maker rather than a taker market order.
  2. Correct TP order type per side on Hyperliquid:
        LONG  close = SELL above entry -> LIMIT_MAKER (ALO) rests fine.
        SHORT close = BUY below entry  -> LIMIT (GTC); ALO/post-only is
        rejected on a buy below market on HL.
  3. Budget validation that only checks the *base* order for perpetuals.
     Subsequent SO levels reuse margin freed by the existing position, so
     pre-validating all 8 levels against the wallet causes false
     INSUFFICIENT_BALANCE on a unified/cross-margin account.

Everything else (ladder placement, stop loss, trailing stop, shutdown, retry
accounting, custom_info) is inherited unchanged from DCAExecutor.

This file is COPY'd into the image as a *new* module — it does NOT overwrite
the stock dca_executor.py. It is registered under the "martingale_executor"
key in services/executor_service.py.
"""

import asyncio
import logging
import math
from decimal import Decimal
from typing import Any, Dict, List, Optional

from hummingbot.connector.connector_base import ConnectorBase
from hummingbot.core.data_type.common import OrderType, PositionAction, TradeType
from hummingbot.core.data_type.in_flight_order import InFlightOrder
from hummingbot.core.data_type.order_candidate import OrderCandidate, PerpetualOrderCandidate
from hummingbot.core.event.events import OrderFilledEvent
from hummingbot.logger import HummingbotLogger
from hummingbot.strategy_v2.executors.dca_executor.dca_executor import DCAExecutor
from hummingbot.strategy_v2.executors.dca_executor.data_types import DCAExecutorConfig, DCAMode
# Config lives in its own module so ExecutorInfo's union can import it without
# a circular import (see martingale_data_types.py). Re-exported here so
# `from ...martingale_executor import MartingaleDCAExecutorConfig` keeps working.
from hummingbot.strategy_v2.executors.dca_executor.martingale_data_types import (  # noqa: F401
    MartingaleDCAExecutorConfig,
)
from hummingbot.strategy_v2.models.base import RunnableStatus
from hummingbot.strategy_v2.models.executors import CloseType, TrackedOrder


class MartingaleDCAExecutor(DCAExecutor):
    """DCAExecutor with a standing, side-aware, re-pricing take-profit limit order."""

    _logger: Optional[HummingbotLogger] = None

    @classmethod
    def logger(cls) -> HummingbotLogger:
        if cls._logger is None:
            cls._logger = logging.getLogger(__name__)
        return cls._logger

    # ── budget: base-order-only for perpetuals ────────────────────────────────

    async def validate_sufficient_balance(self):
        """Validate only the base order margin on perpetuals.

        SO levels draw on margin freed by the open position and are validated
        lazily at placement time by the connector. Pre-checking every level
        against the wallet produces false INSUFFICIENT_BALANCE on a unified
        margin account that already holds a position.
        """
        is_maker = self.config.mode == DCAMode.MAKER
        if self.is_perpetual_connector(self.config.connector_name):
            connector = self.connectors[self.config.connector_name]
            # Use total account value (not withdrawable) for unified/cross-margin accounts.
            # withdrawable approaches zero when other positions consume margin, causing false
            # INSUFFICIENT_BALANCE even when the account has thousands in value.
            total = connector._account_balances.get("USD", Decimal("0"))
            available = connector._account_available_balances.get("USD", Decimal("0"))
            # Use whichever is higher — on unified accounts total reflects real equity
            effective = max(total, available)
            required = self.config.amounts_quote[0] / Decimal(str(self.config.leverage))
            self.logger().warning(
                f"[validate_sufficient_balance] side={self.config.side} "
                f"required={required:.2f} total={total:.2f} available={available:.2f} effective={effective:.2f}"
            )
            if effective < required:
                self.close_execution_by(CloseType.INSUFFICIENT_BALANCE)
                self.logger().error(f"Not enough budget to create base DCA order. effective={effective:.2f} required={required:.2f}")
            return
        # Spot: every level that is really sent is checked against the wallet (a SELL ladder needs its coins, a BUY
        # ladder its quote). A virtual base is never sent, so it is not checked: its coins are not in the wallet (with
        # the watcher's base_usdt they were sold and are held as USDT), and demanding them refused every deploy.
        if not self._virtual_base:
            await super().validate_sufficient_balance()
            return
        order_candidates = []
        for amount_quote, price in list(zip(self.config.amounts_quote, self.config.prices))[1:]:
            order_candidates.append(OrderCandidate(
                trading_pair=self.config.trading_pair, is_maker=is_maker, order_type=self.open_order_type,
                order_side=self.config.side, amount=amount_quote / price, price=price))
        adjusted = self.adjust_order_candidates(self.config.connector_name, order_candidates)
        if any(c.amount == Decimal("0") for c in adjusted):
            self.close_execution_by(CloseType.INSUFFICIENT_BALANCE)
            self.logger().error("Not enough budget to create DCA (safety orders, virtual base excluded).")

    # ── virtual base order (opt-in) ────────────────────────────────────────────
    #
    # config.level_id == "virtual_base" on a SELL ladder: level 0 (the base order) is never sent to the exchange. It is
    # booked as if it had been sold at prices[0] for amounts_quote[0], and the coins simply stay in the wallet. Selling
    # the base and buying it back is, for exposure, the same as holding it; skipping both only saves the round-trip fee,
    # and lets the booked base size grow (reinvest) without owning more coins.
    #
    #   - the average entry (and so the take-profit price) blends the booked base with the real safety-order fills;
    #   - only the REAL coins are ever bought back: the standing TP, the shutdown check and the exchange sizes all use
    #     open_filled_amount, which stays real;
    #   - P&L = real safety-order P&L + the base's booked P&L (prices[0] - close price) x base coins;
    #   - with no safety order filled there is nothing real to buy back: the cycle closes as TAKE_PROFIT as soon as the
    #     market is at the TP price of the booked base, and its P&L is the booked base's alone.
    VIRTUAL_BASE_TAG = "virtual_base"
    # "virtual_base_usdt": the base was sold beforehand and its USDT is held (the watcher's base_usdt). The take-profit
    # limit then buys the cycle's PROFIT too, not only the coins the safety orders sold: it is sized so that after it
    # fills the USDT left is exactly the base at the take-profit price. With no safety order filled it still rests, at
    # the booked base's take-profit price, for the base's profit. The cycle ends only when that limit has filled.
    VB_USDT_TAG = "virtual_base_usdt"

    @property
    def _virtual_base(self) -> bool:
        return (getattr(self.config, "level_id", None) in (self.VIRTUAL_BASE_TAG, self.VB_USDT_TAG)
                and self.config.side == TradeType.SELL and len(self.config.prices) > 1)

    @property
    def _vb_usdt(self) -> bool:
        return self._virtual_base and getattr(self.config, "level_id", None) == self.VB_USDT_TAG

    _vb_tp_target: Optional[Decimal] = None     # coins the take-profit buys in total (base_usdt)
    _vb_tp_unplaceable: bool = False            # base_usdt TP under the exchange minimum: fall back to a booked close
    _vb_tp_started: bool = False
    # fills of take-profit orders that were re-priced (cancelled) part-filled: the stock code forgets an order once it
    # leaves _close_orders, so its coins and the USDT it spent are kept here and the next take-profit is sized around them
    _vb_prior_coins: Decimal = Decimal("0")
    _vb_prior_quote: Decimal = Decimal("0")

    def _real_net_quote(self) -> Decimal:
        """USDT the safety-order sells really brought in, after their fees."""
        return sum([o.average_executed_price * o.executed_amount_base - (o.cum_fees_quote or Decimal("0"))
                    for o in self._open_orders], Decimal("0"))

    def _vb_usdt_target(self, tp_price: Decimal) -> Decimal:
        """Coins the take-profit buys: all the USDT of the booked base and of the real sells, minus the base at the
        take-profit price (which stays as USDT for the next cycle)."""
        return ((self._vb_price * self._vb_amount + self._real_net_quote() - self._vb_prior_quote) / tp_price
                - self._vb_amount)

    def _vb_usdt_done(self) -> bool:
        tgt = self._vb_tp_target
        if tgt is None or tgt <= Decimal("0") or not self._close_orders:
            return False
        rule = self.connectors[self.config.connector_name].trading_rules[self.config.trading_pair]
        return self.close_filled_amount >= tgt - max(rule.min_base_amount_increment, tgt * Decimal("1e-6"))

    @property
    def _vb_price(self) -> Decimal:
        return self.config.prices[0]

    @property
    def _vb_amount(self) -> Decimal:
        return self.config.amounts_quote[0] / self.config.prices[0]

    @property
    def _vb_tp_price(self) -> Decimal:
        return self._vb_price * (Decimal("1") - self.config.take_profit)

    # A booked-only cycle has no close order to take a close price from; without a frozen one its P&L would keep
    # moving with the market after the executor ended. It closes at its take-profit level, like a resting TP would.
    _vb_close_price: Optional[Decimal] = None

    @property
    def close_price(self):
        if self._virtual_base and self._vb_close_price is not None:
            return self._vb_close_price
        return super().close_price

    def _real_open_cost(self) -> Decimal:
        return sum([o.average_executed_price * o.executed_amount_base for o in self._open_orders], Decimal("0"))

    @property
    def current_position_average_price(self) -> Decimal:
        if not self._virtual_base:
            return super().current_position_average_price
        real = self.open_filled_amount
        if real <= Decimal("0"):
            return Decimal("0")
        return (self._vb_price * self._vb_amount + self._real_open_cost()) / (self._vb_amount + real)

    @property
    def open_filled_amount_quote(self) -> Decimal:
        if not self._virtual_base:
            return super().open_filled_amount_quote
        # the whole booked position, base included: what the dashboard and the watcher log call "filled"
        return self._vb_price * self._vb_amount + self._real_open_cost()

    @property
    def trade_pnl_quote(self) -> Decimal:
        if not self._virtual_base:
            return super().trade_pnl_quote
        close = self.close_price
        pnl = (self._vb_price - close) * self._vb_amount
        real = self.open_filled_amount
        if real > Decimal("0"):
            pnl += (self._real_open_cost() / real - close) * real
        return pnl

    def get_net_pnl_pct(self) -> Decimal:
        if not self._virtual_base:
            return super().get_net_pnl_pct()
        cost = self.open_filled_amount_quote
        return self.net_pnl_quote / cost if cost > Decimal("0") else Decimal("0")

    def control_open_order_process(self):
        if not self._virtual_base:
            return super().control_open_order_process()
        next_level = len(self._open_orders) + 1          # level 0 is booked, never placed
        if next_level < self.n_levels:
            close_price = self.get_price(connector_name=self.config.connector_name,
                                         trading_pair=self.config.trading_pair)
            if self._is_within_activation_bounds(self.config.prices[next_level], close_price) and not self.is_expired:
                self.create_dca_order(level=next_level)

    @property
    def all_open_orders_executed(self) -> bool:
        if not self._virtual_base:
            return super().all_open_orders_executed
        return all([order.is_done for order in self._open_orders]) and len(self._open_orders) == self.n_levels - 1

    def _virtual_base_tp_reached(self) -> bool:
        """No real fill yet and the market is at the booked base's take-profit price."""
        if not self._virtual_base or self.open_filled_amount > Decimal("0"):
            return False
        if self._vb_usdt and not self._vb_tp_unplaceable:
            return False                              # the cycle ends when the resting take-profit limit fills
        return self.current_market_price <= self._vb_tp_price

    # ── base order is MARKET, safety orders are LIMIT ──────────────────────────

    def create_dca_order(self, level: int):
        """Place the base order (level 0) at MARKET so it fills immediately on
        deploy; place safety orders (level >= 1) as LIMIT resting on the book.

        Stock create_dca_order uses self.open_order_type (LIMIT in MAKER mode)
        for every level, so the base could sit unfilled if price ran away from
        the entry. We want a guaranteed immediate base fill.
        """
        price = self.config.prices[level]
        amount = self.config.amounts_quote[level] / price
        order_type = OrderType.MARKET if level == 0 else self.open_order_type
        order_id = self.place_order(
            connector_name=self.config.connector_name,
            trading_pair=self.config.trading_pair,
            order_type=order_type,
            side=self.config.side,
            amount=amount,
            price=price,
            position_action=PositionAction.OPEN,
        )
        if order_id:
            self._open_orders.append(TrackedOrder(order_id=order_id))

    # ── standing TP placement on each open-order fill ──────────────────────────

    # A TP must be at least this old before it may be cancelled. HL answers a
    # cancel for an order it has not registered yet with "order not found", the
    # old TP then stays resting and the replacement is lost (LINK 2026-10-22:
    # a burst of ~22 partial SO fills inside 1s re-priced the TP 7 times; four
    # cancels failed, the 31.4 TP survived on a 45.0 position).
    TP_SETTLE_SECONDS = 2.0
    # After a re-price, check the TP is really resting at full size and re-place
    # it if not. Bounded so a venue that keeps refusing is not hammered.
    TP_VERIFY_SECONDS = 6.0
    TP_VERIFY_MAX_RETRIES = 3

    # Spot only: the old take-profit is cancelled first and the new one placed once the exchange confirms
    # the cancel. A spot venue keeps the old order's funds locked until then and refuses the new order
    # (ZIG 2026-12-06: cancel and re-place sent back to back, Bybit refused 9 re-placed take-profits during a
    # fast run of sells; each refusal counted toward max_retries and the executor stopped). Waits at most
    # TP_CANCEL_WAIT_SECONDS, then places anyway (the old behaviour).
    TP_CANCEL_WAIT_SECONDS = 15.0
    TP_CANCEL_POLL_SECONDS = 1.0

    _tp_last_placed_ts: Optional[float] = None
    _tp_refresh_due: Optional[float] = None
    _tp_verify_retries: int = 0
    _tp_cancel_started: Optional[float] = None

    def process_order_filled_event(self, event_tag: int, market: ConnectorBase, event: OrderFilledEvent):
        super().process_order_filled_event(event_tag, market, event)
        # Only refresh the standing TP when an *open* (base/SO) order filled and
        # we are still running with TP configured.
        if (self.status == RunnableStatus.RUNNING
                and self.config.take_profit
                and event.order_id in [o.order_id for o in self._open_orders]):
            self._request_tp_refresh()

    def _now(self) -> Optional[float]:
        return getattr(getattr(self, "_strategy", None), "current_timestamp", None)

    def _request_tp_refresh(self):
        """Re-price the TP now if the last one is old enough to cancel safely,
        otherwise coalesce into a single re-price at last_placed + settle."""
        now = self._now()
        last = self._tp_last_placed_ts
        if now is None or last is None or now - last >= self.TP_SETTLE_SECONDS:
            self._tp_refresh_due = None
            self._place_standing_tp(now)
        else:
            self._tp_refresh_due = last + self.TP_SETTLE_SECONDS

    def _tp_waiting_for_cancel(self, now: Optional[float]) -> bool:
        """Spot: cancel the resting take-profit(s) and report True while the exchange still has one open."""
        if now is None or self.is_perpetual_connector(self.config.connector_name):
            return False
        live = [t for t in self._close_orders if t.order is not None and t.order.is_open]
        if not live:
            self._tp_cancel_started = None
            return False
        if self._tp_cancel_started is None:
            self._tp_cancel_started = now
            for tracked in live:
                self._strategy.cancel(connector_name=self.config.connector_name,
                                      trading_pair=self.config.trading_pair, order_id=tracked.order_id)
            return True
        if now - self._tp_cancel_started < self.TP_CANCEL_WAIT_SECONDS:
            return True
        self.logger().warning(f"take-profit cancel not confirmed after {self.TP_CANCEL_WAIT_SECONDS:.0f}s; "
                              f"placing the new one anyway")
        self._tp_cancel_started = None
        return False

    def _place_standing_tp(self, now: Optional[float]):
        if self._tp_waiting_for_cancel(now):
            self._tp_refresh_due = now + self.TP_CANCEL_POLL_SECONDS
            return
        self._refresh_standing_tp_order()
        if now is not None:
            self._tp_last_placed_ts = now

    def _tp_resting_amount(self) -> Decimal:
        total = Decimal("0")
        for tracked in self._close_orders:
            order = tracked.order
            if order is not None and order.is_open:
                total += order.amount - order.executed_amount_base
        return total

    async def control_task(self):
        await super().control_task()
        if self.status == RunnableStatus.RUNNING and self.config.take_profit:
            if self._vb_usdt and not self._vb_tp_started:
                self._vb_tp_started = True
                self._place_standing_tp(self._now())          # the base's take-profit rests from the start
            self._service_standing_tp()

    def _service_standing_tp(self):
        """Flush a coalesced re-price, then verify the TP is resting at full size."""
        now = self._now()
        if now is None:
            return
        due = self._tp_refresh_due
        if due is not None:
            if now >= due:
                self._tp_refresh_due = None
                self._place_standing_tp(now)
            return
        last = self._tp_last_placed_ts
        if last is None or now - last < self.TP_VERIFY_SECONDS:
            return
        # Synchronous fill accounting only: the REST-polled exchange size can be
        # stale-large right after the TP fills and must never trigger a re-place.
        needed = self.open_filled_amount - self.close_filled_amount
        if self._vb_usdt:
            if self._vb_tp_target is None or self._vb_tp_unplaceable:
                return
            needed = self._vb_tp_target - self.close_filled_amount
        min_order_size = self.connectors[self.config.connector_name].trading_rules[
            self.config.trading_pair].min_order_size
        if needed < min_order_size:
            return
        resting = self._tp_resting_amount()
        if resting >= needed - min_order_size:
            self._tp_verify_retries = 0
            return
        if self._tp_verify_retries >= self.TP_VERIFY_MAX_RETRIES:
            return
        self._tp_verify_retries += 1
        self.logger().warning(
            f"Standing TP not resting at full size (resting={resting} needed={needed}) — "
            f"re-placing (attempt {self._tp_verify_retries}/{self.TP_VERIFY_MAX_RETRIES})")
        self._place_standing_tp(now)

    def _tp_price_and_side(self):
        """Return (tp_price, close_side, order_type) for the current average entry.

        Order type is LIMIT (GTC) for BOTH sides — a TP is a TP; the only thing
        that differs by side is the price direction (sell above entry for a long,
        buy below entry for a short). GTC LIMIT rests as a maker on either side
        and is exchange-agnostic, so the bot behaves identically on any executor.
        """
        avg_price = self.current_position_average_price
        order_type = OrderType.LIMIT
        if self.config.side == TradeType.BUY:
            tp_price = avg_price * (Decimal("1") + self.config.take_profit)
            close_side = TradeType.SELL
        else:
            tp_price = avg_price * (Decimal("1") - self.config.take_profit)
            close_side = TradeType.BUY
        return tp_price, close_side, order_type

    def _refresh_standing_tp_order(self):
        """Cancel any existing standing TP and place a fresh one at the current avg entry.

        Re-pricing is *required*: each filled safety order moves the average
        entry, so the TP target moves with it. This cancels the executor's own
        prior TP (tracked in self._close_orders) before placing the new one, so
        only one TP rests on the book at a time.
        """
        if self._vb_usdt:
            return self._refresh_vb_usdt_tp()
        if not self.config.take_profit or self.open_filled_amount == Decimal("0"):
            return
        avg_price = self.current_position_average_price
        if avg_price == Decimal("0"):
            return

        tp_price, close_side, order_type = self._tp_price_and_side()

        # Cancel this executor's existing standing TP order(s) by id, unconditionally.
        for tracked in list(self._close_orders):
            if tracked.order is None or not getattr(tracked.order, "is_done", False):
                self._strategy.cancel(
                    connector_name=self.config.connector_name,
                    trading_pair=self.config.trading_pair,
                    order_id=tracked.order_id,
                )
            self._close_orders.remove(tracked)

        # Size the TP to the REAL exchange position, not blindly to one source.
        #
        # Two candidate sizes, each wrong in a DIFFERENT scenario:
        #   - open_filled_amount - close_filled_amount: updated SYNCHRONOUSLY by
        #     process_order_filled_event (no lag) but resets to 0 on a fresh
        #     executor object reattaching to an already-open exchange position
        #     (watcher restart) even though the real position is nonzero.
        #   - account_positions[pair]: the true exchange szi, but only refreshed
        #     by the connector's REST status-poll loop (SHORT_POLL_INTERVAL=5s).
        #     A fast sequence of SO fills (multiple fills inside 5s) re-prices
        #     the TP against a STALE, smaller position each time — the exact
        #     mechanism that produced the -1.61 SPCX leftover on bot_2 and the
        #     +0.36 leftover on bot1 (2026-07-23).
        #
        # Since under-closing (not over-closing) is the failure mode we're
        # guarding against, take whichever source reports the LARGER size —
        # each one under-reports only in the scenario the other one covers.
        connector = self.connectors[self.config.connector_name]
        # A spot connector has no positions at all (no `account_positions`): its balance is not a position
        # either (it holds inventory the bot never opened), so the tracked fills are the only size source.
        positions = getattr(connector, "account_positions", None)
        pos = positions.get(self.config.trading_pair) if positions is not None else None
        exchange_amount = abs(pos.amount) if pos is not None else Decimal("0")
        # The exchange size can also be stale-LARGE: right after a cycle's TP
        # fills and the next cycle deploys, account_positions can still hold the
        # closed cycle's size for a few seconds (SKY 2026-10-04: 3,239 from the
        # closed cycle vs 1,193 held, TP placed 2.7x oversized). This executor
        # always starts on a flat position (the watcher refuses to deploy over an
        # open one), so the real position can never exceed what this executor's
        # own entry orders have filled. Cap the exchange size at that. A FILLED
        # entry order counts at its full size even if its fill events were
        # dropped, which is the case the exchange read exists for.
        filled_cap = sum(
            (o.order.amount if o.order is not None and o.order.is_filled else o.executed_amount_base)
            for o in self._open_orders
        )
        exchange_amount = min(exchange_amount, filled_cap)
        tracked_amount = self.open_filled_amount - self.close_filled_amount
        delta_amount = max(exchange_amount, tracked_amount)
        min_order_size = self.connectors[self.config.connector_name].trading_rules[
            self.config.trading_pair].min_order_size
        if delta_amount >= min_order_size:
            order_id = self.place_order(
                connector_name=self.config.connector_name,
                trading_pair=self.config.trading_pair,
                order_type=order_type,
                amount=delta_amount,
                price=tp_price,
                side=close_side,
                position_action=PositionAction.CLOSE,
            )
            if order_id:
                self._close_orders.append(TrackedOrder(order_id=order_id))
                self.logger().info(
                    f"Standing TP placed: {close_side.name} {delta_amount} @ {tp_price:.4f} "
                    f"(avg_entry={avg_price:.4f}, tp={self.config.take_profit:.2%}, type={order_type.name})"
                )

    def _refresh_vb_usdt_tp(self):
        """base_usdt: (re)place the one take-profit limit, sized to buy the cycle's whole profit in coins."""
        if not self.config.take_profit:
            return
        if self.open_filled_amount > Decimal("0"):
            tp_price, close_side, order_type = self._tp_price_and_side()
        else:
            tp_price, close_side, order_type = self._vb_tp_price, TradeType.BUY, OrderType.LIMIT
        for tracked in list(self._close_orders):
            if tracked.order is None or not getattr(tracked.order, "is_done", False):
                self._strategy.cancel(connector_name=self.config.connector_name,
                                      trading_pair=self.config.trading_pair, order_id=tracked.order_id)
            done = tracked.executed_amount_base or Decimal("0")
            if done > Decimal("0"):
                self._vb_prior_coins += done
                self._vb_prior_quote += done * tracked.average_executed_price
                self.logger().info(f"base_usdt: re-priced take-profit had bought {done} coins; kept in the count")
            self._close_orders.remove(tracked)
        target = self._vb_usdt_target(tp_price)
        amount = target - self.close_filled_amount
        rule = self.connectors[self.config.connector_name].trading_rules[self.config.trading_pair]
        min_value = max(rule.min_notional_size or Decimal("0"), getattr(rule, "min_order_value", None) or Decimal("0"))
        if amount < rule.min_order_size or amount * tp_price < min_value:
            # too small to be an order: the booked close takes over and the profit stays in the base's USDT
            self._vb_tp_unplaceable = True
            self._vb_tp_target = None
            self.logger().warning(f"base_usdt take-profit {amount} @ {tp_price} is under the exchange minimum: "
                                  f"booked close, the profit stays in the base")
            return
        self._vb_tp_unplaceable = False
        self._vb_tp_target = target
        order_id = self.place_order(connector_name=self.config.connector_name, trading_pair=self.config.trading_pair,
                                    order_type=order_type, amount=amount, price=tp_price, side=close_side,
                                    position_action=PositionAction.CLOSE)
        if order_id:
            self._close_orders.append(TrackedOrder(order_id=order_id))
            self.logger().info(f"Standing TP (base_usdt) placed: BUY {amount} @ {tp_price:.6f} "
                               f"(target {target} coins: real sold {self.open_filled_amount} + profit)")

    # ── take profit: rely on the standing order, don't market-close ────────────

    def _spot_standing_tp_filled(self) -> bool:
        """True on a spot connector once the standing take-profit has closed everything that was opened."""
        if self.is_perpetual_connector(self.config.connector_name):
            return False
        if self._vb_usdt:
            return self._vb_usdt_done()
        if not self._close_orders or self.open_filled_amount <= Decimal("0"):
            return False
        return math.isclose(self.open_filled_amount, self.close_filled_amount, rel_tol=1e-9)

    def control_take_profit(self):
        """When pnl crosses TP, the standing limit is already on the book.

        If a standing TP limit is live, just transition to SHUTTING_DOWN and let
        it fill as a maker. Only fall back to the stock market-close path if no
        standing TP order exists (e.g. amount was below min_order_size).
        """
        if not self.config.take_profit:
            return
        if self._virtual_base_tp_reached():
            self._vb_close_price = self._vb_tp_price
            self.close_type = CloseType.TAKE_PROFIT
            self.cancel_open_orders()
            self._status = RunnableStatus.SHUTTING_DOWN
            self.close_timestamp = self._strategy.current_timestamp
            return
        if self._spot_standing_tp_filled():
            # Spot: the stock trigger below needs the MARKET price to run past the take-profit level by the
            # round-trip fees (0.2% on Bybit spot). A standing TP that fills exactly at its level and is followed
            # by a bounce never gets there, and the executor would sit RUNNING with a flat position and a
            # leftover safety-order ladder. The TP having filled in full IS the take-profit.
            self.close_type = CloseType.TAKE_PROFIT
            self.cancel_open_orders()
            self._status = RunnableStatus.SHUTTING_DOWN
            self.close_timestamp = self._strategy.current_timestamp
            return
        if self._vb_usdt and not self._vb_tp_unplaceable:
            # only the resting take-profit filling ends a base_usdt cycle. The market-price trigger below would end it
            # on a price read (stale or a wick) and cancel the safety orders while the take-profit is still unfilled.
            return
        if self.net_pnl_pct > self.config.take_profit:
            self.close_type = CloseType.TAKE_PROFIT
            # A standing TP exists if we have ANY tracked close order — whether it
            # is still resting (is_open) OR currently filling/filled. Do NOT market
            # close just because is_open flipped False as the limit fills: that
            # dumps the position as a taker at market (the 170.57 market close bug)
            # instead of letting the resting maker limit at tp_price complete.
            has_tp = len(self._close_orders) > 0
            if has_tp:
                # Cancel only the OPEN entry (SO) orders, keep the TP limit resting,
                # then let control_shutdown_process reconcile until fully closed.
                self.cancel_open_orders()
                self._status = RunnableStatus.SHUTTING_DOWN
                self.close_timestamp = self._strategy.current_timestamp
            else:
                # No TP order was ever placed (e.g. below min_order_size) —
                # only then fall back to the stock market close.
                self.place_close_order_and_cancel_open_orders()

    # ── shutdown reconciliation: NEVER fall back to stock market-close ─────────

    async def control_shutdown_process(self):
        """Override the stock shutdown loop entirely.

        BUG THIS FIXES (found 2026-07-24, after the -1.61/+0.36 SPCX leftover
        incident on 2026-07-23): the stock DCAExecutor.control_shutdown_process
        assumes the close order is a single one-shot MARKET order. Our standing
        TP is a re-priced LIMIT order that gets cancelled + replaced repeatedly
        during RUNNING via _refresh_standing_tp_order. A stale/delayed websocket
        update for an already-replaced TP order id can satisfy the stock
        heuristic:

            if order.order.is_done and order.executed_amount_base == 0:
                # "might be an error" -> cancel it, drop from _close_orders

        even though nothing is actually wrong — it's just a routine cancel-for-
        reprice, not a real failure. Once _close_orders empties out this way,
        the STOCK code falls into:

            else:
                self.place_close_order_and_cancel_open_orders()

        — a MARKET close sized from open_filled_amount (the exact math from
        the ORIGINAL undersized-close bug, since fixed in _refresh_standing_tp_
        order but NOT in this stock fallback), which also cancels the whole
        safety-order ladder and can terminate the cycle on a wrong size. This
        produced 4 executor redeploys in ~40 seconds on 2026-07-23 and left
        both bots with growing, mismatched residual positions.

        Fix: never invoke that stock fallback. If we ever have zero tracked
        close orders while shutting down (whether because none was ever placed,
        or one just got stale-dropped), re-place a correctly-sized standing TP
        via our OWN _refresh_standing_tp_order (which sizes from
        max(exchange_position, tracked_fills) — the already-fixed math). Only
        actually terminate the cycle once close_filled_amount provably matches
        open_filled_amount — the same exit condition the stock code uses, just
        without the dangerous branch that gets there via the wrong path.
        """
        if self._vb_usdt and not self._vb_tp_unplaceable:
            if self._vb_usdt_done():
                self.close_execution_by(self.close_type)
                return
        elif math.isclose(self.open_filled_amount, self.close_filled_amount):
            self.close_execution_by(self.close_type)
            return

        if self._close_orders:
            connector = self.connectors[self.config.connector_name]
            await connector._update_orders_with_error_handler(
                orders=[order.order for order in self._close_orders if order.order],
                error_handler=connector._handle_update_error_for_active_order,
            )
            for order in list(self._close_orders):
                self.update_tracked_orders_with_order_id(order.order_id)
                if order.order and order.order.is_done and order.executed_amount_base == Decimal("0"):
                    self.logger().warning(
                        f"Standing TP order {order.order_id} reports done with zero "
                        f"fill (stale update for an already cancel/replaced order, "
                        f"not a real failure) — dropping from tracking, will re-place "
                        f"via _refresh_standing_tp_order instead of a market close."
                    )
                    self._close_orders.remove(order)
                    self._failed_orders.append(order)

        # No tracked close order right now (either never placed one, e.g. TP
        # amount was below min_order_size, or just dropped a stale one above).
        # Re-place a correctly-sized standing TP instead of the stock
        # place_close_order_and_cancel_open_orders() market-close fallback.
        if not self._close_orders:
            self._refresh_standing_tp_order()

        await asyncio.sleep(5.0)

    # ── persistence across a hummingbot-api restart ─────────────────────────────
    #
    # Executors live only in the API process's memory; any restart (deliberate or
    # not) used to wipe every one of them, leaving the watcher's degraded fallback
    # (reattach_orphan / HALT on orphaned spot orders) as the only recovery path.
    # These two methods are the executor's half of the fix: ExecutorService calls
    # get_persistable_state() once per control-loop tick and stores the result
    # verbatim (executors.live_state); on the next startup it resolves every order
    # id back to a real InFlightOrder (venue- or ledger-verified — see
    # ExecutorService._resolve_restored_order, never guessed here) and calls
    # restore_from_persisted_state() on a freshly constructed instance before
    # start()ing it. Deliberately generic: nothing here is specific to perp vs
    # spot, to any one coin, or to a particular virtual-base mode — every field
    # below is read from self.config / self._* attributes that already exist for
    # every martingale_executor, on every connector, in every mode.

    @staticmethod
    def _order_json(tracked: TrackedOrder) -> Optional[Dict[str, Any]]:
        # An order that never reached the exchange (refused at submit) can come back from a restore without a usable
        # trading pair; its to_json() raises and must not stop the whole executor from being saved (2026-12-06:
        # two refused take-profits made every save fail after a restart).
        if tracked.order is None:
            return None
        try:
            return tracked.order.to_json()
        except Exception:
            return None

    @staticmethod
    def _tracked_order_to_dict(tracked: TrackedOrder) -> Dict[str, Any]:
        return {
            "order_id": tracked.order_id,
            # Full InFlightOrder fidelity (fees, fills, exchange_order_id) — the
            # restore-time fallback of last resort if neither the connector nor
            # the order ledger still knows about this order (see
            # ExecutorService._resolve_restored_order). Never used to resurrect
            # an order as still-open; only accepted there if already terminal.
            "order_json": MartingaleDCAExecutor._order_json(tracked),
        }

    def get_persistable_state(self) -> Dict[str, Any]:
        """Everything needed to resume this executor's own cycle after a restart.

        Returned as JSON-safe primitives only (Decimals/enums as str/name) —
        ExecutorService stores this verbatim and hands it back unchanged on restore.
        """
        return {
            "schema_version": 1,
            "status": self.status.name,
            "close_type": self.close_type.name if self.close_type else None,
            "close_timestamp": self.close_timestamp,
            "current_retries": self._current_retries,
            "trailing_stop_trigger_pct": (
                str(self._trailing_stop_trigger_pct) if self._trailing_stop_trigger_pct is not None else None
            ),
            "total_executed_amount_backup": str(self._total_executed_amount_backup),
            "held_position_orders": self._held_position_orders,
            "open_orders": [self._tracked_order_to_dict(o) for o in self._open_orders],
            "close_orders": [self._tracked_order_to_dict(o) for o in self._close_orders],
            "failed_orders": [self._tracked_order_to_dict(o) for o in self._failed_orders],
            # standing-TP service bookkeeping (re-derived at restore, see restore_from_persisted_state)
            "tp_verify_retries": self._tp_verify_retries,
            # virtual_base / virtual_base_usdt bookkeeping
            "vb_tp_target": str(self._vb_tp_target) if self._vb_tp_target is not None else None,
            "vb_tp_unplaceable": self._vb_tp_unplaceable,
            "vb_tp_started": self._vb_tp_started,
            "vb_prior_coins": str(self._vb_prior_coins),
            "vb_prior_quote": str(self._vb_prior_quote),
            "vb_close_price": str(self._vb_close_price) if self._vb_close_price is not None else None,
        }

    def restore_from_persisted_state(self, state: Dict[str, Any], resolved_orders: Dict[str, InFlightOrder]) -> None:
        """Populate a freshly constructed instance from a persisted snapshot.

        Called by ExecutorService BEFORE start(): resolved_orders maps order_id ->
        an already-verified InFlightOrder (live from the connector's order tracker,
        rebuilt from this API's own order ledger, or — only if already terminal —
        from this executor's own last snapshot). An order_id with no entry here
        means ExecutorService could not confirm its fate at all; by contract it
        never calls this method in that case (the whole executor is left
        unrestored instead), so every tracked order below is guaranteed to have
        at least a client_order_id even in the rare case its InFlightOrder is None.
        """
        def _rebuild(entries: Optional[List[Dict[str, Any]]]) -> List[TrackedOrder]:
            rebuilt = []
            for entry in entries or []:
                order_id = entry.get("order_id")
                if not order_id:
                    continue
                tracked = TrackedOrder(order_id=order_id)
                tracked.order = resolved_orders.get(order_id)
                rebuilt.append(tracked)
            return rebuilt

        self._open_orders = _rebuild(state.get("open_orders"))
        self._close_orders = _rebuild(state.get("close_orders"))
        self._failed_orders = _rebuild(state.get("failed_orders"))
        self._held_position_orders = list(state.get("held_position_orders") or [])

        self._current_retries = int(state.get("current_retries") or 0)
        tsp = state.get("trailing_stop_trigger_pct")
        self._trailing_stop_trigger_pct = Decimal(tsp) if tsp is not None else None
        self._total_executed_amount_backup = Decimal(str(state.get("total_executed_amount_backup") or "0"))

        close_type_name = state.get("close_type")
        self.close_type = CloseType[close_type_name] if close_type_name else None
        self.close_timestamp = state.get("close_timestamp")
        status_name = state.get("status") or "RUNNING"
        self._status = (
            RunnableStatus[status_name] if status_name in RunnableStatus.__members__ else RunnableStatus.RUNNING
        )

        # Standing-TP bookkeeping: NEVER trust the persisted timestamp as "recent" —
        # it necessarily predates the restart, and the venue may have moved or a
        # fill may have landed while the API was down. Backdating it past
        # TP_SETTLE_SECONDS/TP_VERIFY_SECONDS makes the very first control_task
        # tick run _service_standing_tp()'s verify branch immediately: it re-prices
        # only if the resting TP (now venue/ledger-verified via resolved_orders) is
        # short, and is a no-op — no cancel, no new order — if it is already right,
        # which is what makes "continue without duplicating orders" hold even when
        # nothing actually changed while the API was down.
        self._tp_last_placed_ts = (self._now() or 0.0) - (self.TP_SETTLE_SECONDS + self.TP_VERIFY_SECONDS + 1.0)
        self._tp_refresh_due = None
        self._tp_verify_retries = int(state.get("tp_verify_retries") or 0)

        vb_target = state.get("vb_tp_target")
        self._vb_tp_target = Decimal(vb_target) if vb_target is not None else None
        self._vb_tp_unplaceable = bool(state.get("vb_tp_unplaceable", False))
        self._vb_tp_started = bool(state.get("vb_tp_started", False))
        self._vb_prior_coins = Decimal(str(state.get("vb_prior_coins") or "0"))
        self._vb_prior_quote = Decimal(str(state.get("vb_prior_quote") or "0"))
        vb_close = state.get("vb_close_price")
        self._vb_close_price = Decimal(vb_close) if vb_close is not None else None


