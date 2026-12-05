import hashlib
import json
import logging
import math
import time
from datetime import datetime
from decimal import Decimal
from typing import Dict, Optional, Tuple

from fastapi import APIRouter, Depends, Header, HTTPException
from hummingbot.core.data_type.common import OrderType, PositionAction, PositionMode, TradeType
from pydantic import BaseModel
from starlette import status
from starlette.responses import JSONResponse

from database import AsyncDatabaseManager
from database.repositories import IdempotencyRepository
from deps import get_accounts_service, get_connector_service, get_database_manager, get_trading_history_service
from models import (
    ActiveOrderFilterRequest,
    FundingPaymentFilterRequest,
    OrderFilterRequest,
    PaginatedResponse,
    PositionFilterRequest,
    TradeFilterRequest,
    TradeRequest,
    TradeResponse,
)
from models.accounts import LeverageRequest, PositionModeRequest
from models.pagination import paginate_by_cursor
from services.accounts_service import AccountsService
from services.trading_history_service import TradingHistoryService
from services.unified_connector_service import UnifiedConnectorService

# Create module-specific logger
logger = logging.getLogger(__name__)

router = APIRouter(tags=["Trading"], prefix="/trading")

# The route name a claim is stored under (database/models.py:RequestIdempotency.route). Just a
# label for the row; nothing parses it back.
_IDEMPOTENCY_ROUTE = "POST /trading/orders"
# Not a promise the placement finishes by then -- just a sane backoff for a client that gets a
# 409 because this key's original request is still in flight.
_IDEMPOTENCY_RETRY_AFTER_SECONDS = "5"


def _idempotency_request_hash(trade_request: TradeRequest) -> str:
    """A hash over the exact request body, so a key reused for a different request is caught.

    `model_dump(mode="json")` enumerates a TradeRequest's fixed field set in a fixed order, so
    two calls with identical field values always hash the same.
    """
    canonical = json.dumps(trade_request.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


async def _place_trade(trade_request: TradeRequest, accounts_service: AccountsService) -> TradeResponse:
    """The pure placement call: the connector call plus its response shape, no idempotency concern."""
    try:
        # Convert string names to enum instances
        trade_type_enum = TradeType[trade_request.trade_type]
        order_type_enum = OrderType[trade_request.order_type]
        position_action_enum = PositionAction[trade_request.position_action]

        order_id = await accounts_service.place_trade(
            account_name=trade_request.account_name,
            connector_name=trade_request.connector_name,
            trading_pair=trade_request.trading_pair,
            trade_type=trade_type_enum,
            amount=trade_request.amount,
            order_type=order_type_enum,
            price=trade_request.price,
            position_action=position_action_enum,
            trigger=trade_request.trigger,
        )

        return TradeResponse(
            order_id=order_id,
            account_name=trade_request.account_name,
            connector_name=trade_request.connector_name,
            trading_pair=trade_request.trading_pair,
            trade_type=trade_request.trade_type,
            amount=trade_request.amount,
            order_type=trade_request.order_type,
            price=trade_request.price,
            status="submitted",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error placing trade: {str(e)}")


# Trade Execution
@router.post("/orders", response_model=TradeResponse, status_code=status.HTTP_201_CREATED)
async def place_trade(
    trade_request: TradeRequest,
    accounts_service: AccountsService = Depends(get_accounts_service),
    db_manager: AsyncDatabaseManager = Depends(get_database_manager),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
):
    """
    Place a buy or sell order using a specific account and connector.

    Pass an `Idempotency-Key` header to make a retried request safe: a repeat with the same key
    and the same body replays the original response (with an `Idempotency-Replayed: true`
    response header) instead of placing a second order. The header is optional -- without it,
    this route behaves exactly as if it did not exist.

    Args:
        trade_request: Trading request with account, connector, trading pair, type, amount, etc.
        accounts_service: Injected accounts service
        db_manager: Injected database manager, used only when an Idempotency-Key is given
        idempotency_key: Optional `Idempotency-Key` request header

    Returns:
        TradeResponse with order ID and trading details

    Raises:
        HTTPException: 400 for invalid parameters, 404 for account/connector not found, 409 if
            this key's original request is still being placed, 422 if this key was already used
            for a different request body, 500 for trade execution errors
    """
    if idempotency_key is None:
        return await _place_trade(trade_request, accounts_service)

    request_hash = _idempotency_request_hash(trade_request)
    async with db_manager.get_session_context() as session:
        owned, existing = await IdempotencyRepository(session).claim(
            idempotency_key, _IDEMPOTENCY_ROUTE, request_hash
        )

    if not owned:
        if existing.request_hash != request_hash:
            raise HTTPException(
                status_code=422,
                detail="Idempotency-Key was already used for a request with a different body",
            )
        if existing.state == "IN_FLIGHT":
            raise HTTPException(
                status_code=409,
                detail="A request with this Idempotency-Key is still being placed; retry",
                headers={"Retry-After": _IDEMPOTENCY_RETRY_AFTER_SECONDS},
            )
        # COMPLETED or FAILED: replay the stored response verbatim rather than placing again.
        return JSONResponse(
            content=json.loads(existing.response_body),
            status_code=existing.response_status,
            headers={"Idempotency-Replayed": "true"},
        )

    try:
        trade_response = await _place_trade(trade_request, accounts_service)
    except HTTPException as exc:
        async with db_manager.get_session_context() as session:
            await IdempotencyRepository(session).fail(
                idempotency_key, exc.status_code, json.dumps({"detail": exc.detail})
            )
        raise

    # Stored and returned from the same serialized text, so a later replay of this exact
    # response is byte-identical to this one.
    success_body = trade_response.model_dump_json()
    async with db_manager.get_session_context() as session:
        await IdempotencyRepository(session).complete(idempotency_key, status.HTTP_201_CREATED, success_body)
    return JSONResponse(content=json.loads(success_body), status_code=status.HTTP_201_CREATED)


@router.post("/{account_name}/{connector_name}/orders/{client_order_id}/cancel")
async def cancel_order(
    account_name: str,
    connector_name: str,
    client_order_id: str,
    accounts_service: AccountsService = Depends(get_accounts_service),
):
    """
    Cancel a specific order by its client order ID.

    Args:
        account_name: Name of the account
        connector_name: Name of the connector
        client_order_id: Client order ID to cancel
        trading_pair: Trading pair for the order
        accounts_service: Injected accounts service

    Returns:
        Success message with cancelled order ID

    Raises:
        HTTPException: 404 if account/connector not found, 500 for cancellation errors
    """
    try:
        cancelled_order_id = await accounts_service.cancel_order(
            account_name=account_name, connector_name=connector_name, client_order_id=client_order_id
        )
        return {"message": f"Order cancellation initiated for {cancelled_order_id}"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error cancelling order: {str(e)}")


@router.post("/positions", response_model=PaginatedResponse)
async def get_positions(
    filter_request: PositionFilterRequest,
    accounts_service: AccountsService = Depends(get_accounts_service),
    connector_service: UnifiedConnectorService = Depends(get_connector_service)
):
    """
    Get current positions across all or filtered perpetual connectors.

    This endpoint fetches real-time position data directly from the connectors,
    including unrealized PnL, leverage, funding fees, and margin information.

    Args:
        filter_request: JSON payload with filtering criteria

    Returns:
        Paginated response with position data and pagination metadata

    Raises:
        HTTPException: 500 if there's an error fetching positions
    """
    try:
        all_positions = []
        all_connectors = connector_service.get_all_trading_connectors()

        # BUG FIX (2026-07-27): when filter_request.account_names/connector_names are
        # explicitly given, this used to only check the PASSIVE get_all_trading_connectors()
        # cache. Right after an hummingbot-api restart, a requested account's connector may
        # not be in that cache yet (it's populated lazily, on first actual use) — so the loop
        # below would silently skip it and return an empty position list for an account it
        # never even queried, with no error surfaced anywhere. This produced a real incident:
        # trading-bot-watcher's orphan-position safety check (which explicitly requests one
        # account+connector) got an empty result right after a restart, believed no position
        # existed, and deployed a fresh executor on top of a real 0.82 SPCX leftover position.
        #
        # Fix: when the caller explicitly names accounts/connectors, force-create those
        # connectors (get_account_positions() already does this via get_trading_connector()
        # internally for ad-hoc/single lookups) instead of only trusting the passive cache.
        # This makes explicit filtered lookups reliable immediately after a restart, which is
        # exactly when an orphan-position check is most likely to matter.
        if filter_request.account_names and filter_request.connector_names:
            accounts_to_check = filter_request.account_names
            # A FAILED fetch must never be served as an empty result.
            #
            # WHY (2026-09-09 incident): Hyperliquid rate-limits (HTTP 429) and
            # this handler caught it, logged a warning nobody reads, and returned
            # HTTP 200 with an EMPTY LIST. "The exchange refused to answer" and
            # "this account has no positions" became indistinguishable to every
            # caller. Measured at ~25% of reads. Downstream, hb-trading's exit
            # monitor read that as a confirmed-flat position and skipped its
            # tick; the only thing that stopped it archiving a live position and
            # abandoning its stop was an unrelated guard.
            #
            # The lines above already document the same class of bug biting the
            # orphan-position check, which deployed an executor on top of a real
            # 0.82 SPCX position. Same root cause: silence dressed as data.
            #
            # An explicitly-filtered request is a question about a SPECIFIC
            # account+connector, so a partial answer is a wrong answer. Fail loudly.
            failures: list[str] = []
            for account_name in accounts_to_check:
                for connector_name in filter_request.connector_names:
                    if "_perpetual" not in connector_name:
                        continue
                    try:
                        positions = await accounts_service.get_account_positions(account_name, connector_name)
                        for position in positions:
                            position["_cursor_id"] = f"{account_name}:{connector_name}:{position.get('trading_pair', '')}"
                        all_positions.extend(positions)
                    except Exception as e:
                        logger.error(
                            f"Failed to get positions for {account_name}/{connector_name}: {e}",
                            exc_info=True,
                        )
                        failures.append(f"{account_name}/{connector_name}: {e}")
            if failures:
                # 503, not 500: this is a transient upstream condition (rate
                # limit / venue unreachable) and the caller should retry rather
                # than treat it as a permanent server fault.
                raise HTTPException(
                    status_code=503,
                    detail={
                        "error": "position_read_failed",
                        "message": (
                            "One or more position reads failed. Returning an error "
                            "instead of a partial list, because an empty result is "
                            "indistinguishable from 'no open positions' and has "
                            "caused live-money incidents."
                        ),
                        "failures": failures,
                        "partial_count": len(all_positions),
                    },
                )
            return paginate_by_cursor(all_positions, filter_request.cursor, filter_request.limit)

        # Filter accounts
        accounts_to_check = filter_request.account_names if filter_request.account_names else list(all_connectors.keys())

        for account_name in accounts_to_check:
            if account_name in all_connectors:
                # Filter connectors
                connectors_to_check = (
                    filter_request.connector_names
                    if filter_request.connector_names
                    else list(all_connectors[account_name].keys())
                )

                for connector_name in connectors_to_check:
                    # Only fetch positions from perpetual connectors
                    if connector_name in all_connectors[account_name] and "_perpetual" in connector_name:
                        try:
                            positions = await accounts_service.get_account_positions(account_name, connector_name)
                            # Add cursor-friendly identifier to each position
                            for position in positions:
                                position["_cursor_id"] = f"{account_name}:{connector_name}:{position.get('trading_pair', '')}"
                            all_positions.extend(positions)
                        except Exception as e:
                            # Log error but continue with other connectors
                            logger.warning(f"Failed to get positions for {account_name}/{connector_name}: {e}")

        # Sort by cursor_id and apply cursor-based pagination
        return paginate_by_cursor(all_positions, filter_request.cursor, filter_request.limit)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching positions: {str(e)}")


# Active Orders Management - Real-time from connectors
@router.post("/orders/active", response_model=PaginatedResponse)
async def get_active_orders(
    filter_request: ActiveOrderFilterRequest,
    connector_service: UnifiedConnectorService = Depends(get_connector_service)
):
    """
    Get active (in-flight) orders across all or filtered accounts and connectors.

    This endpoint fetches real-time active orders directly from the connectors' in_flight_orders property,
    providing current order status, fill amounts, and other live order data.

    Args:
        filter_request: JSON payload with filtering criteria

    Returns:
        Paginated response with active order data and pagination metadata

    Raises:
        HTTPException: 500 if there's an error fetching orders
    """
    try:
        all_active_orders = []
        all_connectors = connector_service.get_all_trading_connectors()

        # Use filter request values
        accounts_to_check = filter_request.account_names if filter_request.account_names else list(all_connectors.keys())

        for account_name in accounts_to_check:
            if account_name in all_connectors:
                # Filter connectors
                connectors_to_check = (
                    filter_request.connector_names
                    if filter_request.connector_names
                    else list(all_connectors[account_name].keys())
                )

                for connector_name in connectors_to_check:
                    if connector_name in all_connectors[account_name]:
                        try:
                            connector = all_connectors[account_name][connector_name]
                            # Get in-flight orders directly from connector
                            in_flight_orders = connector.in_flight_orders

                            for client_order_id, order in in_flight_orders.items():
                                # Apply trading pair filter if specified
                                if filter_request.trading_pairs and order.trading_pair not in filter_request.trading_pairs:
                                    continue

                                # Convert to standardized format to match orders search response
                                standardized_order = _standardize_in_flight_order_response(order, account_name, connector_name)
                                standardized_order["_cursor_id"] = client_order_id  # Use client_order_id as cursor
                                all_active_orders.append(standardized_order)

                        except Exception as e:
                            # Log error but continue with other connectors
                            logger.warning(f"Failed to get active orders for {account_name}/{connector_name}: {e}")

        # Sort by cursor_id and apply cursor-based pagination
        return paginate_by_cursor(all_active_orders, filter_request.cursor, filter_request.limit)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching active orders: {str(e)}")


# Historical Order Management - From registry/database
@router.post("/orders/search", response_model=PaginatedResponse)
async def get_orders(
    filter_request: OrderFilterRequest,
    trading_history_service: TradingHistoryService = Depends(get_trading_history_service),
    connector_service: UnifiedConnectorService = Depends(get_connector_service)
):
    """
    Get historical order data across all or filtered accounts from the database/registry.

    Orders come newest first. `pagination.next_cursor` is the cursor of the page's last
    order; pass it back as `cursor` to get the orders older than it. It is `null` on the
    last page. A cursor is a position, not a token: any `<created_at ISO>|<order id>` pages
    from that point back, whether or not the order exists. A cursor not in that format is
    refused with a 400.

    Args:
        filter_request: JSON payload with filtering criteria

    Returns:
        Paginated response with historical order data and pagination metadata
    """
    before = _parse_order_cursor(filter_request.cursor) if filter_request.cursor else None

    try:
        if filter_request.account_names:
            accounts_to_check = filter_request.account_names
        else:
            accounts_to_check = list(connector_service.get_all_trading_connectors().keys())

        # One query over every account, cut at the cursor inside the database, so the page
        # is exactly the `limit` newest orders older than the cursor. The extra row fetched
        # past `limit` is how has_more is known without a second query.
        #
        # OURS: order_ids lets a caller look up specific orders directly (used by the
        # /orders/fills reconciliation path) instead of paging through the newest N and
        # filtering client-side, which silently misses anything aged out of that window.
        result = await trading_history_service.search_orders(
            account_names=accounts_to_check,
            connector_names=filter_request.connector_names,
            trading_pairs=filter_request.trading_pairs,
            status=filter_request.status,
            start_time=filter_request.start_time,
            end_time=filter_request.end_time,
            order_ids=filter_request.order_ids,
            limit=filter_request.limit + 1,
            before=before,
        )
        orders = result["orders"]
        page = orders[: filter_request.limit]
        has_more = len(orders) > filter_request.limit

        return PaginatedResponse(
            data=page,
            pagination={
                "limit": filter_request.limit,
                "has_more": has_more,
                "next_cursor": _order_cursor(page[-1]) if has_more else None,
                "total_count": result["total_count"],
            },
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching orders: {str(e)}")


# An order's cursor is "<created_at ISO timestamp>|<client order id>". An ISO timestamp
# never contains "|", so the first "|" splits it back whatever the order id holds.
_ORDER_CURSOR_SEPARATOR = "|"


def _order_cursor(order: Dict) -> str:
    """The keyset cursor after `order`, built from the fields an order row really carries."""
    return f"{order['created_at']}{_ORDER_CURSOR_SEPARATOR}{order['order_id']}"


def _parse_order_cursor(cursor: str) -> Tuple[datetime, str]:
    """Split a cursor from `_order_cursor` back into (created_at, client_order_id).

    Only the format is checked. A well-formed cursor is a keyset position, and the order it
    names need not exist, the same way `before` works in the repository. Anything
    unreadable is refused rather than read as "start over": an unrecognised cursor used
    to serve page one again, which a client walking the history cannot tell from
    genuinely older orders.
    """
    created_at, _, client_order_id = cursor.partition(_ORDER_CURSOR_SEPARATOR)
    try:
        if not client_order_id:
            raise ValueError("no client order id")
        return datetime.fromisoformat(created_at), client_order_id
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid cursor {cursor!r}: pass back the next_cursor of a previous /trading/orders/search page",
        )


# Trade History
@router.post("/trades", response_model=PaginatedResponse)
async def get_trades(
    filter_request: TradeFilterRequest,
    trading_history_service: TradingHistoryService = Depends(get_trading_history_service),
    connector_service: UnifiedConnectorService = Depends(get_connector_service)
):
    """
    Get trade history across all or filtered accounts with complex filtering.

    Args:
        filter_request: JSON payload with filtering criteria

    Returns:
        Paginated response with trade data and pagination metadata
    """
    try:
        all_trades = []

        # Determine which accounts to query
        if filter_request.account_names:
            accounts_to_check = filter_request.account_names
        else:
            # Get all accounts
            all_connectors = connector_service.get_all_trading_connectors()
            accounts_to_check = list(all_connectors.keys())

        # Collect trades from all specified accounts
        for account_name in accounts_to_check:
            try:
                trades = await trading_history_service.get_trades(
                    account_name=account_name,
                    connector_name=(
                        filter_request.connector_names[0]
                        if filter_request.connector_names and len(filter_request.connector_names) == 1
                        else None
                    ),
                    trading_pair=(
                        filter_request.trading_pairs[0]
                        if filter_request.trading_pairs and len(filter_request.trading_pairs) == 1
                        else None
                    ),
                    trade_type=(
                        filter_request.trade_types[0]
                        if filter_request.trade_types and len(filter_request.trade_types) == 1
                        else None
                    ),
                    start_time=filter_request.start_time,
                    end_time=filter_request.end_time,
                    limit=filter_request.limit * 2,  # Get more for filtering
                    offset=0,
                )
                # Add cursor-friendly identifier to each trade
                for trade in trades:
                    trade["_cursor_id"] = f"{trade.get('timestamp', 0)}:{trade.get('trade_id', '')}"
                all_trades.extend(trades)
            except Exception as e:
                # Log error but continue with other accounts
                logger.warning(f"Failed to get trades for {account_name}: {e}")

        # Apply filters for multiple values
        if filter_request.connector_names and len(filter_request.connector_names) > 1:
            all_trades = [trade for trade in all_trades if trade.get("connector_name") in filter_request.connector_names]
        if filter_request.trading_pairs and len(filter_request.trading_pairs) > 1:
            all_trades = [trade for trade in all_trades if trade.get("trading_pair") in filter_request.trading_pairs]
        if filter_request.trade_types and len(filter_request.trade_types) > 1:
            all_trades = [trade for trade in all_trades if trade.get("trade_type") in filter_request.trade_types]

        # Sort by timestamp (most recent first) then cursor_id, and apply cursor-based pagination
        return paginate_by_cursor(
            all_trades,
            filter_request.cursor,
            filter_request.limit,
            sort_key=lambda x: (x.get("timestamp", 0), x.get("_cursor_id", "")),
            reverse=True,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching trades: {str(e)}")


async def _raw_venue_fills(connector, request) -> Optional[dict]:
    """Venue fill feed queried directly, filtered by exchange_order_id.

    Fallback for connectors whose `_all_trade_updates_for_order` is a stub
    (Hyperliquid) or whose fill processing depends on the order still being in
    the live tracker. Uses the connector's own credentials/address, so callers
    still need no wallet configuration.

    Returns None when this connector has no known raw feed, so the caller can
    fall through to the standard (possibly empty) result.
    """
    name = (request.connector_name or "").lower()
    target = str(request.exchange_order_id)

    if "hyperliquid" in name:
        address = getattr(connector, "hyperliquid_perpetual_address", None) or getattr(
            connector, "hyperliquid_address", None
        )
        if not address:
            return None

        from hummingbot.connector.derivative.hyperliquid_perpetual import (
            hyperliquid_perpetual_constants as hl_constants,
        )

        raw = await connector._api_post(
            path_url=hl_constants.ACCOUNT_TRADE_LIST_URL,
            data={"type": hl_constants.TRADES_TYPE, "user": address},
        )

        fills = []
        total = Decimal("0")
        for f in raw or []:
            if str(f.get("oid")) != target:
                continue
            amount = Decimal(str(f.get("sz") or 0))
            total += abs(amount)
            fills.append(
                {
                    "trade_id": str(f.get("tid")),
                    "exchange_order_id": str(f.get("oid")),
                    "client_order_id": f.get("cloid"),
                    "trading_pair": request.trading_pair,
                    "fill_price": float(f.get("px") or 0),
                    "fill_base_amount": float(amount),
                    "fill_quote_amount": float(amount) * float(f.get("px") or 0),
                    "fill_timestamp": f.get("time"),
                    "fee_paid": float(f.get("fee") or 0),
                    "direction": f.get("dir"),
                    "closed_pnl": f.get("closedPnl"),
                }
            )

        return {
            "fills": fills,
            "total_filled": float(total),
            "source": "exchange_raw",
            "exchange_order_id": target,
        }

    return None


_BYBIT_FILL_TYPES = {"Trade", "AdlTrade", "BustTrade"}   # execution types that move the position (not "Funding")
_BYBIT_QUOTES = ("USDT", "USDC", "PERP")
_BYBIT_WINDOW_MS = 7 * 86400 * 1000 - 1                      # Bybit's limit between startTime and endTime
_BYBIT_MAX_WINDOWS = 60


def _bybit_coin(symbol: str) -> str:
    """'BTCUSDT' -> 'BTC' (the base asset, the same key a Hyperliquid fill's `coin` carries)."""
    for q in _BYBIT_QUOTES:
        if symbol.endswith(q) and len(symbol) > len(q):
            return symbol[: -len(q)]
    return symbol


def bybit_fills_as_venue_shape(executions: list) -> list:
    """Bybit executions mapped to the fill shape Hyperliquid's feed has: `dir`, `startPosition`, `closedPnl`.

    Bybit's execution list carries neither the position before a fill nor a per-fill realised P&L, so both are
    derived here by walking each symbol's executions in time order:
      * `closedSize` (Bybit's own field) says how much of the fill closed position: 0 opens, all of it closes, part
        of it flips. A first fill that closes size shows the position that already existed before the window.
      * `closedPnl` is the gross P&L of the closed part against the running average entry (fees are separate, in
        `fee`). It is None when the entry the fill closed is not in the window.
    Returns fills oldest first.
    """
    rows = [e for e in executions if (e.get("execType") or "Trade") in _BYBIT_FILL_TYPES]
    rows.sort(key=lambda e: (int(e["execTime"]), int(e.get("seq") or 0), str(e["execId"])))
    state: dict = {}
    out = []
    for e in rows:
        sym = e["symbol"]
        qty, px, buy = float(e["execQty"]), float(e["execPrice"]), e["side"] == "Buy"
        f = 1.0 if buy else -1.0
        closed = min(max(float(e.get("closedSize") or 0), 0.0), qty)
        st = state.get(sym)
        if st is None:
            st = state[sym] = {"pos": -f * closed, "avg": None}
        pos, avg = st["pos"], st["avg"]
        held = "Long" if not buy else "Short"            # the side a closing fill takes off
        went = "Long" if buy else "Short"
        if closed <= 1e-12:
            direction = "Open " + went
        elif closed >= qty - 1e-12:
            direction = "Close " + held
        else:
            direction = f"{held} > {went}"
        pnl = None
        if closed > 1e-12 and avg is not None and pos != 0:
            pnl = (px - avg) * closed * (1.0 if pos > 0 else -1.0)
        opened = qty - closed
        newpos = pos + f * qty
        if abs(newpos) < 1e-9:
            newpos, avg = 0.0, None
        elif opened > 1e-12 and (pos == 0 or (pos > 0) == buy):   # opening or adding to the position
            if pos == 0:
                avg = px
            elif avg is not None:
                avg = (avg * abs(pos) + px * opened) / (abs(pos) + opened)
        elif opened > 1e-12:
            avg = px                                      # flipped: the new side starts at this price
        st["pos"], st["avg"] = newpos, avg
        out.append({
            "tid": str(e["execId"]), "oid": str(e["orderId"]), "cloid": e.get("orderLinkId") or None, "coin": _bybit_coin(sym),
            "side": "B" if buy else "A", "dir": direction, "sz": str(qty), "px": str(px), "time": int(e["execTime"]),
            "fee": float(e.get("execFee") or 0), "closedPnl": None if pnl is None else repr(pnl),
            "startPosition": repr(round(pos, 9) + 0.0), "crossed": not e.get("isMaker"),
        })
    return out


async def _bybit_executions(connector, start_ms: Optional[int]) -> list:
    """Every execution since `start_ms` (default: Bybit's own last 7 days), 7-day windows, cursor-paged."""
    import hummingbot.connector.derivative.bybit_perpetual.bybit_perpetual_constants as bybit_constants

    now = int(time.time() * 1000)
    t = int(start_ms) if start_ms else now - _BYBIT_WINDOW_MS
    out: list = []
    for _ in range(_BYBIT_MAX_WINDOWS):
        if t >= now:
            break
        end = min(t + _BYBIT_WINDOW_MS, now)
        cursor = None
        while True:
            params = {"category": "linear", "startTime": t, "endTime": end, "limit": 100}
            if cursor:
                params["cursor"] = cursor
            resp = await connector._api_get(
                path_url=bybit_constants.USER_TRADE_RECORDS_PATH_URL, params=params, is_auth_required=True,
                limit_id=bybit_constants.GET_LIMIT_ID, trading_pair="BTC-USDT",
            )
            if not isinstance(resp, dict) or resp.get("retCode") not in (0, None):
                raise RuntimeError(f"bybit execution list: {str(resp)[:200]}")
            result = resp.get("result") or {}
            rows = result.get("list") or []
            out += rows
            cursor = result.get("nextPageCursor")
            if not cursor or not rows:
                break
        t = end + 1
    return out


class AccountFillsRequest(BaseModel):
    """Every venue fill on an account, regardless of who placed the order."""

    account_name: str
    connector_name: str
    start_time_ms: Optional[int] = None
    # Bybit only. Off by default: the engine's external-exit reconciler calls this route for every venue a live
    # setup uses and writes Notion rows from the answer, and it only understands Hyperliquid's venue-verified
    # fields, so Bybit stays a 501 for it. History asks for the derived shape (see bybit_fills_as_venue_shape).
    normalized: bool = False


@router.post("/accounts/fills")
async def get_account_fills(
    request: AccountFillsRequest,
    connector_service=Depends(get_connector_service),
):
    """Every fill on an account, straight from the EXCHANGE.

    WHY THIS EXISTS (2026-09-11)
    ----------------------------
    /orders/fills answers "how much of MY order filled" -- it needs an
    exchange_order_id, so it can only ever see orders this system placed. A
    stop placed by hand in the exchange UI has no order id we know, so its fill
    is invisible to every endpoint here, and the trade's exit never reaches
    Notion.

    That is not hypothetical: a hand-placed stop closed 5.098 ORCL on
    2026-09-10 and the close existed nowhere in this API -- not in the orders
    table, not in /trading/trades, not in /orders/fills.

    The reconciler previously solved this by calling Hyperliquid's public
    userFills keyed by a wallet address held in local config. That was removed
    on 2026-09-04 (PIVOT_HL_WALLETS) because storing wallet addresses was
    unnecessary and venue-specific. This endpoint restores the capability
    through the connector's own credentials: no wallet configuration, and it
    generalises to any venue whose connector exposes an account fill feed.

    Returns fills newest-first with the venue's own field names preserved
    (`dir`, `closedPnl`, `tid`) so callers can tell an opening fill from a
    closing one and dedupe on the venue's permanent trade id.
    """
    try:
        # get_trading_connector, NOT get_connector: the latter does not exist
        # on UnifiedConnectorService, and the AttributeError surfaced as a 404
        # that callers could not distinguish from "endpoint not deployed".
        connector = await connector_service.get_trading_connector(
            request.account_name, request.connector_name
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Connector not available: {e}")

    name = (request.connector_name or "").lower()
    if "bybit" in name and request.normalized:
        try:
            fills = bybit_fills_as_venue_shape(await _bybit_executions(connector, request.start_time_ms))
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"venue fill feed failed: {e}")
        fills.sort(key=lambda f: f["time"], reverse=True)
        return {
            "fills": fills,
            "count": len(fills),
            "source": "exchange_raw_derived",
            "account_name": request.account_name,
            "connector_name": request.connector_name,
        }
    if "hyperliquid" not in name:
        raise HTTPException(
            status_code=501,
            detail=f"account-wide fills not implemented for {request.connector_name}",
        )

    address = getattr(connector, "hyperliquid_perpetual_address", None) or getattr(
        connector, "hyperliquid_address", None
    )
    if not address:
        raise HTTPException(
            status_code=503, detail="connector has no address configured"
        )

    from hummingbot.connector.derivative.hyperliquid_perpetual import (
        hyperliquid_perpetual_constants as hl_constants,
    )

    body = {"type": hl_constants.TRADES_TYPE, "user": address}
    if request.start_time_ms:
        # userFillsByTime keeps repeat polls cheap; same shape as userFills.
        body = {
            "type": "userFillsByTime",
            "user": address,
            "startTime": int(request.start_time_ms),
        }

    try:
        raw = await connector._api_post(
            path_url=hl_constants.ACCOUNT_TRADE_LIST_URL, data=body
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"venue fill feed failed: {e}")

    if not isinstance(raw, list):
        raise HTTPException(
            status_code=502,
            detail=f"unexpected fill payload: {type(raw).__name__}",
        )

    return {
        "fills": raw,
        "count": len(raw),
        "source": "exchange_raw",
        "account_name": request.account_name,
        "connector_name": request.connector_name,
    }


class AccountOpenOrdersRequest(BaseModel):
    """One account to fetch venue-side RESTING orders for."""

    account_name: str
    connector_name: str


@router.post("/accounts/open-orders")
async def get_account_open_orders(
    request: AccountOpenOrdersRequest,
    connector_service=Depends(get_connector_service),
):
    """Every RESTING order on an account, straight from the EXCHANGE.

    WHY THIS EXISTS (2026-09-11)
    ----------------------------
    Until now there was no way to ask the venue what orders are actually
    working. The three existing sources all answer a different question:

      * /orders/active  -> connector.in_flight_orders, IN MEMORY. Wiped by
        every container restart. After a restart it reports zero resting
        orders for positions that are in fact fully covered.
      * /orders/search  -> the local Postgres table, which only ever contains
        orders THIS system placed, and only while they stay in its rolling
        window.
      * /accounts/fills -> the venue, but fills only: it cannot see an order
        that is resting and unfilled, which is exactly what a take-profit is.

    That gap produced a false alarm with live money on it: the martingale
    coverage guard concluded "position 0.31, covered 0" from the in-memory
    source alone, after this container had been restarted repeatedly. An
    absent TP and a forgotten TP were indistinguishable, and the same mistake
    had already been made once against the ORCL take-profits on 2026-09-10.

    A safety check must never be built on a source that cannot tell "there is
    no stop" from "I do not remember the stop". This endpoint closes that: it
    asks the exchange, so a restart changes nothing about the answer.

    Returns the venue's own field names, plus `is_trigger`/`is_reduce_only`
    so callers can identify protective orders without re-deriving them.
    """
    try:
        connector = await connector_service.get_trading_connector(
            request.account_name, request.connector_name
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Connector not available: {e}")

    name = (request.connector_name or "").lower()
    if "hyperliquid" not in name:
        raise HTTPException(
            status_code=501,
            detail=f"account-wide open orders not implemented for {request.connector_name}",
        )

    address = getattr(connector, "hyperliquid_perpetual_address", None) or getattr(
        connector, "hyperliquid_address", None
    )
    if not address:
        raise HTTPException(
            status_code=503, detail="connector has no address configured"
        )

    # HIP-3 assets (XYZ:ORCL-USD, XYZ:BRENTOIL-USD, XYZ:SPCX-USD) live on a
    # separate dex. A bare query returns ONLY base-dex orders, silently
    # omitting every HIP-3 order -- the exact defect already fixed for
    # position reads (see _update_positions in the connector patch). Without
    # the fan-out this endpoint reports "no resting orders" for an account
    # whose orders are all HIP-3, which is indistinguishable from genuinely
    # having none, and that is precisely the false-absence this endpoint
    # exists to eliminate.
    queries = [None]
    for dex_info in (getattr(connector, "_dex_markets", None) or []):
        if isinstance(dex_info, dict):
            dex_name = dex_info.get("name") or ""
            if dex_name:
                queries.append(dex_name)

    raw: list = []
    failures: list[str] = []
    for dex in queries:
        body = {"type": "frontendOpenOrders", "user": address}
        if dex:
            body["dex"] = dex
        try:
            part = await connector._api_post(path_url="/info", data=body)
        except Exception as e:
            failures.append(f"{dex or 'base'}: {e}")
            continue
        if isinstance(part, list):
            raw.extend(part)

    # Never report a partial set as authoritative: a caller checking "does my
    # position still have a stop?" would read a failed dex fetch as "no stop"
    # and act on it. Fail loudly instead.
    if failures and not raw:
        raise HTTPException(
            status_code=502,
            detail=f"venue open-order feed failed: {'; '.join(failures)}",
        )
    if failures:
        raise HTTPException(
            status_code=503,
            detail=(
                "open-order read INCOMPLETE: "
                f"{'; '.join(failures)}. Refusing to return a partial order "
                "list, because a missing order is indistinguishable from a "
                "cancelled one."
            ),
        )

    # Dedupe on the venue's order id: the base query and a dex query can both
    # return the same order.
    seen: set = set()
    deduped = []
    for o in raw:
        if not isinstance(o, dict):
            continue
        oid = o.get("oid")
        if oid is not None and oid in seen:
            continue
        if oid is not None:
            seen.add(oid)
        deduped.append(o)
    raw = deduped

    orders = []
    for o in raw:
        if not isinstance(o, dict):
            continue
        orders.append({
            **o,
            "is_trigger": bool(o.get("isTrigger")),
            "is_reduce_only": bool(o.get("reduceOnly")),
            "side_label": "BUY" if str(o.get("side")) in ("B", "buy") else "SELL",
        })

    return {
        "orders": orders,
        "count": len(orders),
        "source": "exchange_raw",
        "account_name": request.account_name,
        "connector_name": request.connector_name,
    }


class AccountOrderHistoryRequest(BaseModel):
    """One account to fetch venue-side order history for."""

    account_name: str
    connector_name: str


@router.post("/accounts/order-history")
async def get_account_order_history(
    request: AccountOrderHistoryRequest,
    connector_service=Depends(get_connector_service),
):
    """Every order on an account with its FINAL STATUS, straight from the venue.

    WHY THIS EXISTS (2026-09-11)
    ----------------------------
    When an order is gone, nothing here could say WHY. /accounts/open-orders
    shows what is resting, /accounts/fills shows what filled -- an order that
    was cancelled appears in neither, so "cancelled by the bot", "cancelled by
    hand", "rejected by the venue" and "never accepted" were indistinguishable.

    That ambiguity is not academic: it is the difference between a system that
    cancelled a user's resting bids and a system that never placed them.
    Attribution has to come from the venue, because the local order table only
    contains what this system placed and only for as long as it stays in a
    rolling window.

    historicalOrders carries `status` (filled / canceled / rejected / open /
    triggered) and `statusTimestamp`, so a caller can say exactly when an order
    died and line that up against deploys, restarts and bot actions.
    """
    try:
        connector = await connector_service.get_trading_connector(
            request.account_name, request.connector_name
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Connector not available: {e}")

    name = (request.connector_name or "").lower()
    if "hyperliquid" not in name:
        raise HTTPException(
            status_code=501,
            detail=f"order history not implemented for {request.connector_name}",
        )

    address = getattr(connector, "hyperliquid_perpetual_address", None) or getattr(
        connector, "hyperliquid_address", None
    )
    if not address:
        raise HTTPException(
            status_code=503, detail="connector has no address configured"
        )

    # Same HIP-3 dex fan-out as open-orders: a bare query sees only base-dex
    # orders, so every XYZ:* order would look like it never existed.
    queries = [None]
    for dex_info in (getattr(connector, "_dex_markets", None) or []):
        if isinstance(dex_info, dict):
            dex_name = dex_info.get("name") or ""
            if dex_name:
                queries.append(dex_name)

    raw: list = []
    failures: list[str] = []
    for dex in queries:
        body = {"type": "historicalOrders", "user": address}
        if dex:
            body["dex"] = dex
        try:
            part = await connector._api_post(path_url="/info", data=body)
        except Exception as e:
            failures.append(f"{dex or 'base'}: {e}")
            continue
        if isinstance(part, list):
            raw.extend(part)

    if failures and not raw:
        raise HTTPException(
            status_code=502,
            detail=f"venue order-history feed failed: {'; '.join(failures)}",
        )

    out = []
    seen: set = set()
    for row in raw:
        if not isinstance(row, dict):
            continue
        inner = row.get("order")
        order = inner if isinstance(inner, dict) else row
        oid = order.get("oid")
        if oid is not None and oid in seen:
            continue
        if oid is not None:
            seen.add(oid)
        out.append({
            "oid": oid,
            "cloid": order.get("cloid"),
            "coin": order.get("coin"),
            "side_label": "BUY" if str(order.get("side")) in ("B", "buy") else "SELL",
            "sz": order.get("sz"),
            "origSz": order.get("origSz"),
            "limitPx": order.get("limitPx"),
            "triggerPx": order.get("triggerPx"),
            "isTrigger": order.get("isTrigger"),
            "reduceOnly": order.get("reduceOnly"),
            "orderType": order.get("orderType"),
            "timestamp": order.get("timestamp"),
            "status": row.get("status"),
            "statusTimestamp": row.get("statusTimestamp"),
        })

    return {
        "orders": out,
        "count": len(out),
        "partial_failures": failures,
        "source": "exchange_raw",
        "account_name": request.account_name,
        "connector_name": request.connector_name,
    }


class OrderFillsRequest(BaseModel):
    """One order to fetch venue-side fills for."""

    account_name: str
    connector_name: str
    trading_pair: str
    exchange_order_id: str
    client_order_id: Optional[str] = None


@router.post("/orders/fills")
async def get_order_fills(
    request: OrderFillsRequest,
    connector_service=Depends(get_connector_service),
):
    """Fetch fills for ONE order straight from the EXCHANGE, not the local DB.

    WHY THIS EXISTS (2026-09-03)
    ----------------------------
    Every other order/trade route here reads the local Postgres journal written
    by OrdersRecorder. That journal can be WRONG: on 2026-09-02/03 it recorded
    12 of 16 filled BTC entry orders with a bad `filled_amount` -- several
    marked FILLED with 0.0 -- while the venue confirmed the fills. The
    per-order totals summed to 0.23835 against a real 0.94513 on Hyperliquid,
    hiding 0.70678 BTC (~$57k) from the strategy's exit sizing, so a TP sized
    for 0.238 closed a quarter of a 0.945 position. /trading/trades was wrong
    too (0.54321), so no local source could be trusted.

    Connectors already hold authenticated fill APIs -- Bybit's
    USER_TRADE_RECORDS, Hyperliquid's userFills -- via
    `_all_trade_updates_for_order()`, declared on ExchangePyBase and
    implemented per venue. Nothing exposed it over HTTP (verified against this
    fork AND upstream 8b2ba429). This closes that gap.

    Venue-agnostic by construction: it calls the connector's own method, so it
    works for any exchange with credentials configured, using those credentials
    rather than needing a public wallet address.

    READ-ONLY: fetches fill records; places, cancels and modifies nothing.

    Args:
        request: account/connector/pair plus the venue's exchange_order_id
                 (the only field the connector implementations actually read,
                 alongside trading_pair).

    Returns:
        {"fills": [...], "total_filled": float, "source": "exchange"}
        `total_filled` is the sum callers should trust over the DB's
        filled_amount.
    """
    try:
        connector = await connector_service.get_trading_connector(
            request.account_name, request.connector_name
        )
        if connector is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No connector for {request.account_name}/{request.connector_name}",
            )

        if not hasattr(connector, "_all_trade_updates_for_order"):
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail=f"{request.connector_name} exposes no per-order fill API",
            )

        # A minimal in-flight order stub: the implementations read only
        # exchange_order_id and trading_pair (verified in bybit_perpetual and
        # hyperliquid_perpetual). Building one avoids requiring the order to
        # still be live in the connector's tracker -- these are historical.
        from hummingbot.core.data_type.common import OrderType, TradeType
        from hummingbot.core.data_type.in_flight_order import InFlightOrder

        stub = InFlightOrder(
            client_order_id=request.client_order_id or request.exchange_order_id,
            trading_pair=request.trading_pair,
            order_type=OrderType.LIMIT,
            trade_type=TradeType.BUY,
            amount=Decimal("0"),
            creation_timestamp=0.0,
            exchange_order_id=request.exchange_order_id,
        )

        trade_updates = await connector._all_trade_updates_for_order(order=stub)

        # Hyperliquid's _all_trade_updates_for_order is a STUB ("# Use
        # _update_trade_history instead" / pass -> None). Its real fill path,
        # _update_trade_history(), only processes fills whose oid matches an
        # order still in the live tracker (all_fillable_orders_by_exchange_order_id),
        # so a fill arriving after the order left the tracker is DROPPED and
        # never reaches the DB. That is the mechanism behind the FILLED /
        # filled_amount=0 rows this endpoint exists to work around.
        #
        # So when the per-order method yields nothing, query the venue's raw
        # fill feed directly through the connector (using ITS credentials and
        # ITS address -- still no wallet config needed here) and filter by
        # exchange_order_id ourselves, with no tracker dependency.
        if not trade_updates:
            fallback = await _raw_venue_fills(connector, request)
            if fallback is not None:
                return fallback

        fills = []
        total = Decimal("0")
        for tu in trade_updates or []:
            amount = Decimal(str(getattr(tu, "fill_base_amount", 0) or 0))
            total += abs(amount)
            fills.append(
                {
                    "trade_id": getattr(tu, "trade_id", None),
                    "exchange_order_id": getattr(tu, "exchange_order_id", None),
                    "trading_pair": getattr(tu, "trading_pair", None),
                    "fill_price": float(getattr(tu, "fill_price", 0) or 0),
                    "fill_base_amount": float(amount),
                    "fill_quote_amount": float(
                        getattr(tu, "fill_quote_amount", 0) or 0
                    ),
                    "fill_timestamp": getattr(tu, "fill_timestamp", None),
                }
            )

        return {
            "fills": fills,
            "total_filled": float(total),
            "source": "exchange",
            "exchange_order_id": request.exchange_order_id,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("get_order_fills failed for %s", request.exchange_order_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )


class CancelByExchangeIdRequest(BaseModel):
    """Cancel an order the connector never tracked, by its venue order id."""

    account_name: str
    connector_name: str
    trading_pair: str
    exchange_order_id: str


@router.post("/orders/cancel-by-exchange-id")
async def cancel_order_by_exchange_id(
    request: CancelByExchangeIdRequest,
    connector_service=Depends(get_connector_service),
):
    """Cancel an order by its EXCHANGE order id, bypassing the in-flight tracker.

    WHY THIS EXISTS (2026-09-04)
    ----------------------------
    The existing cancel route,
    POST /trading/{account}/{connector}/orders/{client_order_id}/cancel, starts
    with `if client_order_id not in connector.in_flight_orders` and 404s
    otherwise. Any order placed outside this API -- on the exchange's own UI,
    or by a process that has since restarted -- has no client order id here and
    can never be cancelled through it.

    Same shape as /trading/orders/fills: use the connector's OWN authenticated
    session, so no API keys or wallet addresses are needed by the caller.

    MUTATING. Unlike the fills endpoint this cancels a real order, so it
    verifies the order exists on the venue first and returns what it cancelled.

    Currently implemented for Hyperliquid (perp + spot), whose exchange API
    accepts a bare `oid`. Other connectors 501 rather than silently no-op.
    """
    try:
        connector = await connector_service.get_trading_connector(
            request.account_name, request.connector_name
        )
        if connector is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No connector for {request.account_name}/{request.connector_name}",
            )

        name = (request.connector_name or "").lower()
        if "hyperliquid" not in name:
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail=f"cancel-by-exchange-id not implemented for {request.connector_name}",
            )

        address = getattr(connector, "hyperliquid_perpetual_address", None) or getattr(
            connector, "hyperliquid_address", None
        )
        if not address:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="connector has no hyperliquid address configured",
            )

        from hummingbot.connector.derivative.hyperliquid_perpetual import (
            hyperliquid_perpetual_constants as hl_constants,
        )
        from hummingbot.core.web_assistant.connections.data_types import RESTMethod

        target = str(request.exchange_order_id)

        # Confirm the order is actually resting before sending a cancel, so a
        # typo'd id fails loudly instead of returning a vague venue error.
        open_orders = await connector._api_post(
            path_url=hl_constants.ACCOUNT_TRADE_LIST_URL,
            data={"type": "openOrders", "user": address},
        )
        match = next(
            (o for o in (open_orders or []) if str(o.get("oid")) == target), None
        )
        if match is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"order {target} is not resting on the venue for this account",
            )

        symbol = await connector.exchange_symbol_associated_to_pair(
            trading_pair=request.trading_pair
        )
        asset = connector.coin_to_asset[symbol]

        # HL's exchange API supports cancel-by-oid ({"type": "cancel",
        # "cancels": [{"a": asset, "o": oid}]}), but the connector's auth layer
        # cannot express it: add_auth_to_params_post() intercepts
        # type == "cancel" and _sign_cancel_params() hardcodes
        # {"type": "cancelByCloid", "cancels": [params["cancels"]]}, so any oid
        # payload is rewritten into a cloid one before signing. That is the
        # real reason untracked orders cannot be cancelled through this API.
        #
        # So sign the action directly with the connector's own wallet, reusing
        # its sign_l1_action(). Still no external credentials.
        auth = connector._auth
        order_action = {
            "type": "cancel",
            "cancels": [{"a": int(asset), "o": int(target)}],
        }
        nonce = int(time.time() * 1e3)
        signature = auth.sign_l1_action(
            auth.wallet,
            order_action,
            auth._vault_address,
            nonce,
            hl_constants.PERPETUAL_BASE_URL in hl_constants.PERPETUAL_BASE_URL,
        )
        payload = {
            "action": order_action,
            "nonce": nonce,
            "signature": signature,
            "vaultAddress": auth._vault_address,
        }

        rest = await connector._web_assistants_factory.get_rest_assistant()
        result = await rest.execute_request(
            url=hl_constants.PERPETUAL_BASE_URL + hl_constants.CANCEL_ORDER_URL,
            data=payload,
            method=RESTMethod.POST,
            throttler_limit_id=hl_constants.CANCEL_ORDER_URL,
        )

        statuses = (
            (result or {}).get("response", {}).get("data", {}).get("statuses", [])
        )
        ok = bool(statuses) and "error" not in str(statuses[0]).lower()
        if not ok:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"venue rejected cancel for {target}: {statuses}",
            )

        return {
            "cancelled": True,
            "exchange_order_id": target,
            "trading_pair": request.trading_pair,
            "size": match.get("sz"),
            "price": match.get("limitPx"),
            "venue_response": statuses,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(
            "cancel_order_by_exchange_id failed for %s", request.exchange_order_id
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )


@router.post("/{account_name}/{connector_name}/position-mode")
async def set_position_mode(
    account_name: str,
    connector_name: str,
    request: PositionModeRequest,
    accounts_service: AccountsService = Depends(get_accounts_service),
):
    """
    Set position mode for a perpetual connector.

    Args:
        account_name: Name of the account
        connector_name: Name of the perpetual connector
        position_mode: Position mode to set (HEDGE or ONEWAY)
        trading_pair: Optional scope where the mode is not account-wide (bitget product type, bybit symbol)

    Returns:
        Success message with status

    Raises:
        HTTPException: 400 if not a perpetual connector, invalid position mode or unknown
            trading pair; 502 if the exchange did not accept the switch
    """
    try:
        # Convert string to PositionMode enum
        mode = PositionMode[request.position_mode.upper()]
        result = await accounts_service.set_position_mode(
            account_name, connector_name, mode, trading_pair=request.trading_pair)
        return result
    except KeyError:
        raise HTTPException(
            status_code=400, detail=f"Invalid position mode '{request.position_mode}'. Must be 'HEDGE' or 'ONEWAY'"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{account_name}/{connector_name}/position-mode")
async def get_position_mode(
    account_name: str, connector_name: str, accounts_service: AccountsService = Depends(get_accounts_service)
):
    """
    Get current position mode for a perpetual connector.

    Args:
        account_name: Name of the account
        connector_name: Name of the perpetual connector

    Returns:
        Dictionary with current position mode, connector name, and account name

    Raises:
        HTTPException: 400 if not a perpetual connector
    """
    try:
        result = await accounts_service.get_position_mode(account_name, connector_name)
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{account_name}/{connector_name}/leverage")
async def set_leverage(
    account_name: str,
    connector_name: str,
    request: LeverageRequest,
    accounts_service: AccountsService = Depends(get_accounts_service),
):
    """
    Set leverage for a specific trading pair on a perpetual connector.

    Args:
        account_name: Name of the account
        connector_name: Name of the perpetual connector
        request: Leverage request with trading pair and leverage value
        accounts_service: Injected accounts service

    Returns:
        Dictionary with success status and message

    Raises:
        HTTPException: 400 for invalid parameters or non-perpetual connector, 404 for account/connector
            not found, 500 for execution errors
    """
    try:
        result = await accounts_service.set_leverage(
            account_name=account_name, connector_name=connector_name, trading_pair=request.trading_pair, leverage=request.leverage
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error setting leverage: {str(e)}")


@router.post("/funding-payments", response_model=PaginatedResponse)
async def get_funding_payments(
    filter_request: FundingPaymentFilterRequest,
    trading_history_service: TradingHistoryService = Depends(get_trading_history_service),
    connector_service: UnifiedConnectorService = Depends(get_connector_service)
):
    """
    Get funding payment history across all or filtered perpetual connectors.

    This endpoint retrieves historical funding payment records including
    funding rates, payment amounts, and position data at time of payment.

    Args:
        filter_request: JSON payload with filtering criteria

    Returns:
        Paginated response with funding payment data and pagination metadata

    Raises:
        HTTPException: 500 if there's an error fetching funding payments
    """
    try:
        all_funding_payments = []
        all_connectors = connector_service.get_all_trading_connectors()

        # Filter accounts
        accounts_to_check = filter_request.account_names if filter_request.account_names else list(all_connectors.keys())

        for account_name in accounts_to_check:
            if account_name in all_connectors:
                # Filter connectors
                connectors_to_check = (
                    filter_request.connector_names
                    if filter_request.connector_names
                    else list(all_connectors[account_name].keys())
                )

                for connector_name in connectors_to_check:
                    # Only fetch funding payments from perpetual connectors
                    if connector_name in all_connectors[account_name] and "_perpetual" in connector_name:
                        try:
                            payments = await trading_history_service.get_funding_payments(
                                account_name=account_name,
                                connector_name=connector_name,
                                trading_pair=filter_request.trading_pair,
                                limit=filter_request.limit * 2,  # Get more for pagination
                            )
                            # Add cursor-friendly identifier to each payment
                            for payment in payments:
                                payment["_cursor_id"] = (
                                    f"{account_name}:{connector_name}:"
                                    f"{payment.get('timestamp', '')}:{payment.get('trading_pair', '')}"
                                )
                            all_funding_payments.extend(payments)
                        except Exception as e:
                            # Log error but continue with other connectors
                            logger.warning(f"Failed to get funding payments for {account_name}/{connector_name}: {e}")

        # Sort by timestamp (most recent first) then cursor_id, and apply cursor-based pagination
        return paginate_by_cursor(
            all_funding_payments,
            filter_request.cursor,
            filter_request.limit,
            sort_key=lambda x: (x.get("timestamp", ""), x.get("_cursor_id", "")),
            reverse=True,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching funding payments: {str(e)}")


def _standardize_in_flight_order_response(order, account_name: str, connector_name: str) -> dict:
    """
    Convert a Hummingbot InFlightOrder to standardized format matching the orders search response.

    Args:
        order: Hummingbot InFlightOrder instance
        account_name: Name of the account
        connector_name: Name of the connector

    Returns:
        Dictionary with standardized order format
    """
    # Map OrderState to status strings
    from hummingbot.core.data_type.in_flight_order import OrderState

    status_mapping = {
        OrderState.PENDING_CREATE: "SUBMITTED",
        OrderState.OPEN: "OPEN",
        OrderState.PENDING_CANCEL: "PENDING_CANCEL",  # Cancellation in progress
        OrderState.CANCELED: "CANCELLED",
        OrderState.PARTIALLY_FILLED: "PARTIALLY_FILLED",
        OrderState.FILLED: "FILLED",
        OrderState.FAILED: "FAILED",
        OrderState.PENDING_APPROVAL: "SUBMITTED",
        OrderState.APPROVED: "SUBMITTED",
        OrderState.CREATED: "SUBMITTED",
        OrderState.COMPLETED: "FILLED",
    }

    # Get status string
    status = status_mapping.get(order.current_state, "SUBMITTED")

    # Convert timestamps to ISO format
    from datetime import datetime, timezone

    created_at = datetime.fromtimestamp(order.creation_timestamp, tz=timezone.utc).isoformat()
    updated_at = datetime.fromtimestamp(
        getattr(order, "last_update_timestamp", order.creation_timestamp), tz=timezone.utc
    ).isoformat()

    return {
        "order_id": order.client_order_id,
        "account_name": account_name,
        "connector_name": connector_name,
        "trading_pair": order.trading_pair,
        "trade_type": order.trade_type.name,
        "order_type": order.order_type.name,
        "amount": float(order.amount) if order.amount and not math.isnan(float(order.amount)) else 0,
        "price": float(order.price) if order.price and not math.isnan(float(order.price)) else None,
        "status": status,
        "filled_amount": (
            float(getattr(order, "executed_amount_base", 0) or 0)
            if not math.isnan(float(getattr(order, "executed_amount_base", 0) or 0))
            else 0
        ),
        "average_fill_price": (
            float(getattr(order, "last_executed_price", 0))
            if getattr(order, "last_executed_price", None)
            and not math.isnan(float(getattr(order, "last_executed_price", 0)))
            else None
        ),
        "fee_paid": (
            float(getattr(order, "cumulative_fee_paid_quote", 0))
            if getattr(order, "cumulative_fee_paid_quote", None)
            and not math.isnan(float(getattr(order, "cumulative_fee_paid_quote", 0)))
            else None
        ),
        "fee_currency": None,  # InFlightOrder doesn't store fee currency directly
        "created_at": created_at,
        "updated_at": updated_at,
        "exchange_order_id": order.exchange_order_id,
        "error_message": None,  # InFlightOrder doesn't store error messages
    }
