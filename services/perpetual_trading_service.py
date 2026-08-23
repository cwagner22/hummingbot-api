import asyncio
import logging
from typing import Any, Awaitable, Callable, Dict, List

from fastapi import HTTPException
from hummingbot.core.data_type.common import PositionMode

# Create module-specific logger
logger = logging.getLogger(__name__)


class PerpetualTradingService:
    """
    Perpetual-specific trading operations: leverage, position mode and position queries.
    Connector instances are resolved through an injected provider so this service stays
    decoupled from account/credential management.
    """

    def __init__(self, connector_provider: Callable[[str, str], Awaitable[Any]]):
        """
        Initialize the PerpetualTradingService.

        Args:
            connector_provider: Async callable (account_name, connector_name) -> connector instance.
                                Expected to raise HTTPException if the account or connector is not found.
        """
        self._connector_provider = connector_provider

    async def _get_perpetual_connector(self, account_name: str, connector_name: str):
        """
        Get a perpetual connector instance with validation.

        Args:
            account_name: Name of the account
            connector_name: Name of the connector (must be perpetual)

        Returns:
            Perpetual connector instance

        Raises:
            HTTPException: If connector is not perpetual or not found
        """
        if "_perpetual" not in connector_name:
            raise HTTPException(status_code=400, detail=f"Connector '{connector_name}' is not a perpetual connector")
        return await self._connector_provider(account_name, connector_name)

    async def set_leverage(self, account_name: str, connector_name: str,
                           trading_pair: str, leverage: int) -> Dict[str, str]:
        """
        Set leverage for a specific trading pair on a perpetual connector.

        Args:
            account_name: Name of the account
            connector_name: Name of the connector (must be perpetual)
            trading_pair: Trading pair to set leverage for
            leverage: Leverage value (typically 1-125)

        Returns:
            Dictionary with success status and message

        Raises:
            HTTPException: If account/connector not found, not perpetual, or operation fails
        """
        connector = await self._get_perpetual_connector(account_name, connector_name)

        if not hasattr(connector, '_execute_set_leverage'):
            raise HTTPException(status_code=400, detail=f"Connector '{connector_name}' does not support leverage setting")

        try:
            await connector._execute_set_leverage(trading_pair, leverage)
            message = f"Leverage for {trading_pair} set to {leverage} on {connector_name}"
            logger.info(f"Set leverage for {trading_pair} to {leverage} on {connector_name} (Account: {account_name})")
            return {"status": "success", "message": message}

        except Exception as e:
            logger.error(f"Failed to set leverage for {trading_pair} to {leverage}: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to set leverage: {str(e)}")

    async def set_position_mode(self, account_name: str, connector_name: str,
                                position_mode: PositionMode) -> Dict[str, str]:
        """
        Set position mode for a perpetual connector.

        Args:
            account_name: Name of the account
            connector_name: Name of the connector (must be perpetual)
            position_mode: PositionMode.HEDGE or PositionMode.ONEWAY

        Returns:
            Dictionary with success status and message

        Raises:
            HTTPException: If account/connector not found, not perpetual, or operation fails
        """
        connector = await self._get_perpetual_connector(account_name, connector_name)

        # Check if the requested position mode is supported
        supported_modes = connector.supported_position_modes()
        if position_mode not in supported_modes:
            supported_values = [mode.value for mode in supported_modes]
            raise HTTPException(
                status_code=400,
                detail=f"Position mode '{position_mode.value}' not supported. Supported modes: {supported_values}"
            )

        try:
            # Try to call the method - it might be sync or async
            result = connector.set_position_mode(position_mode)
            # If it's a coroutine, await it
            if asyncio.iscoroutine(result):
                await result

            message = f"Position mode set to {position_mode.value} on {connector_name}"
            logger.info(f"Set position mode to {position_mode.value} on {connector_name} (Account: {account_name})")
            return {"status": "success", "message": message}

        except Exception as e:
            logger.error(f"Failed to set position mode to {position_mode.value}: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to set position mode: {str(e)}")

    async def get_position_mode(self, account_name: str, connector_name: str) -> Dict[str, str]:
        """
        Get current position mode for a perpetual connector.

        Args:
            account_name: Name of the account
            connector_name: Name of the connector (must be perpetual)

        Returns:
            Dictionary with current position mode

        Raises:
            HTTPException: If account/connector not found, not perpetual, or operation fails
        """
        connector = await self._get_perpetual_connector(account_name, connector_name)

        if not hasattr(connector, 'position_mode'):
            raise HTTPException(status_code=400, detail=f"Connector '{connector_name}' does not support position mode")

        try:
            current_mode = connector.position_mode
            return {
                "position_mode": current_mode.value if current_mode else "UNKNOWN",
                "connector": connector_name,
                "account": account_name
            }

        except Exception as e:
            logger.error(f"Failed to get position mode: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to get position mode: {str(e)}")

    async def _refresh_bybit_positions_from_exchange(self, connector) -> None:
        """Refresh the connector's position cache straight from Bybit's REST API.

        WHY THIS EXISTS (2026-08-23):
        The stock refresh path, connector._update_positions(), only polls symbols
        already present in connector._trading_pairs -- but every trading connector
        is constructed with trading_pairs=[] (unified_connector_service.
        _create_trading_connector), and nothing populates that list on boot.
        Result: after ANY hummingbot-api restart, /trading/positions returns []
        for real open positions until a Bybit WS position-change event happens to
        fire. It only ever LOOKED reliable because this container historically ran
        for months without a restart, accumulating WS pushes in RAM.

        Bonus fix: the WS push path (_process_account_position_event) computes
        unrealized_pnl = position_value - amount*entry_price*LEVERAGE, which is
        dimensionally wrong (confirmed present in upstream hummingbot master too)
        and produced garbage like -$26k on a +$2k position. This refresh instead
        takes Bybit's own `unrealisedPnl` field verbatim, so the cached value the
        API serves is the exchange's own number.

        Implementation notes:
        - path_url must be the whole GET_POSITIONS_PATH_URL dict; bybit web_utils
          resolves linear/inverse from the trading_pair kwarg. Passing a plain
          string crashes with "string indices must be integers".
        - trading_pair="BTC-USDT" is ONLY for URL resolution (any linear pair
          works); the request itself is account-wide via settleCoin, no symbol
          filter, so it discovers every open position without pre-registration.
        - limit_id=GET_LIMIT_ID (global) is mandatory: per-pair limit ids only
          exist for pairs known at connector construction; letting _api_request
          derive a per-pair id crashes the throttler with
          AttributeError: NoneType object has no attribute weight.
        """
        from decimal import Decimal

        import hummingbot.connector.derivative.bybit_perpetual.bybit_perpetual_constants as bybit_constants
        from hummingbot.connector.derivative.position import Position
        from hummingbot.core.data_type.common import PositionSide

        resp = await connector._api_get(
            path_url=bybit_constants.GET_POSITIONS_PATH_URL,
            params={"category": "linear", "settleCoin": "USDT"},
            is_auth_required=True,
            limit_id=bybit_constants.GET_LIMIT_ID,
            trading_pair="BTC-USDT",
        )
        result = resp.get("result", {}) if isinstance(resp, dict) else {}

        fresh = {}
        for data in result.get("list", []):
            ex_symbol = data.get("symbol")
            if not ex_symbol:
                continue
            try:
                size = Decimal(str(data.get("size", "0") or "0"))
            except Exception:
                continue
            if size == 0:
                continue
            try:
                pair = await connector.trading_pair_associated_to_exchange_symbol(ex_symbol)
            except Exception:
                logger.warning(f"bybit position refresh: unknown symbol {ex_symbol}, skipping")
                continue
            side = PositionSide.LONG if data.get("side") == "Buy" else PositionSide.SHORT
            pos_key = connector._perpetual_trading.position_key(pair, side)
            fresh[pos_key] = Position(
                trading_pair=pair,
                position_side=side,
                unrealized_pnl=Decimal(str(data.get("unrealisedPnl", "0") or "0")),
                entry_price=Decimal(str(data.get("avgPrice", "0") or "0")),
                amount=size * (Decimal("-1.0") if side == PositionSide.SHORT else Decimal("1.0")),
                leverage=Decimal(str(data.get("leverage", "1") or "1")),
            )

        # Drop stale cached positions no longer open on the exchange, then set fresh.
        for key in list(connector._perpetual_trading.account_positions.keys()):
            if key not in fresh:
                connector._perpetual_trading.remove_position(key)
        for key, pos in fresh.items():
            connector._perpetual_trading.set_position(key, pos)

    async def get_account_positions(self, account_name: str, connector_name: str) -> List[Dict]:
        """
        Get current positions for a specific perpetual connector.

        Args:
            account_name: Name of the account
            connector_name: Name of the connector (must be perpetual)

        Returns:
            List of position dictionaries

        Raises:
            HTTPException: If account/connector not found or not perpetual
        """
        connector = await self._get_perpetual_connector(account_name, connector_name)

        if not hasattr(connector, 'account_positions'):
            raise HTTPException(status_code=400, detail=f"Connector '{connector_name}' does not support position tracking")

        try:
            # Force position update to ensure current market prices are used.
            # bybit_perpetual uses a direct exchange-wide refresh (see
            # _refresh_bybit_positions_from_exchange docstring) because
            # _update_positions() is a silent no-op on freshly-created
            # connectors and its WS-push fallback caches garbage PnL.
            if connector_name == "bybit_perpetual":
                await self._refresh_bybit_positions_from_exchange(connector)
            else:
                await connector._update_positions()

            positions = []
            raw_positions = connector.account_positions

            for trading_pair, position_info in raw_positions.items():
                # Convert position data to dict format
                position_dict = {
                    "account_name": account_name,
                    "connector_name": connector_name,
                    "trading_pair": position_info.trading_pair,
                    "side": position_info.position_side.name if hasattr(position_info, 'position_side') else "UNKNOWN",
                    "amount": float(position_info.amount) if hasattr(position_info, 'amount') else 0.0,
                    "entry_price": float(position_info.entry_price) if hasattr(position_info, 'entry_price') else None,
                    "unrealized_pnl": float(position_info.unrealized_pnl) if hasattr(position_info, 'unrealized_pnl') else None,
                    "leverage": float(position_info.leverage) if hasattr(position_info, 'leverage') else None,
                }

                # Only include positions with non-zero amounts
                if position_dict["amount"] != 0:
                    positions.append(position_dict)

            return positions

        except Exception as e:
            logger.error(f"Failed to get positions for {connector_name}: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to get positions: {str(e)}")
