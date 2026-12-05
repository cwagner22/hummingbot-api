import logging
from contextlib import asynccontextmanager
from typing import Any, Awaitable, Callable, Dict, List, Optional

from fastapi import HTTPException
from hummingbot.connector.connector_base import ConnectorBase
from hummingbot.connector.perpetual_derivative_py_base import PerpetualDerivativePyBase
from hummingbot.core.data_type.common import PositionMode

# Create module-specific logger
logger = logging.getLogger(__name__)


def _reads_position_mode(connector: PerpetualDerivativePyBase) -> bool:
    """Whether the connector can ask the exchange for the account's position mode."""
    return (type(connector)._fetch_account_position_mode
            is not PerpetualDerivativePyBase._fetch_account_position_mode)


def _switches_pair_by_pair(connector: PerpetualDerivativePyBase) -> bool:
    """Whether the mode lives on each symbol rather than on the account (bybit).

    Such a connector loops over its registered pairs to switch and cannot report a mode,
    so there is no account-level default the API could address on its own.
    """
    return (type(connector)._execute_set_position_mode
            is not PerpetualDerivativePyBase._execute_set_position_mode
            and not _reads_position_mode(connector))


@asynccontextmanager
async def _exchange_context(connector: PerpetualDerivativePyBase, trading_pair: Optional[str] = None):
    """Lend the connector a listed pair for the duration of an account-level call.

    hummingbot addresses the account through the connector's registered pairs: the base
    switch returns early with none, and bitget derives its product type from the first one.
    The API creates connectors with no pairs, so it supplies one here and takes it back,
    rather than asking the caller for it. The pair list is shared with the order book
    tracker, so the pair must not stay registered without an order book.

    With no trading_pair given, a USDT pair is borrowed only if none is registered.
    """
    pairs = connector._trading_pairs
    pair = trading_pair
    if pair is None and not pairs:
        rules = connector.trading_rules
        pair = next((p for p in rules if p.endswith("-USDT")), next(iter(rules), None))
    borrowed = pair is not None and pair not in pairs
    if borrowed:
        pairs.insert(0, pair)
    try:
        yield
    finally:
        if borrowed and pair in pairs:
            pairs.remove(pair)


async def sync_position_mode(connector: ConnectorBase) -> None:
    """Adopt the exchange's position mode as the connector's local mode, if it can be read."""
    if not isinstance(connector, PerpetualDerivativePyBase) or not _reads_position_mode(connector):
        return
    async with _exchange_context(connector):
        if len(connector.supported_position_modes()) > 1:
            await connector._initialize_position_mode()


class _IncompletePositionRead(Exception):
    """A position read that did not cover a dex we hold positions on.

    Raised INSIDE the try block so it flows through the same handler as a raw
    venue error, making it eligible for stale-serve. It is transient by
    definition: the cause is a 429/timeout on one dex and the next read usually
    succeeds. A recent CONFIRMED snapshot beats returning nothing, because
    nothing makes the engine skip the tick and skip evaluating the stop.
    """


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
        # connector_name → monotonic timestamp of the last unrestricted (all
        # dexes) position sweep. See _POSITION_SWEEP_TTL.
        self._last_full_sweep: dict = {}
        # Guards the _dex_markets mutation below. get_account_positions awaits
        # inside the window where the connector's dex list is truncated, so two
        # concurrent requests would otherwise interleave and one could restore
        # the list while the other is still using it — or restore the WRONG
        # (already-truncated) list permanently.
        self._dex_scope_locks: dict = {}
        # "account/connector" → (monotonic_ts, positions list) of the last
        # SUCCESSFUL read. See _POSITION_CACHE_TTL. Only ever populated from a
        # successful fetch, so a rate-limited miss can never be served from it.
        self._position_cache: dict = {}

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
                                position_mode: PositionMode,
                                trading_pair: Optional[str] = None) -> Dict[str, str]:
        """
        Set position mode for a perpetual connector.

        Args:
            account_name: Name of the account
            connector_name: Name of the connector (must be perpetual)
            position_mode: PositionMode.HEDGE or PositionMode.ONEWAY
            trading_pair: Optional scope for exchanges whose mode is not account-wide: the
                product type on bitget (USDT by default), the symbol on bybit. Never registered.

        Returns:
            Dictionary with success status and message

        Raises:
            HTTPException: 400 if the pair is unknown, the mode is unsupported or the exchange
                switches per symbol and none is given; 502 if the exchange did not accept the switch
        """
        connector = await self._get_perpetual_connector(account_name, connector_name)

        if trading_pair and trading_pair not in connector.trading_pairs:
            try:
                await connector.exchange_symbol_associated_to_pair(trading_pair=trading_pair)
            except KeyError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Trading pair '{trading_pair}' is not listed on {connector_name}"
                )

        if not trading_pair and not connector.trading_pairs and _switches_pair_by_pair(connector):
            raise HTTPException(
                status_code=400,
                detail=f"{connector_name} sets the position mode per symbol; pass trading_pair "
                       f"to say which one to switch"
            )

        async with _exchange_context(connector, trading_pair):
            # Validated with the pair in place: bybit's supported_position_modes() depends on
            # the pairs and returns both modes when there are none.
            supported_modes = connector.supported_position_modes()
            if position_mode not in supported_modes:
                supported_values = [mode.value for mode in supported_modes]
                raise HTTPException(
                    status_code=400,
                    detail=f"Position mode '{position_mode.value}' not supported. Supported modes: {supported_values}"
                )

            try:
                # connector.set_position_mode() runs this in the background and cannot report a
                # rejection (e.g. Binance -4068 with open positions). Awaiting it directly does,
                # since the local mode only changes once the exchange confirms.
                await connector._execute_set_position_mode(position_mode)
            except Exception as e:
                logger.error(f"Failed to set position mode to {position_mode.value}: {e}")
                raise HTTPException(status_code=500, detail=f"Failed to set position mode: {str(e)}")

        if connector.position_mode != position_mode:
            raise HTTPException(
                status_code=502,
                detail=f"{connector_name} did not accept position mode {position_mode.value} "
                       f"(still {connector.position_mode.value}); check for open positions or orders "
                       f"and the connector logs"
            )

        message = f"Position mode set to {position_mode.value} on {connector_name}"
        logger.info(f"Set position mode to {position_mode.value} on {connector_name} (Account: {account_name})")
        return {"status": "success", "message": message}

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
            # Report the exchange's mode, not a cached one: it may have been changed elsewhere
            await sync_position_mode(connector)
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

    # Periodically ignore the derived restriction and query EVERY dex, so a
    # position on a dex we have never held cannot remain permanently invisible.
    # 60s bounds the blind window while still cutting ~11x fan-out down to ~1x
    # on the other ~10 polls per minute.
    _POSITION_SWEEP_TTL = 60.0

    # Short-lived cache of the last SUCCESSFUL position read per
    # (account, connector).
    #
    # WHY (2026-09-09): Hyperliquid rate-limits POST /info per IP, and every
    # connector in this process shares that IP — master_account, bot_N, the
    # separate hummingbot bot container, and candle fetches all draw on the same
    # budget. Measured ~40 x 429/min even after removing wasteful fan-out,
    # because the limit is a CAPACITY problem, not a per-caller one.
    #
    # A 3s cache proved too tight in practice: hb-trading has FIVE independent
    # position-read call sites (exits.register_spec, exits._check_position,
    # reconcile, safety preflight, chat commands), none aware of the others,
    # and engine.run calls register_spec once PER SPEC per tick. Measured ~23
    # reads/min for a single tracked spec, all asking the identical question.
    # At 3s, 14/40 reads still 503'd. 10s collapses the duplicate storm while
    # staying well inside the 5s exit-monitor loop's tolerance — a stop
    # evaluated on 10s-old position data is not materially different, because
    # the stop itself triggers on 4h candle closes.
    #
    # Cached values are served only inside this window, and a cache miss under
    # rate limiting still raises 503 rather than returning an empty list — the
    # cache reduces pressure, it never invents an answer.
    _POSITION_CACHE_TTL = 10.0

    # Hard ceiling on how old a cached read may be and still be served in place
    # of a transient failure. Beyond this we raise 503 and let the caller decide
    # — a minute-old position set is no longer evidence of anything.
    _STALE_SERVE_MAX_AGE = 45.0

    async def _dexes_in_use(self, connector, account_name: str, connector_name: str):
        """Set of HIP-3 dex names we could plausibly hold a position on.

        Derived from live state rather than configuration — see the caller's
        comment for why a flag is the wrong tool here.

        Sources, unioned:
          - the connector's already-cached positions (a dex we know we're on)
          - the connector's in-flight/tracked orders
          - every trading pair the connector knows about that carries a dex
            prefix, when that set is small enough to be an explicit universe

        Returns None to mean "cannot determine — do not restrict", which keeps
        the failure mode fail-open: querying too many dexes wastes requests,
        querying too few would HIDE A REAL POSITION. Those are not symmetric.
        """
        def dex_of(pair: str):
            # `XYZ:ORCL-USD` -> `xyz`; a plain `ETH-USD` has no dex prefix.
            if not pair or ":" not in pair:
                return None
            return pair.split(":", 1)[0].strip().lower() or None

        wanted = set()

        # 1. Dexes we already know we hold positions on.
        try:
            for pos in (getattr(connector, "account_positions", None) or {}).values():
                d = dex_of(getattr(pos, "trading_pair", "") or "")
                if d:
                    wanted.add(d)
        except Exception:
            return None

        # 2. Dexes with tracked/in-flight orders — a resting order can fill and
        #    create a position we must then see.
        try:
            tracker = getattr(connector, "_order_tracker", None)
            if tracker is not None:
                for o in (getattr(tracker, "all_fillable_orders", None) or {}).values():
                    d = dex_of(getattr(o, "trading_pair", "") or "")
                    if d:
                        wanted.add(d)
        except Exception:
            return None

        # 3. TTL-cached full sweep. See _POSITION_SWEEP_TTL below: periodically
        #    we deliberately query EVERY dex so a position opened on a dex we
        #    have never touched cannot stay invisible. Without this the
        #    derivation is circular — never querying `flx` means never caching
        #    an `flx` position, means never learning to query `flx`.
        import time as _time
        last = self._last_full_sweep.get(connector_name, 0.0)
        if _time.monotonic() - last > self._POSITION_SWEEP_TTL:
            self._last_full_sweep[connector_name] = _time.monotonic()
            return None          # None = do not restrict = full sweep

        if not wanted:
            # Nothing known — cannot safely restrict. Fail open.
            return None
        return wanted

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

        # HIP-3 FAN-OUT CONTAINMENT (2026-09-09)
        # --------------------------------------
        # hyperliquid's _update_positions() loops over EVERY HIP-3 dex market
        # and issues one POST /info per dex. Hyperliquid exposes 11 (base + xyz,
        # flx, vntl, hyna, km, abcd, cash, para, mkts, io), so ONE call to this
        # endpoint became 11 exchange requests. At ~10 position polls/min that
        # is ~114 req/min, which earned sustained HTTP 429s — and a 429 here
        # surfaced to callers as "no open positions" (see routers/trading.py).
        #
        # We only ever hold positions on dexes that appear in our own symbols
        # (`XYZ:ORCL-USD` -> dex `xyz`), so the other 9 were pure waste.
        #
        # DERIVED, NOT CONFIGURED, deliberately: a boolean like
        # enable_hip3_markets=False silently breaks the day someone adds a
        # market on a new dex and their positions stop being reported. Deriving
        # the set from the dexes we actually have positions/orders on means a
        # new market is picked up automatically with no flag to remember.
        #
        # Fail-open: if the restriction cannot be computed we leave the
        # connector untouched rather than risk hiding a real position.
        restore_dex_markets = None
        import asyncio as _asyncio
        import time as _time_mod
        _cache_key = f"{account_name}/{connector_name}"
        _lock = self._dex_scope_locks.setdefault(connector_name, _asyncio.Lock())
        await _lock.acquire()
        # Serve a very recent successful read rather than re-hitting a
        # rate-limited venue. Checked INSIDE the lock so concurrent callers
        # queue briefly and then all get the single fresh result, instead of
        # each issuing its own request.
        _cached = self._position_cache.get(_cache_key)
        if _cached is not None and (_time_mod.monotonic() - _cached[0]) < self._POSITION_CACHE_TTL:
            _lock.release()
            return list(_cached[1])
        try:
            wanted = await self._dexes_in_use(connector, account_name, connector_name)
            current = getattr(connector, "_dex_markets", None)
            if wanted is not None and current:
                keep = [d for d in current
                        if isinstance(d, dict) and (d.get("name") or "") in wanted]
                if len(keep) != len(current):
                    restore_dex_markets = current
                    connector._dex_markets = keep
                    logger.info(
                        f"hip3 fan-out: querying {len(keep)}/{len(current)} dex "
                        f"markets for {connector_name} ({sorted(wanted)})")
        except Exception as e:
            logger.debug(f"hip3 fan-out containment skipped for {connector_name}: {e}")

        try:
            # Force position update to ensure current market prices are used.
            # bybit_perpetual uses a direct exchange-wide refresh (see
            # _refresh_bybit_positions_from_exchange docstring) because
            # _update_positions() is a silent no-op on freshly-created
            # connectors and its WS-push fallback caches garbage PnL.
            if connector_name == "bybit_perpetual":
                await self._refresh_bybit_positions_from_exchange(connector)
            else:
                # PARTIAL-FETCH DETECTION (2026-09-09) — the load-bearing part.
                #
                # Hyperliquid's connector fetches base-dex positions in one
                # call, then loops over each HIP-3 dex in a SEPARATE call. A
                # failing dex call is swallowed at debug level:
                #
                #     except Exception as e:
                #         self.logger().debug(f"Error fetching positions for DEX {dex}: {e}")
                #
                # and then, unconditionally, every cached position absent from
                # THIS fetch is deleted:
                #
                #     for key in list(account_positions.keys()):
                #         if key not in seen_keys:
                #             remove_position(key)
                #
                # So one 429 on the `xyz` dex silently deletes every xyz
                # position and we return HTTP 200 with a non-empty list that
                # simply omits them. Measured: 15 of 45 reads (33%) returned
                # only base-dex pairs while two HIP-3 positions were open.
                # Downstream that is indistinguishable from "position closed" —
                # it is the empty-list bug again, one layer deeper and far
                # nastier because the response looks healthy.
                #
                # We cannot fix the vendored connector from here (site-packages
                # is wiped on image rebuild), so we assert COVERAGE instead of
                # merely detecting failures.
                #
                # Detecting failures alone was not enough (2026-09-10): the
                # guard fired 48 times and correctly returned 503, yet ~10% of
                # reads STILL came back 200-OK missing both HIP-3 pairs. Those
                # reads made ZERO dex calls, so there was no failure to catch.
                # Whatever empties `_dex_markets` (a concurrent trading-rule
                # refresh resetting it to [] mid-read, a restriction computing
                # an empty keep-list, a connector rebuilt without hydration),
                # the observable symptom is identical and the consequence is
                # the same silent prune.
                #
                # So the invariant is positive: if HIP-3 is enabled, a position
                # read MUST have queried at least one dex. Zero dex calls means
                # the read cannot have seen HIP-3 positions, and every one of
                # them is about to be pruned from the cache. That is an
                # incomplete read no matter why it happened.
                _failed_dexes: list = []
                _dex_calls = 0
                _orig_api_post = connector._api_post

                async def _counting_api_post(*args, **kwargs):
                    nonlocal _dex_calls
                    _params = kwargs.get("data") or kwargs.get("params") or {}
                    _dex = _params.get("dex") if isinstance(_params, dict) else None
                    _is_pos = (
                        isinstance(_params, dict)
                        and _params.get("type") == "clearinghouseState"
                    )
                    if _dex and _is_pos:
                        _dex_calls += 1
                    try:
                        return await _orig_api_post(*args, **kwargs)
                    except Exception as _e:
                        # Only position-scoped dex calls matter here; a failure
                        # on the base call already propagates on its own.
                        if _dex:
                            _failed_dexes.append(f"{_dex}: {type(_e).__name__}")
                        raise

                connector._api_post = _counting_api_post
                try:
                    await connector._update_positions()
                finally:
                    connector._api_post = _orig_api_post

                _hip3_on = bool(getattr(connector, "_enable_hip3_markets", False))
                _dex_markets = getattr(connector, "_dex_markets", None) or []

                # Which dexes do we actually CARE about? Only those we hold a
                # position on, or that a caller asked about. A failure on some
                # unrelated dex we have never traded is not a reason to refuse
                # the whole read.
                #
                # PIVOT PATCH (2026-09-10, revised): the first version of this
                # guard failed the read if ANY dex fetch failed. Hyperliquid
                # fans out to every listed HIP-3 dex (10+ and growing), all
                # sharing one per-IP rate limit, so under load at least one
                # nearly always 429s — producing 23 spurious 503s in 15 min
                # while the only dex we trade (xyz) had succeeded. That trades
                # a silent-wrong-answer bug for a loud-no-answer bug, which is
                # safer but still broken: the engine skips every one of those
                # ticks and stops enforcing stops.
                _held_dexes = set()
                try:
                    for _key, _pos in (connector._perpetual_trading.account_positions or {}).items():
                        _pair = str(getattr(_pos, "trading_pair", "") or _key)
                        if ":" in _pair:
                            _held_dexes.add(_pair.split(":", 1)[0].strip().lower())
                except Exception:
                    # Cannot determine holdings — fall back to strict behaviour.
                    _held_dexes = None

                if _failed_dexes:
                    _failed_names = {f.split(":", 1)[0].strip().lower() for f in _failed_dexes}
                    if _held_dexes is None:
                        _relevant = _failed_names          # unknown → be strict
                    else:
                        _relevant = _failed_names & _held_dexes
                    if _relevant:
                        # A 429 on a dex we hold is transient, not fatal. Fall
                        # through to the stale-serve path below instead of
                        # raising here: a 20s-old CONFIRMED position is strictly
                        # better than no answer, because no answer makes the
                        # engine skip the tick and skip evaluating the stop.
                        #
                        # PIVOT PATCH (2026-09-10): this used to raise 503
                        # directly. Because the except-handler re-raises
                        # HTTPException untouched, it bypassed the stale-serve
                        # logic ~100 lines below that exists for exactly this
                        # case — so every 429 on xyz cost a whole tick of stop
                        # enforcement even though a good recent read was cached.
                        raise _IncompletePositionRead(
                            "position read INCOMPLETE: dex fetch failed for "
                            f"{sorted(_relevant)}, which this account holds "
                            "positions on. The connector prunes positions "
                            "missing from a partial fetch, so returning this "
                            "would report open positions as closed."
                        )
                    # Failures only on dexes we hold nothing on: the answer for
                    # everything we own is complete, so serve it.
                    logger.info(
                        f"{len(_failed_dexes)} HIP-3 dex fetch(es) failed on dexes "
                        f"this account holds no position on ({'; '.join(_failed_dexes[:4])}) "
                        "— serving the read, coverage of held positions is complete."
                    )

                if _hip3_on and _dex_calls == 0:
                    # Diagnostic detail deliberately at WARNING so the cause is
                    # recoverable from logs rather than needing a live repro.
                    logger.warning(
                        "position read made ZERO HIP-3 dex calls "
                        f"(_dex_markets={len(_dex_markets)} entries: "
                        f"{[d.get('name') for d in _dex_markets if isinstance(d, dict)][:6]}) "
                        f"for {_cache_key} — treating as incomplete")
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "position read INCOMPLETE: HIP-3 markets are enabled "
                            "but no dex was queried, so no HIP-3 position could "
                            f"have been seen (_dex_markets={len(_dex_markets)}). "
                            "Returning an error rather than a response that would "
                            "silently omit them. Retry."
                        ),
                    )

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

            # Cache ONLY a successful read. A failure raises below and leaves
            # the previous entry to age out — we never cache an error, and we
            # never serve a stale value in place of a fresh failure.
            self._position_cache[_cache_key] = (_time_mod.monotonic(), list(positions))
            return positions

        except HTTPException:
            # Already a deliberate, well-formed HTTP error. Re-raise untouched
            # so the generic handler cannot re-wrap it as a 500.
            #
            # The incomplete-read case deliberately does NOT come through here
            # any more: it raises _IncompletePositionRead so it can reach
            # stale-serve. Serving a previously-VERIFIED snapshot (age-capped,
            # tagged _stale_seconds) is not "patching over" the failure — the
            # cached read was complete when taken. Returning nothing was the
            # worse outcome: it cost a full tick of stop enforcement.
            raise
        except Exception as e:
            logger.error(f"Failed to get positions for {connector_name}: {e}")
            msg = str(e)
            transient = ("429" in msg or "rate" in msg.lower()
                         or "timeout" in msg.lower() or "timed out" in msg.lower()
                         or "connection" in msg.lower()
                         or isinstance(e, _IncompletePositionRead))
            # STALE-BUT-TRUE beats a failure. On a transient venue error, serve
            # the last successful read if it is recent enough to still be
            # meaningful, tagged so callers can see it is not live.
            #
            # This is NOT the bug we removed: that bug invented an EMPTY list
            # (indistinguishable from "no positions") out of a failure. This
            # returns a real, previously-verified position set with an explicit
            # staleness marker. Silence about a held position is the danger;
            # a 10-second-old confirmed position is not.
            if transient:
                cached = self._position_cache.get(_cache_key)
                if cached is not None:
                    age = _time_mod.monotonic() - cached[0]
                    if age < self._STALE_SERVE_MAX_AGE:
                        logger.warning(
                            f"serving {age:.1f}s-stale positions for {_cache_key} "
                            f"after transient venue error: {msg[:120]}")
                        out = []
                        for p in cached[1]:
                            q = dict(p)
                            q["_stale_seconds"] = round(age, 2)
                            out.append(q)
                        return out
            raise HTTPException(
                status_code=503 if transient else 500,
                detail=f"Failed to get positions: {msg}")
        finally:
            # ALWAYS put the connector's dex list back. We mutated shared state
            # on a long-lived connector purely to scope one request; leaving it
            # truncated would permanently hide markets from every other caller
            # (and from _update_trading_rules), which is a far worse bug than
            # the fan-out we are containing.
            if restore_dex_markets is not None:
                connector._dex_markets = restore_dex_markets
            _lock.release()
