# Stage 1: Builder stage
FROM continuumio/miniconda3 AS builder

# Install build dependencies
RUN apt-get update && \
    apt-get install -y python3-dev gcc g++ build-essential && \
    rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /build

# Copy only the environment file first (for better layer caching)
COPY environment.yml .

# Create the conda environment
RUN conda env create -f environment.yml && \
    conda clean -afy && \
    rm -rf /root/.cache/pip/*

# Stage 2: Runtime stage
FROM continuumio/miniconda3

# Install only runtime dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy the conda environment from builder
COPY --from=builder /opt/conda/envs/hummingbot-api /opt/conda/envs/hummingbot-api

# Set the working directory
WORKDIR /hummingbot-api

# Copy only necessary application files
# version.py: upstream now reads VERSION from this module (main.py / routers/system.py
# both `from version import VERSION`) — added 2026-12 sync, must ship with the image.
COPY main.py version.py config.py deps.py ./
COPY models ./models
COPY routers ./routers
COPY services ./services
COPY utils ./utils
COPY database ./database
COPY bots/controllers ./bots/controllers
COPY bots/scripts ./bots/scripts

# Add the custom MartingaleDCAExecutor as a NEW module alongside the stock
# dca_executor.py (stock is left untouched). It is registered under the
# "martingale_executor" key in services/executor_service.py.
COPY patches/martingale_executor.py /opt/conda/envs/hummingbot-api/lib/python3.12/site-packages/hummingbot/strategy_v2/executors/dca_executor/martingale_executor.py
COPY patches/martingale_data_types.py /opt/conda/envs/hummingbot-api/lib/python3.12/site-packages/hummingbot/strategy_v2/executors/dca_executor/martingale_data_types.py

# Replace the stock bybit_perpetual_derivative.py: fixes a dimensionally-wrong
# unrealized_pnl formula in the WS position-update path (was multiplying the
# entry-cost term by leverage, producing garbage like -$26k on a real +$2k
# position). See the FIX comment inside the file for the full explanation and
# why this is confirmed present, unfixed, in upstream hummingbot/hummingbot
# master. Paired with the position-cache fix in services/perpetual_trading_service.py.
COPY patches/bybit_perpetual_derivative.py /opt/conda/envs/hummingbot-api/lib/python3.12/site-packages/hummingbot/connector/derivative/bybit_perpetual/bybit_perpetual_derivative.py

# Replace the stock hyperliquid_perpetual_derivative.py. Two related defects,
# both of which turned a rate-limited fetch into "your position closed":
#
#  1. _fetch_and_cache_hip3_market_data() set self._dex_markets = [] and THEN
#     awaited several network calls. _update_positions() iterates that same
#     list, so any position read landing in that window queried zero dexes.
#  2. _update_positions() swallowed per-dex fetch failures at debug level and
#     then unconditionally pruned every cached position the fetch had not
#     returned — deleting live HIP-3 positions and answering HTTP 200.
#
# Together these produced healthy-looking 200 responses that silently omitted
# open positions (measured 15/45, then 3/30 after a partial fix), which the
# trading engine correctly read as "flat" and nearly archived a live 5.098
# ORCL position on. Now the dex list is published atomically and a position is
# only pruned if the fetch actually covered its venue.
COPY patches/hyperliquid_perpetual_derivative.py /opt/conda/envs/hummingbot-api/lib/python3.12/site-packages/hummingbot/connector/derivative/hyperliquid_perpetual/hyperliquid_perpetual_derivative.py

# Register martingale_executor in the ExecutorConfigBase Literal type so pydantic
# doesn't reject the type discriminator and break the WS push loop.
RUN python3 -c "\
path='/opt/conda/envs/hummingbot-api/lib/python3.12/site-packages/hummingbot/strategy_v2/executors/data_types.py'; \
src=open(path).read(); \
old='type: Literal[\"position_executor\", \"dca_executor\", \"grid_executor\", \"order_executor\",\n                  \"xemm_executor\", \"arbitrage_executor\", \"twap_executor\", \"lp_executor\"]'; \
new='type: Literal[\"position_executor\", \"dca_executor\", \"grid_executor\", \"order_executor\",\n                  \"xemm_executor\", \"arbitrage_executor\", \"twap_executor\", \"lp_executor\",\n                  \"martingale_executor\"]'; \
open(path,'w').write(src.replace(old,new)); \
print('data_types patched') \
"

# Add MartingaleDCAExecutorConfig to ExecutorInfo's discriminated union.
# The Literal patch above only lets the *config* accept the type string;
# ExecutorInfo.config is a separate `Union[...] Field(discriminator="type")`
# that never listed martingale, so every executor.executor_info raised
# ValidationError ("Input tag 'martingale_executor' ... does not match") —
# WS push loops errored every ~2s and GET /executors/{id} always 500'd.
RUN python3 -c "\
path='/opt/conda/envs/hummingbot-api/lib/python3.12/site-packages/hummingbot/strategy_v2/models/executors_info.py'; \
src=open(path).read(); \
old='TWAPExecutorConfig, LPExecutorConfig]'; \
assert src.count(old) == 1, 'AnyExecutorConfig union not found - upstream may have changed'; \
imp='from hummingbot.strategy_v2.executors.dca_executor.martingale_data_types import MartingaleDCAExecutorConfig\n'; \
src=src.replace(old, 'TWAPExecutorConfig, LPExecutorConfig, MartingaleDCAExecutorConfig]'); \
anchor='from hummingbot.strategy_v2.executors.dca_executor.data_types import DCAExecutorConfig\n'; \
assert anchor in src, 'DCAExecutorConfig import anchor not found'; \
src=src.replace(anchor, anchor + imp); \
open(path,'w').write(src); \
print('executors_info union patched') \
"

# Disable Hyperliquid builder-fee injection: BUILDER_SUPPORTED=True makes every order carry
# a builder-fee field that Hyperliquid rejects until the wallet does a one-time on-chain
# approveBuilderFee signature. The fee (0.1bps) benefits Hummingbot Foundation, not us, so
# skipping it entirely avoids the approval step and its extra failure mode for new wallets.
RUN python3 -c "\
path='/opt/conda/envs/hummingbot-api/lib/python3.12/site-packages/hummingbot/connector/derivative/hyperliquid_perpetual/hyperliquid_perpetual_constants.py'; \
src=open(path).read(); \
old='BUILDER_SUPPORTED = True'; \
new='BUILDER_SUPPORTED = False'; \
assert old in src, 'BUILDER_SUPPORTED = True not found - upstream may have changed'; \
open(path,'w').write(src.replace(old,new)); \
print('hyperliquid builder fee disabled') \
"

# Create necessary directories
RUN mkdir -p bots/instances bots/conf bots/credentials bots/data bots/archived

# SECURITY (2026-07-24): run as a non-root user instead of the image's
# default root. miniconda3's base image has no built-in non-root user, so
# create one explicitly at uid/gid 1000 — matching the host's `hermes` user,
# which already owns the bind-mounted ./bots directory, so no chown of the
# conda env / app files is needed beyond what's created here.
RUN groupadd -g 1000 hbapi && useradd -u 1000 -g 1000 -m hbapi && \
    chown -R hbapi:hbapi /hummingbot-api /opt/conda/envs/hummingbot-api
USER hbapi

# Expose port
EXPOSE 8000

# Set environment variables to ensure conda env is used
ENV PATH="/opt/conda/envs/hummingbot-api/bin:$PATH"
ENV CONDA_DEFAULT_ENV=hummingbot-api

# Run the application
ENTRYPOINT ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
