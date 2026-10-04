"""
MartingaleDCAExecutorConfig — kept in its own module (no executor imports).

Why a separate file: the stock `ExecutorInfo` model
(hummingbot/strategy_v2/models/executors_info.py) validates `config` with a
pydantic *discriminated union* on `type`. `martingale_executor` was never in
that union, so every `executor.executor_info` call raised
`ValidationError: Input tag 'martingale_executor' ... does not match any of the
expected tags` — that fired the WS push loops every ~2s and made
GET /executors/{id} 500 forever.

The fix adds this config to `AnyExecutorConfig` (Dockerfile RUN patch). That
module cannot import `martingale_executor.py` directly: martingale_executor ->
dca_executor -> executor_base -> executors_info would be a circular import.
This file depends only on dca_executor.data_types, which does not import
executors_info, so it is safe to import from there.

COPY'd into the image next to martingale_executor.py (see Dockerfile).
"""

from typing import Literal

from hummingbot.strategy_v2.executors.dca_executor.data_types import DCAExecutorConfig


class MartingaleDCAExecutorConfig(DCAExecutorConfig):
    type: Literal["martingale_executor"] = "martingale_executor"
