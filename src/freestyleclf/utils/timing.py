from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from typing import Iterator


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    payload: dict[str, float] = {}
    start = perf_counter()
    try:
        yield payload
    finally:
        payload["seconds"] = perf_counter() - start
