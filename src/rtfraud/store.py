"""Online feature state stores.

The feature engine keeps all of its state as small JSON-serializable dicts keyed by
entity (``card:42``, ``device:7``, ``uf:a:3`` ...). That keeps the store interface
to two calls, so the same engine code runs against a Python dict in tests and
benchmarks or against Redis in a multi-process deployment.
"""

from __future__ import annotations

import json
from typing import Any, Protocol

State = dict[str, Any]


class Store(Protocol):
    """Minimal key-value contract the feature engine needs."""

    def get(self, key: str) -> State | None: ...

    def put(self, key: str, value: State) -> None: ...


class InMemoryStore:
    """Process-local store. Default for tests, the benchmark and a single API worker."""

    def __init__(self) -> None:
        self._data: dict[str, State] = {}

    def get(self, key: str) -> State | None:
        return self._data.get(key)

    def put(self, key: str, value: State) -> None:
        self._data[key] = value

    def __len__(self) -> int:
        return len(self._data)


class RedisStore:
    """Redis-backed store, so several API workers share one view of each card and device.

    ``client`` is any object with redis-py's ``get``/``set`` (``redis.Redis`` or
    ``fakeredis.FakeRedis``). Install the extra with ``pip install -e ".[redis]"``.
    """

    def __init__(self, client: Any, prefix: str = "rtfraud:", ttl_seconds: int | None = None):
        self._r = client
        self._prefix = prefix
        self._ttl = ttl_seconds

    @classmethod
    def from_url(cls, url: str, **kwargs: Any) -> RedisStore:
        import redis  # optional dependency

        return cls(redis.Redis.from_url(url), **kwargs)

    def get(self, key: str) -> State | None:
        raw = self._r.get(self._prefix + key)
        return None if raw is None else json.loads(raw)

    def put(self, key: str, value: State) -> None:
        self._r.set(self._prefix + key, json.dumps(value, separators=(",", ":")), ex=self._ttl)
