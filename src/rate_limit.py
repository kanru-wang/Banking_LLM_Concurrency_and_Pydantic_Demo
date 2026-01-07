from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass
from threading import Condition
from typing import Deque


@dataclass
class SlidingWindowLimiter:
    """Limits total attempts per time window (attempts include retries).

    Design goal:
    - Each task blocks *only itself* while waiting for an attempt slot.
    """

    max_attempts: int
    window_seconds: float

    def __post_init__(self) -> None:
        self._timestamps: Deque[float] = deque()
        self._cv = Condition()

        self._async_lock = asyncio.Lock()
        self._async_timestamps: Deque[float] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def acquire(self) -> None:
        while True:
            with self._cv:
                now = time.monotonic()
                self._prune(now)
                if len(self._timestamps) < self.max_attempts:
                    self._timestamps.append(now)
                    return

                sleep_for = (self._timestamps[0] + self.window_seconds) - now
                if sleep_for < 0:
                    sleep_for = 0.01
            time.sleep(sleep_for)

    def _prune_async(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._async_timestamps and self._async_timestamps[0] <= cutoff:
            self._async_timestamps.popleft()

    async def acquire_async(self) -> None:
        while True:
            async with self._async_lock:
                now = time.monotonic()
                self._prune_async(now)
                if len(self._async_timestamps) < self.max_attempts:
                    self._async_timestamps.append(now)
                    return

                sleep_for = (self._async_timestamps[0] + self.window_seconds) - now
                if sleep_for < 0:
                    sleep_for = 0.01
            await asyncio.sleep(sleep_for)
