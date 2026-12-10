"""Shared station clocks; all values are nonnegative integer nanoseconds."""
from threading import Lock
from time import monotonic_ns
from typing import Protocol


class Clock(Protocol):
    def now_ns(self) -> int: ...


def check_ns(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError('time must be nonnegative integer ns')


class MonotonicClock:
    def now_ns(self) -> int:
        return monotonic_ns()


class VirtualClock:
    """Thread-safe manual clock; replay advances it without wall-clock sleeping."""
    def __init__(self, start_ns: int = 0):
        check_ns(start_ns)
        self._now = start_ns
        self._lock = Lock()

    def now_ns(self) -> int:
        with self._lock:
            return self._now

    def set(self, ns: int) -> None:
        check_ns(ns)
        with self._lock:
            if ns < self._now:
                raise ValueError('clock cannot go backwards')
            self._now = ns

    def advance(self, ns: int) -> None:
        check_ns(ns)
        with self._lock:
            self._now += ns
