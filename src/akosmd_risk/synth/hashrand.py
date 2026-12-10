"""Random numbers tied to rows, for the export layer (design section 7b).

The care layer gives each member their own random stream. The export works on
whole tables at once (millions of home readings), so instead each random number
is a hash of (seed, purpose, member, row). That gives the same guarantees:

- a row's mess depends only on that row, never on how many other rows or
  members there are, so adding members leaves existing rows unchanged;
- a new purpose (a new kind of mess) never changes the numbers of old ones;
- it is fast, because hashing is a few integer operations on whole columns.

The hash is SplitMix64's finaliser, a standard, well-tested way to turn one
64-bit integer into another that looks random. Integer arithmetic on uint64
wraps around at 2**64, which is what the hash expects.
"""
from __future__ import annotations

import zlib

import numpy as np

_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)


def _mix(x: np.ndarray) -> np.ndarray:
    """SplitMix64 finaliser: scrambles every bit of x into every bit of the result."""
    x = x ^ (x >> np.uint64(30))
    x = x * _M1
    x = x ^ (x >> np.uint64(27))
    x = x * _M2
    return x ^ (x >> np.uint64(31))


class RowRandom:
    """Random numbers for a set of rows, each identified by (member key, row key).

    `member` and `row` are integer arrays of the same length; together they
    must identify a row uniquely and stay the same when other rows are added.
    """

    def __init__(self, seed: int, table: str, member, row):
        self.table = table
        self.seed = int(seed)
        member = np.asarray(member, dtype=np.int64).astype(np.uint64)
        row = np.asarray(row, dtype=np.int64).astype(np.uint64)
        with np.errstate(over="ignore"):
            self._key = _mix(_mix(member * _GOLDEN + np.uint64(1)) ^ (row * _GOLDEN + np.uint64(2)))

    def __len__(self) -> int:
        return len(self._key)

    def bits(self, purpose: str) -> np.ndarray:
        """64 random bits per row for this purpose."""
        name = f"{self.table}/{purpose}".encode("utf-8")
        base = np.uint64((self.seed * 0x100000001B3 + zlib.crc32(name)) % 2**64)
        with np.errstate(over="ignore"):
            return _mix(self._key ^ _mix(np.full(1, base, dtype=np.uint64)))

    def uniform(self, purpose: str) -> np.ndarray:
        """Uniform numbers in [0, 1), one per row (53 random bits each, like numpy's)."""
        return (self.bits(purpose) >> np.uint64(11)).astype(np.float64) * 2.0 ** -53

    def chance(self, purpose: str, p) -> np.ndarray:
        """True with probability p (a number or one per row)."""
        return self.uniform(purpose) < p

    def integers(self, purpose: str, low: int, high: int) -> np.ndarray:
        """Integers from low up to but not including high."""
        return low + np.floor(self.uniform(purpose) * (high - low)).astype(np.int64)

    def between(self, purpose: str, low: float, high: float) -> np.ndarray:
        return low + self.uniform(purpose) * (high - low)

    def choice(self, purpose: str, options) -> np.ndarray:
        """One of the options per row, equally likely."""
        options = np.asarray(options, dtype=object)
        return options[self.integers(purpose, 0, len(options))]

    def hex_id(self, purpose: str, length: int = 10) -> np.ndarray:
        """Opaque upper-case hexadecimal IDs (unique with near certainty; callers check)."""
        bits = self.bits(purpose)
        return np.array([f"{b:016X}"[:length] for b in bits.tolist()], dtype=object)
