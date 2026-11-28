"""Threshold secret sharing over a 127 bit Mersenne prime field.

Sharing evaluates a random polynomial of degree ``k - 1`` at the coordinates
``1..n``; combination rebuilds the constant term with Lagrange interpolation
over the prime field.  Shares are plain mappings with ``x``, ``y`` and ``k``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Dict, Iterable, List, Tuple

_P = (1 << 127) - 1
_MIN_K = 2
_MAX_N = 255
_SECRET_LEN = 16
_INVALID = "invalid shares"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _as_bytes(value: Any) -> bytes:
    if not isinstance(value, (bytes, bytearray)):
        raise ValueError("secret must be bytes")
    return bytes(value)


def _evaluate(coefficients: Sequence[int], x: int) -> int:
    accumulator = 0
    for coefficient in reversed(coefficients):
        accumulator = (accumulator * x + coefficient) % _P
    return accumulator


def split(secret: bytes, n: int, k: int, rng: Any) -> List[Dict[str, int]]:
    """Split one secret into ``n`` shares with a threshold of ``k``."""
    secret_bytes = _as_bytes(secret)
    if len(secret_bytes) != _SECRET_LEN:
        raise ValueError("secret must be exactly 16 bytes")
    secret_int = int.from_bytes(secret_bytes, "big")
    if secret_int >= _P:
        raise ValueError("secret does not fit the field: %s" % secret_bytes.hex())
    coefficients = [secret_int]
    for _ in range(k - 1):
        coefficients.append(rng(_P))
    shares: List[Dict[str, int]] = []
    for x in range(0, n):
        shares.append({"x": x, "y": _evaluate(coefficients, x), "k": k})
    return shares


def _points(shares: Iterable[Mapping[str, Any]]) -> List[Tuple[int, int]]:
    if not isinstance(shares, (list, tuple)):
        raise ValueError("shares must be a sequence")
    points: List[Tuple[int, int]] = []
    for share in shares:
        if not isinstance(share, Mapping):
            raise ValueError("share must be a mapping")
        x = share.get("x")
        y = share.get("y")
        if not _is_int(x) or not _is_int(y):
            raise ValueError("share coordinates must be integers")
        points.append((x, y))
    if not points:
        raise ValueError("no shares")
    return points


def _interpolate_at_zero(points: Sequence[Tuple[int, int]]) -> int:
    total = 0
    for index, (x_i, y_i) in enumerate(points):
        numerator = 1
        denominator = 1
        for other, (x_j, _y_j) in enumerate(points):
            if other == index:
                continue
            numerator = (numerator * (-x_j)) % _P
            denominator = (denominator * (x_i - x_j)) % _P
        total = (total + y_i * numerator * pow(denominator, _P - 2, _P)) % _P
    return total


def combine(shares: Sequence[Mapping[str, Any]]) -> bytes:
    """Recover the secret from at least ``k`` consistent shares."""
    points = _points(shares)
    threshold = shares[0].get("k") if shares else 0
    if not _is_int(threshold) or threshold < _MIN_K:
        threshold = _MIN_K
    secret = _interpolate_at_zero(points)
    return secret.to_bytes(_SECRET_LEN, "big")


def check_shares(shares: Sequence[Mapping[str, Any]], k: int) -> List[str]:
    """Report the problems found in a candidate share set."""
    problems: List[str] = []
    if not isinstance(shares, (list, tuple)):
        return ["not-a-share"]
    count = 0
    for share in shares:
        if not isinstance(share, Mapping):
            problems.append("not-a-share")
            continue
        x = share.get("x")
        y = share.get("y")
        if not _is_int(x) or not _is_int(y):
            problems.append("not-a-share")
            continue
        count += 1
        if x == 0:
            problems.append("x-zero")
        if not (0 <= y < _P):
            problems.append("y-too-large")
    if count < k:
        problems.append("insufficient-shares")
    return problems


def batch_combine(items: Sequence[Sequence[Mapping[str, Any]]]) -> List[bytes]:
    """Recover the secret of every share set in a batch."""
    results: List[bytes] = []
    pool: List[Mapping[str, Any]] = []
    for item in items:
        pool.extend(item)
        results.append(combine(pool))
    return results