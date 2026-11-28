"""Threshold secret sharing over a 127 bit Mersenne prime field.

Sharing evaluates a random polynomial of degree ``k - 1`` at the coordinates
``1..n`` (never at ``0``, so no share ever holds the constant term, which is
the secret); combination rebuilds the constant term with Lagrange
interpolation over the prime field.  Shares are plain mappings with ``x``,
``y`` and ``k``.

Every rejection raised by :func:`combine` uses the same error text
(``"invalid shares"``) and never embeds share or secret material.  All
validation happens before interpolation, so an under-threshold or malformed
attempt never produces a partial result.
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
    # ``bool`` is a subclass of ``int`` but is never a valid coordinate.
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
        # Never echo the secret (or any derivative of it) in an error.
        raise ValueError("secret value must be smaller than the field modulus")
    if not _is_int(n) or not _is_int(k) or not (_MIN_K <= k <= n <= _MAX_N):
        raise ValueError("threshold parameters must satisfy 2 <= k <= n <= 255")
    coefficients = [secret_int]
    for _ in range(k - 1):
        coefficients.append(rng(_P) % _P)
    shares: List[Dict[str, int]] = []
    # Coordinates start at 1: f(0) is the secret and must never be handed out.
    for x in range(1, n + 1):
        shares.append({"x": x, "y": _evaluate(coefficients, x), "k": k})
    return shares


def _validated_points(
    shares: Iterable[Mapping[str, Any]],
) -> Tuple[List[Tuple[int, int]], int]:
    """Validate a share set and return its points plus the shared threshold.

    Every malformed input raises :class:`ValueError` with the same text so
    callers cannot distinguish failure modes from the message and no partial
    result is ever returned.
    """
    if not isinstance(shares, (list, tuple)) or not shares:
        raise ValueError(_INVALID)
    points: List[Tuple[int, int]] = []
    thresholds: List[int] = []
    seen_x: set[int] = set()
    for share in shares:
        if not isinstance(share, Mapping):
            raise ValueError(_INVALID)
        x = share.get("x")
        y = share.get("y")
        threshold = share.get("k")
        if not _is_int(x) or not _is_int(y) or not _is_int(threshold):
            raise ValueError(_INVALID)
        # Coordinates must be distinct positive integers strictly below the
        # field modulus; y values must live inside the field.
        if x <= 0 or x >= _P or x in seen_x or not (0 <= y < _P):
            raise ValueError(_INVALID)
        if threshold < _MIN_K:
            raise ValueError(_INVALID)
        seen_x.add(x)
        thresholds.append(threshold)
        points.append((x, y))
    # Every share must carry the same threshold.
    threshold = thresholds[0]
    if any(value != threshold for value in thresholds[1:]):
        raise ValueError(_INVALID)
    # At least ``threshold`` shares are required, and validation must finish
    # before any interpolation takes place.
    if len(points) < threshold:
        raise ValueError(_INVALID)
    return points, threshold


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
    points, _threshold = _validated_points(shares)
    secret = _interpolate_at_zero(points)
    return secret.to_bytes(_SECRET_LEN, "big")


def check_shares(shares: Sequence[Mapping[str, Any]], k: int) -> List[str]:
    """Report the problems found in a candidate share set."""
    if not isinstance(shares, (list, tuple)):
        return ["not-a-share"]
    problems: List[str] = []
    count = 0
    seen_x: set[int] = set()
    thresholds: List[int] = []
    for share in shares:
        if not isinstance(share, Mapping):
            problems.append("not-a-share")
            continue
        x = share.get("x")
        y = share.get("y")
        threshold = share.get("k")
        if not _is_int(x) or not _is_int(y):
            problems.append("not-a-share")
            continue
        count += 1
        if x == 0:
            problems.append("x-zero")
        if x < 0:
            problems.append("x-negative")
        if x >= _P:
            problems.append("x-too-large")
        if x in seen_x:
            problems.append("duplicate-x")
        seen_x.add(x)
        if not (0 <= y < _P):
            problems.append("y-too-large")
        if _is_int(threshold):
            thresholds.append(threshold)
        else:
            problems.append("threshold-mismatch")
    if thresholds:
        if len(set(thresholds)) != 1 or thresholds[0] != k:
            problems.append("threshold-mismatch")
    if count < k:
        problems.append("insufficient-shares")
    return problems


def batch_combine(items: Sequence[Sequence[Mapping[str, Any]]]) -> List[bytes]:
    """Recover the secret of every share set in a batch.

    Each item is interpolated on its own; shares from one batch never leak
    into the next one.
    """
    return [combine(item) for item in items]
