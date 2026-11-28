"""Public smoke tests for threshold secret sharing."""

from __future__ import annotations

import pytest

from shamir import batch_combine, check_shares, combine, split

SECRET = b"alpha-secret-001"
FIELD = (1 << 127) - 1


def _rng(modulus: int) -> int:
    return 424242 % modulus


def test_no_share_equals_the_secret() -> None:
    shares = split(SECRET, 5, 3, _rng)
    secret_int = int.from_bytes(SECRET, "big")
    assert all(share["y"] != secret_int for share in shares)


def test_threshold_above_share_count_is_rejected() -> None:
    with pytest.raises(ValueError):
        split(SECRET, 3, 5, _rng)


def test_too_few_shares_do_not_produce_a_secret() -> None:
    shares = split(SECRET, 5, 3, _rng)
    with pytest.raises(ValueError):
        combine(shares[:2])


def test_coordinates_outside_the_field_are_rejected() -> None:
    shares = split(SECRET, 5, 3, _rng)
    tampered = dict(shares[0], y=shares[0]["y"] + FIELD)
    with pytest.raises(ValueError):
        combine([tampered, shares[1], shares[2]])


def test_duplicate_coordinates_are_rejected() -> None:
    shares = split(SECRET, 5, 3, _rng)
    duplicate = dict(shares[1], x=shares[0]["x"])
    with pytest.raises(ValueError):
        combine([shares[0], duplicate, shares[2]])