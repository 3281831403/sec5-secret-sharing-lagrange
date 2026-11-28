"""Public interface for the sec5-secret-sharing-lagrange exercise."""

from .shamir import batch_combine, check_shares, combine, split

__all__ = ["split", "combine", "check_shares", "batch_combine"]