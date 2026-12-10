"""The one reading of a whole number that a count, a length, a period or an index is given as.

A whole number is what Python reads as an index (`operator.index`): an `int`, a NumPy integer, or
a NumPy array of no dimension that holds one. A bool is not, though Python reads `True` as 1: a
count given as `True` is a slip, not a 1. A NumPy bool and a float are not either. The number read
is Python's `int`, so that what a function stores, returns or saves past its boundary holds no
NumPy scalar. Each caller keeps its own bounds and its own message.
"""

from __future__ import annotations

import operator
from typing import SupportsIndex


def whole(value: object) -> int | None:
    """`value` as Python's `int` where it is a whole number and not a bool, and None where it is
    not."""
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        return None
    try:
        return operator.index(value)
    except TypeError:
        return None
