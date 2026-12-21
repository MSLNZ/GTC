"""Custom type annotations."""

from __future__ import annotations

from typing import Literal, TypeAlias

import numpy as np

ElementaryUid: TypeAlias = tuple[int, int]
"""Unique ID for an elementary uncertain number.

The tuple is composed of the context's ID and an incremented counter value.
"""

IntermediateUid: TypeAlias = tuple[int, int, Literal[0]]
"""Unique ID for an intermediate uncertain number.

The tuple is composed of the context's ID, an incremented counter value and 0.
"""

NDArray1D: TypeAlias = np.ndarray[tuple[int], np.dtype[np.number]]
"""A 1-d numpy :class:`~numpy.ndarray`."""

NDArray2D: TypeAlias = np.ndarray[tuple[int, int], np.dtype[np.number]]
"""A 2-d numpy :class:`~numpy.ndarray`."""
