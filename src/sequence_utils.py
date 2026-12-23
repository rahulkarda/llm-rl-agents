"""
Sequence processing utilities for trajectory analysis and windowing operations.
"""
from typing import List, Any


def sliding_window(items: List[Any], size: int, step: int = 1) -> List[List[Any]]:
    """
    Generate sliding windows of fixed length over a sequence.

    Args:
        items: Input sequence.
        size: Length of each window (must be >= 1).
        step: Stride between starting indices (must be >= 1).

    Returns:
        List of windows, where each window is a sublist of length `size`.
    """
    if size <= 0:
        raise ValueError("Window size must be greater than 0.")
    if step <= 0:
        raise ValueError("Step size must be greater than 0.")
    if not items or len(items) < size:
        return []
    return [list(items[i : i + size]) for i in range(0, len(items) - size + 1, step)]
