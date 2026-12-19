"""
Metric and evaluation utilities for RL agent performance tracking.

Functions:
- moving_average: Compute simple moving average over a sequence of numeric values.
- exponential_moving_average: Compute exponentially weighted moving average.
"""
from typing import List, Sequence, Union


def moving_average(values: Sequence[Union[int, float]], window_size: int = 5) -> List[float]:
    """
    Compute simple moving average with a specified window size.

    For initial elements where fewer than window_size elements are available,
    the average of all elements up to that point is returned.

    Args:
        values: Sequence of numeric values (e.g. episode rewards or lengths).
        window_size: Size of sliding window (must be >= 1).

    Returns:
        List of smoothed float values matching length of input values.
    """
    if window_size < 1:
        raise ValueError("window_size must be at least 1")
    if not values:
        return []

    result: List[float] = []
    window_sum = 0.0
    for i, val in enumerate(values):
        window_sum += float(val)
        if i >= window_size:
            window_sum -= float(values[i - window_size])
            result.append(window_sum / window_size)
        else:
            result.append(window_sum / (i + 1))
    return result


def exponential_moving_average(
    values: Sequence[Union[int, float]], alpha: float = 0.1
) -> List[float]:
    """
    Compute exponentially weighted moving average (EMA) of a sequence.

    Args:
        values: Sequence of numeric values.
        alpha: Smoothing factor between 0.0 and 1.0.

    Returns:
        List of smoothed float values matching length of input values.
    """
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0.0, 1.0]")
    if not values:
        return []

    result: List[float] = []
    ema = float(values[0])
    result.append(ema)
    for val in values[1:]:
        ema = alpha * float(val) + (1.0 - alpha) * ema
        result.append(ema)
    return result
