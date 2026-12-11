"""
Trajectory and trace manipulation utilities for agent evaluation and learning loops.

Functions:
- compute_discounted_returns: Calculate G_t discounted returns for step rewards.
- filter_trace_by_reward: Select transitions matching or exceeding a reward threshold.
"""
from typing import List, Dict, Any


def compute_discounted_returns(rewards: List[float], gamma: float = 0.99) -> List[float]:
    """
    Compute discounted cumulative returns for a sequence of step rewards.
    G_t = sum_{k=0}^inf gamma^k * r_{t+k}

    Args:
        rewards: List of float rewards per timestep.
        gamma: Discount factor in range [0, 1].

    Returns:
        List of discounted returns of the same length as rewards.
    """
    returns: List[float] = []
    r_cum = 0.0
    for r in reversed(rewards):
        r_cum = float(r) + gamma * r_cum
        returns.append(r_cum)
    returns.reverse()
    return returns


def filter_trace_by_reward(
    trace: List[Dict[str, Any]],
    min_reward: float = 0.0
) -> List[Dict[str, Any]]:
    """
    Filter transitions from an episode trace that have a reward >= min_reward.

    Args:
        trace: List of transition dicts, each containing at least a 'reward' key.
        min_reward: Minimum reward threshold.

    Returns:
        Filtered list of transition dicts.
    """
    return [t for t in trace if t.get("reward", 0.0) >= min_reward]
