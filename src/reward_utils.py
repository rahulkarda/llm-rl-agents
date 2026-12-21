"""
Reward utility functions for RL agent evaluation and training.

Functions:
- normalize_rewards: Normalize a list of rewards to zero mean and unit variance.
- compute_returns_to_go: Compute sequence of cumulative returns-to-go for a reward trajectory.
"""
from typing import List


def normalize_rewards(rewards: List[float], eps: float = 1e-8) -> List[float]:
    """
    Normalize a list of numerical rewards to zero mean and unit variance.

    Args:
        rewards: List of numerical rewards per step.
        eps: Small epsilon constant to prevent division by zero.

    Returns:
        List of normalized rewards with mean ~0 and std ~1.
    """
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = (variance ** 0.5) + eps
    return [(r - mean) / std for r in rewards]


def compute_returns_to_go(rewards: List[float], gamma: float = 0.99) -> List[float]:
    """
    Compute discounted returns-to-go for each step in a trajectory.

    Args:
        rewards: List of rewards at each step.
        gamma: Discount factor in range [0, 1].

    Returns:
        List of returns-to-go starting from each step t to end of episode.
    """
    returns = []
    discounted_sum = 0.0
    for r in reversed(rewards):
        discounted_sum = r + gamma * discounted_sum
        returns.append(discounted_sum)
    returns.reverse()
    return returns
