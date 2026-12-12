"""
Unit tests for compute_discounted_returns utility in src/utils.py.
"""
from utils import compute_discounted_returns


def test_compute_discounted_returns_empty():
    assert compute_discounted_returns([]) == []


def test_compute_discounted_returns_single():
    assert compute_discounted_returns([1.0], gamma=0.9) == [1.0]


def test_compute_discounted_returns_sequence():
    rewards = [1.0, 1.0, 1.0]
    returns = compute_discounted_returns(rewards, gamma=0.9)
    assert len(returns) == 3
    assert abs(returns[2] - 1.0) < 1e-6
    assert abs(returns[1] - 1.9) < 1e-6
    assert abs(returns[0] - 2.71) < 1e-6


def test_compute_discounted_returns_zero_gamma():
    rewards = [1.0, 2.0, 3.0]
    returns = compute_discounted_returns(rewards, gamma=0.0)
    assert returns == [1.0, 2.0, 3.0]


if __name__ == "__main__":
    test_compute_discounted_returns_empty()
    test_compute_discounted_returns_single()
    test_compute_discounted_returns_sequence()
    test_compute_discounted_returns_zero_gamma()
    print("All compute_discounted_returns tests passed!")
