from reward_utils import normalize_rewards


def test_normalize_rewards():
    rewards = [10.0, 20.0, 30.0, 40.0, 50.0]
    norm = normalize_rewards(rewards)
    assert len(norm) == 5
    mean_val = sum(norm) / len(norm)
    assert abs(mean_val) < 1e-5


def test_normalize_rewards_constant():
    rewards = [5.0, 5.0, 5.0]
    norm = normalize_rewards(rewards)
    assert len(norm) == 3


if __name__ == "__main__":
    test_normalize_rewards()
    test_normalize_rewards_constant()
    print("Reward normalization utility tests passed.")
