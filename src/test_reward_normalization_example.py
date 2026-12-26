from reward_utils import normalize_rewards

def test_reward_normalization_example():
    rewards = [10.0, 20.0, 30.0]
    norm_rewards = normalize_rewards(rewards)
    assert len(norm_rewards) == 3
    mean_val = sum(norm_rewards) / len(norm_rewards)
    assert abs(mean_val) < 1e-4

if __name__ == "__main__":
    test_reward_normalization_example()
    print("Reward normalization example test passed.")
