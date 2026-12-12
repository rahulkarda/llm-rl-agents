from utils import compute_discounted_returns

if __name__ == "__main__":
    rewards = [1.0, 1.0, 1.0]
    gamma = 0.9
    returns = compute_discounted_returns(rewards, gamma=gamma)
    print("Rewards:", rewards)
    print(f"Discounted returns (gamma={gamma}):", returns)
