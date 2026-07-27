from utils import episode_reward_summary

def main():
    # Tiny episode trace
    transitions = [
        {"observation": "state1", "action": 0, "reward": 1.0},
        {"observation": "state2", "action": 1, "reward": 0.5},
        {"observation": "state3", "action": 2, "reward": -0.2},
    ]
    summary = episode_reward_summary(transitions)
    print("Episode reward summary:", summary)
    assert abs(summary["total_reward"] - 1.3) < 1e-6, "Total reward incorrect"
    assert abs(summary["mean_reward"] - (1.3/3)) < 1e-6, "Mean reward incorrect"
    assert summary["step_rewards"] == [1.0, 0.5, -0.2], "Step rewards incorrect"

if __name__ == "__main__":
    main()
    print("episode_reward_summary example passed.")
