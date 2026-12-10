from prompt_utils import format_trace_for_prompt


def test_format_trace_for_prompt_basic():
    transitions = [
        {"observation": "room_a", "action": "go north", "reward": 0.0},
        {"observation": "room_b", "action": "open chest", "reward": 1.0},
    ]
    formatted = format_trace_for_prompt(transitions)
    assert "Step 1: Obs: room_a -> Action: go north (Reward: 0.0)" in formatted
    assert "Step 2: Obs: room_b -> Action: open chest (Reward: 1.0)" in formatted


def test_format_trace_for_prompt_max_steps():
    transitions = [
        {"observation": "s1", "action": "a1", "reward": 0.0},
        {"observation": "s2", "action": "a2", "reward": 0.0},
        {"observation": "s3", "action": "a3", "reward": 1.0},
    ]
    formatted = format_trace_for_prompt(transitions, max_steps=2)
    assert "s1" not in formatted
    assert "s2" in formatted
    assert "s3" in formatted


if __name__ == "__main__":
    test_format_trace_for_prompt_basic()
    test_format_trace_for_prompt_max_steps()
    print("prompt_utils tests passed.")
