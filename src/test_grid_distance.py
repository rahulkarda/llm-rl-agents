from grid_env import SimpleGridWorldEnv

def test_distance_to_goal():
    env = SimpleGridWorldEnv(grid_size=4, max_steps=50)
    _, info = env.reset()
    assert env.distance_to_goal == 6
    assert info["distance_to_goal"] == 6

    # Move south (1, 0)
    _, _, _, _, info = env.step(1)
    assert env.distance_to_goal == 5
    assert info["distance_to_goal"] == 5

    # Move east (1, 1)
    _, _, _, _, info = env.step(2)
    assert env.distance_to_goal == 4
    assert info["distance_to_goal"] == 4

if __name__ == "__main__":
    test_distance_to_goal()
    print("test_distance_to_goal passed.")
