from grid_env import SimpleGridWorldEnv

def test_shortest_path_no_obstacles():
    env = SimpleGridWorldEnv(grid_size=4, start_pos=(0, 0), goal_pos=(3, 3))
    assert env.shortest_path_distance() == 6

def test_shortest_path_with_obstacles():
    # Obstacle forces agent around position (0, 1)
    env = SimpleGridWorldEnv(grid_size=3, start_pos=(0, 0), goal_pos=(0, 2), obstacles=[(0, 1)])
    assert env.shortest_path_distance() == 4

def test_shortest_path_unreachable():
    # Goal completely blocked by obstacles
    env = SimpleGridWorldEnv(grid_size=3, start_pos=(0, 0), goal_pos=(2, 2), obstacles=[(1, 2), (2, 1)])
    assert env.shortest_path_distance() is None

if __name__ == "__main__":
    test_shortest_path_no_obstacles()
    test_shortest_path_with_obstacles()
    test_shortest_path_unreachable()
    print("Shortest path distance tests passed.")
