from grid_env import SimpleGridWorldEnv, ACTION_SOUTH, ACTION_EAST

if __name__ == "__main__":
    # Create grid environment with an obstacle at (1, 0)
    env = SimpleGridWorldEnv(grid_size=4, start_pos=(0, 0), obstacles=[(1, 0)])
    obs, info = env.reset()
    print("Initial position:", info["position"])

    # Try moving SOUTH into obstacle at (1, 0)
    obs, reward, done, truncated, info = env.step(ACTION_SOUTH)
    print("After moving SOUTH into obstacle:", info["position"])

    # Move EAST to (0, 1) instead
    obs, reward, done, truncated, info = env.step(ACTION_EAST)
    print("After moving EAST:", info["position"])
