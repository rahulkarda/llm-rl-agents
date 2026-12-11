from grid_env import SimpleGridWorldEnv

if __name__ == "__main__":
    env = SimpleGridWorldEnv(grid_size=5)
    obs, info = env.reset()
    print(f"Start pos: {info['position']}, distance to goal: {env.distance_to_goal}")

    # Move south (action 1) then east (action 2)
    env.step(1)
    obs, reward, done, truncated, info = env.step(2)
    print(f"Current pos: {info['position']}, distance to goal: {env.distance_to_goal}")
