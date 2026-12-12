"""
Simple text-based grid world environment for RL agent testing.

Design:
- Agent starts at configurable position (default (0,0)) on a N x N grid.
- Actions: north, south, east, west.
- Reward: +1 for reaching goal (default bottom-right), else 0.
- Supports optional obstacle cells that block movement.
- Observation: string describing position and grid.
- Max steps: configurable (default 150).
- Step returns obs (str), reward (float), done (bool), truncated (bool), info (dict).

Usage example:
    from grid_env import SimpleGridWorldEnv
    env = SimpleGridWorldEnv(grid_size=8, max_steps=150, obstacles=[(1, 1), (2, 2)])
    obs, _ = env.reset()
    done = False
    while not done:
        action = env.action_space.sample()
        obs2, reward, done, truncated, info = env.step(action)
        print(obs2, reward, done)

Design notes:
- Observation is always a string for easy LLM prompting.
- Action space: Discrete(4) (0=north, 1=south, 2=east, 3=west).
- Goal: reach cell (N-1, N-1) or custom goal_pos.
- Truncated: True if max_steps reached.
- info dict includes: step, position, goal, grid_size, distance_to_goal, obstacles.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

ACTION_OFFSETS = {
    0: (-1, 0),  # north
    1: (1, 0),   # south
    2: (0, 1),   # east
    3: (0, -1),  # west
}


class SimpleGridWorldEnv(gym.Env):
    """
    Simple N x N grid world. Agent moves in four directions to reach goal.
    Observation: text describing position and grid.
    Action space: Discrete(4) (north, south, east, west).
    """
    metadata = {"render.modes": ["human"]}

    def __init__(self, grid_size=8, max_steps=150, start_pos=(0, 0), goal_pos=None, obstacles=None):
        super().__init__()
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.start_pos = tuple(start_pos)
        self.goal = tuple(goal_pos) if goal_pos is not None else (grid_size - 1, grid_size - 1)
        self.obstacles = set(tuple(o) for o in obstacles) if obstacles else set()
        self.action_space = spaces.Discrete(4)  # 0=north, 1=south, 2=east, 3=west
        self.observation_space = spaces.Text(max_length=256)
        self.position = self.start_pos
        self.step_count = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.position = self.start_pos
        self.step_count = 0
        return self._get_obs(), self._get_info()

    def step(self, action):
        """
        action: 0=north, 1=south, 2=east, 3=west
        """
        dx, dy = ACTION_OFFSETS.get(action, (0, 0))
        x, y = self.position
        new_x = max(0, min(self.grid_size - 1, x + dx))
        new_y = max(0, min(self.grid_size - 1, y + dy))
        if (new_x, new_y) in self.obstacles:
            new_x, new_y = x, y
        self.position = (new_x, new_y)
        self.step_count += 1

        done = (self.position == self.goal)
        reward = 1.0 if done else 0.0
        truncated = self.step_count >= self.max_steps and not done
        return self._get_obs(), reward, done, truncated, self._get_info()

    @property
    def distance_to_goal(self):
        """
        Returns Manhattan distance from current position to goal.
        """
        return abs(self.position[0] - self.goal[0]) + abs(self.position[1] - self.goal[1])

    def _get_obs(self):
        """
        Returns text describing current position and grid.
        """
        x, y = self.position
        obs_str = (
            f"You are at position ({x}, {y}) in a {self.grid_size}x{self.grid_size} grid. "
            f"Goal is at ({self.goal[0]}, {self.goal[1]})."
        )
        if self.obstacles:
            obs_str += f" There are {len(self.obstacles)} obstacle(s) in the grid."
        return obs_str

    def _get_info(self):
        """
        Returns standard step/reset info dictionary.
        """
        return {
            "step": self.step_count,
            "position": self.position,
            "goal": self.goal,
            "grid_size": self.grid_size,
            "distance_to_goal": self.distance_to_goal,
            "obstacles": sorted(list(self.obstacles)),
        }

    def render(self, mode="human"):
        grid = np.full((self.grid_size, self.grid_size), ".", dtype=str)
        for ox, oy in self.obstacles:
            if 0 <= ox < self.grid_size and 0 <= oy < self.grid_size:
                grid[ox, oy] = "#"
        x, y = self.position
        gx, gy = self.goal
        grid[gx, gy] = "G"
        grid[x, y] = "A"
        lines = [" ".join(row) for row in grid]
        print("\n".join(lines))

    def close(self):
        pass
