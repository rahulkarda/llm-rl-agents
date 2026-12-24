"""
Simple text-based grid world environment for RL agent testing.

Design:
- Agent starts at configurable position (default (0,0)) on a N x N grid.
- Actions: north, south, east, west.
- Reward: +1 for reaching goal (default bottom-right), else 0.
- Supports optional obstacle cells that block movement.
- Observation: string describing position and grid.
- Max steps: configurable (default 50).
- Step returns obs (str), reward (float), done (bool), truncated (bool), info (dict).

Usage example:
    from grid_env import SimpleGridWorldEnv
    env = SimpleGridWorldEnv(grid_size=8, max_steps=50, obstacles=[(1, 1), (2, 2)])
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
- info dict includes: step, position, goal, grid_size, distance_to_goal, shortest_path_distance, obstacles.
"""
from collections import deque
from typing import Optional, Tuple, Set, List, Dict, Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Action directional constants
ACTION_NORTH = 0
ACTION_SOUTH = 1
ACTION_EAST = 2
ACTION_WEST = 3

ACTION_OFFSETS: Dict[int, Tuple[int, int]] = {
    ACTION_NORTH: (-1, 0),
    ACTION_SOUTH: (1, 0),
    ACTION_EAST: (0, 1),
    ACTION_WEST: (0, -1),
}


class SimpleGridWorldEnv(gym.Env):
    """
    Simple N x N grid world. Agent moves in four directions to reach goal.
    Observation: text describing position and grid.
    Action space: Discrete(4) (north, south, east, west).
    """
    metadata = {"render.modes": ["human", "ansi"]}

    def __init__(
        self,
        grid_size: int = 8,
        max_steps: int = 50,
        start_pos: Tuple[int, int] = (0, 0),
        goal_pos: Optional[Tuple[int, int]] = None,
        obstacles: Optional[List[Tuple[int, int]]] = None,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.start_pos = tuple(start_pos)
        self.goal = tuple(goal_pos) if goal_pos is not None else (grid_size - 1, grid_size - 1)
        self.obstacles: Set[Tuple[int, int]] = set(tuple(o) for o in obstacles) if obstacles else set()
        self.action_space = spaces.Discrete(4)  # 0=north, 1=south, 2=east, 3=west
        self.observation_space = spaces.Text(max_length=256)
        self.position: Tuple[int, int] = self.start_pos
        self.step_count = 0

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[str, Dict[str, Any]]:
        super().reset(seed=seed)
        self.position = self.start_pos
        self.step_count = 0
        return self._get_obs(), self._get_info()

    def _is_within_bounds(self, pos: Tuple[int, int]) -> bool:
        """Check if a position is within the grid boundaries."""
        x, y = pos
        return 0 <= x < self.grid_size and 0 <= y < self.grid_size

    def _calculate_next_position(self, pos: Tuple[int, int], action: int) -> Tuple[int, int]:
        """
        Calculate target position after action, handling grid boundaries and obstacles.
        """
        dx, dy = ACTION_OFFSETS.get(action, (0, 0))
        target_x = max(0, min(self.grid_size - 1, pos[0] + dx))
        target_y = max(0, min(self.grid_size - 1, pos[1] + dy))
        candidate = (target_x, target_y)

        if candidate in self.obstacles:
            return pos
        return candidate

    def step(self, action: int) -> Tuple[str, float, bool, bool, Dict[str, Any]]:
        """
        Execute environment step for given action integer (0=north, 1=south, 2=east, 3=west).
        """
        self.position = self._calculate_next_position(self.position, action)
        self.step_count += 1

        done = (self.position == self.goal)
        reward = 1.0 if done else 0.0
        truncated = self.step_count >= self.max_steps and not done
        return self._get_obs(), reward, done, truncated, self._get_info()

    @property
    def distance_to_goal(self) -> int:
        """
        Returns Manhattan distance from current position to goal.
        """
        return abs(self.position[0] - self.goal[0]) + abs(self.position[1] - self.goal[1])

    def shortest_path_distance(self) -> Optional[int]:
        """
        Compute shortest path distance (step count) from current position to goal using BFS,
        taking obstacles into account. Returns None if goal is unreachable.
        """
        if self.position == self.goal:
            return 0
        queue = deque([(self.position, 0)])
        visited = {self.position}
        while queue:
            (cx, cy), dist = queue.popleft()
            for dx, dy in [(-1, 0), (1, 0), (0, 1), (0, -1)]:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    npos = (nx, ny)
                    if npos == self.goal:
                        return dist + 1
                    if npos not in self.obstacles and npos not in visited:
                        visited.add(npos)
                        queue.append((npos, dist + 1))
        return None

    def _get_obs(self) -> str:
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

    def _get_info(self) -> Dict[str, Any]:
        """
        Returns standard step/reset info dictionary.
        """
        return {
            "step": self.step_count,
            "position": self.position,
            "goal": self.goal,
            "grid_size": self.grid_size,
            "distance_to_goal": self.distance_to_goal,
            "shortest_path_distance": self.shortest_path_distance(),
            "obstacles": sorted(list(self.obstacles)),
        }

    def render(self, mode: str = "human") -> Optional[str]:
        grid = np.full((self.grid_size, self.grid_size), ".", dtype=str)
        for ox, oy in self.obstacles:
            if self._is_within_bounds((ox, oy)):
                grid[ox, oy] = "#"
        x, y = self.position
        gx, gy = self.goal
        grid[gx, gy] = "G"
        grid[x, y] = "A"
        lines = [" ".join(row) for row in grid]
        rendered = "\n".join(lines)
        if mode == "ansi":
            return rendered
        print(rendered)
        return None

    def close(self) -> None:
        pass
