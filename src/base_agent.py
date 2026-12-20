"""
Abstract base agent class for RL environment interactions.

Provides the standard interface (act, reset, step) for all agent implementations,
including baseline agents (RandomAgent, DeterministicAgent) and LLM policies.

Usage:
    class CustomAgent(Agent):
        def act(self, observation):
            return 0  # custom policy logic

    agent = CustomAgent()
    obs, _ = env.reset()
    action = agent.act(obs)
    agent.step(obs, action)
"""
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple


class Agent(ABC):
    """
    Abstract base class for RL agents.

    Subclasses must implement `act(observation)`. Optionally override `reset()`
    if custom episode cleanup is required beyond resetting step counters and history.

    Attributes:
        step_count: Number of steps taken in the current episode.
        step_history: List of (observation, action) tuples recorded during the episode.
    """

    def __init__(self) -> None:
        self.step_count: int = 0
        self.step_history: List[Tuple[Any, Any]] = []

    @abstractmethod
    def act(self, observation: Any) -> Any:
        """
        Compute and return an action given the current environment observation.

        Args:
            observation: Environment state representation.

        Returns:
            action: Action compatible with the target environment.
        """
        ...

    def reset(self) -> None:
        """
        Reset internal state and step tracking at the start of a new episode.

        Resets `step_count` to 0 and clears `step_history`.
        """
        self.step_count = 0
        self.step_history.clear()

    def step(self, observation: Optional[Any] = None, action: Optional[Any] = None) -> None:
        """
        Update step metrics and log the step transition history.

        Args:
            observation: Optional environment observation at this step.
            action: Optional action taken at this step.
        """
        self.step_count += 1
        if observation is not None or action is not None:
            self.step_history.append((observation, action))
