"""
Helper utilities for formatting environment observations and episode traces for LLM prompting.
"""
from typing import List, Dict, Any, Optional


def format_trace_for_prompt(
    transitions: List[Dict[str, Any]],
    max_steps: Optional[int] = None,
    include_rewards: bool = True,
) -> str:
    """
    Format a list of episode transitions into a structured text string for LLM prompting.

    Args:
        transitions: List of transition dicts containing 'observation', 'action', and 'reward'.
        max_steps: If specified, only include the most recent N steps.
        include_rewards: Whether to include step reward in formatted output.

    Returns:
        Formatted multi-line string representing episode history.
    """
    if not transitions:
        return ""

    if max_steps is not None and max_steps > 0:
        transitions = transitions[-max_steps:]

    lines = []
    for idx, step in enumerate(transitions, start=1):
        obs = step.get("observation", "")
        action = step.get("action", "")
        entry = f"Step {idx}: Obs: {obs} -> Action: {action}"
        if include_rewards and "reward" in step:
            entry += f" (Reward: {step['reward']})"
        lines.append(entry)

    return "\n".join(lines)
