"""
Utility functions for nested dict manipulation, gym env introspection, and agent episode trace formatting.

Functions:
- flatten_dict: Flattens nested dicts using dotted keys.
- dict_to_str: Pretty-prints (possibly nested) dicts for logging/debugging.
- safe_json_parse: Robustly parse JSON, returning None on failure.
- get_env_name: Extract environment name from gym env or spec.
- is_discrete_space: Check if gym action space is discrete.
- hash_dict: Produce a stable hash for a dict (for caching/debugging).
- deep_copy_dict: Return a deep copy of a dict (for safe mutation).
- pad_list: Pad or truncate a list to a target length.
- dict_diff: Compute the difference between two dicts (added, removed, changed keys).
- filter_dict: Return a new dict containing only specified keys from input dict.
- partition_dict: Split a dict into two dicts based on a set of keys (added).
- deep_merge_dicts: Recursively merge two nested dicts (added).
- list_chunk: Split a list into chunks of given size (added).
- compute_episode_cost: Compute total episode cost from trace (added).
- dict_values_to_list: Convert values of dict for specified keys to a list (added).
- flatten_dict_keys: Extract all flat (dotted) keys from a nested dict (added).
- dict_key_exists: Check if a dotted/nested key exists in dict (added).
- get_nested_value: Extract value from nested dict by dotted key (added).
- extract_keys_from_dict: Extract values for a list of dotted keys from nested dicts (added).
- get_all_nested_keys: Recursively enumerate all nested keys in a dict as lists of path elements (added).
- random_action: Sample a random action from a gym action space (added).
- deep_get: Safely extract a value from a nested dict given a list of keys (added).
- episode_reward_summary: Compute total, mean, and step-wise rewards from an episode trace (added).
- nested_dict_update: Update nested dict values in-place given a mapping of dotted keys to values (added).

Typical scenarios:
- Agent logging: Use dict_to_str and flatten_dict to produce readable or flat logs of env info, episode traces, or transition dicts.
- LLM action parsing: Use safe_json_parse to robustly extract actions from LLM outputs that may be malformed or partial.
- Gym env introspection: Use get_env_name and is_discrete_space to branch logic or annotate traces based on env specifics.
- Trace hashing and diffing: Use hash_dict and dict_diff to compare episode traces or cache results for debugging and evaluation.
- Buffer management: Use pad_list to align episode steps, action lists, or other sequences for analysis.
- Safe mutation: Use deep_copy_dict to avoid accidental mutation of dicts when storing transitions or infos.
- Selective dict extraction: Use filter_dict to keep only relevant keys from info or transition dicts.
- Dict splitting: Use partition_dict to separate fields for agent vs env, or for logging selective info.
- Deep dict merging: Use deep_merge_dicts to combine nested dicts for config, info, or state overlays (added).
- Sequence batching: Use list_chunk to break lists into fixed-size batches for processing or logging (added).
- Episode cost tracking: Use compute_episode_cost to sum API or action costs for an episode trace (added).
- Dict values to list: Use dict_values_to_list to extract values for selected keys into a list for easy batching or export (added).
- Flatten dict keys: Use flatten_dict_keys to enumerate all keys for CSV header or extraction (added).
- dict_key_exists: For quick nested key presence checks in complex info dicts (added).
- get_nested_value: For extracting values from nested dicts using dotted keys (added).
- extract_keys_from_dict: For extracting multiple values from nested dicts using dotted keys (added).
- get_all_nested_keys: For enumerating all nested dict keys as lists of key paths (added).
- random_action: For quick sampling of a valid action from any gym action space (added).
- deep_get: For robust nested dict value extraction using explicit key path (added).
- episode_reward_summary: For summarizing rewards from episode traces (added).
- nested_dict_update: For in-place update of nested dicts from dotted-key mapping (added).

Concrete usage examples:
    # Flatten a nested dict
    d = {'a': 1, 'b': {'c': 2, 'd': {'e': 3}}}
    flat = flatten_dict(d)
    # flat: {'a': 1, 'b.c': 2, 'b.d.e': 3}

    # Extract flat keys
    keys = flatten_dict_keys(d)
    # keys: ['a', 'b.c', 'b.d.e']

    # Enumerate all nested key paths
    paths = get_all_nested_keys(d)
    # paths: [['a'], ['b', 'c'], ['b', 'd', 'e']]

    # Check nested key exists
    exists = dict_key_exists(d, 'b.d.e')  # True
    missing = dict_key_exists(d, 'b.x.y') # False

    # Get value from nested dict
    val = get_nested_value(d, 'b.d.e')    # 3
    missing_val = get_nested_value(d, 'b.x.y')  # None

    # Extract values for multiple keys
    vals = extract_keys_from_dict(d, ['a', 'b.c', 'b.d.e', 'b.x.y'])
    # vals: [1, 2, 3, None]

    # Partition dict
    d = {'a': 1, 'b': 2, 'x': 3}
    left, right = partition_dict(d, {'a', 'b'})
    # left: {'a': 1, 'b': 2}, right: {'x': 3}

    # Deep merge dicts
    a = {'x': {'y': 1}, 'z': 5}
    b = {'x': {'y': 2, 'w': 9}}
    merged = deep_merge_dicts(a, b)
    # merged: {'x': {'y': 2, 'w': 9}, 'z': 5}

    # List chunking
    chunks = list_chunk([1,2,3,4,5], 2)
    # chunks: [[1,2],[3,4],[5]]

    # Compute episode cost
    transitions = [
        {'observation': 's0', 'action': 1, 'info': {'api_cost': 0.02}},
        {'observation': 's1', 'action': 2, 'info': {'api_cost': 0.01}}
    ]
    cost = compute_episode_cost(transitions, cost_key='api_cost')
    # cost: 0.03

    # Dict values to list
    d = {'a': 1, 'b': 2, 'c': 3}
    vals = dict_values_to_list(d, ['a', 'c', 'z'])
    # vals: [1, 3, None]

    # Random action
    import gymnasium as gym
    env = gym.make('CartPole-v1')
    random_act = random_action(env.action_space)
    # random_act: valid action

    # deep_get: robust nested dict value extraction
    d = {'a': {'b': {'c': 5}}, 'x': {'y': 42}}
    val1 = deep_get(d, ['a', 'b', 'c'])   # 5
    val2 = deep_get(d, ['x', 'y'])        # 42
    val3 = deep_get(d, ['a', 'b', 'z'])   # None
    # Edge cases:
    val4 = deep_get(d, ['a', 'b'])        # {'c': 5}
    val5 = deep_get(d, ['a', 'b', 'c', 'd']) # None (since 'c' is not a dict)
    # deep_get returns None if any key along the path is missing or if an intermediate value is not a dict.

    # episode_reward_summary
    transitions = [
        {"observation": "state1", "action": 0, "reward": 1.0},
        {"observation": "state2", "action": 1, "reward": 0.5},
        {"observation": "state3", "action": 2, "reward": -0.2},
    ]
    summary = episode_reward_summary(transitions)
    # summary: {'total_reward': 1.3, 'mean_reward': 0.433, 'step_rewards': [1.0, 0.5, -0.2]}

"""

# [rest of file unchanged]
import json
import copy
import hashlib
from collections.abc import Mapping

# ... functions follow ...
