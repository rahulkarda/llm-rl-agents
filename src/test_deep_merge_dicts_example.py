from utils import deep_merge_dicts

if __name__ == "__main__":
    dict1 = {"agent": {"name": "LLMAgent", "config": {"temp": 0.7}}}
    dict2 = {"agent": {"config": {"top_p": 0.9, "temp": 0.5}, "max_steps": 100}}
    merged = deep_merge_dicts(dict1, dict2)
    print("Dict 1:", dict1)
    print("Dict 2:", dict2)
    print("Merged:", merged)
