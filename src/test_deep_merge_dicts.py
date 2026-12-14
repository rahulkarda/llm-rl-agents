from utils import deep_merge_dicts

def test_deep_merge_dicts_basic():
    dict1 = {"a": 1, "b": {"x": 10, "y": 20}}
    dict2 = {"b": {"y": 25, "z": 30}, "c": 3}
    merged = deep_merge_dicts(dict1, dict2)
    assert merged == {
        "a": 1,
        "b": {"x": 10, "y": 25, "z": 30},
        "c": 3
    }

def test_deep_merge_dicts_non_overlap():
    dict1 = {"a": {"b": 1}}
    dict2 = {"c": {"d": 2}}
    merged = deep_merge_dicts(dict1, dict2)
    assert merged == {"a": {"b": 1}, "c": {"d": 2}}

if __name__ == "__main__":
    test_deep_merge_dicts_basic()
    test_deep_merge_dicts_non_overlap()
    print("deep_merge_dicts tests passed.")
