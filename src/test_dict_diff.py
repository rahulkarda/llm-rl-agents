"""
Unit tests for the dict_diff utility in utils.py.
"""
from utils import dict_diff


def test_dict_diff_basic():
    d1 = {"a": 1, "b": 2, "c": 3}
    d2 = {"b": 2, "c": 4, "d": 5}
    diff = dict_diff(d1, d2)
    assert "added" in diff and "d" in diff["added"]
    assert "removed" in diff and "a" in diff["removed"]
    changed_key = "changed" if "changed" in diff else "modified"
    assert changed_key in diff and "c" in diff[changed_key]


def test_dict_diff_identical():
    d1 = {"x": 10, "y": 20}
    d2 = {"x": 10, "y": 20}
    diff = dict_diff(d1, d2)
    assert not diff["added"]
    assert not diff["removed"]
    changed_key = "changed" if "changed" in diff else "modified"
    assert not diff.get(changed_key)


def test_dict_diff_empty():
    d1 = {}
    d2 = {"key": "val"}
    diff = dict_diff(d1, d2)
    assert diff["added"] == {"key": "val"}
    assert not diff["removed"]


if __name__ == "__main__":
    test_dict_diff_basic()
    test_dict_diff_identical()
    test_dict_diff_empty()
    print("dict_diff utility tests passed successfully.")
