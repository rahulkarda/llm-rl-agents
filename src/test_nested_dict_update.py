from utils import nested_dict_update

def test_nested_dict_update_existing():
    d = {"a": {"b": 1, "c": 2}}
    nested_dict_update(d, {"a.b": 10})
    assert d == {"a": {"b": 10, "c": 2}}

def test_nested_dict_update_new_key():
    d = {"a": {"b": 1}}
    nested_dict_update(d, {"a.c": 2})
    assert d == {"a": {"b": 1, "c": 2}}

def test_nested_dict_update_deep():
    d = {"a": {"b": {"c": 1}}}
    nested_dict_update(d, {"a.b.c": 42})
    assert d["a"]["b"]["c"] == 42

def test_nested_dict_update_top_level():
    d = {"x": 1, "y": 2}
    nested_dict_update(d, {"x": 100, "z": 300})
    assert d == {"x": 100, "y": 2, "z": 300}

def test_nested_dict_update_empty():
    d = {"a": 1}
    nested_dict_update(d, {})
    assert d == {"a": 1}

if __name__ == "__main__":
    test_nested_dict_update_existing()
    test_nested_dict_update_new_key()
    test_nested_dict_update_deep()
    test_nested_dict_update_top_level()
    test_nested_dict_update_empty()
    print("All nested_dict_update unit tests passed.")
