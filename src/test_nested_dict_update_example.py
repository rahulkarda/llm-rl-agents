from utils import nested_dict_update

if __name__ == "__main__":
    d = {'a': 1, 'b': {'c': 2, 'd': {'e': 3}}}
    updates = {'b.c': 42, 'b.d.e': 99, 'a': 0}
    print("Original:", d)
    nested_dict_update(d, updates)
    print("Updated:", d)
    # Expected: {'a': 0, 'b': {'c': 42, 'd': {'e': 99}}}
