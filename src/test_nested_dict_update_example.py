from utils import nested_dict_update

def main():
    d = {'a': {'b': {'c': 1}}, 'x': 2}
    updates = {'a.b.c': 99, 'x': 5, 'a.b.d': 'hello'}
    nested_dict_update(d, updates)
    print(d)
    # Expected: {'a': {'b': {'c': 99, 'd': 'hello'}}, 'x': 5}

if __name__ == "__main__":
    main()
