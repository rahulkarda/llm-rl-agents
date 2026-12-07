from utils import dict_diff

if __name__ == "__main__":
    d1 = {"a": 1, "b": 2, "c": 3}
    d2 = {"b": 2, "c": 4, "d": 5}
    diff = dict_diff(d1, d2)
    print("Dict 1:", d1)
    print("Dict 2:", d2)
    print("Diff:", diff)
