from sequence_utils import sliding_window


def test_sliding_window_basic():
    data = [1, 2, 3, 4, 5]
    assert sliding_window(data, 3) == [[1, 2, 3], [2, 3, 4], [3, 4, 5]]


def test_sliding_window_with_step():
    data = [1, 2, 3, 4, 5, 6]
    assert sliding_window(data, 3, step=2) == [[1, 2, 3], [3, 4, 5]]


def test_sliding_window_empty_or_short():
    assert sliding_window([], 3) == []
    assert sliding_window([1, 2], 3) == []


if __name__ == "__main__":
    test_sliding_window_basic()
    test_sliding_window_with_step()
    test_sliding_window_empty_or_short()
    print("Sequence utils tests passed.")
