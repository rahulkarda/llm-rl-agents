from metric_utils import moving_average, exponential_moving_average


def test_moving_average_empty():
    assert moving_average([]) == []


def test_moving_average_basic():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    smoothed = moving_average(values, window_size=3)
    assert smoothed == [1.0, 1.5, 2.0, 3.0, 4.0]


def test_exponential_moving_average():
    values = [10.0, 20.0, 30.0]
    smoothed = exponential_moving_average(values, alpha=0.5)
    assert smoothed[0] == 10.0
    assert smoothed[1] == 15.0
    assert smoothed[2] == 22.5


if __name__ == "__main__":
    test_moving_average_empty()
    test_moving_average_basic()
    test_exponential_moving_average()
    print("Metric utils tests passed.")
