from utils import list_chunk


def test_list_chunk():
    items = [1, 2, 3, 4, 5, 6, 7]
    chunks = list_chunk(items, 3)
    assert chunks == [[1, 2, 3], [4, 5, 6], [7]]


def test_list_chunk_empty():
    assert list_chunk([], 3) == []


if __name__ == "__main__":
    test_list_chunk()
    test_list_chunk_empty()
    print("list_chunk test passed.")
