from utils import list_chunk

if __name__ == "__main__":
    items = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    chunks = list_chunk(items, 3)
    print("Original items:", items)
    print("Chunked by 3:", chunks)
