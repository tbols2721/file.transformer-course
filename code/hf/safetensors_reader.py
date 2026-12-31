"""Twenty-line teaching header reader: no tensor payload is materialized."""
import json
import struct
import sys
from pathlib import Path
def read_header(path):
    with open(path, "rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated prefix")
        size = struct.unpack("<Q", prefix)[0]
        if not 2 <= size <= min(100_000_000, Path(path).stat().st_size - 8):
            raise ValueError("invalid header length")
        header = json.loads(stream.read(size))
    return size, header
if __name__ == "__main__":
    size, header = read_header(sys.argv[1])
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    print("header bytes", size, "tensors", len(tensors))
    print("first", next(iter(tensors.items())))
