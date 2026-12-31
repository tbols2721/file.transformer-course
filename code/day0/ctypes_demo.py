"""Small explicit Python-to-C call; the full benchmark uses the same bridge."""
import numpy as np
from c_vs_numpy import OUT, build_library, call_matmul, load_matmul


def main():
    function = load_matmul(build_library("O2", OUT / "matmul.so"))
    a = np.array([[1, 2], [3, 4]], dtype=np.float32)
    b = np.array([[5, 6], [7, 8]], dtype=np.float32)
    out = np.empty_like(a)
    call_matmul(function, a, b, out)
    print("ctypes result:")
    print(out)
    np.testing.assert_array_equal(out, np.array([[19, 22], [43, 50]], dtype=np.float32))
    print("checked against hand calculation: PASS")


if __name__ == "__main__":
    main()
