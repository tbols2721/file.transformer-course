"""Small executable examples; inputs and results do not escape this process."""

import numpy as np

from engine import Tape


def main():
    tape = Tape()
    x = tape.leaf(np.array([[1., 2., 3.], [4., 5., 6.]], dtype=np.float64))
    b = tape.leaf(np.array([1., 2., 3.], dtype=np.float64))
    row_totals = tape.sum(tape.mul(x, b), axis=1)
    gradients = tape.backward(row_totals, np.array([1., -1.], dtype=np.float64))
    print("row totals:", tape.value(row_totals).tolist())
    print("d(sum(seed * row_totals))/dx:", gradients[x].tolist())
    print("d(sum(seed * row_totals))/db:", gradients[b].tolist())
    scalar_tape = Tape()
    shared = scalar_tape.leaf(np.array(3., dtype=np.float64))
    result = scalar_tape.add(scalar_tape.mul(shared, shared), shared)
    print("shared x*x+x:", float(scalar_tape.value(result)))
    print("shared gradient:", float(scalar_tape.backward(result)[shared]))


if __name__ == "__main__":
    main()
