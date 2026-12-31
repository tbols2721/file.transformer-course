"""Standard-library execution bridge. Safe to import; run from the repo root."""
import argparse


def scale(x, factor=2):
    product = x * factor
    return product


def append_then_rebind(items):
    items.append(9)
    items = [0]
    return items


class Counter:
    def __init__(self, start):
        self.value = start

    def add(self, n):
        updated = self.value + n
        self.value = updated
        return updated


def function_example():
    x = 3
    result = scale(x + 1, factor=10)
    print("caller:", x, result)
    print("default:", scale(x))


def alias_example():
    values = [1, 2]
    returned = append_then_rebind(values)
    print("caller list:", values)
    print("returned list:", returned)
    print("same object:", values is returned)


def counter_example():
    c = Counter(5)
    other = Counter(100)
    first = c.add(3)
    second = c.add(-2)
    print("returns:", first, second)
    print("stored:", c.value, other.value)
    print("local stored:", hasattr(c, "updated"))


def solutions():
    print("function transfer:", scale(-2 + 1, factor=3), scale(-2))
    c = Counter(10)
    other = Counter(-4)
    print("counter transfer:", c.add(-3), c.add(2), other.add(5))
    print("final state:", c.value, other.value)
    values = []
    returned = append_then_rebind(values)
    print("alias transfer:", values, returned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("function", "alias", "counter", "solutions"))
    args = parser.parse_args()
    {"function": function_example, "alias": alias_example,
     "counter": counter_example, "solutions": solutions}[args.mode]()


if __name__ == "__main__":
    main()
