def require_n(n):
    if type(n) is not int or not 0 <= n <= 8:
        raise ValueError("Use an integer from 0 to 8")

def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

def memo(n, cache):
    if n in cache:
        return cache[n]
    cache[n] = memo(n - 1, cache) + memo(n - 2, cache)
    return cache[n]

require_n(5)
cache = {0: 0, 1: 1}  # seed both base values
print(fib(5))         # naive: 5
print(memo(5, cache)) # cold measured run: 5
print(memo(5, cache)) # warm measured run: 5
