def require_n(n):
    if type(n) is not int or not 0 <= n <= 8:
        raise ValueError("Use an integer from 0 to 8")

def triangle(n):
    if n == 0:
        return 0
    return n + triangle(n - 1)

def triangle_loop(n):
    total = 0
    while n > 0:
        total += n
        n -= 1
    return total

require_n(4)
print(triangle(4), triangle_loop(4))  # 10 10
