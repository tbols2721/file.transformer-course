def require_n(n):
    if type(n) is not int or not 0 <= n <= 8:
        raise ValueError("Use an integer from 0 to 8")

def triangle(n):
    if n == 0:
        return 0
    return n + triangle(n - 1)

require_n(4)
print(triangle(4))  # 10
