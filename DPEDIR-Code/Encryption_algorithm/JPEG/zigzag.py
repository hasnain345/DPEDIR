from functools import lru_cache

@lru_cache(maxsize=None)
def zigzag_indices(n: int = 8):
    out = []
    for s in range(2 * n - 1):
        if s % 2 == 0:
            for i in range(s, -1, -1):
                j = s - i
                if i < n and j < n:
                    out.append((i, j))
        else:
            for j in range(s, -1, -1):
                i = s - j
                if i < n and j < n:
                    out.append((i, j))
    return tuple(out)
