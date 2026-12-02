"""Independent routing check on the real-hole grid read back from the workbench.

Rules:
- 4-connectivity only (diagonal does not connect).
- Each bottle needs a path from its own source to its own mouth, not through
  any other endpoint.
- Both bottles open together: the two routes share no hole and no opened hole
  of one route is orthogonally adjacent to an opened hole of the other.
"""
import sys
sys.path.insert(0, "/tmp/rb_scripts")
import board as bd


def neighbours(cell, real):
    c, r = cell
    return [n for n in ((c + 1, r), (c - 1, r), (c, r + 1), (c, r - 1)) if n in real]


def simple_paths(start, goal, real, forbidden, cap=2_000_000):
    """Enumerate simple paths start->goal inside `real`, skipping `forbidden` cells."""
    allowed = real - set(forbidden)
    if start not in allowed or goal not in allowed:
        return []
    paths = []
    stack = [(start, [start])]
    seen_states = 0
    while stack:
        node, path = stack.pop()
        seen_states += 1
        if seen_states > cap:
            raise RuntimeError("path enumeration cap exceeded")
        if node == goal:
            paths.append(path)
            continue
        for nxt in neighbours(node, allowed):
            if nxt not in path:
                stack.append((nxt, path + [nxt]))
    return paths


def adjacent(pa, pb):
    cells_b = set(pb)
    for c, r in pa:
        for n in ((c + 1, r), (c - 1, r), (c, r + 1), (c, r - 1)):
            if n in cells_b:
                return True
    return False


def solve(real):
    endpoints = {bd.A, bd.B, bd.X, bd.Y}
    paths_a = simple_paths(bd.A, bd.X, real, endpoints - {bd.A, bd.X})
    paths_b = simple_paths(bd.B, bd.Y, real, endpoints - {bd.B, bd.Y})
    valid = []
    for pa in paths_a:
        set_a = set(pa)
        for pb in paths_b:
            if set_a & set(pb):
                continue
            if adjacent(pa, pb):
                continue
            valid.append((pa, pb))
    return paths_a, paths_b, valid


def main(real):
    paths_a, paths_b, valid = solve(set(map(tuple, real)))
    print(f"A->X simple paths on the real-hole grid: {len(paths_a)}")
    print(f"B->Y simple paths on the real-hole grid: {len(paths_b)}")
    print(f"simultaneously openable pairs (disjoint, non-adjacent): {len(valid)}")
    if not valid:
        print("RESULT: both bottles cannot be served this trip")
        return None
    valid.sort(key=lambda pair: (len(pair[0]) + len(pair[1]), pair[0], pair[1]))
    pa, pb = valid[0]
    print("chosen A->X:", pa)
    print("chosen B->Y:", pb)
    assert list(map(tuple, bd.PATH_A)) == list(map(tuple, pa)), "designed A path differs"
    assert list(map(tuple, bd.PATH_B)) == list(map(tuple, pb)), "designed B path differs"
    print("designed mask matches the independent search: BOTH bottles feasible")
    return pa, pb


if __name__ == "__main__":
    main(sorted(bd.REAL_HOLES))
