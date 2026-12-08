"""Synthetic voxel demo for exact endpoint and collision validation.

This is a six-connected A* baseline, independent of the paper implementation.
Run with Python 3.8+ and no third-party dependencies.
"""

from heapq import heappop, heappush
from itertools import product
from typing import Dict, Iterable, List, Optional, Set, Tuple

Point = Tuple[int, int, int]
Grid = Tuple[int, int, int]


def distance(point: Point, goal: Point) -> int:
    return sum(abs(a - b) for a, b in zip(point, goal))


def is_free(point: Point, shape: Grid, blocked: Set[Point]) -> bool:
    return all(0 <= value < limit for value, limit in zip(point, shape)) and point not in blocked


def neighbors(point: Point) -> Iterable[Point]:
    x, y, z = point
    yield from ((x + 1, y, z), (x - 1, y, z), (x, y + 1, z),
                (x, y - 1, z), (x, y, z + 1), (x, y, z - 1))


def find_path(shape: Grid, blocked: Set[Point], start: Point, goal: Point) -> Optional[List[Point]]:
    if not is_free(start, shape, blocked) or not is_free(goal, shape, blocked):
        return None
    queue = [(distance(start, goal), 0, start)]
    costs = {start: 0}
    parents: Dict[Point, Point] = {}
    while queue:
        _, cost, current = heappop(queue)
        if cost != costs[current]:
            continue
        if current == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parents[path[-1]])
            return list(reversed(path))
        for candidate in neighbors(current):
            next_cost = cost + 1
            if not is_free(candidate, shape, blocked) or next_cost >= costs.get(candidate, float("inf")):
                continue
            costs[candidate] = next_cost
            parents[candidate] = current
            heappush(queue, (next_cost + distance(candidate, goal), next_cost, candidate))
    return None


def main() -> None:
    shape = (7, 5, 3)
    start, goal = (1, 2, 1), (5, 2, 1)
    wall = {(3, y, z) for y, z in product(range(shape[1]), range(shape[2]))}
    passage = wall - {(3, 0, 1)}
    path = find_path(shape, passage, start, goal)
    if path is None or path[0] != start or path[-1] != goal or len(path) != 9:
        raise RuntimeError("Expected a shortest eight-step detour to the exact goal")
    if any(not is_free(point, shape, passage) for point in path):
        raise RuntimeError("Path enters a blocked or out-of-bounds voxel")
    if any(distance(a, b) != 1 for a, b in zip(path, path[1:])):
        raise RuntimeError("Path contains a jump between non-adjacent voxels")
    if find_path(shape, wall, start, goal) is not None:
        raise RuntimeError("Closed wall must be unreachable")
    if find_path(shape, passage | {goal}, start, goal) is not None:
        raise RuntimeError("Occupied goal must be rejected")
    print("PASS: eight-step detour, closed wall, occupied goal")


if __name__ == "__main__":
    main()
