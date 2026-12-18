"""Map parsing and reset-time checks only. No route data enters the policy."""
import json
from functools import lru_cache

import numpy as np

from config import ROOT, SIZE, DIRECTIONS


def neighbors(cell):
    r, c = cell
    for dr, dc in DIRECTIONS:
        yield r + dr, c + dc


def validate(start, stations, fires, floor):
    if (not stations or not fires or start not in floor or start in stations
            or start in fires or not stations <= floor or stations.intersection(fires)
            or not set(fires) <= floor or not all(1 <= n <= 3 for n in fires.values())):
        raise ValueError("Invalid spawn, station or fire")
    # Require all initially walkable cells to be connected even with fires in place.
    seen = {start}
    stack = [start]
    while stack:
        for pos in neighbors(stack.pop()):
            if pos in floor and pos not in fires and pos not in seen:
                seen.add(pos)
                stack.append(pos)
    if len(seen) != len(floor) - len(fires) or any(
            seen.isdisjoint(neighbors(f)) for f in fires):
        raise ValueError("Blocked corridor, station or fire")


@lru_cache
def layout(split, name):
    data = json.loads((ROOT / "maps" / split / (name + ".json")).read_text())
    rows = data["grid"]
    if not rows or max(len(rows), len(rows[0])) > SIZE or any(
            len(row) != len(rows[0]) or set(row) - set(".RCW#123") for row in rows):
        raise ValueError("Invalid grid")
    grid = np.array([list(row) for row in rows])
    cells = {(r, c): v for r, row in enumerate(rows) for c, v in enumerate(row)}
    floor = {p for p, v in cells.items() if v not in "#C"}
    stations = {p for p, v in cells.items() if v == "W"}
    fires = {p: int(v) for p, v in cells.items() if v.isdigit()}
    start, = [p for p, v in cells.items() if v == "R"]
    validate(start, stations, fires, floor)
    grid.flags.writeable = False
    return grid, floor, stations, start, fires, data["stage"]


@lru_cache
def stage_map(split, stage):
    if split not in ("training", "validation"):
        raise ValueError("Curriculum excludes test maps")
    for path in sorted((ROOT / "maps" / split).glob("*.json")):
        if layout(split, path.stem)[-1] == stage:
            return path.stem
    raise ValueError("No map for stage")


def sample_positions(rng, stage, floor, stations):
    available = sorted(floor - stations)
    for _ in range(100):
        strengths = {1: [1], 2: [1, 2][:int(rng.integers(1, 3))], 3: [2, 2, 3],
                     4: [1, 2, 3], 5: [2, 2, 3, 3]}[stage]
        indices = rng.choice(len(available), size=len(strengths) + 1, replace=False)
        start = available[indices[0]]
        fires = {available[i]: n for i, n in zip(indices[1:], strengths)}
        try:
            validate(start, stations, fires, floor)
        except ValueError:
            continue
        return start, fires
    raise ValueError("Could not sample a connected scenario")
