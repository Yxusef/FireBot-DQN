"""Test-only reachability witness. No training module imports this utility."""
from collections import deque

import pytest

from config import ROOT
from environment import Warehouse
from layouts import neighbors


def first_move(env, destinations):
    frontier = deque([(env.robot, None)])
    seen = {env.robot}
    while frontier:
        cell, first = frontier.popleft()
        if cell in destinations:
            return first
        for action, pos in enumerate(neighbors(cell)):
            if pos in env.floor and pos not in env.fires and pos not in seen:
                seen.add(pos)
                frontier.append((pos, action if first is None else first))
    raise AssertionError("No reachable destination")


@pytest.mark.parametrize("path", sorted(ROOT.glob("maps/*/*.json")))
def test_static_mission_budget(path):
    env = Warehouse(path.stem, path.parent.name)
    for seed in range(6):
        # Isolate geometry, water and mission limits from stochastic ignitions.
        env.reset(seed, {"randomize": seed != 0, "difficulty": "easy"})
        while env.reason == "running":
            targets = {pos for f in env.fires for pos in neighbors(f)}
            if not env.water:
                action = first_move(env, env.stations)
            elif env.robot in targets:
                action = 4
            else:
                action = first_move(env, targets)
            env.step(action)
        assert env.reason == "success"
        if env.stage in (3, 5):
            assert env.refills > 0
