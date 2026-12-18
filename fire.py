from config import SIZE
from layouts import neighbors


def spread(fires, floor, stations, robot, rng, probability):
    # Draw per cell, including absent fires. Identical seeds align external
    # events across agents even after their sets of burning tiles diverge.
    rolls = rng.random((SIZE, SIZE, 2))
    new = set()
    for pos in fires:
        chance, direction = rolls[pos]
        if chance < probability:
            choices = [p for p in neighbors(pos) if p in floor and p not in stations
                       and p not in fires and p != robot]
            if choices:
                new.add(choices[int(direction * len(choices))])
    fires.update(dict.fromkeys(new, 1))
    return new
