import numpy as np
import pytest
from config import ROOT, Mission, FEATURES, DIRECTIONS
from environment import Warehouse, reward_parts
from fire import spread
from layouts import validate, stage_map


def drill(**options):
    env = Warehouse("drill")
    state, info = env.reset(9, options)
    assert state.shape == (FEATURES,) and state.dtype == np.float32
    assert 0 <= state.min() <= state.max() <= 1
    assert info["steps"] == 0 and info["damage"] == 0
    assert state[450:675].sum() == 1 and state[224] == 1
    return env


@pytest.mark.parametrize("path", sorted(ROOT.glob("maps/*/*.json")))
def test_maps(path):
    e = Warehouse(path.stem, path.parent.name)
    for seed in range(15):
        state, info = e.reset(seed, {"randomize": bool(seed)})
        assert e.robot in e.floor - e.fires.keys() - e.stations
        assert info["intensity"] <= e.rules.deadline
        if e.stage == 3:
            assert info["intensity"] > e.water
        np.testing.assert_array_equal(state, e.reset(seed, {"randomize": bool(seed)})[0])


def test_invalid():
    with pytest.raises(ValueError):
        validate((0, 0), {(1, 0)}, {(1, 0): 1}, {(0, 0), (1, 0)})
    with pytest.raises(ValueError):
        validate((0, 0), {(2, 0)}, {(1, 0): 1}, {(0, 0), (1, 0), (2, 0)})
    with pytest.raises(ValueError):
        stage_map("testing", 5)
    with pytest.raises(ValueError):
        drill().step(5)


@pytest.mark.parametrize("action,delta", enumerate(DIRECTIONS))
def test_moves(action, delta):
    e = drill()
    e.robot = (2, 2)
    e.step(action)
    assert e.robot == (2+delta[0], 2+delta[1]) and e.steps == 1


def test_collisions():
    e = Warehouse()
    e.reset(2)
    for pos, a, event in [((1, 1), 0, "collision"), ((2, 1), 3, "collision"),
                          ((2, 8), 3, "fire_collision"), ((0, 1), 0, "collision")]:
        e.robot = pos
        assert e.step(a)[1] < 0 and e.robot == pos and e.event == event
    assert e.collisions == 4


def test_water():
    e = drill(water=1)
    assert e.step(4)[1] < 0 and e.wasted == e.used == 1
    assert e.step(4)[1] < 0 and e.event == "empty" and e.water == 0
    e.robot = (5, 4)
    assert e.step(3)[1] < 0 and e.refills == 1 and e.water == 8
    assert e.step(2)[1]+e.step(3)[1] < 0 and e.refills == 1


def test_priority_and_success():
    e = drill()
    e.robot = (2, 2)
    e.fires = {(1, 2): 1, (3, 2): 2}
    assert e.step(4)[1] > 0 and e.target == (3, 2) and e.water == 7
    assert e.step(4)[1] > 0 and e.target == (1, 2)
    _, reward, done, truncated, info = e.step(4)
    assert reward == pytest.approx(59.95) and done and not truncated
    assert info["reason"] == "success" and e.out == 2 and e.damage == 3
    with pytest.raises(RuntimeError):
        e.step(4)


@pytest.mark.parametrize("rules,reason", [(Mission(deadline=1), "deadline"),
                         (Mission(damage_limit=1), "damage_limit"),
                         (Mission(fire_limit=1), "uncontrolled")])
def test_failures(rules, reason):
    e = Warehouse("drill", rules=rules)
    e.reset()
    _, reward, done, trunc, info = e.step(1)
    assert done and not trunc and reward < -20 and info["reason"] == reason


def test_spread():
    fires = {(2, 2): 3}
    floor = {(2, 2), (2, 1), (2, 3), (1, 2), (2, 4), (4, 2)}
    new = spread(fires, floor, {(2, 1)}, (1, 2), np.random.default_rng(9), 1.0)
    assert new == {(2, 3)} and len(fires) == 2
    assert (2, 4) not in fires and (4, 2) not in fires


def test_seeded_dynamics():
    e = Warehouse()
    def run():
        e.reset(123, {"difficulty": "extreme"})
        for _ in range(40):
            _, _, done, _, _ = e.step(0)
            if done:
                break
        assert e.ignitions > 0
        return e.fires, e.info()
    assert run() == run()


def test_no_ignition_farming():
    assert sum(reward_parts("move", 2, 1, "running").values()) + sum(
        reward_parts("extinguish", 1, 0, "running").values()) < 0


def test_spread_clock_and_snapshot():
    e = drill(difficulty="medium")
    e.probability = 1.0
    for _ in range(9):
        e.step(0)
        assert len(e.fires) == 1
    assert e.get_state()[-1] == pytest.approx(0.1)
    e.step(0)
    assert len(e.fires) == 2 and e.ignitions == 1 and e.get_state()[-1] == 1
    assert e.parts["ignition"] == -12
