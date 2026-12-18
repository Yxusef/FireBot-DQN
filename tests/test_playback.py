"""Regression tests for the actual checkpoint and the Watch DQN event loop."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import itertools

import numpy as np
import pygame as pg
import pytest
import torch

import main
from agent import load_policy, predict
from check_playback import play
from directional import DirectionalDQN, INPUTS, GLOBAL, learning_reward
from environment import Warehouse


@pytest.fixture(scope="module")
def deployed():
    torch.set_num_threads(1)
    return load_policy(main.DEFAULT_MODEL)


@pytest.mark.parametrize("name", main.MAPS)
def test_menu_start_finishes(deployed, name):
    result = play(deployed, Warehouse(name), 42, False)
    assert result["reason"] == "success", result
    assert result["collisions"] == result["wasted"] == 0
    assert result["water_used"] > 0
    if name in ("supply", "depot"):
        assert result["refills"] > 0


def test_full_state_and_reset():
    env = Warehouse("aisle")
    env.use_policy(DirectionalDQN(full_context=True))
    original, _ = env.reset(42)
    assert original.shape == (INPUTS+GLOBAL,)
    # Two signed projections per row. All remaining features are in [0, 1].
    rows = original[:INPUTS].reshape(5, -1)
    signed = rows[:, [-6, -3]]
    assert signed.min() == -1 and signed.max() == 1
    unsigned = np.delete(rows, [-6, -3], axis=1)
    assert 0 <= unsigned.min() <= unsigned.max() <= 1
    assert 0 <= original[INPUTS:].min() <= original[INPUTS:].max() <= 1
    np.testing.assert_equal(original[INPUTS:INPUTS+906], env.grid_state())
    env.step(1)
    _, reward, _, _, _ = env.step(0)
    assert env.revisits == 1 and learning_reward(env) < reward
    np.testing.assert_equal(original, env.reset(42)[0])
    assert env.visits == {env.robot: 1}


def test_new_policy_does_not_override_q_values(deployed):
    env = Warehouse("aisle")
    env.use_policy(deployed)
    state, _ = env.reset(42)
    with torch.no_grad():
        expected = deployed(torch.from_numpy(state)[None])[0].numpy()
    np.testing.assert_equal(predict(deployed, state), expected)
    # A biased dummy network must still collide. No correction outside the net.
    dummy = DirectionalDQN(full_context=True)
    with torch.no_grad():
        for p in dummy.parameters():
            p.zero_()
    result = play(dummy, env, 42, False)
    assert result["reason"] == "deadline" and result["collisions"] == 150


def test_real_watch_menu_aisle(monkeypatch):
    ticks = itertools.count(0, 500)
    monkeypatch.setattr(pg.time, "get_ticks", lambda: next(ticks))
    commands = iter([pg.K_DOWN, pg.K_RETURN, pg.K_RETURN, pg.K_DOWN, pg.K_RETURN])
    frames = []
    draw = main.Viewer.draw

    def observe(view, env, mode, paused, q, stats):
        frames.append((env.name, mode, env.reason, env.steps))
        if q is not None:
            assert int(q.argmax()) == env.action
        return draw(view, env, mode, paused, q, stats)

    def events():
        key = next(commands, None)
        if key is not None:
            return [pg.event.Event(pg.KEYDOWN, key=key)]
        if frames and (frames[-1][2] != "running" or len(frames) > 155):
            return [pg.event.Event(pg.QUIT)]
        return []

    monkeypatch.setattr(main.Viewer, "draw", observe)
    monkeypatch.setattr(pg.event, "get", events)
    main.run()
    assert frames[-1][:3] == ("aisle", "DQN", "success")
