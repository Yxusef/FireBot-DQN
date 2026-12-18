import os

os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame as pg
import pytest

from environment import Warehouse
from main import MOVES, run, command
from renderer import Viewer


@pytest.mark.parametrize("size", [(1280, 720), (1366, 768), (1600, 900), (1920, 1080), (1920, 1200)])
def test_sizes(size):
    v = Viewer(size)
    try:
        e = Warehouse()
        e.reset(42)
        v.draw(e)
        assert v.window.get_size() == size
        assert v.window.get_rect().contains(v.area)
        for key, rect in v.buttons.items():
            assert v.s.get_rect().contains(rect)
            point = (v.area.x+rect.centerx*v.area.w//1280, v.area.y+rect.centery*v.area.h//720)
            assert command(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=point), v) == key
        e.step(3)
        v.draw(e, "Training", True, [-1, 2, 0, 5, -3])
        assert "Resume" in v.buttons and "+" in v.buttons
    finally:
        v.close()


def test_navigation_and_manual(monkeypatch):
    events = iter([pg.K_RETURN, pg.K_d, pg.K_p, pg.K_a, pg.K_p, pg.K_SPACE,
                   pg.K_r, pg.K_ESCAPE, pg.K_ESCAPE])
    monkeypatch.setattr(pg.event, "get", lambda: [pg.event.Event(pg.KEYDOWN, key=next(events))])
    transitions = []
    original = Warehouse.step

    def record(self, action):
        result = original(self, action)
        transitions.append((self.robot, self.steps, self.water))
        return result

    monkeypatch.setattr(Warehouse, "step", record)
    run()
    assert transitions == [((1, 2), 1, 8), ((1, 2), 2, 7)]
    assert list(MOVES.values()) == [0, 0, 1, 1, 2, 2, 3, 3, 4]


def test_visual_stop(tmp_path, monkeypatch):
    from train import train, Training
    monkeypatch.setattr(pg.event, "get", lambda: [pg.event.Event(pg.QUIT)])
    result = train(3, tmp_path, Training(capacity=256, warmup=32, validation_size=1),
                   visual=True, device="cpu")
    assert result["episodes"] == 1 and (tmp_path/"models/checkpoints/latest.pth").is_file()
