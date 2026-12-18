"""Small playable prototype. Training reuses the viewer and input handler."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame as pg
from config import ROOT
from environment import Warehouse
from renderer import Viewer, label, PANEL, MUTED, INK, ORANGE, BLUE
from sprites import flame

MOVES = {pg.K_w: 0, pg.K_UP: 0, pg.K_s: 1, pg.K_DOWN: 1, pg.K_a: 2,
         pg.K_LEFT: 2, pg.K_d: 3, pg.K_RIGHT: 3, pg.K_SPACE: 4}
MAPS = ("depot", "drill", "aisle", "supply", "foundry")


def command(event, view):
    if event.type == pg.QUIT:
        return "Exit"
    if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
        return next((name for name, rect in view.buttons.items()
                     if rect.collidepoint(view.point(event.pos))), None)
    if event.type == pg.KEYDOWN:
        keys = {pg.K_p: "Pause", pg.K_r: "Restart", pg.K_ESCAPE: "Menu",
                pg.K_MINUS: "-", pg.K_EQUALS: "+", pg.K_PLUS: "+"}
        return keys.get(event.key, MOVES.get(event.key))


DEMO = ROOT/"runs/easy_relative/models/checkpoints/episode_00050.pth"
WAREHOUSE_MODEL = ROOT/"models/warehouse_dqn.pth"
DEFAULT_MODEL = WAREHOUSE_MODEL


def menu(view, selected, name, model):
    s = view.s
    view.buttons.clear()
    s.fill(INK)
    pg.draw.rect(s, PANEL, (338, 80, 604, 560), border_radius=16)
    s.blit(pg.transform.scale(flame(3, pg.time.get_ticks()//100%8), (76, 88)), (442, 130))
    label(s, "FIREBOT", 537, 118, 72)
    label(s, "Autonomous Firefighting Using DQN", 455, 227, 21, MUTED)
    choices = ["Manual Control", "Map  /  "+name.title(), "Watch DQN" if model.is_file() else "Exit"]
    if model.is_file():
        choices.append("Exit")
    for i, item in enumerate(choices):
        view.button(item, 445, 300+i*57, 390, i == selected)
    label(s, "Arrows to select    /    Enter to open", 492, 544, 16, BLUE)
    msg = "Model: "+model.name[:35] if model.is_file() else "No model. Supply a checkpoint with --model."
    if model == WAREHOUSE_MODEL and model.is_file():
        msg = "Warehouse DQN   /   All five maps"
    elif model == DEMO and model.is_file():
        msg = "Diagnostic model   /   Episode 50   /   Try Drill"
    label(s, msg, 446, 586, 14, ORANGE)
    view.present()
    return choices


def run(manual=False, name="depot", model=DEFAULT_MODEL, watch=False,
        size=(1280, 720), screenshot=None, seed=42):
    if watch and not model.is_file():
        raise FileNotFoundError("No checkpoint. Supply an existing file with --model.")
    view = Viewer(size)
    clock = pg.time.Clock()
    selected, paused, q, net = 0, False, None, None
    mode = "Manual" if manual else "Menu"
    if watch:
        from agent import load_policy
        net = load_policy(model)
        mode = "DQN"
    env = Warehouse(name)
    env.use_policy(net)
    env.reset(seed)
    next_tick = pg.time.get_ticks() + (0 if screenshot else 600)
    try:
        while True:
            if mode == "Menu":
                choices = menu(view, selected, name, model)
            else:
                if (mode == "DQN" and not paused and env.reason == "running"
                        and pg.time.get_ticks() >= next_tick):
                    from agent import predict
                    q = predict(net, env.get_state())
                    env.step(int(q.argmax()))
                    next_tick = pg.time.get_ticks()+1000/view.speed
                title = f"Warehouse DQN  /  Ep {net.episode}" if model == WAREHOUSE_MODEL and net else model.name
                view.draw(env, mode, paused, q, {"title": title, "detail": "Greedy policy   /   epsilon 0"})
            if screenshot:
                screenshot.parent.mkdir(exist_ok=True, parents=True)
                pg.image.save(view.window, str(screenshot))
                return
            for event in pg.event.get():
                cmd = command(event, view)
                if cmd == "Exit":
                    return
                if mode == "Menu":
                    if event.type == pg.KEYDOWN:
                        if event.key in (pg.K_UP, pg.K_DOWN):
                            selected = (selected + (1 if event.key == pg.K_DOWN else -1)) % len(choices)
                        if event.key == pg.K_RETURN:
                            cmd = choices[selected]
                    if cmd in ("Exit", "Menu"):
                        return
                    if cmd == choices[1]:
                        name = MAPS[(MAPS.index(name)+1) % len(MAPS)]
                    if cmd == "Watch DQN" and model.is_file():
                        from agent import load_policy
                        net = load_policy(model)
                        mode = "DQN"
                    if cmd == "Manual Control":
                        mode = "Manual"
                    if mode != "Menu":
                        env = Warehouse(name)
                        env.use_policy(net if mode == "DQN" else None)
                        env.reset(seed)
                        paused, q = False, None
                        view.last = None
                        next_tick = pg.time.get_ticks()+500
                elif cmd == "Menu":
                    mode = "Menu"
                elif cmd == "Restart":
                    env.reset(seed)
                    next_tick = pg.time.get_ticks()+500
                    paused, q = False, None
                    view.last = None
                elif cmd in ("Pause", "Resume") and env.reason == "running":
                    paused = not paused
                elif cmd in ("+", "-"):
                    view.speed = max(1, min(30, view.speed+(1 if cmd == "+" else -1)))
                elif mode == "Manual" and isinstance(cmd, int) and not paused and env.reason == "running":
                    env.step(cmd)
            clock.tick(60)
    finally:
        view.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--manual", action="store_true")
    mode.add_argument("--watch", action="store_true")
    parser.add_argument("--map", dest="name", choices=MAPS, default="depot")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 720))
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    run(**vars(parser.parse_args()))
