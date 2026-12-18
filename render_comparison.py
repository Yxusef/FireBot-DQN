"""Export the README replay from the two saved policies, without scripted actions."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame as pg
import torch
from PIL import Image

from agent import load_policy, predict
from config import ROOT, ACTIONS
from environment import Warehouse
from renderer import Viewer, label, INK, PANEL, ORANGE, BLUE, MUTED


def export():
    torch.set_num_threads(1)
    players = []
    for path in ("runs/easy_relative/models/checkpoints/episode_00050.pth",
                 "models/warehouse_dqn.pth"):
        net = load_policy(ROOT / path)
        env = Warehouse("aisle")
        env.use_policy(net)
        env.reset(42)
        players.append((net, env, Viewer()))

    canvas = pg.Surface((944, 612))
    frames, delays = [], []
    for step in range(151):
        canvas.fill(INK)
        for i, (net, env, view) in enumerate(players):
            if step and env.reason == "running":
                env.step(int(predict(net, env.get_state()).argmax()))
            if step > 25 and step != 150:
                continue  # Simulate every decision, skip rendering the repetitive tail.
            x = 16 + 464*i
            color = (ORANGE, BLUE)[i]
            pg.draw.rect(canvas, PANEL, (x, 12, 448, 588), border_radius=10)
            label(canvas, ("Early DQN", "Warehouse DQN")[i], x+14, 21, 24, color)
            label(canvas, f"EP {net.episode}", x+432, 26, 17, MUTED, True)
            now = env.steps*250
            view.board(env, now)
            view.board(env, now+155)
            board = view.s.subsurface((142, 74, 600, 600))
            canvas.blit(pg.transform.scale(board, (420, 420)), (x+14, 66))
            status = env.reason.upper() if env.reason != "running" else (
                ACTIONS[env.action] if step else "Ready")
            label(canvas, status, x+14, 498, 22, color)
            label(canvas, f"Step {env.steps} / 150", x+432, 500, 20, right=True)
            label(canvas, f"Fires   {len(env.fires)}      Water   {env.water}/8      Wasted   {env.wasted}",
                  x+14, 544, 19, MUTED)
        if step <= 25 or step == 150:
            frames.append(Image.frombytes("RGB", canvas.get_size(), pg.image.tobytes(canvas, "RGB")))
            delays.append({0: 950, 22: 900, 150: 2400}.get(step, 290))
    frames[0].save(ROOT/"assets/aisle.gif", save_all=True, append_images=frames[1:],
                   duration=delays, loop=0, optimize=True)
    pg.quit()


if __name__ == "__main__":
    export()
