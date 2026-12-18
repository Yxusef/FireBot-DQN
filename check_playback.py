"""Reproduce the Watch DQN defaults and compare policies on paired, seeded starts."""
import argparse
import csv
from pathlib import Path

import torch

from agent import load_policy, predict
from config import ROOT
from environment import Warehouse
from layouts import stage_map


def play(net, env, seed, randomized):
    env.use_policy(net)
    state, _ = env.reset(seed, {"randomize": randomized})
    actions = []
    while env.reason == "running":
        q = predict(net, state)
        action = int(q.argmax())
        actions.append("UDLRS"[action])
        state, _, _, _, info = env.step(action)
    info.pop("reward_parts")
    return dict(map=env.name, seed=seed, actions="".join(actions), **info)


def check(models, output, count, seed):
    torch.set_num_threads(1)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="") as f:
        writer = None
        for model in models:
            net = load_policy(model)
            print(model, "episode", net.episode, flush=True)
            for group in ("menu", "training", "validation"):
                wins = []
                for stage in range(1, 6):
                    split = "training" if group == "menu" else group
                    env = Warehouse(stage_map(split, stage), split)
                    total = 0
                    for s in ([42] if group == "menu" else range(seed, seed+count)):
                        result = play(net, env, s, group != "menu")
                        total += result["reason"] == "success"
                        row = dict(model=str(model), episode=net.episode, group=group, **result)
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
                        if group == "menu":
                            print(env.name, env.reason, env.steps, "steps,", env.collisions,
                                  "collisions,", env.wasted, "wasted,", env.refills, "refills")
                    wins.append(total)
                print(group, wins, sum(wins), "wins", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, nargs="+",
                   default=[Path("runs/easy_relative/models/checkpoints/episode_00050.pth"),
                            Path("models/warehouse_dqn.pth")])
    p.add_argument("--output", type=Path, default=ROOT/"results/playback.csv")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--seed", type=int, default=4000000)
    args = p.parse_args()
    check(args.models, args.output, args.count, args.seed)
