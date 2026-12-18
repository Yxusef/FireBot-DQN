"""Greedy validation only. Held-out test layouts stay sealed until final evaluation."""
import argparse
from pathlib import Path
import statistics

import torch
from agent import load_policy, predict
from environment import Warehouse
from layouts import stage_map


def validate_policy(net, stage, count, seed=1000000):
    was_training = net.training
    net.eval()
    env = Warehouse(stage_map("validation", stage), "validation")
    results = []
    env.use_policy(net)
    with torch.inference_mode():
        for i in range(count):
            state, _ = env.reset(seed+i, {"randomize": True})
            while True:
                action = int(predict(net, state).argmax())
                state, _, done, truncated, info = env.step(action)
                if done or truncated:
                    results.append(info)
                    break
    net.train(was_training)
    return results


def summarize(rows):
    wins = sum(r["reason"] == "success" for r in rows)
    return dict(episodes=len(rows), wins=wins, success=wins/len(rows),
                mean_reward=statistics.mean(r["reward"] for r in rows),
                mean_steps=statistics.mean(r["steps"] for r in rows),
                mean_damage=statistics.mean(r["damage"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--stage", type=int, choices=range(1, 6), default=1)
    p.add_argument("--seed", type=int, default=1000000)
    args = p.parse_args()
    torch.set_num_threads(1)
    print("Validation", summarize(validate_policy(load_policy(args.model), args.stage,
                                                args.episodes, args.seed)))
