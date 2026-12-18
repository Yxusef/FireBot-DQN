"""Recheck fixed checkpoints on validation maps only. No model selection or learning."""
import argparse
import csv
from pathlib import Path

import torch

from agent import load_policy
from evaluate import summarize, validate_policy


def check_run(folder, count=100, seed=2000000):
    torch.set_num_threads(1)
    models = folder/"models"
    snapshots = [("initial", models/"untrained.pth"),
                 ("ep50", models/"checkpoints/episode_00050.pth"),
                 ("ep100", models/"checkpoints/episode_00100.pth"),
                 ("last", models/"final_model.pth")]
    all_rows = []
    for label, path in snapshots:
        net = load_policy(path)
        for stage in (1, 2):
            rows = validate_policy(net, stage, count, seed)
            print(label, stage, summarize(rows), flush=True)
            for i, row in enumerate(rows):
                row.pop("reward_parts")
                all_rows.append(dict(model=label, stage=stage, seed=seed+i, **row))
    with (folder/"results/recheck.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0])
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("runs/easy_relative"))
    check_run(parser.parse_args().run)
