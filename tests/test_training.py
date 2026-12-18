import csv

import torch

from agent import load_policy
from config import Training
from evaluate import validate_policy
from train import train
from plots import plot


def test_train_resume_plot(tmp_path):
    cfg = Training(capacity=256, warmup=8, batch=8, frequency=4,
                   sync=12, relative=True, validation_size=2, save_every=2)
    first = train(3, tmp_path, cfg, device="cpu")
    assert first["weight_delta_l2"] > 0 and first["finite"]
    assert first["updates"] > 0 and first["syncs"] > 0
    path = tmp_path/"models/checkpoints/latest.pth"
    saved = torch.load(path, weights_only=True, map_location="cpu")
    assert saved["steps"] == first["steps"] and saved["optimizer"]["state"]
    assert saved["episode"] == 3
    net = load_policy(path)
    assert not net.training and net.relative
    assert len(validate_policy(net, 1, 2)) == 2
    second = train(5, tmp_path, resume=path, device="cpu")
    assert second["steps"] > first["steps"] and second["updates"] > first["updates"]
    with (tmp_path/"results/training_history.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(row["episode"]) for row in rows] == [1, 2, 3, 4, 5]
    assert int(rows[3]["buffer"]) == int(rows[3]["steps"])
    assert plot(tmp_path).is_file()
