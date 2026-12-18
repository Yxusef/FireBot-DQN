"""Plot only measured diagnostic data, including failures."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).parent/".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot(folder):
    results = folder/"results"
    history = pd.read_csv(results/"training_history.csv")
    loss_path = results/"optimization.csv"
    losses = pd.read_csv(loss_path) if loss_path.stat().st_size else None
    validation = pd.read_csv(results/"validation.csv")
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    fig.suptitle(f"FireBot   /   Training diagnostic   /   {folder.resolve().name}", fontsize=16)
    reward, loss, eps, success = ax.flat
    reward.plot(history.episode, history.reward, color="#8aa7bb", lw=0.9, label="Episode")
    reward.plot(history.episode, history.reward.rolling(10).mean(), color="#e06521", label="10-episode mean")
    if "learning_return" in history:
        reward.plot(history.episode, history.learning_return.rolling(10).mean(),
                    color="#346d45", label="Learning return (10-episode mean)")
    reward.set(xlabel="Episode", ylabel="Return (reward units)", title="All training episodes")
    reward.legend()
    if losses is not None:
        loss.plot(losses["update"], losses.loss, lw=.6, color="#206588")
    else:
        loss.text(.5, .5, "No updates during warm-up", ha="center")
    loss.set(xlabel="Gradient update", ylabel="Smooth L1", title="Minibatch loss")
    eps.plot(history.global_step, history.epsilon, color="#206588")
    eps.set(xlabel="Environment step", ylabel="Epsilon", title="Exploration", ylim=(0, 1.05))
    for stage, group in validation.groupby("stage"):
        success.plot(group.steps, group.success*100, "o-", label=f"Stage {stage}")
    success.set(xlabel="Environment step", ylabel="Success (%)", ylim=(-4, 105),
                title="Greedy validation by stage")
    success.legend()
    for _, row in history.loc[history.stage.diff() > 0].iterrows():
        for axis, key in [(reward, "episode"), (loss, "updates"), (eps, "global_step")]:
            axis.axvline(row[key], color="#aa5350", ls="--", lw=1)
            axis.text(row[key], .93, " "+str(int(row.stage)), transform=axis.get_xaxis_transform())
    for axis in ax.flat:
        axis.grid(alpha=.18)
    target = results/"graphs"/"diagnostic.png"
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, dpi=120)
    plt.close(fig)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("."))
    print(plot(parser.parse_args().run))
