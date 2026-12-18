"""Train standard DQN. Checkpoints are committed at episode boundaries."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
import signal
import time

import psutil
import torch

from agent import Agent
from config import Training, Mission, FEATURES, HIDDEN, REWARDS, PROMOTE, SPREAD
from environment import Warehouse
from directional import WIDTH, GLOBAL, learning_reward
from evaluate import validate_policy, summarize
from layouts import stage_map


def save(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def snapshot(agent, episode, stage, best, rng, seconds):
    architecture = (FEATURES, *HIDDEN, 5)
    if agent.cfg.directional:
        architecture = dict(rows=5, local=WIDTH, context=(GLOBAL, 8) if agent.cfg.full_context else (),
                            shared=(48, 32, 1))
    return dict(policy=agent.policy.state_dict(), target=agent.target.state_dict(),
                optimizer=agent.optimizer.state_dict(), episode=episode, stage=stage,
                best=best, seconds=seconds, steps=agent.steps, updates=agent.updates,
                syncs=agent.syncs, epsilon=agent.epsilon, config=asdict(agent.cfg),
                architecture=architecture, mission=asdict(Mission()),
                rewards=REWARDS, spread=SPREAD, exploration=agent.rng.getstate(),
                scenarios=rng.getstate(), replay_rng=agent.memory.rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if agent.device == "cuda" else [])


def restore(agent, rng, saved):
    if (saved["mission"] != asdict(Mission()) or saved["rewards"] != REWARDS
            or saved["spread"] != SPREAD):
        raise ValueError("Simulation config changed since checkpoint")
    agent.policy.load_state_dict(saved["policy"])
    agent.target.load_state_dict(saved["target"])
    agent.optimizer.load_state_dict(saved["optimizer"])
    agent.steps, agent.updates, agent.syncs = saved["steps"], saved["updates"], saved["syncs"]
    agent.rng.setstate(saved["exploration"])
    rng.setstate(saved["scenarios"])
    torch.set_rng_state(saved["torch_rng"])
    if agent.device == "cuda" and saved["cuda_rng"]:
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    agent.memory.rng.bit_generator.state = saved["replay_rng"]
    agent.memory.clear()  # Avoid a 350 MiB checkpoint. Warm up again before learning.


class Log:
    def __init__(self, path):
        new = not path.exists()
        self.handle = path.open("a", newline="")
        self.writer = None
        self.new = new

    def write(self, **row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.handle, fieldnames=row.keys())
            if self.new:
                self.writer.writeheader()
        self.writer.writerow(row)


def train(episodes, out, cfg=Training(), resume=None, visual=False, device="auto"):
    torch.set_num_threads(1)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    models, results = out/"models", out/"results"
    checkpoints = models/"checkpoints"
    latest = checkpoints/"latest.pth"
    saved = None
    if resume:
        saved = torch.load(resume, weights_only=True, map_location="cpu")
        cfg = Training(**saved["config"])
        if latest.exists() and resume.resolve() != latest.resolve():
            raise ValueError("Use latest.pth or a new --out directory when branching")
    elif (models/"untrained.pth").exists() or (results/"training_history.csv").exists():
        raise FileExistsError("Run already exists. Use --resume or choose a fresh --out directory.")
    if episodes < 1 or cfg.capacity < max(cfg.batch, cfg.warmup):
        raise ValueError("Invalid training budget or replay settings")
    checkpoints.mkdir(exist_ok=True, parents=True)
    results.mkdir(exist_ok=True, parents=True)
    agent = Agent(cfg, device)
    rng = random.Random(cfg.seed)
    episode, stage, best, elapsed = 0, 1, (0, -1.0, float("-inf")), 0.0
    if saved:
        restore(agent, rng, saved)
        episode, stage, best, elapsed = (saved[k] for k in ("episode", "stage", "best", "seconds"))
        if episodes <= episode:
            raise ValueError("--episodes is the total desired episode count, including completed episodes")
    else:
        save(models/"untrained.pth", snapshot(agent, 0, stage, best, rng, 0))
    start_weights = torch.cat([p.detach().flatten().cpu() for p in agent.policy.parameters()])
    start_steps, start_updates = agent.steps, agent.updates
    process = psutil.Process()
    history = Log(results/"training_history.csv")
    losses = Log(results/"optimization.csv")
    validation = Log(results/"validation.csv")
    start_time = time.perf_counter()
    stop = False
    view = None
    if visual:
        from visual_training import Monitor
        view = Monitor()

    def stop_after_episode(*_):
        nonlocal stop
        stop = True

    previous_handler = signal.signal(signal.SIGINT, stop_after_episode)

    def current():
        return snapshot(agent, episode, stage, best, rng, elapsed+time.perf_counter()-start_time)

    def check():
        nonlocal best, stage
        if cfg.directional:
            scores = []
            duration = 0.0
            for level in range(1, 6):
                metrics = summarize(validate_policy(agent.policy, level, cfg.validation_size))
                validation.write(episode=episode, steps=agent.steps, stage=level, **metrics)
                scores.append(metrics["wins"])
                duration += metrics["mean_steps"]
            rank = (sum(scores), min(scores), -duration if cfg.full_context else -metrics["mean_damage"])
            print(f"Validation {episode=} wins={scores} per {cfg.validation_size}", flush=True)
            if rank > best:
                best = rank
                save(models/"best_model.pth", current())
            if cfg.full_context and episode > 0 and stage <= len(PROMOTE):
                if scores[stage-1] / cfg.validation_size >= PROMOTE[stage-1]:
                    stage += 1
            return
        metrics = summarize(validate_policy(agent.policy, stage, cfg.validation_size))
        validation.write(episode=episode, steps=agent.steps, stage=stage, **metrics)
        print(f"Validation {episode=} {stage=} {metrics}", flush=True)
        # Higher-stage validation takes precedence, then success and lower damage.
        rank = (stage, metrics["success"], -metrics["mean_damage"])
        if rank > best:
            best = rank
            save(models/"best_model.pth", current())
        if episode > 0 and stage <= len(PROMOTE) and metrics["success"] >= PROMOTE[stage-1]:
            stage += 1
            agent.memory.clear()

    peak_mb = 0
    last_loss = None
    try:
        if not saved:
            check()
        while episode < episodes and not stop:
            episode += 1
            level = stage
            if not cfg.full_context:
                level = rng.randrange(1, stage) if stage > 1 and rng.random() < cfg.rehearsal else stage
            if cfg.directional:
                # Keep earlier tasks in replay and revisit them after promotions.
                if not cfg.full_context:
                    stage = min(5, 1 + (episode-1)//50)
                level = stage if rng.random() < 0.45 else rng.randint(1, stage)
            env = Warehouse(stage_map("training", level))
            env.use_policy(agent.policy)
            seed = rng.randrange(2**32)
            options = {"randomize": True}
            if cfg.directional:
                options["randomize"] = rng.random() < 0.8
                if level >= 3 and rng.random() < 0.25:
                    options["water"] = rng.randint(0, 3)
            state, _ = env.reset(seed, options)
            learning_return = 0.0
            while True:
                action, q = agent.select(state, visual)
                following, reward, done, truncated, info = env.step(action)
                signal_reward = learning_reward(env) if cfg.directional else reward
                learning_return += signal_reward
                metrics = agent.observe(state, action, signal_reward, following, done, truncated)
                if metrics:
                    last_loss = metrics["loss"]
                    losses.write(episode=episode, stage=stage, step=agent.steps,
                                 update=agent.updates, **metrics)
                if visual and not stop and view.wait(env, q, episode, agent.epsilon, last_loss,
                                                     lambda: stop):
                    stop = True
                state = following
                if done or truncated:
                    break
            rss = process.memory_info()
            peak_mb = max(peak_mb, getattr(rss, "peak_wset", rss.rss)/2**20)
            info.pop("reward_parts")
            if cfg.directional:
                info.update(learning_return=learning_return, randomized=options["randomize"],
                            initial_water=options.get("water", 3 if level == 3 else 8))
            history.write(episode=episode, stage=stage, level=level, seed=seed,
                          epsilon=agent.epsilon, global_step=agent.steps, updates=agent.updates,
                          buffer=agent.memory.size, peak_mb=peak_mb, **info)
            if episode % cfg.validate_every == 0 or episode == episodes or stop:
                check()
            if episode % 10 == 0:
                print(f"{episode=} steps={agent.steps} updates={agent.updates} eps={agent.epsilon:.3f}"
                      f" return={env.total:.2f} {env.reason}", flush=True)
            if episode == 1 or episode % cfg.save_every == 0 or episode == episodes or stop:
                for log in (history, losses, validation):
                    log.handle.flush()
                data = current()
                save(latest, data)
                if episode == 1 or episode % cfg.save_every == 0:
                    save(checkpoints/f"episode_{episode:05}.pth", data)
                if episode == episodes:
                    save(models/"final_model.pth", data)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        for log in (history, losses, validation):
            log.handle.close()
        if view:
            view.close()
    seconds = time.perf_counter()-start_time
    weights = torch.cat([p.detach().flatten().cpu() for p in agent.policy.parameters()])
    report = dict(device=device, episodes=episode, stage=stage, steps=agent.steps,
                  updates=agent.updates, syncs=agent.syncs, replay=agent.memory.size,
                  epsilon=agent.epsilon, seconds=seconds, session_steps=agent.steps-start_steps,
                  session_updates=agent.updates-start_updates, steps_s=(agent.steps-start_steps)/seconds,
                  peak_mib=peak_mb, weight_delta_l2=(weights-start_weights).norm().item(),
                  finite=bool(torch.isfinite(weights).all()), best=best, config=asdict(cfg))
    (results/f"session_{episode:05}.json").write_text(json.dumps(report, indent=2))
    print(report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--out", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--directional", action="store_true")
    p.add_argument("--local-only", action="store_true", help="Reproduce first directional experiment")
    p.add_argument("--relative", action="store_true", help="Relative input encoding with the default schedule")
    p.add_argument("--diagnostic", choices=["raw", "relative"])
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true")
    mode.add_argument("--visual", action="store_true")
    args = p.parse_args()
    if sum(bool(x) for x in (args.diagnostic, args.relative, args.directional, args.local_only)) > 1:
        p.error("Choose one training profile")
    if args.resume and (args.diagnostic or args.relative or args.directional or args.local_only):
        p.error("Resuming restores the saved configuration")
    if args.resume:
        source = args.resume.resolve().parent
        dest = args.out or (source.parent.parent if source.name == "checkpoints" else source.parent)
    else:
        dest = args.out or Path(".")
    cfg = Training(seed=args.seed, relative=args.relative)
    if args.directional or args.local_only:
        cfg = Training(seed=args.seed, directional=True, full_context=args.directional, lr=0.001, gamma=0.85,
                       warmup=512, decay=25000, sync=500, validate_every=100,
                       validation_size=32 if args.directional else 16, save_every=100, capacity=30000, frequency=4)
    if args.diagnostic:
        cfg = Training(seed=args.seed, warmup=512, decay=12000, sync=400, validate_every=50,
                       capacity=16000, frequency=2, relative=args.diagnostic == "relative")
    train(args.episodes, dest, cfg, args.resume, args.visual, args.device)
