from copy import deepcopy
import random

import torch
from torch import nn

from config import ACTIONS, FEATURES
from directional import DirectionalDQN
from dqn import DQN, bellman
from replay_buffer import ReplayBuffer


@torch.inference_mode()
def predict(net, state):
    inputs = torch.as_tensor(state, device=next(net.parameters()).device)
    return net(inputs.unsqueeze(0))[0].cpu().numpy()


def load_policy(path):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    cfg = saved["config"]
    net = DirectionalDQN(cfg.get("full_context", False)) if cfg.get("directional") else DQN(cfg.get("relative", False))
    net.load_state_dict(saved["policy"])
    net.episode = saved.get("episode", 0)
    return net.eval()


class Agent:
    def __init__(self, cfg, device="cpu"):
        self.cfg, self.device = cfg, device
        self.rng = random.Random(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.policy = (DirectionalDQN(cfg.full_context) if cfg.directional else DQN(cfg.relative)).to(device)
        self.target = deepcopy(self.policy).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.memory = ReplayBuffer(cfg.capacity, cfg.seed, self.policy.inputs if cfg.directional else FEATURES)
        self.steps = self.updates = self.syncs = 0

    @property
    def epsilon(self):
        c = self.cfg
        return c.epsilon_start + min(1, self.steps/c.decay)*(c.epsilon_min-c.epsilon_start)

    def select(self, state, visual=False):
        explore = self.rng.random() < self.epsilon
        q = predict(self.policy, state) if visual or not explore else None
        action = self.rng.randrange(len(ACTIONS)) if explore else int(q.argmax())
        return action, q

    def observe(self, state, action, reward, next_state, terminated, truncated):
        self.memory.add(state, action, reward, next_state, terminated, truncated)
        self.steps += 1
        c = self.cfg
        metrics = None
        if self.memory.size >= max(c.batch, c.warmup) and self.steps % c.frequency == 0:
            metrics = self.optimize()
        if self.steps % c.sync == 0:
            self.target.load_state_dict(self.policy.state_dict())
            self.syncs += 1
        return metrics

    def optimize(self):
        batch = self.memory.sample(self.cfg.batch)
        states, actions, rewards, following, terminal, _ = (
            torch.as_tensor(x, device=self.device) for x in batch)
        predicted = self.policy(states).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            target = bellman(rewards, terminal, self.target(following), self.cfg.gamma)
        loss = self.loss_fn(predicted, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.clip,
                                        error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        return dict(loss=loss.item(), grad_norm=norm.item(),
                    max_abs_q=predicted.detach().abs().max().item())
