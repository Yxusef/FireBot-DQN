"""Robot-relative sensor features and a weight-sharing Q-network."""
import numpy as np
import torch
from torch import nn
from config import DIRECTIONS, FEATURES, SIZE

# Each direction has the same set of sensor readings. A fifth row represents spray.
WIDTH = 24
INPUTS = 5 * WIDTH
GLOBAL = FEATURES + SIZE**2


def bearing(offset, axis):
    dr, dc = offset
    r, c = axis
    along = dr*r + dc*c
    distance = abs(dr) + abs(dc)
    return (along / max(1, distance), int(along > 0), int(along < 0))


def sensors(env):
    """No route search. Distances ignore walls, so detours must be learned."""
    r, c = env.robot

    def distance(p):
        return abs(p[0]-r) + abs(p[1]-c)

    hot = min(env.fires, key=lambda p: (distance(p), p), default=env.robot)
    pump = min(env.stations, key=lambda p: (distance(p), p))
    fire_offset = (hot[0]-r, hot[1]-c)
    water_offset = (pump[0]-r, pump[1]-c)
    common = [env.water/env.rules.capacity, int(env.water == 0), int(env.water == 1),
              min(distance(hot)/12, 1), min(distance(pump)/12, 1),
              int(distance(hot) == 1), env.fires.get(hot, 0)/3,
              min(len(env.fires)/5, 1), int(len(env.fires) == 1),
              1-env.steps/env.rules.deadline, env.probability]
    rows = []
    for dr, dc in DIRECTIONS:
        cell = (r+dr, c+dc)
        far = (r+2*dr, c+2*dc)
        rows.append(common + [0, int(cell not in env.floor), int(cell in env.fires),
                              int(cell in env.stations), int(far not in env.floor),
                              min(1, env.visits.get(cell, 0)/3), int(cell in env.visits),
                              *bearing(fire_offset, (dr, dc)), *bearing(water_offset, (dr, dc))])
    rows.append(common + [1] + [0]*12)
    local = np.asarray(rows, dtype=np.float32).ravel()
    if not env.full_context:
        return local
    trail = np.zeros((SIZE, SIZE), dtype=np.float32)
    for pos, visits in env.visits.items():
        trail[pos] = min(3, visits)/3
    return np.concatenate((local, env.grid_state(), trail.ravel()))


class DirectionalDQN(nn.Module):
    """Apply one learned scorer to all five rows, returning five linear Q-values."""
    directional = True

    def __init__(self, full_context=False):
        super().__init__()
        self.full_context = full_context
        self.inputs = INPUTS + (GLOBAL if full_context else 0)
        width = WIDTH
        if full_context:
            self.context = nn.Sequential(nn.Linear(GLOBAL, 8), nn.Tanh())
            width += 8
        self.layers = nn.Sequential(nn.Linear(width, 48), nn.ReLU(),
                                    nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, state):
        rows = state[:, :INPUTS].reshape(-1, 5, WIDTH)
        if self.full_context:
            # Broadcast the same learned map embedding to all five actions.
            context = self.context(state[:, INPUTS:]) * 0.2
            rows = torch.cat((rows, context[:, None, :].expand(-1, 5, -1)), dim=-1)
        return self.layers(rows).squeeze(-1)


def learning_reward(env):
    """Smaller terminal spike and explicit revisit cost, training only."""
    invalid = -5.0 if env.full_context else -2.0
    action_reward = {"hit": 2.5, "extinguish": 3., "collision": invalid,
                     "fire_collision": invalid, "empty": invalid, "miss": invalid}
    terminal = {"success": 2., "deadline": -3., "damage_limit": -5., "uncontrolled": -5.}
    return (action_reward.get(env.event, 0.) + terminal.get(env.reason, 0.)
            - 0.1 - 0.01*sum(env.fires.values()) - 3.5*env.new_count
            - 0.65*min(env.revisits, 2))
