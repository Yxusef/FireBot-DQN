import torch
from torch import nn
from config import FEATURES, HIDDEN, ACTIONS, SIZE


class DQN(nn.Module):
    def __init__(self, relative=False):
        super().__init__()
        self.relative = relative
        if relative:
            # One invertible pixel permutation per possible robot position.
            # Only the representation wraps. Movement still stops at walls.
            cells = torch.arange(SIZE**2).reshape(SIZE, SIZE)
            shifts = [torch.roll(cells, (SIZE//2-r, SIZE//2-c), dims=(0, 1))
                      for r in range(SIZE) for c in range(SIZE)]
            self.register_buffer("indices", torch.stack(shifts).flatten(1), persistent=False)
        a, b, c = HIDDEN
        self.layers = nn.Sequential(
            nn.Linear(FEATURES, a), nn.ReLU(),
            nn.Linear(a, b), nn.ReLU(),
            nn.Linear(b, c), nn.ReLU(),
            nn.Linear(c, len(ACTIONS)))

    def forward(self, state):
        if self.relative:
            walls, fires, robot, stations, extra = state.split([SIZE**2]*4 + [6], dim=-1)
            index = self.indices[robot.argmax(dim=-1)]
            centered = fires.gather(-1, index)
            # Zero out constant wall padding and restore intensity units internally.
            state = torch.cat(((1-walls)*0.2, centered*3, robot, stations, extra), dim=-1)
        return self.layers(state)


@torch.no_grad()
def bellman(rewards, terminated, next_q, gamma):
    # Truncations retain their bootstrap. True terminals have no future return.
    return rewards + gamma * (~terminated).float() * next_q.max(dim=1).values
