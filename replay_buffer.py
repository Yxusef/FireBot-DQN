import numpy as np
from config import FEATURES


class ReplayBuffer:
    def __init__(self, capacity, seed, features=FEATURES):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.states = np.empty((capacity, features), np.float32)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(capacity, np.int64)
        self.rewards = np.empty(capacity, np.float32)
        self.terminated = np.empty(capacity, bool)
        self.truncated = np.empty(capacity, bool)
        self.clear()

    def clear(self):
        self.size = self.index = 0

    def add(self, state, action, reward, next_state, terminated, truncated):
        i = self.index
        self.states[i], self.next_states[i] = state, next_state
        self.actions[i], self.rewards[i] = action, reward
        self.terminated[i], self.truncated[i] = terminated, truncated
        self.index = (i + 1) % self.capacity
        self.size = min(self.size+1, self.capacity)

    def sample(self, batch):
        indices = self.rng.choice(self.size, batch, replace=False)
        return tuple(column[indices] for column in
                     (self.states, self.actions, self.rewards, self.next_states,
                      self.terminated, self.truncated))
