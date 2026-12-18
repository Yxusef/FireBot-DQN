"""Discrete warehouse simulation. Pygame is only imported on render()."""
import numpy as np

import fire
import robot
from config import Mission, REWARDS, SIZE, LEVELS, SPREAD
from layouts import layout, sample_positions


def reward_parts(event, intensity, new_count, reason):
    parts = {"step": REWARDS["step"], "damage": intensity * REWARDS["damage"]}
    if event in REWARDS:
        parts[event] = REWARDS[event]
    if new_count:
        parts["ignition"] = new_count * REWARDS["ignition"]
    if reason != "running":
        parts[reason] = REWARDS[reason]
    return parts


class Warehouse:
    def __init__(self, name="depot", split="training", rules=Mission()):
        self.name, self.split, self.rules = name, split, rules
        self.grid, self.floor, self.stations, self.start, self.initial, self.stage = layout(split, name)
        self.template = np.zeros((4, SIZE, SIZE), dtype=np.float32)
        self.template[0].fill(1)
        for pos in self.floor:
            self.template[0][pos] = 0
        for pos in self.stations:
            self.template[3][pos] = 1
        self.viewer = None
        self.directional = self.full_context = False

    def use_policy(self, net):
        """Select the checkpoint's observation format before reset."""
        self.directional = getattr(net, "directional", False)
        self.full_context = getattr(net, "full_context", False)

    def reset(self, seed=None, options=None):
        options = options or {}
        scenario, weather = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(weather)
        self.robot, self.fires = self.start, self.initial.copy()
        if options.get("randomize"):
            self.robot, self.fires = sample_positions(np.random.default_rng(scenario),
                                                     self.stage, self.floor, self.stations)
        self.difficulty = options.get("difficulty", LEVELS[self.stage - 1])
        self.probability, self.interval = SPREAD[self.difficulty]
        self.water = options.get("water", 3 if self.stage == 3 else self.rules.capacity)
        if not isinstance(self.water, int) or not 0 <= self.water <= self.rules.capacity:
            raise ValueError("Invalid initial water")
        self.visits = {self.robot: 1}
        self.revisits = self.new_count = 0
        self.steps = self.damage = self.out = self.ignitions = self.collisions = 0
        self.used = self.wasted = self.refills = 0
        self.initial_count = len(self.fires)
        self.burnt = set()
        self.reason = "running"
        self.event, self.target, self.action = "ready", None, None
        self.total = 0.0
        self.parts = {}
        return self.get_state(), self.info()

    def get_state(self):
        if self.directional:
            from directional import sensors
            return sensors(self)
        return self.grid_state()

    def grid_state(self):
        planes = self.template.copy()
        for pos, strength in self.fires.items():
            planes[1][pos] = strength / 3
        planes[2][self.robot] = 1
        countdown = self.interval - self.steps % self.interval if self.interval else 0
        scalars = np.array([self.water / self.rules.capacity,
                            1 - self.steps / self.rules.deadline,
                            min(1, self.damage / self.rules.damage_limit),
                            self.probability, self.interval / 10, countdown / 10], np.float32)
        return np.concatenate((planes.ravel(), scalars))

    def info(self):
        return dict(steps=self.steps, reason=self.reason, event=self.event,
                    reward_parts=self.parts.copy(), reward=self.total, water=self.water,
                    water_used=self.used, wasted=self.wasted, refills=self.refills,
                    initial_fires=self.initial_count, active=len(self.fires),
                    extinguished=self.out, intensity=sum(self.fires.values()),
                    ignitions=self.ignitions, damage=self.damage, collisions=self.collisions)

    def step(self, action):
        if self.reason != "running":
            raise RuntimeError("Mission ended. Call reset first.")
        if not isinstance(action, (int, np.integer)) or not 0 <= action < 5:
            raise ValueError("Expected an integer action in 0..4")
        self.action = int(action)
        self.steps += 1
        self.event, self.target = robot.act(self, action)
        self.revisits = 0
        if self.event in ("extinguish", "refill"):
            self.visits = {self.robot: 1}
        elif self.event == "move":
            self.revisits = self.visits.get(self.robot, 0)
            self.visits[self.robot] = self.revisits + 1
        self.collisions += int(self.event in ("collision", "fire_collision"))
        new = set()
        if self.interval and self.steps % self.interval == 0:
            new = fire.spread(self.fires, self.floor, self.stations, self.robot,
                              self.rng, self.probability)
            self.ignitions += len(new)
        self.new_count = len(new)
        intensity = sum(self.fires.values())
        self.damage += intensity
        if not self.fires:
            self.reason = "success"
        elif len(self.fires) >= self.rules.fire_limit:
            self.reason = "uncontrolled"
        elif self.damage >= self.rules.damage_limit:
            self.reason = "damage_limit"
        elif self.steps >= self.rules.deadline:
            self.reason = "deadline"
        self.parts = reward_parts(self.event, intensity, len(new), self.reason)
        reward = sum(self.parts.values())
        self.total += reward
        # The deadline is observable and part of this finite-horizon task.
        return self.get_state(), reward, self.reason != "running", False, self.info()

    def render(self):
        from renderer import Viewer
        if self.viewer is None:
            self.viewer = Viewer()
        return self.viewer.draw(self)

    def close(self):
        if self.viewer:
            self.viewer.close()
            self.viewer = None
