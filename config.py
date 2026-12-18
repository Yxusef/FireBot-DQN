from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIZE = 15
FEATURES = 4 * SIZE**2 + 6
ACTIONS = ("Up", "Down", "Left", "Right", "Spray")
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
SPREAD = {"easy": (0, 0), "medium": (0.05, 10), "hard": (0.10, 8), "extreme": (0.15, 5)}
LEVELS = ("easy", "easy", "easy", "medium", "hard")
PROMOTE = (0.85, 0.75, 0.70, 0.60)
HIDDEN = (256, 128, 64)
REWARDS = dict(step=-0.05, damage=-0.01, collision=-1, fire_collision=-3,
               miss=-2, empty=-1, hit=2, extinguish=10, success=50,
               ignition=-12, deadline=-20, damage_limit=-50, uncontrolled=-50)


@dataclass(frozen=True)
class Mission:
    capacity: int = 8
    deadline: int = 150
    damage_limit: int = 1800
    fire_limit: int = 20


@dataclass(frozen=True)
class Training:
    seed: int = 42
    relative: bool = False
    directional: bool = False
    full_context: bool = False
    lr: float = 0.0005
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    decay: int = 100_000
    batch: int = 64
    capacity: int = 50_000
    warmup: int = 2000
    frequency: int = 4
    sync: int = 1000
    clip: float = 10.0
    validate_every: int = 100
    validation_size: int = 40
    save_every: int = 50
    rehearsal: float = 0.1
