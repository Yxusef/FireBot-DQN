from layouts import neighbors


def act(env, action):
    """Apply one action and return the outcome and spray target."""
    if action < 4:
        dest = tuple(neighbors(env.robot))[action]
        if dest not in env.floor:
            return "collision", None
        if dest in env.fires:
            return "fire_collision", None
        env.robot = dest
        if dest in env.stations and env.water < env.rules.capacity:
            env.water = env.rules.capacity
            env.refills += 1
            return "refill", None
        return "move", None

    if not env.water:
        return "empty", None
    env.water -= 1
    env.used += 1
    # max keeps the first tied entry in Up, Down, Left, Right order.
    target = max(neighbors(env.robot), key=lambda p: env.fires.get(p, 0))
    if target not in env.fires:
        env.wasted += 1
        return "miss", None
    env.fires[target] -= 1
    if env.fires[target]:
        return "hit", target
    del env.fires[target]
    env.burnt.add(target)
    env.out += 1
    return "extinguish", target
