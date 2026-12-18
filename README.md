# FIREBOT · Autonomous firefighting with Deep Q-Learning

[اقرأ القصة بالعربي](README.ar.md) · [Run the simulator](#run-the-simulator) · [Training guide](GUIDE.md) · [Experiment log](CHECKPOINT.md) · [Raw decisions](results/playback.csv)

**Two fires. Eight units of water. One robot that kept walking in circles.**

On its first warehouse demonstration, the robot sprayed an empty corridor five times. Then it found two perfectly safe tiles and spent the rest of its mission walking between them. It never hit a wall. It never put out a fire, either.

Here's what changed when we trained a second Deep Q-Network (DQN). Watch the water counter on the left and the detour on the right.

![Two actual Aisle runs side by side. The early policy oscillates while the warehouse policy puts out both fires.](assets/aisle.gif)

*Same Aisle layout, seed 42, greedy decisions. The right side freezes at success. After step 25 the animation skips to the deadline on the left. [Render it yourself](render_comparison.py) or [see the final frame](results/aisle_end.png).*

## Why this warehouse is hard

A firefighting robot has to decide what to do **next**. The closest flame might be behind a wall. A detour takes time, but spraying early burns through the tank. On Depot, four fires start with a combined intensity of ten. Even if every spray lands and nothing spreads, eight units cannot finish the job. At some point the robot has to make its way to the blue refill station.

FIREBOT is an Advanced Machine Learning project built around those decisions. You can drive the robot, watch the checkpoint play, or train a new network entirely on CPU. The fire model is an educational abstraction. It has no real emergency or safety application.

![Manual control on Depot with an eight-unit tank, four active fires and the mission dashboard](results/manual.png)

## Run the simulator

Both policies in the replay are included. You can watch them immediately after installing the dependencies. These commands use Windows PowerShell and Python 3.10 x64.

```powershell
git clone https://github.com/Yxusef/FireBot-DQN.git
cd FireBot-DQN
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe main.py --watch --map aisle
```

Press **R** to replay, **P** to pause and **Esc** for the menu. Click the map name to cycle through all five layouts. Choose **Manual Control** to try the same mission yourself. Use **WASD** or **arrows** to move and **Space** to spray. Enter the blue drop to refill. In playback, **+** and **−** adjust speed. Each manual key press advances one step.

Want to reproduce the original bug? Run the earlier checkpoint on the same starting position.

```powershell
.\.venv\Scripts\python.exe main.py --watch --map aisle --model runs/easy_relative/models/checkpoints/episode_00050.pth
```

## The clue was in the action log

The original network had already solved **86 of 100** randomized basic missions in an earlier validation check. The fixed Drill demonstration took four moves. It was easy to believe the agent was ready for a warehouse.

Then we opened [the Aisle trace](results/playback.csv).

```text
Early policy       S S S S S  R R  D D D  U D U D U D ...
Warehouse policy   R R D D D  L L  D D  S S  R R R R R R  U U U U  S
```

Here **S means spray**. The other letters mean up, down, left and right. The second robot goes around the crates, puts out the stronger fire with two sprays, crosses the refill station and finishes the last fire. These are recorded decisions. The simulator never feeds either sequence back to the robot.

Three findings guided the redesign.

1. **The old checkpoint had a narrow education.** Playback loaded an early policy trained on a single fire in an open room. Even two-fire training starts on Aisle originally used intensity one for both fires. The menu placed a stronger fire near the bottom left.
2. **A return trip looked much like a first visit.** Time and damage changed, but the observation had no record of the corridor the robot had just explored. We added a visit map that resets on extinguishing or refilling. A small training cost discourages repeated moves onto the same tiles.
3. **More training could erase a useful skill.** In an earlier run, basic validation wins fell from 86 to 30 to zero at episodes 50, 100 and 150. The revised curriculum keeps replay across promotions, revisits earlier maps and scores checkpoints across all five validation layouts.

Several things changed together. This experiment measures the combined result. It cannot tell us how much improvement came from each change alone.

## What the network actually learns

At each step the environment exposes five choices. The robot can move one cell in any cardinal direction or spray. Walls, crates and fire block movement. A spray consumes one available unit even on a miss. When several fires are adjacent, the environment reduces the strongest by one level, breaking ties in up, down, left, right order. **The network decides whether to spray.**

| Input | Size | What it contributes |
|---|---:|---|
| Four 15 × 15 planes and six scalars | 906 | Blockers, fire intensity, robot, station, water, time, damage and spread timing |
| Visit plane | 225 | Recent movement since the last extinguishing or refill |
| Five action rows | 120 | Local obstacles, visits, water and bearings relative to each action |
| **Total** | **1,251** | One observation, five predicted returns |

[DirectionalDQN](directional.py) compresses the grid, scalars and trail into eight learned features. It joins those features to each 24-value action row. A shared network with 48 and 32 hidden units produces one linear Q-value per row. Bearings ignore walls. They cannot supply a route around the crates.

During training, epsilon-greedy exploration lets the agent try actions. [Replay memory](replay_buffer.py) stores the outcomes. [The optimizer](agent.py) samples 64 transitions and trains the selected action toward the standard [DQN target](dqn.py).

```text
terminal transition   target = reward
otherwise             target = reward + 0.85 × max Q_target(next state, action)
```

Adam minimizes Smooth L1 loss. The target network copies the policy every 500 environment steps. The deadline counts as terminal because remaining time is part of the mission. During playback, the largest predicted Q-value wins. Q-values estimate discounted return, so the dashboard can show negative numbers.

**Could a hidden controller be rescuing the robot?** [One regression test](tests/test_playback.py) sets every network weight to zero. All five outputs tie. The first action wins and the robot collides 150 times. Even then, no fallback chooses another action. The [search utility](tests/test_solvability.py) only checks map feasibility in tests.

### A reward bug worth remembering

A new ignition once cost two points, while extinguishing it paid ten. A two-step example earned **+7.87** for letting the situation deteriorate and restoring it. Charging twelve points per ignition changed that example to **−2.13**. The [regression test](tests/test_environment.py) checks that the cycle stays unprofitable.

The dashboard uses one mission score for every policy. The warehouse agent trains on a separate signal with a smaller completion bonus, stronger invalid-action penalties and a capped revisit cost. [The guide lists both formulas](GUIDE.md#warehouse-dqn). Success means every fire is out, regardless of return.

## Did it work beyond the replay?

The same five menu starts, with seed 42, produced these results. All five warehouse runs ended with zero collisions and zero wasted sprays.

| Map | What makes it interesting | Early DQN | Warehouse DQN |
|---|---|---:|---:|
| Drill | One small fire | 4 steps | 4 steps |
| Aisle | Dividing wall and crates | Deadline | 22 steps |
| Supply | Starts with three water units | Deadline | 24 steps |
| Foundry | Fire can spread | Deadline | 39 steps |
| Depot | Multiple rooms and mandatory refill | Deadline | 49 steps |

Next we ran **100 seeded starts per layout** for each policy. The paired evaluation used seeds 4,000,000 through 4,000,099, with exploration off. Different seeds may produce the same start.

| Scenario group | Early DQN | Warehouse DQN |
|---|---:|---:|
| Five playable training layouts | 112/500 (22.4%) | 500/500 (100%) |
| Five validation layouts | 109/500 (21.8%) | 485/500 (97%) |

**Where did the other 15 missions go?** Thirteen reached the deadline and two hit the damage limit. The largest validation map, Annex, accounted for seven failures. Repetition can still occur. The playable layouts were used for training, and validation layouts informed model selection. The two [held-out test layouts](maps/testing) have no final policy score here.

### Why ship episode 600 after training for 1,500?

Every 100 episodes we evaluated 32 starts on each validation layout. Episode 600 won 159 of 160 missions. Episode 1,500 won 158. We ranked by total wins, then worst-layout wins, then duration. The bundled checkpoint is the best under that rule. Those 160 selection cases differ from the 500-case validation check above.

![Actual mission and training returns, loss, exploration and validation results across the curriculum](runs/directional_v2/results/graphs/diagnostic.png)

The [recorded CPU run](runs/directional_v2/results/session_01500.json) took 114.96 seconds, covering 66,946 environment steps and 16,609 optimizer updates. It used one training seed, 42. Runtime varies by machine. [The experiment log](CHECKPOINT.md) also records an intermediate model that did slightly better on a separate validation sample.

## Reproduce or extend the experiment

From the repository root, use a fresh output folder for each training run. The commands below keep the bundled checkpoint and historical logs intact.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe check_playback.py --output results/repeat.csv
.\.venv\Scripts\python.exe train.py --directional --headless --episodes 1500 --out runs/repeat
.\.venv\Scripts\python.exe plots.py --run runs/repeat
.\.venv\Scripts\python.exe main.py --watch --map depot --model runs/repeat/models/best_model.pth
```

| If you want to understand… | Start here |
|---|---|
| How one simulation step works | [Environment](environment.py) · [Robot](robot.py) · [Fire](fire.py) · [Map validation](layouts.py) |
| How a decision becomes a weight update | [Sensors and scorer](directional.py) · [Agent](agent.py) · [Training loop](train.py) |
| How to inspect the evidence | [Comparison script](check_playback.py) · [Validation CSV](runs/directional_v2/results/validation.csv) · [Session notes](CHECKPOINT.md) |
| How the warehouse comes to life | [Pygame app](main.py) · [Renderer](renderer.py) · [Procedural pixel art](sprites.py) |

Python and NumPy run the simulation. PyTorch implements DQN directly. Pygame handles the interactive display, pandas and Matplotlib produce the charts, Pillow encodes the replay, psutil measures memory and pytest checks behavior. No data downloads, network calls or external AI services are required during gameplay.
