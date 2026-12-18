# FIREBOT

A Python warehouse simulator and a standard PyTorch Deep Q-Network. This educational grid world simplifies fire behavior. It has no real-world firefighting or safety application. Watch DQN uses a retrained policy across all five playable maps. [Playback results](CHECKPOINT.md) include limitations and the earlier prototype history.

## Run on Windows

From this folder in PowerShell, use the existing environment directly.

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe main.py --manual --map depot --size 1280 720
.\.venv\Scripts\python.exe main.py --watch --map aisle
.\.venv\Scripts\python.exe -m pytest -q
```

For a fresh machine, install Python 3.10 x64 and run the following once. The locked file records the Windows environment. The shorter requirements.txt pins direct dependencies. Training detects CUDA with a CUDA-enabled PyTorch build. This installation uses CPU.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\Activate.ps1
```

Commands below assume activation. You can always substitute `.\.venv\Scripts\python.exe` for `python`. Runtime is offline. Only load trusted checkpoints.

## Controls

Click the map button to cycle Depot, Drill, Aisle, Supply and Foundry. Use arrows and Enter in the menu. Manual mode advances one simulation step per key press. WASD or arrows move, Space sprays, P pauses, R restarts, Esc returns. Drive onto the blue drop to refill. In playback and visual training use + and - to change speed. The five bars show signed Q-values for the last decision. Watch defaults to `models/warehouse_dqn.pth` (episode 600). Use `--model` for other checkpoints.

## Training and validation

The deployed run used the following profile on CPU. Pick a fresh output directory for every new run. Training never overwrites the bundled policy. Preview a candidate with `--model` first.

```powershell
python train.py --directional --headless --episodes 1500 --out runs/repeat
python main.py --watch --map depot --model runs/repeat/models/best_model.pth
python train.py --directional --visual --episodes 5 --out runs/visual
python evaluate.py --model models/warehouse_dqn.pth --stage 2 --episodes 100 --seed 4000000
python check_playback.py
python plots.py --run runs/directional_v2
python sprites.py
```

The comparison needs the original episode 50 model from this workspace. To check only the bundled model, run `python check_playback.py --models models/warehouse_dqn.pth --output results/current.csv`. Use `--directional` for new warehouse training. Omitting the profile selects the original dense diagnostic. `--local-only` reproduces the intermediate local-sensor experiment.

Ctrl+C or Stop & save requests a stop at the episode boundary. Resume restores weights, optimizer, counters, configuration and random generator states. The replay data is omitted to save space and warms up again. A resumed run can diverge from uninterrupted training. The episode budget includes completed episodes. To continue an interrupted run, use `python train.py --resume runs/repeat/models/checkpoints/latest.pth --episodes 1500`.

## Warehouse DQN

- The network sees 906 original features, a 225-cell visit plane and five 24-feature rows. Visits reset on extinguishing or refilling. A learned eight-unit embedding encodes the global state and trail. Each row describes one action using the same sensors, including water, nearby walls, adjacent fires and signed bearings to the closest fire and refill station. Distances ignore walls. Signed projections are in [-1,1]. No route is computed.
- `directional.py` scores the five rows with shared weights (48 and 32 ReLU units, one linear value per action). Playback always picks the greatest predicted Q, even when a collision would result. There is no action mask, loop-breaking fallback or search. Standard DQN still uses replay, target maxima, terminal masking, Huber loss and Adam.
- The mission score below stays identical for every agent. Training uses a separate signal to reduce the terminal spike and discourage loops. It gives +2.5 for a hit, +3 for extinguishing, -5 for invalid actions, -0.1 each step, -0.01 per intensity unit and -3.5 per ignition. Re-entering a visited tile via a move costs 0.65 per previous visit capped at two. Terminal adjustments are +2 for success, -3 for deadline and -5 for other failures. The episode CSV records both `reward` and `learning_return`.
- Each episode samples the current level with probability 0.45 or uniformly samples all unlocked levels otherwise. Replay survives promotion. Starts are randomized 80% of the time. Levels 3-5 also vary initial water in 25% of episodes. Stage 2 now includes intensity 2 when it has two fires. Scores for the previous training distribution are historical.
- Every 100 episodes, rank policies by total wins across all five validation maps, then worst-map wins, then shorter mean duration. Promotions require 85%, 75%, 70% and 60% on the current stage. See `runs/directional_v2/results/` for all logs. The test split stays out of selection.

## Code and environment

- `config.py` holds mission, spread, reward and training parameters. `layouts.py` reads `maps/{training,validation,testing}`. In JSON grids, # is a wall, C a crate, . floor, R the start, W a station, 1-3 initial fire intensities. Randomized starts replace R and fires. The geometry check is separate from action selection.
- `environment.py`, `robot.py`, `fire.py` implement reset, step, get_state, render and close. Actions 0-4 are up, down, left, right and spray. Spray consumes one available unit even on a miss. It targets the strongest adjacent fire, breaking ties in movement order. The tank holds eight units. Stage 3 starts with three.
- Only free floor can ignite. After each action, each existing fire can ignite one eligible neighbor from a common snapshot. Easy disables spread. Medium, hard and extreme use 5% every 10 steps, 10% every 8 and 15% every 5 respectively. A seeded event grid keeps rolls aligned independently of rendering. Damage accumulates the post-spread intensity sum. Success, 20 fires, 1,800 damage or the 150-step deadline are true terminals, in that order.
- Every step gives -0.05 and -0.01 per current intensity unit. Exclusive action outcomes give +2 for partial reduction, +10 for extinguishing, -1 for blocked movement or empty spray, -3 for entering fire and -2 for a miss. Movement and refills pay zero. Each ignition adds -12 to offset its potential +10 and retain a -2 spread cost. The original -2 gave +7.87 for one spread and subsequent extinguishing in a two-step check. Add +50 for success, -20 for deadline or -50 for either other failure. Inspect `info["reward_parts"]`.
- `dqn.py`, `agent.py`, `replay_buffer.py` implement DQN. Four padded 15x15 planes encode blockers, intensity/3, robot and stations. Six scalars encode water fraction, time left, damage fraction capped at one, spread probability, interval/10 and countdown/10. Total 906. Optional relative preprocessing cyclically reindexes the fire plane around the robot, restores intensity units and scales free space by 0.2 to suppress constant padding. Absolute robot position makes the shift reversible. Movement never wraps. No path, future events or preferred actions enter the network.
- `train.py` advances from basic spray to navigation, refill, spreading and warehouse stages at validation success rates of 85%, 75%, 70% and 60%. The historical dense profile alone clears replay at promotion and ranks by stage first. `evaluate.py` uses greedy inference on validation maps. `diagnostics.py` checks four fixed snapshots on two stages. `plots.py` reads CSV data.
- `main.py`, `visual_training.py`, `renderer.py` and `sprites.py` implement the prototype. All art is procedural. `assets/sprites.png` is a reproducible preview. Fonts are local system fonts. `tests/` covers simulation, static feasibility, learning, checkpoints, charts and off-screen UI.
- `models/warehouse_dqn.pth` is a copy of the selected checkpoint in `runs/directional_v2/models/`. The original `models/best_model.pth` and `runs/easy_relative/` are retained for reproducibility. Generated run folders and logs are ignored by Git.
