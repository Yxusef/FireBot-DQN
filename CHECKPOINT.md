# Warehouse playback update | 2026-12-18

The original Watch DQN pointed to a basic fire drill policy. On Aisle it wasted five sprays, then oscillated until the deadline. The new default [warehouse_dqn.pth](models/warehouse_dqn.pth) is the validation winner from [directional_v2](runs/directional_v2/results/session_01500.json). Run `python main.py --watch --map aisle`.

| Menu start (seed 42) | Old steps | New steps | New wasted water | New collisions |
|---|---:|---:|---:|---:|
| Drill | 4 | 4 | 0 | 0 |
| Aisle | 150, deadline | 22 | 0 | 0 |
| Supply | 150, deadline | 24 | 0 | 0 |
| Foundry | 150, deadline | 39 | 0 | 0 |
| Depot | 150, deadline | 49 | 0 | 0 |

[Paired greedy runs and action traces](results/playback.csv) were generated with `python check_playback.py`. On seeds 4,000,000 through 4,000,099 per layout, the old and new models won 112 and 500 of 500 randomized missions on training layouts. On validation layouts they won 109 and 485 of 500. The updated model had 13 deadlines and two damage-limit failures. Loops remain possible on different layouts. Training includes the fixed menu layouts and some fixed starts. Seeds may produce duplicate starts. No final test maps were used for policy evaluation.

The full-context run took 114.96 seconds on CPU, with 1,500 episodes, 66,946 steps, 16,609 gradient updates and 133 target synchronizations. Adam used 0.001, gamma 0.85, batch 64, 30,000 transitions, warm-up 512, one update per four environment steps and a sync every 500 steps. Epsilon fell from 1 to 0.05 over 25,000 steps. [Validation](runs/directional_v2/results/validation.csv) selected episode 600 with 159/160 successes. The run used one training seed (42). [Training curves](runs/directional_v2/results/graphs/diagnostic.png) show separate mission and learning returns.

An intermediate local-only model scored 499/500 on training layouts and 493/500 on validation layouts on a separate comparison using seeds 3,000,000 through 3,000,099. The deployed full-context model scored 500/500 and 490/500 on those seeds. See [comparison](results/compare_directional.csv). The deployed model keeps full observations and completed every sampled playable mission in both batches. The data do not establish superior generalization over the local-only model.

## Archived Phase 5 checkpoint | 2026-12-17

**Use [episode 50](runs/easy_relative/models/checkpoints/episode_00050.pth) on Drill to demonstrate preliminary learning.** It completes the fixed Drill start in four greedy decisions with return 59.77. No full training or final benchmark was run. All three diagnostics used seed 42, one CPU thread, Python 3.10.0 and torch 2.8.0+cpu. The host reported 16 logical processors and 15.64 GiB RAM. No CUDA benchmark was available.

| Run | Episodes | Steps | Updates | Target copies | Seconds | Steps/s | Peak process MiB | Weight change L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Default](results/session_00050.json) | 50 | 3,484 | 372 | 3 | 4.07 | 856 | 264.9 | 3.726 |
| [Raw, faster schedule](runs/easy_raw/results/session_00150.json) | 150 | 11,843 | 5,666 | 29 | 39.16 | 302 | 319.8 | 12.594 |
| [Relative, faster schedule](runs/easy_relative/results/session_00150.json) | 150 | 11,527 | 5,253 | 28 | 39.06 | 295 | 303.8 | 27.529 |

Timings include validation and checkpoint writes inside the loop. Startup and model construction are excluded. At 295 steps/s, 5,000 episodes averaging 77-150 steps would take roughly 22-42 minutes. This is an extrapolation from the short relative run. The full schedule updates less often and later maps may change throughput.

All runs used a 906-256-128-64-5 MLP with hidden ReLU, linear Q outputs, Adam 0.0005, gamma 0.99, batch 64, Smooth L1, gradient norm clip 10 and linear epsilon 1 to 0.05. Targets use the frozen network maximum, with zero bootstrap on a true terminal. Default replay capacity, warm-up, update interval, target interval and decay were 50,000 / 2,000 / 4 / 1,000 / 100,000. The matched pair used 16,000 / 512 / 2 / 400 / 12,000. Intervals count environment steps. Validation used 40 seeded episodes per check, epsilon zero.

The default run succeeded in 34/50 exploratory episodes, mean return -4.314. Greedy success stayed 0/40 with and without training. Final epsilon was 0.9669. Mean loss was 0.8636. The default best file retains the initial model on a validation tie. The accelerated raw model also stayed at 0/40. In the [relative run](runs/easy_relative/results/validation.csv), episode 50 reached 37/40 on stage 1 and triggered automatic promotion. At episode 100 it reached 8/40 on stage 2, then 0/40 at 150. Its best file is episode 100 under stage-first ranking. The final files are endpoints of limited runs.

[Additional greedy checks](runs/easy_relative/results/recheck.csv) used validation seeds 2,000,000-2,000,099 instead of 1,000,000-1,000,039. Different seeds can repeat starts. These are validation results on the same two layouts, with no held-out test scores.

| Snapshot | Basic wins / 100 | Navigation wins / 100 |
|---|---:|---:|
| Initial | 0 | 0 |
| 50 | 86 | 20 |
| 100 | 30 | 12 |
| 150 | 0 | 0 |

The final greedy policy used zero water in all 200 checks. Mean collisions reached 85.05 and 135.71 per episode. Maximum absolute sampled Q rose from 31.77 in stage 1 to 109.09 in stage 2, above the maximum feasible undiscounted two-fire return of 70. This suggests overestimation and loss of earlier behavior. The exact cause is unresolved. Before expensive training, check retention at each promotion and test a slower schedule or replay mixing in a controlled experiment. The input shifts and rescaling were evaluated together. This single seed cannot isolate their effects.

[Menu](results/menu.png) | [Warehouse](results/manual.png) | [1920x1200](results/warehouse_1920x1200.png) | [DQN](results/watch.png) | [Diagnostic plots](runs/easy_relative/results/graphs/diagnostic.png)

The reference images were absent. Screenshots are actual Pygame frames rendered with SDL's dummy driver. Hardware display smoothness and live keyboard feel remain unverified. Static feasibility tests disable spread and use a test-only search. They do not prove stochastic solvability. Remaining phases cover stable training, complete menus, comparison and statistics views, baselines, unseen-layout evaluation, remaining charts and final QA.
