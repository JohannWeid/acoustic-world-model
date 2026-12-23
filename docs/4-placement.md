# Milestone 4: placing an absorber, trained on the solver and on the surrogate

[Back to the README](../README.md). Commands run from the repository root; result files are in `results/`.

PPO places an absorbing patch in a small room. Trained on the solver or on the surrogate it finds the same rule, to use
a corner, and nothing beyond it.

**Task** (`src/awm/placement.py`). The rooms of milestone 3 (64 x 64 cells, 1.94 m, rigid walls, up to
three rigid obstacles, a uniform RT60 of 0.2 to 1.0 s) without absorbing patches. An action puts one
absorbing patch of 8 x 8 cells (24 cm, local RT60 50 ms, acting on air cells only) on one of 64 tiles.
The reward is how much less energy is left after 1000 steps (62.5 ms) than without the patch, in dB,
with the solver's discrete energy. The field starts at rest as 24 bumps of random sign all over the room,
drawn anew in every episode, and the agent sees only the room (air mask and damping), not the field:
the task is to treat the room for sound from anywhere. With a single known source instead, the tile
under the source is the best one in 17 of 20 fields (10 held-out rooms, `--single-source`), and a
policy would only have to find the source; that variant was set aside.

```bash
pip install -e ".[dev,ml,plot,rl]"
python scripts/placement_table.py --out results/placement_table_4.json   # all 64 tiles, 20 test rooms x 5 fields, 1.5 min
python scripts/placement_table.py --single-source --n-rooms 10 --fields 2 --out results/placement_table_4_single_source.json
python scripts/train_placement.py --sim solver --iterations 200 --save-at 5 10 20 50 100 --threads 8 --out runs/ppo_solver_4.pt --log results/train_4_solver.json   # 7 min
python scripts/train_placement.py --sim surrogate --model runs/step_3_1.pt --iterations 20 --save-at 5 10 --threads 8 --out runs/ppo_surrogate_4.pt --log results/train_4_surrogate.json   # 70 min
python scripts/placement_table.py --model runs/step_3_1.pt --n-rooms 10 --fields 1 --out results/placement_table_4_surrogate.json   # 27 min
python scripts/eval_placement.py --surrogate-table results/placement_table_4_surrogate.json --policies runs/ppo_solver_4_it5.pt runs/ppo_solver_4_it10.pt runs/ppo_solver_4_it20.pt runs/ppo_solver_4.pt runs/ppo_surrogate_4_it5.pt runs/ppo_surrogate_4_it10.pt runs/ppo_surrogate_4.pt --out results/placement_4.json --figure results/placement_4.svg
```

**Evaluation.** 20 held-out rooms (their own seed), each with 5 fields. The first field is the one a
search method may evaluate; every method's choice is scored by the solver's reward averaged over the
other 4. The oracle picks the best tile on those same 4 fields, so it is an optimistic upper bound.

![Reward by tile, and score against the number of evaluations](../results/placement_4.svg)

| Method | Solver evaluations per test room | Reward (dB), mean ± 95 % | Share of the oracle |
|---|---|---|---|
| Random tile (with air) | 0 | 0.899 ± 0.027 | 79.5 % |
| Random search, best of 4 | 4 | 0.967 ± 0.034 | 85.4 % |
| Random search, best of 16 | 16 | 1.004 ± 0.038 | 88.6 % |
| Grid search, all 64 tiles | 64 | 1.038 ± 0.049 | 91.6 % |
| Corner rule: a random corner tile | 0 | 1.073 ± 0.035 | 94.8 % |
| Best of the four corners | 4 | 1.076 ± 0.048 | 94.9 % |
| PPO trained on the solver, 1280 episodes | 0 | 1.075 ± 0.033 | 95.1 % |
| PPO trained on the surrogate, 1280 episodes | 0 | 1.075 ± 0.033 | 95.1 % |
| Grid search on the surrogate (first 10 rooms) | 64 on the surrogate | 1.042 ± 0.086 | 91.7 % |
| Oracle: best tile on the test fields | - | 1.134 ± 0.043 | 100 % |

- **Absorbers work in corners.** Averaged over the test rooms, a patch in a corner tile takes 1.07 dB,
  along a wall 0.97 dB, in the interior 0.83 dB (map on the left). In a diffuse field the mean-square
  pressure at a rigid wall is twice that away from walls, and in a corner of a 2D room four times; the
  patch damps the pressure's rate of change, so it takes most where the pressure is largest.
- **Search on one field is noisy.** Two fields in the same room rank the tiles only loosely alike
  (Spearman 0.41, median over rooms), so grid search with 64 evaluations on one field (91.6 %) does worse
  than the corner rule with none (94.8 %).
- **PPO on the solver** (`src/awm/rl.py`: own implementation, a fully convolutional policy of 42 000
  parameters, tiles without air masked, 16 rooms x 4 tiles per update). After 320 episodes its most
  probable tile is one corner (top left) in every test room (92.9 %), after 640 episodes another (bottom
  left), and it stays there up to 12 800 episodes: 95.1 % of the oracle, the corner rule's score. It has
  not learned to adapt to the room; which corner it ends in decides 2 to 3 % of the score.
- **PPO on the surrogate**: the one-step surrogate with both corrections of 3.3, same seed, same number
  of episodes (it starts from the solver's first step, because the surrogate never saw a field at rest).
  At the checkpoints after 5, 10 and 20 updates its most probable tile is a corner (top right, then
  bottom left), and after 1280 episodes it is the same tile as the solver-trained policy in every room,
  so on the solver it scores exactly the same. It learns
  more slowly: after 20 updates its policy entropy is 2.4 (uniform over 64 tiles: 4.16), the
  solver-trained one's 0.07.
- **The gap between surrogate and solver**, on the search field of 10 test rooms, all 64 tiles: the
  surrogate overestimates every reward by about 12 % (1.02 against 0.91 dB; 10 to 16 % per room) but ranks
  the tiles much as the solver does (Spearman 0.91, median; lowest room 0.32); its best tile is the
  solver's in 3 of 10 rooms. Its ranking error is smaller than the difference between two fields, so
  grid search on the surrogate does as well as on the solver in these rooms (1.042 against 1.034 dB). In
  their first update both PPO runs drew the same rooms, fields and tiles: mean reward 0.983 dB on the
  surrogate, 0.874 dB on the solver.
- **Cost.** One evaluation takes 13 ms on the solver and 2.5 s on the surrogate (the tables: 6500 solver
  runs in 87 s, 650 surrogate runs in 1624 s; laptop CPU on mains power, PyTorch with 8 threads). PPO's
  first 1280 episodes took 0.5 min of simulation on the solver and 70 min on the surrogate (partly sharing
  the CPU with other runs). The premise of this milestone, that a cheap world model makes RL
  affordable, is reversed here: the solver is the cheap one.

What this shows: RL on the surrogate transfers to the solver for this task, because the surrogate gets
the ranking of placements roughly right even where it gets the size of the reward wrong. But the task
turned out to have a one-line answer, and RL found exactly that answer and nothing beyond it.

Limits: one patch on 64 tiles, small 2D rooms, damping in the medium rather than wall absorption, 62.5 ms
of decay, one training run per simulator, 20 test rooms (10 for the surrogate's table), and an optimistic
oracle.

**The corner rule is no advice for real rooms.** Here an absorber damps the pressure in the air of its tile. A real panel sits on a wall
and absorbs through the motion of the air in it. Measurements in a reverberation room ([Cucharero, Hänninen and Lokki
2019](https://www.mdpi.com/2624-599X/1/3/38)) found corners less efficient than other places in a mostly diffuse field; where
room modes dominated, material on the surfaces that cause the modes worked best.
