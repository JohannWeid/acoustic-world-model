# Milestone 3: a neural surrogate of the solver as a world model

[Back to the README](../README.md). Commands run from the repository root; result files are in `results/`.

A small convolutional network predicts the solver's next state (3.1), runs on its own output (3.2), and is made
stable with two of the solver's balance laws and timed against it (3.3). With them its median error is 0.36 of
the field after 1000 steps, and it is 50 times slower than the solver.

## 3.1 A one-step neural surrogate of the solver

**Worlds.** Square rooms of 64 x 64 cells (1.9 m at 16 kHz) with rigid walls, up to three rigid
rectangular obstacles (at most 30 % of the area), a uniform damping from an RT60 of 0.2 to 1.0 s, and
up to two absorbing patches (local RT60 0.02 to 0.2 s; in this solver a lossy region of the medium, kept
for milestone 4). A field starts at rest as one to three Gaussian bumps of 3 to 6 cells, which keeps
most of its energy inside the valid band (`src/awm/worlds.py`). These rooms are much smaller than those
of milestone 2, so that training fits on the laptop.

**Model** (`src/awm/surrogate.py`). The solver's step is p[n+1] = 2 p[n] - p[n-1] + an update that
contains the propagation and the damping. The network predicts only that update, from p[n],
p[n] - p[n-1], the damping map and the obstacle mask. Inputs are divided by the RMS of p[n] and the
output is multiplied by it, so the surrogate scales with the field as the solver does. Four 3 x 3
convolution layers of 32 channels, 20 000 parameters. The solver's own update is a 3 x 3 stencil whose
weights depend on the mask; the network has to find it, rigid boundaries included, from examples.

**Training.** 4000 steps of 32 states, Adam with a one-cycle learning rate up to 2e-3, loss on the
update over air cells. Every batch comes fresh from 32 solver runs in worker processes, so no state is
seen twice. 29 minutes on the laptop CPU (on battery), again above the ten-minute GPU rule in PLAN.md.

**Test.** 20 worlds with a seed never used in training, one field each, 1000 solver steps. At every
10th step the surrogate predicts the next state from the solver's last two (teacher forcing: no error
is carried over; that is step 3.2). Means over the 20 worlds, ± 95 % interval over worlds:

```bash
python scripts/train_surrogate.py --steps 4000 --threads 8 --out runs/step_3_1.pt --log results/train_3_1.json
python scripts/eval_surrogate.py --model runs/step_3_1.pt --out results/surrogate_3_1.json
```

| One step | Relative error of the update | Relative error of the field |
|---|---|---|
| Keep p[n] | - | 0.149 ± 0.016 |
| Carry on, 2 p[n] - p[n-1] (no propagation) | 1 | 0.041 ± 0.007 |
| Surrogate | 0.060 ± 0.012 | 0.0023 ± 0.0006 |
| Surrogate, air cells next to a wall or obstacle | 0.113 ± 0.021 | |
| Surrogate, open air | 0.045 ± 0.010 | |
| Surrogate, inside absorbing patches (11 worlds have one) | 0.082 ± 0.020 | |

Relative error of the update: ||predicted - solver|| / ||solver's update||. Relative error of the field:
||predicted - solver|| / ||solver's next state||. Validation error during training
(`results/train_3_1.json`): 0.31 after 250 steps, 0.10 after 1000, 0.056 after 4000, still falling slowly.

Speed per step of one world, same laptop CPU (i7-1355U, on battery), after warm-up:

| | Time per world-step |
|---|---|
| Solver, numpy, float64 | 0.10 ms |
| Surrogate, PyTorch, float32, one world | 1.8 ms |
| Surrogate, 20 worlds in one batch, per world | 2.0 ms |

What the numbers show:

- The surrogate gets the update right to 6 %, and its one-step error on the field is 18 times smaller
  than that of carrying the field on.
- **Its error doubles next to walls and obstacles** (11 % against 4.5 % in open air). The rigid
  boundary is where the solver's stencil changes, and where the network is least accurate. It is also
  less accurate inside absorbing patches (8 %).
- **It is 18 times slower than the solver** on this CPU, and batching does not help. At the same grid
  and time step a network cannot beat a 5-point stencil; it only becomes useful if it can take larger
  steps or a coarser grid than the solver allows (step 3.3).
- A one-step error of 0.23 % of the field is small, but it is made again at every step. Whether it
  stays small over hundreds of steps is the question of 3.2.

Limits: 64 x 64 worlds only, fields made of smooth bumps, one training run of one architecture, and
teacher-forced errors only.

## 3.2 Rollouts

The surrogate of 3.1 now runs on its own output. Each of the 20 test worlds starts from the solver's
first two states and runs for 2000 steps (125 ms) next to the solver in float64. The same solver in
float32 gives the floor that rounding alone would cause. Training saw states up to 1000 steps old, so
steps 1000 to 2000 are outside its range.

```bash
pip install -e ".[dev,ml,plot]"   # matplotlib for the figure
python scripts/rollout_surrogate.py --model runs/step_3_1.pt --variants plain conserve --out results/rollout_3_2.json --figure results/rollout_3_2.svg
```

![Rollout error, a receiver trace and the energy of the rollouts](../results/rollout_3_2.svg)

Relative field error ||p_hat - p|| / ||p|| against the solver; 1 is what predicting silence gives. Mean
± 95 % interval over the 20 worlds, then median and the number of worlds above 1:

| Rollout step | Surrogate | Surrogate, conserving | Solver in float32 |
|---|---|---|---|
| 1 | 0.0033 ± 0.0012 | 0.0033 ± 0.0012 | 7e-08 |
| 10 | 0.035 ± 0.014 | 0.035 ± 0.013 | 1e-06 |
| 100 | 0.22 ± 0.07 | 0.12 ± 0.021 | 3e-05 |
| 1000 | 665 ± 920 (median 7.3; 16 above 1) | 0.46 ± 0.08 (median 0.44; 1 above 1) | 0.003 |
| 2000 | 7.6e6 ± 1.4e7 (median 2940; 19 above 1) | 2.2 ± 1.1 (median 0.94; 9 above 1) | 0.01 |

**The plain rollout diverges.** Its median error passes 1 between steps 300 and 400, and from step 1000 on
it grows by a factor of about 20 every 500 steps; all 20 rollouts end with more energy than they started with
(median 903 times), while the solver keeps 3.1 % of it. The drift is not where the one-step errors
of 3.1 were largest: at step 300, 96 % of the error's energy (median over worlds) sits in the room's
uniform mode, the spatial mean of the pressure. Next to walls and obstacles there is no more of it than
their share of the area (8.4 % against 8.3 %), and no more at short wavelengths than in the field
itself. Which worlds drift most is not predicted by their RT60, their share of solid cells or their
teacher-forced error (Spearman |rho| <= 0.33, p >= 0.16, 20 worlds).

The reason is a quantity the solver conserves. Summed over the air cells, the Laplacian drops out of
its step (rigid walls let nothing through), so A[n] = sum (p[n+1] - p[n]) + s (p[n+1] + p[n]) stays
exactly constant, and the uniform mode, which has zero frequency, stays still. The network gets the
mean of its update almost right, but not exactly; the small excess accelerates the uniform mode at
every step, and because the update is scaled by the field's RMS, the drift feeds itself.

**The conserving variant** shifts every update by a constant over the air cells so that A[n] is kept
exactly (`conserve_mean` in `src/awm/surrogate.py`): the same trained network, no retraining, a few
sums per step. It removes the uniform-mode drift (its share of the error is under 0.1 % at step 300) and
keeps the error below 1 up to step 1000 in 19 of 20 worlds. It is not stable either:

- It loses energy too slowly. At step 2000 the median rollout keeps 16 % of its energy against
  3.1 % for the solver; at the receivers the last 62 ms are +1.0 dB louder than the solver's
  (median; at most +8.2 dB).
- 5 of 20 rollouts end with more energy than they started with (at most 14 times),
  the slow way the plain rollout failed fast. By step 2000, outside the training range, 9 of
  20 worlds are above an error of 1.
- What is left of the error now sits where the one-step error was larger: at step 300, 13 % of it
  lies next to walls and obstacles (8.3 % of the area) and 5.1 % at wavelengths shorter than 10
  cells (the field has 1.9 % there).

What this means for the world model: a surrogate that has to run for hundreds of steps needs the
solver's conservation laws built in, not only learned. Step 3.3 builds in the energy balance as well,
and tries larger steps.

Limits: one trained network, 20 test worlds, rollouts of 2000 steps (125 ms, much shorter than an RT60
of 0.2 to 1 s), rigid walls only (with pressure-release walls the uniform mode is not free and the
correction does not apply).

## 3.3 The energy balance, larger steps, and speed against the solver

3.2 left two questions: can the one-step surrogate be kept stable, and can a surrogate be faster than
the solver at all? Same 20 test worlds, same start states, 2000 steps.

```bash
python scripts/rollout_surrogate.py --model runs/step_3_1.pt --out results/rollout_3_3.json --figure results/rollout_3_3.svg
python scripts/train_surrogate.py --jump 4 --dilations 1 2 4 8 --steps 4000 --threads 8 --out runs/jump4_3_3.pt --log results/train_3_3_jump4.json     # 52 min
python scripts/train_surrogate.py --jump 20 --dilations 1 2 4 8 --steps 4000 --threads 8 --out runs/jump20_3_3.pt --log results/train_3_3_jump20.json  # 44 min
python scripts/speed_error.py --jump-models runs/jump4_3_3.pt runs/jump20_3_3.pt --threads 8 --note "laptop on mains power" --out results/speed_error_3_3.json --figure results/speed_error_3_3.svg
```

### The energy balance as a hard constraint

The solver's discrete energy E[n] = sum (p[n+1] - p[n])^2 - lam^2 sum p[n+1] L p[n] changes by exactly
-sum s (p[n+1] - p[n-1])^2 per step: it is constant without damping and falls by what the damping takes
(a test checks this to rounding). Given the last two states, the next states that meet this balance lie
on an ellipsoid. `conserve_energy` keeps the network's prediction, including the mean that `conserve_mean`
fixes, and scales the rest of the predicted update so that the step lands on that ellipsoid. It is solved
in closed form, in float64, and costs 6 % more time per step with 20 worlds in a batch (54 % with one
world). Same trained network, no retraining.

![Rollout error, a receiver trace and the energy for the three variants](../results/rollout_3_3.svg)

Relative field error against the solver in float64; mean ± 95 % interval over the 20 worlds, then median
and the number of worlds above 1. The plain and conserving columns are the 3.2 runs, reproduced exactly.
The last column is a new reference, explained below; only its median is given:

| Rollout step | Surrogate | Conserving A | Conserving A and the energy balance | Solver in float32 | Solver's own air mean only |
|---|---|---|---|---|---|
| 1 | 0.0033 ± 0.0012 | 0.0033 ± 0.0012 | 0.0032 ± 0.0012 | 7e-08 | 0.97 |
| 10 | 0.035 ± 0.014 | 0.035 ± 0.013 | 0.031 ± 0.013 | 1e-06 | 0.93 |
| 100 | 0.22 ± 0.07 | 0.12 ± 0.021 | 0.11 ± 0.023 | 3e-05 | 0.95 |
| 1000 | median 7.3; 16 above 1 | median 0.44; 1 above 1 | 0.39 ± 0.07 (median 0.36; 0 above 1) | 0.003 | 0.80 |
| 2000 | median 2940; 19 above 1 | median 0.94; 9 above 1 | 0.59 ± 0.22 (median 0.43; 3 above 1) | 0.01 | 0.47 |

- **No rollout gains energy any more** (with A only: 5 of 20). At step 2000 the median rollout keeps
  3.0 % of its energy, the solver 3.1 % (A only: 16 %). At the receivers the last 62 ms are +0.05 dB
  louder than the solver's (median; at most +2.6 dB), against +1.0 dB (at most +8.2 dB) with A only.
- The error still grows. With the energy right, what is left is waves in the wrong place: at step 300,
  6.5 % of the error lies at wavelengths shorter than 10 cells (the field has 1.9 % there) and 13.5 %
  next to walls and obstacles (8.3 % of the area). Neither correction can fix phase.
- **A caveat on the error measure, also for 3.2.** With rigid walls and absorbing patches the field
  settles towards a uniform pressure, fixed by the conserved A, which carries no energy. Late in a
  rollout that offset is a large part of ||p||: a field that is only the solver's own mean over the air
  cells has an error of 0.80 at step 1000 and 0.47 at step 2000 (median). Late errors have to be read
  against that, not against 1. At step 1000 the surrogate with both corrections (0.36) is well below it;
  at step 2000 (0.43) it is about level with it.

### Larger steps

A surrogate can only be faster than the solver if one call covers many solver steps. Two jump models
take the same inputs and predict the pair (p[n+K-1], p[n+K]) as a residual over carrying the field on,
for K = 4 and K = 20. In K steps a wave travels at most K / sqrt 2 cells (14 for K = 20), so the
hidden convolutions are dilated (1, 2, 4, 8) and the network sees 16 cells in each direction; 29 500
parameters. Training as in 3.1, 4000
batches of 32 fresh states, 52 and 44 minutes on the laptop CPU. Their validation error on the residual
is 5.6 % (K = 4) and 6.2 % (K = 20), but for K = 20 the residual is a large part of the state: after one
call the field error is 2.7 % (K = 4, step 4) and 24 % (K = 20, step 20), against 0.95 % and 3.6 % for
the one-step surrogate with both corrections after as many steps.

Run on their own output (`scripts/speed_error.py`), both diverge, with or without the A correction: K =
4 has an error of 118 at step 100 and overflows before step 1000; K = 20 reaches 1.05 at step 100 and
1e9 at step 1000. The energy balance of a single step does not apply over K steps, because the
dissipation in between is unknown; what does apply is that the solver's energy can only fall. A cap that
scales the varying part of the predicted pair down to the input's energy (`cap_energy_jump`) keeps both
bounded (no rollout's energy ever rises more than 0.006 % above its start) but not useful: K = 20 has errors of
0.90, 0.92 and 0.89 at steps 100, 1000 and 2000, worse than the air-mean field at 1000 and 2000, and K =
4 has 1.07, 1.78 and 2.53. A cap gives no damping: they end with 94 to 97 % of their energy where the
solver keeps 3 %.

### Speed against error

![Error against rollout length, and time per step against error at step 1000](../results/speed_error_3_3.svg)

Time per simulated step and world on the laptop CPU (i7-1355U, on mains power, PyTorch with 8 threads),
median of 5 timings after a warm-up; a jump model's time per call is divided by K:

| | 20 worlds in one batch | One world | Error at step 1000 (median) |
|---|---|---|---|
| Solver, numpy, float64 | 0.050 ms | 0.14 ms | reference |
| Solver, PyTorch, float32 | 0.063 ms | 0.13 ms | 0.0002 |
| One-step surrogate | 2.3 ms | 1.6 ms | 7.3 |
| One-step, conserving A | 2.4 ms | 1.7 ms | 0.44 |
| One-step, conserving A and the energy balance | 2.5 ms | 2.6 ms | 0.36 |
| Jump 4, conserving A | 0.89 ms | 0.81 ms | diverged |
| Jump 4, conserving A, energy capped | 0.93 ms | 0.90 ms | 1.78 |
| Jump 20, conserving A | 0.18 ms | 0.16 ms | 1e9 |
| Jump 20, conserving A, energy capped | 0.19 ms | 0.22 ms | 0.92 |

Timings move between runs: in three runs on mains power the numpy solver took 0.042 to 0.050 ms per
world-step with 20 worlds and 0.09 to 0.14 ms with one; the table is the last run. The 3.1 timings were
taken on battery.

- **No surrogate here is faster than the solver.** The best one, one-step with both corrections, is 50
  times slower. The jump model with K = 20 comes closest (3.5 times slower) at an error that makes it
  useless.
- **Break-even.** A call of these small networks costs 2.3 to 3.7 ms per world on a 64 x 64 grid,
  whatever K is; a solver step costs 0.05 ms. A surrogate would have to cover 50 to 75 solver steps per
  call to break even, at useful accuracy, and the model that covers 20 is already 24 % off after one
  call.
- **Why there is no "solver corrects every N steps" hybrid.** Resetting the surrogate to the solver's
  state every N steps needs the solver's state, so the solver has to run all N steps anyway; this can
  only add cost. The schemes that do gain, such as Parareal, let a cheap coarse model propagate and run
  the fine solver in parallel on time slices; they need many cores or a GPU and a coarse model that is
  much cheaper than the solver. Neither is the case here.
- On a GPU both the solver and the networks get faster, by different factors; that ratio is not
  measured here (milestone 5 times the solver on a GPU). A coarse-grid surrogate was not tried.

Limits: 64 x 64 worlds, smooth initial fields, one training run per model, small networks (20 000 to
30 000 parameters), one CPU.
