# Acoustic World Model

A 2D acoustic solver, with learned models coupled to it: speech dereverberation trained on simulated
rooms, a neural surrogate of the solver used as a world model, and reinforcement learning on top of
that surrogate.

**Status: early. Milestone 1 (solver, room sampler, RIR generator, audio helpers) is done. Of milestone 2,
steps 2.1 to 2.4 are done: the speech pipeline, two classical dereverberation baselines and a learned mask
model, measured on held-out simulated rooms (in the solver band, then in the full band through a hybrid
RIR) and on measured rooms. The learned model does not beat WPE on simulated rooms, and on measured rooms
it keeps only part of its gain while WPE keeps all of it.** Milestone 3 is done: the solver has
obstacles (3.0), a one-step neural surrogate exists (3.1), its rollouts are measured (3.2), and it is
made stable and timed against the solver (3.3). **Run on its own output it diverges within a few hundred
steps; with a quantity the solver conserves and the solver's energy balance built in (no retraining)
its energy falls like the solver's over 2000 steps, but its error still grows. On the laptop CPU every
surrogate tried is 3.5 to 50 times slower than the solver, and the faster ones, which take 4 or 20 solver
steps per call, are not accurate enough to be useful.** Milestone 4 is done: a PPO agent places an
absorbing patch. **Trained on the solver or on the surrogate, it learns the same thing, to put the patch
in a corner, and on the solver both policies score exactly as well as that one-line rule (95 % of the best
tile); neither adapts to the room. On this CPU training on the surrogate cost about 140 times more
simulation time than training on the solver.** Milestone 5 is in progress: **the C++ kernel (5.1) stays
within 1e-5 of the numpy solver (with rigid walls apart from the room's mean pressure, which float32 cannot
hold that closely) and is 29 to 590 times faster on the laptop; on large grids it runs at the
bandwidth of the laptop's single memory channel. On a Tesla T4 the CUDA kernel takes 0.80 ms per step at
4096 x 4096, 22 times less than the laptop's best and 11 times less than PyTorch on the same GPU; the
version with shared-memory tiles is slower than the naive one.** The result of the correctness tests on the
GPU is not recorded yet. With the C++ kernel the test rooms were simulated again at 48 kHz (5.4), valid up to
3.4 kHz: **WPE stays ahead of the learned model. The comparison also showed a flaw in milestone 2: in 26 % of the
simulated RIRs a later reflection was taken for the direct sound.** It is fixed; the models of 2.2 and 2.3 were
trained again and milestone 2 and this comparison measured again. WPE is still ahead by about the same margin.
ViSQOL is not done.
See [PLAN.md](PLAN.md).
This is a learning and research-practice project, not a competitor to measured-room pipelines.

## Why this combination

The three parts share one object, the wave-equation solver:

1. It produces room impulse responses (RIRs) with controllable reverberation time, so a speech
   enhancement model can be trained and tested on rooms whose ground truth is known.
2. The same solver is the ground truth for a neural surrogate that predicts the pressure field
   a step ahead. Rolled out over many steps, that surrogate is a small *world model*.
3. A cheap world model is what makes reinforcement learning on a physical problem affordable:
   the agent practises on the surrogate and is checked on the real solver.

## What exists

- `src/awm/fdtd.py`: leapfrog solver for the 2D wave equation, uniform damping set by a target RT60,
  band-limited source, any number of receivers, RIRs for many microphones from one run. Walls are
  pressure-release (p = 0) by default; rigid walls and rigid obstacles (a mask of solid cells) are
  options since milestone 3.0.
- `src/awm/rooms.py`: random rooms (size, RT60, source and microphone positions), and their RIRs from the
  numpy solver or the fast kernels, on the grid of the sample rate or on a finer one.
- `src/awm/audio.py`: reverberating a signal, the early-reflection target for dereverberation,
  band limiting, SI-SDR.
- `src/awm/metrics.py`: reverberation time from an impulse response (Schroeder); STOI, standard and
  restricted to the bands below the solver's valid bandwidth.
- `src/awm/speech.py`: LibriSpeech utterances split by speaker, and a dataset that pairs a random
  utterance with a random RIR on the fly (reverberant input, early-reflection target, 3 s crops).
- `src/awm/dereverb.py`: classical baselines, WPE (`nara_wpe`) and spectral subtraction of the late
  reverberation with a known RT60 (Lebart et al. 2001).
- `src/awm/hybrid.py`: full-band RIRs from the solver's band-limited ones: the solver below 1.1 kHz,
  a direct impulse and an exponentially decaying noise tail with the room's RT60 above it.
- `src/awm/measured.py`: measured RIRs (AIR, MIT IR Survey) resampled, aligned and cut like the simulated
  ones, and selected by decay time.
- `src/awm/worlds.py`: small random rooms with obstacles and absorbing patches, and a stream of solver
  states from them for training the surrogate.
- `src/awm/surrogate.py` (PyTorch): a convolutional network that predicts the solver's next state, or
  the state 4 or 20 steps ahead; rollouts on its own output; corrections that keep a quantity the solver
  conserves, put each step on the solver's energy balance, or cap the energy of a larger step; the solver
  step itself in PyTorch.
- `src/awm/placement.py`: the absorber placement task of milestone 4, rewards from the solver or the
  surrogate in batches, and a `gymnasium` environment; `src/awm/rl.py`: a small PPO with a fully
  convolutional policy over the tiles.
- `kernels/` and `src/awm/kernels.py`: the solver in C++ with OpenMP and in CUDA, bound to Python with pybind11 and built with CMake by `scripts/build_kernels.py`; milestone 5.
- `src/awm/models.py` (PyTorch): a causal convolutional recurrent network of about 1 M parameters that
  estimates a magnitude mask on the STFT, trained with an SI-SDR loss. `src/awm/crn_numpy.py`: the same
  network in numpy, for inference where PyTorch cannot be loaded.
- `scripts/generate_rirs.py`: a RIR dataset split by room into train, validation and test.
- `scripts/fetch_librispeech.py`, `scripts/train_dereverb.py`, `scripts/eval_dereverb.py`: speech
  download (MD5-checked), model training, and the evaluation behind the milestone 2 tables.
  `scripts/analyse_dereverb.py` gives the breakdowns by room, speaker and band behind the lists below
  them; `scripts/check_hybrid.py` checks the hybrid RIRs; `scripts/fetch_measured_rirs.py` and
  `scripts/prepare_measured_rirs.py` fetch and prepare the measured RIRs. `scripts/train_surrogate.py`,
  `scripts/eval_surrogate.py`, `scripts/rollout_surrogate.py` and `scripts/speed_error.py`: milestone 3.
  `scripts/placement_table.py`, `scripts/train_placement.py` and `scripts/eval_placement.py`: milestone 4.
  `scripts/check_kernels.py`, `scripts/bench_kernels.py` and `scripts/compare_bandwidth.py`: milestone 5.
- `tests/`: 123 tests (2 need a GPU). Arrival-time difference matches the speed of sound, stability at the CFL limit,
  reciprocity, faster decay for shorter RT60, measured RT60 within 10 % of the target for 0.2, 0.5 and
  0.9 s; the dataset returns the band-limited clean signal for a pure-delay RIR and has no energy above
  the solver band; longer RT60 lowers the SI-SDR of the input; the STOI code equals `pystoi` when all
  bands are kept; both baselines reduce reverberation on a synthetic room; the STFT round trip is
  exact, the network is causal and a few training steps raise SI-SDR; its numpy version gives the output of the PyTorch one; the hybrid RIR keeps the solver's
  low band, and against a known full-band RIR its high band has the right direct and late levels
  (within 2 dB) and decay time (within 5 %); resampling a measured RIR keeps its decay time; C50 matches
  the closed form for an exponential decay; with rigid walls and obstacles and no damping the solver's
  discrete energy stays constant (to 1e-9), a wall reflects like a mirror source (same sign if rigid,
  opposite if pressure-release) and an obstacle shadows the space behind it; the surrogate's training
  data obey the solver and start inside its valid band, and the surrogate scales with the field as the
  solver does; a network that computed the solver's update exactly would reproduce the solver's
  trajectory through the rollout code, and the conservation correction leaves that update unchanged but
  makes any network keep the conserved quantity; the solver's discrete energy obeys the balance the
  energy correction enforces, and with it a random network's rollout follows that balance to rounding
  where without it the energy grows; a random jump model keeps the conserved quantity with its
  correction and stays below its input energy with the cap; the PyTorch solver step equals the numpy
  one; the placement rewards agree with the numpy solver, are equal for mirror-image tiles in a
  mirror-symmetric room, are zero for a patch on solid cells, and come out the same through the
  surrogate path when the network computes the solver's update exactly; the environment passes the
  `gymnasium` checker; the policy never picks a tile without air, and PPO learns a 16-armed bandit whose
  best arm depends on the observation; the C++ kernel equals one numpy solver step to 1e-6, its
  simulations stay within 1e-5 of the numpy solver (with rigid walls, apart from the room's mean pressure),
  it gives the same bits for any number of threads and for a run split in two, keeps the
  discrete energy without damping and damps at the solver's rate; the CUDA kernels equal the C++ kernel
  (run only on a GPU); a grid three times finer has the same geometry and gives the same RIR well below the
  coarse grid's valid bandwidth; plus tests for the audio helpers and the room sampler.

```bash
pip install -e ".[dev]"
pytest
python scripts/rt60_demo.py
python scripts/generate_rirs.py --n-rooms 200 --jobs 6 --out data/rirs.npz   # 3.5 min on the laptop
```

Measured with `scripts/rt60_demo.py` in a 5 m x 4 m room:

| Target RT60 | Measured |
|---|---|
| 0.2 s | 0.22 s |
| 0.4 s | 0.40 s |
| 0.6 s | 0.61 s |
| 0.9 s | 0.91 s |

Generating RIRs takes about 5 s per room on one CPU core (`--n-rooms 10`: 48 s and 50 s in two runs,
numpy, i7-1355U laptop on battery with the balanced power plan). 200 rooms take about 16 minutes.

### Limits

- **Bandwidth.** The grid disperses waves above about `fs / (10 sqrt 2)`, which is 1.1 kHz at 16 kHz.
  The solver's RIRs are low-passed to that band. Speech carries information up to 8 kHz, so
  results on this solver alone say little about real speech. Milestone 2 deals with this in two
  steps; the fast kernels (step 5.4) widen the band to 3.4 kHz for 27 times more work at 48 kHz.
- **Correction (step 5.4): the direct sound.** Every RIR is cut at its direct sound, and the target keeps the
  50 ms after it. Until step 5.4 the direct sound was taken to be the largest peak in the first quarter of
  the RIR. Checked against the distance from source to microphone, that peak is a later reflection in 210 of
  the 800 simulated RIRs (26 %): 168 of 640 for training, 21 of 80 for validation and 21 of 80 for testing,
  2.4 to 52 ms late. In a 2D room with walls that reflect fully, reflections that arrive together can be
  louder than the direct sound. For those RIRs the true direct sound was cut off. `generate_rirs.py` now
  stores the arrival time from the geometry, and the direct sound is the largest value in the 5 samples
  after it (`audio.direct_index`); the RIRs themselves are unchanged, bit for bit. Measured RIRs keep the
  largest-peak rule, since their geometry is unknown. The models of 2.2 and 2.3 were trained again, and
  milestone 2 and step 5.4 were measured again. On the test rooms the model's gap to WPE went from 0.46 to
  0.45 dB (2.2) and from 0.34 to 0.38 dB (2.3), so the flaw had not decided that comparison. The numbers from
  before the fix are in the git history (commit 98d6e3b).
- 2D instead of 3D, uniform damping instead of frequency-dependent wall absorption, rectangular
  rooms without obstacles for all RIRs of milestones 1 and 2.
- **Correction (milestone 3.0).** Until then this README and the solver's docstring called the walls
  rigid. They are pressure-release walls (p = 0), which reflect with a sign flip; a rigid wall keeps
  the sign. The RIRs and results of milestones 1 and 2 are unchanged: they were made with these
  walls, and the solver still reproduces them bit for bit. Rigid walls are now an option.
- Measured RIRs are only used in step 2.4, to test the speech models; the solver itself has not been
  compared with a measured room.

## Milestone 2.1: band-limited dereverberation, classical baselines

**Setup.** 200 simulated rooms (`generate_rirs.py`, seed 0), split by room into 160/20/20 for
train/validation/test, 4 microphones per room. LibriSpeech `dev-clean`, split by speaker into 32/4/4
(test speakers: 3 male, 1 female). An item is a random utterance low-passed to 1131 Hz (the solver
band), convolved with a random RIR of the same split, cropped to 3 s. The target is the same speech
through the direct path and the first 50 ms of the RIR. 300 fixed test items.

```bash
python scripts/fetch_librispeech.py --subset dev-clean --out data
python scripts/eval_dereverb.py --split val --n-items 200 --wpe-taps 5 10 20 40 --wpe-delay 3 --out results/dereverb_2_1_val_delay3.json
python scripts/eval_dereverb.py --split val --n-items 200 --wpe-taps 10 20 40 --wpe-delay 6 --out results/dereverb_2_1_val_delay6.json
python scripts/eval_dereverb.py --split test --n-items 300 --wpe-taps 40 --wpe-delay 6 --out results/dereverb_2_1_test.json
```

Test rooms and speakers, 300 items. Means are over the 20 rooms (per-room means first); ± is a 95 %
interval over rooms. Measured again after the direct-sound fix (see Limits); before it, WPE gained
+2.47 ± 0.49 dB and the subtraction method +1.03 ± 0.21 dB, and none of the statements below changed.

| Method | SI-SDR [dB] | SI-SDR gain [dB] | STOI, bands below 1.1 kHz | STOI, 15 bands | Items worse than input |
|---|---|---|---|---|---|
| Unprocessed | 6.39 ± 2.14 | 0 | 0.861 ± 0.042 | 0.875 | - |
| WPE, 40 taps, delay 6 frames (48 ms) | 8.90 ± 1.78 | +2.51 ± 0.51 | 0.916 ± 0.024 | 0.924 | 28 / 300 |
| Late-reverb subtraction, true RT60 | 7.42 ± 1.94 | +1.03 ± 0.21 | 0.881 ± 0.036 | 0.896 | 3 / 300 |

SI-SDR in dB by the RT60 of the room (121, 87 and 92 items):

| Method | RT60 < 0.4 s | 0.4 to 0.7 s | 0.7 s and more |
|---|---|---|---|
| Unprocessed | 11.34 | 5.45 | 0.88 |
| WPE | 13.12 | 7.58 | 4.72 |
| Late-reverb subtraction | 11.91 | 6.53 | 2.43 |

What the numbers show:

- WPE is blind, yet it beats the subtraction method that is given the true RT60, on both metrics and
  in every RT60 range. Its gain grows with the reverberation: +1.8 dB below 0.4 s, +3.9 dB above 0.7 s.
- **WPE's delay mattered more than the choice of method.** With the library default of 3 frames
  (24 ms), WPE also removes the reflections between 24 and 50 ms that the target keeps. On the
  validation rooms this cost 1.4 dB (7.42 against 8.80 dB, both with 40 taps), and 33 of 200 items
  ended up worse than the input instead of 2. I found this after a first test run with delay 3
  (+0.62 ± 0.85 dB after the fix, 104 of 300 items worse; kept in `results/dereverb_2_1_test_delay3.json`). The
  delay was then chosen on the validation rooms, not on the test rooms. More taps helped on validation
  up to the largest value tried (40); larger values were not tried.
- WPE failure cases: 28 items are worse than the input. 14 of them are in the three 0.2 s rooms,
  where the input already scores about 15 dB (room means 14.8 to 15.3 dB); there the loss is below 2 dB
  in 13 items, once 8.1 dB. The other large losses (3 to 6 dB) are 4 items from one 0.69 s room, 1 from a
  0.48 s room and 1 from a 0.30 s room.
- The subtraction method is safe (3 items worse, by at most 0.6 dB) but removes less.
- Validation and test agree: WPE gained +2.89 ± 0.29 dB on the validation rooms, +2.51 ± 0.51 dB on
  the test rooms.

Limits of these numbers:

- Speech limited to 1.1 kHz is not realistic speech. Nothing here predicts full-band results (step
  2.3) or results in measured rooms (step 2.4).
- "STOI, bands below 1.1 kHz" uses 9 of the 15 STOI bands. It is not standard STOI and cannot be
  compared with published values. Standard STOI is listed as well, but 6 of its bands lie above the
  speech band and compare filter leakage.
- 20 test rooms and 4 test speakers. The intervals cover the variation between rooms, not between speakers.
- ViSQOL is not computed yet (no Windows build; see PLAN.md).
- Run time per 3 s item on the laptop: WPE 0.79 s, late-reverb subtraction 0.019 s, with four evaluations
  running at the same time (alone, before the fix: 0.58 and 0.009 s).

## Milestone 2.2: a learned mask model against the baselines

**Model.** A causal convolutional recurrent network (`src/awm/models.py`, 1.05 M parameters). Input: the
log power of a 512-point STFT (hop 128, 32 ms window) in the 49 bins up to 1.5 kHz. Three causal
convolution layers, two GRU layers of 224 units, three decoder layers with skip connections, and a
sigmoid mask in [0, 1]. The mask multiplies the magnitude, the phase of the input is kept, and bins above
1.5 kHz are set to zero. Loss: negative SI-SDR against the same 50 ms early-reflection target as in 2.1.
The network is causal: its look-ahead is one STFT window (32 ms), so it could run in real time. WPE and
the subtraction method are offline: they estimate their filter from the whole 3 s item.

**Training.** Same data pipeline and split as 2.1: training rooms and speakers only, with random
utterance, RIR and crop drawn anew for every item. 20 epochs of 2000 items, batch 16, Adam at 1e-3,
learning rate halved when the validation score stalls. The checkpoint with the best SI-SDR on 200
validation items was kept. That was epoch 19 of 20 (validation 8.44 dB). The run took 14 minutes on a
Tesla T4 (Google Colab, `notebooks/colab_train.ipynb`). This is the second training: the first one, on the
laptop CPU in 70 minutes, used RIRs with the direct-sound flaw (see Limits). Weights are not in the
repository; the command below reproduces them up to the randomness of the GPU. How much the result varies
with the seed has not been measured.

**Evaluation without PyTorch.** Windows now blocks PyTorch's unsigned library on the laptop, so the scores of 2.2 to 2.4 and 5.4 were computed with the same network in numpy
(`src/awm/crn_numpy.py`, `--engine numpy`). With the first models it gives the SI-SDR of the earlier PyTorch
evaluation on all 300 test items, to within 0.002 dB (2.2) and 0.00002 dB (2.3).

```bash
pip install -e ".[dev,ml]"
python scripts/train_dereverb.py --device cuda --workers 2 --out runs/crn_2_2.pt --log results/train_2_2.json   # on the laptop: --device cpu --threads 6
python scripts/eval_dereverb.py --split test --n-items 300 --wpe-taps 40 --wpe-delay 6 --model runs/crn_2_2.pt --engine numpy --jobs 4 --out results/dereverb_2_2_test.json   # 2 min
python scripts/analyse_dereverb.py results/dereverb_2_2_test.json
```

Validation SI-SDR during training (`results/train_2_2.json`; mean over items, untrained network 5.51 dB,
unprocessed 5.77 dB):

| Epoch | 1 | 5 | 10 | 15 | 19 | 20 |
|---|---|---|---|---|---|---|
| Validation SI-SDR [dB] | 7.46 | 7.99 | 7.93 | 8.20 | 8.44 | 8.43 |

Test rooms and speakers, the same 300 items as in 2.1. Means and ± as in 2.1, over the 20 rooms. The times
are from the first evaluation, with PyTorch on the laptop CPU; the network has not changed:

| Method | SI-SDR [dB] | SI-SDR gain [dB] | STOI, bands below 1.1 kHz | STOI, 15 bands | Items worse than input | Time per 3 s item |
|---|---|---|---|---|---|---|
| Unprocessed | 6.39 ± 2.14 | 0 | 0.861 ± 0.042 | 0.875 | - | - |
| WPE, 40 taps, delay 6 frames | 8.90 ± 1.78 | +2.51 ± 0.51 | 0.916 ± 0.024 | 0.924 | 28 / 300 | 0.52 s |
| Late-reverb subtraction, true RT60 | 7.42 ± 1.94 | +1.03 ± 0.21 | 0.881 ± 0.036 | 0.896 | 3 / 300 | 0.007 s |
| Mask CRN (causal, learned) | 8.46 ± 1.71 | +2.06 ± 0.44 | 0.904 ± 0.026 | 0.913 | 9 / 300 | 0.044 s |

SI-SDR in dB by the RT60 of the room:

| Method | RT60 < 0.4 s | 0.4 to 0.7 s | 0.7 s and more |
|---|---|---|---|
| Unprocessed | 11.34 | 5.45 | 0.88 |
| WPE | 13.12 | 7.58 | 4.72 |
| Late-reverb subtraction | 11.91 | 6.53 | 2.43 |
| Mask CRN | 12.42 | 7.70 | 4.05 |

What the numbers show:

- **The learned model does not beat WPE.** Paired over the 20 test rooms, it is 0.45 ± 0.33 dB below
  WPE. It is ahead in 3 of 20 rooms and in 107 of 300 items. On the validation items the gap was
  smaller (8.44 against 8.62 dB, item means), but in the same direction. It does beat the subtraction
  method that is given the true RT60, by about 1 dB.
- The model is more consistent than WPE. 9 items are worse than the input, against 28 for WPE.
  The largest loss is 1.7 dB, against 8.1 dB for WPE. In the 0.69 s room where WPE lost 3.8 to 5.7 dB
  on four items, the model is 2.09 dB ahead of WPE on average.
- The model is about 12 times faster than WPE on the same CPU (0.044 against 0.52 s per 3 s item) and
  causal, where WPE needs the whole item. A fair comparison for a real-time use would be online WPE.
  That has not been run.
- **WPE failure cases depend on the speaker as well as the room.** 14 of WPE's 28 failures come from
  the one female test speaker. With the room effect removed, her WPE gain is 1.3 dB below the
  average, while the model's gain for her is 0.2 dB above it. With one female speaker in the test set
  this is an observation, not a finding about voices.
- Model failure cases: 8 of the 9 items worse than the input are in the three 0.2 s rooms, where the
  input already scores 13 to 17 dB; they lose at most 1.04 dB. One item in a 0.31 s room drops from 11.6 to
  10.0 dB (WPE: 13.6 dB).

Limits of these numbers, in addition to those of 2.1:

- The model was trained and tested on the same simulator, with the same RIR generator and the same
  band limit. A gap to WPE on simulated rooms says nothing yet about measured rooms (step 2.4), where
  WPE needs no retraining and the model may not transfer.
- One architecture and one training run, with no tuning of size, loss or learning rate beyond the
  first setting. The model has had 40 000 training items, that is 14 minutes on a T4. A longer run may
  close part of the gap. Whether it would has not been measured.
- The model only changes magnitudes and keeps the reverberant phase.

## Milestone 2.3: full band through a hybrid RIR

**Why.** The solver is valid up to 1131 Hz, speech reaches 8 kHz. In 2.1 and 2.2 the speech was
therefore low-passed to the solver band. Here it is not: the RIR is extended to the full band instead.

**The hybrid RIR is a modelling choice, not a simulation** (`src/awm/hybrid.py`). Below 1131 Hz it is the
solver RIR, unchanged. Above, it is a synthetic RIR made of two parts:

- a direct impulse at the time and with the sign of the solver's direct sound,
- white noise whose energy falls by 60 dB in the room's RT60, starting at the direct sound.

The two levels are matched to the solver RIR in a reference band of 566 to 905 Hz: the noise level
20 to 220 ms after the direct sound, the impulse level within 2.5 ms of it. The two halves are split by
the same zero-phase low-pass filter and its exact complement. What this leaves out above 1.1 kHz:

- discrete early reflections (the reverberation is diffuse from the first sample on),
- faster decay at high frequencies (real walls and air absorb more there; this solver's damping is
  uniform),
- any 3D or room-shape effect.

The high band of every item is therefore simpler than real reverberation. That matters for the results
below.

Check on all 800 simulated RIRs (`scripts/check_hybrid.py`, `results/hybrid_check.json`; measured again after
the direct-sound fix):

| Check | Result |
|---|---|
| Direct sound at the same sample as in the solver RIR | 800 of 800 |
| Late level step across the crossover (1.5 to 2.5 kHz against 0.57 to 0.9 kHz, from 50 ms on) | mean +0.08 dB; 90 % of RIRs within -2.8 to +3.0 dB; extremes -7.8 and +6.3 dB |
| Decay time 2 to 4 kHz (synthetic part) against the target RT60 | mean error +0.2 %, mean absolute 2.6 %, largest 15 % |
| Decay time 300 to 900 Hz (solver part) against the target RT60, for comparison | mean error +1.1 %, mean absolute 4.5 %, largest 24 % |

On average there is no step across the crossover, but single RIRs have steps of up to 8 dB. I have not
checked where that spread comes from. The unit tests compare against a known full-band RIR instead.

**Setup.** As in 2.1 and 2.2 (same rooms, speakers, split, 300 test items and 50 ms target), except that
the speech is not low-passed and every RIR is the hybrid one. The target is the full-band speech through
the first 50 ms of the hybrid RIR. WPE's taps were chosen again on the validation rooms: 20, 40 and
60 taps gave +2.53, +2.84 and +2.87 dB (before the direct-sound fix: +2.44, +2.73 and +2.77 dB). I kept 40,
because 60 adds 0.03 dB for 54 % more time (`results/dereverb_2_3_val.json`).

**Model.** The same causal CRN, now with a mask on all 257 STFT bins up to 8 kHz instead of 49. To stay
near 1 M parameters, the encoder has five convolution layers of 16 to 32 channels, each after the first
halving the frequency axis (0.95 M parameters). GRU, loss and training budget are those of 2.2:
20 epochs of 2000 items. The best validation score was at epoch 18 of 20 (8.83 dB; WPE on the same 200
validation items: 8.94 dB, item means).

**Training time.** 13 minutes on the T4, like 2.2 the second training after the direct-sound fix. The first
one took 9.0 hours on the laptop CPU, twice the 4.5 hours I had estimated from timing a few batches. I did
not find out why.

```bash
python scripts/check_hybrid.py --out results/hybrid_check.json
python scripts/eval_dereverb.py --split val --n-items 200 --full-band --wpe-taps 20 40 60 --wpe-delay 6 --out results/dereverb_2_3_val.json
python scripts/train_dereverb.py --full-band --channels 16 32 32 32 32 --device cuda --workers 2 --out runs/crn_2_3.pt --log results/train_2_3.json
python scripts/eval_dereverb.py --split test --n-items 300 --full-band --wpe-taps 40 --wpe-delay 6 --model runs/crn_2_3.pt --engine numpy --jobs 4 --out results/dereverb_2_3_test.json   # 3 min
python scripts/analyse_dereverb.py results/dereverb_2_3_test.json
```

Validation SI-SDR during training (`results/train_2_3.json`; mean over items, untrained network 4.78 dB,
unprocessed 6.15 dB):

| Epoch | 1 | 5 | 10 | 15 | 18 | 20 |
|---|---|---|---|---|---|---|
| Validation SI-SDR [dB] | 7.40 | 8.36 | 8.43 | 8.77 | 8.83 | 8.74 |

Test rooms and speakers, 300 items, full band. Means and ± as in 2.1, over the 20 rooms. "STOI, 15
bands" is standard STOI here, since the speech is no longer band-limited. The times are again from the first
evaluation, with PyTorch:

| Method | SI-SDR [dB] | SI-SDR gain [dB] | STOI, bands below 1.1 kHz | STOI, 15 bands | Items worse than input | Time per 3 s item |
|---|---|---|---|---|---|---|
| Unprocessed | 6.74 ± 2.21 | 0 | 0.866 ± 0.042 | 0.883 | - | - |
| WPE, 40 taps, delay 6 frames | 9.20 ± 1.86 | +2.46 ± 0.50 | 0.920 ± 0.024 | 0.926 | 28 / 300 | 1.55 s |
| Late-reverb subtraction, true RT60 | 7.82 ± 2.02 | +1.08 ± 0.21 | 0.885 ± 0.035 | 0.907 | 2 / 300 | 0.019 s |
| Mask CRN, full band (causal, learned) | 8.82 ± 1.79 | +2.08 ± 0.44 | 0.909 ± 0.025 | 0.928 | 9 / 300 | 0.29 s |

SI-SDR below and above the crossover. Each is the SI-SDR of the estimate against the target after
splitting both at 1131 Hz. The low band carries most of the speech energy, so it dominates the
full-band SI-SDR:

| Method | Below 1.1 kHz [dB] | Gain | Above 1.1 kHz [dB] | Gain |
|---|---|---|---|---|
| Unprocessed | 6.71 | 0 | 7.31 | 0 |
| WPE | 9.23 | +2.52 ± 0.55 | 9.27 | +1.96 ± 0.30 |
| Late-reverb subtraction | 7.76 | +1.05 ± 0.21 | 9.04 | +1.73 ± 0.21 |
| Mask CRN, full band | 8.75 | +2.03 ± 0.44 | 10.24 | +2.92 ± 0.55 |

SI-SDR in dB by the RT60 of the room (121, 87 and 92 items):

| Method | RT60 < 0.4 s | 0.4 to 0.7 s | 0.7 s and more |
|---|---|---|---|
| Unprocessed | 11.84 | 5.76 | 1.06 |
| WPE | 13.57 | 7.89 | 4.81 |
| Late-reverb subtraction | 12.45 | 6.89 | 2.66 |
| Mask CRN, full band | 12.95 | 8.01 | 4.24 |

What the numbers show:

- **The learned model still does not beat WPE.** Paired over the 20 test rooms, it is 0.38 ± 0.32 dB
  below WPE (2.2: 0.45 ± 0.33 dB). It is ahead in 5 of 20 rooms and in 102 of 300 items. On the
  validation items the gap was only 0.11 dB (8.83 against 8.94 dB, item means).
- **Where the model is ahead is the synthetic part.** Below the crossover, where the RIR comes from the
  solver, it is 0.48 ± 0.34 dB behind WPE, about the same gap as in 2.2. Above it, where the RIR is
  exponentially decaying noise, it is 0.97 ± 0.83 dB ahead (13 of 20 rooms). By construction that band
  is the simplest case for a mask model: noise with a known decay and no early reflections. The lead
  there says as much about the hybrid RIR as about the model, and it is not a result for real
  high-frequency reverberation. (Step 5.4 repeats this with the solver up to 3.4 kHz: between 1.1 and 3.4 kHz
  the lead is about the same, so the missing reflections are not its cause.)
- Standard STOI is the same for both (0.928 and 0.926, paired difference 0.001 ± 0.005). In the bands below
  1.1 kHz WPE is ahead (0.920 against 0.909), as in 2.2.
- The model is again the more consistent method. 9 items are worse than the input (largest loss
  1.2 dB), against 28 for WPE (largest loss 7.8 dB, 13 items lose more than 1 dB). As in 2.2, WPE's
  failures are concentrated in the three 0.2 s rooms (13 items) and the 0.69 s room (4 items); in the
  latter the model is 2.05 dB ahead of WPE on average. The model's 9 failures are all in rooms with
  RT60 0.2 to 0.45 s, 7 of them in the 0.2 s rooms.
- The same speaker effect as in 2.2: with the room effect removed, WPE's gain for the one female test
  speaker is 1.23 dB below the average, and 14 of WPE's 28 failures are hers. The model's gain for her
  is 0.13 dB above the average.
- Run time. In the first test run, with PyTorch, the model took 0.29 s per 3 s item and WPE 1.55 s, so the model is about
  5 times faster on the same CPU (2.2: 12 times; the full-band model handles 257 instead of 49 bins).
  Absolute times vary between runs on this laptop: with the same settings, WPE took 0.55 s per item in
  the first validation run and 1.55 s in the test run.

Limits of these numbers, in addition to those of 2.1 and 2.2:

- Above 1.1 kHz the rooms are not simulated. Every result in the high band, and every full-band number
  that includes it, depends on the hybrid RIR and its limits listed above. The test that can show how
  much of this carries over to real rooms is the one on measured RIRs (step 2.4).
- One training run, with an architecture changed from 2.2 to stay at about 1 M parameters. Whether a
  larger or longer-trained model would close the gap to WPE has not been measured.

## Milestone 2.4: measured rooms

**Question.** How much of the gain measured on simulated rooms survives in real rooms? Nothing was
retrained or tuned for this step. WPE keeps the settings chosen on the simulated validation rooms
(40 taps, delay 6). The late-reverb subtraction gets the measured decay time. The learned models are
the ones from 2.2 (solver band) and 2.3 (full band), trained after the direct-sound fix.

**Data.** Two public sets of measured RIRs (`scripts/fetch_measured_rirs.py`, `src/awm/measured.py`):

- **AIR**, the Aachen Impulse Response database (Jeub et al. 2009). One RIR per room and distance:
  the right microphone, without the dummy head where that was measured, frontal direction. 27 RIRs in
  6 rooms, 48 kHz.
- **MIT IR Survey** (Traer and McDermott 2016). 270 everyday places, indoors and outdoors, each measured
  once with 1.5 m between loudspeaker and microphone, 32 kHz.

Every RIR is resampled to 16 kHz, its largest peak is taken as the direct sound and moved to 2.5 ms,
and it is cut or zero-padded to 1.2 s, the length of the simulated RIRs. The decay time is measured
in 300 to 900 Hz, inside the solver band. On the simulated test RIRs it comes out 0.8 % above the
target RT60 on average. I fixed one rule before any evaluation: keep the RIRs whose decay time lies in
0.2 to 1.0 s, the range the simulated rooms were drawn from. The test is therefore whether the models
transfer to real rooms of the kind they were trained on, not to every real room.

| Set | RIRs kept | Places | Decay time of the kept RIRs |
|---|---|---|---|
| AIR | 17 of 27 | 4 of 6: meeting room (0.29 to 0.36 s), office (0.66 s), stairway (0.78 to 1.00 s), lecture room (0.84 to 0.92 s). Out: booth (0.08 s), church (2.7 to 3.3 s) | median 0.78 s |
| MIT | 166 of 270 | 166 places, 8 of them outdoors by their name; 75 places below 0.2 s or not measurable, 29 above 1.0 s | median 0.41 s |

The same speakers and item count as before: the 4 test speakers, 300 items per set. In the solver-band
runs the speech is low-passed to 1.1 kHz as in 2.1 and 2.2; in the full-band runs it is not.

```bash
python scripts/fetch_measured_rirs.py --out data/measured
python scripts/prepare_measured_rirs.py --out results/measured_rirs.json
python scripts/eval_dereverb.py --measured data/measured/air.npz --split test --n-items 300 --wpe-taps 40 --wpe-delay 6 --model runs/crn_2_2.pt --engine numpy --jobs 4 --out results/dereverb_2_4_air_band.json
python scripts/eval_dereverb.py --measured data/measured/air.npz --split test --n-items 300 --full-band --wpe-taps 40 --wpe-delay 6 --model runs/crn_2_3.pt --engine numpy --jobs 4 --out results/dereverb_2_4_air_full.json
python scripts/eval_dereverb.py --measured data/measured/mit.npz --split test --n-items 300 --wpe-taps 40 --wpe-delay 6 --model runs/crn_2_2.pt --engine numpy --jobs 4 --out results/dereverb_2_4_mit_band.json
python scripts/eval_dereverb.py --measured data/measured/mit.npz --split test --n-items 300 --full-band --wpe-taps 40 --wpe-delay 6 --model runs/crn_2_3.pt --engine numpy --jobs 4 --out results/dereverb_2_4_mit_full.json
python scripts/analyse_dereverb.py results/dereverb_2_4_mit_full.json
```

SI-SDR gain over the unprocessed input in dB, simulated test rooms (2.2 and 2.3) against measured rooms.
Means and ± as before, over rooms or places. AIR has only 4 rooms, so its intervals are not reliable;
the per-room results are listed below the table:

| | Sim, solver band | AIR, solver band | MIT, solver band | Sim, full band | AIR, full band | MIT, full band |
|---|---|---|---|---|---|---|
| Input SI-SDR [dB] | 6.39 | 6.85 | 13.43 | 6.74 | 7.06 | 13.71 |
| WPE | +2.51 ± 0.51 | +2.19 ± 0.47 | +2.57 ± 0.24 | +2.46 ± 0.50 | +2.21 ± 0.47 | +2.62 ± 0.24 |
| Late-reverb subtraction, true RT60 | +1.03 ± 0.21 | +1.07 ± 0.20 | +0.30 ± 0.24 | +1.08 ± 0.21 | +1.12 ± 0.23 | +0.30 ± 0.24 |
| Mask CRN (2.2 in the solver band, 2.3 in the full band) | +2.06 ± 0.44 | +1.52 ± 0.12 | +0.98 ± 0.20 | +2.08 ± 0.44 | +2.24 ± 0.66 | +1.14 ± 0.20 |
| CRN minus WPE, paired | -0.45 ± 0.33 | -0.68 ± 0.54 | -1.58 ± 0.20 | -0.38 ± 0.32 | +0.03 ± 1.12 | -1.48 ± 0.20 |
| Items worse than the input, CRN / WPE | 9 / 28 | 3 / 0 | 49 / 15 | 9 / 28 | 2 / 0 | 36 / 15 |

Full band, below and above the 1.1 kHz crossover, SI-SDR gain in dB. On the simulated rooms the part
above the crossover came from the hybrid RIR; on the measured rooms it is real:

| | Sim, below | Sim, above | AIR, below | AIR, above | MIT, below | MIT, above |
|---|---|---|---|---|---|---|
| WPE | +2.52 | +1.96 | +2.19 | +2.77 | +2.57 | +2.95 |
| Mask CRN, full band | +2.03 | +2.92 | +2.20 | +2.22 | +1.14 | +0.64 |
| CRN minus WPE, paired | -0.48 ± 0.34 | +0.97 ± 0.83 | +0.01 ± 1.08 | -0.55 ± 1.72 | -1.43 ± 0.20 | -2.31 ± 0.26 |

Standard STOI, full band: unprocessed 0.883 / 0.900 / 0.964 (simulated / AIR / MIT), WPE 0.926 / 0.930 /
0.977, late-reverb subtraction 0.907 / 0.914 / 0.965, mask CRN 0.928 / 0.932 / 0.972.

How far the input is from the target depends on C50, the energy in the first 50 ms after the direct
sound against the energy after it. Median C50 below 1.1 kHz, by decay time (`prepare_measured_rirs.py`):

| Decay time | Simulated test rooms | AIR | MIT |
|---|---|---|---|
| 0.2 to 0.4 s | +10.3 dB | +11.8 dB | +14.7 dB |
| 0.4 to 0.7 s | +6.2 dB | +4.3 dB | +10.8 dB |
| 0.7 to 1.0 s | +1.3 dB | +2.8 dB | +8.0 dB |

What the numbers show:

- **WPE transfers, the learned models only partly.** WPE gains 2.19 to 2.62 dB on the measured rooms,
  against 2.46 to 2.51 dB on the simulated ones. The solver-band model (2.2) falls from +2.06 dB to
  +1.52 (AIR) and +0.98 dB (MIT), so it keeps about three quarters and half of its gain. Its gap to WPE
  grows from 0.45 dB to 0.7 and 1.6 dB. The full-band model (2.3) keeps about half of its gain on MIT
  (+1.14 dB, 1.48 ± 0.20 dB behind WPE).
- **One exception, on four rooms: the full-band model is level with WPE on AIR** (+2.24 against
  +2.21 dB). Per room, it is ahead of WPE in the lecture room (by 0.3 to 2.0 dB at every distance)
  and in the two stairway RIRs with the longest decay (by about 1 dB). It is behind in the meeting room
  (by 0.8 to 1.8 dB) and in the third stairway RIR (1.3 dB); in the office it is 0.7 dB behind to level. Why
  the full-band model does better than the solver-band model below 1.1 kHz on AIR (+2.20 against +1.52 dB) I
  have not found out. On MIT the two are close (+1.14 and +0.98 dB).
- **The full-band model's lead above the crossover does not survive.** On the hybrid RIRs it was
  0.97 dB ahead of WPE above 1.1 kHz; on real high-frequency reverberation it is 0.55 dB (AIR) and
  2.31 dB (MIT) behind. That is the limit stated in 2.3, now measured.
- **The model is no longer the safer method on MIT.** It makes 49 (solver band) and 36 (full band) of 300
  items worse than the input, against 15 for WPE. The largest losses are 6.1 and 6.6 dB. The items it
  makes worse are almost dry already: their median input SI-SDR is 21.5 dB (solver band), against
  13.5 dB for all MIT items. That matches the simulated rooms, where the items the model made worse were
  also the clearest ones (median input 15.9 dB in 2.2). The difference is how many such items there are:
  100 of the 300 MIT items have an input above 15 dB, against 19 of 300 simulated ones. The largest
  losses come from an Irish pub, a bike path outdoors and an atrium, the same places where WPE loses most.
- **Training again changed the models' transfer more than their score at home.** The measured RIRs are the
  same as before the direct-sound fix, so only the models differ. The first solver-band model gained +1.08 dB
  on AIR and +0.87 dB on MIT, the new one +1.52 and +0.98 dB; the full-band model went from +2.23 to +2.24
  and from +1.04 to +1.14 dB. With one training run each, the correct alignment cannot be told apart from the
  randomness of training.
- **The real rooms differ from the simulated ones in C50 more than in decay time.** At equal decay time,
  the MIT places have a C50 4.4 to 6.7 dB higher than the simulated rooms. AIR is closer to them. That fits
  the model doing worst on MIT, but it does not explain everything: on items with an input below 10 dB,
  the model gains +1.6 dB (solver band) and +1.8 dB (full band) on MIT, against +2.5 dB in both bands on the
  simulated rooms. WPE gains +2.2 to +2.3 against +2.9 dB there. Above 15 dB input, WPE still gains 2.3 to
  2.4 dB on MIT, the model 0.3 to 0.5 dB (`analyse_dereverb.py` on the result files).
- The late-reverb subtraction keeps its gain on AIR (+1.07 dB) but gains only +0.30 dB on MIT, where it
  makes 73 of 300 items worse.
- The speaker effect on WPE seen on the simulated rooms does not appear here: relative to the room
  average, WPE's gain for the female test speaker is +0.26 dB (AIR) and +0.06 dB (MIT).

Limits of these numbers:

- AIR has 4 rooms in range, and 17 RIRs. Its intervals over rooms are not reliable, and the full-band
  model's tie with WPE there rests on one lecture room and one stairway.
- MIT measures each place once, at 1.5 m, so its RIRs are clearer than a random position in the same room
  would be. 8 of its 166 kept places are outdoors. The authors' page states no licence for the data;
  mirrors list CC BY 4.0. The data is fetched, never redistributed here.
- The measured RIRs include the loudspeaker and microphone responses and measurement noise, and they were
  cut to 1.2 s. The selection by decay time leaves out dry and very reverberant rooms.
- No method was tuned on measured rooms. A model trained with clearer rooms, or with real RIRs, may
  transfer better; that has not been tried.

## Milestone 3.1: a one-step neural surrogate of the solver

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

## Milestone 3.2: rollouts

The surrogate of 3.1 now runs on its own output. Each of the 20 test worlds starts from the solver's
first two states and runs for 2000 steps (125 ms) next to the solver in float64. The same solver in
float32 gives the floor that rounding alone would cause. Training saw states up to 1000 steps old, so
steps 1000 to 2000 are outside its range.

```bash
pip install -e ".[dev,ml,plot]"   # matplotlib for the figure
python scripts/rollout_surrogate.py --model runs/step_3_1.pt --variants plain conserve --out results/rollout_3_2.json --figure results/rollout_3_2.svg
```

![Rollout error, a receiver trace and the energy of the rollouts](results/rollout_3_2.svg)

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

## Milestone 3.3: the energy balance, larger steps, and speed against the solver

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

![Rollout error, a receiver trace and the energy for the three variants](results/rollout_3_3.svg)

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

![Error against rollout length, and time per step against error at step 1000](results/speed_error_3_3.svg)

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

## Milestone 4: placing an absorber, trained on the solver and on the surrogate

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

![Reward by tile, and score against the number of evaluations](results/placement_4.svg)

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

## Milestone 5: fast kernels

So far: the C++ kernel (5.1), the CUDA kernels (5.2) and the speed of both (5.3). The laptop has no NVIDIA
GPU, so the CUDA kernels are built, tested and timed on Google Colab with `notebooks/colab_cuda.ipynb`. They
were built and timed there on a Tesla T4; **the result of their correctness tests (against the C++ kernel,
1e-5) was not recorded**, so the GPU timings below stand without that check for now. Step 5.4 uses
the C++ kernel for a 48 kHz run.

```bash
pip install -e ".[kernels]"       # CMake and pybind11; needs a C++ compiler (Windows: Visual Studio 2022 Build Tools)
python scripts/build_kernels.py   # writes the module into src/awm/ (a build product, not tracked)
python scripts/check_kernels.py --out results/kernels_accuracy_5_1.json   # 20 s, 20 runs per room
python scripts/bench_kernels.py --device cpu --spec-peak-gbs 25.6 --spec-note "one DDR4-3200 module on one channel (Win32_PhysicalMemory): 3200 MT/s x 8 bytes" --note "laptop on mains power; a browser was open" --out results/bench_5_cpu.json   # 1.5 min
python scripts/build_kernels.py --cuda   # on a machine with an NVIDIA GPU; the notebook runs this and the next line
python scripts/bench_kernels.py --device cuda --note "Google Colab" --out results/bench_5_gpu.json   # 1 min on a T4
python scripts/bench_kernels.py --replot results/bench_5_cpu.json results/bench_5_gpu.json --figure results/bench_5.svg
```

**The kernel** (`kernels/fdtd_cpu.cpp`, used through `src/awm/kernels.py`): float32, OpenMP threads over
the grid's rows, one parallel region for all steps, two buffers (p[n+1] overwrites p[n-1] cell by cell,
because the update of a cell reads p[n-1] only at that cell). A plain variant covers uniform damping,
pressure-release walls and no obstacles, the RIR solver of milestones 1 and 2; it reads p[n] and p[n-1]
and writes p[n+1], 12 bytes per cell at best. A general variant covers damping maps, obstacles and rigid
walls, the worlds of milestones 3 and 4. `awm.kernels.simulate` and `awm.kernels.impulse_responses` take
the arguments of the numpy functions of the same name. GitHub Actions builds the kernel with MSVC on
Windows and gcc on Linux and runs all tests on every push (`.github/workflows/tests.yml`).

**Accuracy.** The plan asked for results within 1e-5 relative of the numpy solver. Relative error of the
receiver traces against the numpy solver in float64 after 3000 steps, in a 1.2 m x 0.9 m room with RT60
0.3 s (`results/kernels_accuracy_5_1.json`). Each row is 20 runs with the RT60 changed by 1e-7 relative from
run to run: the same room, but different last bits in every coefficient. Median, with the range in
brackets:

| Room | C++ kernel | C++ kernel, without the room's mean pressure | numpy's own expression in float32 | First kernel form, in numpy float32 |
|---|---|---|---|---|
| pressure-release walls | 1.6e-6 (1.5 to 1.8e-6) | 1.7e-6 (1.5 to 1.9e-6) | 9.1e-6 | 9.8e-5 |
| rigid walls | 1.6e-5 (0.4 to 4.7e-5) | 1.7e-6 (1.6 to 1.8e-6) | 1.7e-5 | 1.0e-2 |
| rigid walls and obstacles | 2.3e-5 (0.4 to 7.2e-5) | 1.8e-6 (1.7 to 2.0e-6) | 1.5e-5 | 9.2e-3 |

- **Pressure-release walls**, the RIR solver of milestones 1 and 2: within 1e-5 in every run, about five
  times closer than the numpy solver's own expression run in float32.
- **Rigid walls**: the room's mean pressure is not damped. A uniform field has no Laplacian, and the
  damping acts only on its change from step to step, so rounding errors that shift the mean add up. How
  far they get depends on the last bits of the inputs: from 4e-6 to 7e-5 after 3000 steps. Without the
  mean the kernel stays within 2e-6 in every run, so the scatter is in the mean. The numpy expression in
  float32 lands at 1.5 to 1.7e-5 in every run; without the mean it is at about 1e-5, five times further
  off than the kernel.
  Acoustically the mean pressure of a closed room is a static offset, but the traces contain it.
- The first version computed p[n+1] = a p[n] - b p[n-1] + c L p[n] with a = 2/(1+s), b = (1-s)/(1+s) and
  c = lam^2/(1+s) rounded to float32 (last column). Rounded, a - b is not exactly 1, so every step scales
  a uniform field a little, and with rigid walls the error reached 1e-2. The kernel computes
  p + D - d D + c L p with D = p[n] - p[n-1] and the small d = 2s/(1+s), in which the damping is only a
  correction and a uniform field at rest stays exactly as it is.
- The tests check 1e-5 over 3000 steps with pressure-release walls, and with rigid walls 1e-5 for the
  traces minus the room's mean and 2e-4 for the traces as they are (the first form fails both).
- **Correction.** The first version of this section, and the tests with it, came from a single run per
  room. They put the kernel at 6.8e-6 with rigid walls and 1.5e-5 with obstacles and called it more
  accurate than numpy's expression in float32; the CI build on Linux (gcc) then measured
  1.3e-5 where Windows had 6.8e-6, and the test failed. The table above replaces those numbers. That
  version also said the general kernel needs its coefficients in double precision; that came from the
  same single runs and is withdrawn (it still computes them so).
- The result does not depend on the number of threads, bit for bit. Without damping the discrete energy
  stays constant to 1e-5 relative over 4000 steps.

**Speed on the laptop CPU**: an i7-1355U with 2 performance and 8 efficiency cores (12 threads) and a 12 MB
L3 cache, and one DDR4-3200 memory module on one channel, 25.6 GB/s by its data rate. Each point is the best
of 5 timed runs. The effective bandwidth counts the least traffic a step needs: 12 bytes per cell in
float32, 24 in float64, 17 for the general kernel, which also reads the damping map and the air mask.

![Effective bandwidth against grid size, on the laptop CPU and on a Tesla T4](results/bench_5.svg)

Time per step (`results/bench_5_cpu.json`):

| Grid | numpy, float64 (the solver) | the same loop in PyTorch, float32, 12 threads | C++, 1 thread | C++, 12 threads | C++ general, 12 threads |
|---|---|---|---|---|---|
| 64 x 64 (the worlds of milestones 3 and 4) | 26.7 µs | 75.8 µs | **0.9 µs** | 3.4 µs | 3.9 µs |
| 512 x 512 | 7.8 ms | 0.41 ms | 0.047 ms | **0.016 ms** | 0.067 ms |
| 1024 x 1024 | 48 ms | 7.1 ms | 0.23 ms | **0.082 ms** | 0.28 ms |
| 4096 x 4096 | 751 ms | 306 ms | **17.4 ms** | 20.3 ms | 50.4 ms |

- **Speed-up**: the fastest C++ variant is 29 times faster than numpy at 64 x 64, 490 and 590 times at 512
  and 1024, and 43 times at 4096; against the PyTorch loop the factors are 81, 26, 87 and 18.
- **Cache, then memory.** While the two grids fit in the L3 cache (up to 1024 x 1024: 8 MB), 12 threads
  reach 150 to 200 GB/s effective at 512 and 1024, well above what the memory can deliver. Beyond it the single memory
  channel limits the kernel: one thread reaches 14 GB/s at 2048 x 2048, near the 16 GB/s of an in-place
  triad with the same three streams (the best this machine measured, 63 % of the module's 25.6 GB/s).
  More threads make it slower, 11 GB/s, as they do for the triad: they compete for one channel.
- **Small grids.** On 64 x 64 one thread is fastest; with 12 threads the two barriers per step cost more
  than the work. One step takes 0.9 µs against 26.7 µs for numpy, so the gap between the solver and the
  surrogates of milestone 3.3 grows by about that factor.
- numpy and PyTorch allocate new arrays for every step; they reach 0.4 to 8 GB/s effective, and the
  PyTorch threads do not help on this loop. Beyond the cache the general kernel is 1.6 to 2.5 times slower
  than the plain one with 12 threads: more traffic, and the double-precision coefficients.
- **Two traps.** Windows 11 ran the benchmark, a process without a window, in its efficiency mode (low
  clock, efficiency cores), which made the timings several times slower and erratic; the script now opts
  its own process out of it (no system setting changes). The timings of milestones 3.3 and 4 were taken
  without this, so their absolute values may be too slow; the solver and the networks compared there ran
  in the same processes. Second, with the damping of a real room the field of a small grid decayed into
  float32 denormal numbers (below 1e-38) within the 10^5 steps of one timing, and arithmetic on denormals
  made the kernel many times slower; the benchmark uses a weak damping (s = 1e-5). The RIRs of this
  project end about 80 dB below their peak, far above that range.

**Speed on a GPU**: a Tesla T4 on Google Colab, timed on the device with CUDA events, best of 5
(`results/bench_5_gpu.json`; right half of the figure). Both kernels start one launch per step and cover the
plain case. *Naive* reads the five values of p[n] from global memory; *tiled* first loads a block of 32 x 8
cells with its halo into shared memory.

| Grid | numpy, float64, Colab's CPU | the same loop in PyTorch on the T4 | CUDA naive | CUDA tiled |
|---|---|---|---|---|
| 64 x 64 | 53 µs | - | **3.1 µs** | 4.3 µs |
| 512 x 512 | 6.3 ms | 0.25 ms | **0.0065 ms** | 0.011 ms |
| 1024 x 1024 | 27 ms | 0.56 ms | **0.056 ms** | 0.076 ms |
| 4096 x 4096 | 591 ms | 8.6 ms | **0.80 ms** | 1.17 ms |
| 8192 x 8192 | - | 34 ms | **3.3 ms** | 4.8 ms |

- **Speed-up**: from 1024 x 1024 on, the naive kernel is 10 to 11 times faster than PyTorch on the same GPU
  and 480 to 740 times faster than numpy on Colab's CPU. Against the laptop's fastest C++ variant it is 1.5
  times faster at 1024 and 22 times at 4096, where the laptop is limited by its memory channel.
- **Small grids** belong on the CPU: up to 256 x 256 a step takes about 3 µs whatever its size, the cost of
  a launch. At 64 x 64 one laptop core is 3.4 times faster.
- **Bandwidth.** While two grids fit in the 4 MB L2 cache the kernel reaches 480 GB/s effective. From 2048
  on it holds 243 to 251 GB/s, 76 to 78 % of the 320 GB/s that memory clock and bus width allow. The triad
  reached only 212 GB/s, less than the stencil, so on this GPU it is not the upper bound it was meant to be;
  why was not looked into.
- **Tiling does not pay here**: 1.4 to 1.5 times slower than the naive kernel from 1024 on. At 78 % of the
  peak the naive kernel can move at most 15 bytes per cell against a minimum of 12, so the caches already
  catch nearly all repeated reads and there is little left for the tiles to save.
- PyTorch at 64 x 64 is left out of the table (0.42 ms in the file): the set-up of the first GPU call spoiled
  the calibration, and only 3 steps were timed. The script now makes a warm-up call first; it also writes
  the CUDA kernels' error against the numpy solver into the file. Both apply from the next run.

### 48 kHz: the solver up to 3.4 kHz (step 5.4)

The 20 test rooms of milestone 2 again, with the solver at 48 kHz on a grid three times finer. Its valid
bandwidth is then 3394 Hz instead of 1131. Walls, sources and microphones sit on the same points as on the
16 kHz grid, so below 1.1 kHz every difference is the numerical error of the coarser grid. The RIRs are
resampled to 16 kHz.

```bash
python scripts/generate_rirs.py --oversample 3 --engine cpu --only-split test --out data/rirs_48k.npz   # 21 s
python scripts/eval_dereverb.py --split test --n-items 300 --full-band --band-edges 1131.37 3394.11 --model runs/crn_2_3.pt --engine numpy --jobs 4 --rirs data/rirs_48k.npz --out results/dereverb_5_4_48k.json   # 3 min
python scripts/eval_dereverb.py --split test --n-items 300 --full-band --band-edges 1131.37 3394.11 --model runs/crn_2_3.pt --engine numpy --jobs 4 --rirs data/rirs.npz --out results/dereverb_5_4_16k.json   # 3 min
python scripts/compare_bandwidth.py --out results/bandwidth_5_4.json   # 2.5 min
```

**Cost** (laptop on mains power, mean of 4 test rooms, 1.2 s RIRs, 4 microphones from one run):

| Solver | Cell updates per room | Time per room |
|---|---|---|
| numpy, 16 kHz | 4.6e8 | 1.98 s |
| C++, 16 kHz | 4.6e8 | 0.10 s |
| C++, 48 kHz | 1.23e10 | 0.86 s |

The 48 kHz run is 27 times the work and still takes less than half the time of the numpy solver at 16 kHz. Its
float32 error against numpy is 5.8e-6 over the first 100 ms of the smallest room.

**How good was the 16 kHz solver below 1.1 kHz?** Against the 48 kHz solver, 80 RIRs:

| Band | Waveform error, first 50 ms | Waveform error, 1.2 s | Level |
|---|---|---|---|
| 100 to 300 Hz | 4.5 % | 4.3 % | +0.02 dB |
| 300 to 500 Hz | 8.2 % | 9.0 % | +0.05 dB |
| 500 to 700 Hz | 13 % | 20 % | +0.06 dB |
| 700 to 900 Hz | 22 % | 43 % | +0.19 dB |
| 900 to 1100 Hz | 41 % | 66 % | +0.23 dB |

(Median relative L2 error; mean level difference.) Levels, decay times (1.008 and 1.004 times the target on
average) and C50 (0.13 ± 0.15 dB apart, standard deviation) agree. The waveform does not, near the limit: the
grid delays high frequencies, and the delay grows with the path. The rule of ten points per wavelength
therefore holds for the statistics of a room up to 1.1 kHz, but for the waveform only up to a few hundred hertz.

**How good was the synthetic band of the hybrid RIRs?** Step 2.3 put a direct impulse and decaying noise above
1131 Hz. In 1.2 to 3.3 kHz, relative to the band below the crossover, that is 5.0 dB louder than the solver in
the late part and 6.3 dB louder in the direct sound. A point impulse in 2D has an energy spectrum that falls as
1/f, which alone predicts 4.8 dB; the hybrid continues it flat, as a point source in 3D would. C50 in that band is
0.5 dB too high. The solver's decay time there is right (1.009 times the target at 1.5 to 3 kHz).

**Does it change the dereverberation results?** Same 300 items, WPE settings and model (`crn_2_3`, trained on the
16 kHz hybrid RIRs and not retrained). SI-SDR gain in dB, ± as in 2.1; above 3.4 kHz both sets are synthetic:

| RIRs, band | WPE | Mask CRN | CRN minus WPE, paired |
|---|---|---|---|
| 16 kHz hybrid (2.3), full band | +2.46 ± 0.50 | +2.08 ± 0.44 | -0.38 ± 0.32 |
| 48 kHz hybrid, full band | +2.49 ± 0.52 | +2.03 ± 0.44 | -0.46 ± 0.33 |
| 16 kHz hybrid, 1.1 to 3.4 kHz (synthetic) | +2.01 ± 0.29 | +2.68 ± 0.55 | +0.67 ± 0.81 |
| 48 kHz hybrid, 1.1 to 3.4 kHz (solver) | +2.24 ± 0.23 | +2.82 ± 0.47 | +0.59 ± 0.67 |

- **No.** WPE stays ahead over the full band, and standard STOI is again the same for both (0.926).
- Step 2.3 suspected that the model leads above 1.1 kHz because that band is only decaying noise. Between 1.1 and
  3.4 kHz it now has discrete reflections from the solver, and the lead is about the same (though not
  distinguishable from zero in either set). The missing reflections do not explain it, nor why the
  lead turns into a deficit on measured rooms (2.4).

**A flaw in milestone 2, found on the way.** Checked against the distance from source to microphone, the
largest early peak, which milestone 2 took for the direct sound, was a later reflection in 21 of the 80 test
RIRs at 16 kHz and in 10 of 80 at 48 kHz. It is fixed (see Limits), and the numbers above are measured after the
fix, with the retrained model; only the times per room are from before, since the fix does not touch the solver.

## Roadmap

| # | Milestone | Done when | Skills shown |
|---|---|---|---|
| 1 | Solver and tests | **done** | numerical methods, testing |
| 2 | **Dereverberation of speech.** Random rooms (size, RT60, positions) from the solver, clean speech convolved with the RIRs, a small PyTorch mask-estimation network on STFT frames. Baselines: unprocessed input and a classical method. Metrics: SI-SDR, STOI, ViSQOL. Test on held-out rooms *and* on a measured RIR dataset to show the sim-to-real gap. | a table with all metrics, including the cases where the model fails | speech and audio deep learning in PyTorch, evaluation |
| 3 | **Neural surrogate as world model.** Predict the next pressure field from the last two, plus room parameters. Report the rollout error against the number of steps. Hybrid variant: the surrogate runs on a coarse grid and the solver corrects it. | **done** (no speed-up; see 3.3) | world models, coupling AI with numerical solvers |
| 4 | **RL on the surrogate.** An agent places an absorber or picks a microphone position to reduce RT60 or raise the milestone 2 score. Trained on the surrogate, checked on the true solver. | **done** (RL matches a corner rule; see milestone 4) | reinforcement learning |
| 5 | **Fast kernels.** The stencil in C++ (CPU, multi-threaded) and in CUDA, with a benchmark against numpy and PyTorch and a short analysis of memory bandwidth. | **done**, except that the result of the correctness tests on the GPU is not recorded | C/C++, CUDA, GPU performance |
| 6 | Write-up with honest limits | README with results and failures | scientific communication |

Suggested order when time is short: 1, 2, 3, 5, 4. Milestone 5 needs a CUDA-capable GPU (Google Colab, Kaggle, a
university cluster or a rented cloud GPU). The detailed plan with acceptance criteria is in [PLAN.md](PLAN.md).

## Layout

```text
src/awm/       solver, room sampler, audio helpers, metrics, speech dataset, baselines, surrogate, placement task, PPO
kernels/       the solver in C++ (OpenMP) and CUDA, pybind11 modules, CMake
notebooks/     Colab notebooks: GPU build, tests and benchmark; retraining the dereverberation models
tests/         unit tests (run on every push by .github/workflows/tests.yml)
scripts/       demos, RIR generation, speech download, training, evaluation and analysis
results/       per-item scores behind the README tables (JSON), figures (SVG)
PLAN.md        milestones with acceptance criteria
```

## Data

Nothing is stored in the repository; scripts fetch or generate it into `data/` (ignored by git).

| Data | Source | Licence | Script |
|---|---|---|---|
| Simulated RIRs | this solver | - | `scripts/generate_rirs.py` |
| LibriSpeech `dev-clean` (2703 utterances, 40 speakers, 16 kHz) | Panayotov et al. 2015, [openslr.org/12](https://www.openslr.org/12) | CC BY 4.0 | `scripts/fetch_librispeech.py` |
| AIR, Aachen Impulse Response database 1.4 (binaural RIRs, 48 kHz) | Jeub, Schaefer and Vary 2009, [RWTH Aachen IKS](https://www.iks.rwth-aachen.de/en/research/tools-downloads/databases/aachen-impulse-response-database) | MIT (licence file in the archive) | `scripts/fetch_measured_rirs.py` |
| MIT IR Survey (270 audio files of everyday places, 32 kHz) | Traer and McDermott 2016, [mcdermottlab.mit.edu](https://mcdermottlab.mit.edu/Reverb/IR_Survey.html) | none stated by the authors; mirrors list CC BY 4.0 | `scripts/fetch_measured_rirs.py` |

## License

MIT.
