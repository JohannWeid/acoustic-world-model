# Acoustic World Model

A 2D acoustic solver, with learned models coupled to it: speech dereverberation trained on simulated
rooms, a neural surrogate of the solver used as a world model, and reinforcement learning on top of
that surrogate.

**Status: early. Milestone 1 (solver, room sampler, RIR generator, audio helpers) is done. Of milestone 2,
steps 2.1 and 2.2 are done: the band-limited speech pipeline, two classical dereverberation baselines and
a learned mask model, measured on held-out rooms and speakers. The learned model does not beat WPE.**
The full-band and measured-room tests, the surrogate, RL and the fast kernels are planned, not done.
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

- `src/awm/fdtd.py`: leapfrog solver for the 2D wave equation, rigid walls, uniform damping set by a
  target RT60, band-limited source, any number of receivers, RIRs for many microphones from one run.
- `src/awm/rooms.py`: random rooms (size, RT60, source and microphone positions).
- `src/awm/audio.py`: reverberating a signal, the early-reflection target for dereverberation,
  band limiting, SI-SDR.
- `src/awm/metrics.py`: reverberation time from an impulse response (Schroeder); STOI, standard and
  restricted to the bands below the solver's valid bandwidth.
- `src/awm/speech.py`: LibriSpeech utterances split by speaker, and a dataset that pairs a random
  utterance with a random RIR on the fly (reverberant input, early-reflection target, 3 s crops).
- `src/awm/dereverb.py`: classical baselines, WPE (`nara_wpe`) and spectral subtraction of the late
  reverberation with a known RT60 (Lebart et al. 2001).
- `src/awm/models.py` (PyTorch): a causal convolutional recurrent network of 1.05 M parameters that
  estimates a magnitude mask on the STFT, trained with an SI-SDR loss.
- `scripts/generate_rirs.py`: a RIR dataset split by room into train, validation and test.
- `scripts/fetch_librispeech.py`, `scripts/train_dereverb.py`, `scripts/eval_dereverb.py`: speech
  download (MD5-checked), model training, and the evaluation behind the milestone 2 tables.
- `tests/`: 44 tests. Arrival-time difference matches the speed of sound, stability at the CFL limit,
  reciprocity, faster decay for shorter RT60, measured RT60 within 10 % of the target for 0.2, 0.5 and
  0.9 s; the dataset returns the band-limited clean signal for a pure-delay RIR and has no energy above
  the solver band; longer RT60 lowers the SI-SDR of the input; the STOI code equals `pystoi` when all
  bands are kept; both baselines reduce reverberation on a synthetic room; the STFT round trip is
  exact, the network is causal and a few training steps raise SI-SDR; plus tests for the audio helpers
  and the room sampler.

```bash
pip install -e ".[dev]"
pytest
python scripts/rt60_demo.py
python scripts/generate_rirs.py --n-rooms 200 --out data/rirs.npz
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
  steps; a faster solver (milestone 5) widens the band at a cost of about 27 times more work at 48 kHz.
- 2D instead of 3D, uniform damping instead of frequency-dependent wall absorption, rectangular
  rooms only (obstacles are milestone 3).
- Nothing here has been checked against measured RIRs yet.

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
interval over rooms.

| Method | SI-SDR [dB] | SI-SDR gain [dB] | STOI, bands below 1.1 kHz | STOI, 15 bands | Items worse than input |
|---|---|---|---|---|---|
| Unprocessed | 6.45 ± 2.12 | 0 | 0.861 ± 0.041 | 0.876 | - |
| WPE, 40 taps, delay 6 frames (48 ms) | 8.92 ± 1.77 | +2.47 ± 0.49 | 0.915 ± 0.024 | 0.924 | 26 / 300 |
| Late-reverb subtraction, true RT60 | 7.48 ± 1.92 | +1.03 ± 0.21 | 0.881 ± 0.035 | 0.896 | 3 / 300 |

SI-SDR in dB by the RT60 of the room (121, 87 and 92 items):

| Method | RT60 < 0.4 s | 0.4 to 0.7 s | 0.7 s and more |
|---|---|---|---|
| Unprocessed | 11.24 | 5.72 | 0.95 |
| WPE | 13.04 | 7.80 | 4.67 |
| Late-reverb subtraction | 11.80 | 6.81 | 2.50 |

What the numbers show:

- WPE is blind, yet it beats the subtraction method that is given the true RT60, on both metrics and
  in every RT60 range. Its gain grows with the reverberation: +1.8 dB below 0.4 s, +3.7 dB above 0.7 s.
- **WPE's delay mattered more than the choice of method.** With the library default of 3 frames
  (24 ms), WPE also removes the reflections between 24 and 50 ms that the target keeps. On the
  validation rooms this cost 1.3 dB (7.40 against 8.67 dB, both with 40 taps), and 29 of 200 items
  ended up worse than the input instead of 1. I found this after a first test run with delay 3
  (+0.60 ± 0.86 dB, 101 of 300 items worse; kept in `results/dereverb_2_1_test_delay3.json`). The
  delay was then chosen on the validation rooms, not on the test rooms. More taps helped on validation
  up to the largest value tried (40); larger values were not tried.
- WPE failure cases: 26 items are worse than the input. 14 of them are in the three 0.2 s rooms,
  where the input already scores 13.7 to 17.5 dB; there the loss is mostly below 2 dB, once 8.1 dB.
  The other large losses (3 to 5 dB) are 4 items from one 0.69 s room and 2 from one 0.48 s room.
- The subtraction method is safe (3 items worse, by at most 0.6 dB) but removes less.
- Validation and test agree: WPE gained +2.79 ± 0.29 dB on the validation rooms, +2.47 ± 0.49 dB on
  the test rooms.

Limits of these numbers:

- Speech limited to 1.1 kHz is not realistic speech. Nothing here predicts full-band results (step
  2.3) or results in measured rooms (step 2.4).
- "STOI, bands below 1.1 kHz" uses 9 of the 15 STOI bands. It is not standard STOI and cannot be
  compared with published values. Standard STOI is listed as well, but 6 of its bands lie above the
  speech band and compare filter leakage.
- 20 test rooms and 4 test speakers. The intervals cover the variation between rooms, not between speakers.
- ViSQOL is not computed yet (no Windows build; see PLAN.md).
- Run time per 3 s item on the laptop: WPE 0.58 s, late-reverb subtraction 0.009 s.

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
validation items was kept. That was epoch 18 of 20 (validation 8.31 dB). The run took 70 minutes
on the laptop CPU. PLAN.md says to move to a GPU above ten minutes. I kept the CPU because the
run fits and needs no extra setup. Weights are not in the repository; the command below reproduces
them. This is one training run: how much the result varies with the seed has not been measured.

```bash
pip install -e ".[dev,ml]"
python scripts/train_dereverb.py --device cpu --out runs/crn_2_2.pt --log results/train_2_2.json
python scripts/eval_dereverb.py --split test --n-items 300 --wpe-taps 40 --wpe-delay 6 --model runs/crn_2_2.pt --out results/dereverb_2_2_test.json
```

Validation SI-SDR during training (`results/train_2_2.json`; mean over items, untrained network 5.48 dB,
unprocessed 5.74 dB):

| Epoch | 1 | 5 | 10 | 15 | 18 | 20 |
|---|---|---|---|---|---|---|
| Validation SI-SDR [dB] | 7.41 | 7.87 | 8.08 | 8.24 | 8.31 | 8.31 |

Test rooms and speakers, the same 300 items as in 2.1. Means and ± as in 2.1, over the 20 rooms:

| Method | SI-SDR [dB] | SI-SDR gain [dB] | STOI, bands below 1.1 kHz | STOI, 15 bands | Items worse than input | Time per 3 s item |
|---|---|---|---|---|---|---|
| Unprocessed | 6.45 ± 2.12 | 0 | 0.861 ± 0.041 | 0.876 | - | - |
| WPE, 40 taps, delay 6 frames | 8.92 ± 1.77 | +2.47 ± 0.49 | 0.915 ± 0.024 | 0.924 | 26 / 300 | 0.52 s |
| Late-reverb subtraction, true RT60 | 7.48 ± 1.92 | +1.03 ± 0.21 | 0.881 ± 0.035 | 0.896 | 3 / 300 | 0.007 s |
| Mask CRN (causal, learned) | 8.45 ± 1.72 | +2.00 ± 0.41 | 0.904 ± 0.026 | 0.913 | 12 / 300 | 0.044 s |

SI-SDR in dB by the RT60 of the room:

| Method | RT60 < 0.4 s | 0.4 to 0.7 s | 0.7 s and more |
|---|---|---|---|
| Unprocessed | 11.24 | 5.72 | 0.95 |
| WPE | 13.04 | 7.80 | 4.67 |
| Late-reverb subtraction | 11.80 | 6.81 | 2.50 |
| Mask CRN | 12.31 | 7.87 | 4.01 |

What the numbers show:

- **The learned model does not beat WPE.** Paired over the 20 test rooms, it is 0.46 ± 0.31 dB below
  WPE. It is ahead in 3 of 20 rooms and in 109 of 300 items. On the validation items the gap was
  smaller (8.31 against 8.49 dB, item means), but in the same direction. It does beat the subtraction
  method that is given the true RT60, by about 1 dB.
- The model is more consistent than WPE. 12 items are worse than the input, against 26 for WPE.
  The largest loss is 2.4 dB, against 8.1 dB for WPE. In the 0.69 s room where WPE lost 3 to 4.5 dB
  on four items, the model is 1.75 dB ahead of WPE on average.
- The model is about 12 times faster than WPE on the same CPU (0.044 against 0.52 s per 3 s item) and
  causal, where WPE needs the whole item. A fair comparison for a real-time use would be online WPE.
  That has not been run.
- **WPE failure cases depend on the speaker as well as the room.** 13 of WPE's 26 failures come from
  the one female test speaker. With the room effect removed, her WPE gain is 1.3 dB below the
  average, while the model's gain for her is 0.3 dB above it. With one female speaker in the test set
  this is an observation, not a finding about voices.
- Model failure cases: all 12 items worse than the input are in rooms with RT60 0.2 to 0.47 s,
  where the input already scores 7.4 to 17 dB. 11 of them lose at most 0.52 dB. One item in a 0.31 s
  room drops from 11.6 to 9.2 dB (WPE: 13.7 dB).

Limits of these numbers, in addition to those of 2.1:

- The model was trained and tested on the same simulator, with the same RIR generator and the same
  band limit. A gap to WPE on simulated rooms says nothing yet about measured rooms (step 2.4), where
  WPE needs no retraining and the model may not transfer.
- One architecture and one training run, with no tuning of size, loss or learning rate beyond the
  first setting. The model has had 40 000 training items, that is 70 minutes on a laptop CPU. A longer
  run on a GPU may close part of the gap. Whether it would has not been measured.
- The model only changes magnitudes and keeps the reverberant phase.

## Roadmap

| # | Milestone | Done when | Skills shown |
|---|---|---|---|
| 1 | Solver and tests | **done** | numerical methods, testing |
| 2 | **Dereverberation of speech.** Random rooms (size, RT60, positions) from the solver, clean speech convolved with the RIRs, a small PyTorch mask-estimation network on STFT frames. Baselines: unprocessed input and a classical method. Metrics: SI-SDR, STOI, ViSQOL. Test on held-out rooms *and* on a measured RIR dataset to show the sim-to-real gap. | a table with all metrics, including the cases where the model fails | speech and audio deep learning in PyTorch, evaluation |
| 3 | **Neural surrogate as world model.** Predict the next pressure field from the last two, plus room parameters. Report the rollout error against the number of steps. Hybrid variant: the surrogate runs on a coarse grid and the solver corrects it. | error curve over rollout length, speed against the solver | world models, coupling AI with numerical solvers |
| 4 | **RL on the surrogate.** An agent places an absorber or picks a microphone position to reduce RT60 or raise the milestone 2 score. Trained on the surrogate, checked on the true solver. | policy evaluated on the true solver, with the gap between surrogate and solver reported | reinforcement learning |
| 5 | **Fast kernels.** The stencil in C++ (CPU, multi-threaded) and in CUDA, with a benchmark against numpy and PyTorch and a short analysis of memory bandwidth. | a bandwidth-vs-grid-size plot, results identical to the reference within tolerance | C/C++, CUDA, GPU performance |
| 6 | Write-up with honest limits | README with results and failures | scientific communication |

Suggested order when time is short: 1, 2, 3, 5, 4. Milestone 5 needs a CUDA-capable GPU (Google Colab, Kaggle, a
university cluster or a rented cloud GPU). The detailed plan with acceptance criteria is in [PLAN.md](PLAN.md).

## Layout

```text
src/awm/       solver, room sampler, audio helpers, metrics, speech dataset, baselines
tests/         unit tests
scripts/       demos, RIR generation, speech download, evaluation
results/       per-item scores behind the README tables (JSON)
PLAN.md        milestones with acceptance criteria
```

## Data

Nothing is stored in the repository; scripts fetch or generate it into `data/` (ignored by git).

| Data | Source | Licence | Script |
|---|---|---|---|
| Simulated RIRs | this solver | - | `scripts/generate_rirs.py` |
| LibriSpeech `dev-clean` (2703 utterances, 40 speakers, 16 kHz) | Panayotov et al. 2015, [openslr.org/12](https://www.openslr.org/12) | CC BY 4.0 | `scripts/fetch_librispeech.py` |

## License

MIT.
