# Acoustic World Model

A 2D acoustic solver, with learned models coupled to it: speech dereverberation trained on simulated
rooms, a neural surrogate of the solver used as a world model, and reinforcement learning on top of
that surrogate.

**Status: early. The solver, the room sampler, a RIR generator and the audio helpers exist (milestone 1).**
The learned models and the fast kernels are planned, not done. See [PLAN.md](PLAN.md).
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
- `src/awm/metrics.py`: reverberation time from an impulse response (Schroeder).
- `scripts/generate_rirs.py`: a RIR dataset split by room into train, validation and test.
- `tests/`: 17 tests. Arrival-time difference matches the speed of sound, stability at the CFL limit,
  reciprocity, faster decay for shorter RT60, measured RT60 within 10 % of the target for 0.2, 0.5 and
  0.9 s, plus tests for the audio helpers and the room sampler.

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
src/awm/       solver, room sampler, audio helpers, metrics
tests/         unit tests
scripts/       demos, RIR generation, later training and evaluation
PLAN.md        milestones with acceptance criteria
```

## License

MIT.
