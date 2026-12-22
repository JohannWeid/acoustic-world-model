# Milestone 1: the solver, its check and its limits

[Back to the README](../README.md). Commands run from the repository root; result files are in `results/`.

The numpy solver that everything else in this project uses as its ground truth.

```bash
pip install -e ".[dev]"
python scripts/rt60_demo.py
python scripts/generate_rirs.py --n-rooms 200 --jobs 6 --out data/rirs.npz   # 3.5 min on the laptop
```

## The solver

`src/awm/fdtd.py` solves the 2D wave equation with a leapfrog scheme on a square grid at the CFL limit: a uniform
damping set by a target RT60, a band-limited source, any number of receivers, and the RIRs of many microphones from
one run. Walls are pressure-release (p = 0) by default; rigid walls and rigid obstacles (a mask of solid cells) are
options since step 3.0. `src/awm/rooms.py` draws random rooms (size, RT60, source and microphone positions).

Measured with `scripts/rt60_demo.py` in a 5 m x 4 m room:

| Target RT60 | Measured |
|---|---|
| 0.2 s | 0.22 s |
| 0.4 s | 0.40 s |
| 0.6 s | 0.61 s |
| 0.9 s | 0.91 s |

Generating RIRs takes about 5 s per room on one CPU core (`--n-rooms 10`: 48 s and 50 s in two runs,
numpy, i7-1355U laptop on battery with the balanced power plan). 200 rooms take about 16 minutes.
Step 5.4 later measured 1.98 s per room, on mains power and without Windows' power throttling.

## Limits

- **Bandwidth.** The grid disperses waves above about `fs / (10 sqrt 2)`, which is 1.1 kHz at 16 kHz.
  The solver's RIRs are low-passed to that band. Speech carries information up to 8 kHz, so
  results on this solver alone say little about real speech. Milestone 2 deals with this in two
  steps; the fast kernels (step 5.4) widen the band to 3.4 kHz for 27 times more work at 48 kHz.
- 2D instead of 3D, uniform damping instead of frequency-dependent wall absorption, rectangular
  rooms without obstacles for all RIRs of milestones 1 and 2.
- Measured RIRs are only used in step 2.4, to test the speech models; the solver itself has not been
  compared with a measured room.

## Corrections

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
- **Correction (milestone 3.0).** Until then the README and the solver's docstring called the walls
  rigid. They are pressure-release walls (p = 0), which reflect with a sign flip; a rigid wall keeps
  the sign. The RIRs and results of milestones 1 and 2 are unchanged: they were made with these
  walls, and the solver still reproduces them bit for bit. Rigid walls are now an option.
