# Acoustic World Model

[![tests](https://github.com/JohannWeid/acoustic-world-model/actions/workflows/tests.yml/badge.svg)](https://github.com/JohannWeid/acoustic-world-model/actions/workflows/tests.yml)

A 2D solver for the acoustic wave equation, and learned models coupled to it: a speech dereverberation network
trained on simulated rooms, a neural surrogate of the solver used as a world model, reinforcement learning on that
surrogate, and fast C++ and CUDA kernels for the solver. The solver ties the parts together. It produces room impulse
responses (RIRs) with a known reverberation time for the speech network, it is the ground truth for the surrogate, and
the surrogate was meant to be a cheap world for an agent to practise in.

This is a learning and research-practice project. Every learned model is measured next to a classical baseline on
rooms it has not seen, and the results are reported as they came out. **In short: no learned model here beats the best
classical method for its task; the best ones tie with it.** Under one restriction a learned model is ahead: in real
time, at the very start of a recording, the speech network beats the causal version of the classical method. After one
second of speech that method has caught up.

## Results

| Question | Answer | Report |
|---|---|---|
| Does a network trained on simulated rooms remove reverberation better than a classical method? | **No.** On 20 held-out simulated rooms it gains 2.08 dB SI-SDR, the classical method WPE 2.46 dB. On 139 measured places (MIT IR Survey) it is 1.14 against 2.62 dB. | [2](docs/2-dereverberation.md) |
| Can a neural surrogate replace the solver? | **Not here.** Its one-step error is 0.23 % of the field, but run on its own output it diverges. With two of the solver's balance laws built in it stays stable, and is 50 times slower than the solver. | [3](docs/3-surrogate.md) |
| Does reinforcement learning on the surrogate carry over to the solver? | **Yes, but there was little to learn.** The policy scores the same as one trained on the solver, 95 % of the best placement. So does a one-line rule: use a corner. | [4](docs/4-placement.md) |
| How fast can the solver be? | **17 to 590 times faster than numpy** in C++ on a laptop CPU, depending on the grid size, and on a 4096 x 4096 grid 22 times faster again on a Tesla T4. | [5](docs/5-kernels.md) |
| And in real time, where the classical method may not look ahead either? | **Only at the very start.** From a cold start the network gains 2.08 dB, online WPE 1.29 dB. After 1 s of speech in the same room they are level, after 10 s it is 2.18 against 3.28 dB, and on the MIT places 1.23 against 3.23 dB. | [2.5](docs/2-dereverberation.md#25-the-causal-opponent-online-wpe) |
| Does a solver with three times the bandwidth change the first answer? | **No.** With rooms simulated at 48 kHz, valid up to 3.4 kHz instead of 1.1 kHz, WPE stays ahead by about the same margin. | [5.4](docs/5-kernels.md#54-the-solver-at-48-khz-valid-up-to-34-khz) |

### Speech dereverberation

![SI-SDR gain of online WPE, the mask network and WPE, for a cold start and after 10 s of speech](results/dereverb_2_5.svg)

Gain in SI-SDR (scale-invariant signal-to-distortion ratio), means over rooms with 95 % intervals. WPE (weighted
prediction error) estimates its filter blindly from the recording; online WPE does so frame by frame, from the past only.
The network is a causal convolutional recurrent network of about 1 M parameters that estimates a mask on the STFT, trained
on 160 simulated rooms and LibriSpeech. The rooms and speakers of the test are not in the training set. WPE is drawn here
with a smoother power estimate than in the first comparison. From a cold start that moves it from 2.46 to 2.64 dB (simulated),
from 2.21 to 2.49 dB (AIR) and from 2.62 to 2.40 dB (MIT), and changes none of the conclusions.

- **WPE keeps its gain on measured rooms, the network only part of it.** On the MIT set the network keeps about
  half, and in the full band makes 36 of 300 items worse than the input (WPE: 15), mostly ones that were nearly dry
  already.
- **One exception:** in the full band the network is level with WPE on AIR. That is four rooms, too few to
  rely on.
- **What the network does better:** on simulated rooms it fails less often (full band: 9 against 28 of 300 items worse
  than the input) and never badly (at most 1.2 dB worse, WPE 7.8 dB). In the solver's band it was about 12 times faster
  on the same CPU, in the full band about 5 times.
- **It needs no time to adapt, but the filter needs little.** From a cold start the network is 0.79 ± 0.33 dB ahead of online
  WPE. After 1 s of speech they are level, and after 10 s the filter is ahead by 1.10 ± 0.43 dB on the simulated rooms and by
  2.00 ± 0.23 dB on the MIT places. The network hardly gains from those 10 s.

### The surrogate as a world model

![Error against rollout length, and time per step against error at step 1000](results/speed_error_3_3.svg)

- **The plain network diverges** within a few hundred steps: a tiny error in the mean pressure feeds itself. The solver
  conserves a quantity that the network only learned approximately.
- **Building in the physics fixes the stability, without retraining.** With that conserved quantity and the solver's
  energy balance enforced at every step, the median rollout ends after 2000 steps with 3.0 % of its energy, the solver
  with 3.1 %. The waves still drift out of place: the median error is 0.36 of the field after 1000 steps.
- **No speed-up.** On a 64 x 64 grid a call of the network costs as much as 50 to 75 solver steps. Networks that
  predict 4 or 20 steps at once were still slower than the solver, and too inaccurate to use.
- **So the premise of the reinforcement learning was wrong here.** A world model pays off when it is cheaper than the
  real thing; training on the surrogate cost about 140 times more simulation time than training on the solver.

### Fast kernels

![Effective memory bandwidth against grid size, on the laptop CPU and on a Tesla T4](results/bench_5.svg)

- **Memory is the limit, on both machines.** Beyond the L3 cache the C++ kernel reaches 14 GB/s, near the 16 GB/s that
  the laptop's single memory channel delivered in a triad. On the T4 the CUDA kernel holds 243 to 251 GB/s of 320 GB/s.
- **Tiles in shared memory did not help** on the GPU: from 1024 x 1024 on, 1.4 to 1.5 times slower than the naive
  kernel.
- **Accuracy:** the C++ kernel (float32) stays within 1e-5 of the numpy solver (float64) over 3000 steps. With rigid
  walls that holds apart from the room's mean pressure, where rounding errors add up.

## What went wrong, and what is missing

- **A flaw in the training data, found late.** In 26 % of the simulated RIRs a loud reflection was taken for
  the direct sound. It surfaced when the rooms were simulated again at 48 kHz. The direct sound now comes from the
  geometry; both networks were trained again and everything was measured again. The comparison with WPE hardly
  moved ([details](docs/1-solver.md#corrections)).
- **Three claims corrected.** The solver's walls were called rigid, but they are pressure-release walls
  ([details](docs/1-solver.md#corrections)). A first accuracy table for the C++ kernel rested on single runs, and
  the tests on Linux contradicted it ([details](docs/5-kernels.md)). The C++ speed-up was first summarised as 29 to
  590 times; at 128 x 128 it is only 17.
- **Not recorded:** the result of the CUDA kernels' correctness tests on the GPU. Their timings stand without that check.
- **Not done:** ViSQOL, training with several seeds, training on measured
  rooms, and a surrogate on a coarser grid.

## Limits

- **The rooms are simulated in 2D**, rectangular and without furniture, with a uniform damping instead of walls that
  absorb by frequency.
- **At 16 kHz the solver is valid up to 1.1 kHz** (`fs / (10 sqrt 2)`), at 48 kHz up to 3.4 kHz. Speech reaches 8 kHz. For
  full-band speech, the band above the limit is a direct impulse and decaying noise: a modelling choice, not a
  simulation ([2.3](docs/2-dereverberation.md#23-full-band-through-a-hybrid-rir)).
- The solver itself has not been compared with a measured room. Measured impulse responses only test the speech
  networks.
- 20 simulated test rooms and 4 test speakers, one of them female. The surrogate and the placement task use
  64 x 64 grids, rooms of 1.9 m.
- One training run per reported model. How much the results vary with the seed was not measured.

## Run it

```bash
pip install -e ".[dev]"       # extras: ml (PyTorch), plot (figures), rl (milestone 4), kernels (C++)
pytest                        # tests that need PyTorch, a GPU or the compiled kernel are skipped without them
python scripts/rt60_demo.py   # the solver against a target reverberation time
```

The reports in `docs/` list the commands behind every number. Per-item results are in `results/`. Trained weights
are not in the repository.

The 130 tests check physics and mathematics rather than only that the code runs: arrival times against the speed of sound,
stability, reciprocity, constant energy without damping and the right decay with it, mirror sources at walls, the
hybrid impulse responses against a known one, causality of the network and of online WPE, the conservation laws of the corrected
rollouts, and the C++ kernel against the numpy solver. GitHub Actions runs them on Linux and Windows; the two CUDA
tests need a GPU.

## Layout

```text
src/awm/       fdtd, rooms                       solver, random rooms and their impulse responses
               audio, metrics, speech            SI-SDR, STOI, RT60, C50; LibriSpeech and the reverberant dataset
               hybrid, measured                  full-band impulse responses; AIR and MIT IR Survey
               dereverb, models, crn_numpy       classical baselines; the mask network in PyTorch and in numpy
               worlds, surrogate                 rooms with obstacles; the neural surrogate and its corrections
               placement, rl                     the absorber task; PPO
               kernels, process                  Python side of the compiled kernels; Windows power throttling
kernels/       the solver in C++ (OpenMP) and CUDA, pybind11 modules, CMake
scripts/       data, training, evaluation, benchmarks and figures
docs/          one report per milestone: method, commands, results, failures, limits
notebooks/     Colab notebooks: CUDA build and benchmark; training of the dereverberation networks
tests/         unit tests (run on every push by .github/workflows/tests.yml)
results/       results behind the tables (JSON), figures (SVG)
PLAN.md        milestones with acceptance criteria
```

| Report | Content |
|---|---|
| [1 Solver](docs/1-solver.md) | the solver, its check against a target reverberation time, limits, corrections |
| [2 Dereverberation](docs/2-dereverberation.md) | baselines, mask network, hybrid impulse responses, measured rooms, online WPE |
| [3 Surrogate](docs/3-surrogate.md) | one-step model, rollouts, balance laws, larger steps, speed |
| [4 Placement](docs/4-placement.md) | absorber placement with PPO on the solver and on the surrogate |
| [5 Kernels](docs/5-kernels.md) | C++ and CUDA, accuracy, memory bandwidth, the 48 kHz run |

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
