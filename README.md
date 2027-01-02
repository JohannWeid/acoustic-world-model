# Acoustic World Model

[![tests](https://github.com/JohannWeid/acoustic-world-model/actions/workflows/tests.yml/badge.svg)](https://github.com/JohannWeid/acoustic-world-model/actions/workflows/tests.yml)

A 2D solver for the acoustic wave equation, and learned models coupled to it: a speech dereverberation network
trained on simulated rooms, a neural surrogate of the solver used as a world model, reinforcement learning on that
surrogate, and fast C++ and CUDA kernels for the solver. The solver ties the parts together. It produces room impulse
responses (RIRs) with a known reverberation time for the speech network, it is the ground truth for the surrogate, and
the surrogate was meant to be a cheap world for an agent to practise in.

This is a learning and research-practice project. Every learned model is measured next to a classical baseline on
rooms it has not seen, and the results are reported as they came out. **In short: no learned model here beats the best
classical method for its task; the best ones tie with it.** Under one restriction, no look ahead as in real time, learned models are ahead in two cases:

- **For one second**, the first of a recording and again the first after the speaker has changed position. There the speech network beats the causal version of the classical method, even when that is set for this one second.
  After that the classical filter is ahead, and it gets better still when the network guides it. A second, stronger design (online SpatialNet, trained here in the same way) also leads in the first second after a change of position, but in the first one of a recording only in simulated rooms, not in measured ones.
- **While the speaker keeps moving, but only with the stronger network.** The filters then lose about half of their gain or more. In real recordings of a moving loudspeaker SpatialNet is at least 0.85 ± 0.27 dB ahead of each of six filters, some of them made for moving speakers, and the small network is not clearly ahead (0.25 ± 0.29 dB).
  SpatialNet needs 56 times the computing time of the small network and does not run in real time on a laptop CPU.

## Results

| Question | Answer | Report |
|---|---|---|
| Does a network trained on simulated rooms remove reverberation better than a classical method? | **No.** On 20 held-out simulated rooms it gains 2.12 dB SI-SDR (mean of four trainings), the classical method WPE 2.46 dB. On 139 measured places (MIT IR Survey) it is 1.05 against 2.62 dB. | [2](docs/2-dereverberation.md) |
| Can a neural surrogate replace the solver? | **Not here.** Its one-step error is 0.23 % of the field, but run on its own output it diverges. With two of the solver's balance laws built in it stays stable, and is 50 times slower than the solver. | [3](docs/3-surrogate.md) |
| Does reinforcement learning on the surrogate carry over to the solver? | **Yes, but there was little to learn.** The policy scores the same as one trained on the solver, 95 % of the best placement. So does a one-line rule: use a corner. That rule holds for this 2D model, it is no advice for real rooms ([why](docs/4-placement.md)). | [4](docs/4-placement.md) |
| How fast can the solver be? | **17 to 590 times faster than numpy** in C++ on a laptop CPU, depending on the grid size, and on a 4096 x 4096 grid 22 times faster again on a Tesla T4. | [5](docs/5-kernels.md) |
| And in real time, where the classical method may not look ahead either? | **Only at the start.** In the first second the network gains 2.03 dB in 40 simulated rooms and online WPE nothing (-0.02 dB). In the third the filter is ahead, in the tenth it is 2.26 against 3.62 dB, and on the MIT places 1.01 against 2.91 dB. The lead of the first second also holds over filters set for the first seconds, that of the second one does not. | [2.5](docs/2-dereverberation.md#25-the-causal-opponent-online-wpe), [2.6](docs/2-dereverberation.md#26-the-network-helps-the-filter), [2.13](docs/2-dereverberation.md#213-were-the-filters-at-their-best), [2.15](docs/2-dereverberation.md#215-the-first-seconds-against-filters-set-for-them) |
| Can the network help the filter over its slow start? | **Not over the first second, but afterwards.** Even if its settings are chosen for the first seconds, a filter guided by the network is at least 0.45 dB (simulated) and 0.40 dB (MIT) behind the network alone in the first one. In the second one it can be ahead, by 0.39 and 0.58 dB. Set for the whole recording it is the best of all from the third second on, by 0.2 to 0.6 dB. | [2.6](docs/2-dereverberation.md#26-the-network-helps-the-filter), [2.13](docs/2-dereverberation.md#213-were-the-filters-at-their-best), [2.15](docs/2-dereverberation.md#215-the-first-seconds-against-filters-set-for-them) |
| Does the network learn the room if it is trained on long recordings? | **No.** Trained on 21 s with its memory kept, it is 0.01 dB better in the seconds 11 to 20 than the same network whose memory was reset every 3 s, and 0.05 dB on MIT. Online WPE stays 1.33 and 2.06 dB ahead. | [2.7](docs/2-dereverberation.md#27-training-on-long-recordings) |
| Does the network lead again when the speaker changes position? | **Yes, for one second.** In the first second after a jump to another position it is 1.92 dB ahead of online WPE in 40 simulated rooms and 1.62 dB in six measured ones (ACE), and at least 0.86 and 0.66 dB ahead of guided filters set for these seconds. In the second one the better of them is level. Going back to the network for 2 s and restarting the guided filter gains only 0.34 and 0.22 dB over ten seconds, in the measured rooms more than half of it through the restart. | [2.8](docs/2-dereverberation.md#28-the-speaker-changes-position), [2.9](docs/2-dereverberation.md#29-the-change-of-position-in-measured-rooms), [2.13](docs/2-dereverberation.md#213-were-the-filters-at-their-best), [2.15](docs/2-dereverberation.md#215-the-first-seconds-against-filters-set-for-them) |
| And when the speaker walks? | **Not clearly with the small network.** It is ahead of filters with constant forgetting only, and not in all data. Movement costs the filters about half of their gain or more and the network hardly anything. In recordings of a loudspeaker that moves through 13 rooms at 0.25 to 0.5 m/s (RealMAN) the network is 0.83 dB ahead of online WPE and 0.42 dB of the guided filter. Over a guided filter made for moving speakers (Kalman) the lead is 0.25 ± 0.29 dB, which is open. In 40 simulated rooms it is 0.8 to 1 dB ahead of both from 0.3 m/s on. In seven measured rooms (TAU-SRIR) it is not: at 0.3 m/s the guided filter leads by 0.42 dB, at 1 m/s nobody is clearly ahead. If nobody moves, the filters are ahead by 0.8 to 1.7 dB. | [2.10](docs/2-dereverberation.md#210-the-speaker-walks), [2.11](docs/2-dereverberation.md#211-the-walking-speaker-in-measured-rooms), [2.12](docs/2-dereverberation.md#212-real-recordings-of-a-moving-loudspeaker), [2.13](docs/2-dereverberation.md#213-were-the-filters-at-their-best), [2.14](docs/2-dereverberation.md#214-filters-made-for-moving-speakers) |
| Can a stronger network lead while the speaker moves? | **Yes.** Online SpatialNet is ahead of six filters, guided by it, guided by the network here or not guided at all, by at least 0.85 ± 0.27 dB in the brisk recordings of RealMAN and by at least 1.08 ± 0.29 (1 m/s) and 0.65 ± 0.34 dB (0.3 m/s) in the seven rooms of TAU-SRIR. At 0.1 m/s it is open, and if nobody moves, the best filter is ahead by 0.5 to 0.9 dB. | [2.18](docs/2-dereverberation.md#218-the-stronger-network-with-moving-speakers) |
| Is the lead of one second true of other networks as well? | **Half of it.** Online SpatialNet, trained on simulated rooms like the network here and 1.3 dB better on new ones, also leads in the first second after a change of position, by at least 1.52 dB (simulated) and 0.60 dB (ACE, after a correction of 0.09 dB). At the start of a recording it leads for two seconds in simulated rooms, but on the MIT places it gains nothing in the first second (-0.02 dB, the network here 0.81 dB): it makes recordings worse that are nearly dry. So the lead at the start belongs to this design, not to networks. Three published networks made against noise first remove too little reverberation to be compared. | [2.16](docs/2-dereverberation.md#216-networks-that-others-trained-and-published), [2.17](docs/2-dereverberation.md#217-a-stronger-network) |
| Does a solver with three times the bandwidth change the first answer? | **No.** With rooms simulated at 48 kHz, valid up to 3.4 kHz instead of 1.1 kHz, WPE stays ahead by about the same margin. | [5.4](docs/5-kernels.md#54-the-solver-at-48-khz-valid-up-to-34-khz) |

### Speech dereverberation

![SI-SDR gain of the mask network, online WPE and a filter guided by the network in each of the first ten seconds, on 40 simulated rooms and on MIT](results/time_course_2_13.svg)

Gain in SI-SDR (scale-invariant signal-to-distortion ratio), means over rooms with 95 % intervals. WPE (weighted
prediction error) estimates its filter blindly from the recording; online WPE does so frame by frame, from the past only.
The network is a causal convolutional recurrent network of about 1 M parameters that estimates a mask on the STFT, trained
on 160 simulated rooms and LibriSpeech. The rooms and speakers of the test are not in the training set. DNN-WPE
(dashed) is the same filter guided by the network's output. The network's curves are means over four trainings.

- **WPE keeps its gain on measured rooms, the network only part of it.** On the MIT set the network keeps about
  half, and in the full band makes 27 to 43 of 300 items worse than the input, depending on the training (WPE: 15), mostly ones
  that were nearly dry already.
- **One exception:** in the full band the network is level with WPE on AIR. That is four rooms, too few to
  rely on.
- **What the network does better:** on simulated rooms it fails less often (full band: 5 to 10 against 28 of 300 items worse
  than the input) and never badly (at most 2.1 dB worse, WPE 7.8 dB). In the solver's band it was about 12 times faster
  on the same CPU, in the full band about 5 times.
- **It needs no time to adapt, but the filter needs little.** In the first second the network is 2.05 ± 0.35 dB ahead of online
  WPE and 0.90 ± 0.13 dB of the guided filter. Guided filters whose settings were chosen for the first seconds are at least 0.45 ± 0.12 dB behind there (MIT: 0.40 ± 0.19 dB). In the second one
  the better of them is 0.39 ± 0.15 dB ahead (MIT: 0.58 ± 0.20 dB, [figure](results/first_seconds_2_15.svg)). In the tenth
  online WPE is ahead by 1.36 ± 0.26 dB on the simulated rooms and by 1.90 ± 0.30 dB on the MIT places. The network does not get better
  over those 10 s, and training it on recordings of 21 s does not change that.
- **After a change of position the filter has to start over, the network does not.** On 40 new simulated rooms the network is ahead of online WPE again by
  1.92 ± 0.59 dB in the first second after the change, on six measured rooms (ACE) by 1.62 ± 0.46 dB ([figure](results/first_seconds_2_15.svg)). Over guided filters set for these seconds it is at least 0.86 ± 0.43 and 0.66 ± 0.31 dB, and in the second one
  there is no lead that could be shown. One finding of the
  simulation did not hold there: whether the old state of the filter is better than an empty one. In the measured rooms it is worse.
- **In the simulation a walking speaker is too fast for the filters.** On 40 further simulated rooms online WPE gains 3.25 ± 0.50 dB if the speaker stands still, 1.44 ± 0.45 dB at 0.1 m/s and
  1.15 ± 0.39 dB at 1 m/s, the network 1.9 dB at every speed. The network is ahead of both filters from 0.3 m/s on.
- **In measured rooms the filters keep up better.** In seven rooms (TAU-SRIR) the network leads online WPE by 0.32 ± 0.34 dB and the guided filter by 0.16 ± 0.33 dB at 1 m/s, which is open. At 0.3 m/s the guided filter is
  ahead by 0.42 ± 0.27 dB, at 0.1 m/s both filters are ([figure](results/walking_2_13.svg)).
- **In real recordings the network is ahead of filters with constant forgetting.** In 149 recordings of a loudspeaker moving at 0.25 to 0.5 m/s it leads online WPE by 0.83 ± 0.32 dB (12 of 13 rooms) and the guided filter by 0.42 ± 0.25 dB
  (10 of 13). In 150 recordings where the loudspeaker stands, the filters are ahead by 0.85 ± 0.46 and 0.86 ± 0.54 dB. It is a loudspeaker pushed through the room, not a walking person, and the
  target had to be estimated ([how well that works](docs/2-dereverberation.md#212-real-recordings-of-a-moving-loudspeaker)).
- **Over filters made for moving speakers it has no clear lead.** With Kalman filters in the same recordings the network is 0.89 ± 0.32 dB ahead if the filter runs without a network, and 0.25 ± 0.29 dB if the network guides it: open. When the loudspeaker stands, the guided
  Kalman filter is ahead by 1.27 ± 0.43 dB ([figure](results/tracking_2_14.svg), [details](docs/2-dereverberation.md#214-filters-made-for-moving-speakers)). The filters had their settings chosen for each speed, which a device would not know.
- **A stronger network does not keep the start of every recording.** Online SpatialNet gains 3.57 ± 0.31 dB over ten seconds in 40 new simulated rooms, the network here 2.25 ± 0.23 dB, with 56 times the computing time on a CPU. On the MIT places it is behind in the first second (0.83 ± 0.22 dB) and ahead by 0.42 ± 0.16 dB from the third on,
  and a filter that it guides is 1.62 ± 0.20 dB ahead of it there ([figure](results/stronger_2_17.svg), [details](docs/2-dereverberation.md#217-a-stronger-network)).
- **It does lead while the speaker moves.** In the 149 brisk recordings of RealMAN it is ahead of each of six filters in all 13 rooms, by 0.85 ± 0.27 to 1.48 ± 0.32 dB, and of the network here by 0.60 ± 0.15 dB. In the seven rooms of TAU-SRIR it is ahead at 0.3 and 1 m/s. Movement costs it 0.43 ± 0.12 dB, the best filter for a
  standing speaker 2.4 dB ([figure](results/moving_2_18.svg), [details](docs/2-dereverberation.md#218-the-stronger-network-with-moving-speakers)). It was trained with speakers who stand still.
- **The training seed hardly matters.** Over four trainings the network's gain has a standard deviation of 0.03 dB on the simulated
  rooms and 0.09 dB on MIT ([details](docs/2-dereverberation.md#four-trainings-instead-of-one)).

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

- **The classical filters were weaker than they could be, found late.** Up to step 2.12 online WPE and the guided filter put out each frame before they updated themselves, like the library `nara_wpe`. Updating first is just as
  causal. With that and new settings the network's leads shrink, by up to two thirds in real recordings, and its lead over a walking speaker's filters in the seven measured rooms is gone
  ([before and now](docs/2-dereverberation.md#213-were-the-filters-at-their-best)). Up to step 2.14 their settings were also chosen for a whole recording, not for its start. Settings for the first seconds took away the lead in the second one ([2.15](docs/2-dereverberation.md#215-the-first-seconds-against-filters-set-for-them)).
- **The main result for moving speakers did not hold for the small network.** Step 2.12 found the network 1.12 dB ahead of the guided filter in real recordings. Stronger filters left 0.42 dB of it (2.13), and against a filter made for moving speakers it is open
  ([2.14](docs/2-dereverberation.md#214-filters-made-for-moving-speakers)). The rule for this was written down before the filters were tuned. A stronger network does lead there ([2.18](docs/2-dereverberation.md#218-the-stronger-network-with-moving-speakers)).
- **Filters guided by a finished output can be at a disadvantage.** SpatialNet has no mask, so its filters were guided by its finished output. That can cost a filter up to 0.2 dB in measured rooms and real recordings, and in simulated rooms, where it was checked first, hardly anything. It showed in a rehearsal of 2.18. What the filters lose is now taken off the leads of
  2.17 and 2.18; no answer changed ([2.17](docs/2-dereverberation.md#217-a-stronger-network), [2.18](docs/2-dereverberation.md#218-the-stronger-network-with-moving-speakers)).
- **A flaw in the training data, found late.** In 26 % of the simulated RIRs a loud reflection was taken for
  the direct sound. It surfaced when the rooms were simulated again at 48 kHz. The direct sound now comes from the
  geometry; both networks were trained again and everything was measured again. The comparison with WPE hardly
  moved ([details](docs/1-solver.md#corrections)).
- **A level mistake in the comparison of 2.6.** The network's output has no meaningful level, because its training ignores it. The guided filters
  took the missing level for reverberation. It showed because one of the four trainings behaved differently. The levels are now matched and the
  test was repeated ([details](docs/2-dereverberation.md#26-the-network-helps-the-filter)).
- **Three claims corrected.** The solver's walls were called rigid, but they are pressure-release walls
  ([details](docs/1-solver.md#corrections)). A first accuracy table for the C++ kernel rested on single runs, and
  the tests on Linux contradicted it ([details](docs/5-kernels.md)). The C++ speed-up was first summarised as 29 to
  590 times; at 128 x 128 it is only 17.
- **Not done:** ViSQOL, training on measured rooms, recordings of a walking person (only of a moving loudspeaker), noise, training with moving speakers, and a surrogate on a coarser grid.

## Limits

- **The rooms are simulated in 2D**, rectangular and without furniture, with a uniform damping instead of walls that
  absorb by frequency.
- **At 16 kHz the solver is valid up to 1.1 kHz** (`fs / (10 sqrt 2)`), at 48 kHz up to 3.4 kHz. Speech reaches 8 kHz. For
  full-band speech, the band above the limit is a direct impulse and decaying noise: a modelling choice, not a
  simulation ([2.3](docs/2-dereverberation.md#23-full-band-through-a-hybrid-rir)).
- The solver itself has not been compared with a measured room. Measured impulse responses and real recordings only test the speech
  networks.
- 20 simulated test rooms and 4 test speakers, one of them female. The surrogate and the placement task use
  64 x 64 grids, rooms of 1.9 m.
- The speech networks were trained four times, the surrogate and the placement policies once. How much those vary with the seed was not
  measured.

## Run it

```bash
pip install -e ".[dev]"       # extras: ml (PyTorch), plot (figures), rl (milestone 4), kernels (C++), measured (step 2.11), published (step 2.16)
pytest                        # tests that need PyTorch, a GPU or the compiled kernel are skipped without them
python scripts/rt60_demo.py   # the solver against a target reverberation time
```

The reports in `docs/` list the commands behind every number. Per-item results are in `results/`. Trained weights
are not in the repository.

About 260 tests check physics and mathematics rather than only that the code runs: arrival times against the speed of sound,
stability, reciprocity, constant energy without damping and the right decay with it, mirror sources at walls, the
hybrid impulse responses against a known one, causality of the network and of online WPE, the conservation laws of the corrected
rollouts, and the C++ kernel against the numpy solver. GitHub Actions runs them on Linux and Windows; the two CUDA
tests need a GPU and passed on a Tesla T4 (`results/kernels_cuda_test.txt`).

## Layout

```text
src/awm/       fdtd, rooms                       solver, random rooms and their impulse responses
               audio, metrics, speech            SI-SDR, STOI, RT60, C50; LibriSpeech and the reverberant dataset
               hybrid, measured                  full-band impulse responses; AIR, MIT IR Survey and ACE
               walking, tau                      a walking speaker in simulated rooms; measured paths of the TAU-SRIR DB
               realman, reference                real recordings of RealMAN; the target estimated from the direct sound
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
| [2 Dereverberation](docs/2-dereverberation.md) | baselines, mask network, hybrid impulse responses, measured rooms, online WPE, moving speakers, real recordings |
| [3 Surrogate](docs/3-surrogate.md) | one-step model, rollouts, balance laws, larger steps, speed |
| [4 Placement](docs/4-placement.md) | absorber placement with PPO on the solver and on the surrogate |
| [5 Kernels](docs/5-kernels.md) | C++ and CUDA, accuracy, memory bandwidth, the 48 kHz run |

## Data

Nothing is stored in the repository; scripts fetch or generate it into `data/` (ignored by git).

| Data | Source | Licence | Script |
|---|---|---|---|
| Simulated RIRs | this solver | - | `scripts/generate_rirs.py` |
| LibriSpeech `dev-clean` (2703 utterances, 40 speakers, 16 kHz) | Panayotov et al. 2015, [openslr.org/12](https://www.openslr.org/12) | CC BY 4.0 | `scripts/fetch_librispeech.py` |
| LibriSpeech `train-clean-100` (251 speakers, 6.4 GB; only for the training of step 2.17) | Panayotov et al. 2015, [openslr.org/12](https://www.openslr.org/12) | CC BY 4.0 | `scripts/fetch_librispeech.py --subset train-clean-100` |
| AIR, Aachen Impulse Response database 1.4 (binaural RIRs, 48 kHz) | Jeub, Schaefer and Vary 2009, [RWTH Aachen IKS](https://www.iks.rwth-aachen.de/en/research/tools-downloads/databases/aachen-impulse-response-database) | MIT (licence file in the archive) | `scripts/fetch_measured_rirs.py` |
| MIT IR Survey (270 audio files of everyday places, 32 kHz) | Traer and McDermott 2016, [mcdermottlab.mit.edu](https://mcdermottlab.mit.edu/Reverb/IR_Survey.html) | none stated by the authors; mirrors list CC BY 4.0 | `scripts/fetch_measured_rirs.py` |
| ACE Challenge corpus, single-microphone part (14 RIRs in seven rooms, 48 kHz) | Eaton, Gaubitch, Moore and Naylor 2016, [Zenodo](https://zenodo.org/records/6257551) | CC BY 4.0 | `scripts/fetch_measured_rirs.py --only ace` |
| TAU-SRIR DB (impulse responses along paths in nine rooms, 24 kHz, 16.8 GB) | Politis, Adavanne and Virtanen, Audio Research Group at Tampere University, [Zenodo](https://zenodo.org/records/6408611), [paper](https://arxiv.org/abs/2006.01919) | experimental and non-commercial use only, with the copyright notice and credit; no audio made from it is in the repository | `scripts/fetch_tau_srir.py` |
| RealMAN (real recordings of a standing and a moving loudspeaker, Mandarin, 48 kHz; 0.7 GB of it) | Yang et al. 2024, [Hugging Face](https://huggingface.co/datasets/AISHELL/RealMAN), [paper](https://arxiv.org/abs/2406.19959) | CC BY 4.0 (stated in the [authors' repository](https://github.com/Audio-WestlakeU/RealMAN)) | `scripts/fetch_realman.py` |
| DPDFNet-8, weights (14.5 MB) | Rika et al. 2025, [Hugging Face](https://huggingface.co/Ceva-IP/DPDFNet), [paper](https://arxiv.org/abs/2512.16420) | Apache 2.0 | `scripts/fetch_published.py` |
| UL-UNAS and GTCRN, weights and one example each (2.6 MB) | Rong et al. 2025 and 2024, [UL-UNAS](https://github.com/Xiaobin-Rong/ul-unas), [GTCRN](https://github.com/Xiaobin-Rong/gtcrn) | MIT | `scripts/fetch_published.py` |
| Online SpatialNet, code (five files, 47 kB; step 2.17) | Quan and Li 2024, [GitHub](https://github.com/Audio-WestlakeU/NBSS), [paper](https://arxiv.org/abs/2403.07675) | MIT | `scripts/fetch_spatialnet.py` |

## License

MIT.
