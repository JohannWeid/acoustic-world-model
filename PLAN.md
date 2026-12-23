# Plan

Status marks: [x] done, [ ] open. Every milestone ends with a report in `docs/` that says what was
measured, including failures. Order when time is short: 1, 2, 3, 5, 4.

## Hardware and where things run

| Work | Where |
|---|---|
| Solver, tests, dataset generation, small trainings | Laptop CPU (i7-1355U, 8 GB RAM) |
| PyTorch trainings beyond a few minutes, CUDA kernels | A rented or free GPU: Google Colab, Kaggle, or a cloud GPU by the hour |

The laptop's GPU is most likely an Intel Iris Xe. It cannot run CUDA. (PyTorch can use Intel GPUs
through its `xpu` backend, but the postings ask for CUDA, so that is no substitute for milestone 5.)

## Milestone 1: solver [x]

- [x] 2D leapfrog solver, pressure-release walls (p = 0; called rigid until 3.0), uniform damping from a target RT60
- [x] Tests: arrival time, CFL stability, reciprocity, RT60 target, measured RT60 within 10 %
- [x] Valid bandwidth `fs / (10 sqrt 2)`, source and RIRs limited to it
- [x] Random room sampler, RIR generation script, SI-SDR, reverberation helpers

## Milestone 2: speech dereverberation (for the audio position)

**The bandwidth problem comes first.** At 16 kHz the solver is accurate up to about 1.1 kHz, speech
carries information up to 8 kHz. Two steps, in this order:

- [x] 2.1 **Band-limited pipeline.** Clean speech low-passed to the solver band, convolved with simulated
      RIRs. This proves the pipeline end to end but is not realistic speech.
      - [x] Dataset class: random utterance, random RIR and microphone of one split, 3 s crop, target =
        `early_target` (50 ms), on-the-fly, nothing stored. Utterances split by speaker as well.
      - [x] Speech: LibriSpeech `dev-clean` (CC BY 4.0), 2703 utterances, 40 speakers.
      - [x] Baselines: unprocessed input; WPE (`nara_wpe`, taps and delay chosen on validation rooms);
        spectral subtraction of the late reverberation with the true RT60 (Lebart et al. 2001).
      - [x] Metrics: SI-SDR, STOI (`pystoi`, plus a variant restricted to the bands below the solver band).
      - [ ] ViSQOL: not yet. Google's ViSQOL builds with Bazel and has no Windows package; try it on Linux
        (Colab) together with 2.2.
- [x] 2.2 **Model.** Mask estimation on the STFT magnitude, a small U-Net or convolutional recurrent
      network of about 1 M parameters, loss on SI-SDR or on the magnitude. Train on GPU (Colab) if it
      takes more than ten minutes on CPU.
  - [x] Causal CRN, 1.05 M parameters, SI-SDR loss, tests for STFT round trip, causality and training.
  - [x] Trained twice (20 x 2000 items): on the laptop CPU (70 min), then after the direct-sound fix (5.4)
        on a T4 (14 min).
  - [x] Test rooms: +2.06 dB SI-SDR, 0.45 +- 0.33 dB below WPE, 9 of 300 items worse than the input.
  - [ ] Seed variance of 2.2 and 2.3: three further trainings of each model, seeds 2 to 4, otherwise the
        settings of the reported runs (`scripts/train_seeds.py`, `notebooks/colab_seeds.ipynb`). Fixed before
        the results are known: the same test items as before (simulated rooms, AIR, MIT), all four seeds
        reported and none left out, per seed the difference to WPE, over the seeds mean and standard
        deviation. The mean of the four seeds then replaces the single run as the headline number.
  - [ ] Not done: a longer run.
- [x] 2.3 **Full band through a hybrid RIR.** The solver gives the low band, an exponentially decaying
      noise tail with the same RT60 gives the high band, joined at the valid bandwidth. This is a modelling
      choice, name it as one.
  - [x] `src/awm/hybrid.py`: direct impulse and noise tail above 1131 Hz, levels matched below the
        crossover; 6 tests; `scripts/check_hybrid.py` on all 800 RIRs.
  - [x] Baselines and a full-band CRN (0.95 M parameters, 257 bins) on the same test items; trained 9 h
        on the laptop CPU, then after the direct-sound fix 13 min on a T4.
  - [x] Test rooms: model +2.08 dB, WPE +2.46 dB; model 0.38 +- 0.32 dB behind WPE, behind below the
        crossover and ahead above it, where the RIR is synthetic.
  - [ ] Not done: a high band with frequency-dependent decay or early reflections.
- [x] 2.4 **Sim-to-real check.** Evaluate on measured RIRs (for example the MIT IR Survey, BUT ReverbDB or
      the ACE challenge set; check each licence). Report how much of the gain survives. A large drop is a
      result, not a failure of the project.
  - [x] AIR (MIT licence) and MIT IR Survey (no licence stated by the authors, mirrors say CC BY 4.0);
        BUT ReverbDB (8.7 GB) and ACE (CC BY-ND, registration) not used. RIRs kept by decay time
        0.2 to 1.0 s, a rule fixed before evaluating: 17 AIR RIRs in 4 rooms, 166 MIT places.
  - [x] No retraining or tuning. WPE keeps its gain (+2.2 to +2.6 dB); the learned models keep about half
        on MIT and more on AIR (solver band +1.52 / +0.98 dB, full band +2.24 / +1.14 dB on AIR / MIT). The 2.3 lead above the
        crossover does not survive. The model fails on nearly dry inputs, which MIT has many of.
  - [ ] Not done: ViSQOL (needed for the milestone 2 acceptance), training on clearer rooms or real RIRs.

- [x] 2.5 **The causal opponent.** Online WPE (recursive least squares) with the network's latency, settings chosen on
      the validation rooms, scored from a cold start and after 10 s of speech in the same room.
  - [x] Cold start: network 0.79 +- 0.33 dB ahead (full band, simulated), 0.93 +- 0.65 dB on AIR, 0.70 +- 0.23 dB on MIT.
  - [x] After 10 s: online WPE 1.10 +- 0.43 dB ahead (simulated), 2.00 +- 0.23 dB on MIT, open on AIR (0.57 +- 1.15 dB).
  - [x] The order changes early: level after 1 s of speech, online WPE ahead after 2 s (+0.42 +- 0.31 dB, simulated).

Acceptance: a table of SI-SDR, STOI and ViSQOL for unprocessed, classical and learned, on held-out
simulated rooms and on measured rooms, with the model's failure cases listed.

## Milestone 3: neural surrogate as world model (for the simulation position)

- [x] 3.0 **Obstacles in the solver.** A mask for rigid obstacles, so that rooms are not only rectangles
      (otherwise a network that learns the stencil is a toy). Tests: reflection from a wall, energy not
      created.
  - [x] Rigid cells left out of the Laplacian (staircase), optional rigid outer walls, `step` and
        a discrete `energy`. 9 tests: energy constant to 1e-9 over 3000 lossless steps, falling with
        damping at the expected rate, reflections match a mirror source (sign and amplitude), shadowing.
  - [x] Found on the way: the outer walls were called rigid but are pressure-release (p = 0). Docs
        corrected; behaviour kept, milestone 1 and 2 RIRs reproduce bit for bit.
- [x] 3.1 **One-step model.** Input the pressure at t and t-1, the damping and obstacle mask; output t+1.
      A small residual CNN. Compare with the solver.
  - [x] Random 64 x 64 worlds (rigid walls, obstacles, absorbing patches), fresh solver states per batch.
  - [x] 4-layer CNN, 20 k parameters, predicts the update beyond 2 p[n] - p[n-1]; 29 min on the laptop CPU.
  - [x] Test worlds, teacher-forced: update error 6 % (11 % next to boundaries), field error 0.23 % per
        step against 4.1 % for carrying on; 18 times slower than the numpy solver per step.
- [x] 3.2 **Rollouts.** Error against rollout length (1, 10, 100, 1000 steps), receiver traces compared
      with the solver, stability.
  - [x] 20 held-out worlds, 2000 steps next to the float64 solver (float32 solver as rounding floor);
        figure `results/rollout_3_2.svg`.
  - [x] Plain rollout diverges: median error passes 1 between steps 300 and 400, all 20 rollouts gain
        energy. Cause: the room's uniform mode (96 % of the error at step 300), not boundaries.
  - [x] Correction that keeps the solver's conserved quantity (no retraining): median error 0.44 at step
        1000, 19 of 20 worlds below 1; still under-damped (16 % of the energy left at step 2000 against
        3.1 %) and 5 of 20 rollouts end above their start energy.
  - [ ] Not done: training with the correction inside, or on rollouts (unrolled loss).
- [x] 3.3 **Hybrid.** Surrogate on a coarse grid or with a larger step, the solver as corrector every N
      steps. Speed against error.
  - [x] Cost first: a network call costs 2.3 to 3.7 ms per world on 64 x 64, a numpy solver step 0.05 ms
        (i7-1355U, mains). Break-even needs 50 to 75 solver steps per call.
  - [x] The solver's energy balance as a hard constraint on the one-step surrogate (no retraining): no
        rollout gains energy, 3.0 % left at step 2000 against 3.1 % for the solver; median error 0.36 at
        step 1000 (0 of 20 worlds above 1), 0.43 at step 2000 (3 above 1). Remaining error is phase.
  - [x] Found on the way: late in a rollout the field is mostly a uniform offset; a field that is only
        the solver's air mean has error 0.80 at step 1000 and 0.47 at 2000. Late errors are read against
        that, not against 1 (applies to 3.2 too).
  - [x] Jump surrogates (K = 4 and 20 steps per call, dilated CNN, 29.5 k parameters): 2.7 % and 24 %
        field error after one call; free rollouts diverge; an energy cap keeps them bounded at errors
        near 1. K = 20 is 3.5 times slower than the solver, the one-step surrogate 50 times.
  - [ ] Not done: the "solver corrects every N steps" hybrid (it needs the solver's state, so it cannot
        be faster than the solver alone), Parareal, a coarse-grid surrogate, GPU timings.

Acceptance: a plot of error against rollout length, the speed-up (measured, with hardware named), and
the cases where the surrogate drifts.
Met: `results/rollout_3_3.svg` and `results/speed_error_3_3.svg`; the speed-up is a slow-down (3.5 to
50 times on the laptop CPU), reported as such; drift cases in 3.2 and 3.3 of `docs/3-surrogate.md`.

## Milestone 4: RL on the surrogate

- [x] 4.1 Environment (`gymnasium`): a room with obstacles, an agent that places an absorbing patch; reward
      = reduction of RT60 or gain of the dereverberation score.
  - [x] One 8 x 8 patch (local RT60 50 ms) on one of 64 tiles; reward = dB less energy after 1000 steps;
        field from 24 bumps all over the room, unseen by the agent. A single known source was set aside:
        the tile under it is best in 17 of 20 fields.
  - [ ] Not done: the dereverberation score as reward, several patches, wall absorption.
- [x] 4.2 Baselines: random search and grid search with the same number of evaluations. RL must be compared
      with these, otherwise it shows nothing.
  - [x] 20 held-out rooms, scored on 4 fields other than the one searched: random 79.5 %, grid search
        (64 evaluations) 91.6 %, corner rule (none) 94.8 % of an optimistic oracle. Corners 1.07 dB,
        walls 0.97 dB, interior 0.83 dB.
- [x] 4.3 PPO (own small implementation or `stable-baselines3`), trained on the surrogate, checked on the true solver.
  - [x] Own PPO, fully convolutional policy (42 k parameters). On the solver: a fixed corner in every room
        after 640 episodes, 95.1 %. On the surrogate: the same tile after 1280 episodes, the same 95.1 %,
        slower to converge; 70 min of simulation against 0.5 min on the solver.
  - [x] Gap: the surrogate overestimates rewards by 12 % but ranks tiles with Spearman 0.91 (median,
        10 rooms); grid search on it equals grid search on the solver.

Acceptance: the policy's result on the true solver next to random/grid search, and the gap between
surrogate and solver.
Met: `results/placement_4.json` and `results/placement_4.svg`. RL matches the corner rule and does not
beat it; the surrogate is not cheaper than the solver here, which the report states.

## Milestone 5: fast kernels (for the simulation position)

- [x] 5.1 C++ stencil in float32 with OpenMP, Python binding (pybind11), results equal to the numpy solver
      within 1e-5 relative. CMake, builds on Windows (MSVC) and Linux, CI on CPU.
  - [x] Plain kernel (RIR solver) and general kernel (obstacles, rigid walls, damping maps); 114 tests,
        CI on Windows and Linux. Within 1e-5 over 3000 steps with pressure-release walls (1.5 to 1.8e-6 in
        20 runs). With rigid walls the room's mean pressure is undamped and its rounding error depends on
        the last bits of the inputs (4e-6 to 7e-5); without it within 2e-6. The form a p - b p[n-1] + c L p
        with float32 coefficients was off by up to 1e-2 with rigid walls; p + D - d D + c L p fixes it.
- [ ] 5.2 CUDA kernel, first naive, then with shared memory tiling. Correctness against 5.1.
  - [x] Written (`kernels/fdtd_cuda.cu`), tests in `tests/test_kernels.py`, Colab notebook.
  - [x] Built and timed on a Tesla T4 (Colab). The tiled version is 1.4 to 1.5 times slower than the naive.
  - [ ] Result of the correctness tests on the GPU (not recorded in the first run; `notebooks/colab_seeds.ipynb`
        runs them again and saves the output).
- [x] 5.3 Benchmark on a named GPU: time per step against grid size, effective memory bandwidth against the
      GPU's peak, and the speed-up over numpy and over a PyTorch implementation.
  - [x] CPU half on the laptop: 17 to 590 times faster than numpy; beyond the 12 MB L3 cache bound by the
        single memory channel (14 GB/s, triad 16 GB/s, spec 25.6 GB/s).
  - [x] GPU half on a Tesla T4: 243 to 251 GB/s on large grids (spec 320 GB/s), 10 to 11 times faster than
        PyTorch on the same GPU, 480 to 740 times faster than numpy on Colab's CPU (1024 to 4096).
- [x] 5.4 Use the fast solver for a 48 kHz run (valid bandwidth about 3.4 kHz), which removes part of the
      milestone 2 limit. State the cost: about 27 times more work than at 16 kHz.
  - [x] 20 test rooms, 0.86 s per room (numpy at 16 kHz: 1.98 s). WPE stays ahead of the model.
  - [x] Milestone 2 took a later reflection for the direct sound in 26 % of the RIRs. Now aligned by the
        geometric arrival time; 2.1 and the WPE settings of 2.3 measured again.
  - [x] 2.2 and 2.3 trained again (`notebooks/colab_train.ipynb`), 2.2 to 2.4 and 5.4 measured again: WPE stays
        ahead by about the same margin.

Acceptance: a bandwidth-against-grid-size plot and a correctness test that runs in CI.

## Milestone 6: write-up

- [x] README with the results of all milestones, the limits, and what did not work; the full reports, one per
      milestone, are in `docs/`.
- [ ] Link it from the CV.
