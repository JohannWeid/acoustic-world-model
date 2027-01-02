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
  - [x] Seed variance of 2.2 and 2.3: three further trainings of each model, seeds 2 to 4, otherwise the
        settings of the reported runs (`scripts/train_seeds.py`, `notebooks/colab_seeds.ipynb`). Fixed before
        the results are known: the same test items as before (simulated rooms, AIR, MIT), all four seeds
        reported and none left out, per seed the difference to WPE, over the seeds mean and standard
        deviation. The mean of the four seeds then replaces the single run as the headline number.
  - [x] Result: gain over the input, mean of four seeds (standard deviation over seeds): full band +2.12 (0.03) dB simulated,
        +2.15 (0.07) AIR, +1.05 (0.09) MIT; solver band +2.03 (0.07), +1.53 (0.10), +0.92 (0.10). No conclusion changes.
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

- [x] 2.6 **The network helps the filter.** 2.5 compares a network with a filter that gets no help. The published way out of the
      slow start is a filter that uses the network's estimate. If it closes the gap, handing over from one to the other has no
      point. Fixed before any test room is scored:
  - [x] Methods, all causal with one STFT window (32 ms) of latency: the mask network; online WPE; DNN-WPE (Kinoshita et al. 2017:
        the network's output power weights the same filter); online FCP (Wang et al. 2021: the filter predicts the late
        reverberation from the network's output instead of the reverberant past). No new training.
  - [x] Items: 10 s of running speech of one speaker in one room, every method starting from nothing at 0 s. SI-SDR gain over
        the input in ten windows of 1 s. Windows whose target is more than 20 dB below the item's mean power are left out, for
        all methods alike. Means over rooms, paired differences, 95 % intervals over rooms.
  - [x] Settings on the validation rooms only, one per method for the whole 10 s, chosen by the mean gain over the ten windows.
        Plain online WPE is searched again by the same criterion, so that no method has an advantage.
        Chosen before the test, on 40 validation items with seed 1 (`results/assisted_filter_val_*.json`), all with 40 taps, delay 6 and
        forgetting 0.9999: online WPE 5 power frames, regularisation 100; DNN-WPE 3 frames, 1000, floor 0.01; online FCP 8 frames, 3.
        Best fixed switching time: 2 s.
  - [x] Correction after the first test run (23.12.2026): one of the four seeds behaved differently in the first second. Cause: the networks
        were trained with SI-SDR, which ignores the level, so their outputs are too quiet by a factor of 1.1 to 1.5, and the helped
        filters took the missing level for reverberation. Now each output is brought to the target's level with one factor per network from the
        validation rooms, the settings of the two helped filters are searched again there, and the test is repeated. The rules stay. The first
        run is kept (`results/time_course_2_6_*_unmatched.json`). New settings: DNN-WPE as before; online FCP 8 power frames,
        regularisation 3, network output scaled by 0.3 (`results/assisted_filter_val_{level,share}.json`).
  - [x] Test: 300 items each on the simulated rooms, AIR and MIT, all four seeds of 2.3, mean and spread over the seeds.
  - [x] Decision. *The gap is closed* if an assisted filter is in no window more than 0.2 dB below the better of network and online
        WPE (means over seeds, on the simulated rooms and on MIT; AIR has 4 rooms and is only reported). *A hand-over is worth
        building* only if an oracle that picks the better output in every window is on average at least 0.3 dB above the best fixed
        switching time, which is itself chosen on the validation rooms.
  - [x] Result: the gap is not closed. DNN-WPE, the better helped filter, is 1.22 dB (simulated) and 1.11 dB (MIT) behind the network in the first
        second, 0.43 and 0.27 dB in the second. From the third second on it is the best method on both sets. Oracle minus fixed switch:
        0.57 dB simulated, 0.24 dB MIT, so a cleverer hand-over is not worth building. Not planned, to be tested on new rooms: network for 2 s,
        then DNN-WPE.

- [x] 2.7 **Does the network learn the room if training shows it long recordings?** So far it was trained on items of 3 s and gains nothing
      from what it heard before (2.5, 2.6). That can be the training and not the network: Quan and Li (2024, arXiv 2403.07675) found for
      networks with six microphones that they keep improving with time once they are fine-tuned on long signals. Fixed before any training:
  - [x] Two ways to train on the same recordings, 21 s of running speech of one speaker in one room. *Long*: the network runs through the
        whole recording. *Control*: its state is reset every 3 s, so every piece is an input of its own as in 2.3. The loss is the same,
        the SI-SDR of each 3 s piece. So the two differ in nothing but what the network can remember.
  - [x] Both start from one common network per seed, trained for 8 epochs in the way of the control (short training first, long training after it, as
        in the paper), then 12 epochs each. One epoch is 1000 recordings in batches of 4. Together 117 h of audio per network, 3.5 times 2.3,
        so the control also shows what more training alone does. Network, rooms and speakers as in 2.3, seeds 1 to 4.
  - [x] The epoch is chosen on 60 validation recordings that the network runs through in one go, for both ways alike.
  - [x] Test on 20 s, windows of 1 s, methods and settings of 2.6: 40 new simulated rooms that nothing was ever scored on
        (`generate_rirs.py --n-rooms 400 --seed 1 --only-split test`, own noise above the solver band) and MIT. The 20 old rooms and AIR are reported.
        Added while the trainings were still running: 300 recordings per set as in 2.6, `scripts/eval_long.py`. The helped filters are not
        scored on 20 s, the decision does not need them.
        - [x] The 20 old rooms and AIR (25.12.2026, `results/long_2_7_{old,air}.json`): long minus control +0.01 +- 0.01 and +0.06 +- 0.05 dB;
              long minus online WPE -0.90 +- 0.39 and -0.51 +- 1.22 dB, so on the four AIR rooms it stays open which one is ahead.
  - [x] Decision on the mean of the seconds 11 to 20, networks averaged over the seeds, paired over rooms, on the new rooms and on MIT.
        *The network uses the past* if long minus control is at least 0.2 dB and its interval is above 0.
        *The lead of the filter was a matter of the training length* if the long network is less than 0.2 dB behind online WPE. Then
        2.5 and 2.6 say so. If the two sets disagree, each is reported on its own and no general claim is made.
        Result (24.12.2026, `results/long_2_7_{new,mit}.json`): twice no, on both sets. Long minus control +0.01 +- 0.00 dB on the new rooms and
        +0.05 +- 0.02 dB on MIT; long minus online WPE -1.33 +- 0.33 and -2.06 +- 0.23 dB.
  - [x] With the networks of 2.3 on the same new rooms, 10 s as in 2.6: the unplanned finding of 2.6. *Confirmed* if the network for 2 s, then DNN-WPE is
        better than the network for 2 s, then online WPE, with the interval of the paired difference above 0.
        Result (24.12.2026, 600 items, `results/time_course_2_7_handover.json`): confirmed, +0.18 +- 0.10 dB, smaller than the +0.30 dB of the first look.

- [x] 2.8 **Does the network lead again when the speaker changes position?** After a change the filter holds the reverberation of the old position,
      a wrong state instead of an empty one. If the network leads again after every change, it is of use during the whole recording and not only at
      its start. That filters lose quality at a change of position is known (Dietzen et al., arXiv 1906.07512; Xiang et al., arXiv 1802.08997; both with several
      microphones and without a network). I found no comparison with a network. No new training. Fixed on 25.12.2026, before any method was scored on
      a change of position:
  - [x] Recordings of 20 s: one speaker, one room, one microphone. The speaker talks from position A for 10 s and from position B after that. The jump takes
        10 ms, the reverberation of A dies away naturally, and the level changes as the two positions give it. The solver is reciprocal (tested
        below), so the one source and four microphones of a simulated room serve as one microphone and four positions of the speaker. A and B are at least 0.5 m
        apart, because above 1.1 kHz the hybrid RIRs have independent noise at each position, which is wrong for small steps.
  - [x] The same speech in three ways, seconds counted from the change. *Moved*: A, then B, every method keeps its state. *Stayed*: B from the start, so the filter has
        had 10 s to learn B. *Restarted*: as moved, but the state of the filter is emptied at the change.
  - [x] Methods: the four networks of 2.3, online WPE and DNN-WPE. The forgetting factor of 0.9999 remembers about 80 s and was chosen for speakers who stay. So that
        the filters have no handicap, it is chosen again on the 20 validation rooms: 0.9999, 0.9995, 0.999, 0.998, 0.995 or 0.99, for online WPE with 20 or 40 taps and
        regularisation 30 or 100, for DNN-WPE with 40 taps and regularisation 100 or 1000, by the mean gain over all 20 s of *moved*. Online WPE with the setting
        of 2.6 is reported as well, and what the new setting costs in *stayed*.
        Chosen before the test, on 40 validation recordings with seed 1 (`results/position_change_2_8_settings.json`): 0.995 for both, the rest as in 2.6. After the
        network DNN-WPE restarts at the change (+0.43 dB against +0.27 dB with the old state, `results/position_change_2_8_val.json`).
  - [x] Test: 300 recordings in 40 new rooms that nothing was scored on (`generate_rirs.py --n-rooms 400 --seed 2 --only-split test`). AIR has several positions per
        room but only 4 rooms: 100 recordings, reported, no decision. MIT has one position per place and cannot be used. So the decision holds for
        simulated rooms only.
  - [x] Decision, networks averaged over the seeds, paired over rooms, on the 40 new rooms, 95 % intervals over rooms:
        1. *The network leads again* if in the first two seconds after the change it is on average at least 0.2 dB above online WPE with its state kept (new setting), with
           the interval above 0. Also reported: the second in which the filter overtakes, next to the one after a cold start.
        2. *A wrong state is worse than an empty one* if online WPE with its state kept is in these two seconds at least 0.2 dB below the restarted one, with the interval
           below 0. *It is better* if it is at least 0.2 dB above, with the interval above 0. Otherwise there is no difference that matters.
        3. *Going back to the network is worth building* if the network for 2 s after the change, then DNN-WPE, is over the 10 s after the change on average at least 0.2 dB
           above DNN-WPE with its state kept, with the interval above 0. Whether DNN-WPE then goes on with the old state or restarts at the change is chosen on the
           validation rooms. The moment of the change is given, so this is the upper limit for a device that has to detect it.
        Result (25.12.2026, `results/position_change_2_8_{test,air}.json`): 1. yes, +1.87 +- 0.53 dB. 2. better, +0.74 +- 0.29 dB. 3. yes, +0.58 +- 0.20 dB, of which
        the restart alone gives 0.33 dB (this comparison was added before the test, outside the rules). AIR, reported: +1.74 +- 1.06, -0.14 +- 0.90, +0.60 +- 0.15 dB.
  - [x] Tests: with A equal to B the recording is the one of 2.6; once the reverberation of A is gone, moved and stayed are identical; the solver is reciprocal.
  - [ ] Not part of this step: walking, steps below 0.5 m, detecting the change, noise. Measured sets with more positions per room: ACE is step 2.9; BUT ReverbDB
        (9 rooms, 8.7 GB) is open.
- [x] 2.9 **Is 2.8 true in measured rooms?** On AIR it was only reported, four rooms are few. The single-microphone part of the ACE Challenge corpus has seven more,
      each with two positions of the microphone, 1.0 to 1.8 m apart, and a fixed loudspeaker. By reciprocity this is a speaker who moves, except that the loudspeaker is directional.
      Fixed on 25.12.2026 before anything was scored on ACE; questions, margins and settings are those of 2.8:
  - [x] Rooms: decay time of 0.2 to 1.0 s in 300 to 900 Hz, as for AIR and MIT in 2.4. That leaves six rooms with 12 impulse responses; Lecture Room 2 (1.6 s) is out.
  - [x] 150 recordings of 20 s with the change after 10 s, the four networks of 2.3, all filter settings from 2.8 (nothing is chosen again), DNN-WPE restarts after the network.
  - [x] The three rules of 2.8, each at least 0.2 dB with a 95 % interval over the six rooms that does not contain 0. With so few rooms 1.96 standard errors are too narrow, so the interval uses the t
        distribution (2.57 for six rooms). *Confirmed* if ACE alone meets the rule; *contradicted* if the interval lies on the other side of 0; otherwise *open*.
        Result (25.12.2026, `results/position_change_2_9_ace.json`): 1. confirmed, +1.64 +- 0.38 dB. 2. contradicted, -0.22 +- 0.19 dB: in measured rooms the old state is worse than an empty one.
        3. confirmed, +0.68 +- 0.12 dB, of which the restart alone gives 0.49 dB.
  - [x] Also reported: AIR and ACE together (10 rooms), as a second look only, because AIR was already known. The AIR intervals of 2.8 are corrected to the t distribution (3.18 for four rooms).
        Ten rooms: +1.68 +- 0.34, -0.19 +- 0.25 and +0.65 +- 0.08 dB (`results/position_change_2_9_pooled.json`).
- [x] 2.10 **Who is ahead when the speaker walks?** After a jump the filter needs two to six seconds to learn the new position (2.8, 2.9). Someone who walks gives it no such time,
      so it could stay behind for good. That adaptive filters struggle with moving speakers is known (Xiang et al., arXiv 1802.08997; Li et al., arXiv 1812.08471; both with several
      microphones). I found no comparison with a network, and none that varies the speed. No new training. Fixed on 25.12.2026, before any method was scored on a walking speaker:
  - [x] Recordings of 20 s, one speaker, one microphone. The speaker goes back and forth on a straight path of 2 m for the whole recording, at 0 (stands still), 0.1, 0.3 or 1.0 m/s (normal walking pace
        indoors). The path is random, at least 0.5 m from the walls and the microphone, and so are the start on it and the direction. All four speeds have the same speech, room, path and start.
  - [x] Below 1.1 kHz: the solver. One run with the source at the place of the microphone gives, by reciprocity, the impulse responses of all grid cells next to the path (3 cm apart). Every sample of the speech is
        sent out from where the speaker is at that moment, by fading linearly between neighbouring cells. Tried on three rooms: cells 6 cm apart differ from 3 cm by an error 36 to 38 dB below the signal, so 3 cm is fine enough.
  - [x] Above 1.1 kHz the noise tail of 2.3 is independent at each position, which is wrong for small steps. New: every value of the noise arrives as a plane wave from a random one of 32 directions, so it moves with the speaker.
        Tried: the correlation between two positions follows that of a diffuse field in 2D (Bessel function J0). The tail starts at most 9 ms after the direct sound, so that no part of it comes before. Delays change as
        the speaker walks, so the Doppler shift is included.
  - [x] Scored are the seconds 11 to 20, SI-SDR gain over the input, when every filter has adapted as well as it can. Reported too: the seconds 1 and 2, and every speed over time.
  - [x] Methods: the four networks of 2.3, online WPE and DNN-WPE. So that the filters have no handicap, their settings are chosen for each speed separately, on 40 recordings in the 20 validation rooms with the
        first network: forgetting 0.9999, 0.999, 0.995, 0.99, 0.98 or 0.95 and 40, 20 or 10 taps, the rest as in 2.6. No device knows the speed, so this is the upper limit for the filters. If the best
        value is 0.95 or 10 taps, the grid is extended once.
  - [x] Test: 200 recordings in 40 new rooms (`--seed 3`) that nothing was scored on.
  - [x] Decision, networks averaged, paired over the 40 rooms, 95 % intervals:
        1. *At walking pace the network is the better choice* if at 1.0 m/s it is at least 0.2 dB above online WPE and at least 0.2 dB above DNN-WPE, both with the interval above 0.
        2. *From which speed on*: the lowest speed at which 1. holds and also holds at every higher one. Reported next to it: the speeds at which one of the filters is ahead by the same measure.
        3. *Walking harms the network* if its gain at 1.0 m/s is at least 0.2 dB below that at 0 m/s, with the interval below 0. It was trained with fixed positions only, so training with walking speakers would then be the next
           step.
  - [x] Check before the test, on the validation rooms: at 0 m/s a filter has to be ahead of the network, as in 2.7. Otherwise the new simulation is not comparable and has to be explained first.
  - [x] Tests: at 0 m/s the recording is that of a fixed impulse response; a walk is the same as a source that moves in the solver; the noise has the correlation of a diffuse field; a tone from a
        speaker coming closer is higher by v/c.
  - [x] Not part of this step: turning the head, steps and clothes, stopping and starting, noise. Measured confirmation would be the TAU-SRIR DB (nine rooms, impulse responses along trajectories, Zenodo 6408611, 16.8 GB, not for commercial use), if the
        result is worth it. trajectoRIR (Zenodo 15564430, 6 GB) has only one room.
  - [x] Result (25.12.2026): 1. yes, at 1.0 m/s the network is 0.82 ± 0.31 dB ahead of online WPE and 0.63 ± 0.24 dB ahead of DNN-WPE. 2. from 0.1 m/s on, the slowest speed tested; at 0 m/s both filters are ahead
        (1.38 ± 0.40 and 1.52 ± 0.32 dB). 3. no, +0.03 ± 0.07 dB. Looked at afterwards: in the median second of a room the lead at 0.1 m/s over DNN-WPE is only 0.14 ± 0.21 dB, the others hold.
  - [x] The check before the test was passed (online WPE 0.54 ± 0.44 dB, DNN-WPE 0.56 ± 0.54 dB ahead at 0 m/s). No setting ended at 0.95 or 10 taps, so the grid was not extended.
  - [x] Confirmation in measured rooms: 2.11.
- [x] 2.11 **Is 2.10 true in measured rooms?** The [TAU-SRIR DB](https://zenodo.org/records/6408611) has impulse responses of nine rooms of Tampere University, measured every degree along circles and straight lines
      around a fixed microphone array. Speech can walk along them. No new training, nothing is tuned again. Fixed on 26.12.2026, before the data were downloaded:
  - [x] Walking: as in 2.10, back and forth on 2 m of a measured path for 20 s, at 0, 0.1, 0.3 and 1.0 m/s, with random start and direction. Every sample of the speech is sent out through the impulse responses of the two nearest measured
        points, fading linearly between them. At 0 m/s the speaker stands on a measured point. The microphone is the omnidirectional channel of the Ambisonics format, at 16 kHz. Of the measured heights the one closest to that of the microphone is used.
  - [x] Two flaws of the data, tried beforehand on the 20 validation rooms of 2.10 (one recording each, first network): the impulse responses are only 300 ms long, and the points lie centimetres apart. With simulated impulse responses cut to
        300 ms or taken every 3, 6 or 10 cm the network's lead over the filters at 1.0 m/s changes by at most 0.10 dB on average. In one room with 0.94 s decay time the cut changed it by 1.6 dB. This trial becomes part of `scripts/check_walking.py`.
        *Corrected on 26.12.2026, before anything was scored:* the trial had a mistake, its scored seconds lay about one second too late. Repeated without it (`results/walking_2_11_check.json`): at most 0.08 dB on average, and 1.0 dB in the room with 0.94 s.
        The rules stay as they are.
  - [x] So only paths whose points lie at most 10 cm apart and at least 0.5 m from the microphone count, and rooms with a decay time of 0.2 to 0.9 s in 300 to 900 Hz. It is fitted between -5 and -15 dB, because a response of 300 ms does not
        reach -25 dB in every room, and corrected for the missing end. Test: on simulated responses cut to 300 ms the result agrees with that of the whole ones.
  - [x] A third flaw is checked before anything is scored: the responses were estimated from a loudspeaker that moved slowly. Noise in them would differ from point to point, no filter could follow it, and that would favour the network. So neighbouring responses are
        compared, 50 to 200 ms after the direct sound, in 300 to 900 Hz. In a diffuse field their correlation is sin(kd)/(kd) at the distance d. A room counts only if the median over its paths reaches 0.8 times that.
  - [x] Methods and settings: the four networks of 2.3, online WPE and DNN-WPE with the settings that 2.10 chose for each speed, online WPE set for a standing speaker. 20 recordings per room, target as in 2.4 (first 50 ms from the direct sound on).
  - [x] Decision, seconds 11 to 20, networks averaged, paired over the rooms, 95 % intervals with the t distribution. *Confirmed*: at least 0.2 dB in the expected direction and the interval does not contain 0. *Contradicted*: the interval lies on the
        other side of 0. Otherwise *open*.
        1. At 1.0 m/s the network is ahead of online WPE and of DNN-WPE (each on its own; the finding of 2.10 is confirmed only if both are).
        2. The same at 0.3 m/s. At 0.1 m/s it is only reported.
        3. Walking harms the filters (1.0 against 0 m/s), and does not harm the network by 0.2 dB or more.
  - [x] Known weak point: nine rooms at most. If they differ as much as the simulated ones (standard deviation 1.0 dB), seven rooms give an interval of ±0.9 dB and question 1 stays open even if the lead is as large as in 2.10. On ACE (2.9) the rooms
        differed less (0.4 dB). Question 3 needs fewer rooms. No rooms are added and no rule is changed after scoring.
  - [x] Added on 26.12.2026 after the download, before any method was scored:
        - A 2 m stretch is taken at random from one of the usable paths of the room. "At most 10 cm" and "at least 0.5 m" hold for the stretch, since the points of a straight line lie further apart towards its ends. A circle may be crossed at its end.
        - The places come from the published radii and line ends, not from the published directions, which are rounded to a full degree. Both agree within 3 degrees, except at one end of each line in one room (sc203, up to 8 degrees: up to 10 % less way).
        - "Height closest to that of the microphone" means above the floor under the loudspeaker: 1.2 m in all rooms.
        - The decay time of a room is the median over all responses of its paths at that height.
        - The responses contain the travel time of the direct sound up to a constant for each path, and it fits the places (median deviation at most 0.3 ms). So the Doppler shift is there, in small steps from point to point. The target ends 50 ms after
          the direct sound, which is looked for within 1 ms of where it must be by the distance: at some points a reflection is stronger.
        - Rooms by these rules (`results/tau_rooms_2_11.json`): seven count (pb132, pc226, sa203, sc203, se203, tb103, tc352; 0.45 to 0.84 s). The bomb shelter (1.5 s) and the gym (1.1 s) are left out for their decay time, none for noise:
          neighbouring responses reach 0.89 to 0.96 of the correlation in a diffuse field.
        - Question 3, network: *confirmed* that walking does no harm if the interval of the difference (1.0 minus 0 m/s) lies above -0.2 dB, *contradicted* if the difference is -0.2 dB or less and the interval lies below 0, otherwise *open*.
  - [x] Data: 16.8 GB in four files, the noise recordings (6.6 GB) are not needed. Only for non-commercial use, with credit in every publication. No audio made from it goes into the repository.
  - [x] Result (26.12.2026, `results/walking_2_11.json`), seven rooms, 140 recordings: 1. confirmed, at 1.0 m/s the network is 0.39 ± 0.34 dB ahead of online WPE and 0.61 ± 0.32 dB ahead of DNN-WPE. 2. confirmed, at 0.3 m/s 0.40 ± 0.34 and 0.40 ± 0.37 dB.
        At 0.1 m/s, only reported, the filters are ahead, within the interval (0.29 ± 0.44 and 0.19 ± 0.47 dB); in 2.10 the network was. 3. walking harms the filters: confirmed (-1.87 ± 0.39 and -1.72 ± 0.43 dB); it does not harm the network by 0.2 dB: open
        (-0.13 ± 0.07 dB, the interval ends at -0.21). Looked at afterwards: in the median second of a room only the lead over DNN-WPE at 1.0 m/s is clear (0.41 ± 0.29 dB).
  - [x] Recordings in real rooms instead of measured impulse responses: 2.12.
  - [x] Not part of this step: real recordings. The best data found for that is [RealMAN](https://huggingface.co/datasets/AISHELL/RealMAN) (CC BY 4.0): speech from a loudspeaker that a person pushes through the room. The speakers are slow, though, and the target holds only the
        direct sound. *Corrected on 26.12.2026:* the number of usable stretches given here before was wrong, because the time stamps of several sessions of a speaker overlap. The right numbers are in 2.12.
- [x] 2.12 **Does it hold in real recordings?** All steps so far convolved dry speech with impulse responses. [RealMAN](https://huggingface.co/datasets/AISHELL/RealMAN) (CC BY 4.0) has real ones: Mandarin speech from a loudspeaker that a person pushed
      through real rooms or left standing, 32 microphones, places from a camera every 0.1 s. No training, nothing is tuned again. Fixed on 26.12.2026 from the published lists of places alone, before any audio was downloaded:
  - [x] Data: the recordings without added noise (`ma_speech`) and the published direct sound (`dp_speech`), microphone 0, at 16 kHz. All three parts of the data set are used, since nothing is trained on them. The archives hold one file for each sentence and microphone.
        Only the needed ones are fetched from inside the archives, about 0.7 GB. This way has not been tried with audio yet; if it fails, whole archives of the chosen rooms are needed (several GB each) and that is asked for first.
  - [x] Recordings: 20 s from the start of a sentence. Between the sentences of a session 0.3 to 0.7 s are missing. Sentences are joined if less than 1 s is missing and the place fits, and they are joined without a gap. Filling the gaps with silence would decide the
        comparison: both filters weigh a frame with one over its power, so silence outweighs everything else. In the trial below their gain at 0 m/s fell from 2.4 and 2.3 to 0.0 dB.
  - [x] Groups by the mean speed over the seconds 6 to 20: *standing*, *slow* (0.05 to 0.15 m/s), *brisk* (at least 0.25 m/s; the fastest reaches 0.52 m/s). So the 1.0 m/s of 2.10 and 2.11 cannot be tested. The camera sees 6 m far; recordings that reach this limit are left
        out, because their speed is not known.
  - [x] Rooms: indoors, published decay time 0.38 to 0.89 s, at least 8 brisk recordings. These are 13 (Cafeteria1 and 3, Classroom1 and 2, LivingRoom1 to 7, OfficeRoom2 and 4). Up to 12 brisk recordings of each are drawn with a fixed seed, the speakers taking turns. Each gets
        a standing partner, the one with the most similar mean distance to the microphone, and a slow one where the room has at least 8 of them (8 rooms: Classroom1, LivingRoom3 to 7, OfficeRoom2 and 4). That is 150 brisk,
        150 standing and 93 slow recordings. The mean distances of the brisk and the standing ones differ by at most 0.12 m in each room, except in Cafeteria3 (the standing ones are 0.7 m nearer).
  - [x] Target: as before the direct sound and the first 50 ms after it, but here it has to be estimated, since only the direct sound is published. In every STFT band a filter that changes over time (24 frames, window falling off with 0.15 s to both sides, regularisation 0.001) is
        fitted from the direct sound to the recording; what its first 7 frames (0 to 48 ms) make of the direct sound is the target.
  - [x] Tried beforehand on the seven rooms of 2.11, where the true target is known (21 recordings at 0, 0.1 and 0.3 m/s, first network; the settings above were chosen there). The estimate reaches 17.5 to 19.7 dB SI-SDR against the true target, 15.0 to 16.4 dB with made-up noise (rumble 10 dB
        and pink noise 25 dB below the speech) and a direct sound whose delay, level and colour are slightly wrong. The network's lead over each filter comes out within 0.11 dB of the true one on average, in every case. Scored against the direct sound alone it would not
        (at 0 m/s -0.3 instead of -1.2 dB against online WPE). This trial becomes `scripts/check_reference.py`.
  - [x] A high-pass at 100 Hz (Butterworth, 4th order) on recording and direct sound, because the rooms rumble. It is the same for all methods and changes the lead by up to 0.17 dB in the trial.
  - [x] Checked before anything is scored, and only what passes is scored: (a) in at least half of the seconds the highest peak of the generalised cross-correlation (within 20 ms) puts the direct sound within 1 ms of its place in the recording; (b) the quietest 2 % of the 50 ms frames
        lie at least 15 dB below the mean power. In the trial (a) let all correct pairs pass and stopped 125 of 126 wrong ones. A room counts for a group if at least 6 of its recordings remain. How many fall out is reported.
  - [x] Methods and settings: the four networks of 2.3, online WPE and DNN-WPE with the settings of 2.10 for 0 (standing), 0.1 (slow) and 0.3 m/s (brisk).
  - [x] Decision, seconds 11 to 20, networks averaged, paired over the rooms, 95 % intervals with the t distribution, *confirmed*, *contradicted* and *open* as in 2.11 (0.2 dB). Lead = network minus filter, for online WPE and DNN-WPE each on its own; a question is
        confirmed only if both are.
        1. Walking shifts the balance towards the network: the lead is larger for brisk than for standing recordings (2.11: +1.7 and +1.4 dB).
        2. The network is ahead in the brisk recordings (2.11 at 0.3 m/s: +0.4 dB for both).
        3. The filters are ahead in the standing ones (2.11: 1.3 and 1.0 dB).
        2.11 holds in real recordings if 1 and 2 are confirmed. Brisk against slow (8 rooms) and the slow group itself are reported with the same words but decide nothing.
  - [x] Known weak points: it is a loudspeaker, not a person. The networks learned from English speech without noise. Noise alone moves the lead towards the network in the trial (at 0 m/s against online WPE from -1.2 to -0.7 dB), which works against question 3 and makes question 1
        harder. The standing loudspeaker mostly faces the microphones, the moving one its way, so question 1 also contains the direction; brisk against slow does not, and the input SI-SDR of the groups is reported. With the spread of 2.11 the interval for question 2 is about
        ±0.3 dB, so a lead of 0.4 dB may stay open. No rooms are added and no rule is changed after scoring.
  - [ ] Not part of this step: speech recognition, other microphones, the noisy recordings, rooms with a decay time above 0.9 s, training on real recordings.
  - [x] Found while fetching (26.12.2026): most of the recordings are compressed inside the archives, so the script unpacks them with the `tar` of Windows. All 1487 sentences are there and agree with their checksums (724 MB). The choice is the one
        planned: 150 standing, 93 slow, 150 brisk.
  - [x] The trial repeated with the script (`results/reference_check_2_12.json`): the same numbers as above, and with 0.5 s missing in every 4.5 s the lead at 0.1 and 0.3 m/s changes by at most 0.06 dB.
  - [x] Check before scoring (`results/realman_checks_2_12.json`): 391 of 393 pass, 150 standing and 149 brisk in 13 rooms, 92 slow in 8 rooms. One slow recording is too noisy, one brisk one is out of place.
  - [x] Result (27.12.2026, `results/realman_2_12.json`): all three confirmed. 1. The lead is larger by 2.13 ± 0.29 (online WPE) and 1.90 ± 0.32 dB (DNN-WPE) in the brisk recordings. 2. There the network is ahead by 1.37 ± 0.31 and 1.12 ± 0.36 dB, in each
        of the 13 rooms. 3. In the standing ones the filters are ahead by 0.76 ± 0.46 and 0.78 ± 0.54 dB. So 2.11 holds in real recordings. Reported: the network is ahead in the slow ones too (0.92 ± 0.40, 0.82 ± 0.41 dB); brisk against slow is open
        (+0.35 ± 0.54, +0.15 ± 0.56 dB).
  - [x] Looked at after scoring: the brisk recordings are not noisier, farther away or more reverberant than the standing ones. The part of the direction of the loudspeaker stays unknown.
  - [ ] Open: a walking person instead of a loudspeaker, walking pace. Filters made for moving speakers: 2.14.
- [x] 2.13 **Were the filters at their best?** Probably not. Online WPE and DNN-WPE put out each frame with the filter from before that frame and update it afterwards, like `nara_wpe`. The Kalman papers (2.14) do it the other way
      round: update first, then put out the frame. That is just as causal and has the same latency of 32 ms. Found on 27.12.2026 while planning 2.14, in a trial on three validation recordings of 2.10 (first network, mean over the
      recordings, 20 taps): in the first second of a standing speaker online WPE rises from +0.4 to +0.9 dB and DNN-WPE from +1.0 to +1.6 dB (network +2.4 dB). When the speaker walks at 0.1 and 0.3 m/s, DNN-WPE (forgetting 0.99) rises from
      +2.0 and +1.8 to +2.3 and +2.2 dB (network +2.4 and +2.8 dB), online WPE by 0.2 dB. So the leads of the network in 2.5 to 2.12 are probably too large. Fixed on 27.12.2026, before anything was tuned or scored:
  - [x] `online_wpe` and `dnn_wpe` get the output after the update as an option. Test: it equals the input minus the prediction of the updated filter, it is causal, and with the option off the stored results come out as before.
  - [x] The place of the output is a setting like the others. It is chosen with them on the validation rooms by the methods of 2.6 (cold start, 10 s), 2.8 (jump) and 2.10 (walking, each speed), with the same grids, recordings and criteria, and the first network.
        The better one goes on. If the best forgetting or the smallest number of taps lies at the end of the grid, the grid is extended once.
  - [x] Scored again with the new settings, on the same recordings as before: the start (40 new rooms of 2.7, 600 recordings, and MIT), the jump (40 rooms of 2.8 and ACE), walking (40 rooms of 2.10, seven of 2.11, 13 of 2.12). The networks do not change,
        their stored scores are used after a check on one recording of each set.
  - [x] Decision: the questions, margins and intervals of 2.6, 2.8, 2.9, 2.10, 2.11 and 2.12 are answered again, word for word. Added for the start: *the network is ahead in the first second* (and in the second one) if it is at least 0.2 dB above online WPE
        and above DNN-WPE, each with the interval above 0, on the new rooms and on MIT.
  - [x] Whatever comes out replaces the old numbers in the README and at the top of docs/2. The old ones stay in their sections with a note that the filters there were weaker than they could be. Every answer that changes is named.
  - [x] Known weak point: the test recordings are not new. The scores of the networks on them are known, those of the new filters are not, and nothing is chosen on them.
  - [ ] Not repeated: 2.5, the 20 old rooms, AIR, online FCP (never better than DNN-WPE), and the seconds 11 to 20 of 2.7, where the filter is ahead already.
  - [x] The grid was extended once for the start (forgetting 0.999, so far 0.9999 was the only value) and once for the jump (0.98). For DNN-WPE 20 taps were added in the jump, where 40 had been the only value. The scores of the networks were not checked on one recording but on
        all of them: they are the same.
  - [x] Result (27.12.2026, `results/stronger_filters_2_13.json`): the output after the update wins everywhere. **The network stays ahead** in the first second (new rooms +2.05 ± 0.35 and +0.90 ± 0.13 dB, MIT +2.42 ± 0.41 and +0.78 ± 0.24 dB over online WPE and DNN-WPE), after a jump
        (+1.63 ± 0.54, ACE +1.17 ± 0.38 dB) and in the brisk recordings of RealMAN (+0.83 ± 0.32 and +0.42 ± 0.25 dB). In the second second it is ahead on the new rooms, on MIT that is open.
        **Four answers change:** 2.10 from 0.3 m/s on instead of 0.1; 2.11 at 1.0 m/s open instead of confirmed (+0.32 ± 0.34, +0.16 ± 0.33 dB); 2.11 at 0.3 m/s contradicted (-0.04 ± 0.35, -0.42 ± 0.27 dB); 2.12, slow recordings, open over DNN-WPE (+0.09 ± 0.35 dB).
  - [x] Named with it: going back to the network after a jump gains only 0.33 and 0.20 dB, on ACE nearly all of it through the restart. The settings of DNN-WPE for 0.3 and 1.0 m/s do not carry over to the simulated test rooms (0.29 dB worse there than those of 2.10).
- [x] 2.14 **Do filters made for moving speakers catch up?** So far the network only met filters with a constant forgetting factor. From 0.3 m/s on these do not follow the speaker (2.10). Fixed on 27.12.2026, before anything was tuned or scored, starts after 2.13:
  - [x] Two published ideas, each weighted with the input's own power and with that of the network (as online WPE and DNN-WPE), one microphone, delay of 48 ms and output after the update:
        *Kalman* (Braun and Habets 2016, in the form of Lemercier et al., arXiv 2204.02741): the filter is a random walk, so in every frame its uncertainty grows by a constant instead of by a factor.
        *Varying forgetting* (Xiang et al., arXiv 1802.08997): one forgetting factor for all bands, 0.99 for 3 s after a detected change, close to 1 otherwise. A change is detected when the weighted relative change of the filters
        exceeds 1.5 times its lowest value of the last 35 frames.
  - [x] Tried beforehand on the same three validation recordings: the published form (constant of -35 dB, 10 taps, two microphones) gains nothing with one microphone (-1.0 to +0.4 dB), it follows far too fast; -55 to -65 dB works. The published term that
        adds the last change of the filter to the constant runs away when the network's power is the weight (3 dB worse), so it is off. The Kalman filter with the network's power gets +2.6, +2.3 and +1.5 dB at 0.1, 0.3 and 1.0 m/s, against +2.3, +2.2 and +1.4 dB
        of DNN-WPE with the same output and +2.4, +2.8 and +2.9 dB of the network. So at 0.1 m/s it may well be ahead.
  - [x] Settings on the 40 validation recordings of 2.10, for each speed, first network. Kalman: constant of -45, -55, -65 or -75 dB and 40, 20 or 10 taps, extended once if the best lies at an end; also the published form, only reported. Varying forgetting: 40 or 20
        taps, lowest steady factor 0.998 (published) or 0.99, threshold 1.5 (published) or 3, the rest as published. For each of the two weights only the better idea, by the mean over 0.1, 0.3 and 1.0 m/s, goes to the test.
  - [x] Test: RealMAN (2.12) and TAU-SRIR (2.11), the recordings, targets and groups of those steps, with the settings of the matching speed. That is the upper limit for the filters, because no device knows the speed.
  - [x] Decision, seconds 11 to 20, networks averaged, paired over the rooms, 95 % intervals with the t distribution, *confirmed*, *contradicted* and *open* as in 2.11 (0.2 dB):
        1. In the brisk recordings of RealMAN the network is ahead of both new filters. *The main result holds against filters made for moving speakers* only if this is confirmed for both. If it is open or contradicted for one of them, the README, the
           docs and every text about the paper say that the lead is one over filters with constant forgetting.
        2. The same on TAU-SRIR at 1.0 and at 0.3 m/s. The lead was 0.4 to 0.6 dB there, so this may well stay open. It does not change the answer to 1, but it is named next to it.
        3. Following the speaker helps: the new filter is ahead of the one of 2.13 with the same weight, in the brisk recordings.
        The slow group and 0.1 m/s are reported with the same words and decide nothing. If a filter is ahead there, that is said as clearly as the lead of the network.
  - [x] An upper limit, only reported: in every second of the slow and brisk recordings of RealMAN the best of 12 filters is taken, chosen with the target known (both weights; constant forgetting 0.999, 0.995, 0.99 and 0.98, Kalman -55 and -65 dB; 20 taps,
        first network). If the network is ahead of that too, switching between such filters cannot close the gap.
  - [x] Tests: with a constant of 0 the Kalman filter is the recursion of `rls_filter` without forgetting; with the threshold never reached and the factor fixed, varying forgetting is `rls_filter` with that factor; after a jump both adapt faster than
        constant forgetting of 0.9999 on a synthetic room.
  - [x] Computing time on the laptop, from the trial and 2.10: 2.13 about 11 h, 2.14 about 8 h, in several nights, five processes, interrupted runs go on.
  - [ ] Not part of this step: one setting for all speeds, several microphones, trained filters, a second network, other measures than SI-SDR.
  - [x] Added on 28.12.2026, before the scores were seen: "extended once" means a constant 10 dB beyond the end and 60 or 5 taps, for that weight and speed. It was needed at 0 m/s (both weights) and at 1.0 m/s (power of the input).
  - [x] Settings (28.12.2026, `results/tracking_2_14_settings.json`): the Kalman filter wins for both weights (mean while moving +1.32 against +1.25 dB of varying forgetting, and +1.97 against +1.43 dB). -55 dB and 20 taps while moving (power of the input at
        1.0 m/s: -65 dB, 40 taps), -75 dB and 60 taps at 0 m/s. With the input's power it is no better than online WPE, with that of the network 0.3 to 0.4 dB better than DNN-WPE. The published form gets -0.15 and -0.72 dB.
  - [x] Result (28.12.2026, `results/tracking_2_14.json`): 1. **open, so the main result does not hold against filters made for moving speakers.** In the brisk recordings the network is ahead of the Kalman filter with the input's power by 0.89 ± 0.32 dB (confirmed) and of the one
        with the network's by 0.25 ± 0.29 dB (open; 9 of 13 rooms). The lead for a moving speaker is one over filters with constant forgetting. 2. Open at 1.0 and at 0.3 m/s. 3. Following the speaker does not help with the input's power (-0.05 ± 0.03 dB), with that of the network it is open
        (+0.17 ± 0.11 dB). Reported: slow recordings +0.74 ± 0.43 (confirmed) and +0.10 ± 0.34 dB (open); TAU-SRIR at 0.1 m/s: the guided Kalman filter is ahead by 0.68 ± 0.45 dB.
  - [x] Upper limit: the best of 12 filters in every second is level with the network (network minus that -0.12 ± 0.35 dB slow, +0.03 ± 0.32 dB brisk). So switching could close the gap only with a choice that is nearly always right.
  - [x] Computing time: 6.7 h on 28.12.2026 (settings 1.9 h, RealMAN 2.2 h, TAU-SRIR 1.7 h, best of twelve 0.9 h).
  - [x] Open then: the start (2.6) and the change of position (2.8, 2.9) were not scored with the Kalman filters. Done in step 2.15.
- [x] 2.15 **Do the first second and the time after a jump stay with the network?** They are what is left of its lead, and so far it only met filters with constant forgetting there, with settings chosen for the whole recording. Fixed on 28.12.2026, before anything was tuned or
      scored, apart from the trial named here:
  - [x] Tried beforehand on eight validation recordings each, first network, mean over the recordings, seconds 1 and 2. *Start:* network +2.6 and +2.9 dB; online WPE with the setting of 2.13 (40 taps) -0.2 and +2.1 dB, with 10 taps +1.2 and +2.5 dB; best DNN-WPE +1.7 and +2.6 dB;
        Kalman filter guided by the network (-55 dB, 10 taps) +1.6 and +3.1 dB. *After the jump:* network +2.7 and +3.0 dB; DNN-WPE with the setting of 2.13 +1.0 and +2.6 dB; guided Kalman filter (-55 dB, 10 taps) +1.6 and +3.1 dB; varying forgetting, guided, only +0.6 and +0.8 dB,
        it notices the jump too late. So short filters matter more than the Kalman filter does, the lead in the first second may shrink to about 1 dB, and **in the second one it may well be gone**.
  - [x] Opponents: for each weight (power of the input, power of the network's output) two filters. *For the whole recording:* the setting with the best mean over all seconds, what a device would use. *For the first seconds:* the setting with the best mean over the seconds 1 and 2
        (after the start, or after the change). That one is an upper limit, because it is worse later and a device would have to know when to use it. Both are chosen among constant forgetting and the Kalman filter, after the change also varying forgetting. Output after the update.
  - [x] Settings on the 40 validation recordings of 2.13, first network. *Start* (10 s): Kalman -45, -55, -65, -75 dB; constant 0.9999, 0.999, 0.99; 40, 20, 10, 5 taps; regularisation 30, 100, 300 (input) or 300, 1000, 3000 (network).
        *Change of position* (20 s, moved): Kalman -35, -45, -55, -65 dB; constant 0.998, 0.995, 0.99, 0.98; 40, 20, 10, 5 taps; varying forgetting with threshold 1.5 or 3 and 40 or 20 taps, steady factor 0.998; regularisation 100 and 1000. If the best value of a parameter lies at an end,
        one step further is tried once, with the other parameters at their best values (constant by 10 dB, forgetting 0.99995, 0.98, 0.9995 or 0.97, taps 60 or 3, regularisation by a factor of 3).
  - [x] Test: the recordings of 2.13, so that every difference is paired. Start: 600 recordings in the 40 new rooms and 300 on MIT. Change of position: 300 in 40 simulated rooms and 150 on ACE (six rooms, t distribution). Four networks. Their scores must be those of 2.13.
  - [x] Decision, networks averaged, paired over rooms, 95 % intervals; ahead means at least 0.2 dB with the interval above 0, *confirmed*, *contradicted*, *open* as in 2.11:
        1. *The first second of a recording stays with the network* if it is ahead of all four filters, on the new rooms and on MIT. The same for the second one, as a question of its own.
        2. *The first second after a change of position stays with the network* if it is ahead of all four filters that run on, in the simulation and on ACE. The rule of 2.8, the seconds 1 and 2 together, is answered as well, as a question of its own.
        3. *Going back to the network after a change is worth building*: the rule of 2.8 word for word, with the guided filter for the whole recording in place of DNN-WPE. Whether it restarts after the network is chosen on the validation rooms.
  - [x] What follows: if 1 or 2 is confirmed only against the two filters for the whole recording, every text says that a filter set for the first seconds catches up. If it is not confirmed against those either, the lead goes from the README, the top of docs/2 and the texts about the paper as
        an answer and is reported as open or lost. The two seconds after a jump become one second wherever the second one is not confirmed.
  - [x] Reported, decides nothing: the four filters emptied at the change (on ACE the restarted DNN-WPE of 2.13 is already level, the network leads by 0.18 ± 0.32 dB in the two seconds), what the filters for the first seconds lose later, each training alone.
  - [x] Tests: the choice by both criteria and the step beyond the grid on made-up scores; with the settings of 2.13 the new script gives the stored scores of 2.13 on some recordings.
  - [ ] Known weak points: the test recordings are not new, only the scores of the new filters on them are unknown. The settings come from simulated rooms, and in 2.14 those did not always carry over. The filters for the first seconds are chosen for the very seconds that are asked about, on purpose, on
        other rooms and speakers.
  - [x] Settings (28.12.2026, `results/first_seconds_2_15_settings_{start,change}.json`): the filters for the first seconds are short (10 or 20 taps). Start: constant 0.999 with 10 taps (input), constant 0.99 with 20 taps (network). Change: Kalman -45 dB with 10 taps, -55 dB with 20 taps.
        For the whole recording: the two of online WPE in 2.13, Kalman -65 dB with 40 taps (start, network) and constant 0.99 with 60 taps (change, network). After the network the filter restarts.
  - [x] Result (28.12.2026, `results/first_seconds_2_15.json`): 1. **confirmed for the first second** over all four filters, at least +0.59 ± 0.13 dB on the new rooms and +0.41 ± 0.21 dB on MIT; **contradicted for the second one** (-0.39 ± 0.15 and -0.58 ± 0.20 dB). 2. **Confirmed for the first second after a change**,
        at least +0.86 ± 0.43 (simulated) and +1.05 ± 0.34 dB (ACE), and for the seconds 1 and 2 together (+0.55 ± 0.41 and +0.52 ± 0.29 dB); the second one alone is open. 3. Confirmed: +0.34 ± 0.18 and +0.22 ± 0.12 dB, on ACE just above the threshold. So the two seconds become one in every text.
  - [x] **Not planned, added after the results were known:** the guided filter with the best first second alone on the validation rooms (Kalman -45 dB, 10 taps, for both cases), on all four test sets (`results/first_seconds_2_15_alone.json`). The first second stays confirmed, but the lead over it is smaller in three of
        the four sets than over the planned filters: +0.45 ± 0.12 (new rooms), +0.40 ± 0.19 (MIT), +0.66 ± 0.31 dB (ACE); in the simulated rooms with a change it is +1.10 ± 0.49 dB. The texts quote the smallest lead of all five filters.
  - [x] Computing time: 7.2 h on 28.12.2026 (settings 1.2 h, tests 3.7 h, the check that was not planned 2.3 h). The estimate was 4.5 h.
  - [ ] Not part of this step: detecting the change, a filter that switches its settings, a second network (2.16), noise, other measures than SI-SDR.
- [x] 2.16 **Does the first second belong to networks, or only to ours?** Everything since 2.5 rests on one design, trained by us on our own simulated rooms, 12 minutes for each of the four trainings (33 h of audio). So the filters now meet networks that other people have designed, trained and published.
      Fixed on 29.12.2026, before any weight file was downloaded and before any of these networks was run on our recordings:
  - [x] Wanted: 16 kHz, one microphone, frame by frame with a few hundredths of a second of look-ahead, trained to remove late reverberation, weights free for this use, fast enough for the laptop's CPU. Found (project pages, code and papers read on 29.12.2026):
        *DPDFNet-8* (Ceva, 3.5 M parameters, 4.4 G multiplications per second, Apache 2.0, [code](https://github.com/ceva-ip/DPDFNet)), target: direct sound and early reflections, their length is not given;
        *UL-UNAS* (0.17 M, 0.035 G, MIT, [code](https://github.com/Xiaobin-Rong/ul-unas)), target: the first 100 ms of the reflections; *GTCRN* (0.05 M, 0.03 G, MIT, [code](https://github.com/Xiaobin-Rong/gtcrn)), trained on the same challenge data (DNS3), its project page does not give the target. All three are made against noise first.
  - [x] Left out: FullSubNet (its training code keeps the reverberation in the target), Stream.FM (publishes weights, and dereverberation is one of its tasks, but it generates speech, which SI-SDR does not judge fairly, and one evaluation of the network takes 0.88 of real time on a fast desktop CPU), CleanMel (puts out Mel bands, the waveform comes from a vocoder), the Demucs denoiser (CC BY-NC),
        online SpatialNet (code, but no weights found: step 2.17).
  - [x] Checked before any score, on validation recordings: (a) the real look-ahead, by changing the input from one sample on and looking where the output first changes. Ours has 32 ms, DPDFNet 40 ms by its code. More than 64 ms is out, and the number stands next to every result. (b) A constant delay of the output, one value for each network, is removed.
        (c) The wrapper gives back the authors' own processed examples (UL-UNAS, GTCRN); for DPDFNet, which has none in its repository, a spectrum passed through unchanged gives back the input. (d) The level, as for our networks.
  - [x] Suitable or not: the mean gain over the ten seconds on the 40 validation recordings of 2.13 (start) must be at least 1.0 dB. Our first network has 2.65 dB there. The best of those that pass is *the published network*, chosen on the validation rooms alone; the others are reported there and go no further. If none passes, no test set is touched, the texts say that
        ready-made networks against noise remove too little of the reverberation to be opponents, the question stays open, and 2.17 is next.
  - [ ] (not reached) Opponents of the published network, five filters: online WPE and the filter for the first seconds, both with the power of the input (their scores on every test recording are stored since 2.15), and three guided by *its* output: set for the whole recording, for the seconds 1 and 2, and for the first second alone, which was the check that 2.15 had not planned.
        The three are set anew on the 40 validation recordings, with the grid of 2.15 for guided filters and the same step beyond its ends, so that no filter is weaker only because it was set for our network. Output after the update.
  - [ ] (not reached) Test: the recordings of 2.15, all paired. Start: 600 in the 40 new rooms, 300 on MIT. Change of position: 300 in 40 simulated rooms, 150 on ACE (six rooms, t distribution). One network, as there is only one set of weights.
  - [ ] (not reached) Decision, paired over rooms, 95 % intervals; ahead means at least 0.2 dB with the interval above 0, *confirmed*, *contradicted*, *open* as in 2.11:
        1. *The first second of a recording belongs to the published network too* if it is ahead of all five filters on the new rooms and on MIT.
        2. *The first second after a change of position belongs to it too* if it is ahead of all five in the simulation and on ACE.
        3. *How long*: the seconds from the first one on, without a gap, in which 1 holds. Ours has one.
  - [ ] (not reached) What follows: if 1 and 2 are confirmed, the texts say that the first second belongs to both networks, and name the smallest lead of each. If one of them is contradicted or open, the README, the top of docs/2 and the texts about the paper say that the lead is shown only for a network trained on simulated rooms for this task.
        If 3 gives more than one second, "one second" is no longer a statement about networks, and both numbers stand side by side.
  - [x] (only the last one, the others were not reached) Reported, decides nothing: the published network against ours, second by second; the same questions against the filters that our network guides (stored); its gain on the validation rooms against a target with 100 ms of early reflections instead of 50.
  - [x] Tests: the wrapper keeps a state from frame to frame (one run equals two halves), the measured look-ahead on a made-up network with a known one, the choice by the 1.0 dB rule on made-up scores. They run without the weight files.
  - [ ] Known weak points: noise is what these networks were made for, and there is none here. Their target is not ours (50 ms). DPDFNet's training speech comes to a large part from LibriVox audiobooks, the source of LibriSpeech, and that of the other two probably as well, so they may have heard our test speakers, which would help them. DPDFNet looks further ahead than the filters. The test recordings are not new.
        A lead that is missing says little about networks in general, because none of the three was made for this task: that needs 2.17.
  - [x] To download, after Johann's yes: `dpdfnet8.onnx` (14.5 MB, Hugging Face), `ulunas_stream_simple.onnx` (0.8 MB) and `gtcrn_simple.onnx` (0.5 MB) with one pair of example recordings each (1.3 MB, GitHub), and ONNX Runtime (16.7 MB and three small packages, PyPI, MIT). SHA-256 pinned, nothing of it goes into the repository.
        Computing time on the laptop: the check of the three networks some minutes, then 2 to 4 h with five processes (from the 7.2 h of 2.15; the speed of the networks on this CPU is not known yet).
  - [x] Result (29.12.2026, `results/published_2_16.json`): **no candidate is suitable.** Gain over the ten seconds: UL-UNAS +0.62 ± 0.34, GTCRN +0.40 ± 0.30, DPDFNet-8 -1.39 ± 1.16 dB; ours +2.65 ± 0.45 dB (19 rooms, t distribution). So no test set was touched and the question stays open. The checks passed: the examples of UL-UNAS and GTCRN are given back within
        the rounding of 16 bits, none is delayed, UL-UNAS and GTCRN wait for 32 ms and DPDFNet for 60 ms (not 40).
  - [x] **Not planned, added after a trial on three recordings** in which DPDFNet made things worse: dry speech with white noise, which all three clean by about 10 dB, so they are run correctly; targets with 20, 5 and 1 ms of reflections and STOI, which do not change the picture. Computing time: 4 minutes.
- [x] 2.17 **Does a stronger network keep the lead for longer?** The question a reviewer will ask: is one second a property of networks, or of a small network with 12 minutes of training? A network of another design, made for long streams, and our own meet the filters after the same, longer training.
      Fixed on 29.12.2026, before any code of the other network was downloaded and before any training:
  - [x] Looked at before planning (`scripts/check_data_limit.py`, `results/data_limit_2_17.json`, 300 new items of 3 s each, no test room): our network is not short of data. It gains +2.36 ± 0.16 dB with the speakers and rooms of its training and +2.65 ± 0.12 dB with those of the validation, after 33 h of audio;
        after 117 h (the control of 2.7) +2.53 ± 0.16 and +2.85 ± 0.12 dB. A network that is short of data would be better on what it was trained on; ours is not. So its design is the more likely limit, and that is what changes here.
  - [x] The other network: online SpatialNet (Quan and Li 2024, [paper](https://arxiv.org/abs/2403.07675), MIT, [code](https://github.com/Audio-WestlakeU/NBSS)), the variant with retention: 8 layers, 96 channels, 4 heads, 1.4 M parameters in the paper. It needs nothing but PyTorch and puts out the complex spectrum instead of a mask.
        The paper has six microphones and 8 kHz and says nothing about one microphone. Here: one microphone, 16 kHz, 257 bins, window 32 ms and step 16 ms as in the paper, so the same latency as ours. Five files of the authors' code (47 kB), pinned to a version, not changed and not in the repository.
        Built (`src/awm/spatialnet.py`): 1.8 M parameters with 257 bins, 48 G operations per second of audio, more than twice what was estimated below, and 2.7 GB of memory per second of audio on the way back. The training can therefore compute each layer again instead of keeping it (same gradients, less memory, more time).
  - [x] Checked before the training: the output does not depend on input more than 32 ms ahead (`awm.published.lookahead`), and the network can learn a small task on a few recordings.
        Both hold: 506 samples, 31.6 ms, for the full network, and a small version gains more than 2 dB on two recordings in 60 steps (`tests/test_stronger.py`, which skips these two tests where the authors' code is missing).
  - [x] Data, the same for both networks and more than before, so that neither the rooms nor the speakers can be the limit for the larger one: 1000 new rooms from the same sampler (own seed, four microphones each, hybrid RIRs as in 2.3) and the speech of LibriSpeech `train-clean-100` (251 speakers, none of them in `dev-clean`,
        where the validation and test speakers come from). Validation and test stay as they are. No measured room and no noise in the training.
  - [x] Training, the same for both: target and loss as in 2.3 (SI-SDR, first 50 ms), Adam, 0.001 falling to 0 along a cosine, the same recordings in the same order. The first three quarters of the audio are pieces of 4 s, the last quarter recordings of 20 s with the state kept and the loss taken every 4 s: the paper uses 4 s and then 32 s,
        so that the network keeps improving over long recordings. Gradients are clipped at 1 (paper) and 5 (ours). No search for settings: one recipe for each. Only if the loss breaks down, once more with a third of the learning rate, and that is reported.
  - [x] Amount of training: what the other network gets through in 5 h on the GPU, measured in a trial of ten minutes in which no score is looked at, at least 33 h of audio and at most 330 h. The trial also sets the batch size and the precision. If 33 h do not fit into 10 h, nothing is trained and the step is planned again.
        Set before the trial: 20 s of audio per step for SpatialNet (16 s in the paper) and 80 s for ours (84 s in 2.7), 40 epochs, the best of them by 40 validation recordings of 20 s. So the trial chooses only the precision, compiling, and whether layers are kept (`scripts/train_stronger.py --trial`).
        Trial (29.12.2026, L4, `results/stronger_2_17_speed.json`): 7.2 s of audio per second with bfloat16 and compiled layers, so 36 h of audio for every training. Neither loss broke down.
  - [x] Stronger or not, decided on the 40 validation recordings of 2.15 (start) with the first training of each: the mean gain over the ten seconds must be at least 0.5 dB above both our network after the same training and the mean of our four trainings of 2.3. If so, three more trainings of it follow, and all four count on the test sets, none is left out.
        If not, no test set is touched, the texts say that no stronger network was found with these means and that the lead is shown for one design only, and the search for a second network ends here.
        Result (29.12.2026, `results/stronger_2_17_choice.json`): passed. Online SpatialNet +3.56 ± 0.50 dB, ours after the same training +2.56 ± 0.48, the four of 2.3 +2.61 ± 0.47 dB; paired +1.01 ± 0.20 and +0.95 ± 0.19 dB. Three more trainings and the outputs for the test recordings: `notebooks/colab_stronger_tests.ipynb`.
  - [x] Our network after the longer training goes to the test sets only if its first training gains at least 0.2 dB more there than the mean of the four of 2.3 (three more trainings then). Otherwise the stored scores of 2.15 stand for our design.
        Result: it does not go on, -0.05 dB against the four of 2.3. It gains nothing from the other rooms, the 251 speakers and the long recordings.
  - [x] Opponents, five filters, for each network that gets that far: online WPE and the filter for the first seconds, both with the power of the input (scores stored since 2.15), and three guided by *that* network: set for the whole recording, for the seconds 1 and 2, and for the first second alone; at the start and after the change of position.
        The three are set anew on the 40 validation recordings with the grid of 2.15 and its rule for the ends of the grid, guided by the first training. Output after the update.
        Added on 29.12.2026, before any test recording was scored: the filters see the power of the finished output, brought to the level of the target by one factor for each training (rule of 2.6). A finished output knows up to 32 ms more than a filter frame may. With our network, where both ways exist, that changes the filters by
        +0.04 and -0.06 dB on the 40 validation recordings, so it is left as it is. If it helps anybody, it helps the filters.
        Corrected on 1.1.2027 (`--guide`, `results/stronger_2_17_guide.json`): not everywhere. With our network as the guide the three filters lose 0.09 to 0.18 dB in the first second after a change of position on ACE and gain 0.13 to 0.15 dB in the first second on MIT; in the simulated rooms it is -0.10 to +0.03 dB.
        All four answers stay if the losses are taken off. The smallest lead on ACE is then 0.60 ± 0.34 instead of 0.69 ± 0.34 dB. If the gains were credited as well, question 1 would be open on MIT (-0.08 ± 0.18 dB) instead of contradicted.
        Set on 29.12.2026, before the other trainings and before any output for a test recording existed (`results/stronger_2_17_settings_{start,change}.json`). All six are Kalman filters with 3 power frames; taps, regularisation and drift: start 40, 100, -65 dB (whole recording), 20, 300, -55 dB (seconds 1 and 2),
        10, 300, -45 dB (first second alone); change of position 40, 1000, -55 dB, 20, 1000, -45 dB and 10, 1000, -45 dB.
  - [x] Test: the recordings of 2.15, all paired. Start: 600 in the 40 new rooms, 300 on MIT. Change of position: 300 in 40 simulated rooms, 150 on ACE (six rooms, t distribution). Scores are the mean of the four trainings.
  - [x] Decision, paired over rooms, 95 % intervals; ahead means at least 0.2 dB with the interval above 0, *confirmed*, *contradicted*, *open* as in 2.11:
        1. *The first second of a recording belongs to the stronger network too* if it is ahead of all five filters on the new rooms and on MIT.
        2. *The first second after a change of position belongs to it too* if it is ahead of all five in the simulation and on ACE.
        3. *It keeps the lead for longer* if it is ahead of all five in the second second as well, on the new rooms and on MIT. How long: the seconds from the first one on, without a gap, in which that holds.
        4. *It does not need the filter at all* if it is ahead of all five over the seconds 3 to 10 on the new rooms and on MIT.
        Result (30.12.2026, `results/stronger_2_17.json`, smallest lead over the five filters): 1 **contradicted** (+0.84 ± 0.10 dB in the simulated rooms, -0.21 ± 0.18 dB on MIT), 2 **confirmed** (+1.52 ± 0.42 and +0.69 ± 0.34 dB on ACE), 3 **contradicted** (second 2: +0.40 ± 0.11 and -0.81 ± 0.20 dB),
        4 **contradicted** (-0.23 ± 0.15 and -1.62 ± 0.20 dB).
  - [x] What follows: if 1 and 2 are confirmed and 3 is not, "one second" is shown for two designs, and the texts say so with the smallest lead of each. If 3 is confirmed, one second is a statement about the small network only, and the README, the top of docs/2 and the texts about the paper give both numbers. If 4 is confirmed, "after that the
        filter is ahead" is one about the small network too, and the first lines of the README change. If 1 or 2 fails, the lead is a matter of the design, and that is said there as well.
        The last case applies, for the start of a recording: README, top of docs/2 and 2.17 say so. After a change of position the lead is shown for two designs.
  - [x] Reported, decides nothing: the curves of the training and the gain of the last quarter of it (still rising means that the result is a lower limit); both networks second by second; the gain on the training rooms against the validation rooms; the time each network needs on one CPU thread.
  - [x] Tests: the wrapper on a made-up network, the order and the lengths of the recordings, both decisions (0.5 dB, 0.2 dB) and the four questions on made-up scores. They run without the authors' code.
  - [x] **Not planned, added after the results** (`--look`, `results/stronger_2_17_look.json`): the first second by the SI-SDR of its input, because MIT came out unlike the simulation; three outputs of the GPU computed again on the laptop; our network against the filters that SpatialNet guides, and those against the filters that ours guides.
        SpatialNet is the better one below 10 dB in both sets and makes nearly dry recordings worse, which are most of MIT. Whether training with such recordings changes that is not tested.
  - [ ] Known weak points: a stronger network with one microphone may exist, this is one candidate with one recipe. Its paper trains with far more audio (about 4400 h in pieces of 4 s). The rooms are simulated, so on MIT and ACE both networks meet rooms of another kind. The test recordings are not new. SI-SDR only.
  - [ ] Not part of this step: moving speakers (2.14) and noise. If the network is stronger, the recordings of 2.14 are worth a step of their own.
  - [x] To download, after Johann's yes: the five files (47 kB, GitHub, MIT) and, in Colab only, `train-clean-100` (6.4 GB, CC BY 4.0). Nothing of it goes into the repository.
        Cost, estimated: the paper counts 20.4 G operations per second of audio at 8 kHz, about twice that here. So 5 h of GPU for each training of the other network and less than 1 h for ours, one of each first, three more of each only as said above: 6 to 24 h. On the laptop 5 to 8 h for the filters of each network.
- [x] 2.18 **Does the stronger network lead while the speaker keeps moving?** For our network that stayed open: in the brisk recordings of RealMAN it is 0.25 ± 0.29 dB ahead of the best filter made for moving speakers (2.14). Online SpatialNet is stronger (2.17), so it gets the same recordings and the same opponents.
      **Result (2.1.2027, `results/moving_2_18.json`, docs 2.18): yes.** Questions 1, 2 and 4 confirmed, 3 open. Smallest lead over the six filters, after the correction: +0.85 ± 0.27 dB (RealMAN, brisk), +1.08 ± 0.29 and +0.65 ± 0.34 dB (TAU-SRIR, 1.0 and 0.3 m/s), +0.64 ± 0.45 dB (RealMAN, slow), +0.13 ± 0.41 dB (TAU-SRIR, 0.1 m/s).
      Standing, the filter it guides is ahead by 0.51 ± 0.37 and 0.88 ± 0.65 dB. Movement costs SpatialNet 0.43 ± 0.12 dB and ours 0.13 ± 0.07 dB. Without the correction the answers are the same. Our network leads the filters guided by SpatialNet by at least 0.39 dB in the brisk recordings, so its number stays 0.25 ± 0.29 dB.
      Nothing is trained. Fixed on 31.12.2026, before SpatialNet has seen any recording of a moving speaker:
  - [x] Looked at before planning, only stored numbers: the input. SpatialNet makes nearly dry recordings worse and is better than ours below 10 dB (2.17). In the seconds 11 to 20 the input has a median of 7.3 dB in the brisk, 7.2 dB in the slow and 6.5 dB in the standing recordings of RealMAN (7, 10 and 13 % of them above 10 dB, none above 15 dB)
        and of 4.4 to 4.5 dB on TAU-SRIR (2 to 4 % above 10 dB). So what went wrong on MIT should not decide here. For a speaker who stands still SpatialNet is ahead of ours by 0.42 (MIT) and 0.67 dB (ACE) in the seconds 3 to 10. A lead is therefore possible, but the filters that it guides may gain as well.
  - [x] Networks: the four trainings of SpatialNet from 2.17 as they are, all four count. For ours the stored scores of 2.13 and 2.14.
  - [x] Recordings, targets, groups and seconds (11 to 20) are those of 2.14: RealMAN (150 standing, 92 slow, 149 brisk) and TAU-SRIR (140 at each of 0, 0.1, 0.3 and 1.0 m/s in seven rooms). The inputs are made on the laptop, where they are scored, and packed for the GPU (16 bit, one scale for each recording), so nothing is simulated twice.
        Before scoring, every output must belong to its recording (check of 2.17), and the SI-SDR of the inputs must be the stored one.
  - [x] Opponents, six filters, one microphone, output after the update: online WPE (2.13) and the Kalman filter (2.14), both with the power of the input; the same two ideas guided by our network (2.13, 2.14), all four with their stored scores; and the same two guided by SpatialNet.
        The last two are set for each speed on the 40 validation recordings of 2.10, guided by the first training: constant forgetting with the grid of 2.13 (40, 20, 10 taps, six factors from 0.95 to 0.9999), Kalman with the one of 2.14 (-45 to -75 dB, 40, 20, 10 taps), each extended once if the best lies at an end (60 or 5 taps, 10 dB).
        Varying forgetting is not tried again, it was 0.5 dB behind in 2.14. The filters see the finished output at the level of the target, as in 2.17. Each group gets the settings of the matching speed, which no device knows: an upper limit for the filters.
  - [x] Added on 1.1.2027, before SpatialNet had heard any of these recordings: **guided filters lose by the finished output, and that would help the network.** Seen in a rehearsal with our network, where the mask is known. With its finished output as the guide instead of the mask the two filters lose 0.19 ± 0.10 and 0.21 ± 0.09 dB in the
        brisk recordings of RealMAN (39 of them, first training), 0.12 and 0.17 dB in the slow ones, next to nothing in the standing ones and 0.0 to 0.1 dB on TAU-SRIR. That is as much as the margin. The overlapping frames of the output fill the gaps that the mask leaves, so the weights of the filter lose contrast.
        So the filters guided by SpatialNet get one more setting, an exponent of 1, 1.5, 2 or 3 on the ratio of the two spectra, which makes the gaps deep again. It is chosen last, on the validation recordings, for the best setting of each filter and speed. With our network, at the settings of 2.13 and 2.14, the loss that is left is measured at every exponent
        (`--guide`: the first three recordings of every room and group of RealMAN, the first three items of every room of TAU-SRIR). What a filter still loses at the chosen exponent is taken off the lead of SpatialNet over that filter in that group before the decision; a gain is not credited. The decision without this is reported next to it.
        - [x] Measured on 1.1.2027 (`results/moving_2_18_guide.json`, 30 min). Left at the exponents 1, 1.5, 2 and 3 in the brisk recordings of RealMAN: 0.19, 0.17, 0.16 and 0.14 dB for DNN-WPE, 0.21, 0.13, 0.08 and 0.07 dB for the Kalman filter (half widths 0.06 to 0.15 dB); in the slow ones 0.09 to 0.12 and 0.13 to 0.19 dB.
              Standing, both filters gain from 1.5 on. On TAU-SRIR at most 0.11 dB is lost, at any speed and exponent. So the exponent helps the Kalman filter, but hardly DNN-WPE.
  - [x] Outputs of all four trainings made on 1.1.2027 (T4 instead of L4, 3.8 h). Every set is complete and belongs to its inputs; the first 2 s of six outputs computed again on the laptop differ by 75 to 83 dB below the output (`results/moving_2_18_again.json`).
  - [x] The two filters guided by SpatialNet, set on 1.1.2027 on the validation recordings, before any test recording was scored (`results/moving_2_18_settings.json`, 166 settings, 1.4 h). At 0, 0.1, 0.3 and 1.0 m/s: constant forgetting 60 taps, 0.999, exponent 3; 40, 0.99, 2; 20, 0.99, 1; 40, 0.999, 2.
        Kalman filter 60 taps, -65 dB, exponent 1.5; 20, -55, 2; 20, -55, 2; 20, -55, 1.5. The exponent is worth at most 0.11 dB there. By the rule above this is taken off the lead of SpatialNet over DNN-WPE and over the Kalman filter: 0.19 and 0.08 dB (RealMAN, brisk), 0.11 and 0.13 dB (slow), 0.09 and 0.05 dB (TAU-SRIR, 1.0 m/s),
        0.01 and 0 dB (0.3 m/s), 0.03 and 0 dB (0.1 m/s), nothing when standing still.
  - [x] Decision, seconds 11 to 20, the four trainings averaged, paired over rooms, 95 % intervals with the t distribution; ahead means at least 0.2 dB with the interval above 0, *confirmed*, *contradicted*, *open* as in 2.11:
        1. *A network can lead while the speaker moves briskly* if SpatialNet is ahead of all six filters in the brisk recordings of RealMAN.
        2. *That holds in other measured rooms too* if it is ahead of all six on TAU-SRIR at 1.0 and at 0.3 m/s.
        3. *It leads when the movement is slow, too* if it is ahead of all six in the slow recordings of RealMAN and on TAU-SRIR at 0.1 m/s.
        4. *Movement costs the stronger network more than ours* if its gain falls by at least 0.2 dB more than ours from 0 to 1.0 m/s on TAU-SRIR, where all speeds have the same sentences. It was made for long streams and may learn the place of the speaker; ours does not learn the room (2.7) and loses 0.13 ± 0.07 dB.
  - [x] What follows: if 1 and 2 are confirmed, the first lines of the README, the top of docs/2 and the texts about the paper say that a lead for a moving speaker exists, but takes the stronger network. If only 1 is, the same with "in the recordings of RealMAN" and the result on TAU-SRIR next to it.
        If 1 is open or contradicted, no lead for a moving speaker is shown for either design, all texts say that, the paper rests on the first second after a change of position, and neither a third network nor further filters are tried for this question. Where a filter is ahead, it is named, and a lead on TAU-SRIR alone is reported as just that.
        The answer for our network (2.14) stays open either way. If its lead over a filter guided by SpatialNet is smaller than 0.25 dB in the brisk recordings, the texts give the smaller number.
  - [x] Reported, decides nothing: SpatialNet minus our network in every group; the standing recordings and 0 m/s; our network against the filters that SpatialNet guides, and those against the ones that ours guides; the gain by the SI-SDR of the input, with the limits of 2.17; every training alone, the rooms above 0, the median second,
        the seconds more than 5 dB below the input; the target estimated with 0.25 s; the first training against the best of twelve filters in every second (stored in 2.14).
  - [x] Tests, without the authors' code: packing gives every recording back in its place within the rounding, a wrong recording is noticed, the extension of both grids, the four questions on made-up scores, the exponent and what is taken off the lead.
  - [ ] Known weak points: the recordings are not new, only the scores of SpatialNet and of its filters on them are unknown. With 13 and 7 rooms the intervals are about 0.3 dB wide on each side, so a smaller lead stays open. Both networks were trained with speakers who stand still in simulated rooms. RealMAN moves a loudspeaker, not a person, and its target is
        estimated. SpatialNet needs 56 times the computing time of ours and is too slow for the laptop, so a lead would be one of a network that needs a GPU. SI-SDR only.
  - [ ] Not part of this step: noise, walking people, training with moving speakers or in measured rooms, and the 40 simulated rooms of 2.10, where the Kalman filters have no scores.
  - [ ] Nothing to download but the five files of the authors' code in Colab, as in 2.17. The packed inputs go to Johann's own Drive and not into the repository: TAU-SRIR is for non-commercial use only.
        Cost, estimated: 22 000 s of audio for the first training and 19 000 s for each other one, 14 times faster than real time on an L4 (measured in 2.17: 427 s for 6000 s), so 1.6 h of GPU and some minutes to prepare. About 0.4 GB up and 1.5 GB down.
        On the laptop, from the 1.9, 2.2 and 1.7 h of 2.14: settings about 2 h, RealMAN about 3.5 h, TAU-SRIR about 2.5 h, five processes, interrupted runs go on.
- [ ] 2.19 **Do the leads survive background noise?** Nothing since 2.1 has any noise in it, and a device in a room always hears some. The two results the paper rests on get noise at 10 dB: the first second after a change of position (2.15, 2.17) and the speaker who keeps moving (2.18).
      Nothing is trained. Fixed on 2.1.2027, before any recording of real noise was downloaded or heard by any method:
  - [x] Looked at before planning: made-up pink noise at 10 dB on 5 to 19 of the 40 validation recordings of 2.10, settings without noise, first trainings, no test recording.
        - Without further help the filters lose most of their gain: in the seconds 11 to 20 the better Kalman filter falls from 3.4 to 1.2 dB (standing) and from 1.5 to 0.7 dB (1 m/s), our network from 2.9 to 2.0 dB. Our network would then be ahead even when nobody moves, but only because it also takes out 2.6 dB of noise, which no WPE filter is made for. That would not be a fair win.
        - Behind a ready-made noise suppressor (UL-UNAS of 2.16) everybody gains 1 to 3 dB, and the order is the one without noise: standing +4.1 (filter) against +3.4 dB (our network), 1 m/s +3.1 against +3.4 dB, first second +2.6 against +3.2 (standing) and +2.7 dB (1 m/s), 10 recordings. In front of our network it is worth more in the seconds 11 to 20 (+3.7 to +3.8 dB), behind it more in the first second of a standing speaker.
        - Online SpatialNet, which has never heard noise, does not break down (4 s of five recordings, +1.8 dB in the first second, as ours).
  - [ ] **Both sides get the same noise suppressor.** UL-UNAS with its authors' weights (MIT, on the laptop since 2.16), frame by frame, in front of a method, behind it, or not at all. What is best for each network and each filter is chosen on the validation recordings. It waits for another 32 ms, the same for all. GTCRN was about as good in the trial and is left out, to have one choice less.
  - [ ] Networks: the four trainings of ours (2.3) and of SpatialNet (2.17), as they are, never trained with noise.
  - [ ] Recordings: those of the earlier steps, with noise added. Change of position: 300 in 40 simulated rooms and 150 on ACE (six rooms). Moving: RealMAN, 149 brisk and 150 standing (13 rooms). The targets are the ones without noise, for RealMAN estimated from the recording before the noise is added. The simulated rooms of 2.10, TAU-SRIR, MIT and the slow recordings stay out, to keep the cost down.
  - [ ] Noise, real recordings only, one microphone:
        - ACE: the corpus has noise from the same rooms and microphone positions (ambient, fan, babble; CC BY 4.0, in the archive that is already here). The three kinds in turn, always from the position after the change, so that the noise itself does not jump.
        - RealMAN: its own background noise (CC BY 4.0), microphone 0. Five of the 13 rooms have some (Cafeteria1, Cafeteria3, Classroom1, LivingRoom1, OfficeRoom2). The others get the noise that the authors of the data set use for them: classrooms from Classroom1, living rooms from LivingRoom1 and Laundry, offices from OfficeRoom3.
        - Simulated rooms: noise of BarberShop, Market, ShoppingMall and UndergroundParking2. Validation: Cafeteria2, LivingRoom9, OfficeLobby and Gym. No room of noise is in two of the three sets.
        - Level: 10 dB between the reverberant speech and the noise over the whole recording, both measured above 100 Hz, and the noise is cut off below that, because rumble would otherwise set the level. Which file goes to which recording is drawn with a fixed seed. Noise that is shorter than a recording is joined with the next file of its session, never with silence.
  - [ ] Opponents. Moving: the six filters of 2.18 (online WPE, Kalman filter; each with the power of the input, guided by our network, guided by SpatialNet). Change of position: the filters of 2.15 and 2.17, two with the power of the input and three guided by each network (set for the whole recording, for the seconds 1 and 2, for the first second alone).
        **They are set again in noise**, on the 40 validation recordings of each kind, guided by the first training: starting from the setting without noise, first the place of the noise suppressor, then one after the other forgetting or drift, taps, regularisation and, for guided filters, the floor of the weight (0.01, 0.1, 0.3), which noise may need higher; then the place of the suppressor once more.
        A value at the end of its range is extended once. For the networks only the place of the suppressor is chosen. Goals as before: the seconds the filter is set for, and the seconds 11 to 20 at 0 and 0.3 m/s. The settings are pushed before any test recording is scored.
  - [ ] Filters guided by SpatialNet see a finished output. What they lose by that is measured again in noise with our network and taken off the lead, as in 2.18 (a gain is not credited). The decision without it is reported next to it.
  - [ ] Decision, four trainings averaged, paired over rooms, 95 % intervals (t distribution below 20 rooms); ahead means at least 0.2 dB with the interval above 0, *confirmed*, *contradicted*, *open* as in 2.11:
        1. *The first second after a change of position belongs to networks in noise, too* if it does for both designs: each is ahead of the two filters with the power of the input and of the three that it guides itself, in the simulated rooms and on ACE. Each design is also reported alone.
        2. *The stronger network leads a moving speaker in noise, too* if SpatialNet is ahead of all six filters in the brisk recordings of RealMAN.
        3. *When nobody moves, a filter stays ahead in noise* if the filter that is best on the validation recordings at 0 m/s is ahead of both networks in the standing recordings of RealMAN.
  - [ ] What follows: if 1 and 2 are confirmed, README, docs/2 and the texts about the paper say that both leads hold at 10 dB of noise too, and "no noise" goes from the limits. If one of them is open or contradicted, that lead gets "without noise" wherever it is stated, also in the first lines of the README,
        and the next step would be to train both networks with noise, for that question only. If 3 is contradicted, "the filter is ahead from the third second on" gets the same restriction. A lead that exists only without the noise suppressor is not called one.
  - [ ] Reported, decides nothing: every method without the suppressor, and the suppressor alone; the gain on the speech alone (filter or mask found with noise, applied to the recording without it; for SpatialNet the ratio of the spectra); ACE by kind of noise; RealMAN rooms with their own noise against the others; the seconds 1 to 10 of the recordings with a change, which are a start;
        our network in the brisk recordings; every training alone, rooms above 0, the median second, seconds more than 5 dB below the input.
  - [ ] Tests: the level of the noise above 100 Hz; noise and speech add up to the input; no file of noise in two sets; every noise file is long enough or joined; the search finds the best setting of a made-up function; the three questions on made-up scores.
  - [ ] Known weak points: one level of noise. The networks have never heard noise, so a lost lead would say little about networks trained with it. Noise and speech were not recorded at the same time, and eight of the 13 rooms of RealMAN get noise from another room. The order in which the settings are searched may miss the best combination. The speech recordings are not new.
        The suppressor was trained by others on data that may contain the speakers of LibriSpeech. It brings 32 ms more delay. Filters that model the noise themselves (alternating Kalman filters, Braun and Habets 2018) are not tested, nor is one trained together with a network for noise (Lemercier et al. 2022, arXiv 2204.02741). SI-SDR only.
  - [ ] To download, after Johann's yes: about 0.5 GB of noise, at most 24 single files for each of 15 rooms of RealMAN. ACE and the noise suppressor are already here. Nothing of it goes into the repository.
        Cost, estimated: 125 000 s of audio for SpatialNet with and without the suppressor in front, 2.5 h on an L4 or 6 h on a T4. On the laptop about 4 h for the settings, 1 h for the loss of the guided filters and 6 h for the tests, five processes, interrupted runs go on.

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
- [x] 5.2 CUDA kernel, first naive, then with shared memory tiling. Correctness against 5.1.
  - [x] Written (`kernels/fdtd_cuda.cu`), tests in `tests/test_kernels.py`, Colab notebook.
  - [x] Built and timed on a Tesla T4 (Colab). The tiled version is 1.4 to 1.5 times slower than the naive.
  - [x] Correctness tests on a T4: naive and tiled within 1e-5 of the C++ kernel (`results/kernels_cuda_test.txt`).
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
