# Milestone 2: speech dereverberation

[Back to the README](../README.md). Commands run from the repository root; result files are in `results/`.

A causal mask network of about 1 M parameters, trained on simulated rooms, against two classical methods: in the
solver's band (2.1, 2.2), in the full band through a hybrid RIR (2.3) and on measured rooms (2.4). It does not beat
WPE anywhere except for a tie on four measured rooms. Against a WPE that is causal like the network (2.5), it wins from a
cold start, is level once that filter has heard 1 s of speech, and loses from 2 s on.

## 2.1 Band-limited dereverberation, classical baselines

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
interval over rooms. Measured again after the direct-sound fix (see [corrections](1-solver.md#corrections)); before it, WPE gained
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

## 2.2 A learned mask model against the baselines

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
laptop CPU in 70 minutes, used RIRs with the direct-sound flaw (see [corrections](1-solver.md#corrections)). Weights are not in the
repository; the command below reproduces them up to the randomness of the GPU. How much the result varies
with the seed has not been measured.

**Evaluation without PyTorch.** Windows blocked PyTorch's unsigned library on the laptop at the time, so the scores of 2.2 to 2.4 and 5.4 were computed with the same network in numpy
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
  causal, where WPE needs the whole item. The fair comparison for a real-time use is online WPE, see 2.5.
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

## 2.3 Full band through a hybrid RIR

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

## 2.4 Measured rooms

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

![SI-SDR gain of WPE, the mask network and late-reverb subtraction on simulated and measured rooms](../results/dereverb_2_4.svg)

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

## 2.5 The causal opponent: online WPE

**Why.** In 2.2 to 2.4 the network is causal, but WPE estimates its filter from the whole recording. For use in
real time, the fair opponent is a WPE that knows only the past.

**Method.** `online_wpe` in `src/awm/dereverb.py` estimates the same filter recursively (recursive least squares), frame
by frame. Each frame is dereverberated with the filter from the frames before it. The latency is one STFT window (32 ms),
like the network's. The tests check the recursion against the direct solution of the least-squares problem
and against `nara_wpe`'s own online step, and that no output depends on later input. Two details matter for a
fair comparison:

- The library's online step counts the delay from one frame further back than its offline WPE. Here both count alike.
- The filter starts from nothing. A 3 s item cut out of a recording gives it no time to adapt, a device that is
  already running does. So every method is scored twice on the same 3 s: on its own (cold start), and after 10 s of
  the same speaker in the same room. Only the 3 s count in both cases.

**Settings**, chosen on the validation rooms before any test room was scored:

```bash
python scripts/tune_online_wpe.py --n-items 60     # coarse search over the forgetting factor, 3.5 min
python scripts/tune_online_wpe.py --taps 10 20 40 --alpha 0.9999 --power-frames 3 5 --regularisation 1 30 100 300 --offline-psd-context 0 1 2 5 --out results/online_wpe_val.json
python scripts/tune_online_wpe.py --full-band --taps 20 --alpha 0.9999 --power-frames 3 5 --regularisation 30 100 --offline-psd-context 0 1 2 5 --out results/online_wpe_val_full.json
python scripts/tune_online_wpe.py --n-items 60 --context 10 --taps 20 40 60 --alpha 0.9999 --power-frames 5 10 --regularisation 1 10 30 --offline-psd-context 0 1 2 5 --out results/online_wpe_val_context.json
```

- Cold start: 20 taps, power averaged over 3 frames, regularisation 100, +1.70 dB. With the library's regularisation
  of 1, the best setting reaches +0.31 dB: 3 s are too little data for an unrestrained filter.
- After 10 s: 40 taps, 5 frames, regularisation 30, +3.77 dB. The choice is not critical. All settings with 40 or 60
  taps lie between +3.77 and +3.88 dB.
- The same search showed that the offline WPE gains from a smoother power estimate on the validation rooms: averaged over 3
  frames instead of 1 it reaches +3.34 instead of +2.89 dB. It is used in this section. On the test rooms the
  advantage did not hold up, see below.

```bash
python scripts/eval_dereverb.py --split test --n-items 300 --full-band --wpe-psd-context 1 --online-wpe --model runs/crn_2_3.pt --engine numpy --jobs 5 --out results/dereverb_2_5_test_full.json
python scripts/eval_dereverb.py --split test --n-items 300 --full-band --wpe-psd-context 1 --online-wpe --context 10 --online-taps 40 --online-power-frames 5 --online-regularisation 30 --model runs/crn_2_3.pt --engine numpy --jobs 5 --out results/dereverb_2_5_test_full_context.json
python scripts/eval_dereverb.py --split test --n-items 300 --wpe-psd-context 1 --online-wpe --model runs/crn_2_2.pt --engine numpy --jobs 5 --out results/dereverb_2_5_test_band.json
python scripts/plot_dereverb.py --step 2.5
```

The measured rooms use the same commands with `--measured data/measured/air.npz` or `mit.npz` (result files
`dereverb_2_5_{air,mit}_{band,full,full_context}.json`). No setting was changed for them. A run after 10 s of speech takes 20 min on
the laptop with 6 processes.

![SI-SDR gain of online WPE, the mask network and WPE, for a cold start and after 10 s of speech](../results/dereverb_2_5.svg)

SI-SDR gain over the input in dB, the same 300 items per set as in 2.2 to 2.4, means over rooms. In brackets: items worse than
the input.

Full band, from a cold start:

| Method | Simulated (20 rooms) | AIR (4 rooms) | MIT (139 places) |
|---|---|---|---|
| Online WPE (causal) | +1.29 ± 0.63 (63) | +1.31 ± 0.39 (19) | +0.45 ± 0.34 (86) |
| Mask CRN (causal) | +2.08 ± 0.44 (9) | +2.24 ± 0.66 (2) | +1.14 ± 0.20 (36) |
| WPE, power over 3 frames | +2.64 ± 0.75 (46) | +2.49 ± 0.37 (3) | +2.40 ± 0.32 (29) |
| CRN minus online WPE, paired | +0.79 ± 0.33 | +0.93 ± 0.65 | +0.70 ± 0.23 |

Full band, after 10 s of speech:

| Method | Simulated (20 rooms) | AIR (4 rooms) | MIT (139 places) |
|---|---|---|---|
| Online WPE (causal) | +3.28 ± 0.68 (27) | +2.89 ± 0.48 (0) | +3.23 ± 0.28 (18) |
| Mask CRN (causal) | +2.18 ± 0.44 (10) | +2.33 ± 0.70 (1) | +1.23 ± 0.19 (32) |
| WPE, power over 3 frames | +3.59 ± 0.71 (24) | +3.07 ± 0.52 (0) | +3.54 ± 0.32 (12) |
| CRN minus online WPE, paired | -1.10 ± 0.43 | -0.57 ± 1.15 | -2.00 ± 0.23 |

Below 1.1 kHz, from a cold start:

| Method | Simulated (20 rooms) | AIR (4 rooms) | MIT (139 places) |
|---|---|---|---|
| Online WPE (causal) | +1.36 ± 0.60 (60) | +1.31 ± 0.40 (20) | +0.47 ± 0.34 (87) |
| Mask CRN (causal) | +2.06 ± 0.44 (9) | +1.52 ± 0.12 (3) | +0.98 ± 0.20 (49) |
| WPE, power over 3 frames | +2.77 ± 0.73 (42) | +2.47 ± 0.36 (4) | +2.36 ± 0.32 (30) |
| CRN minus online WPE, paired | +0.71 ± 0.31 | +0.21 ± 0.31 | +0.52 ± 0.23 |

**How long the filter needs** (`scripts/adaptation_time.py`, 23 min): the same 300 simulated items in the full band, with 0 to 5 s of
speech before the scored 3 s, and one setting of the filter kept throughout.

```bash
python scripts/adaptation_time.py --out results/adaptation_2_5.json --figure results/adaptation_2_5.svg
```

![SI-SDR gain of online WPE with two settings and of the mask network against the seconds of speech heard before](../results/adaptation_2_5.svg)

| Speech before the scored 3 s | 0 s | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|---|
| Online WPE, cold-start setting | +1.29 ± 0.63 | +2.25 ± 0.47 | +2.59 ± 0.45 | +2.74 ± 0.45 | +2.92 ± 0.45 |
| Online WPE, setting for 10 s | -0.34 ± 1.19 | +1.70 ± 0.86 | +2.45 ± 0.75 | +2.74 ± 0.73 | +3.03 ± 0.72 |
| Mask CRN | +2.08 ± 0.44 | +2.17 ± 0.45 | +2.17 ± 0.44 | +2.17 ± 0.44 | +2.18 ± 0.44 |
| Cold-start setting minus CRN, paired | -0.79 ± 0.33 | +0.09 ± 0.29 | +0.42 ± 0.31 | +0.57 ± 0.33 | +0.75 ± 0.34 |
| 10 s setting minus CRN, paired | -2.41 ± 0.79 | -0.46 ± 0.51 | +0.28 ± 0.42 | +0.57 ± 0.43 | +0.85 ± 0.44 |

What the numbers show:

- **From a cold start the network beats the causal WPE**, in the full band by 0.79 ± 0.33 dB on the simulated rooms (18 of
  20) and by a similar margin on both measured sets. It also fails less often: 9 against 63 simulated items end up worse than the
  input. In STOI the lead is small (0.928 against 0.914 on the simulated rooms, 0.972 against 0.971 on MIT). Below 1.1 kHz the lead on AIR
  is within the uncertainty.
- **Once the filter has adapted, the order is reversed, on MIT by even more than in the simulation.** After 10 s of speech the online WPE is
  1.10 ± 0.43 dB ahead on the simulated rooms (17 of 20) and 2.00 ± 0.23 dB on MIT (129 of 139 places). It is then only 0.2 to 0.3 dB
  behind the WPE that sees everything. The network gains 0.1 dB from the same 10 s: it does not learn the room while it runs.
- **On AIR the case after 10 s is open**: 0.57 ± 1.15 dB for the filter, which wins in three of the four rooms and loses in the fourth.
- **The filter needs only 1 to 2 s of speech to catch up.** With the cold-start setting it is level with the network after 1 s and ahead
  after 2 s, in 17 of 20 rooms. So the network's lead is confined to the very start of a recording.
- **One setting looks sufficient for a device.** On these rooms the cold-start setting is better or level up to 3 s, and after 5 s it is only 0.10 ± 0.30 dB behind the
  setting made for long recordings.
- **The smoother power estimate is no clear improvement for the offline WPE.** Against the setting of 2.1 it changes the
  gain by +0.18 ± 0.30 dB on the simulated test rooms, +0.28 ± 0.24 dB on AIR and -0.22 ± 0.15 dB on MIT. It helps where the input is
  reverberant (+0.5 dB below 10 dB input SI-SDR on the simulated rooms) and hurts where it is nearly dry (-1.4 dB
  above 15 dB). The comparisons in 2.2 to 2.4 stand with either setting.

Limits of these numbers:

- The measured rooms after 10 s were scored in the full band only, and the time of the change on the simulated rooms only.
- Speaker and microphone do not move during the 10 s. In a real room they do, and the filter has to adapt again.
- The network was trained on 3 s items. Training on longer ones might teach it to use the past.
- In the tables for 10 s the online WPE has its own setting. The run with one setting throughout ends at 5 s.
