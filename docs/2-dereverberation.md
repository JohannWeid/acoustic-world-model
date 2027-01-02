# Milestone 2: speech dereverberation

[Back to the README](../README.md). Commands run from the repository root; result files are in `results/`.

A causal mask network of about 1 M parameters, trained on simulated rooms, against two classical methods: in the
solver's band (2.1, 2.2), in the full band through a hybrid RIR (2.3) and on measured rooms (2.4). It does not beat
WPE anywhere except for a tie on four measured rooms. Against a WPE that is causal like the network (2.5), it wins the first second of a
recording and is behind from the third on. A filter guided by the network (2.6) does not
make up for the first second, but is the best method from the third on. Training the network on recordings of 21 s does not teach it to use
what it heard before (2.7). When the speaker changes position, the filter has to start over and the network leads again (2.8, 2.9).
**Both leads last one second**: there the network stays ahead even of filters whose settings were chosen for the first seconds, by 0.4 to 0.9 dB. In the second one
such a filter is level or ahead (2.15). When the speaker moves all the time, the filters lose about half of their gain or more. **The lead of the network is then one over filters with constant forgetting only**: in the simulation from 0.3 m/s on (2.10) and in real
recordings of a moving loudspeaker, by 0.83 dB over online WPE and 0.42 dB over the guided filter (2.12), but not in seven measured rooms (2.11). Over a guided filter made for moving speakers it is 0.25 ± 0.29 dB in the real recordings, which is open (2.14).
**A lead for a moving speaker exists, but it takes a stronger network.** Online SpatialNet, trained in the same way and 56 times as slow on a CPU, is ahead of all six filters, by at least 0.85 ± 0.27 dB in the real recordings and 0.65 ± 0.34 dB in the seven measured rooms from 0.3 m/s on (2.18).
**How much of this belongs to networks in general?** A second design, stronger in simulated rooms by 1.3 dB and trained on simulated rooms as well, also leads in the first second after a change of position, but at the start of a recording only in simulated rooms: on the measured MIT places it gains nothing in the first second (2.17).
So the lead at the start is one of my network, not of networks. Three published networks, made against noise first, remove too little reverberation to be compared (2.16).
These are the numbers of 2.13 to 2.15: up to 2.12 both filters were weaker than they could be, and the leads of the network over them too large. The conclusions hold for [four trainings](#four-trainings-instead-of-one)
of the network.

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
repository; the command below reproduces them up to the randomness of the GPU. The numbers of this section belong to
this one training (seed 1). Three more trainings are in [their own section](#four-trainings-instead-of-one).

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
- One architecture, with no tuning of size, loss or learning rate beyond the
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
- An architecture changed from 2.2 to stay at about 1 M parameters. Whether a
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
Means and ± as before, over rooms or places. AIR has only 4 rooms, so its intervals are not reliable (with the t distribution, right for so few rooms, they are 1.6 times as wide);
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
  have not found out. It is not the seed: over the whole band all four full-band trainings (+2.07 to +2.24 dB) are ahead of all four
  solver-band trainings (+1.41 to +1.65 dB). On MIT the two are close (+1.14 and +0.98 dB).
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
  and from +1.04 to +1.14 dB. Four trainings with the correct alignment tell most of this apart from chance: only the old
  +1.08 dB on AIR lies outside their range (+1.41 to +1.65 dB), the other three old values lie inside. There was only one
  training with the old alignment.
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

> Online WPE puts out each frame before its update here, which is weaker than it could be ([2.13](#213-were-the-filters-at-their-best)). This section was not measured again.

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
  behind the WPE that sees everything. The network gains 0.1 dB from the same 10 s: it does not learn the room while it runs. It was
  trained on items of 3 s, though, so this could have been a result of the training. Section [2.7](#27-training-on-long-recordings) tests that: it is not.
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
- The network was trained on 3 s items. Training on 21 s does not teach it to use the past (2.7).
- The network's numbers in this section come from one training. Section 2.6 repeats the comparison second by second with four.
- In the tables for 10 s the online WPE has its own setting. The run with one setting throughout ends at 5 s.

## Four trainings instead of one

**Why.** Every number of the network in 2.2 to 2.5 comes from one training. Another random start gives other weights, and a
difference of 0.4 dB to WPE could be luck.

**Method.** Both models were trained three more times on a T4 (seeds 2, 3 and 4; `notebooks/colab_seeds.ipynb`), with all other settings
read from the log of the first run. The rule was written into [PLAN.md](../PLAN.md) (step 2.2) before the trainings started: the same
300 items per set as before, all four seeds reported, none left out. The scores of seed 1 reproduce the earlier files to within
0.0002 dB.

```bash
python scripts/train_seeds.py --seeds 2 3 4 --device cuda --workers 2 --keep DIR   # 75 min on a T4
python scripts/eval_dereverb.py --split test --n-items 300 --full-band --wpe-taps 40 --wpe-delay 6 --online-wpe --model runs/crn_2_3.pt runs/crn_2_3_seed2.pt runs/crn_2_3_seed3.pt runs/crn_2_3_seed4.pt --engine numpy --jobs 4 --out results/seeds_2_3_test.json
python scripts/summarise_seeds.py results/seeds_2_3_test.json results/seeds_2_3_air.json results/seeds_2_3_mit.json results/seeds_2_2_test.json results/seeds_2_2_air.json results/seeds_2_2_mit.json --out results/seeds_summary.json
```

The other five files use the same command with `--measured data/measured/air.npz` or `mit.npz`, and without `--full-band` and with the
`crn_2_2` models for the solver band.

SI-SDR gain in dB from a cold start. ± is the 95 % interval over rooms, "sd" the standard deviation over the four trainings:

| | Simulated, full band | AIR, full band | MIT, full band | Simulated, solver band | AIR, solver band | MIT, solver band |
|---|---|---|---|---|---|---|
| CRN, seed 1 (reported above) | +2.08 | +2.24 | +1.14 | +2.06 | +1.52 | +0.98 |
| CRN, seed 2 | +2.12 | +2.16 | +1.10 | +2.01 | +1.41 | +0.81 |
| CRN, seed 3 | +2.13 | +2.11 | +1.01 | +1.95 | +1.53 | +0.84 |
| CRN, seed 4 | +2.15 | +2.07 | +0.94 | +2.11 | +1.65 | +1.03 |
| **CRN, mean of the four** | **+2.12 ± 0.43** (sd 0.03) | **+2.15 ± 0.69** (sd 0.07) | **+1.05 ± 0.19** (sd 0.09) | **+2.03 ± 0.43** (sd 0.07) | **+1.53 ± 0.22** (sd 0.10) | **+0.92 ± 0.19** (sd 0.10) |
| CRN minus WPE, paired | -0.35 ± 0.32 | -0.06 ± 1.16 | -1.57 ± 0.20 | -0.48 ± 0.33 | -0.67 ± 0.66 | -1.65 ± 0.20 |
| CRN minus online WPE, paired | +0.83 ± 0.34 | +0.84 ± 0.71 | +0.60 ± 0.23 | +0.68 ± 0.31 | +0.22 ± 0.33 | +0.45 ± 0.23 |

What the numbers show:

- **The conclusions do not depend on the seed.** In both bands all four trainings are behind WPE on the simulated rooms and on MIT, and ahead of the
  cold-started online WPE on all three sets, on AIR in the solver band within the uncertainty. On AIR in the full band they stay level with
  WPE (+0.03 to -0.14 dB).
- **The rooms matter more than the training.** The gains spread by 0.03 to 0.10 dB over the trainings (standard deviation). The intervals
  over rooms are 2 to 15 times as wide.
- **Seed 1 was a lucky one on MIT, by little.** It has the best full-band gain there (+1.14 against +1.05 dB on average).
- The spread is larger on the measured sets (0.07 to 0.10 dB) than on the simulated rooms (0.03 and 0.07 dB): the trainings agree more on
  rooms like those they were trained on.

Limits: four trainings give a rough standard deviation. All of them share the training rooms and speakers, so the choice
of these 160 rooms is not covered. The tables by frequency band, RT60 and item in 2.2 to 2.4, 5.4, and the numbers after 1 to 10 s of speech in 2.5
belong to seed 1. Section 2.6 follows all four over 10 s.

## 2.6 The network helps the filter

> The two WPE filters put out each frame before their update here, which is weaker than they could be. [2.13](#213-were-the-filters-at-their-best) measures the 40 new rooms and MIT again with stronger filters: the answers stay, the lead of the network in the first second shrinks
> from 2.28 to 2.05 dB (online WPE) and from 1.26 to 0.90 dB (DNN-WPE) on the new rooms. Over the best guided filter set for the first seconds it is 0.45 dB, and in the second second such a filter is ahead ([2.15](#215-the-first-seconds-against-filters-set-for-them)).

**Why.** 2.5 suggests starting with the network and handing over to the filter. The published way out of the filter's slow start is
another one: let the network help the filter. If that closes the gap, a hand-over has no point.

**Methods**, all causal, with one STFT window (32 ms) of latency, and no new training:

- **Mask network** (2.3) and **online WPE** (2.5) on their own.
- **DNN-WPE** ([Kinoshita et al. 2017](https://doi.org/10.21437/Interspeech.2017-733)): the same filter, weighted with the power of the
  network's output instead of the power of the reverberant input.
- **Online FCP**, forward convolutive prediction ([Wang et al. 2021](https://arxiv.org/abs/2108.07376)): the filter predicts the late
  reverberation from past frames of the network's output instead of the reverberant past.

`dnn_wpe` and `online_fcp` in `src/awm/dereverb.py` share the recursion of `online_wpe`. The tests compare online FCP with the
direct solution of its least-squares problem and DNN-WPE under a mask of ones with online WPE, and check that the network's frames line up
with the filter's and that no output depends on later input.

**Rule.** Fixed in [PLAN.md](../PLAN.md) before any test room was scored. Items are 10 s of running speech, every method starts from
nothing. Scored is the SI-SDR gain in ten windows of 1 s, pauses left out, with all four trainings of 2.3. *The gap is closed* if a helped
filter is in no window more than 0.2 dB below the better of network and online WPE, on the simulated rooms and on MIT. *A hand-over is worth
building* only if an oracle that picks the better output in every window is on average at least 0.3 dB above the best fixed switching time.

**A correction after the first test run.** One of the four trainings behaved differently in the first second. The cause was mine: the networks
were trained with SI-SDR, which ignores the level, and their outputs are too quiet by a factor of 1.09 to 1.50, different for each training. The
helped filters took the missing level for reverberation. Now one factor per network, measured on the validation rooms, restores the level.
The settings of the two helped filters were searched again on the validation rooms and the test was repeated. The first run is kept in
`results/time_course_2_6_*_unmatched.json`. It leads to the same decisions: there, DNN-WPE gains 2.69 dB on the simulated rooms over the 10 s (now
2.71) and online FCP 2.31 dB (now 2.12: the new setting is better on the validation rooms, not on the test rooms).

**Settings** on 40 validation items, one per method for the whole 10 s, chosen by the mean gain over the ten windows. All use 40 taps, a delay of 6
frames and a forgetting factor of 0.9999:

| Method | Power frames | Regularisation | Other | Mean gain | First second |
|---|---|---|---|---|---|
| Online WPE | 5 | 100 | | +3.03 dB | +0.28 dB |
| DNN-WPE | 3 | 1000 | power at least 0.01 of the input's | +3.00 dB | +0.92 dB |
| Online FCP | 8 | 3 | network output scaled by 0.3 | +3.05 dB | +0.10 dB |
| Mask network | | | | +2.65 dB | +2.08 dB |

- Online FCP as published uses the output at its full level. That gives +2.57 dB, with +1.00 dB in the first second. Scaled down, the
  filter fits a part of the wanted signal too and behaves more like WPE.
- No setting of any search gains more than 1.10 dB in the first second. The choice of settings does not explain the gap there.
- The best fixed switching time from the network to online WPE is 2 s.

```bash
python scripts/tune_assisted_filter.py --n-items 40 --jobs 6 --out results/assisted_filter_val_coarse.json
python scripts/tune_assisted_filter.py --n-items 40 --jobs 6 --taps 40 --wpe-power-frames 5 --wpe-regularisation 100 --dnn-power-frames 3 --dnn-regularisation 300 500 1000 2000 --fcp-delay 6 --fcp-power-frames 3 8 --fcp-regularisation 3 10 30 100 --fcp-share 1.0 0.7 --out results/assisted_filter_val_level.json   # 11 min
python scripts/tune_assisted_filter.py --n-items 40 --jobs 6 --taps 40 --wpe-power-frames 5 --wpe-regularisation 100 --dnn-power-frames 3 --dnn-regularisation 1000 --fcp-delay 6 --fcp-power-frames 8 --fcp-regularisation 1 3 10 --fcp-share 0.15 0.3 --out results/assisted_filter_val_share.json
python scripts/time_course.py --split test --model runs/crn_2_3.pt runs/crn_2_3_seed2.pt runs/crn_2_3_seed3.pt runs/crn_2_3_seed4.pt --switch 2 --jobs 6 --out results/time_course_2_6_test.json   # 40 min
python scripts/time_course.py --replot results/time_course_2_6_test.json results/time_course_2_6_mit.json --figure results/time_course_2_6.svg
```

The measured rooms use `--measured data/measured/mit.npz` or `air.npz`. The files `assisted_filter_val_{coarse,edges,fcp}.json` were made before the
correction. From them only the setting of online WPE is still used, which does not depend on a network.

![SI-SDR gain of the mask network, online WPE, DNN-WPE and online FCP in each of the first ten seconds, on simulated rooms and on MIT](../results/time_course_2_6.svg)

SI-SDR gain over the input in dB, 300 items per set, means over rooms and over the four trainings:

| Simulated (20 rooms), second | 1 | 2 | 3 | 4 | 5 | 10 | all ten |
|---|---|---|---|---|---|---|---|
| Mask network | +1.81 ± 0.44 | +2.17 ± 0.43 | +2.00 ± 0.45 | +2.23 ± 0.46 | +2.14 ± 0.45 | +2.13 ± 0.46 | +2.11 ± 0.43 |
| Online WPE | -0.59 ± 0.99 | +0.89 ± 0.86 | +1.97 ± 0.61 | +2.33 ± 0.68 | +2.59 ± 0.71 | +3.22 ± 0.62 | +2.21 ± 0.67 |
| DNN-WPE | +0.59 ± 0.43 | +1.74 ± 0.52 | +2.61 ± 0.41 | +2.84 ± 0.45 | +2.97 ± 0.48 | +3.46 ± 0.40 | +2.71 ± 0.41 |
| Online FCP | -0.78 ± 1.09 | +0.89 ± 0.86 | +1.93 ± 0.59 | +2.28 ± 0.61 | +2.51 ± 0.65 | +3.10 ± 0.50 | +2.12 ± 0.63 |
| DNN-WPE minus the better of network and online WPE | -1.22 ± 0.16 | -0.43 ± 0.22 | +0.61 ± 0.27 | +0.52 ± 0.27 | +0.38 ± 0.28 | +0.24 ± 0.26 | +0.13 ± 0.17 |

| MIT (139 places), second | 1 | 2 | 3 | 4 | 5 | 10 | all ten |
|---|---|---|---|---|---|---|---|
| Mask network | +0.81 ± 0.22 | +0.99 ± 0.21 | +1.04 ± 0.17 | +1.03 ± 0.19 | +1.10 ± 0.17 | +1.01 ± 0.19 | +1.03 ± 0.17 |
| Online WPE | -2.07 ± 0.49 | -0.39 ± 0.51 | +1.58 ± 0.32 | +2.18 ± 0.38 | +2.67 ± 0.33 | +2.93 ± 0.35 | +1.87 ± 0.31 |
| DNN-WPE | -0.30 ± 0.31 | +0.72 ± 0.36 | +2.16 ± 0.26 | +2.57 ± 0.31 | +3.04 ± 0.30 | +3.25 ± 0.31 | +2.45 ± 0.25 |
| Online FCP | -2.78 ± 0.54 | -0.70 ± 0.54 | +1.28 ± 0.35 | +1.90 ± 0.41 | +2.41 ± 0.36 | +2.71 ± 0.36 | +1.57 ± 0.34 |
| DNN-WPE minus the better of network and online WPE | -1.11 ± 0.24 | -0.27 ± 0.24 | +0.58 ± 0.17 | +0.40 ± 0.16 | +0.37 ± 0.16 | +0.32 ± 0.14 | +0.15 ± 0.10 |

Combinations of two outputs, computed from the scores (gain over all ten windows):

| | Simulated | AIR (4 rooms) | MIT |
|---|---|---|---|
| Network for 2 s, then online WPE | +2.58 ± 0.57 | +2.54 ± 0.17 | +2.29 ± 0.26 |
| Oracle: the better of these two in every window | +3.15 ± 0.51 | +3.03 ± 0.29 | +2.54 ± 0.23 |
| Oracle minus fixed switch, paired | +0.57 ± 0.17 | +0.49 ± 0.38 | +0.24 ± 0.05 |
| Not planned: network for 2 s, then DNN-WPE | +2.87 ± 0.39 | +2.51 ± 0.34 | +2.59 ± 0.23 |

What the numbers show:

- **The gap at the start is not closed.** In the first second the network is 1.22 dB (simulated) and 1.11 dB (MIT) ahead of the better helped
  filter, in the second one 0.43 and 0.27 dB. By the rule, neither DNN-WPE nor online FCP passes. In the first second on MIT all three filters
  make the recordings worse on average.
- **From the third second on, the helped filter is the best method.** DNN-WPE is then 0.23 to 0.61 dB above the better of the other two on the simulated
  rooms and 0.27 to 0.58 dB on MIT. So the network is of use after the start as well, as a guide for the filter. On AIR
  DNN-WPE is level with online WPE from the third second on. That DNN-WPE improves on online WPE was known: Kinoshita et al. report it for speech
  recognition.
- **Online FCP does not help here.** It is level with online WPE on the simulated rooms, behind it on MIT, and ahead only on the four AIR rooms (by up to 0.36 dB, within
  the uncertainty).
- **A cleverer hand-over: yes in the simulation, no on MIT.** The oracle is 0.57 dB above the fixed switch on the simulated rooms and 0.24 dB on MIT,
  where the threshold was 0.3 dB. The rule did not say what to do when the sets disagree. Since the oracle also profits from
  chance differences in single windows and no real system can reach it, I take this as a no.
- **Network first, then the helped filter** is on average better than the planned switch by 0.30 ± 0.21 dB on the simulated rooms and 0.29 ± 0.10 dB on MIT, and
  level on AIR (-0.02 ± 0.22 dB). This was not in the plan; I computed it after seeing the first test run. On the validation rooms it was not ahead (+3.19
  against +3.29 dB), so it needed new rooms before it could count as a result: [checked below](#the-same-again-on-40-new-rooms).
- **The seed matters little.** Over the ten windows, the four trainings give DNN-WPE +2.69 to +2.74 dB on the simulated rooms and +2.42 to +2.47 dB on MIT.
- **When online WPE overtakes the network:** they are level in the third and fourth second on the simulated rooms, and the filter is ahead from the
  fifth on; on MIT it is ahead from the third on. In the tenth second it is
  1.08 ± 0.38 and 1.92 ± 0.30 dB ahead, close to the 1.10 and 2.00 dB that 2.5 found with one training.

Limits of these numbers:

- The network was not trained for this use, and only on 3 s items (longer ones do not help it, see 2.7). Published systems train the network for the filter it guides.
- One speaker, no noise, nobody moves. What a change of position does is measured in [2.8](#28-the-speaker-changes-position), walking in [2.10](#210-the-speaker-walks).
- One microphone. Both kinds of helped filter were proposed for several microphones as well, where they have more to work with.
- The settings come from 40 simulated validation items and one training. On such a small set, differences below about 0.1 dB between settings mean nothing.

### The same again on 40 new rooms

"Network first, then the helped filter" was found by looking at the test rooms. To check it, I simulated 40 further rooms from the same distribution, with their own noise above
the solver band, and wrote the rule into [PLAN.md](../PLAN.md) (step 2.7) before scoring them: *confirmed* if it is better than the network for 2 s, then online WPE, with
the 95 % interval of the paired difference above 0. Networks, settings, switching time and the four test speakers are those of 2.6; 600 items, 15 per room on average as before. Online FCP is left out.

```bash
python scripts/generate_rirs.py --n-rooms 400 --seed 1 --engine cpu --only-split test --out data/rirs_new.npz   # 7 s
python scripts/time_course.py --new-rooms data/rirs_new.npz --seed 1 --without-fcp --n-items 600 --switch 2 --model runs/crn_2_3.pt runs/crn_2_3_seed2.pt runs/crn_2_3_seed3.pt runs/crn_2_3_seed4.pt --jobs 4 --out results/time_course_2_7_handover.json   # 61 min
```

| 40 new simulated rooms, second | 1 | 2 | 3 | 4 | 5 | 10 | all ten |
|---|---|---|---|---|---|---|---|
| Mask network | +2.03 ± 0.24 | +2.28 ± 0.27 | +2.26 ± 0.23 | +2.28 ± 0.26 | +2.28 ± 0.24 | +2.26 ± 0.24 | +2.25 ± 0.23 |
| Online WPE | -0.26 ± 0.54 | +1.23 ± 0.52 | +2.56 ± 0.31 | +2.89 ± 0.33 | +3.20 ± 0.31 | +3.61 ± 0.34 | +2.68 ± 0.34 |
| DNN-WPE | +0.77 ± 0.27 | +1.99 ± 0.34 | +2.95 ± 0.26 | +3.21 ± 0.25 | +3.45 ± 0.27 | +3.74 ± 0.28 | +3.04 ± 0.25 |
| DNN-WPE minus the better of network and online WPE | -1.26 ± 0.11 | -0.29 ± 0.16 | +0.39 ± 0.13 | +0.33 ± 0.14 | +0.25 ± 0.12 | +0.13 ± 0.14 | +0.03 ± 0.10 |
| Network for 2 s, then online WPE | +2.03 ± 0.24 | +2.28 ± 0.27 | +2.56 ± 0.31 | +2.89 ± 0.33 | +3.20 ± 0.31 | +3.61 ± 0.34 | +3.01 ± 0.29 |
| Network for 2 s, then DNN-WPE | +2.03 ± 0.24 | +2.28 ± 0.27 | +2.95 ± 0.26 | +3.21 ± 0.25 | +3.45 ± 0.27 | +3.74 ± 0.28 | +3.19 ± 0.23 |
| The last minus the one before, paired | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.39 ± 0.13 | +0.33 ± 0.14 | +0.25 ± 0.12 | +0.13 ± 0.14 | +0.18 ± 0.10 |

- **Confirmed, but smaller:** +0.18 ± 0.10 dB over the ten seconds, where the first look had given +0.30 ± 0.21 dB. It is ahead in 26 of the 40 rooms, and with each of the
  four trainings (+0.14 to +0.21 dB). The advantage lies in the seconds 3 to 7 (+0.24 to +0.39 dB). From the eighth on it is 0.09 to 0.13 dB, at the edge of the uncertainty or within it: online WPE has nearly caught up.
- This is a check on new simulated rooms only. There are no new measured rooms, so for MIT the first look remains the only one.
- **The other results of 2.6 hold:** the network is ahead in the first two seconds (+2.28 ± 0.34 and +1.04 ± 0.31 dB against online WPE), and DNN-WPE does not close the gap
  (-1.26 ± 0.11 and -0.29 ± 0.16 dB). The oracle is +0.46 ± 0.08 dB above the fixed switch.
- **One difference:** online WPE overtakes earlier here. It is ahead of the network by 0.30 ± 0.19 dB in the third second already, where both were level on the 20 old rooms.

## 2.7 Training on long recordings

**Why.** The network does not get better while it runs, online WPE does (2.5, 2.6). But the network had only ever seen items of 3 s, so there was nothing to learn from an earlier
part of a recording. Quan and Li ([2024](https://arxiv.org/abs/2403.07675)) report for networks with six microphones that they keep improving with time once they are fine-tuned on long signals.

**Method.** The plan and the rule for the decision were written into [PLAN.md](../PLAN.md) before the training. Both ways of training use the same recordings: 21 s of running speech of one speaker in
one room. In the *long* way the network keeps its state through all 21 s. In the *control* the state is reset every 3 s. The loss is the same, the SI-SDR of each 3 s piece, so the two differ
only in what the network can remember. For each of four seeds, both start from one common network (8 epochs in the way of the control) and train for 12 more epochs. That is 117 h of audio per network, 3.5 times as much as
in 2.3, with the network, rooms and speakers of 2.3. A test checks the code on a task that can only be solved with memory.

The test uses 300 recordings of 20 s per set. No network starts with knowledge of the room, and online WPE starts from nothing too. The simulated rooms are the 40 new ones from 2.6.

```bash
python scripts/train_long.py --seeds 1 2 3 4 --device cuda --workers 2 --keep DIR   # 4.1 h on a T4
python scripts/eval_long.py --groups wpe --new-rooms data/rirs_new.npz --seed 1 --out results/long_2_7_new_wpe.json   # laptop
python scripts/eval_long.py --groups reported --new-rooms data/rirs_new.npz --seed 1 --threads 4 --batch 2 --out results/long_2_7_new_reported.json   # laptop
python scripts/eval_long.py --groups long control --device cuda --runs DIR/runs --new-rooms data/rirs_new.npz --seed 1 --out results/long_2_7_new_networks.json   # T4
python scripts/eval_long.py --combine results/long_2_7_new_wpe.json results/long_2_7_new_reported.json results/long_2_7_new_networks.json --out results/long_2_7_new.json
python scripts/eval_long.py --decide results/long_2_7_new.json results/long_2_7_mit.json --figure results/long_2_7.svg
```

For MIT, `--measured data/measured/mit.npz` takes the place of `--new-rooms data/rirs_new.npz --seed 1`. The combined files hold the scores of all parts; the parts themselves are not in the repository.

![SI-SDR gain of the two ways of training and of online WPE in each of the first 20 seconds, on 40 new simulated rooms and on MIT](../results/long_2_7.svg)

SI-SDR gain over the input in dB, means over rooms and over the four trainings:

| Simulated (40 new rooms), second | 1 | 2 | 3 | 5 | 10 | 20 | 11 to 20 |
|---|---|---|---|---|---|---|---|
| Network, long way | +2.07 ± 0.24 | +2.46 ± 0.31 | +2.38 ± 0.27 | +2.71 ± 0.32 | +2.60 ± 0.25 | +2.43 ± 0.25 | +2.48 ± 0.25 |
| Network, control | +2.16 ± 0.24 | +2.45 ± 0.31 | +2.38 ± 0.27 | +2.70 ± 0.32 | +2.58 ± 0.25 | +2.42 ± 0.25 | +2.47 ± 0.25 |
| Network of 2.3 | +1.98 ± 0.22 | +2.29 ± 0.30 | +2.22 ± 0.27 | +2.52 ± 0.32 | +2.44 ± 0.24 | +2.26 ± 0.25 | +2.31 ± 0.24 |
| Online WPE | -0.25 ± 0.54 | +1.07 ± 0.65 | +2.39 ± 0.44 | +3.32 ± 0.39 | +3.78 ± 0.37 | +4.03 ± 0.46 | +3.81 ± 0.41 |
| Long way minus control, paired | -0.09 ± 0.02 | +0.01 ± 0.01 | +0.00 ± 0.01 | +0.01 ± 0.01 | +0.01 ± 0.01 | +0.01 ± 0.01 | +0.01 ± 0.00 |
| Long way minus online WPE, paired | +2.33 ± 0.38 | +1.39 ± 0.46 | -0.01 ± 0.33 | -0.61 ± 0.35 | -1.18 ± 0.37 | -1.60 ± 0.37 | -1.33 ± 0.33 |
| Control minus network of 2.3, paired | +0.18 ± 0.03 | +0.16 ± 0.02 | +0.16 ± 0.02 | +0.18 ± 0.03 | +0.14 ± 0.03 | +0.16 ± 0.02 | +0.16 ± 0.01 |

| MIT (139 places), second | 1 | 2 | 3 | 5 | 10 | 20 | 11 to 20 |
|---|---|---|---|---|---|---|---|
| Network, long way | +0.77 ± 0.23 | +1.15 ± 0.18 | +1.14 ± 0.20 | +1.12 ± 0.20 | +1.19 ± 0.20 | +1.12 ± 0.19 | +1.15 ± 0.16 |
| Network, control | +0.84 ± 0.22 | +1.14 ± 0.19 | +1.10 ± 0.20 | +1.07 ± 0.21 | +1.14 ± 0.21 | +1.06 ± 0.20 | +1.10 ± 0.17 |
| Network of 2.3 | +0.74 ± 0.21 | +1.06 ± 0.18 | +1.06 ± 0.19 | +1.02 ± 0.19 | +1.08 ± 0.20 | +1.01 ± 0.19 | +1.05 ± 0.16 |
| Online WPE | -2.32 ± 0.51 | -0.36 ± 0.50 | +1.49 ± 0.43 | +2.66 ± 0.33 | +3.18 ± 0.33 | +3.14 ± 0.35 | +3.20 ± 0.28 |
| Long way minus control, paired | -0.07 ± 0.03 | +0.01 ± 0.02 | +0.04 ± 0.02 | +0.05 ± 0.02 | +0.04 ± 0.03 | +0.06 ± 0.03 | +0.05 ± 0.02 |
| Long way minus online WPE, paired | +3.09 ± 0.37 | +1.51 ± 0.41 | -0.35 ± 0.33 | -1.55 ± 0.26 | -1.99 ± 0.27 | -2.02 ± 0.31 | -2.06 ± 0.23 |
| Control minus network of 2.3, paired | +0.09 ± 0.04 | +0.08 ± 0.03 | +0.04 ± 0.03 | +0.04 ± 0.03 | +0.06 ± 0.03 | +0.05 ± 0.03 | +0.05 ± 0.02 |

- **The network does not learn the room, even when the training lets it.** In the seconds 11 to 20 the long way is ahead of the control by 0.01 dB on the simulated rooms and by 0.05 ± 0.02 dB on MIT. The rule asked for
  0.2 dB. Both intervals lie above 0, but differences of this size have no practical meaning. The four seeds agree (+0.00 to +0.01 dB and +0.01 to +0.08 dB).
- **The lead of the filter is not a matter of the training length**, at least not up to 21 s. After ten seconds the long network is 1.33 ± 0.33 dB (simulated) and 2.06 ± 0.23 dB (MIT) behind online WPE. The rule
  asked for less than 0.2 dB.
- **What the long way costs:** 0.09 and 0.07 dB in the first second, where a network trained on 3 s pieces has seen seven times as many starts.
- **More training helps a little, but not over time.** The control saw 3.5 times as much audio as the network of 2.3, with another schedule for the learning rate, and is better by 0.16 ± 0.01 dB on the simulated rooms and by 0.05 ± 0.02 dB on MIT, in every
  second alike.
- **The network's memory reaches back about one second.** I looked for the reason afterwards, on 40 recordings from the validation rooms (`python scripts/check_memory.py --out results/memory_check_2_7.json`, 13 min):
  every network ran over them once in one go and once with a fresh state every 3 s. A fresh state costs the long way 0.38 ± 0.08 dB and the control 0.25 ± 0.06 dB in the first second after it, and nothing measurable
  in the second one (+0.02 ± 0.02 and +0.00 ± 0.02 dB). The +0.02 dB of the third second come from the cut itself, which spoils the last STFT frames. So the state is of use, but not for learning a room.
- **Online WPE** gains most in the first five seconds and then improves slowly, from +3.32 dB in the fifth to about +4.0 dB in the twentieth second on the simulated rooms. On MIT it stays at +3.1 to +3.4 dB from the eighth second on.

### The 20 old rooms and AIR

The rule names these two sets as reported, not as part of the decision: the old rooms had been scored many times before, and AIR has only four rooms. They were scored afterwards on the laptop, 300 recordings of 20 s each,
without the network of 2.3.

```bash
python scripts/eval_long.py --groups wpe --jobs 3 --out results/long_2_7_old_wpe.json   # 12 min; for AIR add --measured data/measured/air.npz
python scripts/eval_long.py --groups long control --threads 4 --batch 2 --out results/long_2_7_old_networks.json   # 45 min
python scripts/eval_long.py --combine results/long_2_7_old_wpe.json results/long_2_7_old_networks.json --out results/long_2_7_old.json
```

Mean of the seconds 11 to 20, SI-SDR gain in dB:

| | Simulated (20 old rooms) | AIR (4 rooms) |
|---|---|---|
| Network, long way | +2.31 ± 0.45 | +2.44 ± 0.77 |
| Network, control | +2.30 ± 0.45 | +2.38 ± 0.77 |
| Online WPE | +3.21 ± 0.61 | +2.95 ± 0.50 |
| Long way minus control, paired | +0.01 ± 0.01 | +0.06 ± 0.05 |
| Long way minus online WPE, paired | -0.90 ± 0.39 | -0.51 ± 1.22 |

- **The long training does not help here either.** The gain over the control is as small as on the two sets that decide.
- **On the old rooms the filter is ahead again**, in 16 of 20 rooms.
- **On AIR it stays open which one is ahead**, as in 2.5. The filter wins in three of the four rooms and loses in the fourth by 1.10 dB. Four rooms are too few for a reliable interval.

Limits of these numbers:

- They hold for this network (a causal mask network with 0.95 M parameters and one microphone), this loss and 117 h of audio. A network that estimates a filter, a larger one or one with several microphones may behave differently.
- The loss scores each 3 s piece by itself. It rewards using the past, but it does not demand it.
- Nobody moves (see [2.8](#28-the-speaker-changes-position)), and there is no noise.

## 2.8 The speaker changes position

> Measured again with stronger filters in [2.13](#213-were-the-filters-at-their-best): the three answers stay. The lead over online WPE is 1.63 instead of 1.87 dB, and going back to the network is worth 0.33 instead of 0.58 dB. Over a guided filter set for the first seconds the lead lasts one second ([2.15](#215-the-first-seconds-against-filters-set-for-them)).

**Why.** The network is ahead only as long as the filter does not know the room. After a change of position the filter holds the reverberation of the old position. If the network
leads again then, it is of use during a whole conversation and not only at its start. That filters lose quality when the speaker moves is known
([Dietzen et al.](https://arxiv.org/abs/1906.07512), [Xiang et al.](https://arxiv.org/abs/1802.08997), both with several microphones). I found no comparison with a network.

**Method.** Recordings, methods, test rooms and three rules were written into [PLAN.md](../PLAN.md) before anything was scored. The speaker talks from one position for 10 s and
then, within 10 ms, from another one in the same room, at least 0.5 m away. The reverberation of the first position dies away naturally. The solver is reciprocal, so one source and four
microphones of a simulated room serve as one microphone and four positions of the speaker (a test checks this). The same speech is scored in three ways:

- *runs on*: every method keeps its state at the change,
- *restarted*: the state of the filter is emptied at the change,
- *was there all along*: the second position from the start, so the filter had 10 s to learn it.

The networks are the four of 2.3. The filters were allowed to forget faster than before: forgetting factor, taps and regularisation were chosen again on the validation rooms, by the mean gain over
the 20 s with the change. Both filters came out at 0.995, a memory of about 1.6 s instead of 80 s, with everything else as in 2.6. Online WPE is also reported with the setting of 2.6. The test uses 300 recordings in 40
new simulated rooms, and 100 on AIR, which has several distances per room but only four rooms. MIT has one position per place and cannot be used.

```bash
python scripts/generate_rirs.py --n-rooms 200 --only-split val --jobs 4 --out data/rirs_val_positions.npz   # 24 s, the validation rooms of 2.1 with their positions
python scripts/generate_rirs.py --n-rooms 400 --seed 2 --only-split test --jobs 4 --out data/rirs_move.npz   # 38 s
python scripts/position_change.py --tune --rooms data/rirs_val_positions.npz --split val --seed 1 --n-items 40 --out results/position_change_2_8_settings.json   # 36 min
python scripts/position_change.py --settings results/position_change_2_8_settings.json --rooms data/rirs_val_positions.npz --split val --seed 1 --n-items 40 --out results/position_change_2_8_val.json   # 15 min
python scripts/position_change.py --settings results/position_change_2_8_settings.json --after-switch restarted --rooms data/rirs_move.npz --seed 2 --out results/position_change_2_8_test.json   # 100 min
python scripts/position_change.py --settings results/position_change_2_8_settings.json --after-switch restarted --measured data/measured/air.npz --n-items 100 --out results/position_change_2_8_air.json   # 35 min
python scripts/position_change.py --replot results/position_change_2_8_test.json results/position_change_2_8_air.json --figure results/position_change_2_8.svg
```

![SI-SDR gain of the mask network and of online WPE in the seconds before and after a change of position, on 40 simulated rooms and on AIR](../results/position_change_2_8.svg)

The three rules, each with a margin of 0.2 dB and an interval that must not contain 0. The simulated rooms decide, AIR is only reported, with intervals from the t distribution because of
its few rooms:

| Difference in dB, paired | Simulated (40 rooms) | AIR (4 rooms) | By the rule |
|---|---|---|---|
| Network minus online WPE that runs on, seconds 1 and 2 after the change | +1.87 ± 0.53 | +1.74 ± 1.06 | the network leads again |
| Online WPE runs on minus restarted, seconds 1 and 2 | +0.74 ± 0.29 | -0.14 ± 0.90 | the old state is better than an empty one |
| Network for 2 s, then DNN-WPE restarted, minus DNN-WPE that runs on, seconds 1 to 10 | +0.58 ± 0.20 | +0.60 ± 0.15 | going back to the network is worth building |

SI-SDR gain over the input in dB, 40 simulated rooms:

| Second after the change | 1 | 2 | 3 | 4 | 5 | 10 |
|---|---|---|---|---|---|---|
| Mask network | +1.98 ± 0.30 | +2.15 ± 0.29 | +2.13 ± 0.34 | +2.14 ± 0.32 | +1.98 ± 0.35 | +2.14 ± 0.30 |
| Online WPE, runs on | -0.24 ± 0.67 | +0.62 ± 0.68 | +1.19 ± 0.91 | +1.70 ± 0.72 | +1.45 ± 1.04 | +1.76 ± 0.81 |
| Online WPE, restarted | -1.17 ± 0.72 | +0.08 ± 0.70 | +1.23 ± 0.80 | +1.78 ± 0.68 | +1.61 ± 0.89 | +1.79 ± 0.79 |
| Online WPE, was there all along | +2.05 ± 0.74 | +1.74 ± 0.75 | +1.74 ± 0.95 | +1.93 ± 0.76 | +1.51 ± 1.06 | +1.76 ± 0.81 |
| Online WPE with the setting of 2.6, runs on | -0.01 ± 0.57 | +0.07 ± 0.56 | +0.47 ± 0.77 | +0.93 ± 0.57 | +0.80 ± 0.85 | +1.50 ± 0.64 |
| Online WPE with the setting of 2.6, restarted | -0.92 ± 0.68 | +0.37 ± 0.64 | +1.55 ± 0.75 | +2.17 ± 0.58 | +2.14 ± 0.80 | +2.58 ± 0.68 |
| DNN-WPE, runs on | +0.36 ± 0.52 | +1.00 ± 0.57 | +1.60 ± 0.74 | +2.15 ± 0.56 | +2.05 ± 0.79 | +2.41 ± 0.69 |
| DNN-WPE, restarted | +0.34 ± 0.38 | +1.25 ± 0.48 | +2.24 ± 0.56 | +2.75 ± 0.46 | +2.60 ± 0.60 | +2.53 ± 0.64 |
| Network minus online WPE that runs on, paired | +2.22 ± 0.59 | +1.53 ± 0.54 | +0.94 ± 0.76 | +0.44 ± 0.58 | +0.53 ± 0.81 | +0.38 ± 0.65 |
| Network minus DNN-WPE that runs on, paired | +1.62 ± 0.44 | +1.14 ± 0.45 | +0.53 ± 0.63 | -0.01 ± 0.46 | -0.07 ± 0.58 | -0.28 ± 0.57 |

- **The network leads again after the change**, by 1.87 ± 0.53 dB in the first two seconds, in 38 of 40 rooms and with each of the four trainings (+1.82 to +1.91 dB). The change costs the filter 1.71 ± 0.15 dB in these
  seconds, against the speaker who was there all along, and the network nothing (+0.01 ± 0.03 dB).
- **This does not depend on the setting of the filter.** With the one of 2.6 the lead is +2.04 ± 0.43 dB, as large as in the first two seconds of the same recordings (+2.03 ± 0.40 dB). DNN-WPE does not close the
  gap either (network ahead by 1.38 ± 0.41 dB).
- **How long it lasts depends on the memory of the filter.** The one that forgets fast is level with the network from the fourth second on, as it was before the change. The one of 2.6 is still behind in the tenth second, by 0.64 ± 0.52 dB.
- **An old state does less harm than I had expected.** I had thought a wrong filter would be worse than an empty one. For online WPE with fast forgetting it is the other way round on the simulated rooms, because an empty filter makes
  the first second worse on average (-1.17 dB against the input). On AIR there is no clear difference. Over all ten seconds a restart still pays where the old state stays longer or counts for more: +0.33 ± 0.15 dB for DNN-WPE
  and +0.90 ± 0.13 dB for online WPE with the setting of 2.6. In measured rooms the old state is worse than an empty one ([2.9](#29-the-change-of-position-in-measured-rooms)).
- **Going back to the network is worth building, but more than half of the gain is the restart.** Of the 0.58 dB, restarting DNN-WPE alone gives 0.33 dB, and the two seconds with the network add 0.25 ± 0.06 dB. In those two seconds the network is
  1.27 ± 0.29 dB better than the restarted DNN-WPE.
- **Fast forgetting has a price, and its choice did not carry over.** On the validation rooms the new setting of online WPE was 0.48 ± 0.16 dB better than that of 2.6 over the 20 s with the change. On the new rooms it is not
  (-0.11 ± 0.17 dB): it gains 0.42 ± 0.25 dB after the change and loses more before it. On AIR it is (+0.57 ± 0.24 dB). If nobody moves it costs 1.06 ± 0.21 dB (seconds 11 to 20 of the recording). It also fails badly in single windows: 216 windows lie more than 5 dB below the input, the
  worst 34.8 dB (setting of 2.6: 161 and 25.4 dB, mean of the four networks: none, at most 4.0 dB). A few of them make the dip in the seventh second of the figure.

Limits of these numbers:

- The decision holds for simulated rooms. AIR has only four rooms, and its positions differ only in their distance to the loudspeaker. Six more measured rooms follow in 2.9.
- The speaker jumps. Someone who walks changes the reverberation all the time, see [2.10](#210-the-speaker-walks).
- One change after 10 s. How fast a filter should forget depends on how often people move.
- The moment of the change is given. A device has to detect it, so the gain of going back to the network is an upper limit.
- Above 1.1 kHz the hybrid RIRs have independent noise at every position. For steps of 0.5 m and more that is plausible, small steps cannot be tested this way.
- The same four test speakers as before, one microphone, no noise.

## 2.9 The change of position in measured rooms

> Measured again with stronger filters in [2.13](#213-were-the-filters-at-their-best): the three answers stay. The lead over online WPE is 1.17 instead of 1.64 dB, and going back to the network is worth 0.20 instead of 0.68 dB, nearly all of it through the restart. Over a guided filter set for the first seconds the lead lasts one second ([2.15](#215-the-first-seconds-against-filters-set-for-them)).

**Why.** The decision of 2.8 holds for simulated rooms, and the four rooms of AIR were too few to check it. The single-microphone part of the
[ACE Challenge corpus](https://zenodo.org/records/6257551) (Eaton et al. 2016) has seven more: offices, meeting rooms, lecture rooms and a lobby.

**Method.** Questions, margins and all filter settings are those of 2.8, nothing was chosen again. What was new, the rooms and the interval, was written into [PLAN.md](../PLAN.md) before anything was scored on ACE.

- In every room the loudspeaker stood still and the microphone had two positions, 1.0 to 1.8 m apart: one 0.8 to 1.7 m from the loudspeaker, the other 2.6 to 3.0 m
  (positions from the [corpus report](https://arxiv.org/abs/1606.03365)). By reciprocity this is a speaker who moves in front of a fixed microphone, except that a loudspeaker is directional.
- As in 2.4, only rooms with a decay time of 0.2 to 1.0 s count. That leaves six rooms with 12 impulse responses. Lecture Room 2 (1.6 s) is out.
- 150 recordings of 20 s with the change after 10 s. With six rooms 1.96 standard errors are too narrow, so the intervals use the t distribution (2.57).

```bash
python scripts/fetch_measured_rirs.py --out data/measured --only ace   # 417 MB
python scripts/prepare_measured_rirs.py --sets ace --out results/measured_rirs_ace.json
python scripts/position_change.py --settings results/position_change_2_8_settings.json --after-switch restarted --measured data/measured/ace.npz --n-items 150 --out results/position_change_2_9_ace.json   # 51 min
python scripts/position_change.py --pool results/position_change_2_8_air.json results/position_change_2_9_ace.json --out results/position_change_2_9_pooled.json
python scripts/position_change.py --replot results/position_change_2_8_test.json results/position_change_2_9_ace.json --figure results/position_change_2_9.svg
```

![SI-SDR gain of the mask network and of online WPE in the seconds before and after a change of position, on 40 simulated rooms and on the six rooms of ACE](../results/position_change_2_9.svg)

ACE decides, the ten rooms of AIR and ACE together are a second look:

| Difference in dB, paired | ACE (6 rooms) | AIR and ACE (10 rooms) | Simulated (40 rooms, 2.8) | By the rule, on ACE |
|---|---|---|---|---|
| Network minus online WPE that runs on, seconds 1 and 2 after the change | +1.64 ± 0.38 | +1.68 ± 0.34 | +1.87 ± 0.53 | the network leads again: confirmed |
| Online WPE runs on minus restarted, seconds 1 and 2 | -0.22 ± 0.19 | -0.19 ± 0.25 | +0.74 ± 0.29 | the old state is worse than an empty one: 2.8 contradicted |
| Network for 2 s, then DNN-WPE restarted, minus DNN-WPE that runs on, seconds 1 to 10 | +0.68 ± 0.12 | +0.65 ± 0.08 | +0.58 ± 0.20 | going back to the network is worth building: confirmed |

SI-SDR gain over the input in dB on ACE:

| Second after the change | 1 | 2 | 3 | 4 | 5 | 10 |
|---|---|---|---|---|---|---|
| Mask network | +2.20 ± 0.37 | +2.07 ± 0.39 | +1.97 ± 0.29 | +2.23 ± 0.38 | +2.19 ± 0.43 | +2.06 ± 0.34 |
| Online WPE, runs on | +0.02 ± 0.18 | +0.96 ± 0.18 | +1.78 ± 0.35 | +2.21 ± 0.50 | +2.47 ± 0.43 | +2.81 ± 0.44 |
| Online WPE, restarted | +0.17 ± 0.22 | +1.25 ± 0.30 | +2.24 ± 0.42 | +2.55 ± 0.56 | +2.65 ± 0.45 | +2.82 ± 0.44 |
| Online WPE, was there all along | +2.85 ± 0.34 | +2.69 ± 0.43 | +2.75 ± 0.55 | +2.76 ± 0.61 | +2.75 ± 0.44 | +2.83 ± 0.44 |
| Online WPE with the setting of 2.6, runs on | -0.45 ± 0.16 | -0.44 ± 0.23 | -0.01 ± 0.17 | +0.23 ± 0.18 | +0.59 ± 0.16 | +1.36 ± 0.21 |
| Online WPE with the setting of 2.6, restarted | +0.30 ± 0.22 | +1.39 ± 0.28 | +2.33 ± 0.44 | +2.64 ± 0.54 | +2.80 ± 0.44 | +3.10 ± 0.50 |
| DNN-WPE, runs on | -0.01 ± 0.22 | +0.74 ± 0.17 | +1.53 ± 0.34 | +1.99 ± 0.56 | +2.30 ± 0.58 | +3.04 ± 0.56 |
| DNN-WPE, restarted | +0.69 ± 0.19 | +1.68 ± 0.36 | +2.56 ± 0.49 | +2.74 ± 0.71 | +2.83 ± 0.65 | +3.09 ± 0.55 |
| Network minus online WPE that runs on, paired | +2.18 ± 0.42 | +1.11 ± 0.41 | +0.19 ± 0.40 | +0.02 ± 0.47 | -0.28 ± 0.45 | -0.76 ± 0.43 |

- **The network leads again in measured rooms too**, by 1.64 ± 0.38 dB in the first two seconds, in all six rooms (+1.10 to +2.12 dB) and with each of the four trainings (+1.44 to +1.76 dB). On AIR it
  leads in all four rooms as well. The change costs online WPE 2.28 ± 0.32 dB, the network 0.14 ± 0.14 dB.
- **The lead lasts two seconds.** From the third to the fifth second both are level, from the sixth on the filter is ahead (by 0.57 ± 0.46 dB in the sixth). In the simulation it stays level until the end.
- **An old filter state is harmful in measured rooms**, the opposite of the simulation: online WPE that runs on is 0.22 ± 0.19 dB worse than restarted in the first two seconds, in five of six rooms. It is a small difference with an
  interval close to 0, and over AIR and ACE together it is open. The other two filters say the same more clearly: -0.82 ± 0.26 dB for DNN-WPE, -1.29 ± 0.28 dB for online WPE with the setting of 2.6. In the simulation an empty online WPE makes the
  first second worse than the input (-1.17 dB), on ACE it does not (+0.17 dB). I do not know why.
- **So a device should empty its filter when the speaker moves.** Over ten seconds a restart gains 0.17 ± 0.06 dB for online WPE, 0.49 ± 0.11 dB for DNN-WPE and 1.93 ± 0.38 dB for online WPE with the long memory of 2.6. With this
  long memory and no restart, online WPE is still 0.70 ± 0.37 dB behind the network in the tenth second.
- **Going back to the network is worth 0.68 dB, most of it through the restart**: 0.49 dB come from it, 0.19 ± 0.06 dB from the two seconds with the network. In these two seconds the network is 0.95 ± 0.30 dB better than the restarted DNN-WPE.
- **The setting chosen for a moving speaker does carry over to ACE** (+0.68 ± 0.13 dB over the 20 s against that of 2.6), unlike on the simulated test rooms. The filters do not fail there: one window of 2946 lies more than 5 dB
  below the input.

Limits of these numbers:

- Six rooms of one university, two positions each, and the positions differ mainly in their distance to the loudspeaker.
- The speech is convolved with the measured impulse responses, not recorded in the rooms. The noise recordings of the corpus are not used.
- The change is a jump at a known moment, as in 2.8, with the same four speakers.

## 2.10 The speaker walks

> Measured again with stronger filters in [2.13](#213-were-the-filters-at-their-best): at 0.3 and 1.0 m/s the network stays ahead, **at 0.1 m/s it no longer is** over DNN-WPE. Filters made for moving speakers were only tested in measured rooms and real recordings ([2.14](#214-filters-made-for-moving-speakers)).

**Why.** After a jump the filter needs two to six seconds to learn the new position (2.8, 2.9). Someone who walks gives it no such time, so it could stay behind for good. That adaptive filters struggle with
moving speakers is known ([Xiang et al. 2018](https://arxiv.org/abs/1802.08997), [Li et al. 2018](https://arxiv.org/abs/1812.08471), both with several microphones). I found no comparison with a network in two short searches,
and none that varies the speed.

**Method.** The questions, margins and the grid of settings were written into [PLAN.md](../PLAN.md) before any method was scored on a walking speaker. No new training.

- One speaker goes back and forth on a random straight path of 2 m for the whole recording of 20 s, at 0, 0.1, 0.3 or 1.0 m/s. The path is at least 0.5 m from the walls and the microphone. The four speeds share speech, room, path and start.
- Below 1.1 kHz the solver gives the impulse responses of all points on the path (3 cm apart) from one run, with the source at the place of the microphone (reciprocity). Every sample of the speech is sent out from where the speaker is
  at that moment. A test compares this with a source that really moves through the solver.
- Above 1.1 kHz the speaker's direct sound is delayed by the changing distance, which includes the Doppler shift. The noise tail of 2.3 is independent at every position, which is wrong for small steps. Here every value of the noise arrives
  as a plane wave from one of 32 directions, so neighbouring positions are related as in a diffuse field (tested against the Bessel function J0).
- One difference to 2.3 follows from that: the tail starts a few milliseconds after the direct sound instead of together with it, because no part of it may arrive first.
- Scored are the seconds 11 to 20, when every filter has adapted as well as it can. The settings of the filters were chosen for each speed separately on the 20 validation rooms. No device knows the speed, so this is an upper limit for them.
- The test: 200 recordings in 40 new rooms.

```bash
python scripts/walking_speaker.py --tune --split val --jobs 5 --out results/walking_2_10_settings.json   # 2.2 h
python scripts/walking_speaker.py --settings results/walking_2_10_settings.json --split val --n-items 40 --jobs 5 --out results/walking_2_10_val.json   # 42 min
python scripts/check_walking.py --jobs 4 --out results/walking_2_10_check.json   # 6 min
python scripts/walking_speaker.py --settings results/walking_2_10_settings.json --seed 3 --n-rooms 400 --jobs 5 --out results/walking_2_10_test.json   # 3.4 h
python scripts/walking_speaker.py --replot results/walking_2_10_test.json --figure results/walking_2_10.svg
```

**Check before the test, on the validation rooms.** If nobody moves, both filters are ahead of the network, as they have to be: online WPE by 0.54 ± 0.44 dB, DNN-WPE by 0.56 ± 0.54 dB. That is less than the 1.3 dB of 2.7, so I compared the new simulation with
the impulse responses of 2.3, from the same solver runs with a standing speaker. The network and online WPE (setting of 2.6) are equally far apart in both (0.72 and 0.73 dB, difference 0.01 ± 0.11 dB). So it is not the simulation.

![SI-SDR gain of the mask network, online WPE and DNN-WPE against the speed of the speaker, and in each second at 1 m/s](../results/walking_2_10.svg)

SI-SDR gain over the input in dB, seconds 11 to 20, 40 new rooms:

| Speed of the speaker | 0 m/s | 0.1 m/s | 0.3 m/s | 1.0 m/s |
|---|---|---|---|---|
| Mask network | +1.91 ± 0.25 | +1.93 ± 0.25 | +1.92 ± 0.25 | +1.94 ± 0.26 |
| Online WPE, set for this speed | +3.29 ± 0.48 | +1.29 ± 0.45 | +1.16 ± 0.38 | +1.11 ± 0.38 |
| DNN-WPE, set for this speed | +3.43 ± 0.36 | +1.54 ± 0.39 | +1.26 ± 0.33 | +1.30 ± 0.29 |
| Online WPE, set for a standing speaker | +3.29 ± 0.48 | +1.12 ± 0.36 | +1.20 ± 0.36 | +1.18 ± 0.36 |
| Network minus online WPE, paired | -1.38 ± 0.40 | +0.64 ± 0.34 | +0.76 ± 0.31 | +0.82 ± 0.31 |
| Network minus DNN-WPE, paired | -1.52 ± 0.32 | +0.39 ± 0.29 | +0.66 ± 0.27 | +0.63 ± 0.24 |

The three questions, by the rules of the plan:

| Question | Answer |
|---|---|
| Is the network the better choice at walking pace (1.0 m/s)? | **Yes**, by 0.82 ± 0.31 dB against online WPE and 0.63 ± 0.24 dB against DNN-WPE |
| From which speed on? | **0.1 m/s**, the slowest one tested. A filter is ahead only if the speaker stands still |
| Does walking harm the network? | **No**, +0.03 ± 0.07 dB between 1.0 and 0 m/s |

- **Walking costs the filters two thirds of their gain, the network nothing.** Online WPE loses 2.18 ± 0.17 dB at 1.0 m/s and already 2.00 ± 0.23 dB at 0.1 m/s. The network never saw a moving speaker in training. It keeps
  hardly any memory of the room (2.7), so there is little that could be out of date.
- **The filters do not catch up.** At 1.0 m/s online WPE takes three seconds to get better than the input and stays at about +1.1 dB from the ninth second on. The network is ahead in every second.
- **From 0.3 m/s on the filters do not follow the speaker.** The settings chosen for 0.3 and 1.0 m/s have an almost endless memory for online WPE (forgetting 0.999, 40 taps), and the setting for a standing speaker is as good there. What is left of the gain is what all positions on the path
  have in common. Only at 0.1 m/s does faster forgetting help (0.995 for online WPE, 0.99 for DNN-WPE, 20 taps).
- **At 0.1 m/s the lead over DNN-WPE rests on single seconds.** The filters fail badly in some: at 1.0 m/s, 96 of 3939 seconds of online WPE and 51 of DNN-WPE are more than 5 dB below the input, the worst by 57 dB, none of the network (network and DNN-WPE averaged over the four trainings). With a standing speaker it is 89 and 38, so walking is not the main cause. The worst second, the only one I looked at closely, is a pause in the speech.
  So I also took the median second of each room, which was not planned. By that the network is ahead by 0.57 ± 0.24 dB (DNN-WPE) and 0.64 ± 0.28 dB (online WPE) at 1.0 m/s, by 0.53 ± 0.24 and 0.59 ± 0.26 dB at 0.3 m/s, but at 0.1 m/s only by 0.14 ± 0.21 dB
  against DNN-WPE. **So from 0.3 m/s on the result does not depend on single seconds. At 0.1 m/s it does, and against DNN-WPE I count it as open.**
- **All four trainings agree** (+0.79 to +0.85 dB against online WPE and +0.56 to +0.66 dB against DNN-WPE at 1.0 m/s). By rooms it is less uniform: the network is ahead in 34 and 30 of the 40.
- **The lead was at least twice as large on the validation rooms** (1.67 dB against both), because the network gains 2.75 dB there and 1.94 dB on the test rooms.

Limits of these numbers:

- Everything here is simulated, in 2D and without furniture. Measured rooms follow in [2.11](#211-the-walking-speaker-in-measured-rooms). Real recordings of a moving loudspeaker follow in [2.12](#212-real-recordings-of-a-moving-loudspeaker), none of a walking person.
- Above 1.1 kHz the reverberation is a model: noise from 32 directions, the same ones along the whole path. It has no early reflections that change with the position.
- The speaker walks all the time, at constant speed on a straight line. Turning the head, stopping, steps and other noise are missing.
- Nothing between 0 and 0.1 m/s was tested. Even a sitting person moves the head by some centimetres.
- The filters are those of 2.6. Methods made for moving speakers, such as a Kalman filter with a changing state, were not tested, and neither was a network trained on walking speakers.
- The same four test speakers as before, one microphone.

## 2.11 The walking speaker in measured rooms

> **The main result of this section does not hold.** With stronger filters ([2.13](#213-were-the-filters-at-their-best)) the network is not clearly ahead at 1.0 m/s, and at 0.3 m/s DNN-WPE is ahead of it. Over filters made for moving speakers ([2.14](#214-filters-made-for-moving-speakers)) its lead is open at both speeds.

**Why.** 2.10 is simulated throughout, and above 1.1 kHz its reverberation is only a model. The [TAU-SRIR DB](https://zenodo.org/records/6408611) (Politis, Adavanne and Virtanen, Tampere University) has impulse responses
of nine rooms, measured every degree along circles and straight lines around a fixed microphone array. Speech can walk along them.

**Method.** Speeds, scoring and filter settings are those of 2.10, nothing was trained or tuned. The rules were written into [PLAN.md](../PLAN.md) before the data were downloaded, the choice of rooms and what the files made necessary before
anything was scored.

- The speaker goes back and forth on 2 m of a measured path. The points lie 2 to 10 cm apart, 1.4 to 5.4 m from the microphone, and the speech fades linearly from one impulse response to the next. The travel time is part of the responses, so
  the Doppler shift is there, in small steps. At 0 m/s the speaker stands on one point. The target is again the first 50 ms from the direct sound on.
- Rooms count with a decay time of 0.2 to 0.9 s, measured between -5 and -15 dB because the responses are only 300 ms long. Seven of nine do (0.45 to 0.84 s): meeting rooms, classrooms and lecture halls. The bomb shelter (1.5 s) and the gym (1.1 s) are out.
- 140 recordings, 20 per room, with the t distribution for the intervals (2.45 for seven rooms).

```bash
python scripts/fetch_tau_srir.py --out data/measured   # 16.8 GB, unpacked as much again; not for commercial use
python scripts/prepare_tau_rirs.py --out results/tau_rooms_2_11.json   # 1 min, needs the extra "measured"
python scripts/check_walking.py --faded --n-items 20 --jobs 3 --out results/walking_2_11_check.json   # 24 min
python scripts/walking_speaker.py --settings results/walking_2_10_settings.json --measured data/measured/tau.npz --seed 4 --jobs 5 --out results/walking_2_11.json   # 2.4 h
python scripts/walking_speaker.py --replot results/walking_2_10_test.json results/walking_2_11.json --figure results/walking_2_11.svg
```

**Checks before the test.**

- *Are such impulse responses good enough?* On the 20 validation rooms of 2.10, with the first network, I replaced the continuous simulation by single responses every 3, 6 or 10 cm, and by responses cut to 300 ms. At 1.0 m/s the lead of the network changes by at
  most 0.08 dB on average. The cut matters where the room is still loud after 300 ms: in the one room above 0.9 s it takes 1.0 dB from the lead.
- *Is there noise in the responses?* It would differ from point to point, no filter could follow it, and that would favour the network. Neighbouring responses reach 0.89 to 0.96 of the correlation that a diffuse field has in 300 to 900 Hz, so there is little.
- *Are the places right?* The travel time of the direct sound fits the published paths (median deviation at most 0.3 ms).

![SI-SDR gain of the mask network, online WPE and DNN-WPE against the speed of the speaker, in 40 simulated and in seven measured rooms](../results/walking_2_11.svg)

SI-SDR gain over the input in dB, seconds 11 to 20, seven measured rooms:

| Speed of the speaker | 0 m/s | 0.1 m/s | 0.3 m/s | 1.0 m/s |
|---|---|---|---|---|
| Mask network | +1.38 ± 0.25 | +1.33 ± 0.25 | +1.28 ± 0.22 | +1.24 ± 0.22 |
| Online WPE, set for this speed | +2.72 ± 0.56 | +1.62 ± 0.25 | +0.88 ± 0.21 | +0.85 ± 0.21 |
| DNN-WPE, set for this speed | +2.36 ± 0.58 | +1.52 ± 0.28 | +0.88 ± 0.23 | +0.64 ± 0.19 |
| Online WPE, set for a standing speaker | +2.72 ± 0.56 | +0.90 ± 0.16 | +0.83 ± 0.21 | +0.82 ± 0.21 |
| Network minus online WPE, paired | -1.34 ± 0.69 | -0.29 ± 0.44 | +0.40 ± 0.34 | +0.39 ± 0.34 |
| Network minus DNN-WPE, paired | -0.99 ± 0.72 | -0.19 ± 0.47 | +0.40 ± 0.37 | +0.61 ± 0.32 |
| *The same in the simulation (2.10):* minus online WPE | -1.38 ± 0.40 | +0.64 ± 0.34 | +0.76 ± 0.31 | +0.82 ± 0.31 |
| minus DNN-WPE | -1.52 ± 0.32 | +0.39 ± 0.29 | +0.66 ± 0.27 | +0.63 ± 0.24 |

The three questions, by the rules of the plan:

| Question | Difference in dB | Answer |
|---|---|---|
| Is the network ahead at 1.0 m/s? | +0.39 ± 0.34 (online WPE), +0.61 ± 0.32 (DNN-WPE) | **confirmed** |
| Is it ahead at 0.3 m/s? | +0.40 ± 0.34, +0.40 ± 0.37 | **confirmed** |
| Does walking harm the filters (1.0 against 0 m/s)? | -1.87 ± 0.39 (online WPE), -1.72 ± 0.43 (DNN-WPE) | **confirmed** |
| Does it leave the network unharmed, within 0.2 dB? | -0.13 ± 0.07 | **open**, by a hair: the interval ends at -0.21 dB |

- **The filters lose as much as in the simulation**, about 70 % of their gain at 1.0 m/s. Again the setting for a standing speaker is as good as the one chosen for the speed from 0.3 m/s on: the filters do not follow the speaker.
- **The network's lead over online WPE is only half as large.** At 1.0 m/s the network gains 0.69 dB less than in the simulated rooms, online WPE only 0.26 dB less. That the network loses more on measured rooms is known from 2.4. The guided filter loses as much as the network that
  guides it (0.66 dB), so the lead over DNN-WPE stays the same.
- **It is a narrow result.** The four intervals start between 0.03 and 0.29 dB. As in 2.10 I also took the median second of each room: at 1.0 m/s the network is then ahead by 0.41 ± 0.29 dB of DNN-WPE, but only by 0.22 ± 0.31 dB of online WPE, and at 0.3 m/s by
  0.17 dB of both (± 0.24 and ± 0.32). Counted by recordings, it is ahead of online WPE in 53 % at 1.0 m/s and of DNN-WPE in 69 % (simulation: 62 and 63 %). Seconds in which a filter fails are not the reason here, each filter has at most two below -5 dB
  at any speed. **So with a walking speaker network and online WPE are about level in a typical second, and the network is ahead on average because it wins by more than it loses.**
- **At 0.1 m/s the simulation does not hold.** There the network was ahead, here the filters are, though within the interval. Online WPE loses 1.10 ± 0.37 dB at this speed, in the simulation 2.00 ± 0.23 dB. The speed from which on the network is the better choice seems to lie between
  0.1 and 0.3 m/s in these rooms. One possible reason was visible before the test: at 2 to 4 kHz neighbouring responses are much more alike than in the diffuse field that 2.10 assumes (0.34 to 0.82 on the paths of these rooms, a diffuse field would have -0.13 to 0.74), so a slow filter has less to
  relearn. I did not test this.
- **Walking costs the network a little here**, 0.13 ± 0.07 dB. Part of it may come from the coarse points: in the check on simulated rooms the network's gain also falls by 0.04 to 0.09 dB between 0 and 1.0 m/s if the points are 6 or 10 cm apart, with the continuous simulation by 0.02 dB.
- **The lead is largest at the start**, 1.25 ± 0.20 dB (online WPE) and 1.07 ± 0.20 dB (DNN-WPE) in the seconds 1 and 2 at 1.0 m/s. On average over the rooms the network is ahead in each of the 20 seconds.
- **The four trainings agree** (+0.31 to +0.52 dB against online WPE, +0.49 to +0.76 dB against DNN-WPE at 1.0 m/s). The rooms do not quite:

| Room | Decay time | Input SI-SDR | Network minus online WPE at 1.0 m/s | Network minus DNN-WPE at 1.0 m/s |
|---|---|---|---|---|
| sc203 | 0.45 s | +5.5 dB | +0.49 dB | +0.73 dB |
| pc226 | 0.47 s | +8.5 dB | -0.07 dB | +0.12 dB |
| tc352 | 0.59 s | +5.1 dB | +0.09 dB | +0.31 dB |
| pb132 | 0.64 s | +3.9 dB | +0.15 dB | +0.43 dB |
| sa203 | 0.74 s | +2.7 dB | +0.46 dB | +0.67 dB |
| se203 | 0.76 s | +2.7 dB | +0.98 dB | +1.14 dB |
| tb103 | 0.84 s | +4.6 dB | +0.66 dB | +0.85 dB |

Limits of these numbers:

- Seven rooms of one university. Rooms with more than 0.9 s of decay time are not covered.
- The speech is convolved with measured impulse responses, not recorded. The rooms are real, the walk is not: constant speed, no turning of the head, no steps, no noise. Recorded speech follows in [2.12](#212-real-recordings-of-a-moving-loudspeaker).
- The measurement used a loudspeaker, which is directional, on a path around the microphone. A person walking across a room turns away from the microphone at times.
- The responses end after 300 ms, so the late reverberation of the longer rooms is missing, for all methods.
- The filters keep the settings that the simulation chose for each speed. Settings chosen in measured rooms could make them better.
- The filters are those of 2.6, none is made for moving speakers. The same four test speakers as before, one microphone.
- The database may be used for non-commercial purposes only. The repository contains scores, no audio and no impulse responses.

## 2.12 Real recordings of a moving loudspeaker

> Measured again with stronger filters in [2.13](#213-were-the-filters-at-their-best): the three answers stay, but the lead in the brisk recordings is 0.83 instead of 1.37 dB (online WPE) and 0.42 instead of 1.12 dB (DNN-WPE). In the slow ones it is gone over DNN-WPE.
> **Over a filter made for moving speakers ([2.14](#214-filters-made-for-moving-speakers)) the lead in the brisk recordings is open** (0.25 ± 0.29 dB).

**Why.** Up to here dry speech was convolved with impulse responses, simulated or measured. [RealMAN](https://github.com/Audio-WestlakeU/RealMAN) (Yang et al. 2024, [paper](https://arxiv.org/abs/2406.19959), CC BY 4.0) has real recordings: Mandarin speech
from a loudspeaker that stood in real rooms or was pushed through them, with its place every 0.1 s and the direct sound at the microphone.

**Method.** Networks, filters and their settings are those of 2.10 and 2.11, nothing was trained or tuned. The rules were written into [PLAN.md](../PLAN.md) before any audio was downloaded. They entered the repository together with the results, so its history does not show
this order.

- 13 rooms with a decay time of 0.38 to 0.89 s: seven living rooms, two classrooms, two cafeterias and two offices. Microphone 0, the version without added noise, 16 kHz, high-pass at 100 Hz because the rooms rumble.
- Recordings of 20 s in three groups: *standing*, *slow* (0.05 to 0.15 m/s on average, 8 rooms) and *brisk* (0.25 to 0.52 m/s). Up to 12 brisk ones per room were drawn, each with a standing and a slow partner at about the same distance (in Cafeteria3 the standing ones are 0.7 m nearer). The filters get the settings
  that 2.10 chose for 0, 0.1 and 0.3 m/s. Walking pace (1 m/s) does not occur.
- Between the sentences 0.3 to 0.7 s are missing. The sentences are joined without a gap. With silence in the gaps both filters would do nothing: they weigh every frame with one over its power, and silence then outweighs everything else.
- The target is as before the direct sound with the first 50 ms after it, but only the direct sound is published. So the target is estimated: in every STFT band a filter that changes over time is fitted from the direct sound to the recording, and its first 48 ms make the target
  (`src/awm/reference.py`).

```bash
python scripts/check_reference.py --grid --jobs 5 --out results/reference_check_2_12.json   # 1.4 h, needs the rooms of 2.11
python scripts/fetch_realman.py --out data/measured --choice results/realman_choice_2_12.json   # 0.7 GB, single files from inside the archives
python scripts/real_recordings.py --check --jobs 5 --out results/realman_checks_2_12.json
python scripts/real_recordings.py --checks results/realman_checks_2_12.json --jobs 5 --out results/realman_2_12.json   # 2.1 h
python scripts/real_recordings.py --look results/realman_2_12.json   # what else differs between the groups
python scripts/real_recordings.py --replot results/walking_2_11.json results/realman_2_12.json --figure results/realman_2_12.svg
```

**Checks before the test.**

- *Is the estimated target good enough?* In the seven rooms of 2.11 the true one is known (21 recordings at 0, 0.1 and 0.3 m/s, first network). The estimate reaches 17.5 to 20.5 dB SI-SDR against it, 14.8 to 16.4 dB with made-up noise. What counts is the comparison: the network's lead over each filter
  is on average within 0.11 dB of the true one in all five cases tried. Scored against the direct sound alone it would be wrong by up to 1.1 dB.
- *Do recording and direct sound belong together, and is the recording quiet enough?* 391 of 393 passed, one was out of place and one too noisy. All 13 rooms stay (8 in the slow group).

![SI-SDR gain of the mask network, online WPE and DNN-WPE against the speed, with speech through measured impulse responses and in real recordings](../results/realman_2_12.svg)

SI-SDR gain over the input in dB, seconds 11 to 20, means over rooms with 95 % intervals (t distribution):

| | Standing | Slow | Brisk |
|---|---|---|---|
| Recordings, rooms | 150, 13 | 92, 8 | 149, 13 |
| Input SI-SDR | +6.69 ± 1.31 | +7.08 ± 1.42 | +7.01 ± 1.03 |
| Mask network | +1.96 ± 0.36 | +2.13 ± 0.46 | +1.92 ± 0.28 |
| Online WPE | +2.72 ± 0.30 | +1.20 ± 0.29 | +0.55 ± 0.19 |
| DNN-WPE | +2.74 ± 0.33 | +1.31 ± 0.33 | +0.81 ± 0.22 |
| Network minus online WPE, paired | -0.76 ± 0.46 | +0.92 ± 0.40 | +1.37 ± 0.31 |
| Network minus DNN-WPE, paired | -0.78 ± 0.54 | +0.82 ± 0.41 | +1.12 ± 0.36 |
| *Measured impulse responses (2.11), 0, 0.1 and 0.3 m/s:* minus online WPE | -1.34 ± 0.69 | -0.29 ± 0.44 | +0.40 ± 0.34 |
| minus DNN-WPE | -0.99 ± 0.72 | -0.19 ± 0.47 | +0.40 ± 0.37 |

The questions, by the rules of the plan:

| Question | Difference in dB | Answer |
|---|---|---|
| Does movement shift the balance towards the network (lead brisk minus standing)? | +2.13 ± 0.29 (online WPE), +1.90 ± 0.32 (DNN-WPE) | **confirmed** |
| Is the network ahead in the brisk recordings? | +1.37 ± 0.31, +1.12 ± 0.36 | **confirmed** |
| Are the filters ahead in the standing ones? | 0.76 ± 0.46, 0.78 ± 0.54 | **confirmed** |
| *Reported only:* is the network ahead in the slow ones? | +0.92 ± 0.40, +0.82 ± 0.41 | confirmed |
| *Reported only:* is its lead larger in the brisk than in the slow ones (8 rooms)? | +0.35 ± 0.54, +0.15 ± 0.56 | open |

- **The finding of 2.10 and 2.11 holds in real recordings, and more clearly than in 2.11.** In the brisk recordings the network is ahead of both filters in each of the 13 rooms, in 93 % (online WPE) and 92 % (DNN-WPE) of the recordings. It does not rest on single seconds: in the median second the lead
  is 1.40 ± 0.32 and 1.14 ± 0.34 dB, and no filter ever falls more than 5 dB below the input (the network does in one second of 3908).
- **Movement costs the filters and not the network.** From standing to brisk online WPE loses 2.18 ± 0.23 dB and DNN-WPE 1.94 ± 0.25 dB, 70 to 80 % of their gain. The network changes by -0.04 ± 0.19 dB.
- **Slow movement is enough here.** In 2.11 the filters were slightly ahead at 0.1 m/s, here the network is, in all 8 rooms. Noise can explain part of it: in the trial with made-up noise it moved the lead over online WPE at 0.1 m/s from +0.09 to +0.44 dB. Real movement is also uneven (the loudspeaker nearly
  stands still during 13 % of the slow recordings). I did not separate these causes.
- **Part of the larger lead is the network's.** It gains 0.6 to 0.8 dB more than in the rooms of 2.11, in all three groups. I do not know why. The filters gain as much as there or more when the loudspeaker stands (0.0 and +0.4 dB), and 0.1 to 0.4 dB less when it moves.
- **With a standing loudspeaker the old order returns**, as in 2.5 and 2.6: the network is ahead by 1.9 dB (online WPE) and 1.1 dB (DNN-WPE) in the first two seconds, level with online WPE in the third and behind from the fourth on.
- **The four trainings agree** (brisk: +1.25 to +1.50 dB against online WPE, +0.98 to +1.24 dB against DNN-WPE). So does a second estimate of the target with a longer window (+1.30 and +1.06 dB, the same answers).

What else could explain the difference between the groups? This was looked at after scoring. Brisk minus standing, paired over the rooms: the recordings are not noisier (quietest frames -0.40 ± 1.32 dB), not farther away (+0.06 ± 0.12 m) and not more reverberant (input SI-SDR +0.32 ± 0.48 dB).

| Room | Decay time | Standing: minus online WPE, DNN-WPE | Slow | Brisk |
|---|---|---|---|---|
| LivingRoom3 | 0.38 s | -1.90, -2.15 dB | +0.16, +0.16 dB | +0.33, +0.02 dB |
| LivingRoom6 | 0.40 s | -0.61, -0.72 dB | +0.38, +0.25 dB | +1.66, +1.45 dB |
| LivingRoom4 | 0.43 s | -1.61, -1.72 dB | +1.36, +1.09 dB | +0.79, +0.29 dB |
| OfficeRoom2 | 0.49 s | -0.87, -0.98 dB | +0.76, +0.68 dB | +1.76, +1.42 dB |
| LivingRoom5 | 0.56 s | -0.59, -0.68 dB | +0.99, +0.74 dB | +0.89, +0.52 dB |
| LivingRoom1 | 0.60 s | -0.16, +0.09 dB | - | +1.48, +1.36 dB |
| Classroom2 | 0.68 s | -2.15, -2.10 dB | - | +1.09, +0.76 dB |
| LivingRoom7 | 0.68 s | -0.27, -0.50 dB | +1.07, +0.95 dB | +1.55, +1.30 dB |
| Cafeteria1 | 0.76 s | -0.07, -0.06 dB | - | +2.01, +1.78 dB |
| Classroom1 | 0.82 s | -0.14, +0.02 dB | +1.62, +1.69 dB | +1.40, +1.24 dB |
| Cafeteria3 | 0.84 s | -1.38, -1.70 dB | - | +1.02, +0.85 dB |
| LivingRoom2 | 0.84 s | +0.19, +0.58 dB | - | +2.04, +2.02 dB |
| OfficeRoom4 | 0.89 s | -0.31, -0.23 dB | +1.06, +0.96 dB | +1.84, +1.50 dB |

Limits of these numbers:

- It is a loudspeaker that somebody pushes, not a person who walks and talks. It moves at 0.25 to 0.52 m/s, slower than normal walking.
- The standing loudspeaker mostly faces the microphones, the moving one its way. So the first question also contains the direction. The input SI-SDR gives no sign of it, but that is not a proof. Brisk against slow would be free of it, and that question is open.
- The target is estimated. The trial shows that the comparison survives this on seven other rooms, not on these.
- Where sentences were joined, the moving loudspeaker jumps by the way of 0.3 to 0.7 s. In the trial such joins changed the lead at 0.1 and 0.3 m/s by at most 0.06 dB.
- The network never saw Mandarin or noise in training. The recordings contain the noise of the empty room only. The parts of RealMAN with added noise were not used.
- One microphone of 32. The filters are those of 2.6 with the settings of the simulation. Methods for moving speakers or several microphones were not tested.

## 2.13 Were the filters at their best?

> The filters of this section have a constant forgetting factor, and the leads over a moving speaker below are leads over such filters. [2.14](#214-filters-made-for-moving-speakers) adds filters made for moving speakers: over the better one the lead in real recordings is open.
> [2.15](#215-the-first-seconds-against-filters-set-for-them) sets filters for the first seconds: the network keeps the first second after the start and after a change of position, not the second one.

**Why.** They were not. Up to here online WPE and DNN-WPE put out each frame with the filter from before that frame and updated the filter afterwards, like `nara_wpe`. While planning the next step I saw that papers on Kalman filters for dereverberation
([Lemercier et al. 2022](https://arxiv.org/abs/2204.02741)) do it the other way round: update first, then put out the frame. That is just as causal and has the same latency of 32 ms. A trial on three validation recordings gained 0.2 to 0.6 dB. So the filters
in 2.5 to 2.12 were weaker than they could have been, and the leads of the network over them too large.

**Method.** The rules were in [PLAN.md](../PLAN.md), and in the repository, before anything was tuned or scored. No new training, no new question about old data except one:

- `online_wpe(after=True)` and `dnn_wpe(after=True)` put out each frame after the update. The tests check that this is the input minus the prediction of the updated filter and that no output depends on a later frame. The output after the update is
  the one before it times a factor between 0 and 1, so it costs no computing time.
- The settings, and the place of the output with them, were chosen again on the validation rooms with the grids, recordings and criteria of 2.6, 2.8 and 2.10. Where the best forgetting lay at the end of a grid, the grid was extended once
  (0.999 for the start, 0.98 for the change of position).
- Then the test recordings of 2.6 to 2.12 were scored again and every question was answered again, word for word. One was added: *the network is ahead in the first second* (and in the second one) if it is at least 0.2 dB above both filters with the interval above 0, on the 40 new rooms and on MIT.
- The networks did not change. Their scores came out the same as before in every one of the seven sets, so every difference comes from the filters. The recursion now updates 16 frames at once, for speed. With the output before the update it
  gives the stored scores of 2.8 again (36 settings, largest difference 6e-13 dB).

What the output after the update is worth on the validation rooms, first network, mean gain in dB by the criterion of each step:

| | Best with the output before | The same setting, output after | Best with the output after | Chosen: taps, forgetting |
|---|---|---|---|---|
| Start, online WPE | +3.04 | +3.16 | +3.16 | 40, 0.999 |
| Start, DNN-WPE | +3.01 | +3.18 | +3.23 | 60, 0.999 |
| Change of position, online WPE | +2.42 | +2.64 | +2.64 | 40, 0.995 |
| Change of position, DNN-WPE | +2.60 | +2.85 | +2.94 | 40, 0.99 |
| 0 m/s, online WPE and DNN-WPE | +3.34, +3.32 | +3.36, +3.36 | +3.38, +3.36 | 40, 0.999 for both |
| 0.1 m/s | +1.46, +1.68 | +1.66, +2.06 | +1.66, +2.09 | 20, 0.995 and 40, 0.99 |
| 0.3 m/s | +1.15, +1.23 | +1.21, +1.45 | +1.30, +1.64 | 20, 0.995 and 20, 0.98 |
| 1.0 m/s | +1.09, +1.08 | +1.14, +1.15 | +1.14, +1.22 | 40, 0.999 and 20, 0.99 |

The output after the update won in every case. The other settings stay those of 2.6 (power over 5 and 3 frames, regularisation 100 and 1000, floor 0.01). The best switching time from the network to the filter is still 2 s, and after a change of position
the guided filter is again better restarted.

```bash
python scripts/tune_assisted_filter.py --n-items 40 --jobs 5 --without-fcp --after 0 1 --out results/time_course_2_13_grid1.json   # 14 min; the grid files are not in the repository, the last file holds all scores
python scripts/tune_assisted_filter.py --n-items 40 --jobs 5 --without-fcp --after 0 1 --taps 40 60 --wpe-power-frames 5 8 --wpe-regularisation 30 100 --dnn-power-frames 3 5 --dnn-regularisation 1000 3000 --dnn-floor 0.01 0.1 --add-to results/time_course_2_13_grid1.json --out results/time_course_2_13_grid2.json   # 13 min
python scripts/tune_assisted_filter.py --n-items 40 --jobs 5 --without-fcp --after 0 1 --taps 40 --alpha 0.9999 0.999 --wpe-power-frames 5 --wpe-regularisation 100 --dnn-power-frames 3 --dnn-regularisation 300 500 1000 2000 --add-to results/time_course_2_13_grid2.json --out results/time_course_2_13_grid3.json   # 4 min
python scripts/tune_assisted_filter.py --n-items 40 --jobs 5 --without-fcp --after 1 --taps 40 60 --alpha 0.999 --wpe-power-frames 5 --wpe-regularisation 30 100 --dnn-power-frames 3 --dnn-regularisation 500 1000 --dnn-floor 0.01 --add-to results/time_course_2_13_grid3.json --out results/time_course_2_13_settings.json   # 2 min
python scripts/position_change.py --tune --after 0 1 --dnn-taps 40 20 --rooms data/rirs_val_positions.npz --split val --seed 1 --n-items 40 --jobs 5 --out results/position_change_2_13_grid.json   # 34 min
python scripts/position_change.py --tune --after 1 --dnn-taps 40 20 --forgetting 0.98 --add-to results/position_change_2_13_grid.json --rooms data/rirs_val_positions.npz --split val --seed 1 --n-items 40 --jobs 5 --out results/position_change_2_13_settings.json   # 4 min
python scripts/walking_speaker.py --tune --after 1 --add-to results/walking_2_10_settings.json --split val --jobs 5 --out results/walking_2_13_settings.json   # 50 min
```

The validation runs with four networks (`results/{time_course,position_change}_2_13_val.json`) and the seven test runs use the commands of 2.6 to 2.12 with the new settings:

```bash
python scripts/time_course.py --settings results/time_course_2_13_settings.json --new-rooms data/rirs_new.npz --seed 1 --without-fcp --n-items 600 --switch 2 --model runs/crn_2_3.pt runs/crn_2_3_seed2.pt runs/crn_2_3_seed3.pt runs/crn_2_3_seed4.pt --jobs 5 --out results/time_course_2_13_new.json   # 35 min
python scripts/time_course.py --settings results/time_course_2_13_settings.json --measured data/measured/mit.npz --without-fcp --n-items 300 --switch 2 --model runs/crn_2_3.pt runs/crn_2_3_seed2.pt runs/crn_2_3_seed3.pt runs/crn_2_3_seed4.pt --jobs 5 --out results/time_course_2_13_mit.json   # 19 min
python scripts/position_change.py --settings results/position_change_2_13_settings.json --after-switch restarted --rooms data/rirs_move.npz --seed 2 --jobs 5 --out results/position_change_2_13_test.json   # 58 min
python scripts/position_change.py --settings results/position_change_2_13_settings.json --after-switch restarted --measured data/measured/ace.npz --n-items 150 --jobs 5 --out results/position_change_2_13_ace.json   # 30 min
python scripts/walking_speaker.py --settings results/walking_2_13_settings.json --seed 3 --n-rooms 400 --jobs 5 --out results/walking_2_13_test.json   # 2.6 h
python scripts/walking_speaker.py --settings results/walking_2_13_settings.json --measured data/measured/tau.npz --seed 4 --jobs 5 --out results/walking_2_13_tau.json   # 1.6 h
python scripts/real_recordings.py --settings results/walking_2_13_settings.json --checks results/realman_checks_2_12.json --jobs 5 --out results/realman_2_13.json   # 2.0 h
python scripts/compare_filters.py --out results/stronger_filters_2_13.json   # everything before and now, and the check of the networks' scores
```

### Before and now

The lead of the network in dB, means over rooms and over the four trainings. A negative number is a lead of the filter.

| | Over online WPE, before | Now | Over DNN-WPE, before | Now |
|---|---|---|---|---|
| Start, 40 new simulated rooms, second 1 | +2.28 ± 0.34 | **+2.05 ± 0.35** | +1.26 ± 0.11 | **+0.90 ± 0.13** |
| second 2 | +1.04 ± 0.31 | **+0.75 ± 0.30** | +0.29 ± 0.16 | **+0.23 ± 0.18** |
| seconds 3 to 10 | -0.94 ± 0.20 | **-1.00 ± 0.21** | -1.17 ± 0.22 | **-1.31 ± 0.21** |
| Start, MIT (139 places), second 1 | +2.88 ± 0.39 | **+2.42 ± 0.41** | +1.11 ± 0.24 | **+0.78 ± 0.24** |
| second 2 | +1.38 ± 0.39 | **+0.76 ± 0.38** | +0.27 ± 0.24 | **+0.24 ± 0.28** |
| seconds 3 to 10 | -1.58 ± 0.22 | **-1.64 ± 0.22** | -1.95 ± 0.20 | **-2.18 ± 0.21** |
| Change of position, 40 simulated rooms, seconds 1 and 2 after it | +1.87 ± 0.53 | **+1.63 ± 0.54** | +1.38 ± 0.41 | **+1.12 ± 0.50** |
| Change of position, ACE (6 measured rooms) | +1.64 ± 0.38 | **+1.17 ± 0.38** | +1.77 ± 0.37 | **+0.65 ± 0.42** |
| Walking, 40 simulated rooms, seconds 11 to 20, 0 m/s | -1.38 ± 0.40 | **-1.34 ± 0.41** | -1.52 ± 0.32 | **-1.55 ± 0.32** |
| 0.1 m/s | +0.64 ± 0.34 | **+0.49 ± 0.34** | +0.39 ± 0.29 | **+0.23 ± 0.32** |
| 0.3 m/s | +0.76 ± 0.31 | **+0.81 ± 0.30** | +0.66 ± 0.27 | **+0.95 ± 0.33** |
| 1.0 m/s | +0.82 ± 0.31 | **+0.78 ± 0.31** | +0.63 ± 0.24 | **+0.92 ± 0.26** |
| Walking, TAU-SRIR (7 measured rooms), 0 m/s | -1.34 ± 0.69 | **-1.44 ± 0.69** | -0.99 ± 0.72 | **-1.04 ± 0.73** |
| 0.1 m/s | -0.29 ± 0.44 | **-0.52 ± 0.45** | -0.19 ± 0.47 | **-0.90 ± 0.44** |
| 0.3 m/s | +0.40 ± 0.34 | **-0.04 ± 0.35** | +0.40 ± 0.37 | **-0.42 ± 0.27** |
| 1.0 m/s | +0.39 ± 0.34 | **+0.32 ± 0.34** | +0.61 ± 0.32 | **+0.16 ± 0.33** |
| Real recordings, RealMAN (13 rooms), standing | -0.76 ± 0.46 | **-0.85 ± 0.46** | -0.78 ± 0.54 | **-0.86 ± 0.54** |
| slow, 0.05 to 0.15 m/s (8 rooms) | +0.92 ± 0.40 | **+0.66 ± 0.39** | +0.82 ± 0.41 | **+0.09 ± 0.35** |
| brisk, 0.25 to 0.52 m/s | +1.37 ± 0.31 | **+0.83 ± 0.32** | +1.12 ± 0.36 | **+0.42 ± 0.25** |

![SI-SDR gain of the mask network, online WPE and DNN-WPE in each of the first ten seconds, on 40 simulated rooms and on MIT](../results/time_course_2_13.svg)

![SI-SDR gain of the mask network and of online WPE before and after a change of position, on 40 simulated rooms and on ACE](../results/position_change_2_13.svg)

![SI-SDR gain of the mask network, online WPE and DNN-WPE against the speed of the speaker, in 40 simulated and in seven measured rooms](../results/walking_2_13.svg)

![SI-SDR gain of the three methods with a standing, a slow and a brisk loudspeaker, with speech through measured impulse responses and in real recordings](../results/realman_2_13.svg)

### The questions again

| Question | Before | Now |
|---|---|---|
| 2.6: does a filter guided by the network close the gap at the start? | no | **no**: 0.90 ± 0.13 and 0.78 ± 0.24 dB behind the network in the first second, 0.23 and 0.24 dB in the second (allowed: 0.2 dB) |
| 2.6: would a cleverer hand-over be worth building (oracle minus fixed switch, at least 0.3 dB)? | yes in the simulation, no on MIT | the same: +0.45 ± 0.08 and +0.26 ± 0.05 dB |
| 2.7: is DNN-WPE the better filter after the switch? | yes, +0.18 ± 0.10 dB | **yes**, +0.25 ± 0.09 dB (MIT +0.43 ± 0.09 dB) |
| New: is the network ahead of both filters in the first second? | | **yes**, on the new rooms and on MIT |
| New: and in the second one? | | on the new rooms yes, by a hair, **on MIT no** |
| 2.8, 2.9: does the network lead again after a change of position (against online WPE)? | yes | **yes**, simulated and on ACE |
| 2.8, 2.9: is the old state of online WPE better than an empty one? | simulated better, on ACE worse | the same: +0.69 ± 0.28 and -0.37 ± 0.20 dB |
| 2.8, 2.9: is it worth going back to the network and restarting DNN-WPE? | yes: +0.58 and +0.68 dB over ten seconds | yes, but for less: +0.33 ± 0.18 and +0.20 ± 0.11 dB, on ACE just above the threshold of 0.2 dB |
| 2.10: is the network the better choice at walking pace, in the simulation? | yes | **yes** |
| 2.10: from which speed on? | 0.1 m/s | **0.3 m/s** |
| 2.10: does walking harm the network? | no | no (the same scores) |
| 2.11: is the network ahead at 1.0 m/s in measured rooms? | confirmed | **open** against both filters |
| 2.11: and at 0.3 m/s? | confirmed | **contradicted**: DNN-WPE is ahead by 0.42 ± 0.27 dB, online WPE is level |
| 2.11: does walking harm the filters? the network? | confirmed; open | the same: -1.89 ± 0.38 and -1.33 ± 0.45 dB; -0.13 ± 0.07 dB |
| 2.12: does movement shift the balance towards the network in real recordings? | confirmed | **confirmed**: +1.68 ± 0.27 and +1.28 ± 0.37 dB |
| 2.12: is the network ahead in the brisk recordings? | confirmed | **confirmed**, with 61 % (online WPE) and 38 % (DNN-WPE) of the old lead |
| 2.12: are the filters ahead in the standing ones? | confirmed | **confirmed** |
| 2.12, reported only: is the network ahead in the slow ones? | confirmed | online WPE confirmed, **DNN-WPE open** |
| 2.12, reported only: is its lead larger in the brisk than in the slow ones? | open | open: +0.07 ± 0.55 and +0.27 ± 0.43 dB |

**Four answers change:** 2.10 from which speed on (against DNN-WPE I had counted 0.1 m/s as open already), 2.11 at 1.0 and at 0.3 m/s, and 2.12 for the slow recordings against DNN-WPE. The rule for "2.11 holds in real recordings" still says yes, because it only looks at RealMAN. But the lead that it
refers to is no longer there in the rooms of 2.11, so I do not use that sentence any more.

What the numbers show:

- **The start and the time after a jump stay with the network.** In the first second it is ahead of both filters, in the simulation and on MIT, by 0.78 to 2.42 dB, and with each of the four trainings (at least +0.63 dB). After a change of position it leads for two seconds, on ACE only for one over DNN-WPE.
- **In the second second I count the lead over DNN-WPE as open**, although the rule says yes on the new rooms. The settings were chosen for the whole ten seconds, and there DNN-WPE with 60 taps is 0.05 dB better than with 40. In the second second alone it is 0.4 dB worse on the validation rooms. A filter
  chosen for the start would probably be level.
- **In measured rooms there is no lead over a walking speaker's filters any more.** At 0.1 m/s both filters are ahead, at 0.3 m/s DNN-WPE is, at 1.0 m/s nobody is clearly ahead.
- **In real recordings the lead holds, but over the better filter it is little more than a third of what it was**: 0.42 ± 0.25 dB over DNN-WPE in the brisk recordings, in 10 of 13 rooms and 75 % of the recordings (median second +0.41 ± 0.23 dB), with each training (+0.30 to +0.53 dB). Over online WPE it is 0.83 ± 0.32 dB, in 12 rooms. That the lead is there and not on TAU-SRIR at
  the same speed comes mostly from the network, which gains 1.92 dB here and 1.28 dB there. DNN-WPE gains 1.50 and 1.69 dB. Why the network does better on RealMAN is as unknown as in 2.12.
- **In measured rooms the filters do follow a slow speaker.** In 2.10 and 2.11 I wrote that from 0.3 m/s on they do not, because the setting for a standing speaker was as good. With the output after the update that holds only in the simulation (+1.10 against +1.21 dB at 0.3 m/s). On TAU-SRIR the setting for 0.3 m/s is better
  by 0.35 dB (online WPE, +1.31 against +0.96 dB), and DNN-WPE with a memory of about 0.4 s gets +1.69 dB.
- **The simulation is harder on the filters than measured rooms.** At 0.3 m/s it puts the network 0.81 and 0.95 dB ahead, the seven measured rooms put it 0.04 and 0.42 dB behind. For moving speakers its leads should not be taken as a forecast.
- **DNN-WPE got worse on the simulated test rooms** at 0.3 and 1.0 m/s, by 0.29 ± 0.27 and 0.29 ± 0.15 dB. The faster forgetting that won on the 20 validation rooms does not carry over to the 40 test rooms. Against the older and better DNN-WPE of 2.10 the network's lead at 1.0 m/s is 0.63 dB, so the answer to the first question of 2.10
  does not depend on it.
- **Going back to the network after a jump hardly pays any more in measured rooms.** On ACE 0.17 ± 0.06 dB of the 0.20 dB come from restarting the filter and 0.04 ± 0.06 dB from the two seconds with the network. In the second of these the restarted DNN-WPE has caught up. In the simulation it is 0.14 ± 0.13 and 0.20 ± 0.06 dB. From a cold start the network adds
  0.11 dB over ten seconds to DNN-WPE alone (+3.30 against +3.19 dB on the new rooms).
- **Most of the change comes from the place of the output**, not from the new search: on the validation rooms the old settings with the output after the update already have about half of the gain or more in every case but one (online WPE at 0.3 m/s).

Limits of these numbers:

- The test recordings are not new. The scores of the networks on them were known when the filters were changed, those of the new filters were not, and nothing was chosen on them.
- Not repeated: 2.5, online FCP, the 20 old rooms and AIR, and the seconds 11 to 20 of 2.7, where the filter was ahead already. The leads of the network in 2.5 and in the tables of 2.6 are probably too large by a similar amount.
- One mistake of this kind was found late, by reading other papers. There may be more. The filters still have a constant forgetting factor; filters made for moving speakers follow in [2.14](#214-filters-made-for-moving-speakers). They take the lead of 0.42 dB down to 0.25 ± 0.29 dB.
- All limits of 2.6 to 2.12 stay: four test speakers in the simulated and convolved sets, one microphone, a loudspeaker instead of a person, an estimated target in RealMAN.

## 2.14 Filters made for moving speakers

**Why.** In 2.10 to 2.13 the network met filters with a constant forgetting factor. Such a filter can follow a moving speaker or estimate well, not both, and there are filters made for this case. A lead of 0.42 dB in real recordings says little as long as they are missing.

**Method.** The rules were in [PLAN.md](../PLAN.md), and in the repository, before anything was tuned or scored. No new training. Two published ideas, each weighted with the power of the input ("tracking WPE", the counterpart of online WPE) and with that of the network's
output ("tracking DNN-WPE", the counterpart of DNN-WPE), one microphone, delay of 48 ms, each frame put out after the update:

- **Kalman filter** ([Braun and Habets 2016](https://doi.org/10.1109/LSP.2016.2616888), in the form of [Lemercier et al. 2022](https://arxiv.org/abs/2204.02741)). The filter is taken for a random walk: in every frame its uncertainty grows by a constant, where constant forgetting multiplies it. In bands and
  at times without speech the uncertainty then does not run away.
- **Varying forgetting** ([Xiang et al. 2018](https://arxiv.org/abs/1802.08997)). One forgetting factor for all bands: 0.99 for 3 s after the start and after every detected change, close to 1 otherwise. A change is detected when the smoothed relative change of the filters exceeds a threshold times its
  lowest value of the last 35 frames.

The tests check the Kalman filter and varying forgetting against slow textbook versions of the equations, that they turn into the filters of 2.13 when nothing grows and nothing varies, that no output depends on a later frame, and that both adapt faster than a filter with a long memory after a jump in a
synthetic room.

**Settings.** Chosen for each speed on the 40 validation recordings of 2.10, seconds 11 to 20, first network. Kalman filter: constant of -45, -55, -65 or -75 dB, 40, 20 or 10 taps, extended once where the best lay at an end (to -85 dB or 60 taps, for 0 m/s and, with the input's power,
1.0 m/s). Varying forgetting: 40 or 20 taps, lowest steady factor 0.998 or 0.99, threshold 1.5 or 3. For each weight the idea with the better mean over 0.1, 0.3 and 1.0 m/s goes to the test. Gain in dB:

| | 0 m/s | 0.1 m/s | 0.3 m/s | 1.0 m/s | Mean while moving |
|---|---|---|---|---|---|
| Online WPE (2.13) | +3.38 | +1.66 | +1.30 | +1.14 | +1.37 |
| Weight from the input, **Kalman filter** | +3.46 | +1.58 | +1.26 | +1.12 | **+1.32** |
| Weight from the input, varying forgetting | +3.35 | +1.46 | +1.15 | +1.13 | +1.25 |
| Weight from the input, Kalman filter as published | +0.09 | +0.04 | -0.11 | -0.40 | -0.15 |
| DNN-WPE (2.13) | +3.36 | +2.09 | +1.64 | +1.22 | +1.65 |
| Weight from the network, **Kalman filter** | +3.67 | +2.45 | +1.98 | +1.49 | **+1.97** |
| Weight from the network, varying forgetting | +3.32 | +1.72 | +1.38 | +1.19 | +1.43 |
| Weight from the network, Kalman filter as published | -0.70 | -0.67 | -0.57 | -0.93 | -0.72 |
| Mask network, first training | +2.82 | +2.83 | +2.90 | +2.78 | +2.84 |

The Kalman filter wins for both weights. Its settings: -55 dB and 20 taps while moving (with the input's power at 1.0 m/s -65 dB and 40 taps), -75 dB and 60 taps at 0 m/s. With the network's power it is 0.3 to 0.4 dB better than DNN-WPE at every speed. **With the input's own power neither idea is better than
constant forgetting** once somebody moves. The published form of the Kalman filter (-35 dB, 10 taps, the last change of the filter added to the constant) was made for two microphones and follows far too fast with one.

```bash
python scripts/tracking_filters.py --tune --jobs 5 --out results/tracking_2_14_settings.json   # 1.9 h
python scripts/tracking_filters.py --test realman --settings results/tracking_2_14_settings.json --jobs 5 --out results/tracking_2_14_realman.json   # 2.2 h
python scripts/tracking_filters.py --test tau --settings results/tracking_2_14_settings.json --jobs 5 --out results/tracking_2_14_tau.json   # 1.7 h
python scripts/tracking_filters.py --best-of --jobs 5 --out results/tracking_2_14_best_of.json   # 0.9 h
python scripts/tracking_filters.py --summarise --out results/tracking_2_14.json --figure results/tracking_2_14.svg
```

The test recordings, targets and groups are those of 2.12 (RealMAN) and 2.11 (TAU-SRIR). Each group gets the settings of the matching speed, as before (standing 0, slow 0.1, brisk 0.3 m/s). No device knows the speed, so this is an upper limit for the filters. The networks were scored again as a check:
their scores are those of 2.13 in every second, so every difference comes from the filters.

### Result

SI-SDR gain in dB in the seconds 11 to 20, means over rooms with 95 % intervals (t distribution), four trainings averaged:

| RealMAN, real recordings | Standing, 150 in 13 rooms | Slow, 92 in 8 rooms | Brisk, 149 in 13 rooms |
|---|---|---|---|
| Mask network | +1.96 ± 0.36 | **+2.13 ± 0.46** | **+1.92 ± 0.28** |
| Online WPE (2.13) | +2.81 ± 0.30 | +1.46 ± 0.29 | +1.09 ± 0.19 |
| Tracking WPE | +2.99 ± 0.31 | +1.39 ± 0.28 | +1.03 ± 0.19 |
| DNN-WPE (2.13) | +2.83 ± 0.33 | +2.04 ± 0.42 | +1.50 ± 0.21 |
| Tracking DNN-WPE | **+3.23 ± 0.31** | +2.03 ± 0.34 | +1.67 ± 0.23 |
| Network minus tracking WPE, paired | -1.03 ± 0.44 | +0.74 ± 0.43 | +0.89 ± 0.32 |
| **Network minus tracking DNN-WPE, paired** | -1.27 ± 0.43 | +0.10 ± 0.34 | **+0.25 ± 0.29** |
| Tracking WPE minus online WPE, paired | +0.18 ± 0.05 | -0.07 ± 0.05 | -0.05 ± 0.03 |
| Tracking DNN-WPE minus DNN-WPE, paired | +0.40 ± 0.15 | 0.00 ± 0.11 | +0.17 ± 0.11 |

| TAU-SRIR, 140 recordings in 7 measured rooms | 0 m/s | 0.1 m/s | 0.3 m/s | 1.0 m/s |
|---|---|---|---|---|
| Mask network | +1.38 ± 0.25 | +1.33 ± 0.25 | +1.28 ± 0.22 | **+1.24 ± 0.22** |
| Online WPE (2.13) | +2.82 ± 0.56 | +1.85 ± 0.26 | +1.31 ± 0.22 | +0.93 ± 0.21 |
| Tracking WPE | **+3.10 ± 0.60** | +1.71 ± 0.25 | +1.21 ± 0.21 | +0.97 ± 0.21 |
| DNN-WPE (2.13) | +2.42 ± 0.59 | **+2.23 ± 0.26** | **+1.69 ± 0.20** | +1.09 ± 0.19 |
| Tracking DNN-WPE | +2.88 ± 0.56 | +2.02 ± 0.28 | +1.50 ± 0.22 | +1.15 ± 0.18 |
| Network minus tracking WPE, paired | -1.72 ± 0.74 | -0.37 ± 0.45 | +0.06 ± 0.35 | +0.28 ± 0.34 |
| Network minus tracking DNN-WPE, paired | -1.51 ± 0.69 | -0.68 ± 0.45 | -0.23 ± 0.33 | +0.10 ± 0.29 |
| Tracking WPE minus online WPE, paired | +0.28 ± 0.06 | -0.15 ± 0.03 | -0.10 ± 0.02 | +0.04 ± 0.01 |
| Tracking DNN-WPE minus DNN-WPE, paired | +0.47 ± 0.07 | -0.21 ± 0.08 | -0.19 ± 0.13 | +0.06 ± 0.05 |

![SI-SDR gain of the mask network and of the filters with constant forgetting and with a Kalman filter, in real recordings with a standing, a slow and a brisk loudspeaker, and in seven measured rooms against the speed of the speaker](../results/tracking_2_14.svg)

By the rules of the plan:

| Question | Over tracking WPE | Over tracking DNN-WPE | Answer |
|---|---|---|---|
| 1. Is the network ahead in the brisk recordings of RealMAN? | confirmed | open | **open: the main result does not hold against filters made for moving speakers** |
| 2. Is it ahead on TAU-SRIR at 1.0 m/s? | open | open | open |
| 2. And at 0.3 m/s? | open | open | open (DNN-WPE of 2.13 is ahead there by 0.42 ± 0.27 dB) |
| 3. Does following the speaker help in the brisk recordings (new filter minus the one of 2.13)? | contradicted (-0.05 ± 0.03 dB) | open (+0.17 ± 0.11 dB, less than 0.2) | no filter gains what the validation rooms promised |
| Decides nothing: slow recordings of RealMAN | confirmed | open | open |
| Decides nothing: TAU-SRIR at 0.1 m/s | open | contradicted | **the guided filter is ahead**, by 0.68 ± 0.45 dB |

**So the lead of the network over a speaker who keeps moving is one over filters with constant forgetting.** Against the better of the two new filters it is 0.25 ± 0.29 dB in the brisk recordings, and no lead can be claimed. A stronger network does have one ([2.18](#218-the-stronger-network-with-moving-speakers)).

What the numbers show:

- **Open does not mean gone.** The network is ahead of tracking DNN-WPE in 9 of 13 rooms and 66 % of the recordings, with each of the four trainings (+0.17 to +0.35 dB), median second +0.28 ± 0.26 dB. A lead of this size cannot be told from none with 13 rooms, whose interval is ± 0.29 dB wide.
- **Over filters that run without any network the lead stays**: +0.83 ± 0.32 dB over online WPE and +0.89 ± 0.32 dB over tracking WPE in the brisk recordings, each in 12 of 13 rooms. The filter that catches up needs the output of the same network for its weights. For a speaker who keeps moving, the filter
  behind the network adds nothing that could be shown in the real recordings. In the seven measured rooms it does, up to 0.3 m/s (DNN-WPE).
- **Following the speaker with a Kalman filter is worth little.** On the simulated validation rooms it was worth 0.3 to 0.4 dB over DNN-WPE at every speed. Of that 0.17 dB is left in the brisk recordings and nothing in the slow ones, and on TAU-SRIR at 0.1 and 0.3 m/s constant forgetting is better by 0.2 dB. As in 2.13,
  what wins in the simulation does not have to win in measured rooms.
- **It pays when nobody moves.** There tracking DNN-WPE gains 0.40 ± 0.15 dB (RealMAN) and 0.47 ± 0.07 dB (TAU-SRIR) over DNN-WPE, and the lead of the filters over the network grows to 1.0 to 1.7 dB. That was not a question of the plan. The new filters also have 60 taps there instead of 40.
  On the validation rooms the guided Kalman filter keeps about half of its gain with 40 taps (+3.51 instead of +3.67 dB, DNN-WPE +3.36 dB).
- **The published varying forgetting did not get to the test.** On the validation rooms it was behind the Kalman filter for both weights.

**The upper limit.** In every second of the moving recordings the best of twelve filters was taken, chosen with the target known (both weights; constant forgetting of 0.999, 0.995, 0.99 and 0.98, Kalman filter with -55 and -65 dB; 20 taps, first network):

| First network, seconds 11 to 20 | Slow | Brisk |
|---|---|---|
| Mask network | +2.23 ± 0.46 | +2.05 ± 0.27 |
| Best single filter of the twelve (tracking DNN-WPE, -55 dB) | +2.02 ± 0.34 | +1.69 ± 0.22 |
| Best of twelve in every second | +2.35 ± 0.31 | +2.01 ± 0.23 |
| Network minus best of twelve, paired | -0.12 ± 0.35 | +0.03 ± 0.32 |

The network is not ahead of this limit, so a switch between such filters could in principle close the gap. But it would have to pick the best filter in nearly every second, without the target, only to draw level. The best single filter is the best one in 37 % of the seconds.

Limits of these numbers:

- **The filters were told the speed, the network was not.** Each group has its own settings. One setting for all speeds was not tested and should be worse for the filters.
- The settings come from simulated rooms, where the network's lead is larger than in measured ones. Settings chosen in measured rooms could help the filters: on TAU-SRIR at 0.1 and 0.3 m/s the order of the two guided filters is the reverse of that on the validation rooms.
- The test recordings are not new: the scores of the networks and of the older filters on them were known, those of the new filters were not, and nothing was chosen on them.
- **The start and the change of position are not in this section.** After a jump a Kalman filter could adapt faster than constant forgetting. [2.15](#215-the-first-seconds-against-filters-set-for-them) scores them with these filters too.
- Both ideas were published for several microphones, and both are my own implementations from the papers. They agree with the textbook equations, but were not compared with code of the authors.
- One microphone, no noise added, SI-SDR only, a loudspeaker instead of a person and an estimated target in RealMAN, as in 2.12.

## 2.15 The first seconds against filters set for them

**Why.** The first second of a recording and the time after a change of position are what is left of the network's lead, and there it had only met filters with constant forgetting, set for the mean over a whole recording. A filter can also be set for exactly these seconds.
In a trial on eight validation recordings, filters with 10 instead of 40 taps gained more than 1 dB in the first second.

**Method.** The rules were in [PLAN.md](../PLAN.md), and in the repository, before anything was tuned or scored, apart from that trial. No new training. The network meets four filters. The weights use the power of the input (as in online WPE) or of the network's output (as in DNN-WPE), and for each weight there are two filters:

- **Set for the whole recording**: the setting with the best mean over all its seconds. This is what a device would use.
- **Set for the first seconds**: the setting with the best mean over the seconds 1 and 2 after the start, or after the change of position. This is an upper limit on purpose. Such a filter is worse later, and a device would have to know when to use it.

Both are chosen among constant forgetting, the Kalman filter and, after a change, varying forgetting (all of 2.14), on the 40 validation recordings of 2.13 with the first network. Every filter puts out a frame after its update. The test recordings are those of 2.13, so every difference is paired: 600 in 40 new simulated rooms and
300 on MIT for the start (10 s), 300 in 40 simulated rooms and 150 on ACE for the change of position (20 s, the speaker jumps after 10 s). After a change every filter is also scored emptied at the change.

The tests check the choice by both criteria, the step beyond the grid and the rules on made-up scores. As a check of the script, the filters of 2.13 were scored again on five recordings of each test set: they agree with the stored scores to 0.0001 dB.

**Settings.** 168 settings for the start and 72 for the change of position, and one step further wherever the best lay at an end of the grid (8 and 6 more). Gain on the validation rooms in dB, first network:

| | Chosen | Second 1 | Second 2 | 1 and 2 | Whole recording |
|---|---|---|---|---|---|
| **Start:** mask network | | +2.08 | +2.90 | +2.49 | +2.65 |
| Input's power, set for the whole recording | constant 0.999, 40 taps (that of 2.13) | +0.51 | +2.30 | +1.40 | **+3.16** |
| Input's power, set for the first seconds | constant 0.999, 10 taps | +1.07 | +2.49 | **+1.78** | +2.66 |
| Network's power, set for the whole recording | Kalman filter -65 dB, 40 taps, regularisation 300 | +1.17 | +2.48 | +1.82 | **+3.30** |
| Network's power, set for the first seconds | constant 0.99, 20 taps | +1.51 | +2.75 | **+2.13** | +2.83 |
| DNN-WPE of 2.13, for comparison | constant 0.999, 60 taps | +1.33 | +2.12 | +1.72 | +3.23 |
| **After the change:** mask network | | +2.68 | +3.05 | +2.86 | +2.75 |
| Input's power, set for the whole recording | constant 0.995, 40 taps (that of 2.13) | +1.17 | +2.00 | +1.59 | **+2.64** |
| Input's power, set for the first seconds | Kalman filter -45 dB, 10 taps | +1.39 | +2.22 | **+1.81** | +2.16 |
| Network's power, set for the whole recording | constant 0.99, 60 taps | +1.80 | +2.63 | +2.21 | **+2.98** |
| Network's power, set for the first seconds | Kalman filter -55 dB, 20 taps | +2.06 | +3.08 | **+2.57** | +2.85 |
| DNN-WPE of 2.13, for comparison | constant 0.99, 40 taps | +1.79 | +2.70 | +2.25 | +2.94 |

For the first seconds the best filters are short, 10 or 20 taps instead of 40 or 60. Compared with those set for the whole recording they gain 0.2 to 0.4 dB in the first two seconds and lose 0.1 to 0.5 dB over the recording. The Kalman filter itself is worth little: less than 0.1 dB over constant forgetting for either criterion, except for
the guided filter set for the first seconds after a change (0.25 dB). Varying forgetting is behind everywhere, it notices the change too late.
After the network's 2 s the guided filter is better restarted than kept (+0.12 against +0.10 dB over ten seconds), so the test uses that. The margin is tiny.

```bash
python scripts/first_seconds.py --tune start --jobs 5 --out results/first_seconds_2_15_settings_start.json   # 30 min
python scripts/first_seconds.py --tune change --jobs 5 --out results/first_seconds_2_15_settings_change.json   # 42 min
python scripts/first_seconds.py --check --jobs 5   # 4 min; the filters of 2.13 on five recordings of each test set against the stored scores
python scripts/first_seconds.py --test new --jobs 5 --out results/first_seconds_2_15_new.json   # 60 min
python scripts/first_seconds.py --test mit --jobs 5 --out results/first_seconds_2_15_mit.json   # 31 min
python scripts/first_seconds.py --test move --jobs 5 --out results/first_seconds_2_15_move.json   # 87 min
python scripts/first_seconds.py --test ace --jobs 5 --out results/first_seconds_2_15_ace.json   # 44 min
python scripts/first_seconds.py --summarise --out results/first_seconds_2_15.json --figure results/first_seconds_2_15.svg
python scripts/first_seconds.py --alone --jobs 5 --out results/first_seconds_2_15_alone.json   # 137 min; added after the results, see below
```

The networks were scored again as a check: their scores are those of 2.13 in every second (largest difference 0.0002 dB, from rounding), so every difference comes from the filters. For the weight from the input, the filter set for the whole recording is online WPE of 2.13 in both cases.

### Result

SI-SDR gain in dB, means over rooms with 95 % intervals (t distribution on ACE), four trainings averaged. "Input" and "network" name the power that weights the filter:

| | Start, 40 simulated rooms: second 1 | Second 2 | Seconds 3 to 10, network minus filter | Start, MIT (139 places): second 1 | Second 2 | Seconds 3 to 10, network minus filter |
|---|---|---|---|---|---|---|
| Mask network | **+2.03 ± 0.24** | +2.28 ± 0.27 | | **+0.81 ± 0.22** | +0.99 ± 0.21 | |
| Input, set for the whole recording | -0.02 ± 0.56 | +1.53 ± 0.51 | -1.00 ± 0.21 | -1.60 ± 0.52 | +0.23 ± 0.50 | -1.64 ± 0.22 |
| Input, set for the first seconds | +0.94 ± 0.33 | +2.09 ± 0.30 | -0.52 ± 0.22 | -0.12 ± 0.36 | +1.01 ± 0.30 | -0.78 ± 0.17 |
| Network, set for the whole recording | +0.79 ± 0.46 | +2.31 ± 0.45 | -1.29 ± 0.19 | -0.80 ± 0.45 | +0.81 ± 0.44 | -1.90 ± 0.22 |
| Network, set for the first seconds | +1.44 ± 0.30 | **+2.67 ± 0.33** | -0.65 ± 0.20 | +0.40 ± 0.32 | **+1.57 ± 0.33** | -1.18 ± 0.18 |

| | Change of position, 40 simulated rooms: second 1 after it | Second 2 | Seconds 3 to 10, network minus filter | ACE (6 measured rooms): second 1 after it | Second 2 | Seconds 3 to 10, network minus filter |
|---|---|---|---|---|---|---|
| Mask network | **+1.98 ± 0.30** | **+2.15 ± 0.29** | | **+2.20 ± 0.37** | +2.07 ± 0.39 | |
| Input, set for the whole recording | +0.06 ± 0.67 | +0.82 ± 0.69 | +0.37 ± 0.71 | +0.57 ± 0.25 | +1.36 ± 0.19 | -0.72 ± 0.49 |
| Input, set for the first seconds | +0.31 ± 0.67 | +0.98 ± 0.71 | +0.89 ± 0.65 | +0.82 ± 0.13 | +1.52 ± 0.27 | +0.11 ± 0.31 |
| Network, set for the whole recording | +0.41 ± 0.65 | +1.16 ± 0.68 | +0.16 ± 0.63 | +1.01 ± 0.38 | +1.91 ± 0.46 | -1.25 ± 0.68 |
| Network, set for the first seconds | +1.12 ± 0.54 | +1.90 ± 0.59 | -0.24 ± 0.45 | +1.14 ± 0.31 | +2.08 ± 0.52 | -0.70 ± 0.41 |

![SI-SDR gain of the mask network and of the four filters in each second after the start of a recording and around a change of position, in simulated and in measured rooms](../results/first_seconds_2_15.svg)

The lead of the network in dB, paired over rooms:

| Network minus | New rooms, second 1 | Second 2 | MIT, second 1 | Second 2 | Change, simulated, second 1 | Second 2 | ACE, second 1 | Second 2 |
|---|---|---|---|---|---|---|---|---|
| Input, set for the whole recording | +2.05 ± 0.35 | +0.75 ± 0.30 | +2.42 ± 0.41 | +0.76 ± 0.38 | +1.92 ± 0.59 | +1.33 ± 0.55 | +1.62 ± 0.46 | +0.71 ± 0.36 |
| Input, set for the first seconds | +1.08 ± 0.17 | +0.19 ± 0.19 | +0.94 ± 0.27 | -0.02 ± 0.20 | +1.67 ± 0.58 | +1.17 ± 0.56 | +1.38 ± 0.38 | +0.55 ± 0.32 |
| Network, set for the whole recording | +1.24 ± 0.25 | -0.03 ± 0.23 | +1.62 ± 0.33 | +0.18 ± 0.31 | +1.57 ± 0.54 | +0.99 ± 0.52 | +1.19 ± 0.51 | +0.16 ± 0.39 |
| **Network, set for the first seconds** | **+0.59 ± 0.13** | **-0.39 ± 0.15** | **+0.41 ± 0.21** | **-0.58 ± 0.20** | **+0.86 ± 0.43** | **+0.24 ± 0.44** | **+1.05 ± 0.34** | **-0.01 ± 0.30** |
| DNN-WPE of 2.13, for comparison | +0.90 ± 0.13 | +0.23 ± 0.18 | +0.78 ± 0.24 | +0.24 ± 0.28 | +1.41 ± 0.52 | +0.82 ± 0.52 | +1.16 ± 0.50 | +0.14 ± 0.38 |

By the rules of the plan:

| Question | Over all four filters | Over the two set for the whole recording |
|---|---|---|
| 1. Does the first second of a recording stay with the network? | **confirmed**, on the new rooms and on MIT | confirmed |
| 1. And the second one? | **contradicted**: the guided filter set for the first seconds is ahead, by 0.39 and 0.58 dB | open: over the guided one it is -0.03 and +0.18 dB |
| 2. Does the first second after a change of position stay with the network? | **confirmed**, simulated and on ACE | confirmed |
| 2. The seconds 1 and 2 together (rule of 2.8)? | confirmed: at least +0.55 ± 0.41 (simulated) and +0.52 ± 0.29 dB (ACE) | confirmed |
| 2. The second one alone? | **open**: +0.24 ± 0.44 and -0.01 ± 0.30 dB over the guided filter set for these seconds | open: on ACE +0.16 ± 0.39 dB over the guided one |
| 3. Is going back to the network after a change worth building? | confirmed: +0.34 ± 0.18 (simulated) and +0.22 ± 0.12 dB (ACE) over ten seconds, on ACE just above the threshold of 0.2 dB | |

**So one second is what stays with the network**, after the start and after a change of position. The second one does not: at the start a filter set for these seconds is ahead there, after a change of position it is level. By the rules of the plan, the README and the other texts now say one second where they said one to two.

**Added after the results: a filter for the first second alone.** This check was not in the plan. The filters for the first seconds were chosen by the mean of the seconds 1 and 2, and what is left for the network is the first one only. On the validation rooms a guided Kalman filter that follows fast (-45 dB, 10 taps, both cases)
has the best first second: +1.68 against +1.51 dB of the filter above at the start, +2.37 against +2.06 dB after the change. So it was scored on all four test sets too:

| | Start, 40 simulated rooms | Start, MIT | Change, 40 simulated rooms | Change, ACE |
|---|---|---|---|---|
| Gain of this filter in second 1 | +1.57 ± 0.29 | +0.41 ± 0.30 | +0.88 ± 0.62 | +1.54 ± 0.21 |
| **Network minus this filter, second 1** | **+0.45 ± 0.12** | **+0.40 ± 0.19** | **+1.10 ± 0.49** | **+0.66 ± 0.31** |
| Second 2 | +0.07 ± 0.18 | +0.37 ± 0.24 | +0.74 ± 0.49 | +0.14 ± 0.28 |
| Seconds 3 to 10 | +0.09 ± 0.19 | +0.33 ± 0.24 | +0.73 ± 0.51 | +0.02 ± 0.30 |
| Rooms with the network ahead in second 1 | 34 of 40 | 89 of 139 | 35 of 40 | 6 of 6 |

By the same rule the first second is confirmed over this filter as well, with each of the four trainings ahead (at least +0.26 dB on MIT, +0.37 dB elsewhere). **So the answers stay, but the lead gets smaller**: over the best filter tried it is 0.45 (new rooms), 0.40 (MIT), 0.86 (change, simulated) and 0.66 dB (ACE). The README quotes these.

What the numbers show:

- **The lead in the first second is smaller than in 2.13, but clear.** Over the best of the four filters it is 0.59 and 0.41 dB at the start (over DNN-WPE of 2.13: 0.90 and 0.78 dB) and 0.86 and 1.05 dB after the change (1.41 and 1.16 dB). It is there with each of the four trainings (at least +0.28 dB on MIT, +0.52 dB elsewhere). On MIT it is
  the narrowest: the network is ahead in 83 of 139 places and 60 % of the recordings. On the new rooms it is ahead in 38 of 40 rooms, after a change in 32 of 40 simulated rooms and in all six of ACE.
- **Emptying the filter at the change does not save it.** Over the four filters emptied at the change the network leads by at least 0.83 ± 0.28 dB (simulated) and 0.76 ± 0.22 dB (ACE) in the first second. In the second one the guided filter set for these seconds is level (+0.05 ± 0.35 dB) and on ACE nominally ahead (-0.29 ± 0.33 dB).
- **The filter that catches up needs the network.** Without any network, the filter set for the first seconds is 1.08 and 0.94 dB behind at the start, 1.67 and 1.38 dB after the change.
- **What the filters for the first seconds lose later:** 0.48 to 0.86 dB in the seconds 3 to 10 at the start, and 0.52 to 0.83 dB after a change. There is one exception. After a change in the simulated rooms the guided one is better for good, by 0.40 ± 0.20 dB in the seconds 3 to 10. The validation rooms had said the opposite
  (+2.85 against +2.98 dB over the recording).
- **Settings do not always carry over, as in 2.14.** The guided filter set for the whole recording was chosen on simulated rooms. On MIT it is 0.84 ± 0.14 dB worse in the first second and 0.30 ± 0.07 dB worse over the ten seconds than DNN-WPE of 2.13. So its distance to the network there (1.62 dB) says more about this choice than about guided
  filters. The fair number is the smallest one in the table.
- **Going back to the network after a change pays, but little.** On ACE 0.14 ± 0.08 of the 0.22 dB come from restarting the filter. In the simulated rooms the guided filter set for the first seconds, running through without any switch, is 0.12 ± 0.09 dB better than this hand-over, on ACE it is 0.63 ± 0.19 dB worse. These two comparisons
  were not questions of the plan.

Limits of these numbers:

- **The filters for the first seconds are an upper limit in one way only.** They were chosen for the very seconds that are asked about, on other rooms. A device would have to switch its settings, which was not tested. The filter for the first second alone was added after the results were known, and it was not scored emptied at the change.
- The settings come from 40 recordings in 20 simulated rooms. Settings chosen in measured rooms could help the filters on MIT and ACE.
- The test recordings are not new: the scores of the networks and of the filters of 2.13 on them were known, those of the new filters were not, and nothing was chosen on them.
- The change of position is a jump at a known time. A person needs time to walk, and in 2.14 the network has no clear lead over a guided filter while somebody moves.
- One microphone, no noise added, SI-SDR only, a target with the first 50 ms of the room, four test speakers, as in 2.6 to 2.9. Whether 0.4 to 1 dB in one second can be heard was not tested.

## 2.16 Networks that others trained and published

**Why.** Everything since 2.5 compares filters with one design of network, which I trained myself on my own simulated rooms, 12 minutes for each training. Whether "the first second belongs to the network" is true of networks or only of this one cannot be seen from that. So
three ready-made networks were to meet the filters. **None of them removes enough reverberation to be an opponent. The question stays open.**

**Method.** The rules were in [PLAN.md](../PLAN.md), and in the repository, before any weight file was downloaded. Wanted were networks for 16 kHz and one microphone that work frame by frame, were trained to remove late reverberation as well, and may be used freely:

- *DPDFNet-8* ([code](https://github.com/ceva-ip/DPDFNet), [paper](https://arxiv.org/abs/2512.16420), 3.5 M parameters), trained with early reflections in the target, their length is not given
- *UL-UNAS* ([code](https://github.com/Xiaobin-Rong/ul-unas), [paper](https://arxiv.org/abs/2503.00340), 0.17 M), target with the first 100 ms of the reflections
- *GTCRN* ([code](https://github.com/Xiaobin-Rong/gtcrn), 0.05 M), trained on the same challenge data as UL-UNAS

All three are made against noise first. They run with the authors' weights in ONNX Runtime, with their transform rebuilt in numpy (`awm.published`). On the 40 validation recordings of 2.15 (19 simulated rooms, 10 s from the start) a network had to gain at least 1.0 dB and wait for at most 64 ms.
Only the best of those that pass would have met five filters on the test sets. Command: `scripts/published_network.py` (4 min), result file: `results/published_2_16.json`.

**First, are they run correctly?**

| Network | Waits for the input (ms) | Difference to the authors' own output (dB) | Dry speech with white noise, 5 dB before | Time needed, share of real time |
|---|---|---|---|---|
| DPDFNet-8 | 60.0 | no example published with the code | 16.0 dB | 0.37 |
| UL-UNAS | 31.9 | -66 | 15.0 dB | 0.07 |
| GTCRN | 31.9 | -71 | 14.6 dB | 0.05 |

Yes. The two that come with an example give it back up to the rounding of 16-bit files, and all three do what they were made for: noise 5 dB below the speech goes down by another 10 dB. The waiting time is measured, by changing the input from one sample on and looking where the output first changes
(mine: 32 ms). DPDFNet looks further ahead than the 40 ms I had read from its code. The output of none of them is delayed.

**Result** (mean over 19 rooms, 95 % intervals with the t distribution, gain over the reverberant input):

| Network | SI-SDR gain (dB) | Second 1 | Second 2 | STOI gain |
|---|---|---|---|---|
| DPDFNet-8 | -1.39 ± 1.16 | -4.34 | -0.63 | -0.023 ± 0.027 |
| UL-UNAS | **+0.62 ± 0.34** | +0.00 | +0.63 | +0.019 ± 0.010 |
| GTCRN | +0.40 ± 0.30 | -0.15 | +0.46 | +0.011 ± 0.007 |
| My network, first training | +2.65 ± 0.45 | +2.08 | +2.90 | +0.047 ± 0.016 |

By the rule, none is suitable: the best one stays below 1.0 dB, with the end of its interval at 0.95 dB. So no test set was touched, and no filter was set for them.

What the numbers show:

- **It is not the length of the early reflections.** Against targets with 100, 20, 5 and 1 ms of reflections instead of 50, none of the three gains more than 0.42 dB, and DPDFNet makes it worse against all of them. The targets of 20 ms and less were added after a trial on three recordings, STOI and the check with noise too.
- **The network that is best against noise is the worst here.** DPDFNet lowers the SI-SDR most in the first second. Why was not examined.
- **My network has a home advantage.** The validation rooms come from the simulator it was trained on, and the target is its own. The table says that the others cannot take its place in this comparison, not that it is the better network. With noise, which it has never heard, it was not run.

What follows, by the rules: the lead in the first second is shown for **a network trained on simulated rooms for this task**, and for no other. A missing gain of networks made against noise says little about networks in general. That needs a stronger design trained on the same rooms (step 2.17 in the plan).

Limits: 40 validation recordings, no noise, no measured room, one kind of measure for the decision (SI-SDR). Part of the speech behind DPDFNet, and probably behind the other two, comes from the same audiobooks as LibriSpeech. That could only have helped them.

## 2.17 A stronger network

**Why.** All leads of the network in this document belong to one small design. A reviewer will ask whether one second is a property of networks or of this one. So a second design is trained on the same kind of rooms and has to meet the same filters.
**The answer: half of it.** The first second after a change of position belongs to the stronger network too. The first second of a recording does not: in simulated rooms it leads there, on the measured MIT places it does not. All rules were in the repository before the training, the settings of the filters before any test recording was scored.

**The other network** is online SpatialNet ([Quan and Li 2024](https://arxiv.org/abs/2403.07675), the authors' code, retention variant): 8 layers, 1.8 M parameters with 257 frequency bins, complex output instead of a mask. It was made for several microphones, here it gets one. It waits for 31.6 ms of the input (measured), like mine,
but needs far more computing: 48 G operations per second of audio. One thread of the laptop needs 5.6 s for a second of audio, against 0.10 s for my network (`--time`, `results/stronger_2_17_time.json`). So it is no candidate for a small device, it is a test of the claim.

**Both networks got the same training**, by rules that were in the repository before it: 36 h of audio from 1000 new simulated rooms and the 251 speakers of LibriSpeech `train-clean-100`, in the same order, first pieces of 4 s, then recordings of 20 s with the state kept. The amount follows from a trial: it is what SpatialNet gets through
in 5 h on an L4 GPU (4.8 h in the end, validation included; mine took 9 minutes). Command: `scripts/train_stronger.py`, notebook: `notebooks/colab_stronger.ipynb`.

**Is it stronger?** 40 validation recordings of 10 s in 19 simulated rooms (`scripts/stronger_network.py --choose`, `results/stronger_2_17_choice.json`; gain in SI-SDR, means over rooms, 95 % intervals with the t distribution):

| Network | Gain over 10 s (dB) | Second 1 | Second 2 |
|---|---|---|---|
| Online SpatialNet, first training | **+3.56 ± 0.50** | +2.18 | +3.74 |
| My network after the same training | +2.56 ± 0.48 | +1.97 | +2.76 |
| My network of 2.3, mean of four trainings | +2.61 ± 0.47 | +2.07 | +2.80 |

Yes, by 1.01 ± 0.20 and 0.95 ± 0.19 dB, and over my network after the same training in each of the 19 rooms. The rule asked for 0.5 dB. Two things stand out:

- **In the first second it is hardly better**: +0.21 ± 0.36 and +0.11 ± 0.35 dB, which is open. The whole gain comes from the second one on, where it is about 1 dB.
- **More data does nothing for my network.** With six times the rooms, eight times the speakers and long recordings, but only 36 instead of 33 h of audio, it is level with the old trainings (-0.05 dB). More hours did little either (2.7, 117 h). So its design is the more likely limit. It therefore does not go to the test sets, and its scores of 2.15 stay.

**The filters it has to meet** are the two without a network from 2.15 and three guided by SpatialNet itself, each set anew on the validation recordings (`--tune`, 94 settings for the start, 39 for the change of position). All that were chosen are Kalman filters. On the recordings they were set on:

| Gain (dB) | Start: second 1 | second 2 | second 3 | seconds 1 to 10 | After a change: second 1 | second 2 | second 3 |
|---|---|---|---|---|---|---|---|
| Online SpatialNet | +2.18 | +3.74 | +3.68 | +3.56 | +3.09 | +3.72 | +2.86 |
| Guided filter, set for the whole recording | +0.92 | +3.01 | +3.57 | +3.62 | +1.74 | +2.82 | +3.09 |
| set for the seconds 1 and 2 | +1.50 | +3.04 | +3.42 | +3.38 | +2.09 | +3.14 | +2.65 |
| set for the first second alone | +1.60 | +2.67 | +2.83 | +2.64 | +2.22 | +2.99 | +2.31 |

Here SpatialNet is ahead of its filters in the second second as well, by 0.7 and 0.6 dB. These are the recordings on which the filters were chosen, without intervals, so it is a hint and no result.

**The test** uses the recordings of 2.15 and four trainings of SpatialNet (`notebooks/colab_stronger_tests.ipynb`, then `--test` and `--summarise`; `results/stronger_2_17.json`). The first training was the weakest: after it the gain on the validation recordings of the training was +3.70 dB, after the others +4.19, +4.09 and +4.18 dB.
In the last quarter it still rose by 0.13 to 0.24 dB, so with more training SpatialNet might get a little better.

![Gain in SI-SDR per second of both networks and three filters, at the start and around a change of position, in simulated and in measured rooms](../results/stronger_2_17.svg)

Online SpatialNet minus the others in dB, positive means that it is ahead (means over rooms and four trainings, 95 % intervals, ACE with the t distribution). "Best filter" is the one of the five that comes closest or is ahead:

| Recordings | Against | Second 1 | Second 2 | Seconds 3 to 10 |
|---|---|---|---|---|
| Start, 40 simulated rooms (600) | best filter | **+0.84 ± 0.10** | **+0.40 ± 0.11** | -0.23 ± 0.15 |
| | my network | +0.31 ± 0.15 | +1.03 ± 0.15 | +1.48 ± 0.14 |
| Start, 139 places, MIT (300) | best filter | -0.21 ± 0.18 | -0.81 ± 0.20 | -1.62 ± 0.20 |
| | my network | **-0.83 ± 0.22** | -0.14 ± 0.20 | +0.42 ± 0.16 |
| Change, 40 simulated rooms (300) | best filter | **+1.52 ± 0.42** | +1.10 ± 0.46 | +0.62 ± 0.47 |
| | my network | +0.44 ± 0.20 | +0.52 ± 0.19 | +1.03 ± 0.17 |
| Change, 6 rooms, ACE (150) | best filter | **+0.69 ± 0.34** | -0.29 ± 0.39 | -0.58 ± 0.59 |
| | my network | -0.08 ± 0.40 | -0.05 ± 0.27 | +0.67 ± 0.17 |

By the rules of the plan (ahead of all five filters by at least 0.2 dB, in simulated and in measured rooms):

1. *The first second of a recording belongs to the stronger network too*: **contradicted**, by MIT. There SpatialNet gains -0.02 ± 0.38 dB in the first second, my network +0.81 ± 0.22 dB. The filter set for this one second is narrowly ahead of it (0.21 ± 0.18 dB), the two set for the first seconds are level.
2. *The first second after a change of position belongs to it too*: **confirmed**.
3. *It keeps the lead for longer*: **contradicted**, again by MIT. In the simulated rooms alone it would hold: two seconds at the start.
4. *It does not need the filter at all*: **contradicted**. From the third second on a filter that it guides is ahead of it, by 0.23 dB in the simulation and by 1.62 dB on MIT.

So the plan's last case applies: **the lead at the start of a recording is a matter of the design, not a property of networks.** Only the one after a change of position is shown for two designs. The smallest leads there are 0.86 ± 0.43 (simulated) and 0.66 ± 0.31 dB (ACE) for my network and 1.52 ± 0.42 and 0.69 ± 0.34 dB for SpatialNet (0.60 on ACE after the check below).
Had I tested in simulated rooms only, I would have written that a stronger network leads for two seconds.

**A check added later: are the guided filters treated fairly?** SpatialNet has no mask, so the filters it guides see the power of its finished output. While preparing step 2.18 I found that in real recordings of moving speakers a filter loses about 0.2 dB by that. So the three filters ran on all four test sets once more, guided by my network (first training),
once by its mask and once by its finished output (`--guide`, 1.5 h, `results/stronger_2_17_guide.json`). What they lose by the finished output in the first second (dB, negative means a gain):

| Filter set for | Start, simulated | Start, MIT | Change, simulated | Change, ACE |
|---|---|---|---|---|
| the whole recording | -0.08 ± 0.04 | -0.15 ± 0.05 | -0.04 ± 0.08 | **+0.18 ± 0.05** |
| the seconds 1 and 2 | +0.03 ± 0.05 | -0.14 ± 0.06 | -0.10 ± 0.08 | **+0.09 ± 0.04** |
| the first second alone | +0.03 ± 0.04 | -0.13 ± 0.05 | -0.04 ± 0.08 | **+0.16 ± 0.05** |

- **The four answers stay if the losses are taken off the lead** (and gains are not credited, the rule of 2.18). The smallest lead after a change of position on ACE falls from 0.69 to **0.60 ± 0.34 dB**, and that is the number to quote. In the simulated rooms it stays at 1.52 dB.
- **On MIT the finished output helps the filters, by 0.13 to 0.15 dB.** If that is taken into account as well, SpatialNet is level with the best filter in the first second of a recording (-0.08 ± 0.18 dB): *open* instead of *contradicted*. A lead is not shown there either way, and SpatialNet itself still gains nothing in that second.

The loss was measured with my network. How large it is with SpatialNet cannot be measured, because there is no mask to compare with.

**What happens on MIT?** This was looked at after the results and was not planned (`--look`, `results/stronger_2_17_look.json`). It is no fault of the calculation: all four trainings agree (-0.17 to +0.12 dB), and outputs computed again on the laptop differ from those of the GPU only by rounding (78 to 81 dB below the output, three recordings).
What differs is how reverberant the recordings are. In the first second the input has an SI-SDR of 5.1 dB in the simulated rooms and of 13.7 dB on MIT (medians). By that number, gain in the first second:

| SI-SDR of the input | Simulated: SpatialNet | my network | MIT: SpatialNet | my network |
|---|---|---|---|---|
| below 5 dB | +2.76 ± 0.32 | +2.29 ± 0.28 | +2.35 ± 0.83 | +1.62 ± 0.61 |
| 5 to 10 dB | +2.68 ± 0.36 | +2.21 ± 0.34 | +1.91 ± 0.45 | +1.55 ± 0.35 |
| 10 to 15 dB | +0.91 ± 0.69 | +1.04 ± 0.40 | +0.63 ± 0.33 | +1.05 ± 0.24 |
| above 15 dB | -0.05 ± 0.70 | +0.41 ± 0.44 | **-1.52 ± 0.54** | +0.32 ± 0.36 |

- **Where there is reverberation to remove, SpatialNet is the better one, in measured rooms as well.** Below 10 dB it is ahead of my network in both sets.
- **It makes recordings worse that are nearly dry**, and on MIT 235 of 298 have more than 10 dB. My network on average does not. A mask that stays near 1 leaves the input alone, while SpatialNet puts out a new spectrum; that may be the reason, but it was not tested. How much of the loss comes from measured rooms being different
  cannot be separated here, because the simulated set has only 41 recordings above 15 dB.

**Two more things from the same look:**

- **The first second stays with my network even if the stronger one guides the filter.** Over the three filters guided by SpatialNet it leads there by at least 0.53 ± 0.18 (simulated) and 0.62 ± 0.24 dB (MIT), after a change of position by 1.08 ± 0.53 and 0.76 ± 0.51 dB (ACE).
- **A stronger network is the better guide later on, but hardly in measured rooms.** Filters set for the whole recording gain, in the seconds 3 to 10, 0.42 ± 0.09 dB more with SpatialNet than with my network in the simulated rooms, 0.13 ± 0.07 dB on MIT, 0.57 ± 0.13 dB after a change of position in the simulation and 0.00 ± 0.11 dB on ACE.

**Do the networks remember their training rooms?** There is no sign of it. New pieces of 4 s with the validation speakers (`scripts/check_training_rooms.py`, `results/training_rooms_2_17.json`, 150 for each group of rooms, first training of each network, gain in dB as mean over rooms):

| | 137 of the 1000 training rooms | 20 validation rooms |
|---|---|---|
| online SpatialNet | +3.28 ± 0.22 | +3.13 ± 0.51 |
| my network after the same training | +2.59 ± 0.19 | +2.47 ± 0.40 |
| my network of step 2.3, trained in other rooms | +2.63 ± 0.19 | +2.57 ± 0.39 |

All three gain a little more in the first group, also the network that was never trained in it. Measured against that one, SpatialNet is 0.08 ± 0.19 dB better in its own rooms and my network 0.05 ± 0.05 dB, so more than about 0.3 dB is ruled out. The training speakers were not checked: their recordings are only on the
rented GPU.

**What this does not show.** It is one more design with one recipe, not all networks. SpatialNet was made for several microphones and trained in its paper with far more audio. Both networks were trained on simulated rooms only; whether SpatialNet would keep the first second on MIT after training with measured or with drier rooms is open.
Only SI-SDR was measured, there is no noise, and the test recordings were used before (2.15). Moving speakers follow in [2.18](#218-the-stronger-network-with-moving-speakers).

## 2.18 The stronger network with moving speakers

**Why.** For my network the question of 2.12 ended open: when a loudspeaker moves briskly through real rooms, it is 0.25 ± 0.29 dB ahead of the best filter made for moving speakers (2.14). Online SpatialNet is the stronger network (2.17), so it got the same recordings and the same opponents.
**The answer: a network can lead while the speaker keeps moving, but it takes the stronger one.** It is ahead of all six filters in the real recordings, by at least 0.85 ± 0.27 dB, and in seven other measured rooms, by at least 1.08 ± 0.29 dB at 1.0 m/s and 0.65 ± 0.34 dB at 0.3 m/s.

**Method.** The rules were in [PLAN.md](../PLAN.md), and in the repository, before SpatialNet had heard a moving speaker. Nothing was trained. The four trainings of 2.17 ran over the recordings of 2.14: RealMAN (real recordings of a loudspeaker, Mandarin) and LibriSpeech through the measured impulse responses of TAU-SRIR.
The seconds 11 to 20 count. Six filters are the opponents: online WPE and the Kalman filter without a network, the same two guided by my network, all four with their stored scores of 2.13 and 2.14, and the same two guided by SpatialNet.

```bash
python scripts/moving_speakers.py --pack --jobs 4                                                        # 7 min, then notebooks/colab_moving.ipynb (3.8 h on a T4)
python scripts/moving_speakers.py --guide --jobs 5 --out results/moving_2_18_guide.json                  # 30 min
python scripts/moving_speakers.py --tune --jobs 5 --out results/moving_2_18_settings.json                # 1.4 h
python scripts/moving_speakers.py --test realman --jobs 5 --out results/moving_2_18_realman.json         # 1.3 h
python scripts/moving_speakers.py --test tau --jobs 5 --out results/moving_2_18_tau.json                 # 0.9 h
python scripts/moving_speakers.py --summarise --out results/moving_2_18.json --figure results/moving_2_18.svg
```

**Two safeguards for the filters that SpatialNet guides.** SpatialNet has no mask, so these filters see the power of its finished output. A rehearsal with my network, where both exist, showed that a filter loses about 0.2 dB by that in the brisk recordings. This was found before any score of SpatialNet, and the plan was extended:

- The guide gets an exponent of 1, 1.5, 2 or 3, which makes its gaps deep again. It is chosen on the validation recordings like the other settings (40 recordings of 2.10, for each speed) and is worth at most 0.11 dB there.
- What a filter still loses at the chosen exponent, measured with my network, is taken off the lead of SpatialNet over it. Gains are not credited.

### Result

SI-SDR gain in dB in the seconds 11 to 20, means over rooms with 95 % intervals (t distribution), four trainings averaged:

| RealMAN, real recordings | Standing, 150 in 13 rooms | Slow, 92 in 8 rooms | Brisk, 149 in 13 rooms |
|---|---|---|---|
| Online SpatialNet | +3.06 ± 0.48 | **+2.67 ± 0.55** | **+2.52 ± 0.32** |
| My network | +1.96 ± 0.36 | +2.13 ± 0.46 | +1.92 ± 0.28 |
| Online WPE (2.13) | +2.81 ± 0.30 | +1.46 ± 0.29 | +1.09 ± 0.19 |
| Tracking WPE (2.14) | +2.99 ± 0.31 | +1.39 ± 0.28 | +1.03 ± 0.19 |
| DNN-WPE, guided by my network (2.13) | +2.83 ± 0.33 | +2.04 ± 0.42 | +1.50 ± 0.21 |
| Tracking DNN-WPE, guided by my network (2.14) | +3.23 ± 0.31 | +2.03 ± 0.34 | +1.67 ± 0.23 |
| DNN-WPE, guided by SpatialNet | +3.40 ± 0.40 | +1.89 ± 0.43 | +1.33 ± 0.24 |
| Tracking DNN-WPE, guided by SpatialNet | **+3.57 ± 0.37** | +1.88 ± 0.37 | +1.53 ± 0.26 |
| SpatialNet minus online WPE, paired | +0.25 ± 0.48 | +1.21 ± 0.48 | +1.43 ± 0.31 |
| SpatialNet minus tracking WPE, paired | +0.07 ± 0.46 | +1.29 ± 0.52 | +1.48 ± 0.32 |
| SpatialNet minus DNN-WPE, guided by my network, paired | +0.23 ± 0.60 | +0.64 ± 0.45 | +1.02 ± 0.22 |
| SpatialNet minus tracking DNN-WPE, guided by my network, paired | -0.17 ± 0.48 | +0.64 ± 0.44 | +0.85 ± 0.27 |
| SpatialNet minus DNN-WPE, guided by SpatialNet, paired | -0.34 ± 0.46 | +0.78 ± 0.42 | +1.19 ± 0.33 |
| SpatialNet minus tracking DNN-WPE, guided by SpatialNet, paired | -0.51 ± 0.37 | +0.79 ± 0.41 | +0.98 ± 0.25 |
| Taken off the last two, for the finished output | 0.00, 0.00 | 0.11, 0.13 | 0.19, 0.08 |
| **Smallest lead over the six filters after that** | **-0.51 ± 0.37** | **+0.64 ± 0.45** | **+0.85 ± 0.27** |
| SpatialNet minus my network, paired | +1.10 ± 0.23 | +0.55 ± 0.20 | +0.60 ± 0.15 |

| TAU-SRIR, 140 recordings in 7 measured rooms | 0 m/s | 0.1 m/s | 0.3 m/s | 1.0 m/s |
|---|---|---|---|---|
| Online SpatialNet | +2.83 ± 0.25 | **+2.58 ± 0.27** | **+2.46 ± 0.30** | **+2.41 ± 0.29** |
| My network | +1.38 ± 0.25 | +1.33 ± 0.25 | +1.28 ± 0.22 | +1.24 ± 0.22 |
| Online WPE (2.13) | +2.82 ± 0.56 | +1.85 ± 0.26 | +1.31 ± 0.22 | +0.93 ± 0.21 |
| Tracking WPE (2.14) | +3.10 ± 0.60 | +1.71 ± 0.25 | +1.21 ± 0.21 | +0.97 ± 0.21 |
| DNN-WPE, guided by my network (2.13) | +2.42 ± 0.59 | +2.23 ± 0.26 | +1.69 ± 0.20 | +1.09 ± 0.19 |
| Tracking DNN-WPE, guided by my network (2.14) | +2.88 ± 0.56 | +2.02 ± 0.28 | +1.50 ± 0.22 | +1.15 ± 0.18 |
| DNN-WPE, guided by SpatialNet | +3.56 ± 0.72 | +2.42 ± 0.28 | +1.57 ± 0.26 | +0.93 ± 0.22 |
| Tracking DNN-WPE, guided by SpatialNet | **+3.72 ± 0.57** | +2.36 ± 0.28 | +1.81 ± 0.24 | +1.28 ± 0.19 |
| SpatialNet minus online WPE, paired | +0.02 ± 0.65 | +0.72 ± 0.44 | +1.15 ± 0.41 | +1.48 ± 0.39 |
| SpatialNet minus tracking WPE, paired | -0.27 ± 0.69 | +0.87 ± 0.44 | +1.25 ± 0.41 | +1.44 ± 0.39 |
| SpatialNet minus DNN-WPE, guided by my network, paired | +0.41 ± 0.69 | +0.35 ± 0.43 | +0.77 ± 0.30 | +1.32 ± 0.37 |
| SpatialNet minus tracking DNN-WPE, guided by my network, paired | -0.05 ± 0.65 | +0.56 ± 0.46 | +0.96 ± 0.41 | +1.26 ± 0.35 |
| SpatialNet minus DNN-WPE, guided by SpatialNet, paired | -0.73 ± 0.81 | +0.16 ± 0.41 | +0.90 ± 0.43 | +1.48 ± 0.39 |
| SpatialNet minus tracking DNN-WPE, guided by SpatialNet, paired | -0.88 ± 0.65 | +0.22 ± 0.42 | +0.65 ± 0.34 | +1.13 ± 0.29 |
| Taken off the last two, for the finished output | 0.00, 0.00 | 0.03, 0.00 | 0.01, 0.00 | 0.09, 0.05 |
| **Smallest lead over the six filters after that** | **-0.88 ± 0.65** | **+0.13 ± 0.41** | **+0.65 ± 0.34** | **+1.08 ± 0.29** |
| SpatialNet minus my network, paired | +1.46 ± 0.18 | +1.24 ± 0.17 | +1.19 ± 0.18 | +1.16 ± 0.18 |

![SI-SDR gain of both networks and three Kalman filters, in real recordings with a standing, a slow and a brisk loudspeaker, and in seven measured rooms against the speed of the speaker](../results/moving_2_18.svg)

By the rules of the plan (ahead by at least 0.2 dB with the interval above 0, over each of the six filters):

| Question | Answer |
|---|---|
| 1. Can a network lead while the speaker moves briskly (RealMAN)? | **confirmed**, over each of the six filters |
| 2. Does that hold in other measured rooms (TAU-SRIR at 1.0 and 0.3 m/s)? | **confirmed**, over each of the six at both speeds |
| 3. Does it lead when the movement is slow (RealMAN slow, TAU-SRIR at 0.1 m/s)? | **open**: confirmed in the slow recordings of RealMAN, at 0.1 m/s open over DNN-WPE and over both filters that SpatialNet guides |
| 4. Does movement cost the stronger network more than mine (TAU-SRIR, 1.0 minus 0 m/s)? | **confirmed**: -0.43 ± 0.12 against -0.13 ± 0.07 dB, difference -0.29 ± 0.15 dB |

The answers are the same without the correction for the finished output.

What the numbers show:

- **The lead is not carried by a few rooms or one training.** In the brisk recordings SpatialNet is ahead of each filter in all 13 rooms and in 89 to 97 % of the recordings, at 0.3 and 1.0 m/s in all seven rooms. Over the closest filter the four trainings lead by 0.80 to 0.89 dB, and the median second gives +0.88 ± 0.25 dB.
- **It is even ahead of an upper limit.** In 2.14 the best of twelve filters was chosen in every second with the target known. The first training of SpatialNet is 0.48 ± 0.31 dB ahead of that in the brisk recordings; in the slow ones it is open (+0.27 ± 0.44 dB). Those twelve filters run without a network or with mine, none with SpatialNet.
- **If nobody moves, the filter is ahead.** The Kalman filter guided by SpatialNet leads it by 0.51 ± 0.37 (RealMAN) and 0.88 ± 0.65 dB (TAU-SRIR). From 0 to 1.0 m/s that filter falls from +3.72 to +1.28 dB, SpatialNet from +2.83 to +2.41 dB.
- **A better network is not a better guide for a moving speaker.** In the slow and brisk recordings of RealMAN the filters guided by SpatialNet gain 0.14 to 0.18 dB less than those guided by my network; what they lose by the finished output is of that size. On TAU-SRIR the Kalman filter gains 0.13 to 0.34 dB more with SpatialNet while the speaker moves.
- **Nothing here looks like MIT** (2.17), where nearly dry recordings cost SpatialNet its lead. In the brisk recordings it is ahead of my network by 1.09 ± 0.48 dB below 5 dB of input SI-SDR and by 0.59 ± 0.16 dB between 5 and 10 dB. Above 10 dB there are only 11 recordings in four rooms (+0.21 ± 0.71 dB).
- **My network keeps its answer of 2.14.** It is ahead of the filters that SpatialNet guides by 0.60 ± 0.36 and 0.39 ± 0.30 dB in the brisk recordings, so the one it is not clearly ahead of is still the Kalman filter that it guides itself (0.25 ± 0.29 dB).
- With a target estimated with a longer window (0.25 instead of 0.15 s, see 2.12), no lead of SpatialNet changes by more than 0.07 dB. No second of SpatialNet is more than 5 dB worse than the input.

Limits of these numbers:

- **The stronger network is expensive.** It needs 56 times the computing time of mine, and the laptop takes 5.6 s on one thread for a second of audio (2.17). There it cannot run in real time, a filter without a network can.
- **It is one design with one recipe**, and my small network does not show this lead. So it says that a network can lead, not that networks do.
- The recordings are not new: the scores of my network and of four of the filters on them were known, those of SpatialNet and its filters were not.
- The filters were told the speed, which helps them. Their settings come from simulated rooms, which may hurt them (2.14). The loss by the finished output was measured with my network; with SpatialNet it cannot be measured.
- Both networks were trained with speakers who stand still, in simulated rooms. RealMAN moves a loudspeaker, not a person, and its target is estimated. One microphone, no noise added, SI-SDR only. Whether leads of this size are audible was not tested.
