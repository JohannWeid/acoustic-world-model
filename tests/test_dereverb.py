import numpy as np

from awm.audio import band_limit, si_sdr
from awm.dereverb import late_reverb_subtraction, wpe
from awm.speech import ReverbSpeechDataset
from synthetic import F_HI, FS, decaying_rir, rir_set, syllables


def reverberant_items(rt60, n=3):
    ds = ReverbSpeechDataset([syllables(seed=k) for k in range(3)], rir_set(decaying_rir(rt60), rt60=rt60), n_items=n)
    return [tuple(s.astype(float) for s in ds[i]) for i in range(n)]


def test_outputs_keep_the_input_length():
    x = syllables(seconds=2.3)
    assert len(wpe(x)) == len(x)
    assert len(late_reverb_subtraction(x, FS, rt60=0.5)) == len(x)


def test_late_subtraction_leaves_a_dry_signal_alone_when_rt60_is_tiny():
    # With RT60 = 50 ms the predicted late energy after 48 ms is about -58 dB: nothing to remove.
    x = band_limit(syllables(), FS, F_HI)
    assert si_sdr(late_reverb_subtraction(x, FS, rt60=0.05), x) > 40


def test_late_subtraction_with_the_true_rt60_reduces_reverberation():
    gains = [si_sdr(late_reverb_subtraction(x, FS, 0.8), y) - si_sdr(x, y) for x, y in reverberant_items(0.8)]
    assert np.mean(gains) > 1.0


def test_wpe_reduces_reverberation():
    gains = [si_sdr(wpe(x), y) - si_sdr(x, y) for x, y in reverberant_items(0.8)]
    assert np.mean(gains) > 0.2
