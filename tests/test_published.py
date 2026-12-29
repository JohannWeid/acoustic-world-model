"""Running a published network frame by frame, and the choice of step 2.16 (scripts/published_network.py). Made-up networks: no weight files, no ONNX Runtime."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import published_network as pn  # noqa: E402
from awm import published as pub  # noqa: E402

RNG = np.random.default_rng(0)
SPEECH = np.convolve(RNG.standard_normal(16000), np.ones(8) / 8, mode="same") * (1 + np.sin(np.arange(16000) / 900))


def waits(frames, spec):
    """A network that puts out its input `frames` frames later."""
    start = [np.zeros((spec.n_fft // 2 + 1, 2), dtype=np.float32)] * frames
    return pub.Published(lambda y, state: ((state + [y])[0], (state + [y])[1:]), start, spec)


@pytest.mark.parametrize("name", pub.SPECS)
def test_a_spectrum_passed_through_unchanged_gives_back_the_input(name):
    spec = pub.SPECS[name]
    net = waits(spec.late // spec.hop, spec)  # DPDFNet is four frames late, and the authors cut these samples off
    assert np.abs(net.enhance(SPEECH) - SPEECH).max() < 1e-5
    assert np.abs(pub.istft(pub.stft(SPEECH, spec), spec)[: len(SPEECH) - spec.n_fft] - SPEECH[: -spec.n_fft]).max() < 1e-9


def test_the_state_goes_from_frame_to_frame():
    def step(y, mean):  # divides by a running mean
        mean = 0.9 * mean + 0.1 * np.abs(y).mean()
        return y / (mean + 1e-3), mean

    net = pub.Published(step, 0.0, pub.SPECS["GTCRN"])
    spectrum = pub.stft(SPEECH, net.spec)
    whole, end = net.frames(spectrum)
    first, state = net.frames(spectrum[:50])
    second, last = net.frames(spectrum[50:], state)
    assert np.array_equal(whole, np.concatenate([first, second])) and end == last
    assert not np.allclose(net.frames(spectrum[50:])[0], second)


@pytest.mark.parametrize("frames", [0, 2])
def test_the_measured_look_ahead_is_the_window_and_the_frames_waited_for(frames):
    spec = pub.SPECS["GTCRN"]
    passed = waits(frames, spec)

    def step(y, state):  # the frame put out is an older one, and its gain depends on the newest one
        out, state = passed.step(y, state)
        return out / (1 + np.abs(y).mean()), state

    net = pub.Published(step, passed.start, spec, shift=frames * spec.hop)
    found = pub.lookahead(net.enhance, SPEECH, spec.hop)
    assert spec.n_fft + net.shift - 8 <= found <= spec.n_fft + net.shift  # the window is close to 0 at its ends
    passed.shift = net.shift
    assert pub.lookahead(passed.enhance, SPEECH, spec.hop) <= spec.n_fft  # late, but it does not use what comes in between


def test_delay_and_level_are_found_and_removed():
    late = np.r_[np.zeros(37), SPEECH[:-37]]
    assert pub.delay(late, SPEECH) == 37 and pub.delay(SPEECH, late) == -37 and pub.delay(-0.1 * SPEECH + SPEECH, SPEECH) == 0
    net = pub.Published(lambda y, s: (0.5 * y, s), None, pub.SPECS["UL-UNAS"], level=2.0, shift=-37)
    out = net.enhance(SPEECH)
    assert len(out) == len(SPEECH) and np.abs(out[37:] - SPEECH[:-37]).max() < 1e-5  # a negative delay is filled up


def test_the_best_of_the_suitable_candidates_is_chosen():
    row = lambda name, gain, wait: {"name": name, "gain": [gain, 0.3], "look-ahead ms": wait}
    assert pn.suitable([row("a", 1.2, 32), row("b", 1.6, 40), row("c", 3.0, 80)]) == "b"
    assert pn.suitable([row("a", 0.99, 32), row("c", 3.0, 80)]) is None
    assert pn.suitable([row("a", 1.0, 64)]) == "a"
