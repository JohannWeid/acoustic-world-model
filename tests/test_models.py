import numpy as np
import pytest

torch = pytest.importorskip("torch")

from awm.audio import si_sdr  # noqa: E402
from awm.models import (  # noqa: E402
    HOP,
    N_FFT,
    CrnConfig,
    MaskCRN,
    enhance_numpy,
    istft,
    load_model,
    n_bins_below,
    n_parameters,
    save_model,
    si_sdr_loss,
    stft,
)
from synthetic import F_HI, FS, decaying_rir, rir_set, syllables  # noqa: E402


def test_stft_round_trip_is_exact():
    x = torch.randn(2, 12345, dtype=torch.float64)
    assert torch.allclose(istft(stft(x), x.shape[-1]), x, atol=1e-10)


def test_si_sdr_loss_matches_the_numpy_metric():
    rng = np.random.default_rng(0)
    ref = rng.standard_normal(4000)
    est = ref + 0.3 * rng.standard_normal(4000)
    loss = si_sdr_loss(torch.tensor(est)[None], torch.tensor(ref)[None])
    assert abs(-loss.item() - si_sdr(est, ref)) < 1e-6


def test_model_has_about_one_million_parameters():
    n = n_parameters(MaskCRN())
    assert 0.8e6 < n < 1.2e6


def test_mask_is_in_unit_range_and_zero_above_the_modelled_bins():
    model = MaskCRN(CrnConfig(n_bins=40)).eval()
    mag = stft(torch.randn(3, FS)).abs()
    with torch.no_grad():
        mask = model(mag)
    assert mask.shape == mag.shape
    assert mask.min() >= 0 and mask.max() <= 1
    assert torch.all(mask[:, 40:] == 0)


def test_unit_mask_returns_the_band_limited_input():
    # A mask of 1 on the modelled bins and 0 above is an ideal low-pass at the top bin edge.
    x = torch.tensor(syllables(seconds=2.0))[None]
    spec = stft(x)
    nb = n_bins_below(1500)
    mask = torch.zeros(spec.shape)
    mask[:, :nb] = 1
    y = istft(mask * spec, x.shape[-1])
    from awm.audio import band_limit

    expected = band_limit(x[0].numpy(), FS, 1000)
    # identical below 1 kHz, so the residual is the 1-1.5 kHz part of white-ish noise
    assert si_sdr(band_limit(y[0].numpy(), FS, 1000), expected) > 30


FULL_BAND = CrnConfig(n_bins=N_FFT // 2 + 1, channels=(16, 32, 32, 32, 32))  # step 2.3


def test_full_band_model_size_and_mask_shape():
    model = MaskCRN(FULL_BAND).eval()
    assert 0.8e6 < n_parameters(model) < 1.2e6
    mag = stft(torch.randn(2, FS)).abs()
    with torch.no_grad():
        mask = model(mag)
    assert mask.shape == mag.shape and mask.min() >= 0 and mask.max() <= 1


@pytest.mark.parametrize("config", [CrnConfig(), FULL_BAND], ids=["band-limited", "full-band"])
def test_model_is_causal_up_to_the_stft_window(config):
    torch.manual_seed(0)
    model = MaskCRN(config).eval()
    x = torch.randn(1, FS)
    x2 = x.clone()
    k = FS // 2
    x2[0, k:] += torch.randn(FS - k)  # change only the second half
    with torch.no_grad():
        y, y2 = model.enhance(x), model.enhance(x2)
    # samples before k - N_FFT are computed from frames that end before k
    assert torch.allclose(y[0, : k - N_FFT], y2[0, : k - N_FFT], atol=1e-6)
    assert not torch.allclose(y[0, k:], y2[0, k:])


def test_training_steps_reduce_the_loss_on_reverberant_speech_like_signals():
    from awm.speech import ReverbSpeechDataset

    torch.manual_seed(0)
    ds = ReverbSpeechDataset([syllables(seed=k) for k in range(4)], rir_set(decaying_rir(0.8), rt60=0.8), n_items=8, crop_s=1.0)
    x = torch.tensor(np.stack([ds[i][0] for i in range(8)]))
    y = torch.tensor(np.stack([ds[i][1] for i in range(8)]))
    model = MaskCRN(CrnConfig(n_bins=n_bins_below(1.3 * F_HI), hidden=64))  # small, for speed
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(15):
        loss = si_sdr_loss(model.enhance(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-3:]) < losses[0] - 2.0  # at least 2 dB better than at the start


def test_save_and_load_give_the_same_output(tmp_path):
    torch.manual_seed(1)
    model = MaskCRN(CrnConfig(n_bins=33, hidden=64)).eval()
    save_model(model, tmp_path / "m.pt", note="test")
    loaded = load_model(tmp_path / "m.pt")
    x = syllables(seconds=1.0)
    assert np.allclose(enhance_numpy(model, x), enhance_numpy(loaded, x), atol=1e-6)
    assert len(enhance_numpy(loaded, x)) == len(x) and HOP == 128
