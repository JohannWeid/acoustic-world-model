import pickle
import zipfile

import numpy as np
import pytest

from awm import crn_numpy
from synthetic import syllables


def test_stft_round_trip_is_exact():
    x = np.random.default_rng(0).standard_normal(12345)
    assert np.allclose(crn_numpy.istft(crn_numpy.stft(x), len(x)), x, atol=1e-10)


def test_checkpoint_loader_refuses_code(tmp_path):
    class Evil:
        def __reduce__(self):
            return print, ("ran",)

    path = tmp_path / "evil.pt"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("evil/data.pkl", pickle.dumps({"config": Evil()}))
    with pytest.raises(pickle.UnpicklingError, match="not allowed"):
        crn_numpy.load_model(path)


@pytest.mark.parametrize("n_bins, channels", [(49, (16, 32, 64)), (257, (16, 32, 32, 32, 32))])
def test_numpy_model_equals_the_pytorch_model(tmp_path, n_bins, channels):
    torch = pytest.importorskip("torch")
    from awm import models

    torch.manual_seed(0)
    net = models.MaskCRN(models.CrnConfig(n_bins=n_bins, channels=channels, hidden=32))
    x = syllables(seconds=1.5)
    with torch.no_grad():  # in training mode, so that the batch norms hold statistics of the signal
        for _ in range(5):
            net(models.stft(torch.tensor(x, dtype=torch.float32)[None]).abs())
    models.save_model(net, tmp_path / "net.pt")

    copy = crn_numpy.load_model(tmp_path / "net.pt")
    assert crn_numpy.n_parameters(copy) == models.n_parameters(net)
    noisy = x + 1e-3 * np.random.default_rng(1).standard_normal(len(x))  # no bins at the rounding level
    ours = crn_numpy.enhance_numpy(copy, noisy)
    reference = models.enhance_numpy(net, noisy)
    assert len(ours) == len(x)
    assert np.linalg.norm(ours - reference) < 1e-3 * np.linalg.norm(reference)
    # the filters of step 2.6 get the mask from either and the output from the mask
    assert np.allclose(models.mask_numpy(net, noisy), crn_numpy.mask_numpy(copy, noisy), atol=1e-4)
    from_mask = crn_numpy.apply_mask(models.mask_numpy(net, noisy), noisy)
    assert np.linalg.norm(from_mask - reference) < 1e-3 * np.linalg.norm(reference)
