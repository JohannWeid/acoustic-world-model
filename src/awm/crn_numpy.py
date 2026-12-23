"""The mask model of `awm.models` in plain numpy, for inference only.

`load_model` reads a checkpoint of `models.save_model` without PyTorch, `enhance_numpy` has the same
signature as in `models`. Used by scripts/eval_dereverb.py --engine numpy where PyTorch cannot be loaded.
tests/test_crn_numpy.py compares it with the PyTorch model.
"""
from __future__ import annotations

import pickle
import zipfile
from collections import OrderedDict

import numpy as np
from scipy.special import expit

N_FFT = 512
HOP = 128
BLOCK = 128  # frames per block of a convolution
WINDOW = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)  # periodic Hann, as torch.hann_window
_DTYPES = {"FloatStorage": np.float32, "LongStorage": np.int64}


def _rebuild_tensor(storage, offset, size, stride, *_):
    if not size:
        return storage[offset]
    view = np.lib.stride_tricks.as_strided(storage[offset:], size, [s * storage.itemsize for s in stride])
    return view.copy()


class _Unpickler(pickle.Unpickler):
    """Reads tensors and plain containers; refuses every other class, like torch.load(weights_only=True)."""

    def __init__(self, file, read_storage):
        super().__init__(file)
        self._read_storage = read_storage

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor
        if module == "torch" and name in _DTYPES:
            return _DTYPES[name]
        raise pickle.UnpicklingError(f"{module}.{name} is not allowed in a checkpoint")

    def persistent_load(self, pid):
        _, dtype, key, _, _ = pid
        return np.frombuffer(self._read_storage(key), dtype=dtype)


def load_checkpoint(path) -> dict:
    with zipfile.ZipFile(path) as z:
        pkl = next(n for n in z.namelist() if n.endswith("/data.pkl"))
        root = pkl[: -len("data.pkl")]
        with z.open(pkl) as f:
            return _Unpickler(f, lambda key: z.read(f"{root}data/{key}")).load()


def stft(x: np.ndarray) -> np.ndarray:
    """(samples,) -> complex (N_FFT // 2 + 1, frames), centred frames with reflected edges."""
    x = np.pad(x, N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
    return np.fft.rfft(frames * WINDOW, axis=1).T


def istft(spec: np.ndarray, length: int) -> np.ndarray:
    frames = np.fft.irfft(spec.T, n=N_FFT, axis=1) * WINDOW
    y = np.zeros(N_FFT + HOP * (len(frames) - 1))
    norm = np.zeros_like(y)
    for t, frame in enumerate(frames):
        y[t * HOP : t * HOP + N_FFT] += frame
        norm[t * HOP : t * HOP + N_FFT] += WINDOW**2
    start = N_FFT // 2
    out = np.zeros(length)
    part = y[start : start + length] / np.maximum(norm[start : start + length], 1e-11)
    out[: len(part)] = part
    return out


class NumpyCRN:
    """Forward pass of `models.MaskCRN` in evaluation mode, one signal at a time."""

    def __init__(self, config: dict, state: dict):
        self.config, self.w = config, state

    def _norm(self, name, x, axis):
        shape = [1] * x.ndim
        shape[axis] = -1
        w = {k: self.w[f"{name}.{k}"].reshape(shape) for k in ("running_mean", "running_var", "weight", "bias")}
        return (x - w["running_mean"]) / np.sqrt(w["running_var"] + 1e-5) * w["weight"] + w["bias"]

    def _conv(self, name, x, stride_f=1):
        """Causal 3x3 convolution over (frames, bins), batch norm, ELU. x: (channels, frames, bins)."""
        weight, bias = self.w[f"{name}.conv.weight"], self.w[f"{name}.conv.bias"]
        padded = np.pad(x, ((0, 0), (2, 0), (1, 1)))
        patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))[:, :, ::stride_f]
        # tensordot copies the patches, 9 times the input, so long signals go through in blocks of frames
        y = np.concatenate(
            [np.tensordot(weight, patches[:, t : t + BLOCK], axes=([1, 2, 3], [0, 3, 4]))
             for t in range(0, x.shape[1], BLOCK)], axis=1,
        ) + bias[:, None, None]
        y = self._norm(f"{name}.norm", y, axis=0)
        return np.where(y > 0, y, np.expm1(np.minimum(y, 0)))

    def _linear(self, name, x):
        return x @ self.w[f"{name}.weight"].T + self.w[f"{name}.bias"]

    def _gru(self, x, layer):
        w = {k: self.w[f"rnn.{k}_l{layer}"] for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")}
        inputs = x @ w["weight_ih"].T + w["bias_ih"]  # reset, update and candidate gate side by side
        n = w["weight_hh"].shape[1]
        h, out = np.zeros(n, dtype=x.dtype), np.empty((len(x), n), dtype=x.dtype)
        for t, a in enumerate(inputs):
            b = w["weight_hh"] @ h + w["bias_hh"]
            reset, update = expit(a[:n] + b[:n]), expit(a[n : 2 * n] + b[n : 2 * n])
            h = (1 - update) * np.tanh(a[2 * n :] + reset * b[2 * n :]) + update * h
            out[t] = h
        return out

    def mask(self, magnitude: np.ndarray) -> np.ndarray:
        """(bins, frames) magnitude of the full STFT -> mask of the same shape, 0 above the modelled bins."""
        nb = self.config["n_bins"]
        feat = np.log(magnitude[:nb].astype(np.float32) ** 2 + np.float32(1e-10))
        x = self._norm("input_norm", feat, axis=0).T[None]  # (1, frames, bins)
        skips = []
        for i in range(len(self.config["channels"])):
            x = self._conv(f"encoder.{i}", x, stride_f=1 if i == 0 else 2)
            skips.append(x)
        c, t, f = x.shape
        h = self._linear("to_rnn", x.transpose(1, 0, 2).reshape(t, c * f))
        for layer in range(self.config["gru_layers"]):
            h = self._gru(h, layer)
        x = self._linear("from_rnn", h).reshape(t, c, f).transpose(1, 0, 2)
        for i, skip in enumerate(reversed(skips)):
            n = skip.shape[-1]
            x = x[..., np.arange(n) * x.shape[-1] // n]  # nearest neighbour, no-op for equal sizes
            x = self._conv(f"decoder.{i}", np.concatenate([x, skip]))
        logits = np.tensordot(self.w["to_mask.weight"][0, :, 0, 0], x, axes=1) + self.w["to_mask.bias"]
        out = np.zeros(magnitude.shape, dtype=np.float32)
        out[:nb] = expit(logits).T
        return out


def load_model(path) -> NumpyCRN:
    ckpt = load_checkpoint(path)
    return NumpyCRN(ckpt["config"], ckpt["state_dict"])


def n_parameters(model: NumpyCRN) -> int:
    buffers = ("running_mean", "running_var", "num_batches_tracked")
    return sum(np.size(v) for k, v in model.w.items() if not k.endswith(buffers))


def mask_numpy(model: NumpyCRN, x: np.ndarray) -> np.ndarray:
    return model.mask(np.abs(stft(np.asarray(x, dtype=np.float32))))


def apply_mask(mask: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The network's output for x, given its mask."""
    return istft(mask * stft(np.asarray(x, dtype=np.float32)), len(x))


def enhance_numpy(model: NumpyCRN, x: np.ndarray) -> np.ndarray:
    return apply_mask(mask_numpy(model, x), x)
