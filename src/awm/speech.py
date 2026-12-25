"""Reverberant speech for dereverberation (milestone 2).

Clean utterances are convolved with simulated RIRs on the fly; nothing is stored. In step 2.1, the
band-limited pipeline, the RIRs carry nothing above the solver's valid bandwidth (about 1.1 kHz at
16 kHz), so the clean speech is low-passed to the same band first. This checks the pipeline end to
end. It is not realistic speech.

Splits: rooms come from `scripts/generate_rirs.py`, which splits by room; utterances are split by
speaker, so a test item has a room and a voice that training never saw.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Union

import numpy as np

from .audio import band_limit, direct_index, early_target, reverberate
from .fdtd import Room


@dataclass(frozen=True)
class Utterance:
    speaker: str
    path: Path


Signal = Union[np.ndarray, Utterance, Path, str]


def list_librispeech(root) -> list[Utterance]:
    """All .flac files of a LibriSpeech subset folder, laid out as root/<speaker>/<chapter>/<id>.flac."""
    root = Path(root)
    return sorted(
        (Utterance(p.relative_to(root).parts[0], p) for p in root.rglob("*.flac")),
        key=lambda u: str(u.path),
    )


def split_by_speaker(utterances: Sequence[Utterance], fractions=(0.8, 0.1, 0.1), seed: int = 0):
    """Train/val/test lists of utterances, split by speaker so that no voice is in two splits."""
    speakers = sorted({u.speaker for u in utterances})
    order = np.random.default_rng(seed).permutation(len(speakers))
    n_train = int(round(fractions[0] * len(speakers)))
    n_val = int(round(fractions[1] * len(speakers)))
    parts = {
        "train": order[:n_train],
        "val": order[n_train : n_train + n_val],
        "test": order[n_train + n_val :],
    }
    out = {}
    for name, idx in parts.items():
        chosen = {speakers[j] for j in idx}
        out[name] = [u for u in utterances if u.speaker in chosen]
    return out


@dataclass(frozen=True)
class RirSet:
    """RIRs as rows, one per (room, microphone)."""

    rirs: np.ndarray  # (n, n_samples)
    rt60: np.ndarray  # (n,) target RT60 of the room in s
    room: np.ndarray  # (n,) room index in the source file
    fs: int
    bandwidth: float | None = None  # highest frequency the solver covers; None: its valid bandwidth at fs
    direct: np.ndarray | None = None  # (n,) index of the direct sound; None: largest early peak (measured RIRs)
    position: np.ndarray | None = None  # (n, 2) where the microphone stands in the room, in m; None: unknown

    def direct_sound(self, i: int) -> int:
        return direct_index(self.rirs[i]) if self.direct is None else int(self.direct[i])

    @property
    def f_solver(self) -> float:
        return Room(fs=self.fs).valid_bandwidth if self.bandwidth is None else self.bandwidth

    def other_positions(self, i: int, min_distance: float) -> np.ndarray:
        """The other RIRs of the room of RIR i whose position is at least `min_distance` m away. Without known
        positions (measured RIRs) all other RIRs of the room."""
        other = self.room == self.room[i]
        other[i] = False
        if self.position is not None:
            other &= np.hypot(*(self.position - self.position[i]).T) >= min_distance
        return np.flatnonzero(other)


def load_rirs(path, split: str) -> RirSet:
    """The RIRs of one split of a `scripts/generate_rirs.py` file. The direct sound of each RIR is found
    from the arrival time that the file stores (`audio.direct_index`)."""
    with np.load(path) as f:
        if "arrival" not in f.files:
            raise ValueError(f"{path} has no arrival times (made before they were stored): run scripts/generate_rirs.py again")
        split_of, meta, fs = f["split"], f["meta"], int(f["fs"])
        rooms = np.flatnonzero(split_of == split)
        if len(rooms) == 0:
            raise ValueError(f"no rooms in split {split!r}")
        all_rirs, arrival = f["rirs"], f["arrival"][rooms].reshape(-1)
        position = f["mics"][rooms].reshape(-1, 2) if "mics" in f.files else None  # files made before step 2.8 have none
    n_mics = all_rirs.shape[1]
    rirs = all_rirs[rooms].reshape(len(rooms) * n_mics, -1)
    return RirSet(
        rirs=rirs,
        rt60=np.repeat(meta[rooms, 2], n_mics),
        room=np.repeat(rooms, n_mics),
        fs=fs,
        bandwidth=float(meta[rooms[0], 3]),
        direct=np.array([direct_index(h, int(np.floor(t * fs))) for h, t in zip(rirs, arrival)]),
        position=position,
    )


class ReverbSpeechDataset:
    """Map-style dataset of (reverberant, target) pairs, float32, `crop_s` seconds long.

    Item i is a random utterance, a random RIR and a random crop. The draw depends only on
    (seed, epoch, i): an evaluation set stays fixed, and `set_epoch` gives training new pairs.
    The target is the clean speech through the direct path and the first `early_ms` of the RIR.
    Both signals get the same gain, chosen so that the reverberant crop has RMS `level`.
    Works with a PyTorch DataLoader without importing torch.
    """

    def __init__(
        self,
        utterances: Sequence[Signal],
        rirs: RirSet,
        n_items: int = 1000,
        crop_s: float = 3.0,
        early_ms: float = 50.0,
        f_hi: float | str | None = "solver",
        seed: int = 0,
        level: float = 0.05,
    ):
        if len(utterances) == 0 or len(rirs.rirs) == 0:
            raise ValueError("need at least one utterance and one RIR")
        self.utterances = list(utterances)
        self.rirs = rirs
        self.fs = rirs.fs
        self.n_items = n_items
        self.crop = int(round(crop_s * self.fs))
        self.early_ms = early_ms
        self.f_hi = rirs.f_solver if f_hi == "solver" else f_hi
        self.seed = seed
        self.level = level
        self.epoch = 0

    def __len__(self) -> int:
        return self.n_items

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def draw(self, i: int) -> dict:
        """The random choices behind item i."""
        if not 0 <= i < self.n_items:
            raise IndexError(i)
        rng = np.random.default_rng([self.seed, self.epoch, i])
        r = int(rng.integers(len(self.rirs.rirs)))
        return {
            "utterance": int(rng.integers(len(self.utterances))),
            "rir": r,
            "rt60": float(self.rirs.rt60[r]),
            "room": int(self.rirs.room[r]),
            "position": float(rng.random()),  # crop start as a fraction of the free range
        }

    def clean(self, k: int, pad: bool = True) -> np.ndarray:
        """Utterance k, band-limited if `f_hi` is set, zero-padded to at least one crop if `pad`."""
        u = self.utterances[k]
        if isinstance(u, Utterance):
            u = u.path
        if isinstance(u, (str, Path)):
            import soundfile as sf

            x, fs = sf.read(u, dtype="float64")
            if fs != self.fs:
                raise ValueError(f"{u}: sample rate {fs}, expected {self.fs}")
        else:
            x = np.asarray(u, dtype=np.float64)
        if self.f_hi is not None:
            x = band_limit(x, self.fs, self.f_hi)
        if pad and len(x) < self.crop:
            x = np.pad(x, (0, self.crop - len(x)))
        return x

    def crop_start(self, d: dict, n_clean: int) -> int:
        return int(d["position"] * (n_clean - self.crop + 1))

    def with_context(self, i: int, seconds: float) -> tuple[np.ndarray, np.ndarray, int]:
        """Item i with the `seconds` before the crop, from the same speaker through the same RIR: the
        utterance before the crop and, as far as needed, the speaker's previous utterances.
        Returns (reverberant context + crop, target of the crop, samples of context).
        Without context this is the item itself; with it, the crop also hears the tail of what came before."""
        x, y = self.recording(i, seconds)
        n = len(x) - self.crop
        return x, y[n:], n

    def recording(self, i: int, seconds: float) -> tuple[np.ndarray, np.ndarray]:
        """`with_context`, but with the target of the context as well: (reverberant, target), both
        `seconds` plus one crop long."""
        speech, r = self._speech(i, seconds)
        n = len(speech) - self.crop - int(round(seconds * self.fs))  # where the result starts
        h, start = self.rirs.rirs[r], self.rirs.direct_sound(r)
        # Convolve everything, then cut, so the first sample kept also hears the reverberation
        # of the speech before it.
        reverberant = reverberate(speech, h, start)
        target = early_target(speech, h, self.fs, self.early_ms, start)
        g = self.level / (np.sqrt(np.mean(reverberant[-self.crop :] ** 2)) + 1e-12)
        return (g * reverberant[n:]).astype(np.float32), (g * target[n:]).astype(np.float32)

    def first_position(self, i: int, min_distance: float = 0.5) -> int:
        """The RIR from which the speaker of recording i starts in `moved`: another position in the same room, at random."""
        r = self.draw(i)["rir"]
        others = self.rirs.other_positions(r, min_distance)
        if len(others) == 0:
            raise ValueError(f"room {self.rirs.room[r]} has no second position at least {min_distance} m away")
        return int(np.random.default_rng([self.seed, self.epoch, i, 1]).choice(others))

    def moved(self, i: int, seconds: float, change: float, first: int | None = None, fade_ms: float = 10.0):
        """`recording`, but the speaker talks from another position in the room for the first `change` seconds:
        (reverberant, target), as long as those of `recording`.

        RIR `first` (default `first_position`) is used before the change and the RIR of the item after it. What was said
        before the change goes on reverberating from the first position. The clean speech is faded over from one position to
        the other in `fade_ms`, starting at the change. The gain is the one of `recording`, so both are the same
        sample by sample as soon as the reverberation of the first position has died away. The simulated RIRs
        come from one source and several microphones; the wave equation is reciprocal, so they are also those of one
        microphone and several positions of the speaker."""
        speech, r = self._speech(i, seconds)
        n = len(speech) - self.crop - int(round(seconds * self.fs))
        after = np.clip((np.arange(len(speech)) - n - int(round(change * self.fs))) / (fade_ms * 1e-3 * self.fs), 0, 1)
        x = y = 0.0
        for k, part in ((self.first_position(i) if first is None else first, speech * (1 - after)), (r, speech * after)):
            h, start = self.rirs.rirs[k], self.rirs.direct_sound(k)
            x = x + reverberate(part, h, start)
            y = y + early_target(part, h, self.fs, self.early_ms, start)
        stayed = reverberate(speech, self.rirs.rirs[r], self.rirs.direct_sound(r))
        g = self.level / (np.sqrt(np.mean(stayed[-self.crop :] ** 2)) + 1e-12)
        return (g * x[n:]).astype(np.float32), (g * y[n:]).astype(np.float32)

    def dry(self, i: int, seconds: float) -> tuple[np.ndarray, int]:
        """What `recording` convolves, for doing it on a GPU (`long_training.Reverberator`): the clean speech, from one
        RIR length before the first sample that `recording` returns (0 where nothing was said yet), and the index of the RIR."""
        speech, r = self._speech(i, seconds)
        n = self.rirs.rirs.shape[1] + int(round(seconds * self.fs)) + self.crop
        return np.pad(speech[-n:], (max(0, n - len(speech)), 0)).astype(np.float32), r

    def _speech(self, i: int, seconds: float) -> tuple[np.ndarray, int]:
        """The clean speech up to the end of crop i, at least `seconds` plus one crop, and the index of the RIR."""
        d = self.draw(i)
        k, n = d["utterance"], int(round(seconds * self.fs))
        clean = self.clean(k)
        s = self.crop_start(d, len(clean))
        speaker = getattr(self.utterances[k], "speaker", None)
        same = [j for j, u in enumerate(self.utterances) if getattr(u, "speaker", None) == speaker] if n > s else []
        before, j = 0, 0
        parts = [clean]
        while before + s < n:
            j += 1
            parts.insert(0, self.clean(same[(same.index(k) - j) % len(same)], pad=False))
            before += len(parts[0])
        return np.concatenate(parts)[: s + before + self.crop], d["rir"]

    def __getitem__(self, i: int):
        x, y, _ = self.with_context(i, 0.0)
        return x, y
