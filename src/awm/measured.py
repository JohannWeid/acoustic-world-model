"""Measured room impulse responses for the sim-to-real check (milestone 2.4) and the change of position (2.9).

Three public sets, fetched by `scripts/fetch_measured_rirs.py`:

- AIR (Jeub et al. 2009): binaural RIRs in a booth, an office, a meeting room, a lecture room, a
  stairway and a former church, at several distances. One RIR per room and distance is used: the
  right microphone (channel 0), without the dummy head where that was measured, frontal (90 degrees)
  where several azimuths were measured. 48 kHz.
- MIT IR Survey (Traer and McDermott 2016): 270 everyday places, indoors and outdoors, 1.5 m between
  loudspeaker and microphone. 32 kHz.
- ACE Challenge corpus (Eaton et al. 2016), single-microphone part: seven rooms of a university (offices, meeting rooms,
  lecture rooms, a lobby), each with two positions of the microphone. 48 kHz.

Every RIR is brought into the form of the simulated ones (`prepare_rir`): resampled to their rate,
its largest peak (taken as the direct sound) moved to a fixed index, and cut or zero-padded to their
length. The decay time is measured in 300 to 900 Hz (`metrics.band_rt60`), inside the solver band.
`measured_rirset` keeps the RIRs whose decay time lies in the range the simulated rooms were drawn
from, so the test asks whether the model transfers to real rooms of the kind it was trained on.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .metrics import band_rt60
from .speech import RirSet

AIR_NAME = re.compile(
    r"air_binaural_(?P<room>[a-z_]+?)_(?P<channel>\d)_(?P<head>\d)_(?P<number>\d+)(?:_(?P<azimuth>\d+))?(?:_\d+)?$"
)


@dataclass(frozen=True)
class MeasuredRir:
    name: str  # file stem
    place: str  # room or place; RIRs of one place share it
    h: np.ndarray
    fs: int


def air_rirs(root) -> list[MeasuredRir]:
    """The AIR binaural RIRs, one per room and distance (see the module docstring)."""
    from scipy.io import loadmat

    parsed = []
    for path in sorted(Path(root).rglob("air_binaural_*.mat")):
        m = AIR_NAME.match(path.stem)
        if m is None:
            raise ValueError(f"unexpected AIR file name {path.name}")
        parsed.append((path, m["room"], int(m["channel"]), int(m["head"]), int(m["number"]), m["azimuth"]))
    rooms_without_head = {room for _, room, _, head, _, _ in parsed if head == 0}
    out = []
    for path, room, channel, head, _, azimuth in parsed:
        if channel != 0 or (azimuth is not None and azimuth != "90"):
            continue
        if head != (0 if room in rooms_without_head else 1):
            continue
        m = loadmat(path)
        fs = int(np.ravel(m["air_info"]["fs"][0, 0])[0])
        out.append(MeasuredRir(path.stem, room, np.ravel(m["h_air"]).astype(np.float64), fs))
    return out


def mit_rirs(root) -> list[MeasuredRir]:
    """The MIT IR Survey: each file is its own place."""
    import soundfile as sf

    out = []
    for path in sorted(Path(root).rglob("*.wav")):
        h, fs = sf.read(path, dtype="float64")
        if h.ndim > 1:
            h = h[:, 0]
        out.append(MeasuredRir(path.stem, path.stem, h, int(fs)))
    return out


def ace_rirs(root) -> list[MeasuredRir]:
    """The ACE single-microphone RIRs, <room>/<position>/<name>_RIR.wav: the folder of the room is the place."""
    import soundfile as sf

    out = []
    for path in sorted(Path(root).rglob("*_RIR.wav")):
        h, fs = sf.read(path, dtype="float64")
        out.append(MeasuredRir(path.stem, path.parent.parent.name, h, int(fs)))
    return out


def prepare_rir(h: np.ndarray, fs_in: int, fs: int = 16000, n: int = 19200, pre: int = 40) -> np.ndarray:
    """Resample to `fs`, move the largest peak to index `pre`, cut or zero-pad to `n` samples."""
    g = gcd(int(fs), int(fs_in))
    h = resample_poly(np.asarray(h, dtype=np.float64), fs // g, fs_in // g) if fs != fs_in else np.asarray(h, float)
    h = np.concatenate([np.zeros(pre), h])
    d = int(np.argmax(np.abs(h)))
    h = h[d - pre : d - pre + n]
    return np.pad(h, (0, n - len(h)))


def measured_rirset(
    rirs: list[MeasuredRir],
    fs: int = 16000,
    n: int = 19200,
    rt60_range: tuple[float, float] = (0.2, 1.0),
) -> tuple[RirSet, list[str], list[str], list[dict]]:
    """Prepared RIRs whose decay time (300 to 900 Hz) lies in `rt60_range`, as a RirSet whose room index
    points into the list of places. Returns the RirSet, the names kept, the places and a table of all
    RIRs with their decay times."""
    places = sorted({r.place for r in rirs})
    table, kept, names = [], [], []
    for r in rirs:
        h = prepare_rir(r.h, r.fs, fs, n)
        rt60 = band_rt60(h, fs)
        keep = bool(np.isfinite(rt60) and rt60_range[0] <= rt60 <= rt60_range[1])
        table.append({"name": r.name, "place": r.place, "rt60": float(rt60), "kept": keep})
        if keep:
            kept.append((h, rt60, places.index(r.place)))
            names.append(r.name)
    if not kept:
        raise ValueError("no measured RIR in the RT60 range")
    h, rt60, room = (np.array(x) for x in zip(*kept))
    return RirSet(rirs=h.astype(np.float32), rt60=rt60, room=room, fs=fs), names, places, table


def save_measured(path, rirs: RirSet, names: list[str], places: list[str], table: list[dict]) -> None:
    np.savez_compressed(
        path, rirs=rirs.rirs, rt60=rirs.rt60, room=rirs.room, fs=rirs.fs, name=np.array(names),
        place=np.array(places),
        all_name=np.array([t["name"] for t in table]), all_rt60=np.array([t["rt60"] for t in table]),
        all_kept=np.array([t["kept"] for t in table]),
    )


def load_measured(path) -> tuple[RirSet, list[str], list[str]]:
    """A file written by `scripts/prepare_measured_rirs.py`: the RirSet, the RIR names and the place
    names (indexed by `RirSet.room`)."""
    d = np.load(path)
    rirs = RirSet(rirs=d["rirs"], rt60=d["rt60"], room=d["room"], fs=int(d["fs"]))
    return rirs, [str(x) for x in d["name"]], [str(x) for x in d["place"]]
