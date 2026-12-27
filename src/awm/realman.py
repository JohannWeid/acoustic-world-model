"""Real recordings with a moving loudspeaker: the RealMAN data set, read without its whole archives (step 2.12).

Yang et al., "RealMAN: A Real-Recorded and Annotated Microphone Array Dataset for Dynamic Speech Enhancement and Localization" (2024),
https://github.com/Audio-WestlakeU/RealMAN, licence CC BY 4.0. Mandarin speech from a loudspeaker that a person pushed through real rooms or left
standing, 32 microphones at 48 kHz, the place of the loudspeaker from a camera every 0.1 s. Every room is one RAR archive of up to 28 GB with one
file for each sentence and microphone, packed independently of each other, so single ones can be fetched from inside (`read_index`, `extract`).

The published lists of places say when and where every sentence was spoken. `sessions` puts the sentences of one session in order, `recordings` cuts them
into pieces of 20 s and `choose` picks the ones of step 2.12. None of this reads audio.
"""
from __future__ import annotations

import csv
import io
import os
import subprocess
import sys
import tempfile
import zlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

__all__ = ["GROUPS", "Recording", "Sentence", "choose", "extract", "read_index", "read_places", "recordings", "sessions"]

FILE_RATE = 48000  # Hz, of the files and of the time stamps
HOP = 0.1  # s between two places
REACH = 5.99  # m; the camera does not see further than 6 m, and everything beyond is listed as 6 m
GROUPS = {"standing": (0.0, 0.0), "slow": (0.05, 0.15), "brisk": (0.25, np.inf)}  # m/s, mean speed over the seconds 6 to 20


# --- single files from a RAR 5 archive ---

SIGNATURE = b"Rar!\x1a\x07\x01\x00"


@dataclass
class Packed:
    """One file in an archive."""

    name: str
    position: int  # of its header; the data follow it
    header: bytes = field(repr=False)
    size: int  # bytes in the archive
    raw_size: int
    crc: int | None  # CRC-32 of the unpacked file
    stored: bool  # not compressed


def _number(data: bytes, i: int) -> tuple[int, int]:
    """Variable-length integer of the format at i, and the position after it."""
    value = shift = 0
    while True:
        value |= (data[i] & 127) << shift
        shift, i = shift + 7, i + 1
        if not data[i - 1] & 128:
            return value, i


def _header(data: bytes, i: int = 0) -> dict:
    """One block header at i. `end`: position after it, `size`: bytes of data that follow it in the archive."""
    length, body = _number(data, i + 4)
    if zlib.crc32(data[i + 4 : body + length]) != int.from_bytes(data[i : i + 4], "little"):
        raise ValueError("broken archive header")
    kind, k = _number(data, body)
    flags, k = _number(data, k)
    extra, k = _number(data, k) if flags & 1 else (0, k)
    size, k = _number(data, k) if flags & 2 else (0, k)
    out = {"type": kind, "end": body + length, "size": size, "extra": data[body + length - extra : body + length]}
    if kind in (2, 3):
        has, k = _number(data, k)
        out["raw size"], k = _number(data, k)
        _, k = _number(data, k)  # attributes
        k += 4 * bool(has & 2)  # time
        out["crc"] = int.from_bytes(data[k : k + 4], "little") if has & 4 else None
        k += 4 * bool(has & 4)
        method, k = _number(data, k)
        out["stored"], out["solid"] = (method >> 7) & 7 == 0, bool(method & 64)
        _, k = _number(data, k)  # operating system
        n, k = _number(data, k)
        out["name"], out["directory"] = data[k : k + n].decode("utf-8"), bool(has & 1)
    return out


def read_index(read: Callable[[int, int], bytes], size: int) -> dict[str, Packed]:
    """All files of a RAR 5 archive by name, from the copy of the headers at its end ("quick open"). `read(a, b)` returns the bytes a to b - 1 of the
    archive of `size` bytes."""
    start = read(0, min(size, 4096))
    if start[:8] != SIGNATURE:
        raise ValueError("not a RAR 5 archive")
    extra, has = _header(start, 8)["extra"], 0
    if extra:
        _, k = _number(extra, 0)
        kind, k = _number(extra, k)
        has, k = _number(extra, k) if kind == 1 else (0, k)
    if not has & 1:
        raise ValueError("the archive has no quick open block")
    begin = 8 + _number(extra, k)[0]
    tail = read(begin, size)
    quick = _header(tail)
    if quick.get("name") != "QO" or not quick["stored"]:
        raise ValueError("cannot read the quick open block")
    data, i, files = tail[quick["end"] : quick["end"] + quick["size"]], 0, {}
    while i < len(data):
        length, body = _number(data, i + 4)
        _, k = _number(data, body)  # flags
        back, k = _number(data, k)  # how far before the quick open block the header is
        n, k = _number(data, k)
        f = _header(data[k : k + n])
        if f["type"] == 2 and not f["directory"]:
            if f["solid"]:
                raise ValueError(f"{f['name']} needs the files before it")
            files[f["name"]] = Packed(f["name"], begin - back, data[k : k + n], f["size"], f["raw size"], f["crc"], f["stored"])
        i = body + length
    return files


def _block(body: bytes) -> bytes:
    """A header without extra data around `body` (shorter than 128 bytes)."""
    body = bytes([len(body)]) + body
    return zlib.crc32(body).to_bytes(4, "little") + body


def extract(read: Callable[[int, int], bytes], file: Packed) -> bytes:
    """The content of one file, checked against the CRC-32 in the archive. A compressed one is put into an archive of its own and unpacked by bsdtar, which is the
    `tar` of Windows and macOS (Linux: package libarchive-tools)."""
    block = read(file.position, file.position + len(file.header) + file.size)
    if block[: len(file.header)] != file.header or len(block) != len(file.header) + file.size:
        raise ValueError(f"{file.name}: not where the index says")
    data = block[len(file.header) :]
    if not file.stored:
        tar = os.path.join(os.environ["SystemRoot"], "System32", "tar.exe") if sys.platform == "win32" else "tar" if sys.platform == "darwin" else "bsdtar"
        alone = SIGNATURE + _block(bytes([1, 0, 0])) + block + _block(bytes([5, 0, 0]))
        with tempfile.TemporaryDirectory() as folder:  # through a pipe the tar of Windows changes the bytes
            archive = os.path.join(folder, "one.rar")
            with open(archive, "wb") as f:
                f.write(alone)
            data = subprocess.run([tar, "-xOf", archive], stdout=subprocess.PIPE, check=True).stdout
    if len(data) != file.raw_size or (file.crc is not None and zlib.crc32(data) != file.crc):
        raise ValueError(f"{file.name}: wrong length or checksum")
    return data


# --- which sentences make a recording ---

@dataclass
class Sentence:
    part: str  # train, val or test
    room: str
    kind: str  # moving or static
    speaker: str
    name: str  # of the file, without microphone and ending
    start: float  # s in the session
    end: float
    places: np.ndarray = field(repr=False)  # (n, 2) in m from the microphones, every HOP s

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass
class Recording:
    """20 s of running speech: the sentences, one after the other, without the gaps between them."""

    sentences: list[Sentence]
    distance: float  # m, mean
    speed: float  # m/s, mean over the seconds 6 to 20

    @property
    def room(self) -> str:
        return self.sentences[0].room

    @property
    def speaker(self) -> str:
        return self.sentences[0].speaker


def read_places(text: str, part: str) -> list[Sentence]:
    """The sentences of one published list, `<part>_<moving or static>_source_location.csv`."""
    numbers = lambda s: np.array([float(v) if v.strip() not in ("", "nan") else np.nan for v in s.split(",")])
    out = []
    for row in csv.DictReader(io.StringIO(text)):
        path = row["filename"].split("/")
        i = next(k for k, p in enumerate(path) if p in ("moving", "static"))
        angle = np.radians(numbers(next(v for k, v in row.items() if k.startswith("angle"))))
        distance = numbers(row["distance"])
        n = min(len(angle), len(distance))
        places = distance[:n, None] * np.stack([np.cos(angle[:n]), np.sin(angle[:n])], axis=1)
        out.append(Sentence(part, path[i - 1], path[i], path[i + 1], path[-1].removesuffix(".flac"),
                            float(row["real_st"]) / FILE_RATE, float(row["real_ed"]) / FILE_RATE, places))
    return out


def sessions(sentences: list[Sentence], max_gap: float = 1.0, max_speed: float = 1.0, slack: float = 0.05, still: float = 0.02) -> list[list[Sentence]]:
    """Sentences that were spoken one after the other. The time stamps of every session begin at 0 again and the lists do not name the session, so the time
    alone does not tell which sentence follows. It has to begin less than `max_gap` s after the last one ended, and where that one ended: within `slack` m plus
    the way at `max_speed`, or within `still` m if the loudspeaker stands. The closest pairs are joined first."""
    groups, out = defaultdict(list), []
    for s in sentences:
        groups[s.part, s.room, s.kind, s.speaker].append(s)
    for (*_, kind, _), group in groups.items():
        first, last = (np.array([s.places[k] for s in group]) for k in (0, -1))
        gap = np.array([s.start for s in group])[None] - np.array([s.end for s in group])[:, None]
        way = np.hypot(*(first[None] - last[:, None]).transpose(2, 0, 1))
        fits = (gap >= 0) & (gap < max_gap) & (way <= (slack + max_speed * np.maximum(gap, 0) if kind == "moving" else still))
        i, j = np.nonzero(fits)
        after, before = {}, {}
        for k in np.argsort(way[i, j] + 0.02 * gap[i, j], kind="stable"):
            if i[k] not in after and j[k] not in before:
                after[i[k]], before[j[k]] = j[k], i[k]
        for k in range(len(group)):
            if k not in before:
                chain = [k]
                while chain[-1] in after:
                    chain.append(after[chain[-1]])
                out.append([group[q] for q in chain])
    return out


def track(session: list[Sentence]) -> np.ndarray | None:
    """Places every HOP s over the whole session, (n, 2), straight across the gaps. None if there are fewer than two."""
    begin = session[0].start
    t = np.concatenate([s.start - begin + HOP * np.arange(len(s.places)) for s in session])
    p = np.concatenate([s.places for s in session])
    order = np.argsort(t, kind="stable")
    t, p = t[order], p[order]
    known, grid = np.all(np.isfinite(p), axis=1), np.arange(0, t.max(), HOP)
    if known.sum() < 2:
        return None
    return np.stack([np.interp(grid, t[known], p[known, i]) for i in (0, 1)], axis=1)


def speed(places: np.ndarray, smooth: int = 5) -> np.ndarray:
    """m/s from place to place, after a moving average over `smooth` places."""
    kernel = np.ones(smooth) / smooth
    p = np.stack([np.convolve(np.pad(places[:, i], smooth // 2, mode="edge"), kernel, "valid") for i in (0, 1)], axis=1)
    return np.hypot(*np.diff(p, axis=0).T) / HOP


def recordings(session: list[Sentence], seconds: float = 20.0, settled: float = 5.0) -> list[Recording]:
    """The session cut into recordings of `seconds` s of speech that do not overlap, each from the start of a sentence. Those that reach the limit of
    the camera are left out: their speed is not known. The speed is the mean after the first `settled` s."""
    moving, lengths, out, i = session[0].kind == "moving", np.array([s.seconds for s in session]), [], 0
    if moving:
        places = track(session)
        if places is None:
            return []
        v, r = speed(places), np.hypot(*places.T)
    while i < len(session):
        until = i + int(np.searchsorted(np.cumsum(lengths[i:]), seconds)) + 1
        if until > len(session):
            break
        if moving:
            t, edges = np.arange(0, seconds, HOP) + HOP / 2, np.r_[0, np.cumsum(lengths[i:until])]
            which = np.searchsorted(edges, t, "right") - 1
            at = np.array([session[i + k].start for k in which]) - session[0].start + t - edges[which]  # in the session, gaps included
            k = np.minimum((at / HOP).astype(int), len(v) - 1)
            distance, furthest, mean_speed = r[k].mean(), r[k].max(), v[k][int(settled / HOP) :].mean()
        else:
            distance = furthest = np.hypot(*session[i].places[0])
            mean_speed = 0.0
        if furthest <= REACH:
            out.append(Recording(session[i:until], float(distance), float(mean_speed)))
        i = until
    return out


def group_of(r: Recording) -> str | None:
    if r.sentences[0].kind == "static":
        return "standing"
    return next((g for g in ("slow", "brisk") if GROUPS[g][0] <= r.speed < GROUPS[g][1]), None)


def choose(pool: list[Recording], rooms: list[str], seed: int, at_most: int = 12, at_least: int = 8) -> dict:
    """{room: {group: recordings}}. A room needs `at_least` brisk recordings. Up to `at_most` of them are drawn, the speakers taking turns; each gets the
    standing and the slow recording with the most similar mean distance (from groups with `at_least` recordings), none twice."""
    out = {}
    for room in rooms:
        mine = {g: [r for r in pool if r.room == room and group_of(r) == g] for g in GROUPS}
        brisk = mine["brisk"]
        if len(brisk) < at_least:
            continue
        by_speaker = defaultdict(list)
        for k in np.random.default_rng(seed).permutation(len(brisk)):
            by_speaker[brisk[k].speaker].append(brisk[k])
        turns = [r[n] for n in range(max(map(len, by_speaker.values()))) for r in by_speaker.values() if n < len(r)]
        out[room] = {"brisk": turns[:at_most]}
        for g in ("standing", "slow"):
            left = list(mine[g])
            if len(left) >= at_least:
                out[room][g] = [left.pop(int(np.argmin([abs(q.distance - r.distance) for q in left]))) for r in out[room]["brisk"] if left]
    return out
