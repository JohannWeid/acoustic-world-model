"""Single files from a RAR archive, the order of the sentences and the choice of the recordings (step 2.12)."""
import shutil
import sys
import zlib
from dataclasses import replace

import numpy as np
import pytest

from awm.realman import Recording, Sentence, _block, choose, extract, group_of, read_index, read_places, recordings, sessions, speed, track


def number(v):
    out = bytearray()
    while v > 127:
        out.append(v & 127 | 128)
        v >>= 7
    return bytes(out) + bytes([v])


def header(kind, data=b"", name="", extra=b""):
    body = number(kind) + number((1 if extra else 0) | (2 if data else 0)) + (number(len(extra)) if extra else b"") + (number(len(data)) if data else b"")
    if name:  # file or service: flags (checksum), size, attributes, checksum, method 0, system, name
        body += number(4) + number(len(data)) + number(0) + zlib.crc32(data).to_bytes(4, "little") + number(0) + number(1) + number(len(name)) + name.encode()
    elif kind == 1:
        body += number(0)
    body = number(len(body) + len(extra)) + body + extra
    return zlib.crc32(body).to_bytes(4, "little") + body


def archive(files):
    """A RAR 5 archive with uncompressed files and the copy of their headers at the end."""
    signature, blocks = b"Rar!\x1a\x07\x01\x00", [(header(2, data, name), data) for name, data in files.items()]
    fixed = lambda v: bytes([(v >> 7 * k) & 127 | (128 if k < 4 else 0) for k in range(5)])  # a number of five bytes
    main = lambda offset: header(1, extra=number(7) + number(1) + number(1) + fixed(offset))
    places = np.cumsum([len(signature) + len(main(0))] + [len(h) + len(d) for h, d in blocks]).tolist()
    quick_at, entries = places[-1], b""
    for (h, _), at in zip(blocks, places):
        body = number(0) + number(quick_at - at) + number(len(h)) + h
        body = number(len(body)) + body
        entries += zlib.crc32(body).to_bytes(4, "little") + body
    return signature + main(quick_at - len(signature)) + b"".join(h + d for h, d in blocks) + header(3, entries, "QO") + entries + header(5)


def test_a_single_file_is_read_from_inside_an_archive():
    rng = np.random.default_rng(0)
    files = {f"room/moving/{k}.flac": rng.integers(0, 256, 50 + 300 * k, dtype=np.uint8).tobytes() for k in range(4)}
    data, seen = archive(files), []

    def read(a, b):
        seen.append(b - a)
        return data[a:b]

    index = read_index(read, len(data))
    assert list(index) == list(files)
    seen.clear()
    assert extract(read, index["room/moving/2.flac"]) == files["room/moving/2.flac"]
    assert sum(seen) < 750  # only this file, not the archive
    with pytest.raises(ValueError, match="checksum"):
        extract(read, replace(index["room/moving/1.flac"], crc=1))


@pytest.mark.skipif(sys.platform.startswith("linux") and not shutil.which("bsdtar"), reason="needs bsdtar")
def test_a_file_alone_in_an_archive_is_unpacked_by_tar():
    """Compressed files take this way. Every byte value has to survive it."""
    files = {"a.flac": b"first", "b.flac": bytes(range(256)) * 40}
    data = archive(files)
    index = read_index(lambda a, b: data[a:b], len(data))
    assert extract(lambda a, b: data[a:b], replace(index["b.flac"], stored=False)) == files["b.flac"]


def test_a_changed_header_is_noticed():
    assert len(_block(bytes([1, 0, 0]))) == 8
    data = bytearray(archive({"a.flac": b"content"}))
    data[14] ^= 1
    with pytest.raises(ValueError, match="broken"):
        read_index(lambda a, b: bytes(data[a:b]), len(data))


def talk(name, start, seconds, x0, v, kind="moving", speaker="A", room="R"):
    t = np.arange(0, seconds, 0.1)
    return Sentence("train", room, kind, speaker, name, start, start + seconds, np.stack([x0 + v * t, np.full(len(t), 1.0)], axis=1))


def session(prefix, x0, v, n=6, seconds=5.0, gap=0.4, **more):
    return [talk(f"{prefix}{k}", k * (seconds + gap), seconds, x0 + v * k * (seconds + gap), v, **more) for k in range(n)]


def test_sessions_with_the_same_time_stamps_are_told_apart_by_the_place():
    a, b = session("a", 0.0, 0.2), session("b", 3.0, -0.2)
    mixed = [a[k // 2] if k % 2 else b[k // 2] for k in range(12)]
    found = {"".join(s.name for s in c) for c in sessions(mixed)}
    assert found == {"a0a1a2a3a4a5", "b0b1b2b3b4b5"}


def test_a_long_gap_or_a_jump_ends_a_session():
    a = session("a", 0.0, 0.2)
    assert sorted(len(c) for c in sessions(a[:2] + a[3:])) == [2, 3]  # one sentence is missing
    jumped = a[:3] + [replace(s, places=s.places + [0.8, 0]) for s in a[3:]]
    assert sorted(len(c) for c in sessions(jumped)) == [3, 3]


def test_recordings_know_speed_and_distance_and_do_not_overlap():
    a = session("a", 1.0, 0.1, n=10, seconds=5.01)
    places = track(a)
    assert speed(places)[10:-10] == pytest.approx(0.1, abs=0.01)
    first, second = recordings(a)
    assert [s.name for s in first.sentences] == ["a0", "a1", "a2", "a3"] and [s.name for s in second.sentences] == ["a4", "a5", "a6", "a7"]
    assert first.speed == pytest.approx(0.1, abs=0.003) and group_of(first) == "slow"
    t = np.concatenate([5.41 * k + np.arange(0, 5, 0.1) for k in range(4)])  # the gaps are not heard, but the way goes on
    assert first.distance == pytest.approx(np.mean(np.hypot(1 + 0.1 * t, 1)), abs=0.02)
    assert group_of(recordings(session("b", -3.0, 0.3, n=4, seconds=5.01))[0]) == "brisk"
    assert recordings(session("s", 1.0, 0.0, seconds=5.01, kind="static"))[0].speed == 0


def test_recordings_out_of_sight_of_the_camera_are_left_out():
    a = session("a", 3.0, 0.1, n=4, seconds=5.01)
    assert len(recordings(a)) == 1
    far = [replace(s, places=s.places * 6 / np.hypot(*s.places.T)[:, None]) if k == 2 else s for k, s in enumerate(a)]
    assert recordings(far) == []


def test_choice_gives_every_brisk_recording_a_partner_at_the_same_distance():
    make = lambda kind, speaker, distance, v: Recording([talk("x", 0, 20, 1, 0, kind=kind, speaker=speaker)], distance, v)
    pool = [make("moving", s, 1 + 0.2 * k, 0.4) for s in "AB" for k in range(8)] + [make("static", "C", 0.1 * k, 0.0) for k in range(50)] + [make("moving", "A", 2.0, 0.1)] * 7
    out = choose(pool, ["R", "empty"], seed=1, at_most=6)
    assert list(out) == ["R"] and set(out["R"]) == {"brisk", "standing"}  # seven slow ones are too few
    brisk, standing = out["R"]["brisk"], out["R"]["standing"]
    assert [r.speaker for r in brisk] in (list("ABABAB"), list("BABABA"))
    assert len({id(r) for r in standing}) == 6 and all(abs(a.distance - b.distance) < 0.11 for a, b in zip(brisk, standing))


def test_places_are_read_from_the_published_list():
    text = 'filename,real_st,real_ed,angle(°),distance\nval/ma_speech/Room/moving/0017/VAL_1.flac,48000,96000,"0,90,","1,2,nan"\n'
    (s,) = read_places(text, "val")
    assert (s.room, s.kind, s.speaker, s.name, s.start, s.seconds) == ("Room", "moving", "0017", "VAL_1", 1.0, 1.0)
    assert np.allclose(s.places[:2], [[1, 0], [0, 2]]) and np.isnan(s.places[2]).all()
