"""Choose and fetch the recordings of step 2.12 from RealMAN, about 0.7 GB.

    python scripts/fetch_realman.py --out data/measured --choice results/realman_choice_2_12.json
    python scripts/fetch_realman.py --out data/measured --choice results/realman_choice_2_12.json --only-choose    # position lists only, no audio

RealMAN (Yang et al. 2024, https://github.com/Audio-WestlakeU/RealMAN, licence CC BY 4.0) from https://huggingface.co/datasets/AISHELL/RealMAN.
The rules of the choice are in PLAN.md, step 2.12, and in `awm.realman`. They need only the published lists of places (29 MB).

Of the chosen sentences the recording of microphone 0 without added noise (ma_speech) and the published direct sound (dp_speech) are fetched from inside the
archives by HTTP range requests, and checked against the CRC-32 of the archive. Files that are there already are not fetched again.
Result: data/measured/realman/<ma or dp>/<sentence>.flac at 48 kHz.
"""
import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.realman import GROUPS, choose, extract, read_index, read_places, recordings, sessions  # noqa: E402

BASE = "https://huggingface.co/datasets/AISHELL/RealMAN/resolve/fea47505cae8041f4b652b0954ba61c77d2b6df1/"  # a fixed version
DECAY, SEED = (0.2, 0.9), 12  # s, published decay time of the rooms; of the draw


def get(url: str, start: int | None = None, end: int | None = None, tries: int = 6):
    """(bytes, final address, size of the whole file) of an address or of its bytes start to end - 1."""
    headers = {"User-Agent": "python"} | ({"Range": f"bytes={start}-{end - 1}"} if end is not None else {})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                if end is not None and r.status != 206:
                    raise ValueError("the server does not send parts of a file")
                total = r.headers.get("Content-Range", "/0").rsplit("/", 1)[1]
                return r.read(), r.geturl(), int(total)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404) or attempt == tries - 1:
                raise
        except OSError:
            if attempt == tries - 1:
                raise
        time.sleep(2**attempt)


class RemoteFile:
    """Bytes of a file on the server. The first request says where it is stored; that address holds for an hour and is renewed when it has expired."""

    def __init__(self, path: str):
        self.url, self.lock = BASE + path, threading.Lock()
        _, self.address, self.size = get(self.url, 0, 1)

    def read(self, start: int, end: int) -> bytes:
        address = self.address
        try:
            return get(address, start, end)[0]
        except urllib.error.HTTPError as e:
            if e.code not in (401, 403):
                raise
        with self.lock:
            if self.address == address:
                _, self.address, _ = get(self.url, 0, 1)
        return get(self.address, start, end)[0]


def text(path: str, folder: Path) -> str:
    file = folder / Path(path).name
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(get(BASE + path)[0])
    return file.read_text(encoding="utf-8-sig")


def archive(sentence, what: str) -> tuple[str, str]:
    """(archive, name in it) of a sentence; `what`: ma (recording, microphone 0) or dp (direct sound)."""
    raw = "_raw" if what == "ma" and sentence.part != "train" else ""
    return (f"{sentence.part}{raw}/{what}_speech/{sentence.room}.rar",
            f"{sentence.room}/{sentence.kind}/{sentence.speaker}/{sentence.name}{'_CH0' if what == 'ma' else ''}.flac")


def chosen(folder: Path) -> tuple[dict, dict]:
    """({room: {group: recordings}}, {room: published decay time in s})."""
    info = json.loads(text("dataset_info/scene_info.json", folder))
    decay = {k: float(v["T60"]) for k, v in info.items() if isinstance(v, dict) and v["scene_type"] == "indoor" and DECAY[0] <= float(v["T60"]) <= DECAY[1]}
    sentences = [s for part in ("train", "val", "test") for kind in ("moving", "static")
                 for s in read_places(text(f"{part}/{part}_{kind}_source_location.csv", folder), part) if s.room in decay]
    pool = [r for session in sessions(sentences) for r in recordings(session)]
    return choose(pool, sorted(decay), SEED), decay


def fetch(path: str, wanted: dict, connections: int) -> int:
    """Files from inside one archive: `wanted` is {name in the archive: where to write it}. Returns the bytes fetched."""
    remote, done = RemoteFile(path), 0
    index = read_index(remote.read, remote.size)

    def one(item):
        name, dest = item
        if dest.exists() and dest.stat().st_size == index[name].raw_size and zlib.crc32(dest.read_bytes()) == index[name].crc:
            return 0
        data, tmp = extract(remote.read, index[name]), dest.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
        return len(data)

    with ThreadPoolExecutor(connections) as pool:
        for n in pool.map(one, wanted.items()):
            done += n
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/measured"))
    ap.add_argument("--choice", type=Path, default=Path("results/realman_choice_2_12.json"), help="which recordings were chosen")
    ap.add_argument("--only-choose", action="store_true")
    ap.add_argument("--connections", type=int, default=4)
    args = ap.parse_args()
    folder = args.out / "realman"
    choice, decay = chosen(folder)
    rows = [{"room": room, "group": g, "speaker": r.speaker, "part": r.sentences[0].part, "distance": round(r.distance, 3), "speed": round(r.speed, 3),
             "sentences": [s.name for s in r.sentences], "seconds": [round(s.seconds, 3) for s in r.sentences]}
            for room, groups in choice.items() for g in GROUPS for r in groups.get(g, [])]
    print("| room | decay time (s) | " + " | ".join(f"{g}: number, speakers, distance (m), speed (m/s)" for g in GROUPS) + " |\n|---|---|---|---|---|")
    for room, groups in choice.items():
        cells = [f"{len(q)}, {len({r.speaker for r in q})}, {sum(r.distance for r in q) / len(q):.2f}, {sum(r.speed for r in q) / len(q):.2f}" if q else "-" for q in (groups.get(g, []) for g in GROUPS)]
        print(f"| {room} | {decay[room]:.2f} | " + " | ".join(cells) + " |")
    print({g: sum(row["group"] == g for row in rows) for g in GROUPS}, f"{len({s for row in rows for s in row['sentences']})} sentences")
    args.choice.parent.mkdir(parents=True, exist_ok=True)
    args.choice.write_text(json.dumps({"source": BASE, "seed": SEED, "decay_time": {room: decay[room] for room in choice}, "recordings": rows}, indent=1), encoding="utf-8")
    if args.only_choose:
        return
    todo = defaultdict(dict)
    for what in ("ma", "dp"):
        (folder / what).mkdir(parents=True, exist_ok=True)
        for groups in choice.values():
            for r in (r for q in groups.values() for r in q):
                for s in r.sentences:
                    path, name = archive(s, what)
                    todo[path][name] = folder / what / f"{s.name}.flac"
    t0, total = time.time(), 0
    for path, wanted in todo.items():
        total += fetch(path, wanted, args.connections)
        print(f"{path}: {len(wanted)} sentences; {total / 1e6:.0f} MB fetched, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
