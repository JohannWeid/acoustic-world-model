"""Download and unpack the impulse responses along paths of the TAU-SRIR DB (step 2.11).

    python scripts/fetch_tau_srir.py --out data/measured                        # 16.8 GB, resumes; unpacked as much again
    python scripts/fetch_tau_srir.py --out data/measured --delete-archives      # afterwards, once everything is unpacked

TAU Spatial Room Impulse Response Database (Politis, Adavanne and Virtanen, Tampere University),
https://zenodo.org/records/6408611. **Only for non-commercial use**, with the copyright notice and credit in every publication (LICENSE.txt of the
record, fetched as well). The noise recordings of the database (6.6 GB) are not fetched.

The archive is a zip file split into four parts, which Python's zipfile cannot read. Its table of contents is at the end of the last part and says
for every file in which part and where it starts, so the files are unpacked straight from the parts, without a joined copy. Every part is checked
against the MD5 of the record and every unpacked file against the CRC-32 of the archive.
Result: data/measured/tau/rirs_<nn>_<room>.mat, measinfo.mat and rirdata.mat.
"""
import argparse
import re
import struct
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_librispeech import download, md5sum  # noqa: E402

URL = "https://zenodo.org/api/records/6408611/files/{}/content"
PARTS = {  # size in bytes and MD5, both from the record; in the order of the archive
    "TAU-SRIR_DB.z01": (4294967296, "c57dd9b1e6fdae85aa4af3ce6af61d43"),
    "TAU-SRIR_DB.z02": (4294967296, "3bb4bf28755250a170642ff64cb1b25e"),
    "TAU-SRIR_DB.z03": (4294967296, "1a7f1ce10c5501dda6bdf6ad1e5a4e24"),
    "TAU-SRIR_DB.zip": (3920131466, "32315cfddc2fd6d732f27b4323f9fd1c"),
}
TEXTS = {"README.md": (19060, "f42fbe2ccbe933c974818a80b8d68bb4"), "LICENSE.txt": (1557, "b93a2731871de0c62e1216d0152b3802")}
WANTED = re.compile(r"^(rirs_\d\d_[a-z0-9_]+|measinfo|rirdata)\.mat$")


def fetch(name: str, size: int, md5: str, folder: Path) -> Path:
    """One file of the record, complete and checked. The server does not always say how long a file is, so a dropped connection can look like its end."""
    path = folder / name
    for _ in range(20):
        if path.exists() and path.stat().st_size < size:
            path.replace(path.with_suffix(path.suffix + ".part"))  # incomplete: go on from there
        if path.exists():
            break
        download(URL.format(name), path)
    if md5sum(path) != md5:
        sys.exit(f"{path} is broken (MD5): delete it and run again")
    print(f"{name}: complete, MD5 as published", flush=True)
    return path


class SplitZip:
    """The parts of a split zip file, read as one."""

    def __init__(self, parts: list[Path]):
        self.parts, self.sizes = parts, [p.stat().st_size for p in parts]
        self.files = [open(p, "rb") for p in parts]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for f in self.files:
            f.close()

    def read(self, part: int, offset: int, n: int, chunk: int = 1 << 20):
        """n bytes from `offset` in `part` on, across the borders between the parts, in pieces."""
        while n > 0:
            while offset >= self.sizes[part]:
                part, offset = part + 1, offset - self.sizes[part]
            self.files[part].seek(offset)
            block = self.files[part].read(min(n, chunk))
            offset, n = offset + len(block), n - len(block)
            yield block

    def entries(self) -> dict:
        """{name: (method, CRC-32, packed size, size, part, offset)} from the table of contents."""
        last = self.sizes[-1]
        tail = b"".join(self.read(len(self.parts) - 1, max(0, last - 65557), min(last, 65557)))
        end = tail.rfind(b"PK\x05\x06")
        _, first, _, count, size, offset = struct.unpack("<4H2L", tail[end + 4 : end + 20])
        table, out, j = b"".join(self.read(first, offset, size)), {}, 0
        for _ in range(count):
            f = struct.unpack("<4s6H3L5H2L", table[j : j + 46])
            if f[0] != b"PK\x01\x02":
                raise ValueError("broken table of contents")
            method, crc, packed, raw, a, b, c, part, start = f[4], f[7], f[8], f[9], f[10], f[11], f[12], f[13], f[16]
            if 0xFFFFFFFF in (packed, raw, start):
                raise ValueError("zip64 entries are not supported")
            out[table[j + 46 : j + 46 + a].decode("utf-8")] = (method, crc, packed, raw, part, start)
            j += 46 + a + b + c
        return out

    def extract(self, entry, dest: Path) -> None:
        method, crc, packed, raw, part, start = entry
        head = b"".join(self.read(part, start, 30))
        if head[:4] != b"PK\x03\x04" or method not in (0, 8):
            raise ValueError(f"cannot read the entry of {dest.name}")
        skip = 30 + sum(struct.unpack("<2H", head[26:30]))
        inflate, check, tmp = zlib.decompressobj(-15) if method == 8 else None, 0, dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for block in self.read(part, start + skip, packed):
                block = inflate.decompress(block) if inflate else block
                check = zlib.crc32(block, check)
                f.write(block)
            if inflate:
                block = inflate.flush()
                check = zlib.crc32(block, check)
                f.write(block)
            size = f.tell()
        if check != crc or size != raw:
            raise ValueError(f"{dest.name}: CRC-32 or size is wrong")
        tmp.replace(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/measured"))
    ap.add_argument("--connections", type=int, default=2)
    ap.add_argument("--delete-archives", action="store_true", help="delete the four parts when all files are unpacked")
    args = ap.parse_args()

    folder, target = args.out / "tau_archive", args.out / "tau"
    if args.delete_archives and target.is_dir() and not folder.is_dir():
        return print("nothing to delete")
    for f in (folder, target):
        f.mkdir(parents=True, exist_ok=True)
    for name, (size, md5) in TEXTS.items():
        fetch(name, size, md5, target)
    with ThreadPoolExecutor(args.connections) as pool:
        parts = list(pool.map(lambda item: fetch(item[0], *item[1], folder), PARTS.items()))
    with SplitZip(parts) as archive:
        for name, entry in sorted(archive.entries().items()):
            short = name.rsplit("/", 1)[-1]
            if not WANTED.match(short):
                continue
            dest = target / short  # only the bare name: nothing in the archive decides where files go
            if not (dest.exists() and dest.stat().st_size == entry[3]):
                archive.extract(entry, dest)
            print(f"{dest}: {entry[3] / 1e6:.0f} MB", flush=True)
    if args.delete_archives:
        for p in parts:
            p.unlink()
        folder.rmdir()


if __name__ == "__main__":
    main()
