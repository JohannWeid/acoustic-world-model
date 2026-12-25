"""Download and unpack a LibriSpeech subset (CC BY 4.0, https://www.openslr.org/12).

    python scripts/fetch_librispeech.py --subset dev-clean --out data

Result: data/LibriSpeech/<subset>/<speaker>/<chapter>/*.flac (16 kHz). The archive is checked
against the MD5 published by OpenSLR and deleted after unpacking unless --keep-archive is given.
"""
import argparse
import hashlib
import http.client
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://www.openslr.org/resources/12"
# From https://www.openslr.org/resources/12/md5sum.txt
MD5 = {
    "dev-clean": "42e2234ba48799c1f50f24a7926300a1",
    "test-clean": "32fa31d27d2e1cad72775fee3f4849a9",
    "train-clean-100": "2a93770f6d5c6c964bc36631d331a522",
}


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, retries: int = 5) -> None:
    """Download to `dest`. A dropped connection is resumed with an HTTP Range request. Some servers (Zenodo) do not
    say how long the file is; then it counts as complete when the server ends it, and only a checksum tells."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        have = tmp.stat().st_size if tmp.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                if have and r.status != 206:  # server ignored the range: start over
                    have = 0
                length = r.headers.get("Content-Length")
                total = have + int(length) if length else 0
                done, next_report = have, 0.0
                with open(tmp, "ab" if have else "wb") as f:
                    while block := r.read(1 << 20):
                        f.write(block)
                        done += len(block)
                        if total and done / total >= next_report:
                            print(f"{done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
                            next_report = done / total + 0.1
        except urllib.error.HTTPError as e:
            print(f"attempt {attempt}: {e}", flush=True)
            if e.code == 416:  # range past the end: the partial file is not a prefix, start over
                tmp.unlink()
            continue
        except (OSError, http.client.HTTPException) as e:
            print(f"attempt {attempt}: {e}", flush=True)
            continue
        if not total or tmp.stat().st_size == total:
            tmp.replace(dest)
            return
        print(f"attempt {attempt}: connection closed at {tmp.stat().st_size / 1e6:.0f} of {total / 1e6:.0f} MB", flush=True)
    sys.exit(f"download of {url} incomplete after {retries} attempts; run again to resume")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="dev-clean", choices=sorted(MD5))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--keep-archive", action="store_true")
    args = ap.parse_args()

    target = args.out / "LibriSpeech" / args.subset
    if target.is_dir() and any(target.iterdir()):
        print(f"{target} exists, nothing to do")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / f"{args.subset}.tar.gz"
    if archive.exists() and md5sum(archive) != MD5[args.subset]:
        archive.replace(archive.with_suffix(archive.suffix + ".part"))  # incomplete: resume it
    if not archive.exists():
        print(f"downloading {BASE_URL}/{archive.name}")
        download(f"{BASE_URL}/{archive.name}", archive)
    digest = md5sum(archive)
    if digest != MD5[args.subset]:
        sys.exit(f"MD5 mismatch for {archive}: {digest}, expected {MD5[args.subset]}")

    print(f"unpacking {archive}")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(args.out, filter="data")  # "data" refuses absolute paths and links out of the tree
    if not args.keep_archive:
        archive.unlink()
    n = sum(1 for _ in target.rglob("*.flac"))
    print(f"{target}: {n} utterances")
    if n == 0:
        shutil.rmtree(target, ignore_errors=True)
        sys.exit("no .flac files found after unpacking")


if __name__ == "__main__":
    main()
