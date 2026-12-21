"""Download and unpack measured room impulse responses for the sim-to-real check (step 2.4).

    python scripts/fetch_measured_rirs.py --out data/measured

- AIR, Aachen Impulse Response Database v1.4 (Jeub, Schaefer and Vary 2009), RWTH Aachen IKS,
  https://www.iks.rwth-aachen.de/en/research/tools-downloads/databases/aachen-impulse-response-database
  MIT licence (the licence file is in the archive). 203 MB.
- MIT IR Survey (Traer and McDermott 2016), https://mcdermottlab.mit.edu/Reverb/IR_Survey.html
  271 impulse responses of everyday places, 1.5 m between loudspeaker and microphone. The authors' page
  states no licence; mirrors of the data list CC BY 4.0. 12 MB.

Neither source publishes a checksum. The SHA-256 values below were recorded at the first download
(December 2026); a mismatch means the file on the server changed or the download is broken.
Result: data/measured/air/..., data/measured/mit/... The archives are deleted after unpacking.
"""
import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_librispeech import download  # noqa: E402

SOURCES = {
    "air": (
        "https://www.iks.rwth-aachen.de/fileadmin/user_upload/downloads/forschung/tools-downloads/"
        "air_database_release_1_4.zip",
        "d2fd52767505c402e8aed9299dcd046493c8254cfab2f769fcf480dc7c616a5f",
    ),
    "mit": (
        "https://mcdermottlab.mit.edu/Reverb/IRMAudio/Audio.zip",
        "648e988c2b12b1df1d92abe78aff441d7cad65bee23dc91f6026d4506a389b70",
    ),
}


def sha256sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/measured"))
    ap.add_argument("--only", choices=sorted(SOURCES), nargs="*", default=sorted(SOURCES))
    ap.add_argument("--keep-archive", action="store_true")
    args = ap.parse_args()

    for name in args.only:
        url, expected = SOURCES[name]
        target = args.out / name
        if target.is_dir() and any(target.iterdir()):
            print(f"{target} exists, nothing to do")
            continue
        args.out.mkdir(parents=True, exist_ok=True)
        archive = args.out / f"{name}.zip"
        if not archive.exists():
            print(f"downloading {url}")
            download(url, archive)
        digest = sha256sum(archive)
        print(f"{archive}: SHA-256 {digest}")
        if expected is not None and digest != expected:
            sys.exit(f"SHA-256 mismatch for {archive}, expected {expected}")
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)  # zipfile drops absolute paths and ".." components
        if not args.keep_archive:
            archive.unlink()
        n = sum(1 for _ in target.rglob("*.wav")) + sum(1 for _ in target.rglob("*.mat"))
        print(f"{target}: {n} .wav and .mat files")


if __name__ == "__main__":
    main()
