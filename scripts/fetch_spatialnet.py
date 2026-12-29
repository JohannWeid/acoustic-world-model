"""Download the authors' code of online SpatialNet (step 2.17), five Python files, 47 kB.

    python scripts/fetch_spatialnet.py --out data/spatialnet

Quan and Li 2024, "Multichannel Long-Term Streaming Neural Speech Enhancement for Static and Moving Speakers", https://arxiv.org/abs/2403.07675, MIT licence,
https://github.com/Audio-WestlakeU/NBSS. The address names a fixed version. GitHub names no SHA-256: these were recorded at the first download (29.12.2026), after the files had been read.
The files are not changed and stay out of the repository. `awm.spatialnet` uses them with one microphone.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_librispeech import download  # noqa: E402
from fetch_measured_rirs import sha256sum  # noqa: E402

ROOT = "https://raw.githubusercontent.com/Audio-WestlakeU/NBSS/cc42fc8ad2e6642c09b8f4169a85b4766dc22b7e/"
SOURCES = {
    "models/arch/OnlineSpatialNet.py": "9fbe358d7bdd5d21cd5b800e220b1d5cdcbb666b378bb42206d31f9367746a30",
    "models/arch/base/linear_group.py": "e6e0403b5dbdd787d511f0de9cef4335aa25ae46feee211554346c0a00cf2a43",
    "models/arch/base/non_linear.py": "a985a7f81c8ebfbbd408ea753d7e9b81324d523c01afa1faca4285049640e79d",
    "models/arch/base/norm.py": "4c42f48a6d34dc82f25462782ba57e84dddfbfebb56b940f73a28b5ec41055cc",
    "models/arch/base/retention.py": "92feb404a0ddb2f574f46ce73f0e873be80a1a75e7eeeb0cb26c9bb44e3468b2",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/spatialnet"))
    args = ap.parse_args()
    for name, expected in SOURCES.items():
        path = args.out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            download(ROOT + name, path)
        digest = sha256sum(path)
        print(f"{name}: {path.stat().st_size} bytes, SHA-256 {digest}")
        if digest != expected:
            sys.exit(f"SHA-256 mismatch for {path}, expected {expected}")


if __name__ == "__main__":
    main()
