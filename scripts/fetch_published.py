"""Download the published networks of step 2.16, 17 MB, and the authors' example recordings.

    python scripts/fetch_published.py --out data/published

- DPDFNet-8 (Ceva, Apache 2.0), https://huggingface.co/Ceva-IP/DPDFNet. The SHA-256 is the one the server names for the file.
- UL-UNAS and GTCRN (Xiaobin Rong, MIT), https://github.com/Xiaobin-Rong/ul-unas and https://github.com/Xiaobin-Rong/gtcrn, each with a noisy recording and
  the network's output for it. GitHub names no SHA-256: these were recorded at the first download (29.12.2026).

Every address names a fixed version. The files stay out of the repository. To run them: pip install -e ".[published]" (ONNX Runtime).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_librispeech import download  # noqa: E402
from fetch_measured_rirs import sha256sum  # noqa: E402

ULUNAS = "https://raw.githubusercontent.com/Xiaobin-Rong/ul-unas/00f7c700da43d38347f30a6ccebd86fcbc798e07/"
GTCRN = "https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73/"
SOURCES = {
    "dpdfnet8.onnx": ("https://huggingface.co/Ceva-IP/DPDFNet/resolve/dd6818d00f50c836fed43a6243ebe49116de5964/onnx/dpdfnet8.onnx",
                      "899d4f23f3ff86edbffa8c537e4bcbdc49da1b4e84e0ef390611e0604a3b26cb"),
    "ulunas_stream_simple.onnx": (ULUNAS + "ulunas_onnx/onnx_models/ulunas_stream_simple.onnx", "f2e804d54d6a88f4f82f44d86c9f1cf646db2509bfca935cfbfc5fcd8cbfac3b"),
    "ulunas_noisy.wav": (ULUNAS + "audio/noisy/0174.wav", "7ca4fd68a473a880b53eb6404f274e6bf125b268fc88b1d4348caaec19a91add"),
    "ulunas_enhanced.wav": (ULUNAS + "audio/enhanced/0174.wav", "e760f287ee55e2b370bbf5277b36e552e00965b64420c2a8734789881732d44a"),
    "gtcrn_simple.onnx": (GTCRN + "stream/onnx_models/gtcrn_simple.onnx", "b4718df6228e7bdf1a8a435cf98f838636eb2fd331acabf86ba87c5192ebcb87"),
    "gtcrn_noisy.wav": (GTCRN + "stream/test_wavs/mix.wav", "8d47e1d03eeb457c2549be79c8ec33a349ccd79f21c3add05f946f8f760c5a99"),
    "gtcrn_enhanced.wav": (GTCRN + "stream/test_wavs/enh.wav", "7bd0ab23386ac2c075b579bcbee2dc0e3a72238d65cdbd0e508fdefeb2df37f4"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/published"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in SOURCES.items():
        path = args.out / name
        if not path.exists():
            download(url, path)
        digest = sha256sum(path)
        print(f"{name}: {path.stat().st_size / 1e6:.2f} MB, SHA-256 {digest}")
        if expected is not None and digest != expected:
            sys.exit(f"SHA-256 mismatch for {path}, expected {expected}")


if __name__ == "__main__":
    main()
