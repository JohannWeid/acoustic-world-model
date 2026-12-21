"""Build the fast solver kernels (milestone 5) with CMake and copy the modules into src/awm/.

    python scripts/build_kernels.py              # C++ with OpenMP (MSVC on Windows, gcc or clang elsewhere)
    python scripts/build_kernels.py --cuda       # also the CUDA kernels (needs nvcc and a GPU, e.g. Colab)
    python scripts/build_kernels.py --no-native  # portable build, without AVX2 / -march=native (CI)

Needs `pip install -e ".[kernels]"` (CMake and pybind11 from pip) and a C++ compiler. The modules are
build products and are not tracked by git.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("_fdtd_cpu", "_fdtd_cuda")


def cmake_executable() -> str:
    try:
        import cmake  # the pip package

        exe = Path(cmake.CMAKE_BIN_DIR) / ("cmake.exe" if sys.platform == "win32" else "cmake")
        if exe.exists():
            return str(exe)
    except ImportError:
        pass
    exe = shutil.which("cmake")
    if exe is None:
        sys.exit("CMake not found: pip install -e \".[kernels]\"")
    return exe


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cuda", action="store_true", help="build the CUDA kernels too")
    ap.add_argument("--no-native", action="store_true", help="do not optimise for this CPU")
    ap.add_argument("--build-dir", type=Path, default=ROOT / "build" / "kernels")
    ap.add_argument("--clean", action="store_true", help="remove the build directory first")
    args = ap.parse_args()

    import pybind11

    if args.clean and args.build_dir.exists():
        shutil.rmtree(args.build_dir)
    cmake = cmake_executable()
    run([cmake, "-S", str(ROOT / "kernels"), "-B", str(args.build_dir),
         f"-DPython_EXECUTABLE={sys.executable}", f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
         f"-DAWM_CUDA={'ON' if args.cuda else 'OFF'}", f"-DAWM_NATIVE={'OFF' if args.no_native else 'ON'}"])
    run([cmake, "--build", str(args.build_dir), "--config", "Release", "--parallel"])

    dest = ROOT / "src" / "awm"
    copied = []
    for name in MODULES:
        if name == "_fdtd_cuda" and not args.cuda:
            continue
        found = sorted(p for p in args.build_dir.rglob(f"{name}*") if p.suffix in (".pyd", ".so"))
        if not found:
            sys.exit(f"{name} was not built")
        newest = max(found, key=lambda p: p.stat().st_mtime)
        target = dest / newest.name
        shutil.copy2(newest, target)
        copied.append(target)
    for t in copied:
        print(f"wrote {t.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
