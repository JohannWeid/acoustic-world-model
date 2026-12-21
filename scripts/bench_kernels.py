"""Speed of the solver implementations against grid size (milestone 5.3).

    python scripts/bench_kernels.py --device cpu --spec-peak-gbs 25.6 --spec-note "..." --out results/bench_5_cpu.json
    python scripts/bench_kernels.py --device cuda --out results/bench_5_gpu.json     # on a GPU, e.g. Colab
    python scripts/bench_kernels.py --replot results/bench_5_cpu.json results/bench_5_gpu.json --figure results/bench_5.svg

Every implementation runs the plain scheme (uniform damping, pressure-release walls, no obstacles) on
square grids; "C++ general" runs the general kernel (damping map, air mask) on the same grids. A time is
the best of `--repeats` runs of enough steps to take about `--target` seconds.

Effective bandwidth counts the least memory traffic a step needs: read p[n] and p[n-1] and write p[n+1],
12 bytes per cell in float32 (24 in float64; 17 for the general kernel, which also reads the damping map
and the air mask). An implementation that moves more data than that, or computes too slowly to keep the
memory busy, shows a lower effective bandwidth. The attainable bandwidth is measured with an in-place
triad (x += k y), which has the same three streams; the spec peak comes from the memory's data rate.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awm import fdtd, kernels  # noqa: E402

LAM2 = 0.5
S = 1e-5  # weak damping: with s = 1e-3 the field of a small grid decayed into float32 denormals (below 1e-38)
          # within the 10^5 steps of a timing, and denormal arithmetic made the kernel many times slower
BYTES = {"float32": 12, "float64": 24, "general": 17}


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
            if out:
                return out.splitlines()[0].strip()
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def no_power_throttling() -> bool:
    """Windows 11 may run a process without a foreground window in its efficiency mode (EcoQoS: low clock,
    E-cores), which made timings several times slower and erratic on the laptop. Opt this process out;
    no system setting changes. Returns whether it worked (False elsewhere)."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = State(1, 0x1, 0)  # PROCESS_POWER_THROTTLING_EXECUTION_SPEED controlled, and off
    return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))


def cpu_last_level_cache() -> int | None:
    """Size of the CPU's last-level cache in bytes (L3), from the OS."""
    if sys.platform == "win32":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).L3CacheSize"],
                                 capture_output=True, text=True, timeout=30).stdout.split()
            return int(out[0]) * 1024 if out else None
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
    try:
        size = Path("/sys/devices/system/cpu/cpu0/cache/index3/size").read_text().strip()
        return int(size.rstrip("K")) * 1024 if size.endswith("K") else int(size)
    except (OSError, ValueError):
        return None


def start_field(n: int, dtype) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    p = (rng.uniform(-1.0, 1.0, (n, n))).astype(dtype)
    p[0, :] = p[-1, :] = p[:, 0] = p[:, -1] = 0
    return p, p.copy()


def numpy_steps(p, q, n_steps):
    """The solver's own loop (awm.fdtd.simulate without obstacles), float64."""
    inv = 1.0 / (1.0 + S)
    for _ in range(n_steps):
        lap = np.zeros_like(p)
        lap[1:-1, 1:-1] = p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4.0 * p[1:-1, 1:-1]
        p_next = (2.0 * p - (1.0 - S) * q + LAM2 * lap) * inv
        p_next[0, :] = p_next[-1, :] = p_next[:, 0] = p_next[:, -1] = 0.0
        q, p = p, p_next
    return p, q


def torch_steps(p, q, n_steps):
    """The same loop in PyTorch, float32, on the tensors' device."""
    import torch

    inv = 1.0 / (1.0 + S)
    with torch.no_grad():
        for _ in range(n_steps):
            lap = torch.zeros_like(p)
            lap[1:-1, 1:-1] = p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4.0 * p[1:-1, 1:-1]
            p_next = (2.0 * p - (1.0 - S) * q + LAM2 * lap) * inv
            p_next[0, :] = 0.0
            p_next[-1, :] = 0.0
            p_next[:, 0] = 0.0
            p_next[:, -1] = 0.0
            q, p = p, p_next
    return p, q


def best_seconds_per_step(fn, target: float, repeats: int, sync=lambda: None) -> tuple[float, int]:
    """fn(n) runs n steps. Calibrate n so that a run takes about `target` seconds, then the best of `repeats`."""
    fn(1)  # the first call may include one-off set-up (CUDA initialisation), which would spoil the calibration
    n = 1
    while True:
        sync()
        t0 = time.perf_counter()
        fn(n)
        sync()
        dt = time.perf_counter() - t0
        if dt > 0.05 or n >= 100_000:
            break
        n *= 4
    n = int(min(100_000, max(3, n * target / max(dt, 1e-9))))
    best = np.inf
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        fn(n)
        sync()
        best = min(best, time.perf_counter() - t0)
    return best / n, n


def measure_cpu(sizes, threads, target, repeats, numpy_max, skip_torch):
    rows = []
    mod = kernels.module("cpu")
    nt = threads or mod.info()["max_threads"]

    def add(impl, size, sec, n, bytes_per_cell):
        cells = size * size
        rows.append({"impl": impl, "size": size, "seconds_per_step": sec, "steps_timed": n,
                     "cells_per_second": cells / sec, "effective_gbs": bytes_per_cell * cells / sec / 1e9})
        print(f"  {impl:34s} {size:5d}^2  {sec * 1e3:10.4f} ms/step  {bytes_per_cell * cells / sec / 1e9:7.2f} GB/s",
              flush=True)

    torch = None
    if not skip_torch:
        import torch

        torch.set_num_threads(nt)
    wp, wq = start_field(1024, np.float32)  # warm up: clock speed and the OpenMP thread pool
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 2.0:
        kernels.run(wp, wq, 20, S, LAM2, threads=nt)
    for size in sizes:
        p, q = start_field(size, np.float32)
        for t, name in ((1, "C++ (OpenMP, 1 thread)"), (nt, f"C++ (OpenMP, {nt} threads)")):
            sec, n = best_seconds_per_step(lambda k, t=t: kernels.run(p, q, k, S, LAM2, threads=t), target, repeats)
            add(name, size, sec, n, BYTES["float32"])
        s_map = np.full((size, size), S, np.float32)
        air = np.ones((size, size), np.uint8)
        sec, n = best_seconds_per_step(lambda k: kernels.run(p, q, k, s_map, LAM2, air, threads=nt), target, repeats)
        add(f"C++ general ({nt} threads)", size, sec, n, BYTES["general"])
        if torch is not None:
            tp, tq = (torch.from_numpy(x.copy()) for x in start_field(size, np.float32))
            sec, n = best_seconds_per_step(lambda k: torch_steps(tp, tq, k), target, repeats)
            add(f"PyTorch CPU ({nt} threads)", size, sec, n, BYTES["float32"])
        if size <= numpy_max:
            np_p, np_q = start_field(size, np.float64)
            sec, n = best_seconds_per_step(lambda k: numpy_steps(np_p, np_q, k), target, repeats)
            add("numpy (float64)", size, sec, n, BYTES["float64"])
    triad = {f"triad, {t} thread{'s' if t > 1 else ''}": max(mod.triad(1 << 25, 5, t) for _ in range(2))
             for t in sorted({1, nt})}
    env = {"cpu": cpu_name(), "kernels": mod.info(), "threads": nt, "cache_bytes": cpu_last_level_cache(),
           "cache_name": "L3"}
    if torch is not None:
        env["torch"] = torch.__version__
    return rows, triad, env


def accuracy(device: str, kernel: str = "tiled") -> float:
    """Relative error of the receiver traces against the numpy solver (float64): the pressure-release room of
    scripts/check_kernels.py, 3000 steps. Goes into the GPU result file, so that it shows what was timed."""
    room = fdtd.Room(width=1.2, height=0.9, rt60=0.3)
    source, receivers, n = (0.3, 0.3), [(0.9, 0.6), (0.5, 0.7)], 3000
    ref = fdtd.simulate(room, source, receivers, n)
    got = kernels.simulate(room, source, receivers, n, device=device, kernel=kernel)
    return float(np.linalg.norm(got - ref) / np.linalg.norm(ref))


def measure_cuda(sizes, target, repeats, numpy_max, skip_torch):
    rows = []
    mod = kernels.module("cuda")

    def add(impl, size, sec, n, bytes_per_cell):
        cells = size * size
        rows.append({"impl": impl, "size": size, "seconds_per_step": sec, "steps_timed": n,
                     "cells_per_second": cells / sec, "effective_gbs": bytes_per_cell * cells / sec / 1e9})
        print(f"  {impl:34s} {size:5d}^2  {sec * 1e3:10.4f} ms/step  {bytes_per_cell * cells / sec / 1e9:7.2f} GB/s",
              flush=True)

    torch = None
    if not skip_torch:
        import torch
    for size in sizes:
        for kernel in kernels.CUDA_KERNELS:
            # bench_step times on the device; calibrate the step count from a short run
            ms = mod.bench_step(size, size, 10, kernel)
            n = int(min(100_000, max(10, target / (ms * 1e-3))))
            sec = min(mod.bench_step(size, size, n, kernel) for _ in range(repeats)) * 1e-3
            add(f"CUDA {kernel}", size, sec, n, BYTES["float32"])
        if torch is not None:
            tp, tq = (torch.from_numpy(x.copy()).cuda() for x in start_field(size, np.float32))
            sec, n = best_seconds_per_step(lambda k: torch_steps(tp, tq, k), target, repeats, torch.cuda.synchronize)
            add("PyTorch CUDA", size, sec, n, BYTES["float32"])
        if size <= numpy_max:
            np_p, np_q = start_field(size, np.float64)
            sec, n = best_seconds_per_step(lambda k: numpy_steps(np_p, np_q, k), target, repeats)
            add("numpy (float64, host CPU)", size, sec, n, BYTES["float64"])
    dev = mod.device()
    triad = {"triad": mod.triad(1 << 26, 20)}
    env = {"gpu": dev["name"], "cuda_runtime": dev["cuda_runtime"], "host_cpu": cpu_name(),
           "cache_bytes": dev["l2_cache_bytes"], "cache_name": "L2",
           "error_against_numpy": {k: accuracy("cuda", k) for k in kernels.CUDA_KERNELS}}
    print("relative error against the numpy solver:", env["error_against_numpy"])
    if torch is not None:
        env["torch"] = torch.__version__
    return rows, triad, env, dev["spec_peak_gbs"]


# --- figure -----------------------------------------------------------------------------------------------

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
COLORS = {  # fixed per implementation, the same in both panels; first match wins
    "numpy": INK2, "PyTorch": "#f47230", "C++ (OpenMP, 1 thread)": "#00b894", "C++ (OpenMP": "#257de0",
    "C++ general": "#6a4ce2", "CUDA naive": "#f2a600", "CUDA tiled": "#008a17",
}


def color_of(impl: str) -> str:
    for key, col in COLORS.items():
        if impl.startswith(key):
            return col
    return INK


def plot(results: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 4.2), squeeze=False)
    for ax, res in zip(axes[0], results):
        impls = list(dict.fromkeys(r["impl"] for r in res["rows"]))
        ends = []
        for impl in impls:
            rr = sorted((r for r in res["rows"] if r["impl"] == impl), key=lambda r: r["size"])
            x = [r["size"] for r in rr]
            y = [r["effective_gbs"] for r in rr]
            ax.plot(x, y, "-o", color=color_of(impl), lw=2, ms=4, mec="white", mew=1, zorder=3)
            ends.append([x[-1], y[-1], impl])
        ends.sort(key=lambda e: e[1])  # spread the end labels so they do not overlap (log axis)
        values = [r["effective_gbs"] for r in res["rows"]]
        gap = (5 * max(values) / min(values)) ** 0.047  # one line of text as a factor on this panel's axis
        for k in range(1, len(ends)):
            ends[k][1] = max(ends[k][1], ends[k - 1][1] * gap)
        for x, y, impl in ends:
            ax.text(x * 1.12, y, impl, color=INK, fontsize=8, va="center",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3})
        sizes = sorted({r["size"] for r in res["rows"]})
        key, val = max(res["attainable_gbs"].items(), key=lambda kv: kv[1])
        ax.axhline(val, color=INK2, lw=1, ls="--", zorder=1, label=f"memory, triad: {val:.0f} GB/s")
        if res.get("spec_peak_gbs"):
            v = res["spec_peak_gbs"]
            ax.axhline(v, color=INK2, lw=1, ls=":", zorder=1, label=f"memory, spec peak: {v:.0f} GB/s")
        cache = res["env"].get("cache_bytes")
        if cache:  # two float32 grids of this side fill the cache
            side = (cache / 8) ** 0.5
            ax.axvline(side, color=INK2, lw=1, ls=(0, (1, 3)), zorder=1)
            ax.annotate(f"two grids\n> {res['env']['cache_name']} cache\n({cache / 2**20:.0f} MB)", (side, 1),
                        xycoords=("data", "axes fraction"), xytext=(4, -4), textcoords="offset points",
                        fontsize=8, color=INK2, va="top")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_ylim(top=5 * max(r["effective_gbs"] for r in res["rows"]))  # room for the cache label
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8, labelcolor=INK2)
        ax.set_xticks(sizes, [str(s) for s in sizes])
        ax.set_xlim(sizes[0] / 1.3, sizes[-1] * 9)
        ax.set_xlabel("grid side (cells); the grid is side x side")
        ax.set_ylabel("effective bandwidth (GB/s)")
        title = res["env"].get("gpu") or res["env"].get("cpu", "")
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(True, which="major", color=GRID, lw=0.8)
        ax.minorticks_off()
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK2)
        ax.tick_params(colors=INK2)
    fig.tight_layout()
    fig.savefig(path)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=kernels.DEVICES, default="cpu")
    ap.add_argument("--sizes", type=int, nargs="+", default=None)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = all)")
    ap.add_argument("--target", type=float, default=0.3, help="seconds per timed run")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--numpy-max", type=int, default=4096, help="largest grid side for numpy")
    ap.add_argument("--skip-torch", action="store_true")
    ap.add_argument("--spec-peak-gbs", type=float, default=None, help="CPU memory spec peak (the GPU's is read)")
    ap.add_argument("--spec-note", default="", help="where the CPU spec peak comes from")
    ap.add_argument("--note", default="", help="conditions, e.g. 'laptop on mains power'")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--figure", type=Path)
    ap.add_argument("--replot", type=Path, nargs="+", help="draw the figure from result files only")
    args = ap.parse_args()

    if args.replot:
        plot([json.loads(p.read_text(encoding="utf-8")) for p in args.replot], args.figure)
        return
    throttling_off = no_power_throttling()
    t0 = time.time()
    if args.device == "cpu":
        sizes = args.sizes or [64, 128, 256, 512, 1024, 2048, 4096]
        rows, triad, env = measure_cpu(sizes, args.threads, args.target, args.repeats, args.numpy_max, args.skip_torch)
        spec = args.spec_peak_gbs
    else:
        sizes = args.sizes or [64, 128, 256, 512, 1024, 2048, 4096, 8192]
        rows, triad, env, spec = measure_cuda(sizes, args.target, args.repeats, args.numpy_max, args.skip_torch)
    env.update({"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
                "note": args.note, "seconds": round(time.time() - t0, 1),
                "windows_power_throttling_off": throttling_off})
    print("attainable:", {k: round(v, 1) for k, v in triad.items()}, "spec peak:", spec)
    res = {"device": args.device, "env": env, "bytes_per_cell": BYTES, "attainable_gbs": triad,
           "spec_peak_gbs": spec, "spec_note": args.spec_note if args.device == "cpu" else
           "2 x memory clock x bus width, from the CUDA device attributes", "rows": rows}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"wrote {args.out}")
    if args.figure:
        plot([res], args.figure)


if __name__ == "__main__":
    main()
