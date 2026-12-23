# Milestone 5: fast kernels in C++ and CUDA

[Back to the README](../README.md). Commands run from the repository root; result files are in `results/`.

The solver's stencil in C++ with OpenMP and in CUDA, checked against the numpy solver and timed against numpy and
PyTorch. With it the test rooms of milestone 2 were simulated again at 48 kHz (5.4).

The C++ kernel (5.1), the CUDA kernels (5.2), the speed of both (5.3) and a 48 kHz run (5.4). The laptop has no NVIDIA
GPU, so the CUDA kernels are built, tested and timed on Google Colab with `notebooks/colab_cuda.ipynb`. They
were built and timed there on a Tesla T4. Their correctness tests were run in a later Colab session, also on a T4 and
with the same kernel source: naive and tiled stay within a relative error of 1e-5 of the C++ kernel over 2000 steps
with a source and receivers (`results/kernels_cuda_test.txt`, all 20 kernel tests passed). Step 5.4 uses the
C++ kernel for a 48 kHz run.

```bash
pip install -e ".[kernels]"       # CMake and pybind11; needs a C++ compiler (Windows: Visual Studio 2022 Build Tools)
python scripts/build_kernels.py   # writes the module into src/awm/ (a build product, not tracked)
python scripts/check_kernels.py --out results/kernels_accuracy_5_1.json   # 20 s, 20 runs per room
python scripts/bench_kernels.py --device cpu --spec-peak-gbs 25.6 --spec-note "one DDR4-3200 module on one channel (Win32_PhysicalMemory): 3200 MT/s x 8 bytes" --note "laptop on mains power; a browser was open" --out results/bench_5_cpu.json   # 1.5 min
python scripts/build_kernels.py --cuda   # on a machine with an NVIDIA GPU; the notebook runs this and the next line
python scripts/bench_kernels.py --device cuda --note "Google Colab" --out results/bench_5_gpu.json   # 1 min on a T4
python scripts/bench_kernels.py --replot results/bench_5_cpu.json results/bench_5_gpu.json --figure results/bench_5.svg
```

**The kernel** (`kernels/fdtd_cpu.cpp`, used through `src/awm/kernels.py`): float32, OpenMP threads over
the grid's rows, one parallel region for all steps, two buffers (p[n+1] overwrites p[n-1] cell by cell,
because the update of a cell reads p[n-1] only at that cell). A plain variant covers uniform damping,
pressure-release walls and no obstacles, the RIR solver of milestones 1 and 2; it reads p[n] and p[n-1]
and writes p[n+1], 12 bytes per cell at best. A general variant covers damping maps, obstacles and rigid
walls, the worlds of milestones 3 and 4. `awm.kernels.simulate` and `awm.kernels.impulse_responses` take
the arguments of the numpy functions of the same name. GitHub Actions builds the kernel with MSVC on
Windows and gcc on Linux and runs all tests on every push (`.github/workflows/tests.yml`).

**Accuracy.** The plan asked for results within 1e-5 relative of the numpy solver. Relative error of the
receiver traces against the numpy solver in float64 after 3000 steps, in a 1.2 m x 0.9 m room with RT60
0.3 s (`results/kernels_accuracy_5_1.json`). Each row is 20 runs with the RT60 changed by 1e-7 relative from
run to run: the same room, but different last bits in every coefficient. Median, with the range in
brackets:

| Room | C++ kernel | C++ kernel, without the room's mean pressure | numpy's own expression in float32 | First kernel form, in numpy float32 |
|---|---|---|---|---|
| pressure-release walls | 1.6e-6 (1.5 to 1.8e-6) | 1.7e-6 (1.5 to 1.9e-6) | 9.1e-6 | 9.8e-5 |
| rigid walls | 1.6e-5 (0.4 to 4.7e-5) | 1.7e-6 (1.6 to 1.8e-6) | 1.7e-5 | 1.0e-2 |
| rigid walls and obstacles | 2.3e-5 (0.4 to 7.2e-5) | 1.8e-6 (1.7 to 2.0e-6) | 1.5e-5 | 9.2e-3 |

- **Pressure-release walls**, the RIR solver of milestones 1 and 2: within 1e-5 in every run, about five
  times closer than the numpy solver's own expression run in float32.
- **Rigid walls**: the room's mean pressure is not damped. A uniform field has no Laplacian, and the
  damping acts only on its change from step to step, so rounding errors that shift the mean add up. How
  far they get depends on the last bits of the inputs: from 4e-6 to 7e-5 after 3000 steps. Without the
  mean the kernel stays within 2e-6 in every run, so the scatter is in the mean. The numpy expression in
  float32 lands at 1.5 to 1.7e-5 in every run; without the mean it is at about 1e-5, five times further
  off than the kernel.
  Acoustically the mean pressure of a closed room is a static offset, but the traces contain it.
- The first version computed p[n+1] = a p[n] - b p[n-1] + c L p[n] with a = 2/(1+s), b = (1-s)/(1+s) and
  c = lam^2/(1+s) rounded to float32 (last column). Rounded, a - b is not exactly 1, so every step scales
  a uniform field a little, and with rigid walls the error reached 1e-2. The kernel computes
  p + D - d D + c L p with D = p[n] - p[n-1] and the small d = 2s/(1+s), in which the damping is only a
  correction and a uniform field at rest stays exactly as it is.
- The tests check 1e-5 over 3000 steps with pressure-release walls, and with rigid walls 1e-5 for the
  traces minus the room's mean and 2e-4 for the traces as they are (the first form fails both).
- **Correction.** The first version of this section, and the tests with it, came from a single run per
  room. They put the kernel at 6.8e-6 with rigid walls and 1.5e-5 with obstacles and called it more
  accurate than numpy's expression in float32; the CI build on Linux (gcc) then measured
  1.3e-5 where Windows had 6.8e-6, and the test failed. The table above replaces those numbers. That
  version also said the general kernel needs its coefficients in double precision; that came from the
  same single runs and is withdrawn (it still computes them so).
- The result does not depend on the number of threads, bit for bit. Without damping the discrete energy
  stays constant to 1e-5 relative over 4000 steps.

**Speed on the laptop CPU**: an i7-1355U with 2 performance and 8 efficiency cores (12 threads) and a 12 MB
L3 cache, and one DDR4-3200 memory module on one channel, 25.6 GB/s by its data rate. Each point is the best
of 5 timed runs. The effective bandwidth counts the least traffic a step needs: 12 bytes per cell in
float32, 24 in float64, 17 for the general kernel, which also reads the damping map and the air mask.

![Effective bandwidth against grid size, on the laptop CPU and on a Tesla T4](../results/bench_5.svg)

Time per step (`results/bench_5_cpu.json`):

| Grid | numpy, float64 (the solver) | the same loop in PyTorch, float32, 12 threads | C++, 1 thread | C++, 12 threads | C++ general, 12 threads |
|---|---|---|---|---|---|
| 64 x 64 (the worlds of milestones 3 and 4) | 26.7 µs | 75.8 µs | **0.9 µs** | 3.4 µs | 3.9 µs |
| 512 x 512 | 7.8 ms | 0.41 ms | 0.047 ms | **0.016 ms** | 0.067 ms |
| 1024 x 1024 | 48 ms | 7.1 ms | 0.23 ms | **0.082 ms** | 0.28 ms |
| 4096 x 4096 | 751 ms | 306 ms | **17.4 ms** | 20.3 ms | 50.4 ms |

- **Speed-up**: the fastest C++ variant is 29 times faster than numpy at 64 x 64, 17 times at 128 x 128 (the
  smallest factor), 490 and 590 times at 512 and 1024, and 43 times at 4096. Against the PyTorch loop the
  factors are 81, 26, 87 and 18 at 64, 512, 1024 and 4096.
- **Cache, then memory.** While the two grids fit in the L3 cache (up to 1024 x 1024: 8 MB), 12 threads
  reach 150 to 200 GB/s effective at 512 and 1024, well above what the memory can deliver. Beyond it the single memory
  channel limits the kernel: one thread reaches 14 GB/s at 2048 x 2048, near the 16 GB/s of an in-place
  triad with the same three streams (the best this machine measured, 63 % of the module's 25.6 GB/s).
  More threads make it slower, 11 GB/s, as they do for the triad: they compete for one channel.
- **Small grids.** On 64 x 64 one thread is fastest; with 12 threads the two barriers per step cost more
  than the work. One step takes 0.9 µs against 26.7 µs for numpy, so the gap between the solver and the
  surrogates of milestone 3.3 grows by about that factor.
- numpy and PyTorch allocate new arrays for every step; they reach 0.4 to 8 GB/s effective, and the
  PyTorch threads do not help on this loop. Beyond the cache the general kernel is 1.6 to 2.5 times slower
  than the plain one with 12 threads: more traffic, and the double-precision coefficients.
- **Two traps.** Windows 11 ran the benchmark, a process without a window, in its efficiency mode (low
  clock, efficiency cores), which made the timings several times slower and erratic; the script now opts
  its own process out of it (no system setting changes). The timings of milestones 3.3 and 4 were taken
  without this, so their absolute values may be too slow; the solver and the networks compared there ran
  in the same processes. Second, with the damping of a real room the field of a small grid decayed into
  float32 denormal numbers (below 1e-38) within the 10^5 steps of one timing, and arithmetic on denormals
  made the kernel many times slower; the benchmark uses a weak damping (s = 1e-5). The RIRs of this
  project end about 80 dB below their peak, far above that range.

**Speed on a GPU**: a Tesla T4 on Google Colab, timed on the device with CUDA events, best of 5
(`results/bench_5_gpu.json`; right half of the figure). Both kernels start one launch per step and cover the
plain case. *Naive* reads the five values of p[n] from global memory; *tiled* first loads a block of 32 x 8
cells with its halo into shared memory.

| Grid | numpy, float64, Colab's CPU | the same loop in PyTorch on the T4 | CUDA naive | CUDA tiled |
|---|---|---|---|---|
| 64 x 64 | 53 µs | - | **3.1 µs** | 4.3 µs |
| 512 x 512 | 6.3 ms | 0.25 ms | **0.0065 ms** | 0.011 ms |
| 1024 x 1024 | 27 ms | 0.56 ms | **0.056 ms** | 0.076 ms |
| 4096 x 4096 | 591 ms | 8.6 ms | **0.80 ms** | 1.17 ms |
| 8192 x 8192 | - | 34 ms | **3.3 ms** | 4.8 ms |

- **Speed-up**: from 1024 x 1024 on, the naive kernel is 10 to 11 times faster than PyTorch on the same GPU
  and 480 to 740 times faster than numpy on Colab's CPU. Against the laptop's fastest C++ variant it is 1.5
  times faster at 1024 and 22 times at 4096, where the laptop is limited by its memory channel.
- **Small grids** belong on the CPU: up to 256 x 256 a step takes about 3 µs whatever its size, the cost of
  a launch. At 64 x 64 one laptop core is 3.4 times faster.
- **Bandwidth.** While two grids fit in the 4 MB L2 cache the kernel reaches 480 GB/s effective. From 2048
  on it holds 243 to 251 GB/s, 76 to 78 % of the 320 GB/s that memory clock and bus width allow. The triad
  reached only 212 GB/s, less than the stencil, so on this GPU it is not the upper bound it was meant to be;
  why was not looked into.
- **Tiling does not pay here**: 1.4 to 1.5 times slower than the naive kernel from 1024 on. At 78 % of the
  peak the naive kernel can move at most 15 bytes per cell against a minimum of 12, so the caches already
  catch nearly all repeated reads and there is little left for the tiles to save.
- PyTorch at 64 x 64 is left out of the table (0.42 ms in the file): the set-up of the first GPU call spoiled
  the calibration, and only 3 steps were timed. The script now makes a warm-up call first; it also writes
  the CUDA kernels' error against the numpy solver into the file. Both apply from the next run.

## 5.4 The solver at 48 kHz, valid up to 3.4 kHz

The 20 test rooms of milestone 2 again, with the solver at 48 kHz on a grid three times finer. Its valid
bandwidth is then 3394 Hz instead of 1131. Walls, sources and microphones sit on the same points as on the
16 kHz grid, so below 1.1 kHz every difference is the numerical error of the coarser grid. The RIRs are
resampled to 16 kHz.

```bash
python scripts/generate_rirs.py --oversample 3 --engine cpu --only-split test --out data/rirs_48k.npz   # 21 s
python scripts/eval_dereverb.py --split test --n-items 300 --full-band --band-edges 1131.37 3394.11 --model runs/crn_2_3.pt --engine numpy --jobs 4 --rirs data/rirs_48k.npz --out results/dereverb_5_4_48k.json   # 3 min
python scripts/eval_dereverb.py --split test --n-items 300 --full-band --band-edges 1131.37 3394.11 --model runs/crn_2_3.pt --engine numpy --jobs 4 --rirs data/rirs.npz --out results/dereverb_5_4_16k.json   # 3 min
python scripts/compare_bandwidth.py --out results/bandwidth_5_4.json   # 2.5 min
```

**Cost** (laptop on mains power, mean of 4 test rooms, 1.2 s RIRs, 4 microphones from one run):

| Solver | Cell updates per room | Time per room |
|---|---|---|
| numpy, 16 kHz | 4.6e8 | 1.98 s |
| C++, 16 kHz | 4.6e8 | 0.10 s |
| C++, 48 kHz | 1.23e10 | 0.86 s |

The 48 kHz run is 27 times the work and still takes less than half the time of the numpy solver at 16 kHz. Its
float32 error against numpy is 5.8e-6 over the first 100 ms of the smallest room.

**How good was the 16 kHz solver below 1.1 kHz?** Against the 48 kHz solver, 80 RIRs:

| Band | Waveform error, first 50 ms | Waveform error, 1.2 s | Level |
|---|---|---|---|
| 100 to 300 Hz | 4.5 % | 4.3 % | +0.02 dB |
| 300 to 500 Hz | 8.2 % | 9.0 % | +0.05 dB |
| 500 to 700 Hz | 13 % | 20 % | +0.06 dB |
| 700 to 900 Hz | 22 % | 43 % | +0.19 dB |
| 900 to 1100 Hz | 41 % | 66 % | +0.23 dB |

(Median relative L2 error; mean level difference.) Levels, decay times (1.008 and 1.004 times the target on
average) and C50 (0.13 ± 0.15 dB apart, standard deviation) agree. The waveform does not, near the limit: the
grid delays high frequencies, and the delay grows with the path. The rule of ten points per wavelength
therefore holds for the statistics of a room up to 1.1 kHz, but for the waveform only up to a few hundred hertz.

**How good was the synthetic band of the hybrid RIRs?** Step 2.3 put a direct impulse and decaying noise above
1131 Hz. In 1.2 to 3.3 kHz, relative to the band below the crossover, that is 5.0 dB louder than the solver in
the late part and 6.3 dB louder in the direct sound. A point impulse in 2D has an energy spectrum that falls as
1/f, which alone predicts 4.8 dB; the hybrid continues it flat, as a point source in 3D would. C50 in that band is
0.5 dB too high. The solver's decay time there is right (1.009 times the target at 1.5 to 3 kHz).

**Does it change the dereverberation results?** Same 300 items, WPE settings and model (`crn_2_3`, trained on the
16 kHz hybrid RIRs and not retrained). SI-SDR gain in dB, ± as in 2.1; above 3.4 kHz both sets are synthetic:

| RIRs, band | WPE | Mask CRN | CRN minus WPE, paired |
|---|---|---|---|
| 16 kHz hybrid (2.3), full band | +2.46 ± 0.50 | +2.08 ± 0.44 | -0.38 ± 0.32 |
| 48 kHz hybrid, full band | +2.49 ± 0.52 | +2.03 ± 0.44 | -0.46 ± 0.33 |
| 16 kHz hybrid, 1.1 to 3.4 kHz (synthetic) | +2.01 ± 0.29 | +2.68 ± 0.55 | +0.67 ± 0.81 |
| 48 kHz hybrid, 1.1 to 3.4 kHz (solver) | +2.24 ± 0.23 | +2.82 ± 0.47 | +0.59 ± 0.67 |

- **No.** WPE stays ahead over the full band, and standard STOI is again the same for both (0.926).
- Step 2.3 suspected that the model leads above 1.1 kHz because that band is only decaying noise. Between 1.1 and
  3.4 kHz it now has discrete reflections from the solver, and the lead is about the same (though not
  distinguishable from zero in either set). The missing reflections do not explain it, nor why the
  lead turns into a deficit on measured rooms (2.4).

**A flaw in milestone 2, found on the way.** Checked against the distance from source to microphone, the
largest early peak, which milestone 2 took for the direct sound, was a later reflection in 21 of the 80 test
RIRs at 16 kHz and in 10 of 80 at 48 kHz. It is fixed (see [corrections](1-solver.md#corrections)), and the numbers above are measured after the
fix, with the retrained model; only the times per room are from before, since the fix does not touch the solver.
