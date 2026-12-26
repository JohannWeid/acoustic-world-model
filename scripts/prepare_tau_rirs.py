"""The paths of the TAU-SRIR DB at the height of the microphone, for a walking speaker (step 2.11), and the checks that decide which rooms count.

    python scripts/fetch_tau_srir.py --out data/measured
    python scripts/prepare_tau_rirs.py --out results/tau_rooms_2_11.json   # 1 min; needs h5py; writes data/measured/tau.npz

Used is the omnidirectional channel of the Ambisonics format, from 24 to 16 kHz, and in every room the measured height of 1.2 m above the floor
under the loudspeaker, as high as the microphone above its own floor. The places on the paths follow from the published radii and line ends: the
responses lie evenly spread over the angle seen from the microphone. Two checks of that: the published directions of arrival, which are rounded to 1 degree, and the
travel time of the direct sound, which the responses contain up to a constant.

The rules (PLAN.md, step 2.11) look at the impulse responses only: at most 10 cm between neighbours and at least 0.5 m to the microphone on a stretch of
2 m; decay time 0.2 to 0.9 s in 300 to 900 Hz, median over all responses of the room; correlation of neighbouring responses, median over
the paths of the room, at least 0.8 times that of a diffuse field without noise. The same correlation in 2 to 4 kHz is only reported.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.tau import MeasuredPath, decay_time, diffuse_correlation, direct_sound, neighbour_correlation, save_paths, stretches  # noqa: E402

FS, FS_IN, HEIGHT = 16000, 24000, 1.2
RT60, MAX_GAP, MIN_DISTANCE, CORRELATION = (0.2, 0.9), 0.1, 0.5, 0.8
HIGH = (2000.0, 4000.0)  # Hz


def geometry(info, k: int, n: int):
    """(places along the path in m, distances to the microphone in m, azimuths in degrees, closed) of the n responses on path k of a room."""
    if info.trajectoryType == "circular":
        r, angle = float(info.distances[k]), np.arange(n) * 2 * np.pi / n
        return r * angle, np.full(n, r), np.degrees(angle), True
    (x, y0, z), (x1, y1, _) = info.distances[:, :, k]  # z: height of the floor there against that under the microphone
    if x != x1:
        raise ValueError("the line is not parallel to the y axis")
    angle = np.unwrap([np.arctan2(y0, x), np.arctan2(y1, x)])
    angle = np.linspace(*angle, n)
    y = x * np.tan(angle)
    return np.abs(y - y[0]), np.sqrt(x**2 + y**2 + z**2), np.degrees(angle), False


def main():
    import h5py  # only needed here

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/measured/tau"))
    ap.add_argument("--npz", type=Path, default=Path("data/measured/tau.npz"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    read = lambda name: np.atleast_1d(loadmat(args.data / f"{name}.mat", squeeze_me=True, struct_as_record=False)[name])
    infos, directions = read("measinfo"), read("rirdata")[0].room
    paths, table, rooms = [], [], []
    for info, found in zip(infos, directions):
        if info.room != found.name:
            raise ValueError("the two information files list the rooms in different orders")
        file, = args.data.glob(f"rirs_??_{info.room}.mat")
        h_index, decay, mine = int(np.argmin(np.abs(info.heights - HEIGHT))), [], []
        with h5py.File(file) as f:
            refs = f["rirs"]["foa"]  # (heights, paths) of references to (responses, channels, samples)
            for k in range(refs.shape[1]):
                h = resample_poly(f[refs[h_index, k]][:, 0, :], FS // 8000, FS_IN // 8000, axis=1).astype(np.float32)
                places, distance, azimuth, closed = geometry(info, k, len(h))
                direct, late = direct_sound(h, distance, FS)
                path = MeasuredPath(info.room, str(info.trajectories[k]), places, distance, h, direct, closed, FS)
                seen = found.rirs[k, h_index].doa_xyz
                off = (np.degrees(np.arctan2(seen[:, 1], seen[:, 0])) - azimuth + 180) % 360 - 180
                gap, times = np.diff(places), [decay_time(x, FS) for x in h]
                near = gap <= MAX_GAP
                measured, ideal = np.mean(neighbour_correlation(h, FS, direct)[near]), np.mean(diffuse_correlation(gap[near]))
                high = [float(np.mean(neighbour_correlation(h, FS, direct, HIGH)[near])), float(np.mean(diffuse_correlation(gap[near], HIGH)))]
                decay += times
                mine.append(measured / ideal)
                paths.append(path)
                table.append({"room": info.room, "path": path.name, "kind": info.trajectoryType, "height": float(info.heights[h_index]), "responses": len(h),
                              "distance": [float(distance.min()), float(distance.max())], "length": float(places[-1]), "gap": [float(np.median(gap)), float(gap.max())],
                              "stretches": len(stretches(path, max_gap=MAX_GAP, min_distance=MIN_DISTANCE)), "decay_time": float(np.nanmedian(times)),
                              "decay_time_unknown": int(np.isnan(times).sum()), "correlation": float(measured), "of_diffuse_field": float(measured / ideal), "correlation_2_to_4_khz": high[0], "diffuse_2_to_4_khz": high[1],
                              "largest_peak_off_ms": [float(1e3 * np.median(np.abs(late)) / FS), float(1e3 * np.max(np.abs(late)) / FS)],
                              "reflection_stronger": int(np.sum(np.abs(late) > FS / 1000)),
                              "direction_off_deg": [float(np.median(off)), float(np.max(np.abs(off)))]})
                t = table[-1]
                print(f"{info.room} {path.name}: {t['responses']} responses, {distance.min():.1f} to {distance.max():.1f} m, every {100 * t['gap'][0]:.1f} (at most {100 * t['gap'][1]:.1f}) cm, "
                      f"{t['stretches']} stretches, {t['decay_time']:.2f} s ({t['decay_time_unknown']} unknown), correlation {measured:.3f}, {t['of_diffuse_field']:.2f} of a diffuse field, {high[0]:.2f} at 2 to 4 kHz (diffuse: {high[1]:.2f}), "
                      f"largest peak {t['largest_peak_off_ms'][0]:.2f} ms from the direct sound expected by the distance ({t['reflection_stronger']} more than 1 ms), direction off by {t['direction_off_deg'][0]:+.1f}, at most {t['direction_off_deg'][1]:.0f} deg", flush=True)
        usable = [t["stretches"] > 0 for t in table[-len(mine):]]
        row = {"room": info.room, "decay_time": float(np.nanmedian(decay)), "of_diffuse_field": float(np.median(mine)), "usable_paths": int(np.sum(usable))}
        row["reasons"] = [reason for reason, bad in (("no stretch of 2 m", not any(usable)), ("decay time", not RT60[0] <= row["decay_time"] <= RT60[1]),
                                                     ("noise", row["of_diffuse_field"] < CORRELATION)) if bad]
        rooms.append(row)
        print(f"-> {info.room}: {row['decay_time']:.2f} s, {row['of_diffuse_field']:.2f} of a diffuse field, {row['usable_paths']} usable paths: "
              + (f"left out ({', '.join(row['reasons'])})" if row["reasons"] else "counts"), flush=True)
    kept = [r["room"] for r in rooms if not r["reasons"]]
    save_paths(args.npz, paths, usable=np.array([t["stretches"] > 0 for t in table]), rooms_kept=np.array(kept))
    args.out.write_text(json.dumps({"rules": {"decay_time": RT60, "max_gap": MAX_GAP, "min_distance": MIN_DISTANCE, "of_diffuse_field": CORRELATION},
                                    "rooms": rooms, "paths": table}, indent=1), encoding="utf-8")
    print(f"{len(kept)} rooms count: {', '.join(kept)}\nwrote {args.npz} and {args.out}")


if __name__ == "__main__":
    main()
