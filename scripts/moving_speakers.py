"""Step 2.18: does online SpatialNet, the stronger network of step 2.17, lead over the filters while the speaker keeps moving?

    python scripts/moving_speakers.py --pack --jobs 4                                                              # on the laptop: the inputs for the GPU, awm_moving_inputs.zip
    python scripts/moving_speakers.py --enhance --seeds 1 2 3 4 --device cuda --keep DIR                           # on the GPU (notebooks/colab_moving.ipynb), 1.6 h on an L4
    python scripts/moving_speakers.py --again --out results/moving_2_18_again.json                                 # on the laptop: a few outputs computed again on its CPU
    python scripts/moving_speakers.py --guide --jobs 5 --out results/moving_2_18_guide.json                        # what the finished output costs a guided filter, 30 min
    python scripts/moving_speakers.py --tune --jobs 5 --out results/moving_2_18_settings.json
    python scripts/moving_speakers.py --test realman --jobs 5 --out results/moving_2_18_realman.json               # also tau
    python scripts/moving_speakers.py --summarise --out results/moving_2_18.json --figure results/moving_2_18.svg

The rules are in PLAN.md, step 2.18. Nothing is trained: the networks are the four trainings of step 2.17. The recordings are those of step 2.14, real ones (RealMAN) and speech through the measured impulse
responses of TAU-SRIR, and for the settings of the filters the 40 validation recordings of step 2.10. SpatialNet is too slow for the laptop, so --pack writes all inputs into one FLAC file for each set (16 bit, one
scale for each recording), --enhance reads them on the GPU and writes its outputs in the same form, and every score is computed from those here, against targets that never leave the laptop.

--tune sets the two filters guided by SpatialNet for each speed, guided by the first training: constant forgetting with the grid of step 2.13 and the Kalman filter with that of step 2.14, each extended once where the
best lies at an end. The guide is the finished output: the ratio of its spectrum to that of the input, a mask. The overlapping frames of the output fill the gaps that a network leaves, so such a guide is blurred. As the
last setting an exponent sharpens that ratio again. --guide measures with our network, whose mask is known, what a filter loses by the finished output at every exponent; what is left of the loss at the chosen
exponent is taken off the lead of SpatialNet over that filter. --test scores the four trainings and these two filters with the settings of the matching speed. Our network and the four other filters have their scores from the steps 2.13 and 2.14;
--summarise puts all of them together, after checking that the inputs score as they did there. Finished recordings are kept in <out>.partial, and the same command goes on from there.
"""
import argparse
import functools
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_recordings as rr  # noqa: E402
import stronger_network as sn  # noqa: E402
import time_course as tc  # noqa: E402
import tracking_filters as tf  # noqa: E402
import walking_speaker as ws  # noqa: E402
from awm.audio import si_sdr_windows  # noqa: E402
from awm.crn_numpy import enhance_numpy  # noqa: E402
from awm.process import no_power_throttling  # noqa: E402
from awm.reference import early_target  # noqa: E402

FS, SECONDS, RESULTS = ws.FS, ws.SECONDS, Path("results")
VALIDATION, REAL, MEASURED = "val_walk", "realman", "tau"
SETS = {VALIDATION: 40, REAL: 391, MEASURED: 140}  # items; one of the first and of the last is four recordings, one for each of ws.SPEEDS
SPATIALNET, OURS = sn.NETWORKS["spatialnet"], tc.NETWORK
IDEAS = {tc.DNN_WPE: f"{tc.DNN_WPE} guided by {SPATIALNET}", tc.TRACKING_DNN_WPE: f"{tc.TRACKING_DNN_WPE} guided by {SPATIALNET}"}  # constant forgetting and Kalman filter
STORED = (tc.WPE, tc.TRACKING_WPE, tc.DNN_WPE, tc.TRACKING_DNN_WPE)  # scored in the steps 2.13 and 2.14, the last two guided by our network
FILTERS = (*STORED, *IDEAS.values())
EXPONENTS = (1.0, 1.5, 2.0, 3.0)  # of the guide; 1 is the finished output as it is
STEP = 1600  # every so many samples of an input are stored next to the output, to recognise the recording
GROUPS = {"brisk": "RealMAN, brisk", "slow": "RealMAN, slow", "standing": "RealMAN, standing"} | {v: f"TAU-SRIR, {v:g} m/s" for v in ws.SPEEDS}


# --- the recordings and their way to the GPU and back ---


@functools.lru_cache(maxsize=1)
def source(name):
    speech = Path("data/LibriSpeech/dev-clean")
    if name == REAL:
        return rr.usable(json.loads((RESULTS / "realman_checks_2_12.json").read_text(encoding="utf-8"))["recordings"])
    if name == MEASURED:
        return ws.MeasuredWalkers(Path("data/measured/tau.npz"), speech, "test", 4, SETS[name])
    return ws.Walkers(speech, "val", 0, 200, SETS[name])


def recordings(name, i, targets=True):
    """[(place in the stored files, index of the speed whose settings the filters get, input, {estimate of the target: target})] of item i."""
    if name == REAL:
        row = source(name)[i]
        x, d = rr.load(Path("data/measured/realman"), row)
        return [(i, ws.SPEEDS.index(rr.SPEED[row["group"]]), x, {e: early_target(x, d, FS, memory=m) for e, m in rr.MEMORY.items()} if targets else {})]
    n = len(ws.SPEEDS)
    return [(n * i + k, k, x, {"": y}) for k, (x, y) in enumerate(source(name)(i))]


def write(stem: Path, pairs) -> int:
    """Recordings of one length, one after another in one FLAC file (read with `stronger_network.output`). pairs: (recording, the input it belongs to). Written one by one, all together do not fit into memory."""
    scale, inputs, samples = [], [], 0
    stem.parent.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(stem.with_suffix(".flac"), "w", FS, 1, "PCM_16") as f:
        for y, x in pairs:
            if samples not in (0, len(y)) or len(x) != len(y):
                raise ValueError("recordings of different lengths")
            samples = len(y)
            scale.append(max(float(np.abs(y).max()), 1e-9) / 32767)
            f.write(np.round(y / scale[-1]).astype(np.int16))
            inputs.append(np.asarray(x[::STEP], dtype=np.float32))
    np.savez(stem.with_suffix(".npz"), scale=scale, samples=samples, inputs=np.array(inputs))  # last, so that an interrupted run is noticed
    return len(scale)


def belongs(stored: np.ndarray, x: np.ndarray) -> bool:
    """Was an output computed from input x? The input went through 16 bits, which changes it by about 2e-4 of its size."""
    return np.linalg.norm(stored - x[::STEP]) < 1e-3 * np.linalg.norm(x[::STEP])


def _inputs(job):
    name, i = job
    return [np.asarray(x, dtype=np.float32) for _, _, x, _ in recordings(name, i, targets=False)]


def pack(args):
    folder = args.keep / "inputs"
    for name in args.sets:
        n, t0 = args.n_items or SETS[name], time.time()
        if name == REAL and len(source(name)) != SETS[name]:
            sys.exit(f"{len(source(name))} real recordings instead of {SETS[name]}")
        with ProcessPoolExecutor(args.jobs, initializer=no_power_throttling) as pool:
            found = (x for xs in pool.map(_inputs, [(name, i) for i in range(n)]) for x in xs)
            count = write(folder / name, ((x, x) for x in found))
        print(f"{name}: {count} recordings of {SECONDS} s, {time.time() - t0:.0f} s, {(folder / name).with_suffix('.flac').stat().st_size / 1e6:.0f} MB", flush=True)
    with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(folder.glob("*")):
            z.write(f, f"inputs/{f.name}")
        for seed in (1, 2, 3, 4):
            z.write(args.networks / "runs" / network_file(seed), f"runs/{network_file(seed)}")
    print(f"wrote {args.zip}, {args.zip.stat().st_size / 1e6:.0f} MB")


def network_file(seed):
    return f"spatialnet_2_17_seed{seed}.pt"


def stem_of(keep, name, seed) -> Path:
    return Path(keep) / "estimates" / f"{name}_spatialnet_seed{seed}"


def enhance(args):
    """The outputs of the trainings for the packed inputs. The validation recordings only need the first one."""
    import torch

    from awm.spatialnet import load_spatialnet

    inputs = args.inputs or args.keep
    for seed in args.seeds:
        model = None
        for name in args.sets:
            out, packed = stem_of(args.keep, name, seed), inputs / "inputs" / name
            if name == VALIDATION and seed != 1:
                continue
            if out.with_suffix(".npz").exists():
                print(f"{out.name} is there already", flush=True)
                continue
            model = model or load_spatialnet(inputs / "runs" / network_file(seed), args.device)
            n, t0 = len(np.load(packed.with_suffix(".npz"))["scale"]), time.time()

            def pairs():
                for i in range(0, n, 2):
                    x = np.stack([sn.output(packed, k) for k in range(i, min(i + 2, n))]).astype(np.float32)
                    with torch.no_grad():
                        y = model.enhance(torch.tensor(x, device=args.device)).cpu().numpy()
                    yield from zip(y, x)

            write(out, pairs())
            print(f"{out.name}: {n} recordings, {time.time() - t0:.0f} s", flush=True)


def again(args):
    """The first 3 s of a few outputs once more on this CPU, from the inputs before they were packed: how far the stored ones are from them, in dB below the output, over the first 2 s (the network is causal)."""
    from awm.spatialnet import load_spatialnet

    import torch

    model, out = load_spatialnet(args.networks / "runs" / network_file(1)), {}
    for name, items in {REAL: (0, 200, 390), MEASURED: (0, 70, 139)}.items():
        for i in items:
            place, _, x, _ = recordings(name, i, targets=False)[-1]
            with torch.no_grad():
                y = model.enhance(torch.tensor(x[None, : 3 * FS], dtype=torch.float32))[0].numpy()[: 2 * FS]
            out[f"{name} {place}"] = float(10 * np.log10(np.sum((sn.output(stem_of(args.keep, name, 1), place)[: len(y)] - y) ** 2) / np.sum(y**2)))
            print(f"{name}, recording {place}: {out[f'{name} {place}']:.0f} dB", flush=True)
    return {"GPU against CPU, dB": out}


# --- scores ---


def guided(method, x, mask, exponent=1.0, **settings):
    return tc.FILTERS[method](x, (mask**exponent).astype(np.float32), **settings)


def _score(i):
    """[{estimate of the target: {name: [gain per second for each training]}}] of the recordings of item i. `jobs`: {speed index: [(name, method, settings)]}."""
    (name, keep, seeds), _, level, jobs = rr._state
    clean, out = lambda v: [None if np.isnan(q) else round(float(q), 4) for q in v], []
    for place, speed, x, targets in recordings(name, i):
        stems = [stem_of(keep, name, s) for s in seeds]
        if not all(belongs(np.load(s.with_suffix(".npz"))["inputs"][place], x) for s in stems):
            raise ValueError(f"{name}, recording {place}: the output belongs to another recording")
        estimates = {SPATIALNET: [v * sn.output(s, place) for v, s in zip(level, stems)]}
        masks = [sn.as_mask(e, x).astype(np.float32) for e in estimates[SPATIALNET]]
        for job, method, settings in jobs.get(speed, []):
            estimates[job] = [guided(method, x, m, **settings) for m in masks]
        scores = {}
        for estimate, y in targets.items():
            base = si_sdr_windows(x, y, FS)
            scores[estimate] = {"input": [clean(base)]} | {job: [clean(si_sdr_windows(e, y, FS) - base) for e in es] for job, es in estimates.items()}
        out.append(scores)
    return out


def score_all(name, seeds, jobs, args, partial):
    """The scores of all recordings of a set in their stored order, and the level factors of the trainings (rule of step 2.17)."""
    n, level = args.n_items or SETS[name], sn.levels(args.networks, seeds)
    head = json.dumps({"set": name, "seeds": list(seeds), "levels": level, "jobs": jobs, "n": n})
    found = rr.run(_score, list(range(n)), args, ((name, str(args.keep), list(seeds)), [], level, jobs), partial, head)
    return [s for scores in found for s in scores], level


def grid():
    """[(method, speed index, settings)]: constant forgetting as in step 2.13, the Kalman filter as in step 2.14."""
    options = [(tc.DNN_WPE, constant(a, n)) for n in ws.TAPS for a in ws.FORGETTING] + [(tc.TRACKING_DNN_WPE, tf.kalman(d, n)) for n in tf.TAPS for d in tf.DRIFTS]
    return [(method, k, {**tc.SETTINGS[method], **s}) for method, s in options for k in range(len(ws.SPEEDS))]


def constant(alpha, taps):
    return {"alpha": alpha, "taps": taps, "after": True}


def best(rows, method, speed):
    return max((r for r in rows if (r["method"], r["speed"]) == (method, speed)), key=lambda r: r["late"][0])


def extension(rows):
    """What is added to the grid because the best setting of a method and speed lies at an end, as in step 2.14: 60 or 5 taps, and a drift 10 dB beyond."""
    out = []
    for method in IDEAS:
        for k, v in enumerate(ws.SPEEDS):
            s = best(rows, method, v)["settings"]
            taps, drift = tf.BEYOND.get(s["taps"]), tf.BEYOND.get(s.get("drift_db"))
            if method == tc.DNN_WPE:
                more = [constant(a, taps) for a in ws.FORGETTING] * (taps is not None)
            else:
                more = [tf.kalman(drift, n) for n in tf.TAPS] * (drift is not None) + [tf.kalman(d, taps) for d in tf.DRIFTS] * (taps is not None)
                more += [tf.kalman(drift, taps)] * (drift is not None and taps is not None)
            out += [(method, k, {**tc.SETTINGS[method], **m}) for m in more]
    return out


def sharper(rows):
    """The best setting of each method and speed once more with a sharper guide."""
    return [(method, k, {**best(rows, method, v)["settings"], "exponent": p}) for method in IDEAS for k, v in enumerate(ws.SPEEDS) for p in EXPONENTS[1:]]


def tune(args):
    n = args.n_items or SETS[VALIDATION]
    ids = [i for i, _ in ws.rooms_of(0, 200, "val")]
    rooms = np.array([ids[i % len(ids)] for i in range(n)])

    def scored(options, partial):
        jobs = {k: [(json.dumps([method, s]), method, s) for method, speed, s in options if speed == k] for k in range(len(ws.SPEEDS))}
        found, _ = score_all(VALIDATION, [1], jobs, args, partial)
        gains = lambda name, k: np.array([s[""][name][0] for s in found[k :: len(ws.SPEEDS)]], dtype=float)
        late = lambda g: ws.paired(g, 0 * g, rooms, ws.LATE)
        rows = [{"method": method, "speed": ws.SPEEDS[k], "settings": s, "late": late(gains(json.dumps([method, s]), k)), "by_second": tc.curve(gains(json.dumps([method, s]), k), rooms)["mean"]}
                for method, k, s in options]
        return rows, [late(gains(SPATIALNET, k)) for k in range(len(ws.SPEEDS))]

    rows, network = scored(grid(), args.out.with_suffix(".partial"))
    for what, add in (("the best lies at an end of the grid", extension), ("with a sharper guide", sharper)):
        more, partial = add(rows), args.out.with_name(f"{args.out.stem}_{add.__name__}.partial")
        if more:
            print(f"{what}: {len(more)} settings more", flush=True)
            rows += scored(more, partial)[0]
    chosen = {method: [best(rows, method, v) for v in ws.SPEEDS] for method in IDEAS}
    print("| gain in dB, seconds 11 to 20 | " + " | ".join(f"{v:g} m/s" for v in ws.SPEEDS) + " |\n" + "|---" * 5 + "|")
    print(f"| {SPATIALNET}, first training | " + " | ".join(f"{v[0]:+.2f}" for v in network) + " |")
    for method, rs in chosen.items():
        print(f"| {IDEAS[method]} | " + " | ".join("{:+.2f} ({})".format(r["late"][0], ", ".join(f"{a} {b:g}" for a, b in r["settings"].items() if a in ("taps", "alpha", "drift_db", "exponent"))) for r in rs) + " |")
    return {"args": tc.to_json(args), "speeds": ws.SPEEDS, "chosen": {m: [r["settings"] for r in rs] for m, rs in chosen.items()}, "network": network, "scores": rows}


def _guided(i):
    """{method: {exponent: gain per second}} of the filters guided by the finished output of our first network, for the recordings of item i."""
    name, (net,), (level,), jobs = rr._state
    out = []
    for _, speed, x, targets in recordings(name, i):
        mask, base = sn.as_mask(level * enhance_numpy(net, x), x), si_sdr_windows(x, targets[""], FS)
        out.append({m: {str(p): (si_sdr_windows(guided(m, x, mask, p, **jobs[m][speed]), targets[""], FS) - base).tolist() for p in EXPONENTS} for m in IDEAS})
    return out


def loss(before, after, rooms):
    """How much less a filter gains with the second guide, seconds 11 to 20, paired over rooms."""
    return tf.compare(before[:, None], after[:, None], rooms)["late"]


def guide(args):
    """The filters guided by our first network, with the settings of the steps 2.13 and 2.14: the scores stored there, guided by its mask, against the same filters guided by its finished output. RealMAN: the first
    three recordings of every room and group; TAU-SRIR: the first three items of every room."""
    read = lambda f: json.loads((RESULTS / f).read_text(encoding="utf-8"))
    settings = {tc.DNN_WPE: read("walking_2_13_settings.json")["chosen"][tc.DNN_WPE], tc.TRACKING_DNN_WPE: read("tracking_2_14_settings.json")["chosen"][tc.TRACKING_DNN_WPE]}
    stored = read("position_change_2_8_test.json")["args"]
    level = dict(zip((m.replace("\\", "/") for m in stored["model"]), stored["levels"]))["runs/crn_2_3.pt"]
    seen, real = {}, source(REAL)
    items = {REAL: [i for i, r in enumerate(real) if (seen.setdefault((r["room"], r["group"]), []).append(i), len(seen[r["room"], r["group"]]) <= 3)[1]], MEASURED: list(range(21))}
    files = {REAL: {tc.DNN_WPE: read("realman_2_13.json"), tc.TRACKING_DNN_WPE: read("tracking_2_14_realman.json")}, MEASURED: {tc.DNN_WPE: read("walking_2_13_tau.json"), tc.TRACKING_DNN_WPE: read("tracking_2_14_tau.json")}}
    out = {"args": tc.to_json(args), "settings": settings, "level": level, "loss": {}, "recordings": {}}
    for name, chosen in items.items():
        chosen = chosen[: args.n_items or None]
        head, partial = json.dumps({"settings": settings, "level": level, "items": chosen}), args.out.with_name(f"{args.out.stem}_{name}.partial")
        found = rr.run(_guided, chosen, args, (name, [Path("runs/crn_2_3.pt")], [level], settings), partial, head)
        for method, f in files[name].items():
            if name == REAL:
                scores = {tuple(r["sentences"]): s[""][method][0] for r, s in zip(f["recordings"], f["scores"])}
                rows = [(GROUPS[real[i]["group"]], real[i]["room"], scores[tuple(real[i]["sentences"])], g[0][method]) for i, g in zip(chosen, found)]
            else:
                scores = {q["speed"]: q["gain"] for q in f["items"] if (q["name"], q["model"]) == (method, 0)}
                rows = [(GROUPS[v], f["rooms"][i], scores[k][i], g[k][method]) for i, g in zip(chosen, found) for k, v in enumerate(ws.SPEEDS)]
            for group in dict.fromkeys(r[0] for r in rows):
                mine = [r[1:] for r in rows if r[0] == group]
                rooms, before = np.array([r[0] for r in mine]), np.array([r[1] for r in mine], dtype=float)
                out["recordings"][group] = len(mine)
                out["loss"].setdefault(group, {})[method] = {p: loss(before, np.array([r[2][p] for r in mine], dtype=float), rooms) for p in map(str, EXPONENTS)}
    print("| a guided filter loses by the finished output (dB) | " + " | ".join(f"exponent {p:g}" for p in EXPONENTS) + " |\n" + "|---" * 5 + "|")
    for group, methods in out["loss"].items():
        for method, v in methods.items():
            print(f"| {group}, {out['recordings'][group]} recordings, {method} | " + " | ".join("{:+.2f} +- {:.2f}".format(*v[str(p)]) for p in EXPONENTS) + " |")
    return out


def test(args):
    chosen = json.loads(args.settings.read_text(encoding="utf-8"))["chosen"]
    jobs = {k: [(title, method, chosen[method][k]) for method, title in IDEAS.items()] for k in range(len(ws.SPEEDS))}
    scores, level = score_all(args.test, args.seeds, jobs, args, args.out.with_suffix(".partial"))
    out = {"args": tc.to_json(args), "levels": level, "settings": chosen, "scores": scores}
    if args.test == REAL:
        out["recordings"] = [{k: r[k] for k in ("room", "group", "sentences")} for r in source(REAL)[: len(scores)]]
    return out


# --- all methods together ---


def combine(real, measured, old, estimate=""):
    """{group: (rooms, {method: gains (recordings, trainings, seconds)}, input (recordings, seconds))}: the new scores next to the stored ones. old: the four files that `tracking_filters.groups` takes."""
    found, key = tf.groups(*old, estimate), lambda r: (r["room"], r["group"], tuple(r["sentences"]))
    place, before = {key(r): k for k, r in enumerate(real["recordings"])}, {key(r): s for r, s in zip(old[1]["recordings"], old[1]["scores"])}
    out = {}
    for group, (rooms, gains) in found.items():
        if group.startswith("RealMAN"):
            mine = [r for r in old[0]["recordings"] if f"RealMAN, {r['group']}" == group]
            scores = [real["scores"][place[key(r)]][estimate] for r in mine]
            stored = np.array([before[key(r)][estimate]["input"][0] for r in mine], dtype=float)
        else:
            k = [f"TAU-SRIR, {v:g} m/s" for v in ws.SPEEDS].index(group)
            scores = [s[""] for s in measured["scores"][k :: len(ws.SPEEDS)]]
            stored = next(np.array(q["gain"], dtype=float) for q in old[3]["items"] if (q["name"], q["speed"]) == ("input", k))
        take = lambda name: np.array([s[name] for s in scores], dtype=float)
        now = take("input")[:, 0]
        if now.shape != stored.shape or not np.allclose(now, stored, atol=2e-3, equal_nan=True):
            raise SystemExit(f"{group}: the inputs do not score as in step 2.13")
        out[group] = rooms, {SPATIALNET: take(SPATIALNET), **gains, **{n: take(n) for n in IDEAS.values()}}, now
    return out


def minus(gains, a, b, rooms):
    """Method a minus method b in the seconds 11 to 20 (`tracking_filters.compare`). Training by training only if both come from SpatialNet or both from our network, otherwise each training of a against the mean of b."""
    guided = lambda n: n == SPATIALNET or n in IDEAS.values()
    return tf.compare(gains[a], gains[b] if guided(a) == guided(b) else gains[b].mean(axis=1, keepdims=True), rooms)


def summarise(found):
    out = {}
    for group, (rooms, gains, before) in found.items():
        late = {n: np.nanmean(g.mean(axis=1)[:, ws.LATE], axis=1, keepdims=True) for n, g in gains.items()}
        out[group] = {"recordings": len(rooms), "rooms": len(np.unique(rooms)), "gain": {n: tf.compare(g, 0 * g, rooms)["late"] for n, g in gains.items()},
                      "online SpatialNet minus": {n: minus(gains, SPATIALNET, n, rooms) for n in (OURS, *FILTERS)},
                      "our network minus": {n: minus(gains, OURS, n, rooms) for n in IDEAS.values()},
                      "guided by SpatialNet minus guided by our network": {m: minus(gains, title, m, rooms) for m, title in IDEAS.items()},
                      "by input": sn.by_input({SPATIALNET: late[SPATIALNET], sn.OLD: late[OURS]}, rooms, np.nanmean(before[:, ws.LATE], axis=1), 0),
                      "by second": {n: tc.curve(g.mean(axis=1), rooms, True) for n, g in gains.items()},
                      "seconds more than 5 dB below the input": {n: [int(np.sum(v < -5)), int(np.sum(np.isfinite(v)))] for n, g in gains.items() for v in [g.mean(axis=1)[:, ws.LATE]]}}
    return out


def cost_of_movement(found):
    """How the gain of each network changes from 0 to 1.0 m/s on TAU-SRIR, where both have the same sentences, and by how much more that of SpatialNet does."""
    (rooms, still, _), (_, fast, _) = found[GROUPS[0.0]], found[GROUPS[1.0]]
    change = {n: fast[n] - still[n] for n in (SPATIALNET, OURS)}
    zero = lambda n: tf.compare(change[n], 0 * change[n], rooms)
    return {**{n: zero(n) for n in change}, "difference": tf.compare(change[SPATIALNET], change[OURS].mean(axis=1, keepdims=True), rooms)}


def against_the_best(real, best_of):
    """The first training of SpatialNet against the best of the twelve filters of step 2.14 in every second."""
    key = lambda r: (r["room"], r["group"], tuple(r["sentences"]))
    place = {key(r): k for k, r in enumerate(real["recordings"])}
    scores = [{"": {**s[""], tf.NETWORK: [real["scores"][place[key(r)]][""][SPATIALNET][0]]}} for r, s in zip(best_of["recordings"], best_of["scores"])]
    return {g: {"online SpatialNet, first training": q["network"], "best of twelve": q["best of twelve"], "difference": q["network minus best of twelve"]}
            for g, q in tf.summarise_best({**best_of, "scores": scores}).items()}


def still_lost(guide, settings):
    """{group: {filter guided by SpatialNet: dB it loses by the finished output at the chosen exponent, never below 0}}"""
    speed = {**rr.SPEED, **{v: v for v in ws.SPEEDS}}
    at = lambda q, m: str(float(settings[m][ws.SPEEDS.index(speed[q])].get("exponent", 1.0)))
    return {group: {title: max(0.0, guide["loss"][group][m][at(q, m)][0]) for m, title in IDEAS.items()} for q, group in GROUPS.items()}


def verdict(summary, movement, lost=None):
    """The four questions of PLAN.md, step 2.18. lost: see `still_lost`, taken off the leads."""
    def ahead(group):
        late = {n: summary[group]["online SpatialNet minus"][n]["late"] for n in FILTERS}
        each = {n: ws.answer((m - (lost or {}).get(group, {}).get(n, 0.0), h)) for n, (m, h) in late.items()}
        return {**each, "all": ws.both(each.values())}

    lead = {q: ahead(group) for q, group in GROUPS.items()}
    together = lambda *groups: {**{GROUPS[g]: lead[g] for g in groups}, "all": ws.both(lead[g]["all"] for g in groups)}
    return {"1. a network can lead while the speaker moves briskly": together("brisk"), "2. that holds in other measured rooms": together(1.0, 0.3),
            "3. it leads when the movement is slow": together("slow", 0.1), "4. movement costs the stronger network more than ours": ws.answer(movement["difference"]["late"], -1)}


def show(result):
    cell = lambda c: "{:+.2f} +- {:.2f}".format(*c)
    for data in ("RealMAN", "TAU-SRIR"):
        mine = {g: q for g, q in result["summary"].items() if g.startswith(data)}
        print("\n| SI-SDR gain in dB, seconds 11 to 20 | " + " | ".join(f"{g}, {q['recordings']} in {q['rooms']} rooms" for g, q in mine.items()) + " |\n" + "|---" * (len(mine) + 1) + "|")
        for n in (SPATIALNET, OURS, *FILTERS):
            print(f"| {n} | " + " | ".join(cell(q["gain"][n]) for q in mine.values()) + " |")
        for what in ("online SpatialNet minus", "our network minus", "guided by SpatialNet minus guided by our network"):
            for n in next(iter(mine.values()))[what]:
                print(f"| {what} {n} | " + " | ".join(cell(q[what][n]["late"]) for q in mine.values()) + " |")
                print("|   rooms, recordings above 0; per training; median second | " + " | ".join("{} of {}, {:.0%}; {}; {}".format(
                    c["rooms above 0"], c["rooms"], c["recordings above 0"], " ".join(f"{v:+.2f}" for v in c["per network"]), cell(c["median second"])) for q in mine.values() for c in [q[what][n]]) + " |")
        print("| seconds more than 5 dB below the input | " + " | ".join("; ".join(f"{n} {a} of {b}" for n, (a, b) in q["seconds more than 5 dB below the input"].items()) for q in mine.values()) + " |")
        for g, q in mine.items():
            print(f"{g} by the input: " + "; ".join(f"{b['from']} to {b['to']} dB, {b['recordings']} in {b['rooms']} rooms: SpatialNet {cell(b['gain'][SPATIALNET])}, ours {cell(b['gain'][sn.OLD])}, "
                                                    f"difference {cell(b['online SpatialNet minus our network'])}" for b in q["by input"]))
    print("\n1.0 minus 0 m/s on TAU-SRIR: " + "; ".join(f"{n} {cell(c['late'])}" for n, c in result["movement"].items()))
    for g, q in result["best of twelve"].items():
        print(f"RealMAN, {g}: " + "; ".join(f"{n} {cell(c['late'] if 'late' in c else c)}" for n, c in q.items()))
    print("target estimated with 0.25 s instead: " + "; ".join(f"SpatialNet minus {n}, {g} {cell(q['online SpatialNet minus'][n]['late'])}" for g, q in result["summary, window of 0.25 s"].items() for n in FILTERS))
    print("lost by the finished output, taken off the lead: " + "; ".join(f"{g}: " + ", ".join(f"{n} {v:.2f}" for n, v in q.items()) for g, q in result["lost by the finished output"].items()))
    print("without that: " + "; ".join(f"{k}: {v if isinstance(v, str) else v['all']}" for k, v in result["decision without that correction"].items()))
    print("\nby the rules:")
    for question, answer in result["decision"].items():
        print(f"  {question}: {answer if isinstance(answer, str) else answer['all']}")
        for g, q in answer.items() if isinstance(answer, dict) else ():
            if g != "all":
                print(f"    {g}: " + ", ".join(f"{n}: {a}" for n, a in q.items()))


def plot(summary, path):
    """The figure of step 2.14 with both networks and the three Kalman filters (constant forgetting is in the tables)."""
    black, orange, blue = "#191919", "#f47230", "#257de0"
    tf.plot(summary, path, ((SPATIALNET, "online SpatialNet", black, "-", "D", black, -0.12), (OURS, "mask network of step 2.3", orange, "-", "o", orange, -0.06),
                            (tc.TRACKING_WPE, "Kalman filter without a network", blue, "-", "o", blue, 0.0), (tc.TRACKING_DNN_WPE, "Kalman filter guided by the mask network", blue, ":", "s", "white", 0.06),
                            (IDEAS[tc.TRACKING_DNN_WPE], "Kalman filter guided by SpatialNet", blue, "-", "s", blue, 0.12)))


def collect():
    read = lambda f: json.loads((RESULTS / f).read_text(encoding="utf-8"))
    real, measured = read("moving_2_18_realman.json"), read("moving_2_18_tau.json")
    old = [read(f) for f in ("tracking_2_14_realman.json", "realman_2_13.json", "tracking_2_14_tau.json", "walking_2_13_tau.json")]
    found = combine(real, measured, old)
    result = {"summary": summarise(found), "summary, window of 0.25 s": {g: q for g, q in summarise({g: f for g, f in combine(real, measured, old, "0.25 s").items() if g.startswith("RealMAN")}).items()},
              "movement": cost_of_movement(found), "best of twelve": against_the_best(real, read("tracking_2_14_best_of.json"))}
    lost = still_lost(read("moving_2_18_guide.json"), real["settings"])
    return {**result, "lost by the finished output": lost, "decision": verdict(result["summary"], result["movement"], lost), "decision without that correction": verdict(result["summary"], result["movement"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    for name in ("--pack", "--enhance", "--again", "--guide", "--tune", "--summarise"):
        what.add_argument(name, action="store_true")
    what.add_argument("--test", choices=[REAL, MEASURED])
    ap.add_argument("--keep", type=Path, default=Path("runs/step_2_18"), help="folder of the packed inputs and of the outputs")
    ap.add_argument("--inputs", type=Path, default=None, help="with --enhance: the unpacked awm_moving_inputs.zip, if it is not in --keep")
    ap.add_argument("--networks", type=Path, default=Path("runs/step_2_17"), help="folder with the trainings of step 2.17 and their outputs")
    ap.add_argument("--zip", type=Path, default=Path("awm_moving_inputs.zip"))
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--settings", type=Path, default=RESULTS / "moving_2_18_settings.json")
    ap.add_argument("--n-items", type=int, default=None, help="fewer items, for a rehearsal")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--figure", type=Path, default=None, help="with --summarise")
    args = ap.parse_args()
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    if args.pack or args.enhance:
        return pack(args) if args.pack else enhance(args)
    if args.out is None:
        ap.error("--out is needed")
    if args.summarise:
        result = collect()
        show(result)
        if args.figure:
            plot(result["summary"], args.figure)
    else:
        result = tune(args) if args.tune else guide(args) if args.guide else again(args) if args.again else test(args)
    args.out.write_text(json.dumps(result), encoding="utf-8")
    for partial in (args.out.with_suffix(".partial"), *(args.out.parent.glob(f"{args.out.stem}_*.partial") if args.guide or args.tune else ())):
        partial.unlink(missing_ok=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
