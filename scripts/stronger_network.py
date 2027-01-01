"""Step 2.17: is online SpatialNet stronger than our network, and does it keep the lead over the filters for longer?

    python scripts/stronger_network.py --enhance --sets val_start val_change --seeds 1 --device cuda --keep DIR    # where the networks were trained, a minute
    python scripts/stronger_network.py --choose --keep DIR --jobs 4 --out results/stronger_2_17_choice.json        # on the laptop
    python scripts/stronger_network.py --tune start --keep DIR --jobs 5 --out results/stronger_2_17_settings_start.json    # also change
    python scripts/stronger_network.py --time --out results/stronger_2_17_time.json    # time of both networks on one CPU thread, 10 min
    python scripts/stronger_network.py --enhance --networks spatialnet --sets val_start new mit move ace --seeds 1 2 3 4 --device cuda --keep DIR
    python scripts/stronger_network.py --test new --keep DIR --jobs 5 --out results/stronger_2_17_new.json         # also mit, move, ace
    python scripts/stronger_network.py --summarise --out results/stronger_2_17.json --figure results/stronger_2_17.svg
    python scripts/stronger_network.py --look --out results/stronger_2_17_look.json    # added after the results, 5 min
    python scripts/stronger_network.py --guide --jobs 5 --out results/stronger_2_17_guide.json    # added with step 2.18: what the finished output costs the guided filters, 1.5 h

The rules are in PLAN.md, step 2.17. SpatialNet is too slow for the laptop's CPU, so its outputs are computed next to the training and stored (DIR/estimates, 16 bit, one scale for each recording); every score is
computed from them here. --choose is the decision on the 40 validation recordings of step 2.15, with the first training of each network. SpatialNet goes on to the test sets only if it gains at least 0.5 dB more
than our network after the same training and than the four networks of step 2.3; our network after the longer training only if it gains at least 0.2 dB more than those.

--tune sets three filters guided by SpatialNet on the 40 validation recordings, with the grid of step 2.15 and its rule for the ends of the grid: for the whole recording, for the seconds 1 and 2 and for the
first second alone. --test scores the four trainings and these filters on the recordings of step 2.15, where our networks and the two filters without a network have their scores already. Finished recordings
are kept in <out>.partial, and the same command goes on from there. The guided filters see the finished output (`as_mask`), which knows up to 32 ms more than a filter frame may; with our network that is worth
at most 0.06 dB to the filter on the validation recordings. On the test sets it is more, in both directions, see --guide.

--look was added after the results, to understand them: the gain in the first second by how reverberant its input is, our network against the filters guided by SpatialNet, those against the filters guided by
our network, and a few outputs of the GPU computed again on the CPU.

--guide was added after the results, too: in step 2.18 it turned out that in real recordings a guided filter can lose by the finished output. It runs the three filters of this step on all test sets with our network
(first training) as the guide, once with its mask and once with its finished output, and takes what they lose off the lead of SpatialNet, as step 2.18 does.
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import first_seconds as fs  # noqa: E402
import position_change as pc  # noqa: E402
import real_recordings as rr  # noqa: E402
import time_course as tc  # noqa: E402
import walking_speaker as ws  # noqa: E402
from awm.audio import si_sdr_windows  # noqa: E402
from awm.crn_numpy import enhance_numpy, mask_numpy  # noqa: E402

NETWORKS = {"spatialnet": "online SpatialNet", "ours": "our network after the same training"}
OLD = "our network of step 2.3, four trainings"
STRONGER, WORTH_IT = 0.5, 0.2  # dB on the validation rooms
VALIDATION = {"val_start": (fs.START, 40, fs.VALIDATION[fs.START]), "val_change": (fs.CHANGE, 40, fs.VALIDATION[fs.CHANGE])}
TUNING = {fs.START: "val_start", fs.CHANGE: "val_change"}
ALONE = "first second alone"
GOALS = (fs.WHOLE, fs.EARLY, ALONE)
GUIDED = {goal: f"guided by online SpatialNet, set for the {goal}" for goal in GOALS}
BLIND = tuple(fs.NAMES["input", goal] for goal in (fs.WHOLE, fs.EARLY))  # scored in step 2.15
EDGES = (-np.inf, 5.0, 10.0, 15.0, np.inf)  # dB, SI-SDR of the input in the first second
SPANS = {**{str(s + 1): slice(s, s + 1) for s in range(10)}, "1 and 2": slice(0, 2), "3 to 10": slice(2, 10)}
SETS = VALIDATION | {name: s[:3] for name, s in fs.SETS.items()}  # {name: (kind, recordings, dataset)}


def recording(name: str, i: int):
    """(reverberant, target) of recording i of a set of step 2.15."""
    kind, n, spec = SETS[name]
    ds = fs.dataset(json.dumps({**spec, "n_items": n}))
    return tc.recording(ds, i, 10) if kind == fs.START else pc.recordings(ds, i)[pc.MOVED]


def save_outputs(stem: Path, outputs: np.ndarray, **more) -> None:
    """All outputs of a network for a set, one after another in one FLAC file with 16 bit, and one scale for each recording: the rounding is about 90 dB below its loudest sample."""
    scale = np.abs(outputs).max(axis=1) / 32767
    sf.write(stem.with_suffix(".flac"), np.round(outputs / scale[:, None]).astype(np.int16).reshape(-1), 16000, subtype="PCM_16")
    np.savez(stem.with_suffix(".npz"), scale=scale, samples=outputs.shape[1], **more)  # last, so that an interrupted run is noticed


def stem_of(keep, name: str, network: str, seed: int) -> Path:
    return Path(keep) / "estimates" / f"{name}_{network}_seed{seed}"


def cpu_time(args) -> dict:
    """How long each network needs for the first 10 s of validation recordings on one CPU thread, as a share of their length. The whole recording at once, so frame by frame it would be more."""
    import platform

    import torch

    from awm.models import load_model
    from awm.process import no_power_throttling
    from awm.spatialnet import load_spatialnet

    no_power_throttling()
    torch.set_num_threads(1)
    out = {"cpu": platform.processor(), "torch": torch.__version__, "recordings": args.n_items or 3, "share of real time": {}}
    for network, title in NETWORKS.items():
        model, shares = {"ours": load_model, "spatialnet": load_spatialnet}[network](args.keep / "runs" / f"{network}_2_17_seed1.pt"), []
        for i in range(out["recordings"]):
            x = torch.tensor(recording("val_start", i)[0][None], dtype=torch.float32)
            with torch.no_grad():
                model.enhance(x[:, :16000])
                t0 = time.perf_counter()
                model.enhance(x)
            shares.append((time.perf_counter() - t0) / (x.shape[1] / 16000))
        out["share of real time"][title] = shares
        print(f"{title}: {float(np.median(shares)):.2f} s for a second of audio ({', '.join(f'{s:.2f}' for s in shares)})", flush=True)
    return out


def output(stem: Path, i: int) -> np.ndarray:
    """The stored output for recording i."""
    about = np.load(stem.with_suffix(".npz"))
    n = int(about["samples"])
    with sf.SoundFile(stem.with_suffix(".flac")) as f:
        f.seek(i * n)
        return f.read(n, dtype="int16") * float(about["scale"][i])


def enhance(args):
    import torch

    from awm.models import load_model
    from awm.spatialnet import load_spatialnet

    folder = args.keep / "estimates"
    folder.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        n, inputs = args.n_items or SETS[name][1], None
        for network in args.networks:
            for seed in args.seeds:
                out = stem_of(args.keep, name, network, seed)
                if out.with_suffix(".npz").exists() and out.with_suffix(".flac").exists():
                    print(f"{out.name} is there already")
                    continue
                if inputs is None:
                    inputs = np.stack([recording(name, i)[0] for i in range(n)]).astype(np.float32)
                model, t0 = {"ours": load_model, "spatialnet": load_spatialnet}[network](args.keep / "runs" / f"{network}_2_17_seed{seed}.pt", args.device), time.time()
                with torch.no_grad():
                    y = np.concatenate([model.enhance(torch.tensor(inputs[i : i + 2], device=args.device)).cpu().numpy() for i in range(0, n, 2)])
                save_outputs(out, y, inputs=inputs[:, ::1600])
                print(f"{out.name}: {n} recordings, {time.time() - t0:.0f} s", flush=True)


def _old(i):
    """Input, target and the outputs of the networks of step 2.3 for validation recording i, as gains per second."""
    _, nets, *_ = rr._state
    x, y = recording("val_start", i)
    base = si_sdr_windows(x, y, 16000)
    return [(si_sdr_windows(enhance_numpy(net, x), y, 16000) - base).tolist() for net in nets]


def same_inputs(stored: np.ndarray, name: str, i: int) -> bool:
    """Were the outputs computed from the recordings that are scored here? The rooms are simulated on both machines and differ by rounding."""
    x = recording(name, i)[0][::1600]
    return np.linalg.norm(stored[i] - x) < 1e-3 * np.linalg.norm(x)


def decide(gain: dict[str, float]) -> dict[str, bool]:
    """Mean gains over the ten seconds -> which networks go on to the test sets."""
    ours, new, old = gain[NETWORKS["ours"]], gain[NETWORKS["spatialnet"]], gain[OLD]
    return {NETWORKS["spatialnet"]: new >= max(ours, old) + STRONGER, NETWORKS["ours"]: ours >= old + WORTH_IT}


def choose(args):
    n, name = SETS["val_start"][1], "val_start"
    ds = fs.dataset(json.dumps({**SETS[name][2], "n_items": n}))
    rooms, gains = np.array([ds.draw(i)["room"] for i in range(n)]), {}
    for network, title in NETWORKS.items():
        stem, rows = stem_of(args.keep, name, network, 1), []
        inputs = np.load(stem.with_suffix(".npz"))["inputs"]
        if not all(same_inputs(inputs, name, i) for i in range(n)):
            sys.exit(f"{title}: the outputs belong to other recordings")
        for i in range(n):
            x, y = recording(name, i)
            rows.append(si_sdr_windows(output(stem, i), y, 16000) - si_sdr_windows(x, y, 16000))
        gains[title] = np.array(rows)
    old = np.array(rr.run(_old, list(range(n)), args, ((), args.model, [1.0] * len(args.model), {})), dtype=float)  # (recordings, networks, seconds)
    gains[OLD] = old.mean(axis=1)
    curves = {title: tc.curve(g, rooms, pc.few(rooms)) for title, g in gains.items()}
    minus = {title: tc.curve(gains[NETWORKS["spatialnet"]] - g, rooms, pc.few(rooms)) for title, g in gains.items() if title != NETWORKS["spatialnet"]}
    return {"args": tc.to_json(args), "rooms": rooms.tolist(), "gain": curves, "online SpatialNet minus": minus,
            "each old network": [tc.curve(old[:, k], rooms, pc.few(rooms))["all"] for k in range(old.shape[1])],
            "goes on to the test sets": decide({title: c["all"][0] for title, c in curves.items()}), "gains": {title: g.tolist() for title, g in gains.items()}}


def show(result):
    cell = lambda c: f"{c[0]:+.2f} +- {c[1]:.2f}"
    print("| network | gain over 10 s (dB) | second 1 | second 2 | goes on |\n|---|---|---|---|---|")
    for title, c in result["gain"].items():
        go = result["goes on to the test sets"].get(title)
        print(f"| {title} | {cell(c['all'])} | {c['mean'][0]:+.2f} | {c['mean'][1]:+.2f} | {'' if go is None else 'yes' if go else 'no'} |")
    for title, c in result["online SpatialNet minus"].items():
        print(f"online SpatialNet minus {title}: {cell(c['all'])}")


# --- SpatialNet and the filters guided by it ---


def as_mask(estimate: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The mask (bins, frames) with which the guided filters of `awm.dereverb` see the power of any estimate. They multiply it with their own transform of x, frame t with column t - 1
    (`dereverb._network_estimate`), so it is computed with that transform."""
    from nara_wpe.utils import stft as wpe_stft

    Y, D = (np.abs(wpe_stft(np.asarray(s, dtype=np.float64), size=512, shift=128)) for s in (x, estimate))
    return (D / np.maximum(Y, 1e-12))[1:].T


def levels(keep: Path, seeds) -> list[float]:
    """The factor that brings each training's outputs to the level of the target, by the rule of step 2.6: least squares for each of the 40 validation recordings, then the median."""
    out = []
    for seed in seeds:
        factors = []
        for i in range(SETS["val_start"][1]):
            e, y = output(stem_of(keep, "val_start", "spatialnet", seed), i), recording("val_start", i)[1]
            factors.append(np.dot(e, y) / np.dot(e, e))
        out.append(float(np.median(factors)))
    return out


def _score(i):
    """{name: [gain per second for each training]} of recording i. `jobs`: [(name, method, settings)]."""
    (name, keep, seeds), _, level, jobs = rr._state
    (x, y), stems = recording(name, i), [stem_of(keep, name, "spatialnet", s) for s in seeds]
    if not all(same_inputs(np.load(s.with_suffix(".npz"))["inputs"], name, i) for s in stems):
        raise ValueError(f"{name}, recording {i}: the outputs belong to another recording")
    seconds = (lambda e: si_sdr_windows(e, y, 16000)) if SETS[name][0] == fs.START else (lambda e: pc.windows(e, y, 16000))
    base, estimates = seconds(x), [v * output(s, i) for v, s in zip(level, stems)]
    masks = [as_mask(e, x).astype(np.float32) for e in estimates]
    out = {NETWORKS["spatialnet"]: [seconds(e) for e in estimates], **{job: [seconds(tc.FILTERS[method](x, m, **settings)) for m in masks] for job, method, settings in jobs}}
    return {job: [[None if np.isnan(v) else round(float(v), 4) for v in g - base] for g in gs] for job, gs in out.items()}


def score_all(name, seeds, jobs, args, partial):
    """{name: gains (recordings, trainings, seconds)} of a set, its rooms, and the level factors of the trainings."""
    n, level = args.n_items or SETS[name][1], levels(args.keep, seeds)
    head = json.dumps({"set": name, "seeds": list(seeds), "levels": level, "jobs": jobs, "n": n})
    scores = rr.run(_score, list(range(n)), args, ((name, str(args.keep), list(seeds)), [], level, jobs), partial, head)
    ds = fs.dataset(json.dumps({**SETS[name][2], "n_items": SETS[name][1]}))
    return {job: np.array([s[job] for s in scores], dtype=float) for job in scores[0]}, np.array([ds.draw(i)["room"] for i in range(n)]), level


def goals(gains, rooms, kind):
    return {**fs.goals(gains, rooms, kind), ALONE: tc.curve(gains, rooms)["mean"][fs.FIRST[kind]]}


def extension(rows, kind):
    """One step beyond the grid for the best Kalman filter and the best constant forgetting of each goal, as in step 2.15."""
    out = []
    for goal in GOALS:
        for idea in (fs.KALMAN, fs.CONSTANT):
            for s in fs.beyond(kind, "network", fs.best(rows, "network", goal, idea)["settings"]):
                if (idea, s) not in out:
                    out.append((idea, s))
    return out


def tune(args):
    kind = args.tune

    def scored(options, partial):
        gains, rooms, _ = score_all(TUNING[kind], [1], [(json.dumps([idea, s]), fs.filter_of("network", idea), s) for idea, s in options], args, partial)
        row = lambda idea, s, g: {"weight": "network", "idea": idea, "settings": s, **goals(g, rooms, kind), "by_second": tc.curve(g, rooms)["mean"]}
        return [row(idea, s, gains[json.dumps([idea, s])][:, 0]) for idea, s in options], row(NETWORKS["spatialnet"], {}, gains[NETWORKS["spatialnet"]][:, 0])

    rows, network = scored([(idea, s) for w, idea, s in fs.grid(kind) if w == "network"], args.out.with_suffix(".partial"))
    more, second = extension(rows, kind), args.out.with_name(args.out.stem + "_extension.partial")
    if more:
        print(f"the best lies at an end of the grid: {len(more)} settings more", flush=True)
        rows += scored(more, second)[0]
        second.unlink(missing_ok=True)
    k = fs.FIRST[kind]
    print("| filter | second 1 | second 2 | 1 and 2 | whole recording |\n|---|---|---|---|---|")
    for title, r in {"": network, **{GUIDED[goal]: fs.best(rows, "network", goal) for goal in GOALS}}.items():
        print(f"| {title}: {r['idea']} {r['settings']} | {r['by_second'][k]:+.2f} | {r['by_second'][k + 1]:+.2f} | {r[fs.EARLY]:+.2f} | {r[fs.WHOLE]:+.2f} |")
    return {"args": tc.to_json(args), "chosen": {GUIDED[goal]: {q: fs.best(rows, "network", goal)[q] for q in ("idea", "settings")} for goal in GOALS}, "network": network, "scores": rows}


def jobs_of(chosen):
    """The three chosen filters; a setting that two of them share is scored once."""
    jobs, same, seen = [], {}, {}
    for name, c in chosen.items():
        same[name] = seen.setdefault(json.dumps([c["idea"], c["settings"]]), name)
        if same[name] == name:
            jobs.append((name, fs.filter_of("network", c["idea"]), c["settings"]))
    return jobs, same


def test(args):
    chosen = json.loads((fs.RESULTS / f"stronger_2_17_settings_{SETS[args.test][0]}.json").read_text(encoding="utf-8"))["chosen"]
    jobs, same = jobs_of(chosen)
    gains, rooms, level = score_all(args.test, args.seeds, jobs, args, args.out.with_suffix(".partial"))
    rows = [{"method": name, "gain": [[[None if np.isnan(v) else v for v in s] for s in net] for net in g.tolist()]} for name, g in gains.items()]
    return {"args": tc.to_json(args), "levels": level, "settings": chosen, "same as": same, "rooms": rooms.tolist(), "items": rows}


def collect():
    """The new scores next to the stored ones of step 2.15 on the same recordings, {set: (gains, rooms)}; gains are means over the four trainings, (recordings, seconds)."""
    out = {}
    for name, (old, rooms) in fs.collect().items():
        r = json.loads((fs.RESULTS / f"stronger_2_17_{name}.json").read_text(encoding="utf-8"))
        if r["rooms"] != np.array(rooms).tolist():
            sys.exit(f"{name}: other recordings than in step 2.15")
        new = {q["method"]: np.array(q["gain"], dtype=float) for q in r["items"]}
        gains = {NETWORKS["spatialnet"]: new[NETWORKS["spatialnet"]], OLD: old[fs.NETWORK], **{n: old[n] for n in BLIND}, **{n: new[s] for n, s in r["same as"].items()}}
        out[name] = {n: g.mean(axis=1) for n, g in gains.items()}, np.array(rooms)
    return out


def summarise(gains, rooms, kind):
    """Curves of all methods and what SpatialNet is ahead of each, the seconds counted from the start or from the change of position."""
    k, few = fs.FIRST[kind], pc.few(rooms)
    shifted = lambda s: slice(k + s.start, k + s.stop)
    minus = {n: {s: pc.paired(gains[NETWORKS["spatialnet"]], g, rooms, shifted(span)) for s, span in SPANS.items()} for n, g in gains.items() if n != NETWORKS["spatialnet"]}
    return {"recordings": len(rooms), "rooms": len(np.unique(rooms)), "gain": {n: tc.curve(g, rooms, few) for n, g in gains.items()}, "online SpatialNet minus": minus}


def plot(summary, path):
    """The figure of step 2.15 with both networks and three of the five filters (the other two are in the tables)."""
    black, orange, blue = "#191919", "#f47230", "#257de0"
    fs.plot(summary, path, ((NETWORKS["spatialnet"], "online SpatialNet", black, "-", "D", black), (OLD, "mask network of step 2.3", orange, "-", "o", orange),
                            (BLIND[0], "filter without network, set for the whole recording", blue, "-", "o", blue), (GUIDED[fs.WHOLE], "filter guided by SpatialNet, set for the whole recording", blue, "-", "s", blue),
                            (GUIDED[fs.EARLY], "the same, set for the first seconds", blue, ":", "s", "white")))


def show_test(result):
    cell = lambda c: "{:+.2f} +- {:.2f}".format(*c[:2])
    for name, s in result["summary"].items():
        k = fs.FIRST[SETS[name][0]]
        print(f"\n{fs.TITLES[name]}, {s['recordings']} recordings\n| gain in second | " + " | ".join(str(v + 1) for v in range(10)) + " |\n" + "|---" * 11 + "|")
        for n, c in s["gain"].items():
            print(f"| {n} | " + " | ".join(cell((c["mean"][k + v], c["half"][k + v])) for v in range(10)) + " |")
        print("| online SpatialNet minus | second " + " | ".join(SPANS) + " |\n" + "|---" * (len(SPANS) + 1) + "|")
        for n, d in s["online SpatialNet minus"].items():
            print(f"| {n} | " + " | ".join(cell(d[q]) for q in SPANS) + " |")
    print("\nby the rules:")
    for question, answer in result["decision"].items():
        print(f"  {question}: {answer}")


def verdict(minus: dict) -> dict:
    """The four questions of the plan. minus: {set: {filter: {"1", "2", ..., "3 to 10": (mean, half width)}}}, the network minus each of its five filters."""
    ahead = lambda sets, when: ws.both(ws.answer(c[when]) for s in sets for c in minus[s].values())
    start, change = ("new", "mit"), ("move", "ace")
    return {"1. the first second of a recording belongs to it": ahead(start, "1"),
            "2. the first second after a change of position belongs to it": ahead(change, "1"),
            "3. it keeps the lead for longer": ws.both((ahead(start, "1"), ahead(start, "2"))),
            "seconds in the lead, without a gap": next((s for s in range(10) if ahead(start, str(s + 1)) != "confirmed"), 10),
            "4. it does not need the filter at all": ahead(start, "3 to 10")}


def by_input(gains, rooms, before, k):
    """Gains in second k for the recordings whose input there has an SI-SDR `before` within each pair of EDGES, and SpatialNet minus our network."""
    out = []
    for low, high in zip(EDGES[:-1], EDGES[1:]):
        m = (before >= low) & (before < high)
        if len(np.unique(rooms[m])) < 3:
            continue  # no interval worth the name
        few = pc.few(rooms[m])
        one = lambda g: [float(v[0]) for v in tc.interval(tc.by_room(g[m][:, [k]], rooms[m]), few)]
        out.append({"from": None if np.isinf(low) else low, "to": None if np.isinf(high) else high, "recordings": int(m.sum()), "rooms": len(np.unique(rooms[m])),
                    "gain": {n: one(g) for n, g in gains.items()}, "online SpatialNet minus our network": one(gains[NETWORKS["spatialnet"]] - gains[OLD])})
    return out


def _before(job):
    """SI-SDR of the input in the first second of recording i, counted from the start or the change of position."""
    name, i = job
    x, y = recording(name, i)
    kind = SETS[name][0]
    return float((si_sdr_windows(x, y, 16000) if kind == fs.START else pc.windows(x, y, 16000))[fs.FIRST[kind]])


def again(keep: Path, name="mit", items=(0, 100, 200), seconds=3) -> list[float]:
    """How far the stored outputs of the GPU (first training) are from the same network on this CPU, in dB below the output. The network is causal, so the beginning of a recording is enough."""
    import torch

    from awm.spatialnet import load_spatialnet

    model, stem, out = load_spatialnet(keep / "runs" / "spatialnet_2_17_seed1.pt"), stem_of(keep, name, "spatialnet", 1), []
    for i in items:
        x = torch.tensor(recording(name, i)[0][None, : seconds * 16000], dtype=torch.float32)
        with torch.no_grad():
            y = model.enhance(x)[0].numpy()[: (seconds - 1) * 16000]
        out.append(float(10 * np.log10(np.sum((output(stem, i)[: len(y)] - y) ** 2) / np.sum(y**2))))
    return out


def look(args):
    out, first = {"GPU against CPU, dB": again(args.keep)}, fs.collect()
    print("outputs of the GPU against this CPU: " + ", ".join(f"{v:.0f} dB" for v in out["GPU against CPU, dB"]), flush=True)
    for name, (gains, rooms) in collect().items():
        k, n = fs.FIRST[SETS[name][0]], len(rooms)
        with rr.ProcessPoolExecutor(args.jobs) as pool:
            before = np.array(list(pool.map(_before, [(name, i) for i in range(n)], chunksize=10)))
        pair = lambda a, b, span: pc.paired(a, b, rooms, span)
        ours = {q: first[name][0][fs.NAMES["network", q]].mean(axis=1) for q in (fs.WHOLE, fs.EARLY)}  # the filters guided by our network
        out[name] = {"input in the first second, quartiles": np.nanquantile(before, [0.25, 0.5, 0.75]).tolist(), "by input": by_input(gains, rooms, before, k),
                     "our network minus": {f: pair(gains[OLD], gains[f], slice(k, k + 1)) for f in GUIDED.values()},
                     "guided by SpatialNet minus guided by our network": {q: {s: pair(gains[GUIDED[q]], g, slice(k + v.start, k + v.stop)) for s, v in SPANS.items() if s in ("1", "2", "3 to 10")} for q, g in ours.items()}}
        cell = lambda c: "{:+.2f} +- {:.2f}".format(*c[:2])
        print(f"\n{fs.TITLES[name]}, input in the first second {out[name]['input in the first second, quartiles'][1]:.1f} dB (median)\n| input (dB) | recordings, rooms | SpatialNet | ours | difference |\n|---|---|---|---|---|")
        for b in out[name]["by input"]:
            print(f"| {b['from']} to {b['to']} | {b['recordings']}, {b['rooms']} | {cell(b['gain'][NETWORKS['spatialnet']])} | {cell(b['gain'][OLD])} | {cell(b['online SpatialNet minus our network'])} |")
        print("our network minus, second 1: " + "; ".join(f"{f}: {cell(c)}" for f, c in out[name]["our network minus"].items()))
        for q, d in out[name]["guided by SpatialNet minus guided by our network"].items():
            print(f"filter set for the {q}, guided by SpatialNet minus by our network: " + "; ".join(f"second {s}: {cell(c)}" for s, c in d.items()), flush=True)
    return out


def _guided(i):
    """{filter: {guide: gain per second}} of recording i, guided by the mask of our network and by its finished output."""
    name, (net,), (level,), jobs = rr._state
    x, y = recording(name, i)
    seconds = (lambda e: si_sdr_windows(e, y, 16000)) if SETS[name][0] == fs.START else (lambda e: pc.windows(e, y, 16000))
    guides, base = {"mask": level * mask_numpy(net, x), "finished output": as_mask(level * enhance_numpy(net, x), x)}, seconds(x)
    return {job: {g: (seconds(tc.FILTERS[method](x, m.astype(np.float32), **settings)) - base).tolist() for g, m in guides.items()} for job, method, settings in jobs}


def without_loss(minus: dict, loss: dict) -> dict:
    """The leads of `verdict` less what each guided filter loses by the finished output in the same seconds. A gain is not credited."""
    off = lambda s, f, when: max(0.0, loss[s][f][when][0]) if f in loss[s] else 0.0
    return {s: {f: {when: (m - off(s, f, when), h) for when, (m, h) in c.items()} for f, c in filters.items()} for s, filters in minus.items()}


def guide(args):
    stored = json.loads((fs.RESULTS / "position_change_2_8_test.json").read_text(encoding="utf-8"))["args"]
    level = dict(zip((m.replace("\\", "/") for m in stored["model"]), stored["levels"]))["runs/crn_2_3.pt"]
    out = {"args": tc.to_json(args), "level": level, "loss": {}, "rooms": {}, "items": {}}
    for name in fs.SETS:
        kind, total, spec = SETS[name]
        n, k = args.n_items or total, fs.FIRST[kind]
        jobs, same = jobs_of(json.loads((fs.RESULTS / f"stronger_2_17_settings_{kind}.json").read_text(encoding="utf-8"))["chosen"])
        found = rr.run(_guided, list(range(n)), args, (name, [Path("runs/crn_2_3.pt")], [level], jobs), args.out.with_name(f"{args.out.stem}_{name}.partial"), json.dumps({"set": name, "jobs": jobs, "n": n}))
        ds = fs.dataset(json.dumps({**spec, "n_items": total}))
        rooms, gain = np.array([ds.draw(i)["room"] for i in range(n)]), lambda f, g: np.array([q[same[f]][g] for q in found], dtype=float)
        out["loss"][name] = {f: {s: pc.paired(gain(f, "mask"), gain(f, "finished output"), rooms, slice(k + v.start, k + v.stop)) for s, v in SPANS.items()} for f in GUIDED.values()}
        out["rooms"][name], out["items"][name] = rooms.tolist(), [{f: {g: [None if np.isnan(v) else round(v, 4) for v in c] for g, c in q.items()} for f, q in item.items()} for item in found]
        print(f"\n{fs.TITLES[name]}, {n} recordings\n| a guided filter loses by the finished output (dB) | second 1 | second 2 | 3 to 10 |\n|---|---|---|---|")
        for f, c in out["loss"][name].items():
            print(f"| {f} | " + " | ".join("{:+.2f} +- {:.2f}".format(*c[s]) for s in ("1", "2", "3 to 10")) + " |", flush=True)
    summary = json.loads((fs.RESULTS / "stronger_2_17.json").read_text(encoding="utf-8"))["summary"]
    minus = {n: {f: s["online SpatialNet minus"][f] for f in (*BLIND, *GUIDED.values())} for n, s in summary.items()}
    less = without_loss(minus, out["loss"])
    out["decision"], out["decision without the loss"] = verdict(minus), verdict(less)
    out["smallest lead in second 1"] = {n: {"as decided": min(c["1"] for c in minus[n].values()), "without the loss": min(c["1"] for c in less[n].values())} for n in minus}
    print("\nsmallest lead in second 1, as decided and without the loss: " + "; ".join(f"{n}: " + ", ".join("{:+.2f} +- {:.2f}".format(*c) for c in v.values()) for n, v in out["smallest lead in second 1"].items()))
    for question, answer in out["decision"].items():
        print(f"  {question}: {answer}; without the loss: {out['decision without the loss'][question]}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--enhance", action="store_true")
    what.add_argument("--choose", action="store_true")
    what.add_argument("--tune", choices=list(TUNING))
    what.add_argument("--test", choices=list(fs.SETS))
    what.add_argument("--summarise", action="store_true")
    what.add_argument("--time", action="store_true")
    what.add_argument("--look", action="store_true")
    what.add_argument("--guide", action="store_true")
    ap.add_argument("--keep", type=Path, default=Path("runs/step_2_17"), help="the folder of train_stronger.py")
    ap.add_argument("--sets", nargs="+", default=list(VALIDATION), choices=list(SETS))
    ap.add_argument("--networks", nargs="+", default=list(NETWORKS), choices=list(NETWORKS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--model", type=Path, nargs="+", default=[Path(f"runs/crn_2_3{s}.pt") for s in ("", "_seed2", "_seed3", "_seed4")], help="the networks of step 2.3")
    ap.add_argument("--n-items", type=int, default=None, help="fewer recordings, for a rehearsal")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--figure", type=Path, default=None, help="with --summarise")
    args = ap.parse_args()
    if args.enhance:
        return enhance(args)
    if args.out is None:
        ap.error("--out is needed")
    os.environ.update({v: "1" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    if args.choose:
        result = choose(args)
        show(result)
    elif args.summarise:
        warnings.filterwarnings("ignore", "Mean of empty slice|Degrees of freedom", RuntimeWarning)  # rooms whose recordings all pause in a second
        result = {"summary": {n: summarise(g, rooms, SETS[n][0]) for n, (g, rooms) in collect().items()}}
        opponents = (*BLIND, *GUIDED.values())
        result["decision"] = verdict({n: {f: s["online SpatialNet minus"][f] for f in opponents} for n, s in result["summary"].items()})
        show_test(result)
        if args.figure:
            plot(result["summary"], args.figure)
    else:
        result = tune(args) if args.tune else cpu_time(args) if args.time else look(args) if args.look else guide(args) if args.guide else test(args)
    args.out.write_text(json.dumps(result), encoding="utf-8")
    for partial in (args.out.with_suffix(".partial"), *(args.out.with_name(f"{args.out.stem}_{n}.partial") for n in fs.SETS if args.guide)):
        partial.unlink(missing_ok=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
