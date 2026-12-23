"""Choose the settings of online WPE, DNN-WPE and online FCP on the validation rooms (step 2.6).

    python scripts/tune_assisted_filter.py --n-items 40 --out results/assisted_filter_val.json

All three are searched by the same criterion: the mean SI-SDR gain over the 1 s windows of 10 s recordings that every filter
starts from nothing (scripts/time_course.py), averaged over rooms. The test rooms are not touched.
"""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from time_course import DNN_WPE, FCP, NETWORK, WPE, arguments, curve, score_all, to_json  # noqa: E402


def grid(**values):
    return [dict(zip(values, combination)) for combination in itertools.product(*values.values())]


def main():
    ap = arguments(__doc__, n_items=40, split="val")
    ap.add_argument("--taps", type=int, nargs="+", default=[20, 40])
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.9999])
    ap.add_argument("--wpe-power-frames", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--wpe-regularisation", type=float, nargs="+", default=[30, 100, 300])
    ap.add_argument("--dnn-power-frames", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--dnn-regularisation", type=float, nargs="+", default=[100, 300, 1000])
    ap.add_argument("--dnn-floor", type=float, nargs="+", default=[0.01])
    ap.add_argument("--fcp-delay", type=int, nargs="+", default=[0, 3, 6])
    ap.add_argument("--fcp-power-frames", type=int, nargs="+", default=[3])
    ap.add_argument("--fcp-regularisation", type=float, nargs="+", default=[10, 30, 100])
    ap.add_argument("--fcp-share", type=float, nargs="+", default=[1.0])
    args = ap.parse_args()
    if args.split != "val" or args.measured:
        ap.error("settings are chosen on the validation rooms only")

    common = {"taps": args.taps, "alpha": args.alpha}
    settings = {
        WPE: grid(**common, power_frames=args.wpe_power_frames, regularisation=args.wpe_regularisation),
        DNN_WPE: grid(**common, power_frames=args.dnn_power_frames, regularisation=args.dnn_regularisation,
                      floor=args.dnn_floor),
        FCP: grid(**common, delay=args.fcp_delay, power_frames=args.fcp_power_frames,
                  regularisation=args.fcp_regularisation, share=args.fcp_share),
    }
    jobs = [(method, json.dumps(s), s) for method, grid_of in settings.items() for s in grid_of]
    gains, rooms = score_all(args, jobs)
    network = curve(gains[NETWORK, "", 0], rooms)
    print("columns: mean over all windows; first, second, third and last second")
    show = lambda c: f"{c['all'][0]:+.2f} +- {c['all'][1]:.2f}; " + " ".join(f"{c['mean'][w]:+.2f}" for w in (0, 1, 2, -1))
    print(f"{NETWORK}: {show(network)}")
    out = {"args": to_json(args), NETWORK: network}
    for method in settings:
        rows = [{"settings": s, **curve(gains[method, name, 0], rooms)} for m, name, s in jobs if m == method]
        rows.sort(key=lambda r: -r["all"][0])
        print(method)
        for r in rows[:8]:
            print("  " + ", ".join(f"{k} {v}" for k, v in r["settings"].items()) + f": {show(r)}")
        out[method] = rows
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
