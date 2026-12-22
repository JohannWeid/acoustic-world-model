"""Figures of the dereverberation results: SI-SDR gain over the unprocessed input.

    python scripts/plot_dereverb.py --step 2.4 --figure results/dereverb_2_4.svg
    python scripts/plot_dereverb.py --step 2.5 --figure results/dereverb_2_5.svg

Step 2.4: WPE, the mask network and the subtraction method on simulated and measured rooms, in the solver band and
in the full band. Step 2.5: the network against the causal WPE, for a cold start and after 10 s of speech.

Reads the result files of eval_dereverb.py; the intervals are theirs (95 %, over rooms). Needs .[plot].
"""
import argparse
import json
from pathlib import Path

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
# methods: (start of the name in the result file, label, colour, filled marker)
# panels: (title, ((row label, result file), ...))
FIGURES = {
    "2.4": {
        "size": (9.5, 3.1),
        "methods": (("WPE", "WPE (classical, blind)", BLUE, True), ("CRN", "mask network (learned)", ORANGE, True),
                    ("late", "late-reverb subtraction (classical, true RT60)", GREEN, True)),
        "panels": (
            ("Speech below 1.1 kHz", (("simulated", "dereverb_2_2_test"), ("measured, AIR", "dereverb_2_4_air_band"),
                                      ("measured, MIT", "dereverb_2_4_mit_band"))),
            ("Full band", (("simulated", "dereverb_2_3_test"), ("measured, AIR", "dereverb_2_4_air_full"),
                           ("measured, MIT", "dereverb_2_4_mit_full"))),
        ),
    },
    # the two WPE share the colour, the hollow marker is the causal one
    "2.5": {
        "size": (9.5, 3.4),
        "methods": (("online WPE", "online WPE (classical, causal)", BLUE, False),
                    ("CRN", "mask network (learned, causal)", ORANGE, True),
                    ("WPE", "WPE (classical, sees the whole recording)", BLUE, True)),
        "panels": tuple(
            (title, tuple((name, f"dereverb_2_5_{key}_full{suffix}") for name, key in
                          (("simulated", "test"), ("measured, AIR", "air"), ("measured, MIT", "mit"))))
            for title, suffix in (("Full band, from a cold start", ""), ("Full band, after 10 s of speech", "_context"))
        ),
    },
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--step", choices=sorted(FIGURES), default="2.5")
    ap.add_argument("--figure", type=Path, default=None, help="default: results/dereverb_<step>.svg")
    args = ap.parse_args()
    figure = args.figure or Path(f"results/dereverb_{args.step.replace('.', '_')}.svg")
    spec = FIGURES[args.step]

    import matplotlib

    matplotlib.use("svg")  # the Agg backend's DLL is blocked on the development laptop
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "svg.fonttype": "none", "svg.hashsalt": "awm",
                         "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.titlesize": 10, "axes.titlecolor": ink, "axes.titlelocation": "left"})
    fig, axes = plt.subplots(1, len(spec["panels"]), figsize=spec["size"], sharex=True, sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (title, files) in zip(axes, spec["panels"]):
        labels = []
        for row, (name, file) in enumerate(files):
            d = json.loads((args.results / f"{file}.json").read_text(encoding="utf-8"))
            n_rooms = len({r["room"] for r in d["rows"]})
            labels.append(f"{name}\n({n_rooms} {'places' if 'MIT' in name else 'rooms'})")
            for k, (key, label, color, filled) in enumerate(spec["methods"]):
                mean, half = next(s for m, s in d["summary"].items() if m.startswith(key))["si_sdr_gain"]
                y = row + 0.24 * (k - 1)
                ax.plot([mean - half, mean + half], [y, y], color=color, lw=2, solid_capstyle="round")
                ax.plot([mean], [y], "o", color=color if filled else "white", ms=8 if filled else 6.5,
                        mec="white" if filled else color, mew=1.5 if filled else 2, label=label if row == 0 else None)
        ax.set_yticks(range(len(files)), labels)
        ax.set_ylim(len(files) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(True, axis="x", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title)
        ax.set_xlabel("SI-SDR gain over the input (dB)")
    axes[0].set_xlim(0, None)  # shared; only now, because it ends the autoscaling
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncols=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, metadata={"Date": None})
    print(f"wrote {figure}")


if __name__ == "__main__":
    main()
