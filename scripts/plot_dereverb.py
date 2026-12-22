"""Figure of the dereverberation results (steps 2.2 to 2.4): SI-SDR gain over the unprocessed input of the three
methods on simulated and measured rooms, in the solver band and in the full band.

    python scripts/plot_dereverb.py --figure results/dereverb_2_4.svg

Reads the result files of eval_dereverb.py; the intervals are theirs (95 %, over rooms). Needs .[plot].
"""
import argparse
import json
from pathlib import Path

METHODS = (("WPE", "WPE (classical, blind)", "#257de0"), ("CRN", "mask network (learned)", "#f47230"),
           ("late", "late-reverb subtraction (classical, true RT60)", "#00b894"))
PANELS = (("Speech below 1.1 kHz", ("dereverb_2_2_test", "dereverb_2_4_air_band", "dereverb_2_4_mit_band")),
          ("Full band", ("dereverb_2_3_test", "dereverb_2_4_air_full", "dereverb_2_4_mit_full")))
SETS = ("simulated", "measured, AIR", "measured, MIT")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--figure", type=Path, default=Path("results/dereverb_2_4.svg"))
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("svg")  # the Agg backend's DLL is blocked on the development laptop
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "svg.fonttype": "none", "svg.hashsalt": "awm",
                         "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.titlesize": 10, "axes.titlecolor": ink, "axes.titlelocation": "left"})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.1), sharex=True, sharey=True)
    for ax, (title, files) in zip(axes, PANELS):
        labels = []
        for row, (name, file) in enumerate(zip(SETS, files)):
            d = json.loads((args.results / f"{file}.json").read_text(encoding="utf-8"))
            n_rooms = len({r["room"] for r in d["rows"]})
            labels.append(f"{name}\n({n_rooms} {'places' if 'MIT' in name else 'rooms'})")
            for k, (key, label, color) in enumerate(METHODS):
                mean, half = next(s for m, s in d["summary"].items() if m.startswith(key))["si_sdr_gain"]
                y = row + 0.24 * (k - 1)
                ax.plot([mean - half, mean + half], [y, y], color=color, lw=2, solid_capstyle="round")
                ax.plot([mean], [y], "o", color=color, ms=8, mec="white", mew=1.5, label=label if row == 0 else None)
        ax.set_yticks(range(len(SETS)), labels)
        ax.set_ylim(len(SETS) - 0.5, -0.5)
        ax.set_xlim(0, None)
        ax.tick_params(axis="y", length=0)
        ax.grid(True, axis="x", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title)
        ax.set_xlabel("SI-SDR gain over the input (dB)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncols=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, metadata={"Date": None})
    print(f"wrote {args.figure}")


if __name__ == "__main__":
    main()
