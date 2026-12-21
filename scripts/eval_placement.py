"""Score placement methods on the held-out rooms of milestone 4, from the tables of `placement_table.py`.

    python scripts/eval_placement.py --table results/placement_table_4.json --surrogate-table results/placement_table_4_surrogate.json --policies runs/ppo_solver_4.pt runs/ppo_surrogate_4.pt --out results/placement_4.json

A method picks one tile per room. Its score in a room is the solver's reward of that tile averaged over
the room's test fields (all fields but the first); the first field is the one a search method may
evaluate. Methods:

- random tile (with air), no evaluation;
- random search: the best of K random tiles on the search field, K = 2 ... 32; K = 64 is grid search;
- corner rule: a random corner tile with air, no evaluation; best corner: the best of the four on the
  search field, 4 evaluations;
- grid search on the surrogate: the best tile by the surrogate's rewards on the search field;
- PPO policies: the most probable tile, no evaluation at test time;
- oracle: the best tile on the test fields themselves, an upper bound no method can reach.

The surrogate table also gives the surrogate's fidelity: rank correlation with the solver's rewards over
the tiles of a room, on the same field.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from awm.placement import held_out_rooms, observation  # noqa: E402
from awm.rl import greedy, load_policy  # noqa: E402

CORNERS = (0, 7, 56, 63)


def ci95(x):
    x = np.asarray(x, dtype=float)
    return float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def figure(path, test, valid, methods, n_rooms):
    """Left: mean reward of each tile over the test rooms. Right: score against evaluations per room."""
    import matplotlib

    matplotlib.use("svg")  # the Agg backend's DLL is blocked on the development laptop
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, ink2, grid = "#191919", "#666666", "#e5e5e5"
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "svg.fonttype": "none",
                         "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
                         "axes.titlecolor": ink, "axes.titlelocation": "left"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})

    ax = axes[0]
    blues = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    m = np.where(valid, test, np.nan)
    mean_tile = np.nanmean(m, axis=0).reshape(8, 8)
    im = ax.imshow(mean_tile, cmap=blues, origin="upper")
    ax.set_xticks([]), ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("reward, mean over test rooms (dB)")
    cb.outline.set_visible(False)
    ax.set_title(f"Reward by tile ({n_rooms} rooms, 8 x 8 tiles)")

    ax = axes[1]
    blue, orange, aqua, yellow = "#257de0", "#f47230", "#00b894", "#f2a600"
    rs = [(v["evaluations"], v["score_db"]) for k, v in methods.items() if k.startswith(("random search", "grid search ("))]
    xs = [1] + [e for e, _ in rs]
    ys = [methods["random tile"]["score_db"]] + [s for _, s in rs]
    ax.semilogx(xs, ys, color=blue, lw=2, marker="o", ms=6, mec="white", mew=1.5, label="random search; 64 = grid search")
    ax.text(xs[-1] * 1.12, ys[-1] - 0.004, "grid search", color=ink, fontsize=8, va="top")
    ax.text(xs[0] * 1.2, ys[0], "random tile", color=ink, fontsize=8, va="center")
    ax.text(xs[3] * 1.1, ys[3] - 0.006, "random search, best of K", color=ink, fontsize=8, va="top")
    oracle = methods["oracle (best on the test fields)"]["score_db"]
    ax.axhline(oracle, color=ink2, lw=1, ls="--")
    ax.text(1.05, oracle - 0.004, "oracle: best tile on the test fields", color=ink2, fontsize=8, va="top")
    corner = methods["corner rule (a random corner)"]["score_db"]
    ax.axhline(corner, color=orange, lw=2)
    ax.text(12, corner - 0.004, "corner rule, no evaluation", color=ink, fontsize=8, va="top")
    ppo = {("solver" if "solver" in k else "surrogate"): v["score_db"] for k, v in methods.items()
           if k.startswith("PPO") and "_it" not in k}
    if "surrogate" in ppo:  # a ring around the solver's point, so that equal scores stay visible
        ax.plot([1], [ppo["surrogate"]], "o", mfc="none", mec=yellow, ms=14, mew=2.5, zorder=3)
    if "solver" in ppo:
        ax.plot([1], [ppo["solver"]], "o", color=aqua, ms=8, mec="white", mew=1.5, zorder=4)
    if len(ppo) == 2 and abs(ppo["solver"] - ppo["surrogate"]) < 1e-9:
        ax.annotate("PPO on the solver (dot) and on the surrogate (ring):\nthe same corner tile in every room",
                    (1, ppo["solver"]), xytext=(12, 14), textcoords="offset points", fontsize=8, color=ink,
                    va="bottom")
    else:
        for k, y in ppo.items():
            ax.annotate(f"PPO on the {k}", (1, y), xytext=(12, 10 if k == "solver" else -10),
                        textcoords="offset points", fontsize=8, color=ink, va="center")
    if "grid search on the surrogate" in methods:
        v = methods["grid search on the surrogate"]
        ax.plot([64], [v["score_db"]], "s", color=yellow, ms=8, mec="white", mew=2, zorder=3)
        ax.annotate(f"grid search on the surrogate ({len(v['per_room'])} rooms)", (64, v["score_db"]),
                    xytext=(9, 1), textcoords="offset points", fontsize=8, color=ink, ha="left", va="bottom")
    ax.set_xlabel("solver evaluations per test room (PPO: 0 at test time; plotted at 1)")
    ax.set_ylabel("solver reward of the chosen tile (dB)")
    ax.set_title("Score against evaluations")
    ax.set_xlim(0.8, 900)
    ax.set_ylim(None, oracle + 0.012)
    ax.grid(True, which="major", color=grid, lw=0.6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", type=Path, default=Path("results/placement_table_4.json"))
    ap.add_argument("--surrogate-table", type=Path, default=None)
    ap.add_argument("--policies", type=Path, nargs="*", default=[])
    ap.add_argument("--draws", type=int, default=2000, help="random draws per room for the random methods")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--figure", type=Path, default=None)
    args = ap.parse_args()

    tab = json.loads(args.table.read_text())
    r = np.array(tab["rewards_db"])  # (rooms, fields, tiles)
    n_rooms = r.shape[0]
    search, test = r[:, 0], r[:, 1:].mean(axis=1)  # (rooms, tiles)
    valid = np.array([np.array(room["tile_air_fraction"]) > 0 for room in tab["rooms"]])
    oracle = np.where(valid, test, -np.inf).max(axis=1)
    # how well one field predicts the ranking on others: the noise a search on one field works against
    noise = {"spearman_search_vs_test_median": float(np.median([spearmanr(search[i, valid[i]], test[i, valid[i]])[0]
                                                               for i in range(n_rooms)])),
             "spearman_between_two_test_fields_median": float(np.median([spearmanr(r[i, 1, valid[i]], r[i, 2, valid[i]])[0]
                                                                        for i in range(n_rooms)]))}
    rng = np.random.default_rng(0)
    methods = {}

    def add(name, scores, evaluations, note=""):
        scores = np.asarray(scores, dtype=float)
        methods[name] = {"evaluations": evaluations, "score_db": float(scores.mean()), "ci95_db": ci95(scores),
                         "fraction_of_oracle": float(np.mean(scores / oracle)),
                         "regret_db": float(np.mean(oracle - scores)), "per_room": scores.round(4).tolist(), "note": note}

    add("random tile", [test[i, valid[i]].mean() for i in range(n_rooms)], 0)
    for k in (2, 4, 8, 16, 32):
        scores = []
        for i in range(n_rooms):
            tiles = np.flatnonzero(valid[i])
            picks = [rng.choice(tiles, size=min(k, len(tiles)), replace=False) for _ in range(args.draws)]
            scores.append(np.mean([test[i, p[np.argmax(search[i, p])]] for p in picks]))
        add(f"random search, best of {k}", scores, k)
    add("grid search (all 64 tiles)", [test[i, np.flatnonzero(valid[i])[np.argmax(search[i, valid[i]])]]
                                       for i in range(n_rooms)], 64)
    corner = [[c for c in CORNERS if valid[i, c]] for i in range(n_rooms)]
    add("corner rule (a random corner)", [test[i, corner[i]].mean() for i in range(n_rooms)], 0)
    add("best corner", [test[i, corner[i][int(np.argmax(search[i, corner[i]]))]] for i in range(n_rooms)], 4)

    rooms = held_out_rooms(n_rooms, 1)
    obs = torch.from_numpy(np.stack([observation(w) for w, _ in rooms]))
    for path in args.policies:
        d = torch.load(path, map_location="cpu", weights_only=True)
        tiles = greedy(load_policy(path), obs)
        extra = d.get("extra", {})
        add(f"PPO on the {extra.get('sim', '?')}, {extra.get('episodes', '?')} episodes ({path.name})",
            test[np.arange(n_rooms), tiles], 0, note=f"tiles {tiles.tolist()}")

    fidelity = None
    if args.surrogate_table:
        st = json.loads(args.surrogate_table.read_text())
        rs = np.array(st["rewards_db"])[:, 0]  # (m, tiles), search field
        m = rs.shape[0]
        rho = [spearmanr(rs[i, valid[i]], search[i, valid[i]])[0] for i in range(m)]
        picks = [np.flatnonzero(valid[i])[np.argmax(rs[i, valid[i]])] for i in range(m)]
        sub = np.arange(m)
        grid_m = [test[i, np.flatnonzero(valid[i])[np.argmax(search[i, valid[i]])]] for i in sub]
        fidelity = {"rooms": m, "spearman_median": float(np.median(rho)), "spearman_min": float(np.min(rho)),
                    "spearman_per_room": np.round(rho, 3).tolist(),
                    "mean_reward_surrogate_db": float(rs[valid[:m]].mean()),
                    "mean_reward_solver_db": float(search[:m][valid[:m]].mean()),
                    "mean_abs_difference_db": float(np.abs(rs - search[:m])[valid[:m]].mean()),
                    "argmax_same_tile": int(sum(picks[i] == np.flatnonzero(valid[i])[np.argmax(search[i, valid[i]])]
                                                for i in sub)),
                    "grid_search_on_solver_same_rooms_db": float(np.mean(grid_m)),
                    "oracle_same_rooms_db": float(oracle[:m].mean())}
        scores = [test[i, picks[i]] for i in sub]
        methods["grid search on the surrogate"] = {
            "evaluations": "64 on the surrogate", "score_db": float(np.mean(scores)), "ci95_db": ci95(scores),
            "fraction_of_oracle": float(np.mean(np.array(scores) / oracle[:m])),
            "regret_db": float(np.mean(oracle[:m] - np.array(scores))), "per_room": np.round(scores, 4).tolist(),
            "note": f"only the first {m} rooms"}
    add("oracle (best on the test fields)", oracle, "-")

    print(f"{n_rooms} rooms, {r.shape[1] - 1} test fields each; score = solver reward of the chosen tile (dB)")
    for name, v in methods.items():
        print(f"  {name:60s} evals {str(v['evaluations']):>18s}  {v['score_db']:.3f} ± {v['ci95_db']:.3f} dB  "
              f"{100 * v['fraction_of_oracle']:.1f} % of oracle  {v['note'] if v['note'].startswith('only') else ''}")
    rows, cols = np.divmod(np.arange(64), 8)
    on_edge = (rows % 7 == 0) | (cols % 7 == 0)
    classes = {"corner": np.isin(np.arange(64), CORNERS), "edge, not corner": on_edge & ~np.isin(np.arange(64), CORNERS),
               "interior": ~on_edge}
    by_class = {k: float(test[:, m][valid[:, m]].mean()) for k, m in classes.items()}
    print("field noise:", noise)
    print("mean reward by tile class (dB):", {k: round(v, 3) for k, v in by_class.items()})
    if fidelity:
        print("surrogate fidelity:", {k: v for k, v in fidelity.items() if k != "spearman_per_room"})
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        meta = {k: [str(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v
                for k, v in vars(args).items()}
        args.out.write_text(json.dumps({"args": meta, "methods": methods, "field_noise": noise, "reward_by_tile_class_db": by_class,
                                         "surrogate_fidelity": fidelity}, indent=1))
        print(f"wrote {args.out}")
    if args.figure:
        figure(args.figure, test, valid, methods, n_rooms)


if __name__ == "__main__":
    main()
