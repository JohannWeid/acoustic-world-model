"""Summary and decision of step 2.12 on made-up scores, and the trial of the estimated target on made-up signals."""
import sys
from pathlib import Path

import numpy as np
import pytest

from synthetic import FS, syllables

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_reference as cr  # noqa: E402
import real_recordings as rr  # noqa: E402

ROOMS = [f"room{k:02d}" for k in range(8)]


def made_up(lead, spread=0.1, slow_rooms=6, seed=0):
    """Rows and scores in which the network leads both filters by `lead[group]` dB in the seconds 11 to 20."""
    rng, rows, scores = np.random.default_rng(seed), [], []
    for g, v in lead.items():
        for room in ROOMS[: slow_rooms if g == "slow" else None]:
            shift = rng.normal(0, spread)
            for _ in range(7):
                network = np.full((4, 20), 1.0) + rng.normal(0, 0.05, (4, 20))
                network[:, 3] = np.nan if len(rows) % 7 == 0 else 1.0  # a pause
                late = np.where(np.arange(20) >= 10, v + shift, 5.0)  # the first ten seconds do not count
                rows.append({"room": room, "group": g})
                scores.append({"": {"input": [[3.0] * 20], rr.NETWORK: network.tolist(), rr.FILTERS[0]: [(network.mean(0) - late).tolist()], rr.FILTERS[1]: (network - late).tolist()}})
    return rows, scores


@pytest.mark.parametrize("lead, first, second, third, holds", [
    ({"standing": -1.0, "slow": 0.1, "brisk": 0.5}, "confirmed", "confirmed", "confirmed", True),
    ({"standing": 0.5, "slow": 0.5, "brisk": 0.5}, "open", "confirmed", "contradicted", False),
    ({"standing": -1.0, "slow": -0.8, "brisk": -0.4}, "confirmed", "contradicted", "confirmed", False),
    ({"standing": -0.1, "slow": 0.0, "brisk": 0.1}, "open", "open", "open", False),
])
def test_decision_follows_the_rules(lead, first, second, third, holds):
    rows, scores = made_up(lead, spread=0.02 if lead["brisk"] != 0.1 else 0.2)
    s = rr.summarise(rows, scores)
    v = rr.verdict(s)
    assert [q["both"] for q in list(v.values())[:3]] == [first, second, third] and v["step 2.11 holds in real recordings"] is holds
    for g in lead:
        assert s["groups"][g]["lead"][rr.FILTERS[1]]["late"][0] == pytest.approx(lead[g], abs=0.3)
    assert s["lead differs"]["brisk minus slow"][rr.FILTERS[0]]["rooms"] == 6 and s["lead differs"]["brisk minus standing"][rr.FILTERS[0]]["rooms"] == 8
    rr.show(s)


def test_what_else_differs_between_the_groups():
    rows, scores = made_up({"standing": -1.0, "slow": 0.5, "brisk": 0.5}, spread=0.0)
    for r in rows:
        r["quiet"], r["distance"] = {"standing": -30.0, "slow": -28.0, "brisk": -25.0}[r["group"]], 2.0
    scores[0][""][rr.FILTERS[0]][0][15] = -6.0
    moves = [None if r["group"] == "standing" else np.r_[np.zeros(30), np.full(120, 0.1 if r["group"] == "slow" else 0.4)] for r in rows]
    q = rr.look(rows, scores, moves)
    d = q["differs"]["brisk minus standing"]
    assert d["quietest frames (dB)"][0] == pytest.approx(5) and d["distance (m)"][0] == pytest.approx(0)
    assert d[f"{rr.NETWORK}, gain"][0] == pytest.approx(0, abs=0.1) and d[f"{rr.FILTERS[1]}, gain"][0] == pytest.approx(-1.5, abs=0.1)
    assert q["seconds more than 5 dB below the input"][rr.FILTERS[0]][0] == 1 and q["seconds more than 5 dB below the input"][rr.FILTERS[1]][0] == 0
    assert q["movement"]["slow"]["share of the time below 0.03 m/s"] == pytest.approx(0.2) and q["movement"]["brisk"]["mean speed"] == pytest.approx(0.32)
    rr.show_look(q)


def test_only_checked_recordings_of_rooms_with_enough_of_them_are_scored():
    good = {"place": 0.9, "quiet": -20.0}
    rows = [{"room": "a", "group": "brisk", **good}] * 6 + [{"room": "a", "group": "brisk", "place": 0.4, "quiet": -20.0}, {"room": "a", "group": "brisk", "place": 0.9, "quiet": -14.0}]
    rows += [{"room": "b", "group": "brisk", **good}] * 5 + [{"room": "b", "group": "standing", **good}] * 6
    kept = rr.usable(rows)
    assert len(kept) == 12 and {(r["room"], r["group"]) for r in kept} == {("a", "brisk"), ("b", "standing")}


def test_gaps_lie_in_the_quiet_moments():
    d = syllables(seconds=20)
    keep = cr.present(d)
    assert 0.08 < 1 - keep.mean() < 0.14
    assert np.mean(d[~keep] ** 2) < np.mean(d**2)


def test_published_direct_sound_is_only_slightly_wrong():
    d = syllables(seconds=4)
    p = cr.published(d, np.random.default_rng(0))
    c = np.correlate(p[FS : FS + 4000], d[FS - 50 : FS + 4050], "valid")
    assert len(p) == len(d) and abs(50 - np.argmax(c[::-1]) - 0) <= 12 and not np.allclose(p, d)


def test_summary_of_the_trial():
    rng, items = np.random.default_rng(1), []
    for _ in range(4):
        item = []
        for v in cr.SPEEDS:
            for case in cr.CASES:
                true = np.outer([0, 1.5, 1.0, 1.2], np.ones(20)) + rng.normal(0, 0.3, (4, 1))
                q = {"case": case, "speed": v, "scores": {ref: (true + 0.05 * k * np.array([[0], [1], [0], [0]])).tolist() for k, ref in enumerate(cr.REFERENCES)}, "target": [17.0] * 20}
                if case in ("high-pass", "noise"):
                    q["right pair"] = (1.0, -25.0)
                if case == "high-pass":
                    q["direct sound 5 ms late"], q["direct sound of 7 s earlier"] = (0.0, -25.0), (0.1, -25.0)
                item.append(q)
        items.append(item)
    s = cr.summarise(items)
    lead = s["lead"]["clean"][cr.METHODS[2]]["estimated"]
    assert lead["minus true"] == pytest.approx([0.05] * 3) and min(lead["correlation"]) > 0.999
    assert s["checks"]["right pair, noise"]["pass by place"] == 12 and s["checks"]["direct sound 5 ms late, high-pass"]["pass by place"] == 0
    cr.show(s)
