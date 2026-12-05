"""Undervisited Radar: rank the next Roblox breakout.

Reads one simulated snapshot per test from /input/<id>.in and writes a
ranked shortlist of at most 10 eligible game ids to /output/<id>.out.

Model, fitted offline on the 12 public practice snapshots and shipped as
fitted weights in weights.json (two gradient-boosted tree ensembles):

* a classifier estimates P(a game passes 100,000 visits within 30 days);
* a regressor estimates the game's visit gain over those 30 days, so the
  ranking can weigh probability against the size of the remaining gap.

Features come from the eight snapshot fields: recent level, log-slopes of
the daily counts (whole window, last 7 days, last 4 days, last 5 non-zero
days), growth ratios between recent and earlier windows, spike shape
(share of the biggest day, peak age, jump into the last day), staying
power (favorites share and average session length, which the simulation
ties to how long growth lasts), age, and exponential projections of the
recent level at several fixed growth rates.

Two snapshot-level decisions sit on top of the per-game scores:

* Week kind.  In a week where nothing breaks out the whole platform
  drifts down; the median week-over-week slope of established games
  (>= 25,000 visits) separates those weeks from breakout weeks on every
  practice snapshot, so below the fitted cut the answer is empty.
* List length.  Extra picks dilute the score, so the length is chosen
  per snapshot by maximising the expected checker score under a
  Poisson-binomial model of the breakout count built from the game's
  own probabilities (with a floor of one pick on a breakout-looking
  week).

Games older than 60 days never broke out in any practice snapshot
(0 of 868 eligible games), so they are never picked.
"""

import json
import math
import os
import sys

WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.json")
MAX_AGE_DAYS = 60
NONE_WEEK_SLOPE = 0.89
W = [1.0 / math.log2(i + 2) for i in range(10)]
IDEAL = [0.0] + [sum(W[:n]) for n in range(1, 11)]


def slope_log(d, start=0):
    pts = [(i, math.log(x)) for i, x in enumerate(d) if x > 0 and i >= start]
    if len(pts) < 3:
        return 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    if not den:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def game_features(g):
    d = g["daily_visits"]
    v = g["visits"]
    n = len(d)
    last1 = d[-1]
    last3 = sum(d[-3:]) / 3
    last7 = sum(d[-7:]) / 7
    first_span = max(1, n - 7)
    first7 = sum(d[:first_span]) / first_span
    prev3 = sum(d[-6:-3]) / 3 if n >= 6 else 0.0
    s7 = sum(d[-7:])
    mx7 = max(d[-7:]) if n >= 7 else max(d)
    fav = g["favorites"] / v if v else 0.0
    sess = g["avg_session_min"]
    days = g["days_since_release"]
    inc = sum(1 for a, b in zip(d[-7:], d[-6:]) if b > a) / 6 if n >= 7 else 0.0
    seg = d[-7:]
    peak_age = 6 - seg.index(max(seg)) if seg else 0
    med = sorted(d)[len(d) // 2]
    base = [
        math.log1p(v), math.log1p(last1), math.log1p(last3), math.log1p(last7),
        slope_log(d, n - 7), slope_log(d, 0),
        math.log((last3 + 10) / (prev3 + 10)), math.log((last7 + 10) / (first7 + 10)),
        fav * 100, sess, fav * sess / 10,
        min(days, 90), 1.0 if days <= 14 else 0.0, 1.0 if days <= 3 else 0.0,
        mx7 / (s7 + 1), last1 / (last7 + 1), peak_age, inc,
        sum(1 for x in d if x == 0), (max(d) / (med + 1)) if med else max(d),
        last3 / (mx7 + 1), math.log1p(100000 - v),
        slope_log(d, n - 4), math.log((last1 + 10) / (prev3 + 10)),
    ]

    def proj(r):
        rr = max(0.0, min(0.3, r))
        return v + last3 * sum((1 + rr) ** t for t in range(1, 31))

    pts = [(i, math.log(x)) for i, x in enumerate(d) if x > 0][-5:]
    if len(pts) >= 3:
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        den = sum((p[0] - mx) ** 2 for p in pts)
        s5 = sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else 0.0
    else:
        s5 = 0.0
    mean7 = s7 / 7
    var7 = sum((x - mean7) ** 2 for x in seg) / 7 if seg else 0.0
    cv7 = (var7 ** 0.5) / (mean7 + 1)
    mono = sum(1 for a, b in zip(d, d[1:]) if b >= a) / max(1, n - 1)
    extra = [
        math.log1p(proj(0.08)), math.log1p(proj(0.12)), math.log1p(proj(0.05)),
        s5, cv7, mono,
        last3 * 30 / max(1, (100000 - v)), (last1 * 30) / max(1, (100000 - v)),
        fav * 1000 * last3 / 1000, sess * fav,
        1.0 if days > 60 else 0.0,
        math.log1p(sum(d[-7:])), math.log1p(sum(d)),
        (d[-1] - d[-2]) / (d[-2] + 10) if n >= 2 else 0.0,
        (sum(d[-2:]) / 2) / (sum(d[-5:-2]) / 3 + 1) if n >= 5 else 0.0,
    ]
    return base + extra


def tree_raw(model, x):
    total = model["base"]
    for tree in model["trees"]:
        i = 0
        while True:
            nd = tree[i]
            if nd[0] == 1:
                total += nd[1]
                break
            v = x[nd[1]]
            if v != v:
                i = nd[4] if nd[3] else nd[5]
            elif v <= nd[2]:
                i = nd[4]
            else:
                i = nd[5]
    return total


def rank_pct(values):
    """Average-rank percentile in (0, 1], scipy rankdata / len."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    pct = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            pct[order[k]] = avg_rank / n
        i = j + 1
    return pct


def pb_dist(ps):
    dist = [1.0]
    for p in ps:
        nd = [0.0] * (len(dist) + 1)
        for i, d0 in enumerate(dist):
            nd[i] += d0 * (1 - p)
            nd[i + 1] += d0 * p
        dist = nd
    return dist


def expected_score(p_ranked, p_nonpick, k):
    if k == 0:
        return pb_dist(p_nonpick)[0]
    picks = p_ranked[:k]
    dist_b = pb_dist(p_nonpick)
    total = 0.0
    for i in range(k):
        others = [picks[j] for j in range(k) if j != i]
        dist_a = pb_dist(others) if others else [1.0]
        dist_t = [0.0] * (len(dist_a) + len(dist_b) - 1)
        for a, pa in enumerate(dist_a):
            if pa == 0.0:
                continue
            for b, pb in enumerate(dist_b):
                if pb:
                    dist_t[a + b] += pa * pb
        e = 0.0
        for t1, pr in enumerate(dist_t):
            if pr:
                e += pr / IDEAL[max(k, min(t1 + 1, 10))]
        total += W[i] * picks[i] * e
    return total


def established_slope_median(games):
    slopes = []
    for g in games:
        if g["visits"] < 25000:
            continue
        d = g["daily_visits"]
        if len(d) < 14:
            continue
        a = sum(d[:7]) / 7
        b = sum(d[7:]) / 7
        if a > 5:
            slopes.append(b / a)
    if len(slopes) < 10:
        return None
    slopes.sort()
    mid = len(slopes) // 2
    if len(slopes) % 2:
        return slopes[mid]
    return (slopes[mid - 1] + slopes[mid]) / 2


def rank_snapshot(games, weights):
    eligible = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        if g.get("days_since_release", 0) > MAX_AGE_DAYS:
            continue
        eligible.append(g)
    if not eligible:
        return []
    xs = [game_features(g) for g in eligible]
    probs = []
    totals = []
    for g, x in zip(eligible, xs):
        raw = tree_raw(weights["clf"], x)
        p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw))))
        gain = math.expm1(tree_raw(weights["reg"], x))
        probs.append(p)
        totals.append(g["visits"] + max(0.0, gain))
    rp = rank_pct(probs)
    rt = rank_pct(totals)
    key = [a + b for a, b in zip(rp, rt)]
    order = sorted(range(len(eligible)), key=lambda i: (-key[i], eligible[i]["id"]))
    slope_med = established_slope_median(games)
    if slope_med is not None and slope_med < NONE_WEEK_SLOPE:
        return []
    p_ranked = [probs[i] for i in order]
    best_k, best_e = 1, -1.0
    for k in range(1, 11):
        if k > len(order):
            break
        chosen = set(order[:k])
        p_nonpick = [probs[j] for j in range(len(eligible)) if j not in chosen]
        e = expected_score(p_ranked, p_nonpick, k)
        if e > best_e:
            best_e, best_k = e, k
    return [eligible[i]["id"] for i in order[:best_k]]


def main():
    env_in = os.environ.get("MAKEFUN_INPUT_DIR")
    env_out = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if env_in and env_out:
        in_dir, out_dir = env_in, env_out
    elif len(sys.argv) >= 3:
        in_dir, out_dir = sys.argv[1], sys.argv[2]
    elif os.path.isdir("/input"):
        in_dir, out_dir = "/input", "/output"
    else:
        in_dir, out_dir = "input", "output"
    with open(WEIGHTS_PATH, "r", encoding="utf-8") as fh:
        weights = json.load(fh)
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot["games"], weights)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
