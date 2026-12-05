#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout (make.fun).

Reads one snapshot of Roblox game records and writes the ranked shortlist
of eligible games (< 25,000 visits) most likely to pass 100,000 visits
within the following 30 days.

Method (fitted on the 12 public practice snapshots; see README.md):
  1. Week kind from the platform drift: the median last-7/first-7 daily
     ratio over the established (>= 25k visits) games. Viral weeks drift
     up (~1.2), normal weeks are flat (~1.0), quiet weeks drift down
     (~0.94) and no-breakout weeks drift down hardest (~0.85).
  2. Two linear models score every eligible game:
     - a logistic model on 22 features (sustained level, growth slopes,
       spike-vs-baseline ratios, favorites share, session length, age,
       and a damped exponential projection of the next 30 days);
     - a ridge model on the log 30-day gain, turned into a breakout
       probability with the residual spread.
     The final order is the average of the two models' rank positions
     (a rank ensemble: each model alone is weaker than the pair).
  3. List length follows the week kind, because the score's denominator
     grows with the list: quiet weeks list 2, normal weeks 5, viral
     weeks 10, and a week that looks like a no-breakout week lists
     nothing (any pick scores 0 there; an empty list scores 1).
  A one-day spike is the main trap: a game whose last days sit far above
  its own median baseline, with the spike already falling, is downweighted
  hard, while steady growers and young launches with good favorites share
  and session length are upweighted.

Interface: no arguments in the grader -- the case is the single file in
/input (<id>.in) and the answer goes to /output/<id>.out. For local use
it also takes `main.py <in> <out>` or reads stdin / writes stdout.
Standard library only, deterministic, no network, no randomness.
"""

import json
import math
import os
import statistics
import sys
import time

_T0 = time.time()
# Internal budget: half the 2 s case cap. The whole computation is ~0.05 s
# on a 340-game snapshot; the guard only fires on a pathological input.
_BUDGET = 0.8

LOG_MU = [4.71223, -2.88567, 0.0155942, 0.0162936, 0.601462, 1.14266, 0.719861, -2.98946, 13.88, 3.57277, 0.143656, -2.80702, 1.00545, 0.246005, 0.353525, 11.9316, 0.136041, 0.151329, 0.0559799, 0.422866, 0.0161143, 0.0165537]
LOG_SD = [1.54611, 1.12119, 0.152121, 0.101134, 1.71392, 0.647006, 0.207242, 0.526292, 7.67515, 1.58174, 0.35074, 1.33792, 0.138133, 0.255202, 0.140976, 4.02776, 0.644324, 0.65435, 0.424413, 0.12334, 0.149664, 0.0988629]
LOG_W = [0.907803, 0.987038, -0.227378, 0.473325, -0.0555583, -1.54122, -0.00340602, 0.709717, 0.182779, -0.291356, 0.363763, -0.0736904, 0.906217, -0.13515, 0.621069, 0.629151, -0.269144, -0.208111, 1.33188, 0.457047, -0.370965, 0.378339]
LOG_B = -4.49201

RID_MU = [4.63217, 4.52536, 4.57619, 0.0102261, 0.0105923, 0.0155942, 0.601462, 1.14266, 0.719861, 5.4628, -2.95974, -2.98946, 13.88, 3.57277, 0.143656, 0.0134234, 1.00545, 0.246005, 0.353525, 11.9316, 11.447]
RID_SD = [1.46714, 1.42101, 1.46909, 0.111804, 0.0941356, 0.152121, 1.71392, 0.647006, 0.207242, 4.71219, 1.03714, 0.526292, 7.67515, 1.58174, 0.35074, 0.10137, 0.138133, 0.255202, 0.140976, 4.02776, 0.0714767]
RID_W = [1.07575, 0.396103, -0.0235306, -0.247782, 0.549341, 0.135511, 0.0807113, -0.150307, 0.127914, -0.120733, -0.0260121, 0.0687191, 0.0500447, -0.128607, 0.0974673, -0.182711, 0.123917, -0.035783, 0.231842, 0.287674, -0.0212093]
RID_B = 8.00947
RID_SIGMA = 0.638419

# Week-kind cutoffs on the platform drift (midpoints of the gaps between
# the kinds in the practice snapshots).
DRIFT_NONE_MAX = 0.892
DRIFT_QUIET_MAX = 0.985
DRIFT_NORMAL_MAX = 1.116
K_BY_KIND = (0, 2, 5, 10)  # none, quiet, normal, viral


def _ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _features(g, drift):
    """Both models' feature vectors for one game, from its snapshot record."""
    d = g.get("daily_visits") or []
    n = len(d)
    v = g.get("visits") or 0
    fav = g.get("favorites") or 0
    sess = g.get("avg_session_min") or 0.0
    age = g.get("days_since_release") or 1
    pos = [x for x in d if x > 0]
    nz = len(pos)
    med = statistics.median(pos) if pos else 0.0
    mx = max(d) if d else 0
    imx = d.index(mx) if d else 0
    L1 = float(d[-1]) if d else 0.0
    L3 = sum(d[-3:]) / 3.0 if d else 0.0
    L7 = sum(d[-7:]) / 7.0 if d else 0.0
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else L3
    # log-slopes on the nonzero days only (leading zeros are pre-release)
    idx7 = [i for i in range(max(0, n - 7), n) if d[i] > 0]
    slope7 = _ols_slope([float(i) for i in idx7],
                        [math.log(d[i]) for i in idx7]) if len(idx7) >= 2 else 0.0
    idx14 = [i for i in range(n) if d[i] > 0]
    slope14 = _ols_slope([float(i) for i in idx14],
                         [math.log(d[i]) for i in idx14]) if len(idx14) >= 2 else 0.0
    spike = (mx / med) if med > 0 else 0.0
    after = d[imx + 1:]
    post = (sum(after) / len(after) / mx) if after and mx > 0 else 1.0
    accel = math.log((L3 + 1.0) / (prev3 + 1.0))
    need = max(1, 100000 - v)
    fav_share = fav / max(1, v)
    # spike-trimmed series, two variants (cap, and replace-by-median)
    cap = 3.0 * med if med > 0 else float("inf")
    trim_cap = [min(float(x), cap) for x in d]
    trim_med = [med if med > 0 and x > 3 * med else float(x) for x in d]
    L3t = sum(trim_cap[-3:]) / 3.0 if d else 0.0
    L7t = sum(trim_cap[-7:]) / 7.0 if d else 0.0
    tidx = [i for i in range(max(0, n - 7), n) if trim_cap[i] > 0]
    slope7t = _ols_slope([float(i) for i in tidx],
                         [math.log(trim_cap[i]) for i in tidx]) if len(tidx) >= 2 else 0.0
    tidx14 = [i for i in range(n) if trim_cap[i] > 0]
    slope14t = _ols_slope([float(i) for i in tidx14],
                          [math.log(trim_cap[i]) for i in tidx14]) if len(tidx14) >= 2 else 0.0
    if nz >= 2:
        first_nz = next(i for i, x in enumerate(d) if x > 0)
        last_nz = max(i for i, x in enumerate(d) if x > 0)
        ramp = math.log((d[last_nz] + 1.0) / (d[first_nz] + 1.0)) / max(1, last_nz - first_nz)
    else:
        ramp = 0.0
    # damped exponential projection of the next 30 days (median-trimmed)
    tidx = [i for i in range(max(0, n - 7), n) if trim_med[i] > 0]
    r = _ols_slope([float(i) for i in tidx],
                   [math.log(trim_med[i]) for i in tidx]) if len(tidx) >= 2 else 0.0
    r = max(-0.05, min(0.22, r))
    level = sum(trim_med[-3:]) / 3.0 if d else 0.0
    proj = 0.0
    lvl, rr = level, r
    for _ in range(30):
        lvl *= math.exp(rr)
        proj += lvl
        rr *= 0.97
    log_drift = math.log(max(drift, 0.5))
    log_feat = [
        math.log1p(L3),
        math.log(L3 / (need / 30.0) + 0.01),
        slope7,
        slope14,
        accel,
        math.log1p(spike),
        post,
        math.log(fav_share + 0.005),
        min(sess, 40.0),
        math.log(max(1, age)),
        1.0 if age <= 5 else 0.0,
        math.log(proj / need + 0.01),
        drift,
        v / 25000.0,
        L1 / (L3 * 3.0 + 1.0),
        float(nz),
        math.log((L3 + 1.0) / (med + 1.0)),
        math.log((L1 + 1.0) / (med + 1.0)),
        math.log((L3t + 1.0) / (med + 1.0)),
        max(d[-3:]) / (sum(d[-3:]) + 1.0) if d else 0.0,
        slope7 - log_drift / 7.0,
        slope14 - log_drift / 14.0,
    ]
    rid_feat = [
        math.log1p(L3t),
        math.log1p(L7t),
        math.log1p(med),
        slope7t,
        slope14t,
        slope7,
        accel,
        math.log1p(spike),
        post,
        float(13 - imx),
        math.log(L3t / (need / 30.0) + 0.01),
        math.log(fav_share + 0.005),
        min(sess, 40.0),
        math.log(max(1, age)),
        1.0 if age <= 5 else 0.0,
        ramp,
        drift,
        v / 25000.0,
        L1 / (L3 * 3.0 + 1.0),
        float(nz),
        math.log(need),
    ]
    return log_feat, rid_feat, need


def _score(snapshot):
    games = snapshot.get("games") or []
    # Platform drift from the established games (the week kind).
    ratios = []
    for g in games:
        if (g.get("visits") or 0) < 25000:
            continue
        d = g.get("daily_visits") or []
        if len(d) < 7:
            continue
        a = sum(d[:7]) / 7.0
        b = sum(d[-7:]) / 7.0
        if a > 0:
            ratios.append(b / a)
    drift = statistics.median(ratios) if ratios else 1.0
    if drift < DRIFT_NONE_MAX:
        kind = 0
    elif drift < DRIFT_QUIET_MAX:
        kind = 1
    elif drift < DRIFT_NORMAL_MAX:
        kind = 2
    else:
        kind = 3
    k = K_BY_KIND[kind]
    if k == 0:
        return []
    scored = []
    for g in games:
        v = g.get("visits")
        gid = g.get("id")
        if v is None or gid is None or v >= 25000:
            continue
        lf, rf, need = _features(g, drift)
        s_log = LOG_B + sum(w * (x - m) / s for w, x, m, s in zip(LOG_W, lf, LOG_MU, LOG_SD))
        pred = RID_B + sum(w * (x - m) / s for w, x, m, s in zip(RID_W, rf, RID_MU, RID_SD))
        p_rid = _norm_cdf((pred - math.log(need)) / RID_SIGMA)
        scored.append((gid, s_log, p_rid))
    if not scored:
        return []
    if time.time() - _T0 > _BUDGET:
        # Pathological input: fall back to the logistic order alone.
        scored.sort(key=lambda t: -t[1])
        return [gid for gid, _, _ in scored[:k]]
    order_log = sorted(range(len(scored)), key=lambda i: -scored[i][1])
    order_rid = sorted(range(len(scored)), key=lambda i: -scored[i][2])
    pos_log = {idx: r for r, idx in enumerate(order_log)}
    pos_rid = {idx: r for r, idx in enumerate(order_rid)}
    order = sorted(range(len(scored)),
                   key=lambda i: (pos_log[i] + pos_rid[i], -scored[i][1], scored[i][0]))
    return [scored[i][0] for i in order[:k]]


def _read_input():
    """Return (snapshot, out_path or None). Grader: /input/<id>.in -> /output/<id>.out."""
    if len(sys.argv) >= 3:
        with open(sys.argv[1], "r", encoding="utf-8") as fh:
            return json.load(fh), sys.argv[2]
    in_dir = "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    except OSError:
        names = []
    if names:
        cid = names[0][:-3]
        with open(os.path.join(in_dir, names[0]), "r", encoding="utf-8") as fh:
            return json.load(fh), os.path.join(out_dir, cid + ".out")
    return json.load(sys.stdin), None


def main():
    out_path = sys.argv[2] if len(sys.argv) >= 3 else None
    try:
        snapshot, out_path = _read_input()
        ranked = _score(snapshot)
    except Exception:
        ranked = []
        try:
            names = sorted(fn for fn in os.listdir("/input") if fn.endswith(".in"))
            if names:
                out_path = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"),
                                        names[0][:-3] + ".out")
        except OSError:
            pass
    text = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"
    try:
        if out_path:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(text)
        else:
            sys.stdout.write(text)
    except OSError:
        # Last resort: the answer must still go somewhere.
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
