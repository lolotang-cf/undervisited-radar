# Undervisited Radar: Rank the Next Roblox Breakout

An offline program that reads one snapshot of Roblox game records and
writes the ranked shortlist of eligible games (under 25,000 total visits)
most likely to pass 100,000 visits within the following 30 days.

## Run

The grader runs it with no arguments: it reads the single case file in
`/input` (`<id>.in`) and writes `/output/<id>.out`. For local use:

```
python3 main.py <snapshot.in> <answer.out>
# or: python3 main.py < snapshot.in   (writes the answer to stdout)
```

Python 3.13, standard library only. Deterministic: no randomness, no
network, no clock in the output. One 340-game snapshot takes ~0.08 s
(the case cap is 2 s).

## Method

1. **Week kind from the platform drift.** The median last-7-days /
   first-7-days daily-visits ratio over the established games (25,000+
   visits, ineligible) tells what kind of week the snapshot is: viral
   weeks drift up (~1.20), normal weeks are flat (~1.00), quiet weeks
   drift down (~0.94), no-breakout weeks drift down hardest (~0.85).
   The kind is not written in the snapshot, but it shows in the data.

2. **Two linear models score every eligible game**, both fitted on the
   12 public practice snapshots (2,325 eligible games, 68 breakouts):
   - a logistic model on 22 features: sustained level, log growth
     slopes, spike-vs-baseline ratios, favorites share, session
     length, age, and a damped exponential projection of the next
     30 days;
   - a ridge model on the log 30-day gain, turned into a breakout
     probability with the residual spread.
   The final order is the average of the two models' rank positions.
   Each model alone is weaker than the pair (leave-one-snapshot-out
   at the 0.4 bar: logistic 80/96 and ridge 40/96 with the
   expected-score list policy; ensemble 88/96 with the fixed-k-by-kind
   list policy).

3. **List length follows the week kind**, because the score's
   denominator grows with the list: quiet weeks list 2, normal weeks
   5, viral weeks 10. A week that looks like a no-breakout week lists
   nothing: any pick scores 0 there, an empty list scores 1.

The main trap is the one-day spike: a game whose last days sit far
above its own median baseline, with the spike already falling, is
downweighted hard (spike ratio, trimmed level and trimmed slopes),
while steady growers and young launches with good favorites share and
session length are upweighted. A few games are flat at the snapshot
and only start rising afterwards; nothing in the snapshot shows those,
and no program can catch them.

## Validation (local, on the 13 public examples)

- Official checker + house scorer: **92/100** (12 of 13 cases pass;
  only practice case p01 fails — its two breakouts are a flat
  late-riser and a steady grower ranked 6th, unwinnable at the 0.4 bar
  for any reasonable list).
- Leave-one-snapshot-out cross-validation (train on 11, test the 12th):
  88/96 at the 0.4 bar; expected hidden score ≈ 82/100 by the final's
  bar mix (5 tests each at 0.2 / 0.4 / 0.6).
- Time-split backtest (train on the 7 snapshots dated 2025, test on
  the 5 dated 2026, no look-ahead): 32/40 at the 0.4 bar, including
  both no-breakout weeks correctly answered with an empty list.
- Worst single-case wall time 0.16 s (cap 2 s); two runs write
  byte-identical output; edge cases (empty snapshot, no eligible
  games, malformed JSON, 340-game snapshot) all exit 0 with valid JSON.

## Files

- `main.py` — the whole program (weights fitted on the practice
  snapshots are embedded as constants).
- `README.md` — this file.
- `LICENSE` — MIT.
