# Undervisited Radar — Rank the Next Roblox Breakout

[![Competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/helloESA/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/helloESA/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## What it does

For each simulated snapshot in `/input/<id>.in`, the program writes a ranked
shortlist of at most 10 eligible games (under 25,000 visits) it expects to
pass 100,000 visits within 30 days to `/output/<id>.out`, likeliest first —
or an empty list for a week that looks like nothing will break out.

## How it works

* Two gradient-boosted tree ensembles, fitted offline on the 12 public
  practice snapshots and shipped as fitted weights in `weights.json`:
  a classifier for P(breakout) and a regressor for the 30-day visit gain.
  The ranking blends both (probability rank + projected-total rank).
* 39 features per game from the eight snapshot fields: recent level,
  log-slopes over several windows, growth ratios, spike shape (biggest-day
  share, peak age, last-day jump), staying power (favorites share, session
  length), age, and exponential projections of the recent level.
* Week-kind gate: when the median week-over-week slope of established
  games falls below the fitted cut — the signature of a no-breakout week
  in the practice data — the answer is an empty list.
* List length is chosen per snapshot by maximising the expected checker
  score under a Poisson-binomial model of the breakout count, so quiet
  weeks get short lists and viral weeks get longer ones.
* Games older than 60 days are never picked: none broke out in any
  practice snapshot (0 of 868 eligible games).

Pure Python 3.13 standard library, deterministic, no network.

## Practice results (leave-one-snapshot-out)

Mean checker score 0.703 across the 12 practice snapshots; 11 of 12 pass
the 0.4 bar (all three no-breakout weeks answered empty, correctly).
Breakout weeks pass 8/9 at the 0.2 and 0.4 bars and 7/9 at 0.6.
