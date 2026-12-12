"""Do rest days and the kickoff slot add anything once the betting line and Elo are in?

Run from anywhere: python experiments/rest_and_kickoff.py
"""
import sys
import warnings
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, features as F, train_v2 as T
g = F.build(F.load_games(SRC / 'data' / 'raw' / 'nflverse_games.csv'))
d = g[g.played & (g.home_score != g.away_score) & (g.season >= 2002)].copy()
WEST = {"SEA", "SF", "LAR", "LAC", "LVR", "ARI"}  # Pacific or Mountain-ish road teams
hour = pd.to_numeric(d.gametime.str[:2], errors="coerce")  # kickoff, US Eastern
d["short_week_home"] = (d.home_rest <= 4).astype(int); d["short_week_away"] = (d.away_rest <= 4).astype(int)
d["off_bye_home"] = (d.home_rest >= 13).astype(int); d["off_bye_away"] = (d.away_rest >= 13).astype(int)
d["thursday"] = (d.weekday == "Thursday").astype(int)
d["primetime"] = (hour >= 19).astype(int)
d["west_early_away"] = (d.away_team.isin(WEST) & (hour <= 13)).astype(int)   # west-coast team at 1 pm ET
d["east_late_away"] = (~d.away_team.isin(WEST) & d.home_team.isin(WEST)).astype(int)
train, test = d[d.season < 2020], d[d.season >= 2020]
base = ["spread_home", "total_line", "home_implied", "away_implied", "elo_diff", "elo_prob"]
rest = ["home_rest", "away_rest", "rest_diff", "short_week_home", "short_week_away", "off_bye_home", "off_bye_away"]
time = ["thursday", "primetime", "west_early_away", "east_late_away"]
for name, fs in [("deployed (lines + Elo)", base), ("+ rest", base + rest), ("+ kickoff time", base + time), ("+ both", base + rest + time),
                 ("no market: Elo only", ["elo_diff", "elo_prob"]), ("no market: Elo + rest + time", ["elo_diff", "elo_prob"] + rest + time)]:
    ll, acc = T.cv_score("logreg", {"C": 0.1}, train, fs)
    m = T.make_model("logreg", {"C": 0.1}).fit(train[fs], train.home_win)
    t = T.metrics(test.home_win, m.predict_proba(test[fs])[:, 1])
    print(f"{name:30s} CV ll {ll:.4f} acc {acc:.3f} | test acc {t['accuracy']:.3f} ll {t['log_loss']:.4f}")
# Raw effects, no model: does rest or slot move results against the spread?
d["home_cover"] = (d.home_score - d.away_score > d.spread_home).astype(float)
d.loc[d.home_score - d.away_score == d.spread_home, "home_cover"] = np.nan
print("\nhome win % / home covers spread %  (n)")
for lab, mask in [("all games", d.index == d.index), ("home rested more by 3+ days", d.rest_diff >= 3), ("away rested more by 3+ days", d.rest_diff <= -3),
                  ("home off a bye", d.off_bye_home == 1), ("away off a bye", d.off_bye_away == 1), ("Thursday", d.thursday == 1),
                  ("west-coast away team at 1 pm ET", d.west_early_away == 1), ("prime time", d.primetime == 1)]:
    x = d[mask]
    print(f"  {lab:34s} {x.home_win.mean():.3f} / {x.home_cover.mean():.3f}  ({len(x)})")
