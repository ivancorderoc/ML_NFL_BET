"""Two questions on the same split (train to 2019, test 2020 onward):

1. Do injuries (a backup QB starting, starters listed Out or Doubtful) add anything once
   the betting line and Elo are in?
2. Team identity: label encoding, one-hot encoding or CatBoost's native categoricals?

Run from anywhere: python experiments/injuries_and_team_encoding.py   (downloads injury reports and snap counts)
"""
import sys
import warnings
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

import features as F
import injuries as I
import train_v2 as T

g = F.build(F.load_games(SRC / "data" / "raw" / "nflverse_games.csv"))

# backup QB
qbs = I.usual_qb(g)
for side in ("home", "away"):
    part = qbs[qbs.side == side][["game_id", "qb_backup"]].rename(columns={"qb_backup": f"{side}_qb_backup"})
    g = g.merge(part, on="game_id", how="left")

# starters out
seasons = list(range(2012, int(g.season.max()) + 1))
flagged = I.with_starter_flag(I.load_reports(seasons), I.load_snap_shares(seasons))
print(f"injury listings matched to snap counts: {flagged.avg_share.notna().mean():.0%}")
counts = I.starters_out_counts(flagged)
g["week"] = g.week.astype(int)
for side, col in (("home", "home_team"), ("away", "away_team")):
    g = g.merge(counts.rename(columns={"team": col, "starters_out": f"{side}_starters_out"}), on=["season", "week", col], how="left")
    g[f"{side}_starters_out"] = g[f"{side}_starters_out"].fillna(0)
g["starters_out_diff"] = g.home_starters_out - g.away_starters_out
g["qb_backup_diff"] = g.home_qb_backup - g.away_qb_backup

d = g[g.played & (g.home_score != g.away_score) & (g.season >= 2012)].copy()
train, test = d[d.season < 2020], d[d.season >= 2020]
base = ["spread_home", "total_line", "home_implied", "away_implied", "elo_diff", "elo_prob"]
inj = ["home_qb_backup", "away_qb_backup", "qb_backup_diff", "home_starters_out", "away_starters_out", "starters_out_diff"]

print(f"\n## 1. Injuries (logistic regression, {len(train)} train / {len(test)} test games)")
for name, fs in [("lines + Elo (deployed)", base), ("+ injuries", base + inj),
                 ("no market: Elo", ["elo_diff", "elo_prob"]), ("no market: Elo + injuries", ["elo_diff", "elo_prob"] + inj)]:
    ll, acc = T.cv_score("logreg", {"C": 0.1}, train, fs)
    m = T.make_model("logreg", {"C": 0.1}).fit(train[fs], train.home_win)
    t = T.metrics(test.home_win, m.predict_proba(test[fs])[:, 1])
    print(f"  {name:28s} CV ll {ll:.4f} acc {acc:.3f} | test acc {t['accuracy']:.3f} ll {t['log_loss']:.4f}")

d["home_cover"] = np.where(d.result == d.spread_home, np.nan, (d.result > d.spread_home).astype(float))
print("\n  home win % / home covers the spread %  (games)")
for lab, mask in [("all", d.index == d.index), ("home starts a backup QB", d.home_qb_backup == 1),
                  ("away starts a backup QB", d.away_qb_backup == 1), ("home missing 3+ more starters", d.starters_out_diff >= 3),
                  ("away missing 3+ more starters", d.starters_out_diff <= -3)]:
    s = d[mask]
    print(f"    {lab:32s} {s.home_win.mean():.3f} / {s.home_cover.mean():.3f}  ({len(s)})")

print("\n## 2. Team identity (train 2002-2019, test 2020 onward)")
d2 = g[g.played & (g.home_score != g.away_score) & (g.season >= 2002)].copy()
tr, te = d2[d2.season < 2020].copy(), d2[d2.season >= 2020].copy()
enc = LabelEncoder().fit(pd.concat([d2.home_team, d2.away_team]))
for df in (tr, te):
    df["home_lbl"], df["away_lbl"] = enc.transform(df.home_team), enc.transform(df.away_team)


def run(name, model, cols):
    model.fit(tr[cols], tr.home_win)
    t = T.metrics(te.home_win, model.predict_proba(te[cols])[:, 1])
    print(f"  {name:46s} test acc {t['accuracy']:.3f} ll {t['log_loss']:.4f}")


num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
cat = dict(verbose=0, random_seed=42, thread_count=2, allow_writing_files=False, depth=4, iterations=400, learning_rate=0.03)
run("logistic, lines + Elo, no team", T.make_model("logreg", {"C": 0.1}), base)
run("logistic + teams label-encoded (as numbers)", T.make_model("logreg", {"C": 0.1}), base + ["home_lbl", "away_lbl"])
run("logistic + teams one-hot", make_pipeline(ColumnTransformer([("num", num, base), ("team", OneHotEncoder(handle_unknown="ignore"), ["home_team", "away_team"])]),
                                              LogisticRegression(C=0.1, max_iter=3000)), base + ["home_team", "away_team"])
run("teams one-hot only, no lines or Elo", make_pipeline(ColumnTransformer([("team", OneHotEncoder(handle_unknown="ignore"), ["home_team", "away_team"])]),
                                                         LogisticRegression(C=0.1, max_iter=3000)), ["home_team", "away_team"])
run("CatBoost + teams label-encoded", CatBoostClassifier(**cat), base + ["home_lbl", "away_lbl"])
run("CatBoost + teams as native categoricals", CatBoostClassifier(**cat, cat_features=["home_team", "away_team"]), base + ["home_team", "away_team"])
