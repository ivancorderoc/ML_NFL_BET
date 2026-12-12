"""Optuna (TPE sampler, median pruning) against the coarse-to-fine random search.

Same budget per model, same expanding-season folds (validation 2016-2019), same test (2020 onward),
on the deployed feature set (lines + Elo). Takes about 4 minutes on 2 cores.

Run from anywhere: python experiments/optuna_vs_coarse_fine.py
"""
import sys
import time
import warnings
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
warnings.filterwarnings("ignore")

import features as F
import train_v2 as T

g = F.build(F.load_games(SRC / "data" / "raw" / "nflverse_games.csv"))
d = g[g.played & (g.home_score != g.away_score) & (g.season >= 2002)]
train, test = d[d.season < 2020], d[d.season >= 2020]
feats = ["spread_home", "total_line", "home_implied", "away_implied", "elo_diff", "elo_prob"]
budget = {"logreg": (20, 15), "lgbm": (40, 25), "catboost": (20, 12)}  # coarse + fine; Optuna gets the sum

print(f"{'model':9s} {'method':12s} {'CV logloss':>10s} {'test acc':>9s} {'test ll':>8s} {'time':>6s}")
for kind, (n_coarse, n_fine) in budget.items():
    for method in ("coarse-fine", "optuna"):
        t0 = time.time()
        if method == "optuna":
            best, trials = T.search_optuna(kind, train, feats, n_coarse + n_fine, lambda s: None)
        else:
            best, trials = T.search(kind, train, feats, n_coarse, n_fine, lambda s: None)
        m = T.make_model(kind, best["params"]).fit(train[feats], train.home_win)
        t = T.metrics(test.home_win, m.predict_proba(test[feats])[:, 1])
        print(f"{kind:9s} {method:12s} {best['logloss']:10.4f} {t['accuracy']:9.3f} {t['log_loss']:8.4f} {time.time() - t0:5.0f}s")
