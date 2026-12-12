"""Siker-bet model v2: leak-free training with a season-based split.

    python train_v2.py                # full run on data/raw/nflverse_games.csv, writes model/v2/
    python train_v2.py --refresh      # download the latest games with nflreadpy first
    python train_v2.py --quick        # fewer search trials
    python train_v2.py --search coarse-fine   # wide random search, then a narrow one (default: optuna)

Split
    seasons 1999-2001  Elo warm-up only, never trained on
    seasons 2002-2019  training; tuning uses expanding folds that validate on 2016, 2017, 2018, 2019
    seasons 2020-      test, used once at the end
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import optuna
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from scipy.stats import loguniform, randint, uniform

import features as F

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent
OUT = ROOT / "model" / "v2"
RNG = 42
TRAIN_FROM, TEST_FROM = 2002, 2020
CV_SEASONS = [2016, 2017, 2018, 2019]

# The app cannot know rest days or the playoff round, so the deployed model leaves them out
APP_FEATURES = [f for f in F.FEATURES if f not in ("home_rest", "away_rest", "rest_diff", "playoff")]


def metrics(y, p):
    return {"accuracy": accuracy_score(y, p > 0.5), "log_loss": log_loss(y, p),
            "brier": brier_score_loss(y, p), "auc": roc_auc_score(y, p)}


def fmt(m):
    return f"acc {m['accuracy']:.3f} · logloss {m['log_loss']:.4f} · brier {m['brier']:.4f} · auc {m['auc']:.3f}"


# ---------------------------------------------------------------- models

def make_model(kind, params):
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(C=params["C"], max_iter=2000))
    if kind == "lgbm":
        return lgb.LGBMClassifier(random_state=RNG, verbose=-1, n_jobs=2, subsample_freq=1, **params)
    if kind == "catboost":
        return CatBoostClassifier(random_seed=RNG, verbose=0, thread_count=2, allow_writing_files=False, **params)
    raise ValueError(kind)


COARSE = {
    "logreg": {"C": loguniform(1e-4, 1e2)},
    "lgbm": {"learning_rate": loguniform(0.003, 0.2), "n_estimators": randint(100, 1500),
             "num_leaves": randint(3, 64), "min_child_samples": randint(10, 400),
             "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.3, 0.7),
             "reg_lambda": loguniform(1e-3, 30)},
    "catboost": {"learning_rate": loguniform(0.005, 0.2), "iterations": randint(150, 900),
                 "depth": randint(2, 9), "l2_leaf_reg": loguniform(0.5, 50)},
}
INT_PARAMS = {"n_estimators", "num_leaves", "min_child_samples", "iterations", "depth"}
LOG_PARAMS = {"C", "learning_rate", "reg_lambda", "l2_leaf_reg"}


def fine_space(top_params):
    """Narrow each parameter to the range spanned by the best coarse trials, padded a little."""
    space = {}
    for k in top_params[0]:
        vals = np.array([p[k] for p in top_params], dtype=float)
        lo, hi = vals.min(), vals.max()
        if k in INT_PARAMS:
            pad = max(1, int(0.15 * (hi - lo)) + 1)
            space[k] = randint(max(1 if k != "depth" else 2, int(lo) - pad), int(hi) + pad + 1)
        elif k in LOG_PARAMS:
            space[k] = loguniform(lo / 1.5, hi * 1.5)
        else:
            lo, hi = max(0.05, lo - 0.05), min(1.0, hi + 0.05)
            space[k] = uniform(lo, max(hi - lo, 1e-3))
    return space


def cv_score(kind, params, d, feats, trial=None):
    """Expanding-window CV: train on every season before the validation season.
    With an Optuna trial, reports after each fold so bad trials stop early."""
    losses, accs = [], []
    for i, s in enumerate(CV_SEASONS):
        tr, va = d[d.season < s], d[d.season == s]
        m = make_model(kind, params).fit(tr[feats], tr.home_win)
        p = m.predict_proba(va[feats])[:, 1]
        losses.append(log_loss(va.home_win, p))
        accs.append(accuracy_score(va.home_win, p > 0.5))
        if trial is not None:
            trial.report(float(np.mean(losses)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(losses)), float(np.mean(accs))


OPTUNA_SPACE = {
    "logreg": lambda t: {"C": t.suggest_float("C", 1e-4, 1e2, log=True)},
    "lgbm": lambda t: {"learning_rate": t.suggest_float("learning_rate", 0.003, 0.2, log=True),
                       "n_estimators": t.suggest_int("n_estimators", 100, 1500),
                       "num_leaves": t.suggest_int("num_leaves", 3, 64),
                       "min_child_samples": t.suggest_int("min_child_samples", 10, 400),
                       "subsample": t.suggest_float("subsample", 0.5, 1.0),
                       "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1.0),
                       "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 30, log=True)},
    "catboost": lambda t: {"learning_rate": t.suggest_float("learning_rate", 0.005, 0.2, log=True),
                           "iterations": t.suggest_int("iterations", 150, 900),
                           "depth": t.suggest_int("depth", 2, 8),
                           "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 0.5, 50, log=True)},
}


def search_optuna(kind, d, feats, n_trials, log):
    """TPE sampler, same space and folds as the coarse-to-fine search; a median pruner
    stops a trial once its running CV loss is worse than the median after the first fold."""
    accs = {}

    def objective(trial):
        ll, acc = cv_score(kind, OPTUNA_SPACE[kind](trial), d, feats, trial)
        accs[trial.number] = acc
        return ll

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RNG),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = len(study.trials) - len(done)
    log(f"  {kind:8s} optuna {n_trials:3d} trials in {time.time() - t0:5.0f}s · {pruned} pruned · best logloss {study.best_value:.4f} acc {accs[study.best_trial.number]:.3f}")
    trials = [{"stage": "optuna" if t in done else "pruned", "params": t.params,
               "logloss": t.value if t in done else np.nan, "acc": accs.get(t.number, np.nan)} for t in study.trials]
    best = {"stage": "optuna", "params": study.best_params, "logloss": study.best_value, "acc": accs[study.best_trial.number]}
    return best, trials


def search(kind, d, feats, n_coarse, n_fine, log):
    trials = []
    for stage, space, n in (("coarse", COARSE[kind], n_coarse), ("fine", None, n_fine)):
        if stage == "fine":
            best = sorted(trials, key=lambda t: t["logloss"])[:5]
            space = fine_space([t["params"] for t in best])
        t0 = time.time()
        for params in ParameterSampler(space, n_iter=n, random_state=RNG + (stage == "fine")):
            params = {k: (int(v) if k in INT_PARAMS else float(v)) for k, v in params.items()}
            ll, acc = cv_score(kind, params, d, feats)
            trials.append({"stage": stage, "params": params, "logloss": ll, "acc": acc})
        best = min(trials, key=lambda t: t["logloss"])
        stage_best = min((t for t in trials if t["stage"] == stage), key=lambda t: t["logloss"])
        log(f"  {kind:8s} {stage:6s} {n:3d} trials in {time.time() - t0:5.0f}s · stage best logloss {stage_best['logloss']:.4f} acc {stage_best['acc']:.3f} · overall best {best['logloss']:.4f}")
    return min(trials, key=lambda t: t["logloss"]), trials


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="download the latest games with nflreadpy")
    ap.add_argument("--search", choices=["optuna", "coarse-fine"], default="optuna")
    args = ap.parse_args()
    n_coarse = {"logreg": 20, "lgbm": 40, "catboost": 20}
    n_fine = {"logreg": 15, "lgbm": 25, "catboost": 12}
    if args.quick:
        n_coarse = {k: max(4, v // 5) for k, v in n_coarse.items()}
        n_fine = {k: max(3, v // 5) for k, v in n_fine.items()}

    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    snapshot = ROOT / "data" / "raw" / "nflverse_games.csv"
    source = F.fetch_games(snapshot) if args.refresh or not snapshot.exists() else snapshot
    g = F.build(F.load_games(source))
    d = g[g.played & (g.home_score != g.away_score) & (g.season >= TRAIN_FROM)].copy()
    train, test = d[d.season < TEST_FROM], d[d.season >= TEST_FROM]
    log(f"games: train {len(train)} ({TRAIN_FROM}-{TEST_FROM - 1}) · test {len(test)} ({TEST_FROM}-{int(d.season.max())}, up to {d.gameday.max():%Y-%m-%d})")
    report = {"split": {"train": [TRAIN_FROM, TEST_FROM - 1], "test_from": TEST_FROM, "n_train": len(train), "n_test": len(test),
                        "data_until": f"{d.gameday.max():%Y-%m-%d}"}}

    # 1. Baselines
    log("\n## Baselines on the test seasons")
    base = {
        "always home": np.full(len(test), train.home_win.mean()),
        "betting favorite": np.where(test.spread_home > 0, 0.66, np.where(test.spread_home < 0, 0.34, 0.5)),
    }
    lr_spread = LogisticRegression().fit(train[["spread_home"]], train.home_win)
    base["logistic on the spread"] = lr_spread.predict_proba(test[["spread_home"]])[:, 1]
    report["baselines"] = {}
    for name, p in base.items():
        m = metrics(test.home_win, p)
        report["baselines"][name] = m
        log(f"  {name:24s} {fmt(m)}")

    # 2. The deployed model's recipe, with and without total_points
    log("\n## The deployed model's recipe (CatBoost defaults, same split)")
    old = d.copy()
    old["spread_favorite"] = -old.spread_home.abs()
    old["team_favorite"] = np.where(old.spread_home > 0, old.home_team, np.where(old.spread_home < 0, old.away_team, "PICK"))
    old["total_points"] = old.home_score + old.away_score  # the leak: the final score of the game itself
    enc = LabelEncoder().fit(pd.concat([old.home_team, old.away_team, old.team_favorite]))
    for c, src in (("team_home_encoded", "home_team"), ("team_away_encoded", "away_team"), ("team_favorite_id_encoded", "team_favorite")):
        old[c] = enc.transform(old[src])
    old_feats = ["spread_favorite", "total_line", "temp", "team_home_encoded", "team_away_encoded", "team_favorite_id_encoded"]
    report["old_recipe"] = {}
    for name, feats in (("with total_points (leak)", old_feats + ["total_points"]), ("without total_points", old_feats)):
        o_tr, o_te = old[old.season < TEST_FROM], old[old.season >= TEST_FROM]
        m = CatBoostClassifier(random_seed=RNG, verbose=0, thread_count=2).fit(o_tr[feats], o_tr.home_win)
        r = metrics(o_te.home_win, m.predict_proba(o_te[feats])[:, 1])
        report["old_recipe"][name] = r
        log(f"  {name:24s} {fmt(r)}")

    # 3. Feature sets, judged by CV with a plain logistic regression
    log("\n## Feature sets (logistic regression, CV log loss on 2016-2019)")
    no_market = [f for f in APP_FEATURES if f not in ("spread_home", "total_line", "home_implied", "away_implied")]
    sets = {"spread only": ["spread_home"],
            "lines": ["spread_home", "total_line", "home_implied", "away_implied"],
            "lines + Elo": ["spread_home", "total_line", "home_implied", "away_implied", "elo_diff", "elo_prob"],
            "lines + Elo + form": ["spread_home", "total_line", "home_implied", "away_implied", "elo_diff", "elo_prob",
                                   "form_diff", "home_win10", "away_win10"],
            "app features": APP_FEATURES, "all features": F.FEATURES,
            "no market (Elo, form, context)": no_market}
    report["feature_sets"] = {}
    for name, fs in sets.items():
        ll, acc = cv_score("logreg", {"C": 0.1}, train, fs)
        lr = make_model("logreg", {"C": 0.1}).fit(train[fs], train.home_win)
        t = metrics(test.home_win, lr.predict_proba(test[fs])[:, 1])
        report["feature_sets"][name] = {"cv_logloss": ll, "cv_acc": acc, "test": t, "features": fs}
        log(f"  {name:31s} CV logloss {ll:.4f} acc {acc:.3f} | test acc {t['accuracy']:.3f} logloss {t['log_loss']:.4f}")
    candidates = {k: v for k, v in report["feature_sets"].items() if "no market" not in k and k != "all features"}
    chosen = min(candidates, key=lambda k: candidates[k]["cv_logloss"])
    report["chosen_feature_set"] = chosen
    log(f"  chosen by CV (app-servable only): {chosen}")

    # 4. Hyperparameter search per model, same budget for both methods
    log(f"\n## {'Optuna' if args.search == 'optuna' else 'Coarse-to-fine'} search ({chosen})")
    feats = sets[chosen]
    best = {}
    report["search"] = {"method": args.search}
    for kind in ("logreg", "lgbm", "catboost"):
        if args.search == "optuna":
            b, trials = search_optuna(kind, train, feats, n_coarse[kind] + n_fine[kind], log)
            report["search"][kind] = {"best": b, "n_trials": len(trials),
                                      "pruned": sum(t["stage"] == "pruned" for t in trials)}
        else:
            b, trials = search(kind, train, feats, n_coarse[kind], n_fine[kind], log)
            report["search"][kind] = {"best": b, "n_trials": len(trials),
                                      "coarse_best": min(t["logloss"] for t in trials if t["stage"] == "coarse"),
                                      "fine_best": min(t["logloss"] for t in trials if t["stage"] == "fine")}
        best[kind] = b
        pd.DataFrame([{**t["params"], "stage": t["stage"], "logloss": t["logloss"], "acc": t["acc"]} for t in trials]) \
            .to_csv(OUT / f"search_{kind}.csv", index=False)

    # 5. Test once
    log("\n## Tuned models on the test seasons")
    report["test"] = {}
    preds = {}
    for kind, b in best.items():
        m = make_model(kind, b["params"]).fit(train[feats], train.home_win)
        preds[kind] = m.predict_proba(test[feats])[:, 1]
        report["test"][kind] = metrics(test.home_win, preds[kind])
        log(f"  {kind:24s} {fmt(report['test'][kind])}")
    blend = np.mean(list(preds.values()), axis=0)
    report["test"]["blend"] = metrics(test.home_win, blend)
    log(f"  {'blend of the three':24s} {fmt(report['test']['blend'])}")
    per_season = pd.DataFrame({"season": test.season, "y": test.home_win, "p": blend,
                               "fav": (test.spread_home > 0).astype(float)})
    log("\n  accuracy by season (blend vs betting favorite)")
    report["by_season"] = {}
    for s, x in per_season.groupby("season"):
        a, f = accuracy_score(x.y, x.p > 0.5), accuracy_score(x.y, x.fav)
        report["by_season"][int(s)] = {"model": a, "favorite": f, "games": len(x)}
        log(f"    {s}  model {a:.3f} · favorite {f:.3f} · {len(x)} games")

    # 6. Synthetic data
    log(f"\n## Synthetic data (best model, {chosen}, test seasons)")
    # chosen by CV, never by the test score
    kind = min(("logreg", "lgbm", "catboost"), key=lambda k: best[k]["logloss"])
    params = best[kind]["params"]
    Xtr = train[feats].copy()
    med = Xtr.median()
    Xfill = Xtr.fillna(med)
    rng = np.random.default_rng(RNG)
    variants = {"real data only": (Xtr, train.home_win)}
    Xs, ys = SMOTE(random_state=RNG).fit_resample(Xfill, train.home_win)
    variants["SMOTE to 50/50"] = (Xs, ys)
    jitter = Xfill + rng.normal(0, 1, Xfill.shape) * Xfill.std().values * 0.15
    variants["real + jittered copy"] = (pd.concat([Xtr, jitter]), pd.concat([train.home_win, train.home_win]))
    shuffled = Xfill.apply(lambda c: rng.permutation(c.values))
    variants["real + column-shuffled rows"] = (pd.concat([Xtr, shuffled]),
                                               pd.concat([train.home_win, pd.Series(rng.permutation(train.home_win.values))]))
    report["synthetic"] = {"model": kind}
    for name, (X, y) in variants.items():
        m = make_model(kind, params).fit(X, y)
        r = metrics(test.home_win, m.predict_proba(test[feats])[:, 1])
        report["synthetic"][name] = r
        log(f"  {name:28s} {fmt(r)}")

    # 7. Final model: refit on every season 2002 to date
    log(f"\n## Final model: {kind}, refit on {TRAIN_FROM}-{int(d.season.max())}")
    final = make_model(kind, params).fit(d[feats], d.home_win)
    if kind == "lgbm":
        imp = pd.Series(final.booster_.feature_importance("gain"), index=feats)
    elif kind == "catboost":
        imp = pd.Series(final.get_feature_importance(), index=feats)
    else:
        lr = final[-1]
        imp = pd.Series(np.abs(lr.coef_[0][:len(feats)]), index=feats)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    report["importance"] = imp.round(4).to_dict()
    log("  importance: " + ", ".join(f"{k} {v:.2f}" for k, v in imp.head(8).items()))
    bundle = {"model": final, "features": feats, "kind": kind, "params": params, "version": "v2",
              "trained_until": f"{d.gameday.max():%Y-%m-%d}", "test_metrics": report["test"][kind]}
    joblib.dump(bundle, OUT / "model_v2.joblib")
    (OUT / "team_state.json").write_text(json.dumps(F.team_state(g), indent=1))
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=float))
    (OUT / "report.txt").write_text("\n".join(lines))
    log(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
