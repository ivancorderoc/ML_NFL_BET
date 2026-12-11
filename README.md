# SIKER-BET · NFL winner model

Training code for the model behind [Siker-bet](https://github.com/ivancorderoc/SIKER-BET-ML): given an NFL game before kickoff, the probability that the home team wins.

## v2 (December 2026)

```bash
cd src
pip install -r requirements_v2.txt
python train_v2.py --refresh   # download the latest games, then train (about 5 minutes on 2 cores)
python train_v2.py             # train again on the saved snapshot
python train_v2.py --quick     # fewer search trials, for a smoke test
```

`--refresh` downloads every game since 1999 from [nflverse](https://github.com/nflverse/nfldata) with [nflreadpy](https://pypi.org/project/nflreadpy/) (it replaces the deprecated `nfl_data_py`) and saves the snapshot to `data/raw/nflverse_games.csv`. The data is loaded and cleaned in Polars, then handed to pandas for the Elo and rolling-form loops in `features.py`. The run writes `model/v2/`: the model bundle, `team_state.json` for the app, the search logs and `report.txt`.

### What changed from v1

- **Data leakage removed.** v1 used `total_points = score_home + score_away`, the final score of the game it predicts. Every v2 feature is known before kickoff (`features.py`).
- **Split by season, not at random.** Train 2002–2019, test 2020–2026. Tuning uses expanding folds that validate on 2016, 2017, 2018 and 2019. A random split lets a model learn from games played after the ones it is tested on.
- **Humidity dropped.** It is missing for 91 % of games since 2020, and v1 filled the gaps with 0.
- **New features:** Elo ratings, implied points per team, recent form (point difference, points for and against, win rate, record against the spread), rest days, division games, roof, temperature, wind.

### Results on the test seasons (2020–2026, 1,881 games)

| | Accuracy | Log loss | AUC |
| --- | --- | --- | --- |
| Always the home team | 53.7 % | 0.693 | 0.500 |
| Always the betting favorite | 66.7 % | | |
| Logistic regression on the spread alone | 66.7 % | 0.607 | 0.729 |
| v1 recipe, with `total_points` | 60.4 % | 0.652 | 0.654 |
| v1 recipe, without `total_points` | 60.0 % | 0.656 | 0.650 |
| **v2, logistic regression (deployed)** | **66.7 %** | **0.608** | **0.728** |
| v2, LightGBM | 66.9 % | 0.609 | 0.724 |
| v2, CatBoost | 66.8 % | 0.607 | 0.728 |
| v2, model without betting lines | 63.4 % | 0.637 | |

v1 reported 70 % from cross-validation on a random split. On later seasons it scores 60 %, below always picking the favorite.

No model here beats the betting line. The spread already carries most of what public data says about a game; Elo, form and weather add about as much as noise. Without the lines, the same features reach 63.4 %, so they do hold information, just less than the market. The deployed model is the simplest one with the best cross-validation score: a logistic regression on the spread, the total, the implied points and the Elo difference. Its value is a calibrated probability, not a better pick than the favorite.

### Coarse-to-fine search

Each model gets a wide random search, then a narrow one inside the range of the five best wide trials. Scores are mean log loss over the four CV folds (lower is better).

| Model | Coarse | Fine |
| --- | --- | --- |
| Logistic regression (20 + 15 trials) | 0.6093 | 0.6093 |
| LightGBM (40 + 25) | 0.6142 | 0.6148 |
| CatBoost (20 + 12) | 0.6128 | 0.6124 |

The fine stage moved CatBoost a little and nothing else. With a signal this weak, the search mostly finds strong regularisation.

### Synthetic data

Same model, same test seasons, training set changed:

| Training data | Accuracy | Log loss |
| --- | --- | --- |
| Real games only | 66.7 % | 0.608 |
| SMOTE to 50/50 | 66.7 % | 0.615 |
| Real + a jittered copy | 66.7 % | 0.607 |
| Real + rows with shuffled columns | 66.9 % | 0.618 |

Synthetic rows add no information about football. SMOTE also distorts the probabilities, because home teams really do win about 56 % of games. The jittered copy works like mild regularisation and changes the log loss in the fourth decimal.

## v1

The original notebooks (`src/ML_NFL_*.ipynb`, `src/notebooks/`) and the spreadspoke data stay in the repo for reference.
