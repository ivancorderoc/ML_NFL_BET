"""Pre-game features for NFL games (nflverse games.csv).

Every feature for a game is computed from information available before kickoff:
the betting lines, the schedule, the stadium, the weather forecast and the results
of earlier games. Nothing from the game's own score is used.
"""
from collections import defaultdict

import numpy as np
import pandas as pd

# nflverse codes -> the codes the Siker-bet app uses
TEAM_MAP = {"OAK": "LVR", "LV": "LVR", "SD": "LAC", "STL": "LAR", "LA": "LAR"}

ELO_START = 1500.0
ELO_MEAN = 1505.0
ELO_K = 20.0
ELO_HFA = 48.0          # home-field advantage in Elo points
ELO_CARRY = 2 / 3       # share of last season's rating kept

FORM_N = 5              # games in the short form window
WIN_N = 10              # games in the win-rate window
ATS_N = 8               # games in the against-the-spread window

FEATURES = [
    "spread_home", "total_line", "home_implied", "away_implied",
    "elo_home", "elo_away", "elo_diff", "elo_prob",
    "home_pd5", "away_pd5", "home_pf5", "away_pf5", "home_pa5", "away_pa5",
    "home_win10", "away_win10", "home_ats8", "away_ats8",
    "form_diff", "home_rest", "away_rest", "rest_diff",
    "div_game", "indoor", "temp", "wind", "neutral", "playoff",
]


def fetch_games(snapshot=None):
    """Download every game (1999 to today) from nflverse with nflreadpy.
    With `snapshot`, also save it as CSV so a run can be repeated on the same data."""
    import nflreadpy as nfl

    games = nfl.load_schedules()
    if snapshot is not None:
        games.write_csv(snapshot)
    return games


def load_games(source):
    """`source` is a CSV path or a Polars DataFrame from fetch_games()."""
    import polars as pl

    games = source if isinstance(source, pl.DataFrame) else pl.read_csv(source, infer_schema_length=10000)
    games = (
        games
        .with_columns(
            pl.col("home_team").replace(TEAM_MAP),
            pl.col("away_team").replace(TEAM_MAP),
            pl.col("gameday").cast(pl.Utf8).str.to_date("%Y-%m-%d"),
            (pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null()).alias("played"),
        )
        .sort(["gameday", "gametime", "game_id"], nulls_last=False)
    )
    g = games.to_pandas()
    g["gameday"] = pd.to_datetime(g["gameday"])
    return g


def _elo(g):
    """Pre-game Elo for both teams. Updates only on played games."""
    rating = defaultdict(lambda: ELO_START)
    last_season = {}
    pre_h, pre_a = np.empty(len(g)), np.empty(len(g))
    for i, r in enumerate(g.itertuples(index=False)):
        for t in (r.home_team, r.away_team):
            if t in last_season and last_season[t] != r.season:
                rating[t] = rating[t] * ELO_CARRY + ELO_MEAN * (1 - ELO_CARRY)
            last_season[t] = r.season
        eh, ea = rating[r.home_team], rating[r.away_team]
        pre_h[i], pre_a[i] = eh, ea
        if not r.played:
            continue
        hfa = 0.0 if r.location == "Neutral" else ELO_HFA
        diff = eh + hfa - ea
        expected = 1 / (1 + 10 ** (-diff / 400))
        margin = r.home_score - r.away_score
        outcome = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
        winner_diff = diff if margin > 0 else -diff
        mult = np.log(abs(margin) + 1) * 2.2 / (winner_diff * 0.001 + 2.2) if margin else 1.0
        shift = ELO_K * mult * (outcome - expected)
        rating[r.home_team] += shift
        rating[r.away_team] -= shift
    return pre_h, pre_a, dict(rating), last_season


def _team_log(g):
    """One row per team per game, with outcomes only for played games."""
    home = pd.DataFrame({
        "game_id": g.game_id, "gameday": g.gameday, "team": g.home_team,
        "pf": g.home_score, "pa": g.away_score, "spread": g.spread_line,
    })
    away = pd.DataFrame({
        "game_id": g.game_id, "gameday": g.gameday, "team": g.away_team,
        "pf": g.away_score, "pa": g.home_score, "spread": -g.spread_line,
    })
    log = pd.concat([home, away]).sort_values(["team", "gameday", "game_id"]).reset_index(drop=True)
    log["pd"] = log.pf - log.pa
    log["win"] = np.where(log.pd.isna(), np.nan, (log.pd > 0).astype(float) + 0.5 * (log.pd == 0))
    # spread_line is points the team was favored by; it covers when it wins by more
    log["ats"] = np.where(log.pd.isna(), np.nan, (log.pd > log.spread).astype(float))
    grp = log.groupby("team", group_keys=False)

    def roll(col, n):
        # shift(1): only games before this one
        return grp[col].apply(lambda s: s.shift(1).rolling(n, min_periods=1).mean())

    log["pd5"], log["pf5"], log["pa5"] = roll("pd", FORM_N), roll("pf", FORM_N), roll("pa", FORM_N)
    log["win10"], log["ats8"] = roll("win", WIN_N), roll("ats", ATS_N)
    return log


def build(g):
    """Return g with the FEATURES columns and the target `home_win`."""
    g = g.copy()
    g["elo_home"], g["elo_away"], _, _ = _elo(g)
    g["neutral"] = (g.location == "Neutral").astype(int)
    g["elo_diff"] = g.elo_home + np.where(g.neutral == 1, 0, ELO_HFA) - g.elo_away
    g["elo_prob"] = 1 / (1 + 10 ** (-g.elo_diff / 400))

    log = _team_log(g)
    cols = ["pd5", "pf5", "pa5", "win10", "ats8"]
    for side, team_col in (("home", "home_team"), ("away", "away_team")):
        part = log[["game_id", "team"] + cols].rename(columns={c: f"{side}_{c}" for c in cols})
        g = g.merge(part, left_on=["game_id", team_col], right_on=["game_id", "team"], how="left").drop(columns="team")

    g["spread_home"] = g.spread_line              # > 0: home team favored
    g["home_implied"] = (g.total_line + g.spread_line) / 2
    g["away_implied"] = (g.total_line - g.spread_line) / 2
    g["form_diff"] = g.home_pd5 - g.away_pd5
    g["rest_diff"] = g.home_rest - g.away_rest
    g["indoor"] = g.roof.isin(["dome", "closed"]).astype(int)
    g.loc[g.indoor == 1, ["temp", "wind"]] = np.nan
    g["playoff"] = (g.game_type != "REG").astype(int)
    g["home_win"] = np.where(g.played, (g.home_score > g.away_score).astype(float), np.nan)
    return g


def team_state(g):
    """What the app needs to build features for a future game: the latest Elo,
    form, roof and division pairs, as of the last played game."""
    played = g[g.played]
    _, _, rating, last_season = _elo(played)
    current = int(played.season.max())
    for t in rating:  # carry ratings into a new season the way _elo would
        if last_season.get(t) != current:
            rating[t] = rating[t] * ELO_CARRY + ELO_MEAN * (1 - ELO_CARRY)
    log = _team_log(played)
    state = {}
    for team, rows in log.groupby("team"):
        rows = rows.sort_values("gameday")
        last = rows.tail(max(FORM_N, WIN_N, ATS_N))
        state[team] = {
            "elo": round(float(rating[team]), 2),
            "pd5": float(last.pd.tail(FORM_N).mean()),
            "pf5": float(last.pf.tail(FORM_N).mean()),
            "pa5": float(last.pa.tail(FORM_N).mean()),
            "win10": float(last.win.tail(WIN_N).mean()),
            "ats8": float(last.ats.tail(ATS_N).mean()),
            "last_game": rows.gameday.max().strftime("%Y-%m-%d"),
        }
    recent = played[played.season == current]
    roofs = recent.groupby("home_team").roof.agg(lambda s: s.mode().iat[0]).to_dict()
    for team, roof in roofs.items():
        if team in state:
            state[team]["indoor"] = int(roof in ("dome", "closed"))
    div_pairs = sorted({"|".join(sorted((h, a))) for h, a in recent.loc[recent.div_game == 1, ["home_team", "away_team"]].values})
    return {"as_of": played.gameday.max().strftime("%Y-%m-%d"), "season": current, "elo_hfa": ELO_HFA,
            "teams": state, "division_pairs": div_pairs}
