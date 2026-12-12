"""Injury signals from nflverse: who is listed on the weekly report, and whether they start.

A "starter" is a player who averaged at least STARTER_SHARE of his side's snaps
(offense or defense) over his last STARTER_GAMES games before the report.
Snap counts start in 2012; injury reports in 2009.
"""
import numpy as np
import pandas as pd

from features import TEAM_MAP

STARTER_SHARE = 0.6
STARTER_GAMES = 4
QB_WINDOW = 6  # the "usual" QB is the most frequent starter in the team's last 6 games


def load_reports(seasons):
    import nflreadpy as nfl

    inj = nfl.load_injuries(seasons=seasons).to_pandas()
    inj = inj.dropna(subset=["season", "week"]).copy()
    inj["season"], inj["week"] = inj.season.astype(int), inj.week.astype(int)
    inj["team"] = inj.team.replace(TEAM_MAP)
    return inj


def load_snap_shares(seasons):
    """One row per player-game with the player's average share over his last STARTER_GAMES games."""
    import nflreadpy as nfl

    snaps = nfl.load_snap_counts(seasons=seasons).to_pandas()
    snaps["team"] = snaps.team.replace(TEAM_MAP)
    snaps = snaps.rename(columns={"player": "full_name"})
    snaps["share"] = snaps[["offense_pct", "defense_pct"]].max(axis=1)
    snaps["k"] = snaps.season.astype(int) * 100 + snaps.week.astype(int)
    snaps = snaps.sort_values(["team", "full_name", "k"])
    snaps["avg_share"] = snaps.groupby(["team", "full_name"]).share.transform(
        lambda s: s.rolling(STARTER_GAMES, min_periods=2).mean())
    return snaps[["k", "team", "full_name", "avg_share"]]


def with_starter_flag(reports, snap_shares):
    """Attach each listed player's snap share from games before that week (an Out player has no snaps that week)."""
    reports = reports.copy()
    reports["k"] = reports.season * 100 + reports.week
    out = pd.merge_asof(reports.sort_values("k"), snap_shares.sort_values("k"), on="k", by=["team", "full_name"],
                        allow_exact_matches=False, direction="backward")
    out["starter"] = out.avg_share >= STARTER_SHARE
    return out


def starters_out_counts(flagged, statuses=("Out", "Doubtful")):
    x = flagged[flagged.starter & flagged.report_status.isin(statuses)]
    return x.groupby(["season", "week", "team"]).size().rename("starters_out").reset_index()


def usual_qb(games):
    """For every game and side, the team's usual starting QB going into it, and whether someone else starts."""
    rows = pd.concat([
        pd.DataFrame({"game_id": games.game_id, "gameday": games.gameday, "team": games.home_team,
                      "qb": games.home_qb_id, "qb_name": games.home_qb_name, "side": "home"}),
        pd.DataFrame({"game_id": games.game_id, "gameday": games.gameday, "team": games.away_team,
                      "qb": games.away_qb_id, "qb_name": games.away_qb_name, "side": "away"}),
    ]).sort_values(["team", "gameday"])

    def running_mode(s):
        out, hist = [], []
        for q in s:
            seen = [h for h in hist[-QB_WINDOW:] if isinstance(h, str)]
            out.append(pd.Series(seen).mode().iat[0] if seen else np.nan)
            if isinstance(q, str):
                hist.append(q)
        return pd.Series(out, index=s.index)

    rows["usual_qb"] = rows.groupby("team", group_keys=False).qb.apply(running_mode)
    rows["usual_qb_name"] = rows.groupby("team", group_keys=False).qb_name.apply(running_mode)
    rows["qb_backup"] = ((rows.qb != rows.usual_qb) & rows.usual_qb.notna() & rows.qb.notna()).astype(int)
    return rows
