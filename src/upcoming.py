"""This week's games for the Siker-bet app: the nflverse betting lines and an injury note per team.

    python upcoming.py              # writes model/v2/upcoming.json with the current NFL week

nflverse refreshes the lines and the injury reports during the week (reports come out
Wednesday to Friday), so run this a few times a week, not only after the retrain.
"""
import argparse
import json
from datetime import date, datetime
from pathlib import Path

import pandas as pd

import features as F
import injuries as I

ROOT = Path(__file__).parent
OUT = ROOT / "model" / "v2" / "upcoming.json"
SHOWN = ("Out", "Doubtful", "Questionable")


def team_note(team, season, week, flagged, usual, announced_qb):
    """What to tell a fan about one team's injuries going into this game."""
    report = flagged[(flagged.season == season) & (flagged.week == week) & (flagged.team == team)]
    note = {"report_out": bool(len(report)), "qb": None, "starters": []}
    if usual and announced_qb and announced_qb != usual:
        note["qb"] = f"{announced_qb} is expected to start instead of {usual}"
    qb_listed = report[(report.position == "QB") & report.report_status.isin(SHOWN)]
    if usual is not None and not qb_listed.empty:
        hit = qb_listed[qb_listed.full_name == usual]
        if not hit.empty:
            note["qb"] = f"{usual} is listed {hit.report_status.iat[0].lower()}"
    starters = report[report.starter & report.report_status.isin(SHOWN) & (report.position != "QB")]
    starters = starters.sort_values(["report_status", "avg_share"], ascending=[True, False])
    note["starters"] = [{"name": r.full_name, "position": r.position, "status": r.report_status}
                        for r in starters.itertuples()][:6]
    return note


def build(today=None):
    today = today or date.today()
    games = F.load_games(F.fetch_games())
    games["gameday_d"] = games.gameday.dt.date
    ahead = games[(~games.played) & (games.gameday_d >= today)]
    if ahead.empty:
        return {"generated": datetime.now().isoformat(timespec="minutes"), "games": []}
    # the current NFL week: the earliest week that still has games to play
    first = ahead.sort_values("gameday").iloc[0]
    soon = ahead[(ahead.season == first.season) & (ahead.week == first.week)]
    if soon.empty:
        return {"generated": datetime.now().isoformat(timespec="minutes"), "games": []}
    season = int(soon.season.max())

    flagged = I.with_starter_flag(I.load_reports([season]), I.load_snap_shares([season]))
    qbs = I.usual_qb(games)
    usual_by_side = qbs.set_index(["game_id", "side"]).usual_qb_name.to_dict()

    out = []
    for g in soon.sort_values(["gameday", "gametime"]).itertuples():
        spread = g.spread_line if pd.notna(g.spread_line) else None
        favorite = None if spread is None else ("PICK" if spread == 0 else g.home_team if spread > 0 else g.away_team)
        out.append({
            "game_id": g.game_id, "week": int(g.week), "gameday": g.gameday.strftime("%Y-%m-%d"),
            "weekday": g.weekday, "gametime_et": g.gametime,
            "home": g.home_team, "away": g.away_team,
            "favorite": favorite, "spread": None if spread is None else -abs(float(spread)),
            "total": None if pd.isna(g.total_line) else float(g.total_line),
            "injuries": {
                side: team_note(team, season, int(g.week), flagged,
                                usual_by_side.get((g.game_id, side)),
                                g.home_qb_name if side == "home" else g.away_qb_name)
                for side, team in (("home", g.home_team), ("away", g.away_team))
            },
        })
    return {"generated": datetime.now().isoformat(timespec="minutes"), "season": season, "games": out}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    data = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1, default=str))
    print(f"{len(data['games'])} games written to {OUT}")
