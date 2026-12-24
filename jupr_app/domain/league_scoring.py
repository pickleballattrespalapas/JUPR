"""Season rules for doubles using the club rating and league-only records."""
from __future__ import annotations

import math
from typing import Any, Mapping

from jupr_app.domain.league_analytics import canonical_league_matches, _pre_match_team_ratings
from jupr_app.domain.rating_policy import ELO_PER_JUPR

OVERALL_STATS = "overall_stats"
DEFAULT_ORDER = "wins_then_point_differential"
SLOTS = ("t1_p1", "t1_p2", "t2_p1", "t2_p2")


def uses_overall(meta: Mapping[str, Any] | None) -> bool:
    if meta is None or str(meta.get("match_format") or "doubles").casefold() != "doubles":
        return False
    rules = meta.get("rules_config")
    return isinstance(rules, Mapping) and rules.get("rating_mode") == OVERALL_STATS


def standings_order(meta: Mapping[str, Any]) -> str:
    rules = meta.get("rules_config") or {}
    order = (rules.get("competition") or {}).get("standings_tiebreak")
    return order if order in {"wins_then_total_points", "points_then_point_differential"} else DEFAULT_ORDER


def new_season_rules(meta: dict[str, Any]) -> None:
    """Only new drafts opt in. Never infer a season's rules from today's date."""
    rules = dict(meta.get("rules_config") or {})
    rules.pop("award_rain_credit", None)
    rules.pop("rating_mode", None)
    if meta["match_format"] == "doubles":
        rules["rating_mode"] = OVERALL_STATS
        awards = dict(meta.get("awards_config") or {})
        if isinstance(awards.get("categories"), dict):
            categories = dict(awards["categories"])
            # Keep an explicit empty selection distinct from an unconfigured draft.
            categories.pop("highest_rating", None)
            meta["awards_config"] = {**awards, "categories": categories}
    meta["rules_config"] = rules


def eligible_games(rows, *, club_id: str, league_name: str) -> list[dict[str, Any]]:
    candidates = [
        row for row in rows
        if str(row.get("rating_scope") or "").strip().casefold() not in {"overall_only", "unrated", "singles"}
        and str(row.get("match_type") or "").strip().casefold() not in {"popup", "singles"}
        and str(row.get("match_format") or "doubles").strip().casefold() == "doubles"
    ]
    return canonical_league_matches(candidates, club_id=club_id, league_name=league_name).included


def _snapshot(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) and number > 0 else None
    except (ValueError, TypeError):
        return None


def league_records(
    games: list[dict[str, Any]], *, upset_threshold_jupr: float | None = None,
    include_trends: bool = False,
) -> dict[int, dict[str, Any]]:
    """Aggregate chronological eligible games. Never bridge a gap between games."""
    records: dict[int, dict[str, Any]] = {}
    for game in games:
        pre = _pre_match_team_ratings(game) if upset_threshold_jupr is not None else None
        for index, slot in enumerate(SLOTS):
            pid = int(game[slot])
            pf, pa = game["score_t1"], game["score_t2"]
            if index >= 2:
                pf, pa = pa, pf
            start = _snapshot(game.get(f"{slot}_r"))
            end = _snapshot(game.get(f"{slot}_r_end"))
            row = records.setdefault(pid, {
                "matches_played": 0, "wins": 0, "losses": 0, "points_for": 0,
                "point_differential": 0, "gain_elo": 0.0, "starting_rating": start,
            })
            if upset_threshold_jupr is not None:
                side = index // 2
                upset = (pf > pa and pre is not None
                         and pre[1 - side] - pre[side] >= upset_threshold_jupr * ELO_PER_JUPR)
                row["upset_wins"] = row.get("upset_wins", 0) + int(upset)
            row["matches_played"] += 1
            row["wins" if pf > pa else "losses"] += 1
            row["points_for"] += pf
            row["point_differential"] += pf - pa
            row["end_rating"] = end
            if include_trends:
                # Actual Overall levels after these league games. League gain
                # still sums only the changes earned in the games themselves.
                trend = row.setdefault("rating_trend_jupr", [])
                if end is None:
                    trend.clear()
                else:
                    trend.append(round(end / ELO_PER_JUPR, 5))
                    if len(trend) > 5:
                        trend.pop(0)
            if start is None or end is None:
                row["gain_elo"] = None
            elif row["gain_elo"] is not None:
                row["gain_elo"] += end - start
    for row in records.values():
        gain = row.pop("gain_elo")
        row["rating_gain_jupr"] = round(gain / ELO_PER_JUPR, 7) if gain is not None else None
    return records


def project_records(rows, records, players_by_id, *, historical=False):
    """The membership row supplies visibility, never a second skill estimate."""
    projected = []
    for member in rows:
        pid = int(member["player_id"])
        record = records.get(pid)
        player = players_by_id.get(pid, {})
        rating = (record or {}).get("end_rating") if historical else player.get("rating")
        projected.append({
            **member, "starting_rating": None, "matches_played": 0, "wins": 0, "losses": 0,
            "points_for": 0, "point_differential": 0, "rating_gain_jupr": None,
            **(record or {}), "rating": rating, "rating_mode": OVERALL_STATS,
        })
    return projected


def performance_key(row, order: str):
    wins = int(row.get("wins") or 0)
    points = int(row.get("points_for") or 0)
    margin = int(row.get("point_differential") or 0)
    measures = {
        "wins_then_total_points": (wins, points),
        "points_then_point_differential": (points, margin),
    }.get(order, (wins, margin))
    played = row.get("matches_played", row.get("games"))
    return (not played, -measures[0], -measures[1])


def rank_records(rows, order: str):
    """One stable rank for equal performances. Names only order tied rows."""
    rows.sort(key=lambda r: (*performance_key(r, order), str(r.get("player_name") or "").casefold(), r["player_id"]))
    previous = None
    for position, row in enumerate(rows, 1):
        key = performance_key(row, order)
        if key != previous:
            rank = position
        row["rank"] = None if key[0] else rank
        previous = key
    return rows
