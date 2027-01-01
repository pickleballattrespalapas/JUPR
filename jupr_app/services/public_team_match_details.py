"""Read-only scorecards for visible four-player team matchups."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from jupr_app.domain.tournament_four_player_team import REGULATION_GAME_CODES

Row = dict[str, Any]
_GAME_LABELS = dict(zip(REGULATION_GAME_CODES, ("Women", "Men", "Mixed 1", "Mixed 2")))
_IMPORT_ORDER = "Women, Men, Mixed 1, Mixed 2, optional full-court singles relay"


def _valid_score(score: Any) -> bool:
    return (isinstance(score, list) and len(score) == 2
            and all(type(n) is int and n >= 0 for n in score) and score[0] != score[1])


def _import_games(card: Row, matchup: Row, names: dict[str, str]) -> list[Row]:
    # The historical paper format has a fixed order, including an optional relay.
    # Never fall back to an earlier version when the latest correction is incomplete.
    if not isinstance(card, dict) or card.get("review") is not False or card.get("game_order") != _IMPORT_ORDER:
        return []
    expected = {
        "draw_id": matchup["draw_id"], "a": names.get(matchup["team_a_id"]), "b": names.get(matchup["team_b_id"]),
        "round": matchup["round_number"], "slot": matchup["slot_number"], "po": matchup.get("playoff_game_code"),
        "aw": matchup["team_a_game_wins"], "bw": matchup["team_b_game_wins"],
    }
    if any(card.get(key) != value for key, value in expected.items()):
        return []
    scores = card.get("scores")
    if not isinstance(scores, list) or len(scores) not in (3, 4, 5) or not all(map(_valid_score, scores)):
        return []
    wins = sum(a > b for a, b in scores)
    if (wins, len(scores) - wins) != (card["aw"], card["bw"]):
        return []
    if len(scores) == 5 and sum(a > b for a, b in scores[:4]) != 2:
        return []
    return [
        {"game_code": code, "score_a": a, "score_b": b,
         "match_format": "SINGLES_RELAY" if code == "TIEBREAK" else "DOUBLES"}
        for code, (a, b) in zip((*REGULATION_GAME_CODES, "TIEBREAK"), scores)
    ]


def _lineup(ids: Any, roster: dict[int, str], size: int) -> list[Row]:
    if (not isinstance(ids, list) or len(ids) != size
            or not all(type(pid) is int and pid in roster for pid in ids) or len(set(ids)) != size):
        return []
    return [{"player_id": pid, "name": roster[pid]} for pid in ids]


def _public_game(game: Row, matchup: Row, rosters: dict, candidates: list[Row]) -> Row:
    fmt = game["match_format"]
    size = {"DOUBLES": 2, "SINGLES": 1, "SKINNY_RELAY": 4}.get(fmt, 0)
    public = {field: game[field] for field in ("game_code", "match_format", "score_a", "score_b")}
    if not size:
        return public  # Imported relays recorded team scores only.
    a, b = rosters[matchup["team_a_id"]], rosters[matchup["team_b_id"]]
    first = _lineup(game.get("team_a_player_ids"), a, size)
    second = _lineup(game.get("team_b_player_ids"), b, size)
    if "team_a_player_ids" in game or "team_b_player_ids" in game:
        if not first or not second:
            return public
        public.update(players_a=first, players_b=second)
    if len(candidates) != 1 or game.get("counts_for_rating") is False:
        return public
    match = candidates[0]
    if (str(match.get("match_format")).upper() != fmt
            or (match["score_t1"], match["score_t2"]) != (game["score_a"], game["score_b"])):
        return public

    def ids(side: int) -> list[int]:
        return [match[f"t{side}_p{p}"] for p in (1, 2) if match.get(f"t{side}_p{p}") is not None]

    team_a, team_b = ids(1), ids(2)
    players_a, players_b = _lineup(team_a, a, size), _lineup(team_b, b, size)
    if not players_a or not players_b or not set(team_a).isdisjoint(team_b):
        return public
    if first and set(team_a) != {p["player_id"] for p in first}:
        return public
    if second and set(team_b) != {p["player_id"] for p in second}:
        return public
    public.update(match_id=match["id"], players_a=players_a, players_b=players_b)
    return public


def public_team_scorecards(
    db: Any, *, club_id: str, tournament_id: str, draw_id: str, matchups: list[Row],
    teams: list[Row], members: list[Row],
) -> dict[str, list[Row]]:
    """Prefer native games. Use reviewed scorecard imports only for final results without native rows."""
    visible = {m["id"]: m for m in matchups if m["status"] in {"FINAL", "IN_PROGRESS", "TIEBREAK_REQUIRED"}
               and m.get("team_a_id") and m.get("team_b_id")}
    if not visible:
        return {}
    names = {t["id"]: t["name"] for t in teams}
    rosters = defaultdict(dict)
    for member in members:
        if member.get("player_id") and member.get("display_name_snapshot"):
            rosters[member["team_id"]][member["player_id"]] = member["display_name_snapshot"]

    native = defaultdict(list)
    rows = (db.table("tournament_team_match_games")
            .select("matchup_id,game_order,game_code,match_format,status,score_a,score_b,"
                    "team_a_player_ids,team_b_player_ids,counts_for_rating,tournament_game_id")
            .eq("tournament_id", tournament_id).order("game_order").execute().data)
    for row in rows:
        if row["matchup_id"] in visible:
            native[row["matchup_id"]].append(row)

    missing = {key for key, row in visible.items() if key not in native and row["status"] == "FINAL"}
    cards = {}
    if missing:
        # Only accept the two scorecard operations. Never pass audit data, operator notes,
        # invitation details, unconfirmed pairings or raw import labels to the client.
        imports = (db.table("tournament_team_audit_events").select("entity_id,after_json")
                   .eq("club_id", club_id).eq("tournament_id", tournament_id)
                   .eq("entity_type", "tournament_team_matchup")
                   .in_("action", ["unrated_scorecard_import", "scorecard_director_correction"])
                   .order("created_at", desc=True).execute().data)
        for event in imports:
            key = event["entity_id"]
            if key in missing and key not in cards:
                cards[key] = event["after_json"]

    by_game, by_tag = defaultdict(list), defaultdict(list)
    matches = (db.table("matches")
               .select("id,week_tag,context_type,context_id,tournament_game_id,match_format,deleted_at,"
                       "rating_scope,t1_p1,t1_p2,t2_p1,t2_p2,score_t1,score_t2")
               .eq("club_id", club_id).eq("tournament_id", tournament_id).execute().data)
    for match in matches:
        if match.get("deleted_at") or match.get("rating_scope") == "unrated":
            continue
        if match.get("tournament_game_id"):
            by_game[match["tournament_game_id"]].append(match)
        elif match.get("context_type") == "tournament_draw" and match.get("context_id") == draw_id:
            by_tag[match.get("week_tag")].append(match)

    results = defaultdict(list)
    for key, matchup in visible.items():
        if key in native:
            for game in native[key]:
                if game["status"] == "FINAL" and _valid_score([game["score_a"], game["score_b"]]):
                    results[key].append(_public_game(game, matchup, rosters, by_game.get(game.get("tournament_game_id"), [])))
        elif key in cards:
            card = cards[key]
            for game in _import_games(card, matchup, names):
                label = _GAME_LABELS.get(game["game_code"])
                tag = f"{card.get('div')} {card.get('code')} {label}"
                results[key].append(_public_game(game, matchup, rosters, by_tag.get(tag, []) if label else []))
    return results
