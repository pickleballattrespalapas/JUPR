from __future__ import annotations

from datetime import date, datetime
from typing import Any
from urllib.parse import quote, urlencode

from jupr_app.data.paged_reads import read_all_rows

from jupr_app.domain.tournament_registration_repo import (
    get_public_tournament_bundle,
    list_public_tournaments,
)
from jupr_app.domain.tournament_public_visibility import public_tournament_view
from jupr_app.domain.tournament_public_references import (
    build_public_tournament_reference,
)
from jupr_app.domain.tournament_draw_sources import draw_source_event_option_ids
from jupr_app.domain.tournaments import compute_round_robin_standings_with_tiebreaks
from jupr_app.domain.tournaments.pools import (
    compute_pool_standings,
    normalize_pool_config,
    validate_pool_schedule,
)
from jupr_app.services.tournament_round_robin_tiebreak_service import (
    build_round_robin_tiebreak_explanations,
    round_robin_ranking_policy,
)


MEDAL_LABELS = {1: "Gold", 2: "Silver", 3: "Bronze"}
NON_PLAYED_OUTCOME_LABELS = {
    "FORFEIT": "Forfeit",
    "WALKOVER": "Walkover",
    "NO_SHOW": "No-show",
    "NOSHOW": "No-show",
    "RETIREMENT": "Retirement",
    "RETIRED": "Retirement",
    "WITHDRAWAL": "Withdrawal",
    "WITHDRAWN": "Withdrawal",
    "BYE": "Bye",
}


def _rows(
    supabase: Any,
    table_name: str,
    *,
    filters: tuple[tuple[str, Any], ...] = (),
) -> list[dict[str, Any]]:
    def query_factory():
        query = supabase.table(table_name).select("*")
        for key, value in filters:
            query = query.eq(key, value)
        return query

    try:
        return read_all_rows(query_factory)
    except Exception as exc:
        raise RuntimeError(f"Public tournament results could not load {table_name}.") from exc


def _json_safe(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _text(value: Any, *, limit: int = 240) -> str:
    return str(value or "").replace("<", "").replace(">", "").strip()[:limit]


def _integer(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _published_settings(settings: dict[str, Any]) -> dict[str, Any]:
    return {
        "registration_slug": _text(settings.get("registration_slug"), limit=120),
        "registration_status": _text(
            settings.get("registration_status") or "closed", limit=40
        ).lower(),
    }


def _public_tournament(
    tournament: dict[str, Any],
    settings: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": _text(tournament.get("id"), limit=120),
        "name": _text(tournament.get("name") or "Tournament"),
        "status": _text(tournament.get("status"), limit=40).upper(),
        "start_date": _json_safe(tournament.get("start_date")),
        "end_date": _json_safe(tournament.get("end_date")),
        "settings": _published_settings(settings),
    }


def build_public_tournament_index(
    supabase: Any,
    *,
    club_id: str,
    view: str = "current",
) -> dict[str, Any]:
    tournaments = [
        _public_tournament(
            dict(row.get("tournament") or {}),
            dict(row.get("settings") or {}),
        )
        for row in list_public_tournaments(
            supabase,
            str(club_id),
            view=view,
        )
    ]
    return {"view": view, "tournaments": tournaments}


def _player_name(row: dict[str, Any] | None) -> str:
    row = row or {}
    return _text(
        row.get("public_alias")
        or row.get("display_name")
        or row.get("name")
        or " ".join(
            part
            for part in (
                _text(row.get("first_name"), limit=80),
                _text(row.get("last_name"), limit=80),
            )
            if part
        )
        or "Player",
        limit=160,
    )


def _team_name(team: dict[str, Any], players: dict[str, dict[str, Any]]) -> str:
    names = [
        _player_name(players.get(str(player_id)))
        for player_id in (team.get("player1_id"), team.get("player2_id"))
        if player_id not in (None, "")
    ]
    return " / ".join(names) or f"Team {_integer(team.get('team_number')) or '?'}"


def _game_public_state(game: dict[str, Any]) -> str:
    if game.get("finalized_at") and (
        game.get("winner_team_id") or _non_played_outcome_label(game)
    ):
        return "FINAL"
    if game.get("team_a_id") and game.get("team_b_id"):
        return "READY"
    return "PENDING"


def _is_series_game_child(game: dict[str, Any]) -> bool:
    return bool(_text(game.get("series_parent_game_id"))) or (
        _text(game.get("stage"), limit=40).upper() == "SERIES_GAME"
    )


def _series_game_scores_by_parent(
    games: list[dict[str, Any]],
) -> dict[str, list[dict[str, int]]]:
    """Project finalized series children without exposing child identities."""

    grouped: dict[str, dict[int, dict[str, int]]] = {}
    for game in sorted(
        games,
        key=lambda row: (
            _integer(row.get("series_game_number")) or 1_000_000,
            str(row.get("id") or ""),
        ),
    ):
        parent_id = _text(game.get("series_parent_game_id"), limit=120)
        game_number = _integer(game.get("series_game_number"))
        score_a = _integer(game.get("score_a"))
        score_b = _integer(game.get("score_b"))
        if (
            not parent_id
            or game_number is None
            or game_number < 1
            or game_number > 3
            or score_a is None
            or score_a < 0
            or score_b is None
            or score_b < 0
            or _game_public_state(game) != "FINAL"
        ):
            continue
        grouped.setdefault(parent_id, {}).setdefault(
            game_number,
            {
                "game_number": game_number,
                "score_a": score_a,
                "score_b": score_b,
            },
        )
    return {
        parent_id: [scores[number] for number in sorted(scores)]
        for parent_id, scores in grouped.items()
    }


def _non_played_outcome_label(game: dict[str, Any]) -> str | None:
    raw = _text(
        game.get("outcome_type")
        or game.get("completion_reason")
        or game.get("result_type"),
        limit=40,
    ).upper().replace("-", "_").replace(" ", "_")
    return NON_PLAYED_OUTCOME_LABELS.get(raw)


def _draw_public_state(games: list[dict[str, Any]], podium: list[dict[str, Any]]) -> str:
    if not games:
        return "SCHEDULED"
    finalized = [row for row in games if _game_public_state(row) == "FINAL"]
    if len(finalized) == len(games) and podium:
        return "COMPLETE"
    if finalized:
        return "LIVE"
    return "READY"


def _round_robin_game_is_resolved(
    game: dict[str, Any],
    *,
    retired_team_ids: set[str],
) -> bool:
    """Keep draft scores private while retaining retirement standings overrides."""

    if _game_public_state(game) == "FINAL":
        return True
    return bool(
        retired_team_ids.intersection(
            {
                str(game.get("team_a_id") or ""),
                str(game.get("team_b_id") or ""),
            }
        )
    )


def _public_standings(
    standings: list[dict[str, Any]],
    *,
    tournament_id: str,
    team_names: dict[str, str],
) -> list[dict[str, Any]]:
    """Expose only public identities and statistics, including pool-local ranks."""

    return [
        {
            "public_team_key": build_public_tournament_reference(
                tournament_id=tournament_id,
                namespace="standard-team",
                source_id=str(row.get("team_id") or ""),
            ),
            "rank": row.get("pool_rank", row.get("seed")),
            "team_name": team_names.get(str(row.get("team_id") or ""), "Team"),
            "wins": row.get("wins"),
            "losses": row.get("losses"),
            "points_for": row.get("points_for"),
            "points_against": row.get("points_against"),
            "differential": row.get("differential"),
            "competition_status": row.get("competition_status"),
            "retired": bool(row.get("retired")),
        }
        for row in standings
    ]


def _standard_draw_is_public(draw: dict[str, Any], event: dict[str, Any] | None) -> bool:
    return bool(event) and (
        str(draw.get("draw_kind") or "").upper() not in {"TEAM_PARENT", "TEAM_RATING_CHILD"}
        and str(event.get("competition_format") or "STANDARD").upper() != "FOUR_PLAYER_TEAM"
        and str(draw.get("status") or "").strip().upper() not in {"CANCELLED", "CANCELED", "ARCHIVED", "DISABLED"}
    )


def _draw_division(draw: dict[str, Any], events: dict[str, dict[str, Any]]) -> dict[str, Any]:
    event = events[str(draw["event_option_id"])]
    source_ids = draw_source_event_option_ids(draw)
    source_names = [
        _text(source.get("division_name") or source.get("label") or "Division")
        for source_id in source_ids if (source := events.get(source_id))
    ]
    division = event.get("division_name") or event.get("label") or "Division"
    if len(source_ids) > 1:
        division = draw.get("name") or " / ".join(source_names) or "Combined divisions"
    return {
        "event_family_label": _text(event.get("event_family_label") or "Event"),
        "division_name": _text(division),
        "source_division_names": source_names,
    }


def medal_division_label(draw):
    family = str(draw.get("event_family_label") or "").strip()
    division = str(draw.get("division_name") or "").strip()
    if family and division and family.casefold() != division.casefold():
        return f"{family} · {division}"
    return division or family or draw.get("name") or "Tournament podium"


def public_draw_results_href(slug: str, tournament_id: str, draw_key: str, *, view: str) -> str:
    query = {"tournament_id": tournament_id, "view": view}
    if view == "past":
        query["tab"] = "completed"
    query["draw"] = draw_key
    return f"/clubs/{quote(slug, safe='')}/tournament-results?{urlencode(query)}"


def player_podium_finishes(db, *, club_id: str, slug: str, tournament_id: str, player_id: int | str) -> list[dict]:
    """Resolve the player's official podiums without rebuilding brackets or standings."""
    tournament, _, _, events = get_public_tournament_bundle(db, club_id=club_id, tournament_id=tournament_id)
    if not tournament:
        return []
    teams = read_all_rows(lambda: db.table("tournament_teams")
                          .select("id,draw_id,event_option_id,team_number,player1_id,player2_id")
                          .eq("tournament_id", tournament_id)
                          .or_(f"player1_id.eq.{int(player_id)},player2_id.eq.{int(player_id)}"))
    if not teams:
        return []
    teams_by_id = {str(team["id"]): team for team in teams}
    podiums = read_all_rows(lambda: db.table("tournament_podium").select("id,placement,team_id,draw_id")
                            .eq("tournament_id", tournament_id).in_("team_id", list(teams_by_id)))
    if not podiums:
        return []
    draw_ids = {row["draw_id"] for row in podiums if row.get("draw_id")}
    draws = read_all_rows(lambda: db.table("tournament_event_draws")
                          .select("id,name,event_option_id,source_event_option_ids,draw_kind,status")
                          .eq("tournament_id", tournament_id).in_("id", sorted(draw_ids))) if draw_ids else []
    events_by_id = {str(event["id"]): event for event in events}
    draws_by_id = {str(draw["id"]): draw for draw in draws
                   if _standard_draw_is_public(draw, events_by_id.get(str(draw.get("event_option_id"))))}
    player_ids = {team[slot] for team in teams for slot in ("player1_id", "player2_id") if team.get(slot)}
    players = read_all_rows(lambda: db.table("players").select("id,name,public_alias")
                            .eq("club_id", club_id).in_("id", sorted(player_ids)))
    players_by_id = {str(player["id"]): player for player in players}
    view = "past" if str(tournament.get("status") or "").upper() == "COMPLETED" else "current"
    finishes = []
    for podium in podiums:
        team = teams_by_id[str(podium["team_id"])]
        draw_id = str(podium.get("draw_id") or "")
        draw = draws_by_id.get(draw_id)
        if draw_id and (not draw or draw_id != str(team.get("draw_id") or "")):
            continue
        details = {"context_label": _text(tournament.get("name") or "Tournament"),
                   "recipient": _team_name(team, players_by_id)}
        if draw:
            details["division"] = medal_division_label(_draw_division(draw, events_by_id))
            draw_key = build_public_tournament_reference(tournament_id=tournament_id, namespace="standard-draw", source_id=draw_id)
            details["results_href"] = public_draw_results_href(slug, tournament_id, draw_key, view=view)
        finishes.append({
            "placement": _integer(podium.get("placement")), "draw_id": draw_id, "team_id": str(team["id"]),
            "event_option_ids": draw_source_event_option_ids(draw or team), "details": details,
        })
    return finishes


def _published_team_draw(draw: dict, event: dict) -> bool:
    return bool(event) and (
        draw.get("draw_kind") == "TEAM_PARENT"
        and str(draw.get("status")).lower() == "published"
        and event.get("enabled", True)
        and str(event.get("status")).lower() not in {"cancelled", "canceled", "disabled", "archived"}
    )


def _team_draw_cards(db, tournament: dict, draws: list[dict], events: dict) -> list[dict]:
    """Use the director's published placements. Never infer awards from the bracket."""
    from jupr_app.services.public_tournament_team_service import _active_team

    parents = [d for d in draws if _published_team_draw(d, events.get(str(d.get("event_option_id"))))]
    if not parents:
        return []
    scope = (("tournament_id", str(tournament["id"])),)
    teams = {(str(t["draw_id"]), str(t["id"])): t
             for t in _rows(db, "tournament_four_player_teams", filters=scope)
             if t.get("draw_id") and _active_team(t)}
    podiums: dict[str, list[dict]] = {}
    for row in _rows(db, "tournament_four_player_podium", filters=scope):
        draw_id = str(row.get("draw_id"))
        team = teams.get((draw_id, str(row.get("team_id"))))
        place = row.get("placement")
        if team and row.get("published_at") and place in MEDAL_LABELS:
            podiums.setdefault(draw_id, []).append({
                "placement": place, "medal": MEDAL_LABELS[place], "team_name": _text(team.get("name") or "Team"),
            })
    cards = []
    for draw in parents:
        draw_id = str(draw["id"])
        event = events[str(draw["event_option_id"])]
        podium = sorted(podiums.get(draw_id, []), key=lambda p: p["placement"])
        cards.append({
            "id": draw_id,
            "name": _text(event.get("division_name") or event.get("label") or draw["name"]),
            "event_family_label": _text(event.get("event_family_label") or "Four-player teams"),
            "state": "COMPLETE" if podium or tournament.get("status") == "COMPLETED" else "LIVE",
            "podium": podium,
        })
    return sorted(cards, key=lambda card: (card["name"], card["id"]))


def player_team_results(db, *, club_id: str, player_id: int | str) -> dict[tuple[str, str], dict]:
    """Read only this player's accepted teams. All divisions share the same two lookups."""
    from jupr_app.services.public_tournament_team_service import _active_team

    members = read_all_rows(lambda: db.table("tournament_four_player_team_members").select(
        "id,tournament_id,event_option_id,team_id,"
        "tournament:tournaments!inner(id,club_id,name,status,end_date,receipts:tournament_lifecycle_receipts(action)),"
        "team:tournament_four_player_teams!inner(id,name,tournament_id,status,eligibility_state,event_option_id,"
        "draw:tournament_event_draws!inner(id,tournament_id,event_option_id,draw_kind,status),"
        "event:tournament_event_options!inner(id,tournament_id,division_name,event_family_label,label,enabled,status),"
        "podium:tournament_four_player_podium(tournament_id,draw_id,placement,published_at))"
    ).eq("player_id", player_id).eq("status", "ACCEPTED").eq("tournament.club_id", club_id))
    if not members:
        return {}
    ids = sorted({str(m["tournament_id"]) for m in members})
    settings = read_all_rows(lambda: db.table("tournament_registration_settings")
                             .select("tournament_id,published_at:builder_draft_json->>published_at")
                             .in_("tournament_id", ids), order="tournament_id")
    published = {str(s["tournament_id"]): s["published_at"] for s in settings if s.get("published_at")}
    results = {}
    for member in members:
        tournament, team = member["tournament"], member["team"]
        draw, event = team["draw"], team["event"]
        tid, did = str(tournament["id"]), str(draw["id"])
        if (str(tournament["club_id"]) != club_id or not _active_team(team)
                or not _published_team_draw(draw, event)
                or any(str(r["tournament_id"]) != tid for r in (member, team, draw, event))
                or any(r["event_option_id"] != event["id"] for r in (member, team, draw))):
            continue
        receipt = any(r.get("action") == "complete" for r in tournament.get("receipts", []))
        if not public_tournament_view(tournament, {"builder_draft_json": {"published_at": published.get(tid)}},
                                      completion_receipt=receipt):
            continue
        result = results[(tid, did)] = {}
        for podium in team.get("podium", []):
            place = podium.get("placement")
            if (str(podium.get("tournament_id")) == tid and str(podium.get("draw_id")) == did
                    and podium.get("published_at") and place in MEDAL_LABELS):
                result.update({
                    "badge_id": "podium", "title": MEDAL_LABELS[place], "context_type": "tournament",
                    "context_label": _text(tournament["name"]), "placement": place,
                    "earned_at": _json_safe(tournament.get("end_date") or podium["published_at"]),
                    "recipient": _text(team["name"]), "division": _text(medal_division_label(event)),
                })
                break
    return results


def build_public_tournament_results(
    supabase: Any,
    *,
    club_id: str,
    tournament_id: str,
) -> dict[str, Any]:
    tournament, settings, days, events = get_public_tournament_bundle(
        supabase,
        club_id=str(club_id),
        tournament_id=str(tournament_id),
    )
    if not tournament or not settings:
        raise ValueError("tournament results not found")

    event_by_id = {str(row.get("id") or ""): row for row in events}
    day_by_id = {str(row.get("id") or ""): row for row in days}
    all_draws = _rows(supabase, "tournament_event_draws", filters=(("tournament_id", str(tournament_id)),))
    draws = [
        row for row in all_draws
        if _standard_draw_is_public(row, event_by_id.get(str(row.get("event_option_id") or "")))
    ]
    teams = _rows(
        supabase,
        "tournament_teams",
        filters=(("tournament_id", str(tournament_id)),),
    )
    games = _rows(
        supabase,
        "tournament_games",
        filters=(("tournament_id", str(tournament_id)),),
    )
    podium_rows = _rows(
        supabase,
        "tournament_podium",
        filters=(("tournament_id", str(tournament_id)),),
    )

    player_ids = {
        str(player_id)
        for team in teams
        for player_id in (team.get("player1_id"), team.get("player2_id"))
        if player_id not in (None, "")
    }
    try:
        player_rows = read_all_rows(lambda: (
            supabase.table("players")
            .select("*")
            .eq("club_id", str(club_id))
            .in_("id", [int(value) if value.isdigit() else value for value in player_ids])
        )) if player_ids else []
    except Exception as exc:
        raise RuntimeError("Public tournament results could not resolve player names.") from exc
    players = {str(row.get("id") or ""): row for row in player_rows}

    output_draws: list[dict[str, Any]] = []
    for draw in draws:
        draw_id = str(draw.get("id") or "")
        draw_teams = sorted(
            [row for row in teams if str(row.get("draw_id") or "") == draw_id],
            key=lambda row: (_integer(row.get("team_number")) or 0, str(row.get("id") or "")),
        )
        draw_games = [row for row in games if str(row.get("draw_id") or "") == draw_id]
        series_game_scores = _series_game_scores_by_parent(draw_games)
        matchup_games = [row for row in draw_games if not _is_series_game_child(row)]
        draw_podium = [
            row for row in podium_rows if str(row.get("draw_id") or "") == draw_id
        ]
        team_names = {
            str(row.get("id") or ""): _team_name(row, players) for row in draw_teams
        }
        rr_games = [
            row
            for row in matchup_games
            if str(row.get("stage") or "").upper() == "ROUND_ROBIN"
        ]
        retired_team_ids = {
            str(row.get("id") or "")
            for row in draw_teams
            if str(row.get("competition_status") or "ACTIVE").upper()
            == "RETIRED"
        }
        resolved_rr_games = [
            row
            for row in rr_games
            if _round_robin_game_is_resolved(
                row,
                retired_team_ids=retired_team_ids,
            )
        ]
        pool_config = normalize_pool_config(draw.get("pool_config"), draw_teams)
        pool_by_team: dict[str, dict[str, Any]] = {}
        public_pools: list[dict[str, Any]] = []
        if pool_config:
            validate_pool_schedule(draw_teams, rr_games, pool_config)
            for pool in pool_config["pools"]:
                for team_id in pool["team_ids"]:
                    pool_by_team[str(team_id)] = pool
            pool_results = compute_pool_standings(
                draw_teams, resolved_rr_games, pool_config
            )
            for pool_result in pool_results:
                pool_id = str(pool_result["pool_id"])
                pool = next(row for row in pool_config["pools"] if row["id"] == pool_id)
                pool_team_ids = set(pool["team_ids"])
                pool_games = [
                    game for game in resolved_rr_games
                    if str(game.get("team_a_id") or "") in pool_team_ids
                    and str(game.get("team_b_id") or "") in pool_team_ids
                ]
                named_pool_standings = [
                    {**row, "team_name": team_names.get(str(row.get("team_id") or ""), "Team")}
                    for row in pool_result["standings"]
                ]
                public_pools.append({
                    "public_pool_key": build_public_tournament_reference(
                        tournament_id=str(tournament_id),
                        namespace="standard-pool",
                        source_id=f"{draw_id}:{pool_id}",
                    ),
                    "name": _text(pool_result["pool_name"]),
                    "advance_count": pool_result["advance_count"],
                    "round_robin_complete": len(pool_games) == len(pool_team_ids) * (len(pool_team_ids) - 1) // 2,
                    "standings": _public_standings(
                        named_pool_standings,
                        tournament_id=str(tournament_id),
                        team_names=team_names,
                    ),
                    "tiebreak_explanations": build_round_robin_tiebreak_explanations(
                        list(pool_result.get("tiebreaks") or []),
                        named_pool_standings,
                        pool_games,
                    ) if pool_games else [],
                })
            # Teams from unequal pools must never be presented as one wins table.
            standings = []
            tiebreak_explanations = []
        else:
            round_robin_result = compute_round_robin_standings_with_tiebreaks(
                draw_teams, resolved_rr_games
            )
            named_standings = [
                {**row, "team_name": team_names.get(str(row.get("team_id") or ""), "Team")}
                for row in list(round_robin_result.get("standings") or [])
            ]
            standings = _public_standings(
                named_standings,
                tournament_id=str(tournament_id),
                team_names=team_names,
            )
            tiebreak_explanations = (
                build_round_robin_tiebreak_explanations(
                    list(round_robin_result.get("tiebreaks") or []),
                    named_standings,
                    resolved_rr_games,
                ) if resolved_rr_games else []
            )
        public_games = [
            {
                "public_game_key": build_public_tournament_reference(
                    tournament_id=str(tournament_id),
                    namespace="standard-game",
                    source_id=str(row.get("id") or ""),
                ),
                "stage": _text(row.get("stage"), limit=40).upper(),
                "pool_name": (
                    _text(pool_by_team.get(str(row.get("team_a_id") or ""), {}).get("name")) or None
                ) if str(row.get("stage") or "").upper() == "ROUND_ROBIN" else None,
                "public_pool_key": (
                    build_public_tournament_reference(
                        tournament_id=str(tournament_id),
                        namespace="standard-pool",
                        source_id=f"{draw_id}:{pool_by_team[str(row.get('team_a_id') or '')]['id']}",
                    ) if str(row.get("team_a_id") or "") in pool_by_team else None
                ) if str(row.get("stage") or "").upper() == "ROUND_ROBIN" else None,
                "round_number": _integer(row.get("rr_round_number")),
                "slot_number": _integer(row.get("rr_slot_number")),
                "playoff_game_code": _text(row.get("playoff_game_code"), limit=40)
                or None,
                "playoff_round": _text(row.get("playoff_round"), limit=40)
                or None,
                "team_a_name": team_names.get(str(row.get("team_a_id") or ""), "TBD"),
                "team_b_name": team_names.get(str(row.get("team_b_id") or ""), "TBD"),
                # Upcoming playoff participants are public; their draft result
                # must stay private until the game has a finalized outcome.
                "score_a": _integer(row.get("score_a")) if _game_public_state(row) == "FINAL" else None,
                "score_b": _integer(row.get("score_b")) if _game_public_state(row) == "FINAL" else None,
                "winner_name": (
                    team_names.get(str(row.get("winner_team_id") or ""), "") or None
                ) if _game_public_state(row) == "FINAL" else None,
                "outcome_label": _non_played_outcome_label(row) if _game_public_state(row) == "FINAL" else None,
                "state": _game_public_state(row),
                "finalized_at": _json_safe(row.get("finalized_at")) if _game_public_state(row) == "FINAL" else None,
                "game_scores": (
                    series_game_scores.get(str(row.get("id") or ""), [])
                    if _game_public_state(row) == "FINAL"
                    else []
                ),
            }
            for row in sorted(
                matchup_games,
                key=lambda row: (
                    0 if str(row.get("stage") or "").upper() == "ROUND_ROBIN" else 1,
                    _integer(row.get("rr_round_number")) or 0,
                    _integer(row.get("rr_slot_number")) or 0,
                    str(row.get("playoff_game_code") or ""),
                ),
            )
        ]
        event = event_by_id.get(str(draw.get("event_option_id") or "")) or {}
        registration_day_id = str(draw.get("registration_day_id") or "")
        scheduled_day_ids = [
            str(value)
            for value in (event.get("scheduled_day_ids") or [registration_day_id])
            if str(value)
        ]
        draw_state = _draw_public_state(matchup_games, draw_podium)
        if public_pools and not all(pool["round_robin_complete"] for pool in public_pools):
            if draw_state == "COMPLETE":
                draw_state = "LIVE"
        output_draws.append(
            {
                "public_draw_key": build_public_tournament_reference(
                    tournament_id=str(tournament_id),
                    namespace="standard-draw",
                    source_id=draw_id,
                ),
                "name": _text(draw.get("name") or "Tournament draw"),
                "state": draw_state,
                **_draw_division(draw, event_by_id),
                "event_type": _text(event.get("event_type"), limit=40),
                "scheduled_days": [
                    {
                        "label": _text(day_by_id.get(day_id, {}).get("label") or "Day"),
                        "event_date": _json_safe(day_by_id.get(day_id, {}).get("event_date")),
                    }
                    for day_id in scheduled_day_ids
                    if day_id in day_by_id
                ],
                "teams": [
                    {
                        "public_team_key": build_public_tournament_reference(
                            tournament_id=str(tournament_id),
                            namespace="standard-team",
                            source_id=str(row.get("id") or ""),
                        ),
                        "team_number": _integer(row.get("team_number")),
                        "seed": _integer(row.get("seed")),
                        "name": team_names.get(str(row.get("id") or ""), "Team"),
                        "competition_status": _text(
                            row.get("competition_status") or "ACTIVE",
                            limit=40,
                        ).upper(),
                    }
                    for row in draw_teams
                ],
                "standings": standings,
                "pool_standings": public_pools,
                "round_robin_complete": (
                    all(pool["round_robin_complete"] for pool in public_pools)
                    if public_pools
                    else bool(rr_games) and len(resolved_rr_games) == len(rr_games)
                ),
                "ranking_policy": round_robin_ranking_policy(
                    None if pool_config else round_robin_result.get("tiebreaks")
                ),
                "tiebreak_explanations": tiebreak_explanations,
                # Keep the completed-score feed and bracket mutually exclusive:
                # playoff rows belong in the bracket (including upcoming games),
                # while this feed is a history of finalized non-playoff results.
                "scores": [
                    row
                    for row in public_games
                    if row.get("stage") != "PLAYOFF" and row.get("state") == "FINAL"
                ],
                "bracket": [
                    row for row in public_games if row.get("stage") == "PLAYOFF"
                ],
                "podium": [
                    {
                        "placement": _integer(row.get("placement")),
                        "medal": MEDAL_LABELS.get(_integer(row.get("placement")) or 0),
                        "team_name": team_names.get(str(row.get("team_id") or ""), "Team"),
                    }
                    for row in sorted(
                        draw_podium,
                        key=lambda row: _integer(row.get("placement")) or 99,
                    )
                ],
            }
        )

    return {
        "tournament": _public_tournament(tournament, settings),
        "team_draws": _team_draw_cards(supabase, tournament, all_draws, event_by_id),
        "draws": sorted(
            output_draws,
            key=lambda row: (
                str((row.get("scheduled_days") or [{}])[0].get("event_date") or ""),
                str(row.get("event_family_label") or ""),
                str(row.get("division_name") or ""),
            ),
        ),
    }
