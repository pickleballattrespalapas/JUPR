"""Team totals remain authoritative. Only verified games may identify a pair."""
import json
from copy import deepcopy

import pytest

from jupr_app.services.public_tournament_team_service import build_public_team_tournament_results
from tests.test_public_tournament_registration_service import FakeSupabase
from tests.test_public_tournament_results_service import _results_storage


def tables():
    data = _results_storage()
    data["tournament_event_draws"][0].update(id="draw", draw_kind="TEAM_PARENT")
    data["tournament_four_player_teams"] = [
        dict(tournament_id="t1", draw_id="draw", name=name, id=name, eligibility_state="ELIGIBLE", status="CONFIRMED")
        for name in ("North", "South")
    ]
    data["tournament_four_player_team_members"] = [
        dict(tournament_id="t1", team_id="North" if pid < 5 else "South", player_id=pid,
             display_name_snapshot=f"Player {pid}", status="ACCEPTED", invited_email="private")
        for pid in range(1, 9)
    ]
    matchup = dict(tournament_id="t1", draw_id="draw", stage="PLAYOFF", round_number=2, slot_number=1,
                   playoff_game_code="FINAL", team_a_id="North", team_b_id="South", status="FINAL",
                   team_a_game_wins=3, team_b_game_wins=2, winner_team_id="North", loser_team_id="South")
    data["tournament_team_matchups"] = [
        dict(matchup, id="final"), dict(matchup, id="round", stage="ROUND_ROBIN", playoff_game_code=None),
        dict(matchup, id="earlier", stage="ROUND_ROBIN", round_number=1, status="CORRECTION_REQUIRED"),
    ]
    card = dict(a="North", b="South", aw=3, bw=2, po="FINAL", div="Open", code="Gold", draw_id="draw",
                round=2, slot=1, review=False, note="private", scores=[[11, 0], [5, 11], [8, 11], [11, 4], [23, 21]],
                game_order="Women, Men, Mixed 1, Mixed 2, optional full-court singles relay")
    event = dict(club_id="club-1", tournament_id="t1", entity_type="tournament_team_matchup", entity_id="final",
                 actor="private", created_at=1, action="unrated_scorecard_import")
    data["tournament_team_audit_events"] = [
        dict(event, after_json=dict(card, scores=[[11, 5], *card["scores"][1:]])),
        dict(event, entity_id="round", after_json=dict(card, po=None, code="RR01")),
        dict(event, entity_id="earlier", after_json=dict(card, po=None, round=1)),
        dict(event, club_id="other", created_at=4, after_json={}),
        dict(event, created_at=5, action="private", after_json={}),
        dict(event, created_at=2, action="scorecard_director_correction", after_json=card),
    ]
    data["matches"] = [
        dict(id=42, club_id="club-1", tournament_id="t1", context_id="draw", context_type="tournament_draw",
             week_tag="Open Gold Women", match_format="doubles", rating_scope="overall_only", score_t1=11,
             score_t2=0, t1_p1=1, t1_p2=2, t2_p1=5, t2_p2=6, correction_note="private"),
    ]
    return data


def read(data):
    return build_public_team_tournament_results(
        FakeSupabase(deepcopy(data)), club_id="club-1", tournament_id="t1", draw_id="draw",
    )


def test_matching_corrected_paper_scores_do_not_cross_rounds_or_expose_notes():
    result = read(tables())
    assert "private" not in json.dumps(result)
    assert [m["id"] for m in result["round_robin"]] == ["earlier", "round"]
    assert not result["round_robin"][0]["games"]
    assert "match_id" not in result["round_robin"][1]["games"][0]
    games = result["bracket"][0]["games"]
    assert [g["game_code"] for g in games] == ["WOMENS", "MENS", "MIXED_1", "MIXED_2", "TIEBREAK"]
    assert games[0]["match_id"] == 42 and games[0]["score_b"] == 0
    assert [p["name"] for p in games[0]["players_b"]] == ["Player 5", "Player 6"]
    assert all("players_a" not in g and "match_id" not in g for g in games[1:])
    assert games[-1] == dict(game_code="TIEBREAK", score_a=23, score_b=21, match_format="SINGLES_RELAY")


@pytest.mark.parametrize("patch", [
    dict(score_t1=10), dict(context_id="other"), dict(club_id="other"), dict(tournament_id="other"),
    dict(deleted_at="yesterday"), dict(t1_p1=6), dict(t2_p2=5), dict(rating_scope="unrated"),
    dict(week_tag="Open SF1 Women"), dict(match_format="singles"), None,
])
def test_only_unambiguous_published_games_link(patch):
    data = tables()
    if patch is None:
        data["matches"].append(dict(data["matches"][0], id=43))
    else:
        data["matches"][0].update(patch)
    first = read(data)["bracket"][0]["games"][0]
    assert first == dict(game_code="WOMENS", score_a=11, score_b=0, match_format="DOUBLES")


@pytest.mark.parametrize("patch", [
    dict(a="South"), dict(draw_id="other"), dict(round=3), dict(review=True), dict(game_order="unknown"),
    dict(scores=[[1, 1]] * 4), dict(scores=[[1, 11]] * 4), dict(scores=[[11, "private"]] * 4),
    dict(scores=[[11, 5], [11, 6], [11, 3], [9, 11], [18, 21]]),
])
def test_invalid_correction_never_revives_an_older_scorecard(patch):
    data = tables()
    data["tournament_team_audit_events"][-1]["after_json"].update(patch)
    assert read(data)["bracket"][0]["games"] == []


def test_native_games_override_legacy_cards_and_respect_locked_lineups():
    data = tables()
    game = dict(tournament_id="t1", matchup_id="final", game_code="WOMENS", match_format="DOUBLES",
                team_a_player_ids=[2, 1], team_b_player_ids=[5, 6], score_a=11, score_b=0, status="FINAL",
                tournament_game_id="native", game_order=1, counts_for_rating=True)
    data["tournament_team_match_games"] = [
        dict(game, status="VOID"), dict(game, status="SCHEDULED"), dict(game, matchup_id="unrelated"),
        dict(game, tournament_id="other"), game,
    ]
    data["matches"][0].update(tournament_game_id="native", context_id="child")
    only, = read(data)["bracket"][0]["games"]
    assert only["match_id"] == 42
    game["team_a_player_ids"] = [3, 4]
    only, = read(data)["bracket"][0]["games"]
    assert "match_id" not in only and only["players_a"][0]["name"] == "Player 3"
    data["tournament_four_player_team_members"][2]["status"] = "REMOVED"
    assert "players_a" not in read(data)["bracket"][0]["games"][0]
    data["tournament_event_draws"][0]["status"] = "draft"
    with pytest.raises(ValueError, match="not published"):
        read(data)
