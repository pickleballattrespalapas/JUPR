"""Integration coverage for new doubles seasons and the legacy boundary."""
from copy import deepcopy

import pandas as pd
import pytest

from jupr_app.domain.league_scoring import (
    new_season_rules, rank_records, uses_overall,
)
from jupr_app.domain.match_processing import process_matches
from jupr_app.domain.replay_history import FULL_RESET_LABEL, replay_history
from jupr_app.services.admin_league_awards_service import _award_inputs
from jupr_app.services.admin_league_manager_service import get_admin_league_manager_detail
from jupr_app.services.admin_league_manager_update_service import update_admin_league_manager_settings
from jupr_app.services.admin_league_print_service import build_admin_league_printout
from jupr_app.services.admin_player_editor_service import _fetch_league_ratings
from jupr_app.services.leaderboard_service import build_public_leaderboard
from jupr_app.services.public_league_results_service import build_public_league_results
from jupr_app.services.public_match_explorer_service import get_public_match_explorer_contexts
from jupr_app.services.public_player_service import get_public_player_profile
from tests.test_public_player_service import FakeSupabase as ProfileStore
from tests.test_rating_integrity_clashes import _Supabase, _seed_players, _active_league_metadata

ARGS = {"club_id": "club", "league_name": "Winter"}


def game(i=1, **fields):
    return {
        "id": i, "club_id": "club", "league": "Winter", "match_type": "League",
        "match_format": "doubles", "date": f"2027-01-0{i}T13:00:00Z", "week_tag": "Week 1",
        "t1_p1": 1, "t1_p2": 2, "t2_p1": 3, "t2_p2": 4, "score_t1": 11, "score_t2": 8,
        "t1_p1_r": 1400, "t1_p1_r_end": 1410, "t1_p2_r": 1500, "t1_p2_r_end": 1510,
        "t2_p1_r": 1600, "t2_p1_r_end": 1590, "t2_p2_r": 1600, "t2_p2_r_end": 1590,
        "deleted_at": None, **fields,
    }


def setup_season():
    sb = _Supabase()
    meta = _active_league_metadata("Winter", match_format="doubles", k_factor=68).iloc[0].to_dict()
    meta.update(min_games=2, league_type="Individual", awards_config={"categories": {
        "most_improved": {"minimum": 2, "depth": 1}, "most_upsets": {"minimum": 2, "depth": 1},
    }}, rules_config={"overview": {"league_format": "ladder"}})
    new_season_rules(meta)
    sb.tables["leagues_metadata"] = [meta]
    sb.tables["players"] = [
        {**p, "matches_played": 40, "rating": 1500 + p["id"] * 100, "active": True}
        for p in _seed_players()
    ]
    sb.tables["league_ratings"] = [
        {**ARGS, "player_id": i, "id": i, "rating": 2100 - i, "starting_rating": 1200,
         "is_active": True, "wins": 10, "losses": 8, "matches_played": 18}
        for i in range(1, 5)
    ]
    # The 190 Elo jump between this player's league games must never be credited.
    sb.tables["matches"] = [
        game(), game(2, league="Moneyball", rating_scope="overall_only"),
        game(3, t1_p1_r=1600, t1_p1_r_end=1620, score_t2=6),
        game(4, rating_scope="unrated"), game(5, rating_scope="overall_only"),
        game(6, deleted_at="2027-01-06"), game(7, match_type="PopUp"),
        game(8, match_format="singles"), game(9, club_id="other"),
    ]
    return sb, meta


def test_season_policy_is_explicit_and_new_drafts_do_not_inherit_rain():
    source = {"match_format": "doubles", "rules_config": {"award_rain_credit": {"played": 3}},
              "awards_config": {"categories": {"highest_rating": {}, "most_wins": {}}}}
    draft = deepcopy(source)
    new_season_rules(draft)
    assert uses_overall(draft) and not uses_overall(source)
    assert "award_rain_credit" not in draft["rules_config"]
    assert "highest_rating" not in draft["awards_config"]["categories"]
    assert "highest_rating" in source["awards_config"]["categories"]
    draft["match_format"] = "singles"
    assert not uses_overall(draft)
    new_season_rules(draft)
    assert "rating_mode" not in draft["rules_config"]


def test_rating_changes_are_summed_game_by_game_and_rank_ignores_external_results():
    sb, meta = setup_season()
    data = build_public_league_results(sb, **ARGS)
    assert data["league"]["rating_mode"] == "overall_stats"
    first = data["standings"][0]
    assert first["player_id"] == 1 and first["rating_jupr"] == 4
    assert first["rating_delta_jupr"] == pytest.approx(.075)
    assert first["point_differential"] == 8
    assert first["upset_wins"] == 2
    assert data["standings"][-1]["upset_wins"] == 0
    assert [r["rank"] for r in data["standings"]] == [1, 1, 3, 3]
    assert data["weekly_results"][0]["rating_delta_jupr"] == pytest.approx(.075)
    assert data["weekly_results"][0]["rating_jupr"] == pytest.approx(4.05)
    assert first["wins"] == first["matches_played"] == 2 and first["losses"] == 0
    races = data["award_progress"]["races"]
    assert next(r for r in races if r["category_key"] == "most_improved")["entries"][0]["player_id"] == 1
    sb.tables["players"][0]["rating"] = 2200
    changed = build_public_league_results(sb, **ARGS)
    assert changed["standings"][0] == {**first, "rating": 2200, "rating_jupr": 5.5}
    assert changed["award_progress"] == data["award_progress"]
    meta["rules_config"]["overview"]["league_format"] = "round_robin"
    assert build_public_league_results(sb, **ARGS)["standings"][0]["upset_wins"] == 1
    meta.update(status="archived", is_active=False)
    archived = build_public_league_results(sb, **ARGS)
    assert archived["standings"][0]["rating_jupr"] == 4.05
    assert archived["league"]["rating_as_of"] == "last_game"


def test_rating_gain_unknown_when_one_snapshot_missing_and_removed_games_drop_out():
    sb, meta = setup_season()
    sb.tables["matches"][0]["t1_p1_r_end"] = None
    data = build_public_league_results(sb, **ARGS)
    assert data["standings"][0]["rating_delta_jupr"] is None
    assert data["weekly_results"][0]["rating_delta_jupr"] is None
    assert data["standings"][0]["wins"] == 2
    _, awards, *_ = _award_inputs(sb, **ARGS, metadata=meta)
    assert next(a for a in awards if a["category_key"] == "most_improved")["player_id"] == 2
    sb.tables["matches"][0]["deleted_at"] = "2027-01-03"
    after = build_public_league_results(sb, **ARGS)
    assert after["standings"][0]["rating_delta_jupr"] == .05
    assert not after["award_progress"]["awards"]


def test_same_record_across_leaderboard_profile_manager_and_print(monkeypatch):
    monkeypatch.setenv("JUPR_ENABLE_NEXT_ADMIN_LEAGUE_MANAGER", "1")
    sb, _ = setup_season()
    board = build_public_leaderboard(sb, **ARGS, status="all")
    assert board["scope"]["rating_mode"] == "overall_stats"
    assert "highest_rating" not in board["highlights"]
    assert [row["rank"] for row in board["leaderboard"]] == [1, 1, 3, 3]
    assert board["leaderboard"][0]["rating_gain_jupr"] == .075
    profile_store = ProfileStore()
    profile_store.rows_by_table = sb.tables
    member = get_public_player_profile(profile_store, club_id="club", player_id=1)["league_ratings"][0]
    assert member["rating_jupr"] == 4.0 and member["rating_gain_jupr"] == .075
    assert _fetch_league_ratings(sb, club_id="club", player_id=1) == []
    assert get_public_match_explorer_contexts(sb, club_id="club") == ["OVERALL"]
    detail = get_admin_league_manager_detail(sb, **ARGS)
    assert detail["standings"][0]["rating_gain_jupr"] == .075
    assert detail["roster"][0]["rating"] == 1600
    printed = build_admin_league_printout(sb, **ARGS)
    assert printed["weekly_rating_leaders"][0]["rating_delta_jupr"] == .075


def test_rank_order_respects_league_configuration():
    rows = [{"player_id": 1, "wins": 2, "points_for": 30, "point_differential": 6, "games": 3},
            {"player_id": 2, "wins": 2, "points_for": 22, "point_differential": 10, "games": 2},
            {"player_id": 3, "wins": 1, "points_for": 34, "point_differential": -3, "games": 4}]
    for rule, winner in (("wins_then_total_points", 1), ("wins_then_point_differential", 2),
                         ("points_then_point_differential", 3)):
        assert rank_records(rows, rule)[0]["player_id"] == winner


def test_live_plan_and_full_replay_only_compute_one_rating():
    sb, meta = setup_season()
    sb.tables["players"] = _seed_players()
    sb.tables["league_ratings"] = []
    sb.tables["matches"] = [game(), game(2, league="OVERALL", rating_scope="overall_only",
                                           score_t1=2, score_t2=11), game(3, rating_bonus_elo=3)]
    plan = process_matches(sb.tables["matches"], supabase=sb, club_id="club", name_to_id={},
                           df_players_all=pd.DataFrame(sb.tables["players"]), df_leagues=pd.DataFrame(),
                           df_meta=pd.DataFrame([meta]), build_write_plan_only=True)["write_plan"]
    assert len(plan["league_rating_updates"]) == 4
    assert all("league_k_factor" not in m["rating_parameters"] for m in plan["match_rows"])
    replay_history(supabase=sb, club_id="club", df_meta=pd.DataFrame([meta]), target_reset=FULL_RESET_LABEL)
    assert len(sb.tables["league_ratings"]) == 4
    for member in sb.tables["league_ratings"]:
        pid = member["player_id"]
        live = next(x["after"] for x in plan["league_rating_updates"] if x["player_id"] == pid)
        overall = next(x["after"] for x in plan["player_updates"] if x["player_id"] == pid)
        assert float(member["rating"]) == pytest.approx(live["rating"], abs=.0001)
        assert live["rating"] == overall["rating"]
        assert live["matches_played"] == member["matches_played"] == 2
        assert overall["matches_played"] == 3


def test_draft_settings_cannot_enable_or_remove_scoring_policy(monkeypatch):
    monkeypatch.setenv("JUPR_ENABLE_NEXT_ADMIN_LEAGUE_MANAGER", "1")
    sb, meta = setup_season()
    meta.update(status="draft", is_active=False)
    for expected in (True, False):
        if not expected:
            sb.tables["leagues_metadata"][0]["rules_config"].pop("rating_mode", None)
        patch = {"rules_config": {"overview": {"league_format": "ladder"},
                                  "rating_mode": "old" if expected else "overall_stats"}}
        update_admin_league_manager_settings(sb, **ARGS, actor_email="admin@example.org", actor_role="club_owner",
                                             patch=patch, confirmation_text="SAVE LEAGUE")
        assert uses_overall(sb.tables["leagues_metadata"][0]) == expected
