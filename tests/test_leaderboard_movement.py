"""Movement and small trends share the existing public standings projection."""
from copy import deepcopy

from jupr_app.services.leaderboard_service import build_public_leaderboard
from services.api.main import _normalize_public_leaderboard_projection
from tests.test_leaderboard_read_reuse import bump, leaderboard_config, versioned_db
from tests.test_leaderboard_seasons import fixture, match
from tests.test_overall_league_statistics import ARGS, setup_season


def standings(db, **kwargs):
    params = {"club_id": "club-1", "status": "all", "season": "all", **kwargs}
    return _normalize_public_leaderboard_projection(build_public_leaderboard(db, **params))


def sample():
    db = versioned_db()
    for player, rating, start in zip(db.store["players"], [1640, 1700, 1400], [1400, 1450, 1300]):
        player.update(rating=rating, starting_rating=start, matches_played=30)
    db.store["matches"] = [
        match(i, f"2024-09-{10 + i:02}T15:00:00Z", before=1540 + 10 * i, after=1550 + 10 * i,
              t1_p2_r=1500, t1_p2_r_end=1500, t2_p1_r=1400, t2_p1_r_end=1400)
        for i in range(1, 6)
    ] + [
        match(6, "2024-09-16T21:00:00Z", before=1600, after=1620,
              t1_p2_r=1500, t1_p2_r_end=1660, t2_p1_r=1400, t2_p1_r_end=1400),
        # Same local day. Using just the last game would miss the swap.
        match(7, "2024-09-17T03:00:00Z", before=1620, after=1640,
              t1_p2_r=1660, t1_p2_r_end=1700, t2_p1_r=1400, t2_p1_r_end=1400),
    ]
    return db


def test_rank_change_is_independent_of_gain_search_sort_and_pagination():
    db = sample()
    initial = deepcopy(db.store)
    result = standings(db, sort="name", limit=1, player_id=1)
    assert result["movement"] == {"basis": "day", "date": "2024-09-16"}
    assert result["podium"] == [] and not result["podium_count"]  # Names are not a contest.
    assert [item["rank"] for item in result["player_options"]] == [1, 2, 3]
    assert result["leaderboard"][0]["rank"] == 2
    player = result["snapshot"]
    assert player["board_position"] == 1 and player["rank"] == 2
    assert player["rating_gain_jupr"] > 0 and player["rank_delta"] == -1
    assert player["rating_trend_jupr"] == [3.95, 3.975, 4, 4.05, 4.1]
    reads = len(db.match_queries)
    searched = standings(db, search="Avery", sort="name")
    assert searched["podium"] == [] and searched["snapshot"] == player
    assert searched["player_options"] == result["player_options"]
    paged = standings(db, limit=1, offset=2, player_id=1)
    assert paged["snapshot"] == {**player, "board_position": 2}
    assert paged["leaderboard"][0]["rank"] == 3
    assert [item["rank"] for item in paged["podium"]] == [1, 2, 3]
    assert [(row["player_id"], row["rank_delta"]) for row in paged["podium"]] == [(2, 1), (1, -1), (3, 0)]
    active = standings(db, status="active")
    assert [item["player_id"] for item in active["player_options"]] == [2, 1]
    assert len(db.match_queries) == reads
    assert db.store == initial


def test_stat_podium_tracks_selected_metric_without_changing_rank_or_fetching_history():
    db = sample()
    for row, wins, played, start in zip(db.store["players"], (13, 13, 22), (17, 17, 32), (1440, 1710, 1000)):
        row.update(wins=wins, losses=played - wins, matches_played=played, starting_rating=start)
    original = standings(db)
    reads = len(db.match_queries)
    for sort, ids, places in (
        ("win_pct", [2, 1, 3], [1, 1, 3]),
        ("matches", [3, 2, 1], [1, 2, 2]),
        ("wins", [3, 2, 1], [1, 2, 2]),
        ("gain", [3, 1, 2], [1, 2, 3]),
        ("rating", [2, 1, 3], [1, 2, 3]),
    ):
        result = standings(db, sort=sort, player_id=3, limit=1, offset=2)
        assert [p["player_id"] for p in result["podium"]] == ids
        assert [p["stat_place"] for p in result["podium"]] == places
        assert result["snapshot"]["rank"] == 3
        assert result["snapshot"]["board_position"] == ids.index(3) + 1
        assert result["snapshot"]["stat_place"] == places[ids.index(3)]
        assert result["leaderboard"][0]["player_id"] == ids[2]
        assert result["leaderboard"][0]["stat_place"] == places[2]
        assert result["player_options"] == original["player_options"]
    searched = standings(db, sort="matches", search="Avery")
    assert not searched["podium"] and searched["snapshot"]["stat_place"] == 2
    assert searched["snapshot"]["board_position"] == 3
    active = standings(db, sort="matches", status="active")
    assert [p["player_id"] for p in active["podium"]] == [2, 1]
    assert all(p["stat_place"] == 1 for p in active["podium"])
    # The inactive player's shared link must locate them by wins among all
    # players, without affecting either active player's place.
    outside = standings(db, sort="wins", status="active", player_id=3, limit=1)
    assert outside["snapshot"]["rank"] == 3
    assert outside["snapshot"]["stat_place"] == outside["snapshot"]["board_position"] == 1
    assert [(p["player_id"], p["stat_place"]) for p in outside["podium"]] == [(2, 1), (1, 1)]
    assert len(db.match_queries) == reads


def test_placements_handle_long_ties_and_incomplete_periods():
    db = sample()
    for pid in range(10, 17):
        db.store["players"].append({**db.store["players"][0], "id": pid, "name": f"Player {pid}"})
    board = standings(db, sort="matches", offset=6)
    assert board["podium_count"] == 10 and len(board["podium"]) == 6
    assert len(board["podium_ties"]) == 4
    assert all(set(row) == {"player_id", "player_name"} for row in board["podium_ties"])
    assert len({row["player_id"] for row in board["podium"] + board["podium_ties"]}) == 10
    assert all(p["stat_place"] == 1 for p in [*board["podium"], *board["leaderboard"]])
    # The seasonal history only has four participants, three in this club.
    # An idle player's synthetic zero gain should not beat a negative gain.
    db.store["matches"][4]["t1_p1_r"] = None
    db.store["players"][1]["rating"] = 1400
    bump(db)
    with_games = standings(db, season=None, sort="gain")
    assert {p["player_id"] for p in with_games["podium"]} == {2, 3}
    assert all(p["matches_played"] and p["rating_gain_jupr"] is not None for p in with_games["podium"])
    assert all("stat_place" not in p for p in with_games["leaderboard"] if not p["matches_played"])
    assert [p.get("stat_place") for p in with_games["leaderboard"]] == [1, 2] + [None] * 8
    assert with_games["leaderboard"][1]["rating_gain_jupr"] < 0


def test_missing_snapshots_never_create_a_false_change_or_a_continuous_line():
    db = sample()
    db.store["matches"][-2].update(t1_p1_r=None, t1_p1_r_end=None)
    board = standings(db)
    assert board["movement"] is None
    assert all("rank_delta" not in row for row in board["leaderboard"])
    assert "rating_trend_jupr" not in board["leaderboard"][1]
    assert len(board["leaderboard"][0]["rating_trend_jupr"]) == 5
    db.store["players"][0]["matches_played"] = 2
    bump(db)
    new = standings(db)["leaderboard"][1]
    assert new["rank_debut"] and "rank_delta" not in new
    closed = standings(fixture(), season=None)
    assert closed["movement"] is None
    assert closed["leaderboard"][0]["rating_trend_jupr"] == [4, 4.025]


def test_lightweight_board_uses_opening_ratings_without_a_new_history_read():
    db = sample()
    leaderboard_config(db)["cards"] = ["most_matches"]
    assert standings(db)["movement"] == {"basis": "start"}
    db.store["players"][0]["starting_rating"] = None
    assert standings(db)["movement"] is None
    past = standings(db, league_view="past", league_name="Past Season")
    assert past["first_active_league"] == "Pro"
    assert not db.match_queries


def test_unified_league_uses_record_and_tiebreak_including_cross_page_ties():
    db, _ = setup_season()
    db.tables["matches"][2].update(score_t1=4, score_t2=11)
    result = standings(db, **ARGS, limit=1)
    assert result["movement"] == {"basis": "day", "date": "2027-01-03"}
    assert result["podium_count"] == 4
    assert [(p["rank"], p["rank_delta"]) for p in result["podium"]] == [(1, 2), (1, 2), (3, -2), (3, -2)]
    snapshot = standings(db, **ARGS, player_id=1)["snapshot"]
    assert snapshot["rating_trend_jupr"] == [3.525, 4.05]
    assert snapshot["rating_gain_jupr"] == 0.075
    win_pct = standings(db, **ARGS, sort="win_pct")
    assert [p["stat_place"] for p in win_pct["podium"]] == [1, 1, 1, 1]
    assert [p["rank"] for p in win_pct["podium"]] == [1, 1, 3, 3]
    assert not standings(db, **ARGS, sort="name")["podium"]
    last = result["podium"][-1]
    pinned = standings(db, **ARGS, player_id=last["player_id"], limit=1)["snapshot"]
    assert pinned["rank"] == 3 and pinned["board_position"] == 4


def test_new_public_fields_are_bounded_and_do_not_leak_extra_data():
    raw = build_public_leaderboard(sample(), club_id="club-1")
    raw["player_options"][0].update(email="private", phone="private")
    raw["player_options"] *= 300
    raw["movement"] = {"basis": "day", "date": "private"}
    raw["podium"][0].update(rating_trend_jupr=[1, 2, "private"], rank_delta=True, phone="private")
    clean = _normalize_public_leaderboard_projection(raw)
    assert len(clean["player_options"]) == 500 and clean["movement"] is None
    assert set(clean["player_options"][0]) == {"player_id", "player_name", "rank"}
    assert not {"rating_trend_jupr", "rank_delta", "phone"}.intersection(clean["podium"][0])
