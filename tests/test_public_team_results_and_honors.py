"""A published team division has its own results and four recipients per medal."""
from copy import deepcopy
import json

import pytest

from jupr_app.services.public_player_service import get_public_player_profile
from jupr_app.services.public_tournament_results_service import build_public_tournament_results
from tests.test_public_player_service import FakeSupabase as ProfileDB
from tests.test_public_tournament_registration_service import FakeSupabase
from tests.test_public_tournament_results_service import _results_storage


def test_three_divisions_and_director_awards_share_the_results_page():
    tables = _results_storage()
    tables.update(tournament_four_player_teams=[], tournament_four_player_podium=[])
    for number in (5, 3, 4):
        event_id, draw_id = f"event{number}", f"team-draw-{number}"
        tables["tournament_event_options"].append({
            **tables["tournament_event_options"][0], "id": event_id, "competition_format": "FOUR_PLAYER_TEAM",
            "division_name": f"Mixed {number}", "event_family_label": "Team Tournament",
        })
        draw = {"id": draw_id, "tournament_id": "t1", "name": "Team parent", "status": "published",
                "draw_kind": "TEAM_PARENT", "event_option_id": event_id}
        tables["tournament_event_draws"].extend([
            draw, {**draw, "id": f"draft{number}", "status": "draft"},
            {**draw, "id": f"child{number}", "draw_kind": "TEAM_RATING_CHILD", "event_option_id": "event1"},
        ])
        for place in (3, 2, 1):
            team_id = f"internal-team-{number}-{place}"
            tables["tournament_four_player_teams"].append({
                "id": team_id, "tournament_id": "t1", "draw_id": draw_id, "status": "CONFIRMED",
                "eligibility_state": "ELIGIBLE", "name": f"Team {number}-{place}",
            })
            tables["tournament_four_player_podium"].append({
                "id": f"award-{number}-{place}", "tournament_id": "t1", "draw_id": draw_id,
                "placement": place, "team_id": team_id, "source": "DIRECTOR_AWARD", "published_at": "2026-12-31",
            })
    def read():
        return build_public_tournament_results(FakeSupabase(deepcopy(tables)), club_id="club-1", tournament_id="t1")

    result = read()
    assert len(result["draws"]) == 1
    assert [row["name"] for row in result["team_draws"]] == ["Mixed 3", "Mixed 4", "Mixed 5"]
    assert all(row["state"] == "COMPLETE" for row in result["team_draws"])
    assert [p["team_name"] for p in result["team_draws"][0]["podium"]] == ["Team 3-1", "Team 3-2", "Team 3-3"]
    assert "internal-team" not in json.dumps(result)
    tables["tournament_event_options"][-1]["enabled"] = False
    tables["tournament_four_player_teams"][0]["status"] = "WITHDRAWN"
    tables["tournament_four_player_podium"][1]["published_at"] = None
    tables["tournament_four_player_podium"][2]["draw_id"] = "team-draw-3"
    assert [(row["name"], row["state"]) for row in read()["team_draws"]] == [("Mixed 3", "COMPLETE"), ("Mixed 5", "LIVE")]


def team_profile():
    db = ProfileDB()
    tables = db.rows_by_table
    tables["player_badges"] = []
    tables["matches"][0].update(tournament_id="cup", context_type="tournament_draw", context_id="division",
                                 match_type="Tournament", league="Tournament · Winter Cup · Mixed 5.0")
    tables["tournament_registration_settings"] = [{"tournament_id": "cup", "published_at": "2026-12-21"}]
    member = {
        "id": "member", "player_id": 1, "team_id": "winners", "status": "ACCEPTED", "event_option_id": "event",
        "tournament_id": "cup", "tournament.club_id": "club-1",
        "tournament": {"id": "cup", "club_id": "club-1", "name": "Winter Cup", "status": "COMPLETED",
                       "end_date": "2026-12-31", "receipts": [{"action": "complete"}]},
        "team": {"id": "winners", "tournament_id": "cup", "name": "The Winners",
                 "event_option_id": "event", "status": "CONFIRMED", "eligibility_state": "ELIGIBLE",
                 "draw": {"id": "division", "tournament_id": "cup", "event_option_id": "event",
                          "draw_kind": "TEAM_PARENT", "status": "published"},
                 "event": {"id": "event", "tournament_id": "cup", "division_name": "Mixed 5.0",
                           "enabled": True, "event_family_label": "Team Tournament"},
                 "podium": [{"placement": 1, "published_at": "2027-01-01", "draw_id": "division", "tournament_id": "cup"}]},
    }
    tables["tournament_four_player_team_members"] = [member]
    return db, member


@pytest.mark.parametrize("placement", [1, 2, 3])
def test_award_and_match_point_to_same_public_team_division(placement):
    db, member = team_profile()
    member["team"]["podium"][0]["placement"] = placement
    db.rows_by_table["tournament_four_player_team_members"].append({**member, "id": "dupe"})
    before = deepcopy(db.rows_by_table)
    profile = get_public_player_profile(db, club_id="club-1", player_id=1, trophy_club_slug="club one")
    assert profile["awards"]["trophy_count"] == 1
    trophy, = profile["awards"]["trophies"]
    assert trophy["placement"] == placement and trophy["recipient"] == "The Winners"
    assert trophy["earned_at"] == "2026-12-31"
    assert trophy["results_href"] == "/clubs/club%20one/tournament-team-results/cup/division"
    for key in ("recent_matches", "match_history"):
        links = [row["team_results"] for row in profile[key] if row.get("team_results")]
        assert links == [{"tournament_id": "cup", "draw_id": "division"}]
    assert db.rows_by_table == before
    summary = get_public_player_profile(db, club_id="club-1", player_id=1)["awards"]
    assert summary["trophy_count"] == 1 and "results_href" not in summary["trophies"][0]


@pytest.mark.parametrize("change", ["removed", "other_club", "draft", "no_receipt", "unpublished", "other_draw",
                                    "disabled", "ineligible", "no_medal", "no_setup"])
def test_private_or_unawarded_team_does_not_grant_a_trophy(change):
    db, member = team_profile()
    team = member["team"]
    if change == "removed":
        member["status"] = "REMOVED"
    elif change == "other_club":
        member["tournament"]["club_id"] = "other"
    elif change == "draft":
        team["draw"]["status"] = "draft"
    elif change == "no_receipt":
        member["tournament"]["receipts"] = []
    elif change == "unpublished":
        team["podium"][0]["published_at"] = None
    elif change == "other_draw":
        team["podium"][0]["draw_id"] = "elsewhere"
    elif change == "disabled":
        team["event"]["enabled"] = False
    elif change == "ineligible":
        team["eligibility_state"] = "INELIGIBLE"
    elif change == "no_medal":
        team["podium"] = []
    else:
        db.rows_by_table["tournament_registration_settings"] = []
    profile = get_public_player_profile(db, club_id="club-1", player_id=1, trophy_club_slug="club")
    assert profile["awards"]["trophies"] == []
    assert any(m.get("team_results") for m in profile["match_history"]) == (change in {"no_medal", "other_draw", "unpublished"})
