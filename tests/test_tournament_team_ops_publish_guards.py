from __future__ import annotations

import pytest

from tests.conftest import require_api_dependency

require_api_dependency("fastapi")
require_api_dependency("supabase")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from jupr_app.services import admin_tournament_match_publish_service as publish_service
from jupr_app.services import admin_tournament_team_competition_service as team_service
from jupr_app.services.admin_tournament_ops_service import (
    get_admin_tournament_ops_snapshot,
)
from jupr_app.services.admin_tournament_team_competition_service import (
    get_admin_team_tournament_snapshot,
)
from services.api import admin_tournament_routes
from services.api import admin_tournament_team_competition_routes as team_routes
from tests.test_admin_match_log_service import FakeSupabase


class TrackingSupabase(FakeSupabase):
    def __init__(self, tables):
        super().__init__(tables)
        self.opened_tables: list[str] = []

    def table(self, name):
        self.opened_tables.append(str(name))
        return super().table(name)


def _ops_tables():
    return {
        "tournaments": [
            {
                "id": "tournament-1",
                "club_id": "club-1",
                "name": "Team tournament",
                "status": "PUBLISHED",
            }
        ],
        "tournament_event_draws": [
            {
                "id": "standard-draw",
                "tournament_id": "tournament-1",
                "name": "Standard draw",
                "draw_kind": "STANDARD",
            },
            {
                "id": "child-draw",
                "tournament_id": "tournament-1",
                "name": "Protected child",
                "draw_kind": "TEAM_RATING_CHILD",
                "hidden_from_primary_ops": True,
            },
        ],
        "tournament_teams": [],
        "tournament_games": [
            {
                "id": "child-game",
                "tournament_id": "tournament-1",
                "draw_id": "child-draw",
                "team_match_game_id": "team-child",
                "score_a": 11,
                "score_b": 7,
            }
        ],
        "tournament_team_match_games": [
            {
                "id": "team-child",
                "tournament_id": "tournament-1",
                "rating_draw_id": "child-draw",
                "tournament_game_id": "child-game",
                "counts_for_rating": True,
                "status": "FINAL",
                "match_format": "DOUBLES",
                "team_a_player_ids": [1, 2],
                "team_b_player_ids": [3, 4],
                "score_a": 11,
                "score_b": 7,
            }
        ],
        "matches": [
            {
                "id": "official-child",
                "club_id": "club-1",
                "tournament_id": "tournament-1",
                "tournament_game_id": "child-game",
                "match_format": "doubles",
                "t1_p1": 1,
                "t1_p2": 2,
                "t2_p1": 3,
                "t2_p2": 4,
                "score_t1": 11,
                "score_t2": 7,
            }
        ],
    }


def test_disabled_team_feature_omits_child_queue_and_child_table_reads(
    monkeypatch,
):
    monkeypatch.setenv("JUPR_ENABLE_NEXT_ADMIN_TOURNAMENTS", "1")
    monkeypatch.setenv("JUPR_ENABLE_TOURNAMENT_TEAM_COMPETITION", "0")
    supabase = TrackingSupabase(_ops_tables())

    snapshot = get_admin_tournament_ops_snapshot(
        supabase,
        club_id="club-1",
        tournament_id="tournament-1",
    )

    assert snapshot["rating_child_draws"] == []
    assert snapshot["rating_child_publish_queue"] == []
    assert snapshot["summary"]["rating_children"] == 0
    assert [row["id"] for row in snapshot["draws"]] == ["standard-draw"]
    assert "tournament_team_match_games" not in supabase.opened_tables


def test_ops_and_team_snapshots_require_an_exact_canonical_child(monkeypatch):
    monkeypatch.setenv("JUPR_ENABLE_NEXT_ADMIN_TOURNAMENTS", "1")
    monkeypatch.setenv("JUPR_ENABLE_TOURNAMENT_TEAM_COMPETITION", "1")
    tables = _ops_tables()

    ops_snapshot = get_admin_tournament_ops_snapshot(
        TrackingSupabase(tables),
        club_id="club-1",
        tournament_id="tournament-1",
    )
    team_snapshot = get_admin_team_tournament_snapshot(
        TrackingSupabase(tables),
        club_id="club-1",
        tournament_id="tournament-1",
    )

    assert ops_snapshot["rating_child_publish_queue"][0]["publish_state"] == "PUBLISHED"
    assert team_snapshot["game_publish_state"]["team-child"] == "PUBLISHED"

    tables["matches"][0]["score_t1"] = 10
    drifted_ops = get_admin_tournament_ops_snapshot(
        TrackingSupabase(tables),
        club_id="club-1",
        tournament_id="tournament-1",
    )
    drifted_team = get_admin_team_tournament_snapshot(
        TrackingSupabase(tables),
        club_id="club-1",
        tournament_id="tournament-1",
    )

    assert (
        drifted_ops["rating_child_publish_queue"][0]["publish_state"]
        == "RECONCILE_REQUIRED"
    )
    assert (
        drifted_team["game_publish_state"]["team-child"]
        == "RECONCILE_REQUIRED"
    )


def test_child_publish_service_refuses_disabled_feature_before_child_table_read(
    monkeypatch,
):
    monkeypatch.setattr(
        publish_service,
        "is_admin_team_tournament_enabled",
        lambda: False,
    )

    class ForbiddenSupabase:
        def table(self, _name):
            raise AssertionError("child table should not be read")

    with pytest.raises(PermissionError, match="disabled"):
        publish_service._validate_team_rating_child_publish_source(
            ForbiddenSupabase(),
            tournament_id="tournament-1",
            draw={"id": "child-draw", "draw_kind": "TEAM_RATING_CHILD"},
            teams=[],
            games=[],
            playoff_winner_bonus_elo=0,
        )


def test_protected_child_publish_fails_closed_without_canonical_tournament_readiness(
    monkeypatch,
):
    monkeypatch.setenv("JUPR_ENABLE_NEXT_ADMIN_TOURNAMENTS", "1")
    monkeypatch.setattr(
        publish_service,
        "is_admin_team_tournament_enabled",
        lambda: True,
    )
    tables = _ops_tables()
    tables["matches"] = []
    supabase = TrackingSupabase(tables)

    with pytest.raises(ValueError, match="official publishing is blocked"):
        publish_service.publish_admin_tournament_draw_matches(
            supabase,
            club_id="club-1",
            tournament_id="tournament-1",
            draw_id="child-draw",
            actor_email="owner@example.com",
            actor_role="club_owner",
            confirmation_text="PUBLISH MATCHES",
            source="next_team_tournament_child_publish",
        )

    assert tables["matches"] == []
    assert tables.get("tournament_admin_operations", []) == []
    assert tables.get("admin_activity_log", []) == []


def test_protected_child_publish_route_blocks_before_durable_intent(monkeypatch):
    monkeypatch.setenv("JUPR_ENABLE_NEXT_ADMIN_TOURNAMENTS", "1")
    monkeypatch.setattr(
        admin_tournament_routes,
        "is_admin_tournament_admin_enabled",
        lambda: True,
    )
    monkeypatch.setattr(
        admin_tournament_routes,
        "is_admin_team_tournament_enabled",
        lambda: True,
    )
    monkeypatch.setattr(
        admin_tournament_routes,
        "_resolve_tournament_role_or_403",
        lambda **_kwargs: ("owner@example.com", "club_owner"),
    )
    tables = _ops_tables()
    tables["matches"] = []
    supabase = TrackingSupabase(tables)
    app = FastAPI()
    admin_tournament_routes.install_admin_tournament_routes(
        app,
        get_supabase_client=lambda: supabase,
    )

    response = TestClient(app).post(
        "/admin/clubs/club-1/tournaments/admin/tournaments/tournament-1/"
        "draws/child-draw/matches/publish",
        headers={"Authorization": "Bearer local"},
        json={
            "confirmation_text": "PUBLISH MATCHES",
            "source": "next_team_tournament_child_publish",
        },
    )

    assert response.status_code == 400
    assert "official publishing is blocked" in response.json()["detail"]
    assert "Standard draw has no tournament games" in response.json()["detail"]
    assert tables.get("tournament_admin_operations", []) == []
    assert tables.get("admin_activity_log", []) == []


def test_child_publish_route_feature_gate_precedes_database_client(
    monkeypatch,
):
    app = FastAPI()
    opened = {"database": 0}
    monkeypatch.setattr(
        admin_tournament_routes,
        "is_admin_tournament_admin_enabled",
        lambda: True,
    )
    monkeypatch.setattr(
        admin_tournament_routes,
        "is_admin_team_tournament_enabled",
        lambda: False,
    )

    def forbidden_database():
        opened["database"] += 1
        raise AssertionError("database should not open")

    admin_tournament_routes.install_admin_tournament_routes(
        app,
        get_supabase_client=forbidden_database,
    )
    response = TestClient(app).post(
        "/admin/clubs/club-1/tournaments/admin/tournaments/tournament-1/"
        "draws/child-draw/matches/publish",
        headers={"Authorization": "Bearer not-read"},
        json={
            "confirmation_text": "PUBLISH MATCHES",
            "source": "next_team_tournament_child_publish",
        },
    )

    assert response.status_code == 403
    assert opened == {"database": 0}


def test_team_podium_publish_is_retired_before_snapshot_operation_or_rpc(monkeypatch):
    monkeypatch.setattr(
        team_service,
        "require_admin_team_tournament_runtime",
        lambda: None,
    )

    class ForbiddenSupabase:
        def table(self, _name):
            raise AssertionError("retired team podium publish must not read or write tables")

        def rpc(self, _name, _params):
            raise AssertionError("retired team podium publish must not call an RPC")

    with pytest.raises(
        PermissionError,
        match="TEAM_PODIUM_CANONICAL_REVIEW_UNAVAILABLE",
    ):
        team_service.replace_team_podium(
            ForbiddenSupabase(),
            club_id="club-1",
            tournament_id="tournament-1",
            draw_id="team-parent",
            expected_draw_updated_at="2026-08-15T13:00:00Z",
            publish=True,
            reason="",
            actor_email="owner@example.com",
            idempotency_key="team-podium-retired",
        )


def test_team_podium_publish_route_returns_403_without_domain_calls(monkeypatch):
    monkeypatch.setattr(team_routes, "is_admin_team_tournament_enabled", lambda: True)
    monkeypatch.setattr(
        team_service,
        "require_admin_team_tournament_runtime",
        lambda: None,
    )
    monkeypatch.setattr(
        team_routes,
        "require_tournament_admin_mutation_runtime",
        lambda _surface: None,
    )
    monkeypatch.setattr(
        team_routes,
        "_resolve_manage_role_or_403",
        lambda **_kwargs: ("owner@example.com", "club_owner"),
    )

    class ForbiddenSupabase:
        def table(self, _name):
            raise AssertionError("retired team podium publish must not read or write tables")

        def rpc(self, _name, _params):
            raise AssertionError("retired team podium publish must not call an RPC")

    app = FastAPI()
    team_routes.install_admin_tournament_team_competition_routes(
        app,
        get_supabase_client=lambda: ForbiddenSupabase(),
    )
    response = TestClient(app).post(
        "/admin/clubs/club-1/tournaments/admin/tournaments/tournament-1/"
        "team-competition/draws/team-parent/podium",
        headers={"Authorization": "Bearer local"},
        json={
            "idempotency_key": "team-podium-retired",
            "confirmation_text": "PUBLISH TEAM PODIUM",
            "expected_draw_updated_at": "2026-08-15T13:00:00Z",
            "publish": True,
            "podium": [],
        },
    )

    assert response.status_code == 403
    assert "TEAM_PODIUM_CANONICAL_REVIEW_UNAVAILABLE" in response.json()["detail"]


@pytest.mark.parametrize(
    ("operations_enabled", "official_enabled"),
    [
        (False, True),
        (True, False),
    ],
)
def test_official_publish_runtime_gates_precede_database_client(
    monkeypatch,
    operations_enabled,
    official_enabled,
):
    app = FastAPI()
    opened = {"database": 0}
    monkeypatch.setenv("JUPR_ENV", "staging")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "server-only")
    monkeypatch.setattr(
        admin_tournament_routes,
        "is_admin_tournament_admin_enabled",
        lambda: True,
    )
    if operations_enabled:
        monkeypatch.setenv(
            "JUPR_ENABLE_NEXT_ADMIN_TOURNAMENT_OPERATIONS_MUTATIONS",
            "1",
        )
    else:
        monkeypatch.delenv(
            "JUPR_ENABLE_NEXT_ADMIN_TOURNAMENT_OPERATIONS_MUTATIONS",
            raising=False,
        )
    if official_enabled:
        monkeypatch.setenv(
            "JUPR_ENABLE_NEXT_ADMIN_TOURNAMENT_OFFICIAL_PUBLISH",
            "1",
        )
    else:
        monkeypatch.delenv(
            "JUPR_ENABLE_NEXT_ADMIN_TOURNAMENT_OFFICIAL_PUBLISH",
            raising=False,
        )

    def forbidden_database():
        opened["database"] += 1
        raise AssertionError("database should not open")

    admin_tournament_routes.install_admin_tournament_routes(
        app,
        get_supabase_client=forbidden_database,
    )
    response = TestClient(app).post(
        "/admin/clubs/club-1/tournaments/admin/tournaments/tournament-1/"
        "draws/draw-1/matches/publish",
        headers={"Authorization": "Bearer not-read"},
        json={
            "confirmation_text": "PUBLISH MATCHES",
            "source": "next_tournament_ops_publish_matches",
        },
    )

    assert response.status_code == 403
    assert opened == {"database": 0}


def test_team_snapshot_uses_only_complete_eligible_director_awards():
    tables = _ops_tables()
    scope = {"tournament_id": "tournament-1", "event_option_id": "event-1"}
    tables["tournament_event_options"] = [
        {"id": "event-1", "tournament_id": "tournament-1", "team_playoff_format": "TOP_2_FINAL"}
    ]
    tables["tournament_event_draws"] = [
        {**scope, "id": "parent", "draw_kind": "TEAM_PARENT"}
    ]
    tables["tournament_four_player_teams"] = [
        {
            **scope, "draw_id": "parent", "id": team_id, "name": team_id,
            "status": "CONFIRMED", "eligibility_state": "NOT_REQUIRED",
        }
        for team_id in ("team-a", "team-b", "team-c")
    ]
    tables["tournament_team_matchups"] = [
        {
            **scope, "draw_id": "parent", "stage": "PLAYOFF", "playoff_game_code": "FINAL",
            "status": "FINAL", "winner_team_id": "team-a", "loser_team_id": "team-b",
        }
    ]

    def preview():
        snapshot = get_admin_team_tournament_snapshot(
            TrackingSupabase(tables), club_id="club-1", tournament_id="tournament-1"
        )
        return snapshot["calculated_podium_by_draw"]["parent"]

    tables["tournament_four_player_podium"] = []
    assert preview()[0] == {"placement": 1, "team_id": "team-a"}
    ruling = [
        {"placement": 1, "team_id": "team-c"},
        {"placement": 2, "team_id": "team-b"},
        {"placement": 3, "team_id": "team-a"},
    ]
    awards = [
        {**place, "source": "DIRECTOR_AWARD", "tournament_id": "tournament-1", "draw_id": "parent"}
        for place in reversed(ruling)
    ]
    tables["tournament_four_player_podium"] = awards
    assert preview() == ruling
    tables["tournament_four_player_podium"] = awards[:2]
    assert preview() is None
    tables["tournament_four_player_podium"] = awards
    awards[0]["source"] = "CALCULATED"
    assert preview() is None
    awards[0]["source"] = "DIRECTOR_AWARD"
    teams = tables["tournament_four_player_teams"]
    teams[2]["event_option_id"] = "another-event"
    assert preview() is None
    teams[2]["event_option_id"] = "event-1"
    teams[2]["status"] = "WITHDRAWN"
    assert preview() is None

    class UnavailableAwards(TrackingSupabase):
        def table(self, name):
            if name == "tournament_four_player_podium":
                raise RuntimeError("temporarily unavailable")
            return super().table(name)

    teams[2]["status"] = "CONFIRMED"
    snapshot = get_admin_team_tournament_snapshot(
        UnavailableAwards(tables), club_id="club-1", tournament_id="tournament-1"
    )
    assert snapshot["calculated_podium_by_draw"]["parent"] is None
    assert any("podium unavailable" in message for message in snapshot["warnings"])


def test_explicit_team_review_requires_exact_official_games_and_stale_check(monkeypatch):
    monkeypatch.setattr(team_service, "require_admin_team_tournament_runtime", lambda: None)
    from jupr_app.services import admin_tournament_ops_service as ops

    monkeypatch.setattr(ops, "require_admin_tournament_official_publish_runtime", lambda: None)
    medals = [{"placement": i, "team_id": str(i)} for i in (1, 2, 3)]
    state = {
        "tournament": {"status": "ACTIVE"},
        "draws": [{"id": "parent", "status": "draft", "review_stamp": "current"}],
        "calculated_podium_by_draw": {"parent": medals}, "podium": [],
        "matchups": [{"id": "match", "draw_id": "parent"}],
        "games": [{"id": "game", "matchup_id": "match", "counts_for_rating": True}],
        "game_publish_state": {"game": "RECONCILE_REQUIRED"},
    }
    monkeypatch.setattr(team_service, "get_admin_team_tournament_snapshot", lambda *a, **kw: state)
    calls = []
    monkeypatch.setattr(team_service, "_call_rpc", lambda client, name, args: calls.append((name, args)))

    def submit(stamp):
        team_service.replace_team_podium(
            None, club_id="club", tournament_id="tour", draw_id="parent",
            expected_draw_updated_at="2026-12-31T00:00:00Z", publish=True,
            reason="Reviewed results", actor_email="director@example.invalid",
            idempotency_key="review-team-closeout", podium=medals, review_stamp=stamp,
        )

    with pytest.raises(ValueError, match="STALE"):
        submit("old")
    with pytest.raises(ValueError, match="Reconcile"):
        submit("current")
    assert not calls
    state["game_publish_state"]["game"] = "PUBLISHED"
    submit("current")
    assert len(calls) == 1
    assert calls[0][0] == "admin_publish_reviewed_team_podium"
    assert calls[0][1]["p_podium"] == medals
    assert calls[0][1]["p_review_stamp"] == "current"
