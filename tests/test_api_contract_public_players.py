from __future__ import annotations

from pathlib import Path
import re

import pytest

from tests.conftest import require_api_dependency

require_api_dependency("fastapi")
require_api_dependency("supabase")

from fastapi.testclient import TestClient

from services.api.main import app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        "services.api.main.get_club",
        lambda club_slug: {"id": "club-1", "slug": club_slug, "name": "Tres Palapas"},
    )
    monkeypatch.setattr("services.api.main.get_supabase_client", lambda: object())
    return TestClient(app)


def test_player_directory_contract_forwards_active_search_sort_and_paging(client, monkeypatch):
    captured = {}

    def fake_directory(_supabase, **kwargs):
        captured.update(kwargs)
        return {
            "players": [{"id": 1, "name": "Public Alias", "display_name": "Public Alias", "rating_jupr": 4.0, "is_active": True}],
            "filters": {"search": "alias", "status": "active", "sort": "name"},
            "summary": {"public_players": 1, "active_players": 1, "inactive_players": 0, "filtered_players": 1},
            "pagination": {"total": 1, "limit": 25, "offset": 25, "has_more": False},
        }

    monkeypatch.setattr("services.api.main.build_public_player_directory", fake_directory)
    response = client.get("/clubs/tres-palapas/players?q=alias&status=active&sort=name&limit=25&offset=25")

    assert response.status_code == 200
    assert captured == {"club_id": "club-1", "search": "alias", "status": "active", "sort": "name", "limit": 25, "offset": 25}
    payload = response.json()
    assert payload["club"] == {"id": "club-1", "slug": "tres-palapas", "name": "Tres Palapas"}
    assert payload["players"][0]["name"] == "Public Alias"
    assert payload["filters"]["status"] == "active"


def test_player_directory_defaults_to_all(client, monkeypatch):
    captured = {}

    def fake_directory(_supabase, **kwargs):
        captured.update(kwargs)
        return {"players": [], "filters": {"search": "", "status": "active", "sort": "rating"}, "summary": {}, "pagination": {}}

    monkeypatch.setattr("services.api.main.build_public_player_directory", fake_directory)
    response = client.get("/clubs/tres-palapas/players")

    assert response.status_code == 200
    assert captured["status"] == "all"
    assert captured["sort"] == "rating"
    assert captured["limit"] == 100
    assert captured["offset"] == 0


def test_player_profile_contract_exposes_parity_sections_and_forwards_limits(client, monkeypatch):
    captured = {}

    def fake_profile(_supabase, **kwargs):
        captured.update(kwargs)
        return {
            "player": {"id": 1, "name": "Public Alias", "display_name": "Public Alias", "rating_jupr": 4.0, "is_active": True},
            "identity": {"display_name": "Public Alias", "public_name_policy": "public_display_name", "verification_status": "available"},
            "verified_updates": {"status": "available", "can_request": True},
            "rating_summary": {"current_rating_jupr": 4.0, "last_10_record": "1-0"},
            "rating_breakdowns": [{"format": "singles", "label": "Singles", "matches": 1, "wins": 1, "losses": 0}],
            "rating_history": [],
            "league_ratings": [],
            "awards": {"badge_count": 0, "badge_award_count": 0, "trophy_count": 0, "prestige_total": 0, "badges": [], "trophies": []},
            "relationships": {"best_partner": None, "rival": None, "partners": [], "rivals": []},
            "social": {"available": True, "identity": {"linked": False, "label": "No linked Club Social identity"}, "summary": {"events": 0, "matches": 0, "wins": 0, "losses": 0, "score_diff": 0, "last_appearance": None}, "skill_breakdown": [], "recent_events": []},
            "recent_matches": [],
            "match_history": [],
            "history": {"total_matches": 0, "recent_limit": 7, "history_limit": 80, "has_more": False},
        }

    monkeypatch.setattr("services.api.main.get_public_player_profile", fake_profile)
    response = client.get("/clubs/tres-palapas/players/1?recent_limit=7&history_limit=80&history_offset=80&history_league=Fall+2025")

    assert response.status_code == 200
    assert captured == {"club_id": "club-1", "player_id": "1", "recent_match_limit": 7, "history_limit": 80, "history_offset": 80, "history_league": "Fall 2025", "trophy_club_slug": None}
    payload = response.json()
    for field in ("identity", "verified_updates", "rating_summary", "rating_breakdowns", "rating_history", "awards", "relationships", "social", "match_history"):
        assert field in payload
    assert payload["identity"]["display_name"] == "Public Alias"


@pytest.mark.parametrize("visibility,display,expected", [
    ({}, {}, "tres-palapas"),
    ({"tournaments": "private"}, {}, None),
    ({"players": "private"}, {}, None),
    ({}, {"profile_trophies": False}, None),
])
def test_profile_tournament_details_follow_published_settings(client, monkeypatch, visibility, display, expected):
    monkeypatch.setattr("services.api.club_site_routes.published_shell", lambda *_: {
        "club_id": "club-1", "slug": "tres-palapas", "document": {"page_visibility": visibility, "display": display},
    })
    seen = []
    def profile(_db, **kwargs):
        seen.append(kwargs["trophy_club_slug"])
        return {"awards": {"trophies": []}}
    monkeypatch.setattr("services.api.main.get_public_player_profile", profile)
    assert client.get("/clubs/tres-palapas/players/1?trophy_details=true").status_code == 200
    assert seen == [expected]


def test_unknown_player_is_a_stable_404(client, monkeypatch):
    monkeypatch.setattr("services.api.main.get_public_player_profile", lambda *_args, **_kwargs: None)

    response = client.get("/clubs/tres-palapas/players/not-found")

    assert response.status_code == 404
    assert response.json() == {"detail": "player not found"}


def test_player_share_preview_uses_scoped_metadata_endpoint(client, monkeypatch):
    """Exercise the frontend preview's actual route without loading a profile."""
    source = (Path(__file__).resolve().parents[1] / "apps/web/lib/shareMetadataCore.ts").read_text()
    route = re.search(r"/players/\$\{encodeURIComponent\(parts\[3\]\)\}(/share-metadata)", source)
    assert route, "Locate the lightweight player preview request."
    captured = {}
    monkeypatch.setattr("services.api.club_site_routes.published_shell", lambda *_: {"club_id": "club-1"})

    def metadata(_supabase, **kwargs):
        captured.update(kwargs)
        return {"player": {"id": 1, "name": "Public Alias", "display_name": "Public Alias", "email": "private"}}

    def no_full_profile(*_args, **_kwargs):
        raise AssertionError("Share previews must not load full player history")

    monkeypatch.setattr("jupr_app.services.public_player_service.get_public_player_share_metadata", metadata)
    monkeypatch.setattr("services.api.main.get_public_player_profile", no_full_profile)
    response = client.get(f"/clubs/tres-palapas/players/1{route.group(1)}")

    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert captured == {"club_id": "club-1", "player_id": "1"}
    assert response.json()["player"]["display_name"] == "Public Alias"
    assert "private" not in response.text


def test_player_share_metadata_rechecks_publication_before_player_read(client, monkeypatch):
    from fastapi import HTTPException

    def hidden(*_args):
        raise HTTPException(status_code=404, detail="Club website is not published.")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Unpublished club cannot load metadata")

    monkeypatch.setattr("services.api.club_site_routes.published_shell", hidden)
    monkeypatch.setattr("jupr_app.services.public_player_service.get_public_player_share_metadata", forbidden)
    assert client.get("/clubs/tres-palapas/players/1/share-metadata").status_code == 404


@pytest.mark.parametrize("missing", [True, False])
def test_player_share_metadata_404_or_503_without_private_error(client, monkeypatch, missing):
    monkeypatch.setattr("services.api.club_site_routes.published_shell", lambda *_: {"club_id": "club-1"})

    def unavailable(*_args, **_kwargs):
        if missing:
            return None
        raise RuntimeError("private database error")

    monkeypatch.setattr("jupr_app.services.public_player_service.get_public_player_share_metadata", unavailable)
    response = client.get("/clubs/tres-palapas/players/1/share-metadata")
    assert response.status_code == (404 if missing else 503)
    assert "private database error" not in response.text


def test_player_match_endpoint_forwards_pagination(client, monkeypatch):
    captured = {}

    def fake_matches(_supabase, **kwargs):
        captured.update(kwargs)
        return [{"id": 41}]

    monkeypatch.setattr("services.api.main.get_public_matches", fake_matches)
    response = client.get("/clubs/tres-palapas/players/1/matches?limit=50&offset=500")
    assert response.status_code == 200
    assert captured == {"club_id": "club-1", "player_id": "1", "limit": 50, "offset": 500}
    assert response.json()["matches"] == [{"id": 41}]


@pytest.mark.parametrize("suffix,function", [("", "get_public_player_profile"), ("/matches", "get_public_matches")])
def test_player_history_failure_is_not_returned_as_zero_matches(client, monkeypatch, suffix, function):
    from jupr_app.data.paged_reads import DataReadUnavailable

    def unavailable(*_args, **_kwargs):
        raise DataReadUnavailable("private database error")

    monkeypatch.setattr(f"services.api.main.{function}", unavailable)
    response = client.get(f"/clubs/tres-palapas/players/1{suffix}")
    assert response.status_code == 503
    assert "private database error" not in response.text
