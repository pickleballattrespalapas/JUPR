"""An authorized club admin can continue a public organizer's existing RR."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from services.api import admin_play_generator_routes as routes
from jupr_app.services import public_play_generator_service as public
from jupr_app.services.public_live_operation_service import PublicLiveConflictError
from test_generator_submissions import Database
from test_public_play_generator_service import matches


@pytest.fixture
def session_api(monkeypatch):
    db = Database()
    created = public.create_public_play_generator_session(
        db, club_id="club", generator_kind="round_robin", play_format="doubles",
        title="Someone else's RR", participant_names=[f"Player {i}" for i in range(1, 9)],
        participant_player_ids={}, total_rounds=3, court_count=2, rating_mode="unrated",
        preview_fingerprint=None, idempotency_key="public-create-resume", requester_hash="a" * 64,
        token_secret="x" * 48,
    )
    db.db["admin_role_assignments"] = [
        {"club_id": club, "email": f"{user}@example.test", "role": role}
        for user, club, role in [("admin", "club", "administrator"),
                                 ("reader", "club", "read_only"),
                                 ("other", "other-club", "administrator")]
    ]

    def authenticate(authorization):
        if not authorization:
            raise HTTPException(401, "Sign in")
        return SimpleNamespace(email=f"{authorization.removeprefix('Bearer ')}@example.test", user_id=None)

    monkeypatch.setattr(routes, "authenticate_bearer", authenticate)
    monkeypatch.setattr(routes, "_require_write_gate", lambda *_args: None)
    app = FastAPI()
    routes.install_admin_play_generator_routes(app, get_supabase_client=lambda: db)
    client = TestClient(app)
    base = f"/admin/clubs/club/play-generators/sessions/{created['session']['session_key']}"
    return db, created, client, base


def test_different_admin_scores_advances_and_finishes_without_changing_owner(session_api):
    db, created, client, base = session_api
    headers = {"Authorization": "Bearer admin"}
    original = deepcopy(db.db["live_sessions"][0])
    session = client.get(base, headers=headers).json()["session"]
    assert session["capabilities"]["can_score"] is True
    assert session["event"]["rounds"] == created["session"]["event"]["rounds"]
    scores = [{"match_id": m["id"], "score_a": 11, "score_b": 7}
              for m in matches(session["event"]["rounds"][0])]
    body = {"expected_version": session["version"], "idempotency_key": "admin-resume-score", "scores": scores}
    response = client.patch(base + "/rounds/1/scores", headers=headers, json=body)
    assert response.status_code == 200, response.text
    assert client.patch(base + "/rounds/1/scores", headers=headers, json=body).json()["idempotent_replay"] is True
    session = response.json()["session"]
    stored = db.db["live_sessions"][0]
    for key in ["session_key", "edit_token_hash", "created_by_email", "source", "created_at"]:
        assert stored.get(key) == original.get(key)
    assert stored["state"]["mode"] == "public_play_generator"
    assert stored["version"] == int(original.get("version") or 1) + 1
    assert session["event"]["rounds"][1:] == created["session"]["event"]["rounds"][1:]

    owner_args = dict(club_id="club", session_key=session["session_key"],
                      edit_token=created["edit_token"], requester_hash="a" * 64)
    with pytest.raises(PublicLiveConflictError):
        public.advance_public_play_generator_session(db, **owner_args,
            expected_version=created["session"]["version"], idempotency_key="owner-stale-advance")
    # The original organizer can resume after refreshing, then stale admin pages conflict.
    owner = public.get_public_play_generator_session(db, club_id="club", session_key=session["session_key"])["session"]
    public.advance_public_play_generator_session(db, **owner_args,
        expected_version=owner["version"], idempotency_key="owner-fresh-advance")
    stale = client.post(base + "/advance", headers=headers,
        json={"expected_version": session["version"], "idempotency_key": "admin-stale-advance"})
    assert stale.status_code == 409, stale.text
    session = client.get(base, headers=headers).json()["session"]
    for suffix in ["/rounds/2/skip", "/advance", "/rounds/3/skip", "/complete"]:
        response = client.post(base + suffix, headers=headers, json={"expected_version": session["version"],
            "idempotency_key": "admin-resume-" + suffix.replace("/", "-"), "reason": "No time to play",
            "confirmation_text": "COMPLETE SESSION" if suffix == "/complete" else ""})
        assert response.status_code == 200, response.text
        session = response.json()["session"]
    assert session["status"] == "completed"
    assert session["event"]["rounds"][0]["status"] == "saved"
    assert len(db.db["live_sessions"]) == 1
    assert not db.db["matches"]
    assert any(row.get("actor_email") == "admin@example.test" for row in db.db["admin_activity_log"])


@pytest.mark.parametrize("user,status", [(None, 401), ("reader", 403), ("other", 403)])
def test_resume_requires_score_permission_in_the_session_club(session_api, user, status):
    db, created, client, base = session_api
    before = deepcopy(db.db["live_sessions"])
    headers = {"Authorization": f"Bearer {user}"} if user else {}
    response = client.post(base + "/rounds/1/skip", headers=headers, json={
        "expected_version": before[0]["updated_at"], "idempotency_key": "denied-resume-round"})
    assert response.status_code == status, response.text
    assert db.db["live_sessions"] == before


@pytest.mark.parametrize("lock", ["submitted", "published"])
def test_resume_keeps_submitted_and_published_results_locked(session_api, lock):
    db, created, client, base = session_api
    row = db.db["live_sessions"][0]
    row["state"]["generator_submission" if lock == "submitted" else "official_publish"] = (
        {"status": "pending"} if lock == "submitted" else {"published_match_ids": ["official-match"]})
    before = deepcopy(row)
    headers = {"Authorization": "Bearer admin"}
    assert client.get(base, headers=headers).json()["session"]["capabilities"]["can_manage"] is False
    response = client.patch(base + "/rounds/1/scores", headers=headers, json={
        "expected_version": row["updated_at"], "idempotency_key": "locked-resume-score",
        "scores": [{"match_id": m["id"], "score_a": 11, "score_b": 7}
                   for m in matches(created["session"]["event"]["rounds"][0])]})
    assert response.status_code == 400, response.text
    assert db.db["live_sessions"][0] == before
