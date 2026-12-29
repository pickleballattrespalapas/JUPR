from copy import deepcopy

import pytest

from jupr_app.domain.adaptive_play_engine import advance_generator_event, start_generator_event
from jupr_app.domain.world_cup import save_pool_game, world_cup_view
from jupr_app.services import world_cup_pool_service as pools
from jupr_app.services.generator_sharing_service import get_shared_generator, mutate_shared_generator
from jupr_app.services.public_live_operation_service import PublicLiveConflictError
from test_generator_round_controls_service import GeneratorSession
from test_world_cup import preview, play, resolve, finals


@pytest.fixture(params=["admin", "public"])
def cup(monkeypatch, request):
    monkeypatch.setenv("JUPR_PUBLIC_LIVE_TOKEN_SECRET", "x" * 48)
    session = GeneratorSession(request.param, rounds=3, player_count=12, court_count=3)
    session.stored.setdefault("version", 1)
    session.db.db["clubs"] = [{"id": "club", "slug": "club-slug"}]
    session.stored["state"]["page_state"]["event"] = start_generator_event(preview())
    session.reload()
    return session


def ref(cup):
    return dict(club_id="club", session_key=cup.session["session_key"])


def assign(cup, key="pool-1", player="p-1", **changes):
    args = dict(pool_key=key, action="pool_assign", player_id=player,
                expected_version=cup.reload()["version"], admin_authorized=cup.audience == "admin",
                edit_token=getattr(cup, "edit_token", None))
    return pools.manage_pool_link(cup.db, **ref(cup), **{**args, **changes})["pool_token"]


def read(cup, token, key="pool-1"):
    return pools.get_managed_pool(cup.db, **ref(cup), token=token, pool_key=key)


def write(cup, token, key="pool-1", match="wc-r1-c1", score=6, version=0, idem="test-game-1"):
    return pools.score_world_cup_game(cup.db, **ref(cup), pool_key=key, token=token,
        game={"match_id": match, "version": version, "score_a": 11, "score_b": score},
        idempotency_key=idem, requester_hash="a" * 64)


def test_manager_only_sees_their_pool_and_cannot_run_the_event(cup):
    with pytest.raises(ValueError):
        assign(cup, player="p-5")
    with pytest.raises(PermissionError):
        assign(cup, admin_authorized=False, edit_token="other-token")
    a, b = assign(cup), assign(cup, "pool-2", "p-5")
    assert a != b and a == assign(cup)
    assert not cup.stored["state"].get("generator_sharing")
    with pytest.raises(LookupError):
        get_shared_generator(cup.db, **ref(cup))
    assert set(read(cup, a)) == {"ok", "title", "pool"}
    card = read(cup, a)["pool"]
    assert {p["name"] for p in card["players"]} == {f"Player {i}" for i in range(1, 5)}
    assert len(card["games"]) == 3 and "Player 5" not in str(card)
    assert "nonce" not in str(cup.reload()) and a not in str(cup.session)
    with pytest.raises(PermissionError):
        read(cup, a, "pool-2")
    with pytest.raises(PermissionError):
        write(cup, a, "pool-2", "wc-r1-c2")
    with pytest.raises(ValueError, match="belong"):
        write(cup, a, match="wc-r1-c2", idem="wrong-match")
    with pytest.raises(PermissionError):
        assign(cup, admin_authorized=False, edit_token=a)
    with pytest.raises(PermissionError):
        mutate_shared_generator(cup.db, **ref(cup), edit_token=a, action="advance", body={},
            requester_hash="a" * 64, expected_version=str(cup.session["version"]), idempotency_key="wrong-role")
    new = assign(cup, player="p-2")
    with pytest.raises(PermissionError):
        read(cup, a)
    assert read(cup, new)["pool"]["managerId"] == "p-2"
    assign(cup, action="pool_revoke")
    with pytest.raises(PermissionError):
        write(cup, new)
    assert read(cup, b, "pool-2")["pool"]["managerId"] == "p-5"


def test_independent_progress_live_tables_and_new_grants_for_finals(cup):
    a = assign(cup)
    with pytest.raises(ValueError, match="earlier"):
        write(cup, a, match="wc-r2-c1", idem="too-early-1")
    for court in (1, 2, 3):
        key = f"pool-{court}"
        manager = assign(cup, key, f"p-{4*court-3}")
        for n in (1, 2, 3):
            write(cup, manager, key, f"wc-r{n}-c{court}", n+court, idem=f"save-p{court}-r{n}")
        session = cup.reload()
        view = session["world_cup"]
        assert {r["matches"] for r in view["opening"][court-1]["rows"]} == {3}
        if court < 3:
            assert not view["stageScored"] and not view["projected"]
            assert session["current_round_number"] == 1
            with pytest.raises(ValueError):
                finals(session["event"])
    assert view["stageScored"] and session["current_round_number"] == 3
    assert all(r["status"] == "saved" for r in session["event"]["rounds"])
    old = deepcopy(session["event"]["rounds"])
    cup.stored["state"]["page_state"]["event"] = finals(resolve(session["event"]))
    with pytest.raises(PermissionError):
        read(cup, a)
    with pytest.raises(PermissionError):
        write(cup, a, "final-1", "wc-r4-c1", idem="old-token")
    player = cup.reload()["world_cup"]["pools"][0]["players"][0]["id"]
    b = assign(cup, "final-1", player)
    write(cup, b, "final-1", "wc-r4-c1", idem="new-token")
    assert cup.reload()["event"]["rounds"][:3] == old
    cup.stored["status"] = "completed"
    with pytest.raises(PermissionError):
        read(cup, b)


def test_score_replay_and_stale_edits_never_overwrite(cup):
    a = assign(cup)
    assert not write(cup, a)["idempotent_replay"]
    assert write(cup, a)["idempotent_replay"]
    with pytest.raises(PublicLiveConflictError):
        write(cup, a, score=8, idem="old-score")
    result = write(cup, a, score=7, version=1, idem="updated-score")
    assert result["pool"]["games"][0]["scoreB"] == 7
    assert write(cup, a)["pool"]["games"][0]["scoreB"] == 7
    assert a not in str(cup.db.db["public_live_operations"])


def test_racing_saves_merge_only_if_game_and_grant_are_current(cup, monkeypatch):
    a = assign(cup)
    b = assign(cup, "pool-2", "p-5")
    cas = pools._cas
    race = [lambda: write(cup, b, "pool-2", "wc-r1-c2", idem="independent-b")]

    def collide(*args, **kwargs):
        if race:
            race.pop()()
        return cas(*args, **kwargs)

    monkeypatch.setattr(pools, "_cas", collide)
    write(cup, a)
    assert [m["scoreA"] for m in cup.reload()["event"]["rounds"][0]["matches"]] == [11, 11, None]
    race.append(lambda: assign(cup, action="pool_revoke"))
    with pytest.raises(PermissionError):
        write(cup, a, match="wc-r2-c1", idem="revoked-a")
    assert cup.reload()["event"]["rounds"][1]["matches"][0]["scoreA"] is None


def test_eight_players_can_score_either_court_first_and_complete_a_mixed_size_stage():
    e = start_generator_event(preview(16, 8, 8))
    for c in [2, 1]:
        save_pool_game(e, "pool-1", match_id=f"wc-r1-c{c}", score_a=11, score_b=5, version=0)
        view = world_cup_view(e)
        assert sum(r["matches"] for r in view["opening"][0]["rows"]) == (4 if c == 2 else 8)
        if c == 2:
            with pytest.raises(ValueError, match="earlier"):
                save_pool_game(e, "pool-1", match_id="wc-r2-c1", score_a=11, score_b=3, version=0)
    assert len(view["pools"][0]["games"]) == 14
    e = finals(resolve(play(e)))
    for card in world_cup_view(e)["pools"]:
        for game in card["games"]:
            save_pool_game(e, card["key"], match_id=game["id"], score_a=11,
                           score_b=game["round"], version=0)
    assert e["currentRoundNumber"] == 14
    assert world_cup_view(advance_generator_event(resolve(e)))["champion"]


def test_pool_route_requires_the_right_link_and_protects_other_session_data(cup):
    from fastapi import FastAPI, HTTPException
    from fastapi.testclient import TestClient
    from services.api.shared_play_generator_routes import install_shared_play_generator_routes

    calls = []

    def handle(exc):
        raise HTTPException(403 if isinstance(exc, PermissionError) else 400, "refused")

    app = FastAPI()
    install_shared_play_generator_routes(
        app, get_club=lambda slug: {"id": "club"}, get_supabase_client=lambda: cup.db,
        require_public_writes=lambda: calls.append("public"), require_service_role=lambda: None,
        require_admin_writes=lambda club_id: calls.append("admin:" + club_id), requester_hash=lambda _: "c" * 64, raise_public_error=handle,
    )
    client = TestClient(app)
    root = f"/clubs/club-slug/shared-play-generators/sessions/{cup.session['session_key']}"
    a = assign(cup)
    auth = {"Authorization": "Bearer " + a}
    path = root + "/pools/pool-1"
    assert client.get(path).status_code == 403
    assert client.get(root + "/pools/pool-2", headers=auth).status_code == 403
    result = client.get(path, headers=auth)
    assert result.status_code == 200
    assert "no-store" in result.headers["cache-control"]
    assert "nonce" not in result.text and "Player 5" not in result.text
    body = {"edit_token": a, "match_id": "wc-r1-c1", "score_a": 11, "score_b": 3,
            "version": 0, "idempotency_key": "write-route-one"}
    assert client.patch(path + "/scores", json={**body, "admin_authorized": True}).status_code == 422
    assert client.patch(path + "/scores", json={**body, "score_a": True}).status_code == 422
    assert client.patch(path + "/scores", json=body).status_code == 200
    assert calls == (["public", "admin:" + ref(cup)["club_id"]] if cup.audience == "admin" else ["public"])
    assert client.post(root + "/advance", json={
        "expected_version": cup.stored["updated_at"], "edit_token": a, "idempotency_key": "bad-advance",
    }).status_code == 403
    cup.stored["state"]["generator_submission"] = {"status": "pending"}
    assert client.get(path, headers=auth).status_code == 403
    assert client.patch(path + "/scores", json=body).status_code == 403


def test_court_numbers_stay_with_pool_after_shorter_final_finishes():
    e = finals(resolve(play(start_generator_event(preview(12, 4, 4, 8)))))
    top, other = world_cup_view(e)["pools"]
    assert [m["court"] for m in top["games"]] == [1] * 3
    assert [m["court"] for m in other["games"]] == [2, 3] * 7


def test_pool_export_groups_games_and_reports_partial_results():
    from jupr_app.services.public_play_generator_service import build_public_play_generator_export
    import csv

    cup = GeneratorSession("public", rounds=3, player_count=12, court_count=3)
    e = start_generator_event(preview())
    save_pool_game(e, "pool-1", match_id="wc-r1-c1", score_a=11, score_b=5, version=0)
    cup.stored["state"]["page_state"]["event"] = e
    report = build_public_play_generator_export(cup.db, **ref(cup), export_format="csv")
    rows = list(csv.reader(report["content"].splitlines()))[1:]
    assert all("Pool A" in row[1] for row in rows[:3])
    assert rows[0][3:5] == ["11", "5"]
    assert rows[0][-1] == "saved" and rows[1][-1] == "scheduled"
