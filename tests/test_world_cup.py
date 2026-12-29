from collections import Counter
from itertools import combinations
from copy import deepcopy

import pytest
from test_generator_submissions import db

from jupr_app.domain.adaptive_play_engine import (
    advance_generator_event, complete_generator_event, create_generator_preview,
    generator_event_standings, mutate_generator_roster, reopen_generator_round,
    save_generator_round, select_generator_round, skip_generator_round, start_generator_event,
)
from jupr_app.domain.generator_playoffs import start_generator_playoff
from jupr_app.domain.world_cup import world_cup_view
from jupr_app.services.admin_play_generator_service import _saved_matches, _session_payload
from jupr_app.services.public_play_generator_service import public_play_generator_session_payload


def preview(n=12, size=4, championship=4, placement=4, draw="manual", **kwargs):
    return create_generator_preview(**{
        "generator_kind": "round_robin", "play_format": "doubles", "event_format": "world_cup",
        "title": "World Cup", "participant_names": [f"Player {i}" for i in range(1, n + 1)],
        "world_cup": {"pool_size": size, "championship_size": championship,
                      "placement_size": placement, "draw": draw}, **kwargs,
    })


def score(e, number, results=None):
    games = e["rounds"][number - 1]["matches"]
    if results is None:
        results = [(11, (i + number) % 10) for i in range(len(games))]
    return save_generator_round(e, round_number=number, scores=[
        {"match_id": m["id"], "score_a": a, "score_b": b}
        for m, (a, b) in zip(games, results, strict=True)
    ])


def play(e, results=None):
    while True:
        n = e["currentRoundNumber"]
        e = score(e, n, results[n - 1] if results else None)
        if n == e["totalRounds"]:
            return e
        e = advance_generator_event(e)


def resolve(e):
    for _ in range(2):  # Pool ties first, then any ties crossing pool boundaries.
        ties = world_cup_view(e)["ties"]
        if ties:
            orders = {tie["key"]: [p["id"] for p in reversed(tie["players"])] for tie in ties}
            e = advance_generator_event(e, world_cup={"action": "resolve", "orders": orders})
    assert not world_cup_view(e)["ties"]
    return e


def finals(e):
    return advance_generator_event(e, world_cup={"action": "start_finals"})


def assert_rotation(e, stage, pools):
    rows = [r for r in e["rounds"] if r["stage"] == stage]
    assert len(rows) == max(len(pool["ids"]) for pool in pools) - 1
    partners, opponents = Counter(), Counter()
    for row in rows:
        assert not row["byeParticipantIds"]
        playing = []
        for m in row["matches"]:
            a, b = m["sideA"], m["sideB"]
            playing.extend(a + b)
            partners.update([frozenset(a), frozenset(b)])
            opponents.update(frozenset((left, right)) for left in a for right in b)
        assert len(playing) == len(set(playing))
    pairs = [frozenset(pair) for p in pools for pair in combinations(p["ids"], 2)]
    assert partners == Counter(pairs)
    assert opponents == Counter(pairs * 2)


@pytest.mark.parametrize("n,size,championship,placement", [
    (n, size, championship, placement) for n in range(8, 41, 4) for size in (4, 8)
    for championship in (4, 8) for placement in (4, 8)
    if n % size == 0 and 2 <= n // size <= championship < n and (n - championship) % placement == 0
])
def test_every_legal_shape_has_complete_rotations_and_one_individual_champion(n, size, championship, placement):
    e = start_generator_event(preview(n, size, championship, placement, "snake"))
    assert_rotation(e, "pool", e["worldCup"]["openingPools"])
    e = resolve(play(e))
    opening = deepcopy(e["rounds"])
    view = world_cup_view(e)
    seeds = [r for p in view["projected"] for r in p["rows"]]
    assert [row["place"] for row in seeds] == sorted(row["place"] for row in seeds)
    assert len({row["participantId"] for row in seeds}) == n
    assert sum(row["wildCard"] for row in seeds) == championship % (n // size)
    e = finals(e)
    assert e["rounds"][:size-1] == opening
    assert all(not r["matches"] for r in generator_event_standings(e))
    assert_rotation(e, "final", e["worldCup"]["finalPools"])
    e = advance_generator_event(resolve(play(e)))
    assert e["status"] == "completed"
    rows = generator_event_standings(e)
    assert [r["rank"] for r in rows] == list(range(1, n + 1))
    assert [row["matches"] for row in rows] == [championship - 1]*championship + [placement - 1]*(n-championship)
    assert {r["participantId"] for r in rows[:championship]} == {r["participantId"] for r in seeds[:championship]}
    assert world_cup_view(e)["champion"] == rows[0]["name"]
    games = _saved_matches(e)
    assert len({game["id"] for _, game in games}) == len(games) == (n*(size-1) + championship*(championship-1) + (n-championship)*(placement-1))//4
    for payload in (_session_payload, public_play_generator_session_payload):
        session = payload({"state": {"page_state": {"event": e}}})
        assert session["world_cup"]["champion"] == rows[0]["name"]
        assert session["standings"] == rows and not session["playoff_options"]
    with pytest.raises(ValueError):
        advance_generator_event(e)


def test_four_by_four_is_exactly_one_per_place_and_finals_decide_the_winner():
    opening = play(start_generator_event(preview(16)))
    tables = world_cup_view(opening)["opening"]
    e = finals(opening)
    for i, pool in enumerate(e["worldCup"]["finalPools"]):
        assert set(pool["ids"]) == {p["rows"][i]["participantId"] for p in tables}
    assert len(e["rounds"]) == 6
    # Side A always wins in the championship. The consolation pool has a 3–0 player.
    for n in (4, 5, 6):
        e = score(e, n, [(11, n), (0, 11) if n == 4 else (11, 0), (11, n), (11, n)])
        if n != 6:
            e = advance_generator_event(e)
    e = advance_generator_event(resolve(e))
    rows = generator_event_standings(e)
    assert rows[0]["wins"] == 2 and rows[4]["wins"] == 3
    assert rows[0]["pool"] == "Championship"


def test_twelve_best_second_wins_wildcard_no_leapfrogging_by_thirds():
    e = play(start_generator_event(preview()))
    view = world_cup_view(e)
    top, middle, last = view["projected"]
    assert [r["place"] for r in top["rows"]] == [1, 1, 1, 2]
    assert top["rows"][-1]["pool"] == "Pool A" and top["rows"][-1]["wildCard"]
    assert [r["place"] for r in middle["rows"]] == [2, 2, 3, 3]
    assert [r["place"] for r in last["rows"]] == [3, 4, 4, 4]
    changed = score(e, 2, [(11, 8), (11, 3), (11, 4)])
    assert world_cup_view(changed)["projected"][0]["rows"][-1]["pool"] != "Pool A"
    assert not e["worldCup"].get("finalPools")
    changed = advance_generator_event(e, world_cup={"action": "review", "championship_size": 8, "placement_size": 4})
    assert [len(p["rows"]) for p in world_cup_view(changed)["projected"]] == [8, 4]
    assert len(finals(changed)["rounds"]) == 10


@pytest.mark.parametrize("championship,placement", [(5, 5), (4, 6)])
def test_ten_players_rotate_byes_qualify_and_play_out_all_places(championship, placement):
    from jupr_app.domain.adaptive_play_engine import schedule_export_rows

    e = start_generator_event(preview(10, 5, championship, placement))
    assert e["totalRounds"] == 5 and e["courtCount"] == 2
    assert [r["byes"] for r in schedule_export_rows(e)[:2]] == ["Player 5", "Player 10"]

    def check_pool(card):
        players = {p["name"] for p in card["players"]}
        size = len(players)
        assert len(card["games"]) == {4: 3, 5: 5, 6: 9}[size]
        rests, partners, opponents = Counter(), Counter(), Counter()
        previous = set()
        for g in card["games"]:
            a, b = g["sideA"], g["sideB"]
            sitting = set(g.get("byes", []))
            assert sitting == players - set(a + b)
            assert not previous & sitting
            previous = sitting
            rests.update(sitting)
            partners.update([frozenset(a), frozenset(b)])
            opponents.update(frozenset([x, y]) for x in a for y in b)
        for player in players:
            assert rests[player] == {4: 0, 5: 1, 6: 3}[size]
            assert sorted(n for pair, n in partners.items() if player in pair) == (
                [1, 1, 1, 1, 2] if size == 6 else [1] * (size - 1))
            assert sorted(n for pair, n in opponents.items() if player in pair) == (
                [2, 2, 2, 3, 3] if size == 6 else [2] * (size - 1))

    for card in world_cup_view(e)["pools"]:
        check_pool(card)
    e = play(e)
    top, other = world_cup_view(e)["projected"]
    assert [r["place"] for r in top["rows"]] == [1, 1, 2, 2, 3][:championship]
    assert [r["pool"] for r in top["rows"] if r["wildCard"]] == (["Pool B"] if championship == 5 else [])
    assert other["label"] == f"Places {championship + 1}–10"
    e = finals(e)
    assert e["currentRoundNumber"] == 6 and e["totalRounds"] == (10 if placement == 5 else 14)
    for court, card in enumerate(world_cup_view(e)["pools"], 1):
        check_pool(card)
        assert all(g["court"] == court for g in card["games"])
    e = advance_generator_event(resolve(play(e)))
    rows = generator_event_standings(e)
    assert [r["rank"] for r in rows] == list(range(1, 11))
    assert [r["matches"] for r in rows] == ([4]*10 if championship == 5 else [3]*4 + [6]*6)
    assert len(_saved_matches(e)) == (20 if championship == 5 else 22)
    assert world_cup_view(e)["champion"] == rows[0]["name"]


def test_ten_switching_to_four_removes_only_the_third_place_wildcard_decision():
    e = play(start_generator_event(preview(10, 5, 5, 5)), [[(11, i)] * 2 for i in range(1, 6)])
    assert [tie["label"] for tie in world_cup_view(e)["ties"]] == ["Pool place 3"]
    with pytest.raises(ValueError, match="Resolve ties"):
        finals(e)
    four = advance_generator_event(e, world_cup={"action": "review", "championship_size": 4, "placement_size": 6})
    assert not world_cup_view(four)["ties"]
    assert [r["place"] for r in world_cup_view(four)["projected"][0]["rows"]] == [1, 1, 2, 2]
    again = advance_generator_event(four, world_cup={"action": "review", "championship_size": 5, "placement_size": 5})
    assert world_cup_view(again)["ties"] == world_cup_view(e)["ties"]
    assert world_cup_view(resolve(again))["projected"][0]["rows"][-1]["pool"] == "Pool B"


def test_points_break_equal_wins_and_differential_then_organizer_decides_wildcard():
    games = [[(11, i), (12, i + 1), (11, i + 1)] for i in (1, 2, 3)]
    e = play(start_generator_event(preview()), games)
    assert world_cup_view(e)["projected"][0]["rows"][-1]["pool"] == "Pool B"
    games = [[(11, i), (11, i), (11, i + 1)] for i in (1, 2, 3)]
    e = play(start_generator_event(preview()), games)
    view = world_cup_view(e)
    assert not view["projected"] and view["ties"][0]["label"] == "Pool place 2"
    with pytest.raises(ValueError):
        finals(e)
    with pytest.raises(ValueError):
        advance_generator_event(e, world_cup={"action": "resolve", "orders": {view["ties"][0]["key"]: ["p-1", "p-1"]}})
    e = resolve(e)
    assert world_cup_view(e)["projected"][0]["rows"][-1]["pool"] == "Pool B"
    assert finals(e)["currentRoundNumber"] == 4


def test_exact_ties_in_pool_and_finals_never_decided_by_seed():
    e = play(start_generator_event(preview()), [[(11, 6)] * 3] * 3)
    assert len(world_cup_view(e)["ties"]) == 3
    e = finals(resolve(e))
    for n in (4, 5, 6):
        e = score(e, n, [(11, 5)] * 3)
        if n < 6:
            e = advance_generator_event(e)
    with pytest.raises(ValueError):
        complete_generator_event(e)
    view = world_cup_view(e)
    assert view["champion"] is None
    choice = view["ties"][0]["players"][-1]["name"]
    assert world_cup_view(advance_generator_event(resolve(e)))["champion"] == choice


@pytest.mark.parametrize("settings", [dict(n=7), dict(n=14), dict(n=12, size=8), dict(n=8, size=8),
    dict(n=10), dict(n=10, size=5, championship=5, placement=6), dict(n=10, size=5, placement=5),
    dict(n=20, size=5, championship=5, placement=5), dict(n=16, size=4, championship=4, placement=6),
    dict(n=16,size=5), dict(n=20,championship=4), dict(n=36,championship=8), dict(n=16,placement=8),
    dict(play_format="singles"), dict(scoring_mode="unscored"), dict(generator_kind="ladder"),
    dict(n=12, court_count=2), dict(draw="invalid"), dict(player_ids=[1]*12)])
def test_bad_shapes_rejected(settings):
    with pytest.raises(ValueError):
        preview(**settings)


def test_fingerprint_covers_final_rules_and_draw_and_enforces_fixed_event():
    assert preview()["previewFingerprint"] == preview()["previewFingerprint"]
    assert len({preview(**args)["previewFingerprint"] for args in ({}, {"championship": 8}, {"draw":"snake"}, {"placement": 8})}) == 4
    e = start_generator_event(preview())
    for attempt in [lambda: skip_generator_round(e, round_number=1), lambda: select_generator_round(e, round_number=3),
                    lambda: score(e, 2), lambda: reopen_generator_round(e, round_number=1),
                    lambda: mutate_generator_roster(e, action="remove", participant_id="p-4"),
                    lambda: score(e, 1, [(None, None)]*3), lambda: complete_generator_event(e)]:
        with pytest.raises(ValueError):
            attempt()
    e = play(e)
    for attempt in [lambda: start_generator_playoff(e, playoff_format="top_four"), lambda: advance_generator_event(e),
                    lambda: complete_generator_event(e), lambda: score(finals(e), 1)]:
        with pytest.raises(ValueError):
            attempt()


def test_manual_draw_is_admin_only_and_uses_the_confirmed_roster():
    from pydantic import ValidationError
    from services.api.admin_play_generator_routes import GeneratorAdvanceRequest
    from services.api.public_play_generator_routes import PublicGeneratorAdvanceRequest
    from services.api.shared_play_generator_routes import SharedAdvance

    e = play(start_generator_event(preview()))
    recommended = [[row["participantId"] for row in pool["rows"]] for pool in world_cup_view(e)["projected"]]
    swapped = deepcopy(recommended)
    swapped[0][-1], swapped[1][0] = swapped[1][0], swapped[0][-1]
    action = {"action": "manual_finals", "pools": swapped}
    request = dict(world_cup=action, idempotency_key="admin-draw-005", expected_version="5")
    assert GeneratorAdvanceRequest(**request).world_cup.model_dump() == action
    for model in (PublicGeneratorAdvanceRequest, SharedAdvance):
        with pytest.raises(ValidationError):
            model(edit_token="token", **request)
    with pytest.raises(ValueError, match="admin generator"):
        advance_generator_event(e, world_cup=action)
    auto = finals(e)
    assert world_cup_view(auto)["advancement"] == "automatic"
    assert [p["ids"] for p in auto["worldCup"]["finalPools"]] == recommended
    manual = advance_generator_event(e, world_cup=action, allow_manual_finals=True)
    assert world_cup_view(manual)["advancement"] == "manual"
    assert manual["worldCup"]["recommendedPools"] == recommended
    assert [p["ids"] for p in manual["worldCup"]["finalPools"]] == swapped
    assert_rotation(manual, "final", manual["worldCup"]["finalPools"])
    done = advance_generator_event(resolve(play(manual)))
    assert {r["participantId"] for r in generator_event_standings(done)[:4]} == set(swapped[0])
    assert done["rounds"][:3] == e["rounds"]


def test_manual_draw_cannot_skip_ties_duplicate_drop_add_or_rebalance_players():
    e = play(start_generator_event(preview()))
    pools = [p["ids"] for p in e["worldCup"]["openingPools"]]

    def manual(state, groups):
        return advance_generator_event(state, world_cup={"action": "manual_finals", "pools": groups},
                                       allow_manual_finals=True)

    with pytest.raises(ValueError, match="Resolve ties"):
        manual(play(start_generator_event(preview()), [[(11, 6)] * 3] * 3), pools)
    with pytest.raises(ValueError, match="stage"):
        manual(score(start_generator_event(preview()), 1), pools)
    for bad in [pools[:2], [pools[0] + pools[1], pools[2]], [pools[1], *pools[1:]],
                [["p-44", *pools[0][1:]], *pools[1:]]]:
        with pytest.raises(ValueError, match="chosen size|exactly once"):
            manual(e, bad)
    assert "finalPools" not in e["worldCup"]


@pytest.mark.parametrize("rating_mode", ["rated", "unrated"])
def test_both_stages_approved_exactly_once(db, rating_mode):
    from jupr_app.services import public_play_generator_service as generator
    from jupr_app.services import generator_submission_service as submissions
    from test_generator_submissions import submit, review_args

    players = {f"Player {i}": i for i in range(1, 9)}
    created = generator.create_public_play_generator_session(
        db, club_id="club", generator_kind="round_robin", play_format="doubles", event_format="world_cup",
        title="World Cup", world_cup={"pool_size": 4, "championship_size": 4},
        participant_names=list(players), participant_player_ids=players, total_rounds=3, court_count=2,
        preview_fingerprint=None, idempotency_key="world-cup-start-01", requester_hash="a" * 64,
        token_secret="t" * 48, rating_mode=rating_mode,
    )
    session = created["session"]
    args = dict(club_id="club", session_key=session["session_key"], edit_token=created["edit_token"],
                requester_hash="a" * 64)
    for n in range(1, 7):
        scored = generator.save_public_play_generator_round(
            db, **args, round_number=n, expected_version=session["version"], idempotency_key=f"world-cup-score-{n}",
            scores=[{"match_id": m["id"], "score_a": 11, "score_b": n+i}
                    for i, m in enumerate(session["event"]["rounds"][n-1]["matches"])],
        )["session"]
        advance = dict(**args, expected_version=scored["version"], idempotency_key=f"world-cup-advance-{n}",
                       world_cup={"action": "start_finals"} if n == 3 else None)
        session = generator.advance_public_play_generator_session(db, **advance)["session"]
        if n == 3:
            assert generator.advance_public_play_generator_session(db, **advance)["idempotent_replay"]
            assert len(session["event"]["rounds"]) == 6
    pending = submit(db, session, created["edit_token"])
    assert not db.db["matches"]
    assert submissions.review_generator_submission(db, **review_args(pending))["status"] == "approved"
    assert submissions.review_generator_submission(db, **review_args(pending))["idempotent_replay"]
    assert len(db.db["matches"]) == 12
    assert all(m["rating_scope"] == ("overall_only" if rating_mode == "rated" else "unrated") for m in db.db["matches"])


def test_world_cup_history_preserves_both_rotations_and_hides_private_state():
    from test_api_contract_round_robin_history import DB
    from jupr_app.services.round_robin_history_service import get_round_robin_history, list_round_robin_history

    event = advance_generator_event(resolve(play(finals(play(start_generator_event(preview()))))))
    history = DB([{"session_key": "cup", "club_id": "club", "status": "completed", "title": "Cup",
                   "state": {"mode": "admin_play_generator", "generator_kind": "round_robin",
                             "generator_sharing": {"enabled": True, "handoff_nonce": "private-handoff"},
                             "page_state": {"event": event, "participant_count": 12}}}])
    assert list_round_robin_history(history, club_id="club", kind="world_cup")["sessions"][0]["kind"] == "world_cup"
    assert not list_round_robin_history(history, club_id="club", kind="round_robin")["sessions"]
    output = get_round_robin_history(history, club_id="club", session_key="cup")["session"]
    assert output["world_cup"]["champion"] == output["standings"][0]["name"]
    assert len(output["rounds"]) == 6
    assert output["rounds"][0]["matches"][0]["court_label"].startswith("Pool A")
    assert output["rounds"][3]["matches"][0]["court_label"].startswith("Championship")
    assert "private-handoff" not in str(output) and "decisions" not in str(output)
