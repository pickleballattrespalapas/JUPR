from copy import deepcopy
from datetime import date, datetime, timezone

import pytest

from jupr_app.services.courtreserve_levels import LEVELS, build_level_review, level, season_start
from tests.test_leaderboard_seasons import _Supabase, match

NOW = datetime(2026, 12, 23, 22, tzinfo=timezone.utc)
START = "2026-09-15T07:00:00Z"


def sample():
    def player(pid, name, rating, count):
        return dict(id=pid, name=name, rating=rating, matches_played=count, club_id="club-1")
    return _Supabase({
        "players": [player(1, "A", 1560, 19), player(2, "Aléx", 1520, 2), player(3, "B", 1930, 3),
                    player(4, "C", 930, 20), player(5, "Alex", 2000, 0),
                    player(6, "C (merged into D)", 1600, 2), {**player(7, "Other", 1300, 18), "club_id": "club-2"}],
        "matches": [
            match(1, "2026-09-15T06:59:59Z", after=2040),
            match(2, START, before=1700, after=1699, t1_p2_r=1910, t1_p2_r_end=1540,
                  t2_p1_r=1820, t2_p1_r_end=1840, t2_p2_r=955, t2_p2_r_end=926),
            match(3, "2026-11-23T03:00:00Z", before=1699, after=1560, t1_p2_r=1540,
                  t1_p2_r_end=1520, t2_p1_r=1840, t2_p1_r_end=2000, t2_p2_r=926, t2_p2_r_end=930,
                  rating_scope="overall_only"),
            match(4, "2026-12-23T22:00:01Z", after=2111),
            match(5, START, after=2100, rating_scope="unrated"),
            match(6, START, after=2100, deleted_at=START),
            {**match(7, START, after=2110), "match_format": "singles"},
            {**match(8, START, after=2110), "club_id": "club-2"},
            match(9, START, after=2110, rating_scope="league_only"),
        ],
    })


def test_highs_use_local_calendar_all_doubles_slots_no_seed_and_no_writes():
    db = sample()
    original = deepcopy(db.store)
    data = build_level_review(db, club_id="club-1", now=NOW)
    assert db.store == original
    assert data["period"]["start_date"] == "2026-09-15"
    rows = {p["id"]: p for p in data["rows"]}
    assert set(rows) == {1, 2, 3, 4, 5}
    assert rows[1] == dict(id=1, name="A", games=2, peak_date="2026-09-15", current=3.9,
                           peak=4.25, level="4.25-4.49", protected=True, flags=[])
    assert rows[2]["level"] == "3.75-3.99" and rows[2]["flags"] == ["Check player identity"]
    assert rows[3]["level"] == "5.0+" and rows[3]["peak_date"] == "2026-11-22"
    assert rows[4]["level"] is None and "Below 2.5" in rows[4]["flags"]
    assert rows[5]["current"] is rows[5]["level"] is rows[5]["peak"] is None
    assert "No rated doubles in period" in rows[5]["flags"]


def test_full_precision_and_local_rollover():
    assert season_start(date(2027, 9, 14)) == date(2026, 9, 15)
    assert season_start(date(2027, 9, 15)) == date(2027, 9, 15)
    assert len(LEVELS) == 11
    for index, (bound, title) in enumerate(LEVELS):
        assert level(bound) == title
        assert level(bound - 0.00001) == (LEVELS[index-1][1] if index else None)
    assert level(5.6) == "5.0+"
    assert level(None) is None


def test_adjustable_period_no_future_missing_history_flagged():
    db = sample()
    with pytest.raises(ValueError):
        build_level_review(db, club_id="club-1", start=date(2026, 12, 24), now=NOW)
    db.store["matches"][2]["t1_p1_r_end"] = None
    data = build_level_review(db, club_id="club-1", start=date(2026, 10, 1), now=NOW)
    row = next(r for r in data["rows"] if r["id"] == 1)
    assert row["peak"] == 1699 / 400 and row["games"] == 1
    assert row["flags"] == ["Missing rating history"]
    db.store["players"][0]["rating"] = 1900
    row = next(r for r in build_level_review(db, club_id="club-1", now=NOW)["rows"] if r["id"] == 1)
    assert row["level"] == "4.75-4.99" and not row["protected"]


def test_reject_partial_and_changing_history(monkeypatch):
    revisions = iter([100, 101])
    monkeypatch.setattr("jupr_app.services.courtreserve_levels._leaderboard_source_revision", lambda *_: next(revisions))
    with pytest.raises(RuntimeError, match="changed"):
        build_level_review(sample(), club_id="club-1", now=NOW)
    monkeypatch.setattr("jupr_app.services.courtreserve_levels._leaderboard_source_revision", lambda *_: None)
    db = sample()
    db.table = lambda _: 1 / 0
    with pytest.raises(RuntimeError, match="complete"):
        build_level_review(db, club_id="club-1", now=NOW)


def test_calendar_games_keep_the_played_day_while_timed_games_use_local_dates():
    db = sample()
    games = db.store["matches"]
    games[1]["date"] = "2026-09-15T00:00:00Z"
    games[2]["date"] = "2026-11-23T00:00:00Z"
    games[3]["date"] = "2026-12-24T01:00:01Z"  # Keep the fixture future game after the new clock.
    # This timestamp is after UTC midnight but still the previous local day.
    games.append(match(20, "2026-11-23T02:00:00Z", after=2120))
    # Tomorrow in the calendar, even though UTC midnight has already passed.
    games.append(match(21, "2026-12-24T00:00:00Z", after=2300))
    now = datetime(2026, 12, 24, 1, tzinfo=timezone.utc)
    report = build_level_review(db, club_id="club-1", now=now)
    rows = {r["id"]: r for r in report["rows"]}
    assert rows[1]["games"] == 3
    assert rows[1]["peak_date"] == "2026-11-22"
    assert rows[3]["peak_date"] == "2026-11-23"
    assert report["period"]["end_date"] == "2026-12-23"
    cutoff = build_level_review(db, club_id="club-1", now=now, start=date(2026, 11, 23))
    player = next(r for r in cutoff["rows"] if r["id"] == 1)
    assert player["games"] == 1 and player["peak_date"] == "2026-11-23"
    assert player["peak"] == 1699 / 400


def test_first_day_calendar_entry_counts_at_season_boundary():
    db = sample()
    db.store["matches"][1]["date"] = "2026-09-15T00:00:00Z"
    report = build_level_review(db, club_id="club-1", now=NOW)
    player = next(r for r in report["rows"] if r["id"] == 1)
    assert player["games"] == 2 and player["peak_date"] == "2026-09-15"
    assert player["peak"] == 4.25
