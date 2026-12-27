from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
import pytest

from jupr_app.services.public_tournament_registration_service import (
    build_public_tournament_registration_page,
    submit_public_tournament_registration,
)
from jupr_app.services.public_tournament_roster_service import build_public_tournament_roster_page
from jupr_app.domain.tournament_partner_service import accept_partner_request, create_partner_request
from jupr_app.domain.tournament_registration_repo import build_registration_state
from tests.test_public_tournament_registration_service import FakeSupabase, fake_storage


@pytest.fixture
def reserved_roster_storage():
    storage = fake_storage()
    storage["tournament_event_options"][0].update(event_type="DOUBLES", partner_required=True)
    storage["tournament_registrations"] = [dict(id="registered", tournament_id="t1", display_name="Alex Player",
        email="alex.private@example.com", status="CONFIRMED", wants_partner_board_contact=True)]
    storage["tournament_registration_selections"] = [dict(id="reserved-selection", tournament_id="t1", registration_id="registered",
        registration_day_id="day1", event_option_id="event1", partner_mode="NEEDS_PARTNER", show_on_partner_board=True)]
    storage["tournament_partner_invitations"] = [dict(id="private-invitation", tournament_id="t1", status="RESERVED",
        target_selection_id="reserved-selection", requester_name="Casey Guest", requester_email="casey.private@example.com",
        message="A private message", expires_at=(datetime.now(timezone.utc) + timedelta(days=2)).isoformat())]
    return storage


def test_accepted_guest_appears_as_pending_registration_without_becoming_a_registrant(reserved_roster_storage):
    payload = build_public_tournament_roster_page(FakeSupabase(reserved_roster_storage), club_id="club-1", registration_slug="tres-open")
    roster = payload["roster"]
    entry = roster["registrations_by_event"][0]
    assert entry["status"] == "Pending Registration"
    assert [member["display_name"] for member in entry["members"]] == ["Alex Player", "Casey Guest"]
    assert entry["members"][1]["registration_pending"] is True
    assert entry["entry_type"] == "Team" and entry["combined_rating"] is None
    assert roster["confirmed_teams"] == []
    assert roster["partner_board_entries"] == [] and roster["players_needing_partners"] == []
    assert payload["summary"]["total_players"] == 1 and payload["summary"]["total_registrations"] == 1
    assert payload["summary"]["total_event_entries"] == 1
    assert entry["members"][0]["event_entry_key"].startswith("tr_")
    assert "event_entry_key" not in entry["members"][1]
    home = build_public_tournament_registration_page(FakeSupabase(reserved_roster_storage), club_id="club-1", registration_slug="tres-open")
    assert home["roster_summary"] == payload["summary"]
    assert home["roster_summary"]["players_needing_partners"] == 0
    serialized = json.dumps(roster)
    for private in ["casey.private@example.com", "alex.private@example.com", "private-invitation", "reserved-selection", "A private message"]:
        assert private not in serialized


@pytest.mark.parametrize("status,expired,other_tournament", [
    ("PENDING", False, False), ("DECLINED", False, False), ("CANCELLED", False, False),
    ("EXPIRED", False, False), ("RESERVED", True, False), ("RESERVED", False, True),
])
def test_only_current_accepted_reservations_show_on_roster(reserved_roster_storage, status, expired, other_tournament):
    invitation = reserved_roster_storage["tournament_partner_invitations"][0]
    invitation["status"] = status
    if expired: invitation["expires_at"] = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    if other_tournament: invitation["tournament_id"] = "another-tournament"
    payload = build_public_tournament_roster_page(FakeSupabase(reserved_roster_storage), club_id="club-1", registration_slug="tres-open")
    assert "Casey Guest" not in json.dumps(payload["roster"])
    assert payload["roster"]["registrations_by_event"][0]["status"] == "Needs Partner"
    home = build_public_tournament_registration_page(FakeSupabase(reserved_roster_storage), club_id="club-1", registration_slug="tres-open")
    assert home["roster_summary"] == payload["summary"]
    assert home["roster_summary"]["players_needing_partners"] == 1


def test_completed_registration_replaces_pending_display_with_one_confirmed_team(reserved_roster_storage):
    storage = reserved_roster_storage
    supabase = FakeSupabase(storage)
    before = build_public_tournament_roster_page(supabase, club_id="club-1", registration_slug="tres-open")
    assert before["roster"]["registrations_by_event"][0]["status"] == "Pending Registration"
    storage["tournament_registrations"].append(dict(id="guest-registered", tournament_id="t1",
        display_name="Casey Guest", email="casey.private@example.com", status="CONFIRMED"))
    storage["tournament_registration_selections"].append(dict(id="guest-selection", tournament_id="t1",
        registration_id="guest-registered", registration_day_id="day1", event_option_id="event1", partner_mode="NEEDS_PARTNER"))
    request = create_partner_request(supabase, tournament_id="t1", event_option_id="event1",
        requester_selection_id="guest-selection", target_selection_id="reserved-selection", source="NEEDS_PARTNER_LIST")
    accept_partner_request(supabase, request_id=request["id"], accepted_by_selection_id="reserved-selection")
    storage["tournament_partner_invitations"][0]["status"] = "COMPLETED"
    after = build_public_tournament_roster_page(supabase, club_id="club-1", registration_slug="tres-open")
    entries = after["roster"]["registrations_by_event"]
    assert len(entries) == 1 and entries[0]["status"] == "Registered"
    assert {member["display_name"] for member in entries[0]["members"]} == {"Alex Player", "Casey Guest"}
    assert all(not member.get("registration_pending") for member in entries[0]["members"])
    assert len(after["roster"]["confirmed_teams"]) == 1
    assert after["summary"]["total_registrations"] == 2 and after["summary"]["total_players"] == 2
    assert after["summary"]["total_event_entries"] == 2


@pytest.mark.parametrize("name", ["Guest guest.private@example.com", "+1 555 012 3456", ""])
def test_pending_names_do_not_publish_contact_details(reserved_roster_storage, name):
    reserved_roster_storage["tournament_partner_invitations"][0]["requester_name"] = name
    payload = build_public_tournament_roster_page(FakeSupabase(reserved_roster_storage), club_id="club-1", registration_slug="tres-open")
    assert payload["roster"]["registrations_by_event"][0]["members"][1]["display_name"] == "Player"


@pytest.mark.parametrize("event_type,partner_mode", [("SINGLES", "NONE"), ("DOUBLES", "NEEDS_PARTNER")])
def test_public_roster_counts_only_active_registrations(event_type, partner_mode):
    storage = fake_storage()
    storage["tournament_event_options"][0].update({"event_type": event_type, "partner_required": event_type != "SINGLES"})
    storage["tournament_registrations"] = [
        {"id": key, "tournament_id": "t1", "email": f"{key}@example.com", "display_name": name, "status": status, "submitted_at": "2026-06-01T10:00:00Z", "wants_partner_board_contact": True}
        for key, name, status in [("active", "Active Player", "confirmed"), ("cancelled", "Cancelled Player", "cancelled")]
    ]
    storage["tournament_registration_selections"] = [
        {"id": f"selection-{key}", "tournament_id": "t1", "registration_id": key, "registration_day_id": "day1", "event_option_id": "event1", "partner_mode": partner_mode, "show_on_partner_board": True}
        for key in ["active", "cancelled"]
    ]
    payload = build_public_tournament_roster_page(FakeSupabase(storage), club_id="club-1", registration_slug="tres-open")
    assert payload["summary"]["total_registrations"] == 1
    assert payload["summary"]["total_players"] == 1
    assert payload["summary"]["total_event_entries"] == 1
    assert len(payload["roster"]["registrations_by_event"]) == 1
    assert "Cancelled Player" not in json.dumps(payload["roster"])


def test_public_tournament_roster_page_is_public_safe_after_registration() -> None:
    storage = fake_storage()
    storage["tournament_registration_settings"][0].update(
        {
            "registration_open_at": "2026-07-01T14:00:00Z",
            "registration_close_at": "2099-08-25T23:00:00Z",
        }
    )
    supabase = FakeSupabase(storage)

    submit_public_tournament_registration(
        supabase,
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Alex",
            "last_name": "Rivera",
            "email": "alex@example.com",
            "phone": "555-0100",
            "doubles_skill": 4.0,
            "dupr_id": "DUPR-123",
            "terms_accepted": True,
            "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}],
        },
    )

    payload = build_public_tournament_roster_page(supabase, club_id="club-1", registration_slug="tres-open")

    assert payload["available"] is True
    assert payload["tournament"]["name"] == "Tres Palapas Open"
    assert payload["summary"]["total_registrations"] == 1
    assert payload["summary"]["total_players"] == 1
    assert payload["settings"]["registration_open_at"] == "2026-07-01T14:00:00Z"
    assert payload["settings"]["registration_close_at"] == "2099-08-25T23:00:00Z"
    assert payload["settings"]["weather_policy_markdown"] == "Unsafe conditions may delay or reschedule play."
    assert payload["events"][0]["scheduled_day_ids"] == ["day1", "day2"]
    roster_rows = payload["roster"]["registrations_by_event"]
    assert roster_rows[0]["event_family"] == "Doubles"
    assert roster_rows[0]["division"] == "Open"
    assert roster_rows[0]["members"][0]["display_name"] == "Alex Rivera"
    assert "email" not in roster_rows[0]["members"][0]
    assert "phone" not in roster_rows[0]["members"][0]
    assert "admin_notes" not in payload["tournament"]
    assert "internal_seed_notes" not in payload["events"][0]
    assert "builder_draft_json" not in payload["settings"]


@pytest.mark.parametrize("partner_note", [None, "", "Text me at +1 555-010-9988 or casey.private@example.com"])
def test_public_tournament_roster_projection_denies_private_fields_and_contact_values(partner_note) -> None:
    storage = fake_storage()
    supabase = FakeSupabase(storage)

    result = submit_public_tournament_registration(
        supabase,
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Casey",
            "last_name": "Court",
            "email": "casey.private@example.com",
            "phone": "+1 (555) 010-9988",
            "dupr_id": "PRIVATE-DUPR-42",
            "doubles_skill": 3.75,
            "age": 47,
            "notes": "Staff only: please discuss my scheduling accommodation privately.",
            "wants_partner_board_contact": True,
            "terms_accepted": True,
            "selections": [
                {
                    "event_option_id": "event1",
                    "partner_mode": "NEEDS_PARTNER",
                    "show_on_partner_board": True,
                    "partner_note": partner_note,
                }
            ],
        },
    )

    payload = build_public_tournament_roster_page(supabase, club_id="club-1", registration_slug="tres-open")
    roster = payload["roster"]
    serialized = json.dumps(roster, sort_keys=True)
    denied_keys = {
        "registration_id",
        "selection_id",
        "player_id",
        "event_option_id",
        "partner_request_id",
        "partner_link_id",
        "source_registration_ids",
        "source_selection_ids",
        "source_player_ids",
        "dupr_id",
        "email",
        "phone",
        "age",
    }

    def keys(value):
        if isinstance(value, dict):
            return set(value).union(*(keys(child) for child in value.values()))
        if isinstance(value, list):
            return set().union(*(keys(child) for child in value)) if value else set()
        return set()

    assert keys(roster).isdisjoint(denied_keys)
    assert "casey.private@example.com" not in serialized
    assert "555-010-9988" not in serialized
    assert "PRIVATE-DUPR-42" not in serialized
    assert "Staff only:" not in serialized
    assert storage["tournament_registrations"][0]["notes"] == "Staff only: please discuss my scheduling accommodation privately."
    assert result["registration_id"] not in serialized
    board_entry = roster["players_needing_partners"][0]
    assert board_entry["board_entry_key"].startswith("tr_")
    assert board_entry["age_bracket"] == "40-49"
    if partner_note:
        assert board_entry["note"].count("[contact removed]") == 2
    else:
        assert board_entry["note"] == ""


def test_public_tournament_roster_reports_missing_schema() -> None:
    storage = fake_storage()

    class MissingSelectionsSupabase(FakeSupabase):
        def table(self, name):
            if name == "tournament_registration_selections":
                raise RuntimeError('relation "tournament_registration_selections" does not exist')
            return super().table(name)

    payload = build_public_tournament_roster_page(MissingSelectionsSupabase(storage), club_id="club-1", registration_slug="tres-open")

    assert payload["available"] is False
    assert payload["tournament"] is None
    assert "tournament_registration_selections" in str(payload["setup_error"])


@pytest.mark.parametrize("registration_status, expected", [
    ("confirmed", "Needs Team"), ("ADMIN_CONFIRMED", "Needs Team"),
    ("REVIEW", "Review"), ("PENDING", "Review"), ("UNKNOWN", "Review"),
])
def test_solo_four_player_roster_distinguishes_team_placement_from_review(registration_status, expected):

    storage = fake_storage()
    storage["tournament_event_options"][0].update(
        competition_format="FOUR_PLAYER_TEAM", team_roster_size=4,
        event_type="MIXED_DOUBLES", partner_required=True, gender_restriction="MIXED",
    )
    storage["tournament_registrations"] = [{
        "id": "solo", "tournament_id": "t1", "display_name": "Solo Player",
        "email": "solo.private@example.invalid", "status": registration_status,
        "gender": "Men", "doubles_skill": 5.24, "age": 38,
    }]
    storage["tournament_registration_selections"] = [{
        "id": "solo-selection", "registration_id": "solo", "tournament_id": "t1",
        "event_option_id": "event1", "registration_day_id": "day1", "partner_mode": "NONE",
    }]
    supabase = FakeSupabase(storage)
    payload = build_public_tournament_roster_page(supabase, club_id="club-1", registration_slug="tres-open")
    entry, = payload["roster"]["registrations_by_event"]
    assert entry["status"] == expected
    assert entry["members"][0]["display_name"] == "Solo Player"
    assert not payload["roster"]["confirmed_teams"]
    assert not payload["roster"]["players_needing_partners"]
    assert bool(payload["roster"]["unresolved_partner_entries"]) == (expected == "Review")
    assert "solo.private@example.invalid" not in json.dumps(payload)
    state = build_registration_state(
        supabase, storage["tournaments"][0], storage["tournament_registration_settings"][0],
        storage["tournament_registration_days"], storage["tournament_event_options"],
    )
    compiled, = state["event_rosters"][0]["entries"]
    assert compiled["status"] == "REVIEW", "An individual signup must not become a draw-ready four-player team"
    assert any(issue["issue_type"] == "FOUR_PLAYER_TEAM_SETUP_REQUIRED" for issue in state["issues"])


def test_partial_team_roster_distinguishes_open_slots_from_invitations_and_solo_entries():
    storage = fake_storage()
    storage["tournament_event_options"][0].update(
        competition_format="FOUR_PLAYER_TEAM", capacity_teams=1,
        event_type="MIXED_DOUBLES", partner_required=True,
    )
    for registration_id, name in [("solo", "Solo Player"), ("captain", "Team Captain"), ("invited", "Registered Invitee")]:
        storage["tournament_registrations"].append({
            "id": registration_id, "tournament_id": "t1", "display_name": name,
            "email": f"{registration_id}@example.invalid", "status": "CONFIRMED",
        })
        storage["tournament_registration_selections"].append({
            "id": f"selection-{registration_id}", "registration_id": registration_id,
            "tournament_id": "t1", "event_option_id": "event1", "registration_day_id": "day1",
            "partner_mode": "NEEDS_PARTNER" if registration_id == "solo" else "NONE",
        })
    team_scope = {"tournament_id": "t1", "event_option_id": "event1"}
    storage["tournament_four_player_teams"] = [{
        **team_scope, "id": "team", "name": "Kitchen Crew", "captain_registration_id": "captain",
        "status": "FORMING", "eligibility_state": "NOT_REQUIRED", "created_at": "2026-08-01T12:00:00",
    }]
    storage["tournament_four_player_team_members"] = [
        {**team_scope, "team_id": "team", "slot": slot, "registration_id": registration_id,
         "invited_email": email, "display_name_snapshot": {
             "MAN_1": "Captain Snapshot", "MAN_2": "Another Player",
             "WOMAN_1": "Invited Player", "WOMAN_2": "Declined Player",
         }[slot], "status": status, "invitation_token_hash": "private-token"}
        for slot, status, registration_id, email in [
            ("MAN_1", "ACCEPTED", "captain", "captain@example.invalid"),
            ("WOMAN_1", "INVITED", None, "invited@example.invalid"),
            ("MAN_2", "INVITED", None, "new@example.invalid"),
            ("WOMAN_2", "DECLINED", None, "declined@example.invalid"),
        ]
    ]
    supabase = FakeSupabase(storage)
    def roster():
        return build_public_tournament_roster_page(supabase, club_id="club-1", registration_slug="tres-open")["roster"]

    state = roster()
    entries = {row["members"][0]["display_name"]: row for row in state["registrations_by_event"]}
    team = entries["Team Captain"]
    assert team["status"] == "Needs Players" and team["team_name"] == "Kitchen Crew"
    assert team["open_team_slots"] == ["WOMAN_2"]
    assert team["team_request_key"].startswith("tr_")
    assert "team_request_key" not in entries["Solo Player"]
    assert [member["display_name"] for member in team["members"]] == ["Team Captain"]
    assert entries["Solo Player"]["status"] == "Needs Team"
    assert "Registered Invitee" not in entries
    assert not state["confirmed_teams"] and not state["partner_board_entries"]
    assert state["summary"]["total_players"] == state["summary"]["total_event_entries"] == 3
    guest, registered = team["invited_team_members"]
    assert guest == {"display_name": "Another Player"}
    assert registered["display_name"] == "Registered Invitee"
    assert registered["event_entry_key"].startswith("tr_")
    assert set(registered) == {"display_name", "event_entry_key", "age_bracket", "skill"}
    compiled = build_registration_state(
        supabase, storage["tournaments"][0], storage["tournament_registration_settings"][0],
        storage["tournament_registration_days"], storage["tournament_event_options"],
    )
    assert any(issue["issue_type"] == "FOUR_PLAYER_TEAM_INVITATION_PENDING"
               and issue["registration_id"] == "invited" for issue in compiled["issues"])
    competition_team = next(row for row in compiled["event_rosters"][0]["entries"] if row.get("team_name"))
    assert competition_team["source_registration_ids"] == ["captain"]
    assert competition_team["source_selection_ids"] == ["selection-captain"]
    for private in ("Declined Player", "Captain Snapshot", "@example.invalid", "private-token"):
        assert private not in json.dumps(state)

    storage["tournament_four_player_team_members"][-1].update(
        status="INVITED", invited_email="solo@example.invalid", display_name_snapshot="Fourth Player"
    )
    state = roster()
    assert [row["status"] for row in state["registrations_by_event"]] == ["Awaiting teammate acceptance"]
    team = next(row for row in state["registrations_by_event"] if row.get("team_name"))
    assert [person["display_name"] for person in team["invited_team_members"]] == [
        "Another Player", "Registered Invitee", "Solo Player"
    ]
    assert len(team["members"]) == 1 and state["summary"]["total_event_entries"] == 3
    assert not state["confirmed_teams"] and not state["unresolved_partner_entries"]
    assert not any(row.get("open_team_slots") for row in state["registrations_by_event"])
    assert not any("team_request_key" in row for row in state["registrations_by_event"])

    for status, expected in (("REVIEW_REQUIRED", "Review"), ("WAITLIST", "Waitlist"), ("INELIGIBLE", "Review")):
        storage["tournament_four_player_teams"][0]["status"] = status
        assert next(row for row in roster()["registrations_by_event"] if row.get("team_name"))["status"] == expected
    storage["tournament_four_player_teams"][0]["status"] = "FORMING"
    storage["tournament_four_player_team_members"][-1].update(status="ACCEPTED", registration_id="solo")
    state = roster()
    team = next(row for row in state["registrations_by_event"] if row.get("team_name") == "Kitchen Crew")
    assert [member["display_name"] for member in team["members"]] == ["Team Captain", "Solo Player"]
    assert team["status"] == "Awaiting teammate acceptance" and len(team["invited_team_members"]) == 2
    assert "Fourth Player" not in json.dumps(state)
    assert len(state["registrations_by_event"]) == 1
    assert not any(row["status"] == "Needs Team" for row in state["registrations_by_event"])
    assert not state["partner_board_entries"] and state["summary"]["total_event_entries"] == 3

    for row in storage["tournament_four_player_team_members"]:
        if row["status"] == "INVITED":
            row.update(display_name_snapshot="secret@example.invalid" if row["slot"] == "MAN_2" else "+1 (555) 123-4567")
    team = next(row for row in roster()["registrations_by_event"] if row.get("team_name"))
    assert team["invited_team_members"] == [{"display_name": "Player"}, registered]
    storage["tournament_four_player_team_members"][1].update(status="REMOVED")
    team = next(row for row in roster()["registrations_by_event"] if row.get("team_name"))
    assert len(team["invited_team_members"]) == 1 and team["status"] == "Needs Players"

    invitee = storage["tournament_four_player_team_members"][2]
    invitee.update(invited_email=" INVITED@EXAMPLE.INVALID ", display_name_snapshot="Same Name")
    assert roster()["registrations_by_event"][0]["invited_team_members"] == [registered]
    invitee.update(registration_id="different-registration")
    assert len(roster()["registrations_by_event"]) == 2
    invitee.update(registration_id="invited")
    assert roster()["registrations_by_event"][0]["invited_team_members"] == [registered]
    invitee.update(registration_id=None, invited_email="other@example.invalid", display_name_snapshot="Registered Invitee")
    assert len(roster()["registrations_by_event"]) == 2, "Display names cannot identify the invitation"
    invitee.update(invited_email="invited@example.invalid", status="DECLINED")
    assert len(roster()["registrations_by_event"]) == 2
    invitee.update(status="INVITED", event_option_id="different-division")
    assert len(roster()["registrations_by_event"]) == 2
    invitee.update(event_option_id="event1")
    storage["tournament_four_player_team_members"][1].update(status="INVITED", invited_email="invited@example.invalid")
    ambiguous = roster()
    assert len(ambiguous["registrations_by_event"]) == 2
    assert ambiguous["summary"]["total_event_entries"] == 3


@pytest.fixture
def team_request(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from postgrest.exceptions import APIError
    from services.api.public_tournament_team_routes import install_public_tournament_team_routes
    from jupr_app.services import tournament_team_join_request as join
    from tests.test_public_tournament_registration_service import FakeQuery

    class Operations(FakeQuery):
        def gte(self, *_args):
            return self

        def insert(self, payload):
            if any(row["operation_key"] == payload["operation_key"] for row in self.storage[self.table_name]):
                raise APIError({"code": "23505", "message": "duplicate", "details": None, "hint": None})
            return super().insert(dict(payload, created_at=datetime.now(timezone.utc).isoformat()))

    class Database(FakeSupabase):
        def table(self, name):
            return Operations(self.storage, name) if name == "tournament_team_operations" else super().table(name)

    storage = fake_storage()
    storage["tournament_event_options"][0].update(competition_format="FOUR_PLAYER_TEAM",
        event_type="MIXED_DOUBLES", partner_required=True, division_name="Mixed 4.0")
    scope = {"tournament_id": "t1", "event_option_id": "event1"}
    storage["tournament_team_operations"] = []
    storage["tournament_registrations"] = [{"id": "captain", "email": "captain@example.test",
        "display_name": "Team Captain", "tournament_id": "t1", "status": "confirmed"}]
    storage["tournament_registration_selections"] = [{**scope, "id": "sel", "registration_id": "captain",
        "registration_day_id": "day1", "partner_mode": "NONE"}]
    storage["tournament_four_player_teams"] = [{**scope, "id": "private-team-id", "name": "Kitchen Crew",
        "status": "FORMING", "captain_registration_id": "captain", "eligibility_state": "NOT_REQUIRED"}]
    storage["tournament_four_player_team_members"] = [
        {**scope, "team_id": "private-team-id", "slot": slot, "status": "ACCEPTED" if i == 0 else "INVITED",
         "display_name_snapshot": f"Player {i}", "registration_id": "captain" if i == 0 else None,
         "invited_email": f"player{i}@example.test"} for i, slot in enumerate(["WOMAN_1", "MAN_1", "MAN_2"])
    ]
    db = Database(storage)
    def roster():
        return build_public_tournament_roster_page(db, club_id="club-1", registration_slug="tres-open")["roster"]
    row, = roster()["registrations_by_event"]
    assert "private-team-id" not in json.dumps(row) and "@" not in json.dumps(row)
    payload = {"tournament_id": "t1", "team_request_key": row["team_request_key"],
               "name": "Requesting Player", "email": "player@example.test", "message": "Hello <team>!"}
    monkeypatch.setenv("JUPR_ENABLE_TOURNAMENT_TEAM_COMPETITION", "1")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "offline-test-only")
    monkeypatch.setenv("JUPR_REGISTRATION_CONFIRMATION_SECRET", "offline-test-only")
    monkeypatch.setenv("JUPR_ENV", "test")
    monkeypatch.setattr(join.secrets, "randbelow", lambda _: 1234567)
    # Capture the envelope and rendered content in memory. Never use SMTP.
    letters = []
    monkeypatch.setattr(join, "send_email_with_inline_chart", lambda **kw: letters.append(kw))
    monkeypatch.setattr(join, "get_email_mode", lambda: "live")
    app = FastAPI()
    install_public_tournament_team_routes(app, get_club=lambda slug: {"id": "club-1" if slug == "fixture" else "other"},
        get_supabase_client=lambda: db, public_club_payload=lambda *_: {})
    client = TestClient(app)
    def send(slug="fixture", **fields):
        return client.post(f"/clubs/{slug}/tournament-registration/four-player-team/join-request",
                           json={**payload, **fields})
    return send, letters, storage, roster


def test_join_request_is_private_verified_idempotent_and_does_not_take_a_spot(team_request):
    from urllib.parse import parse_qs, urlsplit
    from jupr_app.domain.tournament_registration_confirmation_tokens import verify_registration_confirmation_token
    send, letters, storage, roster = team_request
    before = roster()["registrations_by_event"]
    assert send(code="01234567").status_code == 400
    assert send().json() == {"ok": True, "status": "verify"}
    assert len(letters) == 1 and letters[0]["to_email"] == "player@example.test"
    assert "01234567" in letters[0]["text_body"] and "captain@example" not in str(letters[0])
    assert send().status_code == 429
    assert send(code="00000000").status_code == 400
    assert send(code="01234567", email="other@example.test").status_code == 400
    assert len(letters) == 1
    assert send(code="01234567", captain_email="other@example.test").json() == {"ok": True, "status": "sent"}
    assert send(code="01234567").json() == {"ok": True, "status": "already_sent"}
    assert len(letters) == 2
    notice = letters[1]
    assert notice["to_email"] == "captain@example.test" and notice["reply_to"] == "player@example.test"
    assert "Kitchen Crew" in notice["text_body"] and "Mixed 4.0" in notice["text_body"]
    assert "Hello &lt;team&gt;" in notice["html_body"]
    token = parse_qs(urlsplit(notice["text_body"].split("Manage my team in PCS: ")[1]).query)["confirmation_token"][0]
    verify_registration_confirmation_token(token, expected_registration_id="captain",
        expected_email="captain@example.test", expected_tournament_id="t1")
    assert roster()["registrations_by_event"] == before
    assert not any(private in str(storage["tournament_team_operations"]) for private in
                   ["player@example.test", "captain@example.test", "Requesting Player", "Hello <team>", token, "01234567"])


@pytest.mark.parametrize("change", ["full", "closed", "hidden", "captain_removed", "disabled_day", "draw", "withdrawn"])
def test_team_request_rechecks_opening_before_delivery(team_request, change):
    send, letters, storage, roster = team_request
    assert send().status_code == 200
    if change == "full":
        storage["tournament_four_player_team_members"].append({**storage["tournament_four_player_team_members"][1],
            "slot": "WOMAN_2", "display_name_snapshot": "New player", "invited_email": "new@example.test"})
    elif change == "closed":
        storage["tournament_registration_settings"][0]["registration_close_at"] = "2000-01-01T00:00:00Z"
    elif change == "hidden":
        storage["tournament_event_options"][0]["enabled"] = False
    elif change == "captain_removed":
        storage["tournament_registrations"][0]["status"] = "cancelled"
    elif change == "disabled_day":
        storage["tournament_registration_days"][0]["enabled"] = False
    elif change == "draw":
        storage["tournament_four_player_teams"][0]["draw_id"] = "draw"
    elif change == "withdrawn":
        storage["tournament_four_player_teams"][0]["status"] = "WITHDRAWN"
    assert send(code="01234567").status_code == 409 and len(letters) == 1
    if change in ("full", "closed", "withdrawn", "draw", "captain_removed"):
        assert not any(r.get("team_request_key") for r in roster()["registrations_by_event"])


def test_join_request_rejects_misdirected_or_expired_requests(team_request):
    send, letters, storage, _ = team_request
    assert send(slug="other").status_code == 409
    assert send(email="a@example.test,b@example.test").status_code == 400
    assert send(website="filled").status_code == 400
    assert send(team_request_key="tr_" + "a" * 24).status_code == 409
    assert not letters
    assert send().status_code == 200
    storage["tournament_team_operations"][0]["created_at"] = (datetime.now(timezone.utc) - timedelta(minutes=11)).isoformat()
    assert send(code="01234567").status_code == 400
    assert len(letters) == 1


def test_join_request_dry_run_and_email_failure(team_request, monkeypatch):
    from jupr_app.services import tournament_team_join_request as join
    send, letters, _, _ = team_request
    monkeypatch.setattr(join, "get_email_mode", lambda: "dry_run")
    assert send().json() == {"ok": True, "status": "preview"}
    assert not letters
    def fail(**_kwargs):
        raise RuntimeError("private provider message")
    monkeypatch.setattr(join, "_deliver", fail)
    response = send(email="different@example.test")
    assert response.status_code == 503 and "private" not in response.text


def test_join_request_limits_guesses_and_prevents_self_requests(team_request):
    send, letters, _, _ = team_request
    assert send().status_code == 200
    for _ in range(5):
        assert send(code="00000000").status_code == 400
    assert send(code="01234567").status_code == 400
    assert send(email="player2@example.test").status_code == 200
    assert send(email="player2@example.test", code="01234567").status_code == 409
    assert len(letters) == 2
