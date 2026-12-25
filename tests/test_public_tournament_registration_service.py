from __future__ import annotations

from copy import deepcopy
import hashlib
import uuid
from types import SimpleNamespace

import pytest

from jupr_app.domain.tournament_registration_repo import (
    PUBLIC_REGISTRATION_CANONICAL_CREATE_RPC,
    PUBLIC_REGISTRATION_EDIT_RPC,
)
from jupr_app.services.public_tournament_registration_service import (
    DuplicateTournamentRegistrationError,
    build_registration_confirmation_delivery,
    build_public_tournament_registration_confirmation,
    build_public_tournament_registration_page,
    resolve_public_tournament_registration_profile,
    submit_public_tournament_registration,
)


class FakeQuery:
    def __init__(self, storage, table_name):
        self.storage = storage
        self.table_name = table_name
        self.filters: list[tuple[str, str, object]] = []
        self.limit_count: int | None = None
        self.range_start: int = 0
        self.order_key: str | None = None
        self.order_desc = False
        self.insert_payload = None
        self.upsert_payload = None
        self.update_payload = None
        self.delete_mode = False

    def select(self, *_args, **_kwargs):
        return self

    def eq(self, key, value):
        self.filters.append(("eq", key, value))
        return self

    def neq(self, key, value):
        self.filters.append(("neq", key, value))
        return self

    def in_(self, key, values):
        self.filters.append(("in", key, set(values or [])))
        return self

    def limit(self, value):
        self.limit_count = int(value)
        return self

    def range(self, start, end):
        self.range_start = int(start)
        self.limit_count = int(end) - int(start) + 1
        return self

    def order(self, key, desc=False):
        self.order_key = key
        self.order_desc = bool(desc)
        return self

    def insert(self, payload):
        self.insert_payload = payload
        return self

    def upsert(self, payload, on_conflict=None):
        self.upsert_payload = payload
        self.on_conflict = on_conflict
        return self

    def update(self, payload):
        self.update_payload = dict(payload or {})
        return self

    def delete(self):
        self.delete_mode = True
        return self

    def _apply_filters(self, rows):
        result = list(rows)
        for op, key, expected in self.filters:
            if op == "eq":
                result = [row for row in result if str(row.get(key)) == str(expected)]
            elif op == "neq":
                result = [row for row in result if str(row.get(key)) != str(expected)]
            elif op == "in":
                result = [row for row in result if row.get(key) in expected]
        return result

    def execute(self):
        table = self.storage.setdefault(self.table_name, [])
        if self.insert_payload is not None:
            rows = self.insert_payload if isinstance(self.insert_payload, list) else [self.insert_payload]
            for row in rows:
                if self.table_name == "admin_guarded_operations":
                    row.setdefault("id", str(uuid.uuid4()))
                table.append(dict(row))
            return SimpleNamespace(data=rows, count=len(rows))
        if self.upsert_payload is not None:
            rows = self.upsert_payload if isinstance(self.upsert_payload, list) else [self.upsert_payload]
            keys = [part.strip() for part in str(getattr(self, "on_conflict", "id") or "id").split(",") if part.strip()]
            for row in rows:
                clean = dict(row)
                idx = next((i for i, existing in enumerate(table) if all(str(existing.get(key)) == str(clean.get(key)) for key in keys)), None)
                if idx is None:
                    table.append(clean)
                else:
                    table[idx].update(clean)
            return SimpleNamespace(data=rows, count=len(rows))
        matched = self._apply_filters(table)
        if self.delete_mode:
            remaining = [row for row in table if row not in matched]
            self.storage[self.table_name] = remaining
            return SimpleNamespace(data=matched, count=len(matched))
        if self.update_payload is not None:
            for row in matched:
                row.update(self.update_payload)
            return SimpleNamespace(data=matched, count=len(matched))
        if self.order_key:
            matched = sorted(matched, key=lambda row: str(row.get(self.order_key) or ""), reverse=self.order_desc)
        if self.limit_count is not None:
            matched = matched[self.range_start : self.range_start + self.limit_count]
        return SimpleNamespace(data=matched, count=len(matched))


class FakeSupabase:
    def __init__(self, storage):
        self.storage = storage
        self.rpc_calls: list[tuple[str, dict]] = []

    def table(self, name):
        return FakeQuery(self.storage, name)

    def rpc(self, name, params):
        self.rpc_calls.append((str(name), deepcopy(dict(params or {}))))
        return FakeRegistrationEditRpc(self.storage, str(name), dict(params or {}))


class FakeRegistrationEditRpc:
    def __init__(self, storage, name, params):
        self.storage = storage
        self.name = name
        self.params = params

    def execute(self):
        if self.name == PUBLIC_REGISTRATION_CANONICAL_CREATE_RPC:
            registration = deepcopy(self.params.get("p_registration") or {})
            selections = deepcopy(self.params.get("p_selections") or [])
            tournament_id = str(registration.get("tournament_id") or "")
            email = str(registration.get("email") or "").strip().lower()
            if any(
                str(row.get("tournament_id") or "") == tournament_id
                and str(row.get("email") or "").strip().lower() == email
                for row in self.storage.get("tournament_registrations", [])
            ):
                raise RuntimeError("JUPR_TOURNAMENT_REGISTRATION_DUPLICATE")
            tournament = next(
                (
                    row
                    for row in self.storage.get("tournaments", [])
                    if str(row.get("id") or "") == tournament_id
                ),
                {},
            )
            club_id = str(tournament.get("club_id") or "")
            # Mirror the private resolver. Tournament history never establishes
            # identity, and a browser-provided player ID is ignored.
            normalized = lambda value: " ".join(str(value or "").lower().split())
            name = normalized(registration.get("display_name"))
            verified = {
                row["player_id"] for row in self.storage.get("player_profile_update_subscriptions", [])
                if row["club_id"] == club_id and row["email_normalized"] == email
                and row.get("email", "").strip().lower() == email
                and row.get("request_status") == "active" and row.get("verified_at")
                and not row.get("unsubscribed_at") and not row.get("superseded_by_subscription_id")
            }
            matches = [row for row in self.storage.get("players", [])
                       if row.get("club_id") == club_id and normalized(row.get("name")) == name]
            registration["player_id"] = None
            state = "STAFF_RECONCILIATION_REQUIRED"
            reason = "VERIFIED_CONTACT_CONFLICT" if verified else "EXISTING_PLAYER_NAME_COLLISION"
            if (len(matches) == len(verified) == 1 and matches[0]["id"] in verified
                    and matches[0].get("active") and "(merged into " not in name
                    and registration.get("first_name") and registration.get("last_name")
                    and normalized(f"{registration['first_name']} {registration['last_name']}") == name):
                registration["player_id"] = matches[0]["id"]
                state, reason = "EXISTING_REGISTRATION", "VERIFIED_CLUB_CONTACT_MATCH"
            elif not matches and not verified:
                current_ids = [
                    int(row.get("id"))
                    for row in self.storage.get("players", [])
                    if str(row.get("id") or "").isdigit()
                ]
                player_id = max(current_ids or [0]) + 1
                skill = registration.get("doubles_skill")
                try:
                    skill = float(skill)
                except (TypeError, ValueError):
                    skill = 3.0
                state = "CREATED" if registration.get("doubles_skill") else "CREATED_UNRATED"
                reason = None if state == "CREATED" else "TEMPORARY_3_0_BASELINE"
                self.storage.setdefault("players", []).append(
                    {
                        "id": player_id,
                        "club_id": club_id,
                        "name": registration.get("display_name"),
                        "rating": skill * 400,
                        "starting_rating": skill * 400,
                        "singles_rating": None,
                        "singles_replay_baseline": {
                            "rating": 1200,
                            "wins": 0,
                            "losses": 0,
                            "matches_played": 0,
                            "last_game_at": None,
                        },
                        "wins": 0,
                        "losses": 0,
                        "matches_played": 0,
                        "active": True,
                    }
                )
                registration["player_id"] = player_id
            self.storage.setdefault("tournament_registrations", []).append(registration)
            self.storage.setdefault("tournament_registration_selections", []).extend(selections)
            self.storage.setdefault(
                "tournament_primary_player_reconciliation", []
            ).append(
                {
                    "registration_id": registration.get("id"),
                    "tournament_id": tournament_id,
                    "club_id": club_id,
                    "identity_hash": hashlib.sha256(
                        f"{club_id}:{email}".encode("utf-8")
                    ).hexdigest(),
                    "state": state,
                    "reason_code": reason,
                    "created_player_id": registration.get("player_id"),
                }
            )
            return SimpleNamespace(
                data={
                    "ok": True,
                    "registration_id": registration.get("id"),
                    "submitted_at": registration.get("submitted_at"),
                    "updated_at": registration.get("updated_at"),
                    "selection_count": len(selections),
                }
            )
        if self.name != PUBLIC_REGISTRATION_EDIT_RPC:
            raise AssertionError(f"Unexpected fake RPC: {self.name}")
        tournament_id = str(self.params.get("p_tournament_id") or "")
        registration_id = str(self.params.get("p_registration_id") or "")
        registration = next(
            (
                row
                for row in self.storage.get("tournament_registrations", [])
                if str(row.get("tournament_id")) == tournament_id and str(row.get("id")) == registration_id
            ),
            None,
        )
        if not registration:
            return SimpleNamespace(data={"ok": False, "code": "REGISTRATION_NOT_FOUND"})
        if str(registration.get("updated_at") or "") != str(self.params.get("p_expected_updated_at") or ""):
            return SimpleNamespace(data={"ok": False, "code": "REGISTRATION_EDIT_CONFLICT"})

        current_selections = [
            row
            for row in self.storage.get("tournament_registration_selections", [])
            if str(row.get("tournament_id")) == tournament_id and str(row.get("registration_id")) == registration_id
        ]
        expected_versions = {
            str(row.get("id") or ""): str(row.get("updated_at") or "")
            for row in self.params.get("p_expected_selection_versions") or []
        }
        current_versions = {
            str(row.get("id") or ""): str(row.get("updated_at") or "")
            for row in current_selections
        }
        if expected_versions != current_versions:
            return SimpleNamespace(data={"ok": False, "code": "REGISTRATION_EDIT_CONFLICT"})

        registration_player_id = str(registration.get("player_id") or "")
        draw_scope_by_id = {
            str(draw.get("id") or ""): (
                str(draw.get("registration_day_id") or ""),
                str(draw.get("event_option_id") or ""),
            )
            for draw in self.storage.get("tournament_event_draws", [])
            if str(draw.get("tournament_id") or "") == tournament_id
        }
        imported = False
        for selection in current_selections:
            selection_scope = (
                str(selection.get("registration_day_id") or ""),
                str(selection.get("event_option_id") or ""),
            )
            for team in self.storage.get("tournament_teams", []):
                draw_scope = draw_scope_by_id.get(str(team.get("draw_id") or ""))
                team_scope = (
                    (draw_scope or ("", ""))[0]
                    or str(team.get("registration_day_id") or ""),
                    (draw_scope or ("", ""))[1]
                    or str(team.get("event_option_id") or ""),
                )
                if (
                    str(team.get("tournament_id")) == tournament_id
                    and str(team.get("source") or "").upper()
                    in {"REGISTRATION", "REGISTRATION_COMBINED_RATING"}
                    and team_scope == selection_scope
                    and (
                        str(team.get("source_selection_id") or "")
                        == str(selection.get("id") or "")
                        or (
                            bool(registration_player_id)
                            and registration_player_id
                            in {
                                str(team.get("player1_id") or ""),
                                str(team.get("player2_id") or ""),
                            }
                        )
                    )
                ):
                    imported = True
                    break
            if imported:
                break
        if imported:
            return SimpleNamespace(data={"ok": False, "code": "REGISTRATION_IMPORTED_TO_DRAW"})

        if self.storage.get("_fail_public_registration_edit_rpc"):
            raise RuntimeError("simulated atomic RPC failure")

        next_version = "2099-01-01T00:00:00.000001Z"
        registration.update(deepcopy(self.params.get("p_registration_patch") or {}))
        registration["updated_at"] = next_version
        retained = [
            row
            for row in self.storage.get("tournament_registration_selections", [])
            if not (
                str(row.get("tournament_id")) == tournament_id
                and str(row.get("registration_id")) == registration_id
            )
        ]
        replacements = []
        current_by_id = {str(row.get("id") or ""): row for row in current_selections}
        for index, desired in enumerate(self.params.get("p_selections") or []):
            selection_id = str(desired.get("id") or "")
            row = deepcopy(current_by_id.get(selection_id) or {})
            row.update(deepcopy(desired))
            row.update(
                {
                    "id": selection_id,
                    "tournament_id": tournament_id,
                    "registration_id": registration_id,
                    "sort_order": index,
                    "updated_at": next_version,
                }
            )
            replacements.append(row)
        self.storage["tournament_registration_selections"] = [*retained, *replacements]
        return SimpleNamespace(
            data={
                "ok": True,
                "registration_id": registration_id,
                "updated_at": next_version,
                "selection_count": len(replacements),
            }
        )


def fake_storage():
    return {
        "tournament_partner_invitations": [],
        "tournaments": [
            {
                "id": "t1",
                "club_id": "club-1",
                "name": "Tres Palapas Open",
                "status": "ACTIVE",
                "start_date": "2026-09-01",
                "created_at": "2026-01-01T00:00:00Z",
                "admin_notes": "private",
            }
        ],
        "tournament_registration_settings": [
            {
                "id": "rs1",
                "tournament_id": "t1",
                "registration_slug": "tres-open",
                "registration_status": "open",
                "waitlist_enabled": True,
                "partner_board_enabled": True,
                "rules_markdown": "Be kind.",
                "refund_policy_markdown": "No refunds after draw publication.",
                "weather_policy_markdown": "Unsafe conditions may delay or reschedule play.",
                "sponsor_markdown": "Presented by Rally House.",
                "builder_draft_json": {
                    "private": True,
                    "published_at": "2026-08-01T00:00:00Z",
                },
                "builder_draft_updated_at": "2026-01-01T00:00:00Z",
            }
        ],
        "tournament_registration_days": [
            {"id": "day1", "tournament_id": "t1", "sort_order": 1, "label": "Saturday", "event_date": "2026-09-01", "enabled": True}
        ],
        "tournament_event_options": [
            {
                "id": "event1",
                "tournament_id": "t1",
                "registration_day_id": "day1",
                "scheduled_day_ids": ["day1", "day2"],
                "sort_order": 1,
                "label": "Open Doubles",
                "event_family_label": "Doubles",
                "division_name": "Open",
                "event_type": "DOUBLES",
                "gender_restriction": "ANY",
                "skill_label": "Open",
                "age_label": "All ages",
                "event_format_default": "ROUND_ROBIN_PLUS_PLAYOFF",
                "scoring_default": "GAME_TO_15",
                "skill_mode": "OPEN",
                "age_mode": "ALL_AGES",
                "waitlist_enabled": True,
                "partner_board_enabled": True,
                "status": "open",
                "enabled": True,
                "partner_required": False,
                "capacity_teams": 16,
                "price_usd": 50,
                "internal_seed_notes": "private",
            }
        ],
        "tournament_registrations": [],
        "tournament_registration_selections": [],
        "tournament_registration_partner_requests": [],
        "tournament_registration_team_links": [],
        "tournament_registration_team_members": [],
        "tournament_event_draws": [],
        "tournament_teams": [],
        "tournament_games": [],
    }


def test_public_tournament_registration_page_is_public_safe() -> None:
    storage = fake_storage()
    payload = build_public_tournament_registration_page(FakeSupabase(storage), club_id="club-1", registration_slug="tres-open")

    assert payload["available"] is True
    assert payload["registration_open"] is True
    assert payload["tournaments"][0]["registration_open"] is True
    assert payload["tournaments"][0]["registration_closed_reason"] is None
    assert payload["tournament"]["name"] == "Tres Palapas Open"
    assert payload["events"][0]["selectable"] is True
    assert payload["events"][0]["price_usd"] == 50
    assert "admin_notes" not in payload["tournament"]
    assert "internal_seed_notes" not in payload["events"][0]
    assert "builder_draft_json" not in payload["settings"]
    assert payload["settings"]["sponsor_markdown"] == "Presented by Rally House."
    assert payload["settings"]["weather_policy_markdown"] == "Unsafe conditions may delay or reschedule play."
    assert payload["events"][0]["scheduled_day_ids"] == ["day1", "day2"]


def test_four_player_invitation_hint_is_scoped_and_does_not_grant_membership():
    storage = fake_storage()
    storage["tournament_event_options"][0].update(competition_format="FOUR_PLAYER_TEAM")
    scope = {"tournament_id": "t1", "event_option_id": "event1"}
    team = {**scope, "id": "team1", "status": "FORMING", "name": "Private team"}
    member = {
        **scope, "id": "member1", "team_id": "team1", "status": "INVITED", "slot": "WOMAN_1",
        "invited_email": " GUEST@example.test ", "display_name_snapshot": "Guest Player",
        "registration_id": None, "invitation_token_hash": "private-proof",
    }
    storage["tournament_four_player_teams"] = [team]
    storage["tournament_four_player_team_members"] = [member]

    def resolve(**changes):
        result = resolve_public_tournament_registration_profile(
            FakeSupabase(storage), club_id="club-1",
            payload={"registration_slug": "tres-open", "first_name": "Guest", "last_name": "Player",
                     "email": "guest@example.test", "age": 40, "gender": "Women", **changes},
        )
        for private in ("member1", "team1", "Private team", "private-proof", "guest@example.test"):
            assert private not in str(result)
        return result["invited_team_event_ids"]

    assert resolve() == ["event1"]
    assert resolve(email="different@example.test") == []
    assert resolve(first_name="Nickname") == []
    assert resolve(first_name="Nickname", team_invitation_member_id="member1") == ["event1"]
    assert resolve(team_invitation_member_id="member1", email="other@example.test") == []
    assert resolve(team_invitation_member_id="different-slot") == []
    assert member["status"] == "INVITED" and member["registration_id"] is None
    for key, value in (("tournament_id", "other"), ("event_option_id", "other"),
                       ("registration_id", "another-player"), ("status", "DECLINED"), ("status", "REMOVED")):
        previous = member[key]
        member[key] = value
        assert resolve() == []
        member[key] = previous
    team["status"] = "WITHDRAWN"
    assert resolve() == []


def test_public_profile_resolution_keeps_missing_singles_rating_blank() -> None:
    storage = fake_storage()
    storage["players"] = [
        {
            "id": 10,
            "club_id": "club-1",
            "name": "Avery Ace",
            "email": "avery@example.com",
            "phone": "private",
            "rating": 1600,
            "singles_rating": 1600,
            "singles_matches_played": 0,
            "dupr_id": "DUPR-10",
            "active": True,
            "inactive_at": None,
        }
    ]

    result = resolve_public_tournament_registration_profile(
        FakeSupabase(storage),
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Avery",
            "last_name": "Ace",
            "email": "avery@example.com",
            "age": 34,
            "gender": "Women",
        },
    )

    assert result["status"] == "ready"
    assert result["profile_match_kind"] == "email_exact"
    assert result["profile_candidates"] == [
        {
            "id": "10",
            "display_name": "Avery Ace",
            "dupr_id": "DUPR-10",
            "doubles_skill": 4.0,
            "singles_skill": None,
        }
    ]
    assert result["profile_policy"] == {
        "linkage": "staff_review_required",
        "public_submission_links_player": False,
    }
    assert "phone" not in result["profile_candidates"][0]
    assert "email" not in result["profile_candidates"][0]


def test_public_profile_resolution_returns_separate_official_singles_rating() -> None:
    storage = fake_storage()
    storage["players"] = [
        {
            "id": 10,
            "club_id": "club-1",
            "name": "Avery Ace",
            "email": "avery@example.com",
            "rating": 1600,
            "singles_rating": 1400,
            "singles_matches_played": 1,
            "active": True,
            "inactive_at": None,
        }
    ]

    result = resolve_public_tournament_registration_profile(
        FakeSupabase(storage),
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Avery",
            "last_name": "Ace",
            "email": "avery@example.com",
            "age": 34,
            "gender": "Women",
        },
    )

    assert result["profile_candidates"][0]["doubles_skill"] == 4.0
    assert result["profile_candidates"][0]["singles_skill"] == 3.5


def test_public_profile_resolution_recognizes_existing_email_without_demographic_match() -> None:
    storage = fake_storage()
    storage["tournament_registrations"] = [
        {"id": "private-registration-id", "tournament_id": "t1", "email": "avery@example.com", "age": 34, "gender": "Women"}
    ]

    with pytest.raises(DuplicateTournamentRegistrationError) as caught:
        resolve_public_tournament_registration_profile(
            FakeSupabase(storage),
            club_id="club-1",
            payload={
                "registration_slug": "tres-open",
                "first_name": "Avery",
                "last_name": "Ace",
                "email": "  AVERY@example.com ",
                "age": 35,
                "gender": "Non-binary",
            },
        )
    assert "private-registration-id" not in str(caught.value)


def test_public_profile_resolution_reports_closed_state_before_profile_discovery() -> None:
    storage = fake_storage()
    storage["tournament_registration_settings"][0]["registration_status"] = "closed"

    result = resolve_public_tournament_registration_profile(
        FakeSupabase(storage),
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Avery",
            "last_name": "Ace",
            "email": "avery@example.com",
            "age": 34,
            "gender": "Women",
        },
    )

    assert result["status"] == "closed"
    assert result["registration_open"] is False
    assert result["profile_candidates"] == []


def test_public_tournament_registration_submit_and_confirmation(monkeypatch) -> None:
    monkeypatch.setenv("JUPR_REGISTRATION_CONFIRMATION_SECRET", "unit-test-confirmation-secret")
    monkeypatch.setenv("JUPR_WEB_BASE_URL", "https://staging.example.test")
    monkeypatch.setenv("JUPR_ENV", "staging")
    monkeypatch.setenv("JUPR_EMAIL_MODE", "dry_run")
    storage = fake_storage()
    storage["tournament_registration_settings"][0]["sponsors_json"] = [
        {"name": "Published Title Sponsor", "tier": "presenting", "notes": "Private agreement"}
    ]
    deliveries = []
    monkeypatch.setattr(
        "jupr_app.services.public_tournament_registration_service.send_tournament_registration_confirmation_email",
        lambda **kwargs: deliveries.append(kwargs) or {"status": "dry_run"},
    )
    storage["tournament_registration_days"].append(
        {
            "id": "day2",
            "tournament_id": "t1",
            "sort_order": 2,
            "label": "Sunday",
            "event_date": "2026-09-02",
            "enabled": True,
        }
    )
    supabase = FakeSupabase(storage)

    result = submit_public_tournament_registration(
        supabase,
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Alex",
            "last_name": "Rivera",
            "email": "alex@example.com",
            "doubles_skill": 4.0,
            "terms_accepted": True,
            "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}],
        },
    )

    assert result["ok"] is True
    assert result["selection_count"] == 1
    assert len(storage["tournament_registrations"]) == 1
    assert len(storage["tournament_registration_selections"]) == 1
    assert result["confirmation_token"]
    assert result["email_delivery"]["status"] == "dry_run"
    assert deliveries[0]["email_sponsors"][0]["name"] == "Published Title Sponsor"
    assert "Private agreement" not in str(deliveries[0]["email_sponsors"])

    confirmation = build_public_tournament_registration_confirmation(
        supabase,
        club_id="club-1",
        confirmation_token=result["confirmation_token"],
    )
    assert confirmation is not None
    assert confirmation["registration"]["display_name"] == "Alex Rivera"
    assert confirmation["selections"][0]["event_label"] == "Open"
    assert confirmation["selections"][0]["price_usd"] == 50
    assert [
        day["label"] for day in confirmation["selections"][0]["scheduled_days"]
    ] == ["Saturday", "Sunday"]
    assert "phone" not in confirmation["registration"]
    assert "email" not in confirmation["registration"]
    assert "id" not in confirmation["registration"]
    assert "selection_id" not in confirmation["selections"][0]


def test_completed_registration_replay_builds_token_without_resending_email(
    monkeypatch,
) -> None:
    storage = fake_storage()
    storage["tournament_registrations"].append(
        {
            "id": "reg_replay",
            "tournament_id": "t1",
            "submitted_at": "2026-07-01T00:00:00Z",
            "updated_at": "2026-07-01T00:00:00Z",
            "status": "confirmed",
            "payment_status": "unpaid",
            "display_name": "Replay Player",
            "email": "replay@example.com",
        }
    )
    monkeypatch.setenv(
        "JUPR_REGISTRATION_CONFIRMATION_SECRET",
        "unit-test-confirmation-secret",
    )
    monkeypatch.setattr(
        "jupr_app.services.public_tournament_registration_service."
        "send_tournament_registration_confirmation_email",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("completed replay must not resend email")
        ),
    )

    result = build_registration_confirmation_delivery(
        FakeSupabase(storage),
        club_id="club-1",
        club_slug="tres-palapas",
        tournament_id="t1",
        registration_id="reg_replay",
        send_email=False,
    )

    assert result["confirmation_available"] is True
    assert result["confirmation_token"]
    assert result["email_delivery"]["status"] == "already_completed"


def test_registration_stays_saved_when_confirmation_email_fails(monkeypatch) -> None:
    storage = fake_storage()
    supabase = FakeSupabase(storage)
    monkeypatch.setenv("JUPR_REGISTRATION_CONFIRMATION_SECRET", "unit-test-confirmation-secret")
    monkeypatch.setenv("JUPR_WEB_BASE_URL", "https://staging.example.test")
    monkeypatch.setattr(
        "jupr_app.services.public_tournament_registration_service.send_tournament_registration_confirmation_email",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("simulated delivery failure")),
    )

    result = submit_public_tournament_registration(
        supabase,
        club_id="club-1",
        club_slug="tres-palapas",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Saved",
            "last_name": "Player",
            "email": "saved@example.com",
            "doubles_skill": 4.0,
            "terms_accepted": True,
            "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}],
        },
    )

    assert result["ok"] is True
    assert result["confirmation_token"]
    assert result["email_delivery"]["status"] == "failed"
    assert any(row["email"] == "saved@example.com" for row in storage["tournament_registrations"])
    assert len(storage["tournament_registration_selections"]) == 1


def test_registration_stays_saved_when_confirmation_reload_fails(monkeypatch) -> None:
    storage = fake_storage()
    supabase = FakeSupabase(storage)
    monkeypatch.setenv("JUPR_REGISTRATION_CONFIRMATION_SECRET", "unit-test-confirmation-secret")
    monkeypatch.setattr(
        "jupr_app.services.public_tournament_registration_service.get_registration_confirmation_bundle",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("simulated reload failure")),
    )

    result = submit_public_tournament_registration(
        supabase,
        club_id="club-1",
        club_slug="tres-palapas",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Saved",
            "last_name": "Before Reload",
            "email": "saved-before-reload@example.com",
            "doubles_skill": 4.0,
            "terms_accepted": True,
            "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}],
        },
    )

    assert result["confirmation_available"] is False
    assert result["email_delivery"]["status"] == "failed"
    assert any(row["email"] == "saved-before-reload@example.com" for row in storage["tournament_registrations"])
    assert len(storage["tournament_registration_selections"]) == 1


def test_confirmation_link_requires_explicit_next_web_origin(monkeypatch) -> None:
    storage = fake_storage()
    supabase = FakeSupabase(storage)
    monkeypatch.setenv("JUPR_REGISTRATION_CONFIRMATION_SECRET", "unit-test-confirmation-secret")
    monkeypatch.setenv("JUPR_PUBLIC_BASE_URL", "https://streamlit.example.test")
    for name in ("JUPR_WEB_BASE_URL", "STAGING_WEB_BASE_URL", "NEXT_PUBLIC_JUPR_WEB_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        "jupr_app.services.public_tournament_registration_service.send_tournament_registration_confirmation_email",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("email should not be attempted")),
    )

    result = submit_public_tournament_registration(
        supabase,
        club_id="club-1",
        club_slug="tres-palapas",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Saved",
            "last_name": "Without Next Origin",
            "email": "saved-no-origin@example.com",
            "doubles_skill": 4.0,
            "terms_accepted": True,
            "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}],
        },
    )

    assert result["confirmation_token"]
    assert result["email_delivery"]["status"] == "failed"
    assert "couldn’t send the confirmation email" in result["email_delivery"]["message"]
    assert any(row["email"] == "saved-no-origin@example.com" for row in storage["tournament_registrations"])


def test_public_tournament_registration_blocks_honeypot() -> None:
    try:
        submit_public_tournament_registration(
            FakeSupabase(fake_storage()),
            club_id="club-1",
            payload={"website": "bot", "terms_accepted": True, "email": "bot@example.com", "first_name": "Bot", "selections": [{"event_option_id": "event1"}]},
        )
    except ValueError as exc:
        assert "Unable to submit" in str(exc)
    else:
        raise AssertionError("Expected honeypot submission to fail")


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"age": None, "gender": "Women"}, "Age is required"),
        ({"age": 34, "gender": ""}, "Gender is required"),
    ],
)
def test_fastapi_public_contract_requires_age_and_gender(patch, message) -> None:
    payload = {
        "registration_slug": "tres-open",
        "first_name": "Alex",
        "last_name": "Rivera",
        "email": "alex@example.com",
        "age": 34,
        "gender": "Women",
        "terms_accepted": True,
        "_require_demographics": True,
        "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}],
        **patch,
    }

    with pytest.raises(ValueError, match=message):
        submit_public_tournament_registration(FakeSupabase(fake_storage()), club_id="club-1", payload=payload)


def test_duplicate_email_refuses_second_write_and_requires_recovery() -> None:
    storage = fake_storage()
    supabase = FakeSupabase(storage)
    payload = {
        "registration_slug": "tres-open",
        "first_name": "Alex",
        "last_name": "Rivera",
        "email": "alex@example.com",
        "age": 34,
        "gender": "Men",
        "terms_accepted": True,
        "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}],
    }
    submit_public_tournament_registration(supabase, club_id="club-1", payload=payload)

    with pytest.raises(DuplicateTournamentRegistrationError, match="edit link"):
        submit_public_tournament_registration(supabase, club_id="club-1", payload=payload)

    assert len(storage["tournament_registrations"]) == 1
    assert len(storage["tournament_registration_selections"]) == 1


def test_partner_required_and_partner_board_consent_integrity() -> None:
    storage = fake_storage()
    storage["tournament_event_options"][0].update(
        {"event_type": "GENDER_DOUBLES", "partner_required": True, "division_name": "Doubles"}
    )
    base = {
        "registration_slug": "tres-open",
        "first_name": "Alex",
        "last_name": "Rivera",
        "email": "alex@example.com",
        "age": 34,
        "gender": "Women",
        "terms_accepted": True,
    }

    with pytest.raises(ValueError, match="choose whether you have or need a partner"):
        submit_public_tournament_registration(
            FakeSupabase(storage),
            club_id="club-1",
            payload={**base, "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}]},
        )

    with pytest.raises(ValueError, match="partner age is required"):
        submit_public_tournament_registration(
            FakeSupabase(storage),
            club_id="club-1",
            payload={
                **base,
                "selections": [
                    {
                        "event_option_id": "event1",
                        "partner_mode": "HAS_PARTNER",
                        "partner_name": "Casey Court",
                        "partner_email": "casey@example.com",
                        "partner_gender": "Men",
                    }
                ],
            },
        )

    with pytest.raises(ValueError, match="Players Needing Partners contact consent"):
        submit_public_tournament_registration(
            FakeSupabase(storage),
            club_id="club-1",
            payload={
                **base,
                "selections": [
                    {
                        "event_option_id": "event1",
                        "partner_mode": "NEEDS_PARTNER",
                        "show_on_partner_board": True,
                    }
                ],
            },
        )


def test_registered_partner_without_demographics_uses_submitted_review_fields() -> None:
    storage = fake_storage()
    storage["tournament_event_options"][0].update(
        {"event_type": "GENDER_DOUBLES", "partner_required": True, "division_name": "Doubles"}
    )
    storage["tournament_registrations"] = [
        {
            "id": "partner-registration",
            "tournament_id": "t1",
            "email": "casey@example.com",
            "display_name": "Casey Court",
        }
    ]

    result = submit_public_tournament_registration(
        FakeSupabase(storage),
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Alex",
            "last_name": "Rivera",
            "email": "alex@example.com",
            "age": 34,
            "gender": "Women",
            "terms_accepted": True,
            "selections": [
                {
                    "event_option_id": "event1",
                    "partner_mode": "HAS_PARTNER",
                    "partner_name": "Casey Court",
                    "partner_email": "casey@example.com",
                    "partner_age": 35,
                    "partner_gender": "Men",
                    "partner_skill": 3.5,
                }
            ],
        },
    )

    assert result["ok"] is True
    saved = storage["tournament_registration_selections"][-1]
    assert saved["partner_age"] == 35
    assert saved["partner_skill"] == 3.5


def test_registered_partner_without_doubles_rating_does_not_borrow_singles_rating() -> None:
    storage = fake_storage()
    storage["tournament_event_options"][0].update(
        {
            "event_type": "GENDER_DOUBLES",
            "partner_required": True,
            "division_name": "Doubles 3.5",
            "skill_label": "3.5",
        }
    )
    storage["tournament_registrations"] = [
        {
            "id": "partner-registration",
            "tournament_id": "t1",
            "email": "casey@example.com",
            "display_name": "Casey Court",
            "doubles_skill": None,
            "singles_skill": 4.5,
            "age": 35,
            "gender": "Men",
        }
    ]

    result = submit_public_tournament_registration(
        FakeSupabase(storage),
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Alex",
            "last_name": "Rivera",
            "email": "alex@example.com",
            "age": 34,
            "gender": "Women",
            "doubles_skill": 3.2,
            "terms_accepted": True,
            "selections": [
                {
                    "event_option_id": "event1",
                    "partner_mode": "HAS_PARTNER",
                    "partner_name": "Casey Court",
                    "partner_email": "casey@example.com",
                }
            ],
        },
    )

    assert result["ok"] is True
    saved = storage["tournament_registration_selections"][-1]
    assert saved["partner_skill"] is None


def test_singles_rejects_partner_fields() -> None:
    storage = fake_storage()
    storage["tournament_event_options"][0].update(
        {"event_type": "SINGLES", "partner_required": False, "division_name": "Singles"}
    )

    with pytest.raises(ValueError, match="does not accept partner information"):
        submit_public_tournament_registration(
            FakeSupabase(storage),
            club_id="club-1",
            payload={
                "registration_slug": "tres-open",
                "first_name": "Alex",
                "email": "alex@example.com",
                "age": 34,
                "gender": "Women",
                "terms_accepted": True,
                "selections": [
                    {
                        "event_option_id": "event1",
                        "partner_mode": "HAS_PARTNER",
                        "partner_name": "Casey",
                        "partner_email": "casey@example.com",
                        "partner_age": 35,
                        "partner_gender": "Men",
                    }
                ],
            },
        )


def test_public_registration_hides_players_and_initial_player_link_is_not_trusted() -> None:
    storage = fake_storage()
    storage["players"] = [
        {"id": 10, "club_id": "club-1", "name": "Verified Avery", "email": "avery@example.com", "dupr_id": "canonical-dupr", "rating": 1600, "active": True, "inactive_at": None},
        {"id": 11, "club_id": "other-club", "name": "Other Club", "rating": 800, "active": True, "inactive_at": None},
        {"id": 12, "club_id": "club-1", "name": "Inactive Player", "rating": 800, "active": False, "inactive_at": "2026-01-01"},
    ]
    supabase = FakeSupabase(storage)

    page = build_public_tournament_registration_page(supabase, club_id="club-1", registration_slug="tres-open")
    assert page["players"] == []

    result = submit_public_tournament_registration(
        supabase,
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Avery",
            "email": "avery@example.com",
            "player_id": 10,
            "doubles_skill": 1.0,
            "singles_skill": 1.0,
            "terms_accepted": True,
            "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}],
        },
    )
    registration = next(row for row in storage["tournament_registrations"] if row["id"] == result["registration_id"])
    assert registration["player_id"] not in {None, 10, 11, 12}
    assert registration["dupr_id"] is None
    assert registration["doubles_skill"] == 1.0
    assert registration["singles_skill"] == 1.0

    untrusted = submit_public_tournament_registration(
        supabase,
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Mallory",
            "email": "mallory@example.com",
            "player_id": 11,
            "terms_accepted": True,
            "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}],
        },
    )
    untrusted_registration = next(
        row for row in storage["tournament_registrations"] if row["id"] == untrusted["registration_id"]
    )
    assert untrusted_registration["player_id"] not in {None, 10, 11, 12}
    assert untrusted_registration["player_id"] != registration["player_id"]


@pytest.mark.parametrize("verified,expected", [(True, 10), (False, None)])
def test_prior_tournament_does_not_decide_new_profile_link(verified, expected) -> None:
    storage = fake_storage()
    storage["tournaments"].append(
        {
            "id": "prior-tournament",
            "club_id": "club-1",
            "name": "Prior Tournament",
            "status": "COMPLETED",
        }
    )
    storage["players"] = [
        {
            "id": 10,
            "club_id": "club-1",
            "name": "Existing Canonical Player",
            "rating": 1600,
            "active": True,
        }
    ]
    storage["tournament_registrations"] = [
        {
            "id": "prior-private-registration",
            "tournament_id": "prior-tournament",
            "display_name": "Existing Canonical Player",
            "email": "collision@example.com",
            "player_id": 10,
        }
    ]
    if verified:
        storage["player_profile_update_subscriptions"] = [{
            "club_id": "club-1", "player_id": 10, "email": "collision@example.com",
            "email_normalized": "collision@example.com", "verified_at": "2026-10-01",
            "request_status": "active",
        }]
    supabase = FakeSupabase(storage)

    result = submit_public_tournament_registration(
        supabase,
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Existing",
            "last_name": "Canonical Player",
            "email": "collision@example.com",
            "player_id": 999,
            "doubles_skill": 4.0,
            "terms_accepted": True,
            "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}],
        },
    )

    created = next(
        row
        for row in storage["tournament_registrations"]
        if row["id"] == result["registration_id"]
    )
    assert created["player_id"] == expected
    assert len(storage["players"]) == 1
    reconciliation = storage["tournament_primary_player_reconciliation"][0]
    assert reconciliation["state"] == ("EXISTING_REGISTRATION" if verified else "STAFF_RECONCILIATION_REQUIRED")
    assert reconciliation["reason_code"] == ("VERIFIED_CLUB_CONTACT_MATCH" if verified else "EXISTING_PLAYER_NAME_COLLISION")
    assert "collision@example.com" not in str(reconciliation)
    assert "collision" not in str(result).lower()
    assert "prior-private-registration" not in str(result)


@pytest.mark.parametrize("prior_club", ["club-1", "other-club"])
def test_another_tournament_never_authorizes_or_blocks_linkage(prior_club) -> None:
    storage = fake_storage()
    storage["tournaments"].append(
        {
            "id": "other-club-tournament",
            "club_id": prior_club,
            "name": "Other Club Tournament",
            "status": "ACTIVE",
        }
    )
    storage["tournament_registrations"] = [
        {
            "id": "other-club-private-registration",
            "tournament_id": "other-club-tournament",
            "email": "shared@example.com",
            "player_id": 99,
        }
    ]

    result = submit_public_tournament_registration(
        FakeSupabase(storage),
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Club One",
            "email": "shared@example.com",
            "player_id": 99,
            "doubles_skill": 3.5,
            "terms_accepted": True,
            "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}],
        },
    )

    created = next(
        row
        for row in storage["tournament_registrations"]
        if row["id"] == result["registration_id"]
    )
    assert created["player_id"] != 99
    assert next(
        row
        for row in storage["players"]
        if row["id"] == created["player_id"]
    )["club_id"] == "club-1"


def test_public_registration_rejects_multiple_divisions_in_same_day_family() -> None:
    storage = fake_storage()
    storage["tournament_event_options"].append(
        {
            **storage["tournament_event_options"][0],
            "id": "event2",
            "label": "Advanced Doubles",
            "division_name": "Advanced",
            "sort_order": 2,
        }
    )

    with pytest.raises(ValueError, match="only one division"):
        submit_public_tournament_registration(
            FakeSupabase(storage),
            club_id="club-1",
            payload={
                "registration_slug": "tres-open",
                "first_name": "Alex",
                "email": "alex@example.com",
                "terms_accepted": True,
                "selections": [
                    {"event_option_id": "event1", "partner_mode": "NONE"},
                    {"event_option_id": "event2", "partner_mode": "NONE"},
                ],
            },
        )


def test_public_registration_enforces_division_gender_and_rating() -> None:
    storage = fake_storage()
    event = storage["tournament_event_options"][0]
    event.update(
        {
            "event_type": "SINGLES",
            "partner_required": False,
            "gender_restriction": "WOMEN",
            "skill_label": "3.5",
            "division_name": "Women's 3.5",
        }
    )

    accepted = submit_public_tournament_registration(
        FakeSupabase(deepcopy(storage)),
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Alex",
            "email": "alex@example.com",
            "gender": "Men",
            "singles_skill": 3.2,
            "terms_accepted": True,
            "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}],
        },
    )
    assert accepted["registration_id"]

    with pytest.raises(ValueError, match="above the 3.5 division cap"):
        submit_public_tournament_registration(
            FakeSupabase(storage),
            club_id="club-1",
            payload={
                "registration_slug": "tres-open",
                "first_name": "Casey",
                "email": "casey@example.com",
                "gender": "Women",
                "singles_skill": 4.0,
                "terms_accepted": True,
                "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}],
            },
        )


def test_public_singles_registration_saves_self_rating_separately_from_doubles() -> None:
    storage = fake_storage()
    storage["tournament_event_options"][0].update(
        {
            "event_type": "SINGLES",
            "partner_required": False,
            "skill_label": "3.5",
            "division_name": "Singles 3.5",
        }
    )

    result = submit_public_tournament_registration(
        FakeSupabase(storage),
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Jay",
            "last_name": "Senior",
            "email": "jay@example.com",
            "gender": "Men",
            "age": 40,
            "doubles_skill": 4.0,
            "singles_skill": 3.5,
            "terms_accepted": True,
            "selections": [
                {"event_option_id": "event1", "partner_mode": "NONE"}
            ],
        },
    )

    registration = next(
        row
        for row in storage["tournament_registrations"]
        if row["id"] == result["registration_id"]
    )
    assert registration["doubles_skill"] == 4.0
    assert registration["singles_skill"] == 3.5


def test_public_singles_only_rating_does_not_seed_canonical_player_ratings() -> None:
    storage = fake_storage()
    storage["tournament_event_options"][0].update(
        {
            "event_type": "SINGLES",
            "partner_required": False,
            "skill_label": "3.5",
            "division_name": "Singles 3.5",
        }
    )

    result = submit_public_tournament_registration(
        FakeSupabase(storage),
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Jay",
            "last_name": "Senior",
            "email": "jay@example.com",
            "gender": "Men",
            "age": 40,
            "singles_skill": 3.5,
            "terms_accepted": True,
            "selections": [
                {"event_option_id": "event1", "partner_mode": "NONE"}
            ],
        },
    )

    registration = next(
        row
        for row in storage["tournament_registrations"]
        if row["id"] == result["registration_id"]
    )
    player = next(
        row for row in storage["players"] if row["id"] == registration["player_id"]
    )
    reconciliation = next(
        row
        for row in storage["tournament_primary_player_reconciliation"]
        if row["registration_id"] == result["registration_id"]
    )
    assert registration["doubles_skill"] is None
    assert registration["singles_skill"] == 3.5
    assert player["rating"] == 1200
    assert player["starting_rating"] == 1200
    assert player["singles_rating"] is None
    assert reconciliation["state"] == "CREATED_UNRATED"
    assert reconciliation["reason_code"] == "TEMPORARY_3_0_BASELINE"


def test_public_singles_registration_keeps_unknown_singles_rating_blank() -> None:
    storage = fake_storage()
    storage["tournament_event_options"][0].update(
        {
            "event_type": "SINGLES",
            "partner_required": False,
            "skill_label": "3.5",
            "division_name": "Singles 3.5",
        }
    )

    result = submit_public_tournament_registration(
        FakeSupabase(storage),
        club_id="club-1",
        payload={
            "registration_slug": "tres-open",
            "first_name": "Jay",
            "last_name": "Senior",
            "email": "jay@example.com",
            "gender": "Men",
            "age": 40,
            "doubles_skill": 4.0,
            "terms_accepted": True,
            "selections": [
                {"event_option_id": "event1", "partner_mode": "NONE"}
            ],
        },
    )

    registration = next(
        row
        for row in storage["tournament_registrations"]
        if row["id"] == result["registration_id"]
    )
    player = next(
        row for row in storage["players"] if row["id"] == registration["player_id"]
    )
    assert registration["doubles_skill"] == 4.0
    assert registration["singles_skill"] is None
    assert player["rating"] == 1600
    assert player["singles_rating"] is None
    assert player["singles_replay_baseline"]["rating"] == 1200


def test_public_registration_enforces_partner_identity_gender_and_rating() -> None:
    storage = fake_storage()
    event = storage["tournament_event_options"][0]
    event.update(
        {
            "event_type": "MIXED_DOUBLES",
            "partner_required": True,
            "gender_restriction": "MIXED",
            "skill_label": "3.5",
            "division_name": "Mixed 3.5",
        }
    )
    base = {
        "registration_slug": "tres-open",
        "first_name": "Alex",
        "email": "alex@example.com",
        "gender": "Women",
        "doubles_skill": 3.2,
        "terms_accepted": True,
    }

    with pytest.raises(ValueError, match="choose whether you have or need a partner"):
        submit_public_tournament_registration(
            FakeSupabase(storage),
            club_id="club-1",
            payload={**base, "selections": [{"event_option_id": "event1", "partner_mode": "NONE"}]},
        )

    with pytest.raises(ValueError, match="their own partner"):
        submit_public_tournament_registration(
            FakeSupabase(storage),
            club_id="club-1",
            payload={
                **base,
                "selections": [
                    {
                        "event_option_id": "event1",
                        "partner_mode": "HAS_PARTNER",
                        "partner_name": "Alex",
                        "partner_email": "alex@example.com",
                        "partner_age": 35,
                        "partner_gender": "Men",
                    }
                ],
            },
        )

    accepted = submit_public_tournament_registration(
        FakeSupabase(deepcopy(storage)),
        club_id="club-1",
        payload={
            **base,
            "selections": [
                {
                    "event_option_id": "event1",
                    "partner_mode": "HAS_PARTNER",
                    "partner_name": "Pat",
                    "partner_email": "pat@example.com",
                    "partner_age": 35,
                    "partner_gender": "Women",
                    "partner_skill": 3.2,
                }
            ],
        },
    )
    assert accepted["registration_id"]

    with pytest.raises(ValueError, match="above the 3.5 division cap"):
        submit_public_tournament_registration(
            FakeSupabase(storage),
            club_id="club-1",
            payload={
                **base,
                "selections": [
                    {
                        "event_option_id": "event1",
                        "partner_mode": "HAS_PARTNER",
                        "partner_name": "Pat",
                        "partner_email": "pat@example.com",
                        "partner_age": 35,
                        "partner_gender": "Men",
                        "partner_skill": 4.0,
                    }
                ],
            },
        )


@pytest.mark.parametrize("gender", ["Men", "Women"])
@pytest.mark.parametrize("mode", ["NONE", "NEEDS_PARTNER"])
def test_four_player_registration_saves_individual_without_partner_or_team(monkeypatch, gender, mode):
    monkeypatch.setenv("JUPR_WEB_BASE_URL", "https://staging.example.test")
    monkeypatch.setenv("JUPR_REGISTRATION_CONFIRMATION_SECRET", "unit-test-confirmation-secret")
    monkeypatch.setenv("JUPR_ENV", "staging")
    monkeypatch.setenv("JUPR_EMAIL_MODE", "dry_run")
    monkeypatch.setattr(
        "jupr_app.services.public_tournament_registration_service.send_tournament_registration_confirmation_email",
        lambda **kwargs: {"status": "dry_run"},
    )
    storage = fake_storage()
    storage["tournament_event_options"][0].update(
        competition_format="FOUR_PLAYER_TEAM", team_roster_size=4,
        event_type="MIXED_DOUBLES", gender_restriction="MIXED", partner_required=True,
    )
    result = submit_public_tournament_registration(
        FakeSupabase(storage), club_id="club-1", payload={
            "registration_slug": "tres-open", "first_name": "Solo", "last_name": "Player",
            "email": "solo@example.invalid", "doubles_skill": 4.0, "gender": gender,
            "age": 40, "terms_accepted": True,
            "selections": [{"event_option_id": "event1", "partner_mode": mode, "show_on_partner_board": True}],
        },
    )
    assert result["ok"] is True
    assert result["confirmation_token"]
    assert result["email_delivery"]["status"] == "dry_run"
    registration, = storage["tournament_registrations"]
    selection, = storage["tournament_registration_selections"]
    assert registration["status"].upper() == "CONFIRMED"
    assert selection["registration_id"] == registration["id"]
    assert selection["event_option_id"] == "event1"
    assert selection["partner_mode"] == mode
    assert not selection.get("partner_email")
    assert not selection.get("show_on_partner_board")
    assert not storage.get("tournament_four_player_teams")
    assert not storage.get("tournament_four_player_team_members")


@pytest.mark.parametrize("competition_format, mode, message", [
    ("STANDARD", "NONE", "choose whether you have or need a partner"),
    ("FOUR_PLAYER_TEAM", "HAS_PARTNER", "choose your team separately"),
])
def test_team_signup_does_not_mix_four_player_rosters_with_doubles_partners(competition_format, mode, message):
    storage = fake_storage()
    storage["tournament_event_options"][0].update(
        competition_format=competition_format, event_type="MIXED_DOUBLES",
        gender_restriction="MIXED", partner_required=True,
    )
    with pytest.raises(ValueError, match=message):
        submit_public_tournament_registration(
            FakeSupabase(storage), club_id="club-1", payload={
                "registration_slug": "tres-open", "first_name": "Solo", "last_name": "Player",
                "email": "solo@example.invalid", "doubles_skill": 4.0, "gender": "Men",
                "age": 40, "terms_accepted": True,
                "selections": [{"event_option_id": "event1", "partner_mode": mode}],
            },
        )
    assert not storage["tournament_registrations"]
    assert not storage["tournament_registration_selections"]
