from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import json
import logging
import math
import re
import uuid
from datetime import date, datetime, timezone
from typing import Any

from jupr_app.domain.event_tags import derive_default_date_tags, normalize_event_tags
from jupr_app.domain.tournament_public_references import build_public_tournament_reference
from jupr_app.domain.tournament_draw_sources import draw_source_event_option_ids
from jupr_app.domain.tournament_public_visibility import (
    CURRENT_TOURNAMENT_VIEW,
    normalize_public_tournament_view,
    public_tournament_view,
)

from .tournament_registration_compiler import (
    canonical_gender_restriction,
    canonical_skill_policy,
    compile_tournament_registration_state,
    evaluate_selection_gender_eligibility,
    evaluate_selection_skill_eligibility,
    skill_ceiling_exclusive,
    validate_selection_against_skill,
)
from .tournament_age_policy import evaluate_age_eligibility, normalize_age_policy

REGISTRATION_STATUS_OPTIONS = ["draft", "open", "closed"]
EVENT_TYPE_OPTIONS = ["SINGLES", "GENDER_DOUBLES", "MIXED_DOUBLES"]
GENDER_RESTRICTION_OPTIONS = ["ANY", "MEN", "WOMEN", "MIXED"]
PARTNER_MODE_OPTIONS = ["NONE", "HAS_PARTNER", "NEEDS_PARTNER"]
ADMIN_REGISTRATION_STATUS_OPTIONS = ["confirmed", "waitlist", "cancelled"]
ADMIN_PAYMENT_STATUS_OPTIONS = ["unpaid", "paid", "waived", "refunded"]
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
LOGGER = logging.getLogger(__name__)
PUBLIC_REGISTRATION_UNAVAILABLE_MESSAGE = (
    "Tournament registration is temporarily unavailable."
)
PARTNER_RESERVATION_CONFLICT_MESSAGE = (
    "An accepted partner request already reserves this division. Open your registration "
    "or partner-request email to review the partnership before choosing another partner."
)
_PUBLIC_REGISTRATION_ERROR_SCOPE: ContextVar[bool] = ContextVar(
    "public_registration_error_scope",
    default=False,
)


def stored_registration_status(value: Any) -> str:
    """Interpret legacy rows under the auto-confirm policy without writing them.

    Pending admin confirmation was retired in June 2026. This is for stored
    values only; explicit status changes still use the supported-status list.
    """
    status = str(value or "confirmed").strip().lower() or "confirmed"
    return "confirmed" if status == "pending" else status


@contextmanager
def public_registration_error_scope() -> Iterator[None]:
    """Sanitize schema diagnostics while building a public API response."""

    token = _PUBLIC_REGISTRATION_ERROR_SCOPE.set(True)
    try:
        yield
    finally:
        _PUBLIC_REGISTRATION_ERROR_SCOPE.reset(token)


def _registration_availability_detail(diagnostic: str) -> str:
    if _PUBLIC_REGISTRATION_ERROR_SCOPE.get():
        return PUBLIC_REGISTRATION_UNAVAILABLE_MESSAGE
    return diagnostic


class SelectionWriteConflict(RuntimeError):
    """Raised when a concurrent selection change makes an admin write unsafe."""


class StaleTournamentRegistrationSelectionError(SelectionWriteConflict):
    """Backward-compatible name for an admin selection write conflict."""


class StaleTournamentRegistrationAdminError(SelectionWriteConflict):
    """An admin registration write lost its compare-and-swap version."""


class TournamentRegistrationEditConflictError(ValueError):
    """Raised when a token-gated edit was based on a stale registration view."""


class TournamentRegistrationImportedDrawError(ValueError):
    """Raised when a registration is locked because its event reached a draw."""


class TournamentRegistrationRelationshipLockedError(ValueError):
    """Raised when an edit would invalidate an active partner relationship."""


ADMIN_SELECTION_UPDATE_RPC = "admin_update_tournament_registration_selection"
REGISTRATION_CANCEL_RPC = "server_cancel_tournament_registrations"
ADMIN_SELECTION_DELETE_RPC = "admin_delete_tournament_registration_selection"
PUBLIC_REGISTRATION_EDIT_RPC = "server_update_public_tournament_registration_edit"
PUBLIC_REGISTRATION_CANONICAL_CREATE_RPC = (
    "create_tournament_registration_canonical_v1"
)
ADMIN_REGISTRATION_CANONICAL_CREATE_RPC = (
    "create_admin_tournament_registration_canonical_v1"
)
PUBLIC_REGISTRATION_COMMERCE_CREATE_RPC = (
    "server_create_public_tournament_registration_with_commerce"
)
PUBLIC_REGISTRATION_COMMERCE_EDIT_RPC = (
    "server_update_public_tournament_registration_with_commerce"
)
SELECTION_WRITE_CONFLICT_CODE = "SELECTION_WRITE_CONFLICT"
SELECTION_WRITE_CONFLICT_MARKER = "JUPR_SELECTION_WRITE_CONFLICT"
SELECTION_NOT_FOUND_CODE = "SELECTION_NOT_FOUND"
RELATION_SELECTION_NOT_FOUND_MARKER = "JUPR_RELATION_SELECTION_NOT_FOUND"
SELECTION_INVALID_TARGET_MARKER = "JUPR_SELECTION_INVALID_TARGET"
SELECTION_INVALID_PATCH_MARKER = "JUPR_SELECTION_INVALID_PATCH"
SELECTION_RELATIONSHIP_LOCKED_CODE = "SELECTION_RELATIONSHIP_LOCKED"
SELECTION_IMPORTED_TO_DRAW_CODE = "SELECTION_IMPORTED_TO_DRAW"
REGISTRATION_EDIT_CONFLICT_CODE = "REGISTRATION_EDIT_CONFLICT"
REGISTRATION_EDIT_CONFLICT_MARKER = "JUPR_REGISTRATION_EDIT_CONFLICT"
REGISTRATION_EDIT_IMPORTED_CODE = "REGISTRATION_IMPORTED_TO_DRAW"
REGISTRATION_EDIT_IMPORTED_MARKER = "JUPR_REGISTRATION_IMPORTED_TO_DRAW"
REGISTRATION_EDIT_RELATIONSHIP_CODE = "REGISTRATION_RELATIONSHIP_LOCKED"
REGISTRATION_EDIT_RELATIONSHIP_MARKER = "JUPR_REGISTRATION_RELATIONSHIP_LOCKED"
REGISTRATION_COMMERCE_FULFILLED_CANCEL_MARKER = (
    "JUPR_TOURNAMENT_COMMERCE_FULFILLED_REGISTRATION_CANCEL_LOCKED"
)


REGISTRATION_SCHEMA_CONTRACT_MIGRATIONS = [
    "migrations/20261010_tournament_builder_refactor.sql",
    "migrations/20261018_tournament_registration_schema_contract.sql",
    "migrations/20261019_tournament_registration_partner_links.sql",
    "supabase/migrations/20260807150000_tournament_complete_registration_editor.sql",
]

CORE_REGISTRATION_SCHEMA_TABLES = [
    "tournament_registration_settings",
    "tournament_registration_days",
    "tournament_event_options",
    "tournament_registrations",
    "tournament_registration_selections",
]

PARTNER_LINK_SCHEMA_TABLES = [
    "tournament_registration_partner_requests",
    "tournament_registration_team_links",
    "tournament_registration_team_members",
]

FOUR_PLAYER_TEAM_SCHEMA_TABLES = [
    "tournament_four_player_teams",
    "tournament_four_player_team_members",
]

REGISTRATION_SCHEMA_REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "tournament_registration_settings": (
        "id",
        "tournament_id",
        "builder_draft_json",
        "builder_draft_updated_at",
        "location_name",
        "venue_address",
        "venue_directions",
        "venue_courts_json",
        "timezone",
        "sponsors_json",
        "weather_policy_markdown",
    ),
    "tournament_registration_days": (
        "id",
        "tournament_id",
        "enabled",
        "court_count",
        "court_labels",
        "available_court_ids",
        "court_open_time",
        "court_close_time",
        "court_notes",
    ),
    "tournament_event_options": (
        "id",
        "tournament_id",
        "registration_day_id",
        "scheduled_day_ids",
        "event_family_label",
        "division_name",
        "event_format_default",
        "scoring_default",
        "event_format_override",
        "scoring_override",
        "skill_mode",
        "skill_min_rating",
        "skill_max_rating",
        "age_mode",
        "age_rules",
        "waitlist_enabled",
        "partner_board_enabled",
        "status",
        "enabled",
    ),
    "tournament_registrations": (
        "id",
        "tournament_id",
    ),
    "tournament_registrations.player_id": (
        "player_id",
    ),
    "tournament_registration_selections": (
        "partner_gender",
    ),
    "tournament_registration_partner_requests": (
        "id",
        "tournament_id",
        "event_option_id",
        "requester_selection_id",
        "requester_registration_id",
        "requester_player_id",
        "target_selection_id",
        "target_registration_id",
        "target_player_id",
        "target_display_name_snapshot",
        "status",
        "source",
        "created_at",
        "updated_at",
        "responded_at",
        "created_by_registration_id",
        "created_by_user_id",
    ),
    "tournament_registration_team_links": (
        "id",
        "tournament_id",
        "event_option_id",
        "registration1_id",
        "registration2_id",
        "selection1_id",
        "selection2_id",
        "player1_id",
        "player2_id",
        "status",
        "accepted_request_id",
        "created_at",
        "updated_at",
        "created_by_user_id",
    ),
    "tournament_registration_team_members": (
        "id",
        "team_link_id",
        "tournament_id",
        "event_option_id",
        "selection_id",
        "registration_id",
        "player_id",
        "player_order",
        "status",
        "created_at",
    ),
}

PUBLIC_EVENT_STATUS_VISIBLE = {"open", "tentative", "confirmed", "closed"}
PUBLIC_EVENT_STATUS_SELECTABLE = {"open", "tentative", "confirmed"}


def _with_normalized_event_tags(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if not row:
        return row
    tags = normalize_event_tags(row.get("event_tags"))
    if not tags.get("date_tags"):
        tags = normalize_event_tags({
            "skill_levels": tags.get("skill_levels"),
            "date_tags": derive_default_date_tags(start_date=row.get("start_date"), end_date=row.get("end_date")),
        })
    return {**row, "event_tags": tags}

def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _safe_data(resp: Any) -> list[dict[str, Any]]:
    try:
        return list(resp.data or [])
    except Exception:
        return []


def _safe_first(resp: Any) -> dict[str, Any] | None:
    rows = _safe_data(resp)
    return rows[0] if rows else None


def _rpc_object(resp: Any) -> dict[str, Any] | None:
    """Return one JSON object from a PostgREST RPC response."""
    data = getattr(resp, "data", None)
    if isinstance(data, dict):
        return data
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        return data[0]
    return None


def _database_error_contains(exc: Exception, marker: str) -> bool:
    """Match a stable marker across postgrest-py exception representations."""
    values: list[str] = [str(exc or "")]
    for attr in ("code", "message", "details", "hint"):
        value = getattr(exc, attr, None)
        if value is not None:
            values.append(str(value))
    for arg in getattr(exc, "args", ()):
        if isinstance(arg, dict):
            values.extend(str(value) for value in arg.values() if value is not None)
        elif arg is not None:
            values.append(str(arg))
    return str(marker).upper() in "\n".join(values).upper()


def _manual_partner_error_message(exc: Exception) -> str | None:
    messages = {
        "JUPR_MANUAL_PARTNER_NAME_REQUIRED": "Enter the partner name.",
        "JUPR_MANUAL_PARTNER_EMAIL_REQUIRED": "Enter the partner email so their tournament entry can be linked.",
        "JUPR_MANUAL_PARTNER_RATING_REQUIRED": "Enter a starting JUPR from 1.0 through 7.0 for a new partner.",
        "JUPR_MANUAL_PARTNER_AMBIGUOUS": "More than one club player has this exact name. Link the correct player before saving the partner.",
        "JUPR_MANUAL_PARTNER_SELF": "A registrant cannot be their own partner.",
        "JUPR_MANUAL_PARTNER_CANCELLED": "The matching partner registration is cancelled.",
        "JUPR_MANUAL_PARTNER_ALREADY_LINKED": "One of these event entries already belongs to another confirmed team.",
        "JUPR_MANUAL_PARTNER_CLUB_MISMATCH": "The matching partner registration links to a player in another club.",
    }
    return next(
        (
            message
            for marker, message in messages.items()
            if _database_error_contains(exc, marker)
        ),
        None,
    )


def _raise_division_transfer_failure(result: dict[str, Any], *, public_edit: bool) -> None:
    """Translate atomic transfer failures without exposing database internals."""
    if result.get("ok") is True:
        return
    reason = str(result.get("reason") or "").upper()
    messages = {
        "REGISTRATION_CANCELLED": "A cancelled registration cannot change divisions.",
        "INVALID_DIVISION_TARGET": "Choose an open division within the same event.",
        "DIVISION_PRICE_CHANGED": "These divisions have different entry fees. Tournament staff must review payment before moving the team.",
        "DIVISION_COMMERCE_REVIEW_REQUIRED": "This registration has event-specific pricing. Tournament staff must review payment before moving the team.",
        "DUPLICATE_EVENT_FAMILY": "A team member already has another entry in this event.",
        "DIVISION_FULL": "The selected division is full. Choose another division or contact tournament staff.",
        "TEAM_NOT_ELIGIBLE": "One or both players do not meet the selected division's requirements.",
    }
    if reason in messages:
        raise ValueError(messages[reason])
    if reason in {"STALE_TEAM_VERSION", "PARTNER_RELATIONSHIP_CHANGED"}:
        error_type = TournamentRegistrationEditConflictError if public_edit else StaleTournamentRegistrationSelectionError
        raise error_type("This team changed after it was loaded. Refresh and try again.")
    if str(result.get("code") or "").upper() in {"REGISTRATION_IMPORTED_TO_DRAW", "SELECTION_IMPORTED_TO_DRAW"}:
        raise TournamentRegistrationImportedDrawError(
            "This team is already imported into a draw. Tournament staff must update the draw before changing divisions."
        )


def _normalize_email(value: Any) -> str:
    return str(value or "").strip().lower()


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(value or "").strip().lower())
    slug = re.sub(r"-{2,}", "-", slug).strip("-")
    return slug or f"tournament-{uuid.uuid4().hex[:6]}"


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    return text in {"1", "true", "yes", "y", "on"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_nan_like(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float):
        return math.isnan(value)

    value_type = type(value)
    type_name = value_type.__name__
    type_module = value_type.__module__
    if type_module.startswith("pandas") and type_name in {"NAType", "NaTType"}:
        return True
    if type_module.startswith("pandas") and str(value) == "NaT":
        return True

    return False


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _json_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if _is_nan_like(value):
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _is_missing_column_error(exc: Exception, column_name: str, table_name: str) -> bool:
    text = str(exc or "")
    return (
        "PGRST204" in text
        and f"'{column_name}'" in text
        and f"'{table_name}'" in text
    )


def _schema_contract_error_message(missing: list[str]) -> str:
    missing_text = "; ".join(sorted(set(missing)))
    migration_text = " then ".join(REGISTRATION_SCHEMA_CONTRACT_MIGRATIONS)
    return (
        "Tournament registration schema contract check failed. "
        f"Missing required columns: {missing_text}. "
        f"Run {migration_text}, then refresh the app."
    )


def _schema_check_table_name(contract_key: str) -> str:
    return contract_key.split(".", 1)[0]


def assert_registration_schema_contract(supabase, *, required_tables: list[str] | None = None) -> None:
    tables = required_tables or list(REGISTRATION_SCHEMA_REQUIRED_COLUMNS.keys())
    failures: list[str] = []
    for contract_key in tables:
        required_columns = REGISTRATION_SCHEMA_REQUIRED_COLUMNS.get(contract_key, ())
        if not required_columns:
            continue
        table_name = _schema_check_table_name(contract_key)
        select_expr = ", ".join(required_columns)
        try:
            supabase.table(table_name).select(select_expr).limit(1).execute()
        except Exception as exc:
            failures.append(f"{contract_key} ({select_expr}): {exc}")
    if failures:
        raise ValueError(_schema_contract_error_message(failures))


def is_day_enabled(day: dict[str, Any]) -> bool:
    return _coerce_bool((day or {}).get("enabled", True))


def public_event_option_visibility(event: dict[str, Any]) -> str:
    if not _coerce_bool((event or {}).get("enabled", True)):
        return "hidden"
    status = str((event or {}).get("status") or "draft").strip().lower()
    if status in PUBLIC_EVENT_STATUS_SELECTABLE:
        return "selectable"
    if status in PUBLIC_EVENT_STATUS_VISIBLE:
        return "visible_blocked"
    return "hidden"


def _insert_registration_days(supabase, days: list[dict[str, Any]]) -> None:
    if not days:
        return
    supabase.table("tournament_registration_days").insert(days).execute()


def _tables_available(supabase, required_tables: list[str]) -> tuple[bool, str | None]:
    failures: list[str] = []
    for table_name in required_tables:
        try:
            supabase.table(table_name).select("id").limit(1).execute()
        except Exception as exc:
            failures.append(f"{table_name}: {exc}")
    if failures:
        diagnostic = "Registration tables unavailable: " + " | ".join(failures)
        LOGGER.warning(
            "Tournament registration table check failed: %s", diagnostic
        )
        return False, _registration_availability_detail(diagnostic)
    return True, None


def registration_feature_available(supabase) -> tuple[bool, str | None]:
    available, detail = _tables_available(supabase, CORE_REGISTRATION_SCHEMA_TABLES)
    if not available:
        return False, detail

    try:
        assert_registration_schema_contract(supabase, required_tables=CORE_REGISTRATION_SCHEMA_TABLES)
    except ValueError as exc:
        LOGGER.warning("Tournament registration schema check failed: %s", exc)
        return False, _registration_availability_detail(str(exc))
    return True, None


def partner_link_schema_available(supabase) -> tuple[bool, str | None]:
    available, detail = _tables_available(supabase, PARTNER_LINK_SCHEMA_TABLES)
    if not available:
        return False, detail

    try:
        assert_registration_schema_contract(
            supabase,
            required_tables=["tournament_registrations.player_id", *PARTNER_LINK_SCHEMA_TABLES],
        )
    except ValueError as exc:
        LOGGER.warning("Tournament registration partner schema check failed: %s", exc)
        return False, _registration_availability_detail(str(exc))
    return True, None


def four_player_team_schema_available(supabase) -> tuple[bool, str | None]:
    return _tables_available(supabase, FOUR_PLAYER_TEAM_SCHEMA_TABLES)


def list_existing_tournaments(supabase, club_id: str, *, include_archived: bool = False) -> list[dict[str, Any]]:
    query = (
        supabase.table("tournaments")
        .select("*")
        .eq("club_id", str(club_id))
    )
    if not include_archived:
        query = query.neq("status", "ARCHIVED")
    resp = query.order("created_at", desc=True).execute()
    return [_with_normalized_event_tags(row) or row for row in _safe_data(resp)]


def _count_table_rows(supabase, table_name: str, tournament_id: str) -> int:
    resp = (
        supabase.table(table_name)
        .select("id", count="exact")
        .eq("tournament_id", str(tournament_id))
        .execute()
    )
    try:
        return int(resp.count or 0)
    except Exception:
        return len(_safe_data(resp))


def get_tournament_usage_summary(supabase, tournament_id: str) -> dict[str, int]:
    tournament_id = str(tournament_id)
    return {
        "registrations": _count_table_rows(supabase, "tournament_registrations", tournament_id),
        "registration_selections": _count_table_rows(supabase, "tournament_registration_selections", tournament_id),
        "event_draws": _count_table_rows(supabase, "tournament_event_draws", tournament_id),
        "teams": _count_table_rows(supabase, "tournament_teams", tournament_id),
        "games": _count_table_rows(supabase, "tournament_games", tournament_id),
        "podium": _count_table_rows(supabase, "tournament_podium", tournament_id),
    }


def tournament_can_be_deleted(supabase, tournament: dict[str, Any]) -> tuple[bool, dict[str, int], str | None]:
    status = str((tournament or {}).get("status") or "").upper()
    tournament_id = str((tournament or {}).get("id") or "").strip()
    summary = get_tournament_usage_summary(supabase, tournament_id) if tournament_id else {}
    if status != "DRAFT":
        return False, summary, "Delete Draft is only available when tournament status is DRAFT."
    if any(int(summary.get(key) or 0) > 0 for key in ["registrations", "registration_selections", "event_draws", "teams", "games", "podium"]):
        return False, summary, "This tournament has existing operational/history records. Archive it instead of deleting."
    return True, summary, None


def archive_tournament(supabase, tournament_id: str) -> None:
    del supabase, tournament_id
    raise PermissionError(
        "Direct tournament archiving is disabled. Use guarded Tournament Closeout so "
        "scores, podium review, awards, official matches, and recovery evidence are rechecked."
    )


def unarchive_tournament(supabase, tournament_id: str) -> None:
    supabase.table("tournaments").update({"status": "DRAFT"}).eq("id", str(tournament_id)).execute()


def delete_unused_draft_tournament(supabase, tournament: dict[str, Any]) -> None:
    tournament_id = str((tournament or {}).get("id") or "").strip()
    if not tournament_id:
        raise ValueError("Tournament id is required.")

    can_delete, _, reason = tournament_can_be_deleted(supabase, tournament)
    if not can_delete:
        raise ValueError(reason or "Tournament cannot be deleted.")

    (
        supabase.table("tournament_registration_settings")
        .delete()
        .eq("tournament_id", tournament_id)
        .execute()
    )
    (
        supabase.table("tournament_event_options")
        .delete()
        .eq("tournament_id", tournament_id)
        .execute()
    )
    (
        supabase.table("tournament_registration_days")
        .delete()
        .eq("tournament_id", tournament_id)
        .execute()
    )
    supabase.table("tournaments").delete().eq("id", tournament_id).execute()


def get_tournament_record(supabase, tournament_id: str) -> dict[str, Any] | None:
    resp = (
        supabase.table("tournaments")
        .select("*")
        .eq("id", str(tournament_id))
        .limit(1)
        .execute()
    )
    return _with_normalized_event_tags(_safe_first(resp))


def get_registration_settings(supabase, tournament_id: str, *, tournament_name: str | None = None) -> dict[str, Any]:
    resp = (
        supabase.table("tournament_registration_settings")
        .select("*")
        .eq("tournament_id", str(tournament_id))
        .limit(1)
        .execute()
    )
    row = _safe_first(resp)
    if row:
        return row
    return {
        "id": _uid("regset"),
        "tournament_id": str(tournament_id),
        "registration_slug": _slugify(tournament_name or str(tournament_id)),
        "locale": "en",
        "registration_status": "draft",
        "registration_open_at": None,
        "registration_close_at": None,
        "waitlist_enabled": True,
        "partner_board_enabled": True,
        "rules_markdown": "",
        "refund_policy_markdown": "",
        "weather_policy_markdown": "",
        "sponsor_markdown": "",
        "location_name": "",
        "venue_address": "",
        "venue_directions": "",
        "venue_courts_json": [],
        "timezone": "America/Mazatlan",
        "sponsors_json": [],
    }


def upsert_registration_settings(supabase, payload: dict[str, Any]) -> dict[str, Any]:
    clean = {
        "id": str(payload.get("id") or _uid("regset")),
        "tournament_id": str(payload.get("tournament_id")),
        "registration_slug": _slugify(str(payload.get("registration_slug") or payload.get("tournament_id") or "tournament")),
        "locale": str(payload.get("locale") or "en"),
        "registration_status": str(payload.get("registration_status") or "draft").lower(),
        "registration_open_at": payload.get("registration_open_at") or None,
        "registration_close_at": payload.get("registration_close_at") or None,
        "waitlist_enabled": _coerce_bool(payload.get("waitlist_enabled", True)),
        "partner_board_enabled": _coerce_bool(payload.get("partner_board_enabled", True)),
        "rules_markdown": str(payload.get("rules_markdown") or ""),
        "refund_policy_markdown": str(payload.get("refund_policy_markdown") or ""),
        "weather_policy_markdown": str(payload.get("weather_policy_markdown") or ""),
        "sponsor_markdown": str(payload.get("sponsor_markdown") or ""),
        "location_name": str(payload.get("location_name") or "").strip(),
        "venue_address": str(payload.get("venue_address") or "").strip(),
        "venue_directions": str(payload.get("venue_directions") or "").strip(),
        "venue_courts_json": _json_safe_value(
            payload.get("venue_courts_json")
            if isinstance(payload.get("venue_courts_json"), list)
            else []
        ),
        "timezone": str(payload.get("timezone") or "America/Mazatlan").strip(),
        "sponsors_json": _json_safe_value(
            payload.get("sponsors_json")
            if isinstance(payload.get("sponsors_json"), list)
            else []
        ),
        "updated_at": _now_iso(),
    }
    resp = (
        supabase.table("tournament_registration_settings")
        .upsert(clean, on_conflict="tournament_id")
        .execute()
    )
    return _safe_first(resp) or clean


def build_builder_draft_payload(
    *,
    days: list[dict[str, Any]],
    event_families: list[dict[str, Any]],
    divisions: list[dict[str, Any]],
    basics: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    saved_step: str | None = None,
    published_event_families: list[dict[str, Any]] | None = None,
    published_at: str | None = None,
) -> dict[str, Any]:
    payload = {
        "version": 3,
        "saved_at": _now_iso(),
        "saved_step": str(saved_step or "").strip() or None,
        "days": list(days or []),
        "event_families": list(event_families or []),
        "published_event_families": list(published_event_families or []),
        "published_at": str(published_at or "").strip() or None,
        "divisions": list(divisions or []),
        "basics": dict(basics or {}),
        "settings": dict(settings or {}),
    }
    return _json_safe_value(payload)


def get_builder_draft(supabase, tournament_id: str) -> dict[str, Any] | None:
    settings = get_registration_settings(supabase, str(tournament_id))
    raw_draft = settings.get("builder_draft_json")
    if isinstance(raw_draft, dict):
        return raw_draft
    return None


def save_builder_draft(
    supabase,
    *,
    tournament_id: str,
    days: list[dict[str, Any]],
    event_families: list[dict[str, Any]],
    divisions: list[dict[str, Any]],
    basics: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    saved_step: str | None = None,
    published_event_families: list[dict[str, Any]] | None = None,
    published_at: str | None = None,
) -> dict[str, Any]:
    assert_registration_schema_contract(supabase, required_tables=["tournament_registration_settings"])
    current_settings = get_registration_settings(supabase, str(tournament_id))
    existing_draft = current_settings.get("builder_draft_json")
    if not isinstance(existing_draft, dict):
        existing_draft = {}
    if published_event_families is None:
        published_event_families = list(existing_draft.get("published_event_families") or [])
    if published_at is None:
        published_at = str(existing_draft.get("published_at") or "").strip() or None
    payload = build_builder_draft_payload(
        days=days,
        event_families=event_families,
        divisions=divisions,
        basics=basics,
        settings=dict(settings or {}),
        saved_step=saved_step,
        published_event_families=published_event_families,
        published_at=published_at,
    )
    update_payload = {
        "id": str(current_settings.get("id") or _uid("regset")),
        "tournament_id": str(tournament_id),
        "builder_draft_json": payload,
        "builder_draft_updated_at": _now_iso(),
        "updated_at": _now_iso(),
    }
    (
        supabase.table("tournament_registration_settings")
        .upsert(update_payload, on_conflict="tournament_id")
        .execute()
    )
    return payload


def clear_builder_draft(supabase, tournament_id: str) -> None:
    try:
        (
            supabase.table("tournament_registration_settings")
            .update(
                {
                    "builder_draft_json": None,
                    "builder_draft_updated_at": None,
                    "updated_at": _now_iso(),
                }
            )
            .eq("tournament_id", str(tournament_id))
            .execute()
        )
    except Exception as exc:
        if _is_missing_column_error(exc, "builder_draft_json", "tournament_registration_settings"):
            return
        raise


def list_registration_days(supabase, tournament_id: str) -> list[dict[str, Any]]:
    resp = (
        supabase.table("tournament_registration_days")
        .select("*")
        .eq("tournament_id", str(tournament_id))
        .order("sort_order")
        .execute()
    )
    return _safe_data(resp)


def list_event_options(supabase, tournament_id: str) -> list[dict[str, Any]]:
    resp = (
        supabase.table("tournament_event_options")
        .select("*")
        .eq("tournament_id", str(tournament_id))
        .order("sort_order")
        .execute()
    )
    return _safe_data(resp)


def count_tournament_registrations(supabase, tournament_id: str) -> int:
    resp = (
        supabase.table("tournament_registrations")
        .select("id", count="exact")
        .eq("tournament_id", str(tournament_id))
        .execute()
    )
    try:
        return int(resp.count or 0)
    except Exception:
        rows = _safe_data(resp)
        return len(rows)


def list_registration_usage_by_event_option(supabase, tournament_id: str) -> dict[str, dict[str, int]]:
    tournament_id = str(tournament_id)
    usage: dict[str, dict[str, int]] = {}

    selection_rows = _safe_data(
        supabase.table("tournament_registration_selections")
        .select("event_option_id")
        .eq("tournament_id", tournament_id)
        .execute()
    )
    for row in selection_rows:
        event_option_id = str(row.get("event_option_id") or "").strip()
        if not event_option_id:
            continue
        bucket = usage.setdefault(event_option_id, {"registrations": 0, "event_draws": 0, "teams": 0, "games": 0})
        bucket["registrations"] += 1

    for table_name, key in [
        ("tournament_event_draws", "event_draws"),
        ("tournament_teams", "teams"),
        ("tournament_games", "games"),
    ]:
        try:
            rows = _safe_data(
                supabase.table(table_name)
                .select("event_option_id")
                .eq("tournament_id", tournament_id)
                .execute()
            )
        except Exception:
            rows = []
        for row in rows:
            event_option_id = str(row.get("event_option_id") or "").strip()
            if not event_option_id:
                continue
            bucket = usage.setdefault(event_option_id, {"registrations": 0, "event_draws": 0, "teams": 0, "games": 0})
            bucket[key] += 1

    return usage


def list_registration_usage_by_day(supabase, tournament_id: str) -> dict[str, dict[str, int]]:
    tournament_id = str(tournament_id)
    usage: dict[str, dict[str, int]] = {}

    selection_rows = _safe_data(
        supabase.table("tournament_registration_selections")
        .select("registration_day_id")
        .eq("tournament_id", tournament_id)
        .execute()
    )
    for row in selection_rows:
        day_id = str(row.get("registration_day_id") or "").strip()
        if not day_id:
            continue
        bucket = usage.setdefault(day_id, {"registrations": 0, "event_draws": 0, "teams": 0, "games": 0})
        bucket["registrations"] += 1

    for table_name, key in [
        ("tournament_event_draws", "event_draws"),
        ("tournament_teams", "teams"),
        ("tournament_games", "games"),
    ]:
        try:
            rows = _safe_data(
                supabase.table(table_name)
                .select("registration_day_id")
                .eq("tournament_id", tournament_id)
                .execute()
            )
        except Exception:
            rows = []
        for row in rows:
            day_id = str(row.get("registration_day_id") or "").strip()
            if not day_id:
                continue
            bucket = usage.setdefault(day_id, {"registrations": 0, "event_draws": 0, "teams": 0, "games": 0})
            bucket[key] += 1

    return usage


def _entity_usage_total(usage: dict[str, int] | None) -> int:
    if not usage:
        return 0
    return int(usage.get("registrations", 0) or 0) + int(usage.get("event_draws", 0) or 0) + int(usage.get("teams", 0) or 0) + int(usage.get("games", 0) or 0)


def _event_identity_key(event: dict[str, Any]) -> tuple[str, ...]:
    return (
        str(event.get("event_family_label") or "").strip().lower(),
        str(event.get("division_name") or event.get("label") or "").strip().lower(),
        str(event.get("event_type") or "").strip().upper(),
        str(event.get("gender_restriction") or "").strip().upper(),
        str(event.get("skill_label") or "").strip().lower(),
        str(event.get("age_label") or "").strip().lower(),
    )


DAY_CONFIGURATION_WRITE_FIELDS = {
    "id",
    "tournament_id",
    "sort_order",
    "label",
    "event_date",
    "court_count",
    "court_labels",
    "available_court_ids",
    "court_open_time",
    "court_close_time",
    "court_notes",
    "enabled",
}
EVENT_CONFIGURATION_WRITE_FIELDS = {
    "id",
    "tournament_id",
    "registration_day_id",
    "scheduled_day_ids",
    "sort_order",
    "label",
    "event_type",
    "gender_restriction",
    "skill_label",
    "age_label",
    "partner_required",
    "capacity_teams",
    "public_partner_board",
    "price_usd",
    "event_family_label",
    "division_name",
    "event_format_default",
    "scoring_default",
    "event_format_override",
    "scoring_override",
    "skill_mode",
    "skill_min_rating",
    "skill_max_rating",
    "age_mode",
    "age_rules",
    "eligibility_mode",
    "combined_rating_cap",
    "competition_format",
    "team_roster_size",
    "team_gender_rule",
    "team_tiebreak_mode",
    "team_playoff_format",
    "team_allow_substitutes",
    "waitlist_enabled",
    "partner_board_enabled",
    "status",
    "enabled",
}


def _deterministic_configuration_id(
    *,
    tournament_id: str,
    kind: str,
    index: int,
    row: dict[str, Any],
) -> str:
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), default=str)
    return f"{kind}_{uuid.uuid5(uuid.NAMESPACE_URL, f'jupr:{tournament_id}:{kind}:{index}:{canonical}').hex[:12]}"


def normalize_registration_configuration_payload(
    *,
    tournament_id: str,
    days: list[dict[str, Any]],
    event_options: list[dict[str, Any]],
    published_events: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return deterministic, tournament-scoped rows safe for service-role writes."""

    tournament_id = str(tournament_id)
    raw_days = _json_safe_value(list(days or []))
    raw_events = _json_safe_value(list(event_options or []))
    normalized_days: list[dict[str, Any]] = []
    day_aliases: dict[str, str] = {}
    day_ids: set[str] = set()
    for index, raw in enumerate(raw_days, start=1):
        supplied_tournament_id = str(raw.get("tournament_id") or "").strip()
        if supplied_tournament_id and supplied_tournament_id != tournament_id:
            raise ValueError(f"Invalid day payload at row {index}: tournament_id mismatch.")
        row_id = str(raw.get("id") or "").strip() or _deterministic_configuration_id(
            tournament_id=tournament_id,
            kind="day",
            index=index,
            row=raw,
        )
        if row_id in day_ids:
            raise ValueError(f"Invalid day payload at row {index}: duplicate id '{row_id}'.")
        day_ids.add(row_id)
        day_aliases[f"day_{index}"] = row_id
        clean = {key: raw.get(key) for key in DAY_CONFIGURATION_WRITE_FIELDS if key in raw}
        clean.update(
            {
                "id": row_id,
                "tournament_id": tournament_id,
                "sort_order": raw.get("sort_order") or index,
                "label": str(raw.get("label") or f"Day {index}"),
                "enabled": _coerce_bool(raw.get("enabled", True)),
            }
        )
        event_date = raw.get("event_date") or raw.get("date") or raw.get("start_date")
        if event_date not in (None, ""):
            clean["event_date"] = event_date
        court_labels = raw.get("court_labels") if isinstance(raw.get("court_labels"), list) else []
        available_court_ids = raw.get("available_court_ids") if isinstance(raw.get("available_court_ids"), list) else []
        clean["court_labels"] = _json_safe_value(court_labels)
        clean["available_court_ids"] = _json_safe_value(list(dict.fromkeys(
            str(value or "").strip() for value in available_court_ids if str(value or "").strip()
        )))
        if clean["available_court_ids"]:
            clean["court_count"] = len(clean["available_court_ids"])
        normalized_days.append(clean)

    published_ids_by_identity = {
        _event_identity_key(row): str(row.get("id"))
        for row in (published_events or [])
        if str(row.get("id") or "").strip()
    }
    normalized_events: list[dict[str, Any]] = []
    event_ids: set[str] = set()
    for index, raw in enumerate(raw_events, start=1):
        supplied_tournament_id = str(raw.get("tournament_id") or "").strip()
        if supplied_tournament_id and supplied_tournament_id != tournament_id:
            raise ValueError(f"Invalid event payload at row {index}: tournament_id mismatch.")
        row_id = str(raw.get("id") or "").strip()
        if not row_id:
            row_id = published_ids_by_identity.get(_event_identity_key(raw)) or _deterministic_configuration_id(
                tournament_id=tournament_id,
                kind="event",
                index=index,
                row=raw,
            )
        if row_id in event_ids:
            raise ValueError(f"Invalid event payload at row {index}: duplicate id '{row_id}'.")
        event_ids.add(row_id)
        raw_scheduled = raw.get("scheduled_day_ids")
        scheduled_day_ids = [
            day_aliases.get(str(value or "").strip(), str(value or "").strip())
            for value in (raw_scheduled if isinstance(raw_scheduled, list) else [])
            if str(value or "").strip()
        ]
        registration_day_id = str(raw.get("registration_day_id") or "").strip()
        registration_day_id = day_aliases.get(registration_day_id, registration_day_id)
        if not scheduled_day_ids and registration_day_id:
            scheduled_day_ids = [registration_day_id]
        if not scheduled_day_ids and len(normalized_days) == 1:
            scheduled_day_ids = [str(normalized_days[0]["id"])]
        scheduled_day_ids = list(dict.fromkeys(scheduled_day_ids))
        invalid_scheduled = [day_id for day_id in scheduled_day_ids if day_id not in day_ids]
        if invalid_scheduled:
            raise ValueError(
                f"Invalid event payload at row {index}: scheduled day '{invalid_scheduled[0]}' is not present in day payload."
            )
        registration_day_id = scheduled_day_ids[0] if scheduled_day_ids else registration_day_id
        if registration_day_id not in day_ids:
            raise ValueError(
                f"Invalid event payload at row {index}: registration_day_id '{registration_day_id}' is not present in day payload."
            )
        clean = {key: raw.get(key) for key in EVENT_CONFIGURATION_WRITE_FIELDS if key in raw}
        event_type = str(raw.get("event_type") or "").strip().upper()
        clean.update(
            {
                "id": row_id,
                "tournament_id": tournament_id,
                "registration_day_id": registration_day_id,
                "scheduled_day_ids": scheduled_day_ids,
                "sort_order": raw.get("sort_order") or index,
                "label": str(raw.get("label") or raw.get("division_name") or raw.get("event_family_label") or f"Event {index}"),
                "event_type": event_type,
                "gender_restriction": str(raw.get("gender_restriction") or "ANY").strip().upper(),
                "partner_required": _coerce_bool(raw.get("partner_required", event_type != "SINGLES")),
                "public_partner_board": _coerce_bool(raw.get("public_partner_board", raw.get("partner_board_enabled", True))),
                "waitlist_enabled": _coerce_bool(raw.get("waitlist_enabled", True)),
                "partner_board_enabled": _coerce_bool(raw.get("partner_board_enabled", True)),
                "enabled": _coerce_bool(raw.get("enabled", True)),
                "status": str(raw.get("status") or "draft").strip().lower(),
            }
        )
        if isinstance(clean.get("age_rules"), (dict, list)):
            clean["age_rules"] = json.dumps(clean["age_rules"], sort_keys=True, separators=(",", ":"))
        normalized_events.append(clean)
    return normalized_days, normalized_events


def assert_registration_configuration_row_ownership(
    supabase,
    *,
    tournament_id: str,
    days: list[dict[str, Any]],
    event_options: list[dict[str, Any]],
) -> None:
    """Reject an ID already owned by another tournament before any write."""

    for table_name, rows in (
        ("tournament_registration_days", days),
        ("tournament_event_options", event_options),
    ):
        for row in rows:
            row_id = str(row.get("id") or "").strip()
            existing = _safe_first(
                supabase.table(table_name)
                .select("id,tournament_id")
                .eq("id", row_id)
                .limit(1)
                .execute()
            )
            if existing and str(existing.get("tournament_id") or "") != str(tournament_id):
                raise ValueError(
                    f"Configuration row '{row_id}' belongs to another tournament and cannot be published here."
                )




def _age_rules_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def _normalized_event_age_policy(event: dict[str, Any]) -> dict[str, Any]:
    rules = _age_rules_mapping(event.get("age_rules"))
    mode = str(event.get("age_mode") or rules.get("mode") or "ALL_AGES").strip().upper()
    if mode in {"OPEN", "ALL", "ALL AGES", "ALL_AGES"}:
        mode = "ALL_AGES"
    policy = {
        **rules,
        "mode": mode,
        "label": str(event.get("age_label") or rules.get("label") or rules.get("age_label") or "").strip(),
    }
    return normalize_age_policy(policy)


def _policy_source_label(event: dict[str, Any], division_label: str, *, published: bool) -> str:
    if published:
        return f"{division_label} published division eligibility"
    source = str(event.get("age_policy_source") or "").strip().upper()
    event_name = str(event.get("event_family_label") or event.get("event_family") or "").strip()
    if source == "OVERRIDE":
        return f"{division_label} Division override"
    if source == "INHERIT_EVENT" and event_name:
        return f"{event_name} Event policy"
    return f"{division_label} draft division eligibility"


def _skill_age_rule_review_value(
    event: dict[str, Any],
    *,
    source_label: str,
) -> dict[str, Any]:
    try:
        policy = _normalized_event_age_policy(event)
        age_rules = {
            "mode": policy["mode"],
            "split_age_threshold": policy.get("split_age_threshold"),
            "min_teams_per_age_group": policy.get("min_teams_per_age_group"),
            "team_age_rule": policy.get("team_age_rule"),
            "merge_strategy": policy.get("merge_strategy"),
            "brackets": policy.get("brackets") or [],
        }
        age_label = ""
        if policy["mode"] == "ALL_AGES":
            age_label = "All ages"
        elif policy["mode"] == "FIXED_AGE_BRACKET":
            age_label = str(policy.get("label") or (policy.get("brackets") or [{}])[0].get("label") or "Fixed age bracket")
        elif policy["mode"] == "SPLIT_AGE":
            age_label = str((policy.get("brackets") or [{}])[0].get("label") or "Split-age partners")
        return {
            "event_type": event.get("event_type") or event.get("participant_type") or "GENDER_DOUBLES",
            "gender_restriction": event.get("gender_restriction") or "ANY",
            "skill_label": event.get("skill_label") or "Open",
            "skill_mode": event.get("skill_mode") or "OPEN",
            "skill_min_rating": event.get("skill_min_rating"),
            "skill_max_rating": event.get("skill_max_rating"),
            "eligibility_mode": event.get("eligibility_mode") or "STANDARD",
            "skill_ceiling_exclusive": skill_ceiling_exclusive(event),
            "combined_rating_cap": event.get("combined_rating_cap"),
            "age_label": age_label,
            "age_mode": policy["mode"],
            "age_rules": age_rules,
            "policy_source": source_label,
        }
    except ValueError as exc:
        return {
            "event_type": event.get("event_type") or event.get("participant_type") or "GENDER_DOUBLES",
            "gender_restriction": event.get("gender_restriction") or "ANY",
            "skill_label": event.get("skill_label") or "Open",
            "skill_mode": event.get("skill_mode") or "OPEN",
            "skill_min_rating": event.get("skill_min_rating"),
            "skill_max_rating": event.get("skill_max_rating"),
            "eligibility_mode": event.get("eligibility_mode") or "STANDARD",
            "skill_ceiling_exclusive": skill_ceiling_exclusive(event),
            "combined_rating_cap": event.get("combined_rating_cap"),
            "age_label": event.get("age_label") or "Not set",
            "age_mode": event.get("age_mode") or "Not set",
            "age_rules": _age_rules_mapping(event.get("age_rules")),
            "policy_source": source_label,
            "assignment_issue": str(exc),
        }


def _optional_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _team_event(event: dict[str, Any]) -> bool:
    event_type = str(event.get("event_type") or event.get("participant_type") or "").strip().upper()
    if event_type == "SINGLES":
        return False
    if event_type in {"GENDER_DOUBLES", "MIXED_DOUBLES", "DOUBLES", "MIXED"}:
        return True
    try:
        return int(event.get("team_roster_size") or 1) > 1
    except (TypeError, ValueError):
        return bool(event.get("partner_required"))


def _selection_partner_mode(selection: dict[str, Any]) -> str:
    mode = str(selection.get("partner_mode") or "").strip().upper()
    if mode in {"HAS_PARTNER", "NEEDS_PARTNER", "NONE"}:
        return mode
    if any(selection.get(key) not in (None, "") for key in ("partner_name", "partner_email", "partner_skill", "partner_age", "partner_gender")):
        return "HAS_PARTNER"
    return "NONE"


def _selection_partner_record(
    selection: dict[str, Any],
    partner_registration: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    mode = _selection_partner_mode(selection)
    if mode != "HAS_PARTNER":
        return None
    partner_registration = partner_registration or {}
    doubles_skill = _optional_float(partner_registration.get("doubles_skill"))
    singles_skill = _optional_float(partner_registration.get("singles_skill"))
    submitted_skill = _optional_float(selection.get("partner_skill"))
    return {
        "doubles_skill": doubles_skill if doubles_skill is not None else submitted_skill,
        "singles_skill": singles_skill,
        "age": _optional_float(partner_registration.get("age"))
        if partner_registration.get("age") not in (None, "")
        else _optional_float(selection.get("partner_age")),
        "gender": partner_registration.get("gender") or selection.get("partner_gender"),
        "email": partner_registration.get("email") or selection.get("partner_email"),
    }


def _selection_with_resolved_partner(
    selection: dict[str, Any],
    partner_registration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolved = dict(selection)
    partner = _selection_partner_record(selection, partner_registration)
    if not partner:
        return resolved
    if resolved.get("partner_skill") in (None, ""):
        resolved["partner_skill"] = partner.get("doubles_skill")
    if resolved.get("partner_age") in (None, ""):
        resolved["partner_age"] = partner.get("age")
    if resolved.get("partner_gender") in (None, ""):
        resolved["partner_gender"] = partner.get("gender")
    return resolved


def linked_partner_registration_lookup(
    partner_links: list[dict[str, Any]],
    registrations_by_id: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Map each selection in an active canonical pair to its partner registration."""

    lookup: dict[str, dict[str, Any]] = {}
    for link in partner_links:
        if str(link.get("status") or "").strip().upper() not in {
            "CONFIRMED",
            "ADMIN_CONFIRMED",
        }:
            continue
        pairs = (
            (link.get("selection1_id"), link.get("registration2_id")),
            (link.get("selection2_id"), link.get("registration1_id")),
        )
        for selection_value, partner_registration_value in pairs:
            selection_id = str(selection_value or "").strip()
            partner_registration_id = str(partner_registration_value or "").strip()
            partner_registration = registrations_by_id.get(partner_registration_id)
            if selection_id and partner_registration:
                lookup[selection_id] = partner_registration
    return lookup


def _participant_eligibility_review(event: dict[str, Any], selection: dict[str, Any]) -> dict[str, Any]:
    team_event = _team_event(event)
    partner_mode = _selection_partner_mode(selection)
    has_partner_data = any(
        selection.get(key) not in (None, "")
        for key in ("partner_name", "partner_email", "partner_skill", "partner_age", "partner_gender")
    )
    if not team_event:
        if partner_mode == "HAS_PARTNER" or has_partner_data:
            return {
                "status": "INELIGIBLE",
                "issue_type": "PARTICIPANT_FORMAT",
                "issue": "This registration includes a partner but the proposed Division is Singles.",
            }
        return {"status": "ELIGIBLE", "issue_type": None, "issue": None}
    if partner_mode in {"HAS_PARTNER", "NEEDS_PARTNER"}:
        return {
            "status": "ELIGIBLE",
            "issue_type": None,
            "issue": None,
            "pending_partner": partner_mode == "NEEDS_PARTNER",
        }
    return {
        "status": "MISSING_DATA",
        "issue_type": "MISSING_PARTNER_DATA",
        "issue": "Choose a partner or mark this registration as needing a partner for the proposed team Division.",
        "missing_fields": ["partner status"],
    }


def _gender_eligibility_review(
    event: dict[str, Any],
    registration: dict[str, Any],
    selection: dict[str, Any],
    partner: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return evaluate_selection_gender_eligibility(
        event=event,
        selection=selection,
        player=registration,
        partner=partner,
        allow_missing_partner_for_preview=True,
    )


def _combined_eligibility_status(results: list[dict[str, Any]]) -> tuple[str, list[str], list[str]]:
    hard_issues = [str(row.get("issue") or "") for row in results if row.get("status") == "INELIGIBLE" and row.get("issue")]
    missing_issues = [str(row.get("issue") or "") for row in results if row.get("status") == "MISSING_DATA" and row.get("issue")]
    if hard_issues:
        return "INELIGIBLE", hard_issues, missing_issues
    if missing_issues:
        return "MISSING_DATA", hard_issues, missing_issues
    return "ELIGIBLE", hard_issues, missing_issues


def _registration_skill_age_review_value(
    event: dict[str, Any],
    registration: dict[str, Any],
    selection: dict[str, Any],
    *,
    source_label: str,
    partner_registration: dict[str, Any] | None = None,
    canonical_partner: bool = False,
) -> dict[str, Any]:
    base = _skill_age_rule_review_value(event, source_label=source_label)
    resolved_selection = _selection_with_resolved_partner(selection, partner_registration)
    if canonical_partner:
        resolved_selection["partner_mode"] = "HAS_PARTNER"
        for key in ("partner_skill", "partner_age", "partner_gender"):
            resolved_selection[key] = None
        resolved_selection = _selection_with_resolved_partner(
            resolved_selection,
            partner_registration,
        )
    partner = _selection_partner_record(resolved_selection, partner_registration)
    skill_review = evaluate_selection_skill_eligibility(
        event=event,
        selection=resolved_selection,
        player=registration,
        partner=partner,
        allow_missing_partner_for_preview=True,
    )
    participant_review = _participant_eligibility_review(event, resolved_selection)
    gender_review = _gender_eligibility_review(event, registration, resolved_selection, partner)

    try:
        age_review = evaluate_age_eligibility(
            policy=_normalized_event_age_policy(event),
            player_age=_optional_float(registration.get("age")),
            partner_age=_optional_float(resolved_selection.get("partner_age")),
            participant_type=str(event.get("event_type") or event.get("participant_type") or "GENDER_DOUBLES"),
            allow_missing_partner_for_preview=(
                _selection_partner_mode(resolved_selection) == "NEEDS_PARTNER"
            ),
        )
    except ValueError as exc:
        age_review = {
            "status": "INELIGIBLE",
            "issue_type": "INVALID_AGE_POLICY",
            "issue": str(exc),
            "player_age": _optional_float(registration.get("age")),
            "partner_age": _optional_float(resolved_selection.get("partner_age")),
            "effective_age": None,
            "eligible_age_groups": [],
            "preferred_age_group": None,
        }

    preferred_age_group = str(age_review.get("preferred_age_group") or "").strip()
    if age_review.get("status") == "MISSING_DATA":
        age_label = "Needs age information"
    elif age_review.get("status") == "INELIGIBLE":
        age_label = "Not eligible"
    else:
        age_label = preferred_age_group or str(base.get("age_label") or "All ages")
    base.update(
        {
            "age_label": age_label,
            "preferred_age_group": preferred_age_group or None,
            "eligible_age_groups": age_review.get("eligible_age_groups") or [],
            "player_age": age_review.get("player_age", registration.get("age")),
            "partner_age": age_review.get("partner_age", resolved_selection.get("partner_age")),
            "effective_age": age_review.get("effective_age"),
            "assignment_issue_type": age_review.get("issue_type"),
            "assignment_issue": age_review.get("issue"),
            "age_placement_provisional": bool(age_review.get("provisional")),
            "recompute_age_when_partner_assigned": bool(
                age_review.get("recompute_when_partner_assigned")
            ),
        }
    )

    status, hard_issues, missing_issues = _combined_eligibility_status(
        [participant_review, gender_review, skill_review, age_review]
    )
    issue_types = [
        str(row.get("issue_type") or "")
        for row in (participant_review, gender_review, skill_review, age_review)
        if row.get("issue_type")
    ]
    base.update(
        {
            "eligibility_status": status,
            "eligibility_issue_types": issue_types,
            "eligibility_issues": [*hard_issues, *missing_issues],
            "data_completion_required": status == "MISSING_DATA",
            "participant_eligibility": participant_review,
            "gender_eligibility": gender_review,
            "skill_eligibility": skill_review,
            "age_eligibility": age_review,
        }
    )
    return base


def _stable_review_fingerprint(value: Any) -> str:
    return json.dumps(_json_safe_value(value), sort_keys=True, separators=(",", ":"), default=str)


def _normalized_age_policy_fingerprint(event: dict[str, Any]) -> str:
    try:
        return _stable_review_fingerprint(_normalized_event_age_policy(event))
    except ValueError:
        return _stable_review_fingerprint(
            {
                "age_mode": event.get("age_mode"),
                "age_label": event.get("age_label"),
                "age_rules": _age_rules_mapping(event.get("age_rules")),
            }
        )


def _skill_policy_fingerprint(event: dict[str, Any]) -> str:
    return _stable_review_fingerprint(canonical_skill_policy(event))


def _participant_policy_fingerprint(event: dict[str, Any]) -> str:
    return _stable_review_fingerprint(
        {
            "team_event": _team_event(event),
            "team_roster_size": int(event.get("team_roster_size") or (2 if _team_event(event) else 1)),
        }
    )


def _gender_policy_fingerprint(event: dict[str, Any]) -> str:
    return canonical_gender_restriction(event)


def analyze_registration_publish_impact(
    supabase,
    *,
    tournament_id: str,
    days: list[dict[str, Any]],
    event_options: list[dict[str, Any]],
    event_families: list[dict[str, Any]] | None = None,
    builder_event_options: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    tournament_id = str(tournament_id)
    published_days = list_registration_days(supabase, tournament_id)
    published_events = list_event_options(supabase, tournament_id)
    days, event_options = normalize_registration_configuration_payload(
        tournament_id=tournament_id,
        days=days,
        event_options=event_options,
        published_events=published_events,
    )
    assert_registration_configuration_row_ownership(
        supabase,
        tournament_id=tournament_id,
        days=days,
        event_options=event_options,
    )
    usage_by_event = list_registration_usage_by_event_option(supabase, tournament_id)
    usage_by_day = list_registration_usage_by_day(supabase, tournament_id)
    registration_rows = list_registrations(supabase, tournament_id)
    registrations_by_id = {
        str(row.get("id") or ""): row
        for row in registration_rows
        if str(row.get("id") or "").strip()
    }
    registrations_by_email = {
        _normalize_email(row.get("email")): row
        for row in registration_rows
        if _normalize_email(row.get("email"))
    }
    linked_partner_by_selection_id = linked_partner_registration_lookup(
        list_partner_team_links(supabase, tournament_id),
        registrations_by_id,
    )
    selections_by_event: dict[str, list[dict[str, Any]]] = {}
    for selection in list_registration_selections(supabase, tournament_id):
        event_option_id = str(selection.get("event_option_id") or "").strip()
        if event_option_id:
            selections_by_event.setdefault(event_option_id, []).append(selection)

    published_days_by_id = {str(row.get("id")): row for row in published_days if str(row.get("id") or "").strip()}
    published_events_by_id = {str(row.get("id")): row for row in published_events if str(row.get("id") or "").strip()}
    builder_events_by_id = {
        str(row.get("id") or "").strip(): dict(row)
        for row in (builder_event_options or [])
        if isinstance(row, dict) and str(row.get("id") or "").strip()
    }
    event_families_by_name = {
        str(row.get("event_family") or row.get("event_family_label") or row.get("label") or "").strip().lower(): dict(row)
        for row in (event_families or [])
        if isinstance(row, dict) and str(row.get("event_family") or row.get("event_family_label") or row.get("label") or "").strip()
    }

    draft_days = list(days)
    draft_day_ids = {str(row.get("id")) for row in draft_days}
    draft_events = list(event_options)
    draft_event_ids = {str(row.get("id")) for row in draft_events}

    creates: list[str] = []
    updates: list[str] = []
    soft_closes: list[str] = []
    deletes: list[str] = []
    warnings: list[str] = []
    blocked: list[str] = []
    blocked_details: list[dict[str, Any]] = []
    communication_impacts: list[str] = []
    communication_impact_details: list[dict[str, Any]] = []

    def affected_registrations_for_event(
        event_id: str,
        *,
        current_value: Any,
        proposed_value: Any,
        field: str = "",
        current_event: dict[str, Any] | None = None,
        proposed_event: dict[str, Any] | None = None,
        current_source: str = "",
        proposed_source: str = "",
        selection_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        affected: list[dict[str, Any]] = []
        for selection in selections_by_event.get(str(event_id), []):
            selection_id = str(selection.get("id") or "").strip()
            if selection_ids is not None and selection_id not in selection_ids:
                continue
            registration_id = str(selection.get("registration_id") or "").strip()
            registration = registrations_by_id.get(registration_id, {})
            display_name = str(registration.get("display_name") or "").strip()
            if not display_name:
                display_name = " ".join(
                    part
                    for part in (
                        str(registration.get("first_name") or "").strip(),
                        str(registration.get("last_name") or "").strip(),
                    )
                    if part
                )
            partner_registration = linked_partner_by_selection_id.get(selection_id)
            canonical_partner = partner_registration is not None
            if partner_registration is None:
                partner_registration = registrations_by_email.get(
                    _normalize_email(selection.get("partner_email"))
                )
            registration_current_value = current_value
            registration_proposed_value = proposed_value
            if field in {"skill_age_rules", "gender_restriction", "event_type"} and current_event is not None and proposed_event is not None:
                registration_current_value = _registration_skill_age_review_value(
                    current_event,
                    registration,
                    selection,
                    source_label=current_source,
                    partner_registration=partner_registration,
                    canonical_partner=canonical_partner,
                )
                registration_proposed_value = _registration_skill_age_review_value(
                    proposed_event,
                    registration,
                    selection,
                    source_label=proposed_source,
                    partner_registration=partner_registration,
                    canonical_partner=canonical_partner,
                )
            affected.append(
                {
                    "registration_id": registration_id,
                    "selection_id": str(selection.get("id") or "").strip() or None,
                    "display_name": display_name
                    or str(registration.get("email") or "").strip()
                    or registration_id,
                    "email": str(registration.get("email") or "").strip() or None,
                    "registration_status": str(
                        registration.get("status")
                        or registration.get("registration_status")
                        or ""
                    ).strip()
                    or None,
                    "current_value": registration_current_value,
                    "proposed_value": registration_proposed_value,
                    "current_source": current_source or None,
                    "proposed_source": proposed_source or None,
                }
            )
        return affected

    def block_event(
        message: str,
        *,
        event_id: str,
        label: str,
        field: str,
        current_value: Any,
        proposed_value: Any,
        usage: dict[str, int],
        current_event: dict[str, Any] | None = None,
        proposed_event: dict[str, Any] | None = None,
        current_source: str = "",
        proposed_source: str = "",
        selection_ids: set[str] | None = None,
    ) -> None:
        block_id = f"division:{event_id}:{field}"
        affected_registrations = affected_registrations_for_event(
            event_id,
            current_value=current_value,
            proposed_value=proposed_value,
            field=field,
            current_event=current_event,
            proposed_event=proposed_event,
            current_source=current_source,
            proposed_source=proposed_source,
            selection_ids=selection_ids,
        )
        operational_usage = {
            key: int(usage.get(key, 0) or 0)
            for key in ("event_draws", "teams", "games")
        }
        forceable = bool(affected_registrations) and not any(operational_usage.values())
        resolution_options = ["KEEP_PUBLISHED_VALUE", "EDIT_DRAFT"]
        if forceable:
            resolution_options.append("FORCE_CHANGE_WITH_RESOLUTION")
        blocked.append(message)
        blocked_details.append(
            {
                "block_id": block_id,
                "message": message,
                "entity_type": "division",
                "entity_id": event_id,
                "entity_label": label,
                "field": field,
                "current_value": current_value,
                "proposed_value": proposed_value,
                "current_source": current_source or None,
                "proposed_source": proposed_source or None,
                "step": "divisions",
                "resolution_options": resolution_options,
                "forceable": forceable,
                "force_block_reason": None if forceable else (
                    "Force change is unavailable after draws, teams, or games exist."
                    if any(operational_usage.values())
                    else "No affected registration rows are available for a guarded force-change queue."
                ),
                "usage": {
                    "registrations": int(usage.get("registrations", 0) or 0),
                    **operational_usage,
                },
                "affected_registrations": affected_registrations,
            }
        )

    def communication_event(
        message: str,
        *,
        event_id: str,
        label: str,
        field: str,
        current_value: Any,
        proposed_value: Any,
        usage: dict[str, int],
        impact_type: str = "SCHEDULE_COMMUNICATION",
        current_event: dict[str, Any] | None = None,
        proposed_event: dict[str, Any] | None = None,
        current_source: str = "Published division schedule",
        proposed_source: str = "Draft division schedule",
        selection_ids: set[str] | None = None,
        data_completion_selection_ids: set[str] | None = None,
    ) -> None:
        impact_id = f"division:{event_id}:{field}:communication"
        affected_registrations = affected_registrations_for_event(
            event_id,
            current_value=current_value,
            proposed_value=proposed_value,
            field=field,
            current_event=current_event,
            proposed_event=proposed_event,
            current_source=current_source,
            proposed_source=proposed_source,
            selection_ids=selection_ids,
        )
        data_completion_registrations = affected_registrations_for_event(
            event_id,
            current_value=current_value,
            proposed_value=proposed_value,
            field=field,
            current_event=current_event,
            proposed_event=proposed_event,
            current_source=current_source,
            proposed_source=proposed_source,
            selection_ids=data_completion_selection_ids or set(),
        ) if data_completion_selection_ids else []
        # Former entrants do not need notices or data-completion actions for
        # changes to events they have cancelled.
        affected_registrations = [
            row for row in affected_registrations
            if str(row.get("registration_status") or "").strip().lower() != "cancelled"
        ]
        data_completion_registrations = [
            row for row in data_completion_registrations
            if str(row.get("registration_status") or "").strip().lower() != "cancelled"
        ]
        if not affected_registrations:
            return
        communication_impacts.append(message)
        communication_impact_details.append(
            {
                "impact_id": impact_id,
                "impact_type": impact_type,
                "message": message,
                "entity_type": "division",
                "entity_id": event_id,
                "entity_label": label,
                "field": field,
                "current_value": current_value,
                "proposed_value": proposed_value,
                "current_source": current_source,
                "proposed_source": proposed_source,
                "step": "divisions",
                "resolution_options": [
                    "KEEP_PUBLISHED_VALUE",
                    "NOTIFY_AFFECTED",
                    "ACKNOWLEDGE_NO_NOTICE",
                ],
                "requires_acknowledgement": bool(affected_registrations),
                "requires_data_completion": bool(data_completion_registrations),
                "data_completion_registrations": data_completion_registrations,
                "usage": {
                    "registrations": int(usage.get("registrations", 0) or 0),
                    "event_draws": int(usage.get("event_draws", 0) or 0),
                    "teams": int(usage.get("teams", 0) or 0),
                    "games": int(usage.get("games", 0) or 0),
                },
                "affected_registrations": affected_registrations,
            }
        )

    for day in draft_days:
        day_id = str(day.get("id"))
        existing = published_days_by_id.get(day_id)
        if existing is None:
            creates.append(f"Day '{day.get('label') or day_id}' will be created.")
            continue
        updates.append(f"Day '{existing.get('label') or day_id}' will be updated.")
        usage = usage_by_day.get(day_id, {})
        if _entity_usage_total(usage) and str(existing.get("label") or "") != str(day.get("label") or ""):
            warnings.append(f"Populated day '{existing.get('label') or day_id}' is being relabeled.")

    for event in draft_events:
        event_id = str(event.get("id"))
        existing = published_events_by_id.get(event_id)
        label = str(event.get("division_name") or event.get("label") or event_id)
        builder_event = dict(builder_events_by_id.get(event_id) or {})
        family_name = str(
            builder_event.get("event_family_label")
            or builder_event.get("event_family")
            or event.get("event_family_label")
            or ""
        ).strip()
        family_defaults = dict(event_families_by_name.get(family_name.lower()) or {})
        proposed_event_for_review = {
            **event,
            **builder_event,
            "event_family_label": family_name or event.get("event_family_label"),
        }
        if str(builder_event.get("age_policy_source") or "").strip().upper() != "OVERRIDE" and family_defaults:
            proposed_event_for_review["age_policy_source"] = "INHERIT_EVENT"
        current_source = _policy_source_label(existing or {}, label, published=True)
        proposed_source = _policy_source_label(proposed_event_for_review, label, published=False)
        if existing is None:
            creates.append(f"Division '{label}' will be created.")
            continue
        updates.append(f"Division '{str(existing.get('division_name') or existing.get('label') or event_id)}' will be updated.")
        usage = usage_by_event.get(event_id, {})
        occupied = int(usage.get("registrations", 0) or 0)
        has_usage = _entity_usage_total(usage) > 0

        existing_day_id = str(existing.get("registration_day_id") or "")
        draft_day_id = str(event.get("registration_day_id") or "")

        def normalized_schedule(row: dict[str, Any], primary_day_id: str) -> list[str]:
            raw = row.get("scheduled_day_ids")
            values = list(raw) if isinstance(raw, list) else []
            schedule: list[str] = []
            for value in ([primary_day_id] if primary_day_id else []) + values:
                day_id = str(value or "").strip()
                if day_id and day_id not in schedule:
                    schedule.append(day_id)
            return schedule

        existing_schedule = normalized_schedule(existing, existing_day_id)
        draft_schedule = normalized_schedule(event, draft_day_id)
        schedule_changed = existing_schedule != draft_schedule
        if has_usage and schedule_changed:
            operational_usage = any(int(usage.get(key, 0) or 0) for key in ("event_draws", "teams", "games"))
            invalid_selection_ids = {
                str(selection.get("id") or "").strip()
                for selection in selections_by_event.get(event_id, [])
                if str(selection.get("id") or "").strip()
                and str(selection.get("registration_day_id") or "").strip() not in draft_schedule
            }
            if operational_usage:
                block_event(
                    f"Cannot change the schedule for populated division '{label}' after draws, teams, or games exist.",
                    event_id=event_id,
                    label=label,
                    field="scheduled_day_ids",
                    current_value=existing_schedule,
                    proposed_value=draft_schedule,
                    usage=usage,
                    current_source="Published division schedule",
                    proposed_source="Draft division schedule",
                )
            elif invalid_selection_ids:
                block_event(
                    f"Cannot remove a tournament day selected by existing registrations in division '{label}' without resolving those registrations.",
                    event_id=event_id,
                    label=label,
                    field="scheduled_day_ids",
                    current_value=existing_schedule,
                    proposed_value=draft_schedule,
                    usage=usage,
                    current_source="Published division schedule",
                    proposed_source="Draft division schedule",
                    selection_ids=invalid_selection_ids,
                )
            elif occupied:
                communication_event(
                    f"Schedule for populated division '{label}' changes, but its registrations remain valid. Acknowledge the communication impact before publishing.",
                    event_id=event_id,
                    label=label,
                    field="scheduled_day_ids",
                    current_value=existing_schedule,
                    proposed_value=draft_schedule,
                    usage=usage,
                )
        participant_policy_changed = _participant_policy_fingerprint(existing) != _participant_policy_fingerprint(event)
        gender_policy_changed = _gender_policy_fingerprint(existing) != _gender_policy_fingerprint(event)
        skill_policy_changed = _skill_policy_fingerprint(existing) != _skill_policy_fingerprint(event)
        age_policy_changed = _normalized_age_policy_fingerprint(existing) != _normalized_age_policy_fingerprint(
            proposed_event_for_review
        )

        if has_usage and (participant_policy_changed or gender_policy_changed or skill_policy_changed or age_policy_changed):
            # Cancellation preserves selection history and structural usage, but
            # the former entrant no longer needs to satisfy new eligibility rules.
            event_selections = [
                selection
                for selection in selections_by_event.get(event_id, [])
                if str(
                    registrations_by_id.get(str(selection.get("registration_id") or ""), {}).get("status")
                    or ""
                ).strip().lower() != "cancelled"
            ]
            all_selection_ids = {
                str(row.get("id") or "").strip()
                for row in event_selections
                if str(row.get("id") or "").strip()
            }
            proposed_review_by_selection: dict[str, dict[str, Any]] = {}
            for selection in event_selections:
                selection_id = str(selection.get("id") or "").strip()
                registration_id = str(selection.get("registration_id") or "").strip()
                registration = registrations_by_id.get(registration_id, {})
                partner_registration = linked_partner_by_selection_id.get(selection_id)
                canonical_partner = partner_registration is not None
                if partner_registration is None:
                    partner_registration = registrations_by_email.get(
                        _normalize_email(selection.get("partner_email"))
                    )
                if selection_id:
                    proposed_review_by_selection[selection_id] = _registration_skill_age_review_value(
                        proposed_event_for_review,
                        registration,
                        selection,
                        source_label=proposed_source,
                        partner_registration=partner_registration,
                        canonical_partner=canonical_partner,
                    )

            def component_selection_ids(component: str) -> tuple[set[str], set[str], set[str]]:
                invalid: set[str] = set()
                missing: set[str] = set()
                valid: set[str] = set()
                for selection_id, review in proposed_review_by_selection.items():
                    component_review = review.get(component) if isinstance(review.get(component), dict) else {}
                    status = str(component_review.get("status") or "ELIGIBLE").upper()
                    if status == "INELIGIBLE":
                        invalid.add(selection_id)
                    elif status == "MISSING_DATA":
                        missing.add(selection_id)
                    else:
                        valid.add(selection_id)
                return invalid, missing, valid

            operational_usage = any(
                int(usage.get(key, 0) or 0)
                for key in ("event_draws", "teams", "games")
            )

            if participant_policy_changed:
                invalid_ids, missing_ids, valid_ids = component_selection_ids("participant_eligibility")
                if invalid_ids:
                    block_event(
                        f"The proposed participant format makes {len(invalid_ids)} existing registration"
                        f"{'s' if len(invalid_ids) != 1 else ''} in division '{label}' incompatible.",
                        event_id=event_id,
                        label=label,
                        field="event_type",
                        current_value=existing.get("event_type"),
                        proposed_value=event.get("event_type"),
                        usage=usage,
                        current_event=existing,
                        proposed_event=proposed_event_for_review,
                        current_source=current_source,
                        proposed_source=proposed_source,
                        selection_ids=invalid_ids,
                    )
                if missing_ids:
                    communication_event(
                        f"Participant format for populated division '{label}' changes. Existing registrations remain potentially valid, but {len(missing_ids)} registration"
                        f"{'s need' if len(missing_ids) != 1 else ' needs'} partner-status information before eligibility can be confirmed.",
                        event_id=event_id,
                        label=label,
                        field="event_type",
                        current_value=existing.get("event_type"),
                        proposed_value=event.get("event_type"),
                        usage=usage,
                        impact_type="ELIGIBILITY_COMMUNICATION",
                        current_event=existing,
                        proposed_event=proposed_event_for_review,
                        current_source=current_source,
                        proposed_source=proposed_source,
                        selection_ids=valid_ids | missing_ids,
                        data_completion_selection_ids=missing_ids,
                    )
                elif valid_ids and not invalid_ids:
                    warnings.append(
                        f"Participant format for populated division '{label}' changes, but all existing registrations remain compatible."
                    )

            if gender_policy_changed:
                invalid_ids, missing_ids, valid_ids = component_selection_ids("gender_eligibility")
                if invalid_ids:
                    block_event(
                        f"The proposed gender restriction makes {len(invalid_ids)} existing registration"
                        f"{'s' if len(invalid_ids) != 1 else ''} in division '{label}' ineligible.",
                        event_id=event_id,
                        label=label,
                        field="gender_restriction",
                        current_value=existing.get("gender_restriction"),
                        proposed_value=event.get("gender_restriction"),
                        usage=usage,
                        current_event=existing,
                        proposed_event=proposed_event_for_review,
                        current_source=current_source,
                        proposed_source=proposed_source,
                        selection_ids=invalid_ids,
                    )
                if missing_ids:
                    communication_event(
                        f"Gender restriction for populated division '{label}' changes. Existing registrations remain potentially valid, but {len(missing_ids)} registration"
                        f"{'s need' if len(missing_ids) != 1 else ' needs'} gender information before eligibility can be confirmed.",
                        event_id=event_id,
                        label=label,
                        field="gender_restriction",
                        current_value=existing.get("gender_restriction"),
                        proposed_value=event.get("gender_restriction"),
                        usage=usage,
                        impact_type="ELIGIBILITY_COMMUNICATION",
                        current_event=existing,
                        proposed_event=proposed_event_for_review,
                        current_source=current_source,
                        proposed_source=proposed_source,
                        selection_ids=valid_ids | missing_ids,
                        data_completion_selection_ids=missing_ids,
                    )
                elif valid_ids and not invalid_ids:
                    warnings.append(
                        f"Gender restriction for populated division '{label}' changes, but every existing registration remains eligible."
                    )

            if skill_policy_changed or age_policy_changed:
                current_rule_value = _skill_age_rule_review_value(existing, source_label=current_source)
                proposed_rule_value = _skill_age_rule_review_value(
                    proposed_event_for_review,
                    source_label=proposed_source,
                )
                invalid_ids: set[str] = set()
                missing_ids: set[str] = set()
                valid_ids: set[str] = set()
                for selection_id, review in proposed_review_by_selection.items():
                    component_rows: list[dict[str, Any]] = []
                    if skill_policy_changed:
                        component_rows.append(review.get("skill_eligibility") if isinstance(review.get("skill_eligibility"), dict) else {})
                    if age_policy_changed:
                        component_rows.append(review.get("age_eligibility") if isinstance(review.get("age_eligibility"), dict) else {})
                    statuses = {str(row.get("status") or "ELIGIBLE").upper() for row in component_rows}
                    if "INELIGIBLE" in statuses:
                        invalid_ids.add(selection_id)
                    elif "MISSING_DATA" in statuses:
                        missing_ids.add(selection_id)
                    else:
                        valid_ids.add(selection_id)

                if operational_usage and age_policy_changed:
                    block_event(
                        f"Cannot reorganize age groups for populated division '{label}' after draws, teams, or games exist without rebuilding those operational records.",
                        event_id=event_id,
                        label=label,
                        field="skill_age_rules",
                        current_value=current_rule_value,
                        proposed_value=proposed_rule_value,
                        usage=usage,
                        current_event=existing,
                        proposed_event=proposed_event_for_review,
                        current_source=current_source,
                        proposed_source=proposed_source,
                    )
                else:
                    if invalid_ids:
                        changed_label = "skill or age eligibility" if skill_policy_changed and age_policy_changed else (
                            "skill ceiling" if skill_policy_changed else "minimum-age eligibility"
                        )
                        block_event(
                            f"The proposed {changed_label} makes {len(invalid_ids)} existing registration"
                            f"{'s' if len(invalid_ids) != 1 else ''} in division '{label}' ineligible.",
                            event_id=event_id,
                            label=label,
                            field="skill_age_rules",
                            current_value=current_rule_value,
                            proposed_value=proposed_rule_value,
                            usage=usage,
                            current_event=existing,
                            proposed_event=proposed_event_for_review,
                            current_source=current_source,
                            proposed_source=proposed_source,
                            selection_ids=invalid_ids,
                        )

                    preserving_ids = all_selection_ids.difference(invalid_ids)
                    if age_policy_changed and preserving_ids:
                        missing_count = len(missing_ids)
                        pending_partner_count = sum(
                            1
                            for selection_id in preserving_ids
                            if bool(
                                (
                                    proposed_review_by_selection.get(selection_id, {}).get(
                                        "age_eligibility"
                                    )
                                    or {}
                                ).get("provisional")
                            )
                        )
                        data_message = (
                            f" Complete eligibility information for {missing_count} registration"
                            f"{'s' if missing_count != 1 else ''} before final preferred age-group placement."
                            if missing_count
                            else ""
                        )
                        placement_message = (
                            f" {pending_partner_count} partner-pending registration"
                            f"{'s use' if pending_partner_count != 1 else ' uses'} the known player age for provisional placement when possible and will be recalculated when a partner is assigned."
                            if pending_partner_count
                            else " Older players may play in younger groups; each team is assigned to its oldest eligible preferred group."
                        )
                        communication_event(
                            f"Age grouping for populated division '{label}' changes, but no known registration is ineligible under the proposed age policy."
                            f"{placement_message}{data_message}",
                            event_id=event_id,
                            label=label,
                            field="skill_age_rules",
                            current_value=current_rule_value,
                            proposed_value=proposed_rule_value,
                            usage=usage,
                            impact_type="AGE_GROUPING_COMMUNICATION",
                            current_event=existing,
                            proposed_event=proposed_event_for_review,
                            current_source=current_source,
                            proposed_source=proposed_source,
                            selection_ids=preserving_ids,
                            data_completion_selection_ids=missing_ids,
                        )
                    elif skill_policy_changed and missing_ids:
                        communication_event(
                            f"Skill ceiling for populated division '{label}' changes. No known rating is outside the proposed ceiling, but {len(missing_ids)} registration"
                            f"{'s need' if len(missing_ids) != 1 else ' needs'} rating information before eligibility can be confirmed.",
                            event_id=event_id,
                            label=label,
                            field="skill_age_rules",
                            current_value=current_rule_value,
                            proposed_value=proposed_rule_value,
                            usage=usage,
                            impact_type="ELIGIBILITY_COMMUNICATION",
                            current_event=existing,
                            proposed_event=proposed_event_for_review,
                            current_source=current_source,
                            proposed_source=proposed_source,
                            selection_ids=valid_ids | missing_ids,
                            data_completion_selection_ids=missing_ids,
                        )
                    elif skill_policy_changed and valid_ids and not invalid_ids:
                        warnings.append(
                            f"Skill ceiling for populated division '{label}' changes, but every existing registration remains eligible. Lower-rated players may continue to play up."
                        )

        existing_capacity = existing.get("capacity_teams")
        next_capacity = event.get("capacity_teams")
        try:
            if existing_capacity is not None and next_capacity is not None:
                old_cap = int(existing_capacity)
                new_cap = int(next_capacity)
                if new_cap < old_cap:
                    if new_cap < occupied:
                        block_event(
                            f"Cannot reduce capacity for '{label}' below occupied teams ({occupied}).",
                            event_id=event_id,
                            label=label,
                            field="capacity_teams",
                            current_value=old_cap,
                            proposed_value=new_cap,
                            usage=usage,
                        )
                    else:
                        warnings.append(f"Capacity for '{label}' is being reduced from {old_cap} to {new_cap} with {occupied} occupied.")
        except Exception:
            pass

        if has_usage and str(existing.get("division_name") or existing.get("label") or "") != label:
            warnings.append(f"Populated division '{existing.get('division_name') or existing.get('label') or event_id}' is being relabeled.")

        if str(existing.get("enabled", True)).lower() in {"true", "1"} and not _coerce_bool(event.get("enabled", True)):
            warnings.append(f"Division '{label}' will be hidden from future registration.")

    for existing_event in published_events:
        event_id = str(existing_event.get("id") or "")
        if not event_id or event_id in draft_event_ids:
            continue
        usage = usage_by_event.get(event_id, {})
        event_label = str(existing_event.get("division_name") or existing_event.get("label") or event_id)
        if _entity_usage_total(usage):
            soft_closes.append(f"Division '{event_label}' is omitted from draft and will be archived/closed (history preserved).")
            warnings.append(f"Division '{event_label}' has usage and cannot be destructively deleted; it will be soft-closed.")
        else:
            deletes.append(f"Division '{event_label}' is empty and will be deleted.")

    for existing_day in published_days:
        day_id = str(existing_day.get("id") or "")
        if not day_id or day_id in draft_day_ids:
            continue
        usage = usage_by_day.get(day_id, {})
        day_label = str(existing_day.get("label") or day_id)
        if _entity_usage_total(usage):
            soft_closes.append(f"Day '{day_label}' is omitted from draft and will be disabled (history preserved).")
            warnings.append(f"Day '{day_label}' has usage and cannot be destructively deleted; it will be soft-closed.")
        else:
            deletes.append(f"Day '{day_label}' is empty and will be deleted.")

    return {
        "summary": {
            "creates": len(creates),
            "updates": len(updates),
            "soft_closes": len(soft_closes),
            "deletes": len(deletes),
            "warnings": len(warnings),
            "blocked": len(blocked),
            "communication_impacts": len(communication_impacts),
        },
        "creates": creates,
        "updates": updates,
        "soft_closes": soft_closes,
        "deletes": deletes,
        "warnings": warnings,
        "blocked": blocked,
        "blocked_details": blocked_details,
        "communication_impacts": communication_impacts,
        "communication_impact_details": communication_impact_details,
        "draft_days": draft_days,
        "draft_event_options": draft_events,
        "published_days": published_days,
        "published_event_options": published_events,
    }


def _legacy_day_aliases(days: list[dict[str, Any]]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for idx, day in enumerate(days, start=1):
        day_id = str(day.get("id") or "").strip()
        if not day_id:
            continue

        aliases[f"day_{idx}"] = day_id

        sort_order = day.get("sort_order")
        try:
            if sort_order not in (None, ""):
                aliases[f"day_{int(sort_order)}"] = day_id
        except Exception:
            pass

    return aliases


def replace_registration_configuration(
    supabase,
    *,
    tournament_id: str,
    days: list[dict[str, Any]],
    event_options: list[dict[str, Any]],
    allow_replace_with_registrations: bool = False,
) -> None:
    days, event_options = normalize_registration_configuration_payload(
        tournament_id=str(tournament_id),
        days=days,
        event_options=event_options,
        published_events=list_event_options(supabase, str(tournament_id)),
    )
    assert_registration_configuration_row_ownership(
        supabase,
        tournament_id=str(tournament_id),
        days=days,
        event_options=event_options,
    )
    assert_registration_schema_contract(
        supabase,
        required_tables=["tournament_registration_settings", "tournament_registration_days", "tournament_event_options"],
    )
    registration_count = count_tournament_registrations(supabase, tournament_id)
    if registration_count and not allow_replace_with_registrations:
        raise ValueError(
            "This tournament already has registrations. Freeze the current registration form or create a new tournament before replacing days and events."
        )

    day_ids: set[str] = set()
    for idx, day in enumerate(days, start=1):
        day_id = str(day.get("id") or "").strip()
        day_tournament_id = str(day.get("tournament_id") or "").strip()
        if not day_id:
            raise ValueError(f"Invalid day payload at row {idx}: missing id.")
        if not day_tournament_id:
            raise ValueError(f"Invalid day payload at row {idx}: missing tournament_id.")
        if day_tournament_id != str(tournament_id):
            raise ValueError(f"Invalid day payload at row {idx}: tournament_id mismatch.")
        day_ids.add(day_id)

    legacy_day_aliases = _legacy_day_aliases(days)

    normalized_event_options: list[dict[str, Any]] = []
    for event in event_options:
        registration_day_id = str(event.get("registration_day_id") or "").strip()
        if registration_day_id not in day_ids and registration_day_id in legacy_day_aliases:
            event = {
                **event,
                "registration_day_id": legacy_day_aliases[registration_day_id],
            }
        normalized_event_options.append(event)

    event_options = normalized_event_options

    for idx, event in enumerate(event_options, start=1):
        event_id = str(event.get("id") or "").strip()
        event_tournament_id = str(event.get("tournament_id") or "").strip()
        registration_day_id = str(event.get("registration_day_id") or "").strip()
        if not event_id:
            raise ValueError(f"Invalid event payload at row {idx}: missing id.")
        if not event_tournament_id:
            raise ValueError(f"Invalid event payload at row {idx}: missing tournament_id.")
        if event_tournament_id != str(tournament_id):
            raise ValueError(f"Invalid event payload at row {idx}: tournament_id mismatch.")
        if not registration_day_id:
            raise ValueError(f"Invalid event payload at row {idx}: missing registration_day_id.")
        if registration_day_id not in day_ids:
            raise ValueError(
                f"Invalid event payload at row {idx}: registration_day_id '{registration_day_id}' is not present in day payload."
            )

    try:
        (
            supabase.table("tournament_event_options")
            .delete()
            .eq("tournament_id", str(tournament_id))
            .execute()
        )
        (
            supabase.table("tournament_registration_days")
            .delete()
            .eq("tournament_id", str(tournament_id))
            .execute()
        )

        _insert_registration_days(supabase, days)
        if event_options:
            (
                supabase.table("tournament_event_options")
                .insert(event_options)
                .execute()
            )
    except Exception as exc:
        raise ValueError(f"Failed to replace registration configuration for tournament {tournament_id}: {exc}") from exc


def publish_registration_configuration(
    supabase,
    *,
    tournament_id: str,
    days: list[dict[str, Any]],
    event_options: list[dict[str, Any]],
    allowed_block_ids: set[str] | None = None,
) -> dict[str, Any]:
    """
    Publish rules summary:
    - If tournament has zero registrations, publish can use full replace for simplicity.
    - If tournament has registrations, publish uses a guarded diff:
      preserve stable IDs, block destructive mutations to populated rows,
      and convert removed populated rows into soft-closed/disabled records.
    - Public registration continues to consume published day/event rows only.
    """
    days, event_options = normalize_registration_configuration_payload(
        tournament_id=str(tournament_id),
        days=days,
        event_options=event_options,
        published_events=list_event_options(supabase, str(tournament_id)),
    )
    assert_registration_configuration_row_ownership(
        supabase,
        tournament_id=str(tournament_id),
        days=days,
        event_options=event_options,
    )
    registration_count = count_tournament_registrations(supabase, tournament_id)
    if registration_count == 0:
        replace_registration_configuration(
            supabase,
            tournament_id=tournament_id,
            days=days,
            event_options=event_options,
            allow_replace_with_registrations=False,
        )
        return {"mode": "replace", "blocked": [], "warnings": []}

    impact = analyze_registration_publish_impact(
        supabase,
        tournament_id=tournament_id,
        days=days,
        event_options=event_options,
    )
    allowed = {str(value).strip() for value in (allowed_block_ids or set()) if str(value).strip()}
    blocked_details = [row for row in impact.get("blocked_details", []) if isinstance(row, dict)]
    details_by_id = {
        str(row.get("block_id") or "").strip(): row
        for row in blocked_details
        if str(row.get("block_id") or "").strip()
    }
    unknown_allowed = sorted(allowed.difference(details_by_id))
    if unknown_allowed:
        raise ValueError(
            "Publish review is stale; forced block IDs are no longer present: "
            + ", ".join(unknown_allowed)
        )
    non_forceable = [
        details_by_id[block_id]
        for block_id in allowed
        if "FORCE_CHANGE_WITH_RESOLUTION" not in list(details_by_id[block_id].get("resolution_options") or [])
    ]
    if non_forceable:
        raise ValueError(
            "Publish blocked because an operational tournament change cannot be forced: "
            + " | ".join(str(row.get("message") or row.get("block_id")) for row in non_forceable)
        )
    allowed_messages = {
        str(details_by_id[block_id].get("message") or "")
        for block_id in allowed
    }
    remaining_details = [
        row for block_id, row in details_by_id.items() if block_id not in allowed
    ]
    remaining_messages = [
        str(message)
        for message in impact.get("blocked", [])
        if str(message) not in allowed_messages
    ]
    if remaining_details or remaining_messages:
        messages = [
            str(row.get("message") or row.get("block_id")) for row in remaining_details
        ] + remaining_messages
        raise ValueError(
            "Publish blocked due to destructive changes: "
            + " | ".join(dict.fromkeys(messages))
        )

    published_days = impact["published_days"]
    published_events = impact["published_event_options"]
    draft_days = impact["draft_days"]
    draft_events = impact["draft_event_options"]
    draft_day_ids = {str(row.get("id")) for row in draft_days}
    draft_event_ids = {str(row.get("id")) for row in draft_events}
    usage_by_day = list_registration_usage_by_day(supabase, tournament_id)
    usage_by_event = list_registration_usage_by_event_option(supabase, tournament_id)

    day_upserts = list(draft_days)
    event_upserts = list(draft_events)
    day_delete_ids: list[str] = []
    event_delete_ids: list[str] = []

    for row in published_events:
        row_id = str(row.get("id") or "")
        if not row_id or row_id in draft_event_ids:
            continue
        if _entity_usage_total(usage_by_event.get(row_id)):
            event_upserts.append(
                {
                    **row,
                    "enabled": False,
                    "status": "closed",
                }
            )
        else:
            event_delete_ids.append(row_id)

    for row in published_days:
        row_id = str(row.get("id") or "")
        if not row_id or row_id in draft_day_ids:
            continue
        if _entity_usage_total(usage_by_day.get(row_id)):
            day_upserts.append(
                {
                    **row,
                    "enabled": False,
                }
            )
        else:
            day_delete_ids.append(row_id)

    published_day_ids = {str(row.get("id") or "") for row in published_days}
    published_event_ids = {str(row.get("id") or "") for row in published_events}
    day_inserts = [row for row in day_upserts if str(row.get("id") or "") not in published_day_ids]
    day_updates = [row for row in day_upserts if str(row.get("id") or "") in published_day_ids]
    event_inserts = [row for row in event_upserts if str(row.get("id") or "") not in published_event_ids]
    event_updates = [row for row in event_upserts if str(row.get("id") or "") in published_event_ids]

    for row in day_updates:
        row_id = str(row.get("id") or "")
        patch = {key: value for key, value in row.items() if key not in {"id", "tournament_id", "created_at"}}
        updated = _safe_data(
            supabase.table("tournament_registration_days")
            .update(patch)
            .eq("tournament_id", str(tournament_id))
            .eq("id", row_id)
            .execute()
        )
        if not updated:
            raise SelectionWriteConflict(f"Tournament day '{row_id}' changed during publish.")
    if day_inserts:
        supabase.table("tournament_registration_days").insert(day_inserts).execute()

    for row in event_updates:
        row_id = str(row.get("id") or "")
        patch = {key: value for key, value in row.items() if key not in {"id", "tournament_id", "created_at"}}
        updated = _safe_data(
            supabase.table("tournament_event_options")
            .update(patch)
            .eq("tournament_id", str(tournament_id))
            .eq("id", row_id)
            .execute()
        )
        if not updated:
            raise SelectionWriteConflict(f"Tournament event '{row_id}' changed during publish.")
    if event_inserts:
        supabase.table("tournament_event_options").insert(event_inserts).execute()
    if event_delete_ids:
        supabase.table("tournament_event_options").delete().eq("tournament_id", str(tournament_id)).in_("id", event_delete_ids).execute()
    if day_delete_ids:
        supabase.table("tournament_registration_days").delete().eq("tournament_id", str(tournament_id)).in_("id", day_delete_ids).execute()

    return {
        "mode": "guarded",
        "blocked": impact["blocked"],
        "forced_block_ids": sorted(allowed),
        "warnings": impact["warnings"],
        "summary": impact["summary"],
    }


def list_registrations(supabase, tournament_id: str) -> list[dict[str, Any]]:
    resp = (
        supabase.table("tournament_registrations")
        .select("*")
        .eq("tournament_id", str(tournament_id))
        .order("submitted_at", desc=True)
        .execute()
    )
    return _safe_data(resp)


def list_registration_admin_rows(supabase, tournament_id: str) -> list[dict[str, Any]]:
    tournament_id = str(tournament_id)
    registrations = list_registrations(supabase, tournament_id)
    selections = list_registration_selections(supabase, tournament_id)
    days = {str(row.get("id")): row for row in list_registration_days(supabase, tournament_id)}
    events = {str(row.get("id")): row for row in list_event_options(supabase, tournament_id)}

    rows: list[dict[str, Any]] = []
    for reg in registrations:
        reg_id = str(reg.get("id") or "")
        reg_selections = [row for row in selections if str(row.get("registration_id")) == reg_id]
        if not reg_selections:
            rows.append(
                {
                    "registration_id": reg_id,
                    "selection_id": None,
                    "registration": reg,
                    "selection": None,
                    "day": None,
                    "event": None,
                }
            )
            continue
        for selection in reg_selections:
            day = days.get(str(selection.get("registration_day_id")))
            event = events.get(str(selection.get("event_option_id")))
            rows.append(
                {
                    "registration_id": reg_id,
                    "selection_id": str(selection.get("id") or ""),
                    "registration": reg,
                    "selection": selection,
                    "day": day,
                    "event": event,
                }
            )
    return rows


def update_registration_admin_fields(
    supabase,
    *,
    tournament_id: str,
    registration_id: str,
    status: str,
    payment_status: str,
) -> dict[str, Any]:
    clean_status = str(status or "").strip().lower()
    clean_payment_status = str(payment_status or "").strip().lower()
    if clean_status not in ADMIN_REGISTRATION_STATUS_OPTIONS:
        raise ValueError(f"Invalid registration status: {status}")
    if clean_payment_status not in ADMIN_PAYMENT_STATUS_OPTIONS:
        raise ValueError(f"Invalid payment status: {payment_status}")

    payload = {
        "status": clean_status,
        "payment_status": clean_payment_status,
    }
    return update_admin_registration(supabase, tournament_id=tournament_id,
                                     registration_id=registration_id, payload=payload)


def create_admin_registration(supabase, *, tournament_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return save_registration(
        supabase,
        tournament_id=str(tournament_id),
        payload=payload,
        trusted_admin_create=True,
    )


def update_admin_registration(
    supabase,
    *,
    tournament_id: str,
    registration_id: str,
    payload: dict[str, Any],
    expected_updated_at: str | None = None,
    actor_email: str = "legacy-admin",
) -> dict[str, Any]:
    clean_payload: dict[str, Any] = {}
    text_limits = {
        "first_name": 120,
        "last_name": 120,
        "display_name": 240,
        "phone": 80,
        "gender": 40,
        "age_bracket": 80,
        "dupr_id": 120,
        "notes": 2000,
    }
    for field, limit in text_limits.items():
        if field in payload:
            value = str(payload.get(field) or "").strip()[:limit]
            clean_payload[field] = value or None
    if "email" in payload:
        clean_payload["email"] = _normalize_email(payload.get("email")) or None
    for field in ("player_id", "age"):
        if field in payload:
            value = payload.get(field)
            if value in (None, ""):
                clean_payload[field] = None
                continue
            if isinstance(value, bool):
                raise ValueError(f"{field.replace('_', ' ').title()} must be a whole number.")
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{field.replace('_', ' ').title()} must be a whole number.") from exc
            if not math.isfinite(number) or not number.is_integer():
                raise ValueError(f"{field.replace('_', ' ').title()} must be a whole number.")
            clean_payload[field] = int(number)
    for field in ("doubles_skill", "singles_skill"):
        if field in payload:
            value = payload.get(field)
            if value in (None, ""):
                clean_payload[field] = None
                continue
            if isinstance(value, bool):
                raise ValueError(f"{field.replace('_', ' ').title()} must be a number.")
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{field.replace('_', ' ').title()} must be a number.") from exc
            if not math.isfinite(number):
                raise ValueError(f"{field.replace('_', ' ').title()} must be a finite number.")
            clean_payload[field] = number
    if "wants_partner_board_contact" in payload:
        clean_payload["wants_partner_board_contact"] = _coerce_bool(payload.get("wants_partner_board_contact"))
    if "status" in payload:
        clean_payload["status"] = str(payload.get("status") or "").strip().lower() or None
    if "payment_status" in payload:
        clean_payload["payment_status"] = str(payload.get("payment_status") or "").strip().lower() or None

    if clean_payload.get("status") and clean_payload["status"] not in ADMIN_REGISTRATION_STATUS_OPTIONS:
        raise ValueError(f"Invalid registration status: {clean_payload['status']}")
    if clean_payload.get("payment_status") and clean_payload["payment_status"] not in ADMIN_PAYMENT_STATUS_OPTIONS:
        raise ValueError(f"Invalid payment status: {clean_payload['payment_status']}")
    if "player_id" in clean_payload and clean_payload["player_id"] is not None and int(clean_payload["player_id"]) <= 0:
        raise ValueError("Player id must be a positive whole number.")
    if "age" in clean_payload and clean_payload["age"] is not None and not 5 <= int(clean_payload["age"]) <= 120:
        raise ValueError("Age must be between 5 and 120.")
    for field in ("doubles_skill", "singles_skill"):
        value = clean_payload.get(field)
        if value is not None and not 1 <= float(value) <= 7:
            raise ValueError(f"{field.replace('_', ' ').title()} must be between 1.00 and 7.00.")
    if "display_name" in clean_payload and not clean_payload.get("display_name"):
        first = clean_payload.get("first_name")
        last = clean_payload.get("last_name")
        fallback = " ".join(part for part in (first, last) if part)
        clean_payload["display_name"] = fallback or None
    if clean_payload.get("email") and not _EMAIL_RE.match(str(clean_payload["email"])):
        raise ValueError("Enter a valid registration email address.")
    if clean_payload.get("email"):
        existing = _get_registration_by_email(supabase, str(tournament_id), str(clean_payload["email"]))
        if existing and str(existing.get("id")) != str(registration_id):
            raise ValueError("Another registration already uses that email.")
    if not clean_payload:
        raise ValueError("No supported registration fields were provided.")

    if clean_payload.get("status") == "cancelled":
        if expected_updated_at is None:
            existing = _safe_first(supabase.table("tournament_registrations").select("updated_at")
                .eq("tournament_id", str(tournament_id)).eq("id", str(registration_id)).execute())
            if not existing:
                raise ValueError("Registration not found for this tournament.")
            expected_updated_at = existing.get("updated_at")
        return cancel_registrations_atomic(supabase, tournament_id=tournament_id, changes=[{
            "id": str(registration_id), "expected_updated_at": expected_updated_at,
            "patch": {key: value for key, value in clean_payload.items() if key in {"notes", "payment_status"}},
        }], actor_email=actor_email)[0]

    clean_payload["updated_at"] = _now_iso()
    query = (
        supabase.table("tournament_registrations")
        .update(clean_payload)
        .eq("tournament_id", str(tournament_id))
        .eq("id", str(registration_id))
    )
    if expected_updated_at is not None:
        query = query.eq("updated_at", str(expected_updated_at))
    try:
        resp = query.execute()
    except Exception as exc:
        if _database_error_contains(exc, REGISTRATION_COMMERCE_FULFILLED_CANCEL_MARKER):
            raise ValueError(
                "This registration has fulfilled extras. Resolve fulfillment before cancelling the registration."
            ) from exc
        raise
    updated = _safe_first(resp)
    if not updated:
        if expected_updated_at is not None:
            raise StaleTournamentRegistrationAdminError(
                "Registration changed after it was loaded. Refresh and try again."
            )
        raise ValueError("Registration not found for this tournament.")
    return updated



def create_admin_registration_selection(
    supabase,
    *,
    tournament_id: str,
    registration_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    now = _now_iso()
    existing = (
        supabase.table("tournament_registration_selections")
        .select("sort_order")
        .eq("tournament_id", str(tournament_id))
        .eq("registration_id", str(registration_id))
        .execute()
    )
    sort_order = max([int(row.get("sort_order") or 0) for row in _safe_data(existing)] or [-1]) + 1
    row = {
        "id": str(payload.get("id") or _uid("sel")),
        "tournament_id": str(tournament_id),
        "registration_id": str(registration_id),
        "registration_day_id": str(payload.get("registration_day_id") or "").strip(),
        "event_option_id": str(payload.get("event_option_id") or "").strip(),
        "partner_mode": str(payload.get("partner_mode") or "NONE").strip().upper(),
        "partner_name": str(payload.get("partner_name") or "").strip() or None,
        "partner_email": _normalize_email(payload.get("partner_email")) or None,
        "partner_phone": str(payload.get("partner_phone") or "").strip() or None,
        "partner_dupr_id": str(payload.get("partner_dupr_id") or "").strip() or None,
        "partner_skill": payload.get("partner_skill"),
        "partner_age": payload.get("partner_age"),
        "partner_gender": str(payload.get("partner_gender") or "").strip() or None,
        "partner_note": str(payload.get("partner_note") or "").strip() or None,
        "show_on_partner_board": _coerce_bool(payload.get("show_on_partner_board", False)),
        "sort_order": sort_order,
        "created_at": now,
        "updated_at": now,
    }
    try:
        response = supabase.table("tournament_registration_selections").insert(row).execute()
    except Exception as exc:
        manual_partner_message = _manual_partner_error_message(exc)
        if manual_partner_message:
            raise ValueError(manual_partner_message) from exc
        raise
    created = _safe_first(response)
    if not created:
        raise RuntimeError("Tournament event entry was not created.")
    return created


def delete_admin_registration_selection(
    supabase,
    *,
    tournament_id: str,
    selection_id: str,
    expected_updated_at: str | None = None,
) -> dict[str, Any]:
    clean_expected_updated_at = str(expected_updated_at or "").strip()
    if not clean_expected_updated_at:
        raise ValueError("expected_updated_at is required for event-entry deletion.")

    params = {
        "p_tournament_id": str(tournament_id),
        "p_selection_id": str(selection_id),
        "p_expected_updated_at": clean_expected_updated_at,
    }
    try:
        response = supabase.rpc(ADMIN_SELECTION_DELETE_RPC, params).execute()
    except Exception as exc:
        if _database_error_contains(exc, SELECTION_WRITE_CONFLICT_CODE):
            raise StaleTournamentRegistrationSelectionError(
                "Event entry changed after it was loaded. Refresh and try again."
            ) from exc
        if _database_error_contains(exc, SELECTION_NOT_FOUND_CODE):
            raise ValueError("Event entry was not found for this tournament.") from exc
        if _database_error_contains(exc, SELECTION_RELATIONSHIP_LOCKED_CODE):
            raise TournamentRegistrationRelationshipLockedError(
                "This event entry has an active partner relationship. Resolve it before removing the entry."
            ) from exc
        if _database_error_contains(exc, SELECTION_IMPORTED_TO_DRAW_CODE):
            raise TournamentRegistrationImportedDrawError(
                "This event entry is already imported into a draw. Remove it from Tournament Ops first."
            ) from exc
        raise RuntimeError("Tournament event entry deletion failed.") from exc

    result = _rpc_object(response)
    if result is None:
        raise RuntimeError("Tournament event entry deletion returned an invalid response.")
    code = str(result.get("code") or "").strip().upper()
    if code == SELECTION_WRITE_CONFLICT_CODE:
        raise StaleTournamentRegistrationSelectionError(
            "Event entry changed after it was loaded. Refresh and try again."
        )
    if code == SELECTION_NOT_FOUND_CODE:
        raise ValueError("Event entry was not found for this tournament.")
    if code == SELECTION_RELATIONSHIP_LOCKED_CODE:
        raise TournamentRegistrationRelationshipLockedError(
            "This event entry has an active partner relationship. Resolve it before removing the entry."
        )
    if code == SELECTION_IMPORTED_TO_DRAW_CODE:
        raise TournamentRegistrationImportedDrawError(
            "This event entry is already imported into a draw. Remove it from Tournament Ops first."
        )
    deleted = result.get("selection")
    if result.get("ok") is not True or not isinstance(deleted, dict):
        raise RuntimeError("Tournament event entry deletion returned an invalid response.")
    return deleted

def update_admin_registration_selection(
    supabase,
    *,
    tournament_id: str,
    selection_id: str,
    payload: dict[str, Any],
    expected_updated_at: str | None = None,
) -> dict[str, Any]:
    clean_payload: dict[str, Any] = {}
    for field in ("registration_day_id", "event_option_id"):
        if field in payload:
            value = str(payload.get(field) or "").strip() or None
            if value is not None:
                clean_payload[field] = value
    if "partner_mode" in payload:
        partner_mode = str(payload.get("partner_mode") or "").strip().upper() or None
        if partner_mode is not None:
            clean_payload["partner_mode"] = partner_mode
    for field in ("partner_name", "partner_phone", "partner_dupr_id", "partner_gender", "partner_note"):
        if field in payload:
            clean_payload[field] = str(payload.get(field) or "").strip() or None
    if "partner_email" in payload:
        clean_payload["partner_email"] = _normalize_email(payload.get("partner_email")) or None
    for field in ("partner_skill", "partner_age"):
        if field in payload:
            clean_payload[field] = payload.get(field)
    if "show_on_partner_board" in payload:
        clean_payload["show_on_partner_board"] = _coerce_bool(payload.get("show_on_partner_board"))
    if isinstance(payload.get("division_transfer_context"), dict):
        clean_payload["division_transfer_context"] = dict(payload["division_transfer_context"])
    if clean_payload.get("partner_mode") and clean_payload["partner_mode"] not in PARTNER_MODE_OPTIONS:
        raise ValueError(f"Invalid partner mode: {clean_payload['partner_mode']}")

    # Older Streamlit callers do not yet send the row version. Resolve it before
    # invoking the transactional RPC so those callers remain functional while
    # every mutation still uses database-side compare-and-swap semantics.
    rpc_expected_updated_at = expected_updated_at
    if rpc_expected_updated_at is None:
        current_resp = (
            supabase.table("tournament_registration_selections")
            .select("updated_at")
            .eq("tournament_id", str(tournament_id))
            .eq("id", str(selection_id))
            .limit(1)
            .execute()
        )
        current = _safe_first(current_resp)
        if not current:
            raise ValueError("Registration selection not found for this tournament.")
        rpc_expected_updated_at = str(current.get("updated_at") or "").strip()
        if not rpc_expected_updated_at:
            raise RuntimeError("Registration selection is missing its write version.")

    params = {
        "p_tournament_id": str(tournament_id),
        "p_selection_id": str(selection_id),
        "p_expected_updated_at": str(rpc_expected_updated_at),
        "p_patch": clean_payload,
    }
    try:
        resp = supabase.rpc(ADMIN_SELECTION_UPDATE_RPC, params).execute()
    except Exception as exc:
        manual_partner_message = _manual_partner_error_message(exc)
        if manual_partner_message:
            raise ValueError(manual_partner_message) from exc
        if _database_error_contains(exc, SELECTION_WRITE_CONFLICT_MARKER) or _database_error_contains(
            exc, SELECTION_WRITE_CONFLICT_CODE
        ):
            raise StaleTournamentRegistrationSelectionError(
                "Registration selection changed after it was loaded. Refresh and try again."
            ) from exc
        if _database_error_contains(exc, SELECTION_NOT_FOUND_CODE) or _database_error_contains(
            exc, RELATION_SELECTION_NOT_FOUND_MARKER
        ):
            raise ValueError("Registration selection not found for this tournament.") from exc
        if _database_error_contains(exc, SELECTION_INVALID_TARGET_MARKER):
            raise ValueError("Registration selection target is invalid.") from exc
        if _database_error_contains(exc, SELECTION_INVALID_PATCH_MARKER):
            raise ValueError("Registration selection update is invalid.") from exc
        raise RuntimeError("Registration selection update failed.") from exc

    result = _rpc_object(resp)
    if result is None:
        raise RuntimeError("Registration selection update returned an invalid response.")
    _raise_division_transfer_failure(result, public_edit=False)
    code = str(result.get("code") or "").strip().upper()
    if code == SELECTION_WRITE_CONFLICT_CODE:
        raise StaleTournamentRegistrationSelectionError(
            "Registration selection changed after it was loaded. Refresh and try again."
        )
    if code == SELECTION_NOT_FOUND_CODE:
        raise ValueError("Registration selection not found for this tournament.")
    updated = result.get("selection")
    if result.get("ok") is not True or not isinstance(updated, dict):
        raise RuntimeError("Registration selection update returned an invalid response.")
    return updated


def registration_is_imported_to_draw(
    supabase,
    *,
    tournament_id: str,
    selection_id: str | None = None,
    registration_id: str | None = None,
) -> bool:
    if not selection_id and not registration_id:
        return False
    selections: list[dict[str, Any]] = []
    if selection_id:
        selection_resp = (
            supabase.table("tournament_registration_selections")
            .select("*")
            .eq("tournament_id", str(tournament_id))
            .eq("id", str(selection_id))
            .limit(1)
            .execute()
        )
        selection = _safe_first(selection_resp)
        if selection:
            selections = [selection]
    if not selections and registration_id:
        selection_resp = (
            supabase.table("tournament_registration_selections")
            .select("*")
            .eq("tournament_id", str(tournament_id))
            .eq("registration_id", str(registration_id))
            .execute()
        )
        selections = _safe_data(selection_resp)
    if not selections:
        return False

    registration_ids = {
        str(selection.get("registration_id") or "").strip()
        for selection in selections
        if str(selection.get("registration_id") or "").strip()
    }
    registrations_by_id: dict[str, dict[str, Any]] = {}
    if registration_ids:
        registration_resp = (
            supabase.table("tournament_registrations")
            .select("id,player_id")
            .eq("tournament_id", str(tournament_id))
            .in_("id", sorted(registration_ids))
            .execute()
        )
        registrations_by_id = {
            str(row.get("id") or "").strip(): row
            for row in _safe_data(registration_resp)
            if str(row.get("id") or "").strip()
        }

    def _player_key(value: Any) -> str:
        return "" if value in (None, "") else str(value).strip()

    draw_resp = (
        supabase.table("tournament_event_draws")
        .select("id,registration_day_id,event_option_id,source_event_option_ids")
        .eq("tournament_id", str(tournament_id))
        .execute()
    )
    draw_scope_by_id = {
        str(row.get("id") or "").strip(): (
            str(row.get("registration_day_id") or "").strip(),
            set(draw_source_event_option_ids(row)),
        )
        for row in _safe_data(draw_resp)
        if str(row.get("id") or "").strip()
    }
    teams_resp = (
        supabase.table("tournament_teams")
        .select(
            "id,draw_id,registration_day_id,event_option_id,"
            "player1_id,player2_id,source_selection_id,source_event_option_id"
        )
        .eq("tournament_id", str(tournament_id))
        .in_("source", ["REGISTRATION", "REGISTRATION_COMBINED_RATING"])
        .execute()
    )
    registration_teams = _safe_data(teams_resp)

    for selection in selections:
        day_id = str(selection.get("registration_day_id") or "").strip()
        event_option_id = str(selection.get("event_option_id") or "").strip()
        if not day_id or not event_option_id:
            continue
        selection_id = str(selection.get("id") or "").strip()
        registration = registrations_by_id.get(
            str(selection.get("registration_id") or "").strip()
        ) or {}
        player_id = _player_key(registration.get("player_id"))
        for team in registration_teams:
            draw_scope = draw_scope_by_id.get(
                str(team.get("draw_id") or "").strip()
            )
            team_day_id = (draw_scope or ("", set()))[0] or str(
                team.get("registration_day_id") or ""
            ).strip()
            source_event_option_id = str(team.get("source_event_option_id") or "").strip()
            # A combined draw retains the primary playing event on every team.
            # Registration edits must still lock BOTH members of a team from a
            # secondary division, not only the selection recorded as its source.
            team_event_option_ids = (
                {source_event_option_id}
                if source_event_option_id
                else (draw_scope or ("", set()))[1]
                or {str(team.get("event_option_id") or "").strip()}
            )
            if team_day_id != day_id or event_option_id not in team_event_option_ids:
                continue
            if (
                selection_id
                and str(team.get("source_selection_id") or "").strip()
                == selection_id
            ):
                return True
            if player_id and player_id in {
                _player_key(team.get("player1_id")),
                _player_key(team.get("player2_id")),
            }:
                return True
    return False


def registration_has_imported_draw_selection(
    supabase,
    *,
    tournament_id: str,
    registration_id: str,
) -> bool:
    """Return whether any event on a registration has been imported to a draw."""

    return registration_is_imported_to_draw(
        supabase,
        tournament_id=str(tournament_id),
        registration_id=str(registration_id),
    )


def cancel_registration(supabase, *, tournament_id: str, registration_id: str) -> dict[str, Any]:
    existing = _safe_first(
        supabase.table("tournament_registrations")
        .select("payment_status")
        .eq("tournament_id", str(tournament_id))
        .eq("id", str(registration_id))
        .limit(1)
        .execute()
    ) or {}
    return update_registration_admin_fields(
        supabase,
        tournament_id=str(tournament_id),
        registration_id=str(registration_id),
        status="cancelled",
        payment_status=str(existing.get("payment_status") or "unpaid").lower(),
    )


def cancel_registrations_atomic(supabase, *, tournament_id: str, changes: list[dict[str, Any]],
                                actor_email: str) -> list[dict[str, Any]]:
    """Remove registrations and their partnerships in one guarded transaction."""
    try:
        response = supabase.rpc(REGISTRATION_CANCEL_RPC, {
            "p_tournament_id": str(tournament_id), "p_changes": changes, "p_actor_email": actor_email,
        }).execute()
    except Exception as exc:
        if _database_error_contains(exc, "JUPR_CANCEL_CONFLICT"):
            raise StaleTournamentRegistrationAdminError("Registration changed. Refresh and try again.") from exc
        if _database_error_contains(exc, "JUPR_CANCEL_IMPORTED"):
            raise ValueError("Registration is already imported into a draw. Remove the affected draw team in Tournament Ops first.") from exc
        if _database_error_contains(exc, "JUPR_CANCEL_CAPTAIN"):
            raise ValueError("Assign a new four-player team captain before cancelling this registration.") from exc
        if _database_error_contains(exc, REGISTRATION_COMMERCE_FULFILLED_CANCEL_MARKER):
            raise ValueError("This registration has fulfilled extras. Resolve fulfillment before cancelling the registration.") from exc
        raise
    result = getattr(response, "data", None)
    if not isinstance(result, dict) or result.get("ok") is not True:
        raise RuntimeError("Registration cancellation did not complete. Refresh and try again.")
    rows = result.get("registrations")
    if not isinstance(rows, list) or {str(row.get("id")) for row in rows} != {str(row.get("id")) for row in changes}:
        raise RuntimeError("Registration cancellation returned an incomplete receipt.")
    return rows


def delete_registration(supabase, *, tournament_id: str, registration_id: str) -> None:
    cancel_registration(supabase, tournament_id=tournament_id, registration_id=registration_id)


def list_registration_selections(supabase, tournament_id: str) -> list[dict[str, Any]]:
    resp = (
        supabase.table("tournament_registration_selections")
        .select("*")
        .eq("tournament_id", str(tournament_id))
        .order("created_at")
        .execute()
    )
    return _safe_data(resp)


def list_partner_requests(supabase, tournament_id: str) -> list[dict[str, Any]]:
    resp = (
        supabase.table("tournament_registration_partner_requests")
        .select("*")
        .eq("tournament_id", str(tournament_id))
        .execute()
    )
    return _safe_data(resp)


def list_partner_team_links(supabase, tournament_id: str) -> list[dict[str, Any]]:
    resp = (
        supabase.table("tournament_registration_team_links")
        .select("*")
        .eq("tournament_id", str(tournament_id))
        .execute()
    )
    return _safe_data(resp)


def list_partner_team_members(supabase, tournament_id: str) -> list[dict[str, Any]]:
    resp = (
        supabase.table("tournament_registration_team_members")
        .select("*")
        .eq("tournament_id", str(tournament_id))
        .execute()
    )
    return _safe_data(resp)


def list_four_player_teams(supabase, tournament_id: str) -> list[dict[str, Any]]:
    resp = (
        supabase.table("tournament_four_player_teams")
        .select("*")
        .eq("tournament_id", str(tournament_id))
        .order("created_at")
        .execute()
    )
    return _safe_data(resp)


def list_four_player_team_members(
    supabase, tournament_id: str
) -> list[dict[str, Any]]:
    resp = (
        supabase.table("tournament_four_player_team_members")
        .select("*")
        .eq("tournament_id", str(tournament_id))
        .order("slot")
        .execute()
    )
    return _safe_data(resp)


def _get_existing_registration_by_email(supabase, tournament_id: str, email: str) -> dict[str, Any] | None:
    return _get_registration_by_email(supabase, tournament_id, email)


def _get_registration_by_email(supabase, tournament_id: str, email: str) -> dict[str, Any] | None:
    clean_email = _normalize_email(email)
    if not clean_email:
        return None
    resp = (
        supabase.table("tournament_registrations")
        .select("*")
        .eq("tournament_id", str(tournament_id))
        .eq("email", clean_email)
        .limit(1)
        .execute()
    )
    return _safe_first(resp)


def get_registration_by_email(supabase, tournament_id: str, email: str) -> dict[str, Any] | None:
    return _get_registration_by_email(supabase, tournament_id, email)


def save_registration(
    supabase,
    *,
    tournament_id: str,
    payload: dict[str, Any],
    expected_registration_id: str | None = None,
    allow_existing_unselectable_event_ids: set[str] | None = None,
    expected_updated_at: str | None = None,
    expected_selection_versions: list[dict[str, Any]] | None = None,
    atomic_edit: bool = False,
    commerce_transaction: dict[str, Any] | None = None,
    trusted_admin_create: bool = False,
    preserved_selections: dict[str, dict[str, Any]] | None = None,
    division_transfers: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    email = _normalize_email(payload.get("email"))
    if not email:
        raise ValueError("Email is required.")

    display_name = str(payload.get("display_name") or "").strip()
    if not display_name:
        first_name = str(payload.get("first_name") or "").strip()
        last_name = str(payload.get("last_name") or "").strip()
        display_name = " ".join(part for part in [first_name, last_name] if part).strip()
    if not display_name:
        raise ValueError("Player name is required.")

    existing = _get_existing_registration_by_email(supabase, tournament_id, email)
    if expected_registration_id:
        expected = get_registration_by_id(supabase, tournament_id, str(expected_registration_id))
        if not expected:
            raise ValueError("Expected registration was not found for this tournament.")
        if _normalize_email(expected.get("email")) != email:
            raise ValueError("Registration email cannot be changed from this edit link.")
        if existing and str(existing.get("id")) != str(expected_registration_id):
            raise ValueError("Expected registration does not match the registered email.")
        registration_id = str(expected_registration_id)
    elif existing and commerce_transaction is None:
        raise ValueError("You’re already registered with this email. Request an edit link to make changes.")
    else:
        registration_id = str(
            payload.get("_registration_id") or _uid("reg")
        )
    submitted_at = _now_iso()
    if "status" in payload and payload.get("status") not in (None, ""):
        registration_status = str(payload.get("status")).strip().lower()
        if registration_status not in ADMIN_REGISTRATION_STATUS_OPTIONS:
            raise ValueError(f"Invalid registration status: {payload.get('status')}")
    elif expected_registration_id:
        registration_status = str((expected or {}).get("status") or "confirmed").strip().lower()
    else:
        registration_status = "confirmed"

    reg_row = {
        "id": registration_id,
        "tournament_id": str(tournament_id),
        "submitted_at": submitted_at,
        "status": registration_status,
        "payment_status": str(payload.get("payment_status") or "unpaid").lower(),
        "first_name": str(payload.get("first_name") or "").strip() or None,
        "last_name": str(payload.get("last_name") or "").strip() or None,
        "display_name": display_name,
        "email": email,
        "phone": str(payload.get("phone") or "").strip() or None,
        "player_id": payload.get("player_id"),
        "dupr_id": str(payload.get("dupr_id") or "").strip() or None,
        "doubles_skill": payload.get("doubles_skill"),
        "singles_skill": payload.get("singles_skill"),
        "age": payload.get("age"),
        "age_bracket": str(payload.get("age_bracket") or "").strip() or None,
        "gender": str(payload.get("gender") or "").strip() or None,
        "notes": str(payload.get("notes") or "").strip() or None,
        "wants_partner_board_contact": _coerce_bool(payload.get("wants_partner_board_contact", False)),
        "updated_at": submitted_at,
    }

    days = list_registration_days(supabase, str(tournament_id))
    day_lookup = {str(row.get("id")): row for row in days if is_day_enabled(row)}
    event_lookup = {str(row.get("id")): row for row in list_event_options(supabase, str(tournament_id))}

    allowed_existing_event_ids = {str(value) for value in (allow_existing_unselectable_event_ids or set())}
    rows: list[dict[str, Any]] = []
    for index, selection in enumerate(payload.get("selections") or []):
        if not selection.get("event_option_id"):
            continue

        event_option_id = str(selection.get("event_option_id"))
        event = event_lookup.get(event_option_id)
        if not event:
            raise ValueError(f"Selected division {event_option_id} is no longer available.")
        if str(event.get("registration_day_id") or "") not in day_lookup and event_option_id not in allowed_existing_event_ids:
            raise ValueError("Selected division is not on an enabled registration day.")

        visibility = public_event_option_visibility(event)
        if visibility != "selectable" and event_option_id not in allowed_existing_event_ids:
            status_label = str(event.get("status") or "draft").lower()
            division_label = str(event.get("division_name") or event.get("label") or event_option_id)
            raise ValueError(
                f"{division_label} is not open for public registration (status={status_label}, enabled={bool(event.get('enabled', True))})."
            )

        preserved = (preserved_selections or {}).get(str(selection.get("id") or ""))
        if preserved is not None:
            # This map comes only from the token-verified edit service, never
            # from a public request. The transaction still checks all versions
            # and active relationships before saving the complete registration.
            if not atomic_edit or not expected_registration_id or (
                str(preserved.get("registration_id")) != registration_id
                or str(preserved.get("tournament_id")) != str(tournament_id)
                or str(preserved.get("event_option_id")) != event_option_id
                or selection != preserved
            ):
                raise ValueError("Only unchanged entries in this registration can be preserved.")
            rows.append({key: preserved.get(key) for key in (
                "id", "tournament_id", "registration_id", "registration_day_id",
                "event_option_id", "partner_mode", "partner_name", "partner_email",
                "partner_phone", "partner_dupr_id", "partner_skill", "partner_age",
                "partner_gender", "partner_note", "show_on_partner_board", "sort_order",
                "created_at", "updated_at",
            )})
            continue

        partner_email = _normalize_email(selection.get("partner_email")) or None
        partner_payload = {
            "display_name": str(selection.get("partner_name") or "").strip() or None,
            "email": partner_email,
            "doubles_skill": selection.get("partner_skill"),
            "singles_skill": selection.get("partner_skill"),
            "age": selection.get("partner_age"),
            "gender": str(selection.get("partner_gender") or "").strip() or None,
        }
        if partner_payload.get("doubles_skill") in (None, "") and partner_email:
            partner_registration = _get_registration_by_email(supabase, tournament_id, partner_email)
            if partner_registration:
                partner_payload["doubles_skill"] = partner_registration.get("doubles_skill")
                partner_payload["singles_skill"] = partner_registration.get("singles_skill")
        partner_mode = str(selection.get("partner_mode") or "NONE").upper()
        partner_for_validation = None
        if partner_mode == "HAS_PARTNER":
            partner_for_validation = partner_payload

        eligible, message = validate_selection_against_skill(
            event=event,
            selection=selection,
            player=reg_row,
            partner=partner_for_validation,
            allow_missing_partner_for_preview=False,
        )
        if not eligible:
            division_label = str(event.get("division_name") or event.get("label") or event_option_id)
            raise ValueError(f"{division_label}: {message or 'Skill eligibility requirements were not met.'}")

        rows.append(
            {
                "id": str(selection.get("id") or _uid("sel")),
                "tournament_id": str(tournament_id),
                "registration_id": registration_id,
                "registration_day_id": str(selection.get("registration_day_id")),
                "event_option_id": event_option_id,
                "partner_mode": partner_mode,
                "partner_name": str(selection.get("partner_name") or "").strip() or None,
                "partner_email": partner_email,
                "partner_phone": str(selection.get("partner_phone") or "").strip() or None,
                "partner_dupr_id": str(selection.get("partner_dupr_id") or "").strip() or None,
                "partner_skill": selection.get("partner_skill"),
                "partner_age": selection.get("partner_age"),
                "partner_gender": str(selection.get("partner_gender") or "").strip() or None,
                "partner_note": str(selection.get("partner_note") or "").strip() or None,
                "show_on_partner_board": _coerce_bool(selection.get("show_on_partner_board", False)),
                "sort_order": index,
                "created_at": submitted_at,
                "updated_at": submitted_at,
            }
        )

    if division_transfers:
        from jupr_app.services.tournament_division_transfer_service import PARTNER_FIELDS
        for row in rows:
            transfer = division_transfers.get(str(row.get("id") or ""))
            if not transfer:
                continue
            before = transfer["selection"]
            if (not atomic_edit or not expected_registration_id
                    or str(before.get("id") or "") != str(row.get("id") or "")
                    or str(before.get("registration_id") or "") != registration_id
                    or str(before.get("tournament_id") or "") != str(tournament_id)):
                raise ValueError("Division changes must belong to this verified registration.")
            row.update({key: before.get(key) for key in PARTNER_FIELDS})
            row["division_transfer_context"] = dict(transfer["context"])

    if atomic_edit:
        if not expected_registration_id:
            raise ValueError("Atomic registration edits require an expected registration id.")
        if not str(expected_updated_at or "").strip():
            raise TournamentRegistrationEditConflictError(
                "Registration changed after it was loaded. Refresh the edit link and try again."
            )
        registration_patch = {
            key: reg_row.get(key)
            for key in (
                "first_name",
                "last_name",
                "display_name",
                "phone",
                "dupr_id",
                "doubles_skill",
                "singles_skill",
                "age",
                "age_bracket",
                "gender",
                "notes",
                "wants_partner_board_contact",
            )
        }
        params: dict[str, Any] = {
            "p_tournament_id": str(tournament_id),
            "p_registration_id": str(expected_registration_id),
            "p_expected_updated_at": str(expected_updated_at),
            "p_expected_selection_versions": list(expected_selection_versions or []),
            "p_registration_patch": registration_patch,
            "p_selections": rows,
        }
        rpc_name = PUBLIC_REGISTRATION_EDIT_RPC
        if commerce_transaction is not None:
            params = {
                "p_club_id": str(commerce_transaction["club_id"]),
                "p_tournament_id": str(tournament_id),
                "p_registration_id": str(expected_registration_id),
                "p_expected_registration_updated_at": str(expected_updated_at),
                "p_expected_selection_versions": list(
                    expected_selection_versions or []
                ),
                "p_registration_patch": registration_patch,
                "p_selections": rows,
                "p_expected_order_updated_at": commerce_transaction.get(
                    "expected_order_updated_at"
                ),
                "p_quote_snapshot": commerce_transaction["quote"],
                "p_operation_idempotency_key": commerce_transaction[
                    "operation_idempotency_key"
                ],
                "p_order_idempotency_key": commerce_transaction[
                    "order_idempotency_key"
                ],
                "p_request_fingerprint": commerce_transaction[
                    "request_fingerprint"
                ],
                "p_actor_label": commerce_transaction["actor_label"],
                "p_source": commerce_transaction.get("source")
                or "next_public_tournament_registration_edit",
            }
            rpc_name = PUBLIC_REGISTRATION_COMMERCE_EDIT_RPC
        try:
            resp = supabase.rpc(rpc_name, params).execute()
        except Exception as exc:
            manual_partner_message = _manual_partner_error_message(exc)
            if manual_partner_message:
                raise ValueError(manual_partner_message) from exc
            if _database_error_contains(exc, "JUPR_INVITATION:"):
                raise TournamentRegistrationRelationshipLockedError(
                    "This player has a reserved partnership. If it is your request, open Pending partner requests to continue or cancel it. Otherwise choose another partner or ask the player to review their request."
                ) from exc
            if _database_error_contains(exc, REGISTRATION_EDIT_CONFLICT_MARKER):
                raise TournamentRegistrationEditConflictError(
                    "Registration changed after it was loaded. Refresh the edit link and try again."
                ) from exc
            if _database_error_contains(exc, REGISTRATION_EDIT_IMPORTED_MARKER):
                raise TournamentRegistrationImportedDrawError(
                    "This registration is already imported into a draw and can no longer be edited publicly."
                ) from exc
            if _database_error_contains(exc, REGISTRATION_EDIT_RELATIONSHIP_MARKER):
                raise TournamentRegistrationRelationshipLockedError(
                    "This registration has an active partner relationship. Tournament staff must review the change."
                ) from exc
            if any(
                _database_error_contains(exc, marker)
                for marker in (
                    "JUPR_TOURNAMENT_COMMERCE_ORDER_STALE",
                    "JUPR_TOURNAMENT_COMMERCE_QUOTE_STALE",
                    "JUPR_TOURNAMENT_COMMERCE_INVENTORY_UNAVAILABLE",
                    "JUPR_TOURNAMENT_COMMERCE_CLAIM_GIVEAWAY_FULL",
                    "JUPR_TOURNAMENT_COMMERCE_REGISTRANT_GIVEAWAY_FULL",
                    "JUPR_TOURNAMENT_COMMERCE_IDEMPOTENCY_CONFLICT",
                )
            ):
                raise TournamentRegistrationEditConflictError(
                    "Tournament extras changed while the registration was "
                    "being saved. Refresh and review the current total."
                ) from exc
            raise RuntimeError("Tournament registration edit failed without changing the registration.") from exc

        result = _rpc_object(resp)
        if result is None:
            raise RuntimeError("Tournament registration edit returned an invalid response.")
        _raise_division_transfer_failure(result, public_edit=True)
        code = str(result.get("code") or "").strip().upper()
        if code == REGISTRATION_EDIT_CONFLICT_CODE:
            raise TournamentRegistrationEditConflictError(
                "Registration changed after it was loaded. Refresh the edit link and try again."
            )
        if code == SELECTION_WRITE_CONFLICT_CODE:
            raise TournamentRegistrationEditConflictError(
                "This team changed after it was loaded. Refresh and try again."
            )
        if code == REGISTRATION_EDIT_IMPORTED_CODE:
            raise TournamentRegistrationImportedDrawError(
                "This registration is already imported into a draw and can no longer be edited publicly."
            )
        if code == REGISTRATION_EDIT_RELATIONSHIP_CODE:
            raise TournamentRegistrationRelationshipLockedError(
                "This registration has an active partner relationship. Tournament staff must review the change."
            )
        if code == "REGISTRATION_NOT_FOUND":
            raise ValueError("Expected registration was not found for this tournament.")
        if result.get("ok") is not True:
            raise RuntimeError("Tournament registration edit returned an invalid response.")
        return {
            "registration_id": str(result.get("registration_id") or registration_id),
            "submitted_at": (expected or {}).get("submitted_at") or submitted_at,
            "updated_at": result.get("updated_at"),
            "selection_count": int(result.get("selection_count") or 0),
            "commerce_order": result.get("commerce_order"),
            "idempotent_replay": bool(result.get("idempotent_replay")),
        }

    if commerce_transaction is not None:
        params = {
            "p_club_id": str(commerce_transaction["club_id"]),
            "p_tournament_id": str(tournament_id),
            "p_registration": reg_row,
            "p_selections": rows,
            "p_quote_snapshot": commerce_transaction["quote"],
            "p_operation_idempotency_key": commerce_transaction[
                "operation_idempotency_key"
            ],
            "p_order_idempotency_key": commerce_transaction[
                "order_idempotency_key"
            ],
            "p_request_fingerprint": commerce_transaction[
                "request_fingerprint"
            ],
            "p_actor_label": commerce_transaction["actor_label"],
            "p_source": commerce_transaction.get("source")
            or "next_public_tournament_registration",
        }
        try:
            response = supabase.rpc(
                PUBLIC_REGISTRATION_COMMERCE_CREATE_RPC, params
            ).execute()
        except Exception as exc:
            if _database_error_contains(exc, "JUPR_INVITATION:"):
                raise ValueError(PARTNER_RESERVATION_CONFLICT_MESSAGE) from exc
            manual_partner_message = _manual_partner_error_message(exc)
            if manual_partner_message:
                raise ValueError(manual_partner_message) from exc
            if _database_error_contains(
                exc, "JUPR_TOURNAMENT_COMMERCE_REGISTRATION_DUPLICATE"
            ):
                raise ValueError(
                    "You’re already registered with this email. Request an edit link to make changes."
                ) from exc
            if any(
                _database_error_contains(exc, marker)
                for marker in (
                    "JUPR_TOURNAMENT_COMMERCE_ORDER_STALE",
                    "JUPR_TOURNAMENT_COMMERCE_QUOTE_STALE",
                    "JUPR_TOURNAMENT_COMMERCE_INVENTORY_UNAVAILABLE",
                    "JUPR_TOURNAMENT_COMMERCE_CLAIM_GIVEAWAY_FULL",
                    "JUPR_TOURNAMENT_COMMERCE_REGISTRANT_GIVEAWAY_FULL",
                    "JUPR_TOURNAMENT_COMMERCE_IDEMPOTENCY_CONFLICT",
                )
            ):
                raise TournamentRegistrationEditConflictError(
                    "Tournament extras changed while the registration was "
                    "being saved. Review the current total and try again."
                ) from exc
            raise RuntimeError(
                "Tournament registration and extras were not saved."
            ) from exc
        result = _rpc_object(response)
        if not result or result.get("ok") is not True:
            raise RuntimeError(
                "Tournament registration and extras returned no recovery "
                "evidence."
            )
        return {
            "registration_id": str(
                result.get("registration_id") or registration_id
            ),
            "submitted_at": result.get("submitted_at") or submitted_at,
            "updated_at": result.get("updated_at"),
            "selection_count": int(result.get("selection_count") or 0),
            "commerce_order": result.get("commerce_order"),
            "idempotent_replay": bool(result.get("idempotent_replay")),
        }

    rpc = getattr(supabase, "rpc", None)
    if not callable(rpc):
        # Local fakes and the legacy Streamlit compatibility harness do not
        # expose RPC. Real Supabase clients always take the transactional path
        # below, where registration, selections, and canonical partner teams
        # commit or roll back together.
        (
            supabase.table("tournament_registrations")
            .upsert(reg_row, on_conflict="id")
            .execute()
        )
        (
            supabase.table("tournament_registration_selections")
            .delete()
            .eq("registration_id", registration_id)
            .execute()
        )
        if rows:
            supabase.table("tournament_registration_selections").insert(rows).execute()
        return {
            "registration_id": registration_id,
            "submitted_at": submitted_at,
            "selection_count": len(rows),
        }

    try:
        canonical_create_rpc = (
            ADMIN_REGISTRATION_CANONICAL_CREATE_RPC
            if trusted_admin_create
            else PUBLIC_REGISTRATION_CANONICAL_CREATE_RPC
        )
        response = rpc(
            canonical_create_rpc,
            {"p_registration": reg_row, "p_selections": rows},
        ).execute()
    except Exception as exc:
        if _database_error_contains(exc, "JUPR_INVITATION:"):
            raise ValueError(PARTNER_RESERVATION_CONFLICT_MESSAGE) from exc
        manual_partner_message = _manual_partner_error_message(exc)
        if manual_partner_message:
            raise ValueError(manual_partner_message) from exc
        if _database_error_contains(
            exc, "JUPR_ADMIN_REGISTRATION_PLAYER_MISMATCH"
        ):
            raise ValueError(
                "The selected player does not belong to this tournament's club."
            ) from exc
        if _database_error_contains(
            exc, "JUPR_TOURNAMENT_REGISTRATION_DUPLICATE"
        ):
            raise ValueError(
                "You’re already registered with this email. Request an edit link to make changes."
            ) from exc
        raise RuntimeError(
            "Tournament registration was not saved."
        ) from exc
    result = _rpc_object(response)
    if not result or result.get("ok") is not True:
        raise RuntimeError(
            "Tournament registration returned no recovery evidence."
        )
    return {
        "registration_id": str(result.get("registration_id") or registration_id),
        "submitted_at": result.get("submitted_at") or submitted_at,
        "updated_at": result.get("updated_at"),
        "selection_count": int(result.get("selection_count") or 0),
    }


def get_public_tournament_bundle(
    supabase,
    *,
    club_id: str,
    tournament_id: str | None = None,
    registration_slug: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[dict[str, Any]], list[dict[str, Any]]]:
    if registration_slug:
        settings_resp = (
            supabase.table("tournament_registration_settings")
            .select("*")
            .eq("registration_slug", str(registration_slug))
            .limit(1)
            .execute()
        )
        settings = _safe_first(settings_resp)
        if not settings:
            return None, None, [], []
        tournament_id = str(settings.get("tournament_id"))
    elif tournament_id:
        settings = get_registration_settings(supabase, str(tournament_id))
    else:
        return None, None, [], []

    tournament = get_tournament_record(supabase, str(tournament_id))
    if not tournament or str(tournament.get("club_id")) != str(club_id):
        return None, None, [], []
    if not classify_public_tournament(
        supabase,
        tournament=tournament,
        settings=settings,
    ):
        return None, None, [], []

    days = list_registration_days(supabase, str(tournament_id))
    event_options = list_event_options(supabase, str(tournament_id))
    return tournament, settings, days, event_options


def _has_tournament_completion_receipt(supabase, tournament_id: str) -> bool:
    """Return the durable closeout receipt without leaking on schema failure."""

    try:
        rows = _safe_data(
            supabase.table("tournament_lifecycle_receipts")
            .select("id")
            .eq("tournament_id", str(tournament_id))
            .eq("action", "complete")
            .limit(1)
            .execute()
        )
    except Exception:
        return False
    return bool(rows)


def classify_public_tournament(
    supabase,
    *,
    tournament: dict[str, Any] | None,
    settings: dict[str, Any] | None,
) -> str | None:
    status = str((tournament or {}).get("status") or "").strip().upper()
    return public_tournament_view(
        tournament,
        settings,
        completion_receipt=(
            _has_tournament_completion_receipt(
                supabase,
                str((tournament or {}).get("id") or ""),
            )
            if status == "COMPLETED"
            else False
        ),
    )


def list_public_tournaments(
    supabase,
    club_id: str,
    *,
    view: str = CURRENT_TOURNAMENT_VIEW,
) -> list[dict[str, Any]]:
    selected_view = normalize_public_tournament_view(view)
    settings_rows = _safe_data(
        supabase.table("tournament_registration_settings").select("*").execute()
    )
    out: list[dict[str, Any]] = []
    for settings in settings_rows:
        tournament = get_tournament_record(supabase, str(settings.get("tournament_id")))
        if not tournament:
            continue
        if str(tournament.get("club_id")) != str(club_id):
            continue
        if classify_public_tournament(
            supabase,
            tournament=tournament,
            settings=settings,
        ) != selected_view:
            continue
        out.append({"tournament": tournament, "settings": settings})
    if selected_view == CURRENT_TOURNAMENT_VIEW:
        out.sort(
            key=lambda row: (
                str(row.get("tournament", {}).get("start_date") or "9999-12-31"),
                str(row.get("tournament", {}).get("name") or ""),
            )
        )
    else:
        out.sort(
            key=lambda row: (
                str(row.get("tournament", {}).get("end_date") or ""),
                str(row.get("tournament", {}).get("name") or ""),
            ),
            reverse=True,
        )
    return out


def list_open_public_tournaments(supabase, club_id: str) -> list[dict[str, Any]]:
    """Backward-compatible name for the current public tournament collection."""

    return list_public_tournaments(
        supabase,
        str(club_id),
        view=CURRENT_TOURNAMENT_VIEW,
    )


def build_registration_state(supabase, tournament: dict[str, Any], settings: dict[str, Any], days: list[dict[str, Any]], event_options: list[dict[str, Any]]) -> dict[str, Any]:
    registrations = list_registrations(supabase, str(tournament.get("id")))
    selections = list_registration_selections(supabase, str(tournament.get("id")))
    partner_schema_ok, partner_schema_detail = partner_link_schema_available(supabase)
    if partner_schema_ok:
        partner_requests = list_partner_requests(supabase, str(tournament.get("id")))
        partner_links = list_partner_team_links(supabase, str(tournament.get("id")))
        team_members = list_partner_team_members(supabase, str(tournament.get("id")))
    else:
        partner_requests = []
        partner_links = []
        team_members = []
    has_four_player_event = any(
        str(event.get("competition_format") or "").upper() == "FOUR_PLAYER_TEAM"
        for event in event_options
    )
    four_player_schema_ok = True
    four_player_schema_detail = None
    if has_four_player_event:
        four_player_schema_ok, four_player_schema_detail = (
            four_player_team_schema_available(supabase)
        )
    if four_player_schema_ok:
        four_player_teams = (
            list_four_player_teams(supabase, str(tournament.get("id")))
            if has_four_player_event
            else []
        )
        four_player_team_members = (
            list_four_player_team_members(supabase, str(tournament.get("id")))
            if has_four_player_event
            else []
        )
    else:
        four_player_teams = []
        four_player_team_members = []
    state = compile_tournament_registration_state(
        tournament=tournament,
        settings=settings,
        days=days,
        event_options=event_options,
        registrations=registrations,
        selections=selections,
        partner_requests=partner_requests,
        partner_links=partner_links,
        team_members=team_members,
        four_player_teams=four_player_teams,
        four_player_team_members=four_player_team_members,
    )
    # The compiler includes all unpaired players for organizer workflows, even
    # when a selection is hidden. Carry the saved display choice into the public
    # projection without another database read or changing the organizer list.
    public_selection_ids = {
        str(row.get("id") or "") for row in selections
        if _coerce_bool(row.get("show_on_partner_board", False))
    }
    for row in state.get("partner_board") or []:
        row["show_on_partner_board"] = str(row.get("selection_id") or "") in public_selection_ids
    if not partner_schema_ok:
        state["partner_link_schema_available"] = False
        state["partner_link_schema_detail"] = partner_schema_detail
    else:
        state["partner_link_schema_available"] = True
    if has_four_player_event:
        state["four_player_team_schema_available"] = four_player_schema_ok
        if not four_player_schema_ok:
            state["four_player_team_schema_detail"] = four_player_schema_detail
    return state


def team_opening_key(tournament: dict, settings: dict, days: list[dict], event: dict,
                     team_id: str, slots: list[str]) -> str | None:
    """A public locator for this exact vacancy, never a credential or a team ID."""
    if (not team_id or not slots or event.get("competition_format") != "FOUR_PLAYER_TEAM"
            or str(tournament.get("status")).upper() != "ACTIVE"
            or not registration_is_open(settings)[0]
            or public_event_option_visibility(event) != "selectable"
            or not any(d.get("id") == event.get("registration_day_id") and is_day_enabled(d) for d in days)):
        return None
    return build_public_tournament_reference(
        tournament_id=str(tournament["id"]), namespace="team-opening",
        source_id="|".join([str(event["id"]), team_id, *sorted(slots)]),
    )


def build_public_tournament_roster_state(
    supabase,
    tournament: dict[str, Any],
    settings: dict[str, Any],
    days: list[dict[str, Any]],
    event_options: list[dict[str, Any]],
) -> dict[str, Any]:
    state = build_registration_state(supabase, tournament, settings, days, event_options)
    event_lookup = {str(row.get("id")): row for row in (state.get("event_options") or [])}
    confirmed_registration_ids = {
        str(registration_id)
        for row in state.get("registrations") or []
        if str(row.get("status") or "").upper() in {"CONFIRMED", "ADMIN_CONFIRMED"}
        for registration_id in [row.get("id"), *(row.get("_collapsed_from_ids") or [])]
        if registration_id
    }

    status_map = {
        "CONFIRMED": "Registered",
        "ADMIN_CONFIRMED": "Registered",
        "WAITLIST": "Waitlist",
        "REVIEW": "Review",
        "PARTNER_MISSING": "Review",
        "NEEDS_PARTNER": "Needs Partner",
        "NEEDS_TEAM": "Needs Team",
        "NEEDS_PLAYERS": "Needs Players",
        "TEAM_INVITATION_PENDING": "Team Invitation Pending",
        "AWAITING_TEAM_ACCEPTANCE": "Awaiting teammate acceptance",
        "PENDING_PARTNER_REQUEST": "Pending Partner Request",
        "LEGACY_PARTNER_UNRESOLVED": "Review",
    }

    email_pattern = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
    phone_pattern = re.compile(r"(?<!\w)(?:\+?\d[\s().-]*){7,}\d(?!\w)")

    def _public_text(value: Any, *, limit: int = 160) -> str:
        return str(value or "").replace("<", "").replace(">", "").strip()[:limit]

    def _public_display_name(value: Any) -> str:
        text = _public_text(value)
        if not text or email_pattern.search(text) or phone_pattern.search(text):
            return "Player"
        return text

    def _public_age_bracket(member: dict[str, Any]) -> str | None:
        explicit = _public_text(member.get("age_bracket"), limit=40)
        if explicit:
            return explicit
        try:
            age = int(member.get("age"))
        except (TypeError, ValueError):
            return None
        if age < 18:
            return "Under 18"
        if age >= 60:
            return "60+"
        lower = (age // 10) * 10
        return f"{lower}-{lower + 9}"

    def _public_note(value: Any) -> str:
        text = _public_text(value, limit=240)
        text = email_pattern.sub("[contact removed]", text)
        text = phone_pattern.sub("[contact removed]", text)
        return text

    def _public_skill(value: Any) -> str | int | float | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return value
        text = _public_text(value, limit=24)
        return text or None

    def _public_status(value: Any) -> str:
        # Unknown and unresolved states fail closed to Review. A missing value
        # must never be interpreted as a confirmed registration in the browser.
        return status_map.get(str(value or "").upper(), "Review")

    def _public_entry_type(value: Any) -> str:
        return {
            "confirmed_team": "Team",
            "four_player_team": "Team",
            "four_player_team_setup_required": "Registration",
            "needs_partner": "Player",
            "pending_partner_request": "Pairing",
        }.get(str(value or "").strip().lower(), "Registration")

    def _public_member(member: dict[str, Any]) -> dict[str, Any]:
        return {
            "display_name": _public_display_name(member.get("display_name")),
            "skill": _public_skill(member.get("skill")),
            "age_bracket": _public_age_bracket(member),
        }

    def _public_combined_rating(
        event: dict[str, Any], entry: dict[str, Any], members: list[dict[str, Any]]
    ) -> float | None:
        if (
            str(event.get("eligibility_mode") or "").strip().upper() != "COMBINED_RATING_CAP"
            or entry.get("entry_type") == "four_player_team"
            or _public_entry_type(entry.get("entry_type")) != "Team"
            or len(members) != 2
        ):
            return None
        ratings = [_optional_float(member.get("skill")) for member in members]
        if any(rating is None or rating <= 0 for rating in ratings):
            return None
        # Match the individual ratings already displayed on the public roster.
        return round(sum(rating for rating in ratings if rating is not None), 2)

    registrations_by_event: list[dict[str, Any]] = []
    confirmed_teams: list[dict[str, Any]] = []
    pending_partner_requests: list[dict[str, Any]] = []
    unresolved_partner_entries: list[dict[str, Any]] = []
    players_needing_partners: list[dict[str, Any]] = []
    partner_board_entries: list[dict[str, Any]] = []
    unique_players: set[tuple[str, str]] = set()
    individual_event_entries: dict[tuple[str, tuple[str, str]], str] = {}
    waitlisted_event_entries: set[str] = set()
    public_board_enabled = _coerce_bool(
        (state.get("settings") or settings or {}).get("partner_board_enabled", False)
    )
    board_event_ids = {
        str(row.get("id") or "")
        for row in (state.get("event_options") or [])
        if str(row.get("id") or "")
        and _coerce_bool(row.get("enabled", True))
        and _coerce_bool(row.get("partner_board_enabled", row.get("public_partner_board", False)))
        and str(row.get("status") or "draft").strip().lower()
        in {"open", "tentative", "confirmed", "published", "active"}
    }
    public_board_by_selection = {
        str(row.get("selection_id") or ""): row
        for row in (state.get("partner_board") or [])
        if public_board_enabled
        and str(row.get("selection_id") or "")
        and _coerce_bool(row.get("show_on_partner_board", False))
        and str(row.get("event_option_id") or "") in board_event_ids
    }
    contact_registration_ids = {
        str(row.get("id") or "")
        for row in (state.get("registrations") or [])
        if str(row.get("id") or "")
        and _coerce_bool(row.get("wants_partner_board_contact", False))
        and str(row.get("status") or "confirmed").strip().upper() not in {"CANCELLED", "WITHDRAWN"}
    }

    for roster in state.get("event_rosters", []):
        event_option_id = str(roster.get("event_option_id") or "")
        event_option = event_lookup.get(event_option_id) or {}
        event_rows: list[tuple[dict[str, Any], tuple[str, int] | None]] = []
        invited_spots: dict[tuple[str, int], dict[str, Any]] = {}

        for entry in roster.get("entries", []):
            source_members = [member or {} for member in (entry.get("members") or [])]
            members = [_public_member(member) for member in source_members]
            if not members:
                continue
            for index, member in enumerate(source_members):
                identity = next(
                    (
                        (field, str(member.get(field) or "").strip())
                        for field in ("player_id", "registration_id", "selection_id")
                        if str(member.get(field) or "").strip()
                    ),
                    ("name", str(members[index].get("display_name") or "").strip().lower()),
                )
                if identity[1]:
                    unique_players.add(identity)
                    # A player may appear in both a pending pairing and their
                    # individual row. Count that player once per event, while
                    # still counting them again in every other event they enter.
                    event_identity = (event_option_id, identity)
                    if event_identity not in individual_event_entries:
                        source = member.get("selection_id") or member.get("registration_id") or "|".join(identity)
                        individual_event_entries[event_identity] = build_public_tournament_reference(
                            tournament_id=str(tournament.get("id") or ""),
                            namespace="roster-player-event",
                            source_id=f"{event_option_id}|{source}",
                        )
                    event_entry_key = individual_event_entries[event_identity]
                    members[index]["event_entry_key"] = event_entry_key
                    if str(entry.get("status") or "").upper() == "WAITLIST":
                        waitlisted_event_entries.add(event_entry_key)

            status = str(entry.get("status") or "").upper()
            selection_ids = sorted(
                str(value).strip()
                for value in (entry.get("source_selection_ids") or [])
                if str(value or "").strip()
            )
            registration_ids = sorted(
                str(value).strip()
                for value in (entry.get("source_registration_ids") or [])
                if str(value or "").strip()
            )
            if (
                status == "REVIEW"
                and entry.get("entry_type") == "four_player_team_setup_required"
                and state.get("four_player_team_schema_available") is not False
                and event_option.get("competition_format") == "FOUR_PLAYER_TEAM"
                and registration_ids
                and all(value in confirmed_registration_ids for value in registration_ids)
            ):
                # The signup is confirmed; the player is waiting for placement.
                # Keep the compiler's draw-readiness blocker unchanged.
                status = "TEAM_INVITATION_PENDING" if entry.get("team_invitation_pending") else "NEEDS_TEAM"
            if status == "REVIEW" and entry.get("open_team_slots"):
                status = "NEEDS_PLAYERS"
            elif status == "REVIEW" and entry.get("awaiting_team_acceptance"):
                status = "AWAITING_TEAM_ACCEPTANCE"
            entry_source = "|".join(selection_ids or registration_ids)
            public_entry_key = build_public_tournament_reference(
                tournament_id=str(tournament.get("id") or ""),
                namespace="roster-entry",
                source_id=entry_source,
            )
            event_row = {
                "public_entry_key": public_entry_key or None,
                "event_day_label": _public_text(roster.get("event_day_label"), limit=120),
                "event_family": _public_text(event_option.get("event_family_label") or roster.get("event_label") or "Event", limit=160),
                "division": _public_text(event_option.get("division_name") or roster.get("event_label") or "Division", limit=160),
                "event_label": _public_text(roster.get("event_label"), limit=160),
                "status": _public_status(status),
                "entry_type": _public_entry_type(entry.get("entry_type")),
                "members": members,
                "combined_rating": _public_combined_rating(event_option, entry, members),
            }
            if entry.get("entry_type") == "four_player_team":
                event_row["team_name"] = _public_note(entry.get("team_name"))
                event_row["open_team_slots"] = entry.get("open_team_slots") or []
                opening = team_opening_key(
                    tournament, settings, days, event_option,
                    str(entry.get("four_player_team_id") or ""), event_row["open_team_slots"],
                )
                if opening and entry.get("accepts_join_requests"):
                    event_row["team_request_key"] = opening
                # Only the sanitized snapshot is public until a player registers.
                event_row["invited_team_members"] = [
                    {"display_name": _public_display_name(name) if "@" not in name else "Player"}
                    for name in entry.get("invited_team_names") or []
                ]
                for index, invitee in enumerate(event_row["invited_team_members"]):
                    invited_spots[(entry["four_player_team_id"], index)] = invitee
            spot = entry.get("pending_team_spot") if status == "TEAM_INVITATION_PENDING" else None
            event_rows.append((event_row, spot))
            if status in {"CONFIRMED", "ADMIN_CONFIRMED"}:
                confirmed_teams.append(event_row)
            elif status == "PENDING_PARTNER_REQUEST":
                pending_partner_requests.append(event_row)
            elif status not in {"NEEDS_PARTNER", "NEEDS_TEAM", "NEEDS_PLAYERS", "TEAM_INVITATION_PENDING", "AWAITING_TEAM_ACCEPTANCE", "WAITLIST"}:
                unresolved_partner_entries.append(event_row)

            if status == "NEEDS_PARTNER":
                primary = members[0] if members else {}
                source_selection_id = selection_ids[0] if selection_ids else str((source_members[0] if source_members else {}).get("selection_id") or "").strip()
                source_registration_id = registration_ids[0] if registration_ids else str((source_members[0] if source_members else {}).get("registration_id") or "").strip()
                board_entry_key = build_public_tournament_reference(
                    tournament_id=str(tournament.get("id") or ""),
                    namespace="partner-board-selection",
                    source_id=source_selection_id,
                )
                player_entry_key = build_public_tournament_reference(
                    tournament_id=str(tournament.get("id") or ""),
                    namespace="partner-board-registration",
                    source_id=source_registration_id,
                )
                needs_partner_row = {
                    "player_name": primary.get("display_name"),
                    "player_entry_key": player_entry_key or None,
                    "board_entry_key": board_entry_key or None,
                    "event_day_label": event_row["event_day_label"],
                    "event_family": event_row["event_family"],
                    "division": event_row["division"],
                    "event_label": event_row["event_label"],
                    "skill": primary.get("skill"),
                    "age_bracket": primary.get("age_bracket"),
                    # Only the explicit partner-board note is public. Generic
                    # roster/registration notes must never be a fallback.
                    "note": _public_note((public_board_by_selection.get(source_selection_id) or {}).get("note")),
                }
                if (
                    source_selection_id in public_board_by_selection
                    and source_registration_id in contact_registration_ids
                ):
                    players_needing_partners.append(dict(needs_partner_row))
                    partner_board_entries.append(dict(needs_partner_row))

        # Resolve after counting so row order cannot change totals. Never hide
        # an ambiguous entry or one whose team could not be rendered.
        for row, spot in event_rows:
            if spot in invited_spots and len(row["members"]) == 1:
                invited_spots[spot].update(row["members"][0])
            else:
                registrations_by_event.append(row)

    unique_partner_player_keys: set[tuple[str, str]] = set()
    for index, row in enumerate(players_needing_partners):
        player_entry_key = str(row.get("player_entry_key") or "").strip()
        board_entry_key = str(row.get("board_entry_key") or "").strip()
        if player_entry_key:
            unique_partner_player_keys.add(("player", player_entry_key))
        elif board_entry_key:
            unique_partner_player_keys.add(("entry", board_entry_key))
        else:
            unique_partner_player_keys.add(("row", str(index)))

    return {
        "registrations_by_event": registrations_by_event,
        "confirmed_teams": confirmed_teams,
        "pending_partner_requests": pending_partner_requests,
        "unresolved_partner_entries": unresolved_partner_entries,
        "players_needing_partners": players_needing_partners,
        "partner_board_entries": partner_board_entries,
        "summary": {
            "total_registrations": int(state.get("summary", {}).get("active_registrations", state.get("summary", {}).get("total_registrations")) or 0),
            "total_players": len(unique_players),
            "total_event_entries": len(individual_event_entries),
            "players_needing_partners": len(unique_partner_player_keys),
            "partner_board_entries": len(partner_board_entries),
            "waitlist": len(waitlisted_event_entries),
        },
    }


def build_public_urls(*, base_url: str, tournament_id: str, registration_slug: str | None = None) -> dict[str, str]:
    tournament_id = str(tournament_id)
    base_url = str(base_url or "").rstrip("/")
    reg_q = f"tournament={registration_slug}" if registration_slug else f"tournament_id={tournament_id}"
    board_q = reg_q
    return {
        "registration": f"{base_url}/?public=1&page=tournament_registration&{reg_q}",
        "roster": f"{base_url}/?public=1&page=tournament_roster&{reg_q}",
        "partner_board": f"{base_url}/?public=1&page=tournament_partner_board&{board_q}",
        "admin_manager": f"{base_url}/?page=tournament_manager&tournament_id={tournament_id}",
        "admin_operations": f"{base_url}/?page=tournaments&tournament_id={tournament_id}",
    }


def registration_is_open(settings: dict[str, Any]) -> tuple[bool, str | None]:
    status = str(settings.get("registration_status") or "draft").lower()
    if status != "open":
        return False, "Registration is not currently open."

    now = datetime.now(timezone.utc)
    open_at = settings.get("registration_open_at")
    close_at = settings.get("registration_close_at")

    if open_at:
        try:
            if datetime.fromisoformat(str(open_at).replace("Z", "+00:00")) > now:
                return False, "Registration has not opened yet."
        except Exception:
            pass
    if close_at:
        try:
            if datetime.fromisoformat(str(close_at).replace("Z", "+00:00")) < now:
                return False, "Registration is closed."
        except Exception:
            pass
    return True, None


def get_registration_by_id(supabase, tournament_id: str, registration_id: str) -> dict[str, Any] | None:
    resp = (
        supabase.table("tournament_registrations")
        .select("*")
        .eq("tournament_id", str(tournament_id))
        .eq("id", str(registration_id))
        .limit(1)
        .execute()
    )
    return _safe_first(resp)


def get_registration_confirmation_bundle(supabase, tournament_id: str, registration_id: str) -> dict[str, Any]:
    tournament_id = str(tournament_id)
    registration_id = str(registration_id)
    tournament = get_tournament_record(supabase, tournament_id) or {}
    settings = get_registration_settings(supabase, tournament_id) or {}
    registration = get_registration_by_id(supabase, tournament_id, registration_id)
    if not registration:
        return {
            "tournament": tournament,
            "settings": settings,
            "registration": None,
            "selections": [],
            "days": [],
            "event_options": [],
            "total_price_usd": 0,
        }
    days = list_registration_days(supabase, tournament_id)
    event_options = list_event_options(supabase, tournament_id)
    selections = _safe_data(
        supabase.table("tournament_registration_selections")
        .select("*")
        .eq("tournament_id", tournament_id)
        .eq("registration_id", registration_id)
        .order("sort_order")
        .execute()
    )
    event_lookup = {str(row.get("id")): row for row in event_options}
    total = 0.0
    for selection in selections:
        event = event_lookup.get(str(selection.get("event_option_id") or "")) or {}
        try:
            total += float(event.get("price_usd") or 0)
        except Exception:
            total += 0.0
    return {
        "tournament": tournament,
        "settings": settings,
        "registration": registration,
        "selections": selections,
        "days": days,
        "event_options": event_options,
        "total_price_usd": total,
    }
