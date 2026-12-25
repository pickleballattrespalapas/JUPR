from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
import uuid
from datetime import date, datetime
from typing import Any
from urllib.parse import urlencode

from jupr_app.domain.player_visibility import is_merged_player
from jupr_app.domain.tournament_four_player_team import TEAM_SLOTS
from jupr_app.domain.tournament_public_references import (
    build_public_tournament_reference,
    public_tournament_reference_matches,
)
from jupr_app.services.tournament_email_sponsor_service import load_tournament_email_sponsors
from jupr_app.config import get_env_or_default
from jupr_app.domain.tournament_age_policy import evaluate_age_eligibility, normalize_age_policy
from jupr_app.domain.tournament_registration_compiler import (
    evaluate_selection_gender_eligibility,
    validate_selection_against_skill,
)
from jupr_app.domain.notifications.smtp_mailer import get_smtp_config_status
from jupr_app.domain.notifications.tournament_registration_confirmation_email import (
    PAYMENT_NOTE,
    build_registration_confirmation_view_model,
    send_tournament_registration_confirmation_email,
)
from jupr_app.domain.tournament_registration_confirmation_tokens import (
    build_registration_confirmation_token,
    verify_registration_confirmation_token,
)
from jupr_app.domain.tournament_registration_repo import (
    get_public_tournament_bundle,
    get_registration_confirmation_bundle,
    get_registration_by_email,
    is_day_enabled,
    list_open_public_tournaments,
    public_event_option_visibility,
    registration_feature_available,
    registration_is_open,
    save_registration,
    stored_registration_status,
)
from jupr_app.services.public_tournament_roster_service import build_public_tournament_roster_projection
from jupr_app.services.public_tournament_commerce_service import (
    build_public_tournament_commerce_catalog,
    build_public_tournament_commerce_order,
    is_tournament_commerce_enabled,
    prepare_public_registration_commerce_transaction,
    require_tournament_commerce_mutation_runtime,
)

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_PUBLIC_SELECTIONS = 8
_PARTNER_IDENTITY_RATING_AGE_FIELDS = (
    "partner_name",
    "partner_email",
    "partner_phone",
    "partner_dupr_id",
    "partner_skill",
    "partner_age",
    "partner_gender",
)

_WOMEN_GENDERS = {"f", "female", "woman", "women", "womens", "girl", "girls"}
_MEN_GENDERS = {"m", "male", "man", "men", "mens", "boy", "boys"}
LOGGER = logging.getLogger(__name__)


class DuplicateTournamentRegistrationError(ValueError):
    """Raised when a public intake must switch to the secure edit-link flow."""


def _mask_email(value: Any) -> str:
    email = _clean_email(value)
    if "@" not in email:
        return "***"
    local, domain = email.split("@", 1)
    if not local:
        return f"***@{domain}"
    return f"{local[0]}***{local[-1:] if len(local) > 1 else ''}@{domain}"


def _json_safe(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _clean_text(value: Any, *, limit: int = 240) -> str:
    text = str(value or "").replace("<", "").replace(">", "").strip()
    return text[:limit]


def _clean_email(value: Any) -> str:
    return _clean_text(value, limit=320).lower()


def _safe_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except Exception:
        return None
    if not math.isfinite(numeric) or not numeric.is_integer():
        return None
    return int(numeric)


def _safe_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except Exception:
        return None
    return numeric if math.isfinite(numeric) else None


def _safe_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "on"}


def _safe_rows(response: Any) -> list[dict[str, Any]]:
    try:
        return [dict(row) for row in (response.data or [])]
    except Exception:
        return []


def _canonical_registration_skill(
    rating_value: Any,
    legacy_skill_value: Any,
) -> float | None:
    """Normalize one discipline without borrowing the other discipline's rating."""

    rating = _safe_float(rating_value)
    if rating is not None:
        # JUPR stores official ratings as Elo (roughly 1,200 == 3.0 skill).
        canonical = rating / 400.0 if rating > 10 else rating
        if 1.0 <= canonical <= 7.0:
            return canonical
    legacy_skill = _safe_float(legacy_skill_value)
    if legacy_skill is not None and 1.0 <= legacy_skill <= 7.0:
        return legacy_skill
    return None


def _has_official_singles_history(row: dict[str, Any]) -> bool:
    matches_played = _safe_int(row.get("singles_matches_played"))
    return matches_played is not None and matches_played > 0


def _canonical_player_skills(row: dict[str, Any]) -> tuple[float | None, float | None]:
    """Return independent doubles and singles ratings for registration."""

    return (
        _canonical_registration_skill(row.get("rating"), row.get("doubles_skill")),
        _canonical_registration_skill(
            (
                row.get("singles_rating")
                if _has_official_singles_history(row)
                else None
            ),
            None,
        ),
    )


def _public_registration_player(row: dict[str, Any]) -> dict[str, Any]:
    doubles_skill, singles_skill = _canonical_player_skills(row)
    return {
        "id": str(row.get("id") or ""),
        "display_name": _clean_text(row.get("display_name") or row.get("name") or "Player", limit=160),
        "dupr_id": _clean_text(row.get("dupr_id"), limit=80),
        "doubles_skill": doubles_skill,
        "singles_skill": singles_skill,
    }


def _normalized_name(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join("".join(char if char.isalnum() else " " for char in text).split())


def _player_full_name(row: dict[str, Any]) -> str:
    first = _clean_text(row.get("first_name"), limit=80)
    last = _clean_text(row.get("last_name"), limit=80)
    return " ".join(part for part in (first, last) if part) or _clean_text(
        row.get("display_name") or row.get("name"), limit=160
    )


def _player_is_registration_candidate(row: dict[str, Any]) -> bool:
    # Inactivity records recent play, not whether an existing player can return
    # for a tournament. Merge operations retain their source row with this name
    # marker; never offer that retired identity, even through an alias or email.
    return not is_merged_player(row)


def _profile_candidates(
    supabase: Any,
    *,
    club_id: str,
    first_name: Any,
    last_name: Any,
    email: Any,
    allow_partial_name: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Return bounded public-safe suggestions, optionally including partial names.

    This is a discovery hint, not proof of identity. Public intake never persists
    the returned player id; tournament staff must verify and link the profile.
    """

    try:
        if allow_partial_name:
            # A club can exceed the API's per-request row cap. Do not silently
            # exclude later players from partner discovery.
            rows = []
            offset = 0
            while True:
                page = _safe_rows(
                    supabase.table("players").select("*")
                    .eq("club_id", str(club_id)).order("id")
                    .range(offset, offset + 499).execute()
                )
                rows.extend(page)
                if len(page) < 500:
                    break
                offset += len(page)
        else:
            rows = _safe_rows(
                supabase.table("players")
                .select("*")
                .eq("club_id", str(club_id))
                .limit(2000)
                .execute()
            )
    except Exception:
        rows = []
    candidate_rows = [row for row in rows if _player_is_registration_candidate(row)]
    clean_email = _clean_email(email)
    email_matches = [row for row in candidate_rows if clean_email and _clean_email(row.get("email")) == clean_email]
    if email_matches:
        match_kind = "email_exact"
        matches = email_matches
    else:
        requested_name = _normalized_name(
            " ".join(
                part
                for part in (_clean_text(first_name, limit=80), _clean_text(last_name, limit=80))
                if part
            )
        )
        matches = [
            row
            for row in candidate_rows
            if requested_name and _normalized_name(_player_full_name(row)) == requested_name
        ]
        match_kind = "name_exact" if matches else "none"
        if allow_partial_name:
            def names(row: dict[str, Any]) -> set[str]:
                return {
                    _normalized_name(_player_full_name(row)),
                    _normalized_name(row.get("display_name")),
                    _normalized_name(row.get("name")),
                } - {""}

            matches = [row for row in candidate_rows if requested_name and requested_name in names(row)]
            match_kind = "name_exact" if matches else "none"
            if not matches and len(requested_name.replace(" ", "")) >= 2:
                terms = requested_name.split()
                matches = [
                    row for row in candidate_rows
                    if any(all(term in name for term in terms) for name in names(row))
                ]
                match_kind = "name_partial" if matches else "none"
                # Favor the beginning of a first/last name, then other substrings.
                matches.sort(key=lambda row: (
                    not any(all(any(word.startswith(term) for word in name.split()) for term in terms) for name in names(row)),
                    _normalized_name(row.get("display_name") or row.get("name") or _player_full_name(row)),
                    str(row.get("id") or ""),
                ))

    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in matches:
        candidate = _public_registration_player(row)
        candidate_id = str(candidate.get("id") or "")
        if not candidate_id or candidate_id in seen:
            continue
        seen.add(candidate_id)
        candidates.append(candidate)
        if len(candidates) >= (8 if match_kind == "name_partial" else 3):
            break
    return match_kind, candidates


def _list_public_registration_players(supabase: Any, *, club_id: str) -> list[dict[str, Any]]:
    try:
        rows = _safe_rows(
            supabase.table("players")
            .select("*")
            .eq("club_id", str(club_id))
            .limit(2000)
            .execute()
        )
    except Exception:
        rows = []
    players = [_public_registration_player(row) for row in rows if _player_is_registration_candidate(row)]
    players.sort(key=lambda row: (str(row.get("display_name") or "").lower(), str(row.get("id") or "")))
    return players


def _get_club_player(
    supabase: Any,
    *,
    club_id: str,
    player_id: Any,
    require_active: bool = False,
) -> dict[str, Any] | None:
    # Retain the legacy argument for edit-service callers. Activity only affects
    # leaderboards; club scope and merge state determine identity availability.
    clean_id = _clean_text(player_id, limit=160)
    if not clean_id:
        return None
    try:
        rows = _safe_rows(
            supabase.table("players")
            .select("*")
            .eq("club_id", str(club_id))
            .eq("id", clean_id)
            .limit(1)
            .execute()
        )
    except Exception:
        rows = []
    player = rows[0] if rows else None
    if not player:
        raise ValueError("The selected JUPR player profile was not found in this club.")
    if is_merged_player(player):
        raise ValueError("The selected JUPR player profile was merged. Choose the remaining profile.")
    return player


def _normalized_gender(value: Any) -> str:
    text = re.sub(r"[^a-z]", "", str(value or "").strip().lower())
    if text in _WOMEN_GENDERS:
        return "WOMEN"
    if text in _MEN_GENDERS:
        return "MEN"
    return "OTHER" if text else ""


def _event_label(event: dict[str, Any]) -> str:
    return _clean_text(event.get("division_name") or event.get("label") or "Division", limit=160)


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


def _normalized_public_age_policy(event: dict[str, Any]) -> dict[str, Any]:
    rules = _age_rules_mapping(event.get("age_rules"))
    mode = _clean_text(event.get("age_mode") or rules.get("mode") or "ALL_AGES", limit=40).upper()
    if mode in {"", "OPEN", "ALL", "ALL AGES", "ALL_AGES"}:
        mode = "ALL_AGES"
    return normalize_age_policy(
        {
            **rules,
            "mode": mode,
            "label": _clean_text(
                event.get("age_label") or rules.get("label") or rules.get("age_label"),
                limit=80,
            ),
        }
    )


def _validate_age_eligibility(
    *,
    event: dict[str, Any],
    selection: dict[str, Any],
    player_profile: dict[str, Any],
) -> None:
    result = evaluate_age_eligibility(
        policy=_normalized_public_age_policy(event),
        player_age=_safe_float(player_profile.get("age")),
        partner_age=_safe_float(selection.get("partner_age")),
        participant_type=_clean_text(
            event.get("event_type") or event.get("participant_type") or "GENDER_DOUBLES",
            limit=40,
        ),
    )
    status = str(result.get("status") or "ELIGIBLE").upper()
    if status == "ELIGIBLE":
        return
    partner_mode = _clean_text(selection.get("partner_mode") or "NONE", limit=40).upper()
    missing_fields = {str(value) for value in (result.get("missing_fields") or [])}
    if status == "MISSING_DATA" and partner_mode == "NEEDS_PARTNER" and missing_fields <= {"partner age"}:
        # A player looking for a partner may register provisionally. The future
        # partner's age determines the team's final preferred age placement.
        return
    raise ValueError(
        f"{_event_label(event)}: "
        f"{_clean_text(result.get('issue') or 'Age eligibility requirements were not met.', limit=500)}"
    )


def _validate_gender_eligibility(
    *,
    event: dict[str, Any],
    player_gender: Any,
    partner_mode: str,
    partner_gender: Any = None,
) -> None:
    selection = {"partner_mode": partner_mode}
    partner = {"gender": partner_gender} if partner_gender not in (None, "") else None
    result = evaluate_selection_gender_eligibility(
        event=event,
        selection=selection,
        player={"gender": player_gender},
        partner=partner,
    )
    status = str(result.get("status") or "ELIGIBLE").upper()
    if status == "ELIGIBLE":
        return
    if result.get("issue_type") == "GENDER_NOT_ELIGIBLE":
        # Accept the entry without changing anyone's gender. Admin-only review
        # is derived from the saved pair. Confirmed entries can enter a draw
        # without a second approval unless an administrator explicitly declines.
        return
    missing_fields = {str(value) for value in (result.get("missing_fields") or [])}
    if status == "MISSING_DATA" and str(partner_mode or "").upper() == "NEEDS_PARTNER" and missing_fields <= {"partner gender"}:
        # A player looking for a partner may register provisionally. The future
        # partner must satisfy the Division's gender rule before final pairing.
        return
    label = _event_label(event)
    raise ValueError(
        f"{label}: "
        f"{_clean_text(result.get('issue') or 'Gender eligibility requirements were not met.', limit=500)}"
    )


def _event_family_key(event: dict[str, Any]) -> tuple[str, str]:
    day_id = _clean_text(event.get("registration_day_id"), limit=160)
    family = " ".join(
        _clean_text(event.get("event_family_label") or event.get("label") or "Event", limit=160)
        .lower()
        .split()
    )
    return day_id, family


def _public_tournament(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if not row:
        return None
    return {
        "id": str(row.get("id") or ""),
        "name": _clean_text(row.get("name") or "Tournament"),
        "status": _clean_text(row.get("status")),
        "start_date": _json_safe(row.get("start_date")),
        "end_date": _json_safe(row.get("end_date")),
        "event_tags": row.get("event_tags") if isinstance(row.get("event_tags"), dict) else None,
    }


def _public_settings(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if not row:
        return None
    return {
        "registration_slug": _clean_text(row.get("registration_slug"), limit=120),
        "registration_status": _clean_text(row.get("registration_status") or "draft", limit=40).lower(),
        "registration_open_at": _json_safe(row.get("registration_open_at")),
        "registration_close_at": _json_safe(row.get("registration_close_at")),
        "waitlist_enabled": _safe_bool(row.get("waitlist_enabled")),
        "partner_board_enabled": _safe_bool(row.get("partner_board_enabled")),
        "rules_markdown": _clean_text(row.get("rules_markdown"), limit=4000),
        "refund_policy_markdown": _clean_text(row.get("refund_policy_markdown"), limit=4000),
        "weather_policy_markdown": _clean_text(row.get("weather_policy_markdown"), limit=4000),
        "sponsor_markdown": _clean_text(row.get("sponsor_markdown"), limit=4000),
        "location_name": _clean_text(row.get("location_name"), limit=240),
        "venue_address": _clean_text(row.get("venue_address"), limit=500),
        "venue_directions": _clean_text(row.get("venue_directions"), limit=2000),
        "timezone": _clean_text(row.get("timezone") or "America/Mazatlan", limit=120),
    }


def _public_day(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(row.get("id") or ""),
        "label": _clean_text(row.get("label") or "Day", limit=120),
        "event_date": _json_safe(row.get("event_date")),
        "sort_order": _safe_int(row.get("sort_order")) or 0,
        "enabled": is_day_enabled(row),
    }


def _public_event(row: dict[str, Any], *, registration_open: bool) -> dict[str, Any]:
    visibility = public_event_option_visibility(row)
    event_format = row.get("event_format_override") or row.get("event_format_default")
    scoring = row.get("scoring_override") or row.get("scoring_default")
    return {
        "id": str(row.get("id") or ""),
        "registration_day_id": str(row.get("registration_day_id") or ""),
        "scheduled_day_ids": [
            _clean_text(value, limit=160)
            for value in (
                row.get("scheduled_day_ids")
                if isinstance(row.get("scheduled_day_ids"), list)
                else []
            )
            if _clean_text(value, limit=160)
        ]
        or [str(row.get("registration_day_id") or "")],
        "label": _clean_text(row.get("label") or row.get("division_name") or "Division", limit=160),
        "event_family_label": _clean_text(row.get("event_family_label") or row.get("label") or "Event", limit=160),
        "division_name": _clean_text(row.get("division_name") or row.get("label") or "Division", limit=160),
        "event_type": _clean_text(row.get("event_type"), limit=40),
        "gender_restriction": _clean_text(row.get("gender_restriction") or "ANY", limit=40),
        "skill_label": _clean_text(row.get("skill_label"), limit=80),
        "age_label": _clean_text(row.get("age_label"), limit=80),
        "skill_mode": _clean_text(row.get("skill_mode"), limit=80),
        "age_mode": _clean_text(row.get("age_mode"), limit=80),
        "age_rules": row.get("age_rules"),
        "event_format": _clean_text(event_format, limit=120),
        "scoring": _clean_text(scoring, limit=120),
        "capacity_teams": _safe_int(row.get("capacity_teams")),
        "price_usd": _safe_float(row.get("price_usd")),
        "partner_required": _safe_bool(row.get("partner_required")),
        "partner_board_enabled": _safe_bool(row.get("partner_board_enabled", row.get("public_partner_board"))),
        "waitlist_enabled": _safe_bool(row.get("waitlist_enabled", True)),
        "eligibility_mode": _clean_text(
            row.get("eligibility_mode") or "STANDARD", limit=40
        ),
        "skill_min_rating": _safe_float(row.get("skill_min_rating")),
        "skill_max_rating": _safe_float(row.get("skill_max_rating")),
        "combined_rating_cap": _safe_float(row.get("combined_rating_cap")),
        "rating_source_policy": _clean_text(
            row.get("rating_source_policy"), limit=80
        ),
        "rating_review_timing": _clean_text(
            row.get("rating_review_timing"), limit=80
        ),
        "competition_format": _clean_text(
            row.get("competition_format") or "STANDARD", limit=40
        ),
        "team_roster_size": _safe_int(row.get("team_roster_size")),
        "team_gender_rule": _clean_text(row.get("team_gender_rule"), limit=80),
        "team_tiebreak_mode": _clean_text(
            row.get("team_tiebreak_mode"), limit=40
        ),
        "team_playoff_format": _clean_text(
            row.get("team_playoff_format"), limit=80
        ),
        "team_allow_substitutes": _safe_bool(
            row.get("team_allow_substitutes")
        ),
        "status": _clean_text(row.get("status") or "draft", limit=40).lower(),
        "visibility": visibility,
        "selectable": bool(registration_open and visibility == "selectable"),
    }


def _open_tournament_choices(supabase: Any, *, club_id: str) -> list[dict[str, Any]]:
    choices = []
    for item in list_open_public_tournaments(supabase, str(club_id)):
        tournament = _public_tournament(item.get("tournament") or {})
        settings = _public_settings(item.get("settings") or {})
        if tournament and settings:
            registration_open, closed_reason = registration_is_open(item.get("settings") or {})
            choices.append({
                "tournament": tournament,
                "settings": settings,
                "registration_open": bool(registration_open),
                "registration_closed_reason": closed_reason,
            })
    return choices


def _public_web_base_url(public_base_url: str | None = None) -> str:
    """Return an explicitly configured Next.js origin.

    Do not inherit ``get_public_base_url()`` here: its localhost:8501 default
    and ``JUPR_PUBLIC_BASE_URL`` compatibility value belong to the Streamlit
    surface. Confirmation email links must either target the Next.js site or
    fail visibly after the registration has been saved.
    """

    for candidate in (
        public_base_url,
        get_env_or_default("JUPR_WEB_BASE_URL"),
        get_env_or_default("STAGING_WEB_BASE_URL"),
        get_env_or_default("NEXT_PUBLIC_JUPR_WEB_BASE_URL"),
    ):
        value = str(candidate or "").strip().rstrip("/")
        if value:
            return value
    return ""


def _confirmation_page_url(
    *,
    club_slug: str,
    confirmation_token: str,
    email_status: str | None = None,
    public_base_url: str | None = None,
) -> str:
    query = {"confirmation_token": str(confirmation_token)}
    if email_status:
        query["email_status"] = str(email_status)
    return (
        f"{_public_web_base_url(public_base_url)}/clubs/{club_slug}/"
        f"tournament-registration/confirmation?{urlencode(query)}"
    )


def _roster_page_url(
    *,
    club_slug: str,
    tournament_id: str,
    registration_slug: str | None,
    public_base_url: str | None = None,
) -> str:
    query = {
        "tournament": str(registration_slug)
    } if registration_slug else {"tournament_id": str(tournament_id)}
    return (
        f"{_public_web_base_url(public_base_url)}/clubs/{club_slug}/"
        f"tournament-roster?{urlencode(query)}"
    )


def build_registration_confirmation_delivery(
    supabase: Any,
    *,
    club_id: str,
    club_slug: str,
    tournament_id: str,
    registration_id: str,
    public_base_url: str | None = None,
    send_email: bool = True,
) -> dict[str, Any]:
    """Build signed confirmation access and attempt email after persistence.

    This function is deliberately called only after `save_registration` returns.
    A token/config/mail failure therefore cannot roll back or disguise a saved
    registration.
    """

    try:
        bundle = get_registration_confirmation_bundle(
            supabase,
            str(tournament_id),
            str(registration_id),
        )
    except Exception:
        LOGGER.exception("Tournament registration was saved but confirmation details could not be loaded")
        return {
            "confirmation_available": False,
            "confirmation_token": None,
            "email_delivery": {
                "status": "failed",
                "message": "We saved your registration but couldn’t open the confirmation page. Contact the organizer before trying again.",
            },
        }
    registration = bundle.get("registration") or {}
    tournament = bundle.get("tournament") or {}
    settings = bundle.get("settings") or {}
    if not registration or str(tournament.get("club_id") or club_id) != str(club_id):
        return {
            "confirmation_available": False,
            "confirmation_token": None,
            "email_delivery": {
                "status": "failed",
                "message": "We saved your registration but couldn’t open the confirmation page. Contact the organizer before trying again.",
            },
        }

    try:
        token = build_registration_confirmation_token(
            tournament_id=str(tournament_id),
            registration_id=str(registration_id),
            email=_clean_email(registration.get("email")),
        )
    except Exception:
        LOGGER.exception("Unable to create a tournament registration confirmation token")
        return {
            "confirmation_available": False,
            "confirmation_token": None,
            "email_delivery": {
                "status": "failed",
                "message": "We saved your registration but couldn’t open the confirmation page. Contact the organizer before trying again.",
            },
        }

    if not send_email:
        return {
            "confirmation_available": True,
            "confirmation_token": token,
            "email_delivery": {
                "status": "already_completed",
                "message": "Your registration is already saved.",
            },
        }

    web_base = _public_web_base_url(public_base_url)
    if not web_base:
        return {
            "confirmation_available": True,
            "confirmation_token": token,
            "email_delivery": {
                "status": "failed",
                "message": "Your registration was saved, but we couldn’t send the confirmation email.",
            },
        }

    try:
        smtp_status = get_smtp_config_status()
        confirmation_url = _confirmation_page_url(
            club_slug=str(club_slug),
            confirmation_token=token,
            public_base_url=web_base,
        )
        roster_url = _roster_page_url(
            club_slug=str(club_slug),
            tournament_id=str(tournament_id),
            registration_slug=_clean_text(settings.get("registration_slug"), limit=120) or None,
            public_base_url=web_base,
        )
        view_model = build_registration_confirmation_view_model(
            tournament=tournament,
            registration=registration,
            selections=bundle.get("selections") or [],
            days=bundle.get("days") or [],
            event_options=bundle.get("event_options") or [],
            commerce_order=(
                build_public_tournament_commerce_order(
                    supabase,
                    club_id=str(club_id),
                    tournament_id=str(tournament_id),
                    registration_id=str(registration_id),
                )
                if is_tournament_commerce_enabled()
                else None
            ),
            confirmation_url=confirmation_url,
            roster_url=roster_url,
            sender_from_name=smtp_status.get("from_name"),
            sender_from_email=smtp_status.get("from_email"),
        )
        send_result = send_tournament_registration_confirmation_email(
            view_model=view_model,
            email_sponsors=load_tournament_email_sponsors(supabase, club_id=str(club_id), tournament_id=str(tournament_id)),
        )
        status = _clean_text(send_result.get("status"), limit=40) or "sent"
        message = {
            "dry_run": "Your registration was saved.",
            "staging_redirect": "Your registration was saved.",
            "sent": "Registration was saved and the confirmation email was sent.",
        }.get(status, "Your registration was saved.")
    except Exception:
        LOGGER.exception("Tournament registration was saved but confirmation email failed")
        status = "failed"
        message = "Registration was saved, but the confirmation email could not be sent."

    return {
        "confirmation_available": True,
        "confirmation_token": token,
        "email_delivery": {"status": status, "message": message},
    }


def build_public_tournament_registration_page(
    supabase: Any,
    *,
    club_id: str,
    tournament_id: str | None = None,
    registration_slug: str | None = None,
) -> dict[str, Any]:
    available, detail = registration_feature_available(supabase)
    if not available:
        return {
            "available": False,
            "setup_error": detail,
            "tournaments": [],
            "tournament": None,
            "settings": None,
            "registration_open": False,
            "registration_closed_reason": "Registration is not configured.",
            "days": [],
            "events": [],
            "players": [],
            "roster_summary": None,
        }

    slug = _clean_text(registration_slug, limit=120)
    tid = _clean_text(tournament_id, limit=120)
    open_choices = _open_tournament_choices(supabase, club_id=str(club_id))
    if not slug and not tid and open_choices:
        tid = str(open_choices[0]["tournament"].get("id") or "")

    tournament, settings, days_raw, events_raw = get_public_tournament_bundle(
        supabase,
        club_id=str(club_id),
        tournament_id=tid or None,
        registration_slug=slug or None,
    )
    if not tournament or not settings:
        return {
            "available": True,
            "setup_error": None,
            "tournaments": open_choices,
            "tournament": None,
            "settings": None,
            "registration_open": False,
            "registration_closed_reason": "No open tournament registration was found.",
            "days": [],
            "events": [],
            "players": [],
            "roster_summary": None,
        }

    registration_open, closed_reason = registration_is_open(settings)
    public_days = [_public_day(row) for row in days_raw if is_day_enabled(row)]
    public_day_ids = {row["id"] for row in public_days}
    public_events = [
        _public_event(row, registration_open=registration_open)
        for row in events_raw
        if str(row.get("registration_day_id") or "") in public_day_ids and public_event_option_visibility(row) != "hidden"
    ]
    public_events.sort(key=lambda item: (item.get("registration_day_id") or "", str(item.get("event_family_label") or ""), str(item.get("division_name") or "")))

    roster_state = build_public_tournament_roster_projection(supabase, tournament, settings, days_raw, events_raw)
    commerce = None
    if is_tournament_commerce_enabled() and registration_open:
        commerce = build_public_tournament_commerce_catalog(
            supabase,
            club_id=str(club_id),
            tournament_id=str(tournament.get("id") or ""),
        )
    return {
        "available": True,
        "setup_error": None,
        "tournaments": open_choices,
        "tournament": _public_tournament(tournament),
        "settings": _public_settings(settings),
        "registration_open": bool(registration_open),
        "registration_closed_reason": closed_reason,
        "days": public_days,
        "events": public_events,
        # Public intake does not establish player identity, so it must not expose
        # the club's player directory. A token-gated edit may add only its single
        # already-linked player to this otherwise-empty collection.
        "players": [],
        "roster_summary": roster_state.get("summary") if isinstance(roster_state, dict) else None,
        "commerce": commerce,
    }


def _invited_team_events(
    supabase: Any, tournament_id: str, events: list[dict[str, Any]],
    *, email: str, name: str, member_id: str,
) -> list[str]:
    """Suggest public divisions only. This lookup grants no membership or access."""
    selectable = {
        event["id"] for event in events
        if event.get("selectable") and event.get("competition_format") == "FOUR_PLAYER_TEAM"
    }
    if not selectable:
        return []
    pending = _safe_rows(
        supabase.table("tournament_four_player_team_members")
        .select("id,team_id,event_option_id,slot,registration_id,invited_email,display_name_snapshot")
        .eq("tournament_id", tournament_id).eq("status", "INVITED").execute()
    )
    # The private link identifies a specific slot even if the captain used a
    # nickname. Ordinary signup must also match the name, never a name alone.
    candidates = [
        row for row in pending
        if row.get("event_option_id") in selectable and row.get("slot") in TEAM_SLOTS
        and not row.get("registration_id") and _clean_email(row.get("invited_email")) == email
        and (str(row.get("id")) == member_id if member_id else
             _normalized_name(row.get("display_name_snapshot")) == _normalized_name(name))
    ]
    if not candidates:
        return []
    teams = _safe_rows(
        supabase.table("tournament_four_player_teams").select("id,event_option_id,status")
        .eq("tournament_id", tournament_id).in_("id", [row["team_id"] for row in candidates]).execute()
    )
    active = {
        (team["id"], team["event_option_id"]) for team in teams
        if team.get("status") in {"FORMING", "REVIEW_REQUIRED", "WAITLIST", "CONFIRMED", "INELIGIBLE"}
    }
    return sorted({
        row["event_option_id"] for row in candidates
        if (row["team_id"], row["event_option_id"]) in active
    })


def resolve_public_tournament_registration_profile(
    supabase: Any,
    *,
    club_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Preflight the first registration step without trusting browser identity.

    Existing tournament emails enter verified edit recovery before profile or
    event selection. New entrants receive public-safe profile suggestions and
    remain unlinked until staff verify the player relationship.
    """

    if _clean_text(payload.get("website")):
        raise ValueError("Unable to continue registration.")
    email = _clean_email(payload.get("email"))
    if not email or not _EMAIL_RE.match(email):
        raise ValueError("A valid email is required.")
    first_name = _clean_text(payload.get("first_name"), limit=80)
    last_name = _clean_text(payload.get("last_name"), limit=80)
    if not first_name or not last_name:
        raise ValueError("First and last name are required.")
    page = build_public_tournament_registration_page(
        supabase,
        club_id=str(club_id),
        tournament_id=_clean_text(payload.get("tournament_id"), limit=120) or None,
        registration_slug=_clean_text(payload.get("registration_slug"), limit=120) or None,
    )
    if not page.get("available"):
        raise ValueError("Tournament registration is not configured.")
    tournament = page.get("tournament") or {}
    tournament_id = str(tournament.get("id") or "").strip()
    if not tournament_id:
        raise ValueError("Tournament registration was not found.")

    # Age, gender, rating and event choices are editable details, not identity.
    # The normalized email is the tournament registration key; a name/profile
    # match alone must never redirect recovery to a different email address.
    if get_registration_by_email(supabase, tournament_id, email):
        raise DuplicateTournamentRegistrationError(
            "You’re already registered with this email. Request an edit link to make changes."
        )

    age = _validated_age(payload.get("age"), label="Age")
    if age is None:
        raise ValueError("Age is required.")
    gender = _clean_text(payload.get("gender"), limit=40)
    if not gender:
        raise ValueError("Gender is required.")

    if not page.get("registration_open"):
        return {
            "ok": True,
            "status": "closed",
            "can_start_new": False,
            "registration_open": False,
            "registration_closed_reason": page.get("registration_closed_reason"),
            "masked_email": _mask_email(email),
            "profile_match_kind": "none",
            "profile_candidates": [],
            "profile_policy": {
                "linkage": "staff_review_required",
                "public_submission_links_player": False,
            },
            "message": str(page.get("registration_closed_reason") or "Registration is not open."),
        }

    match_kind, candidates = _profile_candidates(
        supabase,
        club_id=str(club_id),
        first_name=first_name,
        last_name=last_name,
        email=email,
        allow_partial_name=True,
    )
    return {
        "ok": True,
        "status": "ready",
        "can_start_new": True,
        "registration_open": True,
        "registration_closed_reason": None,
        "masked_email": _mask_email(email),
        "profile_match_kind": match_kind,
        "profile_candidates": candidates,
        "invited_team_event_ids": _invited_team_events(
            supabase, tournament_id, page.get("events") or [],
            email=email, name=f"{first_name} {last_name}",
            member_id=_clean_text(payload.get("team_invitation_member_id"), limit=120),
        ),
        "profile_policy": {
            "linkage": "staff_review_required",
            "public_submission_links_player": False,
        },
        "message": (
            "Is this you? Choose a profile below, or continue without one."
            if candidates
            else "We didn’t find a matching player profile. You can still continue."
        ),
    }


def _partner_registration_rows(supabase: Any, *, tournament_id: str) -> list[dict[str, Any]]:
    """Read only this tournament; never truncate a later registered partner."""
    rows: list[dict[str, Any]] = []
    while True:
        page = _safe_rows(supabase.table("tournament_registrations")
                         .select("id,tournament_id,player_id,display_name,first_name,last_name,email,age,gender,doubles_skill,status")
                         .eq("tournament_id", str(tournament_id)).order("id")
                         .range(len(rows), len(rows) + 499).execute())
        rows.extend(page)
        if len(page) < 500:
            break
    return [row for row in rows if str(row.get("status") or "").strip().upper() not in {"CANCELLED", "CANCELED", "WITHDRAWN"}]


def _partner_registration_name(row: dict[str, Any]) -> str:
    return _clean_text(row.get("display_name") or " ".join(
        str(row.get(key) or "") for key in ("first_name", "last_name")
    ), limit=160)


def _with_registered_partners(
    supabase: Any, *, club_id: str, tournament_id: str, name: str, email: str,
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Offer existing registrations without disclosing contact or demographics.

    The opaque reference selects a partner; it never authorizes editing their
    registration or establishes the requesting player's club-profile identity.
    """
    rows = _partner_registration_rows(supabase, tournament_id=tournament_id)
    result = [dict(candidate) for candidate in candidates]
    used: set[str] = set()
    registration_by_candidate: dict[str, dict[str, Any]] = {}

    def attach(candidate: dict[str, Any], registration: dict[str, Any]) -> None:
        registration_by_candidate[str(candidate["id"])] = registration
        used.add(str(registration["id"]))

    def hydrate(candidate: dict[str, Any], registration: dict[str, Any]) -> None:
        profile = build_tournament_registration_player_profile(
            supabase, club_id=club_id, registration=registration,
        )
        key = build_public_tournament_reference(tournament_id=tournament_id,
                                               namespace="partner-registration", source_id=str(registration["id"]))
        candidate["registered_partner"] = {
            "key": key,
            "has_email": bool(_EMAIL_RE.match(_clean_email(profile.get("email")))),
            "has_age": profile.get("age") is not None,
            "has_gender": bool(profile.get("gender")),
        }
        if profile.get("doubles_skill") is not None:
            candidate["doubles_skill"] = profile["doubles_skill"]

    for candidate in result:
        matches = [row for row in rows if row.get("player_id") not in (None, "")
                   and str(row["player_id"]) == str(candidate["id"])]
        if not matches:
            same_name_candidates = [other for other in result if _normalized_name(other["display_name"]) == _normalized_name(candidate["display_name"])]
            if len(same_name_candidates) == 1:
                matches = [row for row in rows if row.get("player_id") in (None, "")
                           and _normalized_name(_partner_registration_name(row)) == _normalized_name(candidate["display_name"])]
        if len(matches) == 1:
            attach(candidate, matches[0])

    terms = _normalized_name(name).split()
    if len("".join(terms)) >= 2:
        for row in rows:
            if str(row["id"]) in used:
                continue
            display_name = _partner_registration_name(row)
            if not display_name or not (all(term in _normalized_name(display_name) for term in terms)
                                        or (email and _clean_email(row.get("email")) == email)):
                continue
            # Registrations without a club profile must also be selectable.
            key = build_public_tournament_reference(tournament_id=tournament_id,
                                                   namespace="partner-registration", source_id=str(row["id"]))
            candidate = {"id": key, "display_name": display_name, "doubles_skill": row.get("doubles_skill"), "singles_skill": None}
            attach(candidate, row)
            result.append(candidate)
    # Exact names take precedence; multiple exact names still require a choice.
    exact = [candidate for candidate in result if _normalized_name(candidate["display_name"]) == _normalized_name(name)]
    selected = (exact or result)[:8]
    for candidate in selected:
        registration = registration_by_candidate.get(str(candidate["id"]))
        if registration:
            hydrate(candidate, registration)
    return selected


def resolve_public_tournament_partner_profile(
    supabase: Any,
    *,
    club_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Find public-safe partner suggestions without creating or linking a player.

    Unlike the registrant preflight, a partner may already be registered. Their
    contact and demographic values are neither returned nor changed by lookup.
    """
    if _clean_text(payload.get("website")):
        raise ValueError("Unable to look up a partner profile.")
    name = _clean_text(payload.get("name"), limit=160)
    email = _clean_email(payload.get("email"))
    if not name:
        raise ValueError("Enter part of your partner's first or last name.")
    if email and not _EMAIL_RE.match(email):
        raise ValueError("Enter a valid partner email address.")
    page = build_public_tournament_registration_page(
        supabase,
        club_id=str(club_id),
        tournament_id=_clean_text(payload.get("tournament_id"), limit=120) or None,
        registration_slug=_clean_text(payload.get("registration_slug"), limit=120) or None,
    )
    if not page.get("available"):
        raise ValueError("Tournament registration is not configured.")
    if not page.get("registration_open"):
        raise ValueError(str(page.get("registration_closed_reason") or "Registration is not open."))
    first_name, _, last_name = name.partition(" ")
    match_kind, candidates = _profile_candidates(
        supabase, club_id=str(club_id), first_name=first_name,
        last_name=last_name, email=email, allow_partial_name=True,
    )
    candidates = _with_registered_partners(
        supabase, club_id=str(club_id), tournament_id=str(page["tournament"]["id"]),
        name=name, email=email, candidates=candidates,
    )
    if candidates and match_kind != "email_exact":
        match_kind = "name_exact" if all(_normalized_name(row["display_name"]) == _normalized_name(name) for row in candidates) else "name_partial"
    return {
        "ok": True,
        "profile_match_kind": match_kind,
        "profile_candidates": candidates,
        "profile_policy": {
            "linkage": "staff_review_required",
            "public_submission_links_player": False,
        },
    }


def _validate_submit_payload(payload: dict[str, Any]) -> None:
    if _clean_text(payload.get("website")):
        raise ValueError("Unable to submit registration.")
    if not _safe_bool(payload.get("terms_accepted")):
        raise ValueError("Please confirm the tournament policies before submitting.")
    email = _clean_email(payload.get("email"))
    if not email or not _EMAIL_RE.match(email):
        raise ValueError("A valid email is required.")
    display_name = _clean_text(payload.get("display_name") or " ".join(part for part in [payload.get("first_name"), payload.get("last_name")] if _clean_text(part)))
    if not display_name:
        raise ValueError("Player name is required.")
    if _safe_bool(payload.get("_require_demographics")):
        if _validated_age(payload.get("age"), label="Age") is None:
            raise ValueError("Age is required.")
        if not _clean_text(payload.get("gender"), limit=40):
            raise ValueError("Gender is required.")
    selections = payload.get("selections") or []
    if not isinstance(selections, list) or not selections:
        raise ValueError("Select at least one event.")
    if len(selections) > MAX_PUBLIC_SELECTIONS:
        raise ValueError(f"Select no more than {MAX_PUBLIC_SELECTIONS} events.")


def _clean_selection(selection: dict[str, Any]) -> dict[str, Any]:
    partner_mode = _clean_text(selection.get("partner_mode") or "NONE", limit=40).upper()
    if partner_mode not in {"NONE", "HAS_PARTNER", "NEEDS_PARTNER"}:
        partner_mode = "NONE"
    return {
        "event_option_id": _clean_text(selection.get("event_option_id"), limit=160),
        "registration_day_id": _clean_text(selection.get("registration_day_id"), limit=160),
        "partner_mode": partner_mode,
        "partner_name": _clean_text(selection.get("partner_name"), limit=160),
        "partner_email": _clean_email(selection.get("partner_email")),
        "partner_phone": _clean_text(selection.get("partner_phone"), limit=60),
        "partner_dupr_id": _clean_text(selection.get("partner_dupr_id"), limit=80),
        "partner_skill": _safe_float(selection.get("partner_skill")),
        "partner_age": _safe_int(selection.get("partner_age")),
        "partner_gender": _clean_text(selection.get("partner_gender"), limit=40),
        "partner_note": _clean_text(selection.get("partner_note"), limit=500),
        "show_on_partner_board": _safe_bool(selection.get("show_on_partner_board")),
    }


def _validated_rating(value: Any, *, label: str) -> float | None:
    rating = _safe_float(value)
    if value not in (None, "") and rating is None:
        raise ValueError(f"{label} must be a finite number between 1 and 7.")
    if rating is not None and not 1.0 <= rating <= 7.0:
        raise ValueError(f"{label} must be between 1 and 7.")
    return rating


def _validated_age(value: Any, *, label: str) -> int | None:
    age = _safe_int(value)
    if value not in (None, "") and age is None:
        raise ValueError(f"{label} must be a finite whole number between 1 and 120.")
    if age is not None and not 1 <= age <= 120:
        raise ValueError(f"{label} must be between 1 and 120.")
    return age


def build_tournament_registration_player_profile(
    supabase: Any,
    *,
    club_id: str,
    registration: dict[str, Any],
    require_active_link: bool = False,
) -> dict[str, Any]:
    """Build the canonical eligibility profile for an existing registration.

    ``require_active_link`` is retained for older callers; leaderboard visibility
    never determines whether a linked player can register.
    """

    player_id = registration.get("player_id")
    linked_player = (
        _get_club_player(
            supabase,
            club_id=str(club_id),
            player_id=player_id,
        )
        if player_id not in (None, "")
        else None
    )
    doubles_skill = _validated_rating(registration.get("doubles_skill"), label="Doubles skill")
    singles_skill = _validated_rating(registration.get("singles_skill"), label="Singles skill")
    gender = _clean_text(registration.get("gender"), limit=40)
    age = _validated_age(registration.get("age"), label="Age")
    if linked_player:
        canonical_doubles, canonical_singles = _canonical_player_skills(linked_player)
        doubles_skill = canonical_doubles if canonical_doubles is not None else doubles_skill
        singles_skill = canonical_singles if canonical_singles is not None else singles_skill
        gender = _clean_text(linked_player.get("gender") or gender, limit=40)
        if linked_player.get("age") not in (None, ""):
            age = _validated_age(linked_player.get("age"), label="Age")

    return {
        "email": _clean_email(registration.get("email")),
        "player_id": linked_player.get("id") if linked_player else player_id,
        "doubles_skill": doubles_skill,
        "singles_skill": singles_skill,
        "gender": gender,
        "age": age,
    }


def _registered_partner_profile(
    supabase: Any,
    *,
    club_id: str,
    tournament_id: str,
    partner_email: str,
    primary_registration_id: str | None,
    primary_player_id: Any,
    registration: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    registration = registration or get_registration_by_email(supabase, str(tournament_id), partner_email)
    if not registration:
        return None
    if primary_registration_id and str(registration.get("id") or "") == str(primary_registration_id):
        raise ValueError("A player cannot register themselves as their own partner.")
    partner_player_id = registration.get("player_id")
    if primary_player_id not in (None, "") and partner_player_id not in (None, "") and str(partner_player_id) == str(primary_player_id):
        raise ValueError("A player cannot register themselves as their own partner.")

    profile = dict(registration)
    if partner_player_id not in (None, ""):
        linked = _get_club_player(
            supabase,
            club_id=str(club_id),
            player_id=partner_player_id,
        )
        if linked:
            doubles_skill, singles_skill = _canonical_player_skills(linked)
            profile["doubles_skill"] = doubles_skill if doubles_skill is not None else profile.get("doubles_skill")
            profile["singles_skill"] = singles_skill if singles_skill is not None else profile.get("singles_skill")
            profile["gender"] = linked.get("gender") or profile.get("gender")
            profile["age"] = linked.get("age") if linked.get("age") not in (None, "") else profile.get("age")
    return profile


def validate_and_clean_tournament_selection(
    supabase: Any,
    *,
    club_id: str,
    tournament_id: str,
    event: dict[str, Any],
    raw_selection: dict[str, Any],
    player_profile: dict[str, Any],
    settings: dict[str, Any],
    primary_registration_id: str | None = None,
) -> dict[str, Any]:
    """Validate and canonicalize one tournament event selection.

    The caller remains responsible for deciding whether ``event`` is currently
    selectable and for enforcing cross-selection day/family uniqueness.
    """

    if not isinstance(raw_selection, dict):
        raise ValueError("Each event selection must be an object.")
    raw_mode = _clean_text(raw_selection.get("partner_mode") or "NONE", limit=40).upper()
    if raw_mode not in {"NONE", "HAS_PARTNER", "NEEDS_PARTNER"}:
        raise ValueError("Invalid partner status in event selection.")

    clean_selection = _clean_selection(raw_selection)
    if raw_mode == "HAS_PARTNER":
        clean_selection["partner_skill"] = _validated_rating(
            raw_selection.get("partner_skill"), label="Partner skill"
        )
        clean_selection["partner_age"] = _validated_age(
            raw_selection.get("partner_age"), label="Partner age"
        )
    event_option_id = str(clean_selection.get("event_option_id") or "").strip()
    if not event_option_id:
        raise ValueError("Each event selection must identify a division.")

    event_type = _clean_text(event.get("event_type"), limit=40).upper()
    singles_event = event_type == "SINGLES"
    four_player_event = (
        _clean_text(event.get("competition_format"), limit=40).upper()
        == "FOUR_PLAYER_TEAM"
    )
    partner_required = _safe_bool(event.get("partner_required"))
    partner_mode = str(clean_selection.get("partner_mode") or "NONE")
    if four_player_event:
        if partner_mode == "HAS_PARTNER":
            raise ValueError(f"{_event_label(event)}: register yourself, then choose your team separately.")
        # Team requests belong on the event roster. The doubles partner board
        # sends a different request and must never pair two team entrants.
        clean_selection["show_on_partner_board"] = False
    elif partner_required and partner_mode not in {"HAS_PARTNER", "NEEDS_PARTNER"}:
        raise ValueError(f"{_event_label(event)}: choose whether you have or need a partner.")
    if not four_player_event and singles_event and partner_mode != "NONE":
        raise ValueError(f"{_event_label(event)} does not accept partner information.")

    partner_profile: dict[str, Any] | None = None
    partner_gender = clean_selection.get("partner_gender")
    if partner_mode == "HAS_PARTNER":
        selected_registration = None
        partner_name = _clean_text(clean_selection.get("partner_name"), limit=160)
        partner_email = _clean_email(clean_selection.get("partner_email"))
        partner_key = _clean_text(raw_selection.get("partner_registration_key"), limit=160)
        if partner_key:
            matches = [row for row in _partner_registration_rows(supabase, tournament_id=str(tournament_id))
                       if public_tournament_reference_matches(partner_key, tournament_id=str(tournament_id),
                                                              namespace="partner-registration", source_id=str(row["id"]))]
            if len(matches) != 1:
                raise ValueError("Your partner's registration is no longer available. Choose their profile again.")
            selected_registration = matches[0]
            # Always resolve the current saved values, never trust browser flags.
            partner_name = _partner_registration_name(selected_registration) or partner_name
            partner_email = _clean_email(selected_registration.get("email")) or partner_email
            clean_selection["partner_name"] = partner_name
            clean_selection["partner_email"] = partner_email
        if not partner_name:
            raise ValueError(f"{_event_label(event)}: partner name is required.")
        if not partner_email or not _EMAIL_RE.match(partner_email):
            raise ValueError(f"{_event_label(event)}: a valid partner email is required.")
        if partner_email == _clean_email(player_profile.get("email")):
            raise ValueError("A player cannot register themselves as their own partner.")

        registered_partner = _registered_partner_profile(
            supabase,
            club_id=str(club_id),
            tournament_id=str(tournament_id),
            partner_email=partner_email,
            primary_registration_id=primary_registration_id,
            primary_player_id=player_profile.get("player_id"),
            registration=selected_registration,
        )
        if registered_partner:
            submitted_skill = _validated_rating(clean_selection.get("partner_skill"), label="Partner skill")
            registered_doubles = _validated_rating(
                registered_partner.get("doubles_skill"), label="Partner doubles skill"
            )
            resolved_doubles_skill = (
                registered_doubles
                if registered_doubles is not None
                else submitted_skill
            )
            registered_age = _validated_age(registered_partner.get("age"), label="Partner age")
            submitted_age = _validated_age(clean_selection.get("partner_age"), label="Partner age")
            resolved_age = registered_age if registered_age is not None else submitted_age
            partner_gender = registered_partner.get("gender") or partner_gender
            partner_profile = {
                "doubles_skill": resolved_doubles_skill,
                "singles_skill": None,
                "age": resolved_age,
                "gender": _clean_text(partner_gender, limit=40),
            }
            clean_selection["partner_skill"] = resolved_doubles_skill
            clean_selection["partner_age"] = resolved_age
        else:
            partner_skill = _validated_rating(clean_selection.get("partner_skill"), label="Partner skill")
            partner_profile = {
                "doubles_skill": partner_skill,
                "singles_skill": None,
                "age": _validated_age(clean_selection.get("partner_age"), label="Partner age"),
                "gender": _clean_text(partner_gender, limit=40),
            }
        partner_age = _validated_age(clean_selection.get("partner_age"), label="Partner age")
        if partner_age is None:
            raise ValueError(f"{_event_label(event)}: partner age is required.")
        if not _clean_text(partner_gender, limit=40):
            raise ValueError(f"{_event_label(event)}: partner gender is required.")
        clean_selection["partner_age"] = partner_age
        clean_selection["show_on_partner_board"] = False
    elif partner_mode == "NEEDS_PARTNER":
        if _safe_bool(clean_selection.get("show_on_partner_board")):
            if not _safe_bool(settings.get("partner_board_enabled")) or not _safe_bool(
                event.get("partner_board_enabled")
            ):
                raise ValueError(f"{_event_label(event)}: Players Needing Partners is not enabled.")
        for key in _PARTNER_IDENTITY_RATING_AGE_FIELDS:
            clean_selection[key] = None if key in {"partner_skill", "partner_age"} else ""
        partner_gender = ""
    else:
        clean_selection["show_on_partner_board"] = False
        for key in _PARTNER_IDENTITY_RATING_AGE_FIELDS:
            clean_selection[key] = None if key in {"partner_skill", "partner_age"} else ""
        partner_gender = ""

    clean_selection["partner_gender"] = _clean_text(partner_gender, limit=40)

    _validate_gender_eligibility(
        event=event,
        player_gender=player_profile.get("gender"),
        partner_mode=partner_mode,
        partner_gender=partner_gender,
    )
    eligible, message = validate_selection_against_skill(
        event=event,
        selection=clean_selection,
        player=player_profile,
        partner=partner_profile,
        allow_missing_partner_for_preview=False,
    )
    if not eligible:
        raise ValueError(f"{_event_label(event)}: {message or 'Skill eligibility requirements were not met.'}")

    _validate_age_eligibility(
        event=event,
        selection=clean_selection,
        player_profile=player_profile,
    )

    clean_selection["registration_day_id"] = str(event.get("registration_day_id") or "")
    return clean_selection


def _validate_and_clean_selections(
    supabase: Any,
    *,
    club_id: str,
    tournament_id: str,
    page: dict[str, Any],
    payload: dict[str, Any],
    player_profile: dict[str, Any],
    primary_registration_id: str | None = None,
    existing_event_options: dict[str, dict[str, Any]] | None = None,
    unchanged_selections: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    selectable = {str(event.get("id") or ""): event for event in (page.get("events") or []) if event.get("selectable")}
    allowed_existing = {str(key): value for key, value in (existing_event_options or {}).items() if value}
    settings = page.get("settings") or {}
    selections: list[dict[str, Any]] = []
    seen_events: set[str] = set()
    seen_families: set[tuple[str, str]] = set()

    for raw_selection in payload.get("selections") or []:
        if not isinstance(raw_selection, dict):
            raise ValueError("Each event selection must be an object.")
        raw_mode = _clean_text(raw_selection.get("partner_mode") or "NONE", limit=40).upper()
        if raw_mode not in {"NONE", "HAS_PARTNER", "NEEDS_PARTNER"}:
            raise ValueError("Invalid partner status in event selection.")
        event_option_id = _clean_text(raw_selection.get("event_option_id"), limit=160)
        if not event_option_id:
            raise ValueError("Each event selection must identify a division.")
        if event_option_id in seen_events:
            raise ValueError("The same division cannot be selected more than once.")

        event = selectable.get(event_option_id) or allowed_existing.get(event_option_id)
        if not event:
            raise ValueError("One or more selected events is no longer open for registration.")
        family_key = _event_family_key(event)
        if family_key in seen_families:
            family = _clean_text(event.get("event_family_label") or event.get("label") or "Event", limit=160)
            raise ValueError(f"Choose only one division for {family} on the same registration day.")

        preserved = (unchanged_selections or {}).get(event_option_id)
        clean_selection = dict(preserved) if preserved is not None else validate_and_clean_tournament_selection(
            supabase,
            club_id=str(club_id),
            tournament_id=str(tournament_id),
            event=event,
            raw_selection=raw_selection,
            player_profile=player_profile,
            settings=settings,
            primary_registration_id=primary_registration_id,
        )
        selections.append(clean_selection)
        seen_events.add(event_option_id)
        seen_families.add(family_key)

    if not selections:
        raise ValueError("Select at least one open event.")
    return selections


def build_validated_public_registration_save_payload(
    supabase: Any,
    *,
    club_id: str,
    tournament_id: str,
    page: dict[str, Any],
    payload: dict[str, Any],
    locked_registration: dict[str, Any] | None = None,
    existing_event_options: dict[str, dict[str, Any]] | None = None,
    unchanged_selections: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    locked = locked_registration or None
    validation_payload = dict(payload)
    if locked:
        validation_payload["email"] = _clean_email(locked.get("email"))
    _validate_submit_payload(validation_payload)

    requested_player_id = payload.get("player_id")
    locked_player_id = locked.get("player_id") if locked else None
    if locked and requested_player_id not in (None, "") and str(requested_player_id) != str(locked_player_id or ""):
        raise ValueError("The linked JUPR player profile cannot be changed from an edit link.")
    # A new public submission has no authenticated player session or signed proof
    # of profile ownership. Treat its player_id as an untrusted suggestion: do not
    # persist it and do not use the selected profile's rating or DUPR identifier.
    # A token-gated edit may only preserve an already-established locked link.
    player_id = locked_player_id if locked else None
    linked_player = _get_club_player(
        supabase,
        club_id=str(club_id),
        player_id=player_id,
    ) if player_id not in (None, "") else None
    doubles_skill = _validated_rating(payload.get("doubles_skill"), label="Doubles skill")
    singles_skill = _validated_rating(payload.get("singles_skill"), label="Singles skill")
    if linked_player:
        canonical_doubles, canonical_singles = _canonical_player_skills(linked_player)
        doubles_skill = canonical_doubles if canonical_doubles is not None else doubles_skill
        singles_skill = canonical_singles if canonical_singles is not None else singles_skill

    player_profile = {
        "email": _clean_email(locked.get("email") if locked else payload.get("email")),
        "player_id": linked_player.get("id") if linked_player else None,
        "doubles_skill": doubles_skill,
        "singles_skill": singles_skill,
        "gender": _clean_text(payload.get("gender"), limit=40),
        "age": _validated_age(payload.get("age"), label="Age"),
    }
    # A change to the registrant's eligibility data affects every event. Only
    # grandfather unchanged entries when the submitted profile is unchanged.
    preserved = unchanged_selections or {}
    if preserved:
        canonical_doubles, canonical_singles = _canonical_player_skills(linked_player) if linked_player else (None, None)
        expected_doubles = canonical_doubles if canonical_doubles is not None else _safe_float((locked or {}).get("doubles_skill"))
        expected_singles = canonical_singles if canonical_singles is not None else _safe_float((locked or {}).get("singles_skill"))
        if not locked or (
            doubles_skill != expected_doubles or singles_skill != expected_singles
            or player_profile["age"] != _safe_int(locked.get("age"))
            or _normalized_gender(player_profile["gender"]) != _normalized_gender(locked.get("gender"))
        ):
            preserved = {}
    selections = _validate_and_clean_selections(
        supabase,
        club_id=str(club_id),
        tournament_id=str(tournament_id),
        page=page,
        payload=payload,
        player_profile=player_profile,
        primary_registration_id=str(locked.get("id") or "") if locked else None,
        existing_event_options=existing_event_options,
        unchanged_selections=preserved,
    )
    if any(_safe_bool(selection.get("show_on_partner_board")) for selection in selections) and not _safe_bool(
        payload.get("wants_partner_board_contact")
    ):
        raise ValueError("Players Needing Partners contact consent is required before publishing a needs-partner listing.")

    save_payload = {
        "first_name": _clean_text(payload.get("first_name"), limit=80),
        "last_name": _clean_text(payload.get("last_name"), limit=80),
        "display_name": _clean_text(payload.get("display_name"), limit=160),
        "email": player_profile["email"],
        "phone": _clean_text(payload.get("phone"), limit=60),
        "player_id": linked_player.get("id") if linked_player else None,
        "dupr_id": _clean_text(payload.get("dupr_id"), limit=80) or _clean_text((linked_player or {}).get("dupr_id"), limit=80),
        "doubles_skill": doubles_skill,
        "singles_skill": singles_skill,
        "age": player_profile["age"],
        "gender": player_profile["gender"],
        "notes": _clean_text(payload.get("notes"), limit=800),
        "wants_partner_board_contact": _safe_bool(payload.get("wants_partner_board_contact")),
        "selections": selections,
        "_preserved_selection_ids": [str(row["id"]) for row in preserved.values()],
    }
    if locked:
        save_payload["payment_status"] = locked.get("payment_status") or "unpaid"
        save_payload["status"] = stored_registration_status(locked.get("status"))
    return save_payload


def submit_public_tournament_registration(
    supabase: Any,
    *,
    club_id: str,
    club_slug: str | None = None,
    payload: dict[str, Any],
) -> dict[str, Any]:
    if _clean_text(payload.get("website")):
        raise ValueError("Unable to submit registration.")
    page = build_public_tournament_registration_page(
        supabase,
        club_id=str(club_id),
        tournament_id=_clean_text(payload.get("tournament_id"), limit=120) or None,
        registration_slug=_clean_text(payload.get("registration_slug"), limit=120) or None,
    )
    if not page.get("available"):
        raise ValueError("Tournament registration is not configured.")
    if not page.get("registration_open"):
        raise ValueError(str(page.get("registration_closed_reason") or "Registration is not open."))
    tournament = page.get("tournament") or {}
    tournament_id = str(tournament.get("id") or "").strip()
    if not tournament_id:
        raise ValueError("Tournament registration was not found.")
    invitation_token = str(payload.get("partner_invitation_token") or "")
    if invitation_token:
        from jupr_app.services.public_tournament_partner_invitation_service import validate_invitation_registration
        validate_invitation_registration(supabase, club_id=str(club_id), tournament_id=tournament_id, token=invitation_token, payload=payload)
    commerce_available = bool(
        isinstance(page.get("commerce"), dict)
        and page["commerce"].get("available")
    )
    existing_registration = get_registration_by_email(
        supabase, tournament_id, _clean_email(payload.get("email"))
    )
    if existing_registration and not commerce_available:
        raise DuplicateTournamentRegistrationError(
            "You’re already registered with this email. Request an edit link to make changes."
        )
    save_payload = build_validated_public_registration_save_payload(
        supabase,
        club_id=str(club_id),
        tournament_id=tournament_id,
        page=page,
        payload=payload,
    )
    commerce_transaction = None
    if commerce_available:
        require_tournament_commerce_mutation_runtime(
            actor_type="PUBLIC_REGISTRANT"
        )
        save_payload["_registration_id"] = f"reg_{uuid.uuid4().hex}"
        commerce_transaction = (
            prepare_public_registration_commerce_transaction(
                supabase,
                club_id=str(club_id),
                tournament_id=tournament_id,
                registration_id=str(save_payload["_registration_id"]),
                registration_email=_clean_email(payload.get("email")),
                event_option_ids=[
                    str(row.get("event_option_id") or "")
                    for row in (save_payload.get("selections") or [])
                    if row.get("event_option_id")
                ],
                commerce=payload.get("commerce"),
                edit_mode=False,
            )
        )
        if commerce_transaction is not None:
            commerce_transaction.update(
                {
                    "club_id": str(club_id),
                    "source": "next_public_tournament_registration",
                }
            )
    try:
        result = save_registration(
            supabase,
            tournament_id=tournament_id,
            payload=save_payload,
            commerce_transaction=commerce_transaction,
        )
    except ValueError as exc:
        if any(message in str(exc).lower() for message in ("registration already exists", "already registered with this email")):
            raise DuplicateTournamentRegistrationError(str(exc)) from exc
        raise
    pairing = None
    if invitation_token:
        from jupr_app.services.public_tournament_partner_invitation_service import finish_invitation_registration
        pairing = finish_invitation_registration(supabase, club_id=str(club_id), club_slug=str(club_slug or club_id),
            token=invitation_token, registration_id=str(result.get("registration_id") or ""))
    delivery = build_registration_confirmation_delivery(
        supabase,
        club_id=str(club_id),
        club_slug=str(club_slug or club_id),
        tournament_id=tournament_id,
        registration_id=str(result.get("registration_id") or ""),
        send_email=not bool(result.get("idempotent_replay")),
    )
    return {
        "ok": True,
        "tournament": tournament,
        "settings": page.get("settings"),
        "registration_id": result.get("registration_id"),
        "submitted_at": result.get("submitted_at"),
        "selection_count": result.get("selection_count"),
        "commerce_order": result.get("commerce_order"),
        "partner_invitation": pairing,
        **delivery,
    }


def build_public_tournament_registration_confirmation(
    supabase: Any,
    *,
    club_id: str,
    confirmation_token: str,
) -> dict[str, Any] | None:
    verified = verify_registration_confirmation_token(confirmation_token)
    tid = str(verified.get("tournament_id") or "").strip()
    registration_id = str(verified.get("registration_id") or "").strip()
    if not tid:
        return None
    bundle = get_registration_confirmation_bundle(supabase, tid, str(registration_id))
    registration = bundle.get("registration") or None
    if not registration:
        return None
    if str((bundle.get("tournament") or {}).get("club_id") or club_id) != str(club_id):
        return None
    verify_registration_confirmation_token(
        confirmation_token,
        expected_tournament_id=tid,
        expected_registration_id=registration_id,
        expected_email=_clean_email(registration.get("email")),
    )
    event_lookup = {str(row.get("id")): row for row in (bundle.get("event_options") or [])}
    day_lookup = {str(row.get("id")): row for row in (bundle.get("days") or [])}
    selections = []
    for selection in bundle.get("selections") or []:
        event = event_lookup.get(str(selection.get("event_option_id") or "")) or {}
        day = day_lookup.get(str(selection.get("registration_day_id") or "")) or {}
        scheduled_day_ids = event.get("scheduled_day_ids") or [
            selection.get("registration_day_id")
        ]
        selections.append(
            {
                "event_label": _clean_text(event.get("division_name") or event.get("label") or "Division"),
                "event_family_label": _clean_text(event.get("event_family_label") or event.get("label") or "Event"),
                "day_label": _clean_text(day.get("label") or "Day"),
                "event_date": _json_safe(day.get("event_date")),
                "scheduled_days": [
                    {
                        "label": _clean_text(
                            day_lookup.get(str(day_id), {}).get("label") or "Day"
                        ),
                        "event_date": _json_safe(
                            day_lookup.get(str(day_id), {}).get("event_date")
                        ),
                    }
                    for day_id in scheduled_day_ids
                    if str(day_id) in day_lookup
                ],
                "skill_label": _clean_text(event.get("skill_label"), limit=80),
                "age_label": _clean_text(event.get("age_label"), limit=80),
                "price_usd": _safe_float(event.get("price_usd")) or 0,
                "competition_format": _clean_text(event.get("competition_format")),
                "partner_mode": _clean_text(selection.get("partner_mode")),
                "partner_name": _clean_text(selection.get("partner_name")),
                "show_on_partner_board": _safe_bool(selection.get("show_on_partner_board")),
            }
        )
    commerce_order = (
        build_public_tournament_commerce_order(
            supabase,
            club_id=str(club_id),
            tournament_id=tid,
            registration_id=registration_id,
        )
        if is_tournament_commerce_enabled()
        else None
    )
    sender_status = get_smtp_config_status()
    return {
        "tournament": _public_tournament(bundle.get("tournament") or {}),
        "settings": _public_settings(bundle.get("settings") or {}),
        "registration": {
            "display_name": _clean_text(registration.get("display_name") or "Player"),
            "status": _clean_text(registration.get("status")),
            "payment_status": _clean_text(registration.get("payment_status")),
            "submitted_at": _json_safe(registration.get("submitted_at")),
        },
        "selections": selections,
        "total_price_usd": float(bundle.get("total_price_usd") or 0),
        "commerce_order": commerce_order,
        "payment_note": PAYMENT_NOTE,
        "confirmation_expires_at": verified.get("exp"),
        "notification_sender": {
            "from_name": _clean_text(sender_status.get("from_name"), limit=120),
            "from_email": _clean_email(sender_status.get("from_email")),
        },
    }
