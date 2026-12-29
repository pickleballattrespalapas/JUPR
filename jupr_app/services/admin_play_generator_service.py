from __future__ import annotations

from jupr_app.services.production_feature_policy import production_feature_enabled
from jupr_app.domain.world_cup import is_world_cup, world_cup_standings, world_cup_view
from jupr_app.domain.moneyball_expectations import public_event, is_moneyball, settlement
from jupr_app.services.generator_moneyball_service import prepare_moneyball
from jupr_app.services.generator_starting_rating_review import (
    require_generator_starting_ratings, require_published_starting_ratings,
)

import copy
import hashlib
import os
from contextvars import ContextVar
from functools import wraps
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from jupr_app.data.load import load_data
from jupr_app.domain.generator_playoffs import generator_playoff_options, start_generator_playoff
from jupr_app.domain.adaptive_play_engine import (
    complete_generator_event,
    generator_event_standings,
    generator_match_play_format,
    normalize_scoring_mode,
    schedule_export_rows,
)
from jupr_app.services.generator_compute import (
    advance_generator_event,
    create_generator_preview,
    mark_generator_round_played,
    mutate_generator_roster,
    save_generator_round,
    skip_generator_round,
    reopen_generator_round,
    select_generator_round,
    start_generator_event,
)
from jupr_app.domain.admin_activity_log import build_activity_payload, write_admin_activity_log
from jupr_app.services.admin_jupr_live_service import (
    JUPR_LIVE_WRITE_FLAG,
    is_admin_jupr_live_enabled,
)
from jupr_app.services.admin_live_ladder_operation_service import (
    LiveLadderPrewriteConflictError,
    LiveLadderPrewriteRejectedError,
    current_admin_operation,
    deterministic_match_context_id,
    is_staging_write_gate_enabled,
)
from jupr_app.services.direct_match_entry_service import (
    submit_atomic_direct_matches, stable_direct_match_request, _existing_receipt,
)


GENERATOR_KINDS = {"round_robin", "ladder"}
PLAY_FORMATS = {"singles", "doubles", "doubles_singles"}


MUTATION_RECEIPT_TABLE = "play_generator_mutation_receipts"
_generator_write_attempted: ContextVar[bool] = ContextVar("generator_write_attempted", default=False)


def mark_generator_write_attempt() -> None:
    _generator_write_attempted.set(True)


def _verified_generator_mutation(function):
    """Classify only validation proven to precede the first database mutation."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        token = _generator_write_attempted.set(False)
        try:
            return function(*args, **kwargs)
        except ValueError as exc:
            if not _generator_write_attempted.get():
                rejected = _verified_rejection(LiveLadderPrewriteRejectedError, str(exc))
                if hasattr(exc, "detail"):
                    rejected.detail = exc.detail
                raise rejected from exc
            raise
        finally:
            _generator_write_attempted.reset(token)
    return wrapped


def recover_play_generator_operation(supabase: Any, operation: dict[str, Any]) -> dict[str, Any] | None:
    """Recover only an exact atomic receipt; never infer success from current scores."""
    if operation.get("surface") != "play_generator":
        return None
    receipt = _safe_first(supabase.table(MUTATION_RECEIPT_TABLE).select("*")
        .eq("club_id", str(operation["club_id"]))
        .eq("operation_key", str(operation["operation_key"])).limit(1).execute())
    if receipt is None:
        return None
    if (receipt.get("request_fingerprint") != operation.get("request_fingerprint")
            or (operation.get("entity_id") != "new" and receipt.get("session_key") != operation.get("entity_id"))):
        raise LiveLadderPrewriteConflictError("The saved generator receipt does not match this request.")
    row = _live_row(supabase, club_id=str(operation["club_id"]), session_key=str(receipt["session_key"]))
    return {"ok": True, "mode": "play_generator_recovered", "session": _session_payload(row)}


def _verified_rejection(error_type, message):
    error = error_type(message)
    error.domain_mutation_attempted = _generator_write_attempted.get()
    return error


def _commit_generator_receipt(supabase: Any, *, before: dict[str, Any] | None,
                              session_key: str, patch: dict[str, Any], expected_version: str | None) -> dict[str, Any]:
    operation = current_admin_operation()
    if not operation:
        raise RuntimeError("An atomic generator write requires its durable operation.")
    mark_generator_write_attempt()
    try:
        result = supabase.rpc("commit_admin_play_generator_session", {
            "p_club_id": str(operation["club_id"]), "p_session_key": session_key,
            "p_expected_version": expected_version,
            "p_expected_numeric_version": int(before.get("version") or 1) if before else None,
            "p_patch": patch, "p_operation_key": operation["operation_key"],
            "p_request_fingerprint": operation["request_fingerprint"],
        }).execute().data
    except Exception as exc:
        code = str(getattr(exc, "code", ""))
        if code == "PT409":
            raise _verified_rejection(LiveLadderPrewriteConflictError, str(exc)) from exc
        if code in {"22023", "55000", "23514"}:
            rejected = _verified_rejection(LiveLadderPrewriteRejectedError, str(exc))
            if hasattr(exc, "detail"):
                rejected.detail = exc.detail
            raise rejected from exc
        raise
    if isinstance(result, list):
        result = next(iter(result), None)
    if not isinstance(result, dict) or not result.get("session_key"):
        raise RuntimeError("The saved generator result could not be confirmed. Retry the same request.")
    return result


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_rows(resp: Any) -> list[dict[str, Any]]:
    try:
        return [dict(row) for row in (resp.data or [])]
    except Exception:
        return []


def _safe_first(resp: Any) -> dict[str, Any] | None:
    rows = _safe_rows(resp)
    return rows[0] if rows else None


def _clean_text(value: Any, *, limit: int = 240) -> str:
    return str(value or "").replace("<", "").replace(">", "").strip()[:limit]


def _as_dict(value: Any) -> dict[str, Any]:
    return copy.deepcopy(value) if isinstance(value, dict) else {}


def _state(row: dict[str, Any]) -> dict[str, Any]:
    return _as_dict(row.get("state"))


def _event_from_state(state: dict[str, Any]) -> dict[str, Any]:
    page_state = _as_dict(state.get("page_state"))
    event = page_state.get("event")
    return copy.deepcopy(event) if isinstance(event, dict) else {}


def _put_event(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    next_state = _as_dict(state)
    page_state = _as_dict(next_state.get("page_state"))
    page_state.update(
        {
            "event": copy.deepcopy(event),
            "event_name": str(event.get("name") or "Play session"),
            "event_type": str(event.get("type") or ""),
            "type_label": (
                "Round-Robin Generator"
                if str(event.get("generatorKind")) == "round_robin"
                else "Ladder Generator"
            ),
            "play_format": str(event.get("playFormat") or "doubles"),
            "current_round_number": int(event.get("currentRoundNumber") or 1),
            "participant_count": len(event.get("participants") or []),
        }
    )
    next_state["page_state"] = page_state
    next_state["event_name"] = page_state["event_name"]
    next_state["event_type"] = page_state["event_type"]
    next_state["generator_kind"] = str(event.get("generatorKind") or "")
    next_state["play_format"] = str(event.get("playFormat") or "")
    return next_state


def _base_state(*, club_id: str, event: dict[str, Any], source: str) -> dict[str, Any]:
    state = {
        "version": 3,
        "mode": "admin_play_generator",
        "source": source,
        "club_id": str(club_id),
        "generator_kind": str(event.get("generatorKind") or ""),
        "play_format": str(event.get("playFormat") or ""),
        "page_state": {},
        "official_publish": {
            "published_match_ids": [],
            "published_at": None,
            "publish_result": None,
        },
    }
    return _put_event(state, event)


def _session_payload(row: dict[str, Any]) -> dict[str, Any]:
    state = _state(row)
    event = _event_from_state(state)
    manageable = _is_generator_row(row)
    locked = bool(state.get("generator_submission") or (state.get("official_publish") or {}).get("published_at")
                  or (state.get("official_publish") or {}).get("published_match_ids"))
    reason = ("Use this session's organizer link to manage play." if not manageable else
              "Submitted or published results are locked for administrator review." if locked else None)
    hub_standings = {}
    if event and state.get("round_robin_hub_id"):
        from jupr_app.domain.hub_standings import hub_standings_view
        hub_standings = hub_standings_view(event)
    cup = world_cup_view(event, state.get("world_cup_managers")) if is_world_cup(event) else None
    return {
        "id": str(row.get("id") or ""),
        "club_id": str(row.get("club_id") or ""),
        "session_key": str(row.get("session_key") or ""),
        "round_robin_hub_id": state.get("round_robin_hub_id"),
        "title": _clean_text(row.get("title") or event.get("name"), limit=160),
        "status": str(row.get("status") or event.get("status") or "active"),
        "source": str(row.get("source") or "play_generator"),
        "created_by_email": row.get("created_by_email"),
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
        "version": str(row.get("updated_at") or row.get("created_at") or ""),
        "capabilities": {"can_manage": manageable and not locked, "can_score": manageable and not locked,
                         "unavailable_reason": reason},
        "last_seen_at": row.get("last_seen_at"),
        "expires_at": row.get("expires_at"),
        "generator_kind": str(event.get("generatorKind") or state.get("generator_kind") or ""),
        "play_format": str(event.get("playFormat") or state.get("play_format") or ""),
        "current_round_number": int(event.get("currentRoundNumber") or 1) if event else None,
        "total_rounds": int(event.get("totalRounds") or 0) if event else None,
        "doubles_court_count": int(event.get("doublesCourtCount") or 0) if event else 0,
        "singles_court_count": int(event.get("singlesCourtCount") or 0) if event else 0,
        "event": public_event(event),
        "schedule_rows": schedule_export_rows(event) if event else [],
        "scoring_mode": str(event.get("scoringMode") or "scored") if event else "scored",
        "standings_sort": str(event.get("standingsSort") or "wins") if event else "wins",
        **({"world_cup": cup} if cup else {}),
        "standings": world_cup_standings(cup) if cup else generator_event_standings(event) if event else [],
        **hub_standings,
        "moneyball": settlement(event, generator_event_standings(event)) if is_moneyball(event) else None,
        "playoff_options": generator_playoff_options(event) if event and not cup else None,
        "official_publish": _as_dict(state.get("official_publish")),
        "rating_mode": str(event.get("ratingMode") or "rated"),
        "exhibition_only": bool(event.get("hubSupplemental")),
        "submission": {
            key: value for key, value in (state.get("generator_submission") or {}).items()
            if key in {"status", "approved_mode", "rating_mode", "submitted_at", "reviewed_at", "match_date", "match_count", "rejection_reason"}
        } or None,
    }


def _is_generator_row(
    row: dict[str, Any], generator_kind: str | None = None, *, include_standalone_public: bool = False,
) -> bool:
    state = _state(row)
    mode = str(state.get("mode") or "")
    public_kind = _event_from_state(state).get("generatorKind")
    # Club-authorized staff can run any round robin without replacing its
    # organizer or attaching it to a hub. Public ladders remain review-only.
    public_rr = mode == "public_play_generator" and public_kind == "round_robin"
    standalone_public = (include_standalone_public and mode == "public_play_generator"
                         and public_kind in {"round_robin", "ladder"})
    if mode != "admin_play_generator" and not public_rr and not standalone_public:
        return False
    if generator_kind:
        return str(state.get("generator_kind") or public_kind or "") == str(generator_kind)
    return True


def build_play_generator_status(supabase: Any | None, *, club_id: str) -> dict[str, Any]:
    if not is_admin_jupr_live_enabled():
        return {
            "enabled": False,
            "writes_enabled": False,
            "status": "guarded_off",
            "warnings": ["Round-Robin and Ladder Generator administration is disabled."],
            "counts": {"round_robin": 0, "ladder": 0, "active": 0, "completed": 0},
        }
    counts = {"round_robin": 0, "ladder": 0, "active": 0, "completed": 0}
    if supabase is not None:
        try:
            rows = _safe_rows(
                supabase.table("live_sessions")
                .select("club_id,status,state")
                .eq("club_id", str(club_id))
                .limit(500)
                .execute()
            )
        except Exception:
            rows = []
        for row in rows:
            if not _is_generator_row(row, include_standalone_public=True):
                continue
            state = _state(row)
            kind = str(state.get("generator_kind") or "")
            if kind in counts:
                counts[kind] += 1
            status = str(row.get("status") or "")
            if status in counts:
                counts[status] += 1
    writes_enabled = production_feature_enabled("generators", club_id) or is_staging_write_gate_enabled(JUPR_LIVE_WRITE_FLAG)
    return {
        "enabled": True,
        "writes_enabled": writes_enabled,
        "status": "ready_for_play_generators" if writes_enabled else "read_only",
        "warnings": [] if writes_enabled else ["Generator writes are disabled in this environment."],
        "counts": counts,
        "authority": "python_fastapi",
    }


def _player_rows_by_id(
    supabase: Any,
    *,
    club_id: str,
    player_ids: list[int],
) -> dict[int, dict[str, Any]]:
    wanted = {int(value) for value in player_ids if value is not None}
    if not wanted:
        return {}
    try:
        rows = _safe_rows(
            supabase.table("players")
            .select("id,name,club_id")
            .eq("club_id", str(club_id))
            .in_("id", sorted(wanted))
            .execute()
        )
    except Exception:
        rows = []
    result: dict[int, dict[str, Any]] = {}
    for row in rows:
        try:
            pid = int(row.get("id"))
        except Exception:
            continue
        if pid in wanted:
            result[pid] = row
    return result


def _resolve_names_and_ids(
    supabase: Any,
    *,
    club_id: str,
    participant_names: list[str],
    player_ids: list[int] | None,
    participant_player_ids: dict[str, int] | None = None,
) -> tuple[list[str], list[int | None]]:
    names = [_clean_text(value, limit=160) for value in participant_names or []]
    names = [value for value in names if value]
    ids: list[int | None] = [int(value) for value in (player_ids or []) if value is not None]
    if participant_player_ids:
        if ids:
            raise ValueError("Provide player_ids or participant_player_ids, not both.")
        known_names = {name.casefold() for name in names}
        requested: dict[str, int] = {}
        for name, player_id in participant_player_ids.items():
            key = _clean_text(name, limit=160).casefold()
            if key not in known_names:
                raise ValueError("A linked player is not in this roster. Choose the player from the club list again.")
            if key in requested and requested[key] != int(player_id):
                raise ValueError("Choose one club profile for each roster entry.")
            requested[key] = int(player_id)
        if len(set(requested.values())) != len(requested):
            raise ValueError("A club profile cannot occupy two places in this roster.")
        # Retain every roster slot. Guests must never shift or erase another
        # participant's explicit profile, even when two clubs use the same name.
        ids = [requested.get(name.casefold()) for name in names]
    if ids and len(ids) != len(names):
        raise ValueError("Official player IDs and participant names must have the same length.")
    if not ids:
        return names, []
    linked_ids = [pid for pid in ids if pid is not None]
    players = _player_rows_by_id(supabase, club_id=str(club_id), player_ids=linked_ids)
    missing = [pid for pid in linked_ids if pid not in players]
    if missing:
        raise ValueError(f"Player id {missing[0]} was not found in this club.")
    return names, ids


def preview_play_generator(
    supabase: Any,
    *,
    club_id: str,
    generator_kind: str,
    play_format: str,
    title: str,
    participant_names: list[str],
    player_ids: list[int] | None,
    total_rounds: int,
    court_count: int,
    doubles_court_count: int = 0,
    singles_court_count: int = 0,
    standings_sort: str = "wins",
    scoring_mode: str = "scored",
    rating_mode: str = "unrated",
    event_format: str = "standard",
    world_cup: dict[str, Any] | None = None,
    participant_player_ids: dict[str, int] | None = None,
    _include_private: bool = False,
) -> dict[str, Any]:
    names, ids = _resolve_names_and_ids(
        supabase,
        club_id=str(club_id),
        participant_names=participant_names,
        player_ids=player_ids,
        participant_player_ids=participant_player_ids,
    )
    event = create_generator_preview(
        generator_kind=generator_kind,
        play_format=play_format,
        title=title,
        participant_names=names,
        player_ids=ids,
        total_rounds=total_rounds,
        court_count=court_count,
        doubles_court_count=doubles_court_count,
        singles_court_count=singles_court_count,
        standings_sort=standings_sort,
        scoring_mode=scoring_mode,
        rating_mode=rating_mode,
        event_format=event_format,
        world_cup=world_cup,
    )
    event = prepare_moneyball(supabase, club_id=club_id, event=event)
    return {
        "ok": True,
        "mode": "play_generator_preview",
        "preview": event if _include_private else public_event(event),
        "schedule_rows": schedule_export_rows(event),
    }


def _audit(
    supabase: Any,
    *,
    club_id: str,
    actor_email: str,
    actor_role: str,
    action_type: str,
    entity_id: str,
    before_json: dict[str, Any],
    after_json: dict[str, Any],
    source: str,
) -> None:
    payload = build_activity_payload(
        club_id=str(club_id),
        actor_email=str(actor_email or ""),
        actor_role=str(actor_role or ""),
        action_type=action_type,
        entity_type="play_generator_session",
        entity_id=str(entity_id),
        before_json=before_json,
        after_json=after_json,
        source_page=source,
    )
    write_admin_activity_log(supabase, payload)


@_verified_generator_mutation
def create_play_generator_session(
    supabase: Any,
    *,
    club_id: str,
    generator_kind: str,
    play_format: str,
    title: str,
    participant_names: list[str],
    player_ids: list[int] | None,
    total_rounds: int,
    court_count: int,
    doubles_court_count: int = 0,
    singles_court_count: int = 0,
    preview_fingerprint: str | None,
    actor_email: str,
    actor_role: str,
    source: str,
    standings_sort: str = "wins",
    scoring_mode: str = "scored",
    rating_mode: str = "unrated",
    event_format: str = "standard",
    world_cup: dict[str, Any] | None = None,
    participant_player_ids: dict[str, int] | None = None,
    registration_hub_id: str | None = None,
) -> dict[str, Any]:
    if registration_hub_id:
        from jupr_app.services.admin_round_robin_hub_service import _hub
        try:
            hub = _hub(supabase, str(club_id), registration_hub_id)
        except LookupError as exc:
            raise ValueError("Choose an active event in this club.") from exc
        if hub["status"] != "active":
            raise ValueError("Create round robins in an active event.")
        if participant_player_ids:
            raise ValueError("Players join this round robin through check-in.")
        preview = create_generator_preview(
            generator_kind=generator_kind, play_format=play_format, title=title,
            participant_names=participant_names, player_ids=player_ids, total_rounds=1, court_count=0,
            doubles_court_count=doubles_court_count, singles_court_count=singles_court_count,
            standings_sort=standings_sort, scoring_mode=scoring_mode, rating_mode=rating_mode,
            event_format=event_format, _hub_registration=True,
        )
        preview["hubRegistrationTargetId"] = registration_hub_id
    else:
        preview = preview_play_generator(
            supabase,
            club_id=str(club_id),
            generator_kind=generator_kind,
            play_format=play_format,
            title=title,
            participant_names=participant_names,
            player_ids=player_ids,
            participant_player_ids=participant_player_ids,
            total_rounds=total_rounds,
            court_count=court_count,
            doubles_court_count=doubles_court_count,
            singles_court_count=singles_court_count,
            standings_sort=standings_sort,
            scoring_mode=scoring_mode,
            rating_mode=rating_mode,
            event_format=event_format,
            world_cup=world_cup,
            _include_private=True,
        )["preview"]
    supplied = _clean_text(preview_fingerprint, limit=128)
    if supplied and supplied != str(preview.get("previewFingerprint") or ""):
        raise ValueError("The roster or settings changed after preview. Preview the schedule again before starting.")
    require_generator_starting_ratings(supabase, club_id=club_id, event=preview)
    event = start_generator_event(preview)
    session_key = uuid4().hex
    now = _now_iso()
    clean_title = _clean_text(title, limit=160) or str(event.get("name") or "Play session")
    payload = {
        "club_id": str(club_id),
        "session_key": session_key,
        "status": "active",
        "title": clean_title,
        "state": _base_state(club_id=str(club_id), event=event, source=source),
        "source": "play_generator",
        "created_by_email": str(actor_email or "").strip().lower() or None,
        "created_at": now,
        "updated_at": now,
        "last_seen_at": now,
        "expires_at": (datetime.now(timezone.utc) + timedelta(days=30)).isoformat(),
    }
    if current_admin_operation():
        inserted = _commit_generator_receipt(supabase, before=None, session_key=session_key,
                                              patch=payload, expected_version=None)
    else:
        mark_generator_write_attempt()
        inserted = _safe_first(supabase.table("live_sessions").insert(payload).execute()) or payload
    session = _session_payload(inserted)
    _audit(
        supabase,
        club_id=club_id,
        actor_email=actor_email,
        actor_role=actor_role,
        action_type="create_play_generator_session",
        entity_id=session_key,
        before_json={},
        after_json={"session": session},
        source=source,
    )
    return {"ok": True, "mode": "play_generator_start", "session": session}


def list_play_generator_sessions(
    supabase: Any,
    *,
    club_id: str,
    generator_kind: str | None = None,
    status: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    query = (
        supabase.table("live_sessions")
        .select("*")
        .eq("club_id", str(club_id))
    )
    clean_status = _clean_text(status, limit=40).lower()
    if clean_status:
        query = query.eq("status", clean_status)
    try:
        rows = _safe_rows(
            query.order("updated_at", desc=True)
            .limit(max(1, min(int(limit or 100), 300)))
            .execute()
        )
    except Exception:
        rows = _safe_rows(query.execute())
    clean_kind = _clean_text(generator_kind, limit=40).lower() or None
    sessions = [
        _session_payload(row)
        for row in rows
        if _is_generator_row(row, clean_kind, include_standalone_public=True)
        and not _event_from_state(_state(row)).get("hubSupplementalDraft")
    ]
    return {
        "ok": True,
        "mode": "play_generator_sessions",
        "sessions": sessions,
        "count": len(sessions),
    }


def _live_row(
    supabase: Any, *, club_id: str, session_key: str, include_standalone_public: bool = False,
) -> dict[str, Any]:
    row = _safe_first(
        supabase.table("live_sessions")
        .select("*")
        .eq("club_id", str(club_id))
        .eq("session_key", str(session_key))
        .limit(1)
        .execute()
    )
    if row is None or not _is_generator_row(row, include_standalone_public=include_standalone_public):
        raise ValueError("Generator session not found.")
    if _event_from_state(_state(row)).get("hubSupplementalDraft"):
        raise ValueError("Retry the saved extra-game action from its hub to finish preparing this game.")
    return row


def get_play_generator_session(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
) -> dict[str, Any]:
    return {
        "ok": True,
        "mode": "play_generator_session_detail",
        "session": _session_payload(
            _live_row(supabase, club_id=str(club_id), session_key=str(session_key), include_standalone_public=True)
        ),
    }


def _update_live_row(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    patch: dict[str, Any],
    expected_version: str | None,
) -> dict[str, Any]:
    query = (
        supabase.table("live_sessions")
        .update(patch)
        .eq("club_id", str(club_id))
        .eq("session_key", str(session_key))
    )
    if str(expected_version or "").strip():
        query = query.eq("updated_at", str(expected_version))
    updated = _safe_first(query.execute())
    if updated is None and str(expected_version or "").strip():
        raise ValueError("This generator session changed. Reload it before saving.")
    return updated or {
        "club_id": str(club_id),
        "session_key": str(session_key),
        **patch,
    }


def _persist_event(
    supabase: Any,
    *,
    before: dict[str, Any],
    event: dict[str, Any],
    expected_version: str,
    status: str | None = None,
) -> dict[str, Any]:
    if _state(before).get("generator_submission"):
        raise ValueError("Submitted results are locked for administrator review.")
    original = _event_from_state(_state(before))
    from jupr_app.domain.hub_supplemental_policy import validate_supplemental_update
    validate_supplemental_update(original, event)
    state = _put_event(_state(before), event)
    now = _now_iso()
    patch = {
        "state": state,
        "updated_at": now,
        "last_seen_at": now,
    }
    if status:
        patch["status"] = status
    if status == "completed":
        patch["completed_at"] = now
    elif status == "active":
        patch["completed_at"] = None
    operation = current_admin_operation()
    if operation:
        if str(operation["club_id"]) != str(before["club_id"]) or str(operation["entity_id"]) != str(before["session_key"]):
            raise ValueError("This operation belongs to a different generator session.")
        patch["last_operation_key"] = operation["operation_key"]
        patch["last_request_fingerprint"] = operation["request_fingerprint"]
    if _state(before).get("round_robin_hub_id"):
        # Court release and generator results share one durable transaction.
        from jupr_app.services.admin_round_robin_hub_service import HubCommitRejectedError, persist_linked_generator_patch
        from jupr_app.services.public_live_operation_service import PublicLiveConflictError
        try:
            return persist_linked_generator_patch(supabase, before=before, patch=patch, expected_version=expected_version)
        except PublicLiveConflictError as exc:
            raise _verified_rejection(LiveLadderPrewriteConflictError, str(exc)) from exc
        except HubCommitRejectedError as exc:
            rejected = _verified_rejection(LiveLadderPrewriteRejectedError, str(exc))
            if hasattr(exc, "detail"):
                rejected.detail = exc.detail
            raise rejected from exc
    if operation:
        return _commit_generator_receipt(supabase, before=before, session_key=str(before["session_key"]),
                                         patch=patch, expected_version=expected_version)
    mark_generator_write_attempt()
    return _update_live_row(
        supabase,
        club_id=str(before.get("club_id") or ""),
        session_key=str(before.get("session_key") or ""),
        patch=patch,
        expected_version=expected_version,
    )


@_verified_generator_mutation
def save_play_generator_round(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    round_number: int,
    scores: list[dict[str, Any]],
    expected_version: str,
    actor_email: str,
    actor_role: str,
    source: str,
) -> dict[str, Any]:
    before = _live_row(supabase, club_id=str(club_id), session_key=str(session_key))
    official = _state(before).get("official_publish") or {}
    if official.get("published_at") or official.get("published_match_ids"):
        raise ValueError("Published results must be corrected through club match administration.")
    event = save_generator_round(
        _event_from_state(_state(before)),
        round_number=int(round_number),
        scores=scores,
    )
    updated = _persist_event(
        supabase,
        before=before,
        event=event,
        expected_version=expected_version,
    )
    session = _session_payload(updated)
    _audit(
        supabase,
        club_id=club_id,
        actor_email=actor_email,
        actor_role=actor_role,
        action_type="save_play_generator_round",
        entity_id=session_key,
        before_json={"session": _session_payload(before)},
        after_json={"session": session, "round_number": int(round_number)},
        source=source,
    )
    return {"ok": True, "mode": "play_generator_round_scores", "session": session}



@_verified_generator_mutation
def mark_play_generator_round_played(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    round_number: int,
    expected_version: str,
    actor_email: str,
    actor_role: str,
    source: str,
) -> dict[str, Any]:
    before = _live_row(supabase, club_id=str(club_id), session_key=str(session_key))
    event = mark_generator_round_played(
        _event_from_state(_state(before)),
        round_number=int(round_number),
    )
    if int(event.get("currentRoundNumber") or 1) == int(round_number):
        event = advance_generator_event(event)
    row_status = str(event.get("status") or "active")
    updated = _persist_event(
        supabase,
        before=before,
        event=event,
        expected_version=expected_version,
        status=row_status,
    )
    session = _session_payload(updated)
    _audit(
        supabase,
        club_id=club_id,
        actor_email=actor_email,
        actor_role=actor_role,
        action_type="mark_play_generator_round_played",
        entity_id=session_key,
        before_json={"session": _session_payload(before)},
        after_json={"session": session, "round_number": int(round_number)},
        source=source,
    )
    return {"ok": True, "mode": "play_generator_round_played", "session": session}


@_verified_generator_mutation
def skip_play_generator_round(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    round_number: int,
    reason: str,
    expected_version: str,
    actor_email: str,
    actor_role: str,
    source: str,
) -> dict[str, Any]:
    before = _live_row(supabase, club_id=str(club_id), session_key=str(session_key))
    official = _state(before).get("official_publish") or {}
    if official.get("published_at") or official.get("published_match_ids"):
        raise ValueError("Published results must be corrected through club match administration.")
    event = skip_generator_round(
        _event_from_state(_state(before)),
        round_number=int(round_number),
        reason=reason,
    )
    updated = _persist_event(
        supabase,
        before=before,
        event=event,
        expected_version=expected_version,
    )
    session = _session_payload(updated)
    _audit(
        supabase,
        club_id=club_id,
        actor_email=actor_email,
        actor_role=actor_role,
        action_type="skip_play_generator_round",
        entity_id=session_key,
        before_json={"session": _session_payload(before)},
        after_json={"session": session, "round_number": int(round_number), "reason": reason},
        source=source,
    )
    return {"ok": True, "mode": "play_generator_round_skip", "session": session}


@_verified_generator_mutation
def reopen_play_generator_round(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    round_number: int,
    expected_version: str,
    actor_email: str,
    actor_role: str,
    source: str,
) -> dict[str, Any]:
    before = _live_row(supabase, club_id=str(club_id), session_key=str(session_key))
    event = reopen_generator_round(
        _event_from_state(_state(before)),
        round_number=int(round_number),
    )
    updated = _persist_event(
        supabase,
        before=before,
        event=event,
        expected_version=expected_version,
        status="active",
    )
    session = _session_payload(updated)
    _audit(
        supabase,
        club_id=club_id,
        actor_email=actor_email,
        actor_role=actor_role,
        action_type="reopen_play_generator_round",
        entity_id=session_key,
        before_json={"session": _session_payload(before)},
        after_json={"session": session, "round_number": int(round_number)},
        source=source,
    )
    return {"ok": True, "mode": "play_generator_round_reopen", "session": session}


@_verified_generator_mutation
def select_play_generator_round(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    round_number: int,
    expected_version: str,
    actor_email: str,
    actor_role: str,
    source: str,
) -> dict[str, Any]:
    before = _live_row(supabase, club_id=str(club_id), session_key=str(session_key))
    event = select_generator_round(
        _event_from_state(_state(before)),
        round_number=int(round_number),
    )
    updated = _persist_event(
        supabase,
        before=before,
        event=event,
        expected_version=expected_version,
        status="active",
    )
    session = _session_payload(updated)
    _audit(
        supabase,
        club_id=club_id,
        actor_email=actor_email,
        actor_role=actor_role,
        action_type="select_play_generator_round",
        entity_id=session_key,
        before_json={"session": _session_payload(before)},
        after_json={"session": session, "round_number": int(round_number)},
        source=source,
    )
    return {"ok": True, "mode": "play_generator_round_select", "session": session}


@_verified_generator_mutation
def advance_play_generator_session(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    expected_version: str,
    actor_email: str,
    actor_role: str,
    source: str,
    world_cup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    before = _live_row(supabase, club_id=str(club_id), session_key=str(session_key))
    event = advance_generator_event(
        _event_from_state(_state(before)), world_cup=world_cup, allow_manual_finals=True,
    )
    row_status = str(event.get("status") or "active")
    updated = _persist_event(
        supabase,
        before=before,
        event=event,
        expected_version=expected_version,
        status=row_status,
    )
    session = _session_payload(updated)
    _audit(
        supabase,
        club_id=club_id,
        actor_email=actor_email,
        actor_role=actor_role,
        action_type="advance_play_generator_session",
        entity_id=session_key,
        before_json={"session": _session_payload(before)},
        after_json={"session": session},
        source=source,
    )
    return {"ok": True, "mode": "play_generator_advance", "session": session}


@_verified_generator_mutation
def start_play_generator_playoff(
    supabase: Any, *, club_id: str, session_key: str, playoff_format: str,
    expected_version: str, actor_email: str, actor_role: str, source: str,
) -> dict[str, Any]:
    before = _live_row(supabase, club_id=str(club_id), session_key=str(session_key))
    official = _state(before).get("official_publish") or {}
    if official.get("published_at") or official.get("published_match_ids"):
        raise ValueError("Published results cannot be changed.")
    event = start_generator_playoff(_event_from_state(_state(before)), playoff_format=playoff_format)
    updated = _persist_event(supabase, before=before, event=event,
                             expected_version=expected_version, status="active")
    session = _session_payload(updated)
    _audit(supabase, club_id=club_id, actor_email=actor_email, actor_role=actor_role,
           action_type="start_play_generator_playoff", entity_id=session_key,
           before_json={"session": _session_payload(before)}, after_json={"session": session}, source=source)
    return {"ok": True, "mode": "play_generator_playoff", "session": session}


@_verified_generator_mutation
def mutate_play_generator_roster(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    action: str,
    participant_id: str | None,
    name: str | None,
    player_id: int | None,
    substitute_scope: str,
    roster_order: list[str] | None,
    participant_ids: list[str] | None = None,
    court_number: int | None = None,
    expected_version: str,
    actor_email: str,
    actor_role: str,
    source: str,
) -> dict[str, Any]:
    before = _live_row(supabase, club_id=str(club_id), session_key=str(session_key))
    if player_id is not None:
        _resolve_names_and_ids(
            supabase,
            club_id=str(club_id),
            participant_names=[_clean_text(name, limit=160) or "Player"],
            player_ids=[int(player_id)],
        )
    event = mutate_generator_roster(
        _event_from_state(_state(before)),
        action=action,
        participant_id=participant_id,
        name=name,
        player_id=player_id,
        substitute_scope=substitute_scope,
        roster_order=roster_order,
        participant_ids=participant_ids,
        court_number=court_number,
    )
    require_generator_starting_ratings(
        supabase, club_id=club_id, event=event, before=_event_from_state(_state(before)),
    )
    updated = _persist_event(
        supabase,
        before=before,
        event=event,
        expected_version=expected_version,
    )
    session = _session_payload(updated)
    _audit(
        supabase,
        club_id=club_id,
        actor_email=actor_email,
        actor_role=actor_role,
        action_type="mutate_play_generator_roster",
        entity_id=session_key,
        before_json={"session": _session_payload(before)},
        after_json={"session": session, "action": action},
        source=source,
    )
    return {"ok": True, "mode": "play_generator_roster", "session": session}


@_verified_generator_mutation
def complete_play_generator_session(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    expected_version: str,
    actor_email: str,
    actor_role: str,
    source: str,
) -> dict[str, Any]:
    before = _live_row(supabase, club_id=str(club_id), session_key=str(session_key))
    event = _event_from_state(_state(before))
    event = complete_generator_event(event)
    updated = _persist_event(
        supabase,
        before=before,
        event=event,
        expected_version=expected_version,
        status="completed",
    )
    session = _session_payload(updated)
    _audit(
        supabase,
        club_id=club_id,
        actor_email=actor_email,
        actor_role=actor_role,
        action_type="complete_play_generator_session",
        entity_id=session_key,
        before_json={"session": _session_payload(before)},
        after_json={"session": session},
        source=source,
    )
    return {"ok": True, "mode": "play_generator_complete", "session": session}


def _saved_matches(event: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    rows: list[tuple[int, dict[str, Any]]] = []
    for round_row in event.get("rounds") or []:
        if str(round_row.get("status")) != "saved":
            continue
        number = int(round_row.get("number") or 0)
        matches = list(round_row.get("matches") or [])
        if not matches:
            matches = [
                match
                for court in round_row.get("courts") or []
                for match in court.get("matches") or []
            ]
        for match in matches:
            if (match.get("status") not in (None, "scored")
                    or match.get("scoreA") is None or match.get("scoreB") is None):
                continue
            rows.append((number, dict(match)))
    return rows


def _publish_payloads(
    event: dict[str, Any],
    *,
    session_key: str,
    match_date: str,
    operation_key: str,
    published_ids: set[str],
) -> list[dict[str, Any]]:
    participants = {
        str(row.get("id")): row
        for row in event.get("participants") or []
        if row.get("id")
    }
    event_play_format = str(event.get("playFormat") or "doubles")
    generator_kind = str(event.get("generatorKind") or "round_robin")
    # Generators enter the ordinary direct-match pipeline. Keep their display
    # type below; the atomic RPC reserves nonempty contexts for linked events.
    context_type = ""
    match_type = (
        "Round-Robin Generator"
        if generator_kind == "round_robin"
        else "Ladder Generator"
    )
    payloads: list[dict[str, Any]] = []
    for round_number, match in _saved_matches(event):
        match_id = str(match.get("id") or "")
        if not match_id or match_id in published_ids:
            continue
        side_a = [str(value) for value in match.get("sideA") or match.get("teamA") or []]
        side_b = [str(value) for value in match.get("sideB") or match.get("teamB") or []]
        match_format = generator_match_play_format(match, event_play_format)
        expected_side = 1 if match_format == "singles" else 2
        if len(side_a) != expected_side or len(side_b) != expected_side:
            raise ValueError(f"Match {match_id} does not match its scheduled play format.")
        try:
            ids_a = [int(participants[pid]["player_id"]) for pid in side_a]
            ids_b = [int(participants[pid]["player_id"]) for pid in side_b]
        except Exception as exc:
            raise ValueError(
                "Official publication requires every participant to be linked to an official player ID."
            ) from exc
        score_a = int(match.get("scoreA") or 0)
        score_b = int(match.get("scoreB") or 0)
        if score_a == score_b:
            raise ValueError(f"Match {match_id} is tied.")
        base = {
            "date": match_date,
            "league": "OVERALL",
            "match_type": match_type,
            "week_tag": f"{_clean_text(event.get('name'), limit=80)} Round {round_number}",
            "is_popup": False,
            "context_type": context_type,
            "context_id": deterministic_match_context_id(
                operation_key=str(operation_key),
                slot=f"{session_key}:{match_id}",
            ),
            "live_match_id": match_id,
            "match_format": match_format,
            "rating_scope": "unrated" if event.get("ratingMode") == "unrated" else "overall_only",
            "s1": score_a,
            "s2": score_b,
            "score_t1": score_a,
            "score_t2": score_b,
        }
        if match_format == "singles":
            base.update({"t1_p1": ids_a[0], "t2_p1": ids_b[0]})
        else:
            base.update(
                {
                    "t1_p1": ids_a[0],
                    "t1_p2": ids_a[1],
                    "t2_p1": ids_b[0],
                    "t2_p2": ids_b[1],
                }
            )
        payloads.append(base)
    return payloads


def _format_publish_idempotency_key(value: str, match_format: str) -> str:
    raw = f"{str(value)}:{match_format}"
    if len(raw) <= 160:
        return raw
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return f"{str(value)[:120]}:{digest}"


def _require_hub_ready_for_publication(row: dict[str, Any]) -> None:
    state = _state(row)
    if is_world_cup(_event_from_state(state)) and row.get("status") != "completed":
        raise ValueError("Finish the World Cup before publishing results.")
    if _event_from_state(state).get("hubSupplemental"):
        raise ValueError("Extra games are exhibitions and cannot be submitted or published to player records.")
    if not state.get("round_robin_hub_id"):
        return
    event = _event_from_state(state)
    if (row.get("status") != "completed" or event.get("status") != "completed"
            or event.get("hubAssignedMatchIds")
            or any(round_row.get("status") == "active" for round_row in event.get("rounds", []))):
        raise ValueError("Resolve this round robin’s matches and finish it before submitting or publishing results.")


def publish_play_generator_matches(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    match_date: str | None,
    expected_version: str,
    idempotency_key: str,
    operation_key: str,
    actor_email: str,
    actor_role: str,
    source: str,
) -> dict[str, Any]:
    if actor_role not in {"administrator", "club_owner", "super_admin"}:
        raise PermissionError("Only a club administrator can publish generator results. Submit them for approval.")
    before = _live_row(supabase, club_id=str(club_id), session_key=str(session_key))
    _require_hub_ready_for_publication(before)
    if _state(before).get("generator_submission"):
        raise ValueError("Approve these results from the generator submissions queue.")
    if str(before.get("updated_at") or "") != str(expected_version or ""):
        raise ValueError("This generator session changed. Reload it before publishing.")
    state = _state(before)
    event = _event_from_state(state)
    if normalize_scoring_mode(event.get("scoringMode")) != "scored":
        raise ValueError(
            "Official publishing is unavailable for unscored Round-Robin sessions."
        )
    official = _as_dict(state.get("official_publish"))
    published_ids = {
        str(value)
        for value in official.get("published_match_ids") or []
        if str(value)
    }
    date_value = _clean_text(match_date, limit=80) or _now_iso()
    payloads = _publish_payloads(
        event,
        session_key=str(session_key),
        match_date=date_value,
        operation_key=operation_key,
        published_ids=published_ids,
    )
    if not payloads:
        raise ValueError("No unpublished saved matches are ready to publish.")
    payloads_by_format = {
        match_format: [payload for payload in payloads if payload.get("match_format") == match_format]
        for match_format in ("doubles", "singles")
    }
    active_formats = [match_format for match_format, rows in payloads_by_format.items() if rows]
    format_keys = {match_format: (str(idempotency_key) if len(active_formats) == 1
                   else _format_publish_idempotency_key(str(idempotency_key), match_format))
                   for match_format in active_formats}
    for match_format in active_formats:
        format_payloads = payloads_by_format[match_format]
        _, fingerprint = stable_direct_match_request(club_id=str(club_id),
            match_format=match_format, matches=format_payloads)
        receipt = _existing_receipt(supabase, club_id=str(club_id), match_format=match_format,
            idempotency_key=format_keys[match_format], request_fingerprint=fingerprint)
        # A completed rating transaction must remain recoverable even if a player
        # was subsequently changed, merged or removed from the review roster.
        if receipt is None:
            require_published_starting_ratings(supabase, club_id=club_id, matches=format_payloads)

    (
        df_players_all,
        _df_players_active,
        df_leagues,
        _df_matches,
        df_meta,
        _df_badges,
        _df_player_badges,
        name_to_id,
        _id_to_name,
        _schema_degraded,
        _schema_degraded_reason,
    ) = load_data(supabase, str(club_id))

    results_by_format: dict[str, Any] = {}
    for match_format in active_formats:
        format_payloads = payloads_by_format[match_format]
        format_key = format_keys[match_format]
        results_by_format[match_format] = submit_atomic_direct_matches(
            supabase,
            club_id=str(club_id),
            matches=format_payloads,
            match_format=match_format,
            idempotency_key=format_key,
            actor_email=str(actor_email or ""),
            actor_role=str(actor_role or ""),
            source=source,
            name_to_id=name_to_id,
            df_players_all=df_players_all,
            df_leagues=df_leagues,
            df_meta=df_meta,
        )
    result: Any = (
        next(iter(results_by_format.values()))
        if len(results_by_format) == 1
        else {"mixed_formats": True, "by_format": results_by_format}
    )
    newly_published = [str(payload["live_match_id"]) for payload in payloads]
    official["published_match_ids"] = sorted(published_ids.union(newly_published))
    official["match_context_by_live_id"] = {**dict(official.get("match_context_by_live_id") or {}),
        **{str(payload["live_match_id"]): str(payload["context_id"]) for payload in payloads}}
    official["published_at"] = _now_iso()
    official["publish_result"] = result
    state["official_publish"] = official
    now = _now_iso()
    updated = _update_live_row(
        supabase,
        club_id=str(club_id),
        session_key=str(session_key),
        patch={"state": state, "updated_at": now, "last_seen_at": now},
        expected_version=expected_version,
    )
    session = _session_payload(updated)
    _audit(
        supabase,
        club_id=club_id,
        actor_email=actor_email,
        actor_role=actor_role,
        action_type="publish_play_generator_matches",
        entity_id=session_key,
        before_json={"session": _session_payload(before)},
        after_json={"session": session, "published_count": len(payloads)},
        source=source,
    )
    return {
        "ok": True,
        "mode": "play_generator_publish",
        "published_count": len(payloads),
        "session": session,
        "result": result,
    }
