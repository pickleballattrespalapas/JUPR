from __future__ import annotations

from jupr_app.services.generator_starting_rating_review import require_generator_starting_ratings

from jupr_app.domain.world_cup import is_world_cup, world_cup_standings, world_cup_view
from jupr_app.domain.moneyball_expectations import public_event, is_moneyball, settlement
from jupr_app.services.generator_moneyball_service import prepare_moneyball

import base64
import copy
import csv
import hashlib
import hmac
import io
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from jupr_app.domain.adaptive_play_engine import (
    complete_generator_event,
    generator_event_standings,
    schedule_export_rows,
)
from jupr_app.domain.player_aliases import public_player_name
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
from jupr_app.domain.generator_playoffs import generator_playoff_options, start_generator_playoff
from jupr_app.services.public_live_operation_service import (
    PublicLiveConflictError,
    PublicLiveRecoveryRequiredError,
    begin_public_live_operation,
    canonical_fingerprint,
    operation_key as creation_operation_key,
    completed_operation_result,
    edit_token_matches,
    hash_edit_token,
    update_public_live_operation,
)


PUBLIC_GENERATOR_MODE = "public_play_generator"
GENERATOR_KINDS = {"round_robin", "ladder"}
PLAY_FORMATS = {"singles", "doubles", "doubles_singles"}


class PublicPlayGeneratorError(ValueError):
    """User-correctable public generator error."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ttl_iso() -> str:
    try:
        hours = int(os.getenv("JUPR_PUBLIC_PLAY_GENERATOR_TTL_HOURS", "48"))
    except ValueError:
        hours = 48
    hours = max(1, min(hours, 168))
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()


def _safe_rows(response: Any) -> list[dict[str, Any]]:
    try:
        return [dict(row) for row in (response.data or [])]
    except Exception:
        return []


def _first(response: Any) -> dict[str, Any] | None:
    rows = _safe_rows(response)
    return rows[0] if rows else None


def _clean(value: Any, *, limit: int = 160) -> str:
    return " ".join(str(value or "").replace("<", "").replace(">", "").split()).strip()[:limit]


def _normalize_kind(value: Any) -> str:
    kind = str(value or "").strip().lower().replace("-", "_")
    if kind == "league_ladder":
        kind = "ladder"
    if kind not in GENERATOR_KINDS:
        raise PublicPlayGeneratorError("Choose Round-Robin Generator or Ladder Generator.")
    return kind


def _normalize_format(value: Any) -> str:
    play_format = str(value or "").strip().lower().replace("-", "_").replace("+", "_")
    play_format = {
        "mixed": "doubles_singles",
        "mixed_doubles_singles": "doubles_singles",
        "doubles_singles_mix": "doubles_singles",
        "singles_doubles": "doubles_singles",
    }.get(play_format, play_format)
    if play_format not in PLAY_FORMATS:
        raise PublicPlayGeneratorError("Choose Singles, Doubles, or Doubles + Singles Mix.")
    return play_format


def _normalize_names(values: list[Any]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for raw in values or []:
        name = _clean(raw)
        if not name:
            continue
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        names.append(name)
    return names


def _token_secret(explicit: str | None = None) -> str:
    secret = str(explicit or os.getenv("JUPR_PUBLIC_LIVE_TOKEN_SECRET", "")).strip()
    if len(secret) < 32:
        raise RuntimeError("This play tool is temporarily unavailable.")
    return secret


def _edit_token(*, secret: str, operation_key: str) -> str:
    digest = hmac.new(
        secret.encode("utf-8"),
        f"jupr:public-play-generator:v1:{operation_key}".encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _state(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("state")
    return copy.deepcopy(value) if isinstance(value, dict) else {}


def _event_from_state(state: dict[str, Any]) -> dict[str, Any]:
    page_state = state.get("page_state")
    if not isinstance(page_state, dict):
        return {}
    event = page_state.get("event")
    return copy.deepcopy(event) if isinstance(event, dict) else {}


def _put_event(state: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    next_state = copy.deepcopy(state)
    page_state = next_state.get("page_state")
    if not isinstance(page_state, dict):
        page_state = {}
    page_state.update(
        {
            "event": copy.deepcopy(event),
            "event_name": str(event.get("name") or "Play session"),
            "event_type": str(event.get("type") or ""),
            "generator_kind": str(event.get("generatorKind") or ""),
            "play_format": str(event.get("playFormat") or ""),
            "current_round_number": int(event.get("currentRoundNumber") or 1),
            "participant_count": len(event.get("participants") or []),
        }
    )
    next_state["page_state"] = page_state
    next_state["event_name"] = page_state["event_name"]
    next_state["event_type"] = page_state["event_type"]
    next_state["generator_kind"] = page_state["generator_kind"]
    next_state["play_format"] = page_state["play_format"]
    return next_state


def _base_state(*, club_id: str, event: dict[str, Any]) -> dict[str, Any]:
    return _put_event(
        {
            "version": 4,
            "mode": PUBLIC_GENERATOR_MODE,
            "source": "public_web",
            "club_id": str(club_id),
            "generator_kind": str(event.get("generatorKind") or ""),
            "play_format": str(event.get("playFormat") or ""),
            "page_state": {},
        },
        event,
    )


def _is_generator_row(row: dict[str, Any], generator_kind: str | None = None) -> bool:
    state = _state(row)
    if str(state.get("mode") or "") != PUBLIC_GENERATOR_MODE:
        return False
    if generator_kind:
        return str(state.get("generator_kind") or "") == str(generator_kind)
    return True


def _not_expired(row: dict[str, Any]) -> bool:
    if str(row.get("status") or "") != "active":
        return True
    raw = str(row.get("expires_at") or "").strip()
    if not raw:
        return True
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc) > datetime.now(timezone.utc)
    except ValueError:
        return True


def public_play_generator_session_payload(row: dict[str, Any]) -> dict[str, Any]:
    state = _state(row)
    event = _event_from_state(state)
    official = state.get("official_publish") or {}
    cup = world_cup_view(event, state.get("world_cup_managers")) if is_world_cup(event) else None
    return {
        "session_key": str(row.get("session_key") or ""),
        "round_robin_hub_id": state.get("round_robin_hub_id"),
        "title": _clean(row.get("title") or event.get("name")),
        "status": str(row.get("status") or event.get("status") or "active"),
        "version": int(row.get("version") or 1),
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
        "last_seen_at": row.get("last_seen_at"),
        "expires_at": row.get("expires_at"),
        "completed_at": row.get("completed_at"),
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
        "moneyball": settlement(event, generator_event_standings(event)) if is_moneyball(event) else None,
        "playoff_options": generator_playoff_options(event) if event and not cup else None,
        "unrated": str(event.get("ratingMode") or "unrated") == "unrated",
        "rating_mode": str(event.get("ratingMode") or "unrated"),
        "results_locked": bool(state.get("generator_submission") or official.get("published_at") or official.get("published_match_ids")),
        "submission": {
            key: value for key, value in (state.get("generator_submission") or {}).items()
            if key in {"status", "approved_mode", "rating_mode", "submitted_at", "reviewed_at", "match_date", "match_count", "rejection_reason"}
        } or None,
    }


def _player_ids_for_names(
    supabase: Any,
    *,
    club_id: str,
    names: list[str],
    requested: dict[str, int] | None,
) -> list[int | None]:
    requested_by_name = {
        _clean(name).casefold(): int(player_id)
        for name, player_id in (requested or {}).items()
        if _clean(name)
    }
    if not requested_by_name:
        return []
    # Keep one slot per name so manual entries never shift another player's link.
    ids = [requested_by_name.get(name.casefold()) for name in names]
    linked_ids = sorted({player_id for player_id in ids if player_id is not None})
    if not linked_ids:
        return []
    if len(linked_ids) != sum(player_id is not None for player_id in ids):
        raise PublicPlayGeneratorError("A club profile cannot occupy two places in this roster.")
    try:
        rows = _safe_rows(
            supabase.table("players")
            .select("id,name,public_alias,club_id,active,inactive_at")
            .eq("club_id", str(club_id))
            .in_("id", linked_ids)
            .execute()
        )
    except Exception as exc:
        raise RuntimeError("We couldn’t check the players. Please try again.") from exc
    by_id = {int(row["id"]): row for row in rows if row.get("id") is not None}
    for name, player_id in zip(names, ids):
        if player_id is None:
            continue
        row = by_id.get(int(player_id))
        if row is None or name.casefold() not in {
            _clean(row.get("name")).casefold(), _clean(public_player_name(row)).casefold()
        }:
            raise PublicPlayGeneratorError(f"Choose {name} from the player list again.")
    return ids


def preview_public_play_generator(
    supabase: Any,
    *,
    club_id: str,
    generator_kind: str,
    play_format: str,
    title: str,
    participant_names: list[Any],
    participant_player_ids: dict[str, int] | None,
    total_rounds: int,
    court_count: int,
    doubles_court_count: int = 0,
    singles_court_count: int = 0,
    standings_sort: str = "wins",
    scoring_mode: str = "scored",
    rating_mode: str = "unrated",
    event_format: str = "standard",
    world_cup: dict[str, Any] | None = None,
    _include_private: bool = False,
) -> dict[str, Any]:
    kind = _normalize_kind(generator_kind)
    fmt = _normalize_format(play_format)
    names = _normalize_names(participant_names)
    if event_format == "world_cup" and len(names) != len(participant_names):
        raise PublicPlayGeneratorError("World Cup needs a different player for each roster spot.")
    ids = _player_ids_for_names(
        supabase,
        club_id=str(club_id),
        names=names,
        requested=participant_player_ids,
    )
    try:
        preview = create_generator_preview(
            generator_kind=kind,
            play_format=fmt,
            title=_clean(title) or ("Round-Robin Generator" if kind == "round_robin" else "Ladder Generator"),
            participant_names=names,
            player_ids=ids,
            total_rounds=max(1, min(int(total_rounds or 1), 50)),
            court_count=max(0, min(int(court_count or 0), 20)),
            doubles_court_count=max(0, min(int(doubles_court_count or 0), 20)),
            singles_court_count=max(0, min(int(singles_court_count or 0), 20)),
            standings_sort=standings_sort,
            scoring_mode=scoring_mode,
            rating_mode=rating_mode,
            event_format=event_format,
            world_cup=world_cup,
        )
        preview = prepare_moneyball(supabase, club_id=club_id, event=preview)
    except ValueError as exc:
        raise PublicPlayGeneratorError(str(exc)) from exc
    if not _include_private:
        preview = public_event(preview)
    return {"ok": True, "preview": preview, "schedule_rows": schedule_export_rows(preview)}


def _find_creation_row(supabase: Any, *, club_id: str, operation_key: str) -> dict[str, Any] | None:
    try:
        row = _first(
            supabase.table("live_sessions")
            .select("*")
            .eq("club_id", str(club_id))
            .eq("creation_operation_key", str(operation_key))
            .limit(1)
            .execute()
        )
    except Exception:
        row = None
    return row if row and _is_generator_row(row) else None


def create_public_play_generator_session(
    supabase: Any,
    *,
    club_id: str,
    generator_kind: str,
    play_format: str,
    title: str,
    participant_names: list[Any],
    participant_player_ids: dict[str, int] | None,
    total_rounds: int,
    court_count: int,
    doubles_court_count: int = 0,
    singles_court_count: int = 0,
    preview_fingerprint: str | None,
    idempotency_key: str,
    requester_hash: str,
    token_secret: str | None = None,
    standings_sort: str = "wins",
    scoring_mode: str = "scored",
    rating_mode: str = "unrated",
    event_format: str = "standard",
    world_cup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    creation_fingerprint = None
    if event_format == "moneyball_expectations":
        creation_fingerprint = canonical_fingerprint({
            "generator_kind": generator_kind, "play_format": play_format, "title": title,
            "participant_names": participant_names, "participant_player_ids": participant_player_ids,
            "total_rounds": total_rounds, "court_count": court_count,
            "doubles_court_count": doubles_court_count, "singles_court_count": singles_court_count,
            "standings_sort": standings_sort, "scoring_mode": scoring_mode, "rating_mode": rating_mode,
            "event_format": event_format, "preview_fingerprint": preview_fingerprint,
        })
        key = creation_operation_key(club_id=club_id, action="create", idempotency_key=idempotency_key)
        existing = _find_creation_row(supabase, club_id=club_id, operation_key=key)
        if existing:
            if _state(existing).get("moneyball_creation_fingerprint") != creation_fingerprint:
                raise PublicLiveConflictError("This start request changed. Refresh before starting again.")
            # A response-loss retry must return the same frozen event even if club ratings changed.
            update_public_live_operation(supabase, club_id=club_id, operation_key_value=key,
                                         status="completed", result={})
            return {"ok": True, "edit_token": _edit_token(secret=_token_secret(token_secret), operation_key=key),
                    "session": public_play_generator_session_payload(existing), "idempotent_replay": True}
    preview_result = preview_public_play_generator(
        supabase,
        club_id=str(club_id),
        generator_kind=generator_kind,
        play_format=play_format,
        title=title,
        participant_names=participant_names,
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
    )
    preview = preview_result["preview"]
    supplied = str(preview_fingerprint or "").strip()
    if supplied and supplied != str(preview.get("previewFingerprint") or ""):
        raise PublicPlayGeneratorError("Your setup changed. Preview the schedule again before starting.")
    request_payload = {
        "event_type": str(preview.get("generatorKind") or ""),
        "play_format": str(preview.get("playFormat") or ""),
        "participant_names": [row.get("name") for row in preview.get("participants") or []],
        "participant_player_ids": participant_player_ids or {},
        "total_rounds": int(preview.get("totalRounds") or 1),
        "court_sizes": [int(preview.get("courtCount") or 0)],
        "doubles_court_count": int(preview.get("doublesCourtCount") or 0),
        "singles_court_count": int(preview.get("singlesCourtCount") or 0),
        "standings_sort": str(preview.get("standingsSort") or "wins"),
        "scoring_mode": str(preview.get("scoringMode") or "scored"),
        "rating_mode": str(preview.get("ratingMode") or "unrated"),
        "event_format": event_format,
        **({"world_cup": preview["worldCup"]} if is_world_cup(preview) else {}),
        "live_mode": "quick",
    }
    operation, existed = begin_public_live_operation(
        supabase,
        club_id=str(club_id),
        session_key=None,
        action="create",
        idempotency_key=idempotency_key,
        requester_hash=requester_hash,
        expected_version=None,
        request_payload=request_payload,
    )
    operation_key = str(operation.get("operation_key") or "")
    session_key = operation_key[:32]
    token = _edit_token(secret=_token_secret(token_secret), operation_key=operation_key)
    existing = _find_creation_row(supabase, club_id=str(club_id), operation_key=operation_key)
    if existing is not None:
        if str(operation.get("status") or "") != "completed":
            update_public_live_operation(
                supabase,
                club_id=str(club_id),
                operation_key_value=operation_key,
                status="completed",
                result={},
            )
        return {
            "ok": True,
            "edit_token": token,
            "session": public_play_generator_session_payload(existing),
            "idempotent_replay": bool(existed),
        }
    if existed and completed_operation_result(operation) is not None:
        raise PublicLiveRecoveryRequiredError(
            "It looks like this session started, but we can’t open it. "
            "Don’t start another one; contact club staff."
        )

    try:
        require_generator_starting_ratings(supabase, club_id=club_id, event=preview)
    except ValueError as exc:
        update_public_live_operation(supabase, club_id=club_id, operation_key_value=operation_key,
                                     status="rejected", error_text=str(exc))
        raise
    event = start_generator_event(preview)
    now = _now_iso()
    payload = {
        "club_id": str(club_id),
        "session_key": session_key,
        "title": _clean(title) or str(event.get("name") or "Play session"),
        "status": "active",
        "state": _base_state(club_id=str(club_id), event=event),
        "source": "public_play_generator",
        "version": 1,
        "edit_token_hash": hash_edit_token(token),
        "creation_operation_key": operation_key,
        "last_operation_key": operation_key,
        "last_request_fingerprint": str(operation.get("request_fingerprint") or ""),
        "created_at": now,
        "updated_at": now,
        "last_seen_at": now,
        "expires_at": _ttl_iso(),
    }
    if creation_fingerprint:
        payload["state"]["moneyball_creation_fingerprint"] = creation_fingerprint
    update_public_live_operation(
        supabase,
        club_id=str(club_id),
        operation_key_value=operation_key,
        status="running",
    )
    try:
        created = _first(supabase.table("live_sessions").insert(payload).execute())
    except Exception as exc:
        created = _find_creation_row(supabase, club_id=str(club_id), operation_key=operation_key)
        if created is None:
            update_public_live_operation(
                supabase,
                club_id=str(club_id),
                operation_key_value=operation_key,
                status="recovery_required",
                error_text=str(exc),
            )
            raise PublicLiveRecoveryRequiredError(
                "We couldn’t confirm that the session started. "
                "Retry the same request before starting a new session."
            ) from exc
    if created is None:
        raise PublicLiveRecoveryRequiredError(
            "The session may have started, but we can’t open it. "
            "Don’t start another one; contact club staff."
        )
    update_public_live_operation(
        supabase,
        club_id=str(club_id),
        operation_key_value=operation_key,
        status="completed",
        result={},
    )
    return {
        "ok": True,
        "edit_token": token,
        "session": public_play_generator_session_payload(created),
        "idempotent_replay": False,
    }


def build_public_play_generator_status(
    supabase: Any | None,
    *,
    club_id: str,
    writes_enabled: bool,
) -> dict[str, Any]:
    counts = {"round_robin": 0, "ladder": 0, "active": 0, "completed": 0}
    if supabase is not None:
        try:
            rows = _safe_rows(
                supabase.table("live_sessions")
                .select("club_id,status,state,expires_at")
                .eq("club_id", str(club_id))
                .limit(500)
                .execute()
            )
        except Exception:
            rows = []
        for row in rows:
            if not _is_generator_row(row) or not _not_expired(row):
                continue
            kind = str(_state(row).get("generator_kind") or "")
            status = str(row.get("status") or "")
            if kind in counts:
                counts[kind] += 1
            if status in counts:
                counts[status] += 1
    return {
        "enabled": True,
        "writes_enabled": bool(writes_enabled),
        "status": "ready_for_public_play_generators" if writes_enabled else "read_only",
        "warnings": [] if writes_enabled else ["Creating and editing play sessions is paused."],
        "counts": counts,
        "official_publish": False,
    }


def list_public_play_generator_sessions(
    supabase: Any,
    *,
    club_id: str,
    generator_kind: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    try:
        rows = _safe_rows(
            supabase.table("live_sessions")
            .select("*")
            .eq("club_id", str(club_id))
            .order("updated_at", desc=True)
            .limit(max(1, min(int(limit or 50), 100)))
            .execute()
        )
    except Exception:
        rows = []
    kind = _normalize_kind(generator_kind) if generator_kind else None
    sessions = [
        public_play_generator_session_payload(row)
        for row in rows
        if _is_generator_row(row, kind) and _not_expired(row)
    ]
    return {"ok": True, "sessions": sessions, "count": len(sessions)}


def _get_row(supabase: Any, *, club_id: str, session_key: str) -> dict[str, Any]:
    row = _first(
        supabase.table("live_sessions")
        .select("*")
        .eq("club_id", str(club_id))
        .eq("session_key", str(session_key))
        .limit(1)
        .execute()
    )
    if row is None or not _is_generator_row(row) or not _not_expired(row):
        raise PublicPlayGeneratorError("We couldn’t find this session.")
    return row


def get_public_play_generator_session(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
) -> dict[str, Any]:
    return {
        "ok": True,
        "session": public_play_generator_session_payload(
            _get_row(supabase, club_id=str(club_id), session_key=str(session_key))
        ),
    }


def _validate_editable(row: dict[str, Any], *, edit_token: str, allow_completed: bool = False) -> None:
    if not edit_token_matches(edit_token, str(row.get("edit_token_hash") or "")):
        raise PermissionError("This organizer link is no longer valid.")
    official = _state(row).get("official_publish") or {}
    if _state(row).get("generator_submission") or official.get("published_at") or official.get("published_match_ids"):
        raise PublicPlayGeneratorError("Submitted results are locked for administrator review.")
    allowed_statuses = {"active", "completed"} if allow_completed else {"active"}
    if str(row.get("status") or "") not in allowed_statuses:
        raise PublicPlayGeneratorError("This session is complete, so it can’t be edited.")
    if str(row.get("pending_operation_key") or ""):
        raise PublicLiveRecoveryRequiredError(
            "A previous change is still pending. "
            "Retry that same action before making another change."
        )


def _mutation_operation_identity(row: dict[str, Any], operation: dict[str, Any]) -> dict[str, str]:
    fields = ("club_id", "session_key", "operation_key", "request_fingerprint")
    expected = {key: str(operation.get(key) or "") for key in fields}
    if not all(expected.values()) or any(expected[key] != str(row.get(key) or "") for key in ("club_id", "session_key")):
        raise PublicLiveConflictError("This operation belongs to a different session or request.")
    return expected


def _committed_mutation_receipt(supabase: Any, *, row: dict[str, Any], operation: dict[str, Any]) -> dict[str, Any] | None:
    """Check immutable commit evidence, scoped to the authorized session/request."""
    expected = _mutation_operation_identity(row, operation)
    try:
        receipt = _first(supabase.table("play_generator_mutation_receipts").select("*")
                         .eq("operation_key", expected["operation_key"]).limit(1).execute())
    except Exception as exc:
        raise PublicLiveRecoveryRequiredError(
            "We couldn’t confirm the last change. Retry the same action before making another change."
        ) from exc
    if receipt is not None and any(str(receipt.get(key) or "") != value for key, value in expected.items()):
        raise PublicLiveConflictError("This operation belongs to a different session or request.")
    return receipt


def _recovered_mutation_row(supabase: Any, *, row: dict[str, Any], operation: dict[str, Any]) -> dict[str, Any] | None:
    if _committed_mutation_receipt(supabase, row=row, operation=operation) is None:
        return None
    try:
        current = _first(supabase.table("live_sessions").select("*")
                         .eq("club_id", row["club_id"]).eq("session_key", row["session_key"])
                         .limit(1).execute())
    except Exception as exc:
        raise PublicLiveRecoveryRequiredError("This change was saved, but the session could not be reloaded.") from exc
    if current is None or _state(current).get("mode") != _state(row).get("mode"):
        raise PublicLiveRecoveryRequiredError("This change was saved, but the session could not be reloaded.")
    return current


def _confirmed_mutation_replay(supabase: Any, *, row: dict[str, Any], operation: dict[str, Any]) -> bool:
    _mutation_operation_identity(row, operation)
    # Completed legacy ledger entries remain valid even if they predate receipts.
    if completed_operation_result(operation) is not None:
        return True
    if _committed_mutation_receipt(supabase, row=row, operation=operation) is None:
        return False
    try:
        update_public_live_operation(supabase, club_id=str(row["club_id"]),
                                     operation_key_value=str(operation["operation_key"]), status="completed", result={})
    except PublicLiveRecoveryRequiredError:
        # Immutable receipt proof survives a failed ledger acknowledgement.
        pass
    return True


def _update_cas(supabase: Any, *, row: dict[str, Any], patch: dict[str, Any], operation: dict[str, Any]) -> dict[str, Any]:
    from jupr_app.services.admin_round_robin_hub_service import HubCommitRejectedError
    expected = int(row.get("version") or 1)
    operation_key = str(operation.get("operation_key") or "")
    payload = {**patch, "version": expected + 1, "last_operation_key": operation_key,
               "last_request_fingerprint": str(operation.get("request_fingerprint") or ""),
               "updated_at": _now_iso(), "last_seen_at": _now_iso()}
    try:
        if _state(row).get("round_robin_hub_id"):
            from jupr_app.services.admin_round_robin_hub_service import persist_linked_generator_patch
            return persist_linked_generator_patch(supabase, before=row, patch=payload,
                expected_version=str(row.get("updated_at") or row.get("created_at") or ""))
        response = supabase.rpc("commit_public_play_generator_session", {
            "p_club_id": str(row["club_id"]), "p_session_key": str(row["session_key"]),
            "p_expected_version": str(row.get("updated_at") or row.get("created_at") or ""),
            "p_expected_numeric_version": expected, "p_patch": payload,
            "p_operation_key": operation_key, "p_request_fingerprint": str(operation["request_fingerprint"]),
        }).execute()
        updated = dict(response.data) if isinstance(response.data, dict) else _first(response)
    except (PublicLiveConflictError, HubCommitRejectedError):
        # These types prove either prewrite validation or a rolled-back commit.
        # A generic ValueError may instead be JSON decoding after a real commit.
        raise
    except Exception as exc:
        code = str(getattr(exc, "code", "") or "")
        if code in {"PT409", "40001"}:
            raise PublicLiveConflictError("This session changed. Refresh before continuing.") from exc
        if code in {"22023", "55000"}:
            raise PublicPlayGeneratorError(str(getattr(exc, "message", "") or str(exc))) from exc
        current = _recovered_mutation_row(supabase, row=row, operation=operation)
        if current is not None:
            return current
        raise PublicLiveRecoveryRequiredError(
            "We couldn’t confirm the last change. Retry the same action before making another change."
        ) from exc
    if updated is not None:
        return updated
    current = _recovered_mutation_row(supabase, row=row, operation=operation)
    if current is not None:
        return current
    raise PublicLiveRecoveryRequiredError("We couldn’t confirm the last change. Retry the same action.")


def _run_mutation(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    edit_token: str,
    expected_version: int,
    idempotency_key: str,
    requester_hash: str,
    action: str,
    request_payload: dict[str, Any],
    mutate: Callable[[dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]],
    allow_completed: bool = False,
) -> dict[str, Any]:
    row = _get_row(supabase, club_id=str(club_id), session_key=str(session_key))
    if not edit_token_matches(edit_token, str(row.get("edit_token_hash") or "")):
        raise PermissionError("This organizer link is no longer valid.")
    operation, existed = begin_public_live_operation(
        supabase,
        club_id=str(club_id),
        session_key=str(session_key),
        action=f"generator_{action}",
        idempotency_key=idempotency_key,
        requester_hash=requester_hash,
        expected_version=int(expected_version),
        request_payload=request_payload,
    )
    operation_key = str(operation.get("operation_key") or "")
    if existed and _confirmed_mutation_replay(supabase, row=row, operation=operation):
        row = _get_row(supabase, club_id=str(club_id), session_key=str(session_key))
        if not edit_token_matches(edit_token, str(row.get("edit_token_hash") or "")):
            raise PermissionError("This organizer link is no longer valid.")
        return {"ok": True, "session": public_play_generator_session_payload(row),
                "idempotent_replay": True, "confirmed_commit": True}
    try:
        _validate_editable(
            row, edit_token=edit_token,
            allow_completed=allow_completed or (
                action in {"reopen", "advance"}
                and _event_from_state(_state(row)).get("generatorKind") == "round_robin"
            ),
        )
    except Exception as exc:
        if str(operation.get("status") or "") != "completed":
            update_public_live_operation(
                supabase,
                club_id=str(club_id),
                operation_key_value=operation_key,
                status="recovery_required" if isinstance(exc, PublicLiveRecoveryRequiredError) else "rejected",
                error_text=str(exc),
            )
        raise
    if int(row.get("version") or 1) != int(expected_version):
        update_public_live_operation(
            supabase,
            club_id=str(club_id),
            operation_key_value=operation_key,
            status="rejected",
            error_text="stale version",
        )
        raise PublicLiveConflictError("This session changed. Refresh before continuing.")
    update_public_live_operation(
        supabase,
        club_id=str(club_id),
        operation_key_value=operation_key,
        status="running",
    )
    state = _state(row)
    event = _event_from_state(state)
    try:
        next_event, extra_patch = mutate(event)
        if action == "roster":
            require_generator_starting_ratings(supabase, club_id=club_id, event=next_event, before=event)
        elif (action == "details" and row.get("status") == "active"
              and event.get("ratingMode") != "rated" and next_event.get("ratingMode") == "rated"):
            require_generator_starting_ratings(supabase, club_id=club_id, event=next_event)
    except Exception as exc:
        # Planning and rating checks precede the session write. This attempt can be safely retried.
        validation_error = isinstance(exc, ValueError)
        update_public_live_operation(
            supabase,
            club_id=str(club_id),
            operation_key_value=operation_key,
            status="rejected",
            error_text=str(exc) if validation_error else "The generator could not prepare the change.",
        )
        if validation_error:
            raise PublicPlayGeneratorError(str(exc)) from exc
        raise
    patch = {"state": _put_event(state, next_event), **dict(extra_patch or {})}
    if str(row.get("status")) == "completed" and str(next_event.get("status")) == "active":
        patch["expires_at"] = _ttl_iso()
    # A deliberately retained session must stay retained when reopened or when
    # a playoff starts; those actions otherwise restore the temporary TTL.
    if "expires_at" in row and row["expires_at"] is None and "expires_at" in patch:
        patch["expires_at"] = None
    try:
        updated = _update_cas(supabase, row=row, patch=patch, operation=operation)
    except (PublicLiveConflictError, ValueError) as exc:
        update_public_live_operation(
            supabase,
            club_id=str(club_id),
            operation_key_value=operation_key,
            status="rejected",
            error_text=str(exc),
        )
        raise
    except Exception as exc:
        update_public_live_operation(
            supabase,
            club_id=str(club_id),
            operation_key_value=operation_key,
            status="recovery_required",
            error_text=str(exc),
        )
        raise
    update_public_live_operation(
        supabase,
        club_id=str(club_id),
        operation_key_value=operation_key,
        status="completed",
        result={},
    )
    return {
        "ok": True,
        "session": public_play_generator_session_payload(updated),
        "idempotent_replay": False,
        "confirmed_commit": True,
    }


def save_public_play_generator_round(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    round_number: int,
    scores: list[dict[str, Any]],
    edit_token: str,
    expected_version: int,
    idempotency_key: str,
    requester_hash: str,
) -> dict[str, Any]:
    return _run_mutation(
        supabase,
        club_id=club_id,
        session_key=session_key,
        edit_token=edit_token,
        expected_version=expected_version,
        idempotency_key=idempotency_key,
        requester_hash=requester_hash,
        action="scores",
        allow_completed=True,
        request_payload={"round_number": int(round_number), "scores": scores},
        mutate=lambda event: (
            save_generator_round(event, round_number=int(round_number), scores=scores),
            {},
        ),
    )



def mark_public_play_generator_round_played(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    round_number: int,
    edit_token: str,
    expected_version: int,
    idempotency_key: str,
    requester_hash: str,
) -> dict[str, Any]:
    def mutate(event: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        next_event = mark_generator_round_played(
            event,
            round_number=int(round_number),
        )
        if int(next_event.get("currentRoundNumber") or 1) == int(round_number):
            next_event = advance_generator_event(next_event)
        if str(next_event.get("status") or "") == "completed":
            now = _now_iso()
            return next_event, {"status": "completed", "completed_at": now}
        return next_event, {}

    return _run_mutation(
        supabase,
        club_id=club_id,
        session_key=session_key,
        edit_token=edit_token,
        expected_version=expected_version,
        idempotency_key=idempotency_key,
        requester_hash=requester_hash,
        action="played",
        request_payload={"round_number": int(round_number)},
        mutate=mutate,
    )


def skip_public_play_generator_round(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    round_number: int,
    reason: str,
    edit_token: str,
    expected_version: int,
    idempotency_key: str,
    requester_hash: str,
) -> dict[str, Any]:
    return _run_mutation(
        supabase,
        club_id=club_id,
        session_key=session_key,
        edit_token=edit_token,
        expected_version=expected_version,
        idempotency_key=idempotency_key,
        requester_hash=requester_hash,
        action="skip",
        allow_completed=True,
        request_payload={"round_number": int(round_number), "reason": _clean(reason, limit=300)},
        mutate=lambda event: (
            skip_generator_round(event, round_number=int(round_number), reason=reason),
            {},
        ),
    )


def reopen_public_play_generator_round(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    round_number: int,
    edit_token: str,
    expected_version: int,
    idempotency_key: str,
    requester_hash: str,
) -> dict[str, Any]:
    return _run_mutation(
        supabase,
        club_id=club_id,
        session_key=session_key,
        edit_token=edit_token,
        expected_version=expected_version,
        idempotency_key=idempotency_key,
        requester_hash=requester_hash,
        action="reopen",
        request_payload={"round_number": int(round_number)},
        mutate=lambda event: (
            reopen_generator_round(event, round_number=int(round_number)),
            {"status": "active", "completed_at": None},
        ),
    )


def select_public_play_generator_round(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    round_number: int,
    edit_token: str,
    expected_version: int,
    idempotency_key: str,
    requester_hash: str,
) -> dict[str, Any]:
    return _run_mutation(
        supabase,
        club_id=club_id,
        session_key=session_key,
        edit_token=edit_token,
        expected_version=expected_version,
        idempotency_key=idempotency_key,
        requester_hash=requester_hash,
        action="select",
        allow_completed=True,
        request_payload={"round_number": int(round_number)},
        mutate=lambda event: (
            select_generator_round(event, round_number=int(round_number)),
            {"status": "active", "completed_at": None},
        ),
    )


def advance_public_play_generator_session(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    edit_token: str,
    expected_version: int,
    idempotency_key: str,
    requester_hash: str,
    world_cup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    def mutate(event: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        next_event = advance_generator_event(event, world_cup=world_cup)
        if str(next_event.get("status") or "") == "completed":
            now = _now_iso()
            return next_event, {"status": "completed", "completed_at": now}
        return next_event, {"status": "active", "completed_at": None}

    return _run_mutation(
        supabase,
        club_id=club_id,
        session_key=session_key,
        edit_token=edit_token,
        expected_version=expected_version,
        idempotency_key=idempotency_key,
        requester_hash=requester_hash,
        action="advance",
        request_payload={"world_cup": world_cup} if world_cup else {},
        mutate=mutate,
    )


def start_public_play_generator_playoff(
    supabase: Any, *, club_id: str, session_key: str, playoff_format: str,
    edit_token: str, expected_version: int, idempotency_key: str, requester_hash: str,
) -> dict[str, Any]:
    return _run_mutation(
        supabase, club_id=club_id, session_key=session_key, edit_token=edit_token,
        expected_version=expected_version, idempotency_key=idempotency_key,
        requester_hash=requester_hash, action="playoff", allow_completed=True,
        request_payload={"playoff_format": playoff_format},
        mutate=lambda event: (start_generator_playoff(event, playoff_format=playoff_format),
                              {"status": "active", "completed_at": None, "expires_at": _ttl_iso()}),
    )


def mutate_public_play_generator_roster(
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
    edit_token: str,
    expected_version: int,
    idempotency_key: str,
    requester_hash: str,
) -> dict[str, Any]:
    if player_id is not None:
        _player_ids_for_names(
            supabase,
            club_id=str(club_id),
            names=[_clean(name) or "Player"],
            requested={_clean(name) or "Player": int(player_id)},
        )
    request_payload = {
        "action": str(action),
        "participant_id": participant_id,
        "name_supplied": bool(_clean(name)),
        "linked_player": player_id is not None,
        "substitute_scope": substitute_scope,
        "roster_count": len(roster_order or []),
        "participant_ids": list(participant_ids or []),
        "court_number": court_number,
    }
    return _run_mutation(
        supabase,
        club_id=club_id,
        session_key=session_key,
        edit_token=edit_token,
        expected_version=expected_version,
        idempotency_key=idempotency_key,
        requester_hash=requester_hash,
        action="roster",
        request_payload=request_payload,
        mutate=lambda event: (
            mutate_generator_roster(
                event,
                action=action,
                participant_id=participant_id,
                name=name,
                player_id=player_id,
                substitute_scope=substitute_scope,
                roster_order=roster_order,
                participant_ids=participant_ids,
                court_number=court_number,
            ),
            {},
        ),
    )


def complete_public_play_generator_session(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    edit_token: str,
    expected_version: int,
    idempotency_key: str,
    requester_hash: str,
) -> dict[str, Any]:
    def mutate(event: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        next_event = complete_generator_event(event)
        return next_event, {"status": "completed", "completed_at": next_event["completedAt"]}

    return _run_mutation(
        supabase,
        club_id=club_id,
        session_key=session_key,
        edit_token=edit_token,
        expected_version=expected_version,
        idempotency_key=idempotency_key,
        requester_hash=requester_hash,
        action="complete",
        request_payload={},
        mutate=mutate,
    )


def build_public_play_generator_export(
    supabase: Any,
    *,
    club_id: str,
    session_key: str,
    export_format: str,
) -> dict[str, Any]:
    session = get_public_play_generator_session(
        supabase,
        club_id=str(club_id),
        session_key=str(session_key),
    )["session"]
    clean_format = str(export_format or "csv").strip().lower()
    if clean_format == "json":
        return {
            "content": json.dumps(session, indent=2, sort_keys=True),
            "media_type": "application/json",
            "filename": f"play-generator-{session_key}.json",
        }
    if clean_format != "csv":
        raise PublicPlayGeneratorError("Export format must be csv or json.")
    event = session.get("event") or {}
    participants = {
        str(row.get("id")): str(row.get("name") or row.get("id") or "")
        for row in event.get("participants") or []
    }
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["round", "court", "side_a", "score_a", "score_b", "side_b", "byes", "status"])
    if is_world_cup(event):
        cup = session["world_cup"]
        for pool in (cup.get("openingSchedule") or []) + cup["pools"]:
            for game in pool["games"]:
                writer.writerow([game["round"], f"{pool['label']} · Court {game['court']}",
                                 " / ".join(game["sideA"]), game["scoreA"], game["scoreB"], " / ".join(game["sideB"]),
                                 " / ".join(game.get("byes", [])), "saved" if game["scoreA"] is not None else "scheduled"])
    for round_row in ([] if is_world_cup(event) else event.get("rounds") or []):
        matches = list(round_row.get("matches") or []) or [
            match
            for court in round_row.get("courts") or []
            for match in court.get("matches") or []
        ]
        byes = " / ".join(participants.get(str(pid), str(pid)) for pid in round_row.get("byeParticipantIds") or [])
        for match in matches:
            side_a = " / ".join(participants.get(str(pid), str(pid)) for pid in match.get("sideA") or match.get("teamA") or [])
            side_b = " / ".join(participants.get(str(pid), str(pid)) for pid in match.get("sideB") or match.get("teamB") or [])
            writer.writerow(
                [
                    round_row.get("number"),
                    match.get("court") or "",
                    side_a,
                    match.get("scoreA") if match.get("scoreA") is not None else "",
                    match.get("scoreB") if match.get("scoreB") is not None else "",
                    side_b,
                    byes,
                    round_row.get("status") or "",
                ]
            )
    return {
        "content": output.getvalue(),
        "media_type": "text/csv; charset=utf-8",
        "filename": f"play-generator-{session_key}.csv",
    }
