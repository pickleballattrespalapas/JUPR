"""Revocable, stage-scoped World Cup scorecards with one write per game."""
from __future__ import annotations

import base64
import hashlib
import hmac
from typing import Any
from uuid import uuid4

from jupr_app.domain.world_cup import (
    StalePoolScore, current_pools, is_world_cup, pool_schedule, save_pool_game,
)
from jupr_app.services.generator_sharing_service import (
    _authorized_operator, _cas, _version, sharing_row,
)
from jupr_app.services.public_live_operation_service import (
    PublicLiveConflictError, PublicLiveRecoveryRequiredError, begin_public_live_operation,
    edit_token_matches, update_public_live_operation,
)
from jupr_app.services.public_play_generator_service import (
    _confirmed_mutation_replay, _event_from_state, _first, _put_event, _state, _token_secret, _ttl_iso,
)

Row = dict[str, Any]
EXPIRED = "This pool link has ended. Ask the organizer for a new link."


def _owner(row: Row, token: str) -> bool:
    return bool(token and _state(row)["mode"] == "public_play_generator"
                and edit_token_matches(token, str(row.get("edit_token_hash") or "")))


def _event(row: Row, key: str, *, allow_completed: bool = False) -> Row:
    state = _state(row)
    event = _event_from_state(state)
    official = state.get("official_publish") or {}
    if (not is_world_cup(event) or key not in current_pools(event)
            or (row["status"] != "active" and not allow_completed)
            or state.get("round_robin_hub_id") or state.get("generator_submission")
            or official.get("published_at") or official.get("published_match_ids")):
        raise PermissionError(EXPIRED)
    return event


def _token(row: Row, key: str, grant: Row) -> str:
    scope = f"jupr:world-cup:v1:{row['club_id']}:{row['session_key']}:{key}:{grant['player']}:{grant['nonce']}"
    digest = hmac.new(_token_secret().encode(), scope.encode(), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")


def manage_pool_link(db: Any, *, club_id: str, session_key: str, pool_key: str, action: str,
                     expected_version: str | int, player_id: str | None = None,
                     admin_authorized: bool = False, edit_token: str | None = None) -> Row:
    row = sharing_row(db, club_id=club_id, session_key=session_key)
    if not (admin_authorized or _owner(row, edit_token or "")):
        raise PermissionError("Only the organizer can assign a pool manager.")
    event = _event(row, pool_key)
    if row.get("pending_operation_key") or str(expected_version) != (
            _version(row) if admin_authorized else str(row.get("version") or 1)):
        raise PublicLiveConflictError("The session changed. Refresh before managing this pool.")
    club = _first(db.table("clubs").select("slug").eq("id", club_id).limit(1).execute())
    if not club or not club.get("slug"):
        raise ValueError("This club’s public link is unavailable.")
    state = _state(row)
    grants = state.setdefault("world_cup_managers", {})
    previous = grants.get(pool_key)
    token = None
    if action == "pool_assign":
        if player_id not in current_pools(event)[pool_key]["ids"]:
            raise ValueError("Choose a player in this pool.")
        if not previous or previous["player"] != player_id:
            grants[pool_key] = {"player": player_id, "nonce": uuid4().hex}
        token = _token(row, pool_key, grants[pool_key])
    elif action == "pool_revoke":
        grants.pop(pool_key, None)
    else:
        raise ValueError("Choose a pool management action.")
    if previous != grants.get(pool_key):
        _cas(db, row, {"state": state})
    # This action never enables public access to the rest of the session.
    return {"ok": True, "club_slug": str(club["slug"]), "pool_token": token}


def _manager(row: Row, key: str, token: str) -> str:
    event = _event(row, key)
    grant = (_state(row).get("world_cup_managers") or {}).get(key)
    if (not grant or grant["player"] not in current_pools(event)[key]["ids"]
            or not token.isascii() or not hmac.compare_digest(_token(row, key, grant), token)):
        raise PermissionError(EXPIRED)
    return grant["player"]


def _card(row: Row, key: str) -> Row:
    event = _event_from_state(_state(row))
    manager = (_state(row).get("world_cup_managers") or {}).get(key) or {}
    return {"ok": True, "title": row.get("title") or event["name"],
            "pool": {**pool_schedule(event, key), "managerId": manager.get("player")}}


def get_managed_pool(db: Any, *, club_id: str, session_key: str, pool_key: str, token: str) -> Row:
    row = sharing_row(db, club_id=club_id, session_key=session_key)
    _manager(row, pool_key, token)
    return _card(row, pool_key)


def _authorized_scorer(row: Row, key: str, token: str, admin: bool) -> str:
    if admin or _owner(row, token):
        _event(row, key, allow_completed=True)
        return "admin" if admin else "organizer"
    try:
        _authorized_operator(row, token)
    except PermissionError:
        return _manager(row, key, token)
    _event(row, key)
    return "session_operator"


def score_world_cup_game(db: Any, *, club_id: str, session_key: str, pool_key: str, game: Row,
                         idempotency_key: str, requester_hash: str, token: str = "",
                         admin_authorized: bool = False) -> Row:
    def load():
        return sharing_row(db, club_id=club_id, session_key=session_key)

    row = load()
    actor = _authorized_scorer(row, pool_key, token, admin_authorized)
    operation, existed = begin_public_live_operation(
        db, club_id=club_id, session_key=session_key, action="world_cup_game",
        idempotency_key=idempotency_key, requester_hash=requester_hash,
        expected_version=game["version"] + 1,
        request_payload={"session_key": session_key, "pool": pool_key, "actor": actor, **game},
    )
    if existed and _confirmed_mutation_replay(db, row=row, operation=operation):
        row = load()
        _authorized_scorer(row, pool_key, token, admin_authorized)
        return {**_card(row, pool_key), "idempotent_replay": True}

    def mark(status: str, **kwargs):
        update_public_live_operation(db, club_id=club_id, operation_key_value=operation["operation_key"],
                                     status=status, **kwargs)

    try:
        mark("running")
        # Different courts often finish together. Retry only a proven row-version
        # conflict, rechecking access, the actual game version and phase each time.
        for attempt in range(6):
            if attempt:
                row = load()
                _authorized_scorer(row, pool_key, token, admin_authorized)
            if row.get("pending_operation_key"):
                raise PublicLiveConflictError("An organizer change is pending. Refresh before scoring.")
            event = _event_from_state(_state(row))
            try:
                save_pool_game(event, pool_key, **game)
            except StalePoolScore as exc:
                raise PublicLiveConflictError(str(exc)) from exc
            patch = {"state": _put_event(_state(row), event)}
            if _state(row)["mode"] == "public_play_generator" and row["status"] == "active":
                patch["expires_at"] = _ttl_iso()
            try:
                updated = _cas(db, row, patch, operation=operation)
                break
            except PublicLiveConflictError:
                if attempt == 5:
                    raise
    except (ValueError, PublicLiveConflictError, PermissionError, LookupError) as exc:
        mark("rejected", error_text=str(exc))
        raise
    except Exception as exc:
        mark("recovery_required", error_text="Pool score needs confirmation.")
        raise PublicLiveRecoveryRequiredError("Retry the same score to confirm it.") from exc
    mark("completed", result={})
    return {**_card(updated, pool_key), "idempotent_replay": False}
