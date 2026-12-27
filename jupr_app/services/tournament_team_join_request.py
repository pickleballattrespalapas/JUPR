"""Private, verified requests for an open four-player team spot.

A request is only a message. The captain still uses the normal PCS invitation
flow. The team operations ledger stores delivery claims and keyed fingerprints,
never names, addresses, message bodies, verification codes or private URLs.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from html import escape
import hmac
import json
import re
import secrets
from urllib.parse import urlencode

from postgrest.exceptions import APIError

from jupr_app.config import (
    EMAIL_MODE_DRY_RUN, EMAIL_MODE_STAGING_REDIRECT, get_email_mode, get_env_or_default,
    get_registration_confirmation_token_secret,
)
from jupr_app.domain.notifications.smtp_mailer import send_email_with_inline_chart
from jupr_app.domain.tournament_four_player_team import TEAM_SLOTS
from jupr_app.domain.tournament_registration_confirmation_tokens import build_registration_confirmation_token
from jupr_app.domain.tournament_registration_repo import (
    get_public_tournament_bundle, get_registration_by_id, list_four_player_teams, team_opening_key,
)
from jupr_app.services.admin_tournament_team_competition_service import resolve_team_invitation_base_url
from jupr_app.services.public_tournament_partner_request_service import _email_is_contact_allowed

_TABLE = "tournament_team_operations"
_VERIFY = "team_join_verify"
_SEND = "team_join_request"
_STALE = "This team opening has changed or closed. Please check the roster."
_INVALID = "The code is incorrect or expired. Check your email or request another code."
_ADDRESS = re.compile(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,63}")


class JoinRequestError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _digest(*values: str) -> str:
    payload = json.dumps(["team-join-v1", *values], separators=(",", ":")).encode()
    return hmac.digest(get_registration_confirmation_token_secret().encode(), payload, "sha256").hex()


def _opening(db, club_id: str, tournament_id: str, key: str):
    tournament, settings, days, events = get_public_tournament_bundle(
        db, club_id=club_id, tournament_id=tournament_id
    )
    if not tournament or not settings:
        raise JoinRequestError(_STALE, 409)
    events_by_id = {event["id"]: event for event in events}
    teams = [team for team in list_four_player_teams(db, tournament_id)
             if team.get("status") == "FORMING" and not team.get("draw_id")]
    members = db.table("tournament_four_player_team_members").select(
        "team_id,slot,registration_id,status,invited_email,event_option_id"
    ).eq("tournament_id", tournament_id).in_("status", ["ACCEPTED", "INVITED"]).execute().data
    if len(members) >= 1000:
        # Fail closed if PostgREST may have capped the membership snapshot.
        raise JoinRequestError("We couldn’t check all team spots. Contact the organizer.", 503)
    for team in teams:
        event = events_by_id.get(team["event_option_id"], {})
        active = [row for row in members if row["team_id"] == team["id"]
                  and row["event_option_id"] == team["event_option_id"]]
        slots = [slot for slot in TEAM_SLOTS if all(m["slot"] != slot for m in active)]
        if team_opening_key(tournament, settings, days, event, team["id"], slots) != key:
            continue
        captain_id = team.get("captain_registration_id")
        if not captain_id or not any(m.get("registration_id") == captain_id and m["status"] == "ACCEPTED" for m in active):
            break
        selected = (db.table("tournament_registration_selections").select("id").eq("tournament_id", tournament_id)
                    .eq("registration_id", captain_id).eq("event_option_id", event["id"]).limit(1).execute().data)
        if not selected:
            break
        captain = get_registration_by_id(db, tournament_id, captain_id) or {}
        address = str(captain.get("email") or "").strip().lower()
        if (str(captain.get("status")).upper() not in {"CONFIRMED", "ADMIN_CONFIRMED"}
                or not _ADDRESS.fullmatch(address) or not _email_is_contact_allowed(address)):
            break
        return tournament, event, team, address, active
    raise JoinRequestError(_STALE, 409)


def _deliver(*, to: str, subject: str, lines: list[str], reply_to: str | None = None, url: str = "") -> str:
    mode = get_email_mode()
    if mode == EMAIL_MODE_DRY_RUN:
        return "dry_run"
    if mode == EMAIL_MODE_STAGING_REDIRECT:
        to = get_env_or_default("JUPR_STAGING_EMAIL_REDIRECT_TO")
        if not to:
            raise RuntimeError("Missing staging email destination")
        reply_to = None
    html = "".join(f'<p style="white-space:pre-wrap">{escape(line)}</p>' for line in lines)
    if url:
        html += f'<p><a href="{escape(url, quote=True)}">Manage my team in PCS</a></p>'
        lines = [*lines, "Manage my team in PCS: " + url]
    send_email_with_inline_chart(
        to_email=to, subject=subject, text_body="\n\n".join(lines), html_body=html,
        reply_to=reply_to, chart_png_bytes=None,
    )
    return "sent" if mode != EMAIL_MODE_STAGING_REDIRECT else "staging_redirect"


def _claim(db, row: dict) -> bool:
    # The primary key also guards simultaneous retries on different API workers.
    try:
        db.table(_TABLE).insert(row).execute()
        return True
    except APIError as exc:
        if exc.code != "23505":
            raise
        return False


def _finish(db, key: str, status: str) -> None:
    now = datetime.now(timezone.utc).isoformat()
    db.table(_TABLE).update({
        "status": "COMPLETED" if status != "failed" else "RECOVERY_REQUIRED",
        "result_json": {"delivery": status}, "updated_at": now, "completed_at": now,
    }).eq("operation_key", key).eq("status", "INTENT").execute()


def request_team_spot(db, *, club_id: str, tournament_id: str, opening: str, name: str,
                      email: str, message: str, code: str | None = None) -> dict:
    email, name, message = email.strip().lower(), " ".join(name.split()), message.strip()
    if not name or not _ADDRESS.fullmatch(email) or not _email_is_contact_allowed(email):
        raise JoinRequestError("Enter your name and a valid email address.")
    tournament, event, team, captain, active = _opening(db, club_id, tournament_id, opening)
    now = datetime.now(timezone.utc)
    actor = _digest("requester", club_id, tournament_id, email)
    scope = _digest("opening", actor, opening, captain)
    base = dict(club_id=club_id, tournament_id=tournament_id, surface="registration",
                entity_type="tournament_four_player_team", entity_id=team["id"], actor=actor)
    recent = (db.table(_TABLE).select("operation_key,request_fingerprint,actor,status,created_at,attempt_count")
              .eq("tournament_id", tournament_id).eq("action", _VERIFY)
              .gte("created_at", (now - timedelta(hours=1)).isoformat())
              .order("created_at", desc=True).limit(101).execute().data)
    mine = [row for row in recent if row["actor"] == actor]
    if code is None:
        if len(recent) >= 100 or len(mine) >= 4:
            raise JoinRequestError("Too many email requests. Please try again later.", 429)
        # One message per address per two-minute window, across all teams.
        bucket = str(int(now.timestamp()) // 120)
        key = "team-verify:" + _digest(actor, bucket)
        pin = f"{secrets.randbelow(100_000_000):08d}"
        if not _claim(db, dict(base, operation_key=key, action=_VERIFY, status="INTENT",
                               request_fingerprint=_digest(scope, key, pin), attempt_count=0)):
            raise JoinRequestError("Please wait two minutes before requesting another email.", 429)
        try:
            result = _deliver(to=email, subject="Your PCS team request code", lines=[
                f"Enter {pin} in PCS to send your private team request.",
                "The code expires in 10 minutes. If you didn’t request this code, you can ignore this email.",
            ])
        except Exception:
            _finish(db, key, "failed")
            raise JoinRequestError("We couldn’t send your code. Please try again later.", 503) from None
        _finish(db, key, result)
        return {"ok": True, "status": "verify" if result == "sent" else "preview"}

    # Only the newest challenge for the mailbox is valid. Count each guess
    # before comparison and reject a concurrent attempt that lost the update.
    challenge = mine[0] if mine else {}
    if (challenge.get("status") != "COMPLETED" or challenge["attempt_count"] >= 5
            or datetime.fromisoformat(challenge["created_at"].replace("Z", "+00:00")) <= now - timedelta(minutes=10)):
        raise JoinRequestError(_INVALID)
    attempt = challenge["attempt_count"]
    claimed = (db.table(_TABLE).update({"attempt_count": attempt + 1})
               .eq("operation_key", challenge["operation_key"]).eq("attempt_count", attempt).execute().data)
    if not claimed or not hmac.compare_digest(challenge["request_fingerprint"],
                                               _digest(scope, challenge["operation_key"], code)):
        raise JoinRequestError(_INVALID)
    if email == captain or any(str(m.get("invited_email") or "").strip().lower() == email for m in active):
        raise JoinRequestError("You already have a spot or invitation on this team.", 409)
    # Do not store private fields. The captain receives the verified contact
    # directly, and the regular captain-only invite page handles any approval.
    destination = resolve_team_invitation_base_url(db, club_id=club_id)
    token = build_registration_confirmation_token(
        tournament_id=tournament_id, registration_id=team["captain_registration_id"],
        email=captain, expires_in_seconds=48 * 3600,
    )
    url = destination + "/tournament-registration/confirmation?" + urlencode({"confirmation_token": token})
    key = "team-request:" + _digest(actor, team["id"], captain, now.date().isoformat())
    fingerprint = _digest(scope, name, message)
    if not _claim(db, dict(base, operation_key=key, action=_SEND,
                           request_fingerprint=fingerprint, status="INTENT")):
        previous = db.table(_TABLE).select("status,request_fingerprint").eq("operation_key", key).execute().data
        if previous and previous[0]["status"] == "COMPLETED":
            return {"ok": True, "status": "already_sent"}
        raise JoinRequestError("We couldn’t confirm delivery. Please contact the organizer.", 503)
    try:
        result = _deliver(
            to=captain, reply_to=email, subject="A player requested to join your PCS team",
            lines=[
                f"{name} would like to join {team['name']} for {tournament['name']} ({event.get('division_name') or event['label']}).",
                *([f"Message from {name}:\n{message}"] if message else []),
                f"Reply to {name} at {email} or open your team and select “Invite players to open spots” to send an invitation.",
                "The spot stays open until you invite someone. Keep your private team link to yourself.",
            ], url=url,
        )
    except Exception:
        _finish(db, key, "failed")
        raise JoinRequestError("We couldn’t confirm delivery. Please contact the organizer.", 503) from None
    _finish(db, key, result)
    return {"ok": True, "status": "sent" if result == "sent" else "preview"}
