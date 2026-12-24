"""Read-only manual CourtReserve JUPR review for Tres Palapas."""
from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from jupr_app.data.paged_reads import DataReadUnavailable, read_all_rows
from jupr_app.domain.league_scoring import SLOTS
from jupr_app.domain.player_visibility import is_merged_player
from jupr_app.domain.rating_policy import ELO_PER_JUPR
from jupr_app.services.event_winner_service import _match_day
from jupr_app.services.leaderboard_service import (
    LeaderboardDataUnavailable,
    _leaderboard_source_revision,
    _overall_matches,
)

ZONE = ZoneInfo("America/Mazatlan")
# The existing dropdown uses these exact strings. Compare lower bounds, never
# rounded display values: e.g. a 4.2499 stays in the 4.0-4.24 bucket.
LEVELS = (
    (2.5, "2.5-2.74"), (2.75, "2.75-2.99"), (3.0, "3.0-3.24"),
    (3.25, "3.25-3.49"), (3.5, "3.5-3.74"), (3.75, "3.75-3.99"),
    (4.0, "4.0-4.24"), (4.25, "4.25-4.49"), (4.5, "4.5-4.74"),
    (4.75, "4.75-4.99"), (5.0, "5.0+"),
)


def season_start(today: date) -> date:
    year = today.year if (today.month, today.day) >= (9, 15) else today.year - 1
    return date(year, 9, 15)


def _rating(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    value = number / ELO_PER_JUPR if number > 20 else number
    return value if math.isfinite(value) and 1 <= value <= 7 else None


def level(value: float | None) -> str | None:
    return next((label for floor, label in reversed(LEVELS) if value is not None and value >= floor), None)


def _name_key(name: str) -> str:
    text = unicodedata.normalize("NFKD", name.casefold().strip().removesuffix("(p)"))
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).split())


def build_level_review(db: Any, *, club_id: str, start: date | None = None,
                       now: datetime | None = None) -> dict[str, Any]:
    as_of = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    today = as_of.astimezone(ZONE).date()
    first = season_start(today)
    start = start or first
    if start > today:
        raise ValueError("Choose a start date through today.")
    period = {"start_date": start.isoformat(), "end_date": today.isoformat(), "timezone": ZONE.key}
    revision = _leaderboard_source_revision(db, club_id)
    try:
        players = read_all_rows(lambda: db.table("players").select(
            "club_id,id,name,rating,matches_played"
        ).eq("club_id", club_id))
        # Include the season's first date-only entry, which PCS stores at
        # 00:00 UTC. Timed entries are filtered by the actual club day below.
        scan = {**period, "timezone": "UTC", "end_date": None}
        games = _overall_matches(db, club_id=club_id, period=scan, now=as_of)
    except (DataReadUnavailable, LeaderboardDataUnavailable) as exc:
        raise RuntimeError("Unable to read the complete rating history. Please refresh.") from exc
    if revision is not None and _leaderboard_source_revision(db, club_id) != revision:
        raise RuntimeError("Results changed while loading. Refresh for a consistent list.")

    roster = {int(p["id"]): p for p in players if p["club_id"] == club_id and not is_merged_player(p)}
    names = Counter(_name_key(p["name"] or "") for p in roster.values())
    histories = defaultdict(list)
    for game in games:
        if str(game.get("rating_scope") or "").strip().lower() == "league_only":
            continue
        day = _match_day(game["date"], ZONE)
        if not period["start_date"] <= day <= period["end_date"]:
            continue
        for slot in SLOTS:
            histories[int(game[slot])].append((
                day, _rating(game.get(slot + "_r")), _rating(game.get(slot + "_r_end"))
            ))

    rows = []
    for pid, player in roster.items():
        history = histories.get(pid, [])
        lifetime = int(player.get("matches_played") or 0)
        current = _rating(player.get("rating")) if lifetime else None
        name = str(player.get("name") or "").strip()
        flags = []
        if not name or names[_name_key(name)] > 1:
            flags.append("Check player identity")
        peak = peak_date = None
        if not history:
            flags.append("No rated doubles in period")
        else:
            if lifetime < len(history) or current is None:
                flags.append("Check current rating")
            if any(before is None or after is None for _, before, after in history):
                flags.append("Missing rating history")
            # An evening game can follow the next day's UTC placeholder in
            # time order. Preserve game order within each played day.
            history.sort(key=lambda item: item[0])
            for index, (day, before, after) in enumerate(history):
                # A returning player's opening rating counts. An unrated
                # player's initial estimate has never been an earned rating.
                candidates = (before, after) if index or lifetime > len(history) else (after,)
                for value in candidates:
                    if value is not None and (peak is None or value > peak):
                        peak, peak_date = value, day
            if current is not None and (peak is None or current > peak):
                peak, peak_date = current, today.isoformat()
            if peak is not None and peak < LEVELS[0][0]:
                flags.append("Below 2.5")
        proposed = level(peak)
        rows.append({
            "id": pid, "name": name, "current": current, "peak": peak, "peak_date": peak_date,
            "games": len(history), "level": proposed, "flags": flags,
            "protected": bool(proposed and current is not None and proposed != level(current)),
        })
    rows.sort(key=lambda row: (-(row["peak"] or 0), row["name"].casefold(), row["id"]))
    return {"period": period, "season_start": first.isoformat(), "as_of": as_of.isoformat(),
            "levels": [label for _, label in LEVELS], "rows": rows}
