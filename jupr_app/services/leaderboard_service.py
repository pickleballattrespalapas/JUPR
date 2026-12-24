from __future__ import annotations

from jupr_app.domain.league_scoring import (
    OVERALL_STATS, league_records, project_records, rank_records, standings_order, uses_overall,
)

from jupr_app.domain.gamification.badge_policy import badges_enabled

from jupr_app.data.paged_reads import read_all_rows
from jupr_app.data.public_read_cache import PublicReadCache, public_read_cache, public_source_key
from jupr_app.domain.player_search import matches_player_search
from jupr_app.domain.player_visibility import is_merged_player
from jupr_app.domain.player_activity import is_player_leaderboard_active
from jupr_app.domain.gamification.presentation import badge_category
from jupr_app.domain.leaderboard_metrics import (
    EXTENDED_CARD_KEYS,
    EVENT_WIN_CARD_KEYS,
    LEADERBOARD_CARD_KEYS,
    LEADERBOARD_CARD_METRICS,
    _display,
    compute_overall_metrics,
    overall_highlights,
    team_partnership_highlights,
    team_upset_highlights,
)

import re
import hashlib
import json
from datetime import date, datetime, time, timedelta, timezone
from math import isfinite
from typing import Any
from zoneinfo import ZoneInfo

from jupr_app.services.public_league_visibility import (
    ACTIVE_LEAGUE_VIEW,
    PAST_LEAGUE_VIEW,
    normalize_public_league_view,
    public_league_view,
)


OVERALL_SCOPE = "OVERALL"
DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 100
MAX_BADGES_PER_PLAYER = 3
MAX_PODIUM_PLAYERS = 6
MAX_PLAYER_SUGGESTIONS = 500

PUBLIC_LEADERBOARD_FIELDS = {
    "rank",
    "club_id",
    "league_name",
    "player_id",
    "player_name",
    "rating",
    "rating_jupr",
    "wins",
    "losses",
    "matches_played",
    "is_active",
    "rank_position",
    "updated_at",
}

PLAYER_SELECT = (
    "id,club_id,name,rating,starting_rating,wins,losses,matches_played,"
    "active,inactive_at,last_game_at"
)
PLAYER_SELECT_FALLBACK = "id,club_id,name,rating,wins,losses,matches_played,active,inactive_at,last_game_at"
LEAGUE_RATING_SELECT = (
    "club_id,league_name,player_id,rating,starting_rating,wins,losses,"
    "matches_played,is_active"
)
LEAGUE_RATING_SELECT_FALLBACK = (
    "club_id,league_name,player_id,rating,wins,losses,matches_played,is_active"
)
LEAGUE_META_SELECT = "club_id,league_name,is_active,status,min_games,match_format,rules_config"
LEAGUE_META_SELECT_FALLBACK = "club_id,league_name,is_active,min_games"
PLAYER_BADGE_SELECT = "club_id,player_id,badge_id,earned_at,revoked_at"
BADGE_SELECT = "badge_id,name,prestige,category,icon_key,rarity,state,is_active"

_HTML_TAG_RE = re.compile(r"<[^>]*>")


class LeaderboardDataUnavailable(RuntimeError):
    """Raised when the server-only leaderboard source cannot be read."""


class LeaderboardPeriodInvalid(ValueError):
    """Raised when a requested leaderboard season does not belong to this club."""


class LeaderboardStatInvalid(ValueError):
    """A requested statistic or scope is not a public leaderboard."""


def _leaderboard_settings(supabase: Any, club_id: str) -> dict[str, Any]:
    from services.api.club_site_models import LeaderboardSettings

    try:
        rows = supabase.table("pcs_club_sites").select("published").eq("club_id", club_id).execute().data or []
    except Exception as exc:
        # Older installations without the optional club website table keep the
        # lifetime defaults. An outage must not silently switch an active season.
        code = str(getattr(exc, "code", ""))
        if code not in {"42P01", "PGRST205"}:
            raise LeaderboardDataUnavailable("Unable to read the leaderboard settings.") from exc
        rows = []
    published = (rows[0].get("published") or {}) if rows else {}
    try:
        return LeaderboardSettings.model_validate(published.get("leaderboard") or {}).model_dump(mode="json")
    except ValueError as exc:
        raise LeaderboardDataUnavailable("The published leaderboard settings are invalid.") from exc


def _selected_period(settings: dict[str, Any], requested: str | None) -> dict[str, Any]:
    selected = settings.get("default_season_id") if requested is None else str(requested).strip()
    if selected in (None, "", "all"):
        return {"id": None, "name": "All time", "start_date": None, "end_date": None, "timezone": settings.get("timezone", "America/Mazatlan")}
    found = next((item for item in settings["seasons"] if item["id"] == selected), None)
    if found is None:
        raise LeaderboardPeriodInvalid("This leaderboard season is not available. Choose another season or All time.")
    return dict(found)


def _match_time(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    except (ValueError, TypeError):
        return None


def _period_bounds(period: dict[str, Any]) -> tuple[datetime | None, datetime | None]:
    zone = ZoneInfo(period["timezone"])
    start = datetime.combine(date.fromisoformat(period["start_date"]), time.min, zone).astimezone(timezone.utc) if period.get("start_date") else None
    end = datetime.combine(date.fromisoformat(period["end_date"]) + timedelta(days=1), time.min, zone).astimezone(timezone.utc) if period.get("end_date") else None
    return start, end


def _overall_matches(
    supabase: Any, *, club_id: str, period: dict[str, Any], now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Read and normalize one complete Overall history for both stats and cards.

    Rated popup/tournament games belong to Overall. Singles and unrated games
    do not. Retain valid legacy ties, but never infer a winner for those games.
    """
    start, end = _period_bounds(period)
    as_of = now or datetime.now(timezone.utc)
    slots = ("t1_p1", "t1_p2", "t2_p1", "t2_p2")
    columns = "id,club_id,date,match_format,rating_scope,deleted_at,score_t1,score_t2," + ",".join(
        item for slot in slots for item in (slot, f"{slot}_r", f"{slot}_r_end")
    )

    def query_matches():
        query = supabase.table("matches").select(columns).eq("club_id", club_id).lte("date", as_of.isoformat())
        if start is not None:
            query = query.gte("date", start.isoformat())
        return query.lt("date", end.isoformat()) if end is not None else query

    try:
        matches = read_all_rows(query_matches, order="id")
    except Exception as exc:
        raise LeaderboardDataUnavailable("Unable to read the complete leaderboard match history.") from exc
    result: list[dict[str, Any]] = []
    seen: set[str] = set()

    def score(value: Any) -> int | None:
        if isinstance(value, bool):
            return None
        try:
            parsed = float(value)
            return int(parsed) if parsed.is_integer() else None
        except (TypeError, ValueError, OverflowError):
            return None

    for match in matches:
        match_id = str(match.get("id") or "")
        when = _match_time(match.get("date"))
        if not match_id or match_id in seen or when is None or when > as_of or match.get("deleted_at"):
            continue
        if str(match.get("club_id")) != str(club_id):
            continue
        if (start is not None and when < start) or (end is not None and when >= end):
            continue
        if str(match.get("match_format") or "").lower() == "singles" or str(match.get("rating_scope") or "").lower() in {"unrated", "singles"}:
            continue
        participants = [str(match.get(slot) or "") for slot in slots]
        if any(not pid or pid == "0" for pid in participants) or len(set(participants)) != 4:
            continue
        s1, s2 = score(match.get("score_t1")), score(match.get("score_t2"))
        if s1 is None or s2 is None or min(s1, s2) < 0 or s1 + s2 <= 0:
            continue
        seen.add(match_id)
        result.append({**match, "date": when.isoformat(), "score_t1": s1, "score_t2": s2})
    return sorted(result, key=lambda item: (_match_time(item["date"]), _safe_int(item["id"], 0), str(item["id"])))


# Histories are substantially larger than display projections. Keep these caches
# separate and small; the durable revision, not the TTL, invalidates saved results.
_overall_history_cache = PublicReadCache(ttl=30, capacity=2)
_overall_calculation_cache = PublicReadCache(ttl=30, capacity=8)


class _LeaderboardSourceChanged(RuntimeError):
    pass


def _leaderboard_source_revision(supabase: Any, club_id: str) -> int | None:
    """Existing database triggers cover match/player inserts, edits and deletes.

    Read on every request, including on other API machines. Older installations
    without the source-revision table retain uncached behavior. Never serve a
    cache entry when its invalidation token cannot be verified.
    """
    try:
        rows = supabase.table("badge_program_state").select("revision").eq("club_id", club_id).execute().data or []
        value = rows[0].get("revision") if rows else None
        return int(value) if value is not None and not isinstance(value, bool) else None
    except Exception:
        return None


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def _overall_statistics(
    supabase: Any, *, club_id: str, period: dict[str, Any],
    base_rows: list[dict[str, Any]], extended: bool, partnership_minimum: int,
    now: datetime,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Share source reads/calculation across statistics, status and page variants.

    Scope/publication/settings and player eligibility are still read by the
    caller each time. A fingerprint of those fresh player inputs is part of the
    calculation key; no access decision is reused from a prior request.
    """
    revision = _leaderboard_source_revision(supabase, club_id)
    key = (public_source_key(supabase), club_id, revision, _fingerprint(period))
    cacheable = revision is not None

    def load_history():
        # Include a short look-ahead, then enforce the exact request timestamp
        # below. Already stored future games become eligible without a write or
        # waiting for cache expiry. This horizon exceeds the 30-second TTL.
        through = now + timedelta(seconds=60)
        rows = _overall_matches(supabase, club_id=club_id, period=period, now=through)
        if _leaderboard_source_revision(supabase, club_id) != revision:
            raise _LeaderboardSourceChanged()
        return {"matches": rows, "through": through}

    try:
        if cacheable:
            history = _overall_history_cache.get(key, load_history,
                                                cache_if=lambda value: len(value["matches"]) <= 10000)
            if now > history["through"]:
                # A very slow initial load may outlive its look-ahead horizon.
                raise _LeaderboardSourceChanged()
            matches = [row for row in history["matches"] if _match_time(row["date"]) <= now]
            if _leaderboard_source_revision(supabase, club_id) != revision:
                raise _LeaderboardSourceChanged()
        else:
            matches = _overall_matches(supabase, club_id=club_id, period=period, now=now)
    except _LeaderboardSourceChanged:
        # A write overlapped the read. Do not attach mixed history to a revision
        # or retry in a loop; use the normal fresh path for this request.
        cacheable = False
        matches = _overall_matches(supabase, club_id=club_id, period=period, now=now)

    # Normalized history is chronological. Revision + eligible prefix identifies
    # its exact content, including future-game boundaries, edits and deletions.
    prefix = (len(matches), str(matches[-1]["id"]) if matches else None)
    _, end = _period_bounds(period)
    row_key = (*key, "rows", prefix, end is None or now < end, _fingerprint(base_rows))
    def period_rows():
        return _period_rows(supabase, base_rows, club_id=club_id, period=period, matches=matches, now=now)
    rows = (_overall_calculation_cache.get(row_key, period_rows) if cacheable else period_rows()) if period["id"] is not None else base_rows
    metrics: dict[str, dict[str, Any]] = {}
    if extended:
        names = {str(row["player_id"]): row["player_name"] for row in rows}
        def calculate_metrics():
            return compute_overall_metrics(matches, names=names, timezone=period["timezone"],
                                           partnership_minimum=partnership_minimum)
        metric_key = (*key, "metrics", prefix, _fingerprint(names), partnership_minimum)
        metrics = _overall_calculation_cache.get(metric_key, calculate_metrics) if cacheable else calculate_metrics()
    elif period["id"] is not None:
        metrics = {str(row["player_id"]): {"rating_trend_jupr": row.get("rating_trend_jupr", [])}
                   for row in rows}
    return matches, rows, metrics


def _period_rows(
    supabase: Any, rows: list[dict[str, Any]], *, club_id: str, period: dict[str, Any], now: datetime | None = None,
    matches: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Derive a season without changing persisted ratings or lifetime counters."""
    _, end = _period_bounds(period)
    as_of = now or datetime.now(timezone.utc)
    ongoing = end is None or as_of < end
    if matches is None:
        matches = _overall_matches(supabase, club_id=club_id, period=period, now=as_of)
    history: dict[str, list[tuple[dict[str, Any], str]]] = {str(row["player_id"]): [] for row in rows}
    for match in matches:
        for slot in ("t1_p1", "t1_p2", "t2_p1", "t2_p2"):
            pid = str(match[slot])
            if pid in history:
                history[pid].append((match, slot))

    output: list[dict[str, Any]] = []
    for row in rows:
        selected = history[str(row["player_id"])]
        baseline = None
        # Use the rating carried into the first seasonal game, including any
        # off-season staff correction. Missing snapshots must remain unknown.
        if selected:
            match, slot = selected[0]
            baseline = _safe_float(match.get(f"{slot}_r"))
        wins = losses = 0
        for match, slot in selected:
            difference = int(match["score_t1"]) - int(match["score_t2"])
            own_difference = difference if slot.startswith("t1") else -difference
            wins += int(own_difference > 0)
            losses += int(own_difference < 0)
        gain = 0.0 if not selected else None
        if selected and baseline is not None:
            last, slot = selected[-1]
            finish = _safe_float(row.get("rating")) if ongoing else _safe_float(last.get(f"{slot}_r_end"))
            if finish is not None:
                gain = (_jupr(finish) or 0.0) - (_jupr(baseline) or 0.0)
        recent = []
        for game, slot in reversed(selected[-5:]):
            value = _jupr(game.get(f"{slot}_r_end"))
            if value is None or value <= 0:
                break
            recent.append(round(value, 5))
        output.append({**row, "wins": wins, "losses": losses, "matches_played": len(selected),
                       "rating_trend_jupr": recent[::-1],
                       "starting_rating": baseline, "rating_gain_jupr": gain})
    return output


def _safe_rows(response: Any) -> list[dict[str, Any]]:
    try:
        return [dict(row) for row in (response.data or [])]
    except Exception:
        return []


def _query_rows(
    supabase: Any,
    table_name: str,
    select_options: tuple[str, ...],
    *,
    club_id: str | None = None,
    required: bool = False,
    player_ids: tuple[str, ...] | None = None,
    league_name: str | None = None,
) -> list[dict[str, Any]]:
    """Read a server-side table using a narrow projection and schema fallback."""

    last_error: Exception | None = None
    for columns in select_options:
        try:
            def query_factory():
                query = supabase.table(table_name).select(columns)
                if club_id is not None:
                    query = query.eq("club_id", str(club_id))
                if league_name is not None:
                    query = query.eq("league_name", league_name)
                if player_ids is not None:
                    query = query.in_("player_id", list(player_ids))
                return query
            return read_all_rows(query_factory, order="badge_id" if table_name == "badges" else "id")
        except Exception as exc:
            last_error = exc
            continue
    if required and last_error is not None:
        raise LeaderboardDataUnavailable(f"Unable to read the {table_name} leaderboard projection.") from last_error
    return []


def _safe_int(value: Any, default: int | None = None) -> int | None:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except Exception:
        try:
            return int(float(value))
        except Exception:
            return default


def _safe_float(value: Any, default: float | None = None) -> float | None:
    if value is None or value == "":
        return default
    try:
        parsed = float(value)
        return parsed if isfinite(parsed) else default
    except Exception:
        return default


def _jupr(value: Any) -> float | None:
    rating = _safe_float(value)
    if rating is None:
        return None
    # Canonical persisted ratings are Elo-scaled. The <=20 branch keeps older
    # public views that already projected JUPR from being divided twice.
    return float(rating) / 400.0 if abs(float(rating)) > 20.0 else float(rating)


def _plain_text(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    return re.sub(r"\s+", " ", _HTML_TAG_RE.sub("", text).replace("<", "").replace(">", "")).strip() or None


def _player_is_active(row: dict[str, Any]) -> bool:
    return is_player_leaderboard_active(row)


def _fetch_players(supabase: Any, club_id: str) -> list[dict[str, Any]]:
    return _query_rows(
        supabase,
        "players",
        (PLAYER_SELECT, PLAYER_SELECT_FALLBACK, "id,club_id,name,rating,active,last_game_at"),
        club_id=club_id,
        required=True,
    )


def _fetch_league_ratings(supabase: Any, club_id: str, league_name: str) -> list[dict[str, Any]]:
    return _query_rows(
        supabase,
        "league_ratings",
        (LEAGUE_RATING_SELECT, LEAGUE_RATING_SELECT_FALLBACK),
        club_id=club_id,
        league_name=league_name,
        required=True,
    )


def _scope_options(
    supabase: Any,
    *,
    club_id: str,
    league_view: str,
) -> tuple[list[dict[str, Any]], str | None]:
    meta_rows = _query_rows(
        supabase,
        "leagues_metadata",
        (LEAGUE_META_SELECT, LEAGUE_META_SELECT_FALLBACK),
        club_id=club_id,
    )
    metadata: dict[str, dict[str, Any]] = {}
    active_names = []
    for row in meta_rows:
        view = public_league_view(row)
        name = str(row.get("league_name") or "").strip()
        if view == ACTIVE_LEAGUE_VIEW and name:
            active_names.append(name)
        if view != league_view:
            continue
        metadata[name] = {
            "name": name,
            "label": name,
            **({"rating_mode": OVERALL_STATS, "standings_order": standings_order(row)}
               if uses_overall(row) else {}),
            "min_games": max(0, _safe_int(row.get("min_games"), 0) or 0),
        }

    league_scopes = [metadata[name] for name in sorted(metadata, key=str.casefold)]
    if league_view == ACTIVE_LEAGUE_VIEW:
        league_scopes.insert(0, {"name": OVERALL_SCOPE, "label": "Overall", "min_games": 0})
    return league_scopes, min(active_names, key=str.casefold, default=None)


def _badge_map(supabase: Any, *, club_id: str, player_ids: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
    if not badges_enabled():
        return {}
    if not player_ids:
        return {}
    return public_read_cache.get(
        (public_source_key(supabase), "leaderboard-badges", club_id, player_ids),
        lambda: _load_badge_map(supabase, club_id=club_id, player_ids=player_ids),
    )


def _load_badge_map(supabase: Any, *, club_id: str, player_ids: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
    earned_rows = _query_rows(
        supabase,
        "player_badges",
        (PLAYER_BADGE_SELECT,),
        club_id=club_id,
        player_ids=player_ids,
        required=True,
    )
    if not earned_rows:
        return {}
    badge_rows = _query_rows(
        supabase,
        "badges",
        (BADGE_SELECT, "badge_id,name,prestige,category,icon_key,rarity"),
        required=True,
    )
    definitions: dict[str, dict[str, Any]] = {}
    for row in badge_rows:
        badge_id = str(row.get("badge_id") or "").strip()
        name = _plain_text(row.get("name"))
        if not badge_id or not name:
            continue
        definitions[badge_id] = {
            "badge_id": badge_id,
            "name": name,
            "prestige": _safe_int(row.get("prestige"), 0) or 0,
            "category": badge_category(badge_id),
            "icon_key": _plain_text(row.get("icon_key")),
            "rarity": _plain_text(row.get("rarity")),
        }

    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in earned_rows:
        if row.get("revoked_at"):
            continue
        player_id = str(row.get("player_id") or "").strip()
        badge_id = str(row.get("badge_id") or "").strip()
        definition = definitions.get(badge_id)
        if not player_id or definition is None:
            continue
        clean = dict(definition)
        clean["earned_at"] = row.get("earned_at") or row.get("created_at")
        current = grouped.setdefault(player_id, {}).get(badge_id)
        if current is None or str(clean.get("earned_at") or "") > str(current.get("earned_at") or ""):
            grouped[player_id][badge_id] = clean

    result: dict[str, list[dict[str, Any]]] = {}
    for player_id, by_badge in grouped.items():
        result[player_id] = sorted(
            by_badge.values(),
            key=lambda item: (
                -int(item.get("prestige") or 0),
                str(item.get("name") or "").casefold(),
                str(item.get("badge_id") or ""),
            ),
        )
    return result


def _overall_rows(players: list[dict[str, Any]], *, club_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in players:
        player_id = row.get("id")
        if player_id is None or is_merged_player(row):
            continue
        wins = _safe_int(row.get("wins"), 0) or 0
        losses = _safe_int(row.get("losses"), 0) or 0
        if (_safe_int(row.get("matches_played"), wins + losses) or 0) <= 0:
            continue
        rows.append(
            {
                "club_id": str(row.get("club_id") or club_id),
                "league_name": OVERALL_SCOPE,
                "player_id": player_id,
                "player_name": str(row.get("name") or f"Player {player_id}"),
                "rating": _safe_float(row.get("rating")),
                "has_start": (_safe_float(row.get("starting_rating")) or 0) > 0,
                "starting_rating": _safe_float(row.get("starting_rating"), _safe_float(row.get("rating"))),
                "wins": wins,
                "losses": losses,
                "matches_played": _safe_int(row.get("matches_played"), wins + losses) or 0,
                "is_active": _player_is_active(row),
                "updated_at": row.get("updated_at"),
            }
        )
    return rows


def _league_rows(
    rating_rows: list[dict[str, Any]],
    players: list[dict[str, Any]],
    *,
    club_id: str,
    league_name: str,
) -> list[dict[str, Any]]:
    players_by_id = {str(row.get("id")): row for row in players if row.get("id") is not None}
    rows: list[dict[str, Any]] = []
    for row in rating_rows:
        if str(row.get("league_name") or "").strip() != str(league_name).strip():
            continue
        player_id = row.get("player_id")
        if player_id is None:
            continue
        player = players_by_id.get(str(player_id))
        if player is None or is_merged_player(player) or is_merged_player(row):
            continue
        wins = _safe_int(row.get("wins"), 0) or 0
        losses = _safe_int(row.get("losses"), 0) or 0
        if (_safe_int(row.get("matches_played"), wins + losses) or 0) <= 0:
            continue
        rows.append(
            {
                "club_id": str(row.get("club_id") or club_id),
                "league_name": str(league_name),
                "player_id": player_id,
                "player_name": str(player.get("name") or row.get("player_name") or f"Player {player_id}"),
                "rating": _safe_float(row.get("rating")),
                "has_start": (_safe_float(row.get("starting_rating")) or 0) > 0,
                "starting_rating": _safe_float(row.get("starting_rating"), _safe_float(row.get("rating"))),
                "wins": wins,
                "losses": losses,
                "matches_played": _safe_int(row.get("matches_played"), wins + losses) or 0,
                "is_active": row.get("is_active") is not False and _player_is_active(player),
                "updated_at": row.get("updated_at"),
            }
        )
    return rows


def _decorate_rows(
    rows: list[dict[str, Any]],
    *,
    min_games: int,
    league_name: str,
    badges_by_player: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda row: (
            -(_safe_float(row.get("rating"), float("-inf")) or float("-inf")),
            str(row.get("player_name") or "").casefold(),
            str(row.get("player_id") or ""),
        ),
    )
    unified = bool(rows and rows[0].get("standings_order"))
    if unified:
        ordered = rank_records([dict(row) for row in rows], rows[0]["standings_order"])
    output: list[dict[str, Any]] = []
    previous_rating: float | None = None
    for rank, row in enumerate(ordered, start=1):
        rating = _safe_float(row.get("rating"))
        starting_rating = _safe_float(row.get("starting_rating"), None if "rating_gain_jupr" in row else rating)
        rating_jupr = _jupr(rating)
        starting_jupr = _jupr(starting_rating)
        wins = _safe_int(row.get("wins"), 0) or 0
        losses = _safe_int(row.get("losses"), 0) or 0
        matches = _safe_int(row.get("matches_played"), wins + losses) or 0
        player_badges = badges_by_player.get(str(row.get("player_id") or ""), [])
        clean = {
            "rank": row["rank"] if unified else rank,
            "rank_position": row["rank"] if unified else rank,
            **({"point_differential": row["point_differential"], "points_for": row["points_for"]}
               if unified else {}),
            "club_id": str(row.get("club_id") or ""),
            "league_name": str(league_name),
            "player_id": row.get("player_id"),
            "player_name": str(row.get("player_name") or "Player"),
            "rating": rating,
            "rating_jupr": rating_jupr,
            "starting_rating": starting_rating,
            "starting_rating_jupr": starting_jupr,
            "rating_gain_jupr": row["rating_gain_jupr"] if "rating_gain_jupr" in row else (
                None if rating_jupr is None or starting_jupr is None else rating_jupr - starting_jupr
            ),
            "gap_jupr": (
                None if unified or previous_rating is None or rating is None else (previous_rating - rating) / 400.0
            ),
            "wins": wins,
            "losses": losses,
            "matches_played": matches,
            "win_pct": None if matches <= 0 else (float(wins) / float(matches)) * 100.0,
            "is_active": bool(row.get("is_active")),
            "qualified": None if league_name == OVERALL_SCOPE else matches >= int(min_games),
            "min_games": int(min_games),
            "badges": player_badges[:MAX_BADGES_PER_PLAYER],
            "badge_count": len(player_badges),
            "updated_at": row.get("updated_at"),
        }
        output.append(clean)
        previous_rating = rating
    return output


def _rank_changes(
    ranked: list[dict[str, Any]], matches: list[dict[str, Any]], *, zone: str,
    order: str | None, lifetime_games: dict[str, int], opening: bool,
) -> dict[str, str] | None:
    """Compare the same status group before filtering by name or paginating.

    Only touch the newest local day of results already loaded for this board.
    Membership and activity are today's. A debut is not a climb from last place.
    Rating-only boards without history compare the same field in starting order.
    """
    if not ranked:
        return None
    if not matches and (not opening or order):
        return None
    fields = ("player_id", "player_name", "matches_played", "wins", "points_for", "point_differential") if order else (
        "player_id", "player_name", "rating_jupr", "starting_rating_jupr",
    )
    previous = {str(row["player_id"]): {key: row[key] for key in fields} for row in ranked}
    new = set()
    if matches:
        tz = ZoneInfo(zone)
        last = _match_time(matches[-1].get("date"))
        if last is None:
            return None
        day = last.astimezone(tz).date()
        played: dict[str, int] = {}
        for game in reversed(matches):
            at = _match_time(game.get("date"))
            if at is None:
                return None
            if at.astimezone(tz).date() != day:
                break
            for index, slot in enumerate(("t1_p1", "t1_p2", "t2_p1", "t2_p2")):
                pid = str(game[slot])
                row = previous.get(pid)
                if row is None:
                    continue
                played[pid] = played.get(pid, 0) + 1
                if order:
                    # Reverse only the counters used by this league's tiebreak.
                    own, other = game["score_t1"], game["score_t2"]
                    if index >= 2:
                        own, other = other, own
                    row["wins"] -= int(own > other)
                    row["matches_played"] -= 1
                    row["points_for"] -= own
                    row["point_differential"] -= own - other
                else:
                    # Iterating backwards leaves the first pre-game snapshot.
                    row["rating_jupr"] = _jupr(game.get(f"{slot}_r"))
        if not played:
            return None
        for pid, count in played.items():
            debut = previous[pid]["matches_played"] == 0 if order else lifetime_games.get(pid) == count
            if debut:
                new.add(pid)
                del previous[pid]
        basis = {"basis": "day", "date": day.isoformat()}
    else:
        for row in previous.values():
            row["rating_jupr"] = row["starting_rating_jupr"]
        basis = {"basis": "start"}

    if order:
        prior = rank_records(list(previous.values()), order)
    else:
        # One unavailable baseline can shift everyone else's position.
        if any((row["rating_jupr"] or 0) <= 0 for row in previous.values()):
            return None
        prior = sorted(previous.values(), key=lambda row: (
            -row["rating_jupr"], row["player_name"].casefold(), str(row["player_id"]),
        ))
        for rank, row in enumerate(prior, 1):
            row["rank"] = rank
    ranks = {str(row["player_id"]): row["rank"] for row in prior}
    for row in ranked:
        pid = str(row["player_id"])
        if pid in new:
            row["rank_debut"] = True
        elif ranks.get(pid) is not None:
            row["rank_delta"] = ranks[pid] - row["rank"]
    return basis


_SORT_METRICS = {
    "matches": "matches_played",
    "win_pct": "win_pct",
    "gain": "rating_gain_jupr",
    "rating": "rating_jupr",
    "wins": "wins",
}


def _stat_value(row: dict[str, Any], sort: str) -> float | None:
    if sort != "rating" and not row["matches_played"]:
        return None
    value = row.get(_SORT_METRICS[sort])
    # Ignore floating point subtraction noise when two gains are equal.
    return round(value, 10) if sort == "gain" and value is not None else value


def _sort_rows(rows: list[dict[str, Any]], sort: str) -> list[dict[str, Any]]:
    if sort == "name":
        return sorted(rows, key=lambda row: (row["player_name"].casefold(), row["rank"]))
    if sort not in _SORT_METRICS:
        return sorted(rows, key=lambda row: row["rank"])
    # Keep the standings rank as a stable secondary order, never a tiebreaker
    # for placements. Missing results must sort below even negative gains.
    def key(row: dict[str, Any]) -> tuple[float, int]:
        value = _stat_value(row, sort)
        return (-value if value is not None else float("inf"), row["rank"])

    return sorted(rows, key=key)


def _stat_podium(ordered: list[dict[str, Any]], sort: str) -> list[dict[str, Any]]:
    """Place the whole selected group before pagination, independent of award races."""
    if sort == "name":
        return []
    if sort == "rank":
        return [row for row in ordered if row.get("rank") and row["rank"] <= 3]

    leaders = []
    position = place = 0
    previous = None
    for row in ordered:
        value = _stat_value(row, sort)
        if value is None:
            continue
        position += 1
        if value != previous:
            place = position
            previous = value
        row["stat_place"] = place
        if place <= 3:
            leaders.append(row)
    return leaders


def _highlight_rows(rows: list[dict[str, Any]], *, min_games: int, league_name: str, full: bool = False) -> dict[str, list[dict[str, Any]]]:
    source = rows
    if league_name != OVERALL_SCOPE and min_games > 0:
        source = [row for row in rows if row.get("qualified") is True]

    def top(key: str, *, null_last: bool = False) -> list[dict[str, Any]]:
        def value(row: dict[str, Any]) -> float:
            raw = row.get(key)
            if raw is None and null_last:
                return float("-inf")
            return _safe_float(raw, 0.0) or 0.0

        eligible = source
        if key != "rating_jupr":
            eligible = [row for row in source if int(row.get("matches_played") or 0) >= max(1, min_games)
                        and row.get(key) is not None]
        ranked = sorted(eligible, key=lambda row: (-value(row), int(row.get("rank") or 0)))
        return ranked if full else ranked[:5]

    return {
        "highest_rating": top("rating_jupr", null_last=True),
        "most_improved": top("rating_gain_jupr", null_last=True),
        "best_win_pct": top("win_pct", null_last=True),
        "most_wins": top("wins"),
        "most_matches": top("matches_played"),
    }


def build_public_leaderboard(
    supabase: Any,
    *,
    club_id: str,
    league_name: str | None = None,
    league_view: str = ACTIVE_LEAGUE_VIEW,
    status: str = "active",
    search: str | None = None,
    sort: str = "rank",
    player_id: str | int | None = None,
    limit: int = DEFAULT_PAGE_SIZE,
    offset: int = 0,
    season: str | None = None,
    stat: str | None = None,
) -> dict[str, Any]:
    """Build the complete, public-safe leaderboard projection for one scope.

    Supabase is only accessed by FastAPI. The returned contract is an explicit
    allowlist and never forwards raw player, badge, or metadata rows.
    """

    if stat is not None and stat not in LEADERBOARD_CARD_KEYS:
        raise LeaderboardStatInvalid("Choose a supported leaderboard statistic.")
    cid = str(club_id or "").strip()
    safe_limit = max(1, min(int(limit or DEFAULT_PAGE_SIZE), MAX_PAGE_SIZE))
    safe_offset = max(0, int(offset or 0))
    clean_status = str(status or "active").strip().lower()
    if clean_status not in {"active", "inactive", "all"}:
        clean_status = "active"
    clean_sort = str(sort or "rank").strip().lower()
    if clean_sort not in {"rank", "name"} and clean_sort not in _SORT_METRICS:
        clean_sort = "rank"
    clean_search = str(search or "").strip()
    clean_league_view = normalize_public_league_view(league_view)
    # Historical standings retain every participant, including old links that
    # still request an active/inactive player filter.
    if clean_league_view == PAST_LEAGUE_VIEW:
        clean_status = "all"

    players = _fetch_players(supabase, cid) if cid else []
    scopes, first_active_league = _scope_options(
        supabase, club_id=cid, league_view=clean_league_view,
    ) if cid else (
        [{"name": OVERALL_SCOPE, "label": "Overall", "min_games": 0}]
        if clean_league_view == ACTIVE_LEAGUE_VIEW else [], None,
    )
    names = [str(scope.get("name") or "") for scope in scopes]
    requested = str(
        league_name
        or (OVERALL_SCOPE if clean_league_view == ACTIVE_LEAGUE_VIEW else "")
    ).strip()
    if clean_league_view == ACTIVE_LEAGUE_VIEW and requested.upper() == OVERALL_SCOPE:
        selected = OVERALL_SCOPE
    else:
        default_selected = (
            OVERALL_SCOPE
            if clean_league_view == ACTIVE_LEAGUE_VIEW
            else (names[0] if names else "")
        )
        selected = next(
            (name for name in names if name.casefold() == requested.casefold()),
            default_selected,
        )
    if stat is not None:
        if league_name and selected.casefold() != str(league_name).strip().casefold():
            raise LeaderboardStatInvalid("This league is not available in the selected view.")
        if selected != OVERALL_SCOPE and stat not in LEADERBOARD_CARD_KEYS[:5]:
            raise LeaderboardStatInvalid("This statistic is not available on this league leaderboard.")
    selected_meta = next(
        (dict(scope) for scope in scopes if scope.get("name") == selected),
        {
            "name": selected,
            "label": selected or "Past leagues",
            "min_games": 0,
        },
    )
    min_games = max(0, _safe_int(selected_meta.get("min_games"), 0) or 0)

    from services.api.club_site_models import LeaderboardSettings
    settings = _leaderboard_settings(supabase, cid) if cid else LeaderboardSettings().model_dump(mode="json")
    period = _selected_period(settings, season if selected == OVERALL_SCOPE else "all")
    event_highlights: dict[str, list[dict[str, Any]]] = {}

    metrics: dict[str, dict[str, Any]] = {}
    matches: list[dict[str, Any]] = []
    lifetime_games: dict[str, int] = {}
    order = None
    closed = False
    if selected == OVERALL_SCOPE:
        base_rows = _overall_rows(players, club_id=cid)
        min_games = settings["min_games"]
        extended = stat in EXTENDED_CARD_KEYS if stat is not None else bool(EXTENDED_CARD_KEYS.intersection(settings["cards"]))
        as_of = datetime.now(timezone.utc)
        _, period_end = _period_bounds(period)
        closed = period_end is not None and as_of >= period_end
        if not stat:
            lifetime_games = {str(row["player_id"]): row["matches_played"] for row in base_rows}
        if cid and ((period["id"] is not None and stat not in EVENT_WIN_CARD_KEYS) or extended):
            matches, base_rows, metrics = _overall_statistics(
                supabase, club_id=cid, period=period, base_rows=base_rows,
                extended=extended, now=as_of,
                partnership_minimum=(settings.get("card_options", {}).get("best_partnership") or {}).get("minimum", 0),
            )
        event_keys = EVENT_WIN_CARD_KEYS.intersection((stat,) if stat is not None else settings["cards"])
        if cid and event_keys:
            from jupr_app.services.event_winner_service import event_winner_highlights

            try:
                event_highlights = event_winner_highlights(
                    supabase, club_id=cid, period=period, players=players, keys=event_keys,
                    status=clean_status, card_options=settings.get("card_options") or {}, now=as_of,
                )
            except Exception as exc:
                raise LeaderboardDataUnavailable("Unable to read the complete event-winner standings.") from exc
    elif selected:
        rating_rows = _fetch_league_ratings(supabase, cid, selected) if cid else []
        unified = selected_meta.get("rating_mode") == OVERALL_STATS
        if unified:
            order = selected_meta["standings_order"]
            from jupr_app.services.public_league_results_service import _league_matches
            matches = _league_matches(supabase, club_id=cid, league_name=selected, unified=True)
            rating_rows = project_records(
                rating_rows, league_records(matches, include_trends=not stat), {int(p["id"]): p for p in players},
                historical=clean_league_view == PAST_LEAGUE_VIEW,
            )
        base_rows = _league_rows(rating_rows, players, club_id=cid, league_name=selected)
        if unified:
            source = {str(r["player_id"]): r for r in rating_rows}
            metrics = source
            for row in base_rows:
                member = source[str(row["player_id"])]
                row.update(rating_gain_jupr=member["rating_gain_jupr"],
                           points_for=member["points_for"], point_differential=member["point_differential"],
                           standings_order=selected_meta["standings_order"],
                           is_active=member.get("is_active") is not False and not member.get("inactive_at"))
            if stat == "highest_rating":
                raise LeaderboardStatInvalid("Overall rating is not a league award.")
    else:
        base_rows = []

    # Rank/filter first. Badge decoration is unrelated to ranking and only
    # needs the players actually returned in the page, snapshot and cards.
    badges: dict[str, list[dict[str, Any]]] = {}
    all_ranked = _decorate_rows(
        base_rows,
        min_games=min_games,
        league_name=selected,
        badges_by_player=badges,
    )
    if clean_status == "active":
        status_rows = [row for row in base_rows if row.get("is_active") is True]
    elif clean_status == "inactive":
        status_rows = [row for row in base_rows if row.get("is_active") is not True]
    else:
        status_rows = list(base_rows)
    ranked = all_ranked if clean_status == "all" else _decorate_rows(
        status_rows,
        min_games=min_games,
        league_name=selected,
        badges_by_player=badges,
    )

    if stat is not None:
        options = ((settings.get("card_options") or {}).get(stat) or {}) if selected == OVERALL_SCOPE else {}
        if selected == OVERALL_SCOPE:
            if stat in EVENT_WIN_CARD_KEYS:
                stat_rows = event_highlights.get(stat, [])
            elif stat in {"biggest_upset", "best_partnership"}:
                builder = team_upset_highlights if stat == "biggest_upset" else team_partnership_highlights
                stat_rows = builder(matches, players=all_ranked, status=clean_status, search="",
                                    min_games=min_games, options=options, full=True)
            else:
                stat_rows = overall_highlights(ranked, metrics=metrics, min_games=min_games,
                    card_options=settings.get("card_options") or {}, full=True, keys=(stat,))[stat]
        else:
            field, sample_field, kind = LEADERBOARD_CARD_METRICS[stat]
            stat_rows = [
                {**row, "rank": index, "rank_position": index, "metric_value": row.get(field),
                 "metric_display": _display(kind, row[field], row) if row.get(field) is not None else "—",
                 "metric_sample": row.get(sample_field, 0)}
                for index, row in enumerate(_highlight_rows(ranked, min_games=min_games,
                    league_name=selected, full=True)[stat], start=1)
            ]
        total_qualified = len(stat_rows)
        if clean_search:
            stat_rows = [row for row in stat_rows if any(matches_player_search(member.get("player_name"), clean_search)
                         for member in row.get("team_members") or [row])]
        total = len(stat_rows)
        entries = stat_rows[safe_offset:safe_offset + safe_limit]
        minimum_metric = LEADERBOARD_CARD_METRICS[stat][1]
        minimum = int(options.get("minimum", 0))
        if stat != "highest_rating":
            minimum = max(1, minimum)
        if minimum_metric in {"games", "matches_played", "best_partnership_games"}:
            minimum = max(min_games if stat != "highest_rating" or selected != OVERALL_SCOPE else 0, minimum)
        pagination = {"total": total, "offset": safe_offset, "limit": safe_limit,
                      "has_more": safe_offset + len(entries) < total}
        active_count = sum(row.get("is_active") is True for row in base_rows)
        return {
            "scopes": scopes, "selected_scope": selected, "scope": selected_meta,
            "leaderboard_settings": settings, "period": period,
            "filters": {"league_view": clean_league_view, "status": clean_status, "search": clean_search, "sort": clean_sort},
            "summary": {"ranked_players": len(base_rows), "active_players": active_count,
                        "inactive_players": len(base_rows) - active_count, "leaderboard_scopes": len(scopes), "filtered_players": total},
            "leaderboard": [], "snapshot": None, "highlights": {}, "badges_available": badges_enabled(),
            "pagination": pagination,
            "stat_ranking": {"key": stat, "entries": entries, "total_qualified": total_qualified,
                             "minimum": minimum, "minimum_metric": minimum_metric,
                             "min_games": 0 if stat in EVENT_WIN_CARD_KEYS else min_games if stat != "highest_rating" or selected != OVERALL_SCOPE else 0,
                             "pagination": pagination},
        }

    ordered = _sort_rows(ranked, clean_sort)
    displayed = ordered
    if clean_search:
        needle = clean_search.casefold()
        displayed = [row for row in ordered if matches_player_search(row.get("player_name"), needle)]

    snapshot = None
    if player_id is not None and str(player_id).strip():
        snapshot = next((row for row in ranked if str(row.get("player_id")) == str(player_id)), None)
        if snapshot is None:
            snapshot = next((row for row in all_ranked if str(row.get("player_id")) == str(player_id)), None)
    elif clean_search and len(displayed) == 1:
        snapshot = displayed[0]

    total = len(displayed)
    page_rows = displayed[safe_offset : safe_offset + safe_limit]
    active_count = sum(1 for row in base_rows if row.get("is_active") is True)
    if selected == OVERALL_SCOPE:
        card_options = settings.get("card_options") or {}
        highlights = overall_highlights(ranked, metrics=metrics, min_games=min_games, card_options=card_options, full=True)
        highlights.update(event_highlights)
        for key, entries in highlights.items():
            depth = max(1, min(10, int((card_options.get(key) or {}).get("depth", 5))))
            if clean_search:
                entries = [row for row in entries if matches_player_search(row.get("player_name"), clean_search)]
            highlights[key] = entries[:depth]
        highlights["biggest_upset"] = team_upset_highlights(
            matches, players=all_ranked, status=clean_status, search=clean_search,
            min_games=min_games, options=card_options.get("biggest_upset") or {},
        )
        highlights["best_partnership"] = team_partnership_highlights(
            matches, players=all_ranked, status=clean_status, search=clean_search,
            min_games=min_games, options=card_options.get("best_partnership") or {},
        )
    else:
        highlights = _highlight_rows(displayed, min_games=min_games, league_name=selected)
        if selected_meta.get("rating_mode") == OVERALL_STATS:
            highlights.pop("highest_rating", None)

    # Derive navigation and movement from this projection. No profile reads,
    # extra history requests or writes, including on a search or a sort.
    movement = None if closed else _rank_changes(
        ranked, matches, zone=period["timezone"], order=order, lifetime_games=lifetime_games,
        opening=period["id"] is None and all(row.get("has_start") for row in status_rows),
    )
    # Search hides the podium but never renumbers a player's stat placement.
    leaders = _stat_podium(ordered, clean_sort)
    podium = [] if clean_search else leaders
    suggestions = [{"player_id": row["player_id"], "player_name": row["player_name"], "rank": row["rank"]}
                   for row in ranked[:MAX_PLAYER_SUGGESTIONS]]
    if snapshot is not None:
        # Physical position, not competition rank, finds the correct page in a tie.
        board = ordered
        if not any(row is snapshot for row in ranked):
            # A share link can pin a player outside the activity filter. The
            # jump opens All players with the same sort, so use its places.
            board = _sort_rows(all_ranked, clean_sort)
            _stat_podium(board, clean_sort)
        position = next((i for i, row in enumerate(board, 1) if row is snapshot), None)
        snapshot = {**snapshot, "board_position": position}
    for row in [*page_rows, *([snapshot] if snapshot else [])]:
        trend = metrics.get(str(row["player_id"]), {}).get("rating_trend_jupr", [])
        if len(trend) >= 2:
            row["rating_trend_jupr"] = trend

    visible_rows = [*page_rows, *([snapshot] if snapshot else []),
                    *(row for entries in highlights.values() for row in entries if "badges" in row)]
    visible_ids = tuple(sorted({str(row["player_id"]) for row in visible_rows}))
    badges_available = badges_enabled()
    try:
        badges = _badge_map(supabase, club_id=cid, player_ids=visible_ids) if cid else {}
    except LeaderboardDataUnavailable:
        # Badge decoration is optional. Keep the ranking/history result usable
        # while distinguishing unavailable awards from a confirmed empty set.
        # The failed load is not cached; the next request may recover normally.
        badges_available = False
        badges = {}
    for row in visible_rows:
        player_badges = badges.get(str(row["player_id"]), [])
        row["badges"] = player_badges[:MAX_BADGES_PER_PLAYER]
        row["badge_count"] = len(player_badges)

    return {
        "scopes": scopes,
        "selected_scope": selected,
        "scope": selected_meta,
        "leaderboard_settings": settings,
        "period": period,
        "filters": {
            "league_view": clean_league_view,
            "status": clean_status,
            "search": clean_search,
            "sort": clean_sort,
        },
        "summary": {
            "ranked_players": len(base_rows),
            "active_players": active_count,
            "inactive_players": max(0, len(base_rows) - active_count),
            "leaderboard_scopes": len(scopes),
            "filtered_players": total,
        },
        "first_active_league": first_active_league,
        "podium": podium[:MAX_PODIUM_PLAYERS],
        "podium_count": len(podium),
        # Beyond six full entries only the last podium place can be tied.
        # Expand it without extra requests or duplicating entire player records.
        "podium_ties": [{"player_id": row["player_id"], "player_name": row["player_name"]}
                        for row in podium[MAX_PODIUM_PLAYERS:MAX_PLAYER_SUGGESTIONS]],
        "player_options": suggestions,
        "movement": movement,
        "leaderboard": page_rows,
        "snapshot": snapshot,
        "highlights": highlights,
        "badges_available": badges_available,
        "pagination": {
            "total": total,
            "offset": safe_offset,
            "limit": safe_limit,
            "has_more": safe_offset + len(page_rows) < total,
        },
    }


# Compatibility read model retained for older callers while the richer page
# contract above is rolled out. It keeps the original view-first behavior.
def _normalize_rows(rows: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for row in rows or []:
        if is_merged_player(row):
            continue
        clean = {key: row.get(key) for key in PUBLIC_LEADERBOARD_FIELDS if key in row}
        clean.setdefault("rating_jupr", clean.get("rating"))
        clean.setdefault("matches_played", (clean.get("wins") or 0) + (clean.get("losses") or 0))
        if (_safe_int(clean.get("matches_played"), 0) or 0) <= 0:
            continue
        if clean.get("rank") is None and clean.get("rank_position") is not None:
            clean["rank"] = clean.get("rank_position")
        normalized.append(clean)
    return normalized


def _fetch_from_view(supabase: Any, club_id: str, league_name: str | None) -> list[dict[str, Any]]:
    query = (
        supabase.table("public_leaderboards")
        .select(
            "club_id,league_name,player_id,player_name,rating,rating_jupr,wins,losses,matches_played,is_active,rank_position,updated_at"
        )
        .eq("club_id", club_id)
    )
    if league_name:
        query = query.eq("league_name", league_name)
    return query.order("rank_position", desc=False).execute().data or []


def _fetch_fallback(supabase: Any, club_id: str, league_name: str | None) -> list[dict[str, Any]]:
    query = (
        supabase.table("league_ratings")
        .select("club_id,league_name,player_id,rating,wins,losses,matches_played,is_active")
        .eq("club_id", club_id)
    )
    if league_name:
        query = query.eq("league_name", league_name)

    ratings = query.execute().data or []
    players = supabase.table("players").select("id,name").eq("club_id", club_id).execute().data or []
    name_by_id = {player.get("id"): player.get("name") for player in players}

    enriched = []
    for row in ratings:
        player_id = row.get("player_id")
        enriched.append(
            {
                "club_id": row.get("club_id", club_id),
                "league_name": row.get("league_name"),
                "player_id": player_id,
                "player_name": name_by_id.get(player_id, "Player"),
                "rating": row.get("rating"),
                "rating_jupr": row.get("rating"),
                "wins": row.get("wins"),
                "losses": row.get("losses"),
                "matches_played": row.get("matches_played"),
                "is_active": row.get("is_active"),
                "updated_at": None,
            }
        )

    sorted_rows = sorted(enriched, key=lambda row: (-(float(row.get("rating") or 0.0)), str(row.get("player_name") or "")))
    for index, row in enumerate(sorted_rows, start=1):
        row["rank_position"] = index
    return sorted_rows


def get_public_leaderboard(supabase: Any, club_id: str, league_name: str | None = None) -> list[dict[str, Any]]:
    """Read the legacy public leaderboard list from its view/table fallback."""

    cid = str(club_id).strip()
    if not cid:
        return []
    try:
        return _normalize_rows(_fetch_from_view(supabase, cid, league_name))
    except Exception:
        return _normalize_rows(_fetch_fallback(supabase, cid, league_name))
