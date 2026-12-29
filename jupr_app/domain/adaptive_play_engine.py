"""Adaptive Round-Robin and Ladder scheduling engine.

The engine is intentionally deterministic: the same roster order, history, court
count, and round number produce the same schedule. Completed and skipped rounds
retain their matchups when future rounds are regenerated. Skipped round-robin
rounds may be explicitly reopened to play their original games.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from jupr_app.domain.doubles_rotation_quality import rank_options, window_cost

from jupr_app.domain.moneyball_expectations import (
    is_moneyball, validate_score, standings as moneyball_standings, all_games_saved, substitute_moneyball,
)
from jupr_app.domain.perfect_round_robin import perfect_doubles_schedule
from jupr_app.domain.world_cup import (
    advance_world_cup, is_world_cup, require_finished_finals, setup_world_cup, world_cup_standings, world_cup_view,
)
from jupr_app.domain.moneyball_rotation import moneyball_doubles_schedule
from jupr_app.domain.perfect_rotation_completion import find_perfect_completion, game_key, is_perfect_rotation


STANDINGS_SORTS = {"wins", "points", "differential"}
SCORING_MODES = {"scored", "unscored"}
PLAY_FORMATS = {"singles", "doubles", "doubles_singles"}


def normalize_play_format(value: Any) -> str:
    play_format = str(value or "doubles").strip().lower().replace("-", "_").replace("+", "_")
    aliases = {
        "mixed": "doubles_singles",
        "mixed_doubles_singles": "doubles_singles",
        "doubles_singles_mix": "doubles_singles",
        "singles_doubles": "doubles_singles",
        "singles_doubles_mix": "doubles_singles",
    }
    play_format = aliases.get(play_format, play_format)
    return play_format if play_format in PLAY_FORMATS else "doubles"


def generator_match_play_format(match: dict[str, Any], default_format: str = "doubles") -> str:
    """Return the actual singles/doubles format for one scheduled match.

    New mixed-format sessions persist ``playFormat`` on every match. Side sizes
    keep legacy sessions and imported payloads safe when that field is absent.
    """
    explicit = normalize_play_format(match.get("playFormat"))
    if explicit in {"singles", "doubles"} and str(match.get("playFormat") or "").strip():
        return explicit
    side_a = [str(value) for value in match.get("sideA") or match.get("teamA") or []]
    side_b = [str(value) for value in match.get("sideB") or match.get("teamB") or []]
    if len(side_a) == len(side_b) == 1:
        return "singles"
    if len(side_a) == len(side_b) == 2:
        return "doubles"
    fallback = normalize_play_format(default_format)
    return fallback if fallback in {"singles", "doubles"} else "doubles"


def normalize_scoring_mode(value: Any) -> str:
    mode = str(value or "scored").strip().lower().replace("-", "_")
    aliases = {
        "score": "scored",
        "scores": "scored",
        "no_scores": "unscored",
        "round_played": "unscored",
        "played": "unscored",
    }
    mode = aliases.get(mode, mode)
    return mode if mode in SCORING_MODES else "scored"


def normalize_standings_sort(value: Any) -> str:
    mode = str(value or "wins").strip().lower().replace("-", "_")
    aliases = {
        "total_wins": "wins",
        "total_points": "points",
        "point_differential": "differential",
        "diff": "differential",
    }
    mode = aliases.get(mode, mode)
    return mode if mode in STANDINGS_SORTS else "wins"

def _clean_name(value: Any) -> str:
    return " ".join(str(value or "").replace("\u00a0", " ").split()).strip()[:160]

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def _stable_seed(*parts: Any) -> int:
    text = "||".join(str(part) for part in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)

def _pair_key(a: Any, b: Any) -> str:
    return "|".join(sorted((str(a), str(b))))

def _team_key(team: list[str]) -> str:
    return ",".join(sorted(str(x) for x in team))

def _exact_match_key(team_a: list[str], team_b: list[str]) -> str:
    return "|".join(sorted((_team_key(team_a), _team_key(team_b))))

def _participant_map(event: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["id"]): row for row in event.get("participants") or [] if row.get("id")}

def _participant_active_in_round(participant: dict[str, Any], round_number: int) -> bool:
    start = int(participant.get("active_from_round") or 1)
    end = participant.get("inactive_from_round")
    inactive_rounds = {int(x) for x in participant.get("inactive_rounds") or []}
    if round_number < start:
        return False
    if end not in (None, "") and round_number >= int(end):
        return False
    return int(round_number) not in inactive_rounds

def active_participant_ids(event: dict[str, Any], round_number: int) -> list[str]:
    override = (event.get("rosterByRound") or {}).get(str(round_number))
    rows = [
        row for row in event.get("participants") or []
        if (str(row["id"]) in override if override is not None else _participant_active_in_round(row, round_number))
    ]
    rows.sort(key=lambda row: (int(row.get("roster_order") or 0), str(row.get("name") or "").lower(), str(row.get("id"))))
    return [str(row["id"]) for row in rows]

def _blank_history(event: dict[str, Any]) -> dict[str, Any]:
    ids = [str(row["id"]) for row in event.get("participants") or []]
    return {
        "games": {pid: 0 for pid in ids},
        "byes": {pid: 0 for pid in ids},
        "rotation_byes": {},
        "last_active": {},
        "last_byes": {},
        "singles_games": {pid: 0 for pid in ids},
        "doubles_games": {pid: 0 for pid in ids},
        "partners": defaultdict(int),
        "opponents": defaultdict(int),
        "singles_opponents": defaultdict(int),
        "doubles_opponents": defaultdict(int),
        "exact_matches": defaultdict(int),
        "groups": defaultdict(int),
        "partner_rounds": {},
        "opponent_rounds": {},
    }

def _round_matches(round_row: dict[str, Any]) -> list[dict[str, Any]]:
    if round_row.get("matches"):
        return [dict(row) for row in round_row.get("matches") or []]
    rows: list[dict[str, Any]] = []
    for court in round_row.get("courts") or []:
        rows.extend(dict(row) for row in court.get("matches") or [])
    return rows

def _apply_match_history(history: dict[str, Any], match: dict[str, Any], play_format: str,
                         round_number: int | None = None) -> None:
    if match.get("status") in {"not_played", "skipped", "cancelled", "canceled"}:
        return
    side_a = [str(x) for x in match.get("sideA") or match.get("teamA") or []]
    side_b = [str(x) for x in match.get("sideB") or match.get("teamB") or []]
    actual_format = generator_match_play_format(match, play_format)
    for pid in side_a + side_b:
        history["games"][pid] = int(history["games"].get(pid, 0)) + 1
        history[f"{actual_format}_games"][pid] = int(
            history[f"{actual_format}_games"].get(pid, 0)
        ) + 1
    if actual_format == "singles":
        if len(side_a) == 1 and len(side_b) == 1:
            key = _pair_key(side_a[0], side_b[0])
            history["opponents"][key] += 1
            history["singles_opponents"][key] += 1
            history["exact_matches"][key] += 1
        return
    number = int(round_number or match.get("round") or 0)
    if number > 0:
        roles = {
            "partner_rounds": [_pair_key(*team) for team in (side_a, side_b) if len(team) == 2],
            "opponent_rounds": [_pair_key(a, b) for a in side_a for b in side_b],
        }
        for role, keys in roles.items():
            meetings = history.setdefault(role, {})
            for key in keys:
                meetings[key] = sorted(set(meetings.get(key, [])) | {number})
    if len(side_a) == 2:
        history["partners"][_pair_key(side_a[0], side_a[1])] += 1
    if len(side_b) == 2:
        history["partners"][_pair_key(side_b[0], side_b[1])] += 1
    for left in side_a:
        for right in side_b:
            key = _pair_key(left, right)
            history["opponents"][key] += 1
            history["doubles_opponents"][key] += 1
    if len(side_a) == 2 and len(side_b) == 2:
        history["exact_matches"][_exact_match_key(side_a, side_b)] += 1
        history["groups"][",".join(sorted(side_a + side_b))] += 1

def history_before_round(event: dict[str, Any], round_number: int, *, include_preview: bool = False) -> dict[str, Any]:
    history = _blank_history(event)
    play_format = normalize_play_format(event.get("playFormat"))
    for round_row in event.get("rounds") or []:
        number = int(round_row.get("number") or 0)
        if number >= round_number:
            continue
        status = str(round_row.get("status") or "")
        if status == "skipped":
            continue
        if status not in {"saved", "played", "active", "preview"}:
            continue
        if status in {"active", "preview"} and not include_preview:
            continue
        matches = [match for match in _round_matches(round_row)
                   if match.get("status") not in {"not_played", "skipped", "cancelled", "canceled"}]
        if not matches:
            continue
        _update_history_for_generated_round(history, round_row, play_format)
    return history

def _rotation_bye_counts(active_ids: list[str], history: dict[str, Any]) -> dict[str, int]:
    """Compare attendance fairly without inventing byes in the saved results.

    Joiners and returners enter the current rotation at its lowest bye count.
    Absence therefore never becomes a debt of byes that must be caught up.
    """
    counts = history.get("rotation_byes") or {}
    if not counts:
        return {pid: int(history["byes"].get(pid, 0)) for pid in active_ids}
    last_active = history.get("last_active") or {}
    baseline = min((counts[pid] for pid in active_ids if pid in last_active and pid in counts), default=0)
    return {pid: max(int(counts.get(pid, baseline)), baseline) if pid not in last_active
            else int(counts.get(pid, baseline)) for pid in active_ids}

def _selection_priority(pid: str, history: dict[str, Any], roster_pos: dict[str, int]) -> tuple[Any, ...]:
    return (
        -int((history.get("last_byes") or {}).get(pid, 0)),
        -int(history["byes"].get(pid, 0)),
        int(history["games"].get(pid, 0)),
        int(roster_pos.get(pid, 9999)),
        str(pid),
    )

def _candidate_playing_sets(
    active_ids: list[str],
    slots: int,
    history: dict[str, Any],
    roster_pos: dict[str, int],
    *,
    seed: int,
    attempts: int = 18,
) -> list[tuple[list[str], list[str]]]:
    if slots >= len(active_ids):
        return [(list(active_ids), [])]
    history = {**history, "byes": _rotation_bye_counts(active_ids, history)}
    ordered = sorted(active_ids, key=lambda pid: _selection_priority(pid, history, roster_pos))
    # Seat the previous byes first when capacity permits, then balance byes
    # during attendance. Matchup variety only breaks equal-priority ties.
    cutoff = _selection_priority(ordered[slots - 1], history, roster_pos)[:3]
    required = [
        pid for pid in ordered
        if _selection_priority(pid, history, roster_pos)[:3] < cutoff
    ]
    tied = [
        pid for pid in ordered
        if _selection_priority(pid, history, roster_pos)[:3] == cutoff
    ]
    remaining_slots = slots - len(required)
    seen: set[tuple[str, ...]] = set()
    results: list[tuple[list[str], list[str]]] = []
    baseline_playing = ordered[:slots]
    baseline_key = tuple(sorted(baseline_playing))
    seen.add(baseline_key)
    results.append((baseline_playing, [pid for pid in ordered if pid not in set(baseline_playing)]))
    rng = random.Random(seed)
    for _ in range(attempts):
        sample_pool = tied[:]
        rng.shuffle(sample_pool)
        playing = sorted(
            required + sample_pool[:remaining_slots],
            key=lambda pid: roster_pos.get(pid, 9999),
        )
        key = tuple(sorted(playing))
        if len(playing) < slots or key in seen:
            continue
        seen.add(key)
        playing_set=set(playing)
        byes=[pid for pid in ordered if pid not in playing_set]
        results.append((playing,byes))
    return results

def _find_matching_backtrack(
    players: tuple[str, ...],
    pair_cost,
    *,
    max_nodes: int = 200000,
) -> tuple[list[tuple[str, str]] | None, float]:
    best: list[tuple[str, str]] | None = None
    best_cost = float("inf")
    nodes = 0

    def recurse(remaining: tuple[str, ...], pairs: list[tuple[str, str]], cost: float) -> None:
        nonlocal best, best_cost, nodes
        nodes += 1
        if nodes > max_nodes or cost >= best_cost:
            return
        if not remaining:
            best = list(pairs)
            best_cost = cost
            return
        # Pick the most constrained player.
        chosen = min(
            remaining,
            key=lambda pid: (
                sum(1 for other in remaining if other != pid and pair_cost(pid, other) <= 0.001),
                pid,
            ),
        )
        rest = tuple(pid for pid in remaining if pid != chosen)
        candidates = sorted(rest, key=lambda other: (pair_cost(chosen, other), other))
        for other in candidates:
            next_remaining = tuple(pid for pid in rest if pid != other)
            recurse(next_remaining, [*pairs, (chosen, other)], cost + float(pair_cost(chosen, other)))

    recurse(tuple(players), [], 0.0)
    return best, best_cost

def _singles_round(
    *,
    active_ids: list[str],
    court_count: int,
    history: dict[str, Any],
    roster_pos: dict[str, int],
    round_number: int,
    court_offset: int = 0,
    seed_salt: Any = 0,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    match_count = min(len(active_ids) // 2, max(1, int(court_count or 0)) if court_count else len(active_ids) // 2)
    slots = match_count * 2
    if slots < 2:
        return [], list(active_ids), ["At least two active players are required."]
    candidate_sets = _candidate_playing_sets(
        active_ids,
        slots,
        history,
        roster_pos,
        seed=_stable_seed("singles-subsets", seed_salt, round_number, *active_ids),
    )
    best_matches: list[tuple[str, str]] | None = None
    best_byes: list[str] = []
    best_cost = float("inf")
    for playing, byes in candidate_sets:
        def cost(a: str, b: str) -> float:
            key = _pair_key(a, b)
            singles_repeats = int(history["singles_opponents"].get(key, 0))
            all_repeats = int(history["opponents"].get(key, 0))
            return (
                singles_repeats * 10000.0
                + all_repeats * 100.0
                + abs(roster_pos.get(a, 0) - roster_pos.get(b, 0)) * -0.001
            )
        matching, cost_value = _find_matching_backtrack(tuple(playing), cost, max_nodes=60000)
        if matching is None:
            continue
        fairness_penalty = sum(
            max(0, history["byes"].get(pid, 0) - min(history["byes"].get(x, 0) for x in active_ids))
            for pid in byes
        ) * 10
        total = cost_value + fairness_penalty
        if total < best_cost:
            best_cost = total
            best_matches = matching
            best_byes = byes
    if best_matches is None:
        # Safe deterministic fallback.
        playing = sorted(active_ids, key=lambda pid: _selection_priority(pid, history, roster_pos))[:slots]
        best_byes = [pid for pid in active_ids if pid not in set(playing)]
        best_matches = list(zip(playing[::2], playing[1::2]))
    warnings = []
    repeated = sum(
        1
        for a, b in best_matches
        if history["singles_opponents"].get(_pair_key(a, b), 0)
    )
    if repeated:
        warnings.append(
            f"{repeated} singles matchup{' was' if repeated == 1 else 's were'} repeated because no new pairing was available."
        )
    matches = [
        {
            "id": f"r{round_number}-c{court_number + court_offset}",
            "round": int(round_number),
            "court": int(court_number + court_offset),
            "playFormat": "singles",
            "sideA": [a],
            "sideB": [b],
            "teamA": [a],
            "teamB": [b],
            "scoreA": None,
            "scoreB": None,
            "status": "scheduled",
        }
        for court_number, (a, b) in enumerate(best_matches, start=1)
    ]
    return matches, best_byes, warnings

def _quality_doubles_round(
    *, active_ids: list[str], court_count: int, history: dict[str, Any],
    roster_pos: dict[str, int], round_number: int, next_active_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Choose within fair playing sets, with at most four one-round extensions."""
    match_count = min(len(active_ids) // 4, max(1, court_count) if court_count else len(active_ids) // 4)
    slots = match_count * 4
    if slots < 4:
        return [], list(active_ids), ["At least four active players are required."]
    seed = _stable_seed("rotation-quality-v2", round_number, *active_ids)
    sets = _candidate_playing_sets(active_ids, slots, history, roster_pos, seed=seed, attempts=16)
    choices = rank_options(sets, history, round_number, seed)

    def matches_for(games, number):
        return [{"id": f"r{number}-c{court}", "round": number, "court": court,
                 "playFormat": "doubles", "sideA": list(a), "sideB": list(b),
                 "teamA": list(a), "teamB": list(b), "scoreA": None, "scoreB": None,
                 "status": "scheduled"} for court, (a,b) in enumerate(games, 1)]

    ranked = []
    for cost, games, byes in choices:
        # Never sacrifice the best immediate partner coverage for speculation.
        if cost[:2] != choices[0][0][:2]:
            continue
        rank = window_cost(cost, cost)
        if next_active_ids is not None and len(next_active_ids) >= 4:
            future = copy.deepcopy(history)
            _update_history_for_generated_round(future, {
                "number": round_number, "matches": matches_for(games, round_number),
                "byeParticipantIds": byes,
            }, "doubles")
            future_slots = 4 * min(len(next_active_ids) // 4, max(1, court_count) if court_count else len(next_active_ids) // 4)
            future_sets = _candidate_playing_sets(next_active_ids, future_slots, future, roster_pos,
                                                 seed=seed, attempts=4)
            next_cost = rank_options(future_sets, future, round_number + 1, seed, limit=1)[0][0]
            rank = window_cost(cost, next_cost)
        ranked.append((rank, games, byes))
    _, games, byes = min(ranked)
    matches = matches_for(games, round_number)
    repeats = sum(history["partners"].get(_pair_key(*team), 0) > 0 for game in games for team in game)
    warnings = [f"This rotation includes {repeats} repeated partner pairing{'s' if repeats != 1 else ''}."] if repeats else []
    return matches, list(byes), warnings


def _doubles_round(
    *,
    active_ids: list[str],
    court_count: int,
    history: dict[str, Any],
    roster_pos: dict[str, int],
    round_number: int,
    court_offset: int = 0,
    seed_salt: Any = 0,
    search_attempts: int | None = None,
    subset_attempts: int = 16,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    match_count = min(len(active_ids) // 4, max(1, int(court_count or 0)) if court_count else len(active_ids) // 4)
    slots = match_count * 4
    if slots < 4:
        return [], list(active_ids), ["At least four active players are required."]
    candidate_sets = _candidate_playing_sets(
        active_ids,
        slots,
        history,
        roster_pos,
        seed=_stable_seed("doubles-subsets", seed_salt, round_number, *active_ids),
        attempts=subset_attempts,
    )
    best = None
    best_byes=[]
    best_cost=None
    for set_index,(playing,byes) in enumerate(candidate_sets):
        attempts=search_attempts if search_attempts is not None else max(48,len(playing)*8)
        for attempt in range(attempts):
            rng=random.Random(_stable_seed("doubles",seed_salt,round_number,set_index,attempt,*playing))
            remaining=playing[:]; rng.shuffle(remaining)
            teams=[]
            while remaining:
                a=remaining.pop(0)
                candidates=[]
                for idx,b in enumerate(remaining):
                    repeats=int(history["partners"].get(_pair_key(a,b),0))
                    value=repeats*20000.0 - abs(roster_pos.get(a,0)-roster_pos.get(b,0))*0.001 + rng.random()*0.0001
                    candidates.append((value,idx,b))
                value,idx,b=min(candidates)
                remaining.pop(idx)
                teams.append(tuple(sorted((a,b))))
            team_queue=teams[:]; rng.shuffle(team_queue)
            match_pairs=[]
            while team_queue:
                ta=team_queue.pop(0)
                choices=[]
                for idx,tb in enumerate(team_queue):
                    exact=int(history["exact_matches"].get(_exact_match_key(list(ta),list(tb)),0))
                    doubles_opp=sum(int(history["doubles_opponents"].get(_pair_key(x,y),0)) for x in ta for y in tb)
                    all_opp=sum(int(history["opponents"].get(_pair_key(x,y),0)) for x in ta for y in tb)
                    excess=sum(max(0,int(history["doubles_opponents"].get(_pair_key(x,y),0))-1) for x in ta for y in tb)
                    group=int(history.get("groups",{}).get(",".join(sorted(ta+tb)),0))
                    value=(excess,doubles_opp,all_opp,exact,group,rng.random())
                    choices.append((value,idx,tb))
                value,idx,tb=min(choices)
                team_queue.pop(idx)
                match_pairs.append((ta,tb))
            partner_counts=[int(history["partners"].get(_pair_key(*team),0)) for game in match_pairs for team in game]
            opponent_counts=[int(history["doubles_opponents"].get(_pair_key(x,y),0)) for ta,tb in match_pairs for x in ta for y in tb]
            total=(sum(v>0 for v in partner_counts),sum(partner_counts),
                   sum(max(0,v-1) for v in opponent_counts),sum(opponent_counts),
                   sum(int(history["exact_matches"].get(_exact_match_key(list(a),list(b)),0)) for a,b in match_pairs),
                   sum(int(history.get("groups",{}).get(",".join(sorted(a+b)),0)) for a,b in match_pairs))
            if best_cost is None or total<best_cost:
                best_cost=total;best=match_pairs;best_byes=byes
            if search_attempts is not None and not any(total):
                break
        if search_attempts is not None and best_cost is not None and not any(best_cost):
            break
    if best is None:
        playing=sorted(active_ids,key=lambda pid:_selection_priority(pid,history,roster_pos))[:slots]
        best_byes=[pid for pid in active_ids if pid not in set(playing)]
        teams=[tuple(sorted(playing[i:i+2])) for i in range(0,len(playing),2)]
        best=list(zip(teams[::2],teams[1::2]))
    warnings=[]
    partner_repeats=sum(int(history["partners"].get(_pair_key(team[0],team[1]),0)>0) for match in best for team in match)
    exact_repeats=sum(int(history["exact_matches"].get(_exact_match_key(list(a),list(b)),0)>0) for a,b in best)
    if partner_repeats:
        warnings.append(
            f"{partner_repeats} partner pairing{' was' if partner_repeats == 1 else 's were'} repeated because no new pairing was available."
        )
    if exact_repeats:
        warnings.append(
            f"{exact_repeats} matchup{' was' if exact_repeats == 1 else 's were'} repeated because no new matchup was available."
        )
    matches=[{
        "id":f"r{round_number}-c{court + court_offset}",
        "round":round_number,"court":court + court_offset,"playFormat":"doubles",
        "sideA":list(ta),"sideB":list(tb),"teamA":list(ta),"teamB":list(tb),
        "scoreA":None,"scoreB":None,"status":"scheduled"
    } for court,(ta,tb) in enumerate(best,1)]
    return matches,best_byes,warnings


def _count_spread(
    history: dict[str, Any],
    key: str,
    active_ids: list[str],
    increment_ids: set[str],
) -> tuple[int, int, int]:
    values = [
        int(history[key].get(pid, 0)) + int(pid in increment_ids)
        for pid in active_ids
    ]
    if not values:
        return (0, 0, 0)
    return (max(values) - min(values), sum(value * value for value in values), max(values))


def _candidate_singles_groups(
    playing: list[str],
    singles_slots: int,
    history: dict[str, Any],
    roster_pos: dict[str, int],
    *,
    seed: int,
    attempts: int = 14,
) -> list[list[str]]:
    if singles_slots <= 0:
        return [[]]
    if singles_slots >= len(playing):
        return [sorted(playing, key=lambda pid: roster_pos.get(pid, 9999))]

    def role_priority(pid: str) -> tuple[Any, ...]:
        return (
            int(history["singles_games"].get(pid, 0)),
            -int(history["doubles_games"].get(pid, 0)),
            int(history["games"].get(pid, 0)),
            int(roster_pos.get(pid, 9999)),
            str(pid),
        )

    ordered = sorted(playing, key=role_priority)
    seen: set[tuple[str, ...]] = set()
    groups: list[list[str]] = []

    def add(values: list[str]) -> None:
        group = sorted(values[:singles_slots], key=lambda pid: roster_pos.get(pid, 9999))
        key = tuple(sorted(group))
        if len(group) == singles_slots and key not in seen:
            seen.add(key)
            groups.append(group)

    add(ordered)

    baseline = ordered[:singles_slots]
    outside = ordered[singles_slots:]
    # Single swaps provide relationship diversity without sacrificing the role
    # debt ordering that keeps singles and doubles counts balanced.
    for outgoing in reversed(baseline):
        for incoming in outside:
            add([pid for pid in baseline if pid != outgoing] + [incoming])
            if len(groups) >= attempts:
                return groups

    rng = random.Random(seed)
    maximum_groups = min(attempts, math.comb(len(playing), singles_slots))
    for _ in range(maximum_groups * 6):
        if len(groups) >= maximum_groups:
            break
        ranked = sorted(
            playing,
            key=lambda pid: (
                int(history["singles_games"].get(pid, 0)),
                -int(history["doubles_games"].get(pid, 0)),
                rng.random(),
                int(roster_pos.get(pid, 9999)),
            ),
        )
        add(ranked)
    return groups


def _greedy_singles_metrics(
    player_ids: list[str],
    history: dict[str, Any],
    roster_pos: dict[str, int],
) -> tuple[int, int, int]:
    remaining = list(player_ids)
    repeated_pairs = 0
    singles_repeat_sum = 0
    all_repeat_sum = 0
    while remaining:
        chosen = min(
            remaining,
            key=lambda pid: (
                sum(
                    1
                    for other in remaining
                    if other != pid
                    and int(history["singles_opponents"].get(_pair_key(pid, other), 0)) == 0
                ),
                int(roster_pos.get(pid, 9999)),
                str(pid),
            ),
        )
        remaining.remove(chosen)
        other = min(
            remaining,
            key=lambda pid: (
                int(history["singles_opponents"].get(_pair_key(chosen, pid), 0)),
                int(history["opponents"].get(_pair_key(chosen, pid), 0)),
                int(roster_pos.get(pid, 9999)),
                str(pid),
            ),
        )
        remaining.remove(other)
        key = _pair_key(chosen, other)
        singles_repeats = int(history["singles_opponents"].get(key, 0))
        repeated_pairs += int(singles_repeats > 0)
        singles_repeat_sum += singles_repeats
        all_repeat_sum += int(history["opponents"].get(key, 0))
    return repeated_pairs, singles_repeat_sum, all_repeat_sum


def _greedy_doubles_metrics(
    player_ids: list[str],
    history: dict[str, Any],
    roster_pos: dict[str, int],
) -> tuple[int, int, int, int, int, int]:
    remaining = list(player_ids)
    teams: list[tuple[str, str]] = []
    repeated_partners = 0
    partner_repeat_sum = 0
    while remaining:
        chosen = min(
            remaining,
            key=lambda pid: (
                sum(
                    1
                    for other in remaining
                    if other != pid
                    and int(history["partners"].get(_pair_key(pid, other), 0)) == 0
                ),
                int(roster_pos.get(pid, 9999)),
                str(pid),
            ),
        )
        remaining.remove(chosen)
        other = min(
            remaining,
            key=lambda pid: (
                int(history["partners"].get(_pair_key(chosen, pid), 0)),
                int(roster_pos.get(pid, 9999)),
                str(pid),
            ),
        )
        remaining.remove(other)
        key = _pair_key(chosen, other)
        repeats = int(history["partners"].get(key, 0))
        repeated_partners += int(repeats > 0)
        partner_repeat_sum += repeats
        teams.append(tuple(sorted((chosen, other))))

    repeated_exact = 0
    exact_repeat_sum = 0
    doubles_opponent_sum = 0
    all_opponent_sum = 0
    while teams:
        team_a = teams.pop(0)
        idx, team_b = min(
            enumerate(teams),
            key=lambda item: (
                sum(
                    int(history["doubles_opponents"].get(_pair_key(left, right), 0))
                    for left in team_a
                    for right in item[1]
                ),
                sum(
                    int(history["opponents"].get(_pair_key(left, right), 0))
                    for left in team_a
                    for right in item[1]
                ),
                int(history["exact_matches"].get(_exact_match_key(list(team_a), list(item[1])), 0)),
                item[1],
            ),
        )
        teams.pop(idx)
        exact = int(history["exact_matches"].get(_exact_match_key(list(team_a), list(team_b)), 0))
        repeated_exact += int(exact > 0)
        exact_repeat_sum += exact
        doubles_opponent_sum += sum(
            int(history["doubles_opponents"].get(_pair_key(left, right), 0))
            for left in team_a
            for right in team_b
        )
        all_opponent_sum += sum(
            int(history["opponents"].get(_pair_key(left, right), 0))
            for left in team_a
            for right in team_b
        )
    return (
        repeated_partners,
        partner_repeat_sum,
        repeated_exact,
        exact_repeat_sum,
        doubles_opponent_sum,
        all_opponent_sum,
    )


def _effective_mixed_court_counts(
    active_count: int,
    desired_doubles: int,
    desired_singles: int,
) -> tuple[int, int]:
    candidates: list[tuple[int, int]] = []
    for doubles_count in range(max(0, desired_doubles) + 1):
        for singles_count in range(max(0, desired_singles) + 1):
            if doubles_count == 0 and singles_count == 0:
                continue
            slots = doubles_count * 4 + singles_count * 2
            if slots <= active_count:
                candidates.append((doubles_count, singles_count))
    if not candidates:
        return (0, 0)
    both = [value for value in candidates if value[0] > 0 and value[1] > 0]
    eligible = both if active_count >= 6 and both else candidates
    return max(
        eligible,
        key=lambda value: (
            value[0] * 4 + value[1] * 2,
            -abs(desired_doubles - value[0]) - abs(desired_singles - value[1]),
            int(value[0] > 0 and value[1] > 0),
            value[0] + value[1],
            value[0],
        ),
    )


def _mixed_round(
    *,
    active_ids: list[str],
    doubles_court_count: int,
    singles_court_count: int,
    history: dict[str, Any],
    roster_pos: dict[str, int],
    round_number: int,
    seed_salt: Any = 0,
) -> tuple[list[dict[str, Any]], list[str], list[str], dict[str, int]]:
    desired_doubles = max(0, int(doubles_court_count or 0))
    desired_singles = max(0, int(singles_court_count or 0))
    actual_doubles, actual_singles = _effective_mixed_court_counts(
        len(active_ids), desired_doubles, desired_singles
    )
    slots = actual_doubles * 4 + actual_singles * 2
    warnings: list[str] = []
    if (actual_doubles, actual_singles) != (desired_doubles, desired_singles):
        warnings.append(
            f"This round uses {actual_doubles} doubles court{'s' if actual_doubles != 1 else ''} and "
            f"{actual_singles} singles court{'s' if actual_singles != 1 else ''} because the available players don’t fit the original setup."
        )
    if actual_doubles == 0 or actual_singles == 0:
        warnings.append(
            "There aren’t enough available players to use both formats this round."
        )
    if slots < 2:
        return [], list(active_ids), [*warnings, "At least two active players are required."], {
            "doubles": actual_doubles,
            "singles": actual_singles,
        }

    candidate_sets = _candidate_playing_sets(
        active_ids,
        slots,
        history,
        roster_pos,
        seed=_stable_seed("mixed-playing", seed_salt, round_number, *active_ids),
        attempts=10,
    )
    singles_slots = actual_singles * 2
    best: tuple[list[str], list[str], list[str]] | None = None
    best_score: tuple[Any, ...] | None = None
    for set_index, (playing, byes) in enumerate(candidate_sets):
        role_groups = _candidate_singles_groups(
            playing,
            singles_slots,
            history,
            roster_pos,
            seed=_stable_seed("mixed-roles", seed_salt, round_number, set_index, *playing),
        )
        for singles_ids in role_groups:
            singles_set = set(singles_ids)
            doubles_ids = [pid for pid in playing if pid not in singles_set]
            doubles_set = set(doubles_ids)
            playing_set = set(playing)
            bye_set = set(byes)
            game_spread = _count_spread(history, "games", active_ids, playing_set)
            bye_spread = _count_spread(history, "byes", active_ids, bye_set)
            singles_spread = _count_spread(history, "singles_games", active_ids, singles_set)
            doubles_spread = _count_spread(history, "doubles_games", active_ids, doubles_set)
            singles_metrics = _greedy_singles_metrics(singles_ids, history, roster_pos)
            doubles_metrics = _greedy_doubles_metrics(doubles_ids, history, roster_pos)
            score = (
                bye_spread[0],
                game_spread[0],
                singles_spread[0],
                doubles_spread[0],
                bye_spread[1],
                game_spread[1],
                singles_spread[1],
                doubles_spread[1],
                singles_metrics[0],
                doubles_metrics[0],
                doubles_metrics[1],
                singles_metrics[1],
                doubles_metrics[4],
                singles_metrics[2] + doubles_metrics[5],
                doubles_metrics[2],
                doubles_metrics[3],
                tuple(sorted(singles_ids)),
                tuple(sorted(byes)),
            )
            if best_score is None or score < best_score:
                best_score = score
                best = (singles_ids, doubles_ids, byes)

    if best is None:
        playing = sorted(active_ids, key=lambda pid: _selection_priority(pid, history, roster_pos))[:slots]
        singles_ids = playing[:singles_slots]
        doubles_ids = playing[singles_slots:]
        byes = [pid for pid in active_ids if pid not in set(playing)]
    else:
        singles_ids, doubles_ids, byes = best

    doubles_matches: list[dict[str, Any]] = []
    singles_matches: list[dict[str, Any]] = []
    if actual_doubles:
        doubles_matches, _doubles_byes, doubles_warnings = _doubles_round(
            active_ids=doubles_ids,
            court_count=actual_doubles,
            history=history,
            roster_pos=roster_pos,
            round_number=round_number,
            seed_salt=seed_salt,
        )
        warnings.extend(doubles_warnings)
    if actual_singles:
        singles_matches, _singles_byes, singles_warnings = _singles_round(
            active_ids=singles_ids,
            court_count=actual_singles,
            history=history,
            roster_pos=roster_pos,
            round_number=round_number,
            court_offset=actual_doubles,
            seed_salt=seed_salt,
        )
        warnings.extend(singles_warnings)
    matches = sorted(
        [*doubles_matches, *singles_matches],
        key=lambda match: (int(match.get("court") or 0), str(match.get("id") or "")),
    )
    return matches, sorted(byes, key=lambda pid: roster_pos.get(pid, 9999)), warnings, {
        "doubles": actual_doubles,
        "singles": actual_singles,
    }

def _update_history_for_generated_round(history: dict[str, Any], round_row: dict[str, Any], play_format: str) -> None:
    matches = [match for match in _round_matches(round_row)
               if match.get("status") not in {"not_played", "skipped", "cancelled", "canceled"}]
    if not matches:
        return
    playing = {str(pid) for match in matches for pid in
               (match.get("sideA") or match.get("teamA") or []) +
               (match.get("sideB") or match.get("teamB") or [])}
    byes = {str(pid) for pid in round_row.get("byeParticipantIds") or []} - playing
    active = sorted(playing | byes)
    counts = _rotation_bye_counts(active, history)
    history.setdefault("rotation_byes", {}).update({pid: counts[pid] + int(pid in byes) for pid in active})
    history["last_active"] = {pid: 1 for pid in active}
    history["last_byes"] = {pid: 1 for pid in byes}
    for pid in round_row.get("byeParticipantIds") or []:
        history["byes"][str(pid)] = int(history["byes"].get(str(pid), 0)) + 1
    for match in matches:
        _apply_match_history(history, match, play_format, round_row.get("number"))


def _perfect_doubles_round(
    event: dict[str, Any],
    round_number: int,
    history: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str], list[str]] | None:
    """Generate a fixed starting rotation when roster and courts allow it.

    Moneyball also supports its balanced, non-perfect six-player rotation.

    Prefix verification protects legacy adaptive sessions from an unrelated
    template. Started fixed schedules are preserved without regenerating.
    """
    initial_ids = active_participant_ids(event, 1)
    count = len(initial_ids)
    if event.get("playoff") or (event.get("adaptiveFromRound") and round_number >= int(event["adaptiveFromRound"])):
        return None
    template = (
        moneyball_doubles_schedule(initial_ids, int(event["totalRounds"]))
        if is_moneyball(event) else perfect_doubles_schedule(initial_ids)
    )
    if template is None:
        return None
    cycle_length = len(template)
    if not 1 <= round_number <= cycle_length:
        return None
    if 0 < int(event.get("courtCount") or 0) < count // 4:
        return None
    if active_participant_ids(event, round_number) != initial_ids:
        return None

    # Explicitly request the full template; organized mode may truncate it.
    expected = _blank_history(event)
    for number in range(1, round_number + 1):
        matches = []
        for court, (team_a, team_b) in enumerate(template[number - 1], start=1):
            matches.append({
                "id": f"r{number}-c{court}",
                "round": number, "court": court, "playFormat": "doubles",
                "sideA": team_a, "sideB": team_b,
                "teamA": list(team_a), "teamB": list(team_b),
                "scoreA": None, "scoreB": None, "status": "scheduled",
            })
        playing = {pid for match in matches for pid in match["sideA"] + match["sideB"]}
        byes = [pid for pid in initial_ids if pid not in playing]
        if number == round_number:
            # Zero entries can differ after a preview edit or JSON reload.
            for key, counts in expected.items():
                actual_counts = {pid: value for pid, value in history[key].items() if value}
                expected_counts = {pid: value for pid, value in counts.items() if value}
                if actual_counts != expected_counts:
                    return None
            return matches, byes, []
        _update_history_for_generated_round(
            expected, {"matches": matches, "byeParticipantIds": byes}, "doubles"
        )
    return None


def _generate_round_robin_round(
    event: dict[str, Any],
    round_number: int,
    history: dict[str, Any],
) -> dict[str, Any]:
    active_ids = active_participant_ids(event, round_number)
    roster_pos = {
        str(row["id"]): int(row.get("roster_order") or 0)
        for row in event.get("participants") or []
    }
    play_format = normalize_play_format(event.get("playFormat"))
    if play_format == "singles":
        matches, byes, warnings = _singles_round(
            active_ids=active_ids,
            court_count=int(event.get("courtCount") or 0),
            history=history,
            roster_pos=roster_pos,
            round_number=round_number,
        )
        format_counts = {"doubles": 0, "singles": len(matches)}
    elif play_format == "doubles_singles":
        matches, byes, warnings, format_counts = _mixed_round(
            active_ids=active_ids,
            doubles_court_count=int(event.get("doublesCourtCount") or 0),
            singles_court_count=int(event.get("singlesCourtCount") or 0),
            history=history,
            roster_pos=roster_pos,
            round_number=round_number,
            seed_salt=event.get("mixedScheduleSeed") or 0,
        )
    else:
        perfect_round = _perfect_doubles_round(event, round_number, history)
        if perfect_round is not None:
            matches, byes, warnings = perfect_round
        else:
            next_row = next((r for r in event.get("rounds") or []
                             if int(r.get("number") or 0) == round_number + 1), {})
            lookahead = (bool(event.get("adaptiveFromRound")) and not event.get("roundRobinHubId")
                         and not event.get("playoff") and not is_moneyball(event)
                         and next_row.get("status") not in {"saved", "played", "active", "skipped"}
                         and not _round_has_any_scores(next_row))
            # Initial fixed previews may later join a hub. Preserve their
            # established lineups; quality planning starts when the standalone
            # session adapts to attendance or extends beyond its fixed cycle.
            if (event.get("adaptiveFromRound") and not is_moneyball(event)
                    and not event.get("playoff") and not event.get("roundRobinHubId")):
                matches, byes, warnings = _quality_doubles_round(
                    active_ids=active_ids, court_count=int(event.get("courtCount") or 0),
                    history=history, roster_pos=roster_pos, round_number=round_number,
                    next_active_ids=active_participant_ids(event, round_number + 1) if lookahead else None,
                )
            else:
                matches, byes, warnings = _doubles_round(
                    active_ids=active_ids, court_count=int(event.get("courtCount") or 0),
                    history=history, roster_pos=roster_pos, round_number=round_number,
                )
        format_counts = {"doubles": len(matches), "singles": 0}
    return {
        "number": int(round_number),
        "status": "preview",
        "matches": matches,
        "byeParticipantIds": [str(pid) for pid in byes],
        "warnings": warnings,
        "formatCounts": format_counts,
        "savedAt": None,
        "skippedAt": None,
    }

def _balanced_group_sizes(player_count: int, court_count: int, play_format: str) -> list[int]:
    minimum = 2 if play_format == "singles" else 4
    if player_count < minimum:
        return []

    if court_count > 0:
        group_count = min(int(court_count), max(1, player_count // minimum))
    elif play_format == "doubles":
        # Preserve the familiar 4-player / 5-player ladder court model whenever
        # the roster can fit it exactly. Prefer the most simultaneous courts.
        exact: list[tuple[int, int, int]] = []
        for fives in range(0, (player_count // 5) + 1):
            remainder = player_count - (fives * 5)
            if remainder >= 0 and remainder % 4 == 0:
                fours = remainder // 4
                if fours + fives:
                    exact.append((fours + fives, fours, fives))
        if exact:
            _groups, fours, fives = max(exact, key=lambda item: (item[0], item[1]))
            return [5] * fives + [4] * fours
        group_count = min(
            max(1, math.ceil(player_count / 5)),
            max(1, player_count // minimum),
        )
    else:
        # Singles ladder courts are kept at five players or fewer when the
        # roster permits it, while still supporting every roster size.
        group_count = min(
            max(1, math.ceil(player_count / 5)),
            max(1, player_count // minimum),
        )

    while group_count > 1 and player_count // group_count < minimum:
        group_count -= 1
    sizes = [player_count // group_count] * group_count
    for idx in range(player_count % group_count):
        sizes[idx] += 1
    return sorted(sizes, reverse=True)

def _circle_singles_matches(ids: list[str], *, round_number: int, court_number: int) -> list[dict[str, Any]]:
    if len(ids) < 2:
        return []
    players = list(ids)
    bye_token = "__BYE__"
    if len(players) % 2:
        players.append(bye_token)
    fixed = players[0]
    rotating = players[1:]
    matches: list[dict[str, Any]] = []
    slot = 1
    for mini in range(1, len(players)):
        current = [fixed, *rotating]
        pairs = []
        half = len(current) // 2
        for idx in range(half):
            a = current[idx]
            b = current[-(idx + 1)]
            if bye_token not in {a, b}:
                pairs.append((a, b))
        for a, b in pairs:
            matches.append({
                "id": f"r{round_number}-c{court_number}-m{slot}",
                "round": int(round_number),
                "court": int(court_number),
                "playFormat": "singles",
                "miniRound": int(mini),
                "sideA": [a],
                "sideB": [b],
                "teamA": [a],
                "teamB": [b],
                "scoreA": None,
                "scoreB": None,
                "status": "scheduled",
            })
            slot += 1
        rotating = [rotating[-1], *rotating[:-1]]
    return matches

def _ladder_group_matches(
    event: dict[str, Any],
    ids: list[str],
    *,
    round_number: int,
    court_number: int,
) -> list[dict[str, Any]]:
    if str(event.get("playFormat") or "doubles") == "singles":
        return _circle_singles_matches(ids, round_number=round_number, court_number=court_number)
    local_event = {
        "participants": [
            {
                "id": pid,
                "roster_order": idx,
                "active_from_round": 1,
                "inactive_from_round": None,
                "inactive_rounds": [],
            }
            for idx, pid in enumerate(ids)
        ],
        "playFormat": "doubles",
        "courtCount": 1,
    }
    history = _blank_history(local_event)
    matches: list[dict[str, Any]] = []
    mini_count = 3 if len(ids) == 4 else max(3, len(ids))
    for mini in range(1, mini_count + 1):
        generated, byes, _warnings = _doubles_round(
            active_ids=ids,
            court_count=1,
            history=history,
            roster_pos={pid: idx for idx, pid in enumerate(ids)},
            round_number=mini,
        )
        if not generated:
            break
        match = dict(generated[0])
        match["id"] = f"r{round_number}-c{court_number}-m{mini}"
        match["round"] = round_number
        match["court"] = court_number
        match["miniRound"] = mini
        matches.append(match)
        _update_history_for_generated_round(
            history,
            {"matches": [match], "byeParticipantIds": byes},
            "doubles",
        )
    return matches

def _create_ladder_round(event: dict[str, Any], round_number: int, ordered_ids: list[str]) -> dict[str, Any]:
    sizes = _balanced_group_sizes(
        len(ordered_ids),
        int(event.get("courtCount") or 0),
        str(event.get("playFormat") or "doubles"),
    )
    courts: list[dict[str, Any]] = []
    cursor = 0
    for court_number, size in enumerate(sizes, start=1):
        ids = ordered_ids[cursor:cursor + size]
        cursor += size
        matches = _ladder_group_matches(
            event,
            ids,
            round_number=round_number,
            court_number=court_number,
        )
        courts.append({
            "courtNumber": court_number,
            "participantIds": list(ids),
            "size": len(ids),
            "matches": matches,
        })
    return {
        "number": round_number,
        "status": "preview",
        "courts": courts,
        "matches": [match for court in courts for match in court["matches"]],
        "byeParticipantIds": [],
        "warnings": [],
        "savedAt": None,
        "skippedAt": None,
    }


def _mixed_schedule_score(event: dict[str, Any], history: dict[str, Any]) -> tuple[Any, ...]:
    participant_ids = [str(row.get("id")) for row in event.get("participants") or [] if row.get("id")]

    def spread(key: str) -> tuple[int, int]:
        values = [int(history[key].get(pid, 0)) for pid in participant_ids]
        return (
            (max(values) - min(values)) if values else 0,
            sum(value * value for value in values),
        )

    partner_excess = sum(max(0, int(value) - 1) for value in history["partners"].values())
    singles_excess = sum(max(0, int(value) - 1) for value in history["singles_opponents"].values())
    exact_excess = sum(max(0, int(value) - 1) for value in history["exact_matches"].values())
    doubles_opponent_excess = sum(
        max(0, int(value) - 1) for value in history["doubles_opponents"].values()
    )
    all_opponent_excess = sum(max(0, int(value) - 1) for value in history["opponents"].values())
    games = spread("games")
    byes = spread("byes")
    singles = spread("singles_games")
    doubles = spread("doubles_games")
    return (
        byes[0],
        games[0],
        singles[0],
        doubles[0],
        partner_excess + singles_excess,
        partner_excess,
        singles_excess,
        doubles_opponent_excess,
        all_opponent_excess,
        exact_excess,
        byes[1],
        games[1],
        singles[1],
        doubles[1],
    )


def _generate_round_robin_schedule(event: dict[str, Any]) -> list[dict[str, Any]]:
    play_format = normalize_play_format(event.get("playFormat"))
    if play_format != "doubles_singles":
        history = _blank_history(event)
        rounds: list[dict[str, Any]] = []
        for round_number in range(1, int(event.get("totalRounds") or 1) + 1):
            round_row = _generate_round_robin_round(event, round_number, history)
            rounds.append(round_row)
            _update_history_for_generated_round(history, round_row, play_format)
        return rounds

    # Mixed schedules have more degrees of freedom than a single-format round
    # robin. Evaluate several deterministic whole-schedule candidates so an
    # early locally-good role assignment does not force avoidable repeats late.
    best_rounds: list[dict[str, Any]] | None = None
    best_score: tuple[Any, ...] | None = None
    best_seed = 0
    participant_count = len(event.get("participants") or [])
    round_count = int(event.get("totalRounds") or 1)
    schedule_work = participant_count * round_count
    candidate_count = (
        12
        if schedule_work < 500
        else 6
        if schedule_work < 1000
        else 2
        if schedule_work < 1600
        else 1
    )
    for seed in range(candidate_count):
        candidate_event = copy.deepcopy(event)
        candidate_event["mixedScheduleSeed"] = seed
        history = _blank_history(candidate_event)
        rounds = []
        for round_number in range(1, int(candidate_event.get("totalRounds") or 1) + 1):
            round_row = _generate_round_robin_round(candidate_event, round_number, history)
            rounds.append(round_row)
            _update_history_for_generated_round(history, round_row, play_format)
        score = (*_mixed_schedule_score(candidate_event, history), seed)
        if best_score is None or score < best_score:
            best_score = score
            best_rounds = rounds
            best_seed = seed
            if score[:10] == (0, 0, 0, 0, 0, 0, 0, 0, 0, 0):
                break
    event["mixedScheduleSeed"] = best_seed
    return best_rounds or []


def create_generator_preview(
    *,
    generator_kind: str,
    play_format: str,
    title: str,
    participant_names: list[str],
    player_ids: list[int | None] | None = None,
    total_rounds: int = 3,
    court_count: int = 0,
    doubles_court_count: int = 0,
    singles_court_count: int = 0,
    standings_sort: str = "wins",
    scoring_mode: str = "scored",
    rating_mode: str = "unrated",
    event_format: str = "standard",
    world_cup: dict[str, Any] | None = None,
    _hub_registration: bool = False,
) -> dict[str, Any]:
    kind = str(generator_kind or "").strip().lower().replace("-", "_")
    if kind not in {"round_robin", "ladder"}:
        raise ValueError("Choose Round-Robin Generator or Ladder Generator.")
    raw_format = str(play_format or "").strip().lower().replace("-", "_").replace("+", "_")
    format_aliases = {
        "mixed": "doubles_singles",
        "mixed_doubles_singles": "doubles_singles",
        "doubles_singles_mix": "doubles_singles",
        "singles_doubles": "doubles_singles",
        "singles_doubles_mix": "doubles_singles",
    }
    raw_format = format_aliases.get(raw_format, raw_format)
    if raw_format not in PLAY_FORMATS:
        raise ValueError("Choose Singles, Doubles, or Doubles + Singles Mix.")
    fmt = raw_format
    if fmt == "doubles_singles" and kind != "round_robin":
        raise ValueError("Doubles + Singles Mix is available only for Round-Robin Generator sessions.")
    scoring = normalize_scoring_mode(scoring_mode)
    if kind == "ladder" and scoring != "scored":
        raise ValueError("Ladder Generator requires scored rounds because later rounds depend on results.")
    names = [_clean_name(x) for x in participant_names if _clean_name(x)]
    seen = set()
    unique_names = []
    for name in names:
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique_names.append(name)
    minimum = 2 if fmt == "singles" else 6 if fmt == "doubles_singles" else 4
    format_label = (
        "Doubles + Singles Mix"
        if fmt == "doubles_singles"
        else fmt.title()
    )
    if _hub_registration and (kind != "round_robin" or event_format != "standard" or names or player_ids):
        raise ValueError("Registration setup requires an empty standard round robin.")
    if len(unique_names) < minimum and not _hub_registration:
        raise ValueError(f"{format_label} requires at least {minimum} players.")
    if len(unique_names) > 40:
        raise ValueError("Generators support at most 40 players.")
    ids = [int(x) if x is not None else None for x in (player_ids or [])]
    if ids and len(ids) != len(unique_names):
        raise ValueError("Choose every player from the club list again.")
    participants = []
    for idx, name in enumerate(unique_names, start=1):
        row = {
            "id": f"p-{idx}",
            "name": name,
            "seed": idx,
            "roster_order": idx,
            "active_from_round": 1,
            "inactive_from_round": None,
            "inactive_rounds": [],
        }
        if ids and ids[idx-1] is not None:
            row["player_id"] = ids[idx-1]
        participants.append(row)
    mixed_doubles = max(0, min(int(doubles_court_count or 0), 20))
    mixed_singles = max(0, min(int(singles_court_count or 0), 20))
    if fmt == "doubles_singles":
        if mixed_doubles < 1 or mixed_singles < 1:
            raise ValueError("Choose at least one doubles court and one singles court.")
        if mixed_doubles + mixed_singles > 20:
            raise ValueError("The combined doubles and singles court count cannot exceed 20.")
        required_players = mixed_doubles * 4 + mixed_singles * 2
        if required_players > len(unique_names) and not _hub_registration:
            raise ValueError(
                f"This court mix requires {required_players} players, but the roster has {len(unique_names)}."
            )
        resolved_court_count = mixed_doubles + mixed_singles
    else:
        mixed_doubles = 0
        mixed_singles = 0
        resolved_court_count = max(0, min(int(court_count or 0), 20))
    if rating_mode not in {"rated", "unrated"}:
        raise ValueError("Choose rated or unrated before starting the session.")
    if rating_mode == "rated" and scoring == "unscored":
        raise ValueError("Rated sessions require scores.")
    if event_format not in {"standard", "moneyball_expectations", "world_cup"}:
        raise ValueError("Choose Standard, World Cup or Moneyball vs Expectations.")
    if world_cup is not None and event_format != "world_cup":
        raise ValueError("Pool settings require World Cup.")
    if event_format == "world_cup":
        linked = [pid for pid in ids if pid is not None]
        if len(unique_names) != len(participant_names) or len(linked) != len(set(linked)):
            raise ValueError("Choose a different player for each World Cup roster spot.")
    if event_format == "moneyball_expectations":
        if kind != "round_robin" or fmt != "doubles" or scoring != "scored" :
            raise ValueError("Moneyball vs Expectations requires a scored doubles round robin.")
        rotation = moneyball_doubles_schedule([p["id"] for p in participants], int(total_rounds))
        if rotation is None:
            raise ValueError("Choose six players or a supported perfect doubles RR player count for Moneyball.")
        if resolved_court_count not in {0, len(participants)//4} or int(total_rounds) != len(rotation):
            raise ValueError("Moneyball must use the full fixed rotation with all required courts.")
        if len(ids) != len(participants) or any(pid is None for pid in ids) or len(set(ids)) != len(participants):
            raise ValueError("Select every Moneyball player from the club player list.")
    event = {
        "eventFormat": event_format,
        "schemaVersion": 3,
        "sourceEventUid": f"generator-{uuid4().hex}",
        "name": _clean_name(title) or ("Round-Robin Generator" if kind == "round_robin" else "Ladder Generator"),
        "type": "round_robin" if kind == "round_robin" else "league",
        "generatorKind": kind,
        "playFormat": fmt,
        "scoringMode": scoring,
        "ratingMode": rating_mode,
        "standingsSort": normalize_standings_sort(standings_sort),
        "status": "preview",
        "participants": participants,
        "totalRounds": max(1, min(int(total_rounds or 1), 50)),
        "courtCount": resolved_court_count,
        "doublesCourtCount": mixed_doubles,
        "singlesCourtCount": mixed_singles,
        "currentRoundNumber": 1,
        "rounds": [],
        "rosterRevisions": [],
        "publishedMatchIds": [],
        "createdAt": _now_iso(),
    }
    if _hub_registration:
        event["hubRegistrationDriven"] = True
        event["totalRounds"] = 1
    if is_world_cup(event):
        setup_world_cup(event, world_cup or {})
    elif kind == "round_robin":
        perfect = perfect_doubles_schedule(active_participant_ids(event, 1)) if fmt == "doubles" else None
        available = perfect is not None and (not resolved_court_count or resolved_court_count >= len(participants) // 4)
        event["fixedScheduleRoundCount"] = min(event["totalRounds"], len(perfect)) if available else event["totalRounds"]
        event["perfectRotation"] = bool(available and event["totalRounds"] >= len(perfect))
        event["adaptiveFromRound"] = None
        recovered = False
        if perfect and 0 < resolved_court_count < len(participants) // 4:
            needed = math.ceil(sum(len(games) for games in perfect) / resolved_court_count)
            if event["totalRounds"] >= needed:
                requested = event["totalRounds"]
                recovered = _recover_perfect_rotation(event)
                if recovered and requested > event["totalRounds"]:
                    history = _blank_history(event)
                    for row in event["rounds"]:
                        _update_history_for_generated_round(history, row, fmt)
                    for number in range(event["totalRounds"] + 1, requested + 1):
                        row = _generate_round_robin_round(event, number, history)
                        event["rounds"].append(row)
                        _update_history_for_generated_round(history, row, fmt)
                    event["totalRounds"] = requested
        if not recovered:
            event["rounds"] = _generate_round_robin_schedule(event)
    else:
        ordered_ids = active_participant_ids(event, 1)
        event["rounds"] = [_create_ladder_round(event, 1, ordered_ids)]
    event["previewFingerprint"] = hashlib.sha256(
        json.dumps(
            {
                "kind": kind,
                "format": fmt,
                "names": unique_names,
                "ids": ids,
                "rounds": event["totalRounds"],
                "courts": event["courtCount"],
                "doubles_courts": event["doublesCourtCount"],
                "singles_courts": event["singlesCourtCount"],
                "standings_sort": event["standingsSort"],
                "scoring_mode": event["scoringMode"],
                "rating_mode": event["ratingMode"],
                "event_format": event["eventFormat"],
                **({"world_cup": event["worldCup"]} if is_world_cup(event) else {}),
                "schedule": event["rounds"],
            },
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()
    return event

def start_generator_event(event: dict[str, Any]) -> dict[str, Any]:
    next_event = copy.deepcopy(event)
    if str(next_event.get("status")) != "preview":
        raise ValueError("Only a preview can be started.")
    if not next_event.get("rounds"):
        raise ValueError("The preview has no playable rounds.")
    next_event["status"] = "active"
    next_event["startedAt"] = _now_iso()
    next_event["currentRoundNumber"] = 1
    for row in next_event.get("rounds") or []:
        row["status"] = "active" if int(row.get("number") or 0) == 1 else "preview"
    return next_event

def _get_round(event: dict[str, Any], round_number: int) -> dict[str, Any]:
    for row in event.get("rounds") or []:
        if int(row.get("number") or 0) == int(round_number):
            return row
    raise ValueError(f"Round {round_number} was not found.")

def _round_has_any_scores(round_row: dict[str, Any]) -> bool:
    return any(
        match.get("scoreA") is not None or match.get("scoreB") is not None
        for match in _round_matches(round_row)
    )


def prepare_hub_round(event: dict[str, Any], round_number: int) -> dict[str, Any]:
    """Prepare one rolling round without advancing or replanning earlier games.

    Pending matchups count toward rotation history even before their scores are
    saved. Court eligibility and contiguous result finalization remain the hub's
    responsibility; this helper only materializes the requested schedule.
    """
    if not event.get("roundRobinHubId") or event.get("generatorKind") != "round_robin":
        raise ValueError("Rolling round preparation requires a round robin attached to a hub.")
    if event.get("status") != "active":
        raise ValueError("Prepare new rounds only for an active round robin.")
    if type(round_number) is not int or round_number < 1:
        raise ValueError("Choose a valid round number.")
    finish_after = event.get("hubFinishAfterRound")
    if finish_after is not None and round_number > int(finish_after):
        raise ValueError("This round robin is finishing. No later round can be prepared.")
    result = copy.deepcopy(event)
    result["hubRollingEnabled"] = True
    existing = next((row for row in result.get("rounds") or [] if int(row["number"]) == round_number), None)
    if existing is not None:
        if result.get("playoff") and any(
            match.get("sourceMatchIds") and (not match.get("sideA") or not match.get("sideB"))
            for match in _round_matches(existing)
        ):
            from jupr_app.domain.generator_playoffs import populate_playoff_final
            populate_playoff_final(result, existing)
        return result
    if is_moneyball(result) or result.get("playoff"):
        raise ValueError("This event has a fixed schedule. No extra round can be prepared.")
    if round_number > 1 and not any(int(row["number"]) == round_number - 1 for row in result.get("rounds") or []):
        raise ValueError("Prepare earlier rounds before preparing this round.")
    fixed_count = _fixed_schedule_count(result)
    if fixed_count and round_number > fixed_count and not result.get("adaptiveFromRound"):
        result["adaptiveFromRound"] = fixed_count + 1
    row = _generate_round_robin_round(result, round_number, history_before_round(result, round_number, include_preview=True))
    result.setdefault("rounds", []).append(row)
    result["rounds"].sort(key=lambda item: int(item["number"]))
    result["totalRounds"] = max(int(result.get("totalRounds") or 0), round_number)
    return result


def hub_auto_advance_boundary(event: dict[str, Any]) -> int | None:
    """Return the last finished round only while its automatic successor is unused.

    A hub may prepare the next round before the organizer decides to finish or
    seed playoffs. The marker alone is insufficient: court claims and any
    recorded play must still prevent replacing that next round.
    """
    if (not event.get("roundRobinHubId") or event.get("generatorKind") != "round_robin"
            or event.get("status") != "active" or event.get("playoff") or is_moneyball(event)
            or event.get("hubAssignedMatchIds")):
        return None
    boundary = event.get("hubAutoAdvancedFromRound")
    current = int(event.get("currentRoundNumber") or 1)
    if type(boundary) is not int or boundary < 1 or current != boundary + 1:
        return None
    rounds = event.get("rounds") or []
    source = next((r for r in rounds if int(r.get("number") or 0) == boundary), None)
    active = next((r for r in rounds if int(r.get("number") or 0) == current), None)
    if not source or not active or active.get("status") != "active":
        return None
    for row in rounds:
        number = int(row.get("number") or 0)
        if number <= boundary:
            if row.get("status") not in {"saved", "played", "skipped"}:
                return None
            continue
        if row.get("status") != ("active" if number == current else "preview"):
            return None
        if row.get("stage") == "playoff" or row.get("hubStartedAt") or _round_has_any_scores(row):
            return None
        if any(match.get("status") not in {None, "scheduled"}
               or match.get("hubCompletedAt") or match.get("hubStartedAt") or match.get("hubPlanLocked")
               or match.get("courtLabel") or match.get("reservedCourtLabel")
               for match in _round_matches(row)):
            return None
    return boundary


def save_generator_round(
    event: dict[str, Any],
    *,
    round_number: int,
    scores: list[dict[str, Any]],
) -> dict[str, Any]:
    next_event = copy.deepcopy(event)
    if event.get("roundRobinHubId") and int(round_number) != int(event.get("currentRoundNumber") or 1):
        previous = _get_round(event, round_number)
        if previous.get("status") != "saved":
            raise ValueError("Finish the current round before scoring another round in the hub.")
    if normalize_scoring_mode(next_event.get("scoringMode")) != "scored":
        raise ValueError("This unscored Round-Robin uses Round Played instead of score entry.")
    row = _get_round(next_event, round_number)
    if is_world_cup(event):
        if row["stage"] == "pool" and event["worldCup"].get("finalPools"):
            raise ValueError("Opening scores are locked after World Cup finals start.")
        if row["status"] != "saved" and round_number != event["currentRoundNumber"]:
            raise ValueError("Enter World Cup scores in round order.")
    if row.get("generationPending"):
        raise ValueError("Select this round to generate its matchups before entering results.")
    if next_event.get("playoff") and int(round_number) != int(next_event.get("currentRoundNumber") or 1):
        raise ValueError("Only the current playoff round can be scored.")
    if str(row.get("status")) not in {"active", "preview", "saved"}:
        raise ValueError("Only an active or saved round can be scored.")
    if str(row.get("status")) == "saved" and next_event.get("generatorKind") == "ladder" and int(round_number) != int(next_event.get("currentRoundNumber") or 1):
        raise ValueError("Ladder scores cannot be changed after the next round has been generated.")
    if next_event.get("status") == "completed" and str(row.get("status")) != "saved":
        raise ValueError("Only saved scores can be corrected in a completed session.")
    by_id = {str(match.get("id")): match for match in _round_matches(row)}
    score_by_id = {}
    for score in scores or []:
        match_id = str(score.get("match_id"))
        if match_id in score_by_id:
            raise ValueError("Duplicate match IDs are not allowed in a score submission.")
        if match_id not in by_id:
            raise ValueError("Unknown match ID in this round's score submission.")
        score_by_id[match_id] = score
    required_winners = {
        str(source)
        for future in next_event.get("rounds") or []
        for match in _round_matches(future)
        for source in match.get("sourceMatchIds") or []
    }
    for match_id, match in by_id.items():
        score = score_by_id.get(match_id)
        if not score:
            raise ValueError("Submit every match in the round. Leave both scores blank for a game not played.")
        a = score.get("score_a")
        b = score.get("score_b")
        blank_a, blank_b = a in (None, ""), b in (None, "")
        if blank_a != blank_b:
            raise ValueError("Enter both scores, or leave both blank for a game not played.")
        if blank_a:
            if is_world_cup(event):
                raise ValueError("World Cup requires a score for every game.")
            if is_moneyball(next_event):
                raise ValueError("Moneyball requires scores for the complete fixed rotation; games cannot be marked not played.")
            if match_id in required_winners:
                raise ValueError("Save a winning score for every semifinal before starting the final.")
            match.update(scoreA=None, scoreB=None, status="not_played")
            continue
        if is_moneyball(next_event):
            validate_score(a, b, (next_event.get("moneyball") or {}).get("targetScore", 11))
        if type(a) is not int or type(b) is not int:
            raise ValueError("Scores must be whole numbers between 0 and 99.")
        a = int(a)
        b = int(b)
        if a < 0 or b < 0 or a > 99 or b > 99:
            raise ValueError("Scores must be between 0 and 99.")
        if a == b:
            raise ValueError("Matches cannot end in a tie.")
        if is_world_cup(event) and (match.get("scoreA"), match.get("scoreB")) != (a, b):
            match["scoreVersion"] = match.get("scoreVersion", 0) + 1
        match["scoreA"] = a
        match["scoreB"] = b
        match["status"] = "scored"
    # Because _round_matches returns copies for courts, update originals by id.
    originals = {}
    for match in row.get("matches") or []:
        originals[str(match.get("id"))] = match
    for court in row.get("courts") or []:
        for match in court.get("matches") or []:
            originals[str(match.get("id"))] = match
    for match_id, updated in by_id.items():
        originals[match_id].update(updated)
    row["status"] = "saved"
    row["savedAt"] = _now_iso()
    row["skippedAt"] = None
    row["skipReason"] = ""
    if is_world_cup(event) and event["status"] == "completed":
        require_finished_finals(next_event)
    return next_event


def mark_generator_round_played(event: dict[str, Any], *, round_number: int) -> dict[str, Any]:
    next_event = copy.deepcopy(event)
    if str(next_event.get("generatorKind") or "") != "round_robin":
        raise ValueError("Round Played is available only for Round-Robin Generator sessions.")
    if normalize_scoring_mode(next_event.get("scoringMode")) != "unscored":
        raise ValueError("Scored Round-Robins must save scores or skip the round.")
    row = _get_round(next_event, round_number)
    if row.get("generationPending"):
        raise ValueError("Select this round to generate its matchups before marking it played.")
    round_status = str(row.get("status"))
    if round_status == "played":
        return next_event
    if event.get("roundRobinHubId") and int(round_number) != int(event.get("currentRoundNumber") or 1):
        raise ValueError("Finish earlier rounds before marking this hub round played.")
    if round_status not in {"active", "preview"}:
        raise ValueError("Only an active round can be marked played.")
    if _round_has_any_scores(row):
        raise ValueError("Clear entered scores before marking this round played.")
    row["status"] = "played"
    row["playedAt"] = _now_iso()
    row["savedAt"] = None
    row["skippedAt"] = None
    for match in row.get("matches") or []:
        if match.get("status") != "not_played":
            match["status"] = "played"
    for court in row.get("courts") or []:
        for match in court.get("matches") or []:
            if match.get("status") != "not_played":
                match["status"] = "played"
    return next_event


def skip_generator_round(event: dict[str, Any], *, round_number: int, reason: str = "") -> dict[str, Any]:
    if is_world_cup(event):
        raise ValueError("World Cup uses a fixed roster and complete rotations. Play the rounds in order.")
    next_event = copy.deepcopy(event)
    if is_moneyball(next_event):
        raise ValueError("Moneyball requires the complete fixed rotation. Choose another scheduled round instead of skipping.")
    row = _get_round(next_event, round_number)
    if row.get("stage") == "playoff":
        raise ValueError("Playoff games need a winning score and cannot be skipped.")
    if next_event.get("playoff"):
        raise ValueError("Round-robin results are fixed once the playoff starts.")
    correcting_saved = row.get("status") == "saved" and next_event.get("generatorKind") == "round_robin"
    if event.get("roundRobinHubId") and int(round_number) != int(event.get("currentRoundNumber") or 1) and not correcting_saved:
        raise ValueError("Only the current unfinished round can be skipped in the hub.")
    if str(row.get("status")) not in {"active", "preview"} and not correcting_saved:
        raise ValueError("Only an active round or a saved round robin can be skipped.")
    if correcting_saved and not _clean_name(reason):
        raise ValueError("Enter a reason before clearing saved round results.")
    assigned = set(map(str, event.get("hubAssignedMatchIds") or []))
    if any(str(match.get("id")) in assigned for match in _round_matches(row)):
        raise ValueError("Release this round's court assignments before skipping it.")
    if _round_has_any_scores(row) and not correcting_saved:
        raise ValueError("Clear entered scores before skipping this round.")
    if correcting_saved:
        for match in row.get("matches") or []:
            match.update(scoreA=None, scoreB=None, status="not_played")
        for court in row.get("courts") or []:
            for match in court.get("matches") or []:
                match.update(scoreA=None, scoreB=None, status="not_played")
    row["status"] = "skipped"
    row["skippedAt"] = _now_iso()
    row["savedAt"] = None
    row["skipReason"] = _clean_name(reason)
    return next_event


def reopen_generator_round(event: dict[str, Any], *, round_number: int) -> dict[str, Any]:
    """Unlock a skipped round without changing games already sent onto court."""
    if is_world_cup(event):
        raise ValueError("World Cup uses a fixed roster and complete rotations. Play the rounds in order.")
    next_event = copy.deepcopy(event)
    if event.get("roundRobinHubId") and int(round_number) != int(event.get("currentRoundNumber") or 1):
        raise ValueError("An earlier or future round cannot be reopened in the hub.")
    if next_event.get("playoff"):
        raise ValueError("Round-robin results are fixed once the playoff starts.")
    if str(next_event.get("generatorKind") or "") != "round_robin":
        raise ValueError("Reopening skipped rounds is available only for Round-Robin Generator sessions.")
    if str(next_event.get("status")) not in {"active", "completed"}:
        raise ValueError("Only a started Round-Robin can reopen a skipped round.")
    row = _get_round(next_event, round_number)
    if str(row.get("status")) != "skipped":
        raise ValueError("Only a skipped round can be reopened.")
    if row.get("generationPending"):
        next_event["status"] = "active"
        row["status"] = "preview"
        _regenerate_round_robin_from(next_event, round_number, focus_round=round_number)
        row = _get_round(next_event, round_number)
    row["status"] = "active"
    row["skippedAt"] = None
    row["skipReason"] = ""
    for match in row.get("matches") or []:
        if match.get("status") == "not_played":
            match["status"] = "scheduled"
            for key in ("hubCompletedAt", "hubStartedAt", "courtLabel", "reservedCourtLabel"):
                match.pop(key, None)
    next_event["status"] = "active"
    next_event["completedAt"] = None
    # Keep currentRoundNumber and every original match intact. An earlier
    # round can be scored while the newest round remains available.
    return next_event


def complete_generator_event(event: dict[str, Any]) -> dict[str, Any]:
    """Finish explicitly, leaving any unplayed future schedule recoverable."""
    next_event = copy.deepcopy(event)
    if (event.get("roundRobinHubId")
            and _get_round(event, int(event.get("currentRoundNumber") or 1)).get("status") not in {"saved", "played", "skipped"}
            and hub_auto_advance_boundary(event) is None):
        raise ValueError("Resolve the current round in the hub before finishing this round robin.")
    if is_world_cup(next_event):
        require_finished_finals(next_event)
    if is_moneyball(next_event) and not all_games_saved(next_event):
        raise ValueError("Save all scheduled Moneyball games before finishing and awarding the pool.")
    if next_event.get("playoff") and any(
        r.get("stage") == "playoff" and r.get("status") != "saved"
        for r in next_event.get("rounds", [])
    ):
        raise ValueError("Save every playoff game before completing the session.")
    if str(next_event.get("status")) not in {"active", "completed"}:
        raise ValueError("Only a started session can be completed.")
    current = int(next_event.get("currentRoundNumber") or 1)
    row = _get_round(next_event, current)
    if any(
        int(other.get("number") or 0) != current and str(other.get("status")) == "active"
        for other in next_event.get("rounds") or []
    ):
        raise ValueError("Save scores, mark played, or skip every open round before completing the session.")
    if str(row.get("status")) == "active" and str(next_event.get("generatorKind")) == "round_robin":
        if _round_has_any_scores(row):
            raise ValueError("Save or clear entered scores before completing the session.")
        next_event = skip_generator_round(
            next_event,
            round_number=current,
            reason="Session finished before this round was played.",
        )
    elif str(row.get("status")) not in {"saved", "played", "skipped"}:
        raise ValueError("Save scores, mark played, or skip the current round before completing the session.")
    next_event["status"] = "completed"
    next_event["completedAt"] = next_event.get("completedAt") or _now_iso()
    next_event.pop("hubAutoAdvancedFromRound", None)
    return next_event


def _round_standings(event: dict[str, Any], round_row: dict[str, Any], participant_ids: list[str]) -> list[dict[str, Any]]:
    participants = _participant_map(event)
    stats = {
        pid: {
            "participantId": pid,
            "name": str(participants.get(pid, {}).get("name") or pid),
            "wins": 0,
            "losses": 0,
            "pointsFor": 0,
            "pointsAgainst": 0,
            "differential": 0,
            "matches": 0,
        }
        for pid in participant_ids
    }
    if str(round_row.get("status")) == "skipped":
        return list(stats.values())
    for match in _round_matches(round_row):
        if match.get("status") in {"not_played", "skipped", "cancelled", "canceled"} or match.get("scoreA") is None or match.get("scoreB") is None:
            continue
        a = int(match["scoreA"]); b = int(match["scoreB"])
        side_a = [str(x) for x in match.get("sideA") or match.get("teamA") or []]
        side_b = [str(x) for x in match.get("sideB") or match.get("teamB") or []]
        for pid in side_a:
            row = stats.get(pid)
            if not row: continue
            row["matches"] += 1; row["pointsFor"] += a; row["pointsAgainst"] += b; row["differential"] += a-b
            row["wins" if a>b else "losses"] += 1
        for pid in side_b:
            row = stats.get(pid)
            if not row: continue
            row["matches"] += 1; row["pointsFor"] += b; row["pointsAgainst"] += a; row["differential"] += b-a
            row["wins" if b>a else "losses"] += 1
    rows = list(stats.values())
    rows.sort(key=lambda row: (-row["wins"], -row["differential"], -row["pointsFor"], row["name"].lower()))
    for idx,row in enumerate(rows,1): row["rank"]=idx
    return rows


def generator_event_standings(event: dict[str, Any]) -> list[dict[str, Any]]:
    """Return complete saved-round standings using the event's selected primary sort.

    Every participant remains visible, including players who joined late, withdrew,
    substituted, or have not yet completed a game. Skipped and unsaved rounds do
    not affect the table.
    """
    if normalize_scoring_mode(event.get("scoringMode")) == "unscored":
        return []
    if is_moneyball(event):
        return moneyball_standings(event)
    if event.get("playoff"):
        return copy.deepcopy(event["playoff"]["seedStandings"])
    if is_world_cup(event):
        return world_cup_standings(world_cup_view(event))
    return _rank_standings(event, scored_player_totals(event))


def scored_player_totals(event: dict[str, Any]) -> dict[str, dict[str, Any]]:
    participants = _participant_map(event)
    stats: dict[str, dict[str, Any]] = {}
    for participant in event.get("participants") or []:
        pid = str(participant.get("id") or "")
        if not pid:
            continue
        stats[pid] = {
            "participantId": pid,
            "name": str(participant.get("name") or pid),
            "matches": 0,
            "wins": 0,
            "losses": 0,
            "pointsFor": 0,
            "pointsAgainst": 0,
            "differential": 0,
            "rosterOrder": int(participant.get("roster_order") or 9999),
        }

    for round_row in event.get("rounds") or []:
        if str(round_row.get("status") or "") != "saved":
            continue
        for match in _round_matches(round_row):
            if match.get("status") in {"not_played", "skipped", "cancelled", "canceled"} or match.get("scoreA") is None or match.get("scoreB") is None:
                continue
            score_a = int(match.get("scoreA") or 0)
            score_b = int(match.get("scoreB") or 0)
            side_a = [str(value) for value in match.get("sideA") or match.get("teamA") or []]
            side_b = [str(value) for value in match.get("sideB") or match.get("teamB") or []]
            for pid, points_for, points_against in [
                *((pid, score_a, score_b) for pid in side_a),
                *((pid, score_b, score_a) for pid in side_b),
            ]:
                row = stats.get(pid)
                if row is None:
                    participant = participants.get(pid, {})
                    row = {
                        "participantId": pid,
                        "name": str(participant.get("name") or pid),
                        "matches": 0,
                        "wins": 0,
                        "losses": 0,
                        "pointsFor": 0,
                        "pointsAgainst": 0,
                        "differential": 0,
                        "rosterOrder": int(participant.get("roster_order") or 9999),
                    }
                    stats[pid] = row
                row["matches"] += 1
                row["pointsFor"] += points_for
                row["pointsAgainst"] += points_against
                row["differential"] += points_for - points_against
                row["wins" if points_for > points_against else "losses"] += 1

    return stats


def _rank_standings(event: dict[str, Any], stats: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    mode = normalize_standings_sort(event.get("standingsSort"))

    def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
        common_tail = (
            int(row.get("losses") or 0),
            int(row.get("rosterOrder") or 9999),
            str(row.get("name") or "").casefold(),
            str(row.get("participantId") or ""),
        )
        if mode == "points":
            return (
                -int(row.get("pointsFor") or 0),
                -int(row.get("wins") or 0),
                -int(row.get("differential") or 0),
                *common_tail,
            )
        if mode == "differential":
            return (
                -int(row.get("differential") or 0),
                -int(row.get("wins") or 0),
                -int(row.get("pointsFor") or 0),
                *common_tail,
            )
        return (
            -int(row.get("wins") or 0),
            -int(row.get("differential") or 0),
            -int(row.get("pointsFor") or 0),
            *common_tail,
        )

    rows = sorted(stats.values(), key=sort_key)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
        row["standingsSort"] = mode
    return rows


def _ladder_next_order(event: dict[str, Any], round_row: dict[str, Any], next_round: int) -> list[str]:
    active_next = active_participant_ids(event, next_round)
    active_set = set(active_next)
    if str(round_row.get("status")) == "skipped":
        prior = [
            pid
            for court in round_row.get("courts") or []
            for pid in court.get("participantIds") or []
            if str(pid) in active_set
        ]
        return [*prior, *[pid for pid in active_next if pid not in set(prior)]]
    courts = sorted(round_row.get("courts") or [], key=lambda court: int(court.get("courtNumber") or 0))
    ranked_groups = []
    for court in courts:
        ids = [str(pid) for pid in court.get("participantIds") or [] if str(pid) in active_set]
        ranked_groups.append(_round_standings(event, round_row, ids))
    # One up / one down. Start with ranked court order.
    groups = [[str(row["participantId"]) for row in group] for group in ranked_groups]
    for idx in range(len(groups)-1):
        if not groups[idx] or not groups[idx+1]:
            continue
        down = groups[idx][-1]
        up = groups[idx+1][0]
        groups[idx][-1] = up
        groups[idx+1][0] = down
    flattened = [pid for group in groups for pid in group if pid in active_set]
    flattened.extend(pid for pid in active_next if pid not in set(flattened))
    return flattened

def _fixed_schedule_count(event: dict[str, Any]) -> int:
    if "fixedScheduleRoundCount" in event:
        return int(event.get("fixedScheduleRoundCount") or 0)
    # Older sessions may use the exact templates too. Only adopt a legacy
    # schedule when all stored assignments match; never rewrite its history.
    if event.get("rosterRevisions") or event.get("playFormat") != "doubles":
        return 0
    template = perfect_doubles_schedule(active_participant_ids(event, 1))
    if not template or 0 < int(event.get("courtCount") or 0) < len(template[0]):
        return 0
    rows = event.get("rounds") or []
    count = min(len(template), len(rows))
    for row, games in zip(rows[:count], template[:count]):
        actual = [(m.get("sideA"), m.get("sideB")) for m in _round_matches(row)]
        if actual != games:
            return 0
    return count


def _has_live_roster_change(event: dict[str, Any]) -> bool:
    return any(int(revision.get("effectiveRound") or 1) > 1 or revision.get("action") == "seat_arrivals"
               for revision in event.get("rosterRevisions") or [])


def _playable_live_rotation(event: dict[str, Any], rows: list[dict[str, Any]]) -> bool:
    """An exact set of partnerships still needs full courts and rotating byes."""
    if not _has_live_roster_change(event):
        return True
    history = _blank_history(event)
    for row in rows:
        if row.get("status") == "skipped":
            continue
        if row.get("status") == "preview" and not _round_has_any_scores(row):
            ids = active_participant_ids(event, int(row["number"]))
            courts = min(len(ids) // 4, int(event.get("courtCount") or len(ids) // 4))
            if len(_round_matches(row)) != courts:
                return False
            byes = set(row.get("byeParticipantIds") or [])
            playing = set(ids) - byes
            if not byes.issubset(ids) or len(playing) != courts * 4:
                return False
            if byes and playing:
                counts = _rotation_bye_counts(ids, history)
                priority = {pid: (pid in history["last_byes"], counts[pid]) for pid in ids}
                if max(priority[p] for p in byes) > min(priority[p] for p in playing):
                    return False
        _update_history_for_generated_round(history, row, "doubles")
    return True


def _recheck_stored_live_rotation(event: dict[str, Any]) -> None:
    if (event.get("perfectRotation") and not event.get("adaptiveFromRound") and _has_live_roster_change(event)
            and not event.get("roundRobinHubId") and not is_moneyball(event) and not event.get("playoff")
            and event.get("generatorKind") == "round_robin" and event.get("playFormat") == "doubles"):
        count = _fixed_schedule_count(event)
        fixed_rows = [row for row in event["rounds"] if int(row["number"]) <= count]
        if not _playable_live_rotation(event, fixed_rows):
            event.update(perfectRotation=False, adaptiveFromRound=1)


def _recover_perfect_rotation(event: dict[str, Any]) -> bool:
    """Recover an exact completion without changing any committed game.

    Round positions are preserved for started, scored and skipped games.
    Only unstarted games are replanned. Late arrivals need not have attended
    prior rounds; those absences do not become assigned byes.
    """
    if event.get("roundRobinHubId"):
        # A hub rolls one round at a time after roster changes. Reconstructing an
        # exact full rotation can strand late arrivals on repeated future byes.
        event["perfectRotation"] = False
        return False
    if event.get("generatorKind") != "round_robin" or event.get("playFormat") != "doubles" or event.get("playoff"):
        return False
    current = int(event.get("currentRoundNumber") or 1)
    ids = active_participant_ids(event, _effective_roster_round(event))
    template = perfect_doubles_schedule(ids)
    if not template:
        event["perfectRotation"] = False
        return False
    rows = event.get("rounds") or []
    protected = {int(row["number"]): row for row in rows
                 if row.get("status") in {"active", "saved", "played", "skipped"} or _round_has_any_scores(row)}
    fixed_games = [(m.get("sideA") or m.get("teamA") or [], m.get("sideB") or m.get("teamB") or [])
                   for row in protected.values() for m in _round_matches(row)]
    if any(set(active_participant_ids(event, int(row["number"]))) != set(ids)
           for row in rows if int(row["number"]) not in protected):
        event["perfectRotation"] = False
        return False
    courts = min(len(ids) // 4, int(event.get("courtCount") or len(ids) // 4))
    if _has_live_roster_change(event):
        # Each player needs n-1 games in an exact rotation. After a late
        # arrival there may be too few full rounds left to fit their games.
        remaining = sum(len(round_games) for round_games in template) - len(fixed_games)
        full_rounds, remainder = divmod(remaining, courts)
        appearances = Counter(pid for game in fixed_games for side in game for pid in side)
        if remainder or any(len(ids) - 1 - appearances[pid] > full_rounds for pid in ids):
            event["perfectRotation"] = False
            return False
    # Retain a valid existing rotation, including an out-of-order start.
    count = _fixed_schedule_count(event)
    fixed_rows = [row for row in rows if int(row["number"]) <= count]
    planned = [(m.get("sideA") or m.get("teamA") or [], m.get("sideB") or m.get("teamB") or [])
               for row in fixed_rows for m in _round_matches(row)]
    if (all(number <= count for number in protected) and is_perfect_rotation(ids, planned)
            and _playable_live_rotation(event, fixed_rows)):
        event.update(perfectRotation=True, adaptiveFromRound=None)
        return True
    games = find_perfect_completion(ids, fixed_games)
    if games is None:
        event["perfectRotation"] = False
        return False
    fixed_keys = {game_key(game) for game in fixed_games}
    pool = [game for game in games if game_key(game) not in fixed_keys]
    last_protected = max(protected, default=0)
    free_before_last = sum(number not in protected for number in range(1, last_protected + 1))
    if len(pool) < free_before_last:
        event["perfectRotation"] = False
        return False
    history = _blank_history(event)
    for row in protected.values():
        if row.get("status") != "skipped":
            _update_history_for_generated_round(history, row, "doubles")
    generated = []
    game_order = {game_key(game): index for index, game in enumerate(games)}
    normal_courts = len(ids) // 4
    cycle = len(games) // normal_courts
    anchor = next(iter(protected)) if len(protected) == 1 else 1 if not protected else 0
    full_opening = anchor and anchor <= cycle and (not fixed_games or len(fixed_games) == normal_courts) and courts >= normal_courts
    number = 1
    while pool or number <= last_protected:
        if number in protected:
            generated.append(copy.deepcopy(protected[number]))
            number += 1
            continue
        if full_opening:
            offset = ((number - anchor) % cycle) * normal_courts
            chosen = games[offset:offset + normal_courts]
            playing = {p for game in chosen for side in game for p in side}
        else:
            reserve = sum(n not in protected for n in range(number + 1, last_protected + 1))
            limit = min(courts, len(pool) - reserve)
            # Exact coverage is already secured by the game set. Prefer players
            # with more byes, then fewer games, when arranging its remaining games.
            ordered = sorted(pool, key=lambda game: (
                -sum(history["byes"].get(p, 0) for side in game for p in side),
                sum(history["games"].get(p, 0) for side in game for p in side),
                game_order[game_key(game)],
            ))
            choices = []
            for first in ordered[:64]:
                selection, used = [first], {p for side in first for p in side}
                for game in ordered:
                    participants = {p for side in game for p in side}
                    if not participants & used and len(selection) < limit:
                        selection.append(game)
                        used.update(participants)
                choices.append(((-len(selection), -sum(history["byes"].get(p, 0) for p in used),
                                 sum(history["games"].get(p, 0) for p in used), tuple(game_order[game_key(g)] for g in selection)), selection, used))
                if len(used) == len(ids):
                    break
            _rank, chosen, playing = min(choices, key=lambda choice: choice[0])
        if not chosen:
            event["perfectRotation"] = False
            return False
        pool = [game for game in pool if game not in chosen]
        row = {"number": number, "status": "preview", "matches": [
            {"id": f"r{number}-c{court}", "round": number, "court": court, "playFormat": "doubles",
             "sideA": list(a), "sideB": list(b), "teamA": list(a), "teamB": list(b),
             "scoreA": None, "scoreB": None, "status": "scheduled"}
            for court, (a, b) in enumerate(chosen, 1)],
            "byeParticipantIds": [p for p in ids if p not in playing], "warnings": [],
            "formatCounts": {"doubles": len(chosen), "singles": 0}, "savedAt": None, "skippedAt": None}
        if event.get("status") == "active" and number == current:
            row["status"] = "active"
        generated.append(row)
        _update_history_for_generated_round(history, row, "doubles")
        number += 1
    # Never label a heuristic or partial schedule perfect.
    result_games = [(m["sideA"], m["sideB"]) for row in generated for m in _round_matches(row)]
    if not is_perfect_rotation(ids, result_games) or not _playable_live_rotation(event, generated):
        event["perfectRotation"] = False
        return False
    overrides = event.setdefault("rosterByRound", {})
    event["rosterByRound"] = {str(row["number"]): overrides.get(str(row["number"]), ids) if int(row["number"]) in protected else list(ids)
                            for row in generated}
    event.update(rounds=generated, totalRounds=len(generated), fixedScheduleRoundCount=len(generated),
                 perfectRotation=True, adaptiveFromRound=None)
    return True


def select_generator_round(event: dict[str, Any], *, round_number: int) -> dict[str, Any]:
    """Choose a scheduled game without treating an unplayed round as skipped."""
    if is_world_cup(event):
        raise ValueError("World Cup uses a fixed roster and complete rotations. Play the rounds in order.")
    next_event = copy.deepcopy(event)
    if event.get("roundRobinHubId") and int(round_number) != int(event.get("currentRoundNumber") or 1):
        raise ValueError("Hub groups play rounds in order. Finish the current round and choose Next round.")
    if is_moneyball(next_event) and next_event.get("status") == "completed":
        raise ValueError("This Moneyball event is complete. Saved scores can still be corrected before submission.")
    if next_event.get("generatorKind") != "round_robin" or next_event.get("playoff"):
        raise ValueError("Choose scheduled rounds only in a Round-Robin before playoffs.")
    if next_event.get("status") not in {"active", "completed"}:
        raise ValueError("Start the session before choosing a round.")
    selected = _get_round(next_event, round_number)
    if selected.get("status") not in {"preview", "active", "skipped"}:
        raise ValueError("This round already has results. View or edit its saved scores instead.")
    _recheck_stored_live_rotation(next_event)
    for row in next_event.get("rounds") or []:
        if row is selected:
            continue
        if row.get("status") == "active":
            if _round_has_any_scores(row):
                raise ValueError("Save or clear entered scores before choosing another round.")
            row["status"] = "preview"
    fixed_count = _fixed_schedule_count(next_event)
    if fixed_count and round_number > fixed_count and not next_event.get("adaptiveFromRound"):
        next_event["adaptiveFromRound"] = fixed_count + 1
    if next_event.get("adaptiveFromRound") and round_number >= int(next_event["adaptiveFromRound"]) and selected.get("status") in {"preview", "skipped"}:
        selected["status"] = "preview"
        # The chosen round owns the active cursor while replanning. Otherwise
        # a backwards selection can reactivate the old round as a placeholder.
        next_event.update(currentRoundNumber=int(round_number), status="active", completedAt=None)
        _regenerate_round_robin_from(next_event, round_number, focus_round=round_number)
        selected = _get_round(next_event, round_number)
    selected.update(status="active", skippedAt=None, skipReason="")
    next_event.update(currentRoundNumber=int(round_number), status="active", completedAt=None)
    return next_event


def advance_generator_event(
    event: dict[str, Any], *, world_cup: dict[str, Any] | None = None, allow_manual_finals: bool = False,
) -> dict[str, Any]:
    next_event = copy.deepcopy(event)
    current = int(next_event.get("currentRoundNumber") or 1)
    if event.get("roundRobinHubId") and any(
        int(r["number"]) < current and r.get("status") not in {"saved", "played", "skipped"}
        for r in event.get("rounds") or []
    ):
        raise ValueError("Finish earlier rounds before advancing this hub group.")
    row = _get_round(next_event, current)
    if str(row.get("status")) not in {"saved", "played", "skipped"}:
        raise ValueError("Save or skip the current round before continuing. Unscored Round-Robins may mark it played.")
    if is_world_cup(next_event):
        return advance_world_cup(next_event, world_cup, allow_manual=allow_manual_finals)
    if world_cup is not None:
        raise ValueError("This session is not a World Cup.")
    finish_after = next_event.get("hubFinishAfterRound")
    if next_event.get("roundRobinHubId") and finish_after is not None and current >= int(finish_after):
        return complete_generator_event(next_event)
    total = int(next_event.get("totalRounds") or 1)
    kind = str(next_event.get("generatorKind") or "round_robin")
    if (kind == "ladder" or next_event.get("playoff")) and current >= total:
        next_event["status"] = "completed"
        next_event["completedAt"] = _now_iso()
        return next_event
    if is_moneyball(next_event):
        if next_event.get("status") == "completed":
            raise ValueError("This Moneyball event is complete. Start a new event to play again.")
        pending = sorted(r["number"] for r in next_event["rounds"] if r.get("status") != "saved")
        if not pending:
            return complete_generator_event(next_event)
        next_number = next((n for n in pending if n > current), pending[0])
        next_round = _get_round(next_event, next_number)
        next_round["status"] = "active"
        next_event["currentRoundNumber"] = next_number
        return next_event
    next_number = current + 1
    if next_event.get("roundRobinHubId") and next_event.get("hubRollingEnabled"):
        # The hub may already have dispatched later games. Move the result
        # cursor without regenerating any of those planned or started rounds.
        next_event = prepare_hub_round(next_event, next_number)
        next_round = _get_round(next_event, next_number)
        if next_round.get("status") == "preview":
            next_round["status"] = "active"
        next_event["currentRoundNumber"] = next_number
        return next_event
    _recheck_stored_live_rotation(next_event)
    if kind == "round_robin" and next_event.get("rosterRevisions") and not next_event.get("perfectRotation") and not next_event.get("playoff"):
        if _recover_perfect_rotation(next_event):
            total = int(next_event["totalRounds"])
    fixed_count = _fixed_schedule_count(next_event)
    fixed = kind == "round_robin" and not next_event.get("playoff") and not next_event.get("adaptiveFromRound") and 0 < current <= fixed_count
    if fixed:
        pending = sorted(int(r["number"]) for r in next_event["rounds"]
                         if int(r["number"]) <= fixed_count and r.get("status") in {"preview", "active"})
        next_number = next((n for n in pending if n > current), pending[0] if pending else fixed_count + 1)
    if next_event.get("playoff"):
        from jupr_app.domain.generator_playoffs import populate_playoff_final
        next_round = _get_round(next_event, next_number)
        populate_playoff_final(next_event, next_round)
    elif kind == "ladder":
        order = _ladder_next_order(next_event, row, next_number)
        next_round = _create_ladder_round(next_event, next_number, order)
        next_event.setdefault("rounds", []).append(next_round)
    else:
        # totalRounds is the generated schedule length, not a session limit.
        # Append one round when needed so open-ended play stays incremental.
        next_event["totalRounds"] = max(total, next_number)
        next_event["status"] = "active"
        next_event["completedAt"] = None
        if not fixed or next_number > fixed_count:
            if fixed:
                next_event["adaptiveFromRound"] = next_number
            _regenerate_round_robin_from(next_event, next_number, focus_round=next_number)
        next_round = _get_round(next_event, next_number)
    if str(next_round.get("status")) == "preview":
        next_round["status"] = "active"
    next_event["currentRoundNumber"] = next_number
    return next_event

def _next_participant_id(event: dict[str, Any]) -> str:
    used = {str(row.get("id")) for row in event.get("participants") or []}
    counter = 1
    while f"p-new-{counter}" in used:
        counter += 1
    return f"p-new-{counter}"

def _effective_roster_round(event: dict[str, Any]) -> int:
    if str(event.get("status")) == "preview":
        return 1
    # Displaying an active round sends players onto court. Missing scores do
    # not mean those games have not started (including unscored sessions).
    return int(event.get("currentRoundNumber") or 1) + 1


def _seat_generator_arrivals(
    event: dict[str, Any], participant_ids: list[str], court_number: int | None
) -> None:
    current = int(event.get("currentRoundNumber") or 1)
    play_format = normalize_play_format(event.get("playFormat"))
    if event.get("generatorKind") != "round_robin" or play_format not in {"singles", "doubles"}:
        raise ValueError("A late-arrival game requires a singles or doubles Round-Robin.")
    row = _get_round(event, current)
    if event.get("status") != "active" or row.get("status") != "active":
        raise ValueError("A late-arrival game can only be added to the active round before it is finished.")
    required = 2 if play_format == "singles" else 4
    ids = [str(pid) for pid in participant_ids]
    if len(ids) != required or len(set(ids)) != required:
        raise ValueError(f"Choose exactly {required} different available players.")
    participants = _participant_map(event)
    existing = _round_matches(row)
    on_court = {
        str(pid)
        for match in existing
        for pid in (match.get("sideA") or match.get("teamA") or [])
        + (match.get("sideB") or match.get("teamB") or [])
    }
    byes = set(row.get("byeParticipantIds") or [])
    active = set(active_participant_ids(event, current))
    arrivals = set()
    for pid in ids:
        player = participants.get(pid)
        waiting = bool(player and int(player.get("active_from_round") or 1) == current + 1
                       and not player.get("substitutes_for")
                       and _participant_active_in_round(player, current + 1))
        if not player or pid in on_court or not (waiting or (pid in byes and pid in active)):
            raise ValueError("Choose only waiting late arrivals or players on a bye in this round.")
        if waiting:
            arrivals.add(pid)
    if not arrivals:
        raise ValueError("Choose at least one waiting late arrival for this game.")
    court = int(court_number or 0)
    if court < 1 or court > 20:
        raise ValueError("Choose an available court between 1 and 20.")
    if any(int(match.get("court") or 0) == court for match in existing):
        raise ValueError("That court already has a game. Choose a spare court.")
    generate = _singles_round if play_format == "singles" else _doubles_round
    matches, _byes, _warnings = generate(
        active_ids=ids,
        court_count=1,
        history=history_before_round(event, current),
        roster_pos={pid: int(participants[pid].get("roster_order") or 0) for pid in ids},
        round_number=current,
        court_offset=court - 1,
    )
    # Append only: IDs, teams, court assignments and scores of every existing
    # game remain untouched. A selected bye player is now playing instead.
    row.setdefault("matches", []).extend(matches)
    row["byeParticipantIds"] = [pid for pid in row.get("byeParticipantIds") or [] if pid not in ids]
    row["formatCounts"] = {
        fmt: sum(generator_match_play_format(match, play_format) == fmt for match in row["matches"])
        for fmt in ("singles", "doubles")
    }
    for pid in arrivals:
        participants[pid]["active_from_round"] = current
    overrides = event.get("rosterByRound") or {}
    if str(current) in overrides:
        overrides[str(current)] = list(dict.fromkeys([*overrides[str(current)], *ids]))
    if int(event.get("courtCount") or 0) > 0:
        event["courtCount"] = max(int(event["courtCount"]), court)
    event.setdefault("rosterRevisions", []).append({
        "action": "seat_arrivals", "effectiveRound": current,
        "participantIds": ids, "court": court, "at": _now_iso(),
    })
    event["adaptiveFromRound"] = min(int(event.get("adaptiveFromRound") or current + 1), current + 1)
    if event.get("roundRobinHubId"):
        from jupr_app.domain.round_robin_hub import repair_hub_roster_plan
        for match in matches:
            match["hubPlanLocked"] = True
        repaired = repair_hub_roster_plan(event, from_round=current + 1)
        event.clear()
        event.update(repaired)
        return
    if not _recover_perfect_rotation(event):
        _regenerate_round_robin_from(event, current + 1)

def _round_planning_key(event: dict[str, Any], number: int, history: dict[str, Any]) -> str:
    """Reuse a prepared round only while every scheduling input still matches."""
    inputs = {
        "version": 2, "round": number,
        "next_active": active_participant_ids(event, number + 1),
        "next_committed": [r for r in event.get("rounds") or [] if int(r.get("number") or 0) == number + 1
                           and (r.get("status") in {"saved", "played", "active", "skipped"} or _round_has_any_scores(r))],
        "active": active_participant_ids(event, number),
        "roster": [(str(p["id"]), int(p.get("roster_order") or 0)) for p in event.get("participants") or []],
        "settings": {key: event.get(key) for key in (
            "playFormat", "courtCount", "doublesCourtCount", "singlesCourtCount", "mixedScheduleSeed", "adaptiveFromRound",
        )},
        # Candidate searches can insert zero entries into defaultdicts. Their
        # presence must not invalidate otherwise identical actual-play history.
        "history": {key: {pid: count for pid, count in counts.items() if count} for key, counts in history.items()},
    }
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()


def _regenerate_round_robin_from(
    event: dict[str, Any], start_round: int, *, focus_round: int | None = None,
) -> None:
    """Replan the immediate adaptive window, retaining navigable deferred rounds.

    Fixed previews are generated in full. Once an active standalone session is
    adaptive, speculative distant rounds must not delay a roster edit or save.
    They are generated when selected, using only actual play and this window.
    Hub planning continues to be owned by the hub's court/queue scheduler.
    """
    incremental = (
        event.get("status") in {"active", "completed"} and not event.get("roundRobinHubId")
        and bool(event.get("adaptiveFromRound")) and not event.get("playoff")
        and not is_moneyball(event)
    )
    focus = int(focus_round or event.get("currentRoundNumber") or 1)
    existing = {int(row.get("number") or 0): row for row in event.get("rounds") or []}
    preserved = [
        copy.deepcopy(row)
        for row in event.get("rounds") or []
        if int(row.get("number") or 0) < int(start_round)
    ]
    history = _blank_history(event)
    # Games played out of numeric order still count when choosing new matchups.
    accounted = set()
    for row in event.get("rounds") or []:
        if str(row.get("status")) not in {"saved", "played", "active"}:
            continue
        accounted.add(int(row["number"]))
        _update_history_for_generated_round(history, row, str(event.get("playFormat") or "doubles"))
    generated = []
    total = int(event.get("totalRounds") or 1)
    if incremental:
        # The requested preview count is not a hard limit on live play.
        total = max(total, focus + 1)
        event["totalRounds"] = total
    if event.get("roundRobinHubId"):
        current = int(event.get("currentRoundNumber") or 1)
        current_row = next((r for r in event.get("rounds") or [] if int(r["number"]) == current), {})
        if event.get("hubRollingEnabled"):
            # A rolling hub owns changes to each waiting remainder. Its metadata
            # roster edits must never truncate already prepared later rounds.
            total = max(total, max(existing, default=current))
        else:
            # Legacy hubs build only the current round or one next round.
            total = min(total, current + int(current_row.get("status") in {"saved", "played", "skipped"}))
    for number in range(int(start_round), total+1):
        previous = existing.get(number)
        # Scores can be entered ahead of the current round. Never overwrite
        # completed, skipped, displayed or partially scored games.
        if previous and (
            str(previous.get("status")) in {"saved", "played", "skipped", "active"}
            or _round_has_any_scores(previous)
            or (event.get("roundRobinHubId") and (previous.get("hubStartedAt") or any(
                match.get("hubStartedAt") or match.get("hubCompletedAt") or match.get("hubPlanLocked")
                or str(match.get("id")) in set(event.get("hubAssignedMatchIds") or [])
                for match in _round_matches(previous)
            )))
        ):
            row = copy.deepcopy(previous)
        elif incremental and number not in {focus, focus + 1}:
            row = {
                "number": number, "status": "preview", "generationPending": True,
                "matches": [], "byeParticipantIds": [], "warnings": [],
                "formatCounts": {"doubles": 0, "singles": 0},
                "savedAt": None, "skippedAt": None,
            }
        else:
            planning_key = _round_planning_key(event, number, history) if incremental else None
            if previous and planning_key and previous.get("planningKey") == planning_key and not previous.get("generationPending"):
                row = copy.deepcopy(previous)
            else:
                row = _generate_round_robin_round(event, number, history)
                if planning_key:
                    row["planningKey"] = planning_key
        if row.get("status") == "preview" and str(event.get("status")) == "active" and number == int(event.get("currentRoundNumber") or 1):
            row["status"] = "active"
        generated.append(row)
        if str(row.get("status")) != "skipped" and number not in accounted:
            _update_history_for_generated_round(history, row, str(event.get("playFormat") or "doubles"))
    event["rounds"] = [*preserved, *generated]

def participant_has_upcoming_membership(event: dict[str, Any], participant: dict[str, Any],
                                       from_round: int | None = None) -> bool:
    """Inspect membership boundaries, including overrides, without unbounded scans."""
    current = int(from_round if from_round is not None else event.get("currentRoundNumber") or 1)
    boundaries = {current, max(current, int(participant.get("active_from_round") or 1))}
    if participant.get("inactive_from_round") is not None:
        boundaries.add(int(participant["inactive_from_round"]))
    for number in [*(participant.get("inactive_rounds") or []), *(event.get("rosterByRound") or {})]:
        boundaries.update((int(number), int(number) + 1))
    pid = str(participant["id"])
    return any(pid in active_participant_ids(event, number) for number in boundaries if number >= current)


def mutate_generator_roster(
    event: dict[str, Any],
    *,
    action: str,
    participant_id: str | None = None,
    name: str | None = None,
    player_id: int | None = None,
    substitute_scope: str = "rest",
    roster_order: list[str] | None = None,
    participant_ids: list[str] | None = None,
    court_number: int | None = None,
    _hub_managed: bool = False,
) -> dict[str, Any]:
    if is_world_cup(event):
        raise ValueError("World Cup uses a fixed roster and complete rotations. Play the rounds in order.")
    if action == "remove" and participant_ids and event.get("roundRobinHubId"):
        raise ValueError("Remove hub players using the hub's player controls.")
    if event.get("roundRobinHubId") and not _hub_managed and not is_moneyball(event) and action != "seat_arrivals":
        from jupr_app.domain.round_robin_hub import mutate_hub_roster
        return mutate_hub_roster(event, action=action, participant_id=participant_id, name=name,
            player_id=player_id, substitute_scope=substitute_scope, roster_order=roster_order)
    next_event = copy.deepcopy(event)
    if is_moneyball(next_event):
        if action != "substitute":
            raise ValueError("Moneyball’s starting lineup is fixed. Only substitutions are allowed; both players become ineligible to win.")
        return substitute_moneyball(next_event, participant_id=participant_id, name=name,
                                   player_id=player_id, scope=substitute_scope)
    if next_event.get("playoff"):
        raise ValueError("Playoff teams are fixed. Players cannot be changed after seeding.")
    if str(next_event.get("status")) not in {"preview", "active"}:
        raise ValueError("Players can only be changed in a preview or active session.")
    clean_action = str(action or "").strip().lower()
    if clean_action == "seat_arrivals":
        _seat_generator_arrivals(next_event, participant_ids or [], court_number)
        return next_event
    effective = _effective_roster_round(next_event)
    participants = _participant_map(next_event)
    if clean_action in {"add", "substitute"} and player_id is not None:
        if any(p.get("player_id") is not None and int(p["player_id"]) == int(player_id)
               and participant_has_upcoming_membership(next_event, p) for p in participants.values()):
            raise ValueError("This club player is already in this round robin's active or upcoming roster. Choose an existing player or a different substitute.")
    original_rosters = {str(row["number"]): active_participant_ids(next_event, int(row["number"]))
                        for row in next_event.get("rounds") or []}

    if clean_action == "reorder":
        order = [str(pid) for pid in roster_order or []]
        known = {str(row["id"]) for row in next_event.get("participants") or []}
        if len(order) != len(known) or len(set(order)) != len(order) or set(order) != known:
            raise ValueError("Put every player in the order once.")
        for idx, pid in enumerate(order, 1):
            participants[pid]["roster_order"] = idx
    elif clean_action == "add":
        if len(next_event.get("participants") or []) >= 40:
            raise ValueError("Generators support at most 40 players.")
        clean_name = _clean_name(name)
        if not clean_name:
            raise ValueError("Player name is required.")
        new_id = _next_participant_id(next_event)
        row = {
            "id": new_id,
            "name": clean_name,
            "seed": len(next_event.get("participants") or []) + 1,
            "roster_order": len(next_event.get("participants") or []) + 1,
            "active_from_round": effective,
            "inactive_from_round": None,
            "inactive_rounds": [],
        }
        if player_id is not None:
            row["player_id"] = int(player_id)
        next_event.setdefault("participants", []).append(row)
    elif clean_action == "remove":
        removal_ids = [str(item) for item in (participant_ids or [participant_id or ""])]
        if participant_ids and participant_id:
            raise ValueError("Choose one player or a list of players to remove, not both.")
        if len(set(removal_ids)) != len(removal_ids) or not set(removal_ids) <= participants.keys():
            raise ValueError("Choose each existing player to remove once.")
        for pid in removal_ids:
            participants[pid]["inactive_from_round"] = effective
    elif clean_action == "substitute":
        pid = str(participant_id or "")
        if pid not in participants:
            raise ValueError("Player was not found.")
        clean_name = _clean_name(name)
        if not clean_name:
            raise ValueError("Substitute name is required.")
        new_id = _next_participant_id(next_event)
        scope = str(substitute_scope or "rest").lower()
        if scope not in {"round", "rest"}:
            raise ValueError("Apply the substitution to the next round or the rest of the session.")
        if scope == "round":
            participants[pid].setdefault("inactive_rounds", []).append(effective)
            inactive_from = effective + 1
        else:
            participants[pid]["inactive_from_round"] = effective
            inactive_from = None
        row = {
            "id": new_id,
            "name": clean_name,
            "seed": len(next_event.get("participants") or []) + 1,
            "roster_order": int(participants[pid].get("roster_order") or len(participants)+1),
            "active_from_round": effective,
            "inactive_from_round": inactive_from,
            "inactive_rounds": [],
            "substitutes_for": pid,
        }
        if player_id is not None:
            row["player_id"] = int(player_id)
        next_event.setdefault("participants", []).append(row)
    else:
        raise ValueError("Choose how you want to change the players.")

    next_event.setdefault("rosterRevisions", []).append({
        "action": clean_action,
        "effectiveRound": effective,
        "participantId": participant_id,
        **({"participantIds": removal_ids} if clean_action == "remove" else {}),
        "name": _clean_name(name),
        "at": _now_iso(),
    })

    if _hub_managed:
        # mutate_hub_roster owns the schedule repair and restores the existing
        # rounds/rosters before preserving announced games and seating arrivals.
        # Replanning every preview here is discarded by that caller and can
        # make a single player addition exceed the HTTP request deadline.
        return next_event

    kind = str(next_event.get("generatorKind") or "round_robin")
    if kind == "round_robin":
        if next_event.get("status") == "active":
            # Round numbers are navigable, so membership changes must also
            # reach earlier unplayed rounds. Preserve the roster of games
            # already started and use explicit memberships for the rest.
            overrides = next_event.setdefault("rosterByRound", {})
            for row in next_event.get("rounds") or []:
                number = int(row["number"])
                ids = list(original_rosters[str(number)])
                unstarted = row.get("status") in {"preview", "skipped"} and not _round_has_any_scores(row)
                if unstarted:
                    if clean_action == "add":
                        ids.append(new_id)
                    elif clean_action == "remove":
                        ids = [item for item in ids if item not in removal_ids]
                    elif clean_action == "substitute" and (scope == "rest" or number == effective):
                        ids = [item for item in ids if item != pid]
                        ids.append(new_id)
                overrides[str(number)] = ids
            next_event["adaptiveFromRound"] = 1
        else:
            ids = active_participant_ids(next_event, 1)
            perfect = perfect_doubles_schedule(ids) if next_event.get("playFormat") == "doubles" else None
            available = perfect is not None and (not next_event.get("courtCount") or int(next_event["courtCount"]) >= len(ids) // 4)
            next_event["fixedScheduleRoundCount"] = min(int(next_event["totalRounds"]), len(perfect)) if available else int(next_event["totalRounds"])
            next_event["perfectRotation"] = bool(available and int(next_event["totalRounds"]) >= len(perfect))
        if not _recover_perfect_rotation(next_event):
            _regenerate_round_robin_from(next_event, 1 if next_event.get("status") == "active" else effective)
    else:
        current = int(next_event.get("currentRoundNumber") or 1)
        if effective == current:
            # Replace the unstarted current ladder round.
            prior = [row for row in next_event.get("rounds") or [] if int(row.get("number") or 0) < current]
            ordered = active_participant_ids(next_event, current)
            current_row = _create_ladder_round(next_event, current, ordered)
            current_row["status"] = "preview" if str(next_event.get("status")) == "preview" else "active"
            next_event["rounds"] = [*prior, current_row]
    return next_event

def schedule_export_rows(event: dict[str, Any]) -> list[dict[str, Any]]:
    participants = _participant_map(event)
    rows = []
    for round_row in event.get("rounds") or []:
        byes = ", ".join(str(participants.get(str(pid), {}).get("name") or pid) for pid in round_row.get("byeParticipantIds") or [])
        for match in _round_matches(round_row):
            side_a = " / ".join(str(participants.get(str(pid), {}).get("name") or pid) for pid in match.get("sideA") or match.get("teamA") or [])
            side_b = " / ".join(str(participants.get(str(pid), {}).get("name") or pid) for pid in match.get("sideB") or match.get("teamB") or [])
            rows.append({
                "round": int(round_row.get("number") or 0),
                "court": int(match.get("court") or 0),
                **({"pool": match["courtLabel"], "stage": round_row["stage"]} if is_world_cup(event) else {}),
                "play_format": generator_match_play_format(
                    match,
                    str(event.get("playFormat") or "doubles"),
                ),
                "mini_round": int(match.get("miniRound") or 0) or None,
                "side_a": side_a,
                "score_a": "",
                "score_b": "",
                "side_b": side_b,
                "byes": ", ".join(participants[pid]["name"] for pid in match.get("byeParticipantIds", []))
                if is_world_cup(event) else byes,
                "status": str(round_row.get("status") or "preview"),
            })
        if not _round_matches(round_row):
            rows.append({
                "round": int(round_row.get("number") or 0),
                "court": None,
                "play_format": None,
                "mini_round": None,
                "side_a": "",
                "score_a": "",
                "score_b": "",
                "side_b": "",
                "byes": byes,
                "status": str(round_row.get("status") or "preview"),
            })
    return rows
