"""Two scored, individual doubles rotations in a single generator session.

Only pool membership and organizer decisions are stored alongside the normal
rounds. Recompute the tables from saved games, including after score edits.
"""
from __future__ import annotations

from datetime import datetime, timezone
from itertools import accumulate, groupby
from typing import Any

from jupr_app.domain.moneyball_rotation import moneyball_doubles_schedule
from jupr_app.domain.perfect_round_robin import perfect_doubles_schedule

Row = dict[str, Any]


def is_world_cup(event: Row) -> bool:
    return event.get("eventFormat") == "world_cup"


def _sizes(count: int, groups: int, championship: int, placement: int) -> list[int]:
    if count == 10:
        if (championship, placement) not in {(5, 5), (4, 6)}:
            raise ValueError("For 10 players, choose a final five and five, or a final four and six.")
        return [championship, placement]
    if championship not in (4, 8) or not groups <= championship < count:
        raise ValueError("Choose a championship of four or eight with a place for every pool winner and at least one placement pool.")
    if placement not in (4, 8) or (count - championship) % placement:
        raise ValueError("Every placement pool must have exactly four or eight players.")
    return [championship] + [placement] * ((count - championship) // placement)


def _rounds(pools: list[Row], stage: str, offset: int = 0) -> list[Row]:
    # Reuse only the balanced nine-game rotation for places 5–10.
    schedules = [moneyball_doubles_schedule(pool["ids"], 9) if len(pool["ids"]) == 6
                 else perfect_doubles_schedule(pool["ids"]) for pool in pools]
    rounds = []
    for index in range(max(map(len, schedules))):
        number = offset + index + 1
        matches = []
        byes = []
        court = 0
        for pool, rotation in zip(pools, schedules):
            if index >= len(rotation):
                court += len(pool["ids"]) // 4  # Reserve its court numbers for the entire stage.
                continue
            playing = {pid for a, b in rotation[index] for pid in a + b}
            resting = [pid for pid in pool["ids"] if pid not in playing]
            byes.extend(resting)
            for a, b in rotation[index]:
                court += 1
                matches.append({
                    "id": f"wc-r{number}-c{court}", "round": number, "court": court,
                    "courtLabel": f"{pool['label']} · Court {court}", "playFormat": "doubles",
                    "sideA": a, "sideB": b, "scoreA": None, "scoreB": None, "status": "scheduled",
                    **({"byeParticipantIds": resting} if resting else {}),
                })
        label = "Pool play" if stage == "pool" else "Finals"
        rounds.append({
            "number": number, "label": f"{label} · Round {index + 1}", "stage": stage,
            "matches": matches, "status": "preview", "warnings": [], "byeParticipantIds": byes,
            "formatCounts": {"doubles": len(matches), "singles": 0},
        })
    return rounds


def setup_world_cup(event: Row, settings: Row) -> None:
    if (event["generatorKind"], event["playFormat"], event["scoringMode"]) != ("round_robin", "doubles", "scored"):
        raise ValueError("World Cup requires a scored doubles round robin.")
    ids = [p["id"] for p in event["participants"]]
    count = len(ids)
    size = settings.get("pool_size", 5 if count == 10 else 4)
    if size not in ((5,) if count == 10 else (4, 8)) or count % size or not 2 <= count // size <= 8:
        raise ValueError("Use full pools of four or eight, or two pools of five for 10 players.")
    groups = count // size
    if event["courtCount"] not in (0, count // 4):
        raise ValueError(f"World Cup requires {count // 4} courts for this roster.")
    draw = settings.get("draw", "snake")
    if draw not in ("snake", "manual"):
        raise ValueError("Choose snake seeding or manual pools.")
    pools = [{"label": f"Pool {chr(65 + i)}", "ids": []} for i in range(groups)]
    for index, pid in enumerate(ids):
        band, column = divmod(index, groups)
        group = index // size if draw == "manual" else (groups - 1 - column if band % 2 else column)
        pools[group]["ids"].append(pid)
    championship = settings.get("championship_size", 5 if count == 10 else (4 if groups <= 4 else 8))
    placement = settings.get("placement_size")
    if placement is None:
        placement = 10 - championship if count == 10 else 4
    sizes = _sizes(count, groups, championship, placement)
    rounds = _rounds(pools, "pool")
    event.update(
        worldCup={"poolSize": size, "draw": draw, "openingPools": pools, "finalSizes": sizes, "decisions": {}},
        rounds=rounds, totalRounds=len(rounds), courtCount=count // 4, standingsSort="wins",
    )


def _record(row: Row) -> tuple[int, int, int]:
    # All players in the same stage and place comparison have equal game counts.
    return -row["wins"], -row["differential"], -row["pointsFor"]


def _ordered(rows: list[Row], label: str, decisions: Row, ties: list[Row], *,
             offset: int = 0, cuts: set[int] | None = None) -> list[Row]:
    result = []
    for record, batch in groupby(sorted(rows, key=_record), key=_record):
        tied = list(batch)
        start = offset + len(result)
        # Comparing same-place players is necessary only at a pool boundary.
        needs_order = len(tied) > 1 and (cuts is None or any(start < cut < start + len(tied) for cut in cuts))
        if needs_order:
            ids = sorted(row["participantId"] for row in tied)
            key = f"{label}:{record}:{','.join(ids)}"
            order = decisions.get(key, [])
            if sorted(order) == ids:
                tied.sort(key=lambda row: order.index(row["participantId"]))
                for row in tied:
                    row["decided"] = True
            else:
                ties.append({"key": key, "label": label, "players": [
                    {"id": row["participantId"], "name": row["name"]} for row in tied
                ]})
                for row in tied:
                    row["tied"] = True
        result.extend(tied)
    return result


def _tables(event: Row, pools: list[Row], stage: str, ties: list[Row]) -> list[Row]:
    from jupr_app.domain.adaptive_play_engine import scored_player_totals

    # A pool can finish before the others. Count every recorded game immediately,
    # even when another court is still playing the same rotation.
    stage_rounds = [{**r, "status": "saved"} for r in event["rounds"] if r["stage"] == stage]
    stats = scored_player_totals({**event, "rounds": stage_rounds})
    tables = []
    offset = 0
    for pool in pools:
        rows = _ordered([stats[pid] for pid in pool["ids"]], pool["label"], event["worldCup"]["decisions"], ties)
        for place, row in enumerate(rows, 1):
            row.update(rank=offset + place, pool=pool["label"], place=place, standingsSort="wins")
        tables.append({"label": pool["label"], "rows": rows})
        if stage == "final":
            offset += len(rows)
    return tables


def _qualifiers(tables: list[Row], cup: Row, ties: list[Row]) -> list[Row]:
    sizes = cup["finalSizes"]
    cuts = set(accumulate(sizes[:-1]))
    ordered = []
    for place in range(cup["poolSize"]):
        same_place = [dict(table["rows"][place]) for table in tables]
        ordered.extend(_ordered(same_place, f"Pool place {place + 1}", cup["decisions"], ties,
                                offset=len(ordered), cuts=cuts))
    if ties:
        return []
    pools = []
    start = 0
    automatic = sizes[0] // len(tables)
    for size in sizes:
        label = "Championship" if start == 0 else f"Places {start + 1}–{start + size}"
        rows = ordered[start:start + size]
        for row in rows:
            row["wildCard"] = start == 0 and row["place"] > automatic
        pools.append({"label": label, "rows": rows})
        start += size
    return pools


def current_pools(event: Row) -> dict[str, Row]:
    """Keys are stable within a stage, including sessions created before pool delegation."""
    cup = event["worldCup"]
    stage = "final" if cup.get("finalPools") else "pool"
    groups = cup.get("finalPools") or cup["openingPools"]
    return {f"{stage}-{i}": group for i, group in enumerate(groups, 1)}


def _games(event: Row, key: str):
    pool = current_pools(event).get(key)
    if not pool:
        raise ValueError("This pool is no longer active.")
    ids = set(pool["ids"])
    stage = key.split("-")[0]
    for n, row in enumerate((r for r in event["rounds"] if r["stage"] == stage), 1):
        for match in row["matches"]:
            if set(match["sideA"] + match["sideB"]) <= ids:
                yield n, match


def pool_schedule(event: Row, key: str) -> Row:
    pool = current_pools(event)[key]
    names = {p["id"]: p["name"] for p in event["participants"]}
    return {
        "key": key, "label": pool["label"],
        "players": [{"id": pid, "name": names[pid]} for pid in pool["ids"]],
        "games": [
            {"id": m["id"], "round": number, "court": m["court"],
             "sideA": [names[pid] for pid in m["sideA"]], "sideB": [names[pid] for pid in m["sideB"]],
             **({"byes": [names[pid] for pid in m["byeParticipantIds"]]} if m.get("byeParticipantIds") else {}),
             "scoreA": m["scoreA"], "scoreB": m["scoreB"], "version": m.get("scoreVersion", 0)}
            for number, m in _games(event, key)
        ],
    }


def save_pool_game(event: Row, key: str, *, match_id: str, score_a: int, score_b: int, version: int) -> None:
    """Update a private copy. Validate membership from the draw, never from client labels."""
    if not is_world_cup(event) or event["status"] not in {"active", "completed"}:
        raise ValueError("Choose an active World Cup.")
    if any(type(x) is not int or not 0 <= x <= 99 for x in (score_a, score_b)) or score_a == score_b:
        raise ValueError("Enter two different whole-number scores from 0 to 99.")
    games = list(_games(event, key))
    target = next(((n, match) for n, match in games if match["id"] == match_id), None)
    if not target:
        raise ValueError("That game does not belong to this pool.")
    number, match = target
    if match.get("scoreVersion", 0) != version:
        raise StalePoolScore("This game has changed. Review the latest score before editing.")
    if any(m["status"] != "scored" for n, m in games if n < number):
        raise ValueError("Finish the earlier games in this pool first.")
    match.update(scoreA=score_a, scoreB=score_b, status="scored", scoreVersion=version + 1)
    # Keep the standard round projection for submissions and preserve all partial scores.
    # Only the oldest unfinished rotation is current in legacy session summaries.
    remaining = []
    for row in event["rounds"]:
        if all(m["status"] == "scored" for m in row["matches"]):
            if row["status"] != "saved" or match in row["matches"]:
                row["savedAt"] = datetime.now(timezone.utc).isoformat()
            row["status"] = "saved"
        else:
            row["status"] = "active" if not remaining else "preview"
            remaining.append(row["number"])
    event["currentRoundNumber"] = remaining[0] if remaining else len(event["rounds"])
    if event["status"] == "completed":
        require_finished_finals(event)


class StalePoolScore(ValueError):
    pass


def world_cup_view(event: Row, managers: Row | None = None) -> Row:
    cup = event["worldCup"]
    final = bool(cup.get("finalPools"))
    saved = all(r["status"] == "saved" for r in event["rounds"])
    ties: list[Row] = []
    opening = _tables(event, cup["openingPools"], "pool", ties)
    projected = []
    finals = []
    if final:
        opening_event = {**event, "worldCup": {**cup, "finalPools": None}}
        finals = _tables(event, cup["finalPools"], "final", ties)
    elif saved and not ties:
        projected = _qualifiers(opening, cup, ties)
    return {
        "phase": "final" if final else "pool", "stageScored": saved,
        "poolSize": cup["poolSize"], "finalSizes": cup["finalSizes"], "opening": opening,
        "projected": projected, "finals": finals, "ties": ties if saved else [],
        "advancement": cup.get("advancement"),
        **({"openingSchedule": [pool_schedule(opening_event, key) for key in current_pools(opening_event)]}
           if final else {}),
        "pools": [{**pool_schedule(event, key),
                   "managerId": (managers or {}).get(key, {}).get("player") if event["status"] == "active" else None}
                  for key in current_pools(event)],
        "champion": finals[0]["rows"][0]["name"] if final and saved and not ties and event["status"] == "completed" else None,
    }


def world_cup_standings(view: Row) -> list[Row]:
    """Compatibility projection for recaps and other flat standings consumers."""
    return [row for table in view["finals"] or view["opening"] for row in table["rows"]]


def require_finished_finals(event: Row) -> None:
    view = world_cup_view(event)
    if not view["finals"] or not view["stageScored"] or view["ties"]:
        raise ValueError("World Cup needs all finals scores and organizer tie decisions before completion.")


def advance_world_cup(event: Row, action: Row | None, *, allow_manual: bool = False) -> Row:
    """Called only on a copy after the active round was saved."""
    from jupr_app.domain.adaptive_play_engine import complete_generator_event

    if event["status"] != "active":
        raise ValueError("This World Cup has ended.")
    current = event["currentRoundNumber"]
    cup = event["worldCup"]
    if current < len(event["rounds"]):
        if action:
            raise ValueError("Finish all rounds in this stage before reviewing standings.")
        event["rounds"][current]["status"] = "active"
        event["currentRoundNumber"] += 1
        return event
    view = world_cup_view(event)
    if not view["stageScored"]:
        raise ValueError("Save every World Cup score before continuing.")
    command = (action or {}).get("action")
    if command == "resolve":
        pending = {tie["key"]: sorted(p["id"] for p in tie["players"]) for tie in view["ties"]}
        orders = action.get("orders") or {}
        if not orders or any(key not in pending or sorted(order) != pending[key] for key, order in orders.items()):
            raise ValueError("Rank only the tied players, each exactly once.")
        cup["decisions"].update(orders)
        return event
    if view["finals"]:
        if command:
            raise ValueError("The World Cup finals have already started.")
        return complete_generator_event(event)
    if command == "review":
        cup["finalSizes"] = _sizes(len(event["participants"]), len(cup["openingPools"]),
                                   action.get("championship_size"), action.get("placement_size"))
        # Existing orders remain valid only for the same place, record and tied players.
        return event
    if command not in ("start_finals", "manual_finals") or view["ties"]:
        raise ValueError("Resolve ties and confirm the proposed final pools from World Cup standings.")
    projected = view["projected"]
    assignments = [[r["participantId"] for r in pool["rows"]] for pool in projected]
    if command == "manual_finals":
        if not allow_manual:
            raise ValueError("Only a club organizer in the admin generator can change the recommended pools.")
        requested = action.get("pools") or []
        if [len(pool) for pool in requested] != cup["finalSizes"]:
            raise ValueError("Keep each final pool at its chosen size.")
        if sorted(pid for pool in requested for pid in pool) != sorted(p["id"] for p in event["participants"]):
            raise ValueError("Assign every starting player exactly once.")
        # Preserve the original recommendations alongside the confirmed draw.
        cup["recommendedPools"] = assignments
        assignments = [list(pool) for pool in requested]
    cup["advancement"] = "manual" if command == "manual_finals" else "automatic"
    cup["finalPools"] = [{"label": pool["label"], "ids": ids}
                         for pool, ids in zip(projected, assignments, strict=True)]
    rounds = _rounds(cup["finalPools"], "final", current)
    rounds[0]["status"] = "active"
    event["rounds"].extend(rounds)
    event.update(currentRoundNumber=current + 1, totalRounds=len(event["rounds"]))
    return event
