"""Two scored, individual doubles rotations in a single generator session.

Only pool membership and organizer decisions are stored alongside the normal
rounds. Recompute the tables from saved games, including after score edits.
"""
from __future__ import annotations

from itertools import accumulate, groupby
from typing import Any

from jupr_app.domain.perfect_round_robin import perfect_doubles_schedule

Row = dict[str, Any]


def is_world_cup(event: Row) -> bool:
    return event.get("eventFormat") == "world_cup"


def _sizes(count: int, groups: int, championship: int, placement: int) -> list[int]:
    if championship not in (4, 8) or not groups <= championship < count:
        raise ValueError("Choose a championship of four or eight with a place for every pool winner and at least one placement pool.")
    if placement not in (4, 8) or (count - championship) % placement:
        raise ValueError("Every placement pool must have exactly four or eight players.")
    return [championship] + [placement] * ((count - championship) // placement)


def _rounds(pools: list[Row], stage: str, offset: int = 0) -> list[Row]:
    schedules = [perfect_doubles_schedule(pool["ids"]) for pool in pools]
    rounds = []
    for index in range(max(map(len, schedules))):
        number = offset + index + 1
        matches = []
        for pool, rotation in zip(pools, schedules):
            if index >= len(rotation):
                continue  # This placement pool has finished its full rotation.
            for a, b in rotation[index]:
                court = len(matches) + 1
                matches.append({
                    "id": f"wc-r{number}-c{court}", "round": number, "court": court,
                    "courtLabel": f"{pool['label']} · Court {court}", "playFormat": "doubles",
                    "sideA": a, "sideB": b, "scoreA": None, "scoreB": None, "status": "scheduled",
                })
        label = "Pool play" if stage == "pool" else "Finals"
        rounds.append({
            "number": number, "label": f"{label} · Round {index + 1}", "stage": stage,
            "matches": matches, "status": "preview", "warnings": [], "byeParticipantIds": [],
            "formatCounts": {"doubles": len(matches), "singles": 0},
        })
    return rounds


def setup_world_cup(event: Row, settings: Row) -> None:
    if (event["generatorKind"], event["playFormat"], event["scoringMode"]) != ("round_robin", "doubles", "scored"):
        raise ValueError("World Cup requires a scored doubles round robin.")
    ids = [p["id"] for p in event["participants"]]
    count = len(ids)
    size = settings.get("pool_size", 4)
    if size not in (4, 8) or count % size or not 2 <= count // size <= 8:
        raise ValueError("World Cup requires two to eight full opening pools of four or eight players.")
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
    sizes = _sizes(count, groups, settings.get("championship_size", 4 if groups <= 4 else 8),
                   settings.get("placement_size", 4))
    event.update(
        worldCup={"poolSize": size, "draw": draw, "openingPools": pools, "finalSizes": sizes, "decisions": {}},
        rounds=_rounds(pools, "pool"), totalRounds=size - 1, courtCount=count // 4, standingsSort="wins",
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

    stats = scored_player_totals({**event, "rounds": [r for r in event["rounds"] if r["stage"] == stage]})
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


def world_cup_view(event: Row) -> Row:
    cup = event["worldCup"]
    final = bool(cup.get("finalPools"))
    saved = all(r["status"] == "saved" for r in event["rounds"])
    ties: list[Row] = []
    opening = _tables(event, cup["openingPools"], "pool", ties)
    projected = []
    finals = []
    if final:
        finals = _tables(event, cup["finalPools"], "final", ties)
    elif saved and not ties:
        projected = _qualifiers(opening, cup, ties)
    return {
        "phase": "final" if final else "pool", "stageScored": saved,
        "poolSize": cup["poolSize"], "finalSizes": cup["finalSizes"], "opening": opening,
        "projected": projected, "finals": finals, "ties": ties if saved else [],
        "advancement": cup.get("advancement"),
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
