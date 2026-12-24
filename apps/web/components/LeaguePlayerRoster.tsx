"use client";

import PublicControls from "@/components/PublicControls";

import Link from "@/components/PublicClubLink";
import { useMemo, useState } from "react";
import type { LeagueResultsStanding, LeagueResultsLeague } from "@/lib/api";

type SortKey = "upsets" | "rank" | "margin" | "points" | "player" | "rating" | "record" | "games" | "win_pct" | "improvement";

const thStyle = { textAlign: "left" as const, padding: "0.6rem", borderBottom: "1px solid #cbd5e1", fontSize: "0.8rem", color: "#475569" };
const tdStyle = { padding: "0.6rem", borderBottom: "1px solid #e2e8f0" };

function number(value: number | null | undefined): number {
  return value == null || Number.isNaN(Number(value)) ? Number.NEGATIVE_INFINITY : Number(value);
}

function ratingLabel(value?: number | null): string {
  return value == null || Number.isNaN(Number(value)) ? "Not rated" : Number(value).toFixed(3);
}

function percentLabel(value?: number | null): string {
  return value == null || Number.isNaN(Number(value)) ? "—" : `${Number(value).toFixed(1)}%`;
}

function deltaLabel(value?: number | null): string {
  if (value == null || Number.isNaN(Number(value))) return "—";
  return `${Number(value) >= 0 ? "+" : ""}${Number(value).toFixed(3)}`;
}

function compareRows(left: LeagueResultsStanding, right: LeagueResultsStanding, sort: SortKey): number {
  if (sort === "rank") return (left.rank ?? Infinity) - (right.rank ?? Infinity);
  if (sort === "player") return left.player_name.localeCompare(right.player_name);
  if (sort === "record") {
    const leftPct = number(left.win_pct);
    const rightPct = number(right.win_pct);
    return rightPct - leftPct || number(right.wins) - number(left.wins);
  }
  const values: Record<Exclude<SortKey, "player" | "record" | "rank">, keyof LeagueResultsStanding> = {
    upsets: "upset_wins",
    margin: "point_differential",
    points: "points_for",
    rating: "rating_jupr",
    games: "matches_played",
    win_pct: "win_pct",
    improvement: "rating_delta_jupr"
  };
  return number(right[values[sort]] as number | null | undefined) - number(left[values[sort]] as number | null | undefined);
}

export default function LeaguePlayerRoster({ standings, clubSlug, league }: {
  standings: LeagueResultsStanding[];
  clubSlug: string;
  league?: LeagueResultsLeague | null;
}) {
  const unified = league?.rating_mode === "overall_stats";
  const ratingTitle = unified ? (league.rating_as_of === "last_game" ? "Overall at last game" : "Overall rating") : "League rating";
  const order = league?.standings_order;
  const rule = order === "points_then_point_differential" ? "total points, then point differential"
    : order === "wins_then_total_points" ? "wins, then total points" : "wins, then point differential";
  const [sort, setSort] = useState<SortKey>(unified ? "rank" : "player");
  const rows = useMemo(
    () => [...standings].sort((left, right) => compareRows(left, right, sort) || left.player_name.localeCompare(right.player_name)),
    [sort, standings]
  );

  if (!rows.length) return <p>No players are listed for this league yet.</p>;

  return (
    <div data-testid="league-player-roster">
      {unified && (
        <p style={{ color: "#334155", maxWidth: "72ch" }}>
          Standings follow {rule}. League gain adds up the changes to your overall doubles rating
          from rated games in this league. Games elsewhere can change your overall rating without moving you in these standings.
        </p>
      )}
      <PublicControls label="Sort players" context={`Sort: ${sort === "win_pct" ? "Win percentage" : sort === "rating" ? ratingTitle : sort}`}>
<label style={{ display: "inline-flex", gap: "0.5rem", alignItems: "center", marginBottom: "0.75rem", fontWeight: 700 }}>
        Sort roster by
        <select aria-label="Sort player roster" value={sort} onChange={(event) => setSort(event.target.value as SortKey)} style={{ padding: "0.35rem", border: "1px solid #cbd5e1", borderRadius: "8px", font: "inherit" }}>
          {unified && <option value="rank">League standings</option>}
          <option value="player">Player</option>
          {unified && <option value="upsets">Upset wins</option>}
          {unified && <option value="margin">Point differential</option>}
          {unified && <option value="points">Total points</option>}
          <option value="rating">{ratingTitle}</option>
          <option value="record">Record</option>
          <option value="games">Games</option>
          <option value="win_pct">Win percentage</option>
          <option value="improvement">{unified ? "League gain" : "Improvement"}</option>
        </select>
      </label>
      </PublicControls>

      <div style={{ overflowX: "auto", border: "1px solid #e2e8f0", borderRadius: "14px", background: "white" }}>
        <table style={{ width: "100%", borderCollapse: "collapse", minWidth: "720px" }}>
          <thead><tr>{unified && <th style={thStyle}>Rank</th>}<th style={thStyle}>Player</th><th style={thStyle}>{ratingTitle}</th><th style={thStyle}>Record</th><th style={thStyle}>Games</th><th style={thStyle}>Win %</th>{unified && <><th style={thStyle}>Points</th><th style={thStyle}>Point diff.</th><th style={thStyle}>Upset wins</th></>}<th style={thStyle}>{unified ? "League gain" : "Improvement"}</th></tr></thead>
          <tbody>
            {rows.map((row) => (
              <tr key={String(row.player_id)}>
                {unified && <td style={tdStyle}>{row.rank ?? "—"}</td>}
                <td style={tdStyle}><Link href={`/clubs/${clubSlug}/players/${row.player_id}`}>{row.player_name}</Link></td>
                <td style={tdStyle}>{ratingLabel(row.rating_jupr)}</td>
                <td style={tdStyle}>{row.wins ?? 0}-{row.losses ?? 0}</td>
                <td style={tdStyle}>
                  {row.matches_played ?? 0}
                  {row.rain_game_credit ? (
                    <small style={{ display: "block", color: "#475569" }}>
                      +{row.rain_game_credit} rain · {(row.matches_played ?? 0) + row.rain_game_credit} for awards
                    </small>
                  ) : null}
                </td>
                <td style={tdStyle}>{percentLabel(row.win_pct)}</td>
                {unified && <>
                  <td style={tdStyle}>{row.points_for ?? 0}</td>
                  <td style={tdStyle}>{row.point_differential ?? 0}</td>
                  <td style={tdStyle}>{row.upset_wins ?? 0}</td>
                </>}
                <td style={tdStyle}>{deltaLabel(row.rating_delta_jupr)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
