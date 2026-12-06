"use client";

import { useEffect, useRef, useState } from "react";
import { LeagueRoundScoreReview } from "./LeagueRoundScoreReview";
import { LeagueScoreCorrectionDialog, type SaveRoundCorrection } from "./LeagueScoreCorrectionDialog";
import { isOfficialScoreGame, roundHasAppliedMovement, savedRoundScoreGames, type OfficialScoreGame } from "./leagueRoundScores";
import type { PendingCorrection } from "./leagueScoreCorrection";

type SavedRound = {
  round_number: number; round_label?: string | null; status: string; match_date?: string | null;
  matches_json?: Array<Record<string, unknown>> | null; preview_json?: unknown; movement_json?: unknown; operation_key?: string | null;
  score_readback_status?: string; score_readback_message?: string | null;
};

export function LeagueSavedRoundScores({ rounds, playerNames, busy, onRefresh, onSave, onBoard, hasManualPlacements, recoveryKey, onPendingRound }: {
  rounds: SavedRound[]; playerNames: Map<number, string>; busy: boolean; onRefresh: () => void;
  onSave: SaveRoundCorrection; onBoard: boolean; hasManualPlacements: boolean; recoveryKey: string; onPendingRound: (round: number | null) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const [selectedRound, setSelectedRound] = useState<number | null>(null);
  const [editing, setEditing] = useState<{ round: number; games: OfficialScoreGame[]; recovery?: PendingCorrection } | null>(null);
  const [pending, setPending] = useState<PendingCorrection | null>(null);
  const [notice, setNotice] = useState("");
  const trigger = useRef<HTMLButtonElement>(null);
  const returnFocus = useRef<HTMLElement | null>(null);
  useEffect(() => {
    try {
      const item = JSON.parse(sessionStorage.getItem(recoveryKey) || "null") as PendingCorrection | null;
      if (item?.attempt.sent && item.attempt.source.startsWith("next_league_live_score:") && Number.isSafeInteger(item.round)
        && item.changes.length && item.changes.every(change => isOfficialScoreGame(change.game)
          && Array.isArray(change.game.team1) && Array.isArray(change.game.team2))) {
        setPending(item);
        onPendingRound(item.round);
      }
    } catch { /* The live editor also retains the attempt in memory. */ }
  }, [recoveryKey, onPendingRound]);
  function retain(item: PendingCorrection | null) {
    setPending(item);
    onPendingRound(item?.round ?? null);
    try {
      if (item) sessionStorage.setItem(recoveryKey, JSON.stringify(item));
      else sessionStorage.removeItem(recoveryKey);
    } catch { /* Retry remains available in the session. */ }
  }
  const saved = rounds.filter(round => round.status === "submitted").sort((a, b) => b.round_number - a.round_number);
  const round = saved.find(row => row.round_number === selectedRound) || saved[0];
  if (!round) return null;
  return <section aria-label="Published round scores" style={{ border: "1px solid #93c5fd", borderRadius: 12, padding: "1rem", background: "#eff6ff", marginBottom: ".75rem" }}>
    <button ref={trigger} type="button" aria-expanded={expanded} disabled={busy || Boolean(pending)} onClick={() => {
      setExpanded(!expanded);
      if (!expanded) { setNotice(""); onRefresh(); }
    }}>{expanded ? (onBoard ? "Return to court board" : "Return to current round") : "Correct a published score"}</button>
    {pending && !editing ? <button type="button" disabled={busy} onClick={() => {
      setEditing({ round: pending.round, games: pending.changes.map(change => change.game), recovery: pending });
    }}>Check saved correction for Round {pending.round}, Court {pending.changes[0].game.court}</button> : null}
    {notice ? <p role="status" style={{ marginBottom: 0 }}>{notice}</p> : null}
    {expanded ? <>
      <div style={{ display: "flex", gap: ".75rem", flexWrap: "wrap", alignItems: "center", margin: ".75rem 0" }}>
        <label>Round <select disabled={busy} value={round.round_number} onChange={event => setSelectedRound(Number(event.target.value))}>{saved.map(row => <option key={row.round_number} value={row.round_number}>{row.round_label || `Round ${row.round_number}`} · {row.match_date || ""}</option>)}</select></label>
        <button type="button" onClick={onRefresh} disabled={busy}>{busy ? "Refreshing…" : "Refresh saved scores"}</button>
      </div>
      {round.score_readback_message ? <p role="alert">{round.score_readback_message}</p> : null}
      {onBoard && !roundHasAppliedMovement(round) ? <p>{hasManualPlacements
        ? "Saving keeps your manual placements. Choose “Recalculate movement from scores” on the board to use score-based placements."
        : "Saving recalculates the next-round court board and returns you here to review it."}</p>
        : <p>Saving updates the official result and returns you to this session.</p>}
      <LeagueRoundScoreReview key={round.round_number} games={savedRoundScoreGames(round, playerNames)} disabled={busy || Boolean(pending)}
        onCorrect={games => { returnFocus.current = null; setEditing({ round: round.round_number, games }); }} />
    </> : null}
    {editing ? <LeagueScoreCorrectionDialog games={editing.games} round={editing.round} busy={busy} onSave={onSave}
      recovery={editing.recovery} onRetain={retain} returnFocusRef={returnFocus}
      onClose={() => setEditing(null)} onSaved={message => {
        setEditing(null); setExpanded(false); setNotice(message);
        returnFocus.current = trigger.current;
      }} /> : null}
  </section>;
}
