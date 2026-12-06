"use client";

import { useRef, useState, type RefObject } from "react";
import { InteractionDialog } from "@/components/interaction/InteractionDialog";
import type { OfficialScoreGame } from "./leagueRoundScores";
import { ScoreCorrectionConflict, type CorrectionAttempt, type ScoreChange, type PendingCorrection } from "./leagueScoreCorrection";

export type SaveRoundCorrection = (round: number, changes: ScoreChange[], attempt: CorrectionAttempt, retain: () => void) => Promise<string>;

export function LeagueScoreCorrectionDialog({ games, round, busy, recovery, onRetain, returnFocusRef, onSave, onClose, onSaved }: {
  games: OfficialScoreGame[]; round: number; busy: boolean; onSave: SaveRoundCorrection;
  recovery?: PendingCorrection; onRetain: (pending: PendingCorrection | null) => void; returnFocusRef: RefObject<HTMLElement | null>;
  onClose: () => void; onSaved: (message: string) => void;
}) {
  const [values, setValues] = useState(() => games.map(game => {
    const change = recovery?.changes.find(row => row.game.officialMatchId === game.officialMatchId);
    return [String(change?.scoreT1 ?? game.scoreT1), String(change?.scoreT2 ?? game.scoreT2)];
  }));
  const [error, setError] = useState("");
  const [locked, setLocked] = useState(Boolean(recovery?.attempt.sent));
  const attempt = useRef<CorrectionAttempt | null>(recovery?.attempt ?? null);
  const submitting = useRef(false);
  const valid = values.every(pair => pair.every(value => /^\d+$/.test(value) && Number(value) <= 2147483647) && Number(pair[0]) !== Number(pair[1]));
  const changes = games.flatMap((game, i) => {
    const [scoreT1, scoreT2] = values[i].map(Number);
    return game.scoreT1 === scoreT1 && game.scoreT2 === scoreT2 ? [] : [{ game, scoreT1, scoreT2 }];
  });

  async function save() {
    if (!valid || !changes.length || busy || submitting.current) return;
    submitting.current = true;
    setError("");
    attempt.current ??= { source: `next_league_live_score:${crypto.randomUUID()}` };
    try {
      const operation = attempt.current;
      const message = await onSave(round, changes, operation, () => onRetain({ round, changes, attempt: operation }));
      onRetain(null);
      onSaved(message);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Unable to verify the score correction.");
      if (reason instanceof ScoreCorrectionConflict || !attempt.current?.sent) {
        attempt.current = null;
        setLocked(false);
        onRetain(null);
      } else {
        setLocked(true);
        onRetain({ round, changes, attempt: attempt.current });
      }
    } finally {
      submitting.current = false;
    }
  }

  return <InteractionDialog open phase={busy ? "working" : error ? "error" : "ready"}
    title={`Correct Round ${round} · Court ${games[0].court}`} dirty={Boolean(changes.length)}
    returnFocusRef={returnFocusRef} onRequestClose={onClose} actions={<>
      <button type="button" disabled={busy} onClick={onClose}>{locked ? "Return to session" : "Cancel"}</button>
      <button type="button" disabled={busy || !valid || !changes.length} onClick={save}>
        {busy ? "Checking official scores…" : locked ? "Check saved correction" : "Save correction"}
      </button>
    </>}>
    {games.map((game, i) => <fieldset key={game.key} disabled={busy || locked} style={{ marginBottom: ".75rem", border: "1px solid #cbd5e1", borderRadius: 8 }}>
      <legend>{game.gameLabel}</legend>
      {[game.team1, game.team2].map((team, side) => <label key={side} style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: ".75rem", margin: ".45rem 0" }}>
        {team.map(player => player.name).join(" / ")}
        <input type="text" inputMode="numeric" pattern="[0-9]*" value={values[i][side]} style={{ width: "4.5rem", padding: ".45rem" }}
          onChange={event => setValues(values.map((pair, index) => index === i ? pair.map((old, j) => j === side ? event.target.value : old) : pair))} />
      </label>)}
      <button type="button" onClick={() => setValues(values.map((pair, index) => index === i ? [pair[1], pair[0]] : pair))}>Swap scores</button>
    </fieldset>)}
    {!valid ? <p role="status">Enter a whole-number score for each team and give the winning team the higher score.</p> : null}
    {error ? <p role="alert">{error}</p> : null}
  </InteractionDialog>;
}
