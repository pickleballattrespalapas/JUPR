import { isOfficialScoreGame, type OfficialScoreGame, type RoundScoreGame } from "./leagueRoundScores";

export type ScoreChange = { game: OfficialScoreGame; scoreT1: number; scoreT2: number };
export type CorrectionAttempt = { source: string; key?: string; sent?: boolean; operationId?: string; confirmed?: boolean };
export type PendingCorrection = { round: number; changes: ScoreChange[]; attempt: CorrectionAttempt };
export class ScoreCorrectionConflict extends Error {}
type EditReceipt = { ok: boolean; mode: string; operation_id?: string; operation_status?: string };

function sameGame(current: OfficialScoreGame | undefined, original: OfficialScoreGame) {
  return current?.key === original.key && current.court === original.court
    && current.team1.every((player, i) => player.id === original.team1[i]?.id)
    && current.team2.every((player, i) => player.id === original.team2[i]?.id);
}

// Use one key for simultaneous edits based on the same official court revision.
// Verify the requested scores on readback even when the service returns an earlier receipt.
async function courtRevisionKey(games: OfficialScoreGame[], court: number) {
  const revision = games.filter(game => game.court === court)
    .sort((a, b) => a.officialMatchId - b.officialMatchId)
    .map(game => [game.officialMatchId, game.officialRowVersion, game.scoreT1, game.scoreT2]);
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(JSON.stringify(revision)));
  return "live-score:" + Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
}

export async function saveLeagueScoreCorrection({
  clubId, changes, attempt, readGames, request, checkSession, onWriting,
}: {
  clubId: string;
  changes: ScoreChange[];
  attempt: CorrectionAttempt;
  readGames: () => Promise<RoundScoreGame[]>;
  request: <T>(path: string, options?: RequestInit) => Promise<T>;
  checkSession: () => void;
  onWriting: () => void;
}) {
  const base = `/admin/clubs/${encodeURIComponent(clubId)}/match-log`;
  const court = changes[0]?.game.court;
  if (court == null || changes.some(change => change.game.court !== court)) throw new Error("Choose games from one court.");
  if (changes.some(({ scoreT1, scoreT2 }) => ![scoreT1, scoreT2].every(score => Number.isSafeInteger(score) && score >= 0 && score <= 2147483647) || scoreT1 === scoreT2)) {
    throw new Error("Enter two different whole-number scores for every game.");
  }

  if (attempt.sent && !attempt.confirmed) {
    // A lost PATCH response can leave a committed edit awaiting replay. Only
    // recover the operation carrying this specific editor's audit reference.
    const history = await request<{ recent_edit_operations: Array<{ source: string; id: string; status: string }> }>(`${base}?limit=1`, { cache: "no-store" });
    checkSession();
    const own = history.recent_edit_operations.find(row => row.source === attempt.source && (!attempt.operationId || row.id === attempt.operationId));
    if (own) {
      attempt.operationId = own.id;
      attempt.confirmed = own.status === "succeeded";
    } else if (attempt.operationId) {
      throw new ScoreCorrectionConflict("PCS could not match the saved edit to this correction. Review the current official scores.");
    }
  }

  if (!attempt.confirmed) {
    let receipt: EditReceipt;
    try {
      if (attempt.operationId) {
        checkSession();
        receipt = await request<EditReceipt>(`${base}/edits/${encodeURIComponent(attempt.operationId)}/recover`, {
          method: "POST", body: JSON.stringify({ confirmation_text: "RECOVER", source: attempt.source }),
        });
      } else {
        const current = (await readGames()).filter(isOfficialScoreGame);
        for (const { game } of changes) {
          const row = current.find(item => item.officialMatchId === game.officialMatchId);
          if (!row || !sameGame(row, game) || row.officialRowVersion !== game.officialRowVersion || row.scoreT1 !== game.scoreT1 || row.scoreT2 !== game.scoreT2) {
            throw new ScoreCorrectionConflict("The official game changed. Close this editor and review the latest scores before correcting it.");
          }
        }
        attempt.key ??= await courtRevisionKey(current, court);
        checkSession();
        attempt.sent = true;
        onWriting();
        receipt = await request<EditReceipt>(`${base}/edits`, { method: "PATCH", body: JSON.stringify({
          idempotency_key: attempt.key, source: attempt.source, confirmation_text: "APPLY",
          replay_target: "ALL (Full System Reset)",
          patches: changes.map(({ game, scoreT1, scoreT2 }) => ({ id: game.officialMatchId, score_t1: scoreT1, score_t2: scoreT2 })),
        }) });
      }
    } catch (reason) {
      const error = reason as { code?: string; operationId?: string; status?: number; uncertain?: boolean };
      if (error.code === "MATCH_EDIT_RECOVERY_REQUIRED" && error.operationId) attempt.operationId = error.operationId;
      else if (!attempt.operationId && error.status && error.status < 500 && !error.uncertain) attempt.sent = false;
      throw reason;
    }
    checkSession();
    if (receipt?.operation_id) attempt.operationId = receipt.operation_id;
    if (!receipt?.ok || !attempt.operationId || receipt.operation_status !== "succeeded") {
      throw new Error("PCS is still updating the ratings. Check this correction to finish.");
    }
    attempt.confirmed = true;
  }

  const current = (await readGames()).filter(isOfficialScoreGame);
  checkSession();
  for (const { game, scoreT1, scoreT2 } of changes) {
    const row = current.find(item => item.officialMatchId === game.officialMatchId);
    if (!row || !sameGame(row, game) || row.scoreT1 !== scoreT1 || row.scoreT2 !== scoreT2) {
      throw new ScoreCorrectionConflict("The official result differs from this correction. Review the latest saved scores before continuing.");
    }
  }
}
