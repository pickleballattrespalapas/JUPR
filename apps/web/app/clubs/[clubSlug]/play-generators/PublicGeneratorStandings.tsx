"use client";

import WorldCupStandings from "@/components/WorldCupStandings";
import type { CupAction, CupView } from "@/lib/worldCup";

import { readGeneratorEditToken, rememberGeneratorEditToken, forgetGeneratorEditToken } from "@/lib/generatorBrowserStorage";

import PublicControls from "@/components/PublicControls";

import GeneratorSessionDetails from "@/components/GeneratorSessionDetails";
import GeneratorSharing from "@/components/GeneratorSharing";
import { hubAutoAdvanceBoundary, type HubAutoAdvanceEvent } from "@/lib/hubAutoAdvanceBoundary";

import Link from "@/components/PublicClubLink";
import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import GeneratorSubmission, { GeneratorSubmissionStatus, generatorResultLabel } from "@/components/GeneratorSubmission";
import GeneratorMoneyballExpectations, { type MoneyballExpectation, type MoneyballExpectationFormat } from "@/components/GeneratorMoneyballExpectations";
import GeneratorMoneyball, { type MoneyballSettlement } from "@/components/GeneratorMoneyball";
import GeneratorPlayoff, { type PlayoffFormat, type GeneratorPlayoffEvent, type GeneratorPlayoffOptions } from "@/components/GeneratorPlayoff";
import PlayGeneratorStandingsTable, {
  PlayGeneratorStanding,
  standingsSortLabel
} from "@/components/PlayGeneratorStandingsTable";

type StandingsSort = "wins" | "points" | "differential" | "moneyball_expectations";
type ScoringMode = "scored" | "unscored";

type Session = {
  world_cup?: CupView;
  round_robin_hub_id?: string | null;
  session_key: string;
  title: string;
  status: string;
  version: string | number;
  results_locked?: boolean;
  generator_kind: string;
  play_format: string;
  rating_mode?: "rated" | "unrated";
  submission?: GeneratorSubmissionStatus | null;
  created_at?: string;
  scoring_mode?: ScoringMode;
  current_round_number?: number | null;
  total_rounds?: number | null;
  moneyball?: MoneyballSettlement | null;
  standings_sort?: StandingsSort;
  standings?: PlayGeneratorStanding[];
  playoff_options?: GeneratorPlayoffOptions | null;
  event: GeneratorPlayoffEvent & HubAutoAdvanceEvent & {
    moneyballExpectations?: MoneyballExpectation[];
    moneyball?: MoneyballExpectationFormat;
    scoringMode?: ScoringMode;
    standingsSort?: StandingsSort;
    currentRoundNumber?: number;
    totalRounds?: number;
    rounds?: Array<{ number: number; status: string; label?: string }>;
  };
};

type Props = { apiBase: string | null; clubId: string; sessionKey: string; shared?: boolean };

const cardStyle = { border: "1px solid #e2e8f0", borderRadius: "14px", padding: "1rem", background: "white" };
const linkButton = { display: "inline-flex", alignItems: "center", minHeight: "38px", padding: "0.45rem 0.75rem", border: "1px solid #cbd5e1", borderRadius: "999px", color: "#0f172a", fontWeight: 800, textDecoration: "none" };
const primaryButton = { border: 0, borderRadius: "999px", padding: "0.65rem 1rem", background: "#0f172a", color: "white", fontWeight: 800, cursor: "pointer" };

function apiUrl(apiBase: string, path: string): string { return `${apiBase.replace(/\/$/, "")}${path}`; }
function operationKey(action: string): string { return `${action}-${Date.now()}-${Math.random().toString(16).slice(2)}`; }

function playFormatLabel(value: string): string {
  if (value === "singles") return "Singles";
  if (value === "doubles_singles") return "Doubles + Singles Mix";
  return "Doubles";
}

function sessionStatusLabel(status: string): string {
  return status === "completed" ? "Complete" : "In progress";
}

class UserFacingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "UserFacingError";
  }
}

function requestFailureMessage(error: unknown, fallback: string): string {
  return error instanceof UserFacingError ? error.message : fallback;
}

function requestErrorMessage(status: number, detail?: unknown): string {
  if (status === 400 && typeof detail === "string" && /^(Save or skip|At least|This session already has a playoff|Submitted results|Playoff)/.test(detail)) return detail;
  if (detail === "Score entry is temporarily unavailable.") return "This play tool is temporarily unavailable.";
  if (detail === "Live sessions are temporarily unavailable. Please try again later.") return "This play tool is temporarily unavailable.";
  if (status === 403) return "This organizer link can’t make changes to this session.";
  if (status === 404) return "We couldn’t find this session.";
  if (status === 409) return "This session changed. Refresh the page and try again.";
  if (status === 429) return "Please wait a moment and try again.";
  return "We couldn’t complete that request. Please try again.";
}

export default function PublicGeneratorStandings({ apiBase, clubId, sessionKey, shared = false }: Props) {
  const sessionSegment = shared ? "shared" : "sessions";
  const apiSegment = shared ? "shared-play-generators" : "play-generators";
  const router = useRouter();
  const [editToken, setEditToken] = useState("");
  const [session, setSession] = useState<Session | null>(null);
  const [message, setMessage] = useState("Loading standings…");
  const [busy, setBusy] = useState(false);

  async function loadSession(): Promise<void> {
    if (!apiBase) {
      setMessage("Standings are temporarily unavailable. Please try again.");
      return;
    }
    try {
      const response = await fetch(
        apiUrl(apiBase, `/clubs/${encodeURIComponent(clubId)}/${apiSegment}/sessions/${encodeURIComponent(sessionKey)}`),
        { cache: "no-store" }
      );
      const payload = await response.json().catch(() => null);
      if (!response.ok) {
        if (shared && response.status === 403) {
          forgetGeneratorEditToken(clubId, sessionKey, true);
          setEditToken("");
        }
        throw new UserFacingError(requestErrorMessage(response.status, payload?.detail));
      }
      if (payload?.session?.generator_kind !== "round_robin") throw new UserFacingError("This session doesn’t include round-robin standings.");
      setSession(payload.session as Session);
      setMessage("");
    } catch (error) {
      setMessage(requestFailureMessage(error, "We couldn’t load the standings. Please try again."));
    }
  }

  useEffect(() => {
    const hash = new URLSearchParams(window.location.hash.replace(/^#/, ""));
    const discovered = hash.get("edit") || readGeneratorEditToken(clubId, sessionKey, shared);
    const remembered = Boolean(discovered) && rememberGeneratorEditToken(clubId, sessionKey, discovered, shared);
    setEditToken(discovered);
    if (hash.has("edit") && remembered) window.history.replaceState({}, "", `${window.location.pathname}${window.location.search}`);
    void loadSession();
  }, [apiBase, clubId, sessionKey, shared]);

  const livePools = session?.status === "active" && session.world_cup?.pools?.some(pool => pool.managerId);
  useEffect(() => {
    if ((!shared || editToken) && (!livePools || busy)) return;
    const timer = setInterval(() => { void loadSession(); }, 15000);
    return () => clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shared, editToken, apiBase, clubId, sessionKey, livePools, busy]);

  async function updateSession(action: "advance" | "complete", cupAction?: CupAction): Promise<void> {
    if (!apiBase || !editToken || !session) return;
    setBusy(true);
    setMessage("");
    try {
      const response = await fetch(
        apiUrl(apiBase, `/clubs/${encodeURIComponent(clubId)}/${apiSegment}/sessions/${encodeURIComponent(sessionKey)}/${action}`),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ edit_token: editToken, expected_version: shared ? String(session.version) : Number(session.version), idempotency_key: operationKey(`standings-${action}`), ...(cupAction ? { world_cup: cupAction } : {}) })
        }
      );
      const payload = await response.json().catch(() => null);
      if (!response.ok) {
        if (shared && response.status === 403) {
          forgetGeneratorEditToken(clubId, sessionKey, true);
          setEditToken("");
        }
        throw new UserFacingError(requestErrorMessage(response.status, payload?.detail));
      }
      const next = payload?.session as Session | undefined;
      if (!next) throw new UserFacingError("We couldn’t confirm the next round. Refresh the page and try again.");
      setSession(next);
      if (cupAction?.action === "review" || cupAction?.action === "resolve") return;
      if (next.status === "completed") {
        setMessage("Session completed.");
        return;
      }
      const nextRound = Number(next.current_round_number || 1);
      router.push(`/clubs/${clubId}/round-robin-generator/${sessionSegment}/${encodeURIComponent(sessionKey)}/rounds/${nextRound}`);
      router.refresh();
    } catch (error) {
      setMessage(requestFailureMessage(error, "We couldn’t continue the session. Please try again."));
    } finally {
      setBusy(false);
    }
  }

  async function startPlayoff(format: PlayoffFormat): Promise<void> {
    if (!apiBase || !editToken || !session || busy) return;
    setBusy(true);
    setMessage("");
    try {
      const response = await fetch(
        apiUrl(apiBase, `/clubs/${encodeURIComponent(clubId)}/${apiSegment}/sessions/${encodeURIComponent(sessionKey)}/playoff`),
        { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({
          edit_token: editToken, expected_version: shared ? String(session.version) : Number(session.version), playoff_format: format,
          idempotency_key: `generator-playoff:${sessionKey}:${session.version}:${format}`,
        }) }
      );
      const payload = await response.json().catch(() => null);
      if (!response.ok) {
        if (shared && response.status === 403) {
          forgetGeneratorEditToken(clubId, sessionKey, true);
          setEditToken("");
        }
        throw new UserFacingError(requestErrorMessage(response.status, payload?.detail));
      }
      if (!payload?.session) throw new UserFacingError("We couldn’t confirm the playoff. Refresh the page and try again.");
      setSession(payload.session as Session);
      router.push(`/clubs/${clubId}/round-robin-generator/${sessionSegment}/${encodeURIComponent(sessionKey)}/rounds/${payload.session.current_round_number}`);
      router.refresh();
    } catch (error) {
      setMessage(requestFailureMessage(error, "We couldn’t start the playoff. Please try again."));
    } finally { setBusy(false); }
  }

  async function submitResults(organizerName: string, matchDate: string): Promise<void> {
    if (!apiBase || !editToken || !session) throw new Error("Use the organizer link to submit this session.");
    const response = await fetch(
      apiUrl(apiBase, `/clubs/${encodeURIComponent(clubId)}/${apiSegment}/sessions/${encodeURIComponent(sessionKey)}/submit`),
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ edit_token: editToken, idempotency_key: `generator-submit:${sessionKey}`, expected_version: shared ? String(session.version) : Number(session.version), organizer_name: organizerName, match_date: matchDate })
      }
    );
    const payload = await response.json().catch(() => null);
    if (!response.ok) throw new UserFacingError(requestErrorMessage(response.status, payload?.detail));
    if (!payload?.session) throw new Error("Could not confirm submission. Please try again.");
    setSession(payload.session as Session);
    setMessage("");
  }

  if (!session) return <article style={cardStyle}><h1>Round-Robin standings</h1><p>{message}</p></article>;

  const scoringMode = session.scoring_mode || session.event.scoringMode || "scored";
  const currentRound = Number(session.current_round_number || session.event.currentRoundNumber || 1);
  const totalRounds = Number(session.total_rounds || session.event.totalRounds || 1);
  const currentStatus = session.event.rounds?.find((row) => row.number === currentRound)?.status || "";
  const cup = session.world_cup;
  const moneyball = Boolean(session.moneyball);
  const moneyballDone = session.moneyball?.completedGames === session.moneyball?.totalGames;
  const sortMode = session.standings_sort || session.event.standingsSort || "wins";
  const visibleRounds = (session.event.rounds || []).filter((row) => row.number <= currentRound);
  const resultsLocked = Boolean(session.submission) || Boolean(session.results_locked);
  const canManage = Boolean(editToken) && scoringMode === "scored" && !resultsLocked;
  const canContinue = canManage && !cup && !((moneyball || session.round_robin_hub_id) && session.status === "completed") && (session.status === "active" || (!session.event.playoff && session.status === "completed")) && ["saved", "skipped"].includes(currentStatus);
  const untouchedHubBoundary = hubAutoAdvanceBoundary(session.event) !== null;
  const canFinish = canManage && !cup && (!moneyball || moneyballDone) && !session.event.playoff && session.status === "active" && (untouchedHubBoundary || (canContinue && visibleRounds.every((row) => ["saved", "skipped"].includes(row.status))));
  const nextLabel = session.event.rounds?.find(row => row.number === currentRound + 1)?.label;
  const continueLabel = moneyball && moneyballDone ? "Finish Moneyball" : session.event.playoff
    ? currentRound >= totalRounds ? "Finish session" : `Continue to ${nextLabel || `Round ${currentRound + 1}`}`
    : session.status === "completed" ? `Keep playing · Round ${currentRound + 1}` : "Next scheduled round";

  if (scoringMode === "unscored") {
    return <article style={cardStyle}><h1>{session.title}</h1><p>This unscored Round-Robin does not use standings.</p><Link href={`/clubs/${clubId}/round-robin-generator/${sessionSegment}/${encodeURIComponent(sessionKey)}/rounds/${currentRound}`}>Return to current round</Link></article>;
  }

  return (
    <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr)", minWidth: 0, gap: "1rem" }}>
      <article style={{ ...cardStyle, background: "#f8fafc" }}>
        <p style={{ margin: "0 0 0.4rem" }}><Link href={`/clubs/${clubId}/round-robin-generator`}>← Round-Robin Generator</Link></p>
        <h1 style={{ margin: "0 0 0.35rem" }}>{session.title} standings</h1>
        <p style={{ margin: 0, color: "#475569" }}>{playFormatLabel(session.play_format)} · {cup ? "World Cup" : standingsSortLabel(sortMode)} · {sessionStatusLabel(session.status)} · {session.submission?.status !== "approved" ? `${session.rating_mode === "rated" ? "Rated" : "Unrated"} · ` : ""}{generatorResultLabel(session.submission)}</p>
              <GeneratorSessionDetails key={sessionKey} apiBase={apiBase} clubId={clubId} sessionKey={sessionKey} session={session} ownerToken={shared ? undefined : editToken} locked={resultsLocked} disabled={busy} scored={scoringMode === "scored"} onSaved={setSession} />
      </article>
      <PublicControls navigation resetKey={String(currentRound)} context={`${sessionStatusLabel(session.status)} · ${standingsSortLabel(sortMode)}`}>
{shared || editToken ? <GeneratorSharing poolEvent={!!cup} apiBase={apiBase} clubId={clubId} sessionKey={sessionKey} version={session.version} ownerToken={shared ? undefined : editToken} shared={shared} locked={resultsLocked} disabled={busy} onChanged={loadSession} /> : null}
      <nav aria-label="Round-Robin session navigation" style={{ ...cardStyle, display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
        <Link href={`/clubs/${clubId}/round-robin-generator/${sessionSegment}/${encodeURIComponent(sessionKey)}/rounds/${currentRound}`} style={linkButton}>{cup ? "View pools and scores" : "Current round"}</Link>
        {!cup && visibleRounds.map((row) => <Link key={row.number} href={`/clubs/${clubId}/round-robin-generator/${sessionSegment}/${encodeURIComponent(sessionKey)}/rounds/${row.number}`} style={linkButton}>{row.label || `Round ${row.number}`}{row.status === "skipped" ? " · Skipped" : ""}</Link>)}
      </nav>
      {!cup && !moneyball ? <GeneratorPlayoff event={session.event} options={session.playoff_options} canManage={Boolean(editToken)} locked={resultsLocked} busy={busy} onStart={startPlayoff} roundHref={round => `/clubs/${clubId}/round-robin-generator/${sessionSegment}/${encodeURIComponent(sessionKey)}/rounds/${round}`} /> : null}
      </PublicControls>

      {session.status === "completed" || session.submission ? (
        <div style={{ display: "grid", gap: "0.5rem" }}>
          <GeneratorSubmission ratingMode={session.rating_mode || "unrated"} submission={session.submission} canSubmit={!shared && !resultsLocked && session.status === "completed" && Boolean(editToken)} defaultDate={session.created_at} onSubmit={submitResults} />
          {session.submission ? <button type="button" onClick={() => void loadSession()} style={{ ...linkButton, cursor: "pointer", justifySelf: "start", background: "white" }}>Refresh approval status</button> : null}
        </div>
      ) : null}
      {session.round_robin_hub_id ? <p role="status">Standings include completed rounds only. Scores from a partly finished round remain pending.</p> : null}
      {cup ? <WorldCupStandings key={session.version} view={cup} busy={busy}
        onAction={canManage && session.status === "active" ? change => void updateSession("advance", change) : undefined} />
        : <PlayGeneratorStandingsTable rows={session.standings || []} sortMode={sortMode} title={session.event.playoff ? "Round-robin standings" : undefined} />}
      <GeneratorMoneyball value={session.moneyball} />
      {moneyball ? <GeneratorMoneyballExpectations rows={session.event.moneyballExpectations} locked format={session.event.moneyball} /> : null}
      {!cup && session.status === "completed" ? (
        <article style={{ ...cardStyle, background: "#ecfdf5", borderColor: "#86efac" }}>
          <h2 style={{ marginTop: 0 }}>Final standings</h2>
          <p style={{ marginBottom: 0, color: "#166534" }}>
            The cumulative standings are preserved above.
          </p>
        </article>
      ) : null}
      {canContinue || canFinish ? (
        <article style={cardStyle}>
          <h2 style={{ marginTop: 0 }}>{session.status === "completed" ? "Keep playing" : untouchedHubBoundary ? "Finish session" : continueLabel}</h2>
          <p style={{ color: "#475569" }}>{cup ? "Play each scheduled round, then review the completed standings." : untouchedHubBoundary ? "The next round is queued. You can finish now before any of its matches are assigned." : session.event.playoff ? "Save each playoff game, then continue to the final or finish the session." : moneyball ? "Play the complete fixed rotation, then finish Moneyball to confirm the payout." : "Play as many rounds as you like. Finish the session when you’re ready to submit results."}</p>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem" }}>
            {canContinue ? <button type="button" onClick={() => void updateSession("advance")} disabled={busy} style={primaryButton}>{busy ? "Working…" : continueLabel}</button> : null}
            {canFinish && !moneyball ? <button type="button" onClick={() => void updateSession("complete")} disabled={busy} style={{ ...linkButton, cursor: "pointer", background: "white" }}>Finish session</button> : null}
          </div>
        </article>
      ) : null}
      {message ? <p role="status">{message}</p> : null}
    </div>
  );
}
