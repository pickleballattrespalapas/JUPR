"use client";

import { WorldCupPools } from "@/components/WorldCupPools";
import type { CupView } from "@/lib/worldCup";

import GeneratorMoneyballExpectations, { type MoneyballExpectation, type MoneyballExpectationFormat } from "@/components/GeneratorMoneyballExpectations";


import { GeneratorScoreValidationError, refreshedScoreDraft, submittedScoreRows, rememberScoreSave, storedScoreSave, type PendingScoreSave } from "@/lib/generatorScoreDraft";

import GeneratorRatingReview from "@/components/GeneratorRatingReview";
import GeneratorSessionDetails from "@/components/GeneratorSessionDetails";
import GeneratorSharing from "@/components/GeneratorSharing";
import { hubAutoAdvanceBoundary, hubPreparedRoundLimit } from "@/lib/hubAutoAdvanceBoundary";

import SearchablePlayerSelect from "@/components/SearchablePlayerSelect";
import GeneratorDepartures from "@/components/GeneratorDepartures";
import GeneratorRoundSchedule from "@/components/GeneratorRoundSchedule";
import GeneratorLateArrivals from "@/components/GeneratorLateArrivals";

import Link from "next/link";
import { useEffect, useEffectEvent, useMemo, useRef, useState, type MouseEvent } from "react";
import { useRouter } from "next/navigation";
import { ConfirmAction } from "@/components/ConfirmAction";
import GeneratorSubmission, { type GeneratorSubmissionStatus } from "@/components/GeneratorSubmission";
import { actionSuccess, actionUncertain, type ActionCompletion } from "@/components/interaction";
import { swapRosterPositions } from "@/lib/playGeneratorRoster.mjs";
import { useAdminSession } from "@/lib/useAdminSession";

type GeneratorKind = "round_robin" | "ladder";
type ScoringMode = "scored" | "unscored";
type PlayFormat = "singles" | "doubles" | "doubles_singles";
type RosterAction = "add" | "remove" | "substitute" | "swap" | "reorder";

type Participant = {
  id: string;
  name: string;
  player_id?: number | null;
  roster_order?: number;
  active_from_round?: number;
  inactive_from_round?: number | null;
  inactive_rounds?: number[];
  substitutes_for?: string;
};

type MatchRow = {
  courtLabel?: string;
  id: string;
  label?: string;
  round?: number;
  court?: number;
  miniRound?: number;
  sideA?: string[];
  sideB?: string[];
  teamA?: string[];
  teamB?: string[];
  scoreA?: number | null;
  scoreB?: number | null;
  status?: string;
  sourceMatchIds?: string[];
  playFormat?: "singles" | "doubles";
};

type RoundRow = {
  number: number;
  generationPending?: boolean;
  stage?: string;
  label?: string;
  status: "preview" | "active" | "saved" | "played" | "skipped" | string;
  matches?: MatchRow[];
  courts?: Array<{
    courtNumber: number;
    participantIds?: string[];
    matches?: MatchRow[];
  }>;
  byeParticipantIds?: string[];
  warnings?: string[];
  formatCounts?: { doubles?: number; singles?: number };
  skipReason?: string | null;
};

type GeneratorEvent = {
  moneyballExpectations?: MoneyballExpectation[];
  moneyball?: MoneyballExpectationFormat;
  name: string;
  playoff?: { format: string };
  generatorKind: GeneratorKind;
  eventFormat?: "standard" | "moneyball_expectations" | "world_cup";
  worldCup?: { finalPools?: unknown[] };
  playFormat: PlayFormat;
  scoringMode?: ScoringMode;
  status: string;
  currentRoundNumber: number;
  totalRounds: number;
  courtCount?: number;
  participants: Participant[];
  rounds: RoundRow[];
  perfectRotation?: boolean;
  adaptiveFromRound?: number | null;
  rosterRevisions?: Array<Record<string, unknown>>;
  hubAssignedMatchIds?: string[];
  roundRobinHubId?: string;
  hubAutoAdvancedFromRound?: number;
  hubPreparedThroughRound?: number;
};

type GeneratorSession = {
  world_cup?: CupView;
  capabilities?: { can_manage: boolean; can_score: boolean; unavailable_reason: string | null };
  round_robin_hub_id?: string | null;
  submission?: GeneratorSubmissionStatus | null;
  created_at?: string;
  rating_mode?: "rated" | "unrated";
  session_key: string;
  title: string;
  status: string;
  version: string;
  generator_kind: GeneratorKind;
  play_format: PlayFormat;
  scoring_mode?: ScoringMode;
  current_round_number?: number | null;
  total_rounds?: number | null;
  event: GeneratorEvent;
  official_publish?: {
    published_match_ids?: string[];
    published_at?: string | null;
  };
};

type DetailResponse = {
  ok: boolean;
  session: GeneratorSession;
};

type MutationResponse = {
  ok: boolean;
  session?: GeneratorSession;
  published_count?: number;
};

type SkipRoundRequest = {
  skipBody: {
    reason: string;
    expected_version: string;
    idempotency_key: string;
  };
  advanceIdempotencyKey: string;
};


class ApiRequestError extends Error {
  readonly status: number;
  readonly detail: unknown;

  constructor(message: string, status: number, detail: unknown) {
    super(message);
    this.name = "ApiRequestError";
    this.status = status;
    this.detail = detail;
  }
}

type Props = {
  apiBase: string | null;
  clubId: string;
  generatorKind: GeneratorKind;
  sessionKey: string;
  roundNumber: number;
  embedded?: boolean;
  onNavigate?: (target: { view: "round" | "standings"; roundNumber?: number }) => void;
  onSessionChanged?: () => void;
  refreshKey?: string | number;
};

const cardStyle = {
  border: "1px solid #e2e8f0",
  borderRadius: "14px",
  padding: "1rem",
  background: "white"
};

const inputStyle = {
  width: "100%",
  boxSizing: "border-box" as const,
  padding: "0.55rem",
  border: "1px solid #cbd5e1",
  borderRadius: "8px",
  font: "inherit"
};

const primaryButton = {
  border: 0,
  borderRadius: "999px",
  padding: "0.65rem 1rem",
  background: "#0f172a",
  color: "white",
  fontWeight: 800,
  cursor: "pointer"
};

const secondaryButton = {
  border: "1px solid #cbd5e1",
  borderRadius: "999px",
  padding: "0.55rem 0.85rem",
  background: "white",
  color: "#0f172a",
  fontWeight: 800,
  cursor: "pointer"
};

function generatorSlug(kind: GeneratorKind): string {
  return kind === "round_robin" ? "round-robin-generator" : "ladder-generator";
}

function generatorTitle(kind: GeneratorKind): string {
  return kind === "round_robin" ? "Round-Robin Generator" : "Ladder Generator";
}

function playFormatLabel(playFormat: PlayFormat | string): string {
  if (playFormat === "singles") return "Singles";
  if (playFormat === "doubles_singles") return "Doubles + Singles Mix";
  return "Doubles";
}

function matchFormatLabel(match: MatchRow, eventFormat: PlayFormat): string {
  if (match.playFormat === "singles" || match.playFormat === "doubles") {
    return playFormatLabel(match.playFormat);
  }
  const sideSize = (match.sideA || match.teamA || []).length;
  return playFormatLabel(sideSize === 1 ? "singles" : eventFormat === "doubles_singles" ? "doubles" : eventFormat);
}

function apiUrl(apiBase: string, path: string): string {
  return `${apiBase.replace(/\/$/, "")}${path}`;
}

function operationKey(action: string): string {
  const suffix =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  return `${action}-${suffix}`;
}

function apiErrorMessage(detail: unknown, status: number): string {
  if (typeof detail === "string" && detail.trim()) return detail;
  if (detail && typeof detail === "object" && "message" in detail) {
    const message = String((detail as { message?: unknown }).message || "").trim();
    if (message) return message;
  }
  return `API error (${status})`;
}

function isUncertainRequestError(error: unknown): boolean {
  if (!(error instanceof ApiRequestError)) return true;
  if (error.status >= 500 || [408, 425, 429].includes(error.status)) return true;
  if (!error.detail || typeof error.detail !== "object") return false;
  const detail = error.detail as {
    code?: unknown;
    kind?: unknown;
    recovery_required?: unknown;
  };
  return (
    detail.code === "RECOVERY_REQUIRED" ||
    detail.kind === "uncertain" ||
    detail.recovery_required === true
  );
}

function flattenMatches(round: RoundRow | null): MatchRow[] {
  if (!round) return [];
  if (round.matches?.length) return round.matches;
  return (round.courts || []).flatMap((court) => court.matches || []);
}

function participantMap(event: GeneratorEvent): Map<string, Participant> {
  return new Map((event.participants || []).map((participant) => [participant.id, participant]));
}

function sideIds(match: MatchRow, side: "A" | "B"): string[] {
  return side === "A"
    ? match.sideA || match.teamA || []
    : match.sideB || match.teamB || [];
}

function sideLabel(match: MatchRow, side: "A" | "B", participants: Map<string, Participant>): string {
  return sideIds(match, side)
    .map((id) => participants.get(String(id))?.name || String(id))
    .join(" / ");
}

function scoreKey(matchId: string, side: "a" | "b"): string {
  return `${matchId}:${side}`;
}

function roundPath(kind: GeneratorKind, sessionKey: string, round: number): string {
  return `/admin/${generatorSlug(kind)}/sessions/${encodeURIComponent(sessionKey)}/rounds/${round}`;
}

function standingsPath(sessionKey: string): string {
  return `/admin/round-robin-generator/sessions/${encodeURIComponent(sessionKey)}/standings`;
}

function roundStandings(
  round: RoundRow,
  participants: Map<string, Participant>
): Array<{
  participantId: string;
  name: string;
  wins: number;
  losses: number;
  pointsFor: number;
  pointsAgainst: number;
  differential: number;
}> {
  const stats = new Map<
    string,
    {
      participantId: string;
      name: string;
      wins: number;
      losses: number;
      pointsFor: number;
      pointsAgainst: number;
      differential: number;
    }
  >();
  for (const match of flattenMatches(round)) {
    if (match.status === "not_played" || match.scoreA == null || match.scoreB == null) continue;
    const scoreA = Number(match.scoreA);
    const scoreB = Number(match.scoreB);
    for (const id of sideIds(match, "A")) {
      const row = stats.get(id) || {
        participantId: id,
        name: participants.get(id)?.name || id,
        wins: 0,
        losses: 0,
        pointsFor: 0,
        pointsAgainst: 0,
        differential: 0
      };
      row.pointsFor += scoreA;
      row.pointsAgainst += scoreB;
      row.differential += scoreA - scoreB;
      if (scoreA > scoreB) row.wins += 1;
      else row.losses += 1;
      stats.set(id, row);
    }
    for (const id of sideIds(match, "B")) {
      const row = stats.get(id) || {
        participantId: id,
        name: participants.get(id)?.name || id,
        wins: 0,
        losses: 0,
        pointsFor: 0,
        pointsAgainst: 0,
        differential: 0
      };
      row.pointsFor += scoreB;
      row.pointsAgainst += scoreA;
      row.differential += scoreB - scoreA;
      if (scoreB > scoreA) row.wins += 1;
      else row.losses += 1;
      stats.set(id, row);
    }
  }
  return [...stats.values()].sort(
    (left, right) =>
      right.wins - left.wins ||
      right.differential - left.differential ||
      right.pointsFor - left.pointsFor ||
      left.name.localeCompare(right.name)
  );
}

export default function GeneratorRoundRunner({
  apiBase,
  clubId,
  generatorKind,
  sessionKey,
  roundNumber,
  embedded = false,
  onNavigate,
  onSessionChanged,
  refreshKey
}: Props) {
  const router = useRouter();
  const { accessToken } = useAdminSession();
  const [session, setSession] = useState<GeneratorSession | null>(null);
  const [scores, setScores] = useState<Record<string, string>>({});
  const [editingSavedScores, setEditingSavedScores] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [skipReason, setSkipReason] = useState("");
  const [rosterAction, setRosterAction] = useState<RosterAction>("add");
  const [selectedParticipant, setSelectedParticipant] = useState("");
  const [departingParticipants, setDepartingParticipants] = useState<string[]>([]);
  const [firstSwapParticipant, setFirstSwapParticipant] = useState("");
  const [secondSwapParticipant, setSecondSwapParticipant] = useState("");
  const [newPlayerName, setNewPlayerName] = useState("");
  const [arrivalRatingReady, setArrivalRatingReady] = useState(false);
  const [newPlayerId, setNewPlayerId] = useState("");
  const [substituteScope, setSubstituteScope] = useState<"round" | "rest">("rest");
  const [rosterOrder, setRosterOrder] = useState<string[]>([]);
  const skipDestinationRef = useRef<number | "completed" | null>(null);
  const context = JSON.stringify([apiBase, clubId, sessionKey, roundNumber, generatorKind]);
  const mountedRef = useRef(false);
  const contextRef = useRef(context);
  const generationRef = useRef(0);
  const sessionLoadRef = useRef<AbortController | null>(null);
  const appliedSessionRef = useRef<GeneratorSession | null>(null);
  const writeInFlightRef = useRef(false);
  const scoreSaveInFlightRef = useRef(false);
  const pendingScoreSaveRef = useRef<PendingScoreSave | null>(null);
  const [pendingScoreSave, setPendingScoreSave] = useState<PendingScoreSave | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    contextRef.current = context;
    appliedSessionRef.current = null;
    const pending = storedScoreSave(context);
    pendingScoreSaveRef.current = pending;
    setPendingScoreSave(pending);
    setSession(null);
    setScores({});
    setEditingSavedScores(false);
    setSkipReason("");
    setSelectedParticipant("");
    setDepartingParticipants([]);
    setFirstSwapParticipant("");
    setSecondSwapParticipant("");
    setNewPlayerName("");
    setNewPlayerId("");
    setRosterOrder([]);
    setMessage(null);
    writeInFlightRef.current = false;
    scoreSaveInFlightRef.current = false;
    return () => {
      mountedRef.current = false;
      generationRef.current += 1;
      sessionLoadRef.current?.abort();
      sessionLoadRef.current = null;
    };
  }, [context]);

  function currentContext(generation = generationRef.current): boolean {
    return mountedRef.current && contextRef.current === context && generationRef.current === generation;
  }

  function retainScoreSave(request: PendingScoreSave | null, expected?: PendingScoreSave): void {
    pendingScoreSaveRef.current = request;
    setPendingScoreSave(request);
    rememberScoreSave(context, request, expected);
  }

  function navigate(path: string, replace = false): void {
    if (onNavigate) {
      const round = path.match(/\/rounds\/(\d+)$/);
      if (round) { onNavigate({ view: "round", roundNumber: Number(round[1]) }); return; }
      if (path.endsWith("/standings")) { onNavigate({ view: "standings" }); return; }
    }
    if (replace) router.replace(path); else router.push(path);
  }

  function notifySessionChanged(): void {
    // Mutation responses already contain the fresh session. Only the embedded
    // workspace needs notification; a route refresh repeats unrelated loaders.
    if (embedded) onSessionChanged?.();
  }

  function captureSessionNavigation(click: MouseEvent<HTMLDivElement>): void {
    if (!onNavigate || click.button !== 0 || click.metaKey || click.ctrlKey || click.shiftKey || click.altKey) return;
    const anchor = (click.target as Element).closest?.("a");
    const href = anchor?.getAttribute("href") || "";
    if (!href.startsWith(`/admin/${generatorSlug(generatorKind)}/sessions/${encodeURIComponent(sessionKey)}/`)) return;
    click.preventDefault();
    click.stopPropagation();
    navigate(href);
  }

  async function requestJson<T>(path: string, options?: RequestInit): Promise<T> {
    if (!apiBase) throw new ApiRequestError("Missing API base URL.", 400, "local_configuration");
    if (!accessToken) throw new ApiRequestError("Sign in before managing this session.", 401, "local_authentication");
    const generation = generationRef.current;
    const writing = Boolean(options?.method && options.method !== "GET");
    if (writing && writeInFlightRef.current) throw new ApiRequestError("Another action is still being saved.", 409, "local_in_flight");
    const pending = pendingScoreSaveRef.current;
    if (writing && pending && (pending.path !== path || pending.body !== options?.body)) {
      throw new ApiRequestError("Retry the pending score save before starting another action.", 409, "pending_score_save");
    }
    if (writing) {
      writeInFlightRef.current = true;
      sessionLoadRef.current?.abort();
      sessionLoadRef.current = null;
    }
    try {
      const headers = new Headers(options?.headers);
      headers.set("Authorization", `Bearer ${accessToken}`);
      if (options?.body) headers.set("Content-Type", "application/json");
      const response = await fetch(apiUrl(apiBase, path), {
        ...options,
        headers,
        cache: "no-store"
      });
      const payload = await response.json().catch(() => null);
      if (!currentContext(generation)) throw new DOMException("Request context changed", "AbortError");
      if (options?.signal?.aborted) throw new DOMException("Request aborted", "AbortError");
      if (!response.ok) {
        const detail = payload?.detail;
        throw new ApiRequestError(apiErrorMessage(detail, response.status), response.status, detail);
      }
      if (options?.method && options.method !== "GET") onSessionChanged?.();
      return payload as T;
    } finally {
      if (writing && currentContext(generation)) writeInFlightRef.current = false;
    }
  }

  function applySession(next: GeneratorSession, preserveDraftScores = false): void {
    if (!currentContext()) return;
    const previous = appliedSessionRef.current;
    const previousRound = previous?.event.rounds.find(row => row.number === roundNumber) || null;
    const requestedRound = next.event.rounds.find(row => row.number === roundNumber) || null;
    appliedSessionRef.current = next;
    setSession(next);
    if (next.event.eventFormat === "moneyball_expectations") setRosterAction("substitute");
    if (!preserveDraftScores) setEditingSavedScores(false);
    setScores(current => refreshedScoreDraft(flattenMatches(previousRound), flattenMatches(requestedRound), current, preserveDraftScores));
    const ordered = [...next.event.participants]
      .sort(
        (left, right) =>
          Number(left.roster_order || 0) - Number(right.roster_order || 0)
      )
      .map((row) => row.id);
    setRosterOrder(ordered);
    setDepartingParticipants(current => current.filter(id => next.event.participants.some(player =>
      player.id === id && (!player.inactive_from_round || player.inactive_from_round > next.event.currentRoundNumber + 1)
    )));
  }

  async function submitResults(organizerName: string, matchDate: string): Promise<void> {
    const generation = generationRef.current;
    if (!session) return;
    const payload = await requestJson<MutationResponse>(
      `/admin/clubs/${encodeURIComponent(clubId)}/play-generators/sessions/${encodeURIComponent(sessionKey)}/submit`,
      { method: "POST", body: JSON.stringify({ expected_version: session.version, organizer_name: organizerName, match_date: matchDate }) }
    );
    if (!currentContext(generation)) throw new DOMException("Request context changed", "AbortError");
    if (!payload.session) throw new Error("Could not confirm submission. Please try again.");
    applySession(payload.session);
  }

  async function loadSession(): Promise<boolean> {
    if (!accessToken) return false;
    sessionLoadRef.current?.abort();
    const controller = new AbortController();
    sessionLoadRef.current = controller;
    const generation = generationRef.current;
    const isCurrentLoad = () => currentContext(generation) && sessionLoadRef.current === controller && !controller.signal.aborted;
    setBusy(true);
    setMessage(null);
    try {
      const payload = await requestJson<DetailResponse>(
        `/admin/clubs/${encodeURIComponent(clubId)}/play-generators/sessions/${encodeURIComponent(
          sessionKey
        )}`,
        { signal: controller.signal }
      );
      if (!isCurrentLoad()) return false;
      if (payload.session.generator_kind !== generatorKind) {
        throw new Error("This session belongs to the other generator module.");
      }
      applySession(payload.session, true);
      const hasRequested = payload.session.event.rounds.some((row) => row.number === roundNumber)
        && (!payload.session.round_robin_hub_id || roundNumber <= hubPreparedRoundLimit(payload.session.event));
      if (!hasRequested) {
        navigate(
          roundPath(
            generatorKind,
            sessionKey,
            payload.session.current_round_number || 1
          ), true
        );
      }
      return true;
    } catch (error) {
      if (isCurrentLoad()) setMessage(error instanceof Error ? error.message : "Unable to load the session.");
      return false;
    } finally {
      if (isCurrentLoad()) {
        sessionLoadRef.current = null;
        setBusy(false);
      }
    }
  }

  useEffect(() => {
    void loadSession();
    return () => { sessionLoadRef.current?.abort(); sessionLoadRef.current = null; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [accessToken, context]);

  const event = session?.event || null;
  const participants = useMemo(
    () => (event ? participantMap(event) : new Map<string, Participant>()),
    [event]
  );
  const round =
    event?.rounds.find((row) => Number(row.number) === Number(roundNumber)) || null;
  const matches = flattenMatches(round);
  const isCurrent =
    Boolean(event) && Number(event?.currentRoundNumber || 1) === Number(roundNumber);
  const visibleRoundLimit = session?.round_robin_hub_id ? hubPreparedRoundLimit(event) : Number(event?.currentRoundNumber || 1);
  const scoringMode: ScoringMode = session?.scoring_mode || event?.scoringMode || "scored";
  const scoredSession = scoringMode === "scored";
  const resultsLocked = Boolean(session?.submission || session?.official_publish?.published_at || session?.official_publish?.published_match_ids?.length);
  const canManage = Boolean(accessToken) && !resultsLocked && session?.capabilities?.can_manage !== false;
  const worldCup = event?.eventFormat === "world_cup";
  const reviewCup = worldCup && event.rounds.every(row => row.status === "saved");
  const batchDepartures = !worldCup && generatorKind === "round_robin" && !session?.round_robin_hub_id && event?.eventFormat !== "moneyball_expectations";
  const canScore = canManage && session?.capabilities?.can_score !== false;
  const canEditRound =
    canScore && !round?.generationPending &&
    session?.status === "active" &&
    (!session?.round_robin_hub_id || isCurrent) &&
    (isCurrent || (generatorKind === "round_robin" && !event?.playoff)) &&
    round?.status === "active";
  const canEditSavedScores =
    !(worldCup && round?.stage === "pool" && event.worldCup?.finalPools) &&
    canScore && scoredSession && round?.status === "saved" &&
    (!session?.round_robin_hub_id || roundNumber <= Number(event?.currentRoundNumber || 1)) &&
    (session?.status === "active" || session?.status === "completed") &&
    (isCurrent || (generatorKind === "round_robin" && !event?.playoff));
  const editingScores = canEditSavedScores && editingSavedScores;
  const canClearSavedRound = !worldCup && canScore && generatorKind === "round_robin" && round?.status === "saved" && !event?.playoff && event?.eventFormat !== "moneyball_expectations";
  const canReopenRound = !worldCup && canManage && !session?.round_robin_hub_id && !event?.playoff && generatorKind === "round_robin" && round?.status === "skipped";
  const hasOtherOpenRound = event?.rounds.some(row => row.status === "active" && row.number !== event.currentRoundNumber) ?? false;
  const canFinishSession = !worldCup && canManage && (event?.eventFormat !== "moneyball_expectations" || event.rounds.every(row => row.status === "saved")) && !event?.playoff && generatorKind === "round_robin" && session?.status === "active" && isCurrent && !hasOtherOpenRound && (!session?.round_robin_hub_id || ((["saved", "played", "skipped"].includes(round?.status || "") || hubAutoAdvanceBoundary(event) !== null) && !event?.hubAssignedMatchIds?.length));
  const draftScoreCount = scoredSession ? matches.reduce((count, match) => count + (["a", "b"] as const)
    .filter(side => {
      const saved = side === "a" ? match.scoreA : match.scoreB;
      return (scores[scoreKey(match.id, side)] ?? "") !== (saved == null ? "" : String(saved));
    }).length, 0) : 0;
  const anyDraftScore = draftScoreCount > 0;
  const previousRefreshKey = useRef(refreshKey);
  const deferredRefreshRef = useRef(false);
  const reloadWhenClean = useEffectEvent(() => { void loadSession(); });
  useEffect(() => {
    if (previousRefreshKey.current !== refreshKey) {
      previousRefreshKey.current = refreshKey;
      if (refreshKey !== undefined) deferredRefreshRef.current = true;
    }
    if (deferredRefreshRef.current && !busy && !editingSavedScores && !anyDraftScore && !pendingScoreSave) {
      deferredRefreshRef.current = false;
      reloadWhenClean();
    }
  }, [refreshKey, busy, editingSavedScores, anyDraftScore, pendingScoreSave]);
  const results = round ? roundStandings(round, participants) : [];
  const byeNames = (round?.byeParticipantIds || [])
    .map((id) => participants.get(id)?.name || id)
    .join(", ");

  async function runMutation(path: string, body: Record<string, unknown>, preserveDraftScores = false): Promise<GeneratorSession> {
    const generation = generationRef.current;
    const payload = await requestJson<MutationResponse>(path, {
      method: "POST",
      body: JSON.stringify({
        ...body,
        expected_version: session?.version || "",
        idempotency_key: operationKey(String(body.action || path.split("/").pop() || "mutation"))
      })
    });
    if (!currentContext(generation)) throw new DOMException("Request context changed", "AbortError");
    if (!payload.session) throw new Error("The operation completed without a refreshed session.");
    applySession(payload.session, preserveDraftScores);
    return payload.session;
  }

  async function saveRound(): Promise<void> {
    if (!session || !round || (!canScore && !pendingScoreSaveRef.current) || scoreSaveInFlightRef.current || writeInFlightRef.current) return;
    const generation = generationRef.current;
    let request = pendingScoreSaveRef.current;
    if (!request) {
      try {
        const requiredWinnerIds = (event?.rounds || []).flatMap(row => flattenMatches(row).flatMap(match => match.sourceMatchIds || []));
        const scoreRows = submittedScoreRows(matches, scores, worldCup ? "world_cup" : event?.eventFormat === "moneyball_expectations", requiredWinnerIds);
        request = { context, path: `/admin/clubs/${encodeURIComponent(clubId)}/play-generators/sessions/${encodeURIComponent(sessionKey)}/rounds/${roundNumber}/scores`,
          body: JSON.stringify({ scores: scoreRows, expected_version: session.version, idempotency_key: operationKey("scores") }) };
      } catch (error) {
        setMessage(error instanceof GeneratorScoreValidationError ? error.message : "Check the scores before saving.");
        return;
      }
      retainScoreSave(request);
    }
    scoreSaveInFlightRef.current = true;
    setBusy(true);
    setMessage(null);
    try {
      const payload = await requestJson<MutationResponse>(request.path, { method: "PATCH", body: request.body });
      if (!currentContext(generation)) return;
      if (!payload.session) throw new Error("Scores saved without a refreshed session.");
      retainScoreSave(null, request);
      applySession(payload.session);
      setMessage(`Round ${roundNumber} scores saved.`);
    } catch (error) {
      if (!currentContext(generation)) return;
      if (isUncertainRequestError(error)) {
        setMessage("The score save could not be confirmed. Retry score save to verify the exact same request before making another change.");
      } else {
        retainScoreSave(null, request);
        if (error instanceof ApiRequestError && error.status === 409) {
          const refreshed = await loadSession();
          if (!currentContext(generation)) return;
          setMessage(refreshed ? "This session changed. Your score entries are preserved. Review the current games before saving again." : "This session changed. Your score entries are preserved. Refresh and review the current games before saving again.");
        } else setMessage((error instanceof Error ? error.message : "Unable to save the scores."));
      }
    } finally {
      if (currentContext(generation)) {
        scoreSaveInFlightRef.current = false;
        setBusy(false);
      }
    }
  }

  async function markRoundPlayed(): Promise<void> {
    const generation = generationRef.current;
    if (!session || !round || generatorKind !== "round_robin" || scoredSession) return;
    setBusy(true);
    setMessage(null);
    try {
      const playedPayload = await requestJson<MutationResponse>(
        `/admin/clubs/${encodeURIComponent(clubId)}/play-generators/sessions/${encodeURIComponent(
          sessionKey
        )}/rounds/${roundNumber}/played`,
        {
          method: "POST",
          body: JSON.stringify({
            expected_version: session.version,
            idempotency_key: operationKey("played")
          })
        }
      );
      if (!playedPayload.session) {
        throw new Error("Round marked played without a refreshed session.");
      }
      applySession(playedPayload.session);
      if (playedPayload.session.status === "completed") {
        setMessage("Session completed.");
        notifySessionChanged();
        return;
      }
      const nextRound = playedPayload.session.current_round_number || roundNumber + 1;
      navigate(roundPath(generatorKind, sessionKey, nextRound));
      notifySessionChanged();
    } catch (error) {
      if (!currentContext(generation)) return;
      setMessage(error instanceof Error ? error.message : "Unable to mark the round played.");
    } finally {
      if (currentContext(generation)) setBusy(false);
    }
  }


  async function executeSkipRound(request: SkipRoundRequest): Promise<ActionCompletion> {
    const generation = generationRef.current;
    setBusy(true);
    setMessage(null);
    let skipCommitted = false;
    try {
      const payload = await requestJson<MutationResponse>(
        `/admin/clubs/${encodeURIComponent(clubId)}/play-generators/sessions/${encodeURIComponent(
          sessionKey
        )}/rounds/${roundNumber}/skip`,
        {
          method: "POST",
          body: JSON.stringify(request.skipBody)
        }
      );
      if (!payload.session) throw new Error("Round skipped without a refreshed session.");
      skipCommitted = true;
      applySession(payload.session);
      if (generatorKind === "round_robin" && !scoredSession && isCurrent) {
        const advancedPayload = await requestJson<MutationResponse>(
          `/admin/clubs/${encodeURIComponent(clubId)}/play-generators/sessions/${encodeURIComponent(
            sessionKey
          )}/advance`,
          {
            method: "POST",
            body: JSON.stringify({
              expected_version: payload.session.version,
              idempotency_key: request.advanceIdempotencyKey
            })
          }
        );
        if (!advancedPayload.session) throw new Error("Skipped round advanced without a refreshed session.");
        applySession(advancedPayload.session);
        if (advancedPayload.session.status === "completed") {
          setMessage("Session completed.");
          skipDestinationRef.current = "completed";
          return actionSuccess(
            "Round skipped and session completed",
            `Round ${roundNumber} was skipped${draftScoreCount ? ` and ${draftScoreCount} unsaved score ${draftScoreCount === 1 ? "entry was" : "entries were"} discarded` : ""}. The session is complete.`
          );
        } else {
          const nextRound = advancedPayload.session.current_round_number || roundNumber + 1;
          skipDestinationRef.current = nextRound;
          return actionSuccess(
            "Round skipped",
            `Round ${roundNumber} was skipped${draftScoreCount ? ` and ${draftScoreCount} unsaved score ${draftScoreCount === 1 ? "entry was" : "entries were"} discarded` : ""}. Round ${nextRound} is now current.`
          );
        }
      }
      const successMessage = `Round ${roundNumber} was skipped${draftScoreCount ? ` and ${draftScoreCount} unsaved score ${draftScoreCount === 1 ? "entry was" : "entries were"} discarded` : ""}.`;
      setMessage(successMessage);
      return actionSuccess("Round skipped", successMessage);
    } catch (error) {
      if (!currentContext(generation)) throw error;
      const errorMessage = error instanceof Error ? error.message : "Unable to skip the round.";
      if (skipCommitted || isUncertainRequestError(error)) {
        const recoveryMessage = skipCommitted
          ? `${errorMessage} The round skip completed as ${request.skipBody.idempotency_key}, but automatic advance ${request.advanceIdempotencyKey} was not confirmed. Both exact operation keys are retained; resume this exact skip-and-advance flow before starting another action.`
          : `${errorMessage} The exact skip request is retained as ${request.skipBody.idempotency_key}; retry it here before starting another action.`;
        setMessage(recoveryMessage);
        return actionUncertain(
          skipCommitted ? "Round advance needs verification" : "Round skip needs verification",
          recoveryMessage,
          request.skipBody.idempotency_key,
          skipCommitted ? "Resume exact skip and advance" : "Retry exact skip request",
          () => executeSkipRound(request)
        );
      }
      setMessage(errorMessage);
      throw error;
    } finally {
      if (currentContext(generation)) setBusy(false);
    }
  }

  function skipRound(): Promise<ActionCompletion> {
    if (round?.status === "saved" && !skipReason.trim()) throw new Error("Enter a reason before clearing saved results.");
    if (!session || !round) throw new Error("Reload the session before skipping this round.");
    skipDestinationRef.current = null;
    return executeSkipRound({
      skipBody: {
        reason: skipReason,
        expected_version: session.version,
        idempotency_key: operationKey("skip")
      },
      advanceIdempotencyKey: operationKey("advance-after-skip")
    });
  }

  function acknowledgeSkip(): void {
    const destination = skipDestinationRef.current;
    skipDestinationRef.current = null;
    if (typeof destination === "number") {
      navigate(roundPath(generatorKind, sessionKey, destination));
    }
    if (destination !== null) notifySessionChanged();
  }

  async function openScheduledRound(number: number): Promise<void> {
    const generation = generationRef.current;
    if (!session || !event || busy || editingScores || (canEditRound && anyDraftScore)) return;
    const target = event.rounds.find(row => row.number === number);
    if (!target || (number === roundNumber && isCurrent)) return;
    if (session.round_robin_hub_id && number > hubPreparedRoundLimit(event)) {
      setMessage("This round has not been prepared by the hub yet. Refresh to see the latest matchups.");
      return;
    }
    setBusy(true);
    setMessage(null);
    try {
      if (!worldCup && canManage && !session.round_robin_hub_id && !event.playoff && ["preview", "active", "skipped"].includes(target.status)) {
        await runMutation(`/admin/clubs/${encodeURIComponent(clubId)}/play-generators/sessions/${encodeURIComponent(sessionKey)}/rounds/${number}/select`, {});
      }
      navigate(roundPath(generatorKind, sessionKey, number));
      notifySessionChanged();
    } catch (error) {
      if (!currentContext(generation)) return;
      setMessage(error instanceof Error ? error.message : "We couldn’t open that round. Please try again.");
    } finally {
      if (currentContext(generation)) setBusy(false);
    }
  }

  async function reopenRound(): Promise<void> {
    const generation = generationRef.current;
    if (!canReopenRound || busy) return;
    setBusy(true);
    setMessage(null);
    try {
      await runMutation(
        `/admin/clubs/${encodeURIComponent(clubId)}/play-generators/sessions/${encodeURIComponent(sessionKey)}/rounds/${roundNumber}/reopen`,
        {}
      );
      setMessage(`Round ${roundNumber} is ready to play. ${scoredSession ? "Enter the scores below." : "Mark it played when finished."}`);
    } catch (error) {
      if (!currentContext(generation)) return;
      setMessage(error instanceof Error ? error.message : "Unable to reopen this round.");
    } finally {
      if (currentContext(generation)) setBusy(false);
    }
  }

  async function finishSession(): Promise<ActionCompletion> {
    const generation = generationRef.current;
    if (!canFinishSession || busy) throw new Error("Finish the open rounds before completing this session.");
    setBusy(true);
    setMessage(null);
    try {
      await runMutation(
        `/admin/clubs/${encodeURIComponent(clubId)}/play-generators/sessions/${encodeURIComponent(sessionKey)}/complete`,
        { confirmation_text: "COMPLETE SESSION" }
      );
      setMessage("Session complete. Your saved results are ready to review.");
      return actionSuccess("Session complete", "Your saved results are ready to review.");
    } catch (error) {
      if (!currentContext(generation)) throw error;
      setMessage(error instanceof Error ? error.message : "Unable to finish the session.");
      throw error;
    } finally {
      if (currentContext(generation)) setBusy(false);
    }
  }

  async function advanceRound(): Promise<void> {
    const generation = generationRef.current;
    if (!session) return;
    setBusy(true);
    setMessage(null);
    try {
      const next = await runMutation(
        `/admin/clubs/${encodeURIComponent(clubId)}/play-generators/sessions/${encodeURIComponent(
          sessionKey
        )}/advance`,
        {}
      );
      if (next.status === "completed") {
        setMessage("Session completed. You can submit the saved matches for approval.");
        if (next.event.eventFormat === "moneyball_expectations") navigate(standingsPath(sessionKey));
        notifySessionChanged();
        return;
      }
      const nextRound = next.current_round_number || roundNumber + 1;
      navigate(roundPath(generatorKind, sessionKey, nextRound));
      notifySessionChanged();
    } catch (error) {
      if (!currentContext(generation)) return;
      setMessage(error instanceof Error ? error.message : "Unable to advance the round.");
    } finally {
      if (currentContext(generation)) setBusy(false);
    }
  }

  function moveRoster(index: number, direction: -1 | 1): void {
    setRosterOrder((current) => {
      const next = [...current];
      const target = index + direction;
      if (target < 0 || target >= next.length) return current;
      [next[index], next[target]] = [next[target], next[index]];
      return next;
    });
  }

  async function saveRosterChange(): Promise<void> {
    const generation = generationRef.current;
    if (!session) return;
    setBusy(true);
    setMessage(null);
    try {
      const body: Record<string, unknown> = {
        action: rosterAction === "swap" ? "reorder" : rosterAction
      };
      if (rosterAction === "reorder") {
        body.roster_order = rosterOrder;
      } else if (rosterAction === "swap") {
        body.roster_order = swapRosterPositions(
          rosterOrder,
          firstSwapParticipant,
          secondSwapParticipant
        );
      } else if (rosterAction === "remove") {
        if (batchDepartures) body.participant_ids = departingParticipants;
        else body.participant_id = selectedParticipant;
      } else if (rosterAction === "add") {
        body.name = newPlayerName;
        body.player_id = newPlayerId ? Number(newPlayerId) : null;
      } else {
        body.participant_id = selectedParticipant;
        body.name = newPlayerName;
        body.player_id = newPlayerId ? Number(newPlayerId) : null;
        body.substitute_scope = substituteScope;
      }
      const next = await runMutation(
        `/admin/clubs/${encodeURIComponent(clubId)}/play-generators/sessions/${encodeURIComponent(
          sessionKey
        )}/roster`,
        body,
        true
      );
      setSelectedParticipant("");
      setDepartingParticipants([]);
      setFirstSwapParticipant("");
      setSecondSwapParticipant("");
      setNewPlayerName("");
      setNewPlayerId("");
      setMessage(next.event.eventFormat === "moneyball_expectations"
        ? "Substitution applied. Both players are ineligible to win; expectations remain fixed."
        : next.round_robin_hub_id
        ? "Players updated. Games already assigned or completed stay in place; waiting matchups use the updated roster."
        : generatorKind === "round_robin" || roundNumber < next.event.totalRounds
        ? `Players updated for Round ${roundNumber + 1}. Current games and score entries stay in place.`
        : "This is the final round. Added arrivals can play together on a spare court below.");
      const current = next.current_round_number || roundNumber;
      if (current !== roundNumber) {
        navigate(roundPath(generatorKind, sessionKey, current));
      } else {
        notifySessionChanged();
      }
    } catch (error) {
      if (!currentContext(generation)) return;
      setMessage(error instanceof Error ? error.message : "Unable to update the roster.");
    } finally {
      if (currentContext(generation)) setBusy(false);
    }
  }

  async function startArrivalGame(participantIds: string[], court: number): Promise<void> {
    const generation = generationRef.current;
    setBusy(true);
    setMessage(null);
    try {
      await runMutation(
        `/admin/clubs/${encodeURIComponent(clubId)}/play-generators/sessions/${encodeURIComponent(sessionKey)}/roster`,
        { action: "seat_arrivals", participant_ids: participantIds, court_number: court },
        true
      );
      setMessage(session?.round_robin_hub_id
        ? "Late-arrival game added to the hub queue. Assign its court from the court board."
        : `Late arrivals are playing on Court ${court}. All existing games and score entries stay in place.`);
    } catch (error) {
      if (!currentContext(generation)) return;
      setMessage(error instanceof Error ? error.message : "Unable to add the late-arrival game.");
    } finally {
      if (currentContext(generation)) setBusy(false);
    }
  }


  if (!session || !event || !round) {
    return (
      <article style={cardStyle}>
        <h1>{generatorTitle(generatorKind)}</h1>
        <p>{busy ? "Loading session…" : message || "Session unavailable."}</p>
        {!embedded ? <Link href={`/admin/${generatorSlug(generatorKind)}`}>Back to generator</Link> : null}
      </article>
    );
  }

  if (worldCup && session.world_cup?.pools && !pendingScoreSave) {
    return <div style={{ display: "grid", gap: "1rem", minWidth: 0 }} onClickCapture={captureSessionNavigation}>
      <article style={{ ...cardStyle, minWidth: 0 }}>
        {!embedded && <Link href="/admin/round-robin-generator">← Round-Robin Generator</Link>}
        <h1 style={{ margin: ".5rem 0", overflowWrap: "anywhere" }}>{session.title}</h1>
        <p style={{ margin: 0, color: "#475569" }}>World Cup · Rotating doubles · {session.rating_mode === "rated" ? "Rated" : "Unrated"}</p>
        <GeneratorSessionDetails key={sessionKey} apiBase={apiBase} clubId={clubId} sessionKey={sessionKey} session={session} adminToken={accessToken || undefined} locked={resultsLocked || !canManage} disabled={busy || Boolean(pendingScoreSave) || editingScores || (canEditRound && anyDraftScore)} scored={scoredSession} onSaved={applySession} />
      </article>
      {message && <p role="status">{message}</p>}
      <WorldCupPools key={sessionKey + session.world_cup.phase} view={session.world_cup}
        apiBase={apiBase} clubId={clubId} sessionKey={sessionKey} version={session.version}
        adminToken={accessToken || undefined}
        active={session.status === "active"} canScore={canScore && !pendingScoreSave} disabled={busy}
        reload={loadSession} standingsHref={standingsPath(sessionKey)} />
      {generatorKind === "round_robin" ? <details style={cardStyle}><summary style={{ cursor: "pointer", fontWeight: 700 }}>Whole-event sharing</summary><GeneratorSharing poolEvent apiBase={apiBase} clubId={clubId} sessionKey={sessionKey} version={session.version} adminToken={accessToken || undefined} locked={resultsLocked || !canManage} disabled={busy || Boolean(pendingScoreSave) || editingScores || (canEditRound && anyDraftScore)} onChanged={async () => { await loadSession(); }} /></details> : null}
    </div>;
  }

  const previousRound = roundNumber > 1 ? roundNumber - 1 : null;
  const nextExisting = event.rounds.some((row) => row.number === roundNumber + 1)
    ? roundNumber + 1
    : null;
  const doublesGames = round.formatCounts?.doubles ?? matches.filter(
    (match) => matchFormatLabel(match, event.playFormat) === "Doubles"
  ).length;
  const singlesGames = round.formatCounts?.singles ?? matches.filter(
    (match) => matchFormatLabel(match, event.playFormat) === "Singles"
  ).length;

  return (
    <div style={{ display: "grid", gap: "1rem" }} onClickCapture={captureSessionNavigation}>
      <article style={{ ...cardStyle, background: "#f8fafc" }}>
        {!embedded ? <p style={{ margin: "0 0 0.4rem" }}>
          <Link href={`/admin/${generatorSlug(generatorKind)}`}>
            ← {generatorTitle(generatorKind)}
          </Link>
        </p> : null}
        <h1 style={{ margin: "0 0 0.4rem" }}>{session.title}</h1>
        {session.capabilities?.unavailable_reason ? <p role="status">{session.capabilities.unavailable_reason}</p> : null}
        <p>{session.rating_mode === "rated" ? "Rated" : "Unrated"} session</p>
        <p style={{ margin: 0, color: "#475569" }}>
          {playFormatLabel(session.play_format)} · Round {roundNumber}{generatorKind === "ladder" ? ` of ${event.totalRounds}` : ""} · {scoredSession ? "Scored" : "Unscored"} · {round.status}
        </p>
              <GeneratorSessionDetails key={sessionKey} apiBase={apiBase} clubId={clubId} sessionKey={sessionKey} session={session} adminToken={accessToken || undefined} locked={resultsLocked || !canManage} disabled={busy || Boolean(pendingScoreSave) || editingScores || (canEditRound && anyDraftScore)} scored={scoredSession} onSaved={applySession} />
      </article>

      {session.round_robin_hub_id ? <aside style={{ ...cardStyle, background: "#eff6ff" }} aria-label="Round Robin Hub status">
        <strong>Managed in the Round Robin Hub</strong>
        <p style={{ marginBottom: 0 }}>Courts and scores stay synchronized. The hub releases prepared matches as players finish their earlier games. Standings update in round order after each whole round is complete.
          {!embedded ? <> <Link href={`/admin/round-robin-hub?hub=${encodeURIComponent(session.round_robin_hub_id)}`}>Open court board</Link></> : null}
        </p>
        {roundNumber > event.currentRoundNumber ? <p style={{ marginBottom: 0 }}>View only here. The hub controls when these matches can play and records their results.</p> : null}
        {round.status === "active" && matches.some(match => match.scoreA != null && match.scoreB != null) ? <p style={{ marginBottom: 0 }}>
          Round {roundNumber}: {matches.filter(match => match.scoreA != null && match.scoreB != null).length} of {matches.length} matches complete — scores saved, standings pending.
        </p> : null}
        <button type="button" style={{ ...secondaryButton, marginTop: ".65rem" }} disabled={busy || Boolean(pendingScoreSave) || editingScores || (canEditRound && anyDraftScore)} onClick={() => void loadSession()}>Refresh court results</button>
      </aside> : null}

      {generatorKind === "round_robin" ? <GeneratorSharing apiBase={apiBase} clubId={clubId} sessionKey={sessionKey} version={session.version} adminToken={accessToken || undefined} locked={resultsLocked || !canManage} disabled={busy || Boolean(pendingScoreSave) || editingScores || (canEditRound && anyDraftScore)} onChanged={async () => { await loadSession(); }} /> : null}

      {event.eventFormat === "moneyball_expectations" ? <details style={{ ...cardStyle, minWidth: 0 }}>
        <summary style={{ cursor: "pointer", fontWeight: 800 }}>View full-event Moneyball expectations</summary>
        <GeneratorMoneyballExpectations rows={event.moneyballExpectations} locked format={event.moneyball} />
      </details> : null}

      {session.status === "completed" ? (
        <article style={{ ...cardStyle, background: "#ecfdf5", borderColor: "#86efac" }}>
          <h2 style={{ marginTop: 0 }}>Session complete</h2>
          <p style={{ marginBottom: 0, color: "#166534" }}>Review the saved session history below.</p>
          {generatorKind === "round_robin" && canManage && !session.round_robin_hub_id && !editingScores && !event.playoff && !worldCup && event.eventFormat !== "moneyball_expectations" ? (
            <button type="button" onClick={() => void advanceRound()} disabled={busy || Boolean(pendingScoreSave)} style={{ ...primaryButton, marginTop: "1rem" }}>
              {busy ? "Continuing…" : "Keep playing"}
            </button>
          ) : null}
        </article>
      ) : null}

      {generatorKind === "round_robin" && !event.playoff && !worldCup && event.eventFormat !== "moneyball_expectations" ? <p>The rounds shown are a preview, not a limit. Continue to create additional rounds when you need them.</p> : null}

      {generatorKind === "round_robin" && !event.playoff ? (
        <GeneratorRoundSchedule rounds={session.round_robin_hub_id ? event.rounds.filter(row => row.number <= visibleRoundLimit) : event.rounds} participants={event.participants}
          selectedRound={roundNumber} currentRound={event.currentRoundNumber}
          disabled={busy || Boolean(pendingScoreSave) || editingScores || (canEditRound && anyDraftScore)}
          unsaved={editingScores || (canEditRound && anyDraftScore)}
          perfect={Boolean(event.perfectRotation)} adaptive={Boolean(event.adaptiveFromRound)} worldCup={worldCup} moneyball={event.eventFormat === "moneyball_expectations"}
          hubManaged={Boolean(session.round_robin_hub_id)}
          onOpen={number => void openScheduledRound(number)} />
      ) : null}

      <article style={cardStyle}>
        <div style={{ display: "flex", justifyContent: "space-between", gap: "1rem", flexWrap: "wrap" }}>
          <div>
            <h2 style={{ marginTop: 0 }}>{round.label || `Round ${roundNumber}`}</h2>
            {round.generationPending ? <div role="status">
              <p>Matchups will be generated when this round is selected, using the latest roster and played rounds.</p>
              {canManage ? <button type="button" disabled={busy || Boolean(pendingScoreSave)} onClick={() => void openScheduledRound(roundNumber)} style={primaryButton}>
                {busy ? "Preparing round…" : "Prepare and select this round"}
              </button> : <p>The organizer will prepare this round when it is needed.</p>}
            </div> : null}
            {event.playFormat === "doubles_singles" ? (
              <p style={{ color: "#475569" }}>
                {doublesGames} doubles game{doublesGames === 1 ? "" : "s"} · {singlesGames} singles game{singlesGames === 1 ? "" : "s"}
              </p>
            ) : null}
            {generatorKind === "ladder" ? (
              <p style={{ color: "#475569" }}>
                Later rounds are created only after this round is saved or skipped.
              </p>
            ) : null}
          </div>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
            {generatorKind === "round_robin" && scoredSession ? (
              <Link href={standingsPath(sessionKey)} style={secondaryButton}>
                Standings
              </Link>
            ) : null}
            {!isCurrent ? (
              <Link href={roundPath(generatorKind, sessionKey, event.currentRoundNumber)} style={secondaryButton}>
                Current round
              </Link>
            ) : null}
            {previousRound ? (
              <Link href={roundPath(generatorKind, sessionKey, previousRound)} style={secondaryButton}>
                Previous round
              </Link>
            ) : null}
            {nextExisting && nextExisting <= visibleRoundLimit ? (
              <Link href={roundPath(generatorKind, sessionKey, nextExisting)} style={secondaryButton}>
                Next round
              </Link>
            ) : null}
          </div>
        </div>

        {byeNames ? (
          <p style={{ padding: "0.6rem", background: "#fff7ed", borderRadius: "8px" }}>
            <strong>Byes:</strong> {byeNames}
          </p>
        ) : null}

      {message ? (
        <p
          role="status"
          aria-live="polite"
          style={{ color: /unable|error|must|requires|changed|not found/i.test(message) ? "#b91c1c" : "#166534" }}
        >
          {message}
        </p>
      ) : null}

        {canEditSavedScores ? (
          <div style={{ marginBottom: "1rem" }}>
            {editingScores ? (
              <>
                <p>Update the scores below, then save your changes.</p>
                <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap" }}>
                  <button type="button" onClick={() => void saveRound()} disabled={busy} style={primaryButton}>
                    {busy ? "Saving…" : pendingScoreSave ? "Retry score save" : "Save score changes"}
                  </button>
                  <button type="button" onClick={() => applySession(session)} disabled={busy || Boolean(pendingScoreSave)} style={secondaryButton}>
                    Cancel
                  </button>
                </div>
              </>
            ) : (
              <button type="button" onClick={() => { applySession(session); setMessage(null); setEditingSavedScores(true); }} disabled={busy || Boolean(pendingScoreSave)} style={secondaryButton}>
                Edit scores
              </button>
            )}
          </div>
        ) : null}

        {pendingScoreSave ? <aside role="status">
          <p>A score save needs confirmation. Retry the same save before making another change.</p>
          {!canEditRound && !editingScores ? <button type="button" disabled={busy} onClick={() => void saveRound()} style={primaryButton}>{busy ? "Saving…" : "Retry score save"}</button> : null}
        </aside> : null}
        {canClearSavedRound && !editingScores ? <div style={{ marginBottom: "1rem" }}>
          <input aria-label="Reason for clearing saved round" value={skipReason} onChange={event_ => setSkipReason(event_.target.value)} placeholder="Reason for clearing saved results" disabled={busy || Boolean(pendingScoreSave)} style={inputStyle} />
          <ConfirmAction triggerLabel="Clear results and skip round" title={`Clear Round ${roundNumber} results?`} description="This removes the results from this round and marks it skipped. Later rounds and their results remain in place. The reason is recorded in the audit history." confirmLabel="Clear results and skip round" confirmationText="SKIP ROUND" tone="danger" disabled={busy || Boolean(pendingScoreSave) || !skipReason.trim()} busy={busy} onConfirm={skipRound} onAcknowledge={acknowledgeSkip} />
        </div> : null}

        <div style={{ display: "grid", gap: "0.75rem" }}>
          {matches.map((match) => {
            const editable = (canEditRound || editingScores) && scoredSession;
            return (
              <article
                key={match.id}
                style={{
                  border: "1px solid #e2e8f0",
                  borderRadius: "12px",
                  padding: "0.8rem",
                  background: "#f8fafc"
                }}
              >
                <p style={{ margin: "0 0 0.4rem", color: "#64748b" }}>
                  {matchFormatLabel(match, event.playFormat)} · {match.courtLabel || `Court ${match.court || "—"}`}
                  {match.miniRound ? ` · Game ${match.miniRound}` : ""}
                  {match.label ? ` · ${match.label}` : ""}
                </p>
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: editable
                      ? "minmax(0, 1fr) 4.5rem 4.5rem minmax(0, 1fr)"
                      : "minmax(0, 1fr) auto minmax(0, 1fr)",
                    gap: "0.65rem",
                    alignItems: "center"
                  }}
                >
                  <strong>{sideLabel(match, "A", participants)}</strong>
                  {editable ? (
                    <>
                      <input
                        value={scores[scoreKey(match.id, "a")] ?? ""}
                        onChange={(event_) =>
                          setScores((current) => ({
                            ...current,
                            [scoreKey(match.id, "a")]: event_.target.value
                          }))
                        }
                        type="number"
                        min={0}
                        max={99}
                        inputMode="numeric"
                        disabled={busy || Boolean(pendingScoreSave)}
                        aria-label={`${match.id} side A score`}
                        style={inputStyle}
                      />
                      <input
                        value={scores[scoreKey(match.id, "b")] ?? ""}
                        onChange={(event_) =>
                          setScores((current) => ({
                            ...current,
                            [scoreKey(match.id, "b")]: event_.target.value
                          }))
                        }
                        type="number"
                        min={0}
                        max={99}
                        inputMode="numeric"
                        disabled={busy || Boolean(pendingScoreSave)}
                        aria-label={`${match.id} side B score`}
                        style={inputStyle}
                      />
                    </>
                  ) : (
                    <strong>
                      {!scoredSession
                        ? "vs."
                        : match.status === "not_played" ? "Not played" : match.scoreA == null || match.scoreB == null
                          ? "—"
                          : `${match.scoreA}–${match.scoreB}`}
                    </strong>
                  )}
                  <strong style={{ textAlign: "right" }}>{sideLabel(match, "B", participants)}</strong>
                </div>
              </article>
            );
          })}
        </div>

        {scoredSession && (canEditRound || editingScores) ? <p>
          {worldCup ? "Enter both scores for every game. After the last round, review the standings." : event.eventFormat === "moneyball_expectations" ? "Enter every score before submitting the Moneyball rotation." : "Leave both scores blank for an unplayed game. Enter both scores for a played game. Blank games are marked not played only when you submit."}
        </p> : null}

        {canEditRound ? (
          <div style={{ marginTop: "1rem", display: "grid", gap: "0.75rem" }}>
            <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap" }}>
              {scoredSession ? (
                <button type="button" onClick={() => void saveRound()} disabled={busy} style={primaryButton}>
                  {busy ? "Saving…" : pendingScoreSave ? "Retry score save" : "Save round scores"}
                </button>
              ) : (
                <button type="button" onClick={() => void markRoundPlayed()} disabled={busy || Boolean(pendingScoreSave)} style={primaryButton}>
                  {busy ? "Saving…" : "Round Played"}
                </button>
              )}
              {!worldCup && round.stage !== "playoff" && event.eventFormat !== "moneyball_expectations" ? <><input
                value={skipReason}
                onChange={(event_) => setSkipReason(event_.target.value)}
                placeholder="Optional skip reason"
                style={{ ...inputStyle, maxWidth: 260 }}
              />
              <ConfirmAction
                triggerLabel="Skip round"
                title={`Skip Round ${roundNumber}?`}
                description={
                  anyDraftScore
                    ? "This skips this round and permanently discards the unsaved score entries shown below."
                    : "This skips this round without saving a result."
                }
                preview={
                  <div style={{ display: "grid", gap: "0.35rem" }}>
                    <p style={{ margin: 0 }}>
                      <strong>Unsaved score entries:</strong> {draftScoreCount} {draftScoreCount === 1 ? "entry" : "entries"}
                      {draftScoreCount ? " will be discarded" : ""}
                    </p>
                    <p style={{ margin: 0 }}>
                      <strong>Skip reason:</strong> {skipReason.trim() || "No reason provided"}
                    </p>
                  </div>
                }
                confirmLabel="Yes, skip round"
                confirmationText="SKIP ROUND"
                tone={anyDraftScore ? "danger" : "default"}
                disabled={busy || Boolean(pendingScoreSave)}
                busy={busy}
                onConfirm={skipRound}
                onAcknowledge={acknowledgeSkip}
              />
              </> : null}
            </div>
          </div>
        ) : null}

        {round.status === "saved" && scoredSession ? (
          <section style={{ marginTop: "1rem", borderTop: "1px solid #e2e8f0", paddingTop: "1rem" }}>
            <div style={{ display: "flex", justifyContent: "space-between", gap: "0.75rem", flexWrap: "wrap", alignItems: "center" }}>
              <h3 style={{ margin: 0 }}>Round {roundNumber} results</h3>
              {generatorKind === "round_robin" && scoredSession ? (
                <Link href={standingsPath(sessionKey)} style={secondaryButton}>View full standings</Link>
              ) : null}
            </div>
            <div style={{ overflowX: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse" }}>
                <thead>
                  <tr>
                    <th align="left">Player</th>
                    <th>W</th>
                    <th>L</th>
                    <th>Diff</th>
                  </tr>
                </thead>
                <tbody>
                  {results.map((row) => (
                    <tr key={row.participantId}>
                      <td>{row.name}</td>
                      <td align="center">{row.wins}</td>
                      <td align="center">{row.losses}</td>
                      <td align="center">{row.differential}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        ) : null}

        {round.status === "played" ? (
          <p style={{ marginTop: "1rem", padding: "0.7rem", background: "#dcfce7", borderRadius: "8px" }}>
            Round {roundNumber} was marked played.
          </p>
        ) : null}

        {round.status === "skipped" ? (
          <div style={{ marginTop: "1rem", padding: "0.7rem", background: "#fef3c7", borderRadius: "8px" }}>
            <p>This round was skipped{round.skipReason ? `: ${round.skipReason}` : "."}</p>
            {canReopenRound ? (
              <button type="button" onClick={() => void reopenRound()} disabled={busy || Boolean(pendingScoreSave)} style={primaryButton}>
                {busy ? "Opening…" : "Play this round"}
              </button>
            ) : null}
          </div>
        ) : null}

        {canManage && !editingScores && isCurrent && ["saved", "played", "skipped"].includes(round.status) && session.status === "active" ? (
            reviewCup ? <Link href={standingsPath(sessionKey)} style={{ ...primaryButton, display: "inline-block", textDecoration: "none", marginTop: "1rem" }}>
              {round.stage === "pool" ? "Review final pools" : "Review World Cup results"}
            </Link> : <button
              type="button"
              onClick={() => void advanceRound()}
              disabled={busy || Boolean(pendingScoreSave)}
              style={{ ...primaryButton, marginTop: "1rem" }}
            >
              {event.eventFormat === "moneyball_expectations" && event.rounds.every(row => row.status === "saved")
                ? "Finish Moneyball & view results"
                : generatorKind === "ladder" && roundNumber >= event.totalRounds
                ? "Finish session"
                : generatorKind === "ladder"
                  ? `Generate Round ${roundNumber + 1}`
                  : "Next scheduled round"}
            </button>
        ) : null}
        {canFinishSession && !editingScores && event.eventFormat !== "moneyball_expectations" ? (
          <div style={{ marginTop: "1rem" }}>
            <ConfirmAction
              triggerLabel="Finish session"
              title="Finish this session?"
              description={round.status === "active"
                ? "This unfinished round will not count. Saved scores and played rounds will be kept."
                : session.round_robin_hub_id
                  ? "Finish with the saved scores and played rounds."
                  : "Finish with the saved scores and played rounds. You can keep playing again until results are submitted."}
              confirmLabel="Finish session"
              confirmationText="FINISH SESSION"
              disabled={busy || Boolean(pendingScoreSave) || (round.status === "active" && anyDraftScore)}
              busy={busy}
              onConfirm={finishSession}
            />
            {round.status === "active" && anyDraftScore ? <p>Save this round’s scores before finishing the session.</p> : null}
          </div>
        ) : null}
      </article>

      {!worldCup && canManage && isCurrent && session.status === "active" && !event.playoff ? (
        <article style={cardStyle}>
          <h2 style={{ marginTop: 0 }}>{event.eventFormat === "moneyball_expectations" ? "Substitute a player" : "Adaptive roster"}</h2>
          <p style={{ color: "#475569" }}>
            {event.eventFormat === "moneyball_expectations" ? "A substitute fills the same scheduled slot. Both the original player and substitute become ineligible to win. Saved games and everyone else’s expectations stay fixed." : generatorKind === "round_robin" || roundNumber < event.totalRounds
              ? "Changes apply from the next round. Current games, byes and scores stay in place."
              : "This is the final round. Current games, byes and scores stay in place."}
            {event.eventFormat === "moneyball_expectations" ? "" : generatorKind === "round_robin" && ["singles", "doubles"].includes(event.playFormat)
              ? " Add late arrivals here; they can join players on a bye for a game on a spare court below."
              : " Added players join from the next round."}
          </p>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
              gap: "0.75rem"
            }}
          >
            <label>
              Change
              <br />
              <select
                value={rosterAction}
                onChange={(event_) =>
                  setRosterAction(event_.target.value as RosterAction)
                }
                style={inputStyle}
              >
                {event.eventFormat !== "moneyball_expectations" ? <><option value="add">Add player</option>
                <option value="remove">{batchDepartures ? "Remove players" : "Remove player"}</option></> : null}
                <option value="substitute">Substitute player</option>
                {event.eventFormat !== "moneyball_expectations" ? <><option value="swap">Swap players</option>
                <option value="reorder">Reorder roster</option></> : null}
              </select>
            </label>

            {rosterAction === "swap" ? (
              <>
                <label>
                  First player
                  <br />
                  <SearchablePlayerSelect aria-label="First player"
                    value={firstSwapParticipant}
                    onValueChange={playerValue => {
                      const nextParticipant = playerValue;
                      setFirstSwapParticipant(nextParticipant);
                      if (nextParticipant === secondSwapParticipant) {
                        setSecondSwapParticipant("");
                      }
                    }}
                    style={inputStyle}
                  >
                    <option value="">Select player</option>
                    {rosterOrder.map((id, index) => (
                      <option key={id} value={id}>
                        {index + 1}. {participants.get(id)?.name || id}
                      </option>
                    ))}
                  </SearchablePlayerSelect>
                </label>
                <label>
                  Second player
                  <br />
                  <SearchablePlayerSelect aria-label="Second player"
                    value={secondSwapParticipant}
                    onValueChange={playerValue => setSecondSwapParticipant(playerValue)}
                    style={inputStyle}
                  >
                    <option value="">Select player</option>
                    {rosterOrder.map((id, index) =>
                      id === firstSwapParticipant ? null : (
                        <option key={id} value={id}>
                          {index + 1}. {participants.get(id)?.name || id}
                        </option>
                      )
                    )}
                  </SearchablePlayerSelect>
                </label>
              </>
            ) : null}

            {rosterAction === "remove" && batchDepartures ? (
              <GeneratorDepartures participants={event.participants} nextRound={event.currentRoundNumber + 1}
                selected={departingParticipants} onChange={setDepartingParticipants} disabled={busy || Boolean(pendingScoreSave)} />
            ) : null}

            {(rosterAction === "substitute" || (rosterAction === "remove" && !batchDepartures)) ? (
              <label>
                Current player
                <br />
                <SearchablePlayerSelect aria-label="Current player"
                  value={selectedParticipant}
                  onValueChange={playerValue => setSelectedParticipant(playerValue)}
                  style={inputStyle}
                >
                  <option value="">Select player</option>
                  {[...event.participants]
                    .sort(
                      (left, right) =>
                        Number(left.roster_order || 0) - Number(right.roster_order || 0)
                    )
                    .map((participant) => (
                      <option key={participant.id} value={participant.id}>
                        {participant.name}
                      </option>
                    ))}
                </SearchablePlayerSelect>
              </label>
            ) : null}

            {["add", "substitute"].includes(rosterAction) ? (
              <>
                <label>
                  New player name
                  <br />
                  <input
                    value={newPlayerName}
                    onChange={(event_) => setNewPlayerName(event_.target.value)}
                    style={inputStyle}
                  />
                </label>
                <label>
                  {session.rating_mode === "rated" ? "Official player ID" : "Official player ID optional"}
                  <br />
                  <input
                    value={newPlayerId}
                    onChange={(event_) => { setNewPlayerId(event_.target.value); setArrivalRatingReady(false); }}
                    inputMode="numeric"
                    style={inputStyle}
                  />
                </label>
              </>
            ) : null}

            {["add", "substitute"].includes(rosterAction) && session.rating_mode === "rated" ? <div>
              {apiBase && accessToken && Number(newPlayerId) > 0 ? <GeneratorRatingReview apiBase={apiBase} clubId={clubId} accessToken={accessToken}
                playerIds={[Number(newPlayerId)]} playFormat={event.playFormat} disabled={busy} onReady={setArrivalRatingReady} /> : <p>Choose the player&apos;s club profile before adding them to rated play.</p>}
            </div> : null}

            {rosterAction === "substitute" ? (
              <label>
                Substitute scope
                <br />
                <select
                  value={substituteScope}
                  onChange={(event_) =>
                    setSubstituteScope(event_.target.value as "round" | "rest")
                  }
                  style={inputStyle}
                >
                  <option value="rest">Rest of session</option>
                  <option value="round">{event.eventFormat === "moneyball_expectations" ? "Current unscored round only" : "Next round only"}</option>
                </select>
              </label>
            ) : null}
          </div>

          {rosterAction === "reorder" ? (
            <div style={{ display: "grid", gap: "0.45rem", marginTop: "0.75rem" }}>
              {rosterOrder.map((id, index) => (
                <div
                  key={id}
                  style={{
                    display: "grid",
                    gridTemplateColumns: "2rem minmax(0, 1fr) auto",
                    gap: "0.5rem",
                    alignItems: "center"
                  }}
                >
                  <strong>{index + 1}</strong>
                  <span>{participants.get(id)?.name || id}</span>
                  <div style={{ display: "flex", gap: "0.3rem" }}>
                    <button
                      type="button"
                      onClick={() => moveRoster(index, -1)}
                      disabled={index === 0}
                      style={secondaryButton}
                    >
                      ↑
                    </button>
                    <button
                      type="button"
                      onClick={() => moveRoster(index, 1)}
                      disabled={index === rosterOrder.length - 1}
                      style={secondaryButton}
                    >
                      ↓
                    </button>
                  </div>
                </div>
              ))}
            </div>
          ) : null}

          <button
            type="button"
            onClick={() => void saveRosterChange()}
            disabled={
              busy || Boolean(pendingScoreSave) ||
              (event.eventFormat === "moneyball_expectations" && (editingScores || (canEditRound && anyDraftScore))) ||
              (rosterAction === "remove" && (batchDepartures ? departingParticipants.length === 0 : !selectedParticipant)) ||
              (rosterAction === "substitute" &&
                (!selectedParticipant || !newPlayerName.trim())) ||
              (rosterAction === "swap" &&
                (!firstSwapParticipant ||
                  !secondSwapParticipant ||
                  firstSwapParticipant === secondSwapParticipant)) ||
              (rosterAction === "add" && !newPlayerName.trim()) ||
              (["add", "substitute"].includes(rosterAction) && session.rating_mode === "rated" && (!Number(newPlayerId) || !arrivalRatingReady))
            }
            style={{ ...primaryButton, marginTop: "0.8rem" }}
          >
            {rosterAction === "add" ? (generatorKind === "round_robin" || roundNumber < event.totalRounds ? "Add player for next round" : "Add late arrival") : event.eventFormat === "moneyball_expectations" ? "Apply substitution · both players ineligible" : "Apply change for next round"}
          </button>
          {event.eventFormat !== "moneyball_expectations" ? <GeneratorLateArrivals
            participants={event.participants}
            roundNumber={roundNumber}
            totalRounds={event.totalRounds}
            generatorKind={generatorKind}
            playFormat={event.playFormat}
            roundStatus={round.status}
            courtCount={event.courtCount}
            usedCourts={matches.map(match => Number(match.court || 0))}
            byeParticipantIds={round.byeParticipantIds}
            busy={busy || Boolean(pendingScoreSave)}
            queueOnly={Boolean(session.round_robin_hub_id)}
            onStart={startArrivalGame}
          /> : null}
        </article>
      ) : null}

      {scoredSession && !editingScores && !session.official_publish?.published_match_ids?.length ? <>
        <GeneratorSubmission ratingMode={session.rating_mode || "unrated"} submission={session.submission} canSubmit={Boolean(accessToken) && !resultsLocked && !pendingScoreSave && session.status === "completed" && !editingScores} defaultDate={session.created_at} onSubmit={submitResults} />
        <p><Link href="/admin/play-generators/submissions">Review generator submissions</Link> (club administrators)</p>
      </> : null}


    </div>
  );
}
