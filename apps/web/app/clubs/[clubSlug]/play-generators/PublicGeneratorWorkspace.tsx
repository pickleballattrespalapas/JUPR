"use client";

import { cupCount, cupCounts, cupSettings, poolRounds, type CupPreview } from "@/lib/worldCup";
import { WorldCupDraw, WorldCupSetup, openingCards } from "@/components/WorldCupSetup";

import GeneratorResumeSessions from "@/components/GeneratorResumeSessions";
import { readGeneratorBrowserValue, writeGeneratorBrowserValue, removeGeneratorBrowserValue, rememberGeneratorEditToken } from "@/lib/generatorBrowserStorage";

import { useCallback, useEffect, useMemo, useState } from "react";
import Link from "@/components/PublicClubLink";
import { useRouter } from "next/navigation";
import { useAdminSession } from "@/lib/useAdminSession";
import GeneratorRosterSetup, { normalizeRosterName, recommendedGeneratorSetup, recommendedMixedCourtSetup, rosterNamesFromText } from "@/components/GeneratorRosterSetup";
import GeneratorMoneyballExpectations, { type MoneyballExpectation, type MoneyballExpectationFormat } from "@/components/GeneratorMoneyballExpectations";
import {
  clearPlayGeneratorDraft,
  closePreparedPdfWindow,
  openPdfBlobInNewTab,
  preparePdfWindow,
  readPlayGeneratorDraft,
  writePlayGeneratorDraft
} from "@/lib/playGeneratorDraft";

type GeneratorKind = "round_robin" | "ladder";
type PlayFormat = "singles" | "doubles" | "doubles_singles";
type StandingsSort = "wins" | "points" | "differential";
type ScoringMode = "scored" | "unscored";

type Participant = {
  id: string;
  name: string;
  player_id?: number | null;
  roster_order?: number;
};

type MatchRow = {
  byeParticipantIds?: string[];
  courtLabel?: string;
  id: string;
  round?: number;
  court?: number;
  miniRound?: number;
  sideA?: string[];
  sideB?: string[];
  teamA?: string[];
  teamB?: string[];
  scoreA?: number | null;
  scoreB?: number | null;
  playFormat?: "singles" | "doubles";
};

type RoundRow = {
  number: number;
  status: string;
  matches?: MatchRow[];
  courts?: Array<{
    courtNumber: number;
    participantIds?: string[];
    matches?: MatchRow[];
  }>;
  byeParticipantIds?: string[];
  warnings?: string[];
  formatCounts?: { doubles?: number; singles?: number };
};

type PreviewEvent = {
  worldCup?: CupPreview;
  name: string;
  generatorKind: GeneratorKind;
  playFormat: PlayFormat;
  standingsSort?: StandingsSort;
  scoringMode?: ScoringMode;
  ratingMode?: "rated" | "unrated";
  totalRounds: number;
  courtCount: number;
  doublesCourtCount: number;
  singlesCourtCount: number;
  previewFingerprint: string;
  participants: Participant[];
  rounds: RoundRow[];
  moneyballExpectations?: MoneyballExpectation[];
  moneyball?: MoneyballExpectationFormat;
};

type PreviewResponse = {
  ok: boolean;
  preview: PreviewEvent;
  schedule_rows: Array<Record<string, unknown>>;
};

type GeneratorSession = {
  session_key: string;
  title: string;
  status: string;
  version: string;
  generator_kind: GeneratorKind;
  play_format: PlayFormat;
  scoring_mode?: ScoringMode;
  current_round_number?: number | null;
  total_rounds?: number | null;
  doubles_court_count?: number;
  singles_court_count?: number;
  updated_at?: string | null;
};

type StartResponse = {
  ok: boolean;
  edit_token?: string;
  session?: GeneratorSession;
};

type PendingStartPayload = Record<string, unknown> & {
  idempotency_key: string;
};

type StatusResponse = {
  club?: { id: string };
  enabled: boolean;
  writes_enabled?: boolean;
  status: string;
  warnings?: string[];
};


type Props = {
  generatorKind: GeneratorKind;
  apiBase: string | null;
  clubId: string;
  status: StatusResponse | null;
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

function newKey(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `player-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function operationKey(): string {
  return `generator-${newKey()}`;
}

class ApiRequestError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiRequestError";
    this.status = status;
  }
}

class GeneratorSetupError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "GeneratorSetupError";
  }
}

function workspaceErrorMessage(error: unknown, fallback: string): string {
  return error instanceof ApiRequestError || error instanceof GeneratorSetupError
    ? error.message
    : fallback;
}

function readPendingStartPayload(storageKey: string): PendingStartPayload | null {
  let raw: string | null = null;
  try {
    raw = readGeneratorBrowserValue(storageKey);
  } catch {
    return null;
  }
  if (!raw) return null;
  try {
    const payload = JSON.parse(raw) as Record<string, unknown> | null;
    if (
      payload &&
      typeof payload === "object" &&
      typeof payload.idempotency_key === "string" &&
      payload.idempotency_key
    ) {
      return payload as PendingStartPayload;
    }
  } catch {
    // A partial or old browser record cannot be retried safely.
  }
  clearPendingStartPayload(storageKey);
  return null;
}

function clearPendingStartPayload(storageKey: string): boolean {
  try {
    return removeGeneratorBrowserValue(storageKey);
  } catch {
    return false;
  }
}

function isDefinitiveStartRejection(error: unknown): error is ApiRequestError {
  return error instanceof ApiRequestError && [400, 403, 409, 422].includes(error.status);
}

function flattenMatches(round: RoundRow): MatchRow[] {
  if (round.matches?.length) return round.matches;
  return (round.courts || []).flatMap((court) => court.matches || []);
}

function participantMap(event: PreviewEvent): Map<string, Participant> {
  return new Map((event.participants || []).map((participant) => [participant.id, participant]));
}

function sideLabel(ids: string[] | undefined, participants: Map<string, Participant>): string {
  return (ids || [])
    .map((id) => participants.get(String(id))?.name || String(id))
    .join(" / ");
}

function csvEscape(value: unknown): string {
  const text = String(value ?? "");
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function downloadBlob(contents: BlobPart, type: string, filename: string): void {
  const blob = new Blob([contents], { type });
  const href = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = href;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(href);
}

export default function GeneratorWorkspace({
  generatorKind,
  apiBase,
  clubId,
  status
}: Props) {
  const router = useRouter();
  const { accessToken, session: adminSession } = useAdminSession();
  const creationClubId = status?.club?.id;
  const canCreatePlayer = adminSession?.capabilities?.assignments.some(assignment => assignment.club_id === creationClubId && assignment.permissions.includes("manage_players"));
  const [creationPending, setCreationPending] = useState(false);
  const [title, setTitle] = useState(
    `${generatorTitle(generatorKind)} ${new Date().toISOString().slice(0, 10)}`
  );
  const [eventFormat, setEventFormat] = useState<"standard" | "moneyball_expectations" | "world_cup">("standard");
  const moneyball = generatorKind === "round_robin" && eventFormat === "moneyball_expectations";
  const [playFormat, setPlayFormat] = useState<PlayFormat>("doubles");
  const [standingsSort, setStandingsSort] = useState<StandingsSort>("wins");
  const [scoringMode, setScoringMode] = useState<ScoringMode>("scored");
  const [ratingReviewReady, setRatingReviewReady] = useState(false);
  const [ratingMode, setRatingMode] = useState<"rated" | "unrated">("unrated");
  const [targetCount, setTargetCount] = useState(8);
  const worldCup = generatorKind === "round_robin" && eventFormat === "world_cup";
  const [cupDraft, setCupDraft] = useState(() => cupSettings(8));
  const cup = cupSettings(cupCount(targetCount), cupDraft);
  const [sixPlayerMoneyballRounds, setSixPlayerMoneyballRounds] = useState<6 | 9>(6);
  const initialMixedSetup = recommendedMixedCourtSetup(8);
  const [doublesCourtCount, setDoublesCourtCount] = useState(initialMixedSetup.doublesCourtCount);
  const [singlesCourtCount, setSinglesCourtCount] = useState(initialMixedSetup.singlesCourtCount);
  const [participantText, setParticipantText] = useState("");
  const [linkedPlayerIds, setLinkedPlayerIds] = useState<Record<string, number>>({});
  const [preview, setPreview] = useState<PreviewEvent | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [draftHydrated, setDraftHydrated] = useState(false);
  const [pendingStart, setPendingStart] = useState(false);
  const [startSucceeded, setStartSucceeded] = useState(false);
  const [startedSessionUrl, setStartedSessionUrl] = useState<string | null>(null);
  const draftKey = useMemo(
    () => `public-play-generator-draft:${clubId}:${generatorKind}`,
    [clubId, generatorKind]
  );
  const startOperationStorageKey = useMemo(
    () => `public-play-generator-create:${clubId}:${generatorKind}`,
    [clubId, generatorKind]
  );
  const writesEnabled = status?.writes_enabled === true;

  const participantNames = useMemo(
    () => rosterNamesFromText(participantText),
    [participantText]
  );
  const automaticSetup = useMemo(
    () => recommendedGeneratorSetup(generatorKind, playFormat, targetCount, doublesCourtCount, singlesCourtCount, moneyball, sixPlayerMoneyballRounds),
    [generatorKind, playFormat, targetCount, doublesCourtCount, singlesCourtCount, moneyball, sixPlayerMoneyballRounds]
  );
  const rosterReady = participantNames.length === targetCount && (!moneyball || participantNames.every(name => Number(linkedPlayerIds[normalizeRosterName(name)] || 0) > 0));
  const mixedSetupValid = playFormat !== "doubles_singles" || (
    doublesCourtCount >= 1 &&
    singlesCourtCount >= 1 &&
    doublesCourtCount * 4 + singlesCourtCount * 2 <= targetCount
  );

  async function requestJson<T>(path: string, options?: RequestInit): Promise<T> {
    if (!apiBase) {
      throw new ApiRequestError("This play tool is temporarily unavailable. Please try again.", 503);
    }
    const headers = new Headers(options?.headers);
    if (options?.body) headers.set("Content-Type", "application/json");
    const response = await fetch(apiUrl(apiBase, path), {
      ...options,
      headers,
      cache: "no-store"
    });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      if (
        payload?.detail === "Score entry is temporarily unavailable." ||
        payload?.detail === "Live sessions are temporarily unavailable. Please try again later."
      ) {
        throw new ApiRequestError("This play tool is temporarily unavailable.", response.status);
      }
      // The API reserves 400 string details for user-correctable validation.
      if (response.status === 400 && typeof payload?.detail === "string" && payload.detail.trim()) {
        throw new ApiRequestError(payload.detail, response.status);
      }
      throw new ApiRequestError("We couldn't complete that request. Please try again.", response.status);
    }
    return payload as T;
  }

  useEffect(() => {
    setStartSucceeded(false);
    setStartedSessionUrl(null);
    setDraftHydrated(false);
    const stored = readPlayGeneratorDraft<PreviewEvent>(draftKey);
    if (stored) {
      setTitle(stored.title);
      setEventFormat(generatorKind === "round_robin" ? stored.eventFormat || "standard" : "standard");
      setPlayFormat(stored.playFormat);
      setStandingsSort(stored.standingsSort || "wins");
      setScoringMode(generatorKind === "round_robin" ? stored.scoringMode || "scored" : "scored");
      setRatingMode(stored.ratingMode === "rated" ? "rated" : "unrated");
      setTargetCount(stored.targetCount);
      setCupDraft(cupSettings(cupCount(stored.targetCount), stored.worldCup));
      setSixPlayerMoneyballRounds(stored.sixPlayerMoneyballRounds === 9 ? 9 : 6);
      const mixedSetup = recommendedMixedCourtSetup(stored.targetCount);
      setDoublesCourtCount(stored.doublesCourtCount || mixedSetup.doublesCourtCount);
      setSinglesCourtCount(stored.singlesCourtCount || mixedSetup.singlesCourtCount);
      setParticipantText(stored.participantText);
      setLinkedPlayerIds(stored.linkedPlayerIds);
      setPreview(stored.preview);
      if (stored.preview) {
        setMessage("Restored your unsaved schedule preview.");
      }
    }
    setDraftHydrated(true);
  }, [draftKey, generatorKind]);

  useEffect(() => {
    setPendingStart(Boolean(readPendingStartPayload(startOperationStorageKey)));
  }, [startOperationStorageKey]);

  useEffect(() => {
    if (!draftHydrated || startSucceeded) return;
    writePlayGeneratorDraft(draftKey, {
      title,
      playFormat,
      standingsSort,
      eventFormat,
      worldCup: cupDraft,
      scoringMode,
      ratingMode,
      targetCount,
      sixPlayerMoneyballRounds,
      doublesCourtCount,
      singlesCourtCount,
      participantText,
      linkedPlayerIds,
      preview
    });
  }, [
    draftHydrated,
    startSucceeded,
    draftKey,
    title,
    playFormat,
    standingsSort,
    eventFormat,
    cupDraft,
    scoringMode,
    ratingMode,
    targetCount,
    sixPlayerMoneyballRounds,
    doublesCourtCount,
    singlesCourtCount,
    participantText,
    linkedPlayerIds,
    preview
  ]);

  const invalidatePreview = useCallback((): void => {
    setPreview(null);
    setMessage(null);
  }, []);

  function requestBody(): Record<string, unknown> {
    if (!rosterReady) {
      throw new GeneratorSetupError(participantNames.length === targetCount && moneyball ? "Link or create a club profile for every Moneyball player before previewing." : `Add exactly ${targetCount} unique players before previewing.`);
    }
    if (ratingMode === "rated" && !ratingReviewReady) throw new Error("Review starting ratings and link every player before rated play.");
    if (!mixedSetupValid) {
      throw new GeneratorSetupError("Choose a doubles and singles court mix that fits the selected player count.");
    }
    const participantPlayerIds = Object.fromEntries(
      participantNames.flatMap((name) => {
        const playerId = Number(linkedPlayerIds[normalizeRosterName(name)] || 0);
        return playerId > 0 ? [[name, playerId]] : [];
      })
    );
    return {
      generator_kind: generatorKind,
      event_format: generatorKind === "round_robin" ? eventFormat : "standard",
      ...(worldCup ? { world_cup: cup } : {}),
      play_format: playFormat,
      standings_sort: worldCup ? "wins" : moneyball ? "differential" : standingsSort,
      scoring_mode: generatorKind === "round_robin" ? scoringMode : "scored",
      rating_mode: ratingMode,
      title: title.trim(),
      participant_names: participantNames,
      participant_player_ids: participantPlayerIds,
      total_rounds: worldCup ? poolRounds(cup.pool_size) : automaticSetup.totalRounds,
      // Zero lets the engine recalculate courts as late arrivals join later rounds.
      court_count: generatorKind === "round_robin" && playFormat !== "doubles_singles"
        ? 0
        : automaticSetup.courtCount,
      doubles_court_count: automaticSetup.doublesCourtCount,
      singles_court_count: automaticSetup.singlesCourtCount
    };
  }

  async function generatePreview(): Promise<void> {
    if (creationPending) return;
    setBusy(true);
    setMessage(null);
    try {
      const body = requestBody();
      const payload = await requestJson<PreviewResponse>(
        `/clubs/${encodeURIComponent(clubId)}/play-generators/preview`,
        { method: "POST", body: JSON.stringify(body) }
      );
      setPreview(payload.preview);
      setMessage(
        worldCup ? "Opening pools are ready. Final groups are drawn from the saved scores." : moneyball
          ? `Fixed Moneyball schedule: ${payload.preview.rounds.length} rounds. Complete every scheduled game to decide the winner.`
          : generatorKind === "round_robin"
          ? `Starting schedule: ${payload.preview.rounds.length} rounds. Add more as needed during play.`
          : "Round 1 is ready. Each later round will be based on the saved scores."
      );
    } catch (error) {
      setPreview(null);
      setMessage(workspaceErrorMessage(error, "We couldn't preview the schedule. Please try again."));
    } finally {
      setBusy(false);
    }
  }

  async function startSession(): Promise<void> {
    if (creationPending) return;
    if (startSucceeded) return;
    let requestPayload = readPendingStartPayload(startOperationStorageKey);
    const isRecoveryAttempt = Boolean(requestPayload);
    if (!requestPayload && !preview) return;
    if (!apiBase) {
      setPendingStart(Boolean(requestPayload));
      setMessage("This play tool is temporarily unavailable. Please try again later.");
      return;
    }

    if (!requestPayload && preview) {
      try {
        requestPayload = {
          ...requestBody(),
          preview_fingerprint: preview.previewFingerprint,
          idempotency_key: operationKey()
        };
      } catch (error) {
        setMessage(
          workspaceErrorMessage(
            error,
            "We couldn't prepare the session. Please check the setup and try again."
          )
        );
        return;
      }
      try {
        if (!writeGeneratorBrowserValue(startOperationStorageKey, JSON.stringify(requestPayload))) throw new Error("Browser storage unavailable");
      } catch {
        setMessage("Your browser couldn't save this start attempt, so no session was started. Please try again.");
        return;
      }
    }
    if (!requestPayload) return;

    setPendingStart(isRecoveryAttempt);
    setBusy(true);
    setMessage(null);
    let sessionConfirmed = false;
    try {
      const payload = await requestJson<StartResponse>(
        `/clubs/${encodeURIComponent(clubId)}/play-generators/sessions`,
        { method: "POST", body: JSON.stringify(requestPayload) }
      );
      const session = payload.session;
      const editToken = String(payload.edit_token || "");
      if (!session?.session_key || !editToken) {
        throw new Error("The session start response was incomplete.");
      }
      rememberGeneratorEditToken(clubId, session.session_key, editToken);
      sessionConfirmed = true;
      setStartSucceeded(true);
      setPendingStart(!clearPendingStartPayload(startOperationStorageKey));
      clearPlayGeneratorDraft(draftKey);
      const path = `/clubs/${clubId}/${generatorSlug(generatorKind)}/sessions/${encodeURIComponent(
        session.session_key
      )}/rounds/${session.current_round_number || 1}`;
      const sessionUrl = `${path}#edit=${encodeURIComponent(editToken)}`;
      setStartedSessionUrl(sessionUrl);
      router.push(sessionUrl);
      router.refresh();
    } catch (error) {
      if (sessionConfirmed) {
        setStartSucceeded(true);
        setPendingStart(!clearPendingStartPayload(startOperationStorageKey));
        setMessage("The session started, but it didn't open automatically. Use the link below to open it.");
      } else if (isDefinitiveStartRejection(error)) {
        setPendingStart(!clearPendingStartPayload(startOperationStorageKey));
        setMessage(error.message);
      } else {
        setPendingStart(true);
        setMessage(
          "We couldn't confirm that the session started. Try again here before creating another one; we'll resend the same setup."
        );
      }
    } finally {
      setBusy(false);
    }
  }

  function downloadCsv(): void {
    if (!preview) return;
    const participants = participantMap(preview);
    const rows = [
      ["Round", "Format", "Court", "Mini round", "Side A", "Score A", "Score B", "Side B", "Byes"]
    ];
    for (const round of preview.rounds) {
      const byes = (round.byeParticipantIds || [])
        .map((id) => participants.get(id)?.name || id)
        .join(" / ");
      const matches = flattenMatches(round);
      if (!matches.length) {
        rows.push([String(round.number), "", "", "", "", "", "", "", byes]);
      }
      for (const match of matches) {
        rows.push([
          String(round.number),
          matchFormatLabel(match, preview.playFormat),
          match.courtLabel || String(match.court || ""),
          String(match.miniRound || ""),
          sideLabel(match.sideA || match.teamA, participants),
          "",
          "",
          sideLabel(match.sideB || match.teamB, participants),
          preview.worldCup ? (match.byeParticipantIds ?? []).map(id => participants.get(id)?.name || id).join(" / ") : byes
        ]);
      }
    }
    if (preview.worldCup) {
      const header = rows.shift()!;
      rows.sort((a, b) => a[2].localeCompare(b[2]) || Number(a[0]) - Number(b[0]));
      rows.unshift(header);
    }
    const csv = rows.map((row) => row.map(csvEscape).join(",")).join("\n");
    downloadBlob(csv, "text/csv;charset=utf-8", `${generatorSlug(generatorKind)}-schedule.csv`);
  }

  async function downloadPdf(): Promise<void> {
    if (!preview) return;
    const pdfWindow = preparePdfWindow();
    try {
      const { jsPDF } = await import("jspdf");
    const doc = new jsPDF({ orientation: "landscape", unit: "pt", format: "letter" });
    const participants = participantMap(preview);
    const pageWidth = doc.internal.pageSize.getWidth();
    const pageHeight = doc.internal.pageSize.getHeight();
    const margin = 24;
    const titleHeight = 34;
    const blocks = preview.worldCup ? openingCards(preview.worldCup, participants, preview.rounds)
      .map(pool => [pool.label, ...pool.games.map(g => "R" + g.round + " C" + g.court + " " + g.a + " ___ - ___ " + g.b + (g.bye ? "  Bye - " + g.bye : ""))])
      : preview.rounds.map((round) => {
      const lines = [`Round ${round.number}`];
      for (const match of flattenMatches(round)) {
        const court = match.courtLabel || (match.court ? `C${match.court}` : "");
        const mini = match.miniRound ? `.${match.miniRound}` : "";
        lines.push(
          `${matchFormatLabel(match, preview.playFormat)} ${court}${mini} ${sideLabel(match.sideA || match.teamA, participants)}  ___ - ___  ${sideLabel(
            match.sideB || match.teamB,
            participants
          )}`.trim()
        );
      }
      const byeNames = (round.byeParticipantIds || [])
        .map((id) => participants.get(id)?.name || id)
        .join(", ");
      if (byeNames) lines.push(`Byes: ${byeNames}`);
      return lines;
    });
    const totalLines = blocks.reduce((sum, lines) => sum + lines.length + 1, 0);
    const columns = totalLines > 90 ? 4 : totalLines > 56 ? 3 : 2;
    const availableHeight = pageHeight - margin * 2 - titleHeight;
    const linesPerColumn = Math.max(1, Math.ceil(totalLines / columns));
    const fontSize = Math.max(4.5, Math.min(8.5, availableHeight / (linesPerColumn * 1.28)));
    const lineHeight = fontSize * 1.28;
    const columnWidth = (pageWidth - margin * 2) / columns;

    doc.setFont("helvetica", "bold");
    doc.setFontSize(13);
    doc.text(`${preview.name} - ${playFormatLabel(preview.playFormat)}`, margin, margin + 11);
    doc.setFont("helvetica", "normal");
    doc.setFontSize(7);
    doc.text(
      generatorKind === "ladder"
        ? "Ladder preview: Round 1 only. Later rounds depend on results."
        : preview.worldCup ? "World Cup - opening pools. Confirm the finals after pool play."
        : `${preview.totalRounds} starting rounds - add more during play`,
      margin,
      margin + 24
    );

    let column = 0;
    let y = margin + titleHeight;
    for (const lines of blocks) {
      const blockHeight = (lines.length + 1) * lineHeight;
      if (y + blockHeight > pageHeight - margin && column < columns - 1) {
        column += 1;
        y = margin + titleHeight;
      }
      const x = margin + column * columnWidth;
      lines.forEach((line, index) => {
        doc.setFont("helvetica", index === 0 ? "bold" : "normal");
        doc.setFontSize(index === 0 ? fontSize + 0.5 : fontSize);
        const clipped = doc.splitTextToSize(line, columnWidth - 10)[0] || line;
        doc.text(clipped, x, y);
        y += lineHeight;
      });
      y += lineHeight * 0.45;
    }
    const filename = `${generatorSlug(generatorKind)}-schedule.pdf`;
    const blob = doc.output("blob");
    openPdfBlobInNewTab(blob, filename, pdfWindow);
    setMessage("Opened the PDF in a new tab. Your unsaved schedule remains here.");
    } catch {
      closePreparedPdfWindow(pdfWindow);
      setMessage("We couldn't open the schedule PDF. Please try again.");
    }
  }

  const previewParticipants = preview ? participantMap(preview) : new Map<string, Participant>();

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      <GeneratorResumeSessions key={`${clubId}:${generatorKind}`} apiBase={apiBase} clubId={clubId} generatorKind={generatorKind} />
      {!status?.enabled ? (
        <article style={{ ...cardStyle, background: "#fff7ed", color: "#9a3412" }}>
          <strong>This play tool is temporarily unavailable.</strong>
          <p>Please try again later.</p>
        </article>
      ) : null}

      <article style={cardStyle}>
        <h2 style={{ marginTop: 0 }}>1. Set up the session</h2>
        <p style={{ color: "#475569" }}>
          {worldCup ? "Choose the player count and pool sizes below. Each player gets a second round robin."
            : "Enter players in the starting order you want. Reorder them before previewing to change the schedule and bye order."}
        </p>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))",
            gap: "0.75rem",
            marginBottom: "1rem"
          }}
        >
          <label>
            Session title
            <br />
            <input
              value={title}
              onChange={(event) => {
                setTitle(event.target.value);
                invalidatePreview();
              }}
              style={inputStyle}
            />
          </label>
          {generatorKind === "round_robin" ? <label>
            Event format<br />
            <select aria-label="Event format" value={eventFormat} onChange={event => {
              const format = event.target.value as "standard" | "moneyball_expectations" | "world_cup";
              setEventFormat(format);
              if (format === "world_cup") {
                setPlayFormat("doubles"); setScoringMode("scored");
                setTargetCount(cupCount(targetCount));
              }
              if (format === "moneyball_expectations") {
                setPlayFormat("doubles"); setScoringMode("scored");
                if (targetCount !== 6 && targetCount % 4 !== 0 && targetCount % 4 !== 1) setTargetCount(8);
              }
              invalidatePreview();
            }} style={inputStyle}>
              <option value="standard">Standard round robin</option>
              <option value="world_cup">World Cup</option>
              <option value="moneyball_expectations">Moneyball vs Expectations</option>
            </select>
            {moneyball ? <small style={{ display: "block", marginTop: ".5rem" }}>
              {targetCount} players · {automaticSetup.totalRounds} fixed rounds · games to 11, win by two. 100 pesos each; winner takes the {targetCount * 100}-peso pool.
              Select rated club players. The lineup, ratings and scheduled slots freeze before play. Substitutions disqualify both players from winning. Best performance against expectations wins; close losses can help. This is a trial format.
            </small> : null}
          </label> : null}
          <label>
            Play format
            <br />
            <select
              disabled={moneyball || worldCup}
              value={playFormat}
              onChange={(event) => {
                const nextFormat = event.target.value as PlayFormat;
                const nextCount = Math.max(targetCount, nextFormat === "singles" ? 2 : nextFormat === "doubles_singles" ? 6 : 4);
                setPlayFormat(nextFormat);
                setTargetCount(nextCount);
                if (nextFormat === "doubles_singles") {
                  const mixedSetup = recommendedMixedCourtSetup(nextCount);
                  setDoublesCourtCount(mixedSetup.doublesCourtCount);
                  setSinglesCourtCount(mixedSetup.singlesCourtCount);
                }
                invalidatePreview();
              }}
              style={inputStyle}
            >
              <option value="doubles">Doubles</option>
              <option value="singles">Singles</option>
              {generatorKind === "round_robin" ? (
                <option value="doubles_singles">Doubles + Singles Mix</option>
              ) : null}
            </select>
          </label>
          <label>
            Match rating
            <br />
            <select aria-label="Match rating" value={ratingMode} onChange={event => {
              const mode = event.target.value as "rated" | "unrated";
              setRatingMode(mode); setRatingReviewReady(false);
              if (mode === "rated") setScoringMode("scored");
              invalidatePreview();
            }} style={inputStyle}>
              <option value="unrated">Unrated — stats only, no rating changes</option>
              <option value="rated">Rated — update player ratings after approval</option>
            </select>
            <small style={{ display: "block", marginTop: "0.35rem", color: "#64748b" }}>Choose before starting. This stays fixed for the session. Submit scored results afterward for admin approval.</small>
          </label>
          {generatorKind === "round_robin" ? (
            <>
              <label>
                Round scoring
                <br />
                <select
                  value={scoringMode}
                  disabled={ratingMode === "rated" || moneyball || worldCup}
                  onChange={(event) => {
                    setScoringMode(event.target.value as ScoringMode);
                    invalidatePreview();
                  }}
                  style={inputStyle}
                >
                  <option value="scored">Scored — enter scores and show standings</option>
                  <option value="unscored">Unscored — mark each round played</option>
                </select>
                <small style={{ display: "block", marginTop: "0.35rem", color: "#64748b" }}>
                  {worldCup ? "Every scheduled game counts toward pool standings." : "Unscored sessions have no score fields or standings between rounds."}
                </small>
              </label>
              {scoringMode === "scored" && !moneyball && !worldCup ? (
                <label>
                  Standings ranked by
                  <br />
                  <select
                    value={standingsSort}
                    onChange={(event) => {
                      setStandingsSort(event.target.value as StandingsSort);
                      invalidatePreview();
                    }}
                    style={inputStyle}
                  >
                    <option value="wins">Total wins</option>
                    <option value="points">Total points</option>
                    <option value="differential">Point differential</option>
                  </select>
                  <small style={{ display: "block", marginTop: "0.35rem", color: "#64748b" }}>
                    Standings will be ranked by this stat.
                  </small>
                </label>
              ) : null}
            </>
          ) : null}
        </div>

        <GeneratorRosterSetup
          apiBase={apiBase}
          clubKey={clubId}
          creationClubId={creationClubId}
          creationAccessToken={canCreatePlayer ? accessToken : undefined}
          creationDraftKey={draftKey}
          onCreationPendingChange={setCreationPending}
          ratedSetup={ratingMode === "rated"}
          ratingReviewAccessToken={canCreatePlayer ? accessToken : undefined}
          onRatingReviewReadyChange={setRatingReviewReady}
          disabled={busy || pendingStart || startSucceeded}
          generatorKind={generatorKind}
          playFormat={playFormat}
          moneyballOnly={moneyball}
          worldCup={worldCup ? { counts: cupCounts, settings: <WorldCupSetup count={targetCount} value={cup}
            onChange={value => { setCupDraft(value); invalidatePreview(); }} /> } : undefined}
          sixPlayerMoneyballRounds={sixPlayerMoneyballRounds}
          onSixPlayerMoneyballRoundsChange={setSixPlayerMoneyballRounds}
          targetCount={targetCount}
          participantText={participantText}
          linkedPlayerIds={linkedPlayerIds}
          doublesCourtCount={doublesCourtCount}
          singlesCourtCount={singlesCourtCount}
          onTargetCountChange={worldCup ? count => setTargetCount(cupCount(count)) : setTargetCount}
          onDoublesCourtCountChange={setDoublesCourtCount}
          onSinglesCourtCountChange={setSinglesCourtCount}
          onParticipantTextChange={setParticipantText}
          onLinkedPlayerIdsChange={setLinkedPlayerIds}
          onInvalidate={invalidatePreview}
        />
        <div style={{ marginTop: "0.9rem", display: "flex", gap: "0.6rem", flexWrap: "wrap" }}>
          <button
            type="button"
            onClick={() => void generatePreview()}
            disabled={busy || creationPending || pendingStart || startSucceeded || !rosterReady || !mixedSetupValid || (ratingMode === "rated" && !ratingReviewReady)}
            style={primaryButton}
          >
            {busy ? "Generating…" : "Preview matchups"}
          </button>
        </div>
        {message ? (
          <p
            role="status"
            aria-live="polite"
            style={{ color: /couldn|unable|error|must|requires|changed/i.test(message) ? "#b91c1c" : "#166534" }}
          >
            {message}
          </p>
        ) : null}
        {startedSessionUrl ? (
          <p>
            <Link href={startedSessionUrl} style={{ fontWeight: 800 }}>Open the session you just started →</Link>
          </p>
        ) : null}
      </article>

      {pendingStart && !startSucceeded ? (
        <article style={{ ...cardStyle, background: "#fff7ed", color: "#9a3412" }}>
          <h2 style={{ marginTop: 0 }}>Session start not confirmed</h2>
          <p>
            Try again here before starting another session. We’ll resend the same setup so you
            don’t create a duplicate.
          </p>
          <button
            type="button"
            onClick={() => void startSession()}
            disabled={busy || creationPending || !writesEnabled}
            style={primaryButton}
          >
            {busy ? "Trying again…" : "Try starting again"}
          </button>
        </article>
      ) : null}

      {preview ? (
        <article style={{ ...cardStyle, minWidth: 0 }}>
          <h2 style={{ marginTop: 0 }}>2. Preview before starting</h2>
          <p style={{ color: "#475569" }}>
            {worldCup ? "Check the opening pools and matchups. Reorder the roster above to adjust the draw. After pool play, review the qualifiers and confirm the final pools."
              : moneyball
              ? "Review all fixed matchups and byes. Change the starting roster order above and regenerate before starting; every scheduled game must be completed to decide the winner."
              : generatorKind === "ladder"
              ? "Only Round 1 is shown. Round 2 and later are generated from saved results."
              : scoringMode === "unscored"
                ? "Review the starting schedule, matchups, and byes. Keep adding rounds for as long as you want. During play, use Mark round played to move directly to the next round."
                : "Review the starting schedule, matchups, and byes. Keep adding rounds for as long as you want. Change the roster order above and regenerate when needed."}
          </p>
          <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap", marginBottom: "1rem" }}>
            <button type="button" onClick={downloadCsv} style={secondaryButton}>
              Download CSV
            </button>
            <button type="button" onClick={() => void downloadPdf()} style={secondaryButton}>
              Download one-sheet PDF (opens new tab)
            </button>
            {!pendingStart && !startSucceeded ? (
              <button
                type="button"
                onClick={() => void startSession()}
                disabled={busy || creationPending || !writesEnabled}
                style={primaryButton}
              >
                {busy ? "Starting…" : `Start ${ratingMode} session`}
              </button>
            ) : null}
          </div>

          {preview.worldCup && <WorldCupDraw draw={preview.worldCup} names={previewParticipants} rounds={preview.rounds} />}
          {moneyball ? <GeneratorMoneyballExpectations rows={preview.moneyballExpectations} format={preview.moneyball} /> : null}

          <div style={{ display: "grid", gap: "0.85rem" }}>
            {!preview.worldCup && preview.rounds.map((round) => {
              const roundMatches = flattenMatches(round);
              const byes = (round.byeParticipantIds || [])
                .map((id) => previewParticipants.get(id)?.name || id)
                .join(", ");
              const doublesGames = round.formatCounts?.doubles ?? roundMatches.filter(
                (match) => matchFormatLabel(match, preview.playFormat) === "Doubles"
              ).length;
              const singlesGames = round.formatCounts?.singles ?? roundMatches.filter(
                (match) => matchFormatLabel(match, preview.playFormat) === "Singles"
              ).length;
              return (
                <section
                  key={round.number}
                  style={{ border: "1px solid #cbd5e1", borderRadius: "12px", padding: "0.85rem" }}
                >
                  <h3 style={{ marginTop: 0 }}>Round {round.number}</h3>
                  {preview.playFormat === "doubles_singles" ? (
                    <p style={{ margin: "-0.25rem 0 0.65rem", color: "#475569" }}>
                      {doublesGames} doubles game{doublesGames === 1 ? "" : "s"} · {singlesGames} singles game{singlesGames === 1 ? "" : "s"}
                    </p>
                  ) : null}
                  <div style={{ display: "grid", gap: "0.45rem" }}>
                    {roundMatches.map((match) => (
                      <div
                        key={match.id}
                        style={{
                          display: "grid",
                          gridTemplateColumns: "7.5rem minmax(0, 1fr) auto minmax(0, 1fr)",
                          gap: "0.6rem",
                          alignItems: "center",
                          padding: "0.45rem",
                          background: "#f8fafc",
                          borderRadius: "8px"
                        }}
                      >
                        <span style={{ color: "#64748b" }}>
                          {matchFormatLabel(match, preview.playFormat)} · {match.courtLabel || `Court ${match.court || "—"}`}
                          {match.miniRound ? `.${match.miniRound}` : ""}
                        </span>
                        <strong>{sideLabel(match.sideA || match.teamA, previewParticipants)}</strong>
                        <span>vs.</span>
                        <strong style={{ textAlign: "right" }}>
                          {sideLabel(match.sideB || match.teamB, previewParticipants)}
                        </strong>
                      </div>
                    ))}
                  </div>
                  {byes ? <p style={{ marginBottom: 0 }}><strong>Byes:</strong> {byes}</p> : null}
                  {(round.warnings || []).map((warning) => (
                    <p key={warning} style={{ marginBottom: 0, color: "#92400e" }}>
                      {warning}
                    </p>
                  ))}
                </section>
              );
            })}
          </div>
        </article>
      ) : null}

    </div>
  );
}
