"use client";

import Link from "next/link";
import { useMemo, useRef, useState } from "react";
import dynamic from "next/dynamic";
import { ConfirmAction } from "@/components/ConfirmAction";
import { actionSuccess, type ActionCompletion } from "@/components/interaction";
import type {
  AdminLeagueManagerDetailResponse,
  AdminLeagueManagerRosterRow,
  AdminLeagueManagerStatusResponse
} from "@/lib/adminLeagueManagerApi";
import { useAuthenticatedAutoLoad, useLatestRequestGuard } from "@/lib/useAuthenticatedAutoLoad";
import { useAdminSession } from "@/lib/useAdminSession";

const CourtReserveRosterImport = dynamic(() => import("@/components/CourtReserveRosterImport"), { ssr: false });

type Props = {
  apiBase: string | null;
  clubId: string;
  status: AdminLeagueManagerStatusResponse;
  initialLeague: string;
};
type BatchResponse = {
  ok: boolean;
  committed?: boolean;
  updated_count?: number;
  detail?: AdminLeagueManagerDetailResponse;
};
type RosterFilter = "all" | "in_league" | "not_in_league" | "inactive";

const cardStyle = { border: "1px solid #e2e8f0", borderRadius: "14px", padding: "1rem", background: "white" };
const inputStyle = { width: "100%", padding: "0.55rem", border: "1px solid #cbd5e1", borderRadius: "8px", font: "inherit" };
const buttonStyle = { padding: "0.6rem 0.9rem", borderRadius: "999px", border: "1px solid #0f172a", background: "#0f172a", color: "white", fontWeight: 800 };
const ghostButtonStyle = { ...buttonStyle, background: "white", color: "#0f172a" };

function apiUrl(apiBase: string, path: string): string {
  return `${apiBase.replace(/\/$/, "")}${path}`;
}

function operationKey(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") return `league-roster:${crypto.randomUUID()}`;
  return `league-roster:${Date.now()}:${Math.random().toString(16).slice(2)}`;
}

export default function LeagueRosterPanel({ apiBase, clubId, status, initialLeague }: Props) {
  const { accessToken, loading: sessionLoading } = useAdminSession();
  const [detail, setDetail] = useState<AdminLeagueManagerDetailResponse | null>(null);
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<RosterFilter>("in_league");
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [action, setAction] = useState<"activate" | "deactivate">("deactivate");
  const [idempotencyKey, setIdempotencyKey] = useState(operationKey);
  const [busy, setBusy] = useState(false);
  const [importOpen, setImportOpen] = useState(false);
  const importOperation = useRef<{ ids: string; key: string } | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const detailRequest = useLatestRequestGuard(`${accessToken}\u0000${initialLeague}`, clearProtectedState);
  const actionRequest = useLatestRequestGuard(accessToken);

  async function requestJson<T>(path: string, options?: RequestInit): Promise<T> {
    if (!apiBase) throw new Error("API base URL is not configured.");
    if (!accessToken) throw new Error("Sign in before editing a league roster.");
    const headers = new Headers(options?.headers);
    headers.set("Authorization", `Bearer ${accessToken}`);
    if (options?.body) headers.set("Content-Type", "application/json");
    const response = await fetch(apiUrl(apiBase, path), { ...options, headers });
    const payload = await response.json().catch(() => null);
    if (!response.ok) throw new Error(String(payload?.detail || `API error (${response.status})`));
    return payload as T;
  }

  function clearProtectedState() {
    actionRequest.invalidate();
    setDetail(null);
    setImportOpen(false);
    importOperation.current = null;
    setSelectedIds([]);
    setFilter("in_league");
    setAction("deactivate");
    setBusy(false);
    setMessage(null);
  }

  async function loadDetail() {
    const generation = detailRequest.begin();
    setBusy(true);
    setMessage(null);
    try {
      const payload = await requestJson<AdminLeagueManagerDetailResponse>(
        `/admin/clubs/${encodeURIComponent(clubId)}/league-manager/leagues/${encodeURIComponent(initialLeague)}`
      );
      if (!detailRequest.isCurrent(generation)) return;
      setDetail(payload);
      setSelectedIds([]);
      setFilter("in_league");
      setAction("deactivate");
      setIdempotencyKey(operationKey());
    } catch (error) {
      if (detailRequest.isCurrent(generation)) {
        setMessage(error instanceof Error ? error.message : "Unable to load the roster.");
      }
    } finally {
      if (detailRequest.isCurrent(generation)) setBusy(false);
    }
  }

  function resetOperation(nextAction = action) {
    setAction(nextAction);
    setSelectedIds([]);
    setIdempotencyKey(operationKey());
    setMessage(null);
    setFilter(nextAction === "activate" ? "not_in_league" : "in_league");
  }

  function changeFilter(nextFilter: RosterFilter) {
    setFilter(nextFilter);
    setSelectedIds([]);
    setIdempotencyKey(operationKey());
    setMessage(null);
    if (nextFilter === "not_in_league") setAction("activate");
    if (nextFilter === "in_league") setAction("deactivate");
  }

  async function saveBatch(confirmationText: string, ids = selectedIds, batchAction = action, requestKey = idempotencyKey): Promise<ActionCompletion> {
    if (!ids.length) {
      const error = new Error("Select at least one player.");
      setMessage(error.message);
      throw error;
    }
    const generation = actionRequest.begin();
    setBusy(true);
    setMessage(null);
    try {
      const payload = await requestJson<BatchResponse>(
        `/admin/clubs/${encodeURIComponent(clubId)}/league-manager/leagues/${encodeURIComponent(initialLeague)}/roster/batch`,
        {
          method: "POST",
          body: JSON.stringify({
            action: batchAction,
            player_ids: ids,
            starting_rating: null,
            idempotency_key: requestKey,
            confirmation_text: confirmationText,
            source: "next_selected_league_roster_page"
          })
        }
      );
      if (!actionRequest.isCurrent(generation)) throw new Error("The admin session changed before the roster batch response was applied.");
      if (payload.detail) setDetail(payload.detail);
      else await loadDetail();
      const count = payload.updated_count ?? ids.length;
      setMessage(`${batchAction === "activate" ? "Added" : "Removed"} ${count} player${count === 1 ? "" : "s"}.`);
      setSelectedIds([]);
      setIdempotencyKey(operationKey());
      return actionSuccess(batchAction === "activate" ? "Players added" : "Players removed", `${count} player${count === 1 ? "" : "s"} ${count === 1 ? "was" : "were"} ${batchAction === "activate" ? "added to" : "removed from"} the league.`);
    } catch (error) {
      if (actionRequest.isCurrent(generation)) {
        setMessage(`${error instanceof Error ? error.message : "Unable to update the roster."} The same request key is retained for a safe retry.`);
      }
      throw error;
    } finally {
      if (actionRequest.isCurrent(generation)) setBusy(false);
    }
  }

  async function importRoster(selection: { playerIds: number[]; requestedRatings: Record<string, string> }) {
    const currentIds = new Set((detail?.roster || []).filter(row => row.in_league).map(row => row.player_id));
    const ids = selection.playerIds.filter(id => !currentIds.has(id));
    if (!ids.length) {
      setMessage("Every imported player is already in this league. Starting estimates have been reviewed.");
      setImportOpen(false);
      return;
    }
    const fingerprint = [...ids].sort((a, b) => a - b).join(",");
    if (importOperation.current?.ids !== fingerprint) importOperation.current = { ids: fingerprint, key: operationKey() };
    await saveBatch("SAVE LEAGUE ROSTER BATCH", ids, "activate", importOperation.current.key);
    importOperation.current = null;
    setImportOpen(false);
  }

  useAuthenticatedAutoLoad(status.enabled ? `${accessToken}\u0000${initialLeague}` : "", loadDetail);

  const roster = useMemo(() => detail?.roster ?? [], [detail?.roster]);
  const visibleRows = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return roster.filter((row) => {
      if (needle && !`${row.player_name} ${row.player_id}`.toLowerCase().includes(needle)) return false;
      if (filter === "in_league" && !row.in_league) return false;
      if (filter === "not_in_league" && row.in_league) return false;
      if (filter === "inactive" && row.player_active !== false) return false;
      return true;
    });
  }, [filter, query, roster]);
  const hasUsableOverallRating = (row: AdminLeagueManagerRosterRow) => {
    const rating = Number(row.overall_rating);
    return Number.isFinite(rating) && rating >= 400 && rating <= 2800;
  };
  const rowSelectable = (row: AdminLeagueManagerRosterRow) =>
    action === "activate" ? !row.in_league && hasUsableOverallRating(row) : row.in_league;
  const visibleSelectable = visibleRows.filter(rowSelectable).map((row) => row.player_id);
  const allVisibleSelected = Boolean(visibleSelectable.length && visibleSelectable.every((id) => selectedIds.includes(id)));
  const unified = detail?.league.rules_config?.rating_mode === "overall_stats";
  const ladder = detail?.league.uses_ladder_ratings;
  function rosterRating(row: AdminLeagueManagerRosterRow) {
    if (ladder) {
      if (row.rating_jupr != null) return row.rating_jupr.toFixed(3) + " ladder";
      if (row.overall_rating_jupr != null) return row.overall_rating_jupr.toFixed(3) + " overall";
      return "Starting rating required";
    }
    const overall = row.overall_rating_jupr?.toFixed(2) ?? "—";
    return unified ? overall : overall + " / " + (row.rating_jupr?.toFixed(2) ?? "—");
  }

  const rosterMutable = detail?.capabilities?.roster_mutable !== false;

  if (!status.enabled) {
    return <article style={{ ...cardStyle, background: "#f8fafc" }}>League Manager is currently unavailable.</article>;
  }

  if (sessionLoading) return <p role="status">Checking admin access…</p>;

  if (!accessToken) {
    return (
      <article style={{ ...cardStyle, background: "#fffbeb", borderColor: "#fde68a" }}>
        <h2 style={{ marginTop: 0 }}>Admin sign-in required</h2>
        <p><Link href="/admin/login">Open admin login</Link></p>
      </article>
    );
  }

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      {busy && !detail ? <p role="status">Loading {initialLeague} roster…</p> : null}
      {detail ? (
        <article style={cardStyle}>
          {rosterMutable ? <section style={{ marginBottom: "1rem" }}>
            <button type="button" onClick={() => setImportOpen(value => !value)} disabled={busy} style={ghostButtonStyle}>{importOpen ? "Close CourtReserve import" : "Import CourtReserve roster"}</button>
            <p style={{ color: "#475569" }}>Import names and skill estimates from a CourtReserve CSV or pasted report. Existing rated players keep their PCS JUPR; only players without rated history need a starting estimate reviewed.</p>
            {importOpen && apiBase ? <CourtReserveRosterImport apiBase={apiBase} clubId={clubId} accessToken={accessToken} players={roster.map(row => ({ id: row.player_id, name: row.player_name }))} matchFormat={detail.league.match_format === "singles" ? "singles" : "doubles"} disabled={busy} onImport={importRoster} onCancel={() => setImportOpen(false)} submitLabel="Add imported players to league" /> : null}
          </section> : null}
          {!rosterMutable ? <p style={{ color: "#92400e" }}>This roster is available for review only while the league is {detail.league.status}.</p> : null}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: "0.75rem", alignItems: "end" }}>
            <label><strong>Search players</strong><br /><input type="search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Name or player ID" style={inputStyle} /></label>
            <label><strong>Show</strong><br /><select value={filter} onChange={(event) => changeFilter(event.target.value as RosterFilter)} style={inputStyle}><option value="not_in_league">Eligible to add</option><option value="in_league">Current members</option><option value="all">All club players</option><option value="inactive">Hidden from leaderboards</option></select></label>
            {rosterMutable ? <label><strong>Action</strong><br /><select value={action} onChange={(event) => resetOperation(event.target.value as "activate" | "deactivate")} style={inputStyle}><option value="activate">Add players</option><option value="deactivate">Remove players</option></select></label> : null}
          </div>

          {unified ? <p>Players use their overall doubles rating. Only this league’s games count toward standings.</p> : rosterMutable && action === "activate" ? <p style={{ color: "#475569" }}><strong>League starting rating:</strong> each selected player starts this league from their current Overall JUPR. Players without an overall rating cannot be selected; enter their reviewed rating in Player Editor first.</p> : null}

          {rosterMutable ? <p style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
            <button type="button" onClick={() => setSelectedIds(allVisibleSelected ? selectedIds.filter((id) => !visibleSelectable.includes(id)) : Array.from(new Set([...selectedIds, ...visibleSelectable])))} disabled={!visibleSelectable.length || !rosterMutable} style={ghostButtonStyle}>{allVisibleSelected ? "Clear visible" : "Select visible"}</button>
            <button type="button" onClick={() => setSelectedIds([])} disabled={!selectedIds.length} style={ghostButtonStyle}>Clear selection</button>
          </p> : null}

          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", minWidth: "650px" }}>
              <thead><tr>{rosterMutable ? <th style={{ textAlign: "left", padding: "0.5rem", borderBottom: "1px solid #cbd5e1" }}>Select</th> : null}<th style={{ textAlign: "left", padding: "0.5rem", borderBottom: "1px solid #cbd5e1" }}>Player</th><th style={{ textAlign: "left", padding: "0.5rem", borderBottom: "1px solid #cbd5e1" }}>Membership</th><th style={{ textAlign: "left", padding: "0.5rem", borderBottom: "1px solid #cbd5e1" }}>{ladder ? "Ladder seed" : unified ? "Overall rating" : "Overall / league JUPR"}</th><th style={{ textAlign: "left", padding: "0.5rem", borderBottom: "1px solid #cbd5e1" }}>Record</th></tr></thead>
              <tbody>{visibleRows.map((row: AdminLeagueManagerRosterRow) => {
                const selected = selectedIds.includes(row.player_id);
                return <tr key={row.player_id}>{rosterMutable ? <td style={{ padding: "0.5rem", borderBottom: "1px solid #e2e8f0" }}><input aria-label={`Select ${row.player_name}`} type="checkbox" checked={selected} disabled={!rowSelectable(row)} onChange={(event) => { setSelectedIds((current) => event.target.checked ? [...current, row.player_id] : current.filter((id) => id !== row.player_id)); setIdempotencyKey(operationKey()); }} /></td> : null}<td style={{ padding: "0.5rem", borderBottom: "1px solid #e2e8f0" }}>{row.player_name}<br /><small>#{row.player_id}{row.player_active === false ? " · hidden from leaderboards" : !hasUsableOverallRating(row) ? " · set Overall JUPR first" : ""}</small></td><td style={{ padding: "0.5rem", borderBottom: "1px solid #e2e8f0" }}>{row.in_league ? "In league" : "Not in league"}</td><td style={{ padding: "0.5rem", borderBottom: "1px solid #e2e8f0" }}>{rosterRating(row)}</td><td style={{ padding: "0.5rem", borderBottom: "1px solid #e2e8f0" }}>{row.wins ?? 0}-{row.losses ?? 0}</td></tr>;
              })}</tbody>
            </table>
          </div>
          {!visibleRows.length ? <p style={{ color: "#64748b" }}>No players match these filters.</p> : null}
          {rosterMutable ? <p>
            <ConfirmAction
              triggerLabel={busy ? "Saving…" : action === "activate" ? (selectedIds.length === 1 ? "Add Player" : "Add Players") : (selectedIds.length === 1 ? "Remove Player" : "Remove Players")}
              title={`${action === "activate" ? "Add" : "Remove"} ${selectedIds.length === 1 ? "this player" : "these players"}?`}
              description={action === "activate" && !unified ? `Add ${selectedIds.length} selected player${selectedIds.length === 1 ? "" : "s"} and start each league rating from that player's current Overall JUPR.` : `Apply this single atomic roster change to ${selectedIds.length} selected player${selectedIds.length === 1 ? "" : "s"}.`}
              confirmLabel={action === "activate" ? "Yes, add players" : "Yes, remove players"}
              confirmationText="SAVE LEAGUE ROSTER BATCH"
              tone={action === "deactivate" ? "danger" : "default"}
              disabled={!rosterMutable || !selectedIds.length}
              busy={busy}
              onConfirm={(confirmationText) => saveBatch(confirmationText)}
            />
          </p> : null}
        </article>
      ) : null}
      {message ? <p role="status" style={{ color: /unable|error|required|stale|retry/i.test(message) ? "#b91c1c" : "#166534" }}>{message}</p> : null}
    </div>
  );
}
