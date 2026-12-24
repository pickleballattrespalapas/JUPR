"use client";

import Link from "next/link";
import { useState } from "react";
import { useAdminSession } from "@/lib/useAdminSession";
import { useAuthenticatedAutoLoad, useLatestRequestGuard } from "@/lib/useAuthenticatedAutoLoad";
import { matchesPlayerSearch } from "@/lib/playerSearch";
import { compareLevels, levelCsv, suggestedCheck, type Comparison, type LevelReport } from "@/lib/courtReserveLevels";
import styles from "./levels.module.css";

function day(iso: string) {
  return new Date(iso + "T12:00:00Z").toLocaleDateString("en-US", {
    month: "short", day: "numeric", year: "numeric", timeZone: "UTC"
  });
}

function rating(value: number | null) {
  if (value === null) return "—";
  const rounded = value.toFixed(3);
  // Don't show a 3.9998 as 4.000 beside a 3.75-3.99 recommendation.
  return Math.floor(Number(rounded) * 4) === Math.floor(value * 4) ? rounded : "< " + rounded;
}

type Props = { clubId: string; apiBase: string | null };

export default function LevelReview({ clubId, apiBase }: Props) {
  const { accessToken, loading, message } = useAdminSession();
  if (!accessToken) return <p>{loading ? "Checking access…" : <>{message} <Link href="/admin/login">Sign in to review levels</Link></>}</p>;
  return <ReviewList key={clubId + accessToken} apiBase={apiBase} clubId={clubId} token={accessToken} />;
}

function ReviewList({ clubId, apiBase, token }: Props & { token: string }) {
  const [report, setReport] = useState<LevelReport | null>(null);
  const [busy, setBusy] = useState(false), [error, setError] = useState("");
  const [start, setStart] = useState("");
  const guard = useLatestRequestGuard(clubId);
  async function load(from = "") {
    const generation = guard.begin();
    setBusy(true); setError(""); setReport(null);
    try {
      if (!apiBase) throw new Error("The PCS service is unavailable.");
      const path = "/admin/clubs/" + encodeURIComponent(clubId) + "/players/editor/courtreserve-levels";
      const response = await fetch(apiBase.replace(/\/$/, "") + path + (from ? "?start=" + encodeURIComponent(from) : ""), {
        headers: { Authorization: "Bearer " + token }, cache: "no-store"
      });
      const result = await response.json().catch(() => null);
      if (!response.ok || !Array.isArray(result?.rows)) {
        throw new Error(typeof result?.detail === "string" ? result.detail : "Unable to load the full review list.");
      }
      if (guard.isCurrent(generation)) { setReport(result); setStart(result.period.start_date); }
    } catch (err) {
      if (guard.isCurrent(generation)) setError(err instanceof Error ? err.message : "Unable to load ratings.");
    } finally {
      if (guard.isCurrent(generation)) setBusy(false);
    }
  }
  useAuthenticatedAutoLoad(token, () => load(), clubId);

  return <section className={styles.page}>
    <Link href="/admin/players">← Player Editor</Link>
    <p className={styles.eyebrow}>Tres Palapas · Staff review</p>
    <h1>CourtReserve levels</h1>
    <p>The highest overall doubles rating since the start date sets the proposed JUPR level.
      A later drop won’t lower it during this period. This list leaves profiles and registration unchanged.</p>
    <form className={styles.tools} onSubmit={event => { event.preventDefault(); void load(start); }}>
      <label>Start date<input type="date" value={start} max={report?.period.end_date} required disabled={busy}
        onChange={event => setStart(event.target.value)} /></label>
      <button disabled={busy || !start} className={styles.primary}>{report && start !== report.period.start_date ? "Apply date" : "Refresh list"}</button>
      <button type="button" disabled={busy} onClick={() => void load()}>Use current season</button>
    </form>
    {error && <p role="alert" className={styles.warning}>{error}</p>}
    {busy && <p role="status">Checking rated doubles results…</p>}
    {report && <Results report={report} />}
  </section>;
}

export function Results({ report }: { report: LevelReport }) {
  const [query, setQuery] = useState(""), [view, setView] = useState("played"), [minimum, setMinimum] = useState("");
  const [paste, setPaste] = useState(""), [compareError, setCompareError] = useState("");
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const { rows, levels, period } = report;
  const played = rows.filter(row => row.games);
  const options = [
    ["played", "Rated players", played.length],
    ["protected", "Higher level retained", played.filter(row => row.protected).length],
    ["flagged", "Check records", played.filter(row => row.flags.length || suggestedCheck(row, comparison).verify).length],
    ["idle", "No rated games", rows.length - played.length],
    ...(comparison ? [["updates", "Set or raise", played.filter(row => suggestedCheck(row, comparison).update).length]] : [])
  ] as const;
  const filtered = rows.filter(row => {
    if (query && !matchesPlayerSearch(row.name + " " + row.id, query)) return false;
    if (view === "idle") return !row.games;
    if (!row.games || (minimum && levels.indexOf(row.level || "") < levels.indexOf(minimum))) return false;
    if (view === "protected") return row.protected;
    if (view === "flagged") return row.flags.length || suggestedCheck(row, comparison).verify;
    if (view === "updates") return suggestedCheck(row, comparison).update;
    return true;
  });
  function download() {
    const blob = new Blob([levelCsv(report, filtered, comparison)], { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "Tres_JUPR_" + period.start_date + "_to_" + period.end_date + ".csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  function clearComparison() {
    setComparison(null); setCompareError(""); setPaste("");
    if (view === "updates") setView("played");
  }
  return <>
    <h2>{period.start_date === report.season_start ? "Current season" : "Selected period"} · {day(period.start_date)} – {day(period.end_date)}</h2>
    <div className={styles.stats} aria-label="Filter by review status">
      {options.map(([key, label, count]) => <button key={key} aria-pressed={view === key}
        onClick={() => { setView(String(key)); setMinimum(""); setQuery(""); }}><strong>{count}</strong>{label}</button>)}
    </div>
    <details>
      <summary>Compare with current CourtReserve levels</summary>
      <p>Paste spreadsheet cells with the headings <b>Full Name</b> (or <b>First Name</b> and <b>Last Name</b>) and <b>JUPR</b>.
        This browser compares names only. Confirm each identity before editing CourtReserve. Refreshing clears the comparison.</p>
      <textarea rows={4} aria-label="CourtReserve spreadsheet cells" value={paste} placeholder={"Full Name\tJUPR"}
        onChange={event => { clearComparison(); setPaste(event.target.value); }} />
      <div className={styles.tools}>
        <button type="button" disabled={!paste.trim()} onClick={() => {
          try { setComparison(compareLevels(report, paste)); setCompareError(""); setView("updates"); setMinimum(""); setQuery(""); }
          catch (err) { setCompareError(err instanceof Error ? err.message : "Check the column headings."); }
        }}>Compare levels</button>
        <button type="button" onClick={clearComparison}>Clear</button>
      </div>
      {compareError && <p role="alert" className={styles.warning}>{compareError}</p>}
      {comparison && <p role="status">{comparison.checks.size} PCS records found.
        {comparison.unmatched.length > 0 && <> No matching PCS record for {comparison.unmatched.join(", ")}.</>}</p>}
    </details>
    <div className={styles.tools}>
      <label>Player or PCS ID<input type="search" placeholder="Search players" value={query} onChange={e => setQuery(e.target.value)} /></label>
      {view !== "idle" && <label>Minimum JUPR level<select value={minimum} onChange={e => setMinimum(e.target.value)}>
        <option value="">All levels</option>{levels.map(band => <option key={band} value={band}>{band.split("-")[0].replace("+", "")}+</option>)}
      </select></label>}
      <button type="button" disabled={!filtered.length} onClick={download}>Download CSV ({filtered.length})</button>
    </div>
    <p className={styles.help}>Using Los Barriles dates and unrounded ratings. Returning players keep their opening rating.
      New players start with their first rated result. The high date is the first observation in this period.
      Check all flagged records before entering a level.</p>
    {filtered.length ? <div className={styles.scroll} tabIndex={0} role="region" aria-label="Proposed CourtReserve levels">
      <table><thead><tr><th>Player</th><th>Current</th><th>High</th><th>High date</th><th>Games</th>
        {comparison && <th>Existing JUPR</th>}<th>Proposed JUPR</th><th>Review</th></tr></thead>
        <tbody>{filtered.map(row => {
          const check = suggestedCheck(row, comparison);
          return <tr key={row.id}>
            <th scope="row">{row.name || "Unnamed player"}<small>PCS #{row.id}</small></th>
            <td>{rating(row.current)}</td><td><b>{rating(row.peak)}</b></td><td>{row.peak_date ? day(row.peak_date) : "—"}</td>
            <td>{row.games}</td>
            {comparison && <td>{check.assigned || (check.verify ? "—" : "Blank")}</td>}
            <td><span className={styles.level}>{row.level || "Review"}</span></td>
            <td>{row.protected && <span className={styles.kept}>Higher level retained</span>}
              {check.note && <span className={check.verify ? styles.warning : ""}>{check.note}</span>}
              {row.flags.map(reason => <span className={styles.warning} key={reason}>{reason}</span>)}
              {!row.protected && !check.note && !row.flags.length && "—"}</td>
          </tr>;
        })}</tbody>
      </table>
    </div> : <p role="status">No players match this view.</p>}
  </>;
}
