"use client";

import { useState } from "react";
import { getAdminApiBaseUrl } from "@/lib/adminAuthClient";
import type { SiteDocument } from "@/lib/clubSite";
import {
  blankEvent, clubMinute, eventDate, eventLimit, eventSource, eventTime, expiresAt,
  homepageTimezone, upcoming, type HomepageEvent,
} from "@/lib/homepageEvents";
import type { PublicTournamentResultsIndex } from "@/lib/tournamentResultsApi";
import { applyImport, eventPrompt, importFormat, reviewImport } from "./eventImport";
import styles from "@/components/ClubWebsite.module.css";
import editor from "./website.module.css";

export default function HomepageEventsEditor({ doc, slug, onChange }: {
  doc: SiteDocument;
  slug: string;
  onChange: (patch: Partial<SiteDocument>) => void;
}) {
  const events = doc.homepage_events ?? [];
  const timezone = homepageTimezone(doc.leaderboard?.timezone);
  const [now] = useState(() => clubMinute(new Date(), timezone));
  const [editing, setEditing] = useState("");
  const [source, setSource] = useState<"paste" | "pcs" | "">("");
  const [paste, setPaste] = useState("");
  const [notice, setNotice] = useState("");
  const [choices, setChoices] = useState<HomepageEvent[]>([]);
  const [loading, setLoading] = useState(false);
  const [showPrompt, setShowPrompt] = useState(false);
  const prompt = eventPrompt(doc.name, timezone);
  const review = reviewImport(paste, events, slug);
  const changes = review.rows.filter(r => r.action !== "Unchanged").length;
  const full = events.length >= eventLimit;
  const hidden = (e: HomepageEvent) => doc.page_visibility?.tournaments === "private" && e.url.startsWith("/");
  const displayed = upcoming(events.filter(e => !hidden(e)), now);
  const past = events.filter(e => e.start_date && expiresAt(e) <= now);
  const selected = events.find(e => e.id === editing);

  function setEvents(next: HomepageEvent[]) {
    onChange({ homepage_events: next });
    setNotice("");
  }

  function update(patch: Partial<HomepageEvent>) {
    setEvents(events.map(e => e.id === editing ? { ...e, ...patch } : e));
  }

  function add(template: HomepageEvent) {
    const event = { ...template, id: crypto.randomUUID() };
    setEvents([event, ...events]);
    setEditing(event.id);
    setSource("");
  }

  async function showTournaments() {
    setEditing("");
    setSource("pcs");
    setChoices([]);
    setNotice("");
    setLoading(true);
    try {
      const api = getAdminApiBaseUrl();
      if (!api) throw Error();
      const r = await fetch(`${api}/clubs/${encodeURIComponent(slug)}/tournaments?view=current`,
        { cache: "no-store" });
      if (!r.ok) throw Error();
      const index: PublicTournamentResultsIndex = await r.json();
      if (index.club.slug !== slug) throw Error();
      setChoices(index.tournaments.flatMap(t => {
        if (!t.start_date || t.start_date < now.slice(0, 10) || t.status.toUpperCase() !== "ACTIVE" ||
            ["closed", "draft", "disabled"].includes(t.settings?.registration_status?.toLowerCase() ?? "")) return [];
        return [{
          ...blankEvent, title: t.name, start_date: t.start_date,
          url: `/clubs/${slug}/tournament-registration?tournament_id=${encodeURIComponent(t.id)}`,
        }];
      }));
    } catch {
      setNotice("Couldn’t load PCS tournaments. Try again or enter an event manually.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className={`${styles.card} ${styles.form} ${editor.events}`}>
      <div>
        <h2>Upcoming events</h2>
        <p>Show up to five events, featured first and then by date. Times follow the club clock ({timezone}).
          Each listing is a saved copy. Update or remove it here if the schedule changes.</p>
      </div>
      <div className={styles.actions}>
        <button type="button" className={styles.primary} disabled={full}
          onClick={() => add(blankEvent)}>Add event</button>
        <button type="button" className={styles.button} aria-pressed={source === "paste"}
          onClick={() => { setSource(source === "paste" ? "" : "paste"); setEditing(""); setNotice(""); }}>
          Paste from ChatGPT
        </button>
        {doc.page_visibility?.tournaments !== "private" && (
          <button type="button" className={styles.button} disabled={loading || full}
            onClick={() => void showTournaments()}>Add from PCS</button>
        )}
      </div>
      {source === "paste" && (
        <div className={editor.blockEditor}>
          <strong>Import from CourtReserve</strong>
          <span>Tell ChatGPT which events you want. Paste one line per event using the format below.
            Matching links on the same date update the existing listing. Empty optional fields keep your edits.</span>
          <div className={styles.actions}>
            <button type="button" className={styles.button} onClick={async () => {
              try {
                await navigator.clipboard.writeText(prompt);
                setNotice("Prompt copied. Add the event names and dates when you send it.");
              } catch {
                setShowPrompt(true);
              }
            }}>Copy ChatGPT prompt</button>
          </div>
          {showPrompt && <textarea aria-label="ChatGPT prompt" value={prompt} readOnly rows={5} />}
          <label>CourtReserve events
            <code>{importFormat}</code>
            <textarea rows={4} aria-label="CourtReserve events" value={paste} maxLength={48000}
              placeholder="Paste public event details here" spellCheck={false}
              onChange={e => { setPaste(e.target.value); setNotice(""); }} />
          </label>
          {review.errors.map(error => <span role="alert" key={error}>{error}</span>)}
          {review.rows.map(({ event, action }) => (
            <div key={event.url + event.start_date}>
              <strong>{action}</strong> · {event.start_date} · {eventTime(event.start_time)} · {event.title}
              {expiresAt(event) <= now && " · Already expired"}
              <div>{[event.level, event.price, event.description].filter(Boolean).join(" · ")}</div>
              <a href={event.url} target="_blank" rel="noreferrer">Check registration link</a>
            </div>
          ))}
          <div className={styles.actions}>
            <button type="button" className={styles.primary} disabled={!changes || !!review.errors.length}
              onClick={() => {
                setEvents(applyImport(review, events));
                setPaste("");
                setSource("");
                setNotice("Applied to your draft. Review the listings, then save the draft.");
              }}>Apply to draft{changes ? ` (${changes})` : ""}</button>
            <button type="button" className={styles.button} onClick={() => { setSource(""); setPaste(""); }}>Cancel</button>
          </div>
        </div>
      )}
      {source === "pcs" && (
        <div className={editor.blockEditor}>
          <strong>Choose a PCS tournament</strong>
          {loading ? "Checking this club’s tournaments…" :
            !choices.length && !notice && "No upcoming tournaments available for registration."}
          {choices.map(e => (
            <div key={e.url} className={styles.actions}>
              {eventDate(e.start_date)} · {e.title}
              {events.some(item => item.url === e.url) ? " · Already listed" :
                <button type="button" className={styles.button} disabled={full} onClick={() => add(e)}>Use tournament</button>}
            </div>
          ))}
        </div>
      )}
      {notice && <div role="status" className={styles.notice}>{notice}</div>}
      {selected && (
        <div className={editor.blockEditor}>
          <label>Event title
            <input value={selected.title} required maxLength={120} placeholder="Saturday Moneyball"
              onChange={e => update({ title: e.target.value })} />
          </label>
          <div className={editor.row}>
            <label>Event date
              <input type="date" value={selected.start_date} required onChange={e => update({ start_date: e.target.value })} />
            </label>
            <label>Start time
              <input type="time" value={selected.start_time} onChange={e => update({ start_time: e.target.value })} />
            </label>
            <label>Hide after
              <input type="datetime-local" value={selected.hide_after} onChange={e => update({ hide_after: e.target.value })} />
            </label>
          </div>
          <small>Leave “Hide after” blank to hide at the start time, or at the end of the day for date-only events.</small>
          <label>Registration link
            <input value={selected.url} maxLength={500} placeholder="Public CourtReserve event URL or PCS tournament link"
              onChange={e => update({ url: e.target.value.trim() })} />
          </label>
          <small>Leave blank for drop-in events. Include public information only.</small>
          <div className={editor.row}>
            <label>Skill level
              <input value={selected.level} maxLength={60} onChange={e => update({ level: e.target.value })} />
            </label>
            <label>Price
              <input value={selected.price} maxLength={60} onChange={e => update({ price: e.target.value })} />
            </label>
          </div>
          <label>Short description
            <textarea rows={2} value={selected.description} maxLength={240}
              onChange={e => update({ description: e.target.value })} />
          </label>
          <div className={styles.actions}>
            <label className={editor.feature}>
              <input type="checkbox" checked={selected.featured}
                onChange={e => update({ featured: e.target.checked })} /> Feature at the top
            </label>
            <button type="button" className={styles.button} onClick={() => setEditing("")}>Done editing</button>
          </div>
        </div>
      )}
      <div className={styles.actions}>
        <strong>{displayed.length} on homepage · {events.length} of {eventLimit} saved or drafted</strong>
        {past.length > 0 && <button type="button" className={styles.button}
          onClick={() => setEvents(events.filter(e => !past.includes(e)))}>Clear expired ({past.length})</button>}
      </div>
      {events.map(e => {
        const position = displayed.indexOf(e);
        const status = !e.start_date || !e.title.trim() ? "Incomplete" : past.includes(e) ? "Expired" :
          hidden(e) ? "Private tournament" : position < 0 ? "Next in line" : `Homepage #${position + 1}`;
        return (
          <div key={e.id} className={editor.eventRow}>
            <div>
              <strong>{e.title || "Untitled event"}</strong>
              <div>{[e.start_date, eventTime(e.start_time), eventSource(e.url, slug), e.featured && "Featured", status]
                .filter(Boolean).join(" · ")}</div>
            </div>
            <div className={styles.actions}>
              <button type="button" className={styles.button} aria-pressed={editing === e.id}
                onClick={() => { setEditing(e.id); setSource(""); }}>Edit</button>
              <button type="button" className={styles.button} onClick={() => setEvents(events.filter(item => item.id !== e.id))}>
                Remove
              </button>
            </div>
          </div>
        );
      })}
      <small>Save draft keeps changes private. Publish website publishes the entire saved website draft.</small>
    </section>
  );
}
