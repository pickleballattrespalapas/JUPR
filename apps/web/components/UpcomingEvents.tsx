"use client";

import { useEffect, useState } from "react";
import {
  clubMinute, eventDate, eventSource, eventTime, expiresAt, upcoming, type HomepageEvent,
} from "@/lib/homepageEvents";
import styles from "./ClubWebsite.module.css";
import home from "./ClubHome.module.css";

export default function UpcomingEvents({ events, timezone, slug, initialMinute, accent, location }: {
  events: HomepageEvent[];
  accent: string;
  location: string;
  timezone: string;
  slug: string;
  initialMinute?: string;
}) {
  const [minute, setMinute] = useState(() => initialMinute ?? clubMinute(new Date(), timezone));

  useEffect(() => {
    if (!events.length || typeof document === "undefined") return;
    let timer: ReturnType<typeof setTimeout>;
    function refresh() {
      clearTimeout(timer);
      const now = new Date();
      const local = clubMinute(now, timezone);
      setMinute(local);
      const next = upcoming(events, local).map(expiresAt).sort()[0];
      if (!next) return;
      // The next change is local only. Recheck the zone offset at least daily
      // and on tab resume in case the club observes daylight saving time.
      const delay = Date.parse(next + ":00Z") - Date.parse(local + ":00Z")
        - now.getSeconds() * 1000 - now.getMilliseconds();
      timer = setTimeout(refresh, Math.min(86_400_000, Math.max(1000, delay)));
    }
    refresh();
    document.addEventListener("visibilitychange", refresh);
    return () => {
      clearTimeout(timer);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [events, timezone]);

  const visible = upcoming(events, minute);
  return (
    <section className={`${styles.card} ${home.schedule}`} aria-labelledby="upcoming-heading"
      style={{ borderTop: `5px solid ${accent}` }}>
      {location && <p className={styles.eyebrow}>{location}</p>}
      <div className={home.heading}>
        <h1 id="upcoming-heading">Upcoming events</h1>
        {visible.length > 0 && <small>All times are local to the club</small>}
      </div>
      {visible.length ? (
        <ul>
          {visible.map(event => {
            const source = eventSource(event.url.trim(), slug);
            return (
              <li key={event.id}>
                <time dateTime={event.start_date + (event.start_time ? `T${event.start_time}` : "")}>
                  <strong>{eventDate(event.start_date)}</strong>
                  {event.start_time && <span>{eventTime(event.start_time)}</span>}
                </time>
                <div>
                  {event.featured && <small className={home.featured}>Featured</small>}
                  <h2>{event.title}</h2>
                  {(event.level || event.price) && <div>{[event.level, event.price].filter(Boolean).join(" · ")}</div>}
                  {event.description && <div>{event.description}</div>}
                </div>
                {source && <a href={event.url.trim()} aria-label={`Register for ${event.title} on ${source}`}
                  referrerPolicy="no-referrer">Register on {source}</a>}
              </li>
            );
          })}
        </ul>
      ) : <p>No upcoming events posted yet.</p>}
    </section>
  );
}
