import { DEFAULT_CLUB_TIME_ZONE } from "./clubDate";

export type HomepageEvent = {
  id: string;
  title: string;
  start_date: string;
  start_time: string;
  hide_after: string;
  url: string;
  level: string;
  price: string;
  description: string;
  featured: boolean;
};

export const eventLimit = 40;
export const blankEvent: HomepageEvent = {
  id: "", title: "", start_date: "", start_time: "", hide_after: "", url: "",
  level: "", price: "", description: "", featured: false,
};
const courtReserve = /^https:\/\/(?:mobile)?app\.courtreserve\.com\/Online\/Events\/(?:Public|Details)\/(\d+\/[a-z0-9]+)\/?(?:\?resId=\d+)?$/i;
const tournament = /^\/clubs\/([a-z0-9_-]+)\/tournament-registration\?tournament_id=[a-zA-Z0-9_-]+$/;
const clock = /^([01]\d|2[0-3]):[0-5]\d$/;

export function eventSource(url: string, slug: string) {
  if (courtReserve.test(url)) return "CourtReserve";
  if (tournament.exec(url)?.[1] === slug) return "PCS";
  return null;
}

// A recurring event can reuse one URL across several dates. Public and
// Details URLs for the same occurrence should still refer to one listing.
export function occurrence(event: HomepageEvent) {
  const link = event.url.trim();
  return link && `${courtReserve.exec(link)?.[1] ?? link}@${event.start_date}`;
}

function validDate(day: string) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(day) || day.startsWith("0000")) return false;
  const date = new Date(`${day}T00:00:00Z`);
  return Number.isFinite(date.valueOf()) && date.toISOString().slice(0, 10) === day;
}

export function eventsError(events: HomepageEvent[], slug: string) {
  if (events.length > eventLimit) return "Keep up to 40 events. Remove past events to make room.";
  const seen = new Set<string>();
  for (let i = 0; i < events.length; i++) {
    const event = events[i];
    const { title, start_date, start_time, hide_after, url, description, price, level } = event;
    const prefix = `Event ${i + 1} (${title.trim() || "untitled"})`;
    if (!title.trim() || title.trim().length > 120) return `${prefix} needs a title of 1–120 characters.`;
    if (!validDate(start_date) || (start_time && !clock.test(start_time))) return `${prefix} needs a valid date and optional 24-hour time.`;
    if (hide_after && !(hide_after[10] === "T" && validDate(hide_after.slice(0, 10)) && clock.test(hide_after.slice(11)))) {
      return `${prefix} needs a valid hide date and time.`;
    }
    if (url.trim() && (!eventSource(url.trim(), slug) || url.trim().length > 500)) {
      return `${prefix} needs a direct public CourtReserve event link or this club’s PCS registration link.`;
    }
    if (description.length > 240 || price.length > 60 || level.length > 60) {
      return `${prefix} allows 60 characters each for level and price, and 240 for details.`;
    }
    const key = occurrence(event);
    if (key && seen.has(key)) return `${prefix} repeats a registration link on the same date.`;
    seen.add(key);
  }
  return null;
}

// Draft previews can include a timezone that has not passed validation yet.
export function homepageTimezone(zone?: string) {
  if (!zone) return DEFAULT_CLUB_TIME_ZONE;
  try {
    new Intl.DateTimeFormat("en", { timeZone: zone });
    return zone;
  } catch {
    return DEFAULT_CLUB_TIME_ZONE;
  }
}

// Use the same local calendar for a visitor in Canada and a member in Baja.
export function clubMinute(instant: Date, timezone: string) {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: timezone, year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", hourCycle: "h23",
  }).formatToParts(instant);
  const get = (type: string) => parts.find(part => part.type === type)?.value;
  return `${get("year")}-${get("month")}-${get("day")}T${get("hour")}:${get("minute")}`;
}

export function expiresAt(event: HomepageEvent) {
  // 24:00 sorts after every minute of the local day.
  return event.hide_after || `${event.start_date}T${event.start_time || "24:00"}`;
}

export function upcoming(events: HomepageEvent[], now: string) {
  return events.filter(e => expiresAt(e) > now && validDate(e.start_date) && e.title.trim())
    .sort((a, b) => Number(b.featured) - Number(a.featured) ||
      a.start_date.localeCompare(b.start_date) || a.start_time.localeCompare(b.start_time))
    .slice(0, 5);
}

export function eventDate(day: string) {
  if (!validDate(day)) return "";
  return new Date(day + "T00:00:00Z").toLocaleDateString("en-US", {
    weekday: "short", month: "short", day: "numeric", timeZone: "UTC",
  });
}

export function eventTime(time: string) {
  if (!time) return "";
  const hour = Number(time.slice(0, 2));
  return `${hour % 12 || 12}:${time.slice(3)} ${hour < 12 ? "AM" : "PM"}`;
}
