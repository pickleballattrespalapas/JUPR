import { blankEvent, eventLimit, eventSource, eventsError, occurrence, type HomepageEvent } from "@/lib/homepageEvents";

export const importFormat = "YYYY-MM-DD | HH:mm | Title | Public link | Level | Price | Short description";

export function eventPrompt(name: string, timezone: string) {
  return `Look up the requested events for ${name} on CourtReserve just this once. Prepare a PCS homepage import in ${timezone} club time. Return plain text without headings, one line per event in this format:
${importFormat}
Use 24-hour start times and verified public event links from app.courtreserve.com or mobileapp.courtreserve.com. Keep the exact event code and numeric resId if present. Keep the last three fields blank when unknown. Include only public details, no attendee information or staff links. Flag missing or ambiguous events separately. Do not change anything in CourtReserve.`;
}

type ImportItem = { event: HomepageEvent; action: "Add" | "Update" | "Unchanged" };

export function reviewImport(input: string, existing: HomepageEvent[], slug: string) {
  const rows: ImportItem[] = [];
  const errors: string[] = [];
  const seen = new Set<string>();
  const lines = input.split(/\r?\n/);
  if (lines.length > 100) return { rows, errors: ["Paste up to 40 events at a time."] };
  lines.forEach((line, index) => {
    if (!line.trim()) return;
    const fields = line.split(line.includes("\t") ? "\t" : "|").map(v => v.trim());
    const [start_date, start_time, title, url, level, price, description] = fields;
    const prefix = `Line ${index + 1}`;
    if (fields.length < 4 || fields.length > 7 || !start_time || eventSource(url, slug) !== "CourtReserve") {
      errors.push(`${prefix} needs the date, 24-hour start time, title and public CourtReserve event link.`);
      return;
    }
    const key = occurrence({ ...blankEvent, start_date, url });
    if (seen.has(key)) {
      errors.push(`${prefix} repeats an event in this import.`);
      return;
    }
    seen.add(key);
    const old = existing.find(item => occurrence(item) === key);
    const base = old ?? blankEvent;
    const event = {
      ...base, start_date, start_time, title, url,
      level: level || base.level, price: price || base.price, description: description || base.description,
    };
    const error = eventsError([event], slug);
    if (error) {
      errors.push(`${prefix} — ${error}`);
      return;
    }
    rows.push({ event, action: !old ? "Add" : JSON.stringify(event) === JSON.stringify(old) ? "Unchanged" : "Update" });
  });
  if (existing.length + rows.filter(r => r.action === "Add").length > eventLimit) {
    errors.push("Remove past events to make room. Each club can keep 40 events.");
  }
  return { rows, errors };
}

export function applyImport(review: ReturnType<typeof reviewImport>, existing: HomepageEvent[]) {
  if (review.errors.length) return existing;
  const updates = new Map(review.rows.filter(r => r.action === "Update").map(r => [r.event.id, r.event]));
  const additions = review.rows.filter(r => r.action === "Add").map(r => ({ ...r.event, id: crypto.randomUUID() }));
  return [...additions, ...existing.map(event => updates.get(event.id) ?? event)];
}
